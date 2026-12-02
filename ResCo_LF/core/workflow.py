"""ResCo-LF LangGraph 状态机编排：残差蒸馏 → 异质专家并发合成 → 抗过拟合子集编译 → 按需微修 → 同口径验收。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from functools import partial
import importlib.util
import json
from math import isfinite
from pathlib import Path
import re
import shutil
import sys
from typing import Any, TypedDict
from uuid import uuid4

sys.dont_write_bytecode = True

from langgraph.graph import END, START, StateGraph

from .ast_ops import validate_changes
from .compiler import compile_optimal_subset, evaluate_candidate_pool
from .distiller import distill_evidence
from .llm import LLMAPIError, LLMResponseError, call_llm, check_config, show_token_summary
from .specialists import (
    SpecialistResponseError,
    run_coverage_synthesizer,
    run_joint_agent,
    run_micro_repair,
    run_precision_surgeon,
)


@dataclass(frozen=True)
class ResCoConfig:
    max_lf_changes: int = 5
    feedback_seed: int = 42
    acceptance_epsilon: float = 0.01
    rejection_patience: int = 3
    # 核心创新与消融开关（全部默认开启，关闭任意一项即可做严格单变量消融）
    enable_distiller: bool = True
    enable_specialists: bool = True
    enable_compiler: bool = True
    enable_overfit_guard: bool = True
    enable_multi_paradigm: bool = True
    enable_micro_repair: bool = True
    parallel_specialists: bool = True

    def __post_init__(self):
        if not isfinite(self.acceptance_epsilon) or self.acceptance_epsilon < 0:
            raise ValueError("验收门槛必须是非负有限数")
        if not isinstance(self.rejection_patience, int) or self.rejection_patience < 1:
            raise ValueError("连续拒绝停止阈值必须是正整数")
        if not isinstance(self.max_lf_changes, int) or self.max_lf_changes < 1:
            raise ValueError("每轮最大 LF 改动数必须是正整数")


class ResCoState(TypedDict, total=False):
    folder: Path
    tools: dict[str, Any]
    settings: ResCoConfig
    run_id: str
    timing: Any
    rounds: int
    round_index: int
    current_version: str
    current: dict
    next_version: str
    current_code: str
    # 本轮工作状态
    distilled: dict | None
    raw_candidates: list[dict]
    specialist_summaries: dict[str, str]
    specialist_errors: list[dict]
    compile_out: dict | None
    micro_repair_used: bool
    route_status: str | None
    # 最终评估与跨轮状态
    analysis: dict | None
    changes: list[dict] | None
    candidate_result: dict | None
    rejected_candidates: list[dict]


def load_dataset_tools(folder):
    """按数据集目录动态加载其原版 tools（task/data/runner/decision/evaluate/impact/records/simple_vote）。

    完全隔离 sys.modules 命名空间，支持在单进程中连续评测多个不同数据集而互不污染。
    """
    folder = Path(folder).resolve()
    tools_dir = folder / "tools"
    if not tools_dir.is_dir():
        raise FileNotFoundError(f"任务目录缺少 tools/：{tools_dir}")

    pkg_name = f"_resco_ds_{re.sub(r'[^0-9a-zA-Z_]', '_', folder.name)}_{abs(hash(str(folder))) % 100000}"
    if pkg_name not in sys.modules:
        pkg_spec = importlib.util.spec_from_file_location(
            pkg_name,
            tools_dir / "__init__.py",
            submodule_search_locations=[str(tools_dir)],
        )
        pkg_mod = importlib.util.module_from_spec(pkg_spec)
        sys.modules[pkg_name] = pkg_mod
        if pkg_spec.loader is not None and (tools_dir / "__init__.py").is_file():
            pkg_spec.loader.exec_module(pkg_mod)

    loaded = {}
    for mod_name in ("task", "data", "patcher", "simple_vote", "evaluate", "decision", "label_model", "impact", "records", "runner"):
        full_name = f"{pkg_name}.{mod_name}"
        if full_name in sys.modules:
            loaded[mod_name] = sys.modules[full_name]
            continue
        mod_path = tools_dir / f"{mod_name}.py"
        spec = importlib.util.spec_from_file_location(full_name, mod_path)
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = pkg_name
        sys.modules[full_name] = mod
        spec.loader.exec_module(mod)
        loaded[mod_name] = mod
    return loaded


def write_changes_resco(output, old_version, new_version, changes, analysis):
    """兼容混合动作（add/modify/delete/mixed）的变更说明输出。"""
    reasons = {item["target"]: item["reason"] for item in analysis["operations"]}
    names = {"add": "新增", "modify": "修改", "delete": "删除", "mixed": "混合协同（新增/修改/删除）"}
    action_label = names.get(analysis["action"], analysis["action"])
    lines = [
        f"# {old_version} → {new_version}",
        "",
        f"本轮决策：{action_label} LF。{analysis['summary']}",
        "",
        "| 操作 | LF | 来源专家 | 原因 |",
        "| --- | --- | --- | --- |",
    ]
    sources = {item["target"]: item.get("source_agent", "ResCo-LF") for item in analysis["operations"]}
    for item in changes:
        reason = reasons.get(item["target"], "").replace("|", "\\|").replace("\n", " ")
        src = sources.get(item["target"], "ResCo-LF")
        lines.append(f"| {names.get(item['action'], item['action'])} | `{item['target']}` | {src} | {reason} |")
    (output / "changes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_initial(state: ResCoState):
    tools = state["tools"]
    records, runner = tools["records"], tools["runner"]
    timing = state.get("timing")
    if timing is not None:
        timing.start_stage("起点评估", state["current_version"])
    print(f"\n评价起点 {state['current_version']}（ResCo-LF）", flush=True)
    current = runner.run_version(state["folder"], state["current_version"])
    for item in current["aggregators"].values():
        records.update_iterations(state["folder"], item["metrics"])
        records.show_result(item["metrics"])
    if timing is not None:
        timing.finish_stage()
    records.write_test_report(state["folder"])
    return {"current": current}


def prepare_iteration(state: ResCoState):
    folder = state["folder"]
    records = state["tools"]["records"]
    current_version = state["current_version"]
    versions = folder / "versions"
    completed_numbers = [
        int(path.name[1:]) for path in versions.iterdir()
        if records.is_completed_version(path)
    ]
    latest_number = max([int(current_version[1:]), *completed_numbers])
    next_version = f"v{latest_number + 1}"
    candidate_dir = versions / next_version
    if candidate_dir.exists():
        if records.is_completed_version(candidate_dir):
            raise RuntimeError(f"目标版本 {next_version} 已存在且已完成评估，拒绝覆盖。")
        print(f"\n清理未完成的旧候选 {next_version}，重新从 {current_version} 迭代。", flush=True)
        shutil.rmtree(candidate_dir)
        records.purge_version_tokens(folder, next_version)

    if (timing := state.get("timing")) is not None:
        timing.start_stage("迭代", next_version)
    round_index = state["round_index"] + 1
    print(f"\n第 {round_index}/{state['rounds']} 轮（ResCo-LF）：{current_version} → {next_version}", flush=True)
    with (folder / "versions" / current_version / "lfs.py").open(encoding="utf-8", newline="") as stream:
        current_code = stream.read()

    candidate_dir.mkdir()
    (candidate_dir / "results").mkdir()
    return {
        "round_index": round_index,
        "next_version": next_version,
        "current_code": current_code,
        "distilled": None,
        "raw_candidates": [],
        "specialist_summaries": {},
        "specialist_errors": [],
        "compile_out": None,
        "micro_repair_used": False,
        "route_status": None,
        "analysis": None,
        "changes": None,
        "candidate_result": None,
    }


def distill_residuals_node(state: ResCoState):
    tools = state["tools"]
    settings = state["settings"]
    output = state["folder"] / "versions" / state["next_version"] / "results"

    distilled = distill_evidence(
        state["current"],
        state["current_code"],
        state["current_version"],
        task_module=tools["task"],
        simple_vote_fn=tools["simple_vote"].simple_vote,
        evaluate_fn=tools["evaluate"].evaluate,
        quality_fn=tools["decision"].weak_label_quality,
        enable_distiller=settings.enable_distiller,
        rejected_candidates=state.get("rejected_candidates"),
        seed=settings.feedback_seed + state["round_index"],
        max_lf_changes=settings.max_lf_changes,
    )
    (output / "distilled_evidence.json").write_text(
        json.dumps(distilled, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"残差蒸馏完成：落后类别 {distilled['priority_target_classes']} · "
        f"问题 LF 外科触发={distilled['trigger_surgeon']} ({distilled['surgeon_targets']})",
        flush=True,
    )
    return {"distilled": distilled}


def _call_with_one_repair(fn_first, fn_repair, stage_name, output, save_error_fn):
    """单专家容错封装：解析/契约错误自动原地修复 1 次；网络/鉴权错误直接抛出。"""
    last_raw = None
    try:
        return fn_first(lambda text: _save_raw(output, f"{stage_name}_raw.txt", text))
    except LLMAPIError:
        raise
    except (json.JSONDecodeError, SpecialistResponseError, LLMResponseError, ValueError) as err:
        save_error_fn(output, stage_name, err, 1)
        if isinstance(err, SpecialistResponseError):
            last_raw = err.raw_response
        elif isinstance(err, LLMResponseError):
            last_raw = err.content
        elif isinstance(err, json.JSONDecodeError):
            last_raw = err.doc
        print(f"{stage_name} 回复未通过解析，反馈错误并纠正 1 次。", flush=True)
        try:
            return fn_repair(
                last_raw,
                f"{type(err).__name__}: {err}",
                lambda text: _save_raw(output, f"{stage_name}_repair_raw.txt", text),
            )
        except LLMAPIError:
            raise
        except Exception as err2:
            save_error_fn(output, f"{stage_name} 修复", err2, 2)
            raise


def _save_raw(output, filename, text):
    (output / filename).write_text(text or "", encoding="utf-8")


def synthesize_specialists_node(state: ResCoState):
    folder = state["folder"]
    tools = state["tools"]
    settings = state["settings"]
    distilled = state["distilled"]
    output = folder / "versions" / state["next_version"] / "results"
    timing = state.get("timing")
    append_tokens = tools["records"].append_token_rows
    save_error = tools["records"].save_error

    def make_ask(stage):
        return partial(
            call_llm,
            version_name=state["next_version"],
            stage=stage,
            folder=folder,
            run_id=state["run_id"],
            append_token_rows=append_tokens,
            on_retry_overhead=timing.exclude_elapsed if timing is not None else None,
        )

    all_candidates = []
    summaries = {}
    errors = []

    if not settings.enable_specialists:
        # 消融模式（--no-specialists）：单联合 Agent 产出混合候选池
        print("JointAgent（消融模式）生成混合候选池中……", flush=True)
        summary, cands = _call_with_one_repair(
            lambda on_resp: run_joint_agent(
                distilled["synthesizer_payload"],
                distilled["surgeon_payload"],
                task_module=tools["task"],
                ask=make_ask("JointAgent"),
                max_candidates=max(5, settings.max_lf_changes + 1),
                enable_multi_paradigm=settings.enable_multi_paradigm,
                on_response=on_resp,
            ),
            lambda prev, err, on_resp: run_joint_agent(
                distilled["synthesizer_payload"],
                distilled["surgeon_payload"],
                task_module=tools["task"],
                ask=make_ask("JointAgent 修复"),
                max_candidates=max(5, settings.max_lf_changes + 1),
                enable_multi_paradigm=settings.enable_multi_paradigm,
                on_response=on_resp,
                previous_response=prev,
                error=err,
            ),
            "joint_agent",
            output,
            save_error,
        )
        summaries["JointAgent"] = summary
        all_candidates.extend(cands)
    else:
        # 正常 ResCo-LF：Agent A（Coverage Synthesizer）与 Agent B（Precision Surgeon）按需并行分治
        def run_agent_a():
            print("Agent A（Coverage Synthesizer）合成残差新增 LF 中……", flush=True)
            return _call_with_one_repair(
                lambda on_resp: run_coverage_synthesizer(
                    distilled["synthesizer_payload"],
                    task_module=tools["task"],
                    ask=make_ask("CoverageSynthesizer"),
                    max_candidates=settings.max_lf_changes,
                    enable_multi_paradigm=settings.enable_multi_paradigm,
                    on_response=on_resp,
                ),
                lambda prev, err, on_resp: run_coverage_synthesizer(
                    distilled["synthesizer_payload"],
                    task_module=tools["task"],
                    ask=make_ask("CoverageSynthesizer 修复"),
                    max_candidates=settings.max_lf_changes,
                    enable_multi_paradigm=settings.enable_multi_paradigm,
                    on_response=on_resp,
                    previous_response=prev,
                    error=err,
                ),
                "coverage_synthesizer",
                output,
                save_error,
            )

        def run_agent_b():
            print(f"Agent B（Precision Surgeon）外科精修 {distilled['surgeon_targets']} 中……", flush=True)
            return _call_with_one_repair(
                lambda on_resp: run_precision_surgeon(
                    distilled["surgeon_payload"],
                    task_module=tools["task"],
                    ask=make_ask("PrecisionSurgeon"),
                    on_response=on_resp,
                ),
                lambda prev, err, on_resp: run_precision_surgeon(
                    distilled["surgeon_payload"],
                    task_module=tools["task"],
                    ask=make_ask("PrecisionSurgeon 修复"),
                    on_response=on_resp,
                    previous_response=prev,
                    error=err,
                ),
                "precision_surgeon",
                output,
                save_error,
            )

        trigger_b = distilled["trigger_surgeon"]
        if trigger_b and settings.parallel_specialists:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_a = pool.submit(run_agent_a)
                fut_b = pool.submit(run_agent_b)
                for name, fut in (("CoverageSynthesizer", fut_a), ("PrecisionSurgeon", fut_b)):
                    try:
                        s, cands = fut.result()
                        summaries[name] = s
                        all_candidates.extend(cands)
                    except LLMAPIError:
                        raise
                    except Exception as err:
                        errors.append({"agent": name, "error": f"{type(err).__name__}: {err}"})
                        print(f"{name} 失败，保留其余专家候选继续编译：{err}", flush=True)
        else:
            try:
                s_a, cands_a = run_agent_a()
                summaries["CoverageSynthesizer"] = s_a
                all_candidates.extend(cands_a)
            except LLMAPIError:
                raise
            except Exception as err:
                errors.append({"agent": "CoverageSynthesizer", "error": f"{type(err).__name__}: {err}"})
                if not trigger_b:
                    raise
            if trigger_b:
                try:
                    s_b, cands_b = run_agent_b()
                    summaries["PrecisionSurgeon"] = s_b
                    all_candidates.extend(cands_b)
                except LLMAPIError:
                    raise
                except Exception as err:
                    errors.append({"agent": "PrecisionSurgeon", "error": f"{type(err).__name__}: {err}"})
                    print(f"PrecisionSurgeon 失败，保留 Agent A 候选继续编译：{err}", flush=True)
            else:
                print("当前规则精度高且无显著冲突，自适应跳过 Agent B（Precision Surgeon），节省 API 消耗。", flush=True)

    if not all_candidates:
        raise RuntimeError(f"{state['next_version']} 所有专家均未生成有效候选，错误记录见 {output / 'errors.json'}")

    (output / "specialist_candidates.json").write_text(
        json.dumps(
            {"summaries": summaries, "errors": errors, "candidates": all_candidates},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"候选池汇总：共收集 {len(all_candidates)} 条原子候选（{list(summaries.keys())}）。", flush=True)
    return {
        "raw_candidates": all_candidates,
        "specialist_summaries": summaries,
        "specialist_errors": errors,
    }


def compile_candidates_node(state: ResCoState):
    tools = state["tools"]
    settings = state["settings"]

    pool_ctx = evaluate_candidate_pool(
        state["current"],
        state["current_code"],
        state["raw_candidates"],
        task_module=tools["task"],
        simple_vote_fn=tools["simple_vote"].simple_vote,
        evaluate_fn=tools["evaluate"].evaluate,
        quality_fn=tools["decision"].weak_label_quality,
        enable_overfit_guard=settings.enable_overfit_guard,
        seed=settings.feedback_seed + state["round_index"],
    )

    if not pool_ctx["evaluated"]:
        raise RuntimeError(
            f"{state['next_version']} 候选池全部未通过 AST/试跑校验："
            + "; ".join(item["error"] for item in pool_ctx["invalid_records"][:3])
        )

    compile_out = compile_optimal_subset(
        pool_ctx,
        state["current_code"],
        task_module=tools["task"],
        max_lf_changes=settings.max_lf_changes,
        enable_compiler=settings.enable_compiler,
        acceptance_epsilon=settings.acceptance_epsilon,
        seed=settings.feedback_seed + state["round_index"],
    )

    rep = compile_out["report"]
    print(
        f"实证子集编译：合法 {rep['n_raw_valid']} / 过拟合拦截 {rep['n_overfit_filtered']} / "
        f"入选 {rep['n_selected']} 项 | 试跑 ΔQ={rep['delta_q']:+.6f} "
        f"(fold_std={rep['fold_std']:.4f}, train_conflict={rep['train_conflict']:.4f})",
        flush=True,
    )

    # 仅在：开启微修 + 未触发过微修 + 存在高潜力微伤单函数 + 当前增益尚未大幅过关（< 3*epsilon）时触发 1 次微型精修
    should_micro_repair = (
        settings.enable_micro_repair
        and settings.enable_compiler
        and not state.get("micro_repair_used")
        and bool(compile_out["repair_candidates"])
        and compile_out["delta_q"] < max(3.0 * settings.acceptance_epsilon, 0.03)
    )
    route = "micro_repair" if should_micro_repair else "finalize"
    return {"compile_out": compile_out, "route_status": route}


def micro_repair_node(state: ResCoState):
    folder = state["folder"]
    tools = state["tools"]
    output = folder / "versions" / state["next_version"] / "results"
    timing = state.get("timing")
    append_tokens = tools["records"].append_token_rows
    save_error = tools["records"].save_error

    target_item = state["compile_out"]["repair_candidates"][0]
    shared_header = state["distilled"]["synthesizer_payload"]["shared_module_header"]
    print(
        f"触发极轻量单函数微修（MicroRepair）：{target_item['target']} "
        f"(train_new_cov={target_item['stats']['train_new_cov_hits']}, valid_wrong={target_item['stats']['valid_wrong']})",
        flush=True,
    )

    ask = partial(
        call_llm,
        version_name=state["next_version"],
        stage="MicroRepair",
        folder=folder,
        run_id=state["run_id"],
        append_token_rows=append_tokens,
        on_retry_overhead=timing.exclude_elapsed if timing is not None else None,
    )
    new_candidates = list(state["raw_candidates"])
    try:
        repaired = run_micro_repair(
            target_item,
            shared_header,
            task_module=tools["task"],
            ask=ask,
            on_response=partial(_save_raw, output, "micro_repair_raw.txt"),
        )
        new_candidates.append(repaired)
    except LLMAPIError:
        raise
    except Exception as err:
        save_error(output, "MicroRepair", err, 1)
        print(f"MicroRepair 失败，保留原有编译结果：{err}", flush=True)

    return {"raw_candidates": new_candidates, "micro_repair_used": True}


def finalize_candidate_node(state: ResCoState):
    folder = state["folder"]
    settings = state["settings"]
    output = folder / "versions" / state["next_version"] / "results"
    compile_out = state["compile_out"]
    selected = compile_out["selected"]
    merged_code = compile_out["merged_code"]

    if not selected or not merged_code:
        raise RuntimeError(f"{state['next_version']} 编译器未能生成任何可合并候选（所有候选可能均被过拟合门控拦截）。")

    (output.parent / "lfs.py").write_text(merged_code, encoding="utf-8", newline="")
    changes = validate_changes(state["current_code"], merged_code, settings.max_lf_changes)

    actions_set = {c["action"] for c in selected}
    top_action = next(iter(actions_set)) if len(actions_set) == 1 else "mixed"
    summary_parts = [f"{k}: {v}" for k, v in state["specialist_summaries"].items()]
    analysis = {
        "method": "ResCo-LF",
        "action": top_action,
        "summary": "；".join(summary_parts) if summary_parts else "ResCo-LF 协同组合编译",
        "operations": [
            {
                "action": c["action"],
                "target": c["target"],
                "source_agent": c["source_agent"],
                "paradigm": c["paradigm"],
                "reason": c["rationale"],
            }
            for c in selected
        ],
    }

    (output / "analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "compile_report.json").write_text(
        json.dumps(compile_out["report"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"analysis": analysis, "changes": changes}


def evaluate_candidate_node(state: ResCoState):
    runner = state["tools"]["runner"]
    result = runner.run_version(state["folder"], state["next_version"])
    return {"candidate_result": result}


def persist_iteration_node(state: ResCoState):
    folder = state["folder"]
    tools = state["tools"]
    records = tools["records"]
    impact_mod = tools["impact"]
    decision_mod = tools["decision"]
    output = folder / "versions" / state["next_version"] / "results"

    write_changes_resco(output, state["current_version"], state["next_version"], state["changes"], state["analysis"])
    try:
        for aggregator in impact_mod.AGGREGATORS:
            impact = impact_mod.record_impact(folder, state["current_version"], state["next_version"], aggregator)
            impact_mod.show_impact(impact)
    except Exception as error:
        records.save_error(output, "Impact", error)
        raise

    result = state["candidate_result"]
    for item in result["aggregators"].values():
        records.update_iterations(folder, item["metrics"])
        records.show_result(item["metrics"])

    acceptance_aggregator = "simple_vote"
    current_valid = state["current"]["aggregators"][acceptance_aggregator]["metrics"]["valid"]
    candidate_valid = result["aggregators"][acceptance_aggregator]["metrics"]["valid"]
    current_score = decision_mod.weak_label_quality(current_valid["confusion"])
    candidate_score = decision_mod.weak_label_quality(candidate_valid["confusion"])
    gain = candidate_score - current_score
    epsilon = state["settings"].acceptance_epsilon
    accepted = gain > Fraction(str(epsilon))

    compile_rep = state["compile_out"]["report"]
    decision = {
        "run_id": state["run_id"],
        "round": state["round_index"],
        "parent_version": state["current_version"],
        "candidate_version": state["next_version"],
        "method": "ResCo-LF",
        "config": asdict(state["settings"]),
        "aggregator": acceptance_aggregator,
        "split": "valid",
        "alpha": 1,
        "epsilon": epsilon,
        "parent_q": float(current_score),
        "candidate_q": float(candidate_score),
        "delta_q": float(gain),
        "compiled_candidates_valid": compile_rep["n_raw_valid"],
        "compiled_overfit_filtered": compile_rep["n_overfit_filtered"],
        "compiled_selected": compile_rep["n_selected"],
        "micro_repair_used": state["micro_repair_used"],
        "accepted": accepted,
    }
    (output / "decision.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    status = "接受" if accepted else "拒绝"
    print(
        f"{status} {state['next_version']}：{acceptance_aggregator} 验证集 ΔQ={float(gain):+.6f}，"
        f"要求严格大于 {epsilon:g}。",
        flush=True,
    )
    if (timing := state.get("timing")) is not None:
        timing.finish_stage()
    records.write_test_report(folder)

    if accepted:
        return {"current_version": state["next_version"], "current": result, "rejected_candidates": []}

    rejection = {
        "version": state["next_version"],
        "delta_q": decision["delta_q"],
        "targets": [op["target"] for op in state["analysis"]["operations"]],
        "note": f"编译选中 {compile_rep['n_selected']} 项但 ΔQ={decision['delta_q']:+.4f} 未超门槛 {epsilon}",
    }
    return {"rejected_candidates": [*state["rejected_candidates"], rejection]}


def next_iteration(state: ResCoState):
    if state["round_index"] >= state["rounds"]:
        return "done"
    if len(state["rejected_candidates"]) >= state["settings"].rejection_patience:
        print("达到连续拒绝上限，提前停止。", flush=True)
        return "done"
    return "continue"


def route_after_compile(state: ResCoState):
    return state["route_status"]


def build_workflow():
    """ResCo-LF LangGraph 状态机。"""
    graph = StateGraph(ResCoState)
    graph.add_node("evaluate_initial", evaluate_initial)
    graph.add_node("prepare_iteration", prepare_iteration)
    graph.add_node("distill_residuals", distill_residuals_node)
    graph.add_node("synthesize_specialists", synthesize_specialists_node)
    graph.add_node("compile_candidates", compile_candidates_node)
    graph.add_node("micro_repair", micro_repair_node)
    graph.add_node("finalize_candidate", finalize_candidate_node)
    graph.add_node("evaluate_candidate", evaluate_candidate_node)
    graph.add_node("persist_iteration", persist_iteration_node)

    graph.add_edge(START, "evaluate_initial")
    graph.add_conditional_edges("evaluate_initial", next_iteration, {"continue": "prepare_iteration", "done": END})
    graph.add_edge("prepare_iteration", "distill_residuals")
    graph.add_edge("distill_residuals", "synthesize_specialists")
    graph.add_edge("synthesize_specialists", "compile_candidates")
    graph.add_conditional_edges(
        "compile_candidates",
        route_after_compile,
        {"micro_repair": "micro_repair", "finalize": "finalize_candidate"},
    )
    graph.add_edge("micro_repair", "compile_candidates")
    graph.add_edge("finalize_candidate", "evaluate_candidate")
    graph.add_edge("evaluate_candidate", "persist_iteration")
    graph.add_conditional_edges("persist_iteration", next_iteration, {"continue": "prepare_iteration", "done": END})
    return graph.compile()


def run_iterations(folder, current_version, rounds, *, config=None):
    folder = Path(folder).resolve()
    if not re.fullmatch(r"v[1-9]\d*", current_version):
        raise ValueError("当前版本请填写 v1、v2、v3 这样的名称")
    if not (folder / "versions" / current_version / "lfs.py").is_file():
        raise ValueError(f"{current_version} 没有 lfs.py")
    if not isinstance(rounds, int) or rounds < 0:
        raise ValueError("追加轮数必须是非负整数；0 表示只评价当前版本")
    if rounds:
        check_config(folder)

    tools = load_dataset_tools(folder)
    records = tools["records"]
    cfg = config if config is not None else ResCoConfig()
    run_id = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
    timing = records.WorkflowTiming(folder, run_id, current_version)
    state: ResCoState = {
        "folder": folder,
        "tools": tools,
        "settings": cfg,
        "run_id": run_id,
        "timing": timing,
        "rounds": rounds,
        "round_index": 0,
        "current_version": current_version,
        "rejected_candidates": [],
    }
    status = "失败"
    try:
        result = build_workflow().invoke(state, {"recursion_limit": max(30, 12 * rounds + 10)})
        print(f"\n完成（ResCo-LF）：保留版本 {result['current_version']}，评估 {result['round_index']}/{rounds} 个候选。", flush=True)
        status = "完成"
        return result["current"]
    except KeyboardInterrupt:
        status = "中断"
        raise
    finally:
        try:
            timing.finish_run(status)
            if timing.aborted_version and not records.is_completed_version(folder / "versions" / timing.aborted_version):
                records.purge_version_tokens(folder, timing.aborted_version)
            records.write_test_report(folder)
            show_token_summary(folder, run_id, records.read_token_rows)
        except (OSError, ValueError) as error:
            if status == "完成":
                raise
            print(f"保存运行统计失败：{error}", file=sys.stderr, flush=True)
