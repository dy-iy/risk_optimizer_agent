"""LangGraph 编排（Single-Agent 消融变体）：单次 LLM 联合决策与生成、AST 校验、评价与保存。"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from functools import partial
import json
from math import isfinite
from pathlib import Path
import re
import shutil
import sys
from typing import TypedDict
from uuid import uuid4

sys.dont_write_bytecode = True

from langgraph.graph import END, START, StateGraph

if __package__:
    from .tools.decision import weak_label_quality
    from .tools.feedback import build_feedback, save_feedback
    from .tools.impact import AGGREGATORS, record_impact, show_impact
    from .tools.llm import LLMAPIError, LLMResponseError, call_llm, check_config, show_token_summary
    from .tools.patcher import merge_functions, validate_changes
    from .tools.records import (
        WorkflowTiming, is_completed_version, purge_version_tokens,
        save_error, show_result, update_iterations, write_changes, write_test_report,
    )
    from .tools.runner import run_version
    from .tools.single_agent import SingleAgentResponseError, propose_and_patch
else:
    from tools.decision import weak_label_quality
    from tools.feedback import build_feedback, save_feedback
    from tools.impact import AGGREGATORS, record_impact, show_impact
    from tools.llm import LLMAPIError, LLMResponseError, call_llm, check_config, show_token_summary
    from tools.patcher import merge_functions, validate_changes
    from tools.records import (
        WorkflowTiming, is_completed_version, purge_version_tokens,
        save_error, show_result, update_iterations, write_changes, write_test_report,
    )
    from tools.runner import run_version
    from tools.single_agent import SingleAgentResponseError, propose_and_patch


@dataclass(frozen=True)
class WorkflowConfig:
    max_lf_changes: int = 5
    max_examples_per_group: int = 30
    feedback_seed: int = 42
    low_coverage_threshold: float = 0.8
    acceptance_epsilon: float = 0.01
    rejection_patience: int = 3
    max_repair_attempts: int = 1

    def __post_init__(self):
        if not isfinite(self.acceptance_epsilon) or self.acceptance_epsilon < 0:
            raise ValueError("验收门槛必须是非负有限数")
        if not isinstance(self.rejection_patience, int) or self.rejection_patience < 1:
            raise ValueError("连续拒绝停止阈值必须是正整数")
        if not isinstance(self.max_repair_attempts, int) or self.max_repair_attempts < 0:
            raise ValueError("修复重试次数必须是非负整数")


class WorkflowState(TypedDict, total=False):
    folder: Path
    settings: WorkflowConfig
    run_id: str
    timing: WorkflowTiming
    rounds: int
    round_index: int
    current_version: str
    current: dict
    next_version: str
    current_code: str
    feedback: dict
    proposal: dict | None
    agent_attempt: int
    agent_response: str | None
    agent_error: str | None
    changes: list[dict] | None
    candidate_result: dict | None
    rejected_candidates: list[dict]


def evaluate_initial(state: WorkflowState):
    timing = state.get("timing")
    if timing is not None:
        timing.start_stage("起点评估", state["current_version"])
    print(f"\n评价起点 {state['current_version']}", flush=True)
    current = run_version(state["folder"], state["current_version"])
    for item in current["aggregators"].values():
        update_iterations(state["folder"], item["metrics"])
        show_result(item["metrics"])
    if timing is not None:
        timing.finish_stage()
    write_test_report(state["folder"])
    return {"current": current}


def prepare_iteration(state: WorkflowState):
    folder, settings = state["folder"], state["settings"]
    current_version = state["current_version"]
    versions = folder / "versions"
    completed_numbers = [
        int(path.name[1:]) for path in versions.iterdir()
        if is_completed_version(path)
    ]
    latest_number = max([int(current_version[1:]), *completed_numbers])
    next_version = f"v{latest_number + 1}"
    candidate_dir = versions / next_version
    if candidate_dir.exists():
        if is_completed_version(candidate_dir):
            raise RuntimeError(f"目标版本 {next_version} 已存在且已完成评估，拒绝覆盖。")
        print(f"\n清理未完成的旧候选 {next_version}，重新从 {current_version} 迭代。", flush=True)
        shutil.rmtree(candidate_dir)
        purge_version_tokens(folder, next_version)
    if (timing := state.get("timing")) is not None:
        timing.start_stage("迭代", next_version)
    round_index = state["round_index"] + 1
    print(f"\n第 {round_index}/{state['rounds']} 轮（Single-Agent）：{current_version} → {next_version}", flush=True)
    with (folder / "versions" / current_version / "lfs.py").open(encoding="utf-8", newline="") as stream:
        current_code = stream.read()
    # 显式白名单构造模型输入；与 benchmark/ 完全一致，测试集信息严格隔离。
    feedback = build_feedback(state["current"], current_code, current_version,
                              settings.max_examples_per_group, settings.feedback_seed)
    if state["rejected_candidates"]:
        feedback["rejected_candidates"] = state["rejected_candidates"]
    candidate_dir.mkdir()
    output = candidate_dir / "results"
    output.mkdir()
    save_feedback(output, feedback)
    return {
        "round_index": round_index, "next_version": next_version,
        "current_code": current_code, "feedback": feedback,
        "proposal": None, "agent_attempt": 0, "agent_response": None, "agent_error": None,
        "changes": None, "candidate_result": None,
    }


def _single_agent_failure(state: WorkflowState, error, attempt, previous_response):
    """JSON 契约、AST 合并校验与候选执行错误共用同一单智能体修复额度；API/文件错误立即停止。"""
    output = state["folder"] / "versions" / state["next_version"] / "results"
    stage = "SingleAgent" if attempt == 1 else "SingleAgent 修复"
    save_error(output, stage, error, attempt)
    if isinstance(error, (LLMAPIError, OSError)):
        raise error
    if isinstance(error, SingleAgentResponseError):
        previous_response = error.raw_response
        invalid_name = "single_agent_invalid.json" if attempt == 1 else f"single_agent_repair_{attempt - 1}_invalid.json"
        (output / invalid_name).write_text(
            json.dumps(error.parsed_response, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    elif isinstance(error, LLMResponseError):
        previous_response = error.content or "(空回复)"
        raw_name = "single_agent_raw.txt" if attempt == 1 else f"single_agent_repair_{attempt - 1}_raw.txt"
        (output / raw_name).write_text(error.content, encoding="utf-8")
    elif isinstance(error, json.JSONDecodeError):
        previous_response = error.doc

    max_attempts = 1 + state["settings"].max_repair_attempts
    if attempt >= max_attempts:
        raise RuntimeError(f"{state['next_version']} {stage}失败，已停止，记录见 {output / 'errors.json'}") from error
    print(f"Single-Agent 候选校验或运行失败，反馈错误并修复（第 {attempt}/{state['settings'].max_repair_attempts} 次）。", flush=True)
    return {
        "agent_attempt": attempt,
        "agent_response": previous_response or "(空回复)",
        "agent_error": f"{type(error).__name__}: {error}",
        "proposal": None,
        "changes": None,
        "candidate_result": None,
    }


def single_agent_edit(state: WorkflowState):
    folder, settings = state["folder"], state["settings"]
    attempt = state["agent_attempt"] + 1
    stage = "SingleAgent" if attempt == 1 else "SingleAgent 修复"
    raw_name = "single_agent_raw.txt" if attempt == 1 else f"single_agent_repair_{attempt - 1}_raw.txt"
    output = folder / "versions" / state["next_version"] / "results"
    timing = state.get("timing")
    ask = partial(
        call_llm, version_name=state["next_version"], folder=folder, run_id=state["run_id"], stage=stage,
        on_retry_overhead=timing.exclude_elapsed if timing is not None else None,
    )
    reply_text = state["agent_response"]
    try:
        print(f"{stage} 联合分析与生成中……", flush=True)
        proposal, reply_text = propose_and_patch(
            state["feedback"], settings.max_lf_changes, ask, settings.low_coverage_threshold,
            on_response=partial((output / raw_name).write_text, encoding="utf-8"),
            previous_response=state["agent_response"], error=state["agent_error"],
        )
        candidate = merge_functions(state["current_code"], proposal, proposal["functions_code"])
        (output.parent / "lfs.py").write_text(candidate, encoding="utf-8", newline="")
        changes = validate_changes(state["current_code"], candidate, settings.max_lf_changes)
        actual = {(item["action"], item["target"]) for item in changes}
        proposed = {(proposal["action"], item["target"]) for item in proposal["operations"]}
        if actual != proposed:
            raise ValueError(f"实际 LF 改动与计划不符：多改 {sorted(actual - proposed)}；漏改 {sorted(proposed - actual)}")
    except Exception as error:
        return _single_agent_failure(state, error, attempt, reply_text)

    action_name = {"add": "新增", "modify": "修改", "delete": "删除"}[proposal["action"]]
    print(f"本轮操作（Single-Agent）：{action_name} LF（共 {len(proposal['operations'])} 项）", flush=True)
    (output / "single_agent.json").write_text(
        json.dumps(proposal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "proposal": proposal,
        "agent_attempt": attempt,
        "agent_response": reply_text,
        "agent_error": None,
        "changes": changes,
        "candidate_result": None,
    }


def evaluate_candidate(state: WorkflowState):
    try:
        result = run_version(state["folder"], state["next_version"])
    except Exception as error:
        return _single_agent_failure(state, error, state["agent_attempt"], state["agent_response"])
    return {"candidate_result": result, "agent_error": None}


def persist_iteration(state: WorkflowState):
    folder = state["folder"]
    output = folder / "versions" / state["next_version"] / "results"
    proposal = state["proposal"]
    write_changes(output, state["current_version"], state["next_version"], state["changes"], proposal)
    try:
        for aggregator in AGGREGATORS:
            impact = record_impact(folder, state["current_version"], state["next_version"], aggregator)
            show_impact(impact)
    except Exception as error:
        save_error(output, "Impact", error)
        raise
    result = state["candidate_result"]
    for item in result["aggregators"].values():
        update_iterations(folder, item["metrics"])
        show_result(item["metrics"])

    acceptance_aggregator = "simple_vote"
    current_valid = state["current"]["aggregators"][acceptance_aggregator]["metrics"]["valid"]
    candidate_valid = result["aggregators"][acceptance_aggregator]["metrics"]["valid"]
    current_score = weak_label_quality(current_valid["confusion"])
    candidate_score = weak_label_quality(candidate_valid["confusion"])
    gain = candidate_score - current_score
    epsilon = state["settings"].acceptance_epsilon
    accepted = gain > Fraction(str(epsilon))
    decision = {
        "run_id": state["run_id"],
        "round": state["round_index"],
        "parent_version": state["current_version"],
        "candidate_version": state["next_version"],
        "aggregator": acceptance_aggregator,
        "split": "valid",
        "alpha": 1,
        "epsilon": epsilon,
        "parent_q": float(current_score),
        "candidate_q": float(candidate_score),
        "delta_q": float(gain),
        "accepted": accepted,
    }
    (output / "decision.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    meta = {
        "variant": "single_agent",
        "run_id": state["run_id"],
        "round": state["round_index"],
        "parent_version": state["current_version"],
        "candidate_version": state["next_version"],
        "action": proposal["action"],
        "n_operations": len(proposal["operations"]),
        "targets": [item["target"] for item in proposal["operations"]],
        "attempts": state["agent_attempt"],
        "first_pass_ok": state["agent_attempt"] == 1,
        "repaired": state["agent_attempt"] > 1,
        "accepted": accepted,
        "parent_q": decision["parent_q"],
        "candidate_q": decision["candidate_q"],
        "delta_q": decision["delta_q"],
    }
    (output / "single_agent_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    status = "接受" if accepted else "拒绝"
    print(f"{status} {state['next_version']}：{acceptance_aggregator} 验证集 ΔQ={float(gain):+.6f}，"
          f"要求严格大于 {epsilon:g}。", flush=True)
    if (timing := state.get("timing")) is not None:
        timing.finish_stage()
    write_test_report(folder)
    if accepted:
        return {"current_version": state["next_version"], "current": result, "rejected_candidates": []}
    rejection = {
        "version": state["next_version"],
        "action": proposal["action"],
        "operations": [{"target": item["target"], "reason": item["reason"]} for item in proposal["operations"]],
        "delta_q": decision["delta_q"],
        "epsilon": epsilon,
    }
    return {"rejected_candidates": [*state["rejected_candidates"], rejection]}


def next_iteration(state: WorkflowState):
    if state["round_index"] >= state["rounds"]:
        return "done"
    if len(state["rejected_candidates"]) >= state["settings"].rejection_patience:
        print("达到连续拒绝上限，提前停止。", flush=True)
        return "done"
    return "continue"


def after_single_agent(state: WorkflowState):
    return "repair" if state["agent_error"] is not None else "ready"


def build_workflow():
    """节点不启用自动重试；修复额度由状态及条件边显式控制。"""
    graph = StateGraph(WorkflowState)
    graph.add_node("evaluate_initial", evaluate_initial)
    graph.add_node("prepare_iteration", prepare_iteration)
    graph.add_node("single_agent_edit", single_agent_edit)
    graph.add_node("evaluate_candidate", evaluate_candidate)
    graph.add_node("persist_iteration", persist_iteration)
    graph.add_edge(START, "evaluate_initial")
    graph.add_conditional_edges("evaluate_initial", next_iteration, {"continue": "prepare_iteration", "done": END})
    graph.add_edge("prepare_iteration", "single_agent_edit")
    graph.add_conditional_edges("single_agent_edit", after_single_agent, {"repair": "single_agent_edit", "ready": "evaluate_candidate"})
    graph.add_conditional_edges("evaluate_candidate", after_single_agent, {"repair": "single_agent_edit", "ready": "persist_iteration"})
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
    settings = config if config is not None else WorkflowConfig()
    run_id = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
    timing = WorkflowTiming(folder, run_id, current_version)
    state: WorkflowState = {
        "folder": folder, "settings": settings,
        "run_id": run_id, "timing": timing, "rounds": rounds, "round_index": 0, "current_version": current_version,
        "rejected_candidates": [],
    }
    status = "失败"
    try:
        step_budget = max(25, (6 + 2 * settings.max_repair_attempts) * rounds + 5)
        result = build_workflow().invoke(state, {"recursion_limit": step_budget})
        print(f"\n完成：保留版本 {result['current_version']}，评估 {result['round_index']}/{rounds} 个候选。", flush=True)
        status = "完成"
        return result["current"]
    except KeyboardInterrupt:
        status = "中断"
        raise
    finally:
        try:
            timing.finish_run(status)
            if timing.aborted_version and not is_completed_version(folder / "versions" / timing.aborted_version):
                purge_version_tokens(folder, timing.aborted_version)
            write_test_report(folder)
            show_token_summary(folder, run_id)
        except (OSError, ValueError) as error:
            if status == "完成":
                raise
            print(f"保存运行统计失败：{error}", file=sys.stderr, flush=True)
