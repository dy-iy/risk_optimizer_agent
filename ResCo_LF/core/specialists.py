"""创新 2：异质双专家并行合成器（Coverage Synthesizer ∥ Precision Surgeon）+ 按需微型精修。"""

import json
import re

from .ast_ops import strip_code_fence


class SpecialistResponseError(ValueError):
    """专家回复是合法 JSON，但不符合契约。"""

    def __init__(self, message, raw_response, parsed_response):
        super().__init__(message)
        self.raw_response = raw_response
        self.parsed_response = parsed_response


def _parse_json_reply(reply):
    """兼容偶发 Markdown 围栏包裹的 JSON 回复。"""
    text = (reply or "").strip()
    if text.startswith("```") and text.endswith("```"):
        parts = text.split("\n", 1)
        if len(parts) == 2:
            text = parts[1].rsplit("```", 1)[0].strip()
    return json.loads(text)


def _ast_rules_block():
    return (
        "Python 函数安全与格式约束（违反会被 AST 拦截）：\n"
        "- 每个函数必须是普通 def lf_name(text):，返回整数类别或 -1（ABSTAIN）。\n"
        "- 函数内禁止嵌套 def/class、禁止调用其他 LF、禁止访问 _ 私有属性、禁止文件/网络/全局状态。\n"
        "- 如需导入，只能在函数体内 import re 或 import string（不得导入其他库）；可直接复用 shared_module_header 中已有常量。\n"
        "- JSON 字符串中换行写成 \\n，正则反斜杠须双写（如 \\\\b、\\\\d、\\\\s）。"
    )


def _validate_synthesizer_reply(parsed, raw_reply, max_candidates):
    if not isinstance(parsed, dict):
        raise SpecialistResponseError("顶层必须是 JSON 对象", raw_reply, parsed)
    summary = parsed.get("summary")
    candidates = parsed.get("candidates")
    if not isinstance(summary, str) or not summary.strip():
        raise SpecialistResponseError("summary 必须是非空字符串", raw_reply, parsed)
    if not isinstance(candidates, list) or not (1 <= len(candidates) <= max_candidates + 2):
        raise SpecialistResponseError(
            f"candidates 必须是长度为 1~{max_candidates + 2} 的数组", raw_reply, parsed
        )
    out = []
    for i, item in enumerate(candidates[:max_candidates]):
        if not isinstance(item, dict):
            raise SpecialistResponseError(f"candidates[{i}] 必须是对象", raw_reply, parsed)
        target = item.get("target")
        code = item.get("code")
        rationale = item.get("rationale") or item.get("reason") or ""
        paradigm = item.get("paradigm") or "pattern"
        if not isinstance(target, str) or not target.strip():
            raise SpecialistResponseError(f"candidates[{i}].target 必须是非空函数名", raw_reply, parsed)
        if not isinstance(code, str) or not code.strip():
            raise SpecialistResponseError(f"candidates[{i}].code 必须是非空函数代码", raw_reply, parsed)
        out.append({
            "source_agent": "CoverageSynthesizer",
            "action": "add",
            "target": target.strip(),
            "paradigm": str(paradigm).strip(),
            "rationale": str(rationale).strip() or "残差覆盖新增规则",
            "code": strip_code_fence(code),
        })
    return summary.strip(), out


def run_coverage_synthesizer(
    synthesizer_payload,
    *,
    task_module,
    ask,
    max_candidates=5,
    enable_multi_paradigm=True,
    on_response=None,
    previous_response=None,
    error=None,
):
    """Agent A：面向残差子簇与落后类别的多范式新增 LF 合成专家。"""
    profile = synthesizer_payload["dataset_profile"]
    is_long = profile["is_long_text"]
    is_cjk = profile["is_cjk"]

    if enable_multi_paradigm:
        paradigm_guide = (
            "【多范式符号合成指南（按数据特征灵活选用，严禁只写脆弱窄正则）】\n"
            "1. pattern（精准模式/正则）：适合显式短语、辱骂、促销、固定表述。\n"
            "2. lexicon_balance（语篇感知净极性评分）：特别适合长文本情感/评论/主题！在单函数内定义清晰的语义词/短语列表（正负或各类各 12~25 个高泛化词组，排除局部否定），"
            "对转折词（but/however/unfortunately/overall 等）之后及文本后 35% 总结段加权（如 2 倍权重），统计净分差达到阈值且满足最小线索数才投票，否则返回 -1。"
            "这类规则单条可安全覆盖 20%~40% 长文本且保持高精度。\n"
            "3. structural（跨事件文体与语用结构）：特别适合真假新闻/社交传播/极不平衡少数类！结合信息来源归属、核实/辟谣语气、情绪煽动/绝对断言、标点/超话/转发结构，实现跨事件泛化。\n"
        )
        if is_long:
            paradigm_guide += "提示：当前任务为长文本（平均字符较长），强烈建议至少 2~3 条候选采用 lexicon_balance 范式突破低覆盖瓶颈！\n"
        if is_cjk:
            paradigm_guide += "提示：当前任务为中文文本，优先使用跨事件可迁移的文体/来源/断言/语气结构组合，严禁死背单条新闻里的专有人名/地名/具体日期事件！\n"
    else:
        paradigm_guide = "请编写基于关键词或正则表达式的纯文本标注函数（pattern 范式）。\n"

    instructions = (
        f"你是 ResCo-LF 多智能体框架中的【Coverage Synthesizer（残差覆盖合成专家）】，任务数据集为 {task_module.DATASET}。\n"
        f"任务：{task_module.TASK_DESCRIPTION}\n"
        f"标签：{task_module.LABEL_DESCRIPTION}。\n\n"
        "你的职责：只负责提出全新的、与现有规则互补的新增 LF（action=add），每次提出 4 至 "
        f"{max_candidates} 条多样化候选函数。\n"
        "下游本地【实证子集编译器（Empirical Subset Compiler）】会自动在 train/valid 上逐条试跑、"
        "做 5 折稳定性与训练集泛化审计，并自动挑选最优子集、丢弃有害或过拟合候选——因此你应放开思路、"
        "分别瞄准 class_residual_clusters 中的不同语义子簇和 priority_target_classes（落后类别），"
        "追求【高泛化覆盖 + 清晰边界】的互补候选池！\n\n"
        "核心要求：\n"
        "- 优先覆盖 priority_target_classes 中的落后类别（若某类召回明显落后，至少一半候选瞄准该类）。\n"
        "- 充分利用 generalizable_signal_cards（已通过无标训练集频次验证的泛化线索）与 structural_profile_by_class。\n"
        "- 严禁使用 overfit_warning_terms 中的验证集特有个体词/事件词；严禁按样本编号或整句查表。\n"
        "- 参考 existing_lf_manifest 避免与已有 LF 函数名冲突或逻辑重复。\n"
        "- 保持输出极简：summary <= 60 字，每条 rationale <= 40 字，不要输出冗余长篇分析。\n\n"
        f"{paradigm_guide}\n"
        f"{_ast_rules_block()}\n\n"
        "严格返回以下 JSON（不要添加额外顶层字段，不要 Markdown 围栏）：\n"
        '{"summary":"本轮瞄准的残差子簇与范式策略","candidates":[{"target":"lf_new_name","paradigm":"pattern|lexicon_balance|structural","rationale":"瞄准的类别与核心泛化模式","code":"def lf_new_name(text):\\n    return -1\\n"}]}'
    )

    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": json.dumps(synthesizer_payload, ensure_ascii=False)},
    ]
    if error is not None:
        messages.extend([
            {"role": "assistant", "content": previous_response or "(空回复)"},
            {
                "role": "user",
                "content": f"上次回复未通过校验：\n{error}\n请修正后严格按 JSON 契约重新返回完整候选。",
            },
        ])

    reply = ask(messages, json_mode=True)
    if on_response is not None:
        on_response(reply)
    parsed = _parse_json_reply(reply)
    return _validate_synthesizer_reply(parsed, reply, max_candidates)


def _validate_surgeon_reply(parsed, raw_reply, allowed_targets):
    if not isinstance(parsed, dict):
        raise SpecialistResponseError("顶层必须是 JSON 对象", raw_reply, parsed)
    summary = parsed.get("summary")
    candidates = parsed.get("candidates")
    if not isinstance(summary, str) or not summary.strip():
        raise SpecialistResponseError("summary 必须是非空字符串", raw_reply, parsed)
    if not isinstance(candidates, list) or not candidates:
        raise SpecialistResponseError("candidates 必须是非空数组", raw_reply, parsed)
    allowed = set(allowed_targets)
    out = []
    for i, item in enumerate(candidates):
        if not isinstance(item, dict):
            raise SpecialistResponseError(f"candidates[{i}] 必须是对象", raw_reply, parsed)
        action = item.get("action")
        target = item.get("target")
        code = item.get("code", "")
        rationale = item.get("rationale") or item.get("reason") or ""
        if action not in {"modify", "delete"}:
            raise SpecialistResponseError(f"candidates[{i}].action 必须为 modify 或 delete", raw_reply, parsed)
        if not isinstance(target, str) or target not in allowed:
            raise SpecialistResponseError(
                f"candidates[{i}].target={target!r} 必须属于本轮问题 LF 清单 {sorted(allowed)}",
                raw_reply,
                parsed,
            )
        if action == "modify" and (not isinstance(code, str) or not code.strip()):
            raise SpecialistResponseError(f"candidates[{i}] 为 modify 时必须提供非空 code", raw_reply, parsed)
        out.append({
            "source_agent": "PrecisionSurgeon",
            "action": action,
            "target": target,
            "paradigm": "surgery",
            "rationale": str(rationale).strip() or "外科精修问题规则",
            "code": "" if action == "delete" else strip_code_fence(code),
        })
    return summary.strip(), out


def run_precision_surgeon(
    surgeon_payload,
    *,
    task_module,
    ask,
    on_response=None,
    previous_response=None,
    error=None,
):
    """Agent B：只看 Top-K 问题 LF 源码与专属错例/冲突的边界外科修复专家。"""
    allowed_targets = [c["lf_name"] for c in surgeon_payload["problematic_lfs"]]
    instructions = (
        f"你是 ResCo-LF 多智能体框架中的【Precision Surgeon（边界外科修复专家）】，任务数据集为 {task_module.DATASET}。\n"
        f"任务：{task_module.TASK_DESCRIPTION}\n"
        f"标签：{task_module.LABEL_DESCRIPTION}。\n\n"
        "你的职责：仅针对 problematic_lfs 中列出的问题 LF（已提供其源码、留一删除收益 delete_delta_q、专属错例与训练集冲突对），"
        "逐一给出外科操作建议（modify 或 delete）：\n"
        "- 若某 LF 的 delete_delta_q > 0（删掉它反而立刻涨分）且难以通过简单边界修复，直接提出 action='delete'（code 为空字符串 \"\"）；\n"
        "  （注意：你也可对同一目标同时给出 1 个 modify 候选和 1 个 delete 候选，下游本地编译器会自动选最优者！）\n"
        "- 若某 LF 有核心覆盖价值但存在清晰误伤/冲突，给出 action='modify'：补充通用否定/转折/语境守卫，收紧过宽触发条件，且必须产生真实逻辑改动。\n"
        "- 【严禁过拟合验证集】：严禁把某条错例中的孤立专有名词、随机日常词或整句片段硬编码进白名单/黑名单！所有排除条件必须是跨样本可泛化的语义/语法模式。\n"
        "- 保持输出极简：summary <= 50 字，每条 rationale <= 40 字。\n\n"
        f"{_ast_rules_block()}\n\n"
        "严格返回以下 JSON（不要添加额外顶层字段，不要 Markdown 围栏）：\n"
        '{"summary":"本轮外科修复要点","candidates":[{"action":"modify","target":"lf_existing","rationale":"如何收紧边界或为何删除","code":"def lf_existing(text):\\n    return -1\\n"}]}'
    )

    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": json.dumps(surgeon_payload, ensure_ascii=False)},
    ]
    if error is not None:
        messages.extend([
            {"role": "assistant", "content": previous_response or "(空回复)"},
            {
                "role": "user",
                "content": f"上次外科修复回复未通过校验：\n{error}\n请修正后严格按 JSON 契约重新返回。",
            },
        ])

    reply = ask(messages, json_mode=True)
    if on_response is not None:
        on_response(reply)
    parsed = _parse_json_reply(reply)
    return _validate_surgeon_reply(parsed, reply, allowed_targets)


def run_joint_agent(
    synthesizer_payload,
    surgeon_payload,
    *,
    task_module,
    ask,
    max_candidates=6,
    enable_multi_paradigm=True,
    on_response=None,
    previous_response=None,
    error=None,
):
    """消融变体（--no-specialists）：单个联合 Agent 同时生成 add/modify/delete 混合候选池。"""
    paradigm_note = (
        "允许使用 pattern、lexicon_balance（长文本净极性/转折窗口评分）、structural（跨事件文体结构）三种范式。"
        if enable_multi_paradigm
        else "仅使用关键词/正则 pattern 范式。"
    )
    instructions = (
        f"你是单智能体混合候选生成器（JointAgent 消融变体），任务数据集为 {task_module.DATASET}。\n"
        f"任务：{task_module.TASK_DESCRIPTION}\n"
        f"标签：{task_module.LABEL_DESCRIPTION}。\n"
        f"请结合残差证据与问题 LF 诊断，一次提出 3 至 {max_candidates} 条混合候选操作（add/modify/delete），供下游编译器筛选。\n"
        f"{paradigm_note}\n"
        "禁止使用 overfit_warning_terms 或硬编码单条验证样本片段；delete 操作 code 必须为空字符串。\n"
        f"{_ast_rules_block()}\n"
        '严格返回 JSON：{"summary":"...","candidates":[{"action":"add|modify|delete","target":"lf_name","paradigm":"pattern|lexicon_balance|structural|surgery","rationale":"...","code":"def ..."}]}'
    )
    payload = {
        "residual_evidence": synthesizer_payload,
        "problematic_lfs": surgeon_payload["problematic_lfs"],
    }
    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    if error is not None:
        messages.extend([
            {"role": "assistant", "content": previous_response or "(空回复)"},
            {"role": "user", "content": f"上次回复校验失败：\n{error}\n请按 JSON 契约修正重发。"},
        ])

    reply = ask(messages, json_mode=True)
    if on_response is not None:
        on_response(reply)
    parsed = _parse_json_reply(reply)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("candidates"), list) or not parsed["candidates"]:
        raise SpecialistResponseError("JointAgent 回复缺少非空 candidates 数组", reply, parsed)
    out = []
    for i, item in enumerate(parsed["candidates"][:max_candidates]):
        action = item.get("action")
        target = item.get("target")
        if action not in {"add", "modify", "delete"} or not isinstance(target, str) or not target.strip():
            raise SpecialistResponseError(f"candidates[{i}] 缺少合法 action/target", reply, parsed)
        code = "" if action == "delete" else strip_code_fence(item.get("code", ""))
        if action != "delete" and not code:
            raise SpecialistResponseError(f"candidates[{i}] 为 {action} 时缺少 code", reply, parsed)
        out.append({
            "source_agent": "JointAgent",
            "action": action,
            "target": target.strip(),
            "paradigm": str(item.get("paradigm", "pattern")),
            "rationale": str(item.get("rationale") or item.get("reason") or "混合候选").strip(),
            "code": code,
        })
    return str(parsed.get("summary") or "联合混合提案").strip(), out


def run_micro_repair(
    repair_item,
    shared_header,
    *,
    task_module,
    ask,
    on_response=None,
):
    """极轻量单函数微修（<1500 Token）：仅修 1 条高潜力但因少量清晰错例落选的候选函数。"""
    instructions = (
        f"你是极轻量单函数边界精修器（MicroRepair），任务数据集为 {task_module.DATASET}。\n"
        f"任务：{task_module.TASK_DESCRIPTION}；标签：{task_module.LABEL_DESCRIPTION}。\n"
        "下面的候选 LF 在无标注训练集上新增覆盖很高，但因少量误伤未通过组合编译。\n"
        "请只修这 1 个函数：在不大幅牺牲正常召回的前提下，用【通用否定/转折/语境守卫或适度提高置信阈值】消除这些误伤。\n"
        "严禁针对单条样本硬编码孤立专有名词或整句！保持函数名完全不变。\n"
        f"{_ast_rules_block()}\n"
        '严格返回 JSON：{"rationale":"≤35字说明收紧了什么通用边界","code":"def ...\\n"}'
    )
    payload = {
        "shared_module_header": shared_header,
        "target": repair_item["target"],
        "action": repair_item["action"],
        "stats": repair_item["stats"],
        "current_candidate_code": repair_item["code"],
        "wrong_examples": repair_item["wrong_examples"],
    }
    reply = ask(
        [
            {"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        json_mode=True,
    )
    if on_response is not None:
        on_response(reply)
    parsed = _parse_json_reply(reply)
    code = strip_code_fence(parsed.get("code", ""))
    if not code:
        raise SpecialistResponseError("MicroRepair 返回空 code", reply, parsed)
    return {
        "source_agent": "MicroRepair",
        "action": repair_item["action"],
        "target": repair_item["target"],
        "paradigm": "micro_repair",
        "rationale": str(parsed.get("rationale") or "高潜力候选单函数边界微修").strip(),
        "code": code,
    }
