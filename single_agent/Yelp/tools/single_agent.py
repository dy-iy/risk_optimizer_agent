"""单智能体（Single-Agent）消融变体：单次 LLM 调用同时完成诊断决策与目标 LF 代码生成。"""

import json
import keyword


if __package__:
    from .task import DATASET, LABEL_DESCRIPTION, TASK_DESCRIPTION
else:
    from task import DATASET, LABEL_DESCRIPTION, TASK_DESCRIPTION


class SingleAgentResponseError(ValueError):
    """回复是合法 JSON，但不满足 Single-Agent 输出契约；保留原文用于诊断和修复。"""

    def __init__(self, message, raw_response, parsed_response):
        super().__init__(message)
        self.raw_response = raw_response
        self.parsed_response = parsed_response


def _strip_code_fence(code):
    text = code.strip()
    if text.startswith("```") and text.endswith("```"):
        parts = text.split("\n", 1)
        if len(parts) == 2:
            text = parts[1].rsplit("```", 1)[0].strip()
    return (text + "\n") if text else ""


def validate_single_agent_proposal(proposal, feedback, max_changes):
    """集中校验 Single-Agent 的输出契约、操作预算和目标合法性。"""
    if not isinstance(proposal, dict):
        raise ValueError(f"$: 顶层必须是对象，实际为 {type(proposal).__name__}")
    expected_top = {"action", "summary", "operations", "functions_code"}
    if set(proposal) != expected_top:
        raise ValueError(
            f"$: 缺少字段 {sorted(expected_top - set(proposal))}；多余字段 {sorted(set(proposal) - expected_top)}"
        )
    action = proposal["action"]
    if not isinstance(action, str) or action not in {"add", "modify", "delete"}:
        raise ValueError(f"action={action!r}: 必须为 add、modify 或 delete")
    if not isinstance(proposal["summary"], str) or not proposal["summary"].strip():
        raise ValueError(f"summary={proposal['summary']!r}: 必须是非空字符串")

    operations = proposal["operations"]
    if not isinstance(operations, list):
        raise ValueError(f"operations: 必须是数组，实际为 {type(operations).__name__}")
    if not 1 <= len(operations) <= max_changes:
        raise ValueError(f"operations: 提出了 {len(operations)} 项操作，必须为 1 至 {max_changes} 项")

    existing = set(feedback["lf_names"])
    targets = set()
    for index, operation in enumerate(operations):
        path = f"operations[{index}]"
        if not isinstance(operation, dict):
            raise ValueError(f"{path}: 必须是对象，实际为 {type(operation).__name__}")
        expected_op = {"target", "reason"}
        if set(operation) != expected_op:
            raise ValueError(
                f"{path}: 缺少字段 {sorted(expected_op - set(operation))}；多余字段 {sorted(set(operation) - expected_op)}"
            )
        target = operation["target"]
        if not isinstance(target, str) or not target.isidentifier() or keyword.iskeyword(target):
            raise ValueError(f"{path}.target={target!r}: 必须是有效的 Python 函数名，不能使用关键字")
        if target in targets:
            raise ValueError(f"{path}.target={target!r}: 与前面的操作目标重复")
        targets.add(target)
        if action == "add" and target in existing:
            raise ValueError(f"{path}.target={target!r}: 已在当前 LF 列表中，add 必须使用新函数名")
        if action != "add" and target not in existing:
            raise ValueError(f"{path}.target={target!r}: 不在当前 LF 列表中，{action} 必须指向已有 LF")
        reason = operation.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{path}.reason={reason!r}: 必须是非空字符串")

    if action == "delete" and len(existing) - len(operations) < 3:
        raise ValueError(f"operations: 当前有 {len(existing)} 个 LF，删除 {len(operations)} 个后不足 3 个")

    raw_code = proposal["functions_code"]
    if not isinstance(raw_code, str):
        raise ValueError(f"functions_code: 必须是字符串，实际为 {type(raw_code).__name__}")
    cleaned_code = _strip_code_fence(raw_code)
    if action == "delete":
        if cleaned_code:
            raise ValueError("functions_code: 当 action 为 delete 时必须为空字符串 \"\"，删除由本地程序执行")
    else:
        if not cleaned_code:
            raise ValueError(f"functions_code: 当 action 为 {action} 时不能为空，必须输出全部目标 LF 函数定义")

    return {
        "action": action,
        "summary": proposal["summary"].strip(),
        "operations": [{"target": item["target"], "reason": item["reason"].strip()} for item in operations],
        "functions_code": cleaned_code,
    }


def propose_and_patch(feedback, max_changes, ask, low_coverage_threshold=0.8, on_response=None, *,
                      previous_response=None, error=None):
    """单次 LLM 调用同时决策编辑操作并直接生成目标 LF 函数代码；修复时附上原回复与具体错误。"""
    if max_changes < 1:
        raise ValueError("LF 改动上限至少为 1")
    if not 0 <= low_coverage_threshold <= 1:
        raise ValueError("低覆盖率阈值必须在 0 到 1 之间")

    train_coverage = feedback["train_statistics"]["lf_coverage"]
    valid_coverage = feedback["valid_metrics"]["lf_coverage"]
    is_low_coverage = min(train_coverage, valid_coverage) < low_coverage_threshold
    context = {
        "train_lf_coverage": train_coverage,
        "valid_lf_coverage": valid_coverage,
        "low_coverage_threshold": low_coverage_threshold,
        "is_low_coverage": is_low_coverage,
        "optimization_goal": "increase_coverage" if is_low_coverage else "improve_lf_quality",
        "max_changes": max_changes,
    }

    instructions = f"""你是一个单智能体规则优化器，负责在一次回复中直接根据开发反馈优化 {DATASET} 弱监督 LF：同时决定本轮操作并直接输出目标 LF 的 Python 代码。
任务：{TASK_DESCRIPTION}
验证指标、样例预测及错例分组来自简单投票（simple_vote）；并列最多票或全部弃权时预测为 -1。
标签：{LABEL_DESCRIPTION}。完整固定验证集用于开发反馈；训练样例没有金标，不得把猜测当作已确认标签，也不得使用测试信息。
feedback.lf_code 是当前完整 lfs.py 源码；lf_names 是完整 LF 名单；样例 votes 仅列非弃权票，未列出的 LF 均视为 -1，全部弃权时 votes 为 {{}}。
coverage_context 已由程序计算，包含本轮覆盖目标、阈值和操作上限；按该目标优化，不要在输出中重复生成这些字段。
从 add（新增独立模式）、modify（修正或扩展已有模式）、delete（移除有害或冗余规则）中选择本轮唯一 action。
低覆盖时优先增加正确覆盖，不预设必须新增；若应先删除有害规则，在 summary 说明优先安排，删除本身不会增加覆盖。
如果 feedback 含 rejected_candidates，说明这些修改未通过弱标签净收益门槛，未应用到当前 LF；请勿原样重复，改用不同思路。
operations 只列本轮实际执行的 1 至 {max_changes} 项操作，全部采用顶层 action；删除后至少保留 3 个 LF。每项只需 target 函数名与 reason。
代码生成要求（写入 functions_code 字符串）：
- 当 action 为 delete 时，functions_code 必须为空字符串 ""，删除将由本地程序完成。
- 当 action 为 add 或 modify 时，functions_code 只包含 operations 指定的目标函数定义（按顺序连写），函数名必须与 operations 中的 target 完全一致，不能遗漏、重复或增加其他函数。
- 每个 LF 必须是普通 def lf_name(text) 函数，仅根据输入文本正文返回整数标签，未命中时返回 ABSTAIN；规则须可复用，不得按样本编号或整条文本查表。
- 不输出整个 lfs.py、LFS 列表、模块级 import、共享常量或辅助函数（程序会在本地合并函数并维护 LFS）；可直接复用 lf_code 中已有的模块级导入、共享常量和辅助函数但不得修改它们。
- LF 内禁止定义嵌套函数（def）或类，如需局部工具只允许导入 re 或 string，不得调用其他 LF、访问私有属性（以 _ 开头）、修改全局状态或读写文件/网络/环境变量。
- modify 时每个目标 LF 都必须有实际逻辑改动（仅改注释或格式视为无效）。
只返回以下结构的 JSON，不添加其他字段，不要输出 Markdown 代码围栏：
{{"action":"modify", "summary":"本轮优先解决的缺口、选择该操作的原因及主要误标风险", "operations":[{{"target":"lf_example", "reason":"为什么执行该操作及改进思路"}}], "functions_code":"def lf_example(text):\\n    return ABSTAIN\\n"}}
"""
    instructions += (
        "JSON 字符串中的反斜杠与换行必须合法转义，尤其是 Python 代码与正则表达式中的反斜杠："
        r"换行写成 \n，\d、\s、\b 在 JSON 源文本中应双写（在正则 r\"...\" 中对应写成 \\d、\\s、\\b）。"
    )

    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": json.dumps({"coverage_context": context, "feedback": feedback}, ensure_ascii=False)},
    ]
    if error is not None:
        messages.extend([
            {"role": "assistant", "content": previous_response},
            {"role": "user", "content": (
                f"上次回复未通过校验或候选运行失败：\n{error}\n"
                "请依据原始开发反馈与当前代码直接修正，返回完整 JSON。"
                "仍须遵守原操作预算、覆盖目标、AST 安全约束与输出契约，不要输出额外解释。"
            )},
        ])

    reply = ask(messages, json_mode=True)
    if on_response is not None:
        on_response(reply)
    parsed = json.loads(reply)
    try:
        return validate_single_agent_proposal(parsed, feedback, max_changes), reply
    except ValueError as validation_error:
        raise SingleAgentResponseError(str(validation_error), reply, parsed) from validation_error
