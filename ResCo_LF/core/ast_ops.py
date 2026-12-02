"""AST 安全校验、逐函数容错解析与混合操作（add/modify/delete）源码合并器。

100% 沿用 benchmark 系列的纯 Python LF 安全沙盒：
- 普通 def lf_name(text) 函数
- 禁止嵌套 def / class / global / nonlocal / 私有属性 / 跨 LF 调用 / 文件网络 I/O
- 函数内仅允许导入 re 或 string
- 不修改模块级共享 import、常量或辅助函数，保持已有 LF 相对顺序
- 删除后至少保留 3 个 LF
"""

import ast
import copy
import keyword
import symtable

import numpy as np


BANNED_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "breakpoint",
    "LFS",
}


def strip_code_fence(code):
    text = (code or "").strip()
    if text.startswith("```") and text.endswith("```"):
        parts = text.split("\n", 1)
        if len(parts) == 2:
            text = parts[1].rsplit("```", 1)[0].strip()
    return (text + "\n") if text else ""


def without_docstrings(node):
    node = copy.deepcopy(node)
    for part in ast.walk(node):
        if isinstance(part, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if part.body and isinstance(part.body[0], ast.Expr):
                value = part.body[0].value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    part.body.pop(0)
    return ast.dump(node, include_attributes=False)


def read_lfs_ast(code):
    """解析 lfs.py，返回 (lf_names, functions_by_name, shared_ast_dump)。"""
    tree = ast.parse(code)
    assignments = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "LFS" for target in node.targets)
    ]
    if len(assignments) != 1:
        raise ValueError("lfs.py 必须且只能有一条 LFS = [...] 赋值")
    assignment = assignments[0]
    if len(assignment.targets) != 1 or not isinstance(assignment.value, ast.List):
        raise ValueError("LFS 必须直接写成普通函数名列表")
    if not all(isinstance(item, ast.Name) for item in assignment.value.elts):
        raise ValueError("LFS 中只能放函数名")
    names = [item.id for item in assignment.value.elts]
    if len(names) != len(set(names)) or len(names) < 3:
        raise ValueError("LFS 至少包含 3 个不同的 LF")
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    functions = {node.name: node for node in definitions}
    if len(functions) != len(definitions):
        raise ValueError("不允许重复定义同名函数")
    if any(name not in functions for name in names):
        raise ValueError("LFS 中每个名称都必须对应本文件里的普通函数")
    shared = ast.Module(
        body=[
            node
            for node in tree.body
            if node is not assignment and not (isinstance(node, ast.FunctionDef) and node.name in names)
        ],
        type_ignores=[],
    )
    return names, functions, without_docstrings(shared)


def collect_function_errors(function, lf_names):
    """与 benchmark 完全一致的单函数 AST 安全校验。"""
    errors = []

    def add(message):
        if message not in errors:
            errors.append(message)

    arguments = function.args
    if (
        function.decorator_list
        or function.returns is not None
        or arguments.posonlyargs
        or len(arguments.args) != 1
        or arguments.args[0].arg != "text"
        or arguments.args[0].annotation is not None
        or arguments.vararg
        or arguments.kwarg
        or arguments.kwonlyargs
        or arguments.defaults
    ):
        add(f"{function.name} 必须是普通的 def {function.name}(text) 函数")

    for node in ast.walk(function):
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.ClassDef)):
            add(f"{function.name} 只允许局部的文本规则")
        if isinstance(node, ast.FunctionDef) and node is not function:
            add(f"{function.name} 不使用嵌套函数，请直接写文本规则")
        if isinstance(node, ast.Name) and (node.id in BANNED_NAMES or node.id in lf_names):
            add(f"{function.name} 不得访问 {node.id}，LF 必须独立判断正文")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            add(f"{function.name} 不得访问私有属性")
        if isinstance(node, ast.Import):
            if any(alias.name not in {"re", "string"} for alias in node.names):
                add(f"{function.name} 内只允许导入 re 或 string 进行文本处理")
        if isinstance(node, ast.ImportFrom) and (node.level or node.module not in {"re", "string"}):
            add(f"{function.name} 内只允许导入 re 或 string 进行文本处理")
    return errors


def validate_single_candidate(current_code, action, target, func_code=None):
    """逐个校验单个原子候选操作（add/modify/delete），返回 (normalized_code, error_msg)。

    优势：当 Specialist 一次提出多个候选函数而其中 1 个有语法/AST 小错时，
    其余合法函数不会被连坐抛弃，大幅节省修复重试 Token。
    """
    existing_names, existing_funcs, _ = read_lfs_ast(current_code)
    existing_set = set(existing_names)

    if not isinstance(target, str) or not target.isidentifier() or keyword.iskeyword(target):
        return None, f"非法函数名：{target!r}"
    if action not in {"add", "modify", "delete"}:
        return None, f"不支持的操作类型：{action!r}"

    if action == "delete":
        if target not in existing_set:
            return None, f"delete 目标 {target} 不在当前 LF 列表中"
        if len(existing_names) - 1 < 3:
            return None, f"当前仅 {len(existing_names)} 个 LF，删除 {target} 后不足 3 个"
        return "", None

    if action == "add":
        if target in existing_set:
            return None, f"add 目标 {target} 已存在于当前 LF 列表中"
        symbols = symtable.symtable(current_code, "lfs.py", "exec")
        bound = {
            symbol.get_name()
            for symbol in symbols.get_symbols()
            if symbol.is_assigned() or symbol.is_imported()
        }
        if target in bound:
            return None, f"新增 LF {target} 与已有模块符号冲突"
    elif action == "modify":
        if target not in existing_set:
            return None, f"modify 目标 {target} 不在当前 LF 列表中"

    cleaned = strip_code_fence(func_code)
    if not cleaned:
        return None, f"{action} 操作 {target} 缺少函数代码"
    try:
        tree = ast.parse(cleaned)
    except SyntaxError as err:
        return None, f"{target} 语法错误：{err}"

    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None, f"{target} 代码块必须且只能包含单个 def {target}(text) 函数定义"
    func_node = tree.body[0]
    if func_node.name != target:
        return None, f"函数定义名 {func_node.name} 与目标名 {target} 不一致"

    check_names = existing_set | {target}
    errors = collect_function_errors(func_node, check_names)
    if errors:
        return None, "；".join(errors)

    if action == "modify":
        if without_docstrings(existing_funcs[target]) == without_docstrings(func_node):
            return None, f"{target} 相比当前版本没有实际逻辑改动"

    segment = ast.get_source_segment(cleaned, func_node)
    if not segment:
        return None, f"无法提取 {target} 函数源码片段"
    return segment.strip() + "\n", None


def apply_mixed_operations(current_code, operations):
    """将任意混合原子操作列表（add / modify / delete）安全合并回 current_code。

    operations 每项为 dict: {"action": "add"|"modify"|"delete", "target": str, "code": str}
    """
    if not operations:
        raise ValueError("待合并的操作列表不能为空")

    names, functions, _ = read_lfs_ast(current_code)
    existing_set = set(names)
    seen_targets = set()

    adds = []
    modifies = {}
    deletes = set()

    symbols = symtable.symtable(current_code, "lfs.py", "exec")
    bound = {
        symbol.get_name()
        for symbol in symbols.get_symbols()
        if symbol.is_assigned() or symbol.is_imported()
    }

    for op in operations:
        action = op["action"]
        target = op["target"]
        if target in seen_targets:
            raise ValueError(f"同一目标 {target} 在一次合并中出现重复操作")
        seen_targets.add(target)

        if action == "add":
            if target in existing_set or target in bound:
                raise ValueError(f"新增 LF 与已有符号冲突：{target}")
            cleaned, err = validate_single_candidate(current_code, "add", target, op.get("code", ""))
            if err:
                raise ValueError(err)
            adds.append((target, cleaned.strip()))
        elif action == "modify":
            if target not in existing_set:
                raise ValueError(f"修改目标不存在：{target}")
            cleaned, err = validate_single_candidate(current_code, "modify", target, op.get("code", ""))
            if err:
                raise ValueError(err)
            modifies[target] = cleaned.strip()
        elif action == "delete":
            if target not in existing_set:
                raise ValueError(f"删除目标不存在：{target}")
            deletes.add(target)
        else:
            raise ValueError(f"不支持的 LF 操作：{action}")

    new_names = [name for name in names if name not in deletes] + [target for target, _ in adds]
    if len(new_names) < 3:
        raise ValueError("删除后必须至少保留 3 个 LF")

    # 校验新增/修改函数不引用新集合中任何其他 LF 名称
    new_name_set = set(new_names)
    for target, src in [*adds, *modifies.items()]:
        fn = ast.parse(src).body[0]
        errs = collect_function_errors(fn, new_name_set)
        if errs:
            raise ValueError("；".join(errs))

    original = current_code.encode("utf-8")
    offsets = [0] + [index + 1 for index, byte in enumerate(original) if byte == 10]
    edits = []

    def replace_node(node, text):
        start = offsets[node.lineno - 1] + node.col_offset
        end = offsets[node.end_lineno - 1] + node.end_col_offset
        edits.append((start, end, text.encode("utf-8")))

    for target, src in modifies.items():
        replace_node(functions[target], src)
    for target in deletes:
        replace_node(functions[target], "")

    if adds or deletes:
        assignment = next(
            node
            for node in ast.parse(current_code).body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "LFS" for t in node.targets)
        )
        replace_node(assignment.value, "[" + ", ".join(new_names) + "]")
        if adds:
            added_block = "\n\n".join(src for _, src in adds)
            position = offsets[assignment.lineno - 1]
            edits.append((position, position, ("\n\n" + added_block + "\n\n").encode("utf-8")))

    for start, end, replacement in sorted(edits, reverse=True):
        original = original[:start] + replacement + original[end:]
    return original.decode("utf-8")


def validate_changes(old_code, new_code, max_changes):
    """按函数 AST 统计增删改，校验与 benchmark 100% 一致的安全和顺序约束。"""
    if max_changes < 1:
        raise ValueError("LF 改动上限至少为 1")
    old_names, old_functions, old_shared = read_lfs_ast(old_code)
    new_names, new_functions, new_shared = read_lfs_ast(new_code)
    if old_shared != new_shared:
        raise ValueError("不能修改模块级 import、常量或辅助函数；请把新规则写在目标 LF 内")
    remaining_old = [name for name in old_names if name in new_names]
    remaining_new = [name for name in new_names if name in old_names]
    if remaining_old != remaining_new:
        raise ValueError("请保持已有 LF 在 LFS 中的相对顺序")

    new_name_set = set(new_names)
    errors = []
    for name in new_names:
        for msg in collect_function_errors(new_functions[name], new_name_set):
            if msg not in errors:
                errors.append(msg)
    if errors:
        raise ValueError("\n".join(errors))

    changes = []
    for name in old_names:
        if name not in new_names:
            changes.append({"action": "delete", "target": name})
        elif without_docstrings(old_functions[name]) != without_docstrings(new_functions[name]):
            changes.append({"action": "modify", "target": name})
    changes.extend({"action": "add", "target": name} for name in new_names if name not in old_names)
    if not 1 <= len(changes) <= max_changes:
        raise ValueError(f"实际 LF 操作数为 {len(changes)}，必须在 1 至 {max_changes} 之间")
    return changes


def extract_shared_header_summary(current_code):
    """提取模块级共享导入/常量/辅助函数的极简说明（避免发送完整 lfs.py）。"""
    names, _, _ = read_lfs_ast(current_code)
    name_set = set(names)
    tree = ast.parse(current_code)
    kept_lines = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "LFS" for t in node.targets
        ):
            continue
        if isinstance(node, ast.FunctionDef) and node.name in name_set:
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        seg = ast.get_source_segment(current_code, node)
        if seg:
            kept_lines.append(seg.strip())
    return "\n".join(kept_lines) if kept_lines else "ABSTAIN = -1"


def extract_function_sources(current_code, targets):
    """精准切片：仅提取指定目标 LF 的源码。"""
    _, functions, _ = read_lfs_ast(current_code)
    result = {}
    for target in targets:
        if target in functions:
            result[target] = ast.get_source_segment(current_code, functions[target])
    return result


def extract_lf_manifest(current_code, lf_quality, L_valid, class_titles):
    """生成超紧凑的已有 LF 清单（供 Coverage Synthesizer 避免重复，节省 80%+ 代码 Token）。"""
    names, functions, _ = read_lfs_ast(current_code)
    quality_map = {item["lf_name"]: item for item in lf_quality}
    manifest = []
    for idx, name in enumerate(names):
        fn = functions[name]
        doc = ast.get_docstring(fn) or ""
        first_line = doc.splitlines()[0].strip()[:90] if doc else ""
        col = L_valid[:, idx]
        voted = col[col != -1]
        if len(voted) > 0:
            vals, cnts = np.unique(voted, return_counts=True)
            vote_dist = {f"{int(v)}:{class_titles[int(v)]}": int(c) for v, c in zip(vals, cnts)}
        else:
            vote_dist = {}
        q = quality_map.get(name, {})
        entry = {
            "name": name,
            "valid_votes": q.get("valid_votes", 0),
            "valid_acc": round(q["valid_accuracy"], 3) if q.get("valid_accuracy") is not None else None,
            "train_cov": round(q.get("train_coverage", 0.0), 4),
            "train_conflict": round(q.get("train_conflict_rate", 0.0), 4),
            "valid_vote_classes": vote_dist,
        }
        if first_line:
            entry["note"] = first_line
        manifest.append(entry)
    return manifest
