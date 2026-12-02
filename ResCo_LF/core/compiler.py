"""创新 3：零 Token 抗过拟合实证子集编译器（Empirical Subset Compiler）。

严格只使用 valid（有标）与 train（无金标），绝不触碰 test 集：
1. 原子级增量执行：只运行新/改的单条函数，复用父版本投票矩阵，毫秒级完成
2. 抗过拟合双轨稳定性评分：
   - 分层 K-fold 验证净收益下界 μ_fold(Q) - β * σ_fold(Q)
   - 无标注训练集冲突惩罚 - γ * Conflict(D_u)
   - 原子级训练集泛化频次门控（拦截只在 valid 命中而 train 几乎零命中的过拟合规则）
3. 确定性贪心子模组合编译 + 留一法后剪枝（支持同轮 add+modify+delete 混合最优组装）
4. 高潜力微伤候选识别（仅在必要时把单函数 + 少量错例送去做微型精修）
"""

from fractions import Fraction
import random
from types import ModuleType

import numpy as np

from .ast_ops import apply_mixed_operations, validate_single_candidate
from .distiller import _compress_text


def _exec_single_lf(current_code, action, target, func_code, valid_rows, train_rows, valid_votes):
    """在内存模块中仅执行单个新增/修改 LF，返回 (col_valid, col_train)。"""
    single_source = apply_mixed_operations(
        current_code,
        [{"action": action, "target": target, "code": func_code}],
    )
    module = ModuleType("resco_probe_single")
    module.__file__ = "<resco_candidate>"
    exec(compile(single_source, "<resco_candidate>", "exec"), module.__dict__)
    fn = getattr(module, target, None)
    if not callable(fn):
        raise ValueError(f"未能加载目标函数 {target}")

    def run_rows(rows):
        out = np.empty(len(rows), dtype=int)
        for i, row in enumerate(rows):
            v = fn(row["text"])
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v not in valid_votes:
                raise ValueError(f"LF {target} 返回无效值 {v!r}，只允许 {valid_votes}")
            out[i] = int(v)
        return out

    return run_rows(valid_rows), run_rows(train_rows)


def _stratified_k_folds(gold, cardinality, n_folds=5, seed=42):
    """固定种子的分层 K 折划分（严格在 valid 内部）。"""
    rng = random.Random(seed)
    min_class_count = min(int((gold == c).sum()) for c in range(cardinality))
    k = max(2, min(n_folds, min_class_count))
    folds = [[] for _ in range(k)]
    for c in range(cardinality):
        idxs = np.flatnonzero(gold == c).tolist()
        rng.shuffle(idxs)
        for pos, idx in enumerate(idxs):
            folds[pos % k].append(idx)
    return [np.asarray(sorted(f), dtype=int) for f in folds]


def _conflict_rate(L, cardinality):
    if L.shape[1] == 0 or L.shape[0] == 0:
        return 0.0
    return float((sum((L == c).any(axis=1).astype(int) for c in range(cardinality)) > 1).mean())


def _apply_atomic_to_matrices(L_v, L_t, names, cand):
    """在给定投票矩阵上应用单个已执行的原子候选，返回 (new_Lv, new_Lt, new_names)。"""
    action = cand["action"]
    target = cand["target"]
    if action == "add":
        return (
            np.hstack([L_v, cand["col_valid"][:, None]]),
            np.hstack([L_t, cand["col_train"][:, None]]),
            [*names, target],
        )
    if action == "modify":
        idx = names.index(target)
        new_v = L_v.copy()
        new_t = L_t.copy()
        new_v[:, idx] = cand["col_valid"]
        new_t[:, idx] = cand["col_train"]
        return new_v, new_t, list(names)
    if action == "delete":
        idx = names.index(target)
        keep = [i for i in range(len(names)) if i != idx]
        return L_v[:, keep], L_t[:, keep], [n for i, n in enumerate(names) if i != idx]
    raise ValueError(f"不支持的操作：{action}")


class StabilityScorer:
    """抗过拟合双轨评分器：分层 K-fold 稳定性下界 + 无标训练集冲突正则。"""

    def __init__(
        self,
        valid_gold,
        *,
        cardinality,
        simple_vote_fn,
        evaluate_fn,
        quality_fn,
        enable_overfit_guard=True,
        beta_std=0.25,
        gamma_conflict=0.05,
        n_folds=5,
        seed=42,
    ):
        self.valid_gold = valid_gold
        self.cardinality = cardinality
        self.simple_vote_fn = simple_vote_fn
        self.evaluate_fn = evaluate_fn
        self.quality_fn = quality_fn
        self.enable_overfit_guard = enable_overfit_guard
        self.beta_std = beta_std if enable_overfit_guard else 0.0
        self.gamma_conflict = gamma_conflict if enable_overfit_guard else 0.0
        self.folds = _stratified_k_folds(valid_gold, cardinality, n_folds=n_folds, seed=seed)

    def score(self, L_valid, L_train):
        preds_v, _ = self.simple_vote_fn(L_valid)
        metrics_v = self.evaluate_fn(self.valid_gold, preds_v, "simple_vote")
        q_exact = self.quality_fn(metrics_v["confusion"])
        q_float = float(q_exact)
        t_conf = _conflict_rate(L_train, self.cardinality)

        if not self.enable_overfit_guard:
            return {
                "q_exact": q_exact,
                "q_float": q_float,
                "fold_mean": q_float,
                "fold_std": 0.0,
                "train_conflict": t_conf,
                "objective": q_float,
                "preds_valid": preds_v,
                "metrics_valid": metrics_v,
            }

        fold_qs = []
        for f_idx in self.folds:
            fm = self.evaluate_fn(self.valid_gold[f_idx], preds_v[f_idx], "simple_vote")
            fold_qs.append(float(self.quality_fn(fm["confusion"])))
        fold_mean = float(np.mean(fold_qs))
        fold_std = float(np.std(fold_qs))
        # 全局准确 Q 与折内稳健下界结合，既忠于验收公式又惩罚跨折剧烈抖动（过拟合小样本）
        objective = 0.5 * q_float + 0.5 * fold_mean - self.beta_std * fold_std - self.gamma_conflict * t_conf
        return {
            "q_exact": q_exact,
            "q_float": q_float,
            "fold_mean": fold_mean,
            "fold_std": fold_std,
            "train_conflict": t_conf,
            "objective": objective,
            "preds_valid": preds_v,
            "metrics_valid": metrics_v,
        }


def evaluate_candidate_pool(
    current_result,
    current_code,
    raw_candidates,
    *,
    task_module,
    simple_vote_fn,
    evaluate_fn,
    quality_fn,
    enable_overfit_guard=True,
    seed=42,
):
    """对候选池中的每个原子候选执行 AST 校验 + 增量本地试跑 + 原子级过拟合审计。"""
    sv = current_result["aggregators"]["simple_vote"]
    parent_names = list(sv["lf_names"])
    valid_rows = sv["valid"]["rows"]
    train_rows = sv["train"]["rows"]
    L_valid_parent = np.asarray(sv["valid"]["L"], dtype=int)
    L_train_parent = np.asarray(sv["train"]["L"], dtype=int)
    valid_gold = np.asarray([task_module.label_id(row["label"]) for row in valid_rows], dtype=int)

    parent_train_uncov = np.all(L_train_parent == -1, axis=1)
    n_train = len(train_rows)
    n_valid = len(valid_rows)
    # 训练集最小泛化命中门槛（防止只在 valid 生效的硬编码过拟合规则）
    min_train_hits = max(2, min(8, int(round(0.0008 * n_train))))

    scorer = StabilityScorer(
        valid_gold,
        cardinality=task_module.CARDINALITY,
        simple_vote_fn=simple_vote_fn,
        evaluate_fn=evaluate_fn,
        quality_fn=quality_fn,
        enable_overfit_guard=enable_overfit_guard,
        seed=seed,
    )
    parent_score = scorer.score(L_valid_parent, L_train_parent)

    evaluated = []
    invalid_records = []
    seen_keys = set()

    valid_votes = getattr(task_module, "VALID_VOTES", (-1, *range(task_module.CARDINALITY)))
    for idx, raw in enumerate(raw_candidates):
        action = raw.get("action")
        target = raw.get("target")
        code = raw.get("code", "")
        source_agent = raw.get("source_agent", "unknown")
        rationale = raw.get("rationale") or raw.get("reason") or ""
        paradigm = raw.get("paradigm", "pattern")
        cid = f"{source_agent}:{action}:{target}:{idx}"

        # 同名同代码去重
        dedup_key = (action, target, code.strip())
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        norm_code, ast_err = validate_single_candidate(current_code, action, target, code)
        if ast_err:
            invalid_records.append({
                "candidate_id": cid,
                "source_agent": source_agent,
                "action": action,
                "target": target,
                "error": f"AST校验失败：{ast_err}",
            })
            continue

        if action == "delete":
            col_v = None
            col_t = None
        else:
            try:
                col_v, col_t = _exec_single_lf(
                    current_code,
                    action,
                    target,
                    norm_code,
                    valid_rows,
                    train_rows,
                    valid_votes,
                )
            except Exception as err:
                invalid_records.append({
                    "candidate_id": cid,
                    "source_agent": source_agent,
                    "action": action,
                    "target": target,
                    "error": f"试跑异常：{type(err).__name__}: {err}",
                })
                continue

        cand = {
            "candidate_id": cid,
            "source_agent": source_agent,
            "action": action,
            "target": target,
            "paradigm": paradigm,
            "rationale": rationale,
            "code": norm_code,
            "col_valid": col_v,
            "col_train": col_t,
        }

        # 原子级增益评估
        new_Lv, new_Lt, _ = _apply_atomic_to_matrices(L_valid_parent, L_train_parent, parent_names, cand)
        sc = scorer.score(new_Lv, new_Lt)
        atomic_delta_q = float(sc["q_exact"] - parent_score["q_exact"])
        atomic_delta_obj = float(sc["objective"] - parent_score["objective"])

        # 单函数命中统计与过拟合检测
        overfit_rejected = False
        overfit_reason = None
        valid_hits = 0
        valid_correct = 0
        valid_wrong = 0
        train_hits = 0
        train_new_cov_hits = 0
        wrong_indices = []

        if action != "delete":
            v_hit_mask = col_v != -1
            valid_hits = int(v_hit_mask.sum())
            valid_correct = int((v_hit_mask & (col_v == valid_gold)).sum())
            v_wrong_mask = v_hit_mask & (col_v != valid_gold)
            valid_wrong = int(v_wrong_mask.sum())
            wrong_indices = np.flatnonzero(v_wrong_mask).tolist()

            t_hit_mask = col_t != -1
            train_hits = int(t_hit_mask.sum())
            train_new_cov_hits = int((t_hit_mask & parent_train_uncov).sum())

            if enable_overfit_guard and action == "add":
                v_rate = valid_hits / max(1, n_valid)
                t_rate = train_hits / max(1, n_train)
                if valid_hits > 0 and train_hits < min_train_hits:
                    overfit_rejected = True
                    overfit_reason = f"训练集命中过少（train_hits={train_hits} < {min_train_hits}，疑似过拟合验证集）"
                elif valid_hits >= 3 and train_hits < 6 and v_rate > 0 and (t_rate / v_rate) < 0.15:
                    overfit_rejected = True
                    overfit_reason = (
                        f"跨集命中率断崖下跌（valid_rate={v_rate:.4f}, train_rate={t_rate:.4f}，疑似验证集专有词过拟合）"
                    )
                elif valid_hits == 0 and train_hits == 0:
                    overfit_rejected = True
                    overfit_reason = "在 valid 和 train 上均零命中（死规则）"

        cand.update({
            "atomic_delta_q": round(atomic_delta_q, 6),
            "atomic_delta_obj": round(atomic_delta_obj, 6),
            "valid_hits": valid_hits,
            "valid_correct": valid_correct,
            "valid_wrong": valid_wrong,
            "valid_precision": round(valid_correct / valid_hits, 4) if valid_hits > 0 else None,
            "train_hits": train_hits,
            "train_new_cov_hits": train_new_cov_hits,
            "overfit_rejected": overfit_rejected,
            "overfit_reason": overfit_reason,
            "wrong_indices": wrong_indices,
        })
        evaluated.append(cand)

    return {
        "scorer": scorer,
        "parent_score": parent_score,
        "parent_names": parent_names,
        "L_valid_parent": L_valid_parent,
        "L_train_parent": L_train_parent,
        "valid_rows": valid_rows,
        "valid_gold": valid_gold,
        "evaluated": evaluated,
        "invalid_records": invalid_records,
    }


def compile_optimal_subset(
    pool_ctx,
    current_code,
    *,
    task_module,
    max_lf_changes=5,
    enable_compiler=True,
    acceptance_epsilon=0.01,
    seed=42,
):
    """贪心子模组合编译 + 留一后剪枝，选出满足预算与安全约束的最优混合操作子集。"""
    scorer = pool_ctx["scorer"]
    parent_score = pool_ctx["parent_score"]
    parent_names = list(pool_ctx["parent_names"])
    L_v_parent = pool_ctx["L_valid_parent"]
    L_t_parent = pool_ctx["L_train_parent"]
    evaluated = pool_ctx["evaluated"]

    eligible = [c for c in evaluated if not c["overfit_rejected"]]

    # 消融模式（--no-compiler）：不做原子级贪心子集筛选，直接整包提交所有不冲突合法候选（最多 B 个）
    if not enable_compiler:
        selected = []
        used_targets = set()
        n_alive = len(parent_names)
        for cand in eligible:
            if cand["target"] in used_targets:
                continue
            if cand["action"] == "delete" and n_alive - 1 < 3:
                continue
            selected.append(cand)
            used_targets.add(cand["target"])
            if cand["action"] == "delete":
                n_alive -= 1
            elif cand["action"] == "add":
                n_alive += 1
            if len(selected) >= max_lf_changes:
                break
        work_v, work_t, work_names = L_v_parent, L_t_parent, list(parent_names)
        for cand in selected:
            work_v, work_t, work_names = _apply_atomic_to_matrices(work_v, work_t, work_names, cand)
        final_score = scorer.score(work_v, work_t) if selected else parent_score
        return _pack_compile_result(
            pool_ctx,
            current_code,
            selected,
            final_score,
            selection_trace=[{"mode": "no_compiler_bundle", "n_selected": len(selected)}],
            task_module=task_module,
            acceptance_epsilon=acceptance_epsilon,
            seed=seed,
        )

    # 正常 ResCo-LF 模式：确定性贪心子模组合编译
    work_v = L_v_parent
    work_t = L_t_parent
    work_names = list(parent_names)
    work_score = parent_score
    selected = []
    used_targets = set()
    trace = []

    for step in range(max_lf_changes):
        best_cand = None
        best_next = None
        best_gain = 1e-6  # 严格正边际增益门槛

        for cand in eligible:
            if cand["target"] in used_targets:
                continue
            if cand["action"] == "delete" and len(work_names) - 1 < 3:
                continue
            cand_v, cand_t, cand_names = _apply_atomic_to_matrices(work_v, work_t, work_names, cand)
            cand_score = scorer.score(cand_v, cand_t)
            gain_obj = cand_score["objective"] - work_score["objective"]
            gain_q = float(cand_score["q_exact"] - work_score["q_exact"])
            # 防止某个操作靠降低微小冲突拉高 obj 但实际拉低了真实 valid Q
            if gain_obj > best_gain and gain_q >= -1e-6:
                best_gain = gain_obj
                best_cand = cand
                best_next = (cand_v, cand_t, cand_names, cand_score, gain_q)

        if best_cand is None:
            break

        work_v, work_t, work_names, work_score, gain_q = best_next
        selected.append(best_cand)
        used_targets.add(best_cand["target"])
        trace.append({
            "step": step + 1,
            "event": "select",
            "candidate_id": best_cand["candidate_id"],
            "action": best_cand["action"],
            "target": best_cand["target"],
            "marginal_delta_obj": round(best_gain, 6),
            "marginal_delta_q": round(gain_q, 6),
            "cumulative_delta_q": round(float(work_score["q_exact"] - parent_score["q_exact"]), 6),
        })

    # 留一法后剪枝（Backward LOO Pruning）：剔除组合后变成搭便车或负贡献的项
    pruned = True
    while pruned and len(selected) > 1:
        pruned = False
        for i in range(len(selected)):
            trial = [c for j, c in enumerate(selected) if j != i]
            tv, tt, tn = L_v_parent, L_t_parent, list(parent_names)
            for c in trial:
                tv, tt, tn = _apply_atomic_to_matrices(tv, tt, tn, c)
            ts = scorer.score(tv, tt)
            if ts["objective"] >= work_score["objective"] - 1e-7 and ts["q_exact"] >= work_score["q_exact"]:
                removed = selected.pop(i)
                work_v, work_t, work_names, work_score = tv, tt, tn, ts
                trace.append({
                    "event": "prune_redundant",
                    "candidate_id": removed["candidate_id"],
                    "action": removed["action"],
                    "target": removed["target"],
                    "after_delta_q": round(float(work_score["q_exact"] - parent_score["q_exact"]), 6),
                })
                pruned = True
                break

    # 若贪心一条未选（全部候选单独或组合均未能带来正增益），挑选原子 ΔQ 最大的 1 条作为保底记录供外层拒绝决策
    if not selected and eligible:
        fallback = max(eligible, key=lambda c: (c["atomic_delta_obj"], c["atomic_delta_q"]))
        work_v, work_t, work_names = _apply_atomic_to_matrices(L_v_parent, L_t_parent, parent_names, fallback)
        work_score = scorer.score(work_v, work_t)
        selected = [fallback]
        trace.append({
            "event": "fallback_best_single",
            "candidate_id": fallback["candidate_id"],
            "action": fallback["action"],
            "target": fallback["target"],
            "delta_q": round(float(work_score["q_exact"] - parent_score["q_exact"]), 6),
        })

    return _pack_compile_result(
        pool_ctx,
        current_code,
        selected,
        work_score,
        selection_trace=trace,
        task_module=task_module,
        acceptance_epsilon=acceptance_epsilon,
        seed=seed,
    )


def _pack_compile_result(
    pool_ctx,
    current_code,
    selected,
    final_score,
    *,
    selection_trace,
    task_module,
    acceptance_epsilon,
    seed,
):
    parent_score = pool_ctx["parent_score"]
    evaluated = pool_ctx["evaluated"]
    valid_rows = pool_ctx["valid_rows"]
    valid_gold = pool_ctx["valid_gold"]
    selected_ids = {c["candidate_id"] for c in selected}

    delta_q = float(final_score["q_exact"] - parent_score["q_exact"])
    delta_obj = float(final_score["objective"] - parent_score["objective"])
    passes_gate = (final_score["q_exact"] - parent_score["q_exact"]) > Fraction(str(acceptance_epsilon))

    # 识别高潜力但因少量错例落选的单函数候选（供按需微型精修 Micro-Repair）
    rng = random.Random(seed + 97)
    repair_candidates = []
    for cand in evaluated:
        if cand["candidate_id"] in selected_ids:
            continue
        if cand["action"] == "delete" or cand["overfit_rejected"]:
            continue
        if cand["valid_wrong"] >= 2 and cand["valid_correct"] >= 2 and cand["train_new_cov_hits"] >= 3:
            # 粗估：如果修掉一半误标，它能带来的潜在提升
            potential = cand["valid_correct"] * 0.8 - cand["valid_wrong"] * 0.2
            if potential > 0:
                wrong_ids = cand["wrong_indices"]
                sampled = rng.sample(wrong_ids, min(5, len(wrong_ids)))
                repair_candidates.append({
                    "potential_score": round(potential * (1.0 + np.log1p(cand["train_new_cov_hits"])), 3),
                    "candidate_id": cand["candidate_id"],
                    "action": cand["action"],
                    "target": cand["target"],
                    "code": cand["code"],
                    "rationale": cand["rationale"],
                    "stats": {
                        "valid_hits": cand["valid_hits"],
                        "valid_correct": cand["valid_correct"],
                        "valid_wrong": cand["valid_wrong"],
                        "train_new_cov_hits": cand["train_new_cov_hits"],
                        "atomic_delta_q": cand["atomic_delta_q"],
                    },
                    "wrong_examples": [
                        {
                            "id": valid_rows[i]["id"],
                            "text": _compress_text(valid_rows[i]["text"], max_chars=360),
                            "gold": f"{int(valid_gold[i])}:{task_module.CLASS_TITLES[int(valid_gold[i])]}",
                            "lf_vote": f"{int(cand['col_valid'][i])}:{task_module.CLASS_TITLES[int(cand['col_valid'][i])]}",
                        }
                        for i in sampled
                    ],
                })
    repair_candidates.sort(key=lambda x: x["potential_score"], reverse=True)

    merged_code = None
    if selected:
        merged_code = apply_mixed_operations(
            current_code,
            [{"action": c["action"], "target": c["target"], "code": c["code"]} for c in selected],
        )

    # 汇总干净的 JSON 报告（去掉大 numpy 数组）
    candidate_summaries = [
        {
            "candidate_id": c["candidate_id"],
            "source_agent": c["source_agent"],
            "action": c["action"],
            "target": c["target"],
            "paradigm": c["paradigm"],
            "rationale": c["rationale"],
            "selected": c["candidate_id"] in selected_ids,
            "atomic_delta_q": c["atomic_delta_q"],
            "atomic_delta_obj": c["atomic_delta_obj"],
            "valid_hits": c["valid_hits"],
            "valid_correct": c["valid_correct"],
            "valid_wrong": c["valid_wrong"],
            "valid_precision": c["valid_precision"],
            "train_hits": c["train_hits"],
            "train_new_cov_hits": c["train_new_cov_hits"],
            "overfit_rejected": c["overfit_rejected"],
            "overfit_reason": c["overfit_reason"],
        }
        for c in evaluated
    ]

    report = {
        "parent_q": round(parent_score["q_float"], 6),
        "compiled_q": round(final_score["q_float"], 6),
        "delta_q": round(delta_q, 6),
        "parent_obj": round(parent_score["objective"], 6),
        "compiled_obj": round(final_score["objective"], 6),
        "delta_obj": round(delta_obj, 6),
        "fold_mean": round(final_score["fold_mean"], 6),
        "fold_std": round(final_score["fold_std"], 6),
        "train_conflict": round(final_score["train_conflict"], 5),
        "passes_gate": passes_gate,
        "n_raw_valid": len(evaluated),
        "n_raw_invalid": len(pool_ctx["invalid_records"]),
        "n_overfit_filtered": sum(1 for c in evaluated if c["overfit_rejected"]),
        "n_selected": len(selected),
        "selected_operations": [
            {"action": c["action"], "target": c["target"], "source_agent": c["source_agent"], "rationale": c["rationale"]}
            for c in selected
        ],
        "selection_trace": selection_trace,
        "candidates": candidate_summaries,
        "invalid_candidates": pool_ctx["invalid_records"],
    }

    return {
        "selected": selected,
        "merged_code": merged_code,
        "delta_q": delta_q,
        "passes_gate": passes_gate,
        "repair_candidates": repair_candidates[:2],
        "report": report,
    }
