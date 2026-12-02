"""创新 1：零 Token 本地残差证据蒸馏器（Residual Evidence Distiller）。

严格只使用 valid（有标）与 train（无金标），绝不触碰 test 集：
1. 按类别均衡分层 + 语义残差子簇聚类（打破 CHECKED/EDOS 少数类淹没）
2. 长文本高信息窗口压缩（打破 IMDb/Yelp 单轮 5.5 万输入 Token 爆炸）
3. 跨集泛化统计信号卡 + 文体结构特征画像（用无标 train 频次过滤 valid 个体事件词，打破 CHECKED 过拟合）
4. 问题 LF 留一法外科分诊与按需代码切片（决定是否跳过 Agent B，省 Token）
"""

from fractions import Fraction
import math
import os
import random
import re

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .ast_ops import extract_function_sources, extract_lf_manifest, extract_shared_header_summary


DISCOURSE_PIVOT_RE = re.compile(
    r"\b(?:however|but|although|though|unfortunately|overall|finally|recommend|avoid|waste|"
    r"worst|best|masterpiece|boring|terrible|awful|great|excellent|loved|hated|disappointing|"
    r"worth|stars?|out\s+of\s+10|\d+/10)\b|"
    r"(?:但是|然而|不过|其实|并非|辟谣|谣言|不实|正式|封城|封国|转发|扩散|紧急|细思极恐|求你了|官方|通报|发布)",
    re.IGNORECASE,
)


def _is_cjk_dominant(texts, sample_size=60):
    sample = texts[:sample_size]
    total_chars = 0
    cjk_chars = 0
    for t in sample:
        for ch in t[:200]:
            if not ch.isspace():
                total_chars += 1
                if "\u4e00" <= ch <= "\u9fff":
                    cjk_chars += 1
    return total_chars > 0 and (cjk_chars / total_chars) >= 0.25


def _wilson_lower_bound(successes, trials, z=1.28):
    """90% 单侧 Wilson 精确率下界，天然抑制极低频偶然命中。"""
    if trials <= 0:
        return 0.0
    p = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = p + z2 / (2.0 * trials)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / trials)
    return max(0.0, (center - margin) / denom)


def _compress_text(text, max_chars=420, anchor_terms=None):
    """长文本高信息窗口压缩：短文本原样保留；评论串保留多发言交互；长文保留首+中枢+尾。"""
    clean = re.sub(r"[ \t]+", " ", str(text).strip())
    if len(clean) <= max_chars:
        return clean

    # 评论串（多行且包含“作者: 正文”结构，如 Youtube_Collusion_Scam）
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if len(lines) >= 3 and sum(":" in ln[:45] for ln in lines[:6]) >= 2:
        picked = []
        budget = max_chars
        # 优先保留主评论和前 2 条、末尾 2 条发言
        order = list(range(min(2, len(lines)))) + list(range(max(2, len(lines) - 2), len(lines)))
        seen = set()
        for idx in order:
            if idx in seen:
                continue
            seen.add(idx)
            seg = lines[idx]
            if len(seg) > 150:
                seg = seg[:145].rstrip() + "…"
            if budget - len(seg) - 3 < 0 and picked:
                break
            picked.append(seg)
            budget -= len(seg) + 3
        if len(seen) < len(lines):
            return " | ".join(picked[:2]) + f" | […略{len(lines)-len(seen)}条发言…] | " + " | ".join(picked[2:])
        return " | ".join(picked)

    head_len = int(max_chars * 0.32)
    tail_len = int(max_chars * 0.40)
    mid_len = max_chars - head_len - tail_len

    head = clean[:head_len].rstrip()
    tail = clean[-tail_len:].lstrip()
    middle_region = clean[head_len : len(clean) - tail_len]

    if not middle_region or mid_len < 40:
        return f"{head} [...] {tail}"

    # 在中间区域寻找最高信息锚点（先找蒸馏信号词，再找转折/极性枢轴词）
    best_pos = None
    if anchor_terms:
        low_mid = middle_region.lower()
        for term in anchor_terms[:12]:
            pos = low_mid.find(term.lower())
            if pos != -1:
                best_pos = pos
                break
    if best_pos is None:
        m = DISCOURSE_PIVOT_RE.search(middle_region)
        if m:
            best_pos = m.start()

    if best_pos is not None:
        start = max(0, best_pos - mid_len // 3)
        end = min(len(middle_region), start + mid_len)
        mid = middle_region[start:end].strip()
        return f"{head} [...] {mid} [...] {tail}"
    return f"{head} [...] {tail}"


def _sparse_votes(names, row_votes):
    return {name: int(v) for name, v in zip(names, row_votes.tolist()) if int(v) != -1}


def _structural_features_for_texts(texts, is_cjk):
    """提取跨事件可迁移的文体/结构统计特征（标点、超话、提及、链接、数字、长度、多行等）。"""
    if not texts:
        return {}
    n = len(texts)
    lengths = [len(t) for t in texts]
    has_exclaim = sum(("!" in t or "！" in t) for t in texts) / n
    has_question = sum(("?" in t or "？" in t) for t in texts) / n
    has_hashtag = sum(bool(re.search(r"#[^#\n]{1,30}#?", t)) for t in texts) / n
    has_mention = sum(("@" in t) for t in texts) / n
    has_url = sum(bool(re.search(r"https?://|www\.|\.(?:com|net|org|co\.uk)\b", t, re.I)) for t in texts) / n
    has_digits = sum(bool(re.search(r"\d{2,}", t)) for t in texts) / n
    has_quotes = sum(bool(re.search(r'["“”《》【】]', t)) for t in texts) / n
    has_multiline = sum((t.count("\n") >= 2) for t in texts) / n
    if is_cjk:
        has_date_or_count = sum(bool(re.search(r"\d{1,2}月\d{1,2}日|\d+\s*(?:例|人|万)", t)) for t in texts) / n
        has_first_person = sum(bool(re.search(r"我|我们|大家|朋友|群里", t)) for t in texts) / n
    else:
        has_date_or_count = sum(bool(re.search(r"\b\d+\s*(?:/\s*10|stars?|%|£|\$|\d{4,})\b", t, re.I)) for t in texts) / n
        has_first_person = sum(bool(re.search(r"\b(?:i|i'm|i've|my|me|we|our)\b", t, re.I)) for t in texts) / n

    return {
        "n_samples": n,
        "avg_chars": round(sum(lengths) / n, 1),
        "p90_chars": int(np.percentile(lengths, 90)),
        "rate_exclaim": round(has_exclaim, 3),
        "rate_question": round(has_question, 3),
        "rate_hashtag": round(has_hashtag, 3),
        "rate_mention": round(has_mention, 3),
        "rate_url": round(has_url, 3),
        "rate_digits": round(has_digits, 3),
        "rate_quotes": round(has_quotes, 3),
        "rate_multiline": round(has_multiline, 3),
        "rate_date_or_metric": round(has_date_or_count, 3),
        "rate_first_person": round(has_first_person, 3),
    }


def _cluster_residual_samples(
    rows,
    indices,
    L_mat,
    lf_names,
    *,
    is_cjk,
    n_clusters,
    reps_per_cluster,
    max_chars,
    rng,
    anchor_terms=None,
    gold=None,
    preds=None,
):
    """对残差子集做轻量 TF-IDF + MiniBatchKMeans 聚类，每簇挑最具代表性的中心样例。"""
    indices = list(indices)
    if not indices:
        return []
    texts = [rows[i]["text"] for i in indices]

    # 样本极少时直接打包为一个簇
    if len(indices) <= max(4, reps_per_cluster + 1):
        reps = []
        for idx in indices[: max(reps_per_cluster * 2, 6)]:
            item = {
                "id": rows[idx]["id"],
                "text": _compress_text(rows[idx]["text"], max_chars=max_chars, anchor_terms=anchor_terms),
            }
            votes = _sparse_votes(lf_names, L_mat[idx])
            if votes:
                item["votes"] = votes
            if gold is not None:
                item["gold"] = int(gold[idx])
            if preds is not None:
                item["pred"] = int(preds[idx])
            reps.append(item)
        return [{"cluster_id": 0, "size": len(indices), "top_terms": [], "examples": reps}]

    k = min(n_clusters, max(2, len(indices) // 4))
    try:
        if is_cjk:
            vec = TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 4),
                min_df=2,
                max_df=0.85,
                max_features=2500,
                sublinear_tf=True,
            )
        else:
            vec = TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']{1,}\b",
                stop_words="english",
                min_df=2,
                max_df=0.85,
                max_features=2500,
                sublinear_tf=True,
            )
        X = vec.fit_transform(texts)
        if X.shape[1] < 4:
            raise ValueError("features_too_few")
        km = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=min(512, len(indices)), n_init=3)
        labels = km.fit_predict(X)
        feat_names = np.asarray(vec.get_feature_names_out())
    except Exception:
        # 极端稀疏时退回均匀分片
        chosen = rng.sample(indices, min(len(indices), n_clusters * reps_per_cluster))
        reps = []
        for idx in chosen:
            item = {
                "id": rows[idx]["id"],
                "text": _compress_text(rows[idx]["text"], max_chars=max_chars, anchor_terms=anchor_terms),
            }
            votes = _sparse_votes(lf_names, L_mat[idx])
            if votes:
                item["votes"] = votes
            if gold is not None:
                item["gold"] = int(gold[idx])
            reps.append(item)
        return [{"cluster_id": 0, "size": len(indices), "top_terms": [], "examples": reps}]

    clusters = []
    for cid in range(k):
        member_local = np.flatnonzero(labels == cid)
        if len(member_local) == 0:
            continue
        sub_X = X[member_local]
        centroid = np.asarray(sub_X.mean(axis=0)).ravel()
        top_idx = np.argsort(centroid)[::-1][:6]
        top_terms = [str(feat_names[j]) for j in top_idx if centroid[j] > 0]

        # 按与簇中心余弦相似度排序，挑选最典型且非重复的中心样本
        sims = np.asarray(sub_X.dot(centroid)).ravel()
        order = np.argsort(sims)[::-1]
        picked_local = []
        picked_prefixes = set()
        for pos in order:
            loc = int(member_local[pos])
            prefix = texts[loc][:60].lower()
            if prefix in picked_prefixes and len(order) > reps_per_cluster:
                continue
            picked_prefixes.add(prefix)
            picked_local.append(loc)
            if len(picked_local) >= reps_per_cluster:
                break

        reps = []
        for loc in picked_local:
            orig_idx = indices[loc]
            item = {
                "id": rows[orig_idx]["id"],
                "text": _compress_text(
                    rows[orig_idx]["text"],
                    max_chars=max_chars,
                    anchor_terms=top_terms or anchor_terms,
                ),
            }
            votes = _sparse_votes(lf_names, L_mat[orig_idx])
            if votes:
                item["votes"] = votes
            if gold is not None:
                item["gold"] = int(gold[orig_idx])
            if preds is not None:
                item["pred"] = int(preds[orig_idx])
            reps.append(item)

        clusters.append({
            "cluster_id": int(cid),
            "size": int(len(member_local)),
            "top_terms": top_terms,
            "examples": reps,
        })

    clusters.sort(key=lambda c: c["size"], reverse=True)
    return clusters


def _mine_cross_split_signals(
    valid_rows,
    valid_gold,
    valid_abstain_mask,
    train_rows,
    train_uncovered_mask,
    *,
    cardinality,
    class_titles,
    is_cjk,
    rng,
    top_k_per_class=14,
):
    """跨集泛化统计信号卡：仅用 valid（有标）筛选高辨别 n-gram，并用无标 train 未覆盖频次防过拟合。"""
    valid_texts = [r["text"] for r in valid_rows]
    train_uncov_idx = np.flatnonzero(train_uncovered_mask).tolist()
    if len(train_uncov_idx) > 6000:
        train_sample_idx = rng.sample(train_uncov_idx, 6000)
        scale_factor = len(train_uncov_idx) / len(train_sample_idx)
    else:
        train_sample_idx = train_uncov_idx
        scale_factor = 1.0
    train_uncov_texts = [train_rows[i]["text"] for i in train_sample_idx]

    if is_cjk:
        vec = CountVectorizer(
            analyzer="char",
            ngram_range=(2, 4),
            binary=True,
            min_df=2,
            max_df=0.65,
            max_features=4500,
        )
    else:
        vec = CountVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']{1,}\b",
            stop_words="english",
            binary=True,
            min_df=2,
            max_df=0.65,
            max_features=4500,
        )

    try:
        Xv_all = vec.fit_transform(valid_texts)
        feat_names = np.asarray(vec.get_feature_names_out())
    except Exception:
        return {}, {}

    if Xv_all.shape[1] == 0:
        return {}, {}

    Xv_res = Xv_all[valid_abstain_mask]
    gold_res = valid_gold[valid_abstain_mask]

    if train_uncov_texts:
        Xt_res = vec.transform(train_uncov_texts)
        train_counts = np.asarray(Xt_res.sum(axis=0)).ravel() * scale_factor
    else:
        train_counts = np.zeros(Xv_all.shape[1], dtype=float)

    n_train_uncov = max(1, len(train_uncov_idx))
    min_train_hits = max(3, int(round(0.0015 * n_train_uncov)))

    all_totals = np.asarray(Xv_all.sum(axis=0)).ravel()
    res_totals = np.asarray(Xv_res.sum(axis=0)).ravel() if Xv_res.shape[0] > 0 else np.zeros(Xv_all.shape[1])

    signal_cards = {}
    overfit_warnings = {}

    for c in range(cardinality):
        c_title = f"{c}:{class_titles[c]}"
        c_all_hits = np.asarray(Xv_all[valid_gold == c].sum(axis=0)).ravel()
        c_res_hits = (
            np.asarray(Xv_res[gold_res == c].sum(axis=0)).ravel()
            if Xv_res.shape[0] > 0
            else np.zeros(Xv_all.shape[1])
        )
        c_prior = float((valid_gold == c).mean())
        min_prec_bar = max(0.68, min(0.88, c_prior + 0.20))

        good = []
        overfit_risk = []

        # 筛选在 valid 上对该类高纯度且在残差中至少有命中的特征
        for j in range(len(feat_names)):
            term = str(feat_names[j])
            if is_cjk and re.search(r"[\s，。！？、；：（）()\[\]【】\"“”'‘’《》]", term):
                continue
            v_tot = int(all_totals[j])
            v_hit = int(c_all_hits[j])
            r_hit = int(c_res_hits[j])
            if v_hit < 2 or r_hit < 1:
                continue
            prec = v_hit / v_tot
            if prec < min_prec_bar:
                continue
            wlb = _wilson_lower_bound(v_hit, v_tot, z=1.28)
            t_hit = int(round(train_counts[j]))
            t_rate = t_hit / n_train_uncov
            if t_hit >= min_train_hits:
                # 综合分：精确率下界 * log(残差命中) * log(训练集覆盖)
                score = wlb * math.log1p(r_hit) * math.log1p(t_hit)
                good.append((
                    score,
                    {
                        "term": term,
                        "valid_res_hits": r_hit,
                        "valid_prec": round(prec, 3),
                        "wilson_lb": round(wlb, 3),
                        "train_uncov_hits": t_hit,
                        "train_uncov_rate": round(t_rate, 4),
                    },
                ))
            elif v_hit >= 2 and t_hit <= 1:
                overfit_risk.append((v_hit, term))

        good.sort(key=lambda x: x[0], reverse=True)
        # 轻量去重：避免大量子串重复占满名额（如中文 2/3/4-gram 重叠）
        deduped = []
        kept_terms = []
        for _, item in good:
            t = item["term"]
            if any((t in kt or kt in t) for kt in kept_terms):
                continue
            kept_terms.append(t)
            deduped.append(item)
            if len(deduped) >= top_k_per_class:
                break

        overfit_risk.sort(key=lambda x: x[0], reverse=True)
        signal_cards[c_title] = deduped
        overfit_warnings[c_title] = [t for _, t in overfit_risk[:8]]

    return signal_cards, overfit_warnings


def _compute_surgeon_triage(
    current_code,
    lf_names,
    L_valid,
    L_train,
    valid_rows,
    train_rows,
    valid_gold,
    valid_preds,
    *,
    simple_vote_fn,
    evaluate_fn,
    quality_fn,
    class_titles,
    cardinality,
    max_targets=3,
    max_chars=380,
    rng=None,
):
    """本地计算每条已有 LF 的留一反事实收益与错误/冲突切片，决定是否触发 Precision Surgeon。"""
    rng = rng or random.Random(42)
    base_metrics = evaluate_fn(valid_gold, valid_preds, "simple_vote")
    base_q = quality_fn(base_metrics["confusion"])

    diagnostics = []
    n_lfs = len(lf_names)

    for idx, name in enumerate(lf_names):
        col_v = L_valid[:, idx]
        col_t = L_train[:, idx]
        v_mask = col_v != -1
        v_votes = int(v_mask.sum())
        v_wrong_mask = v_mask & (col_v != valid_gold)
        v_wrong = int(v_wrong_mask.sum())
        v_prec = float((col_v[v_mask] == valid_gold[v_mask]).mean()) if v_votes > 0 else None

        # 训练集冲突
        t_conflict_mask = (col_t != -1) & ((L_train != -1) & (L_train != col_t[:, None])).any(axis=1)
        t_conflict_rate = float(t_conflict_mask.mean())
        t_cov = float((col_t != -1).mean())

        # 留一反事实：删掉该 LF 后 valid Q 如何变化（>0 说明该 LF 正在拖后腿！）
        if n_lfs > 3:
            keep = [j for j in range(n_lfs) if j != idx]
            p_wo, _ = simple_vote_fn(L_valid[:, keep])
            m_wo = evaluate_fn(valid_gold, p_wo, "simple_vote")
            q_wo = quality_fn(m_wo["confusion"])
            delete_delta_q = float(q_wo - base_q)
        else:
            delete_delta_q = 0.0

        # 严重度评分：拖后腿（delete_delta_q > 0）权重最高，其次高误标、低精度、高冲突
        severity = 0.0
        if delete_delta_q > 0.0005:
            severity += 100.0 * delete_delta_q + 2.0
        if v_wrong >= 2 and (v_prec is not None and v_prec < 0.92):
            severity += (1.0 - v_prec) * math.log1p(v_wrong) * 3.0
        elif v_wrong >= 4:
            severity += math.log1p(v_wrong) * 0.8
        if t_conflict_rate >= 0.02:
            severity += t_conflict_rate * 15.0

        diagnostics.append({
            "index": idx,
            "lf_name": name,
            "valid_votes": v_votes,
            "valid_wrong": v_wrong,
            "valid_precision": round(v_prec, 4) if v_prec is not None else None,
            "train_coverage": round(t_cov, 4),
            "train_conflict_rate": round(t_conflict_rate, 4),
            "delete_delta_q": round(delete_delta_q, 6),
            "severity": round(severity, 4),
            "v_wrong_indices": np.flatnonzero(v_wrong_mask).tolist(),
            "t_conflict_indices": np.flatnonzero(t_conflict_mask).tolist(),
        })

    diagnostics.sort(key=lambda d: d["severity"], reverse=True)
    flagged = [d for d in diagnostics if d["severity"] >= 0.35][:max_targets]

    # 额外检查：是否存在零贡献死规则（valid_votes==0 且 train_coverage < 0.001 且 LF 总数 >= 10）
    if len(flagged) < max_targets and n_lfs >= 10:
        for d in diagnostics:
            if d in flagged:
                continue
            if d["valid_votes"] == 0 and d["train_coverage"] < 0.001:
                flagged.append(d)
                if len(flagged) >= max_targets:
                    break

    target_names = [d["lf_name"] for d in flagged]
    target_sources = extract_function_sources(current_code, target_names)

    surgeon_cases = []
    for d in flagged:
        wrong_ids = d["v_wrong_indices"]
        chosen_wrong = rng.sample(wrong_ids, min(4, len(wrong_ids))) if wrong_ids else []
        wrong_examples = [
            {
                "id": valid_rows[i]["id"],
                "text": _compress_text(valid_rows[i]["text"], max_chars=min(300, max_chars)),
                "gold": f"{int(valid_gold[i])}:{class_titles[int(valid_gold[i])]}",
                "lf_vote": f"{int(L_valid[i, d['index']])}:{class_titles[int(L_valid[i, d['index']])]}",
                "agg_pred": (
                    "abstain"
                    if int(valid_preds[i]) == -1
                    else f"{int(valid_preds[i])}:{class_titles[int(valid_preds[i])]}"
                ),
            }
            for i in chosen_wrong
        ]

        conf_ids = d["t_conflict_indices"]
        chosen_conf = rng.sample(conf_ids, min(3, len(conf_ids))) if conf_ids else []
        conflict_examples = [
            {
                "id": train_rows[i]["id"],
                "text": _compress_text(train_rows[i]["text"], max_chars=min(300, max_chars)),
                "votes": _sparse_votes(lf_names, L_train[i]),
            }
            for i in chosen_conf
        ]

        surgeon_cases.append({
            "lf_name": d["lf_name"],
            "stats": {
                "valid_votes": d["valid_votes"],
                "valid_wrong": d["valid_wrong"],
                "valid_precision": d["valid_precision"],
                "train_coverage": d["train_coverage"],
                "train_conflict_rate": d["train_conflict_rate"],
                "delete_delta_q": d["delete_delta_q"],
            },
            "source_code": target_sources.get(d["lf_name"], ""),
            "wrong_examples": wrong_examples,
            "train_conflict_examples": conflict_examples,
        })

    return {
        "trigger_surgeon": bool(surgeon_cases),
        "target_names": target_names,
        "cases": surgeon_cases,
        "all_lf_diagnostics": [
            {k: v for k, v in d.items() if k not in ("index", "v_wrong_indices", "t_conflict_indices")}
            for d in diagnostics
        ],
    }


def distill_evidence(
    current_result,
    current_code,
    version_name,
    *,
    task_module,
    simple_vote_fn,
    evaluate_fn,
    quality_fn,
    enable_distiller=True,
    rejected_candidates=None,
    seed=42,
    max_lf_changes=5,
):
    """构建 ResCo-LF 蒸馏诊断包：分别面向 Coverage Synthesizer（Agent A）和 Precision Surgeon（Agent B）。"""
    sv = current_result["aggregators"]["simple_vote"]
    lf_names = list(sv["lf_names"])
    valid_rows = sv["valid"]["rows"]
    train_rows = sv["train"]["rows"]
    L_valid = np.asarray(sv["valid"]["L"], dtype=int)
    L_train = np.asarray(sv["train"]["L"], dtype=int)
    valid_preds = np.asarray(sv["valid"]["predictions"], dtype=int)
    valid_gold = np.asarray([task_module.label_id(row["label"]) for row in valid_rows], dtype=int)

    cardinality = task_module.CARDINALITY
    class_titles = task_module.CLASS_TITLES
    class_names = task_module.CLASS_NAMES

    rng = random.Random(f"resco:{seed}:{version_name}")
    is_cjk = _is_cjk_dominant([r["text"] for r in valid_rows])
    avg_chars = float(np.mean([len(r["text"]) for r in valid_rows]))
    is_long_text = avg_chars >= 380.0

    # 全局指标与逐类别覆盖/召回/净收益画像
    valid_metrics = sv["metrics"]["valid"]
    train_metrics = sv["metrics"]["train"]
    confusion = valid_metrics["confusion"]
    parent_q = float(quality_fn(confusion))

    class_status = []
    for c in range(cardinality):
        c_key = class_names[c]
        row = confusion[c_key]
        correct = int(row[c_key])
        wrong = int(sum(row[p] for p in class_names if p != c_key))
        abstain = int(row["abstain"])
        support = correct + wrong + abstain
        recall = correct / support if support > 0 else 0.0
        net_q = (correct - wrong) / support if support > 0 else 0.0
        class_status.append({
            "class_id": c,
            "class_title": class_titles[c],
            "support": support,
            "correct": correct,
            "wrong": wrong,
            "abstain": abstain,
            "recall": round(recall, 4),
            "net_q": round(net_q, 4),
            "per_sample_q_gain": round(1.0 / (cardinality * max(1, support)), 5),
        })

    # 识别落后类别（按 net_q 升序排列）
    sorted_classes = sorted(class_status, key=lambda x: (x["net_q"], x["recall"]))
    lagging_classes = [
        f"{x['class_id']}:{x['class_title']}"
        for x in sorted_classes
        if x["net_q"] < 0.75
    ] or [f"{sorted_classes[0]['class_id']}:{sorted_classes[0]['class_title']}"]

    valid_abstain_mask = valid_preds == -1
    train_uncovered_mask = np.all(L_train == -1, axis=1)

    manifest = extract_lf_manifest(current_code, sv["lf_quality"], L_valid, class_titles)
    shared_header = extract_shared_header_summary(current_code)

    # 外科分诊（永远计算，用来识别问题 LF 与是否跳过 Agent B）
    surgeon_triage = _compute_surgeon_triage(
        current_code,
        lf_names,
        L_valid,
        L_train,
        valid_rows,
        train_rows,
        valid_gold,
        valid_preds,
        simple_vote_fn=simple_vote_fn,
        evaluate_fn=evaluate_fn,
        quality_fn=quality_fn,
        class_titles=class_titles,
        cardinality=cardinality,
        max_targets=min(3, max_lf_changes),
        max_chars=380 if enable_distiller else 800,
        rng=rng,
    )

    if enable_distiller:
        # 1. 跨集泛化统计信号卡
        signal_cards, overfit_warnings = _mine_cross_split_signals(
            valid_rows,
            valid_gold,
            valid_abstain_mask,
            train_rows,
            train_uncovered_mask,
            cardinality=cardinality,
            class_titles=class_titles,
            is_cjk=is_cjk,
            rng=rng,
            top_k_per_class=12,
        )

        # 2. 按类均衡分层残差聚类切片
        class_residual_clusters = {}
        structural_profile = {}
        n_clusters_per_class = 3 if cardinality <= 2 else 2
        reps_per_cluster = 3 if cardinality <= 2 else 2
        max_chars = 420 if is_long_text else 340

        for c in range(cardinality):
            c_title = f"{c}:{class_titles[c]}"
            c_abstain_idx = np.flatnonzero(valid_abstain_mask & (valid_gold == c))
            anchors = [item["term"] for item in signal_cards.get(c_title, [])[:10]]
            class_residual_clusters[c_title] = _cluster_residual_samples(
                valid_rows,
                c_abstain_idx,
                L_valid,
                lf_names,
                is_cjk=is_cjk,
                n_clusters=n_clusters_per_class,
                reps_per_cluster=reps_per_cluster,
                max_chars=max_chars,
                rng=rng,
                anchor_terms=anchors,
                gold=valid_gold,
            )
            c_texts = [valid_rows[i]["text"] for i in c_abstain_idx]
            structural_profile[c_title] = _structural_features_for_texts(c_texts, is_cjk)

        # 3. 无标训练集未覆盖残差聚类（仅 2 簇 × 2 条，帮助发现训练集高频模式）
        train_uncov_idx = np.flatnonzero(train_uncovered_mask)
        if len(train_uncov_idx) > 2000:
            train_cluster_idx = rng.sample(train_uncov_idx.tolist(), 2000)
        else:
            train_cluster_idx = train_uncov_idx.tolist()
        train_uncovered_clusters = _cluster_residual_samples(
            train_rows,
            train_cluster_idx,
            L_train,
            lf_names,
            is_cjk=is_cjk,
            n_clusters=2,
            reps_per_cluster=2,
            max_chars=max_chars,
            rng=rng,
        )
    else:
        # 消融模式（--no-distiller）：退化为传统全局随机抽样，无信号卡、无聚类、无窗口压缩
        signal_cards = {}
        overfit_warnings = {}
        structural_profile = {}
        abstain_ids = np.flatnonzero(valid_abstain_mask).tolist()
        chosen_v = rng.sample(abstain_ids, min(24, len(abstain_ids)))
        class_residual_clusters = {
            "random_valid_abstained": [
                {
                    "cluster_id": 0,
                    "size": len(abstain_ids),
                    "top_terms": [],
                    "examples": [
                        {
                            "id": valid_rows[i]["id"],
                            "text": valid_rows[i]["text"][:1000],
                            "gold": int(valid_gold[i]),
                            "votes": _sparse_votes(lf_names, L_valid[i]),
                        }
                        for i in chosen_v
                    ],
                }
            ]
        }
        uncov_ids = np.flatnonzero(train_uncovered_mask).tolist()
        chosen_t = rng.sample(uncov_ids, min(12, len(uncov_ids)))
        train_uncovered_clusters = [
            {
                "cluster_id": 0,
                "size": len(uncov_ids),
                "top_terms": [],
                "examples": [
                    {"id": train_rows[i]["id"], "text": train_rows[i]["text"][:1000]}
                    for i in chosen_t
                ],
            }
        ]

    # 紧凑的跨轮拒绝记忆（只保留失败靶点与极简原因，防重复踩坑又不烧 Token）
    compact_rejections = []
    for rej in (rejected_candidates or [])[-3:]:
        compact_rejections.append({
            "version": rej.get("version"),
            "delta_q": rej.get("delta_q"),
            "targets": rej.get("targets", []),
            "note": rej.get("note", ""),
        })

    # 构建发给 Agent A（Coverage Synthesizer）的紧凑上下文
    synthesizer_payload = {
        "version": version_name,
        "dataset_profile": {
            "is_cjk": is_cjk,
            "is_long_text": is_long_text,
            "avg_chars": round(avg_chars, 1),
            "n_valid": len(valid_rows),
            "n_train": len(train_rows),
            "train_uncovered_count": int(train_uncovered_mask.sum()),
            "valid_abstained_count": int(valid_abstain_mask.sum()),
        },
        "global_metrics": {
            "parent_valid_q": round(parent_q, 5),
            "valid_coverage": round(float(valid_metrics["coverage"]), 4),
            "valid_covered_acc": round(float(valid_metrics["covered_only"]["accuracy"]), 4)
            if valid_metrics["covered_only"]["accuracy"] is not None
            else None,
            "train_lf_coverage": round(float(train_metrics["lf_coverage"]), 4),
            "train_conflict_rate": round(float(train_metrics["conflict_rate"]), 4),
        },
        "class_status": class_status,
        "priority_target_classes": lagging_classes,
        "shared_module_header": shared_header,
        "existing_lf_manifest": manifest,
        "class_residual_clusters": class_residual_clusters,
        "train_uncovered_clusters": train_uncovered_clusters,
        "generalizable_signal_cards": signal_cards,
        "overfit_warning_terms": overfit_warnings,
        "structural_profile_by_class": structural_profile,
        "recent_rejections": compact_rejections,
    }

    # 构建发给 Agent B（Precision Surgeon）的极简上下文
    surgeon_payload = {
        "version": version_name,
        "parent_valid_q": round(parent_q, 5),
        "shared_module_header": shared_header,
        "n_existing_lfs": len(lf_names),
        "existing_lf_names": lf_names,
        "problematic_lfs": surgeon_triage["cases"],
        "recent_rejections": compact_rejections,
    }

    return {
        "distiller_enabled": enable_distiller,
        "is_cjk": is_cjk,
        "is_long_text": is_long_text,
        "avg_chars": round(avg_chars, 1),
        "parent_q": parent_q,
        "priority_target_classes": lagging_classes,
        "trigger_surgeon": surgeon_triage["trigger_surgeon"],
        "surgeon_targets": surgeon_triage["target_names"],
        "synthesizer_payload": synthesizer_payload,
        "surgeon_payload": surgeon_payload,
        "all_lf_diagnostics": surgeon_triage["all_lf_diagnostics"],
    }
