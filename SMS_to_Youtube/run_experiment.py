"""4.4 标注脚本泛化性分析：SMS (benchmark v5) -> YouTube。

不修改源域标注脚本 lfs.py 的一行代码，直接将其应用于目标域（YouTube）训练集生成伪标签，
在目标域伪标签上训练 TF-IDF + 逻辑回归（LR），并在目标域黄金测试集（Gold Test Set）
上评估准确率与 Macro-F1 的下降幅度。
"""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import pickle
import sys
from types import ModuleType
import warnings

sys.dont_write_bytecode = True

import joblib
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from snorkel.labeling.model import LabelModel
import snorkel


EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent

SOURCE_NAME = "SMS"
TARGET_NAME = "YouTube"
SOURCE_VERSION = "v5"
TARGET_INDOMAIN_VERSION = "v5"

SOURCE_BENCHMARK_DIR = REPO_ROOT / "benchmark" / SOURCE_NAME
TARGET_BENCHMARK_DIR = REPO_ROOT / "benchmark" / TARGET_NAME
SOURCE_LFS_ORIG = SOURCE_BENCHMARK_DIR / "versions" / SOURCE_VERSION / "lfs.py"
LOCAL_LFS_PATH = EXP_DIR / "lfs.py"

CLASS_NAMES = ("ham", "spam")
LABEL_TO_ID = {"ham": 0, "spam": 1, "abstain": -1}
ID_TO_LABEL = {-1: "abstain", 0: "ham", 1: "spam"}
VALID_VOTES = (-1, 0, 1)
C_VALUES = (0.1, 1.0, 10.0)
FIXED_C = 1.0
SEED = 42


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def percent(value) -> str:
    return "—" if value is None else f"{value:.2%}"


def signed_pp(delta) -> str:
    if delta is None:
        return "—"
    return f"{delta * 100:+.2f} pp"


def verify_frozen_script():
    if not LOCAL_LFS_PATH.exists():
        raise FileNotFoundError(f"缺少冻结脚本：{LOCAL_LFS_PATH}")
    if not SOURCE_LFS_ORIG.exists():
        raise FileNotFoundError(f"缺少源脚本：{SOURCE_LFS_ORIG}")
    local_hash = sha256_file(LOCAL_LFS_PATH)
    orig_hash = sha256_file(SOURCE_LFS_ORIG)
    if local_hash != orig_hash:
        raise ValueError(
            f"冻结脚本与源脚本 SHA-256 不一致：{local_hash} != {orig_hash}"
        )
    return local_hash


def load_target_data():
    data_dir = TARGET_BENCHMARK_DIR / "data"
    metadata = json.loads((data_dir / "split.json").read_text(encoding="utf-8"))
    splits = {}
    for split in ("train", "valid", "test"):
        csv_path = data_dir / f"{split}.csv"
        actual_hash = sha256_file(csv_path)
        expected_hash = metadata["csv_sha256"][split]
        if actual_hash != expected_hash:
            raise ValueError(f"{TARGET_NAME} {split}.csv 哈希校验失败")
        splits[split] = read_csv(csv_path)
    return splits, metadata


def load_lfs(path: Path):
    source = path.read_text(encoding="utf-8-sig")
    module = ModuleType(f"transfer_{SOURCE_NAME.lower()}_to_{TARGET_NAME.lower()}_lfs")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    lfs = getattr(module, "LFS", None)
    if not isinstance(lfs, (list, tuple)) or len(lfs) < 3:
        raise ValueError("lfs.py 的 LFS 列表至少需要 3 个函数")
    return list(lfs)


def apply_lfs(rows, lfs):
    votes = np.empty((len(rows), len(lfs)), dtype=int)
    for i, row in enumerate(rows):
        for j, lf in enumerate(lfs):
            vote = lf(row["text"])
            if (
                isinstance(vote, (bool, np.bool_))
                or not isinstance(vote, (int, np.integer))
                or vote not in VALID_VOTES
            ):
                raise ValueError(f"LF {lf.__name__} 返回了非法值：{vote!r}")
            votes[i, j] = int(vote)
    return votes


def simple_vote(L):
    counts = np.column_stack([(L == label).sum(axis=1) for label in (0, 1)])
    totals = counts.sum(axis=1, keepdims=True)
    probs = np.full(counts.shape, 0.5, dtype=float)
    np.divide(counts, totals, out=probs, where=totals != 0)
    preds = counts.argmax(axis=1)
    preds[counts[:, 0] == counts[:, 1]] = -1
    return preds.astype(int), probs


def snorkel_fit_and_predict(L_train, L_valid, L_test, class_balance):
    model = LabelModel(cardinality=2, verbose=False, device="cpu")
    model.fit(
        L_train=L_train,
        class_balance=list(class_balance),
        n_epochs=500,
        seed=SEED,
        progress_bar=False,
    )
    outputs = {}
    for split, L in (("train", L_train), ("valid", L_valid), ("test", L_test)):
        labels, probs = model.predict(L, return_probs=True, tie_break_policy="abstain")
        labels = np.asarray(labels, dtype=int)
        labels[(L == -1).all(axis=1)] = -1
        outputs[split] = (labels, np.asarray(probs, dtype=float))
    return model, outputs


def classification_metrics(gold, predictions):
    gold = np.asarray(gold, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    result = {
        "n_samples": int(len(gold)),
        "accuracy": float((gold == predictions).mean()) if len(gold) else None,
    }
    for label, name in enumerate(CLASS_NAMES):
        tp = int(((gold == label) & (predictions == label)).sum())
        fp = int(((gold != label) & (predictions == label)).sum())
        fn = int(((gold == label) & (predictions != label)).sum())
        result[name] = {
            "support": int((gold == label).sum()),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        }
    result["macro_f1"] = (result["ham"]["f1"] + result["spam"]["f1"]) / 2
    return result


def evaluate_weak_labels(gold, predictions, method):
    gold = np.asarray(gold, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    covered = predictions != -1
    return {
        "method": method,
        "n_samples": int(len(gold)),
        "n_labeled": int(covered.sum()),
        "n_abstained": int((~covered).sum()),
        "coverage": float(covered.mean()),
        "correct": int((gold == predictions).sum()),
        "incorrect_labeled": int(((gold != predictions) & covered).sum()),
        "all_samples": classification_metrics(gold, predictions),
        "covered_only": classification_metrics(gold[covered], predictions[covered]),
        "confusion": {
            actual_name: {
                pred_name: int(((gold == actual) & (predictions == pred)).sum())
                for pred, pred_name in [(0, "ham"), (1, "spam"), (-1, "abstain")]
            }
            for actual, actual_name in enumerate(CLASS_NAMES)
        },
    }


def vote_stats(L, predictions):
    covered = (L != -1).any(axis=1)
    conflict = ((L == 0).any(axis=1) & (L == 1).any(axis=1))
    return {
        "n_samples": int(len(L)),
        "n_labeled": int((predictions != -1).sum()),
        "n_abstained": int((predictions == -1).sum()),
        "n_ham": int((predictions == 0).sum()),
        "n_spam": int((predictions == 1).sum()),
        "lf_coverage": float(covered.mean()),
        "coverage": float((predictions != -1).mean()),
        "conflict_rate": float(conflict.mean()),
    }


def compute_lf_quality(lf_names, L_train, L_valid, gold_valid, L_test, gold_test):
    rows = []
    for j, name in enumerate(lf_names):
        tr = L_train[:, j]
        va = L_valid[:, j]
        te = L_test[:, j]
        tr_conflict = (tr != -1) & ((L_train != -1) & (L_train != tr[:, None])).any(axis=1)
        va_mask = va != -1
        te_mask = te != -1
        rows.append({
            "lf_name": name,
            "train_votes": int((tr != -1).sum()),
            "train_ham_votes": int((tr == 0).sum()),
            "train_spam_votes": int((tr == 1).sum()),
            "train_coverage": float((tr != -1).mean()),
            "train_conflict_rate": float(tr_conflict.mean()),
            "valid_votes": int(va_mask.sum()),
            "valid_accuracy": float((va[va_mask] == gold_valid[va_mask]).mean()) if va_mask.any() else None,
            "test_votes": int(te_mask.sum()),
            "test_accuracy": float((te[te_mask] == gold_test[te_mask]).mean()) if te_mask.any() else None,
        })
    return rows


def save_votes_csv(splits, lf_names, L_by_split):
    rows = []
    for split in ("train", "valid", "test"):
        L = L_by_split[split]
        for row, votes in zip(splits[split], L):
            item = {
                "split": split,
                "id": row["id"],
                "gold_label": row.get("label", ""),
                "text": row["text"],
            }
            for name, vote in zip(lf_names, votes):
                item[name] = int(vote)
            rows.append(item)
    write_csv(
        EXP_DIR / "results" / "lf_votes.csv",
        rows,
        ["split", "id", "gold_label", "text", *lf_names],
    )


def save_weak_labels_csv(path: Path, splits, preds_probs_by_split):
    rows = []
    for split in ("train", "valid", "test"):
        preds, probs = preds_probs_by_split[split]
        for row, pred, prob in zip(splits[split], preds, probs):
            rows.append({
                "split": split,
                "id": row["id"],
                "gold_label": row.get("label", ""),
                "weak_label": ID_TO_LABEL[int(pred)],
                "prob_ham": f"{float(prob[0]):.6f}",
                "prob_spam": f"{float(prob[1]):.6f}",
                "text": row["text"],
            })
    write_csv(
        path,
        rows,
        ["split", "id", "gold_label", "weak_label", "prob_ham", "prob_spam", "text"],
    )


def score_predictions(rows, predictions):
    gold = np.asarray([LABEL_TO_ID[row["label"]] for row in rows], dtype=int)
    return {
        **classification_metrics(gold, predictions),
        "confusion_matrix": confusion_matrix(gold, predictions, labels=[0, 1]).tolist(),
    }


def save_lr_predictions_csv(path: Path, split_name, rows, probs):
    out_rows = []
    for row, prob in zip(rows, probs):
        pred = int(np.argmax(prob))
        out_rows.append({
            "split": split_name,
            "id": row["id"],
            "gold_label": row["label"],
            "predicted_label": CLASS_NAMES[pred],
            "prob_ham": f"{float(prob[0]):.6f}",
            "prob_spam": f"{float(prob[1]):.6f}",
            "text": row["text"],
        })
    write_csv(
        path,
        out_rows,
        ["split", "id", "gold_label", "predicted_label", "prob_ham", "prob_spam", "text"],
    )


def train_and_eval_lr(agg_name, splits, train_weak_labels, agg_dir: Path, upstream_meta: dict):
    train_rows, targets = [], []
    counts = Counter()
    for row, weak_id in zip(splits["train"], train_weak_labels):
        counts[ID_TO_LABEL[int(weak_id)]] += 1
        if int(weak_id) != -1:
            train_rows.append(row)
            targets.append(int(weak_id))
    targets = np.asarray(targets, dtype=int)

    lr_dir = agg_dir / "tfidf_lr_results"
    lr_dir.mkdir(parents=True, exist_ok=True)

    train_info = {
        "total": len(splits["train"]),
        "used": len(train_rows),
        "abstained_removed": counts["abstain"],
        "ham": counts["ham"],
        "spam": counts["spam"],
    }
    if set(targets.tolist()) != {0, 1}:
        result = {
            "status": "skipped_missing_class",
            "aggregator": agg_name,
            "train": train_info,
            "error": f"非弃权训练伪标签仅包含类别 {sorted(set(targets.tolist()))}，无法训练二分类 LR",
        }
        (lr_dir / "metrics.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return result

    vectorizer = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), max_features=100000, sublinear_tf=True
    )
    x_train = vectorizer.fit_transform([row["text"] for row in train_rows])
    x_valid = vectorizer.transform([row["text"] for row in splits["valid"]])
    x_test = vectorizer.transform([row["text"] for row in splits["test"]])

    tuning = []
    models_by_c = {}
    best_model, best_score = None, -1.0
    for c_value in C_VALUES:
        model = LogisticRegression(
            C=c_value, solver="liblinear", max_iter=2000, random_state=SEED
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(x_train, targets)
        valid_score = score_predictions(splits["valid"], model.predict(x_valid))
        test_score = score_predictions(splits["test"], model.predict(x_test))
        models_by_c[c_value] = model
        tuning.append({
            "C": c_value,
            "valid_spam_f1": valid_score["spam"]["f1"],
            "valid_macro_f1": valid_score["macro_f1"],
            "valid_accuracy": valid_score["accuracy"],
            "test_spam_f1": test_score["spam"]["f1"],
            "test_macro_f1": test_score["macro_f1"],
            "test_accuracy": test_score["accuracy"],
        })
        if valid_score["spam"]["f1"] > best_score:
            best_model, best_score = model, valid_score["spam"]["f1"]

    tuned_pipeline = Pipeline([("tfidf", vectorizer), ("logreg", best_model)])
    fixed_pipeline = Pipeline([("tfidf", vectorizer), ("logreg", models_by_c[FIXED_C])])

    tuned_valid_probs = tuned_pipeline.predict_proba([row["text"] for row in splits["valid"]])
    tuned_test_probs = tuned_pipeline.predict_proba([row["text"] for row in splits["test"]])
    fixed_valid_probs = fixed_pipeline.predict_proba([row["text"] for row in splits["valid"]])
    fixed_test_probs = fixed_pipeline.predict_proba([row["text"] for row in splits["test"]])

    result = {
        "status": "ok",
        "source": f"benchmark/{SOURCE_NAME}/versions/{SOURCE_VERSION}/lfs.py",
        "target": TARGET_NAME,
        "aggregator": agg_name,
        "model": "tfidf_logistic_regression",
        "train": train_info,
        "config": {
            "sklearn_version": sklearn.__version__,
            "vectorizer": {
                "analyzer": "word",
                "ngram_range": [1, 2],
                "max_features": 100000,
                "sublinear_tf": True,
                "vocabulary_size": len(vectorizer.vocabulary_),
            },
            "logistic_regression_valid_tuned": {
                "C": best_model.C,
                "solver": "liblinear",
                "max_iter": 2000,
                "random_state": SEED,
                "selection": "target valid spam F1 (benchmark-aligned)",
            },
            "logistic_regression_fixed_c1": {
                "C": FIXED_C,
                "solver": "liblinear",
                "max_iter": 2000,
                "random_state": SEED,
                "selection": "fixed C=1.0 (strict zero target gold labels)",
            },
            "upstream": upstream_meta,
        },
        "tuning": tuning,
        "valid_tuned": {
            "C": best_model.C,
            "valid": score_predictions(splits["valid"], np.argmax(tuned_valid_probs, axis=1)),
            "test": score_predictions(splits["test"], np.argmax(tuned_test_probs, axis=1)),
        },
        "fixed_c1": {
            "C": FIXED_C,
            "valid": score_predictions(splits["valid"], np.argmax(fixed_valid_probs, axis=1)),
            "test": score_predictions(splits["test"], np.argmax(fixed_test_probs, axis=1)),
        },
    }

    joblib.dump(tuned_pipeline, lr_dir / "model_valid_tuned.joblib")
    joblib.dump(fixed_pipeline, lr_dir / "model_fixed_c1.joblib")
    save_lr_predictions_csv(lr_dir / "test_predictions_valid_tuned.csv", "test", splits["test"], tuned_test_probs)
    save_lr_predictions_csv(lr_dir / "test_predictions_fixed_c1.csv", "test", splits["test"], fixed_test_probs)
    (lr_dir / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def evaluate_direct_source_lr(splits):
    """对照基线：直接拿源域训练好的 LR 模型在目标域测试集推理（不在目标域重训）。"""
    out_dir = EXP_DIR / "direct_source_lr"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for agg in ("simple_vote", "Snorkel"):
        model_path = (
            SOURCE_BENCHMARK_DIR
            / "versions"
            / SOURCE_VERSION
            / agg
            / "tfidf_lr_results"
            / "model.joblib"
        )
        pipeline = joblib.load(model_path)
        valid_probs = pipeline.predict_proba([row["text"] for row in splits["valid"]])
        test_probs = pipeline.predict_proba([row["text"] for row in splits["test"]])
        results[agg] = {
            "source_model": str(model_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "valid": score_predictions(splits["valid"], np.argmax(valid_probs, axis=1)),
            "test": score_predictions(splits["test"], np.argmax(test_probs, axis=1)),
        }
        save_lr_predictions_csv(out_dir / f"{agg}_test_predictions.csv", "test", splits["test"], test_probs)
    (out_dir / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return results


def load_indomain_upper_bound():
    bounds = {}
    for agg in ("simple_vote", "Snorkel"):
        lr_metrics = json.loads(
            (
                TARGET_BENCHMARK_DIR
                / "versions"
                / TARGET_INDOMAIN_VERSION
                / agg
                / "tfidf_lr_results"
                / "metrics.json"
            ).read_text(encoding="utf-8")
        )
        weak_metrics = json.loads(
            (
                TARGET_BENCHMARK_DIR
                / "versions"
                / TARGET_INDOMAIN_VERSION
                / agg
                / "metrics.json"
            ).read_text(encoding="utf-8")
        )
        bounds[agg] = {
            "train_lf_coverage": weak_metrics["train"]["lf_coverage"],
            "train_output_coverage": weak_metrics["train"]["coverage"],
            "test_weak_coverage": weak_metrics["test"]["coverage"],
            "test_lr_accuracy": lr_metrics["test"]["accuracy"],
            "test_lr_macro_f1": lr_metrics["test"]["macro_f1"],
            "test_lr_spam_f1": lr_metrics["test"]["spam"]["f1"],
            "best_C": lr_metrics["config"]["logistic_regression"]["C"],
        }
    return bounds


def write_report(lfs_hash, lf_quality_rows, agg_summaries, direct_lr, indomain_bounds):
    sv_bound = indomain_bounds["simple_vote"]
    sn_bound = indomain_bounds["Snorkel"]

    lines = [
        f"# 标注脚本泛化性分析：{SOURCE_NAME} → {TARGET_NAME}",
        "",
        "## 1. 实验设置与零修改校验",
        "",
        f"- **源域脚本（Source Script_A）**：`benchmark/{SOURCE_NAME}/versions/{SOURCE_VERSION}/lfs.py`",
        f"- **本地冻结副本**：`{EXP_DIR.name}/lfs.py`（**不改一行代码**，字节级完全一致）",
        f"- **SHA-256 校验值**：`{lfs_hash}`（校验通过）",
        f"- **目标域数据集（Target Dataset）**：`benchmark/{TARGET_NAME}/data/`（训练集仅无标签文本，测试集为黄金测试集 Gold Test Set）",
        f"- **目标域同域上界（In-Domain Upper Bound）**：`benchmark/{TARGET_NAME}/versions/{TARGET_INDOMAIN_VERSION}` 对应下游 LR 指标",
        "",
        "## 2. 核心结果：目标域黄金测试集 LR 性能及下降幅度",
        "",
        "> 说明：为了兼顾严格零目标域标注与论文表 5.1 同口径对比，同时报告 **严格零目标域金标（固定 `C=1.0`）** 与 **与主实验同口径（目标域验证集选 `C ∈ {0.1, 1.0, 10.0}`）** 两组下游 LR 结果；并加入 **直接迁移源域 LR 模型** 作为对照。",
        "",
        "| 组别 / 迁移方式 | 聚合器 | 目标域训练覆盖率 | 选用 C | Test Accuracy | Test Macro-F1 | Test Spam F1 | 相对同域上界 ΔAcc | 相对同域上界 ΔMacro-F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **目标域同域上界（{TARGET_NAME} → {TARGET_NAME}）** | simple_vote | {percent(sv_bound['train_output_coverage'])} | {sv_bound['best_C']:g} | **{percent(sv_bound['test_lr_accuracy'])}** | **{percent(sv_bound['test_lr_macro_f1'])}** | {percent(sv_bound['test_lr_spam_f1'])} | 0.00 pp | 0.00 pp |",
        f"| **目标域同域上界（{TARGET_NAME} → {TARGET_NAME}）** | Snorkel | {percent(sn_bound['train_output_coverage'])} | {sn_bound['best_C']:g} | **{percent(sn_bound['test_lr_accuracy'])}** | **{percent(sn_bound['test_lr_macro_f1'])}** | {percent(sn_bound['test_lr_spam_f1'])} | 0.00 pp | 0.00 pp |",
    ]

    for agg in ("simple_vote", "Snorkel"):
        bound = indomain_bounds[agg]
        dlr = direct_lr[agg]["test"]
        lines.append(
            f"| 对照：直接迁移源域 LR（不在目标域重训） | {agg} | — | — | "
            f"{percent(dlr['accuracy'])} | {percent(dlr['macro_f1'])} | {percent(dlr['spam']['f1'])} | "
            f"{signed_pp(dlr['accuracy'] - bound['test_lr_accuracy'])} | "
            f"{signed_pp(dlr['macro_f1'] - bound['test_lr_macro_f1'])} |"
        )

    label_map = {
        "simple_vote": ("simple_vote", "simple_vote（零目标域金标）"),
        "Snorkel_uniform": ("Snorkel", "Snorkel（均匀先验，零目标域金标）"),
        "Snorkel_valid_prior": ("Snorkel", "Snorkel（目标域验证先验，主实验口径）"),
    }
    for key, (bound_key, display_agg) in label_map.items():
        bound = indomain_bounds[bound_key]
        info = agg_summaries[key]
        cov = info["weak"]["train"]["coverage"]
        lr = info["lr"]
        if lr["status"] != "ok":
            lines.append(
                f"| **本文：Script_A → 目标域伪标签训 LR** | {display_agg} | {percent(cov)} | — | — | — | — | 无法训练（单类缺失） | — |"
            )
            continue
        f_test = lr["fixed_c1"]["test"]
        t_test = lr["valid_tuned"]["test"]
        lines.append(
            f"| **本文：Script_A → 目标域伪标签训 LR（固定 C=1.0）** | {display_agg} | {percent(cov)} | 1 | "
            f"**{percent(f_test['accuracy'])}** | **{percent(f_test['macro_f1'])}** | {percent(f_test['spam']['f1'])} | "
            f"**{signed_pp(f_test['accuracy'] - bound['test_lr_accuracy'])}** | "
            f"**{signed_pp(f_test['macro_f1'] - bound['test_lr_macro_f1'])}** |"
        )
        lines.append(
            f"| **本文：Script_A → 目标域伪标签训 LR（验证集选 C）** | {display_agg} | {percent(cov)} | {lr['valid_tuned']['C']:g} | "
            f"**{percent(t_test['accuracy'])}** | **{percent(t_test['macro_f1'])}** | {percent(t_test['spam']['f1'])} | "
            f"**{signed_pp(t_test['accuracy'] - bound['test_lr_accuracy'])}** | "
            f"**{signed_pp(t_test['macro_f1'] - bound['test_lr_macro_f1'])}** |"
        )

    lines.extend([
        "",
        "## 3. 目标域伪标签质量与覆盖统计",
        "",
        "| 聚合器 | 训练集样本数 | LF 覆盖率 | 聚合输出覆盖率 | 伪标签 ham 数 | 伪标签 spam 数 | 冲突率 | 测试集规则直接覆盖率 | 测试集已覆盖准确率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for key, (_, display_agg) in label_map.items():
        w = agg_summaries[key]["weak"]
        tr = w["train"]
        te = w["test"]
        lines.append(
            f"| {display_agg} | {tr['n_samples']} | {percent(tr['lf_coverage'])} | {percent(tr['coverage'])} | "
            f"{tr['n_ham']} | {tr['n_spam']} | {percent(tr['conflict_rate'])} | "
            f"{percent(te['coverage'])} | {percent(te['covered_only']['accuracy'])} |"
        )

    lines.extend([
        "",
        "## 4. 单条 LF 跨领域触发分析（按目标域训练集覆盖率降序）",
        "",
        "| LF 名称 | 目标训练集命中数 | 投 ham | 投 spam | 目标训练集覆盖率 | 冲突率 | 目标验证集命中 / 准确率 | 目标测试集命中 / 准确率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in sorted(lf_quality_rows, key=lambda r: (-r["train_coverage"], r["lf_name"])):
        va_str = f"{row['valid_votes']} / {percent(row['valid_accuracy'])}"
        te_str = f"{row['test_votes']} / {percent(row['test_accuracy'])}"
        lines.append(
            f"| `{row['lf_name']}` | {row['train_votes']} | {row['train_ham_votes']} | {row['train_spam_votes']} | "
            f"{percent(row['train_coverage'])} | {percent(row['train_conflict_rate'])} | {va_str} | {te_str} |"
        )

    (EXP_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    lfs_hash = verify_frozen_script()
    splits, split_meta = load_target_data()
    lfs = load_lfs(LOCAL_LFS_PATH)
    lf_names = [lf.__name__ for lf in lfs]

    L_by_split = {split: apply_lfs(splits[split], lfs) for split in ("train", "valid", "test")}
    gold_valid = np.asarray([LABEL_TO_ID[row["label"]] for row in splits["valid"]], dtype=int)
    gold_test = np.asarray([LABEL_TO_ID[row["label"]] for row in splits["test"]], dtype=int)

    (EXP_DIR / "results").mkdir(parents=True, exist_ok=True)
    save_votes_csv(splits, lf_names, L_by_split)
    lf_quality_rows = compute_lf_quality(
        lf_names, L_by_split["train"], L_by_split["valid"], gold_valid, L_by_split["test"], gold_test
    )
    write_csv(
        EXP_DIR / "results" / "lf_quality.csv",
        [
            {
                **r,
                "train_coverage": f"{r['train_coverage']:.6f}",
                "train_conflict_rate": f"{r['train_conflict_rate']:.6f}",
                "valid_accuracy": "" if r["valid_accuracy"] is None else f"{r['valid_accuracy']:.6f}",
                "test_accuracy": "" if r["test_accuracy"] is None else f"{r['test_accuracy']:.6f}",
            }
            for r in lf_quality_rows
        ],
        [
            "lf_name", "train_votes", "train_ham_votes", "train_spam_votes",
            "train_coverage", "train_conflict_rate",
            "valid_votes", "valid_accuracy", "test_votes", "test_accuracy",
        ],
    )

    valid_counts = np.bincount(gold_valid, minlength=2)
    valid_prior = (valid_counts / valid_counts.sum()).tolist()

    agg_configs = [
        ("simple_vote", "simple_vote", None),
        ("Snorkel_uniform", "snorkel", [0.5, 0.5]),
        ("Snorkel_valid_prior", "snorkel", valid_prior),
    ]

    agg_summaries = {}
    for agg_name, kind, class_balance in agg_configs:
        agg_dir = EXP_DIR / agg_name
        agg_dir.mkdir(parents=True, exist_ok=True)

        if kind == "simple_vote":
            preds_probs = {split: simple_vote(L_by_split[split]) for split in ("train", "valid", "test")}
            upstream_meta = {"library": "simple_vote", "class_balance_source": "not_used"}
        else:
            model, preds_probs = snorkel_fit_and_predict(
                L_by_split["train"], L_by_split["valid"], L_by_split["test"], class_balance
            )
            with (agg_dir / "snorkel_model.pkl").open("wb") as f:
                pickle.dump(model, f)
            upstream_meta = {
                "library": "snorkel",
                "version": snorkel.__version__,
                "n_epochs": 500,
                "seed": SEED,
                "class_balance": class_balance,
                "class_balance_source": "uniform_zero_gold" if agg_name == "Snorkel_uniform" else "target_valid",
            }

        save_weak_labels_csv(agg_dir / "weak_labels.csv", splits, preds_probs)
        weak_metrics = {
            "source_script": f"benchmark/{SOURCE_NAME}/versions/{SOURCE_VERSION}/lfs.py",
            "source_script_sha256": lfs_hash,
            "target_dataset": TARGET_NAME,
            "aggregator": agg_name,
            "upstream": upstream_meta,
            "train": vote_stats(L_by_split["train"], preds_probs["train"][0]),
            "valid": evaluate_weak_labels(gold_valid, preds_probs["valid"][0], agg_name),
            "test": evaluate_weak_labels(gold_test, preds_probs["test"][0], agg_name),
        }
        (agg_dir / "metrics.json").write_text(
            json.dumps(weak_metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        lr_metrics = train_and_eval_lr(
            agg_name, splits, preds_probs["train"][0], agg_dir, upstream_meta
        )
        agg_summaries[agg_name] = {"weak": weak_metrics, "lr": lr_metrics}

    direct_lr = evaluate_direct_source_lr(splits)
    indomain_bounds = load_indomain_upper_bound()

    summary = {
        "experiment": f"{SOURCE_NAME}_to_{TARGET_NAME}",
        "source_script": f"benchmark/{SOURCE_NAME}/versions/{SOURCE_VERSION}/lfs.py",
        "source_script_sha256": lfs_hash,
        "target_dataset": TARGET_NAME,
        "target_split_sha256": split_meta["csv_sha256"],
        "indomain_upper_bound": indomain_bounds,
        "direct_source_lr": direct_lr,
        "transfer": agg_summaries,
    }
    (EXP_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_report(lfs_hash, lf_quality_rows, agg_summaries, direct_lr, indomain_bounds)
    print(f"[{SOURCE_NAME} -> {TARGET_NAME}] Done! Report saved to {EXP_DIR / 'report.md'}")


if __name__ == "__main__":
    main()
