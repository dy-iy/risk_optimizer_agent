"""版本汇总、耗时与 Token 日志管理、修改说明和错误记录。"""

import argparse
from collections import defaultdict, deque
import csv
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

if __package__:
    from .impact import AGGREGATORS
    from .task import CARDINALITY, CLASS_NAMES
else:
    from task import CARDINALITY, CLASS_NAMES
    from impact import AGGREGATORS


TIMING_FIELDS = ("运行批次", "阶段", "版本", "状态", "耗时（秒）")
USAGE_FIELDS = ("输入Token", "输出Token", "总Token")
LEGACY_TOKEN_FIELDS = ("运行批次", "版本", "阶段", *USAGE_FIELDS, "状态")
TOKEN_FIELDS = (*LEGACY_TOKEN_FIELDS, "请求耗时（秒）")
VERSION_PATTERN = re.compile(r"v[1-9]\d*")


@dataclass
class WorkflowTiming:
    """记录已完成阶段的墙钟耗时；自动扣除 API 重试等待，且不记录失败/中断耗时。"""

    folder: Path
    run_id: str
    initial_version: str
    _started: float = field(default_factory=perf_counter, init=False)
    _run_excluded: float = field(default=0.0, init=False)
    _active: tuple[str, str, float] | None = field(default=None, init=False)
    _active_excluded: float = field(default=0.0, init=False)
    _rows: list[dict] = field(default_factory=list, init=False)
    aborted_version: str | None = field(default=None, init=False)

    def start_stage(self, stage, version):
        self._active = stage, version, perf_counter()
        self._active_excluded = 0.0

    def exclude_elapsed(self, seconds):
        """从当前阶段与整次运行中扣除失败 API 请求与退避等待耗时。"""
        if seconds > 0:
            self._run_excluded += seconds
            if self._active is not None:
                self._active_excluded += seconds

    def _add_row(self, stage, version, elapsed, status):
        row = dict(zip(TIMING_FIELDS, (
            self.run_id, stage, version, status, f"{max(0.0, elapsed):.6f}",
        )))
        self._rows.append(row)
        append_timings(self.folder, [row])
        return row

    def finish_stage(self, status="完成"):
        if self._active is None:
            return None
        stage, version, started = self._active
        excluded = self._active_excluded
        self._active = None
        self._active_excluded = 0.0
        if status != "完成":
            if stage == "迭代":
                self.aborted_version = version
            return None
        return self._add_row(stage, version, perf_counter() - started - excluded, status)

    def finish_run(self, status):
        self.finish_stage(status)
        if status == "完成":
            self._add_row("整次运行", self.initial_version,
                          perf_counter() - self._started - self._run_excluded, status)
        if self._rows:
            print("\n工作流有效耗时（秒）", flush=True)
            for row in self._rows:
                print(f"{row['阶段']} · {row['版本']} · {row['状态']} · {row['耗时（秒）']}", flush=True)


def _write_csv_rows(path, fields, rows):
    """完整重写 CSV，使用 UTF-8 BOM 并刷盘。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())


def append_log_rows(path, fields, rows):
    """追加 CSV 明细。首次写入使用 UTF-8 BOM，便于读取中文表头。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or not path.stat().st_size
    if not new_file:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if next(csv.reader(stream), None) != list(fields):
                raise ValueError(f"{path.name} 表头有误。")
    with path.open("a", encoding="utf-8-sig" if new_file else "utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())


def append_timings(folder, timings):
    append_log_rows(Path(folder) / "timing.csv", TIMING_FIELDS, timings)


def _read_raw_csv(path, allowed_headers, error_message):
    if not path.is_file() or not path.stat().st_size:
        return None, []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames
        if header not in allowed_headers:
            raise ValueError(error_message)
        return header, list(reader)


def read_token_rows(folder):
    """读取 tokens.csv，兼容旧版 7 列与新版 8 列（含请求耗时）格式。"""
    path = Path(folder) / "tokens.csv"
    _, raw_rows = _read_raw_csv(
        path,
        (list(TOKEN_FIELDS), list(LEGACY_TOKEN_FIELDS)),
        "tokens.csv 表头有误。",
    )
    rows = []
    for raw in raw_rows:
        row = dict(raw)
        for field_name in USAGE_FIELDS:
            value = (row.get(field_name) or "").strip()
            row[field_name] = int(value) if value else None
        elapsed = (row.get("请求耗时（秒）") or "").strip()
        row["请求耗时（秒）"] = float(elapsed) if elapsed else None
        rows.append(row)
    return rows


def read_timing_rows(folder):
    """读取 timing.csv。"""
    path = Path(folder) / "timing.csv"
    _, raw_rows = _read_raw_csv(path, (list(TIMING_FIELDS),), "timing.csv 表头有误。")
    rows = []
    for raw in raw_rows:
        row = dict(raw)
        elapsed = (row.get("耗时（秒）") or "").strip()
        row["耗时（秒）"] = float(elapsed) if elapsed else None
        rows.append(row)
    return rows


def migrate_cost_logs(folder, *, clean_failed=False):
    """将旧版 7 列 tokens.csv 与混排的 API timing 记录迁移到统一格式；可选清理历史失败/未知记录。"""
    folder = Path(folder)
    tokens_path = folder / "tokens.csv"
    timing_path = folder / "timing.csv"
    token_header, token_rows = _read_raw_csv(
        tokens_path,
        (list(TOKEN_FIELDS), list(LEGACY_TOKEN_FIELDS)),
        "tokens.csv 表头有误。",
    )
    timing_header, timing_rows = _read_raw_csv(
        timing_path,
        (list(TIMING_FIELDS),),
        "timing.csv 表头有误。",
    )

    api_queues = defaultdict(deque)
    workflow_timings = []
    migrated_api_count = 0
    for row in timing_rows:
        stage = row.get("阶段", "")
        if stage.startswith("API / "):
            key = (row["运行批次"], row["版本"], stage.removeprefix("API / "), row["状态"])
            api_queues[key].append(row)
        else:
            workflow_timings.append(row)

    tokens_changed = token_header == list(LEGACY_TOKEN_FIELDS)
    normalized_tokens = []
    for row in token_rows:
        item = {field_name: row.get(field_name, "") for field_name in TOKEN_FIELDS}
        key = (item["运行批次"], item["版本"], item["阶段"], item["状态"])
        if not item["请求耗时（秒）"] and api_queues[key]:
            matched = api_queues[key].popleft()
            item["请求耗时（秒）"] = matched["耗时（秒）"]
            tokens_changed = True
            migrated_api_count += 1
        elif item["请求耗时（秒）"] and api_queues[key]:
            api_queues[key].popleft()
            migrated_api_count += 1
        if clean_failed and (not (item["总Token"] or "").strip() or (item["状态"] or "").startswith("请求失败")):
            tokens_changed = True
            continue
        normalized_tokens.append(item)

    leftover_api = [row for queue in api_queues.values() for row in queue]
    timing_changed = migrated_api_count > 0
    if clean_failed:
        filtered_workflow = [row for row in workflow_timings if row.get("状态") == "完成"]
        if len(filtered_workflow) != len(workflow_timings) or leftover_api:
            timing_changed = True
        workflow_timings = filtered_workflow
        leftover_api = []

    if tokens_changed and token_header is not None:
        _write_csv_rows(tokens_path, TOKEN_FIELDS, normalized_tokens)
    if timing_changed and timing_header is not None:
        _write_csv_rows(timing_path, TIMING_FIELDS, workflow_timings + leftover_api)
    return tokens_changed, timing_changed


def append_token_rows(folder, rows):
    """追加 API Token 与单次请求耗时记录；如遇旧表头先自动升级。"""
    folder = Path(folder)
    path = folder / "tokens.csv"
    if path.is_file() and path.stat().st_size:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), None)
        if header == list(LEGACY_TOKEN_FIELDS):
            migrate_cost_logs(folder)
    append_log_rows(path, TOKEN_FIELDS, rows)


def is_completed_version(version_dir):
    """判断版本目录是否已完成评估（v1 有 lfs.py 即可，其余版本需具备 lfs.py 与两种聚合指标）。"""
    version_dir = Path(version_dir)
    if not version_dir.is_dir() or not VERSION_PATTERN.fullmatch(version_dir.name):
        return False
    if not (version_dir / "lfs.py").is_file():
        return False
    if version_dir.name == "v1":
        return True
    return all((version_dir / aggregator / "metrics.json").is_file() for aggregator in AGGREGATORS)


def purge_version_tokens(folder, version_name):
    """清除未完成或被覆盖重建的失败候选在 tokens.csv 中的残留记录。"""
    path = Path(folder) / "tokens.csv"
    header, rows = _read_raw_csv(
        path,
        (list(TOKEN_FIELDS), list(LEGACY_TOKEN_FIELDS)),
        "tokens.csv 表头有误。",
    )
    if header is None:
        return False
    kept = [row for row in rows if row.get("版本") != version_name]
    if len(kept) == len(rows):
        return False
    fields = TOKEN_FIELDS if header == list(TOKEN_FIELDS) else LEGACY_TOKEN_FIELDS
    _write_csv_rows(path, fields, kept)
    return True


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def _format_duration_cn(seconds):
    total = round(seconds)
    if total < 60:
        return f"{seconds:.2f}s"
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}小时{minutes}分{secs}秒"
    return f"{minutes}分{secs}秒"


def _format_cumulative_token(total, missing_versions=0):
    text = f"{total:,}"
    return f"{text} (缺{missing_versions}版)" if missing_versions else text


def _version_status(version_root, version, has_metrics, failed_flag):
    decision_path = version_root / version / "results" / "decision.json"
    number = int(version[1:])
    prev_version = f"v{number - 1}" if number > 1 else None
    if decision_path.is_file():
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        base = "接受" if decision.get("accepted") else "拒绝"
        parent = decision.get("parent_version")
        if parent and parent != prev_version:
            return f"{base} (←{parent})"
        return base
    if version == "v1":
        return "起点"
    if not has_metrics:
        if failed_flag or (version_root / version / "results" / "errors.json").is_file():
            return "失败"
    return "—"


def _collect_report_rows(folder):
    """汇总各版本的测试指标、决策状态以及有效 Token 用量与时间消耗。"""
    folder = Path(folder)
    history = {}
    iterations = folder / "iterations.csv"
    if iterations.is_file():
        with iterations.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                version = row["版本"]
                aggregator = row.get("聚合器") or "Snorkel"
                if VERSION_PATTERN.fullmatch(version) and aggregator in AGGREGATORS:
                    history[version, aggregator] = [
                        row.get(f"测试集_{name}") or "—"
                        for name in ("输出覆盖率", "准确率", "Macro-F1")
                    ]

    raw_token_rows = read_token_rows(folder)
    raw_timing_rows = read_timing_rows(folder)

    # 仅统计有效返回且用量已知的调用，忽略任何历史失败/未知占位。
    valid_token_rows = [
        row for row in raw_token_rows
        if row["总Token"] is not None and not (row.get("状态") or "").startswith("请求失败")
    ]
    failed_versions = {
        row["版本"] for row in raw_token_rows
        if VERSION_PATTERN.fullmatch(row["版本"]) and (
            row["总Token"] is None or (row.get("状态") or "").startswith("请求失败")
        )
    }

    tokens_by_version = defaultdict(list)
    for row in valid_token_rows:
        if VERSION_PATTERN.fullmatch(row["版本"]):
            tokens_by_version[row["版本"]].append(row)

    legacy_api_by_version = defaultdict(list)
    iter_times = defaultdict(list)
    init_eval_by_version = defaultdict(list)
    completed_batches = set()

    for row in raw_timing_rows:
        stage = row["阶段"]
        version = row["版本"]
        status = row["状态"]
        elapsed = row["耗时（秒）"]
        if stage.startswith("API / "):
            if status == "已返回" and VERSION_PATTERN.fullmatch(version) and elapsed is not None:
                legacy_api_by_version[version].append(elapsed)
        elif stage == "迭代":
            if VERSION_PATTERN.fullmatch(version):
                if status == "完成" and elapsed is not None:
                    iter_times[version].append(elapsed)
                    completed_batches.add(row["运行批次"])
                elif status != "完成":
                    failed_versions.add(version)
        elif stage == "起点评估":
            if status == "完成" and VERSION_PATTERN.fullmatch(version) and elapsed is not None:
                init_eval_by_version[version].append(elapsed)
                completed_batches.add(row["运行批次"])

    versions = {version for version, _ in history}
    version_root = folder / "versions"
    if version_root.is_dir():
        versions.update(path.name for path in version_root.iterdir()
                        if path.is_dir() and VERSION_PATTERN.fullmatch(path.name))
    versions.update(tokens_by_version)
    versions.update(iter_times)
    if "v1" in init_eval_by_version:
        versions.add("v1")

    sorted_versions = sorted(versions, key=lambda name: int(name[1:]))
    has_any_tokens = bool(valid_token_rows)

    # 起点评估：v1 取首次完成评估耗时作为起点耗时；其余续跑/重复评估单独统计。
    v1_eval_time = init_eval_by_version["v1"][0] if init_eval_by_version.get("v1") else None
    resume_eval_seconds = sum(init_eval_by_version.get("v1", [])[1:]) + sum(
        elapsed for version, items in init_eval_by_version.items() if version != "v1" for elapsed in items
    )

    records = []
    cum_tokens = 0
    cum_missing_token_versions = 0
    cum_seconds = 0.0
    cum_time_known_any = False
    cum_missing_time_versions = 0

    for version in sorted_versions:
        metric_values = []
        has_metrics = False
        for aggregator in AGGREGATORS:
            path = version_root / version / aggregator / "metrics.json"
            if path.is_file():
                test = json.loads(path.read_text(encoding="utf-8"))["test"]
                all_samples = test["all_samples"]
                metric_values.extend(percent(value) for value in (
                    test["coverage"], all_samples["accuracy"], all_samples["macro_f1"]
                ))
                has_metrics = True
            else:
                saved = history.get((version, aggregator), ("—", "—", "—"))
                metric_values.extend(saved)
                if any(value != "—" for value in saved):
                    has_metrics = True

        status = _version_status(version_root, version, has_metrics, version in failed_versions)
        is_failed_version = (not has_metrics) and status == "失败"

        v_tokens = tokens_by_version.get(version, [])
        calls = len(v_tokens)
        known_in = [row["输入Token"] for row in v_tokens if row["输入Token"] is not None]
        known_out = [row["输出Token"] for row in v_tokens if row["输出Token"] is not None]
        known_total = [row["总Token"] for row in v_tokens if row["总Token"] is not None]

        in_sum = sum(known_in) if known_in else None
        out_sum = sum(known_out) if known_out else None
        total_sum = sum(known_total) if known_total else None

        if version in iter_times:
            version_seconds = sum(iter_times[version])
        elif version == "v1" and v1_eval_time is not None:
            version_seconds = v1_eval_time
        else:
            version_seconds = None

        known_api = [row["请求耗时（秒）"] for row in v_tokens if row["请求耗时（秒）"] is not None]
        if calls > 0 and len(known_api) == calls:
            api_seconds = sum(known_api)
        elif calls > 0 and len(legacy_api_by_version.get(version, [])) == calls:
            api_seconds = sum(legacy_api_by_version[version])
        elif version == "v1" and calls == 0 and version_seconds is not None:
            api_seconds = 0.0
        else:
            api_seconds = None

        local_seconds = (
            max(0.0, version_seconds - api_seconds)
            if version_seconds is not None and api_seconds is not None
            else None
        )

        # Token 展示与累计
        if version == "v1" and calls == 0:
            if has_metrics or version_seconds is not None or has_any_tokens:
                calls_str = "0"
                in_str = out_str = round_token_str = cum_token_str = "0"
            else:
                calls_str = in_str = out_str = round_token_str = cum_token_str = "—"
        elif calls > 0:
            cum_tokens += total_sum or 0
            calls_str = str(calls)
            in_str = "—" if in_sum is None else f"{in_sum:,}"
            out_str = "—" if out_sum is None else f"{out_sum:,}"
            round_token_str = f"{total_sum:,}"
            cum_token_str = _format_cumulative_token(cum_tokens, cum_missing_token_versions)
        elif is_failed_version:
            calls_str = in_str = out_str = round_token_str = "—"
            cum_token_str = (
                _format_cumulative_token(cum_tokens, cum_missing_token_versions)
                if has_any_tokens or cum_tokens > 0 else "—"
            )
        else:
            if has_metrics:
                cum_missing_token_versions += 1
            calls_str = in_str = out_str = round_token_str = "—"
            cum_token_str = (
                _format_cumulative_token(cum_tokens, cum_missing_token_versions)
                if has_any_tokens else "—"
            )

        # 耗时展示与累计
        if version_seconds is not None:
            cum_seconds += version_seconds
            cum_time_known_any = True
            round_time_str = f"{version_seconds:.2f}"
            cum_time_str = (
                f"{cum_seconds:.2f}"
                if cum_missing_time_versions == 0
                else f"{cum_seconds:.2f} (缺{cum_missing_time_versions}版)"
            )
        elif is_failed_version:
            round_time_str = "—"
            cum_time_str = (
                f"{cum_seconds:.2f}"
                if cum_time_known_any and cum_missing_time_versions == 0
                else (f"{cum_seconds:.2f} (缺{cum_missing_time_versions}版)" if cum_time_known_any else "—")
            )
        else:
            if has_metrics:
                cum_missing_time_versions += 1
            round_time_str = "—"
            cum_time_str = (
                f"{cum_seconds:.2f} (缺{cum_missing_time_versions}版)"
                if cum_time_known_any else "—"
            )

        records.append({
            "version": version,
            "status": status,
            "metrics": metric_values,
            "calls_str": calls_str,
            "in_str": in_str,
            "out_str": out_str,
            "round_token_str": round_token_str,
            "cum_token_str": cum_token_str,
            "api_time_str": "—" if api_seconds is None else f"{api_seconds:.2f}",
            "local_time_str": "—" if local_seconds is None else f"{local_seconds:.2f}",
            "round_time_str": round_time_str,
            "cum_time_str": cum_time_str,
        })

    summary = {
        "has_any_tokens": has_any_tokens,
        "has_any_timing": cum_time_known_any,
        "total_calls": len(valid_token_rows),
        "cum_tokens": cum_tokens,
        "cum_missing_token_versions": cum_missing_token_versions,
        "cum_seconds": cum_seconds,
        "cum_missing_time_versions": cum_missing_time_versions,
        "run_batches": len(completed_batches),
        "resume_eval_seconds": resume_eval_seconds,
    }
    return records, summary


def write_test_report(folder):
    """按版本汇总测试集效果、决策状态以及本轮/累计有效 Token 和时间消耗。"""
    folder = Path(folder)
    records, summary = _collect_report_rows(folder)

    lines = [
        f"# {folder.name} 迭代结果与消耗汇总",
        "",
        "覆盖率按非弃权输出计算，Accuracy 和 Macro-F1 采用完整测试集口径。"
        "累计 Token 与累计耗时按版本号从起点累加至当前版本（仅统计成功返回与已完成阶段，不含失败耗时和未知用量）。「—」表示尚无记录。",
        "",
    ]
    if records:
        metric_columns = [f"{aggregator} {metric}" for aggregator in AGGREGATORS
                          for metric in ("覆盖率", "Accuracy", "Macro-F1")]
        overview_columns = [*metric_columns, "本轮 Token", "累计 Token", "本轮耗时(s)", "累计耗时(s)"]
        lines.extend([
            "## 版本效果与累计消耗",
            "",
            "| 版本 | 状态 | " + " | ".join(overview_columns) + " |",
            "| --- | --- |" + " ---: |" * len(overview_columns),
        ])
        for item in records:
            lines.append("| " + " | ".join([
                item["version"], item["status"], *item["metrics"],
                item["round_token_str"], item["cum_token_str"],
                item["round_time_str"], item["cum_time_str"],
            ]) + " |")

        if summary["has_any_tokens"] or summary["has_any_timing"]:
            detail_columns = [
                "API 次数", "输入 Token", "输出 Token", "本轮 Token", "累计 Token",
                "API 耗时(s)", "本地耗时(s)", "本轮耗时(s)", "累计耗时(s)",
            ]
            lines.extend([
                "",
                "## Token 与耗时明细",
                "",
                "| 版本 | 状态 | " + " | ".join(detail_columns) + " |",
                "| --- | --- |" + " ---: |" * len(detail_columns),
            ])
            for item in records:
                lines.append("| " + " | ".join([
                    item["version"], item["status"],
                    item["calls_str"], item["in_str"], item["out_str"],
                    item["round_token_str"], item["cum_token_str"],
                    item["api_time_str"], item["local_time_str"],
                    item["round_time_str"], item["cum_time_str"],
                ]) + " |")

            parts = []
            if summary["has_any_tokens"]:
                missing_token_note = (
                    f"（缺 {summary['cum_missing_token_versions']} 版记录）"
                    if summary["cum_missing_token_versions"] else ""
                )
                parts.append(
                    f"{summary['total_calls']} 次有效 API 调用，"
                    f"累计 {summary['cum_tokens']:,} Token{missing_token_note}"
                )
            else:
                parts.append("暂无 API Token 记录")

            if summary["has_any_timing"]:
                time_notes = []
                if summary["cum_seconds"] >= 60:
                    time_notes.append(_format_duration_cn(summary["cum_seconds"]))
                if summary["cum_missing_time_versions"]:
                    time_notes.append(f"缺 {summary['cum_missing_time_versions']} 版耗时")
                time_text = f"{summary['cum_seconds']:.2f}s"
                if time_notes:
                    time_text += f"（{'，'.join(time_notes)}）"
                parts.append(f"累计有效迭代耗时 {time_text}")
            else:
                parts.append("暂无耗时记录")

            footer = "总计：" + "；".join(parts) + "。"
            if summary["resume_eval_seconds"] > 0:
                footer += f"另有 {summary['run_batches']} 个运行批次中的续跑起点复评 {summary['resume_eval_seconds']:.2f}s。"
            lines.extend(["", footer])
    else:
        lines.append("暂无评估版本。")

    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def show_result(metrics):
    for key, title in [("valid", "验证集"), ("test", "测试集")]:
        item = metrics[key]
        print(f"{metrics.get('aggregator', 'Snorkel')} / {title}：覆盖率 {percent(item['coverage'])} · 全量准确率 {percent(item['all_samples']['accuracy'])} · 全量 Macro-F1 {percent(item['all_samples']['macro_f1'])}", flush=True)


def update_iterations(folder, metrics):
    """每个版本、每种聚合器一行；测试指标不参与迭代决策。"""
    def prior_columns(model_info):
        prior = model_info.get("class_balance", [None] * CARDINALITY)
        return {
            "类别先验来源": model_info.get("class_balance_source", "fixed"),
            **{f"先验_{name}": percent(prior[i]) for i, name in enumerate(CLASS_NAMES)},
        }

    aggregator = metrics.get("aggregator", "Snorkel")
    row = {"版本": metrics["lf_version"], "聚合器": aggregator, "LF 数量": metrics["n_lfs"]}
    row.update(prior_columns(metrics["label_model"]))
    for key, title in [("valid", "验证集"), ("test", "测试集")]:
        item = metrics[key]
        full, covered = item["all_samples"], item["covered_only"]
        row[f"{title}_条数"] = item["n_samples"]
        row[f"{title}_LF 覆盖率"] = percent(item["lf_coverage"])
        row[f"{title}_输出覆盖率"] = percent(item["coverage"])
        row[f"{title}_准确率"] = percent(full["accuracy"])
        row[f"{title}_Macro-F1"] = percent(full["macro_f1"])
        row[f"{title}_已覆盖准确率"] = percent(covered["accuracy"])
        row[f"{title}_已覆盖 Macro-F1"] = percent(covered["macro_f1"])
        for label in CLASS_NAMES:
            for metric, name in [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]:
                row[f"{title}_{label} {name}"] = percent(full[label][metric])
    train = metrics["train"]
    row["训练条数"] = train["n_samples"]
    row["训练 LF 覆盖率"] = percent(train["lf_coverage"])
    row["训练冲突率"] = percent(train["conflict_rate"])
    path = folder / "iterations.csv"
    existing = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for item in csv.DictReader(stream):
                item.setdefault("聚合器", "Snorkel")
                if (item["版本"], item["聚合器"]) != (row["版本"], aggregator):
                    existing.append(item)
        for item in existing:
            metric_path = folder / "versions" / item["版本"] / item["聚合器"] / "metrics.json"
            if metric_path.exists():
                previous_metrics = json.loads(metric_path.read_text(encoding="utf-8"))
                item.update(prior_columns(previous_metrics.get("label_model", {})))
    existing.append(row)
    existing.sort(key=lambda item: (int(item["版本"][1:]), AGGREGATORS.index(item["聚合器"])))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(existing)


def write_changes(output, old_version, new_version, changes, analysis):
    reasons = {item["target"]: item["reason"] for item in analysis["operations"]}
    names = {"add": "新增", "modify": "修改", "delete": "删除"}
    lines = [f"# {old_version} → {new_version}", "", "| 操作 | LF | 原因 |", "| --- | --- | --- |"]
    lines[2:2] = [f"本轮决策：{names[analysis['action']]} LF。{analysis['summary']}", ""]
    for item in changes:
        reason = reasons[item["target"]].replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {names[item['action']]} | `{item['target']}` | {reason} |")
    (output / "changes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_error(output, stage, error, attempt=None):
    path = output / "errors.json"
    errors = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    errors.append({"stage": stage, "attempt": attempt, "error": f"{type(error).__name__}: {error}"})
    path.write_text(json.dumps(errors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="刷新任务目录的 report.md，并可选迁移/清理日志。")
    parser.add_argument("--migrate", action="store_true", help="将旧版 tokens.csv 和 timing.csv 迁移到新格式")
    parser.add_argument("--clean-failed", action="store_true", help="同时清理历史失败耗时与未知用量行")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[1]
    if args.migrate or args.clean_failed:
        migrate_cost_logs(folder, clean_failed=args.clean_failed)
    write_test_report(folder)
    print(f"已更新：{folder / 'report.md'}")


if __name__ == "__main__":
    main()
