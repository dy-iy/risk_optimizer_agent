"""线程安全的 DeepSeek API 调用、瞬时重试与有效 Token/耗时记录（支持 ResCo-LF 并发专家调用）。"""

import os
from pathlib import Path
import threading
from time import perf_counter, sleep

from dotenv import load_dotenv
import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)


STAGES = (
    "CoverageSynthesizer",
    "CoverageSynthesizer 修复",
    "PrecisionSurgeon",
    "PrecisionSurgeon 修复",
    "JointAgent",
    "JointAgent 修复",
    "MicroRepair",
    "MicroRepair 修复",
)

MAX_API_RETRIES = 3
RETRY_BACKOFF_SECONDS = (2.0, 4.0, 8.0)
REQUEST_TIMEOUT = httpx.Timeout(connect=15.0, read=300.0, write=30.0, pool=30.0)

_TOKEN_LOCK = threading.Lock()


class LLMAPIError(RuntimeError):
    """网络、鉴权等请求失败，不作为 LF 代码错误重试。"""


class LLMResponseError(RuntimeError):
    """API 已返回，但文本为空或生成被截断；保留文本供上层修复。"""

    def __init__(self, message, content="", finish_reason=None):
        super().__init__(message)
        self.content = content
        self.finish_reason = finish_reason


def _find_env_path(folder):
    """从任务目录逐级向上查找仓库根目录的 .env 文件。"""
    current = Path(folder).resolve()
    for candidate in (current, *current.parents):
        env_path = candidate / ".env"
        if env_path.is_file():
            return env_path
    return current.parents[1] / ".env" if len(current.parents) > 1 else current / ".env"


def _config(folder):
    load_dotenv(_find_env_path(folder))
    names = ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL")
    values = {name: os.getenv(name, "").strip() for name in names}
    values["DEEPSEEK_BASE_URL"] = values["DEEPSEEK_BASE_URL"] or "https://api.deepseek.com"
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ValueError("请在项目根目录 .env 配置：" + "、".join(missing))
    return values


def check_config(folder):
    """启动前检查配置，不请求 API，也不返回密钥。"""
    _config(folder)


def _usage_count(usage, name):
    value = getattr(usage, name, None)
    return value if type(value) is int and value >= 0 else None


def _is_retryable_api_error(error):
    if isinstance(error, (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)):
        return True
    if isinstance(error, APIStatusError):
        status = getattr(error, "status_code", None)
        return isinstance(status, int) and (status in (408, 409, 429) or status >= 500)
    return False


def _format_api_error(error):
    cause = getattr(error, "__cause__", None)
    name = type(error).__name__
    if cause is not None and type(cause).__name__ != name:
        name = f"{name} / {type(cause).__name__}"
    status = getattr(error, "status_code", None)
    detail = f"，HTTP {status}" if isinstance(status, int) else ""
    return f"{name}{detail}"


def _record_tokens(folder, run_id, version_name, stage, usage, elapsed, append_token_rows):
    """线程安全地记录有效返回且含总 Token 的调用。"""
    prompt_tokens = _usage_count(usage, "prompt_tokens")
    completion_tokens = _usage_count(usage, "completion_tokens")
    total_tokens = _usage_count(usage, "total_tokens")
    if total_tokens is None:
        return
    row = {
        "运行批次": run_id,
        "版本": version_name,
        "阶段": stage,
        "输入Token": prompt_tokens,
        "输出Token": completion_tokens,
        "总Token": total_tokens,
        "状态": "已返回",
        "请求耗时（秒）": f"{elapsed:.6f}",
    }
    folder = Path(folder)
    with _TOKEN_LOCK:
        folder.mkdir(parents=True, exist_ok=True)
        append_token_rows(folder, [row])


def call_llm(
    messages,
    version_name,
    stage,
    folder,
    run_id,
    append_token_rows,
    json_mode=False,
    *,
    temperature=0.1,
    on_retry_overhead=None,
):
    """带瞬时网络/服务错误退避重试；线程安全记录成功返回的 Token 与耗时。"""
    if stage not in STAGES:
        raise ValueError(f"未知模型调用阶段：{stage}")
    config = _config(folder)
    request = {
        "model": config["DEEPSEEK_MODEL"],
        "messages": messages,
        "temperature": temperature,
    }
    if json_mode:
        request["response_format"] = {"type": "json_object"}

    response = None
    elapsed = 0.0
    for attempt in range(MAX_API_RETRIES + 1):
        started = perf_counter()
        try:
            with OpenAI(
                api_key=config["DEEPSEEK_API_KEY"],
                base_url=config["DEEPSEEK_BASE_URL"],
                max_retries=0,
                timeout=REQUEST_TIMEOUT,
            ) as client:
                response = client.chat.completions.create(**request)
            elapsed = perf_counter() - started
            break
        except BaseException as error:
            failed_elapsed = perf_counter() - started
            if not isinstance(error, Exception):
                if on_retry_overhead is not None:
                    on_retry_overhead(failed_elapsed)
                raise
            if attempt < MAX_API_RETRIES and _is_retryable_api_error(error):
                delay = RETRY_BACKOFF_SECONDS[min(attempt, len(RETRY_BACKOFF_SECONDS) - 1)]
                print(
                    f"{stage} 请求暂时失败（{_format_api_error(error)}），"
                    f"{delay:g}s 后进行第 {attempt + 1}/{MAX_API_RETRIES} 次重试……",
                    flush=True,
                )
                sleep_started = perf_counter()
                sleep(delay)
                if on_retry_overhead is not None:
                    on_retry_overhead(failed_elapsed + (perf_counter() - sleep_started))
                continue
            if on_retry_overhead is not None:
                on_retry_overhead(failed_elapsed)
            raise LLMAPIError(f"{stage} 调用失败（{_format_api_error(error)}）。") from None

    _record_tokens(folder, run_id, version_name, stage, getattr(response, "usage", None), elapsed, append_token_rows)
    if not response.choices:
        raise LLMResponseError(f"{stage} 未返回候选内容，Token 用量已记录。")
    choice = response.choices[0]
    content = choice.message.content or ""
    if choice.finish_reason not in ("stop", None):
        raise LLMResponseError(
            f"{stage} 生成未正常结束（{choice.finish_reason}），Token 用量已记录。",
            content,
            choice.finish_reason,
        )
    if not content.strip():
        raise LLMResponseError(f"{stage} 返回空文本，Token 用量已记录。", content, choice.finish_reason)
    return content


def show_token_summary(folder, run_id, read_token_rows):
    """打印本次运行与历史的 Token 汇总。"""
    folder = Path(folder)
    rows = [row for row in read_token_rows(folder) if row["总Token"] is not None]
    current = [row for row in rows if row["运行批次"] == str(run_id)]
    history = [row for row in rows if row["运行批次"] != str(run_id)]

    def total_text(items):
        known = [r["总Token"] for r in items if r["总Token"] is not None]
        return f"{sum(known):,}" if known else "—"

    def elapsed_text(items):
        known = [r["请求耗时（秒）"] for r in items if r["请求耗时（秒）"] is not None]
        if not items or len(known) != len(items):
            return "—"
        return f"{sum(known):.2f}"

    lines = ["# ResCo-LF Token 用量", "", f"本次运行批次 `{run_id}`", ""]
    if current:
        lines.extend([
            "| 版本 | 调用次数 | 输入 Token | 输出 Token | 本轮合计 | 本次累计 | API 累计耗时(s) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        cumulative = []
        for version in dict.fromkeys(row["版本"] for row in current):
            selected = [row for row in current if row["版本"] == version]
            cumulative.extend(selected)
            in_tok = sum(r["输入Token"] for r in selected if r["输入Token"] is not None)
            out_tok = sum(r["输出Token"] for r in selected if r["输出Token"] is not None)
            lines.append(
                f"| {version} | {len(selected)} | {in_tok:,} | {out_tok:,} | "
                f"{total_text(selected)} | {total_text(cumulative)} | {elapsed_text(selected)} |"
            )
    else:
        lines.append("本次暂无有效模型调用。")
    lines.extend([
        "",
        f"本次累计 {total_text(current)} Token（{len(current)} 次调用）。",
        f"历史累计（不含本次） {total_text(history)} Token（{len(history)} 次调用）。",
        f"全部累计 {total_text(rows)} Token（{len(rows)} 次调用）。",
        "",
        f"完整版本效果与累计消耗见：{folder / 'report.md'}",
    ])
    print("\n".join(lines), flush=True)
