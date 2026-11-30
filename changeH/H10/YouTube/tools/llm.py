"""DeepSeek 调用、瞬时重试与有效 Token/请求耗时记录。"""

import os
from pathlib import Path
from time import perf_counter, sleep

from dotenv import load_dotenv
import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, InternalServerError, OpenAI, RateLimitError

if __package__:
    from .records import TOKEN_FIELDS, USAGE_FIELDS, append_token_rows, read_token_rows
else:
    from records import TOKEN_FIELDS, USAGE_FIELDS, append_token_rows, read_token_rows


STAGES = ("Analyzer", "Analyzer 修复", "Patcher", "Patcher 修复")
MAX_API_RETRIES = 3
RETRY_BACKOFF_SECONDS = (2.0, 4.0, 8.0)
REQUEST_TIMEOUT = httpx.Timeout(connect=15.0, read=300.0, write=30.0, pool=30.0)


class LLMAPIError(RuntimeError):
    """网络、鉴权等请求失败，不作为 LF 代码错误重试。"""


class LLMResponseError(RuntimeError):
    """API 已返回，但文本为空或生成被截断；保留文本供上层修复。"""

    def __init__(self, message, content="", finish_reason=None):
        super().__init__(message)
        self.content = content
        self.finish_reason = finish_reason


def _config(folder):
    # Each task directory sits two levels below the project root.
    for parent in Path(folder).resolve().parents:
        env_path = parent / ".env"
        if env_path.is_file():
            load_dotenv(env_path)
            break
    names = ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL")
    values = {name: os.getenv(name, "").strip() for name in names}
    # 与 v4 一致：未显式配置地址时，使用官方默认地址。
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


def _record_tokens(folder, run_id, version_name, stage, usage, elapsed):
    """仅记录 API 正常返回且包含有效总 Token 的调用；不写未知用量。"""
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
    folder.mkdir(parents=True, exist_ok=True)
    append_token_rows(folder, [row])


def call_llm(messages, version_name, stage, folder, run_id, json_mode=False, *, on_retry_overhead=None):
    """带瞬时网络/服务错误退避重试；只记录成功返回的 Token 与请求耗时。"""
    if stage not in STAGES:
        raise ValueError(f"未知模型调用阶段：{stage}")
    config = _config(folder)
    request = {
        "model": config["DEEPSEEK_MODEL"],
        "messages": messages,
        "temperature": 0.1,
    }
    if json_mode:
        request["response_format"] = {"type": "json_object"}

    response = None
    elapsed = 0.0
    for attempt in range(MAX_API_RETRIES + 1):
        started = perf_counter()
        try:
            # 每次尝试使用独立客户端，避免在瞬断后复用失效连接。
            with OpenAI(api_key=config["DEEPSEEK_API_KEY"],
                        base_url=config["DEEPSEEK_BASE_URL"],
                        max_retries=0, timeout=REQUEST_TIMEOUT) as client:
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
            # 不把请求头、响应正文或密钥写入错误日志。
            raise LLMAPIError(f"{stage} 调用失败（{_format_api_error(error)}）。") from None

    _record_tokens(folder, run_id, version_name, stage, getattr(response, "usage", None), elapsed)
    if not response.choices:
        raise LLMResponseError(f"{stage} 未返回候选内容，Token 用量已记录。")
    choice = response.choices[0]
    content = choice.message.content or ""
    if choice.finish_reason not in ("stop", None):
        raise LLMResponseError(
            f"{stage} 生成未正常结束（{choice.finish_reason}），Token 用量已记录。",
            content, choice.finish_reason)
    if not content.strip():
        raise LLMResponseError(f"{stage} 返回空文本，Token 用量已记录。", content, choice.finish_reason)
    return content


def _total_text(rows):
    known = [row["总Token"] for row in rows if row["总Token"] is not None]
    return f"{sum(known):,}" if known else "—"


def _elapsed_text(rows):
    known = [row["请求耗时（秒）"] for row in rows if row["请求耗时（秒）"] is not None]
    if not rows or len(known) != len(rows):
        return "—"
    return f"{sum(known):.2f}"


def _version_summary(rows, headers):
    lines = [
        "| 版本 | " + " | ".join(headers) + " | 本轮合计 | 本次累计 | API 耗时(s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    cumulative = []
    for version in dict.fromkeys(row["版本"] for row in rows):
        selected = [row for row in rows if row["版本"] == version]
        cumulative.extend(selected)
        values = [_total_text([row for row in selected if row["阶段"] == stage]) for stage in STAGES]
        lines.append("| " + " | ".join([
            version, *values, _total_text(selected), _total_text(cumulative), _elapsed_text(selected),
        ]) + " |")
    return lines


def show_token_summary(folder, run_id):
    """从 CSV 明细计算终端汇总（仅统计有效返回调用）。"""
    folder = Path(folder)
    rows = [row for row in read_token_rows(folder) if row["总Token"] is not None]
    current = [row for row in rows if row["运行批次"] == str(run_id)]
    history = [row for row in rows if row["运行批次"] != str(run_id)]
    lines = ["# Token 用量", "", f"本次运行批次 `{run_id}`", ""]
    if current:
        lines.extend(_version_summary(current, ("分析用量", "分析纠正用量", "修改用量", "LF 修复用量")))
    else:
        lines.append("本次暂无有效模型调用。")
    lines.extend([
        "", f"本次累计 {_total_text(current)} Token（{len(current)} 次调用）。",
        f"历史累计（不含本次） {_total_text(history)} Token（{len(history)} 次调用）。",
        f"全部累计 {_total_text(rows)} Token（{len(rows)} 次调用）。",
        "", f"完整版本效果与累计消耗见：{folder / 'report.md'}",
    ])
    print("\n".join(lines))
