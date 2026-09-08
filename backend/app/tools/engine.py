"""执行单次白名单工具调用，并将结果统一包装为 ToolRun。"""

import asyncio
import json
from dataclasses import dataclass
from time import perf_counter

from langchain_core.messages import ToolCall, ToolMessage
from pydantic import ValidationError

from app.tools.registry import get_tool_spec


@dataclass(frozen=True)
class ToolRun:
    """一次工具调用的标准化执行结果。"""

    tool_call_id: str
    name: str
    ok: bool
    tool_message: ToolMessage
    status: str
    retry_count: int = 0
    duration_ms: int = 0


def _duration_ms(started_at: float) -> int:
    return int((perf_counter() - started_at) * 1000)


def _error_message(call: ToolCall, code: str, message: str) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(
            {"ok": False, "error": {"code": code, "message": message}},
            ensure_ascii=False,
        ),
        name=call["name"],
        tool_call_id=call["id"],
        status="error",
    )


def _failed_run(
    call: ToolCall,
    code: str,
    message: str,
    retry_count: int,
    started_at: float,
) -> ToolRun:
    return ToolRun(
        tool_call_id=call["id"],
        name=call["name"],
        ok=False,
        tool_message=_error_message(call, code, message),
        status="error",
        retry_count=retry_count,
        duration_ms=_duration_ms(started_at),
    )


async def _execute_tool_call(
    call: ToolCall,
) -> ToolRun:
    """执行一个工具调用；预期内错误作为 ToolMessage 回灌给模型。"""
    started_at = perf_counter()
    spec = get_tool_spec(call["name"])
    if spec is None:
        return _failed_run(
            call,
            "unknown_tool",
            "请求的工具不存在。",
            retry_count=0,
            started_at=started_at,
        )

    for attempt in range(spec.max_retries + 1):
        try:
            tool_message = await asyncio.wait_for(
                spec.tool.ainvoke(call),
                timeout=spec.timeout,
            )
            return ToolRun(
                tool_call_id=call["id"],
                name=call["name"],
                ok=True,
                tool_message=tool_message,
                status="success",
                retry_count=attempt,
                duration_ms=_duration_ms(started_at),
            )
        except asyncio.CancelledError:
            raise
        except ValidationError:
            return _failed_run(
                call,
                "invalid_arguments",
                "工具参数不正确，请检查必填信息。",
                retry_count=attempt,
                started_at=started_at,
            )
        except (TimeoutError, ConnectionError) as exc:
            if attempt < spec.max_retries:
                continue
            code = "timeout" if isinstance(exc, TimeoutError) else "connection_error"
            return _failed_run(
                call,
                code,
                "查询服务暂时不可用，请稍后再试。",
                retry_count=attempt,
                started_at=started_at,
            )
        except Exception:
            return _failed_run(
                call,
                "execution_error",
                "工具执行失败，无法获得查询结果。",
                retry_count=attempt,
                started_at=started_at,
            )

    raise RuntimeError("工具重试次数不能为负数")


async def execute_tool_calls(
    tool_calls: list[ToolCall],
) -> list[ToolRun]:
    """执行一个或多个工具调用；连续的只读工具并发执行。"""
    runs: list[ToolRun] = []
    read_calls: list[ToolCall] = []

    async def flush_read_calls() -> None:
        if not read_calls:
            return
        runs.extend(
            await asyncio.gather(
                *(_execute_tool_call(call) for call in read_calls)
            )
        )
        read_calls.clear()

    for call in tool_calls:
        spec = get_tool_spec(call["name"])
        if spec is not None and spec.permission == "read":
            read_calls.append(call)
            continue

        await flush_read_calls()
        runs.append(await _execute_tool_call(call))

    await flush_read_calls()
    return runs
