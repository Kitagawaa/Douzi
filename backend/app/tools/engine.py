"""执行单次白名单工具调用，并将结果统一包装为 ToolRun。"""

import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from time import perf_counter

import httpx
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as SchemaValidationError
from langchain_core.messages import ToolCall, ToolMessage
from pydantic import ValidationError
from langgraph.types import interrupt

from app.tools.registry import ToolSpec
from app.db import tool_audit_repository


logger = logging.getLogger(__name__)
AUDIT_TIMEOUT = 1.0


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
    error_code: str | None = None
    error_message: str | None = None


def _is_transient_error(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (429, 502, 503, 504)
    return isinstance(exc, (TimeoutError, ConnectionError, httpx.TransportError))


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
        tool_message=ToolMessage(
            content=json.dumps(
                {"ok": False, "error": {"code": code, "message": message}},
                ensure_ascii=False,
            ),
            name=call["name"], tool_call_id=call["id"], status="error",
        ),
        status="error",
        retry_count=retry_count,
        duration_ms=int((perf_counter() - started_at) * 1000),
        error_code=code,
        error_message=message,
    )


async def _execute_tool_call(
    call: ToolCall,
    *,
    specs: dict[str, ToolSpec],
    conversation_id: int | None = None,
) -> ToolRun:
    """执行一个工具调用；预期内错误作为 ToolMessage 回灌给模型。"""
    started_at = perf_counter()
    spec = specs.get(call["name"])
    if spec is None:
        return _failed_run(
            call,
            "unknown_tool",
            "请求的工具不存在。",
            retry_count=0,
            started_at=started_at,
        )

    # 字典 Schema 不经过 Pydantic，需要在执行前检查参数。
    if isinstance(spec.tool.args_schema, dict):
        try:
            Draft202012Validator(spec.json_schema).validate(call["args"])
        except SchemaValidationError as exc:
            return _failed_run(
                call, "invalid_arguments",
                f"工具参数不正确，字段 {exc.json_path} 不符合要求，请检查必填项、类型和取值。",
                0, started_at,
            )
        except Exception:
            return _failed_run(
                call, "execution_error", "工具参数定义异常，暂时无法查询。", 0, started_at,
            )

    max_retries = spec.max_retries if spec.permission == "read" else 0
    execution_call = call
    if call["name"] == "create_ticket" and spec.source == "builtin":
        # 内部编号覆盖同名模型参数，不允许跨会话建单或伪造调用编号。
        execution_call = {**call, "args": {**call["args"], "conversation_id": conversation_id,
                                          "tool_call_id": call["id"]}}
    for attempt in range(max_retries + 1):
        try:
            tool_message = await asyncio.wait_for(
                spec.tool.ainvoke(execution_call),
                timeout=spec.timeout,
            )
            # MCP 文本块整理为正文，保留结构化附加数据供后端处理。
            if isinstance(tool_message.content, list):
                content = "\n".join(
                    block["text"] for block in tool_message.content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
                tool_message = tool_message.model_copy(update={"content": content})
            ok = tool_message.status != "error"
            return ToolRun(
                tool_call_id=call["id"],
                name=call["name"],
                ok=ok,
                tool_message=tool_message,
                status="success" if ok else "error",
                retry_count=attempt,
                duration_ms=int((perf_counter() - started_at) * 1000),
                error_code=None if ok else "execution_error",
                error_message=None if ok else str(tool_message.content),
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
        except (TimeoutError, ConnectionError, httpx.HTTPError, ExceptionGroup) as exc:
            is_timeout = isinstance(exc, (TimeoutError, httpx.TimeoutException))
            if isinstance(exc, ExceptionGroup):
                # SDK 的并发会话会包装网络异常，只重试全部由暂时性故障组成的异常组。
                transient, other = exc.split(_is_transient_error)
                if transient is None or other is not None:
                    return _failed_run(
                        call, "execution_error", "工具执行失败，无法获得查询结果。",
                        attempt, started_at,
                    )
                is_timeout = transient.subgroup((TimeoutError, httpx.TimeoutException)) is not None
            elif not _is_transient_error(exc):
                return _failed_run(
                    call, "execution_error", "工具执行失败，无法获得查询结果。",
                    attempt, started_at,
                )
            if attempt < max_retries:
                continue
            code = "timeout" if is_timeout else "connection_error"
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
    *,
    specs: dict[str, ToolSpec],
    conversation_id: int | None = None,
    denied_calls: dict[str, str] | None = None,
    ticket_requested: bool = False,
) -> list[ToolRun]:
    """只读查询和拒绝结果同批处理，实际写操作分隔批次。"""
    runs: list[ToolRun] = []
    batch_calls: list[ToolCall] = []
    denied_calls = dict(denied_calls or {})
    invalid_runs: dict[str, ToolRun] = {}
    approved: set[str] = set()
    cancelled: set[str] = set()
    ticket_seen = False

    # 确认发生在所有执行和审计之前；恢复会重跑本函数，不能提前产生副作用。
    for call in tool_calls:
        spec = specs.get(call["name"])
        if spec is None or spec.permission != "write" or call["id"] in denied_calls:
            continue
        if (call["name"] != "create_ticket" or spec.source != "builtin"
                or not ticket_requested or conversation_id is None):
            denied_calls[call["id"]] = "当前只允许经用户确认的内置建单工具执行写操作。"
            continue
        if ticket_seen:
            denied_calls[call["id"]] = "一次确认只处理一个工单，请勿重复申请。"
            continue
        try:
            preview = spec.tool.tool_call_schema.model_validate(call["args"]).model_dump()
        except ValidationError:
            invalid_runs[call["id"]] = _failed_run(
                call, "invalid_arguments", "请补齐工单类型和问题描述。", 0, perf_counter(),
            )
            continue
        ticket_seen = True
        decision = interrupt({
            "type": "confirm_ticket", "tool_call_id": call["id"], "ticket": preview,
            "expires_at": (datetime.now(UTC) + timedelta(minutes=30)).isoformat(),
        })
        if isinstance(decision, dict) and decision.get("confirmed") is True:
            approved.add(call["id"])
        else:
            denied_calls[call["id"]] = "用户取消提交工单。"
            cancelled.add(call["id"])

    async def execute_and_audit(call: ToolCall) -> ToolRun:
        # 拒绝原因只由后端提供；被拒绝的调用不进入参数校验或工具执行。
        if call["id"] in invalid_runs:
            run = invalid_runs[call["id"]]
        elif call["id"] in denied_calls or (
            specs.get(call["name"]) is not None
            and specs[call["name"]].permission == "write" and call["id"] not in approved
        ):
            run = _failed_run(
                call, "user_cancelled" if call["id"] in cancelled else "tool_not_allowed",
                denied_calls.get(call["id"], "本次写操作未经确认。"), 0, perf_counter(),
            )
        else:
            run = await _execute_tool_call(call, specs=specs, conversation_id=conversation_id)
        spec = specs.get(call["name"])
        audit_status = "成功" if run.ok else {
            "invalid_arguments": "校验拦下", "timeout": "超时", "tool_not_allowed": "权限拒绝",
            "user_cancelled": "权限拒绝",
        }.get(run.error_code, "失败")
        # 每次调用只写最终结果，重试不会重复留行；写入失败不改变工具结果。
        try:
            await asyncio.wait_for(tool_audit_repository.add_call(
                conversation_id=conversation_id, tool_call_id=run.tool_call_id,
                tool_name=run.name, tool_source=spec.source if spec is not None else None,
                mcp_server=spec.mcp_server if spec is not None else None,
                arguments=call["args"], result_summary=run.tool_message.content,
                status=audit_status, error_message=run.error_message,
                retry_count=run.retry_count, duration_ms=run.duration_ms,
            ), timeout=AUDIT_TIMEOUT)
        except Exception as exc:
            logger.warning(
                "工具审计写入失败 conversation_id=%s tool_call_id=%s error_type=%s",
                conversation_id, run.tool_call_id, type(exc).__name__,
            )
        return run

    async def flush_batch() -> None:
        if not batch_calls:
            return
        runs.extend(
            await asyncio.gather(
                *(execute_and_audit(call) for call in batch_calls)
            )
        )
        batch_calls.clear()

    for call in tool_calls:
        spec = specs.get(call["name"])
        is_denied = call["id"] in denied_calls
        # 拒绝和未知调用不执行工具，不能阻塞前后两个查询并发启动。
        if spec is None or spec.permission == "read" or is_denied:
            batch_calls.append(call)
            continue

        await flush_batch()
        runs.append(await execute_and_audit(call))

    await flush_batch()
    return runs
