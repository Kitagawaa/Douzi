"""启动 Langfuse 客户端，记录每次聊天请求和图内调用。"""

import json
import logging
import re
from contextlib import asynccontextmanager
from dataclasses import asdict, is_dataclass

from langchain_core.messages import ToolMessage
from langfuse import Langfuse, propagate_attributes
from langfuse.langchain import CallbackHandler
from pydantic import BaseModel

from app.common.config import settings


logger = logging.getLogger(__name__)
client: Langfuse | None = None

# 字典和 JSON 按字段名脱敏，普通文本按下方规则识别敏感值。
_SENSITIVE_FIELDS = {
    "authorization", "cookie", "set_cookie", "api_key", "apikey", "password",
    "access_token", "refresh_token", "secret_key", "phone", "mobile", "email",
    "address", "shipping_address", "recipient_name", "recipient_phone",
    "身份证号", "手机号", "电话", "邮箱", "收货地址", "收件人", "reasoning_content",
}
_PRIVATE_TEXT = re.compile(
    r"(?i)\bBearer\s+[\w./+\-=]+|[\w.+-]+@[\w.-]+\.[a-z]{2,}|"
    r"(?<!\d)1[3-9]\d{9}(?!\d)|(?<!\d)\d{17}[\dX](?!\d)"
)
_PRIVATE_HEADER = re.compile(r"(?im)^([ \t]*(?:authorization|proxy-authorization|(?:set-)?cookie)[ \t]*:[ \t]*)[^\r\n]+")
_INLINE_SECRET = re.compile(
    r'''(?i)(["']?(?:authorization|api[_-]?key|password|(?:access|refresh)[_-]token|secret[_-]key|cookie|收货地址)["']?\s*[:=：]\s*)'''
    r'''(?:"[^"]*"|'[^']*'|(?:Basic\s+)?[^\s,;}]+)'''
)


class ChatCallback(CallbackHandler):
    """沿用 SDK 的调用树记录，补上流式用量校正和错误脱敏。"""

    # 回调和节点在同一执行上下文里，分类节点才能给当前 trace 标记意图。
    run_inline = True

    def __init__(self, *, public_key: str):
        """绑定指定项目的 SDK 客户端，准备按模型调用编号缓存用量。"""
        super().__init__(public_key=public_key)
        self.latest_usage = {}

    def on_llm_new_token(self, token, *, run_id, **kwargs):
        """收到模型流片段时，按调用编号保存最新一份用量。"""
        message = getattr(kwargs.get("chunk"), "message", None)
        usage = getattr(message, "usage_metadata", None)
        if usage is not None:
            self.latest_usage[run_id] = usage
        super().on_llm_new_token(token, run_id=run_id, **kwargs)

    def on_llm_end(self, response, *, run_id, **kwargs):
        """模型结束时，用最后一份累计用量修正 Langfuse 的记录。"""
        usage = self.latest_usage.pop(run_id, None)
        if usage is not None and response.generations and response.generations[0]:
            # 只复制给回调用的响应，聊天流程仍用模型原来的结果。
            first, *other_generations = response.generations
            generation, *other_choices = first
            generation = generation.model_copy(update={
                "generation_info": {**(generation.generation_info or {}), "usage_metadata": usage},
            })
            response = response.model_copy(update={"generations": [[generation, *other_choices], *other_generations]})
        super().on_llm_end(response, run_id=run_id, **kwargs)

    def on_llm_error(self, error, *, run_id, **kwargs):
        """模型失败时清掉本次用量缓存，再让 SDK 记录失败。"""
        self.latest_usage.pop(run_id, None)
        super().on_llm_error(error, run_id=run_id, **kwargs)

    def _get_error_level_and_status_message(self, error):
        """沿用 SDK 判断的状态级别，状态说明只留异常类型。"""
        level, _ = super()._get_error_level_and_status_message(error)
        return level, type(error).__name__

    def on_tool_end(self, output, *, run_id, **kwargs):
        """工具结束时上报结果，失败时用通用提示代替原始错误。"""
        if isinstance(output, ToolMessage) and output.status == "error":
            # SDK 会把失败工具的输出直接用作状态说明。
            output = output.model_copy(update={"content": "工具执行失败"})
        super().on_tool_end(output, run_id=run_id, **kwargs)


callback: ChatCallback | None = None


def mask_trace_data(*, data):
    """返回给 Langfuse 上报的脱敏数据，覆盖已知字段和常见文本格式。"""
    if isinstance(data, BaseModel):
        data = data.model_dump()
    elif is_dataclass(data) and not isinstance(data, type):
        data = asdict(data)
    if isinstance(data, dict):
        return {
            key: "[已隐藏]" if str(key).lower().replace("-", "_") in _SENSITIVE_FIELDS
            else mask_trace_data(data=value)
            for key, value in data.items()
        }
    if isinstance(data, (list, tuple)):
        return [mask_trace_data(data=item) for item in data]
    if isinstance(data, str):
        if data.lstrip().startswith(("{", "[")):
            try:
                decoded = json.loads(data)
            except json.JSONDecodeError:
                pass
            else:
                return json.dumps(mask_trace_data(data=decoded), ensure_ascii=False)
        data = _PRIVATE_HEADER.sub(r'\1"[已隐藏]"', data)
        return _INLINE_SECRET.sub(r'\1"[已隐藏]"', _PRIVATE_TEXT.sub("[已隐藏]", data))
    return data


def start_tracing() -> None:
    """后端启动时，用项目地址和 Key 创建 Langfuse 客户端及图回调。"""
    global client, callback
    base_url, public_key, secret_key = (
        settings.langfuse_base_url, settings.langfuse_public_key, settings.langfuse_secret_key,
    )
    if not all((base_url, public_key, secret_key)):
        return
    try:
        client = Langfuse(base_url=base_url, public_key=public_key, secret_key=secret_key,
                          timeout=2, mask=mask_trace_data)
        callback = ChatCallback(public_key=public_key)
    except Exception as error:
        logger.warning("Langfuse 初始化失败 error_type=%s", type(error).__name__)
        stop_tracing()


def stop_tracing() -> None:
    """后端退出时关闭客户端，让 SDK 处理待上报的数据。"""
    global client, callback
    active_client, client, callback = client, None, None
    if active_client is not None:
        try:
            active_client.shutdown()
        except Exception as error:
            logger.warning("Langfuse 关闭失败 error_type=%s", type(error).__name__)


def tag_intent(intent: str, confidence: float | None) -> None:
    """在当前 trace 写入意图事件，附上分类标签和置信度。"""
    if client is None:
        return
    try:
        if client.get_current_trace_id():
            with propagate_attributes(
                metadata={"intent": intent, "intent_confidence": confidence},
                tags=[f"intent:{intent}"],
            ):
                client.create_event(name="intent-tagged")
    except Exception as error:
        logger.warning("Langfuse 意图记录失败 error_type=%s", type(error).__name__)


@asynccontextmanager
async def chat_trace(state, *, resumed: bool):
    """进入时创建本次聊天请求的根 span，退出时关闭并结束计时。

    把根 span 交给聊天服务标记落库成功或暂停。恢复请求另开一条 trace，
    沿用原会话和原始消息编号。追踪关闭时交出 None。
    """
    if client is None:
        yield None
        return

    name = "chat.resume" if resumed else "chat.start"
    failure = None
    with propagate_attributes(session_id=f"conversation:{state['conversation_id']}", trace_name=name):
        with client.start_as_current_observation(
            name=name, metadata={"turn_id": state.get("turn_id"), "status": "cancelled"},
        ) as span:
            if resumed and state.get("intent"):
                tag_intent(state["intent"], state.get("intent_confidence"))
            try:
                yield span
            except BaseException as error:
                # 先关闭 span，再抛出异常，避免 SDK 记录原始异常正文。
                failure = error
                if isinstance(error, Exception):
                    span.update(level="ERROR", metadata={"status": "error", "error_type": type(error).__name__})
    if failure is not None:
        raise failure
