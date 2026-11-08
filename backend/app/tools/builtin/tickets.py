"""创建已确认的工单，或提供原有表单与转人工入口。"""

from typing import Annotated, Literal

from langchain.tools import tool
from langchain_core.tools import InjectedToolArg
from pydantic import Field, StringConstraints

from app.db import conversation_repository


@tool
async def show_ticket_form() -> str:
    """订单和政策支持退款或售后申请时，提供创建工单的表单入口。
    用户提交表单后才创建工单，本次调用不写库。信息或政策不足时不要调用。
    """
    return "已提供创建工单入口。请说明申请依据，引导用户点击按钮填写并提交；当前尚未建单或退款。"


@tool
async def create_ticket(
    ticket_type: Literal["退款", "售后", "投诉", "咨询"],
    description: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1),
                           Field(description="用户已说明的问题，不编造；缺少问题描述时先追问")],
    conversation_id: Annotated[int, InjectedToolArg],
    tool_call_id: Annotated[str, InjectedToolArg],
) -> dict:
    """用户明确要求建单且问题描述齐全时申请创建工单；系统会先展示预览，用户确认后才真正提交。"""
    ticket = await conversation_repository.create_ticket(
        conversation_id, description, ticket_type, tool_call_id=tool_call_id,
    )
    return {"ticket_no": ticket.ticket_no, "status": ticket.status}


@tool
async def transfer_human() -> str:
    """无法继续处理、缺少政策依据、需要人工核实或用户不愿继续补充时，提供转人工按钮。
    任何业务意图都可使用，无需订单号或政策证据；只提供按钮，不代表已接通人工。
    """
    return "已提供转人工按钮。请简要说明原因，引导用户点击；当前尚未转接人工。"
