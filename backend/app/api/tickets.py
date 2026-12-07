"""接收用户确认的表单，创建待处理工单。"""

import logging

from fastapi import APIRouter, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from app.db import conversation_repository
from app.schemas.chat import CreateTicketRequest
from app.tools.builtin.orders import MOCK_ORDERS


router = APIRouter(prefix="/api/tickets", tags=["tickets"])
logger = logging.getLogger(__name__)


@router.post("")
async def create_ticket(req: CreateTicketRequest) -> dict:
    """检查会话归属和表单内容，提交成功后返回实际工单号。"""
    try:
        conversation = await conversation_repository.get_conversation(req.conversation_id)
        if conversation is None:
            raise HTTPException(404, "会话不存在，请重新发起咨询。")
        if conversation.user_id != req.user_id:
            raise HTTPException(403, "无法访问该会话。")
        if req.ticket_type == "退款" and (not req.order_id or not req.reason):
            raise HTTPException(400, "退款工单需要订单号和退款原因。")

        description = req.description
        if req.order_id:
            order = next((item for item in MOCK_ORDERS if item["order_id"] == req.order_id), None)
            if order is None:
                raise HTTPException(400, "未找到该模拟订单。")
            description = f"模拟订单：{order['order_id']}，商品：{order['product_name']}\n{description}"
        if req.ticket_type == "退款":
            description = f"退款原因：{req.reason}\n{description}"
        ticket = await conversation_repository.create_ticket(
            req.conversation_id, description, req.ticket_type,
        )
        return {"ticket_no": ticket.ticket_no, "status": ticket.status}
    except SQLAlchemyError as exc:
        logger.exception("工单创建失败")
        raise HTTPException(503, "工单创建失败，请稍后重试。") from exc
