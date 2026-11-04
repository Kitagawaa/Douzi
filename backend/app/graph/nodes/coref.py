"""在意图识别之前，把用户当前消息中省略的对象和指代补充清楚。

本轮原话 + 近期对话 → 模型补全 → resolved_query，交给后续分类和检索。
用户原话仍保存在 messages 中；本节点不回答用户，也不生成检索扩展词。
"""

import asyncio
import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from app.core.memory import trim_history
from app.graph.state import ConversationState


logger = logging.getLogger(__name__)


# 最多等待 30 秒；超时后保留用户原话，继续后续流程。
COREF_TIMEOUT_SECONDS = 30

# 告诉模型如何借助历史理解当前消息：只补充有依据的信息，已完整或有歧义时保留原话。
# history 放入近期对话，question 放入本轮原话；输出一条补全后的用户消息。
COREF_PROMPT = ChatPromptTemplate.from_messages([
    ('system', '''## 角色
你是电商客服在检索/判意图之前的「问题补全器」。把用户这一轮依赖上下文才看得懂的话,结合最近几轮对话,改写成一句脱离对话也能独立看懂的完整问题。

## 规则
1. 把「它/这个/那款/这一单」等指代,依据历史补成明确实体(如「这个能退吗」+上文蓝牙耳机 → 「蓝牙耳机还能申请退货吗」)。
   指代指向某笔订单时,改写必须把订单号带上,别只补商品名——同一件商品往往有好几单,
   只给商品名下游锁不到是哪一单(如「那它能退吗」+上文订单 1001 智能猫砂盆 → 「订单 1001 的智能猫砂盆能申请退货吗」)。
2. 口语、模糊、带情绪的问法归一成简洁标准问法,保留关键实体(型号、品类、订单号、政策词)。
3. 用户这句本身已完整、指代已明确时,原样返回,不要改写,更不要引入历史里没有的信息(硬改会越改越偏)。
   问平台通用规则的问题尤其如此:「你们支持花呗分期吗」「运费怎么算」这类句子里没有任何指代,
   哪怕上文刚聊过某笔订单,也不要把订单号或商品名塞进去——绑上之后检索反而查不到通用政策。
4. 只输出改写后的一句问题本身,不要解释、不要加引号。
5. 用户明确要求换一单但没有提供新订单号时，保持原话，不把旧订单号当成新选择。'''),
    ('human', '最近对话：\n{history}\n\n当前用户消息：{question}\n\n补全后的用户消息：'),
])


async def coref(state: ConversationState, *, model: BaseChatModel) -> dict:
    """读取会话中的当前消息和历史，生成供意图识别使用的完整问题。

    没有可用历史时直接保留原话；有历史时调用传入的模型补全指代和省略内容。
    返回 resolved_query 和本节点的执行记录，不修改传入的消息或状态。
    模型调用失败或输出无效时保留原话；用户取消请求时仍正常中止执行。
    """

    # 1. 最后一条消息应是本轮用户输入；先确认消息类型和正文，再取出原话。
    messages = state["messages"]
    message = messages[-1] if messages else None
    if (
        not isinstance(message, HumanMessage)
        or not isinstance(message.content, str)
        or not message.content.strip()
    ):
        raise ValueError("最后一条消息必须是非空的用户文本。")
    question = message.content

    # 2. 从本轮消息之前的对话中，筛出用户和客服正文，供模型理解“它”“这个”等指代。
    # 工具申请、工具结果和系统消息不参与；最多保留六条，再按 2000 token 预算裁剪。
    history = [
        item for item in messages[:-1]
        if isinstance(item, (HumanMessage, AIMessage))
        and isinstance(item.content, str) and item.content.strip()
        and not (isinstance(item, AIMessage) and (item.tool_calls or item.invalid_tool_calls))
    ]
    history = trim_history(history[-6:], max_tokens=2000)

    # 3. 先准备原话作为默认结果，无历史或补全失败时都可继续使用。
    # trace 记录本节点的处理结果：passthrough 原样保留、rewrite 已补全、fallback 失败回退。
    trace = {"node": "coref", "outcome": "passthrough"}
    update = {"resolved_query": question, "trace": [*state["trace"], trace]}
    # 没有上下文可用于补全，直接把原话交给后续意图识别。
    if not history:
        return update

    try:
        # 4. 把历史和当前原话交给模型，例如将“它到哪了”补全为“订单1001到哪了”。
        rewriter = COREF_PROMPT | model.bind(stream=False)
        # 历史作为待补全的文本传入，避免模型把这次内部处理当作继续回复客户。
        history_text = '\n'.join(
            f"{'用户' if isinstance(item, HumanMessage) else '客服'}：{item.content}"
            for item in history
        )
        reply = await asyncio.wait_for(
            rewriter.ainvoke({"history": history_text, "question": question}),
            timeout=COREF_TIMEOUT_SECONDS,
        )
        # 5. reply 是模型返回的消息，先确认其正文是文本，才能提取补全后的问题。
        if not isinstance(reply, AIMessage) or not isinstance(reply.content, str):
            raise ValueError("指代补全未返回文本。")
        resolved_query = reply.content.strip()

        # 空内容或被截断的文本不能用于后续分类，此时回退用户原话。
        if not resolved_query or reply.response_metadata.get("finish_reason") == "length":
            raise ValueError("指代补全未返回完整文本。")

        # 6. 仅在内容发生变化时保存补全问题；只有首尾空白变化时继续保留原话。
        # trace 已放入 update，修改它即可记录补全结果；不改动原始 messages。
        if resolved_query != question.strip():
            update["resolved_query"] = resolved_query
            trace["outcome"] = "rewrite"
    except Exception as exc:
        # 调用超时、服务异常或结果无效时，保留默认原话，并记录失败原因的类型。
        # 用户取消请求的异常不属于 Exception，会继续向外传递以停止执行。
        logger.warning("指代补全失败，使用原话：%s", type(exc).__name__)
        trace["outcome"] = "fallback"

    # 将补全问题和执行记录交还 LangGraph，由图合并到会话状态后执行意图识别。
    return update
