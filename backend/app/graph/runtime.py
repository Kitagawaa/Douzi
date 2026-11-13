"""运行一轮客服图，将运行结果整理成聊天服务能够处理的事件。

数据流：service 提供 State、图和配置 → 本文件运行图、产生事件 → service 保存消息或转发给前端。
图同时提供模型文字片段和节点执行结果；本文件只把 Agent 模型节点的普通文字作为实时答复发送。
"""

import json
import logging
from time import perf_counter

from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from app.core.citations import Citation
from app.graph.state import ConversationState, SuggestedAction
from app.graph.routing import route_by_intent
from app.tools.registry import ToolSpec


logger = logging.getLogger("agent")


class GraphEvent(TypedDict, total=False):
    """聊天事件的字典格式说明，各类事件使用不同字段。

    内部事件 assistant_tool_calls、tool_result、answer 携带 message，交给 service 保存数据库。
    公开事件交给 service 转发；interrupt 表示选单暂停，order_selected 表示选单已接受。
    total=False 表示无需每条事件都带齐全部字段，例如 delta 只使用 event 和 text。
    """

    event: Literal[
        "assistant_tool_calls", "tool_result", "answer",
        "tool", "citations", "delta", "actions", "done", "interrupt", "order_selected",
    ]
    name: str
    label: str
    text: str
    items: list[Citation] | list[SuggestedAction]
    message: AIMessage | ToolMessage
    interrupt_id: str
    type: str
    orders: list[dict]
    expires_at: str
    order: dict
    ticket: dict


async def stream_graph(
    state: ConversationState,
    *,
    graph: CompiledStateGraph,
    config: RunnableConfig,
    resume: Command | None = None,
    specs: dict[str, ToolSpec],
) -> AsyncIterator[GraphEvent]:
    """执行完整客服流程，通过 yield 逐条向聊天服务返回事件。

    生成答案时逐段返回 delta；成功结束后返回 answer 供保存，再返回 done。选单暂停只返回 interrupt。
    本函数的调用方是 services/chat.py，具体节点顺序由 build.py 中的连线决定。
    """
    # 1. 图已由 service 准备好，这里只记录本轮待转发的结果。
    citations = []  # 最近发出的引用列表，列表变化时才再次发送。
    answer = None  # 最终完整的 AIMessage；先暂存，等图成功结束再交给 service 保存。
    actions = []  # 当前回复的可选操作，图结束后交给前端。
    streamed_text = ""  # 本次模型调用已发出的文字，收到节点结果后核对并清空。

    # 只收集本轮执行摘要；未返回的节点不记为已完成，未回报的用量不猜测。
    started = perf_counter()
    summary = {
        "conversation_id": state["conversation_id"],
        "status": "cancelled",
        "intent": state["intent"] if resume is not None else None,
        "intent_confidence": state["intent_confidence"] if resume is not None else None,
        "route": route_by_intent(state) if resume is not None else None,
        "nodes": [],
        "tools": [],
        "agent_steps": 0,
        "tokens_used": 0,
        "token_usage_estimated": False,
        "stop_reason": None,
        "error_type": None,
    }
    try:
        # astream 运行图并逐条给出运行信息；v2 格式用 type 区分种类，data 携带具体内容。
        # messages：模型消息片段与来源信息；updates：节点返回的字段更新，不是完整 State。
        # recursion_limit 限制图的执行步数，与 Agent 自己的模型调用次数限制分别生效。
        # 调用方停止读取时，aclosing 负责关闭图的迭代器，让未完成的执行得到清理。
        async with aclosing(graph.astream(
            resume if resume is not None else state, config=config,
            stream_mode=["messages", "updates"], version="v2",
        )) as events:
            async for part in events:
                # 2. 处理模型文字流：data 是 (消息片段, 来源信息)。
                # 这里的 messages 是流的种类名称，与 State 中同名的消息列表是两个概念。
                if part["type"] == "messages":
                    chunk, metadata = part["data"]

                    # 只展示 Agent 的普通正文；工具参数、结果、推理等结构化字段不转发。
                    if metadata.get("langgraph_node") == "agent_llm" and isinstance(chunk, AIMessage):
                        if text := chunk.text:
                            streamed_text += text
                            yield {"event": "delta", "text": text}
                    # 本条模型消息已处理完，不进入下面的节点更新处理。
                    continue

                # 3. 处理节点结果：只订阅了两种流，因此这里收到的是 updates。
                # data 形如 {"agent_tools": {"messages": [ToolMessage(...)]}}。
                # node 是来源节点名，update 是该节点本次 return 的字段；意图、trace 等由图合并进 State。
                for node, update in part["data"].items():
                    if not update:
                        continue
                    if node == "__interrupt__":
                        # 选单是正常暂停；保留检查点，结束当前连接，不发布 answer 或 done。
                        summary["status"] = "paused"
                        for item in update:
                            yield {"event": "interrupt", "interrupt_id": item.id, **item.value}
                        continue

                    summary["nodes"].append(node)
                    for field in ("intent", "intent_confidence", "route", "agent_steps", "tokens_used", "token_usage_estimated"):
                        if field in update:
                            summary[field] = update[field]
                    if "intent" in update and "route" not in update:
                        summary["route"] = route_by_intent(update)
                    if "agent_stop_reason" in update:
                        summary["stop_reason"] = update["agent_stop_reason"]

                    # 本次更新的工具结果都已完成，先收齐，避免转发途中取消而漏记。
                    summary["tools"].extend(
                        {"name": message.name, "status": message.status}
                        for message in update.get("messages", [])
                        if isinstance(message, ToolMessage)
                    )

                    # 节点返回后立即记录；累计耗时从本次请求开始计算，不是节点自身耗时。
                    trace = update.get("trace") or []
                    node_log = {
                        "conversation_id": state["conversation_id"],
                        "node": node,
                        "outcome": trace[-1].get("outcome") if trace else "completed",
                        "total_elapsed_ms": round((perf_counter() - started) * 1000),
                    }
                    if node == "agent_llm" and "agent_steps" in update:
                        node_log["step"] = update["agent_steps"]
                    logger.info("graph_node %s", json.dumps(node_log, ensure_ascii=False))

                    # 最终答复被长度限制截断时，前端可能已收到部分文字，不能再当作成功答复收尾。
                    if node == "agent_llm" and update.get("agent_stop_reason") == "output_limit":
                        raise ValueError("模型答复未完整生成。")

                    # 每次模型调用单独核对，过程说明与最终回答属于不同调用，不能混在一起比较。
                    if node == "agent_llm":
                        messages = update.get("messages", [])
                        expected_text = messages[-1].text if messages else ""
                        if streamed_text != expected_text:
                            raise ValueError("模型流式文字与完整消息不一致。")
                        streamed_text = ""

                    if "suggested_actions" in update:
                        actions = update["suggested_actions"]

                    # 只有用户点选后才通知前端确认，识别到单号时不重复生成选单记录。
                    if node == "fetch_order" and update.get("order_data") and update.get("messages"):
                        yield {"event": "order_selected", "order": update["order_data"]}

                    # 普通知识问答等证据通过检查后再发送引用。
                    waiting_for_check = node == "retrieve_knowledge" and update.get("route") == "knowledge"
                    if not waiting_for_check and "citations" in update and update["citations"] != citations:
                        citations = update["citations"]
                        yield {"event": "citations", "items": citations}

                    # 节点不一定返回 messages，例如分类节点只更新 intent 和 trace，此时跳过这个循环。
                    for message in update.get("messages", []):
                        # AIMessage 带 tool_calls 表示模型申请工具；先交给 service 保存完整申请。
                        if isinstance(message, AIMessage) and message.tool_calls:
                            yield {"event": "assistant_tool_calls", "message": message}

                            # 未触发停止条件时，再发前端查询提示。工具本身由 agent_tools 节点执行。
                            # 超限申请不会执行，也就不展示“正在查询”的提示。
                            if not update.get("agent_stop_reason"):
                                for call in message.tool_calls:
                                    spec = specs.get(call["name"])
                                    yield {
                                        "event": "tool",
                                        "name": call["name"],
                                        "label": spec.label if spec else "未知工具",
                                    }

                        # ToolMessage 是工具结果，交给 service 保存；正文不直接展示给用户。
                        elif isinstance(message, ToolMessage):
                                yield {"event": "tool_result", "message": message}

                        # 节点同时给出 answer 时，这条 AIMessage 是完整答复，暂存到循环外统一收尾。
                        elif isinstance(message, AIMessage) and update.get("answer"):
                            answer = message

                            # 投诉、闲聊、兜底等固定回复没有模型文字流，需要直接发送整句。
                            # agent_llm 已在第 2 部分逐段发送过，不能再把完整答案重复展示一次。
                            if node != "agent_llm":
                                yield {"event": "delta", "text": message.text}

        # 4. 图正常结束且有完整答复，才允许 service 保存并发出完成事件。
        if summary["status"] == "paused":
            return
        if answer is None:
            raise ValueError("客服流程未产生完整答复。")

        summary["status"] = "success"
    except Exception as error:
        summary["status"] = "error"
        summary["error_type"] = type(error).__name__
        raise
    finally:
        # 图的结果只记一次；后续 service 保存消息属于另一个步骤。
        summary["elapsed_ms"] = round((perf_counter() - started) * 1000)
        level = logging.ERROR if summary["status"] == "error" else logging.INFO
        logger.log(level, "graph_run %s", json.dumps(summary, ensure_ascii=False))

    # service 收到 answer 后会等待数据库保存完成，再继续读取下一条事件。
    # 因此保存失败会在调用方中断流程，done 不会被发给前端。
    yield {"event": "answer", "message": answer}
    # service 保存 answer 成功后才会读取到这里；按钮不会在保存失败时出现。
    if actions:
        yield {"event": "actions", "items": actions}
    yield {"event": "done"}
