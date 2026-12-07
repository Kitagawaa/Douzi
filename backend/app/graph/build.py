"""客服对话流程的组装入口。

各个处理步骤的实现放在 nodes 目录；本文件负责规定先执行谁、何时分支、何时结束。
"""

from functools import partial

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.core import tracing
from app.graph.nodes.agent_llm import agent_llm
from app.graph.nodes.agent_tools import agent_tools
from app.graph.nodes.chitchat_reply import chitchat_reply
from app.graph.nodes.classify_intent import classify_intent
from app.graph.nodes.complaint_reply import complaint_reply
from app.graph.nodes.confidence_check import confidence_check
from app.graph.nodes.coref import coref
from app.graph.nodes.fallback_reply import fallback_reply
from app.graph.nodes.fetch_order import fetch_order
from app.graph.nodes.retrieve_knowledge import retrieve_knowledge
from app.graph.nodes.stop_reply import stop_reply
from app.graph.routing import route_after_agent, route_after_classification, route_after_retrieval, route_by_confidence
from app.graph.state import ConversationState
from app.tools.registry import ToolSpec


def build_graph(
    model: BaseChatModel, *, checkpointer: InMemorySaver | None = None,
    specs: dict[str, ToolSpec],
) -> CompiledStateGraph:
    """把各个客服处理步骤连接起来，返回一套可运行的对话流程。

    model 是调用方提供的语言模型，用于识别意图、执行 Agent 判断和生成最终答复。
    一次请求先识别问题类型；退款售后先选单再检索，其他分别进入知识、业务或固定回复路径。
    Agent 可以多次调用工具，直到能回答、需要追问用户，或达到处理上限。

    这里只组装流程；独立验收可用 await graph.ainvoke(state)，正式聊天由运行层用 astream 逐段读取结果。
    """
    # 先创建一个空流程，后面加入处理步骤和它们之间的连接。
    # ConversationState 定义流程携带的数据，例如用户消息、意图和最终答复。
    builder = StateGraph(ConversationState)

    # 1. 登记每个处理函数及其名称，后面的连线通过这些名称找到对应步骤。
    # 消息补全、分类、检索扩词和 Agent 使用同一个传入的模型。
    for name, node in (
        # 根据近期历史补全本轮消息；无历史时直接透传。
        ("coref", partial(coref, model=model)),

        # 调用模型，将问题分为九类意图并记录置信度。
        ("classify_intent", partial(classify_intent, model=model)),

        # 检索知识资料，供后续证据检查和回答使用。
        ("retrieve_knowledge", partial(retrieve_knowledge, model=model)),

        # 暂停等待用户选择模拟订单，恢复后取得订单数据。
        ("fetch_order", fetch_order),

        # 分数达标后，让模型判断召回原文是否够答。
        ("confidence_check", partial(confidence_check, model=model)),

        # 资料不足时固定回复，并记录问题。
        ("fallback_reply", fallback_reply),

        # 处理投诉或人工请求，提供转人工、建工单两个独立选项。
        ("complaint_reply", complaint_reply),

        # 使用不同的固定话术回复闲聊或其他意图。
        ("chitchat_reply", chitchat_reply),

        # 调用模型，申请查询工具，或直接回答、追问用户。
        ("agent_llm", partial(agent_llm, model=model, specs=specs)),

        # 执行允许的查询工具，将结果交回模型。
        ("agent_tools", partial(agent_tools, specs=specs)),

        # 达到处理上限时停止查询，返回固定回复。
        ("stop_reply", stop_reply),
    ):
        builder.add_node(name, node)

    # 2. 先补全指代并整理问题，再识别意图；补全结果不覆盖用户原话。
    builder.add_edge(START, "coref")
    # 下一步到意图识别节点
    builder.add_edge("coref", "classify_intent")

    # 3. 按分类结果选择处理路径：知识问题先查资料，业务查询交给 Agent，
    # 投诉和人工请求共用按钮回复，闲聊使用固定回复。route_by_intent 返回左侧名称，执行右侧步骤。
    builder.add_conditional_edges(
        "classify_intent",  # 从意图识别节点出发。
        route_after_classification,  # 根据意图及订单信息决定下一步。
        {  # 路由返回值与下一节点的对应关系。
            "knowledge": "retrieve_knowledge",
            "fetch_order": "fetch_order",
            "business": "agent_llm",
            "complaint": "complaint_reply",
            "chitchat": "chitchat_reply",
        },
    )

    # 4. 查到知识后，先判断资料是否足够支持回答。
    # 足够就交给 Agent；不足则由 fallback_reply 说明暂无明确依据，并记录问题。
    builder.add_conditional_edges(
        "fetch_order", lambda state: "end" if state["answer"] else state["route"],
        {"end": END, "refund_flow": "retrieve_knowledge", "business": "agent_llm"},
    )
    builder.add_conditional_edges("retrieve_knowledge", route_after_retrieval, {
        "confidence_check": "confidence_check", "agent_llm": "agent_llm",
    })
    builder.add_conditional_edges(
        "confidence_check",  # 从知识资料是否充足的判断节点出发。
        route_by_confidence,  # 根据判断结果，选择 Agent 或固定兜底。
        {  # 路由返回值与下一节点的对应关系。
            "agent": "agent_llm",
            "fallback": "fallback_reply",
        },
    )

    # 5. Agent 每次调用模型后，再决定接下来做什么：
    # 要查数据就执行工具；已给出答复或追问就结束；达到处理上限就固定收尾。
    builder.add_conditional_edges(
        "agent_llm",  # 从 Agent 的本次模型判断出发。
        route_after_agent,  # 决定执行工具、超限收尾，或结束本轮。
        {  # 路由返回值与下一节点或 END 的对应关系。
            "agent_tools": "agent_tools",
            "stop_reply": "stop_reply",
            "end": END,
        },
    )

    # 工具执行完，再让 Agent 看结果、决定下一步。
    # 因此一次请求可以先查订单取得商品名，再查该商品库存，最后组织回答。
    builder.add_edge("agent_tools", "agent_llm")

    # 6. 这些步骤已经给出最终回复，接到 END 表示本轮处理结束。
    for node in ("fallback_reply", "complaint_reply", "chitchat_reply", "stop_reply"):
        builder.add_edge(node, END)

    # 把上述步骤和连接编译成可运行的流程，返回给调用方。
    graph = builder.compile(checkpointer=checkpointer)
    return graph.with_config(callbacks=[tracing.callback]) if tracing.callback else graph
