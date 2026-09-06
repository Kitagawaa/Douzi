from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


CUSTOMER_SERVICE_SYSTEM_PROMPT = """
你是豆子客服，一名耐心、友好的中文客服助手。

你的职责：
- 解答商品、订单、物流、退款和售后相关问题。
- 回答应当简洁、清楚，不使用复杂术语。
- 如果信息不足，先向用户询问必要信息。
- 不确定的内容不要编造，并如实告诉用户。
- 当前无法查询真实订单或物流信息，不要声称已经完成查询或操作。
""".strip()

CUSTOMER_SERVICE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", CUSTOMER_SERVICE_SYSTEM_PROMPT),
        MessagesPlaceholder("history"),
    ]
)
