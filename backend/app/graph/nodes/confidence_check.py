"""证据闸节点，复用检索器的门槛判断，决定知识证据是否可以交给 Agent。"""

from app.graph.state import ConversationState


def confidence_check(state: ConversationState) -> dict:
    result = state["retrieval_result"]
    if result is None:
        raise ValueError("请先执行知识检索。")

    # matched 已通过当次精排门槛，不再设置另一份分数规则或调用模型。
    sufficient = result.status == "matched"
    return {
        "evidence_sufficient": sufficient,
        "trace": [*state["trace"], {
            "node": "confidence_check", "outcome": "strong" if sufficient else "weak",
        }],
    }
