import json
import sys

import httpx


API_URL = "http://127.0.0.1:8000/api/extract"

CASES = [
    {
        "name": "明确订单号和退款诉求",
        "text": "我上周买的猫爬架，订单号 MH20260701123，到货就散架了，我要退款。",
        "expected": {
            "order_id": "MH20260701123",
            "request_type": "退款",
        },
    },
    {
        "name": "明确订单号和换货诉求",
        "text": "订单 MH20260818008 的衣服尺码太小，请帮我换大一码。",
        "expected": {
            "order_id": "MH20260818008",
            "request_type": "换货",
        },
    },
    {
        "name": "缺少订单号的维修诉求",
        "text": "耳机右边没声音，我找不到订单号了，还能帮我修吗？",
        "expected": {
            "order_id": None,
            "request_type": "维修",
        },
    },
    {
        "name": "投诉诉求",
        "text": "订单 MH20260901001 的售后一直没人处理，我要投诉。",
        "expected": {
            "order_id": "MH20260901001",
            "request_type": "投诉",
        },
    },
    {
        "name": "诉求模糊时归为其他",
        "text": "这个东西不太合适，你看看怎么办。",
        "expected": {
            "order_id": None,
            "request_type": "其他",
        },
    },
]


def evaluate_result(actual: dict, expected: dict) -> list[str]:
    """比较模型结果，返回所有不符合预期的原因。"""
    errors: list[str] = []

    for field in ("order_id", "request_type"):
        if actual.get(field) != expected[field]:
            errors.append(
                f"{field}: 期望 {expected[field]!r}，实际 {actual.get(field)!r}"
            )

    return errors


def main() -> int:
    api_url = sys.argv[1] if len(sys.argv) > 1 else API_URL
    passed = 0

    with httpx.Client(timeout=60) as client:
        for index, case in enumerate(CASES, start=1):
            print(f"\n[{index}/{len(CASES)}] {case['name']}")

            try:
                response = client.post(api_url, json={"text": case["text"]})
                response.raise_for_status()
                actual = response.json()
            except (httpx.HTTPError, json.JSONDecodeError) as exc:
                print(f"FAIL: 请求失败 - {exc}")
                continue

            print(json.dumps(actual, ensure_ascii=False))
            errors = evaluate_result(actual, case["expected"])

            if errors:
                print("FAIL: " + "；".join(errors))
            else:
                passed += 1
                print("PASS")

    print(f"\n评估结果：{passed}/{len(CASES)} 通过")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
