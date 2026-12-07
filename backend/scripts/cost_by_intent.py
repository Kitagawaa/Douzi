"""从自托管 Langfuse 读取用量，按意图输出终端表格或 JSON。"""

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import httpx

from app.common.config import settings


ROW_LIMIT = 1000


def aggregate(metrics_rows: list[dict]) -> list[dict]:
    """按意图汇总 token，同一个 trace 只计一次请求。"""
    by_intent: dict[str, dict[str, int]] = defaultdict(dict)
    for row in metrics_rows:
        intent = next((tag.removeprefix("intent:") for tag in row.get("tags") or []
                       if tag.startswith("intent:")), "")
        if not intent:
            continue
        traces = by_intent[intent]
        trace_id = row["traceId"]
        traces[trace_id] = traces.get(trace_id, 0) + int(row["sum_totalTokens"] or 0)

    report = []
    for intent, traces in by_intent.items():
        total = sum(traces.values())
        report.append({
            "intent": intent,
            "request_count": len(traces),
            "total_tokens": total,
            "average_tokens": round(total / len(traces), 2),
        })
    return sorted(report, key=lambda row: (-row["total_tokens"], row["intent"]))


def main(argv: list[str] | None = None) -> int:
    """读取时间范围，查询一次 Langfuse，并按指定格式输出报表。"""
    parser = argparse.ArgumentParser(description="按意图统计 Langfuse 中的 token 用量")
    parser.add_argument("--days", type=int, default=7, help="统计最近多少天，默认 7")
    parser.add_argument("--json", action="store_true", help="输出可供后台读取的 JSON")
    args = parser.parse_args(argv)

    now = datetime.now(timezone.utc)
    if not 0 < args.days < now.toordinal():
        parser.error("--days 必须是日期范围内的正整数")
    auth = (settings.langfuse_public_key, settings.langfuse_secret_key)
    if not settings.langfuse_base_url or not all(auth):
        parser.error("请在 backend/.env 配置 LANGFUSE_BASE_URL、LANGFUSE_PUBLIC_KEY 和 LANGFUSE_SECRET_KEY")

    start = (now - timedelta(days=args.days)).isoformat()
    end = now.isoformat()
    # 服务端先按 trace 汇总用量，脚本用 trace 上的意图标签分组。
    query = {
        "view": "observations",
        "metrics": [{"measure": "totalTokens", "aggregation": "sum"}],
        "dimensions": [{"field": "tags"}, {"field": "traceId"}],
        "filters": [],
        "fromTimestamp": start,
        "toTimestamp": end,
        "config": {"row_limit": ROW_LIMIT},
    }
    try:
        url = f"{settings.langfuse_base_url.rstrip('/')}/api/public/metrics"
        response = httpx.get(url, params={"query": json.dumps(query)}, auth=auth, timeout=15, trust_env=False)
        response.raise_for_status()
        metrics_rows = response.json()["data"]
        if len(metrics_rows) >= ROW_LIMIT:
            print(f"Langfuse 返回达到 {ROW_LIMIT} 行上限，请用 --days 缩短统计窗口。", file=sys.stderr)
            return 1
        rows = aggregate(metrics_rows)
    except httpx.HTTPStatusError as error:
        print(f"Langfuse 查询失败，HTTP {error.response.status_code}。", file=sys.stderr)
        return 1
    except (httpx.RequestError, httpx.InvalidURL):
        print("无法读取 Langfuse，请检查服务地址和运行状态。", file=sys.stderr)
        return 1
    except (AttributeError, KeyError, TypeError, ValueError):
        print("Langfuse 返回的数据格式有误。", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps({"days": args.days, "from_timestamp": start, "to_timestamp": end, "rows": rows},
                         ensure_ascii=False, indent=2))
    else:
        print(f"最近 {args.days} 天的意图用量（按请求计数）")
        print("意图\t请求数\t总 token\t平均 token")
        for row in rows:
            print(f"{row['intent']}\t{row['request_count']}\t{row['total_tokens']:,}\t{row['average_tokens']:,.2f}")
        if not rows:
            print("所选时间范围内没有带意图标签的记录。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
