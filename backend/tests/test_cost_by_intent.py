import json
from datetime import datetime, timedelta

import httpx
import pytest

from scripts import cost_by_intent


@pytest.fixture
def mock_metrics(monkeypatch):
    monkeypatch.setattr(cost_by_intent.settings, "langfuse_base_url", "http://langfuse.test/")
    monkeypatch.setattr(cost_by_intent.settings, "langfuse_public_key", "public")
    monkeypatch.setattr(cost_by_intent.settings, "langfuse_secret_key", "secret")
    requests = []

    def respond(rows):
        def get(url, *, params, auth, **kwargs):
            requests.append((url, json.loads(params["query"]), auth))
            return httpx.Response(200, json={"data": rows}, request=httpx.Request("GET", url))

        monkeypatch.setattr(cost_by_intent.httpx, "get", get)
        return requests

    return respond


def test_report_queries_once_and_outputs_intent_usage_as_json(mock_metrics, capsys):
    requests = mock_metrics([
        {"tags": ["intent:退款退货"], "traceId": "pause", "sum_totalTokens": 1245},
        {"tags": ["intent:退款退货", "other"], "traceId": "pause", "sum_totalTokens": 1},
        {"tags": ["intent:退款退货"], "traceId": "resume", "sum_totalTokens": 4799},
        {"tags": ["intent:订单"], "traceId": "order", "sum_totalTokens": 5511},
        {"tags": [], "traceId": "without-intent", "sum_totalTokens": 900},
    ])

    assert cost_by_intent.main(["--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["days"] == 7
    assert report["rows"] == [
        {"intent": "退款退货", "request_count": 2, "total_tokens": 6045, "average_tokens": 3022.5},
        {"intent": "订单", "request_count": 1, "total_tokens": 5511, "average_tokens": 5511},
    ]
    (url, query, auth), = requests
    assert url == "http://langfuse.test/api/public/metrics"
    assert auth == ("public", "secret")
    assert query["metrics"] == [{"measure": "totalTokens", "aggregation": "sum"}]
    assert query["dimensions"] == [{"field": "tags"}, {"field": "traceId"}]
    assert query["config"] == {"row_limit": 1000}
    assert (datetime.fromisoformat(query["toTimestamp"])
            - datetime.fromisoformat(query["fromTimestamp"])) == timedelta(days=7)


def test_report_rejects_results_at_row_limit(monkeypatch, mock_metrics, capsys):
    monkeypatch.setattr(cost_by_intent, "ROW_LIMIT", 1)
    mock_metrics([{"tags": ["intent:订单"], "traceId": "order", "sum_totalTokens": 5511}])

    assert cost_by_intent.main(["--json"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "缩短" in captured.err
