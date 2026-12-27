import json
from pathlib import Path

import _tiger_core as tiger
import pytest

from browser_coder import CoderFixture
from server import create_app
from serving import Config
from test_service import BASE, TestClient, post, read_events

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def test_coder_profile_admission_and_actual_token_counts():
    assert Config(profile="coder").context_capacity == 1024
    with pytest.raises(ValueError, match="invalid bounded"):
        Config(profile="dual", context_capacity=2048)
    class ScalarCoderFixture(CoderFixture):
        def __init__(self, config):
            super().__init__(config, placement={"worker_cpus": [], "physical_cores": None})

        def make_decoder(self, request, scope):
            return tiger.Decoder(self.models["coder"], None, self.stop, kernel="scalar",
                                 guarded=False, context_capacity=request.context, limit=request.max_new_tokens,
                                 target_runtime=self.runtimes["coder"], prefill_policy=request.prefill_policy,
                                 prefix_cache=request.prefix_cache, cache_namespace=scope)

    app = create_app(Config(profile="coder", context_capacity=2048), ScalarCoderFixture)
    with TestClient(app, base_url=BASE) as client:
        catalog = client.get("/api/models").json()
        assert list(catalog["models"]) == ["coder"]
        assert catalog["models"]["coder"]["context"] == 2048
        assert catalog["activation_policies"] == ["fp32"]
        request = {"model":"coder", "kernel":"scalar", "context":2048, "max_new_tokens":2,
                   "messages":[{"role":"user", "content":"Fix this"}]}
        for fields in ({"model":"draft"}, {"mode":"speculative"}, {"mode":"lookup"},
                       {"activation_policy":"int8_vnni"}, {"context":2049}):
            assert post(client, request | fields).status_code == 422
        events = read_events(post(client, request))
        begin = next(e["data"] for e in events if e["event"] == "prefill_started")
        assert (begin["prompt_tokens"], begin["output_budget"], begin["remaining_context"]) == (8, 2, 2038)
        assert events[-1]["event"] == "completed"
        events = read_events(post(client, request | {"context":9}))
        assert events[-1]["data"]["error"]["code"] == "context_limit"
        assert events[-1]["data"]["error"]["prompt_tokens"] == 8


@pytest.mark.parametrize("task, code, accepted", [
    ("sum_evens", "def sum_evens(xs):\n    return sum(x for x in xs if x % 2 == 0)", True),
    ("sum_evens", "def sum_evens(xs):\n    return sum(xs)", False),
    ("sql_missing", "SELECT id FROM customers c WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id=c.id) ORDER BY id", True),
    ("write_test", "def test_empty(total):\n    assert total([]) == 0", True),
])
def test_independent_coding_cases_in_sandbox(monkeypatch, task, code, accepted):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from evaluate_coding_cases import evaluate

    tasks = {item["id"]:item for item in json.loads((SCRIPTS / "coding_cases.json").read_text())}
    assert len(tasks) == 12
    case = tasks[task]
    assert evaluate(case, code, static_only=True)["accepted"] is None
    outcome = evaluate(case, code)
    if outcome["status"] == "static_review_only":
        pytest.skip("bubblewrap namespaces unavailable")
    assert outcome["status"] == "executed" and outcome["accepted"] is accepted
