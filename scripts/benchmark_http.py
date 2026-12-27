#!/usr/bin/env python3
"""Capture guarded TigerInfer HTTP trials from an already running local service."""
import argparse
import json
from pathlib import Path
from time import monotonic

import httpx

HEADERS = {"X-Tiger-Client": "workbench"}
BASE_MESSAGES = [{"role": "system", "content": "."}, {"role": "user", "content": "2 + 2 ="}]


def capture(client, report, endpoint, data, save):
    job = {"request": data, "events": [], "before": client.get("/api/metrics").json()}
    report["jobs"].append(job)
    start = monotonic()
    try:
        with client.stream("POST", endpoint, json=data, headers=HEADERS) as response:
            job["http_status"] = response.status_code
            if not response.is_success:
                response.read()
                job["response"] = response.json()
                response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("data: "):
                    event = json.loads(line[6:])
                    event["http_arrival_ms"] = (monotonic() - start) * 1000
                    job["events"].append(event)
        events = job["events"]
        assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
        assert sum(e["event"] in {"completed", "error", "cancelled"} for e in events) == 1
        tokens = [e for e in events if e["event"] == "token"]
        job["http_first_token_ms"] = next((e["http_arrival_ms"] for e in tokens
                                          if e["data"]["token_id"] is not None), None)
        job["http_first_visible_text_ms"] = next((e["http_arrival_ms"] for e in tokens if e["data"]["text"]), None)
        assert events[-1]["event"] == "completed", events[-1]["data"]
        terminal = events[-1]["data"]
        for trial in terminal.get("trials", [terminal]):
            assert "".join(e["data"]["text"] for e in tokens if e["data"]["trial"] == trial["label"]) == trial["text"]
        return terminal
    finally:
        job["after"] = client.get("/api/metrics").json()
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8077)
    parser.add_argument("--profile", choices=("target", "draft", "dual"), default="target")
    parser.add_argument("--isolated-network", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh artifact filename")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"jobs": [], "isolated_network": args.isolated_network, "verdict": "started"}

    def save():
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n")

    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=90, trust_env=False) as client:
        try:
            report["health"] = client.get("/health").json()
            if not report["health"]["ready"]:
                report["observations"] = client.get("/api/metrics").json()
                raise RuntimeError(report["health"]["error"]["code"])
            catalog = client.get("/api/models")
            catalog.raise_for_status()
            report["catalog"] = catalog.json()
            if args.profile == "dual":
                payload = {"messages": [{"role": "system", "content": "."},
                                        {"role": "user", "content": "Continue: one two one two one two"}],
                           "max_new_tokens": 3, "mode": "speculative", "schedule": "delayed", "k": 2}
                capture(client, report, "/api/generate", payload, save)
            else:
                payload = {"messages": BASE_MESSAGES, "max_new_tokens": 2, "prefix_cache": True, "model": args.profile}
                capture(client, report, "/api/generate", payload, save)
                pair = capture(client, report, "/api/benchmark/compare", {"comparison": "prefix", "request": payload}, save)
                assert pair["token_ids_equal"]
                assert pair["trials"][1]["metrics"]["native"]["target_reused_prompt_tokens"] >= report["catalog"]["page_size"]
                report["own_clear"] = client.post("/api/cache/clear", headers=HEADERS).json()
            report["verdict"] = "completed"
        except (httpx.HTTPError, RuntimeError, AssertionError) as error:
            report.update(verdict="aborted", error=str(error) or type(error).__name__)
        finally:
            save()
    print(report["verdict"], args.output)
    return report["verdict"] != "completed"


if __name__ == "__main__":
    raise SystemExit(main())
