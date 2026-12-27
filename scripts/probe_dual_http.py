"""One guarded local dual-profile assessment, with no browser process."""
import argparse
import json
from pathlib import Path

import httpx

from benchmark_http import BASE_MESSAGES, capture


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.touch(exist_ok=False)
    record = {"profile":"dual", "isolated_network":True, "browser_client":False,
              "jobs":[], "verdict":"aborted"}

    def save():
        args.output.write_text(json.dumps(record, indent=2, ensure_ascii=True) + "\n")

    payload = {"messages":BASE_MESSAGES, "max_new_tokens":2, "kernel":"avx2",
               "mode":"speculative", "schedule":"delayed", "k":2, "temperature":0,
               "kv_backend":"paged", "prefill_policy":"batched", "prefix_cache":False}
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=65, trust_env=False) as client:
        try:
            record["health"] = client.get("/health").json()
            record["startup_observation"] = client.get("/api/metrics").json()
            if not record["health"]["ready"]:
                raise RuntimeError(record["health"]["error"]["code"])
            record["catalog"] = client.get("/api/models").json()
            assert {"draft", "target"} <= record["catalog"]["models"].keys()
            result = capture(client, record, "/api/generate", payload, save)
            job = record["jobs"][0]
            rows = [event["data"] for event in job["events"] if event["event"] == "round"]
            n = result["metrics"]["prompt_tokens"]
            assert rows and any(row["candidate_ids"] for row in rows)
            observed = []
            for row in rows:
                assert not row["abandoned"]
                observed.extend(row["emitted_ids"])
                expected = n + len(observed) - (row["pending"] is not None)
                assert row["target_frontier"] == row["draft_frontier"] == expected
            assert observed == result["token_ids"]
            assert job["after"]["worker_busy"] is False
            assert all(pool["active_references"] == 0 for pool in job["after"]["cache"]["models"].values())
            process = result["metrics"]["process"]
            assert process["swap_bytes"] == 0 and process["peak_rss_bytes"] < 2_000_000_000
            record["verdict"] = "completed"
        except (AssertionError, RuntimeError, httpx.HTTPError) as error:
            record["error"] = type(error).__name__
        finally:
            save()
    print(record["verdict"], args.output)
    return record["verdict"] != "completed"


if __name__ == "__main__":
    raise SystemExit(main())
