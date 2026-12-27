"""Check all coding acceptance fixtures with independently authored solutions."""
import json
from time import perf_counter

from evaluate_coding_cases import CASES, evaluate

SOLUTIONS = {
    "sum_evens":"def sum_evens(xs):\n    return sum(x for x in xs if x % 2 == 0)",
    "clamp":"def clamp(x, lo, hi):\n    return max(lo, min(x, hi))",
    "normalize":"def normalize(text):\n    return ' '.join(text.split())",
    "unique":"def unique(xs):\n    return list(dict.fromkeys(xs))",
    "json_names":"import json\ndef names(payload):\n    return [x['name'] for x in json.loads(payload) if 'name' in x]",
    "json_sum":"import json\ndef total(payload):\n    return sum(json.loads(payload).get('values', []))",
    "bisect":"""def first_ge(xs, n):
    left, right = 0, len(xs)
    while left < right:
        middle = (left + right) // 2
        if xs[middle] < n:
            left = middle + 1
        else:
            right = middle
    return left""",
    "runs":"""def longest_run(text):
    best, run, prev = 0, 0, None
    for char in text:
        run = run + 1 if char == prev else 1
        best = max(best, run)
        prev = char
    return best""",
    "sql_counts":"SELECT department, COUNT(*) FROM employees GROUP BY department ORDER BY department",
    "sql_missing":"SELECT id FROM customers c WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id=c.id) ORDER BY id",
    "fix_last":"def last(xs):\n    return xs[-1] if xs else None",
    "write_test":"def test_empty(total):\n    assert total([]) == 0",
}


def main():
    cases = json.loads(CASES.read_bytes())
    samples = []
    for case in cases:
        key = case["id"]
        start = perf_counter()
        result = evaluate(case, SOLUTIONS[key])
        samples.append({"task":key, "elapsed_ms":(perf_counter()-start)*1000, **result})
    negatives = []
    for key, wrong in (("sum_evens", "def sum_evens(xs): return sum(xs)"),
                       ("write_test", "def test_empty(total): pass"),
                       ("sql_counts", "DELETE FROM employees")):
        case = next(p for p in cases if p["id"] == key)
        negatives.append({"task":key, **evaluate(case, wrong)})
    summary = {"provenance":"trusted hand-authored fixtures; no model was run", "tasks":len(samples),
               "accepted":sum(x["accepted"] is True for x in samples), "results":samples,
               "expected_failures":negatives}
    print(json.dumps(summary, indent=2))
    return int(summary["accepted"] != len(cases) or any(x["accepted"] for x in negatives))


if __name__ == "__main__":
    raise SystemExit(main())
