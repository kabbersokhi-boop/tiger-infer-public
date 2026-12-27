"""Independent full-prefix recomputation from the pinned GGUF byte layout."""
import argparse
import json
from time import perf_counter

from gguf import dequantize
from independent_weights import Weights
import numpy as np

import _tiger_core as tiger
from download_models import MODELS, ROOT, check_file
from generate import ChatTokenizer


class Reference:
    def __init__(self, path, config, guard):
        self.weights = Weights(path)
        self.c = config
        self.guard = guard

    def weight(self, name, rows=None):
        data, kind = self.weights.tensor(name)
        return dequantize(data if rows is None else data[rows], kind)

    def dot(self, name, x):
        data, kind = self.weights.tensor(name)
        result = np.empty((len(x), data.shape[0]), np.float32)
        activation = x.astype(np.float64)
        for start in range(0, data.shape[0], 256):
            self.guard.check(False)
            stop = min(start + 256, data.shape[0])
            matrix = dequantize(data[start:stop], kind).astype(np.float64)
            result[:, start:stop] = np.einsum("ri,ti->tr", matrix, activation, optimize=False)
        return result

    def norm(self, name, x):
        double = x.astype(np.float64)
        return (double * self.weight(name) / np.sqrt((double**2).mean(-1, keepdims=True) +
                                                     self.c["rms_epsilon"])).astype(np.float32)

    def forward(self, tokens, selected, half=True):
        c = self.c
        h, k, d = c["attention_heads"], c["kv_heads"], c["head_dimension"]
        n = len(tokens)
        x = self.weight("token_embd.weight", np.asarray(tokens))
        angle = np.arange(n)[:, None] / c["rope_base"] ** (np.arange(0, d, 2) / d)
        angle = np.concatenate((angle, angle), axis=-1)[:, None, :]
        cos, sin = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)

        def rotary(z):
            a, b = np.split(z, 2, axis=-1)
            return z * cos + np.concatenate((-b, a), -1) * sin

        traces = {}
        for layer in range(c["layers"]):
            label = f"blk.{layer}."
            f = lambda key: label + key
            norm = self.norm(f("attn_norm.weight"), x)
            q, key, value = [self.dot(f(f"attn_{p}.weight"), norm) + self.weight(f(f"attn_{p}.bias"))
                             for p in ("q", "k", "v")]
            q = rotary(q.reshape(n, h, d))
            key = rotary(key.reshape(n, k, d))
            value = value.reshape(n, k, d)
            key_cache = key.astype(np.float16).astype(np.float32) if half else key
            value_cache = value.astype(np.float16).astype(np.float32) if half else value
            mapping = np.repeat(np.arange(k), h // k)
            score = (np.einsum("thd,shd->hts", q.astype(np.float64),
                               key_cache[:, mapping].astype(np.float64)) / np.sqrt(d)).astype(np.float32)
            score[:, np.triu(np.ones((n, n), dtype=bool), 1)] = -np.inf
            probs = np.exp(score - score.max(axis=-1, keepdims=True), dtype=np.float64).astype(np.float32)
            probs = probs.astype(np.float64) / probs.sum(axis=-1, keepdims=True, dtype=np.float64)
            attn = np.einsum("hts,shd->thd", probs, value_cache[:, mapping]).reshape(n, -1).astype(np.float32)
            residual = x + self.dot(f("attn_output.weight"), attn)
            fn = self.norm(f("ffn_norm.weight"), residual)
            g, u = [self.dot(f(f"ffn_{p}.weight"), fn) for p in ("gate", "up")]
            gd = g.astype(np.float64)
            e = np.exp(-np.abs(gd))
            glu = (gd * np.where(gd < 0, e, 1) / (1 + e) * u).astype(np.float32)
            x = residual + self.dot(f("ffn_down.weight"), glu)
            if layer in selected:
                traces[layer] = dict(norm=norm, q=q.reshape(n, -1), k=key.reshape(n, -1),
                                     v=value.reshape(n, -1), attention=attn,
                                     attention_residual=residual, ffn_norm=fn, swiglu=glu, residual=x)
        hidden = self.norm("output_norm.weight", x)
        logits = self.dot(c["output_tensor"], hidden)
        return traces, x, hidden, logits


def metrics(actual, expected, *, assert_bound=True):
    a, b = actual.astype(np.float64), expected.astype(np.float64)
    delta = a - b
    absolute = float(np.max(np.abs(delta)))
    denom = float(np.linalg.norm(b))
    relative = float(np.linalg.norm(delta) / max(denom, 1e-12))
    both = float(np.linalg.norm(a)) * denom
    cosine = float(np.clip(np.dot(a.ravel(), b.ravel()) / both, -1, 1)) if both else None
    normalized_max = absolute / max(1, float(np.max(np.abs(b))))
    if assert_bound:
        assert relative <= .005 and normalized_max <= .02 and (cosine is None or cosine >= .99998), (
            absolute, relative, normalized_max, cosine)
    return {"max_absolute": absolute, "relative_l2": relative, "cosine": cosine,
            "normalized_max": normalized_max}


def cache_approximation(traces, config):
    """Isolate quantization of rotated K and unrotated V on short real prefixes."""
    errors = {}
    heads = config["attention_heads"]
    kv = config["kv_heads"]
    d = config["head_dimension"]
    for layer, state in traces.items():
        query = state["q"][-1].reshape(heads, d).astype(np.float64)
        key = state["k"].reshape(-1, kv, d).astype(np.float64)
        value = state["v"].reshape(-1, kv, d).astype(np.float64)
        groups = np.arange(heads) // (heads // kv)
        def attend(k, v):
            scores = np.einsum("hd,thd->ht", query, k[:, groups]) / np.sqrt(d)
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
            return np.einsum("ht,thd->hd", weights, v[:, groups])
        full = attend(key, value)
        rounded = attend(key.astype(np.float16).astype(np.float64),
                         value.astype(np.float16).astype(np.float64))
        errors[int(layer)] = metrics(rounded, full, assert_bound=False)
    return errors


def validate(name, guard, extra_prefix=False):
    path = ROOT / "models" / MODELS[name]["filename"]
    guard.check()
    assert check_file(path, MODELS[name]) == MODELS[name]["sha256"]
    model = tiger.Model(str(path))
    c = model.config()
    tok = ChatTokenizer(name)
    tok.verify_mask(model)
    mask = np.frombuffer(model.token_mask(), np.uint8).astype(bool)
    selected = np.asarray([0, c["layers"] // 2, c["layers"] - 1], np.uint32)
    session = tiger.Session(model, 1024, "avx512")
    tokens = tok.tokenizer.encode("Hello 世界", add_special_tokens=False).ids[:3]
    w = session.trace_width
    taken = np.empty((len(tokens), len(selected) + 1, w), np.float32)
    actual = np.empty((len(tokens), c["vocabulary"]), np.float32)
    for i, token in enumerate(tokens):
        session.trace(token, actual[i], selected, taken[i])
    replay = np.empty_like(actual[0])
    session.reset()
    session.prefill(np.asarray(tokens, np.uint32), replay)
    np.testing.assert_array_equal(replay, actual[-1])
    assert np.all(np.isneginf(actual[:, ~mask]))
    session.truncate(1)
    session.prefill(np.asarray(tokens[1:], np.uint32), replay)
    np.testing.assert_array_equal(replay, actual[-1])
    native = session.metrics()
    del session, model, tok

    ref = Reference(path, c, guard)
    traces, residual, hidden, logits = ref.forward(tokens, selected)
    # The sequence-wide reference independently recomputes K and V for
    # every position and applies a triangular mask. It has no incremental
    # cache state. A second shorter prefix is available as a redundant check.
    prefix = None
    if extra_prefix:
        _, _, _, short = ref.forward(tokens[:2], ())
        prefix = metrics(short[-1, mask], logits[1, mask])
    output = []
    for i, token in enumerate(tokens):
        layer_evidence = {}
        for j, layer in enumerate(selected):
            start = 0
            row = {}
            for key, expected in traces[layer].items():
                size = expected.shape[-1]
                row[key] = metrics(taken[i, j, start:start + size], expected[i])
                start += size
            layer_evidence[int(layer)] = row
        ids = np.flatnonzero(mask)
        aa, bb = actual[i, mask], logits[i, mask]
        result = metrics(aa, bb)
        top_a, top_b = np.argsort(-aa, kind="stable")[:10], np.argsort(-bb, kind="stable")[:10]
        overlap = len(set(top_a) & set(top_b))
        margin = float(bb[top_b[0]] - bb[top_b[1]])
        assert overlap >= 8
        assert margin <= 2 * result["max_absolute"] or top_a[0] == top_b[0]
        output.append({"position": i, "id": token, "layers": layer_evidence,
                       "final_residual": metrics(taken[i, -1, :c["embedding"]], residual[i]),
                       "final_hidden": metrics(taken[i, -1, c["embedding"]:2*c["embedding"]], hidden[i]),
                       "logits": result, "top_10_overlap": overlap, "top1": int(ids[top_a[0]]),
                       "reference_top1": int(ids[top_b[0]]), "reference_margin": margin})
    # Quantify the KV storage approximation independently on this bounded prefix.
    quantization = cache_approximation(traces, c)
    guard.check()
    return {"sha256": MODELS[name]["sha256"], "tokens": tokens, "native_metrics": native,
            "independent_guard": guard.metrics(), "independent_full_prefix_recomputation": True,
            "additional_short_prefix": prefix,
            "fp16_vs_fp32_cache_attention": quantization, "reference_row_chunk": 256, "positions": output, "memory": tiger.process_memory()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--extra-prefix", action="store_true")
    args = parser.parse_args()
    path = ROOT / f"reports/benchmarks/transformer-inference/{args.model}-numeric.json"
    start = perf_counter()
    guard = tiger.WorkGuard()
    try:
        result = validate(args.model, guard, args.extra_prefix)
    except Exception as e:
        path.with_suffix(".failed.json").write_text(json.dumps({"error": repr(e), "guard": guard.metrics(), "memory": tiger.process_memory(),
                                                "wall_seconds": perf_counter() - start}, indent=2) + "\n")
        raise
    result["wall_seconds"] = perf_counter() - start
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(args.model, "reference comparison passed", flush=True)


if __name__ == "__main__":
    main()
