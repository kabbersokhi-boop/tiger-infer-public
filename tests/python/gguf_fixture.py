"""Small deterministic GGUF writer for parser tests."""

import struct


WIDTHS = {0: (1, 4), 2: (32, 18), 8: (32, 34), 14: (256, 210)}
FORMATS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
           6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}


def pack(fmt, *values):
    return struct.pack("<" + fmt, *values)


def text(value):
    data = value.encode() if isinstance(value, str) else value
    return pack("Q", len(data)) + data


def value(type_code, item):
    if type_code == 8:
        return text(item)
    if type_code == 9:
        element, contents = item
        return pack("IQ", element, len(contents)) + b"".join(value(element, x) for x in contents)
    return pack(FORMATS[type_code], item)


def qwen_metadata(width):
    values = [
        ("general.architecture", 8, "qwen2"),
        ("general.quantization_version", 4, 2),
        ("qwen2.block_count", 4, 1),
        ("qwen2.embedding_length", 4, width),
        ("qwen2.feed_forward_length", 4, width),
        ("qwen2.attention.head_count", 4, 4),
        ("qwen2.attention.head_count_kv", 4, 2),
        ("qwen2.context_length", 4, 2048),
        ("qwen2.rope.freq_base", 6, 1000000.0),
        ("qwen2.attention.layer_norm_rms_epsilon", 6, 1e-6),
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, "qwen2"),
        ("tokenizer.ggml.tokens", 9, (8, ["a", "b", "ab", "<eos>"])),
        ("tokenizer.ggml.token_type", 9, (5, [1, 1, 1, 3])),
        ("tokenizer.ggml.merges", 9, (8, ["a b"])),
        ("tokenizer.ggml.eos_token_id", 4, 3),
        ("tokenizer.ggml.add_bos_token", 7, False),
        ("tokenizer.chat_template", 8, "{{ messages[0]['content'] }}"),
    ]
    return values


def bytes_for(type_code, count, numeric=None):
    if type_code == 0:
        return pack("f", 0.5 if numeric is None else numeric) * count
    scale = pack("e", 0.5 if numeric is None else numeric)
    if type_code == 2:
        return (scale + b"\x99" * 16) * count
    if type_code == 8:
        return (scale + b"\x03\xfd" * 16) * count
    if type_code == 14:
        # q values alternate by slab: (-15, 1, 17, -31). Granular scale is -2.
        return (b"\x11" * 128 + b"\x39" * 64 + b"\xfe" * 16 + scale) * count
    raise AssertionError(type_code)


def fixture(*, head=None, alignment=None, metadata_change=None, tensor_change=None,
            bad_numeric=None):
    width = 256 if head == 14 else 32
    metadata = qwen_metadata(width)
    if alignment is not None:
        metadata.append(("general.alignment", 4, alignment))
    if metadata_change:
        metadata_change(metadata)
    specs = {"token_embd.weight": (2, (width, 4)), "output_norm.weight": (0, (width,))}
    if head is not None:
        specs["output.weight"] = (head, (width, 4))
    for tag, dim in (("q", width), ("k", width // 2), ("v", width // 2)):
        specs[f"blk.0.attn_{tag}.bias"] = (0, (dim,))
        specs[f"blk.0.attn_{tag}.weight"] = (2, (width, dim))
    for tag in ("attn_output", "ffn_gate", "ffn_up", "ffn_down"):
        specs[f"blk.0.{tag}.weight"] = (2, (width, width))
    for tag in ("attn_norm", "ffn_norm"):
        specs[f"blk.0.{tag}.weight"] = (0, (width,))
    specs = [(name, type_code, dims) for name, (type_code, dims) in specs.items()]
    if tensor_change:
        tensor_change(specs)
    align = alignment if alignment and alignment % 8 == 0 and alignment <= 4096 else 32
    header = bytearray(b"GGUF" + pack("IQQ", 3, len(specs), len(metadata)))
    pointers = {}
    for key, type_code, item in metadata:
        header += text(key) + pack("I", type_code)
        pointers[key] = len(header)
        header += value(type_code, item)
    payload = bytearray()
    for name, type_code, dims in specs:
        payload += b"\x00" * (-len(payload) % align)
        header += text(name) + pack("I", len(dims))
        pointers[name + "/rank"] = len(header) - 4
        pointers[name + "/dimensions"] = len(header)
        header += b"".join(pack("Q", size) for size in dims)
        pointers[name + "/type"] = len(header)
        header += pack("I", type_code)
        pointers[name + "/offset"] = len(header)
        header += pack("Q", len(payload))
        count = dims[0] // WIDTHS[type_code][0]
        for dim in dims[1:]:
            count *= dim
        payload += bytes_for(type_code, count, float("nan") if bad_numeric == name else None)
    header += b"\x00" * (-len(header) % align)
    return bytes(header + payload), pointers
