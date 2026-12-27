"""Small opt-in greedy integration checks on hash-verified GGUFs."""
import numpy as np
import pytest

import _tiger_core as tiger
from download_models import MODELS, ROOT, check_file


@pytest.mark.parametrize("name", tuple(MODELS))
def test_real_inference_replay(name):
    entry = MODELS[name]
    path = ROOT / "models" / entry["filename"]
    guard = tiger.WorkGuard()
    guard.check()
    assert check_file(path, entry) == entry["sha256"]
    model = tiger.Model(str(path))
    session = tiger.Session(model, 1024, "avx512")
    ids = np.array([151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198], np.uint32)
    mask = np.frombuffer(model.token_mask(), np.uint8).astype(bool)
    logits = np.empty(len(mask), np.float32)
    session.prefill(ids, logits)
    winner = session.next_token()
    assert mask[winner]
    assert np.all(np.isfinite(logits[mask])) and np.all(np.isneginf(logits[~mask]))
    session.forward(winner, logits)
    expected = logits.copy()
    session.truncate(len(ids) - 1)
    session.prefill(np.array([int(ids[-1]), winner], np.uint32), logits)
    np.testing.assert_array_equal(expected, logits)


def test_official_incremental_utf8_and_chat_boundaries():
    import unicodedata

    from tokenizers.decoders import DecodeStream
    from generate import ChatTokenizer

    tokenizer = ChatTokenizer("draft")
    text = "日本語\t नमस्ते  🧪 🌍 e\u0301\n"
    ids = tokenizer.tokenizer.encode(text, add_special_tokens=False).ids
    decoder = DecodeStream(skip_special_tokens=True)
    chunks = [decoder.step(tokenizer.tokenizer, token) for token in ids]
    assert None in chunks
    expected = tokenizer.tokenizer.decode(ids, skip_special_tokens=True)
    assert expected == unicodedata.normalize("NFC", text)
    assert "".join(part for part in chunks if part is not None) == expected
    assert tokenizer.stop == {151643, 151645}

    messages = [{"role": "system", "content": "Brief."},
                {"role": "user", "content": "犬の名前はルナです。"},
                {"role": "assistant", "content": "ルナですね。"},
                {"role": "user", "content": "名前は？"}]
    ids = tokenizer.encode(messages)
    assert ids.dtype == np.uint32 and ids[0] == 151644
    assert list(ids).count(151645) == 4
    assert 151643 not in ids
