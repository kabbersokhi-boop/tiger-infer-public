"""Coder UI fixture. The model and tokenizer here are synthetic."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import uvicorn

import _tiger_core as tiger
from server import create_app
from serving import Config, NativeBackend
from test_speculative import transition_model


class CoderFixture(NativeBackend):
    def __init__(self, config, *, placement=None):
        self.directory = TemporaryDirectory()
        path = Path(self.directory.name) / "coder"
        model = transition_model(path, [1, 0, 0, 0])
        self.models = {"coder":model}
        self.runtimes = {"coder":tiger.CacheRuntime(model, config.page_size, context_capacity=config.context_capacity)}
        self.placement = tiger.runtime_info() if placement is None else placement
        self.hardware = tiger.hardware()
        self.startup = {}
        self.stop = np.array([3], np.uint32)
        self.pause = config.pause
        self.context_capacity = config.context_capacity
        self.profile = "coder"

    def catalog(self):
        catalog = super().catalog()
        catalog["models"]["coder"]["label"] = "Synthetic Coder fixture"
        return catalog | {"fixture":"synthetic"}

    def encode(self, request):
        return np.array([ord(c) % 3 for m in request.messages for c in m.content], np.uint32)

    def stream_text(self):
        return lambda _token: 'def sample():\n    return "<literal>"\n'

    def decode_text(self, tokens):
        return 'def sample():\n    return "<literal>"\n' * len(tokens)

    def close(self):
        self.runtimes.clear()
        self.models.clear()
        self.directory.cleanup()


if __name__ == "__main__":
    uvicorn.run(create_app(Config(profile="coder", context_capacity=2048, pause=83000), CoderFixture),
                host="127.0.0.1", port=8083, workers=1, access_log=False, ws="none", proxy_headers=False)
