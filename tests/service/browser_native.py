"""Actual native synthetic-model workbench for deterministic browser verification."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import uvicorn

import _tiger_core as tiger
from test_speculative import transition_model
from server import create_app
from serving import Config, NativeBackend


class SyntheticBrowserBackend(NativeBackend):
    def __init__(self, config):
        self.directory = TemporaryDirectory()
        folder = Path(self.directory.name)
        self.placement = tiger.runtime_info()
        self.hardware = tiger.hardware()
        self.models, self.runtimes = {}, {}
        for key, transitions in (("target", [1, 0, 0, 0]), ("draft", [0, 0, 0, 0])):
            transition_model(folder / key, transitions)
            model = tiger.Model(str(folder / key / "session.gguf"), guard_pause_millicelsius=config.pause)
            self.models[key] = model
            self.runtimes[key] = tiger.CacheRuntime(model, config.page_size, 24, 4)
        self.pause = config.pause
        self.stop = np.array([3], np.uint32)

    def catalog(self):
        return {"models": {key: {"label": f"Synthetic {key}"} for key in self.models}, "kernels": ["auto", "avx2", "avx512"],
                "placement": self.placement, "hardware": self.hardware, "fixture": "synthetic",
                "activation_policies":["fp32", "int8_vnni"] if self.hardware["vnni"] else ["fp32"]}

    def encode(self, request):
        return np.array([ord(c) % 3 for c in request.messages[-1].content], np.uint32)

    def stream_text(self):
        return lambda token: ("a", "b", "ab", "")[token]

    def decode_text(self, tokens):
        return "".join(("a", "b", "ab", "")[token] for token in tokens)

    def close(self):
        self.runtimes.clear()
        self.models.clear()
        self.directory.cleanup()


if __name__ == "__main__":
    uvicorn.run(create_app(Config(profile="dual", page_size=8, pause=83000), SyntheticBrowserBackend), host="127.0.0.1",
                port=8082, workers=1, access_log=False, ws="none", proxy_headers=False)
