"""Bounded reference mapping using tensor descriptors from the pinned GGUF reader."""
import json
import os
from pathlib import Path
import subprocess
import sys

from gguf import GGMLQuantizationType, GGUFReader
import numpy as np


def index(path):
    source = GGUFReader(path, mode="r")
    return {t.name: {"offset": int(t.data_offset), "type": int(t.tensor_type),
                     "dtype": t.data.dtype.str, "shape": list(t.data.shape), "bytes": int(t.n_bytes)}
            for t in source.tensors}


class Weights:
    def __init__(self, path):
        # The reference reader retains hundreds of thousands of metadata
        # view objects. Let a short-lived process own those objects.
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("OMP_", "GOMP_"))}
        env["OMP_NUM_THREADS"] = "1"
        output = subprocess.check_output([sys.executable, __file__, str(path)], timeout=60, env=env)
        self.index = json.loads(output)
        self.mapped = np.memmap(path, dtype=np.uint8, mode="r")

    def tensor(self, name):
        desc = self.index[name]
        start = desc["offset"]
        raw = self.mapped[start:start + desc["bytes"]]
        return raw.view(np.dtype(desc["dtype"])).reshape(desc["shape"]), GGMLQuantizationType(desc["type"])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("expected one GGUF path")
    print(json.dumps(index(Path(sys.argv[1]))))
