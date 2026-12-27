"""Development browser fault fixture. The production launch never uses this backend."""

import uvicorn
import _tiger_core as tiger
from server import create_app
from serving import Config
from test_service import FakeBackend, FakeDecoder


class BrowserBackend(FakeBackend):
    def encode(self, request):
        self.block = "prefill" if request.messages[-1].content == "!hold" else None
        self.failure = tiger.ThermalAbort if request.messages[-1].content == "!thermal" else None
        return super().encode(request)

    def make_decoder(self, request, scope):
        return FakeDecoder(self)

    def stream_text(self):
        return lambda token: "" if token == 1 else '<img src=x onerror=alert(1)> 🧪'

    def decode_text(self, _tokens):
        return '<img src=x onerror=alert(1)> 🧪'

    def caches(self):
        from serving import CACHE_FIELDS

        return {"target": dict.fromkeys(CACHE_FIELDS, 0) | {"page_size": 8, "capacity_pages": 4, "free_pages": 4}}


if __name__ == "__main__":
    uvicorn.run(create_app(Config(page_size=8),BrowserBackend),host="127.0.0.1",port=8081,
                workers=1,access_log=False,ws="none",proxy_headers=False)
