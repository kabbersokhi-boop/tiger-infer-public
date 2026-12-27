# API guide

The native extension exposes packed matrix operations, read-only GGUF model
views, inference sessions and decoders through nanobind. See [GGUF format and
tensor operations](GGUF_FORMAT.md), [batched session operations](BATCHED_INFERENCE.md)
and the [decoder contract](SPECULATIVE_DECODING.md) for signatures, shape and
dtype requirements, and cache transaction semantics. The extension source is
in [csrc/bindings.cpp](../csrc/bindings.cpp).

The HTTP worker exposes generation and cancellation through a versioned
Server-Sent Events protocol. [Streaming API](STREAMING_API.md) documents the
routes, browser scope cookie, client header, request limits and useful
diagnostics. [Serving architecture](SERVING_ARCHITECTURE.md) explains cleanup,
backpressure and model ownership. The API is intended for loopback use with
trusted local clients.
