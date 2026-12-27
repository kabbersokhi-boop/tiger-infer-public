# Third-party notices

TigerInfer does not redistribute the Python wheels, compiler runtime, comparison
engine or official model weights in this candidate. Their own license terms
continue to apply. Links below point to upstream licenses or project metadata.
When distributing binaries or a bundled environment, review the exact versions,
their bundled components and their required notices again.

| Use | Project and license |
| --- | --- |
| Python ABI binding | [nanobind](https://github.com/wjakob/nanobind/blob/master/LICENSE), BSD-3-Clause |
| Array interface, fixtures | [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt), BSD-3-Clause for NumPy plus wheel-specific bundled terms. The reviewed wheel reports BSD-3-Clause, 0BSD, MIT, Zlib and CC0-1.0. |
| Tokenization | [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers/blob/main/LICENSE), Apache-2.0 |
| Local chat rendering | [Jinja2](https://github.com/pallets/jinja/blob/main/LICENSE.txt) and [MarkupSafe](https://github.com/pallets/markupsafe/blob/main/LICENSE.txt), BSD-3-Clause |
| Local HTTP service | [FastAPI](https://github.com/fastapi/fastapi/blob/master/LICENSE) and [Pydantic](https://github.com/pydantic/pydantic/blob/main/LICENSE), MIT. [Starlette](https://github.com/encode/starlette/blob/main/LICENSE.md) and [Uvicorn](https://github.com/encode/uvicorn/blob/main/LICENSE.md), BSD-3-Clause. [h11](https://github.com/python-hyper/h11/blob/master/LICENSE.txt), MIT. |
| Test and development tooling | [pytest](https://github.com/pytest-dev/pytest/blob/main/LICENSE), MIT. [HTTPX](https://github.com/encode/httpx/blob/master/LICENSE.md), BSD-3-Clause. [gguf-py](https://pypi.org/project/gguf/0.19.0/), MIT. [Playwright](https://github.com/microsoft/playwright/blob/main/LICENSE), Apache-2.0. [Chromium](https://chromium.googlesource.com/chromium/src/+/main/LICENSE), BSD-3-Clause with separate third-party terms. |
| External comparator and published format | [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) and [ggml](https://github.com/ggml-org/ggml/blob/master/LICENSE), MIT. The GGUF format is cited as a reference. The external comparator is built separately. |
| Toolchain and platform | [GCC libraries and runtime exception](https://www.gnu.org/licenses/gcc-exception-3.1.html), [CMake](https://gitlab.kitware.com/cmake/cmake/-/blob/master/Copyright.txt) BSD-3-Clause, [Ninja](https://github.com/ninja-build/ninja/blob/master/COPYING) Apache-2.0, and [CPython](https://docs.python.org/3/license.html) PSF terms and bundled licenses. |
| Documentation renderer and CI | [Mermaid](https://github.com/mermaid-js/mermaid/blob/develop/LICENSE), MIT, used for documentation. The CI syntax check also uses [jsdom](https://github.com/jsdom/jsdom/blob/main/LICENSE.txt), MIT. [Checkout](https://github.com/actions/checkout/blob/main/LICENSE) and [Setup Python](https://github.com/actions/setup-python/blob/main/LICENSE), MIT. QEMU, used by CI for negative CPU tests, has [GPL and component-specific terms](https://www.qemu.org/docs/master/about/license.html). |

The resolver also installs dependencies of the pinned direct packages,
including CPython extension wheels and tokenizer/network tooling. Before
packaging an environment, use its wheel metadata and included license files
as the authoritative inventory. The checkout workbench uses system font
stacks and contains no vendored font files.

## Official model assets

Qwen publishes the model and tokenizer material separately under Apache-2.0.
See the pinned [0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775),
[1.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306),
and [1.5B Coder Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/tree/2e1fd397ee46e1388853d2af2c993145b0f1098a)
source revisions. The [download registry](py/download_models.py) identifies
the corresponding official GGUF revisions and hashes. Tokenizer reports cite
the original asset identities and retain only the fixtures used for checking.
Consult the upstream license, attribution and notices for any separate
redistribution of model or tokenizer artifacts.

The screenshots and reports document the measurements. Reuse may require
permission for any third-party material visible
in or reproduced by an artifact.
