# Quickstart

~~~bash
git clone https://github.com/kabbersokhi-boop/tiger-infer-public.git
cd tiger-infer-public
~~~

## Model-free installation

Use a fresh checkout with Linux x86-64, Python 3.14 with development headers, a GCC toolchain with C++20 and OpenMP support, CMake 3.24 or newer, Ninja and Git. Install OS dependencies separately according to local policy. The reference workstation used GCC 16.2.1. Start with the lightweight smoke path and stop on failed resource admission.

~~~bash
scripts/bootstrap.sh
~~~

The script installs the pinned direct Python requirements into `.venv`, checks the native ISA preflight, and verifies one scalar Q4_0 projection without a model. Dependencies can also be staged in a local wheelhouse with `pip download --only-binary=:all: -r py/requirements-release.txt -d wheelhouse` and installed into an existing venv with `pip install --no-index --find-links wheelhouse -r py/requirements-release.txt`. Keep wheelhouses and environments out of Git. Transitive dependencies are resolver-selected. See [hardware requirements](HARDWARE_SUPPORT.md).

For the experimental portable Linux x86-64 build with capability-checked SIMD:

~~~bash
scripts/bootstrap.sh portable
~~~

The portable build uses the same bootstrap admission checks. The inference
launcher still requires four allowed physical cores.

The bootstrap samples available CPU package sensors and memory before starting.
It requires five cool readings, with a startup ceiling of 72 °C or lower,
at least 1,871,533,632 bytes of available host or visible cgroup memory,
and no new host swap-out. During installation, build, and smoke it
checks resources every 250 ms while a subprocess runs and stops the
process group it started on a guard failure. The running ceiling is
83 °C or lower if reported trip points require it. Hosts without
required telemetry use the hosted model-free CI path for build verification.
See [Troubleshooting](TROUBLESHOOTING.md).

## Explicit model acquisition

After hardware and resource admission, use curl and run the download and tokenizer stages for the desired general-purpose model:

~~~bash
.venv/bin/python py/download_models.py --model draft
.venv/bin/python py/fetch_generation_config.py --model draft --with-tokenizer
~~~

Substitute `target` for the 1.5B Instruct model. The native loader uses local official Q4_0 weights. The [model registry](../py/download_models.py) pins upstream repo, revision, byte length and SHA-256, and checks upstream metadata before publication. [Tokenizer acquisition](../py/fetch_generation_config.py) verifies its per-model pinned asset hashes. Keep model files, tokenizer assets and checkpoints in ignored `models/`. Missing assets cause an error instead of an automatic network request. Coder has format and synthetic test evidence. Real model acquisition and inference were not completed in the recorded study. See [Coder status](CODER_MODEL.md).

## Offline generation and dashboard

On supported hardware with a verified model, the launcher checks ISA and core topology before executing the program:

~~~bash
export PYTHONPATH="py:build/release"
.venv/bin/python py/hardware_probe.py run -- \
  .venv/bin/python py/generate.py --model draft --prompt "What is 2 + 2?" --max-new-tokens 2
.venv/bin/python py/hardware_probe.py run -- \
  .venv/bin/python py/server.py --profile draft --pause 83000
~~~

For the experimental portable build, select its module and matching ISA probe:

~~~bash
export PYTHONPATH="py:build/portable"
.venv/bin/python py/hardware_probe.py run --check build/portable/tiger_isa_check -- \
  .venv/bin/python py/server.py --profile draft --pause 83000
~~~

The CLI accepts explicit scalar and supported SIMD policies. Open the
[loopback workbench](http://127.0.0.1:8000/) after launching a server.

## Tests

Use `.venv/bin/python -m pip install --only-binary=:all: -r py/requirements-test.txt` for fixtures. The [model-free CI script](../scripts/ci_portable.sh) selects tests by CPU capabilities and placement. On the reference machine use [historical verification commands](../reports/CODER_AND_CONTEXT.md#executed-verification-and-reproduction); inspect admission and hardware constraints first. Routine CI uses no models.
