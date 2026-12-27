# Troubleshooting

| Symptom | Check |
| --- | --- |
| Unsupported OS or architecture | Use Linux x86-64 and GCC. See the [hardware matrix](HARDWARE_SUPPORT.md). |
| Python or toolchain dependency missing | Select Python 3.14 with `TIGER_PYTHON_BIN` and verify that Python headers, GCC with OpenMP, CMake and Ninja are available. The bootstrap uses checkout-local wheels only. |
| ISA check fails | Keep the probe associated with the build. The Tiger Lake build requires verified CPU and OS state. Use the experimental portable preset only on a compatible Linux host. |
| Four-worker placement fails | Check that the process can access four distinct physical cores and that CPU topology is readable. The launcher sets singleton OpenMP places. |
| Package temperature unavailable | The local bootstrap requires readable `x86_pkg_temp`, Dell `TCPU`, or a `Package id` hwmon reading. Some containers, VMs and devices omit these. Use hosted model-free CI for build verification. Local bootstrap fails closed. |
| Thermal or memory admission fails | Wait for safe conditions and recheck. Admission requires five cool readings, available memory above its floor, and stable swap-out counters. Build and smoke are independently monitored. |
| Model asset missing or hash does not match | Select the intended checkpoint explicitly and verify its pinned size, revision and digest. See [Quickstart](QUICKSTART.md). |
| Service aborts or becomes unready | Check the structured error and current thermal, swap and memory samples. Allow the worker to release its decoder before a retry. |

The installer does not change system configuration. Hosted CI exercises
model-free checks and may use simulated sensors in admission tests.
