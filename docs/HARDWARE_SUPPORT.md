# Hardware support

| Configuration | Minimum requirements | Release status |
| --- | --- | --- |
| Tiger Lake reference | Linux x86-64, GCC, OS-enabled YMM and ZMM state, required Tiger Lake ISA, four allowed physical cores | Historically validated on Intel Core i5-1135G7. This is the intended alpha target. |
| Portable scalar | Linux x86-64 and GCC. The packaged inference launcher still requires four distinct allowed physical cores. Standalone scalar kernels and smoke do not require OpenMP placement. | Experimental |
| Portable SIMD | Same profile with ISA and OS vector state below | Experimental. Capability availability alone does not establish platform-wide correctness. |
| Other platforms, ARM and GPU | Outside this release | Unsupported |

The portable build compiles shared code with baseline `-march=x86-64`, disables automatic vectorization and LTO, and scopes ISA flags to the explicit SIMD translation units. Runtime dispatch checks CPUID and XGETBV from baseline code. AVX2 requires FMA, F16C and OS YMM state. AVX-512 uses foundation, BW, DQ, VL and CD with OS ZMM state and the AVX2 prerequisites. VNNI additionally requires AVX-512 VNNI. The high-level portable `auto` policy uses AVX2 when available, or scalar otherwise. Explicit unavailable policies are rejected. The Tiger Lake compiler policy and four-worker placement remain the reference.

Never substitute the portable ISA probe for the probe accompanying a Tiger Lake binary. The portable profile retains the same native thermal, swap and memory protections. Check that package-temperature and memory telemetry are available before local installation or inference.
