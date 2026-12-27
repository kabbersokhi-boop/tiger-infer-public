# Tiger Lake hardware

- CPU 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz, 4 cores per socket,
  2 threads per core, 8 MiB (1 instance) L3.
- Allowed logical CPUs [0, 1, 2, 3, 4, 5, 6, 7]. Selected one CPU per physical core, [0, 1, 2, 3].
- Baseline CPUID/OSXSAVE/XGETBV preflight {'tiger_lake': True, 'avx2': True, 'avx512': True, 'vnni': True, 'tigerlake_isa': True, 'xcr0': 743}. XCR0 is
  `0x2e7`. VNNI is a capability observation.
- Linux reports 7.50 GiB usable RAM,
  2.99 GiB available at capture and
  8.00 GiB configured swap.
- Storage 670p SSDPEKNU512GZ NVMe INTEL 512GB.
- EndeavourOS, Linux 7.2.4-arch1-2, XFCE
  on x11.
- Frequency policy as found {'scaling_driver': 'intel_pstate', 'scaling_governor': 'powersave'}.
- Frequency and thermal snapshots, topology, common CPU flags, affinity and
  swap counters are in [hardware.json](hardware.json).

| Tool | Version |
| --- | --- |
| c++ | c++ (GCC) 16.2.1 20260810 |
| cmake | cmake version 4.4.3 |
| ninja | 1.13.2 |
| python | 3.14.7 |
| nanobind | 2.13.0 |
| numpy | 2.5.3 |
| pytest | 9.1.1 |
