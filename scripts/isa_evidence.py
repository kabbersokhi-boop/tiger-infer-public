#!/usr/bin/env python3
"""Collect Release row-kernel disassembly and check ISA isolation."""

import argparse
from pathlib import Path
import re
import subprocess


TARGETS = {
    "scalar": "tiger::detail::gemv_scalar_row(",
    "avx2": "::avx2_row(",
    "avx512": "::avx512_row(",
}


def row_disassembly(build, variant, symbol, unit="kernels", expand="vpmovzxbd"):
    obj = build / f"CMakeFiles/tiger_core.dir/csrc/{unit}_{variant}.cpp.o"
    command = ["objdump", "-d", "-C", "-Mintel", str(obj)]
    assembly = subprocess.check_output(command, text=True)
    functions = re.split(r"(?m)(?=^[0-9a-f]+ <)", assembly)
    function = next(fn.strip() for fn in functions if symbol in fn.splitlines()[0])
    result = "\n".join(line.rstrip() for line in function.splitlines())
    instructions = [line.split("\t") for line in result.splitlines() if "\t" in line]
    ops = [fields[-1].strip() for fields in instructions if len(fields) == 3]
    evex = any(fields[1].startswith("62 ") for fields in instructions)
    if variant == "scalar":
        if evex or any(re.match(r"(v\w+|(add|sub|mul|div|sqrt)(ps|pd))\b", op) for op in ops):
            raise RuntimeError("scalar kernel contains packed arithmetic or VEX/EVEX instructions")
    elif variant == "avx2":
        if evex or not all(any(op.startswith(insn) and "ymm" in op for op in ops)
                           for insn in (expand, "vfmadd")):
            raise RuntimeError("AVX2 kernel instruction check failed")
    elif not evex or not all(any(op.startswith(insn) and "zmm" in op for op in ops)
                             for insn in (expand, "vfmadd")):
        raise RuntimeError("AVX-512 kernel instruction check failed")
    return f"$ {' '.join(command)}\n{result}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build/release"))
    parser.add_argument("--output", type=Path, default=Path("reports/benchmarks/row-disassembly.txt"))
    parser.add_argument("--heads", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sections = [row_disassembly(args.build, variant, symbol) for variant, symbol in TARGETS.items()]
    if args.heads:
        for variant in ("avx2", "avx512"):
            for quant in ("q8", "q6"):
                sections.append(row_disassembly(args.build, variant, f"::{quant}_{variant}_row(",
                                                unit="head", expand="vpmovsxbd"))
    args.output.write_text("\n".join(sections), encoding="utf-8")


if __name__ == "__main__":
    main()
