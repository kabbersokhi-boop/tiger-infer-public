#!/usr/bin/env python3
"""Extract actual small-batch Release kernels and verify vector ISA isolation."""
import argparse
from pathlib import Path
import re
import subprocess


def collect(root):
    out = []
    for variant in ("avx2", "avx512"):
        obj = root / f"CMakeFiles/tiger_core.dir/csrc/batch_{variant}.cpp.o"
        command = ["objdump", "-d", "-C", "-Mintel", str(obj)]
        asm = subprocess.check_output(command, text=True)
        functions = re.split(r"(?m)(?=^[0-9a-f]+ <)", asm)
        out.append("$ " + " ".join(command))
        for type_code in (2, 8, 14):
            for width in ((3,) if variant == "avx2" else (4, 8)):
                designator = f"(tiger::TensorType){type_code}, {width}ul>"
                body = next(x for x in functions if designator in x.splitlines()[0])
                instructions = [line.split("\t") for line in body.splitlines() if "\t" in line]
                evex = any(fields[1].startswith("62 ") for fields in instructions)
                ops = [fields[-1].strip() for fields in instructions if len(fields) == 3]
                register = "ymm" if variant == "avx2" else "zmm"
                assert evex == (variant == "avx512"), (variant, designator)
                assert any(op.startswith("vpmovsxbd") and register in op for op in ops)
                assert sum(op.startswith("vfmadd") and register in op for op in ops) >= width
                out.append("\n".join(line.rstrip() for line in body.rstrip().splitlines()))
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build/release"))
    parser.add_argument("--output", type=Path, default=Path("reports/benchmarks/batched-verification/disassembly.txt"))
    args = parser.parse_args()
    args.output.write_text(collect(args.build))
