set pagination off
set debuginfod enabled off
set print thread-events off
set disable-randomization off
python
import gdb
import re
import subprocess

binary = gdb.current_progspace().filename
lines = subprocess.check_output(["nm", "--defined-only", binary], text=True).splitlines()
symbols = [line.split()[-1] for line in lines if "batch_row" in line]
names = subprocess.check_output(["c++filt", *symbols], text=True).splitlines()
for kind in (2, 8, 14):
    for variant, reg, tile in (("AVX2", "ymm", 3), ("AVX512", "zmm", 4)):
        mangled = next(s for s, n in zip(symbols, names)
                       if f"::{variant}, (tiger::TensorType){kind}, {tile}ul>" in n)
        entry = gdb.Breakpoint(mangled)
        gdb.execute("run matrix_batches" if not gdb.selected_inferior().pid else "continue")
        entry.delete()
        frame = gdb.selected_frame()
        ops = frame.architecture().disassemble(frame.pc(), count=250)
        op = next(i for i in ops if "vfmadd" in i["asm"] and reg in i["asm"])
        gdb.Breakpoint(f"*{op['addr']}", temporary=True)
        gdb.execute("continue")
        gdb.execute("set scheduler-locking on")
        gdb.execute("x/i $pc")
        gdb.execute("stepi", to_string=True)
        assert int(gdb.selected_frame().pc()) == op["addr"] + op["length"]
        print(f"Executed batch-{tile} {reg.upper()} FMA for GGUF type {kind}.")
        gdb.execute("set scheduler-locking off")
gdb.execute("continue")
end
