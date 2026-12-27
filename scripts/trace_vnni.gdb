set pagination off
set debuginfod enabled off
set print thread-events off
set disable-randomization off
python
import gdb
import subprocess

binary = gdb.current_progspace().filename
symbols = subprocess.check_output(["nm", "--defined-only", binary], text=True).splitlines()
symbol = next(line.split()[-1] for line in symbols if "gemv_vnni_impl" in line and "omp_fn" in line)
entry = gdb.Breakpoint(symbol, temporary=True)
gdb.execute("run vnni")
frame = gdb.selected_frame()
ops = frame.architecture().disassemble(frame.pc(), count=380)
targets = [next(op for op in ops if "vpdpbusd " in op["asm"] and reg in op["asm"]) for reg in ("%zmm", "%ymm")]
for target in targets:
    gdb.Breakpoint(f"*{target['addr']}", temporary=True)
    gdb.execute("continue", to_string=True)
    gdb.execute("set scheduler-locking on")
    instruction = gdb.execute("x/i $pc", to_string=True).split(":")[-1].strip()
    gdb.execute("stepi", to_string=True)
    assert gdb.selected_frame().pc() == target["addr"] + target["length"]
    print(f"Executed {instruction}")
    gdb.execute("set scheduler-locking off")
gdb.execute("continue")
end
