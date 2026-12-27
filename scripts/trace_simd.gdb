set pagination off
set debuginfod enabled off
set print thread-events off
set disable-randomization off
python
import os
import gdb

heads = os.environ.get('TIGER_TRACE_HEADS') == '1'


def trace(symbol, register):
    function = gdb.Breakpoint(symbol)
    gdb.execute(("run heads" if heads else "run gemv") if not gdb.selected_inferior().pid else "continue")
    function.delete()
    frame = gdb.selected_frame()
    instructions = frame.architecture().disassemble(frame.pc(), count=200)
    target = next(i for i in instructions if "vfmadd" in i["asm"] and register in i["asm"])
    breakpoint = gdb.Breakpoint(f"*{target['addr']}", temporary=True)
    gdb.execute("continue")
    gdb.execute("set scheduler-locking on")
    gdb.execute("x/i $pc")
    gdb.execute("stepi", to_string=True)
    if int(gdb.selected_frame().pc()) != target["addr"] + target["length"]:
        raise RuntimeError("the vector instruction did not complete")
    print(f"Executed {register.upper()} FMA in {symbol}.")
    gdb.execute("set scheduler-locking off")


if heads:
    for quant in ("q8", "q6"):
        trace(f"{quant}_avx2_row", "ymm")
        trace(f"{quant}_avx512_row", "zmm")
else:
    trace("avx2_row", "ymm")
    trace("avx512_row", "zmm")
gdb.execute("continue")
end
