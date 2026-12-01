"""Example: Structured-IR XOR string-table detection, table folding, and CFF indirect-jump resolution.

Run inside the Karyo Docker container with a mounted workspace directory:
    docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" karyo \
      python3 /opt/karyo/examples/structured-ir-xor-fold/solve.py /work/sample.exe /work/sample.karyo 0x402494
"""

from __future__ import annotations

import sys
import karyo
from karyo import passes


def find_table_base(
    start: karyo.IRValue,
    inst_by_pos: dict[tuple[int, int], karyo.IRInstruction],
    rdata_lo: int,
    rdata_hi: int,
) -> int | None:
    """BFS over SSA operand def-chains to find a constant `.rdata` table base VA."""
    queue = [start]
    seen: set[tuple[int, int]] = set()
    while queue:
        cur = queue.pop(0)
        if cur.is_const and cur.const_int is not None and rdata_lo <= cur.const_int < rdata_hi:
            return cur.const_int
        if cur.def_bb_index is not None and cur.def_inst_index is not None:
            pos = (cur.def_bb_index, cur.def_inst_index)
            if pos in seen:
                continue
            seen.add(pos)
            def_ins = inst_by_pos[pos]
            if def_ins.opcode == "phi":
                continue
            queue.extend(def_ins.operands)
    return None


def main() -> None:
    if len(sys.argv) < 4:
        print("Usage: solve.py <sample.exe> <workspace.karyo> <func_va_hex>")
        sys.exit(1)

    sample_path, ws_path, va_str = sys.argv[1], sys.argv[2], sys.argv[3]
    func_va = int(va_str, 16)

    proj = karyo.create(sample_path, ws_path)
    rdata = next((s for s in proj.sections if s["name"] == ".rdata"), None)
    rdata_lo = rdata["va"] if rdata else proj.image_base
    rdata_hi = (rdata["va"] + rdata["virtual_size"]) if rdata else (proj.image_base + 0x1000000)

    fn = proj.func(func_va)
    with proj.experiment("structured_xor_fold") as exp:
        ir = fn.lift(opt_pipeline=passes.CLEAN_LIFT_PIPELINE)
        print("Applicability:", ir.count_foldable(), ir.count_resolvable())

        inst_by_pos = {(ins.bb_index, ins.inst_index): ins for ins in ir.instructions()}
        recovered: list[tuple[int, str]] = []
        for ins in ir.instructions():
            if ins.opcode == "xor" and ins.bitwidth in (8, 32) and len(ins.operands) == 2:
                va_a = find_table_base(ins.operands[0], inst_by_pos, rdata_lo, rdata_hi)
                va_b = find_table_base(ins.operands[1], inst_by_pos, rdata_lo, rdata_hi)
                if va_a and va_b and va_a != va_b:
                    raw_a = proj.overlay.read_const_bytes(va_a, 64)
                    raw_b = proj.overlay.read_const_bytes(va_b, 64)
                    if raw_a and raw_b:
                        dec = bytes(x ^ y for x, y in zip(raw_a, raw_b)).split(b"\x00", 1)[0]
                        text = dec.decode("ascii", errors="ignore")
                        if len(text) >= 4 and text.isprintable():
                            recovered.append((ins.va or 0, text))

        for va, s in sorted(set(recovered)):
            print(f"  {va:#x}: {s!r}")

        kept, metrics = ir.optimize_if_smaller(passes.DEOBF_STANDARD_PIPELINE)
        print(f"Optimized (kept={kept}): {metrics.insn_count} insns, {metrics.block_count} blocks")
        exp.commit(f"Recovered {len(recovered)} XOR-encrypted strings")


if __name__ == "__main__":
    main()
