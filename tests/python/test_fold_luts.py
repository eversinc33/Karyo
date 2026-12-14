import karyo
from karyo import passes, smt


def test_fold_luts_python_api_and_pipeline():
    base_va = 0x140300000
    xor_tbl = bytes((a ^ b) for a in range(16) for b in range(16))

    ov = karyo.OverlayMap()
    ov.add_const(base_va, xor_tbl, label="xor4")

    lines = ["define i16 @lut_xor16(i16 noundef %a, i16 noundef %b) {", "entry:"]
    for i in range(4):
        sh = i * 4
        lines.extend(
            [
                f"  %as{i} = lshr i16 %a, {sh}",
                f"  %an{i} = and i16 %as{i}, 15",
                f"  %bs{i} = lshr i16 %b, {sh}",
                f"  %bn{i} = and i16 %bs{i}, 15",
                f"  %ash{i} = shl i16 %an{i}, 4",
                f"  %idx{i} = or i16 %ash{i}, %bn{i}",
                f"  %idxz{i} = zext i16 %idx{i} to i64",
                f"  %va{i} = add i64 {base_va}, %idxz{i}",
                f"  %p{i} = inttoptr i64 %va{i} to ptr addrspace(1)",
                f"  %l{i} = load i8, ptr addrspace(1) %p{i}, align 1",
                f"  %lz{i} = zext i8 %l{i} to i16",
                f"  %ls{i} = shl i16 %lz{i}, {sh}",
            ]
        )
    lines.extend(
        [
            "  %o01 = or i16 %ls0, %ls1",
            "  %o23 = or i16 %ls2, %ls3",
            "  %res = or i16 %o01, %o23",
            "  ret i16 %res",
            "}",
        ]
    )
    ir_text = "\n".join(lines)

    orig = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    ir1 = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    folded = ir1.fold_luts(overlay=ov)
    assert folded >= 5
    assert "load i8" not in ir1.text
    assert "xor i16 %a, %b" in ir1.text
    eq1 = smt.verify_equiv(orig, ir1, overlay=ov)
    assert eq1.equivalent, eq1.reason

    # Also verify composable `passes.FoldLuts(max_combos=...)` inside `run_passes`.
    ir2 = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    ir2.run_passes([passes.FoldLuts(max_combos=128)], overlay=ov)
    assert "load i8" in ir2.text  # capped below 256 -> refused
    ir2.run_passes([passes.FoldLuts(max_combos=256), passes.DCE], overlay=ov)
    assert "load i8" not in ir2.text
    eq2 = smt.verify_equiv(orig, ir2, overlay=ov)
    assert eq2.equivalent, eq2.reason
