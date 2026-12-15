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

    # Verify `passes.DEOBF_LUT_PIPELINE` (pre-GVN LUT-first recipe) folds cleanly end-to-end.
    assert passes.EarlyCSE.to_pipeline_token() == "early-cse"
    assert passes.DSE.to_pipeline_token() == "dse"
    ir3 = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    ir3.run_passes(passes.DEOBF_LUT_PIPELINE, overlay=ov)
    assert "load i8" not in ir3.text
    assert "xor i16" in ir3.text
    eq3 = smt.verify_equiv(orig, ir3, overlay=ov)
    assert eq3.equivalent, eq3.reason


def test_concolic_fold_luts_before_gvn_option(tmp_path):
    xor_base = 0x140300000
    add_base = 0x140301000
    xor_tbl = bytes((a ^ b) for a in range(16) for b in range(16))
    add_tbl = bytes(((a + b) & 0xFF) for a in range(16) for b in range(16))

    # Win64 multi-block diamond LUT with a disjoint mutable global store on `then_arm` (preventing
    # SimplifyCFG from flattening the diamond into `select`s):
    #   then_arm (rcx & 0x10 != 0): [0x140302000] = r8d; eax = xor_tbl[((rcx & 0xf) << 4) | (rdx & 0xf)]
    #   else_arm (rcx & 0x10 == 0): eax = add_tbl[((r8 & 0xf) << 4) | (r9 & 0xf)]
    #   merge: return eax + 1
    # Running Round-1 `instcombine` first sinks both `load i8`s across the merge PHI into
    # `phi i64 -> inttoptr -> load i8`, which post-hoc `fold_luts` cannot recover.
    else_va = 0x14000102D
    scratch_va = 0x140302000
    code = bytes(
        [
            0xF6, 0xC1, 0x10,  # 0x00: test cl, 0x10
            0x74, 0x28,  # 0x03: je +0x28 (-> 0x2d)
            # then_arm (0x05):
            0x49, 0xBA, 0x00, 0x20, 0x30, 0x40, 0x01, 0x00, 0x00, 0x00,  # 0x05: movabs r10, 0x140302000
            0x45, 0x89, 0x02,  # 0x0f: mov dword ptr [r10], r8d
            0x83, 0xE1, 0x0F,  # 0x12: and ecx, 0xf
            0x83, 0xE2, 0x0F,  # 0x15: and edx, 0xf
            0xC1, 0xE1, 0x04,  # 0x18: shl ecx, 4
            0x09, 0xD1,  # 0x1b: or ecx, edx
            0x48, 0xB8, 0x00, 0x00, 0x30, 0x40, 0x01, 0x00, 0x00, 0x00,  # 0x1d: movabs rax, 0x140300000
            0x0F, 0xB6, 0x04, 0x08,  # 0x27: movzx eax, byte ptr [rax + rcx]
            0xEB, 0x1F,  # 0x2b: jmp +0x1f (-> 0x4c)
            # else_arm (0x2d):
            0x41, 0x83, 0xE0, 0x0F,  # 0x2d: and r8d, 0xf
            0x41, 0x83, 0xE1, 0x0F,  # 0x31: and r9d, 0xf
            0x41, 0xC1, 0xE0, 0x04,  # 0x35: shl r8d, 4
            0x45, 0x09, 0xC8,  # 0x39: or r8d, r9d
            0x48, 0xB8, 0x00, 0x10, 0x30, 0x40, 0x01, 0x00, 0x00, 0x00,  # 0x3c: movabs rax, 0x140301000
            0x42, 0x0F, 0xB6, 0x04, 0x00,  # 0x46: movzx eax, byte ptr [rax + r8]
            0x90,  # 0x4b: nop
            # merge (0x4c):
            0x83, 0xC0, 0x01,  # 0x4c: add eax, 1
            0xC3,  # 0x4f: ret
        ]
    )

    cfg_default = karyo.ConcolicConfig(entry_va=0x140001000, num_args=4)
    assert cfg_default.post_opt.fold_luts_before_gvn is False
    assert cfg_default.to_dict()["post_opt"]["fold_luts_before_gvn"] is False

    cfg_pre_gvn = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=4,
        post_opt=karyo.ConcolicPostOptSpec(level="full", fold_luts_before_gvn=True),
    )
    assert cfg_pre_gvn.to_dict()["post_opt"]["fold_luts_before_gvn"] is True

    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "fold_luts_ws")
    ov = proj.overlay.clone()
    ov.add_const(xor_base, xor_tbl, label="xor4")
    ov.add_const(add_base, add_tbl, label="add4")
    ov.add_mutable(scratch_va, bytes(8), label="scratch")

    fn = proj.func(0x140001000)
    res_default = fn.explore_concolic(config=cfg_default, overlay=ov)
    assert "load i8" in res_default.ir.text
    # Prove ordering genuinely mattered: post-hoc `fold_luts` after Round-1 instcombine/GVN/O3
    # cannot recover the sunk PHI-pointer load.
    post_hoc = karyo.module_from_ir(res_default.ir.text, arch="x86_64", entry_va=0x140001000)
    assert post_hoc.fold_luts(overlay=ov) == 0
    assert "load i8" in post_hoc.text

    # `level="regs_only"` gives the unoptimized direct-SSA oracle (each arm keeps its direct
    # constant-table base for Bitwuzla overlay seeding) and validates `passes.DEOBF_LUT_PIPELINE`.
    cfg_regs = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=4,
        post_opt=karyo.ConcolicPostOptSpec(level="regs_only"),
    )
    res_regs_orig = fn.explore_concolic(config=cfg_regs, overlay=ov)
    res_regs = fn.explore_concolic(config=cfg_regs, overlay=ov)
    res_regs.ir.run_passes(passes.DEOBF_LUT_PIPELINE, overlay=ov)
    assert "load i8" not in res_regs.ir.text
    eq_regs = smt.verify_equiv(res_regs_orig.ir, res_regs.ir, overlay=ov)
    assert eq_regs.equivalent, eq_regs.reason

    # `fold_luts_before_gvn=True` folds both diamond arms before Round-1 instcombine / Round-2 GVN.
    res_pre_gvn = fn.explore_concolic(config=cfg_pre_gvn, overlay=ov)
    assert "load i8" not in res_pre_gvn.ir.text
    assert "xor" in res_pre_gvn.ir.text
    eq = smt.verify_equiv(res_regs_orig.ir, res_pre_gvn.ir, overlay=ov)
    assert eq.equivalent, eq.reason

    # `ConcolicSession.resume(config=...)` propagates `fold_luts_before_gvn=True`.
    cfg_defer = karyo.ConcolicConfig(
        entry_va=0x140001000,
        num_args=4,
        call_boundary=karyo.CallBoundarySpec(defer_vas=[else_va]),
        post_opt=karyo.ConcolicPostOptSpec(level="full", fold_luts_before_gvn=False),
    )
    res_paused = fn.explore_concolic(config=cfg_defer, overlay=ov)
    assert len(res_paused.jump_indirect_sites) == 1
    site_id = res_paused.jump_indirect_sites[0].site_id
    res_resumed = res_paused.resume(site_targets={site_id: [else_va]}, config=cfg_pre_gvn, overlay=ov)
    assert len(res_resumed.jump_indirect_sites) == 0
    assert "load i8" not in res_resumed.ir.text
    eq_res = smt.verify_equiv(res_regs_orig.ir, res_resumed.ir, overlay=ov)
    assert eq_res.equivalent, eq_res.reason

    # Non-`Constant` (`Mutable` / `Volatile`) overlay tables must never be folded.
    ov_mut = proj.overlay.clone()
    ov_mut.add_mutable(xor_base, xor_tbl, label="mut_xor4")
    ov_mut.add_volatile(add_base, add_tbl, label="vol_add4")
    res_mut = fn.explore_concolic(config=cfg_pre_gvn, overlay=ov_mut)
    assert "load i8" in res_mut.ir.text


def test_fold_luts_before_gvn_preserves_unanchored_arena_mba_store(tmp_path):
    """Pre-Round-1 LUT pass must not forward stale arena loads across unpromoted MBA `addrspace(1)` stores."""
    vmctx_base = 0x140400000
    # [vmctx + 16] = 42; [vmctx + 16 + ((rcx * (rcx + 1)) & 1)] = 99; return [vmctx + 16] -> 99
    code = bytes(
        [
            0x49, 0xB8, 0x10, 0x00, 0x40, 0x40, 0x01, 0x00, 0x00, 0x00,  # movabs r8, 0x140400010
            0x49, 0xC7, 0x00, 0x2A, 0x00, 0x00, 0x00,  # mov qword ptr [r8], 42
            0x48, 0x8D, 0x41, 0x01,  # lea rax, [rcx + 1]
            0x48, 0x0F, 0xAF, 0xC1,  # imul rax, rcx
            0x83, 0xE0, 0x01,  # and eax, 1
            0x49, 0xC7, 0x04, 0x00, 0x63, 0x00, 0x00, 0x00,  # mov qword ptr [r8 + rax], 99
            0x49, 0x8B, 0x00,  # mov rax, qword ptr [r8]
            0xC3,  # ret
        ]
    )
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "arena_alias_ws")
    ov = proj.overlay.clone()
    ov.add_mutable(vmctx_base, bytes(64), label="vmctx")

    mem_spec = karyo.ConcolicMemorySpec(arenas=[karyo.MemoryArena("vmctx", vmctx_base, 64)])
    fn = proj.func(0x140001000)

    res_default = fn.explore_concolic(
        config=karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            memory=mem_spec,
            post_opt=karyo.ConcolicPostOptSpec(level="full", fold_luts_before_gvn=False),
        ),
        overlay=ov,
    )
    res_pre_gvn = fn.explore_concolic(
        config=karyo.ConcolicConfig(
            entry_va=0x140001000,
            num_args=1,
            memory=mem_spec,
            post_opt=karyo.ConcolicPostOptSpec(level="full", fold_luts_before_gvn=True),
        ),
        overlay=ov,
    )
    assert "ret i64 99" in res_default.ir.text
    assert "ret i64 99" in res_pre_gvn.ir.text
    assert "ret i64 42" not in res_pre_gvn.ir.text
    eq = smt.verify_equiv(res_default.ir, res_pre_gvn.ir, overlay=ov)
    assert eq.equivalent, eq.reason
