"""Tests for the architecture guard installed in .githooks/."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

GUARD = Path(__file__).resolve().parents[2] / ".githooks" / "karyo-guard"


def _repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "src").mkdir()
    return tmp_path


def _stage(repo: Path, rel: str, body: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    subprocess.run(["git", "add", rel], cwd=repo, check=True)


def _check(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(GUARD), *args], cwd=repo, capture_output=True, text=True)


def test_text_find_workaround_is_rejected(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _stage(
        repo,
        "src/lifter/llvm_lifter.cpp",
        'bool is_stack_probe(const std::string& text) {\n'
        '  return text.find("rsp, rax") != std::string::npos;\n'
        "}\n",
    )
    result = _check(repo, "diff")
    assert result.returncode == 1
    assert "disassembly text match" in result.stderr
    assert "declarative layer" in result.stderr


def test_annotated_text_find_is_allowed(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _stage(
        repo,
        "src/lifter/llvm_lifter.cpp",
        '  return text.find("rsp, rax") != std::string::npos;  // KARYO-ALLOW: shared recognizer\n',
    )
    assert _check(repo, "diff").returncode == 0


def test_text_match_outside_core_is_allowed(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _stage(repo, "src/workspace.cpp", '  return text.find("rsp, rax") != std::string::npos;\n')
    assert _check(repo, "diff").returncode == 0


def test_raw_byte_pattern_in_core_is_rejected(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _stage(repo, "src/concolic/eval_walk.cpp", "  const uint8_t pat[] = {0x48, 0x3B, 0x0D};\n")
    result = _check(repo, "diff")
    assert result.returncode == 1
    assert "raw byte-pattern recognizer" in result.stderr


def test_magic_va_in_core_is_rejected(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _stage(repo, "src/smt/opaque_predicates.cpp", "  constexpr uint64_t kFoo = 0x140003008ULL;\n")
    result = _check(repo, "diff")
    assert result.returncode == 1
    assert "magic VA / hex constant" in result.stderr


def test_fix_commit_requires_root_cause_line(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    msg = tmp_path / "MSG"
    msg.write_text("fix(concolic): handle stack probe variant\n")
    result = _check(repo, "message", str(msg))
    assert result.returncode == 1
    assert "Root cause:" in result.stderr

    msg.write_text(
        "fix(concolic): handle stack probe variant\n\n"
        "Root cause: CallEffect; local patch avoided: special-casing this call in emit_node()\n"
    )
    assert _check(repo, "message", str(msg)).returncode == 0


def test_no_verify_fixpoint_is_rejected_and_annotated_allowed(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    # 1. Unbounded `instcombine<no-verify-fixpoint>` (missing max-iterations) is rejected.
    _stage(
        repo,
        "src/llvm_passes.cpp",
        '  const char* pipe = "instcombine<no-verify-fixpoint>";\n',
    )
    result = _check(repo, "diff")
    assert result.returncode == 1
    assert "without max-iterations=" in result.stderr
    assert "instcombine<max-iterations=8;no-verify-fixpoint>" in result.stderr

    # 2. Bounded `instcombine<max-iterations=4>` without `no-verify-fixpoint` (fatal abort in LLVM 19) is rejected.
    _stage(
        repo,
        "src/llvm_passes.cpp",
        '  const char* pipe = "instcombine<max-iterations=4>";\n',
    )
    result2 = _check(repo, "diff")
    assert result2.returncode == 1
    assert "without no-verify-fixpoint" in result2.stderr

    # 3. Malformed / zero `max-iterations` values are rejected.
    for bad in (
        "instcombine<max-iterations=0;no-verify-fixpoint>",
        "instcombine<max-iterations=;no-verify-fixpoint>",
        "instcombine<max-iterations=abc;no-verify-fixpoint>",
    ):
        _stage(repo, "src/llvm_passes.cpp", f'  const char* pipe = "{bad}";\n')
        bad_res = _check(repo, "diff")
        assert bad_res.returncode == 1, bad
        assert "without max-iterations=" in bad_res.stderr

    # 4. Bounded + non-fatal `instcombine` (in either option order) is accepted without KARYO-ALLOW.
    for good in (
        "instcombine<max-iterations=8;no-verify-fixpoint>",
        "instcombine<no-verify-fixpoint;max-iterations=8>",
    ):
        _stage(repo, "src/llvm_passes.cpp", f'  const char* pipe = "{good}";\n')
        assert _check(repo, "diff").returncode == 0, good

    # 5. KARYO-ALLOW still permits explicit exceptions.
    _stage(
        repo,
        "src/llvm_passes.cpp",
        '  const char* pipe = "instcombine<no-verify-fixpoint>";  // KARYO-ALLOW: test\n',
    )
    assert _check(repo, "diff").returncode == 0


def test_gep_apint64_near_accumulate_constant_offset(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _stage(
        repo,
        "src/passes/gep_helper.cpp",
        "  auto off = llvm::APInt(64, 0);\n"
        "  if (gep->accumulateConstantOffset(DL, off)) {}\n",
    )
    result = _check(repo, "diff")
    assert result.returncode == 1
    assert "hardcoded 64-bit APInt for GEP offset; use DataLayout::getIndexSizeInBits" in result.stderr
    assert "DataLayout::getIndexSizeInBits" in result.stderr

    _stage(
        repo,
        "src/passes/gep_helper.cpp",
        "  auto off = llvm::APInt(64, 0);  // KARYO-ALLOW: 64-bit host offset\n"
        "  if (gep->accumulateConstantOffset(DL, off)) {}\n",
    )
    assert _check(repo, "diff").returncode == 0

    _stage(
        repo,
        "src/passes/gep_helper.cpp",
        "  auto off = llvm::APInt(64, 0);\n"
        "  int a = 1;\n"
        "  int b = 2;\n"
        "  if (gep->accumulateConstantOffset(DL, off)) {}\n",
    )
    assert _check(repo, "diff").returncode == 0


def test_raw_intrinsic_literal_rejected_outside_intrinsics(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _stage(
        repo,
        "src/lifter/llvm_lifter.cpp",
        '  auto* fn = M.getFunction("karyo.intrinsic.rdtsc");\n',
    )
    result = _check(repo, "diff")
    assert result.returncode == 1
    assert "raw Karyo intrinsic/symbol literal outside intrinsics.{hpp,cpp}" in result.stderr
    assert "intrinsics.hpp" in result.stderr

    _stage(
        repo,
        "src/lifter/llvm_lifter.cpp",
        '  auto* fn = M.getFunction("karyo.intrinsic.rdtsc");  // KARYO-ALLOW: temp\n',
    )
    assert _check(repo, "diff").returncode == 0

    _stage(
        repo,
        "include/karyo/intrinsics.hpp",
        '  inline constexpr const char* kRdtsc = "karyo.intrinsic.rdtsc";\n'
        '  inline constexpr const char* kIatPrefix = "__karyo_iat_";\n',
    )
    assert _check(repo, "diff").returncode == 0


def test_byte_cond_pattern_and_passes_coverage(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _stage(
        repo,
        "src/passes/peephole.cpp",
        "  if (bytes[0] == 0x48 && bytes[1] == 0x8B) { return true; }\n",
    )
    result = _check(repo, "diff")
    assert result.returncode == 1
    assert "raw byte-by-byte conditional recognizer; use Zydis" in result.stderr
    assert "Zydis" in result.stderr

    _stage(
        repo,
        "src/passes/peephole.cpp",
        "  if (bytes[0] == 0x48 && bytes[1] == 0x8B) { return true; }  // KARYO-ALLOW: sig\n",
    )
    assert _check(repo, "diff").returncode == 0

    _stage(
        repo,
        "src/passes/peephole.cpp",
        '  return text.find("rsp, rax") != std::string::npos;\n',
    )
    result2 = _check(repo, "diff")
    assert result2.returncode == 1
    assert "disassembly text match" in result2.stderr


def test_duplicate_ir_evaluator_switch_rejected(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _stage(
        repo,
        "src/passes/foo.cpp",
        "  switch (opc) {\n"
        "    case llvm::Instruction::SDiv: return a;  // KARYO-ALLOW: attempt bypass\n"
        "  }\n",
    )
    result = _check(repo, "diff")
    assert result.returncode == 1
    assert "duplicate LLVM IR op evaluator switch" in result.stderr

    repo2 = _repo(tmp_path / "r2")
    _stage(
        repo2,
        "src/smt/opaque_predicates.cpp",
        "  switch (opc) {\n"
        "    case llvm::Instruction::Shl: return a;\n"
        "  }\n",
    )
    assert _check(repo2, "diff").returncode == 1

    repo3 = _repo(tmp_path / "r3")
    _stage(
        repo3,
        "src/ir_semantics.cpp",
        "  switch (opc) {\n"
        "    case llvm::Instruction::SDiv: return a;\n"
        "  }\n",
    )
    assert _check(repo3, "diff").returncode == 0

    repo4 = _repo(tmp_path / "r4")
    _stage(
        repo4,
        "src/smt_ir_eval.cpp",
        "  switch (opc) {\n"
        "    case llvm::Instruction::LShr: return a;\n"
        "  }\n",
    )
    assert _check(repo4, "diff").returncode == 0


def test_cross_layer_passes_include_rejected(tmp_path: Path) -> None:
    for idx, rel in enumerate([
        "src/smt/translator.cpp",
        "src/concolic/state.cpp",
        "src/finite_domain.cpp",
    ]):
        repo = _repo(tmp_path / f"r{idx}")
        inc = '"passes/ir_eval.hpp"' if rel == "src/finite_domain.cpp" else '"../passes/pass_utils.hpp"'
        _stage(repo, rel, f"#include {inc}  // KARYO-ALLOW: attempt bypass\n")
        res = _check(repo, "diff")
        assert res.returncode == 1
        assert "forbidden cross-layer include" in res.stderr


def test_upward_include_in_ir_analysis_rejected(tmp_path: Path) -> None:
    for idx, (rel, inc) in enumerate([
        ("src/ir_semantics.cpp", "<karyo/smt_engine.hpp>"),
        ("src/finite_domain.cpp", "<karyo/llvm_passes.hpp>"),
    ]):
        repo = _repo(tmp_path / f"r{idx}")
        _stage(repo, rel, f"#include {inc}\n")
        res = _check(repo, "diff")
        assert res.returncode == 1
        assert "forbidden upward include" in res.stderr


def test_mutating_smt_engine_signature_rejected(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _stage(
        repo,
        "include/karyo/smt_engine.hpp",
        "  static uint32_t fold_opaque_predicates(llvm::Module& mod, Arch arch);\n",
    )
    res = _check(repo, "diff")
    assert res.returncode == 1
    assert "SmtEngine must remain read-only" in res.stderr

    repo2 = _repo(tmp_path / "r2")
    _stage(
        repo2,
        "include/karyo/smt_engine.hpp",
        "  static uint32_t find_opaque_predicates(const llvm::Module& mod, Arch arch);\n",
    )
    assert _check(repo2, "diff").returncode == 0


def test_block_and_func_name_scraping_rejected(tmp_path: Path) -> None:
    for idx, pat in enumerate([
        'if (nm.starts_with("bb_")) {}  // KARYO-ALLOW: bypass\n',
        'if (fn.starts_with("sub_")) {}\n',
    ]):
        repo = _repo(tmp_path / f"r{idx}")
        _stage(repo, "src/passes/indirect_branch_pass.cpp", pat)
        res = _check(repo, "diff")
        assert res.returncode == 1
        assert "block/function name scraping" in res.stderr


def test_undef_phi_fabrication_in_cfg_rewriter_rejected(tmp_path: Path) -> None:
    for idx, rel in enumerate(["src/ir_verbs.cpp", "src/passes/indirect_branch_pass.cpp"]):
        repo = _repo(tmp_path / f"r{idx}")
        _stage(repo, rel, "  phi.addIncoming(llvm::UndefValue::get(phi.getType()), bb);\n")
        res = _check(repo, "diff")
        assert res.returncode == 1
        assert "silent UndefValue fabrication" in res.stderr


def test_parse_pass_pipeline_bare_instcombine_rejected(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _stage(
        repo,
        "src/concolic/eval_lift.cpp",
        '  if (auto err = PB.parsePassPipeline(MPM, "sroa,instcombine,dce")) {}\n',
    )
    res = _check(repo, "diff")
    assert res.returncode == 1
    assert "bare instcombine" in res.stderr

    repo2 = _repo(tmp_path / "r2")
    _stage(
        repo2,
        "src/concolic/eval_lift.cpp",
        '  if (auto err = PB.parsePassPipeline(MPM, "sroa,instcombine<max-iterations=8;no-verify-fixpoint>,dce")) {}\n',
    )
    assert _check(repo2, "diff").returncode == 0


def test_karyo_allow_ratchet_and_cmake_dag_check_tree(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "src" / "foo.cpp").write_text("int x = 1;  // KARYO-ALLOW: unbaselined\n")
    res = _check(repo, "check-tree", str(repo))
    assert res.returncode == 1
    assert "exceeds ratchet baseline" in res.stderr

    repo2 = _repo(tmp_path / "r2")
    (repo2 / "CMakeLists.txt").write_text(
        "add_library(karyo_smt STATIC src/smt/a.cpp)\n"
        "target_link_libraries(karyo_smt PUBLIC karyo_ir_analysis karyo_passes)\n"
    )
    res2 = _check(repo2, "check-tree", str(repo2))
    assert res2.returncode == 1
    assert "karyo_smt must not link higher-layer target karyo_passes" in res2.stderr


def test_file_loc_ratchet_check_tree(tmp_path: Path) -> None:
    repo_cpp = _repo(tmp_path / "cpp_over")
    (repo_cpp / "src" / "big.cpp").write_text("// line\n" * 2001)
    res_cpp = _check(repo_cpp, "check-tree", str(repo_cpp))
    assert res_cpp.returncode == 1
    assert "src/big.cpp: line count 2001 exceeds LOC ratchet 2000" in res_cpp.stderr

    repo_hpp = _repo(tmp_path / "hpp_over")
    (repo_hpp / "include" / "karyo").mkdir(parents=True)
    (repo_hpp / "include" / "karyo" / "big.hpp").write_text("// line\n" * 601)
    res_hpp = _check(repo_hpp, "check-tree", str(repo_hpp))
    assert res_hpp.returncode == 1
    assert "include/karyo/big.hpp: line count 601 exceeds LOC ratchet 600" in res_hpp.stderr

    repo_ok = _repo(tmp_path / "within_limits")
    (repo_ok / "src" / "ok.cpp").write_text("// line\n" * 2000)
    (repo_ok / "include" / "karyo").mkdir(parents=True)
    (repo_ok / "include" / "karyo" / "ok.hpp").write_text("// line\n" * 600)
    (repo_ok / "include" / "karyo" / "concolic_explorer.hpp").write_text("// line\n" * 630)
    assert _check(repo_ok, "check-tree", str(repo_ok)).returncode == 0

    repo_base_over = _repo(tmp_path / "baseline_over")
    (repo_base_over / "include" / "karyo").mkdir(parents=True)
    (repo_base_over / "include" / "karyo" / "concolic_explorer.hpp").write_text("// line\n" * 631)
    res_base = _check(repo_base_over, "check-tree", str(repo_base_over))
    assert res_base.returncode == 1
    assert "include/karyo/concolic_explorer.hpp: line count 631 exceeds LOC ratchet 630" in res_base.stderr


def test_live_repo_passes_karyo_guard_check_tree() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    res = _check(repo_root, "check-tree", str(repo_root))
    assert res.returncode == 0, res.stderr


def test_mutating_smt_engine_signature_mixed_and_pointer_rejected(tmp_path: Path) -> None:
    bad_sigs = [
        "  static void f(const llvm::Module& a, llvm::Module& b);\n",
        "  static void f(llvm::Module* m);  // KARYO-ALLOW: bypass\n",
        "  static void f(LiftedModule& m);\n",
    ]
    for idx, sig in enumerate(bad_sigs):
        repo = _repo(tmp_path / f"bad{idx}")
        _stage(repo, "include/karyo/smt_engine.hpp", sig)
        res = _check(repo, "diff")
        assert res.returncode == 1, sig
        assert "SmtEngine must remain read-only" in res.stderr

    good_sigs = [
        "  static void f(const llvm::Module& a, const llvm::Module* b);\n",
        "  static void f(\n    const\n    llvm::Module& a);\n",
    ]
    for idx, sig in enumerate(good_sigs):
        repo = _repo(tmp_path / f"good{idx}")
        _stage(repo, "include/karyo/smt_engine.hpp", sig)
        res = _check(repo, "diff")
        assert res.returncode == 0, res.stderr


def test_parse_pass_pipeline_error_string_not_false_positive(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _stage(
        repo,
        "src/concolic/eval_lift.cpp",
        '  if (auto err = PB.parsePassPipeline(MPM, "instcombine<max-iterations=8;no-verify-fixpoint>")) {\n'
        '    throw std::runtime_error("failed to run instcombine");\n'
        "  }\n",
    )
    res = _check(repo, "diff")
    assert res.returncode == 0, res.stderr

    repo2 = _repo(tmp_path / "r2")
    _stage(
        repo2,
        "src/concolic/eval_lift.cpp",
        '  const char* kFastClonePasses = "sroa,instcombine,dce";  // KARYO-ALLOW: bypass\n',
    )
    res2 = _check(repo2, "diff")
    assert res2.returncode == 1
    assert "bare instcombine" in res2.stderr


def test_cmake_dag_genex_transitive_leaf_and_cycle_rejected(tmp_path: Path) -> None:
    bad_cmakes = [
        (
            "genex",
            "target_link_libraries(karyo_smt PUBLIC karyo_ir_analysis $<LINK_ONLY:karyo_passes>)\n",
            "karyo_smt must not link higher-layer target karyo_passes",
        ),
        (
            "transitive",
            "target_link_libraries(karyo_smt PUBLIC karyo_helper)\n"
            "target_link_libraries(karyo_helper PUBLIC karyo_passes)\n",
            "karyo_smt must not link higher-layer target karyo_passes",
        ),
        (
            "leaf",
            "target_link_libraries(karyo_emulator PUBLIC karyo_base karyo_passes)\n",
            "karyo_emulator must not link higher-layer target karyo_passes",
        ),
        (
            "cycle",
            "target_link_libraries(karyo_a PUBLIC karyo_b)\n"
            "target_link_libraries(karyo_b PUBLIC karyo_a)\n",
            "target link cycle detected: karyo_a -> karyo_b -> karyo_a",
        ),
    ]
    for name, content, expected_msg in bad_cmakes:
        repo = _repo(tmp_path / name)
        (repo / "CMakeLists.txt").write_text(content)
        res = _check(repo, "check-tree", str(repo))
        assert res.returncode == 1, name
        assert expected_msg in res.stderr


def _find_archive(build_dir: Path, lib: str) -> Path:
    candidates = [build_dir / f"lib{lib}.a", build_dir / f"{lib}.lib"]
    archives = [path for path in candidates if path.is_file()]
    assert archives, f"Missing archive for {lib}, expected one of: {candidates}"
    assert len(archives) == 1, f"Ambiguous archives for {lib}: {archives}"
    return archives[0]


def _find_nm() -> str:
    nm = shutil.which("llvm-nm") or shutil.which("nm")
    assert nm is not None, "Missing symbol inspection tool: install llvm-nm or nm on PATH"
    return nm


@pytest.mark.parametrize("filename", ["libkaryo_base.a", "karyo_base.lib"])
def test_archive_selection_accepts_platform_filename(tmp_path: Path, filename: str) -> None:
    archive = tmp_path / filename
    archive.write_bytes(b"!<arch>\n")
    assert _find_archive(tmp_path, "karyo_base") == archive


def test_archive_selection_rejects_missing_archive(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="Missing archive for karyo_base"):
        _find_archive(tmp_path, "karyo_base")


def test_archive_selection_rejects_ambiguous_archives(tmp_path: Path) -> None:
    for filename in ["libkaryo_base.a", "karyo_base.lib"]:
        (tmp_path / filename).write_bytes(b"!<arch>\n")
    with pytest.raises(AssertionError, match="Ambiguous archives for karyo_base"):
        _find_archive(tmp_path, "karyo_base")


@pytest.mark.parametrize(
    ("available", "expected"),
    [({"llvm-nm", "nm"}, "llvm-nm"), ({"llvm-nm"}, "llvm-nm"), ({"nm"}, "nm")],
)
def test_nm_selection_prefers_llvm_nm(monkeypatch, available: set[str], expected: str) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: name if name in available else None)
    assert _find_nm() == expected


def test_nm_selection_rejects_missing_tools(monkeypatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(AssertionError, match="Missing symbol inspection tool"):
        _find_nm()


def test_live_repo_archives_have_zero_upward_symbol_deps() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    try:
        import _karyo_native  # type: ignore

        build_dir = Path(_karyo_native.__file__).resolve().parents[1]
    except Exception:
        build_dir = repo_root / "build"

    allowed_deps = {
        "karyo_base": set(),
        "karyo_ir_analysis": {"karyo_base"},
        "karyo_smt": {"karyo_ir_analysis", "karyo_base"},
        "karyo_emulator": {"karyo_base"},
        "karyo_patcher": {"karyo_base"},
        "karyo_workspace": {"karyo_base"},
        "karyo_passes": {"karyo_smt", "karyo_ir_analysis", "karyo_base"},
        "karyo_concolic": {"karyo_passes", "karyo_smt", "karyo_ir_analysis", "karyo_emulator", "karyo_base"},
        "karyo_project": {
            "karyo_concolic",
            "karyo_patcher",
            "karyo_emulator",
            "karyo_workspace",
            "karyo_passes",
            "karyo_smt",
            "karyo_ir_analysis",
            "karyo_base",
        },
    }

    nm = _find_nm()
    defined: dict[str, set[str]] = {}
    undef: dict[str, set[str]] = {}
    for lib in allowed_deps:
        archive = _find_archive(build_dir, lib)
        out_def = subprocess.check_output([nm, "-g", "--defined-only", str(archive)], text=True)
        defined[lib] = {ln.split()[-1] for ln in out_def.splitlines() if " " in ln}
        out_und = subprocess.check_output([nm, "-u", str(archive)], text=True)
        undef[lib] = {ln.split()[-1] for ln in out_und.splitlines() if "karyo" in ln}

    violations: list[str] = []
    for lib, allowed in allowed_deps.items():
        for sym in sorted(undef[lib]):
            owners = [cand for cand, syms in defined.items() if sym in syms]
            if not owners:
                continue
            if not any(owner in allowed or owner == lib for owner in owners):
                violations.append(f"{lib} references {sym} defined in {owners}")

    assert not violations, "Cross-layer symbol leaks:\n" + "\n".join(violations)


def test_check_tree_rejects_promoted_structural_violations(tmp_path: Path) -> None:
    cases = [
        (
            "dup_eval_switch",
            "src/smt/foo.cpp",
            "void f(unsigned opc) { switch (opc) { case llvm::Instruction::SDiv: break; } }\n",
            "duplicate LLVM IR op evaluator switch",
        ),
        (
            "cross_layer_include",
            "src/smt/foo.cpp",
            '#include "../passes/cfg_rewrite.hpp"\n',
            "forbidden cross-layer include from src/passes/",
        ),
        (
            "upward_ir_analysis_include",
            "src/ir_semantics.cpp",
            "#include <karyo/smt_engine.hpp>\n",
            "forbidden upward include in read-only IR analysis layer",
        ),
        (
            "cfg_undef_fabrication",
            "src/passes/cfg_rewrite.cpp",
            "void g(llvm::Type* t) { (void)llvm::UndefValue::get(t); }\n",
            "silent UndefValue fabrication in CFG/PHI rewriter",
        ),
        (
            "mutating_smt_engine_header",
            "include/karyo/smt_engine.hpp",
            "namespace karyo { struct SmtEngine { static void bad(llvm::Module& m); }; }\n",
            "SmtEngine must remain read-only",
        ),
        (
            "sub_name_scraping",
            "src/smt/foo.cpp",
            'bool is_sub(const llvm::Function* F) { return F->getName().starts_with("sub_"); }\n',
            "block/function name scraping",
        ),
        (
            "bb_name_scraping",
            "src/passes/foo.cpp",
            'bool is_bb(const llvm::BasicBlock* BB) { return BB->getName().starts_with("bb_"); }\n',
            "block/function name scraping",
        ),
        (
            "bare_instcombine_var",
            "src/concolic/foo.cpp",
            'constexpr const char* kFastClonePasses = "function(sroa,instcombine,dce)";\n',
            "bare instcombine in pass pipeline string",
        ),
        (
            "bare_instcombine_parse",
            "src/concolic/bar.cpp",
            'void run(llvm::PassBuilder& pb, llvm::ModulePassManager& mpm) { (void)pb.parsePassPipeline(mpm, "instcombine"); }\n',
            "bare instcombine in parsePassPipeline call",
        ),
    ]
    for name, rel, body, expected_msg in cases:
        repo = _repo(tmp_path / name)
        fpath = repo / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(body)
        res = _check(repo, "check-tree", str(repo))
        assert res.returncode == 1, name
        assert expected_msg in res.stderr


