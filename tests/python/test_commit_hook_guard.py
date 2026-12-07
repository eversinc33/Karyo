"""Tests for the architecture guard installed in .githooks/."""

import subprocess
from pathlib import Path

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
    return subprocess.run([str(GUARD), *args], cwd=repo, capture_output=True, text=True)


def test_text_find_workaround_is_rejected(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _stage(
        repo,
        "src/llvm_lifter.cpp",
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
        "src/llvm_lifter.cpp",
        '  return text.find("rsp, rax") != std::string::npos;  // KARYO-ALLOW: shared recognizer\n',
    )
    assert _check(repo, "diff").returncode == 0


def test_text_match_outside_core_is_allowed(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _stage(repo, "src/cli_main.cpp", '  return text.find("rsp, rax") != std::string::npos;\n')
    assert _check(repo, "diff").returncode == 0


def test_raw_byte_pattern_in_core_is_rejected(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _stage(repo, "src/concolic/step.cpp", "  const uint8_t pat[] = {0x48, 0x3B, 0x0D};\n")
    result = _check(repo, "diff")
    assert result.returncode == 1
    assert "raw byte-pattern recognizer" in result.stderr


def test_magic_va_in_core_is_rejected(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _stage(repo, "src/z3_engine.cpp", "  constexpr uint64_t kFoo = 0x140003008ULL;\n")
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
    _stage(
        repo,
        "src/llvm_passes.cpp",
        '  const char* pipe = "instcombine<no-verify-fixpoint>";\n',
    )
    result = _check(repo, "diff")
    assert result.returncode == 1
    assert "instcombine<no-verify-fixpoint> banned; use max-iterations=4" in result.stderr
    assert "instcombine<max-iterations=4>" in result.stderr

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
        "src/llvm_lifter.cpp",
        '  auto* fn = M.getFunction("karyo.intrinsic.rdtsc");\n',
    )
    result = _check(repo, "diff")
    assert result.returncode == 1
    assert "raw Karyo intrinsic/symbol literal outside intrinsics.{hpp,cpp}" in result.stderr
    assert "intrinsics.hpp" in result.stderr

    _stage(
        repo,
        "src/llvm_lifter.cpp",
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

