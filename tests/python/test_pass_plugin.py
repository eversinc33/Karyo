"""End-to-end tests for `karyo.load_pass_plugin` and native LLVM 19 pass plugin composition."""

from __future__ import annotations

from pathlib import Path
import shlex
import shutil
import subprocess

import pytest

import karyo
from karyo import passes


_PLUGIN_CPP = r"""
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Passes/PassPlugin.h>

#include <cstdint>
#include <string>

namespace {

struct PyDemoMarkerAnalysis : llvm::AnalysisInfoMixin<PyDemoMarkerAnalysis> {
  static llvm::AnalysisKey Key;
  struct Result {
    uint32_t hits = 0;
  };

  Result run(llvm::Function& F, llvm::FunctionAnalysisManager&) {
    uint32_t hits = 0;
    for (llvm::BasicBlock& BB : F) {
      for (llvm::Instruction& I : BB) {
        if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I);
            bo && bo->getOpcode() == llvm::Instruction::Xor) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
              ci && ci->getZExtValue() == 0xCAFEULL) {
            ++hits;
          }
        }
      }
    }
    return Result{hits};
  }
};

llvm::AnalysisKey PyDemoMarkerAnalysis::Key;

struct PyDemoFoldXorPass : llvm::PassInfoMixin<PyDemoFoldXorPass> {
  llvm::PreservedAnalyses run(llvm::Function& F, llvm::FunctionAnalysisManager& FAM) {
    if (FAM.getResult<PyDemoMarkerAnalysis>(F).hits == 0) return llvm::PreservedAnalyses::all();
    bool changed = false;
    for (llvm::BasicBlock& BB : F) {
      for (auto it = BB.begin(), end = BB.end(); it != end;) {
        llvm::Instruction& I = *it++;
        auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I);
        if (!bo || bo->getOpcode() != llvm::Instruction::Xor || !bo->getType()->isIntegerTy(64)) continue;
        auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
        if (!ci || ci->getZExtValue() != 0xCAFEULL) continue;
        auto* add = llvm::BinaryOperator::CreateAdd(
            bo->getOperand(0), llvm::ConstantInt::get(bo->getType(), 7), "", bo->getIterator());
        bo->replaceAllUsesWith(add);
        bo->eraseFromParent();
        changed = true;
      }
    }
    return changed ? llvm::PreservedAnalyses::none() : llvm::PreservedAnalyses::all();
  }
};

struct PyDemoTagModulePass : llvm::PassInfoMixin<PyDemoTagModulePass> {
  uint64_t tag = 1;

  llvm::PreservedAnalyses run(llvm::Module& M, llvm::ModuleAnalysisManager&) {
    bool changed = false;
    const std::string tag_str = std::to_string(tag);
    for (llvm::Function& F : M) {
      if (F.isDeclaration()) continue;
      F.addFnAttr("karyo.py_plugin_tag", tag_str);
      changed = true;
    }
    return changed ? llvm::PreservedAnalyses::none() : llvm::PreservedAnalyses::all();
  }
};

}  // namespace

extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "PyDemoPassPlugin", "v0.2", [](llvm::PassBuilder& PB) {
            PB.registerAnalysisRegistrationCallback([](llvm::FunctionAnalysisManager& FAM) {
              FAM.registerPass([] { return PyDemoMarkerAnalysis(); });
            });
            PB.registerPipelineParsingCallback(
                [](llvm::StringRef Name, llvm::FunctionPassManager& FPM,
                   llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) {
                  if (Name == "py-demo-fold-xor") {
                    FPM.addPass(PyDemoFoldXorPass());
                    return true;
                  }
                  return false;
                });
            PB.registerPipelineParsingCallback(
                [](llvm::StringRef Name, llvm::ModulePassManager& MPM,
                   llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) {
                  if (Name == "py-demo-tag-module") {
                    MPM.addPass(PyDemoTagModulePass{});
                    return true;
                  }
                  if (Name.starts_with("py-demo-tag-module<tag=") && Name.ends_with(">")) {
                    uint64_t v = 0;
                    if (!Name.slice(23, Name.size() - 1).getAsInteger(10, v)) {
                      MPM.addPass(PyDemoTagModulePass{{}, v});
                      return true;
                    }
                  }
                  return false;
                });
          }};
}
"""


def _compile_test_plugin(tmp_path: Path) -> Path:
    gxx = shutil.which("g++")
    llvm_cfg = shutil.which("llvm-config-19")
    if not gxx or not llvm_cfg:
        pytest.skip("g++ and llvm-config-19 are required to compile LLVM pass plugin")

    src = tmp_path / "py_demo_plugin.cpp"
    out = tmp_path / "py_demo_plugin.so"
    src.write_text(_PLUGIN_CPP, encoding="utf-8")

    cxxflags = shlex.split(
        subprocess.check_output([llvm_cfg, "--cxxflags"], text=True).strip()
    )
    linkflags = shlex.split(
        subprocess.check_output(
            [llvm_cfg, "--ldflags", "--link-shared", "--libs"], text=True
        ).strip()
    )
    cmd = [gxx, "-shared", "-fPIC", "-O2", *cxxflags, str(src), "-o", str(out), *linkflags]
    subprocess.run(cmd, check=True)
    return out


def test_load_pass_plugin_error_handling(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        karyo.load_pass_plugin("")
    with pytest.raises(RuntimeError):
        karyo.load_pass_plugin(tmp_path)
    with pytest.raises(RuntimeError):
        karyo.load_pass_plugin(tmp_path / "does_not_exist.so")
    bogus = tmp_path / "not_an_elf.so"
    bogus.write_bytes(b"not a shared library")
    with pytest.raises(RuntimeError):
        karyo.load_pass_plugin(bogus)


def test_load_pass_plugin_e2e_compose_flat_structured_and_lift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin_so = _compile_test_plugin(tmp_path)
    symlink_so = tmp_path / "alias_plugin.so"
    symlink_so.symlink_to(plugin_so)

    # Bare filename in $PWD resolves cleanly via canonical path.
    monkeypatch.chdir(tmp_path)
    info = karyo.load_pass_plugin(plugin_so.name)
    assert isinstance(info, karyo.PassPluginInfo)
    assert info.name == "PyDemoPassPlugin"
    assert info.version == "v0.2"
    assert Path(info.path) == plugin_so.resolve()
    assert info.to_dict()["name"] == "PyDemoPassPlugin"

    # Symlink / Path reload is idempotent and does not duplicate registry entries.
    count_after_first = len(karyo.loaded_pass_plugins())
    info_dup = karyo.load_pass_plugin(symlink_so)
    assert info_dup.path == info.path
    assert len(karyo.loaded_pass_plugins()) == count_after_first
    assert any(p.path == info.path and p.name == "PyDemoPassPlugin" for p in karyo.loaded_pass_plugins())

    ir_text = """
define i64 @target_fn(i64 %x) {
entry:
  %a = xor i64 %x, 51966
  %b = add i64 %a, 3
  ret i64 %b
}
"""
    # 1. Flat pipeline mixing string pass name, parameterized PassSpec, and built-in passes.
    ir1 = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    ir1.run_passes([passes.PassSpec("py-demo-tag-module")(tag=42), "py-demo-fold-xor", passes.InstCombine])
    ok, err = ir1.verify()
    assert ok, err
    assert "add i64 %x, 10" in ir1.text
    assert '"karyo.py_plugin_tag"="42"' in ir1.text

    # 2. Structured NewPM pipeline interleaved with Karyo built-in pass.
    ir2 = karyo.module_from_ir(ir_text, arch="x86_64", entry_va=0x140001000)
    ir2.run_passes("mba_simplify,module(py-demo-tag-module<tag=88>,function(py-demo-fold-xor,instcombine<max-iterations=4>))")
    ok, err = ir2.verify()
    assert ok, err
    assert "add i64 %x, 10" in ir2.text
    assert '"karyo.py_plugin_tag"="88"' in ir2.text

    # 3. Also works via `Function.lift(opt_pipeline=...)` on lifted x86-64 code:
    #    mov rax, rcx ; xor eax, 0xCAFE ; add rax, 3 ; ret
    code = bytes([
        0x48, 0x89, 0xC8,                          # mov rax, rcx
        0x48, 0x35, 0xFE, 0xCA, 0x00, 0x00,        # xor rax, 0xCAFE
        0x48, 0x83, 0xC0, 0x03,                    # add rax, 3
        0xC3,                                      # ret
    ])
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "ws.karyo")
    fn = proj.func(0x140001000)
    lifted = fn.lift(opt_pipeline="mem2reg,instcombine,py-demo-fold-xor,py-demo-tag-module<tag=5>,instcombine,dce")
    ok, err = lifted.verify()
    assert ok, err
    assert "add i64 %rcx, 10" in lifted.text
    assert '"karyo.py_plugin_tag"="5"' in lifted.text
