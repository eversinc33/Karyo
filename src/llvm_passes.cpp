#include <karyo/cobra_mba.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/z3_engine.hpp>

#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>

#include <cctype>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace karyo {

namespace {

std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return "";
  size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

std::string normalize_instcombine_tokens(const std::string& pipeline) {
  std::string out;
  out.reserve(pipeline.size() + 32);
  size_t i = 0;
  while (i < pipeline.size()) {
    const unsigned char ch = static_cast<unsigned char>(pipeline[i]);
    if (std::isalnum(ch) || ch == '_' || ch == '-') {
      size_t j = i;
      int angle_depth = 0;
      while (j < pipeline.size()) {
        const unsigned char cj = static_cast<unsigned char>(pipeline[j]);
        if (cj == '<') {
          ++angle_depth;
        } else if (cj == '>' && angle_depth > 0) {
          --angle_depth;
          ++j;
          if (angle_depth == 0) break;
          continue;
        } else if (angle_depth == 0 && !(std::isalnum(cj) || cj == '_' || cj == '-')) {
          break;
        }
        ++j;
      }
      const std::string_view tok(pipeline.data() + i, j - i);
      if (tok == "instcombine") {
        out.append("instcombine<max-iterations=4>");
      } else {
        out.append(tok);
      }
      i = j;
    } else {
      out.push_back(pipeline[i++]);
    }
  }
  return out;
}

}  // namespace

namespace passes {

uint32_t simplify_mba_cobra(llvm::Module& mod, bool verify_z3, uint32_t max_vars, uint32_t min_ast_size,
                            uint32_t total_timeout_ms, uint32_t max_exprs) {
  return CoBRAEngine::simplify_module(mod, verify_z3, max_vars, min_ast_size, total_timeout_ms, max_exprs);
}

uint32_t fold_opaque_predicates(llvm::Module& mod, Arch arch, const OverlayMap* overlay, uint32_t timeout_ms) {
  return Z3Engine::fold_opaque_predicates(mod, arch, overlay, timeout_ms);
}

bool clone_mem_inst_with_ptr(llvm::Instruction* mem_inst, llvm::Value* new_ptr, llvm::IRBuilderBase& B) {
  if (auto* ld = llvm::dyn_cast_or_null<llvm::LoadInst>(mem_inst)) {
    auto* nld = B.CreateAlignedLoad(ld->getType(), new_ptr, ld->getAlign(), ld->isVolatile());
    nld->setOrdering(ld->getOrdering());
    nld->setSyncScopeID(ld->getSyncScopeID());
    nld->copyMetadata(*ld);
    ld->replaceAllUsesWith(nld);
    return true;
  }
  if (auto* st = llvm::dyn_cast_or_null<llvm::StoreInst>(mem_inst)) {
    auto* nst = B.CreateAlignedStore(st->getValueOperand(), new_ptr, st->getAlign(), st->isVolatile());
    nst->setOrdering(st->getOrdering());
    nst->setSyncScopeID(st->getSyncScopeID());
    nst->copyMetadata(*st);
    return true;
  }
  return false;
}

}  // namespace passes

llvm::PreservedAnalyses CoBRAMBAPass::run(llvm::Module& mod, llvm::ModuleAnalysisManager&) {
  bool has_defs = false;
  for (const auto& f : mod) {
    if (!f.isDeclaration() && !f.empty()) {
      has_defs = true;
      break;
    }
  }
  (void)passes::simplify_mba_cobra(mod, verify_z3, max_vars, min_ast_size, total_timeout_ms, max_exprs);
  // simplify_mba_cobra runs early-cse and instcombine across non-empty functions even when 0 MBA roots rewrite.
  if (!has_defs) return llvm::PreservedAnalyses::all();
  return llvm::PreservedAnalyses::none();
}

IRMetrics LiftedModule::run_passes(const std::string& pipeline, const OverlayMap* overlay) {
  if (pipeline.empty()) return metrics();
  const std::string normalized_pipeline = normalize_instcombine_tokens(pipeline);

  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;

  llvm::PassBuilder PB;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  register_karyo_passes(PB, arch_, overlay);

  // If the caller already passed structured NewPM syntax (contains '(' or ')'), parse directly.
  if (normalized_pipeline.find('(') != std::string::npos || normalized_pipeline.find(')') != std::string::npos) {
    llvm::ModulePassManager MPM;
    if (auto err = PB.parsePassPipeline(MPM, normalized_pipeline)) {
      throw std::runtime_error("Invalid LLVM pass pipeline '" + normalized_pipeline +
                               "': " + llvm::toString(std::move(err)));
    }
    MPM.run(*mod_, MAM);
  } else {
    // Split flat comma-separated pipeline into module-level items (Karyo PassInfoMixin passes,
    // `default<O*>`, and LLVM module passes) and function-level pass groups wrapped in `function(...)`.
    std::vector<std::string> tokens;
    {
      std::stringstream ss(normalized_pipeline);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        tok = trim(tok);
        if (!tok.empty()) tokens.push_back(tok);
      }
    }

    auto is_module_level = [&](const std::string& tok) -> bool {
      if (is_karyo_pass_name(tok)) return true;
      llvm::FunctionPassManager probe_fpm;
      if (auto err = PB.parsePassPipeline(probe_fpm, tok)) {
        llvm::consumeError(std::move(err));
        return true;
      }
      return false;
    };

    std::vector<std::string> module_elems;
    std::vector<std::string> pending_fn;
    auto flush_fn = [&]() {
      if (pending_fn.empty()) return;
      std::string group = "function(";
      for (size_t i = 0; i < pending_fn.size(); ++i) {
        if (i > 0) group += ",";
        group += pending_fn[i];
      }
      group += ")";
      module_elems.push_back(std::move(group));
      pending_fn.clear();
    };

    for (const auto& tok : tokens) {
      std::string norm = tok;
      if (is_module_level(norm)) {
        flush_fn();
        module_elems.push_back(std::move(norm));
      } else {
        pending_fn.push_back(std::move(norm));
      }
    }
    flush_fn();

    if (!module_elems.empty()) {
      std::string joined;
      for (size_t i = 0; i < module_elems.size(); ++i) {
        if (i > 0) joined += ",";
        joined += module_elems[i];
      }
      llvm::ModulePassManager MPM;
      if (auto err = PB.parsePassPipeline(MPM, joined)) {
        throw std::runtime_error("Invalid LLVM pass pipeline '" + joined + "': " + llvm::toString(std::move(err)));
      }
      MPM.run(*mod_, MAM);
    }
  }

  return metrics();
}

}  // namespace karyo
