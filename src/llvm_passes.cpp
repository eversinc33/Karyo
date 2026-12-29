#include <karyo/cobra_mba.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/smt_engine.hpp>

#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassInstrumentation.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Passes/PassPlugin.h>

#include <cctype>
#include <filesystem>
#include <mutex>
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
        out.append("instcombine<max-iterations=8;no-verify-fixpoint>");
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

bool pipeline_has_pass_token(std::string_view pipeline, std::string_view target) {
  size_t i = 0;
  while (i < pipeline.size()) {
    const unsigned char ch = static_cast<unsigned char>(pipeline[i]);
    if (std::isalnum(ch) || ch == '_' || ch == '-') {
      size_t j = i;
      while (j < pipeline.size()) {
        const unsigned char cj = static_cast<unsigned char>(pipeline[j]);
        if (!(std::isalnum(cj) || cj == '_' || cj == '-')) break;
        ++j;
      }
      if (pipeline.substr(i, j - i) == target) return true;
      i = j;
    } else {
      ++i;
    }
  }
  return false;
}

struct LoadedPassPlugin {
  PassPluginInfo info;
  llvm::PassPlugin plugin;
};

struct PassPluginRegistry {
  std::mutex mu;
  std::vector<LoadedPassPlugin> plugins;
};

PassPluginRegistry& pass_plugin_registry() {
  static PassPluginRegistry reg;
  return reg;
}

std::vector<llvm::PassPlugin> snapshot_pass_plugins() {
  auto& reg = pass_plugin_registry();
  std::lock_guard<std::mutex> lock(reg.mu);
  std::vector<llvm::PassPlugin> out;
  out.reserve(reg.plugins.size());
  for (const auto& entry : reg.plugins) {
    out.push_back(entry.plugin);
  }
  return out;
}

}  // namespace

PassPluginInfo load_pass_plugin(const std::string& path) {
  if (path.empty() || path.find('\0') != std::string::npos) {
    throw std::invalid_argument("Pass plugin path must be non-empty and contain no NUL bytes");
  }

  std::error_code ec;
  const std::filesystem::path fs_path(path);
  std::string load_path = path;
  std::string key_path = path;
  if (std::filesystem::exists(fs_path, ec) && !ec) {
    if (std::filesystem::is_directory(fs_path, ec) && !ec) {
      throw std::runtime_error("Pass plugin path is a directory: '" + path + "'");
    }
    const std::filesystem::path canon = std::filesystem::canonical(fs_path, ec);
    if (!ec && !canon.empty()) {
      load_path = canon.string();
      key_path = load_path;
    }
  }

  auto& reg = pass_plugin_registry();
  std::lock_guard<std::mutex> lock(reg.mu);
  for (const auto& entry : reg.plugins) {
    if (entry.info.path == key_path) {
      return entry.info;
    }
  }

  llvm::Expected<llvm::PassPlugin> loaded = llvm::PassPlugin::Load(load_path);
  if (!loaded) {
    throw std::runtime_error("Failed to load LLVM pass plugin '" + path + "': " + llvm::toString(loaded.takeError()));
  }

  PassPluginInfo info{
      key_path,
      loaded->getPluginName().str(),
      loaded->getPluginVersion().str(),
  };
  reg.plugins.push_back(LoadedPassPlugin{info, std::move(*loaded)});
  return info;
}

std::vector<PassPluginInfo> loaded_pass_plugins() {
  auto& reg = pass_plugin_registry();
  std::lock_guard<std::mutex> lock(reg.mu);
  std::vector<PassPluginInfo> out;
  out.reserve(reg.plugins.size());
  for (const auto& entry : reg.plugins) {
    out.push_back(entry.info);
  }
  return out;
}

namespace passes {

uint32_t simplify_mba_cobra(llvm::Module& mod, bool verify_smt, uint32_t max_vars, uint32_t min_ast_size,
                            uint32_t total_timeout_ms, uint32_t max_exprs) {
  return CoBRAEngine::simplify_module(mod, verify_smt, max_vars, min_ast_size, total_timeout_ms, max_exprs);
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
  if (auto* rmw = llvm::dyn_cast_or_null<llvm::AtomicRMWInst>(mem_inst)) {
    auto* nrmw = B.CreateAtomicRMW(rmw->getOperation(), new_ptr, rmw->getValOperand(), rmw->getAlign(),
                                   rmw->getOrdering(), rmw->getSyncScopeID());
    nrmw->setVolatile(rmw->isVolatile());
    nrmw->copyMetadata(*rmw);
    rmw->replaceAllUsesWith(nrmw);
    return true;
  }
  if (auto* cx = llvm::dyn_cast_or_null<llvm::AtomicCmpXchgInst>(mem_inst)) {
    auto* ncx = B.CreateAtomicCmpXchg(new_ptr, cx->getCompareOperand(), cx->getNewValOperand(), cx->getAlign(),
                                      cx->getSuccessOrdering(), cx->getFailureOrdering(), cx->getSyncScopeID());
    ncx->setVolatile(cx->isVolatile());
    ncx->setWeak(cx->isWeak());
    ncx->copyMetadata(*cx);
    cx->replaceAllUsesWith(ncx);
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
  (void)passes::simplify_mba_cobra(mod, verify_smt, max_vars, min_ast_size, total_timeout_ms, max_exprs);
  // simplify_mba_cobra runs early-cse and instcombine across non-empty functions even when 0 MBA roots rewrite.
  if (!has_defs) return llvm::PreservedAnalyses::all();
  return llvm::PreservedAnalyses::none();
}

namespace {

bool parse_pass_params(llvm::StringRef name, llvm::StringRef& base_out,
                       llvm::SmallVectorImpl<std::pair<llvm::StringRef, llvm::StringRef>>& kv_out) {
  kv_out.clear();
  size_t lt = name.find('<');
  if (lt == llvm::StringRef::npos) {
    if (name.contains('>')) return false;
    base_out = name;
    return true;
  }
  if (!name.ends_with(">")) return false;
  base_out = name.slice(0, lt);
  llvm::StringRef body = name.slice(lt + 1, name.size() - 1);
  if (body.empty() || body.ends_with(";") || body.contains('<') || body.contains('>')) return false;
  while (!body.empty()) {
    auto [item, rest] = body.split(';');
    body = rest;
    size_t eq = item.find('=');
    if (eq == llvm::StringRef::npos) return false;
    llvm::StringRef k = item.slice(0, eq);
    llvm::StringRef v = item.slice(eq + 1, item.size());
    if (k.empty() || v.empty() || v.contains('=')) return false;
    kv_out.emplace_back(k, v);
  }
  return true;
}

}  // namespace

bool is_karyo_pass_name(llvm::StringRef name) {
  llvm::StringRef base = name.split('<').first;
  return base == "overlay_fold" || base == "fold_luts" || base == "stack_promote" || base == "partial_reg_cleanup" ||
         base == "path_specialize" || base == "mba_simplify" || base == "branch_cond_prop" ||
         base == "finite_set_prop" || base == "flag_compare_fold" || base == "cobra_mba" || base == "smt_opaque_pred" ||
         base == "smt_branch_cmp" || base == "smt_indirect_br" || base == "cleanup_split_phis" ||
         base == "forward_alloca_loads" || base == "dead_alloca_stores" || base == "dead_alloca" ||
         base == "localize_stack_frame" || base == "compact_stack_frame" || base == "scalarize_allocas" ||
         base == "prune_dead_clobber_ranges" || base == "prune_covered_switches" ||
         base == "canonicalize_constant_calls" || base == "strip_dead_timing" || base == "strip_site_bundles" ||
         base == "stub_open_sites_for_preview" || base == "prove_loop_invariants" ||
         base == "promote_symbolic_stack_window";
}

void register_karyo_passes(llvm::PassBuilder& pb, Arch arch, const OverlayMap* overlay) {
  pb.registerPipelineParsingCallback([arch, overlay](llvm::StringRef name, llvm::ModulePassManager& mpm,
                                                     llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) {
    llvm::StringRef base;
    llvm::SmallVector<std::pair<llvm::StringRef, llvm::StringRef>, 8> params;
    if (!parse_pass_params(name, base, params)) return false;

    if (base == "overlay_fold") {
      OverlayFoldPass pass{{}, arch, overlay};
      for (const auto& [k, v] : params) {
        if (k == "trust_const" && (v == "1" || v == "0")) pass.trust_const = (v == "1");
        else return false;
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "fold_luts") {
      FoldLutsPass pass{{}, arch, overlay};
      for (const auto& [k, v] : params) {
        if (k == "max_combos") {
          if (v.getAsInteger(10, pass.max_combos) || pass.max_combos == 0) return false;
        } else if (k == "trust_const" && (v == "1" || v == "0")) {
          pass.trust_const = (v == "1");
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "stack_promote") {
      if (!params.empty()) return false;
      mpm.addPass(StackPromotePass{{}, arch});
      return true;
    }
    if (base == "partial_reg_cleanup") {
      if (!params.empty()) return false;
      mpm.addPass(PartialRegCleanupPass{});
      return true;
    }
    if (base == "path_specialize") {
      PathSpecializePass pass{{}, arch, overlay};
      for (const auto& [k, v] : params) {
        if (k == "max_hops") {
          if (v.getAsInteger(10, pass.max_hops)) return false;
        } else if (k == "max_iters") {
          if (v.getAsInteger(10, pass.max_iters)) return false;
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "mba_simplify") {
      if (!params.empty()) return false;
      mpm.addPass(MBASimplifyPass{});
      return true;
    }
    if (base == "branch_cond_prop") {
      if (!params.empty()) return false;
      mpm.addPass(BranchCondPropPass{});
      return true;
    }
    if (base == "finite_set_prop") {
      if (!params.empty()) return false;
      mpm.addPass(FiniteSetPropPass{});
      return true;
    }
    if (base == "flag_compare_fold") {
      if (!params.empty()) return false;
      mpm.addPass(FlagCompareFoldPass{});
      return true;
    }
    if (base == "cobra_mba") {
      CoBRAMBAPass pass{};
      for (const auto& [k, v] : params) {
        if (k == "verify_smt" && (v == "1" || v == "0")) pass.verify_smt = (v == "1");
        else if (k == "max_vars") {
          if (v.getAsInteger(10, pass.max_vars)) return false;
        } else if (k == "min_ast_size") {
          if (v.getAsInteger(10, pass.min_ast_size)) return false;
        } else if (k == "total_timeout_ms") {
          if (v.getAsInteger(10, pass.total_timeout_ms)) return false;
        } else if (k == "max_exprs") {
          if (v.getAsInteger(10, pass.max_exprs)) return false;
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "smt_opaque_pred") {
      SmtOpaquePredPass pass{{}, arch, overlay};
      for (const auto& [k, v] : params) {
        if (k == "timeout_ms") {
          if (v.getAsInteger(10, pass.timeout_ms)) return false;
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "smt_branch_cmp") {
      SmtBranchCmpPass pass{{}, arch, overlay};
      for (const auto& [k, v] : params) {
        if (k == "timeout_ms") {
          if (v.getAsInteger(10, pass.timeout_ms)) return false;
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "smt_indirect_br") {
      SmtIndirectBrPass pass{{}, arch, overlay};
      for (const auto& [k, v] : params) {
        if (k == "max_targets") {
          if (v.getAsInteger(10, pass.max_targets)) return false;
        } else if (k == "timeout_ms") {
          if (v.getAsInteger(10, pass.timeout_ms)) return false;
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "cleanup_split_phis") {
      if (!params.empty()) return false;
      mpm.addPass(CleanupSplitPhisPass{});
      return true;
    }
    if (base == "forward_alloca_loads") {
      if (!params.empty()) return false;
      mpm.addPass(ForwardAllocaLoadsPass{});
      return true;
    }
    if (base == "dead_alloca_stores") {
      if (!params.empty()) return false;
      mpm.addPass(DeadAllocaStoresPass{});
      return true;
    }
    if (base == "dead_alloca") {
      if (!params.empty()) return false;
      mpm.addPass(DeadAllocaPass{});
      return true;
    }
    if (base == "localize_stack_frame") {
      if (!params.empty()) return false;
      mpm.addPass(LocalizeStackFramePass{{}, arch});
      return true;
    }
    if (base == "compact_stack_frame") {
      if (!params.empty()) return false;
      mpm.addPass(CompactStackFramePass{{}, arch});
      return true;
    }
    if (base == "scalarize_allocas") {
      ScalarizeAllocasPass pass{};
      for (const auto& [k, v] : params) {
        if (k == "max_bytes") {
          if (v.getAsInteger(10, pass.max_bytes)) return false;
        } else if (k == "assume_isolated_slots" && (v == "1" || v == "0")) {
          pass.assume_isolated_slots = (v == "1");
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "prune_dead_clobber_ranges") {
      if (!params.empty()) return false;
      mpm.addPass(PruneDeadClobberRangesPass{});
      return true;
    }
    if (base == "prune_covered_switches") {
      if (!params.empty()) return false;
      mpm.addPass(PruneCoveredSwitchesPass{});
      return true;
    }
    if (base == "canonicalize_constant_calls") {
      if (!params.empty()) return false;
      mpm.addPass(CanonicalizeConstantCallsPass{});
      return true;
    }
    if (base == "strip_dead_timing") {
      if (!params.empty()) return false;
      mpm.addPass(StripDeadTimingPass{});
      return true;
    }
    if (base == "strip_site_bundles") {
      if (!params.empty()) return false;
      mpm.addPass(StripSiteBundlesPass{});
      return true;
    }
    if (base == "stub_open_sites_for_preview") {
      StubOpenSitesForPreviewPass pass{};
      for (const auto& [k, v] : params) {
        if (k == "zero_clobber_regs" && (v == "1" || v == "0")) pass.zero_clobber_regs = (v == "1");
        else return false;
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "prove_loop_invariants") {
      ProveLoopInvariantsPass pass{{}, arch, overlay};
      for (const auto& [k, v] : params) {
        if (k == "max_loop_blocks") {
          if (v.getAsInteger(10, pass.max_loop_blocks) || pass.max_loop_blocks == 0) return false;
        } else if (k == "max_iters") {
          if (v.getAsInteger(10, pass.max_iters) || pass.max_iters == 0) return false;
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    if (base == "promote_symbolic_stack_window") {
      PromoteSymbolicStackWindowPass pass{{}, arch};
      for (const auto& [k, v] : params) {
        if (k == "max_window_bytes") {
          if (v.getAsInteger(10, pass.max_window_bytes) || pass.max_window_bytes == 0) return false;
        } else if (k == "min_accesses") {
          if (v.getAsInteger(10, pass.min_accesses) || pass.min_accesses == 0) return false;
        } else if (k == "assume_disjoint_bases") {
          if (v == "1" || v == "true") {
            pass.assume_disjoint_bases = true;
          } else if (v == "0" || v == "false") {
            pass.assume_disjoint_bases = false;
          } else {
            return false;
          }
        } else {
          return false;
        }
      }
      mpm.addPass(std::move(pass));
      return true;
    }
    return false;
  });
}

IRMetrics LiftedModule::run_passes(const std::string& pipeline, const OverlayMap* overlay) {
  if (pipeline.empty()) return metrics();
  const std::string normalized_pipeline = normalize_instcombine_tokens(pipeline);

  // Keep `default<O*>` pipelines scalar-first so SLP/loop vectorization and loop interleaving do not
  // obscure scalar arithmetic/LUT cones from downstream deobfuscation passes or SMT analysis.
  // LLVM 19's `default<O*>` text pipeline still schedules `SLPVectorizerPass` regardless of
  // `PipelineTuningOptions`, so gate both optional vectorizers via `PassInstrumentationCallbacks`
  // unless the caller explicitly names `"slp-vectorizer"` or `"loop-vectorize"` in the pipeline.
  // Declare `PIC` before all four analysis managers so it strictly outlives `PassInstrumentationAnalysis`.
  llvm::PassInstrumentationCallbacks PIC;
  const bool explicit_slp = pipeline_has_pass_token(normalized_pipeline, "slp-vectorizer");
  const bool explicit_lv = pipeline_has_pass_token(normalized_pipeline, "loop-vectorize");
  if (!explicit_slp || !explicit_lv) {
    PIC.registerShouldRunOptionalPassCallback([explicit_slp, explicit_lv](llvm::StringRef pass_id, llvm::Any) {
      if (!explicit_slp && pass_id == "SLPVectorizerPass") return false;
      if (!explicit_lv && pass_id == "LoopVectorizePass") return false;
      return true;
    });
  }

  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;

  llvm::PipelineTuningOptions pto;
  pto.SLPVectorization = false;
  pto.LoopVectorization = false;
  pto.LoopInterleaving = false;
  llvm::PassBuilder PB(nullptr, pto, std::nullopt, &PIC);
  register_karyo_passes(PB, arch_, overlay);
  for (const auto& plugin : snapshot_pass_plugins()) {
    plugin.registerPassBuilderCallbacks(PB);
  }
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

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
