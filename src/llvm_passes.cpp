#include <karyo/cobra_mba.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/smt_engine.hpp>

#include <llvm/Config/llvm-config.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassInstrumentation.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>
#if __has_include(<llvm/Plugins/PassPlugin.h>)
#include <llvm/Plugins/PassPlugin.h>
#else
#include <llvm/Passes/PassPlugin.h>
#endif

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
#if LLVM_VERSION_MAJOR >= 23
      } else if (tok == "default<Oz>" || tok == "default<Os>") {
        out.append("default<O2>");
#endif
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

using PassParams = llvm::ArrayRef<std::pair<llvm::StringRef, llvm::StringRef>>;

bool parse_bool_param(llvm::StringRef v, bool& out, bool allow_words = false) {
  if (v == "1" || (allow_words && v == "true")) {
    out = true;
    return true;
  }
  if (v == "0" || (allow_words && v == "false")) {
    out = false;
    return true;
  }
  return false;
}

template <typename UInt>
bool parse_uint_param(llvm::StringRef v, UInt& out, bool nonzero = false) {
  if (v.getAsInteger(10, out)) return false;
  return !nonzero || out != 0;
}

struct KaryoPassEntry {
  llvm::StringRef name;
  bool (*add)(llvm::ModulePassManager&, Arch, const OverlayMap*, PassParams);
};

template <typename PassT>
bool add_noarg_pass(llvm::ModulePassManager& mpm, Arch, const OverlayMap*, PassParams params) {
  if (!params.empty()) return false;
  mpm.addPass(PassT{});
  return true;
}

template <typename PassT>
bool add_arch_pass(llvm::ModulePassManager& mpm, Arch arch, const OverlayMap*, PassParams params) {
  if (!params.empty()) return false;
  mpm.addPass(PassT{{}, arch});
  return true;
}

const KaryoPassEntry kKaryoPassTable[] = {
    {"overlay_fold",
     [](llvm::ModulePassManager& mpm, Arch arch, const OverlayMap* ov, PassParams params) {
       OverlayFoldPass pass{{}, arch, ov};
       for (const auto& [k, v] : params) {
         if (!(k == "trust_const" && parse_bool_param(v, pass.trust_const))) return false;
       }
       mpm.addPass(std::move(pass));
       return true;
     }},
    {"fold_const_overlay_loops",
     [](llvm::ModulePassManager& mpm, Arch arch, const OverlayMap* ov, PassParams params) {
       FoldConstOverlayLoopsPass pass{{}, arch, ov};
       for (const auto& [k, v] : params) {
         if (k == "max_iters") {
           if (!parse_uint_param(v, pass.max_iters, /*nonzero=*/true)) return false;
         } else if (k == "trust_const") {
           if (!parse_bool_param(v, pass.trust_const)) return false;
         } else {
           return false;
         }
       }
       mpm.addPass(std::move(pass));
       return true;
     }},
    {"fold_luts",
     [](llvm::ModulePassManager& mpm, Arch arch, const OverlayMap* ov, PassParams params) {
       FoldLutsPass pass{{}, arch, ov};
       for (const auto& [k, v] : params) {
         if (k == "max_combos") {
           if (!parse_uint_param(v, pass.max_combos, /*nonzero=*/true)) return false;
         } else if (k == "trust_const") {
           if (!parse_bool_param(v, pass.trust_const)) return false;
         } else {
           return false;
         }
       }
       mpm.addPass(std::move(pass));
       return true;
     }},
    {"stack_promote", add_arch_pass<StackPromotePass>},
    {"partial_reg_cleanup", add_noarg_pass<PartialRegCleanupPass>},
    {"path_specialize",
     [](llvm::ModulePassManager& mpm, Arch arch, const OverlayMap* ov, PassParams params) {
       PathSpecializePass pass{{}, arch, ov};
       for (const auto& [k, v] : params) {
         if (k == "max_hops") {
           if (!parse_uint_param(v, pass.max_hops)) return false;
         } else if (k == "max_iters") {
           if (!parse_uint_param(v, pass.max_iters)) return false;
         } else {
           return false;
         }
       }
       mpm.addPass(std::move(pass));
       return true;
     }},
    {"mba_simplify", add_noarg_pass<MBASimplifyPass>},
    {"branch_cond_prop", add_noarg_pass<BranchCondPropPass>},
    {"finite_set_prop", add_noarg_pass<FiniteSetPropPass>},
    {"flag_compare_fold", add_noarg_pass<FlagCompareFoldPass>},
    {"cobra_mba",
     [](llvm::ModulePassManager& mpm, Arch, const OverlayMap*, PassParams params) {
       CoBRAMBAPass pass{};
       for (const auto& [k, v] : params) {
         if (k == "verify_smt") {
           if (!parse_bool_param(v, pass.verify_smt)) return false;
         } else if (k == "max_vars") {
           if (!parse_uint_param(v, pass.max_vars)) return false;
         } else if (k == "min_ast_size") {
           if (!parse_uint_param(v, pass.min_ast_size)) return false;
         } else if (k == "total_timeout_ms") {
           if (!parse_uint_param(v, pass.total_timeout_ms)) return false;
         } else if (k == "max_exprs") {
           if (!parse_uint_param(v, pass.max_exprs)) return false;
         } else {
           return false;
         }
       }
       mpm.addPass(std::move(pass));
       return true;
     }},
    {"smt_opaque_pred",
     [](llvm::ModulePassManager& mpm, Arch arch, const OverlayMap* ov, PassParams params) {
       SmtOpaquePredPass pass{{}, arch, ov};
       for (const auto& [k, v] : params) {
         if (!(k == "timeout_ms" && parse_uint_param(v, pass.timeout_ms))) return false;
       }
       mpm.addPass(std::move(pass));
       return true;
     }},
    {"smt_branch_cmp",
     [](llvm::ModulePassManager& mpm, Arch arch, const OverlayMap* ov, PassParams params) {
       SmtBranchCmpPass pass{{}, arch, ov};
       for (const auto& [k, v] : params) {
         if (!(k == "timeout_ms" && parse_uint_param(v, pass.timeout_ms))) return false;
       }
       mpm.addPass(std::move(pass));
       return true;
     }},
    {"smt_indirect_br",
     [](llvm::ModulePassManager& mpm, Arch arch, const OverlayMap* ov, PassParams params) {
       SmtIndirectBrPass pass{{}, arch, ov};
       for (const auto& [k, v] : params) {
         if (k == "max_targets") {
           if (!parse_uint_param(v, pass.max_targets)) return false;
         } else if (k == "timeout_ms") {
           if (!parse_uint_param(v, pass.timeout_ms)) return false;
         } else {
           return false;
         }
       }
       mpm.addPass(std::move(pass));
       return true;
     }},
    {"cleanup_split_phis", add_noarg_pass<CleanupSplitPhisPass>},
    {"forward_alloca_loads", add_noarg_pass<ForwardAllocaLoadsPass>},
    {"dead_alloca_stores", add_noarg_pass<DeadAllocaStoresPass>},
    {"dead_alloca", add_noarg_pass<DeadAllocaPass>},
    {"localize_stack_frame", add_arch_pass<LocalizeStackFramePass>},
    {"compact_stack_frame", add_arch_pass<CompactStackFramePass>},
    {"scalarize_allocas",
     [](llvm::ModulePassManager& mpm, Arch, const OverlayMap*, PassParams params) {
       ScalarizeAllocasPass pass{};
       for (const auto& [k, v] : params) {
         if (k == "max_bytes") {
           if (!parse_uint_param(v, pass.max_bytes)) return false;
         } else if (k == "assume_isolated_slots") {
           if (!parse_bool_param(v, pass.assume_isolated_slots)) return false;
         } else {
           return false;
         }
       }
       mpm.addPass(std::move(pass));
       return true;
     }},
    {"prune_dead_clobber_ranges", add_noarg_pass<PruneDeadClobberRangesPass>},
    {"prune_covered_switches", add_noarg_pass<PruneCoveredSwitchesPass>},
    {"canonicalize_constant_calls", add_noarg_pass<CanonicalizeConstantCallsPass>},
    {"strip_dead_timing", add_noarg_pass<StripDeadTimingPass>},
    {"strip_site_bundles", add_noarg_pass<StripSiteBundlesPass>},
    {"stub_open_sites_for_preview",
     [](llvm::ModulePassManager& mpm, Arch, const OverlayMap*, PassParams params) {
       StubOpenSitesForPreviewPass pass{};
       for (const auto& [k, v] : params) {
         if (!(k == "zero_clobber_regs" && parse_bool_param(v, pass.zero_clobber_regs))) return false;
       }
       mpm.addPass(std::move(pass));
       return true;
     }},
    {"prove_loop_invariants",
     [](llvm::ModulePassManager& mpm, Arch arch, const OverlayMap* ov, PassParams params) {
       ProveLoopInvariantsPass pass{{}, arch, ov};
       for (const auto& [k, v] : params) {
         if (k == "max_loop_blocks") {
           if (!parse_uint_param(v, pass.max_loop_blocks, /*nonzero=*/true)) return false;
         } else if (k == "max_iters") {
           if (!parse_uint_param(v, pass.max_iters, /*nonzero=*/true)) return false;
         } else {
           return false;
         }
       }
       mpm.addPass(std::move(pass));
       return true;
     }},
    {"promote_symbolic_stack_window",
     [](llvm::ModulePassManager& mpm, Arch arch, const OverlayMap*, PassParams params) {
       PromoteSymbolicStackWindowPass pass{{}, arch};
       for (const auto& [k, v] : params) {
         if (k == "max_window_bytes") {
           if (!parse_uint_param(v, pass.max_window_bytes, /*nonzero=*/true)) return false;
         } else if (k == "min_accesses") {
           if (!parse_uint_param(v, pass.min_accesses, /*nonzero=*/true)) return false;
         } else if (k == "assume_disjoint_bases") {
           if (!parse_bool_param(v, pass.assume_disjoint_bases, /*allow_words=*/true)) return false;
         } else {
           return false;
         }
       }
       mpm.addPass(std::move(pass));
       return true;
     }},
};

}  // namespace

bool is_karyo_pass_name(llvm::StringRef name) {
  llvm::StringRef base = name.split('<').first;
  for (const auto& entry : kKaryoPassTable) {
    if (entry.name == base) return true;
  }
  return false;
}

void register_karyo_passes(llvm::PassBuilder& pb, Arch arch, const OverlayMap* overlay) {
  pb.registerPipelineParsingCallback([arch, overlay](llvm::StringRef name, llvm::ModulePassManager& mpm,
                                                     llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) {
    llvm::StringRef base;
    llvm::SmallVector<std::pair<llvm::StringRef, llvm::StringRef>, 8> params;
    if (!parse_pass_params(name, base, params)) return false;
    for (const auto& entry : kKaryoPassTable) {
      if (entry.name == base) return entry.add(mpm, arch, overlay, params);
    }
    return false;
  });
}

bool run_llvm_pipeline(llvm::Module& mod, llvm::StringRef pipeline) {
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
  llvm::ModulePassManager MPM;
  if (auto err = PB.parsePassPipeline(MPM, pipeline)) {
    llvm::consumeError(std::move(err));
    return false;
  }
  MPM.run(mod, MAM);
  return true;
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
