#include <karyo/project.hpp>

#include <karyo/func_summary.hpp>
#include <karyo/iat_binding.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/win32_abi_db.hpp>
#include <karyo/x86_reg_layout.hpp>

#include <llvm/IR/Function.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace karyo {

namespace {

const llvm::Function* find_primary_defined_fn(const LiftedModule& mod) {
  if (const llvm::Function* fn = mod.module().getFunction(mod.func_name()); fn && !fn->isDeclaration()) {
    return fn;
  }
  for (const auto& f : mod.module()) {
    if (!f.isDeclaration()) return &f;
  }
  return nullptr;
}

void validate_raw_state_abi_match(const LiftedModule& mod, VA va, bool use_raw_state_shim, const char* caller_name) {
  const llvm::Function* fn = find_primary_defined_fn(mod);
  if (!fn) return;
  const bool ir_has_raw_state = fn->hasFnAttribute(intrinsics::kAttrRawStateAbi);
  if (ir_has_raw_state != use_raw_state_shim) {
    std::ostringstream oss;
    oss << caller_name << ": ABI mismatch at VA 0x" << std::hex << va << ": module function '" << fn->getName().str()
        << "' has " << intrinsics::kAttrRawStateAbi.str() << "=" << (ir_has_raw_state ? "true" : "false")
        << " but use_raw_state_shim=" << (use_raw_state_shim ? "true" : "false");
    throw std::invalid_argument(oss.str());
  }
}

}  // namespace

std::unique_ptr<Project> Project::create(const std::string& binary_path, const std::string& workspace_dir,
                                         bool discover_functions) {
  auto proj = std::unique_ptr<Project>(new Project());
  proj->image_ = PEImage::load_file(binary_path);
  proj->disasm_ = std::make_unique<Disassembler>(proj->image_->arch());
  proj->lifter_ = std::make_unique<LLVMLifter>(proj->image_->arch());
  proj->concolic_explorer_ = std::make_unique<ConcolicExplorer>(*proj->image_, *proj->disasm_, proj->lifter_->sleigh());
  proj->workspace_ = Workspace::create(workspace_dir, binary_path, proj->image_->arch(), proj->image_->image_base(),
                                       proj->image_->entry_point(), proj->image_->sha256());

  if (discover_functions) {
    auto discovered = proj->disasm_->discover_functions(*proj->image_, proj->image_->base_overlay());
    for (const auto& fn : discovered) {
      proj->workspace_->upsert_function(fn);
    }
  }
  return proj;
}

std::unique_ptr<Project> Project::open(const std::string& workspace_dir) {
  auto proj = std::unique_ptr<Project>(new Project());
  proj->workspace_ = Workspace::open(workspace_dir);
  std::string bin_path = proj->workspace_->binary_path();
  proj->image_ = PEImage::load_file(bin_path);
  proj->disasm_ = std::make_unique<Disassembler>(proj->image_->arch());
  proj->lifter_ = std::make_unique<LLVMLifter>(proj->image_->arch());
  proj->concolic_explorer_ = std::make_unique<ConcolicExplorer>(*proj->image_, *proj->disasm_, proj->lifter_->sleigh());
  return proj;
}

std::unique_ptr<Project> Project::from_raw_code(Arch arch, VA image_base, VA code_va, const std::vector<uint8_t>& code,
                                                const std::string& workspace_dir) {
  auto proj = std::unique_ptr<Project>(new Project());
  proj->image_ = PEImage::from_raw_code(arch, image_base, code_va, code, "<raw>");
  proj->disasm_ = std::make_unique<Disassembler>(arch);
  proj->lifter_ = std::make_unique<LLVMLifter>(arch);
  proj->concolic_explorer_ = std::make_unique<ConcolicExplorer>(*proj->image_, *proj->disasm_, proj->lifter_->sleigh());
  proj->workspace_ = Workspace::create(workspace_dir, "<raw>", arch, image_base, code_va, proj->image_->sha256());

  std::ostringstream oss;
  oss << "sub_" << std::hex << code_va;
  proj->workspace_->upsert_function(FunctionInfo{code_va, oss.str(), code.size(), "entry"});
  return proj;
}

std::vector<FunctionInfo> Project::functions() const {
  return workspace_->list_functions();
}

std::optional<FunctionInfo> Project::function_info(VA va) const {
  return workspace_->get_function(va);
}

FunctionInfo Project::add_function(VA va, const std::string& name, uint64_t size_hint) {
  if (!image_->is_executable(va)) {
    throw std::invalid_argument("Project::add_function: VA is not in an executable section");
  }
  std::string fn_name = name;
  if (fn_name.empty()) {
    std::ostringstream oss;
    oss << "sub_" << std::hex << va;
    fn_name = oss.str();
  }
  FunctionInfo fi{va, std::move(fn_name), size_hint, "manual"};
  workspace_->upsert_function(fi);
  return fi;
}

std::string Project::show_disassembly(VA va, size_t max_insns, bool cfg_mode, bool show_bytes,
                                      const OverlayMap* overlay) const {
  const OverlayMap& mem = overlay ? *overlay : image_->base_overlay();
  if (cfg_mode) {
    CFG cfg = disasm_->build_cfg(mem, va);
    return disasm_->format_cfg_disassembly(mem, cfg, show_bytes, image_.get());
  } else {
    return disasm_->format_disassembly(mem, va, max_insns, show_bytes, image_.get());
  }
}

std::vector<VA> Project::find_bytes(const std::vector<uint8_t>& pattern, std::optional<VA> start_va,
                                    std::optional<VA> end_va, size_t max_hits, const OverlayMap* overlay) const {
  const OverlayMap& mem = overlay ? *overlay : image_->base_overlay();
  return mem.find_bytes(pattern, start_va, end_va, max_hits);
}

std::vector<VA> Project::find_pattern(const std::string& pattern, std::optional<VA> start_va, std::optional<VA> end_va,
                                      size_t max_hits, const OverlayMap* overlay) const {
  const OverlayMap& mem = overlay ? *overlay : image_->base_overlay();
  return mem.find_pattern(pattern, start_va, end_va, max_hits);
}

std::vector<TriageMetrics> Project::triage(size_t limit) const {
  auto funcs = workspace_->list_functions();
  std::vector<TriageMetrics> scores;
  scores.reserve(funcs.size());
  for (const auto& fn : funcs) {
    CFG cfg = disasm_->build_cfg(image_->base_overlay(), fn.va, {}, 512);
    scores.push_back(Disassembler::score_function(cfg, fn.name));
  }
  std::sort(scores.begin(), scores.end(),
            [](const TriageMetrics& a, const TriageMetrics& b) { return a.obfuscation_score > b.obfuscation_score; });
  if (scores.size() > limit) {
    scores.resize(limit);
  }
  return scores;
}

CFG Project::build_cfg(VA va, const OverlayMap* overlay, const std::unordered_map<VA, std::vector<VA>>& extra_edges,
                       size_t max_blocks) const {
  const OverlayMap& mem = overlay ? *overlay : image_->base_overlay();
  return disasm_->build_cfg(mem, va, extra_edges, max_blocks);
}

std::unique_ptr<LiftedModule> Project::lift_function(VA va, const OverlayMap* overlay, const LiftOptions& opts,
                                                     const std::unordered_map<VA, std::vector<VA>>& extra_edges,
                                                     size_t max_blocks) {
  const OverlayMap& mem = overlay ? *overlay : image_->base_overlay();
  CFG cfg = disasm_->build_cfg(mem, va, extra_edges, max_blocks);
  auto fi = workspace_->get_function(va);
  std::string name;
  if (fi) {
    name = fi->name;
  } else {
    std::ostringstream oss;
    oss << "sub_" << std::hex << va;
    name = oss.str();
  }
  LiftOptions full_opts = opts;
  populate_iat_bindings(*image_, full_opts);
  if (full_opts.image_end <= full_opts.image_base) {
    full_opts.image_base = image_->image_base();
    full_opts.image_end = image_->image_end();
  }
  auto mod = lifter_->lift_cfg(cfg, mem, name, full_opts);
  workspace_->save_function_ir(va, mod->to_bitcode(), mod->metrics());
  if (overlay) {
    workspace_->save_function_overlay(va, *overlay);
  }
  return mod;
}

IndirectResolveReport Project::resolve_indirect_jumps(VA va, const OverlayMap* overlay, const LiftOptions& opts,
                                                      uint32_t max_iters, uint32_t max_targets) {
  const OverlayMap& mem = overlay ? *overlay : image_->base_overlay();
  auto fi = workspace_->get_function(va);
  std::string name;
  if (fi) {
    name = fi->name;
  } else {
    std::ostringstream oss;
    oss << "sub_" << std::hex << va;
    name = oss.str();
  }

  IndirectResolveReport rep;
  LiftOptions final_opts = opts;
  populate_iat_bindings(*image_, final_opts);
  if (final_opts.image_end <= final_opts.image_base) {
    final_opts.image_base = image_->image_base();
    final_opts.image_end = image_->image_end();
  }
  LiftOptions probe_opts = final_opts;
  probe_opts.emit_indirect_fallback_intrinsic = true;
  probe_opts.opt_pipeline =
      "mem2reg,partial_reg_cleanup,instcombine,stack_promote,sroa,instcombine,overlay_fold,sccp,instcombine,dce";

  auto cfg_has_any_indirect_jmp = [](const CFG& c) {
    if (!c.unresolved_indirect_blocks.empty()) return true;
    for (const auto& [_, bb] : c.blocks) {
      if (!bb.instructions.empty() && bb.instructions.back().is_branch && bb.instructions.back().is_indirect) {
        return true;
      }
    }
    return false;
  };

  for (uint32_t iter = 0; iter < max_iters; ++iter) {
    rep.iterations = iter + 1;
    rep.cfg = disasm_->build_cfg(mem, va, rep.resolved_edges);
    if (!cfg_has_any_indirect_jmp(rep.cfg)) {
      break;
    }

    auto probe_mod = lifter_->lift_cfg(rep.cfg, mem, name, probe_opts);
    auto tsets = SmtEngine::enumerate_indirect_targets(*probe_mod, &mem, max_targets);
    bool added_new = false;
    for (const auto& ts : tsets) {
      if (ts.insn_va == 0) continue;
      IndirectSiteDiagnostic diag;
      diag.insn_va = ts.insn_va;
      diag.complete = ts.complete;
      diag.candidates = ts.targets;

      if (ts.targets.empty()) {
        diag.status = ts.complete ? "no_feasible_targets" : "solver_timeout_or_unknown";
        rep.diagnostics[ts.insn_va] = std::move(diag);
        continue;
      }

      size_t mapped_cnt = 0;
      auto& vec = rep.resolved_edges[ts.insn_va];
      for (VA target : ts.targets) {
        if (!mem.is_mapped(target)) {
          diag.rejected_unmapped.push_back(target);
          continue;
        }
        ++mapped_cnt;
        if (std::find(vec.begin(), vec.end(), target) == vec.end()) {
          vec.push_back(target);
          added_new = true;
        }
      }
      if (mapped_cnt == 0) {
        diag.status = ts.complete ? "unmapped_candidates" : "unconstrained_or_unmapped";
      } else if (!ts.complete) {
        diag.status = "partial_max_targets";
      } else {
        diag.status = "resolved";
      }
      rep.diagnostics[ts.insn_va] = std::move(diag);
    }

    if (!added_new) {
      break;
    }
  }

  rep.cfg = disasm_->build_cfg(mem, va, rep.resolved_edges);
  for (VA ubb : rep.cfg.unresolved_indirect_blocks) {
    VA site_va = ubb;
    if (auto bit = rep.cfg.blocks.find(ubb); bit != rep.cfg.blocks.end() && !bit->second.instructions.empty()) {
      site_va = bit->second.instructions.back().va;
    }
    if (!rep.diagnostics.contains(site_va)) {
      IndirectSiteDiagnostic diag;
      diag.insn_va = site_va;
      diag.status = "not_reached_in_probe";
      rep.diagnostics[site_va] = std::move(diag);
    }
  }
  rep.module = lifter_->lift_cfg(rep.cfg, mem, name, final_opts);

  if (rep.module) {
    workspace_->save_function_ir(va, rep.module->to_bitcode(), rep.module->metrics());
  }
  if (overlay) {
    workspace_->save_function_overlay(va, *overlay);
  }
  return rep;
}

EmulationResult Project::emulate_function(VA va, const OverlayMap* overlay, const EmulationOptions& opts,
                                          const EmulationInputCase* input_case) const {
  MicroEmulator emu(image_->arch());
  if (!input_case) {
    return emu.emulate(*image_, va, overlay, opts);
  }
  OverlayMap eff_ov = overlay ? overlay->clone() : image_->clone_overlay();
  EmulationOptions eff_opts = opts;
  MicroEmulator::marshal_input_case(image_->arch(), *input_case, eff_opts, eff_ov, nullptr, image_.get());
  return emu.emulate(*image_, va, &eff_ov, eff_opts);
}

ConcolicReport Project::explore_concolic(const ConcolicOptions& opts, const OverlayMap* overlay) {
  std::lock_guard<std::recursive_mutex> lk(mutex_);
  const OverlayMap& mem = overlay ? *overlay : image_->base_overlay();
  ConcolicOptions full_opts = opts;
  if (full_opts.func_name.empty()) {
    if (auto fi = workspace_->get_function(full_opts.entry_va)) {
      full_opts.func_name = fi->name;
    } else {
      std::ostringstream oss;
      oss << "sub_" << std::hex << full_opts.entry_va;
      full_opts.func_name = oss.str();
    }
  }

  auto rep = concolic_explorer_->explore(mem, full_opts);
  VA save_va = full_opts.entry_va ? full_opts.entry_va : (rep.module ? rep.module->entry_va() : 0);
  if (rep.module && save_va != 0) {
    workspace_->save_function_ir(save_va, rep.module->to_bitcode(), rep.module->metrics());
    if (overlay != nullptr) {
      workspace_->save_function_overlay(save_va, *overlay);
    }
  }
  return rep;
}

ConcolicReport Project::resume_concolic(std::shared_ptr<ConcolicSession> session,
                                        const ConcolicResumeOptions& resume_opts, const OverlayMap* overlay) {
  std::lock_guard<std::recursive_mutex> lk(mutex_);
  const OverlayMap& mem = overlay ? *overlay : image_->base_overlay();
  auto rep = concolic_explorer_->resume(mem, std::move(session), resume_opts);
  VA save_va = rep.module ? rep.module->entry_va() : 0;
  if (save_va == 0 && resume_opts.updated_options) {
    save_va = resume_opts.updated_options->entry_va;
  }
  if (rep.module && save_va != 0) {
    workspace_->save_function_ir(save_va, rep.module->to_bitcode(), rep.module->metrics());
    if (overlay != nullptr) {
      workspace_->save_function_overlay(save_va, *overlay);
    }
  }
  return rep;
}

std::vector<ConcolicReport> Project::explore_concolic_batch(const std::vector<ConcolicOptions>& batch_opts,
                                                            const OverlayMap* overlay) {
  std::lock_guard<std::recursive_mutex> lk(mutex_);
  const OverlayMap& mem = overlay ? *overlay : image_->base_overlay();
  std::vector<ConcolicOptions> full_batch = batch_opts;
  for (auto& fo : full_batch) {
    if (fo.func_name.empty()) {
      if (auto fi = workspace_->get_function(fo.entry_va)) {
        fo.func_name = fi->name;
      } else {
        std::ostringstream oss;
        oss << "sub_" << std::hex << fo.entry_va;
        fo.func_name = oss.str();
      }
    }
  }

  auto reps = concolic_explorer_->explore_batch(mem, full_batch);
  for (size_t i = 0; i < reps.size(); ++i) {
    VA save_va = full_batch[i].entry_va ? full_batch[i].entry_va : (reps[i].module ? reps[i].module->entry_va() : 0);
    if (reps[i].module && save_va != 0) {
      workspace_->save_function_ir(save_va, reps[i].module->to_bitcode(), reps[i].module->metrics());
      if (overlay != nullptr) {
        workspace_->save_function_overlay(save_va, *overlay);
      }
    }
  }
  return reps;
}

DifferentialTestResult Project::differential_test_patched(VA va, const std::string& patched_pe_path,
                                                          uint32_t num_vectors) const {
  auto patched_img = PEImage::load_file(patched_pe_path);
  return MicroEmulator::differential_test(*image_, va, *patched_img, va, num_vectors);
}

DifferentialTestResult Project::verify_by_emulation(VA va, const std::vector<EmulationInputCase>& cases,
                                                    const LiftedModule* candidate_mod,
                                                    const std::string& patched_pe_path, bool use_raw_state_shim,
                                                    bool stub_iat, size_t max_insns, const OverlayMap* overlay,
                                                    const CpuidMap& cpuid) {
  if (candidate_mod) {
    validate_raw_state_abi_match(*candidate_mod, va, use_raw_state_shim, "Project::verify_by_emulation");
  }

  auto infer_x86_stdcall_pop = [&](const OverlayMap* explicit_ov) -> uint16_t {
    if (!use_raw_state_shim || image_->arch() != Arch::X86) return 0;
    std::optional<OverlayMap> ws_ov;
    const OverlayMap* sum_ov = explicit_ov;
    if (!sum_ov && workspace_) {
      ws_ov = workspace_->load_function_overlay(va);
      if (ws_ov) sum_ov = &*ws_ov;
    }
    if (!sum_ov) sum_ov = &image_->base_overlay();
    auto sum = summarize_function(*disasm_, *sum_ov, va);
    if (sum.analyzed && sum.stdcall_pop_bytes > 0 && sum.stdcall_pop_bytes <= UINT16_MAX) {
      return static_cast<uint16_t>(sum.stdcall_pop_bytes);
    }
    return 0;
  };

  std::shared_ptr<PEImage> patched_img;
  if (!patched_pe_path.empty()) {
    patched_img = PEImage::load_file(patched_pe_path);
  } else {
    std::unique_ptr<LiftedModule> owned_mod;
    const LiftedModule* mod_ptr = candidate_mod;
    if (!mod_ptr) {
      if (auto bc = workspace_->load_function_ir(va)) {
        owned_mod = LiftedModule::from_bitcode(*bc, image_->arch(), va);
        if (owned_mod->image_end() <= owned_mod->image_base()) {
          owned_mod->set_image_bounds(image_->image_base(), image_->image_end());
        }
      } else {
        LiftOptions opts;
        opts.raw_state_abi = use_raw_state_shim;
        owned_mod = lift_function(va, overlay, opts);
      }
      mod_ptr = owned_mod.get();
    }
    validate_raw_state_abi_match(*mod_ptr, va, use_raw_state_shim, "Project::verify_by_emulation");

    FunctionPatchSpec ps;
    ps.original_va = va;
    ps.symbol_name = mod_ptr->func_name();
    ps.coff_object = mod_ptr->emit_coff_object();
    ps.extern_symbols = mod_ptr->extern_symbols();
    ps.use_raw_state_shim = use_raw_state_shim;
    ps.stdcall_pop_bytes = infer_x86_stdcall_pop(overlay);

    const std::vector<uint8_t> base_pe_bytes =
        image_->raw_bytes().empty() ? image_->synthesize_pe_bytes() : image_->raw_bytes();
    auto [_, patched_bytes] = PEPatcher::patch_pe_to_memory(base_pe_bytes, {std::move(ps)});
    patched_img = PEImage::load_bytes(patched_bytes, "<patched-memory>");
  }

  std::optional<OverlayMap> ov_a;
  std::optional<OverlayMap> ov_b;
  if (overlay != nullptr) {
    const auto& base_regs = image_->base_overlay().regions();
    const auto& user_regs = overlay->regions();
    bool cloned_from_base = (user_regs.size() >= base_regs.size());
    if (cloned_from_base) {
      for (size_t i = 0; i < base_regs.size(); ++i) {
        if (user_regs[i].va != base_regs[i].va || user_regs[i].data.size() != base_regs[i].data.size() ||
            user_regs[i].label != base_regs[i].label) {
          cloned_from_base = false;
          break;
        }
      }
    }

    if (cloned_from_base) {
      ov_a = overlay->clone();
      ov_b = patched_img->clone_overlay();
      for (size_t i = base_regs.size(); i < user_regs.size(); ++i) {
        ov_b->add_region(user_regs[i].va, user_regs[i].data, user_regs[i].mutability, user_regs[i].label);
      }
    } else {
      ov_a = image_->clone_overlay();
      ov_b = patched_img->clone_overlay();
      for (const auto& reg : user_regs) {
        ov_a->add_region(reg.va, reg.data, reg.mutability, reg.label);
        ov_b->add_region(reg.va, reg.data, reg.mutability, reg.label);
      }
    }

    // If a user overlay region overlapped the detoured function entry at `va`,
    // preserve the patched detour trampoline bytes on `ov_b`.
    auto orig_entry = image_->read(va, 16);
    auto patched_entry = patched_img->read(va, 16);
    if (patched_entry && (!orig_entry || *patched_entry != *orig_entry)) {
      auto cur_b_entry = ov_b->read(va, patched_entry->size());
      if (!cur_b_entry || *cur_b_entry != *patched_entry) {
        ov_b->add_region(va, *patched_entry, MemoryMutability::Constant, "patched_detour");
      }
    }
  }

  std::vector<EmulationInputCase> effective_cases = cases;
  if (!effective_cases.empty()) {
    std::unique_ptr<LiftedModule> insp_owned;
    const LiftedModule* insp_mod = candidate_mod;
    if (!insp_mod && workspace_) {
      if (auto bc = workspace_->load_function_ir(va)) {
        insp_owned = LiftedModule::from_bitcode(*bc, image_->arch(), va);
        insp_mod = insp_owned.get();
      }
    }
    if (insp_mod) {
      const llvm::Function* fn = find_primary_defined_fn(*insp_mod);
      if (fn && !use_raw_state_shim && !fn->hasFnAttribute(intrinsics::kAttrRawStateAbi)) {
        const llvm::Type* rty = fn->getReturnType();
        std::vector<std::string> auto_regs;
        bool cmp_primary = !rty->isVoidTy();
        if (image_->arch() == Arch::X86 && rty->isIntegerTy(64)) {
          auto_regs.emplace_back("edx");
        } else if (image_->arch() == Arch::X86_64 && rty->isFloatTy()) {
          auto_regs.emplace_back("xmm0_32");
          cmp_primary = false;
        } else if (image_->arch() == Arch::X86_64 && rty->isDoubleTy()) {
          auto_regs.emplace_back("xmm0");
          cmp_primary = false;
        } else if (image_->arch() == Arch::X86 && (rty->isFloatTy() || rty->isDoubleTy())) {
          cmp_primary = false;
        } else if (rty->isVectorTy()) {
          auto_regs.emplace_back("xmm0_128");
          cmp_primary = false;
        }
        for (auto& ec : effective_cases) {
          if (!cmp_primary) ec.compare_primary_ret = false;
          for (const auto& ar : auto_regs) {
            bool has = false;
            for (const auto& existing : ec.compare_regs) {
              if (detail::ascii_iequals(existing, ar)) {
                has = true;
                break;
              }
            }
            if (!has) ec.compare_regs.push_back(ar);
          }
        }
      }
    }
  }

  return MicroEmulator::verify_by_emulation(*image_, va, *patched_img, va, effective_cases, ov_a ? &*ov_a : nullptr,
                                            ov_b ? &*ov_b : nullptr, stub_iat, max_insns, cpuid);
}

std::unordered_map<VA, CallEffect> Project::iat_callee_effects(const std::unordered_map<std::string, int>& arities,
                                                               const std::vector<std::pair<VA, VA>>& scan_thunk_ranges,
                                                               bool scan_thunks, const OverlayMap* overlay) const {
  std::unordered_map<VA, CallEffect> out;
  std::unordered_map<VA, IATImportBinding> synth_imports;
  std::unordered_map<VA, IATImportBinding> iat_imports;
  populate_iat_bindings(*image_, synth_imports, iat_imports);
  if (synth_imports.empty() && iat_imports.empty()) {
    return out;
  }

  const Arch arch = image_->arch();
  const uint32_t ptr_bits = arch_ptr_size(arch) * 8;

  auto make_effect = [&](const IATImportBinding& binding) -> CallEffect {
    CallEffect ce;
    ce.symbol_name = std::string(intrinsics::kSymIatPrefix) + binding.name;
    ce.arity = -1;
    ce.stdcall_pop_bytes = binding.stdcall_bytes;
    if (auto sig = lookup_win32_api(binding.name)) {
      ce.arity = static_cast<int>(sig->num_args);
      if (arch == Arch::X86 && ce.stdcall_pop_bytes == 0) {
        ce.stdcall_pop_bytes = sig->x86_stdcall_pop_bytes();
      }
      if (sig->is_noreturn) {
        ce.is_noreturn = true;
      }
    }
    if (auto it = arities.find(binding.name); it != arities.end()) {
      ce.arity = it->second;
    } else if (!binding.dll.empty()) {
      if (auto it2 = arities.find(binding.dll + "!" + binding.name); it2 != arities.end()) {
        ce.arity = it2->second;
      }
    }
    return ce;
  };

  for (const auto& [synth_va, binding] : synth_imports) {
    out.emplace(synth_va, make_effect(binding));
  }

  if (scan_thunks && !iat_imports.empty()) {
    const OverlayMap& mem = overlay ? *overlay : image_->base_overlay();
    std::vector<std::pair<VA, VA>> ranges = scan_thunk_ranges;
    if (ranges.empty()) {
      for (const auto& sec : image_->sections()) {
        if (!has_perm(sec.perm, MemPerm::Exec)) continue;
        const uint64_t span = std::max<uint64_t>(sec.virtual_size, sec.raw_size);
        if (span == 0) continue;
        ranges.emplace_back(sec.va, sec.va + span);
      }
    }

    const std::vector<uint8_t> kJmpIndirectLeadByte = {0xFF};
    for (const auto& [lo, hi] : ranges) {
      if (hi <= lo) continue;
      auto hits = mem.find_bytes(kJmpIndirectLeadByte, lo, hi, std::numeric_limits<size_t>::max());
      for (VA cand_va : hits) {
        if (out.contains(cand_va)) continue;
        auto ins = disasm_->decode_one(mem, cand_va);
        if (!ins || !ins->is_branch || ins->is_conditional || ins->is_call || !ins->is_indirect ||
            !ins->mem_target.has_value()) {
          continue;
        }
        if (ins->operands.size() != 1) continue;
        const auto& op = ins->operands[0];
        if (op.type != "mem" || !op.index_reg.empty() || op.size_bits != ptr_bits) continue;
        if (!op.segment.empty() && op.segment != "ds") continue;
        if (!op.base_reg.empty() && op.base_reg != "rip" && op.base_reg != "eip") continue;
        if (auto iit = iat_imports.find(*ins->mem_target); iit != iat_imports.end()) {
          out.emplace(cand_va, make_effect(iit->second));
        }
      }
    }
  }

  return out;
}

PatchReport Project::patch_binary(const std::string& output_pe_path, const std::vector<VA>& function_vas,
                                  bool use_raw_state_shim, const std::vector<std::pair<VA, size_t>>& wipe_ranges,
                                  const std::unordered_map<std::string, VA>& extra_symbols, const PatchExtras& extras) {
  if (image_->path() == "<raw>" || image_->path() == "<memory>") {
    throw std::runtime_error("Project::patch_binary requires a file-backed PE binary");
  }

  std::vector<FunctionPatchSpec> specs;
  specs.reserve(function_vas.size());

  for (VA va : function_vas) {
    std::unique_ptr<LiftedModule> mod;
    if (auto bc = workspace_->load_function_ir(va)) {
      mod = LiftedModule::from_bitcode(*bc, image_->arch(), va);
      if (mod->image_end() <= mod->image_base()) {
        mod->set_image_bounds(image_->image_base(), image_->image_end());
      }
    } else {
      LiftOptions opts;
      opts.raw_state_abi = use_raw_state_shim;
      mod = lift_function(va, nullptr, opts);
    }

    validate_raw_state_abi_match(*mod, va, use_raw_state_shim, "Project::patch_binary");

    FunctionPatchSpec ps;
    ps.original_va = va;
    ps.symbol_name = mod->func_name();
    ps.coff_object = mod->emit_coff_object();
    ps.extern_symbols = mod->extern_symbols();
    ps.use_raw_state_shim = use_raw_state_shim;
    if (ps.use_raw_state_shim && image_->arch() == Arch::X86) {
      auto fn_ov = workspace_->load_function_overlay(va);
      const OverlayMap& sum_ov = fn_ov ? *fn_ov : image_->base_overlay();
      auto sum = summarize_function(*disasm_, sum_ov, va);
      if (sum.analyzed && sum.stdcall_pop_bytes > 0 && sum.stdcall_pop_bytes <= UINT16_MAX) {
        ps.stdcall_pop_bytes = static_cast<uint16_t>(sum.stdcall_pop_bytes);
      }
    }
    specs.push_back(std::move(ps));
  }

  return PEPatcher::patch_pe_file(image_->path(), specs, output_pe_path, extra_symbols, wipe_ranges, extras);
}

}  // namespace karyo
