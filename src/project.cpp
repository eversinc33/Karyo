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
#include <deque>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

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
  if (use_raw_state_shim && fn->arg_size() != 1) {
    std::ostringstream oss;
    oss << caller_name << ": raw_state_abi function '" << fn->getName().str() << "' at VA 0x" << std::hex << va
        << " takes " << std::dec << fn->arg_size()
        << " argument(s) (stack_param=True), which is incompatible with the 1-arg PEPatcher raw_state_shim";
    throw std::invalid_argument(oss.str());
  }
}

std::string format_sub_name(VA va) {
  std::ostringstream oss;
  oss << "sub_" << std::hex << va;
  return oss.str();
}

std::string format_iat_name(const IATImportBinding& binding) {
  return binding.dll.empty() ? binding.name : (binding.dll + "!" + binding.name);
}

std::string resolve_symbol_name(const PEImage& image, const Workspace* workspace, VA va) {
  if (auto exp = image.lookup_export(va); exp && !exp->name.empty()) {
    return exp->name;
  }
  if (workspace) {
    if (auto fi = workspace->get_function(va); fi && !fi->name.empty()) {
      return fi->name;
    }
  }
  return format_sub_name(va);
}

std::string section_name_at(const PEImage& image, VA va) {
  if (const SectionInfo* sec = image.section_at(va)) {
    return sec->name;
  }
  return {};
}

bool is_standard_code_section(const std::string& name) {
  return name == ".text" || name == "PAGE" || name == "INIT";
}

bool is_iat_mem_indirect_xfer(const InstructionInfo& ins, uint32_t ptr_bits,
                              const std::unordered_map<VA, IATImportBinding>& iat_imports,
                              IATImportBinding& out_binding, bool allow_call) {
  if (!ins.is_indirect || !ins.mem_target.has_value()) return false;
  if (ins.is_call) {
    if (!allow_call) return false;
  } else {
    if (!ins.is_branch || ins.is_conditional) return false;
  }
  if (ins.operands.size() != 1) return false;
  const auto& op = ins.operands[0];
  if (op.type != "mem" || !op.index_reg.empty() || op.size_bits != ptr_bits) return false;
  if (!op.segment.empty() && op.segment != "ds") return false;
  if (!op.base_reg.empty() && op.base_reg != "rip" && op.base_reg != "eip") return false;
  auto it = iat_imports.find(*ins.mem_target);
  if (it == iat_imports.end()) return false;
  out_binding = it->second;
  return true;
}

std::optional<IATImportBinding> match_direct_iat_target(const Disassembler& disasm, const OverlayMap& mem, VA target_va,
                                                        uint32_t ptr_bits,
                                                        const std::unordered_map<VA, IATImportBinding>& synth_imports,
                                                        const std::unordered_map<VA, IATImportBinding>& iat_imports) {
  if (auto sit = synth_imports.find(target_va); sit != synth_imports.end()) {
    return sit->second;
  }
  if (auto iit = iat_imports.find(target_va); iit != iat_imports.end()) {
    return iit->second;
  }
  auto ins = disasm.decode_one(mem, target_va);
  if (!ins) return std::nullopt;
  IATImportBinding binding;
  if (is_iat_mem_indirect_xfer(*ins, ptr_bits, iat_imports, binding, /*allow_call=*/false)) {
    return binding;
  }
  return std::nullopt;
}

bool range_intersects_pdata(const PDataEntry& p, const std::vector<std::pair<VA, VA>>& ranges) {
  if (p.end_va <= p.start_va) return false;
  for (const auto& [lo, hi] : ranges) {
    if (lo < hi && p.start_va < hi && p.end_va > lo) {
      return true;
    }
  }
  return false;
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
  if (bin_path == "<raw>") {
    auto raw_code = proj->workspace_->raw_code();
    if (!raw_code) {
      throw std::runtime_error("Cannot reopen raw-code workspace: raw code blob is missing from " + workspace_dir);
    }
    proj->image_ = PEImage::from_raw_code(proj->workspace_->arch(), proj->workspace_->image_base(),
                                          proj->workspace_->entry_point(), *raw_code, "<raw>");
    const std::string expected_sha = proj->workspace_->binary_sha256();
    if (!expected_sha.empty() && proj->image_->sha256() != expected_sha) {
      throw std::runtime_error("Cannot reopen raw-code workspace: raw code sha256 mismatch in " + workspace_dir);
    }
  } else {
    proj->image_ = PEImage::load_file(bin_path);
  }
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
  proj->workspace_->set_raw_code(code);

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
  if (!full_opts.reloc_image) {
    full_opts.reloc_image = image_.get();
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
  if (!final_opts.reloc_image) {
    final_opts.reloc_image = image_.get();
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

std::shared_ptr<TtdSession> Project::record_ttd(VA va, const OverlayMap* overlay, const TtdRecordOptions& opts,
                                                const EmulationInputCase* input_case) const {
  if (!input_case) {
    return TtdSession::record(*image_, va, overlay, opts);
  }
  OverlayMap eff_ov = overlay ? overlay->clone() : image_->clone_overlay();
  TtdRecordOptions eff_opts = opts;
  MicroEmulator::marshal_input_case(image_->arch(), *input_case, eff_opts.emu, eff_ov, nullptr, image_.get());
  return TtdSession::record(*image_, va, &eff_ov, eff_opts);
}

TraceSnapshot Project::capture_trace_snapshot(VA va, const OverlayMap* overlay, const EmulationOptions& opts,
                                              const EmulationInputCase* input_case) const {
  EmulationOptions run_opts = opts;
  run_opts.record_trace = false;
  run_opts.count_insns = false;
  run_opts.fast_forward = true;

  auto ensure_snapshot_range = [&](VA base, size_t size) {
    if (size == 0) return;
    const uint64_t sz = static_cast<uint64_t>(size);
    const uint64_t end =
        (sz > std::numeric_limits<uint64_t>::max() - base) ? std::numeric_limits<uint64_t>::max() : (base + sz);
    for (const auto& [r_va, r_sz] : run_opts.snapshot_ranges) {
      if (r_sz == 0) continue;
      const uint64_t rsz = static_cast<uint64_t>(r_sz);
      const uint64_t r_end =
          (rsz > std::numeric_limits<uint64_t>::max() - r_va) ? std::numeric_limits<uint64_t>::max() : (r_va + rsz);
      if (r_va <= base && r_end >= end) return;
    }
    run_opts.snapshot_ranges.emplace_back(base, size);
  };

  // Match MicroEmulator's resolved stack window so stack state is captured in the snapshot.
  VA stack_base = 0;
  size_t stack_size = 0;
  std::string stack_err;
  if (!MicroEmulator::resolve_stack_layout(image_->arch(), run_opts, stack_base, stack_size, &stack_err)) {
    throw std::invalid_argument(stack_err);
  }
  ensure_snapshot_range(stack_base, stack_size);

  // Snapshot writable PE sections so post-emulation .data/.bss/heap mutations are preserved.
  for (const auto& sec : image_->sections()) {
    if (!has_perm(sec.perm, MemPerm::Write)) continue;
    const uint64_t span = std::max<uint64_t>(sec.virtual_size, sec.raw_size);
    if (span == 0) continue;
    ensure_snapshot_range(sec.va, static_cast<size_t>(span));
  }

  // Snapshot any explicitly writable protect_ranges (e.g. RWX self-modifying/unpacked code).
  for (const auto& pr : run_opts.protect_ranges) {
    if (has_perm(pr.perm, MemPerm::Write) && pr.size > 0) {
      ensure_snapshot_range(pr.va, pr.size);
    }
  }

  // Also preserve caller-provided mutable/volatile overlay regions.
  if (overlay != nullptr) {
    for (const auto& reg : overlay->regions()) {
      if (reg.mutability != MemoryMutability::Constant && !reg.data.empty()) {
        ensure_snapshot_range(reg.va, reg.data.size());
      }
    }
  }

  // Snapshot synthetic IAT stubs when enabled (explicitly or via Win32 Mini-OS) so calls into
  // stubbed imports remain mapped.
  if ((run_opts.stub_iat || run_opts.win32_env.has_value()) && !image_->imports().empty()) {
    const size_t iat_bytes = image_->imports().size() * static_cast<size_t>(PEImage::kSyntheticImportStride);
    ensure_snapshot_range(PEImage::kSyntheticImportBase, iat_bytes);
  }

  // Snapshot synthetic TEB/PEB and KUSER_SHARED_DATA pages when mapped so gs:/fs:/shared-data
  // accesses resolve during trace stepping.
  if (run_opts.map_teb_peb) {
    if (image_->arch() == Arch::X86_64) {
      ensure_snapshot_range(MicroEmulator::kTebBase64, MicroEmulator::kTebPebSize);
      ensure_snapshot_range(MicroEmulator::kPebBase64, MicroEmulator::kTebPebSize);
    } else {
      ensure_snapshot_range(MicroEmulator::kTebBase32, MicroEmulator::kTebPebSize32);
      ensure_snapshot_range(MicroEmulator::kPebBase32, MicroEmulator::kTebPebSize32);
    }
    ensure_snapshot_range(MicroEmulator::kKUserSharedDataVa, MicroEmulator::kKUserSharedDataSize);
  }

  if (input_case != nullptr) {
    OverlayMap eff_ov = overlay ? overlay->clone() : image_->clone_overlay();
    std::vector<std::pair<VA, size_t>> arg_buffers;
    MicroEmulator::marshal_input_case(image_->arch(), *input_case, run_opts, eff_ov, nullptr, image_.get(), nullptr,
                                      &arg_buffers);
    for (const auto& [mva, mbytes] : input_case->mem) {
      if (!mbytes.empty()) {
        ensure_snapshot_range(mva, mbytes.size());
      }
    }
    EmulationResult emu = emulate_function(va, &eff_ov, run_opts, nullptr);
    TraceSnapshot snap = TraceSnapshot::from_emulation(*image_, emu, &eff_ov);
    snap.cpuid = run_opts.cpuid;
    return snap;
  }

  EmulationResult emu = emulate_function(va, overlay, run_opts, nullptr);
  TraceSnapshot snap = TraceSnapshot::from_emulation(*image_, emu, overlay);
  snap.cpuid = run_opts.cpuid;
  return snap;
}

TraceObservationReport Project::trace_observe(const TraceSnapshot& snap, const TraceStopSpec& stop,
                                              const TraceObserverSpec& observer, bool collect_builtins,
                                              const std::vector<InjectSpec>& perturbations,
                                              const std::vector<PcHookSpec>& pc_hooks) {
  std::shared_ptr<PCodeTraceCache> cache;
  {
    std::lock_guard<std::recursive_mutex> lk(mutex_);
    if (!trace_cache_) {
      trace_cache_ = std::make_shared<PCodeTraceCache>(image_->arch());
    }
    cache = trace_cache_;
  }
  TraceLifter lifter(image_->arch(), std::move(cache));
  return lifter.observe(snap, stop, observer, collect_builtins, perturbations, pc_hooks);
}

TraceLiftResult Project::lift_trace(const TraceSnapshot& snap, const TraceLiftOptions& opts) {
  std::shared_ptr<PCodeTraceCache> cache;
  {
    std::lock_guard<std::recursive_mutex> lk(mutex_);
    if (!trace_cache_) {
      trace_cache_ = std::make_shared<PCodeTraceCache>(image_->arch());
    }
    cache = trace_cache_;
  }
  TraceLifter lifter(image_->arch(), std::move(cache));
  return lifter.lift_trace(snap, opts);
}

std::unique_ptr<ConcreteForkOracle> Project::create_concrete_oracle(const TraceSnapshot& snap,
                                                                    std::vector<PcHookSpec> pc_hooks) {
  std::shared_ptr<PCodeTraceCache> cache;
  {
    std::lock_guard<std::recursive_mutex> lk(mutex_);
    if (!trace_cache_) {
      trace_cache_ = std::make_shared<PCodeTraceCache>(image_->arch());
    }
    cache = trace_cache_;
  }
  return std::make_unique<ConcreteForkOracle>(image_->arch(), snap, std::move(cache), std::move(pc_hooks));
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
    auto sum = karyo::summarize_function(*disasm_, *sum_ov, va);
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
        } else if (image_->arch() == Arch::X86 && fn->getCallingConv() == llvm::CallingConv::X86_VectorCall &&
                   rty->isFloatTy()) {
          auto_regs.emplace_back("xmm0_32");
          cmp_primary = false;
        } else if (image_->arch() == Arch::X86 && fn->getCallingConv() == llvm::CallingConv::X86_VectorCall &&
                   rty->isDoubleTy()) {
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
    populate_iat_effect_base(binding, arch, ce);
    if (auto it = arities.find(binding.name); it != arities.end()) {
      ce.arity = it->second;
      if (!ce.param_kinds.empty() && ce.arity != static_cast<int>(ce.param_kinds.size())) {
        ce.param_kinds.clear();
      }
    } else if (!binding.dll.empty()) {
      if (auto it2 = arities.find(binding.dll + "!" + binding.name); it2 != arities.end()) {
        ce.arity = it2->second;
        if (!ce.param_kinds.empty() && ce.arity != static_cast<int>(ce.param_kinds.size())) {
          ce.param_kinds.clear();
        }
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
        if (!ins) continue;
        IATImportBinding binding;
        if (is_iat_mem_indirect_xfer(*ins, ptr_bits, iat_imports, binding, /*allow_call=*/false)) {
          out.emplace(cand_va, make_effect(binding));
        }
      }
    }
  }

  return out;
}

std::vector<PDataCalleeInfo> Project::pdata_callees_in_range(VA entry_va, const std::vector<std::pair<VA, VA>>& ranges,
                                                             const OverlayMap* overlay) const {
  std::vector<PDataCalleeInfo> out;
  if (ranges.empty()) return out;

  std::set<std::pair<VA, VA>> unique_entries;
  for (const auto& p : image_->pdata_entries()) {
    if (range_intersects_pdata(p, ranges)) {
      unique_entries.emplace(p.start_va, p.end_va);
    }
  }
  if (unique_entries.empty()) return out;

  std::unordered_set<VA> direct_targets;
  const OverlayMap& mem = overlay ? *overlay : image_->base_overlay();
  if (entry_va != 0 && mem.is_mapped(entry_va, 1)) {
    CFG cfg = disasm_->build_cfg(mem, entry_va, {}, /*max_blocks=*/512);
    size_t insn_budget = 4096;
    for (const auto& [_, bb] : cfg.blocks) {
      for (const auto& ins : bb.instructions) {
        if (insn_budget == 0) break;
        --insn_budget;
        if ((ins.is_call || ins.is_branch) && !ins.is_indirect && ins.direct_target.has_value()) {
          direct_targets.insert(*ins.direct_target);
        }
      }
      if (insn_budget == 0) break;
    }
  }

  out.reserve(unique_entries.size());
  for (const auto& [start_va, end_va] : unique_entries) {
    PDataCalleeInfo info;
    info.begin_va = start_va;
    info.end_va = end_va;
    info.size = end_va - start_va;
    info.name = resolve_symbol_name(*image_, workspace_.get(), start_va);
    info.section_name = section_name_at(*image_, start_va);
    info.is_entry_function = (entry_va >= start_va && entry_va < end_va);
    info.has_direct_call_from_range = direct_targets.contains(start_va);
    out.push_back(std::move(info));
  }
  return out;
}

std::vector<std::pair<VA, VA>> Project::external_ranges_from_pdata(VA entry_va,
                                                                   const std::vector<std::pair<VA, VA>>& ranges) const {
  std::vector<std::pair<VA, VA>> out;
  if (ranges.empty()) return out;

  std::set<std::pair<VA, VA>> unique_entries;
  for (const auto& p : image_->pdata_entries()) {
    if (!range_intersects_pdata(p, ranges)) continue;
    if (entry_va >= p.start_va && entry_va < p.end_va) continue;
    unique_entries.emplace(p.start_va, p.end_va);
  }
  out.assign(unique_entries.begin(), unique_entries.end());
  return out;
}

FunctionSummary Project::summarize_function(VA va, size_t max_blocks, const OverlayMap* overlay) const {
  const OverlayMap& mem = overlay ? *overlay : image_->base_overlay();
  return karyo::summarize_function(*disasm_, mem, va, max_blocks);
}

StaticCallGraph Project::call_graph(VA root_va, uint32_t max_depth, size_t max_nodes, const OverlayMap* overlay) const {
  StaticCallGraph graph;
  graph.root_va = root_va;
  if (root_va == 0 || max_nodes == 0) return graph;

  const OverlayMap& mem = overlay ? *overlay : image_->base_overlay();
  const uint32_t ptr_bits = arch_ptr_size(image_->arch()) * 8;

  std::unordered_map<VA, IATImportBinding> synth_imports;
  std::unordered_map<VA, IATImportBinding> iat_imports;
  populate_iat_bindings(*image_, synth_imports, iat_imports);

  std::unordered_map<VA, VA> pdata_end_by_start;
  for (const auto& p : image_->pdata_entries()) {
    if (p.end_va > p.start_va) {
      pdata_end_by_start.emplace(p.start_va, p.end_va);
    }
  }

  std::unordered_map<VA, CallGraphNode> node_map;
  std::deque<std::pair<VA, uint32_t>> worklist;

  auto ensure_func_node = [&](VA va, uint32_t depth, bool enqueue) -> bool {
    if (node_map.contains(va)) return true;
    if (node_map.size() >= max_nodes) return false;
    CallGraphNode n;
    n.va = va;
    n.depth = depth;
    if (auto pit = pdata_end_by_start.find(va); pit != pdata_end_by_start.end()) {
      n.end_va = pit->second;
    }
    n.name = resolve_symbol_name(*image_, workspace_.get(), va);
    n.section_name = section_name_at(*image_, va);
    n.is_iat = false;
    const SectionInfo* sec = image_->section_at(va);
    n.is_vm_section = sec && has_perm(sec->perm, MemPerm::Exec) && !n.section_name.empty() &&
                      !is_standard_code_section(n.section_name);
    node_map.emplace(va, std::move(n));
    if (enqueue) {
      worklist.emplace_back(va, depth);
    }
    return true;
  };

  auto ensure_iat_node = [&](const IATImportBinding& binding, uint32_t depth, VA& out_va) -> bool {
    out_va = binding.iat_va ? binding.iat_va : binding.synth_va;
    if (node_map.contains(out_va)) return true;
    if (node_map.size() >= max_nodes) return false;
    CallGraphNode n;
    n.va = out_va;
    n.end_va = 0;
    n.name = format_iat_name(binding);
    n.section_name = section_name_at(*image_, out_va);
    n.is_iat = true;
    n.is_vm_section = false;
    n.depth = depth;
    node_map.emplace(out_va, std::move(n));
    return true;
  };

  std::set<std::tuple<VA, VA, VA, std::string>> seen_edges;
  auto add_edge = [&](VA from_va, VA call_site_va, VA to_va, const char* kind) {
    auto nit = node_map.find(to_va);
    if (nit == node_map.end()) return;
    if (!seen_edges.emplace(from_va, call_site_va, to_va, kind).second) return;
    CallGraphEdge edge;
    edge.from_va = from_va;
    edge.call_site_va = call_site_va;
    edge.to_va = to_va;
    edge.kind = kind;
    edge.target_name = nit->second.name;
    edge.target_section = nit->second.section_name;
    graph.edges.push_back(std::move(edge));
  };

  ensure_func_node(root_va, 0, /*enqueue=*/true);

  while (!worklist.empty()) {
    const auto [fn_va, depth] = worklist.front();
    worklist.pop_front();
    if (!mem.is_mapped(fn_va, 1)) continue;

    const std::string from_sec = node_map.at(fn_va).section_name;
    const VA fn_end = node_map.at(fn_va).end_va;
    CFG cfg = disasm_->build_cfg(mem, fn_va, {}, /*max_blocks=*/512);
    const bool can_enqueue_child = (depth + 1 <= max_depth);

    for (const auto& [bb_va, bb] : cfg.blocks) {
      if (bb_va != fn_va) {
        if (fn_end > fn_va && (bb_va < fn_va || bb_va >= fn_end)) continue;
        if (pdata_end_by_start.contains(bb_va)) continue;
        if (!from_sec.empty() && section_name_at(*image_, bb_va) != from_sec) continue;
      }
      for (const auto& ins : bb.instructions) {
        IATImportBinding iat_binding;
        if (ins.is_indirect && is_iat_mem_indirect_xfer(ins, ptr_bits, iat_imports, iat_binding, /*allow_call=*/true)) {
          VA iat_node_va = 0;
          if (node_map.contains(iat_binding.iat_va ? iat_binding.iat_va : iat_binding.synth_va) ||
              (can_enqueue_child && ensure_iat_node(iat_binding, depth + 1, iat_node_va))) {
            iat_node_va = iat_binding.iat_va ? iat_binding.iat_va : iat_binding.synth_va;
            add_edge(fn_va, ins.va, iat_node_va, ins.is_call ? "iat_call" : "iat_tail_jump");
          }
          continue;
        }

        if (ins.is_call && !ins.is_indirect && ins.direct_target.has_value()) {
          const VA tgt = *ins.direct_target;
          if (auto imp = match_direct_iat_target(*disasm_, mem, tgt, ptr_bits, synth_imports, iat_imports)) {
            VA iat_node_va = imp->iat_va ? imp->iat_va : imp->synth_va;
            if (node_map.contains(iat_node_va) ||
                (can_enqueue_child && ensure_iat_node(*imp, depth + 1, iat_node_va))) {
              add_edge(fn_va, ins.va, iat_node_va, "iat_call");
            }
          } else if (mem.is_mapped(tgt, 1)) {
            if (node_map.contains(tgt) || (can_enqueue_child && ensure_func_node(tgt, depth + 1, /*enqueue=*/true))) {
              add_edge(fn_va, ins.va, tgt, "direct_call");
            }
          }
          continue;
        }

        if (ins.is_branch && !ins.is_call && !ins.is_conditional && !ins.is_indirect && ins.direct_target.has_value()) {
          const VA tgt = *ins.direct_target;
          if (auto imp = match_direct_iat_target(*disasm_, mem, tgt, ptr_bits, synth_imports, iat_imports)) {
            VA iat_node_va = imp->iat_va ? imp->iat_va : imp->synth_va;
            if (node_map.contains(iat_node_va) ||
                (can_enqueue_child && ensure_iat_node(*imp, depth + 1, iat_node_va))) {
              add_edge(fn_va, ins.va, iat_node_va, "iat_tail_jump");
            }
            continue;
          }

          const SectionInfo* tgt_sec_info = image_->section_at(tgt);
          const std::string tgt_sec = tgt_sec_info ? tgt_sec_info->name : std::string{};
          const bool cross_exec_sec =
              tgt_sec_info && has_perm(tgt_sec_info->perm, MemPerm::Exec) && !tgt_sec.empty() && tgt_sec != from_sec;
          const bool other_pdata_fn = (tgt != fn_va) && pdata_end_by_start.contains(tgt);
          if ((cross_exec_sec || other_pdata_fn) && mem.is_mapped(tgt, 1)) {
            const char* kind = cross_exec_sec ? "vm_entry_jump" : "tail_jump";
            if (node_map.contains(tgt) || (can_enqueue_child && ensure_func_node(tgt, depth + 1, /*enqueue=*/true))) {
              add_edge(fn_va, ins.va, tgt, kind);
            }
          }
        }
      }
    }
  }

  for (const auto& edge : graph.edges) {
    if (auto it = node_map.find(edge.from_va); it != node_map.end()) {
      ++it->second.out_degree;
    }
    if (auto it = node_map.find(edge.to_va); it != node_map.end()) {
      ++it->second.in_degree;
    }
  }

  graph.nodes.reserve(node_map.size());
  for (auto& [_, n] : node_map) {
    graph.nodes.push_back(std::move(n));
  }
  std::sort(graph.nodes.begin(), graph.nodes.end(), [](const CallGraphNode& a, const CallGraphNode& b) {
    if (a.depth != b.depth) return a.depth < b.depth;
    return a.va < b.va;
  });
  std::sort(graph.edges.begin(), graph.edges.end(), [](const CallGraphEdge& a, const CallGraphEdge& b) {
    if (a.from_va != b.from_va) return a.from_va < b.from_va;
    if (a.call_site_va != b.call_site_va) return a.call_site_va < b.call_site_va;
    return a.to_va < b.to_va;
  });

  // Deterministic bottom-up (callee-before-caller) ordering across non-IAT nodes.
  std::unordered_set<VA> non_iat;
  std::unordered_map<VA, uint32_t> depth_of;
  std::set<VA> remaining;
  for (const auto& n : graph.nodes) {
    if (!n.is_iat) {
      non_iat.insert(n.va);
      depth_of[n.va] = n.depth;
      remaining.insert(n.va);
    }
  }

  std::unordered_map<VA, size_t> remaining_callees;
  std::unordered_map<VA, std::vector<VA>> callers_of;
  std::set<std::pair<VA, VA>> seen_deps;
  for (const auto& edge : graph.edges) {
    if (edge.from_va == edge.to_va) continue;
    if (!non_iat.contains(edge.from_va) || !non_iat.contains(edge.to_va)) continue;
    if (seen_deps.emplace(edge.from_va, edge.to_va).second) {
      ++remaining_callees[edge.from_va];
      callers_of[edge.to_va].push_back(edge.from_va);
    }
  }

  // Prefer deepest BFS depth first (then lowest VA) both when draining `ready` and when breaking cycles.
  auto ready_key = [&](VA va) { return std::make_pair(-static_cast<int64_t>(depth_of[va]), va); };
  std::set<std::pair<int64_t, VA>> ready;
  for (VA va : remaining) {
    if (remaining_callees[va] == 0) {
      ready.insert(ready_key(va));
    }
  }

  graph.bottom_up_order.reserve(remaining.size());
  while (!remaining.empty()) {
    VA cur = 0;
    if (!ready.empty()) {
      cur = ready.begin()->second;
      ready.erase(ready.begin());
    } else {
      auto best_key = std::make_tuple(std::numeric_limits<size_t>::max(), int64_t{0}, std::numeric_limits<VA>::max());
      for (VA va : remaining) {
        auto key = std::make_tuple(remaining_callees[va], -static_cast<int64_t>(depth_of[va]), va);
        if (key < best_key) {
          best_key = key;
          cur = va;
        }
      }
    }
    remaining.erase(cur);
    graph.bottom_up_order.push_back(cur);
    if (auto cit = callers_of.find(cur); cit != callers_of.end()) {
      for (VA caller : cit->second) {
        if (!remaining.contains(caller)) continue;
        if (--remaining_callees[caller] == 0) {
          ready.insert(ready_key(caller));
        }
      }
    }
  }

  return graph;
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
      auto sum = karyo::summarize_function(*disasm_, sum_ov, va);
      if (sum.analyzed && sum.stdcall_pop_bytes > 0 && sum.stdcall_pop_bytes <= UINT16_MAX) {
        ps.stdcall_pop_bytes = static_cast<uint16_t>(sum.stdcall_pop_bytes);
      }
    }
    specs.push_back(std::move(ps));
  }

  return PEPatcher::patch_pe_file(image_->path(), specs, output_pe_path, extra_symbols, wipe_ranges, extras);
}

}  // namespace karyo
