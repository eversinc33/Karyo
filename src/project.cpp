#include <karyo/project.hpp>

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace karyo {

std::unique_ptr<Project> Project::create(const std::string& binary_path,
                                         const std::string& workspace_dir) {
  auto proj = std::unique_ptr<Project>(new Project());
  proj->image_ = PEImage::load_file(binary_path);
  proj->disasm_ = std::make_unique<Disassembler>(proj->image_->arch());
  proj->lifter_ = std::make_unique<LLVMLifter>(proj->image_->arch());
  proj->workspace_ = Workspace::create(workspace_dir, binary_path, proj->image_->arch(),
                                       proj->image_->image_base(), proj->image_->entry_point(),
                                       proj->image_->sha256());

  auto discovered = proj->disasm_->discover_functions(*proj->image_, proj->image_->base_overlay());
  for (const auto& fn : discovered) {
    proj->workspace_->upsert_function(fn);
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
  return proj;
}

std::unique_ptr<Project> Project::from_raw_code(Arch arch, VA image_base, VA code_va,
                                                const std::vector<uint8_t>& code,
                                                const std::string& workspace_dir) {
  auto proj = std::unique_ptr<Project>(new Project());
  proj->image_ = PEImage::from_raw_code(arch, image_base, code_va, code, "<raw>");
  proj->disasm_ = std::make_unique<Disassembler>(arch);
  proj->lifter_ = std::make_unique<LLVMLifter>(arch);
  proj->workspace_ = Workspace::create(workspace_dir, "<raw>", arch, image_base, code_va,
                                       proj->image_->sha256());

  std::ostringstream oss;
  oss << "sub_" << std::hex << code_va;
  proj->workspace_->upsert_function(FunctionInfo{code_va, oss.str(), code.size(), "entry"});
  return proj;
}

std::vector<FunctionInfo> Project::functions() const { return workspace_->list_functions(); }

std::optional<FunctionInfo> Project::function_info(VA va) const {
  return workspace_->get_function(va);
}

std::vector<TriageMetrics> Project::triage(size_t limit) const {
  auto funcs = workspace_->list_functions();
  std::vector<TriageMetrics> scores;
  scores.reserve(funcs.size());
  for (const auto& fn : funcs) {
    CFG cfg = disasm_->build_cfg(image_->base_overlay(), fn.va, {}, 512);
    scores.push_back(Disassembler::score_function(cfg, fn.name));
  }
  std::sort(scores.begin(), scores.end(), [](const TriageMetrics& a, const TriageMetrics& b) {
    return a.obfuscation_score > b.obfuscation_score;
  });
  if (scores.size() > limit) {
    scores.resize(limit);
  }
  return scores;
}

CFG Project::build_cfg(VA va, const OverlayMap* overlay,
                       const std::unordered_map<VA, std::vector<VA>>& extra_edges) const {
  const OverlayMap& mem = overlay ? *overlay : image_->base_overlay();
  return disasm_->build_cfg(mem, va, extra_edges);
}

std::unique_ptr<LiftedModule> Project::lift_function(VA va, const OverlayMap* overlay,
                                                     const LiftOptions& opts) {
  const OverlayMap& mem = overlay ? *overlay : image_->base_overlay();
  CFG cfg = disasm_->build_cfg(mem, va);
  auto fi = workspace_->get_function(va);
  std::string name;
  if (fi) {
    name = fi->name;
  } else {
    std::ostringstream oss;
    oss << "sub_" << std::hex << va;
    name = oss.str();
  }
  auto mod = lifter_->lift_cfg(cfg, mem, name, opts);
  workspace_->save_function_ir(va, mod->to_bitcode(), mod->metrics());
  if (overlay) {
    workspace_->save_function_overlay(va, *overlay);
  }
  return mod;
}

IndirectResolveReport Project::resolve_indirect_jumps(VA va, const OverlayMap* overlay,
                                                      const LiftOptions& opts, uint32_t max_iters,
                                                      uint32_t max_targets) {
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
  for (uint32_t iter = 0; iter < max_iters; ++iter) {
    rep.iterations = iter + 1;
    rep.cfg = disasm_->build_cfg(mem, va, rep.resolved_edges);
    rep.module = lifter_->lift_cfg(rep.cfg, mem, name, opts);

    if (rep.cfg.unresolved_indirect_blocks.empty()) {
      break;
    }

    auto tsets = Z3Engine::enumerate_indirect_targets(*rep.module, &mem, max_targets);
    bool added_new = false;
    for (const auto& ts : tsets) {
      if (ts.insn_va == 0 || ts.targets.empty()) continue;
      auto& vec = rep.resolved_edges[ts.insn_va];
      for (VA target : ts.targets) {
        if (!mem.is_mapped(target)) continue;
        if (std::find(vec.begin(), vec.end(), target) == vec.end()) {
          vec.push_back(target);
          added_new = true;
        }
      }
    }

    if (!added_new) {
      break;
    }
    // Re-build & re-lift once more if this was the final iteration so resolved edges take effect
    if (iter + 1 == max_iters) {
      rep.cfg = disasm_->build_cfg(mem, va, rep.resolved_edges);
      rep.module = lifter_->lift_cfg(rep.cfg, mem, name, opts);
    }
  }

  if (rep.module) {
    workspace_->save_function_ir(va, rep.module->to_bitcode(), rep.module->metrics());
  }
  if (overlay) {
    workspace_->save_function_overlay(va, *overlay);
  }
  return rep;
}

PatchReport Project::patch_binary(const std::string& output_pe_path,
                                  const std::vector<VA>& function_vas,
                                  bool use_raw_state_shim) {
  if (image_->path() == "<raw>" || image_->path() == "<memory>") {
    throw std::runtime_error("Project::patch_binary requires a file-backed PE binary");
  }

  std::vector<FunctionPatchSpec> specs;
  specs.reserve(function_vas.size());

  for (VA va : function_vas) {
    std::unique_ptr<LiftedModule> mod;
    if (auto bc = workspace_->load_function_ir(va)) {
      mod = LiftedModule::from_bitcode(*bc, image_->arch(), va);
    } else {
      LiftOptions opts;
      opts.raw_state_abi = use_raw_state_shim;
      mod = lift_function(va, nullptr, opts);
    }

    FunctionPatchSpec ps;
    ps.original_va = va;
    ps.symbol_name = mod->func_name();
    ps.coff_object = mod->emit_coff_object();
    ps.use_raw_state_shim = use_raw_state_shim;
    specs.push_back(std::move(ps));
  }

  return PEPatcher::patch_pe_file(image_->path(), specs, output_pe_path);
}

}  // namespace karyo
