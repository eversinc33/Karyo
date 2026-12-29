#include "trace_internal.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace karyo {

namespace {

bool is_supported_oracle_bit_width(uint32_t bit_width) {
  return bit_width == 8 || bit_width == 16 || bit_width == 32 || bit_width == 64;
}

struct DirtyResetGuard {
  trace_detail::PagedMemory& mem;
  bool active = true;
  ~DirtyResetGuard() {
    if (active) mem.reset_dirty();
  }
};

}  // namespace

struct ConcreteForkOracle::Impl {
  Arch arch = Arch::X86_64;
  VA entry_pc = 0;
  std::shared_ptr<PCodeTraceCache> cache;
  trace_detail::PagedMemory mem;
  trace_detail::RegFile base_regs;
};

ConcreteForkOracle::ConcreteForkOracle(Arch arch, const TraceSnapshot& base_snapshot,
                                       std::shared_ptr<PCodeTraceCache> cache)
    : impl_(std::make_unique<Impl>()) {
  if (cache && cache->arch() != arch) {
    throw std::invalid_argument("ConcreteForkOracle: shared PCodeTraceCache arch mismatch");
  }
  impl_->arch = arch;
  impl_->cache = cache ? std::move(cache) : std::make_shared<PCodeTraceCache>(arch);
  impl_->mem.init_from_overlay(base_snapshot.memory, arch);
  impl_->base_regs.load_from_snapshot(base_snapshot, impl_->cache->impl());
  impl_->entry_pc =
      (base_snapshot.entry_pc != 0)
          ? trace_detail::mask_va(base_snapshot.entry_pc, arch)
          : trace_detail::mask_va(impl_->base_regs.read_u64(impl_->cache->impl().ip_reg_offset,
                                                            static_cast<uint8_t>(impl_->cache->impl().ip_reg_size)),
                                  arch);
}

ConcreteForkOracle::~ConcreteForkOracle() = default;

std::shared_ptr<PCodeTraceCache> ConcreteForkOracle::cache() const {
  return impl_->cache;
}

VA ConcreteForkOracle::entry_pc() const {
  return impl_->entry_pc;
}

TraceLiftStats ConcreteForkOracle::advance_to(const TraceStopSpec& stop) {
  impl_->mem.reset_dirty();
  DirtyResetGuard reset_on_exit{impl_->mem};
  trace_detail::RegFile next_regs = impl_->base_regs;
  trace_detail::StepperResult sr = trace_detail::run_trace_stepper(
      impl_->arch, impl_->cache->impl(), impl_->mem, next_regs, impl_->entry_pc, stop, nullptr, nullptr, nullptr);
  if (sr.stop_reason == "unsupported") {
    throw std::runtime_error("ConcreteForkOracle: " +
                             (sr.error.empty() ? "unsupported P-Code operation in trace stepper" : sr.error));
  }
  impl_->base_regs = std::move(next_regs);
  impl_->mem.commit_dirty_to_base();
  reset_on_exit.active = false;
  impl_->entry_pc = sr.final_pc;
  return sr.stats;
}

TraceSnapshot ConcreteForkOracle::snapshot() const {
  TraceSnapshot snap;
  snap.arch = impl_->arch;
  snap.entry_pc = impl_->entry_pc;
  impl_->base_regs.export_canonical_regs(impl_->cache->impl(), snap.regs);
  snap.memory = impl_->mem.to_overlay();
  return snap;
}

std::map<std::string, uint64_t> ConcreteForkOracle::eval(const std::vector<InjectSpec>& overrides,
                                                         const std::vector<CaptureSpec>& captures,
                                                         const TraceStopSpec& stop, TraceLiftStats* out_stats) {
  impl_->mem.reset_dirty();
  DirtyResetGuard reset_on_exit{impl_->mem};

  trace_detail::RegFile regs = impl_->base_regs;
  trace_detail::StepperHooks hooks;
  bool use_hooks = false;

  for (const auto& ov : overrides) {
    if (!is_supported_oracle_bit_width(ov.bit_width)) {
      throw std::invalid_argument("ConcreteForkOracle: unsupported override bit_width " + std::to_string(ov.bit_width));
    }
    if (ov.at_pc.has_value() || ov.at_step > 0) {
      trace_detail::StepperHooks::PendingInject pi;
      pi.spec = &ov;
      pi.sym_arg = nullptr;
      pi.apply_concrete_always = true;
      hooks.injects.push_back(pi);
      use_hooks = true;
    } else {
      std::string err;
      const uint32_t hits = trace_detail::apply_inject_now(impl_->arch, ov, nullptr, /*apply_concrete_always=*/true,
                                                           regs, impl_->mem, impl_->cache->impl(), nullptr, &err);
      if (!err.empty()) {
        throw std::runtime_error("ConcreteForkOracle: " + err);
      }
      hooks.inject_hits += hits;
    }
  }

  for (const auto& cap : captures) {
    if (!is_supported_oracle_bit_width(cap.bit_width)) {
      throw std::invalid_argument("ConcreteForkOracle: unsupported capture bit_width " + std::to_string(cap.bit_width));
    }
    if (cap.kind == CaptureKind::RegAtPc || cap.kind == CaptureKind::MemAtPc) {
      if (cap.kind == CaptureKind::RegAtPc && !impl_->cache->impl().resolve_reg(cap.reg_name).has_value()) {
        throw std::invalid_argument("ConcreteForkOracle: unknown capture register '" + cap.reg_name + "'");
      }
      trace_detail::StepperHooks::PendingCapture pc_cap;
      pc_cap.spec = &cap;
      hooks.captures.push_back(pc_cap);
      use_hooks = true;
    }
  }

  trace_detail::StepperResult step_res =
      trace_detail::run_trace_stepper(impl_->arch, impl_->cache->impl(), impl_->mem, regs, impl_->entry_pc, stop,
                                      nullptr, nullptr, use_hooks ? &hooks : nullptr);
  if (!hooks.inject_error.empty()) {
    throw std::runtime_error("ConcreteForkOracle: " + hooks.inject_error);
  }
  if (step_res.stop_reason == "unsupported") {
    throw std::runtime_error("ConcreteForkOracle: " + (step_res.error.empty()
                                                           ? "unsupported P-Code operation in trace stepper"
                                                           : step_res.error));
  }
  step_res.stats.inject_hits = hooks.inject_hits;

  std::map<std::string, uint64_t> outputs;
  size_t mid_cap_idx = 0;
  for (const auto& cap : captures) {
    const uint32_t bytes = cap.bit_width / 8u;
    uint64_t val = 0;
    if (cap.kind == CaptureKind::Reg) {
      auto slot = impl_->cache->impl().resolve_reg(cap.reg_name);
      if (!slot.has_value()) {
        throw std::invalid_argument("ConcreteForkOracle: unknown capture register '" + cap.reg_name + "'");
      }
      if (slot->is_eflags) {
        val = trace_detail::mask_bits(regs.pack_eflags(), cap.bit_width);
      } else {
        const uint32_t read_sz = std::min<uint32_t>(bytes, slot->size);
        val = trace_detail::mask_bits(regs.read_u64(slot->offset, static_cast<uint8_t>(read_sz)), cap.bit_width);
      }
    } else if (cap.kind == CaptureKind::Mem) {
      uint64_t mem_val = 0;
      if (impl_->mem.read_u64(cap.addr, static_cast<uint8_t>(bytes), mem_val)) {
        val = trace_detail::mask_bits(mem_val, cap.bit_width);
      }
    } else if (cap.kind == CaptureKind::RegAtPc || cap.kind == CaptureKind::MemAtPc) {
      const auto& pc_cap = hooks.captures[mid_cap_idx++];
      val = trace_detail::mask_bits(pc_cap.val, cap.bit_width);
    }
    outputs[cap.name] = val;
  }

  if (out_stats != nullptr) {
    *out_stats = step_res.stats;
  }
  return outputs;
}

std::vector<std::map<std::string, uint64_t>> ConcreteForkOracle::eval_batch(
    const std::vector<std::vector<InjectSpec>>& cases, const std::vector<CaptureSpec>& captures,
    const TraceStopSpec& stop) {
  std::vector<std::map<std::string, uint64_t>> results;
  results.reserve(cases.size());
  for (const auto& overrides : cases) {
    results.push_back(eval(overrides, captures, stop, nullptr));
  }
  return results;
}

}  // namespace karyo
