#include "trace_internal.hpp"

namespace karyo::trace_detail {

namespace {

inline void emit_event(ObserverState& st, const TraceEvent& ev) {
  if (st.on_event) {
    st.on_event(ev);
  } else {
    st.report.custom_events.push_back(ev);
  }
}

}  // namespace

void ObserverState::init(Arch arch, const TraceObserverSpec& spec, bool builtins) {
  collect_builtins = builtins;
  event_mask = spec.event_mask;
  watch_pc_set.clear();
  for (VA pc : spec.watch_pcs) {
    watch_pc_set.insert(mask_va(pc, arch));
  }
  on_event = spec.on_event;
  report = TraceObservationReport{};
  mul_cluster_open = false;
  cur_mul_cluster = MulCluster{};
}

void ObserverState::on_step(uint64_t step, VA pc) {
  if (!watch_pc_set.empty() && watch_pc_set.count(pc) != 0) {
    const uint64_t hits = ++report.pc_hit_counts[pc];
    if ((event_mask & trace_event_bit(TraceEventKind::PcHit)) != 0) {
      TraceEvent ev{};
      ev.kind = TraceEventKind::PcHit;
      ev.step = step;
      ev.pc = pc;
      ev.val = hits;
      emit_event(*this, ev);
    }
  }
  if ((event_mask & trace_event_bit(TraceEventKind::Step)) != 0) {
    TraceEvent ev{};
    ev.kind = TraceEventKind::Step;
    ev.step = step;
    ev.pc = pc;
    emit_event(*this, ev);
  }
}

void ObserverState::on_shift(uint64_t step, VA pc, uint8_t amount, bool is_right, bool is_signed, uint64_t src,
                             uint8_t width_bytes, bool tainted) {
  if (collect_builtins) {
    report.shifts.push_back(ShiftSample{step, pc, amount, is_right, is_signed, src, width_bytes});
  }
  if ((event_mask & trace_event_bit(TraceEventKind::Shift)) != 0) {
    TraceEvent ev{};
    ev.kind = TraceEventKind::Shift;
    ev.step = step;
    ev.pc = pc;
    ev.addr = src;
    ev.val = amount;
    ev.aux = (is_right ? 1ULL : 0ULL) | (is_signed ? 2ULL : 0ULL);
    ev.width_bytes = width_bytes;
    ev.is_tainted = tainted;
    emit_event(*this, ev);
  }
}

void ObserverState::on_mul(uint64_t step, VA pc, uint64_t lhs, uint64_t res, uint8_t width_bytes, bool tainted) {
  if (collect_builtins) {
    if (mul_cluster_open && step <= cur_mul_cluster.end_step + kMulClusterGap) {
      cur_mul_cluster.end_step = step;
      ++cur_mul_cluster.mul_count;
    } else {
      if (mul_cluster_open) {
        report.mul_clusters.push_back(cur_mul_cluster);
      }
      mul_cluster_open = true;
      cur_mul_cluster = MulCluster{step, step, 1, pc};
    }
  }
  if ((event_mask & trace_event_bit(TraceEventKind::Mul)) != 0) {
    TraceEvent ev{};
    ev.kind = TraceEventKind::Mul;
    ev.step = step;
    ev.pc = pc;
    ev.val = res;
    ev.aux = lhs;
    ev.width_bytes = width_bytes;
    ev.is_tainted = tainted;
    emit_event(*this, ev);
  }
}

void ObserverState::on_mem_access(uint64_t step, VA pc, VA addr, uint64_t val, uint8_t width_bytes, bool is_write,
                                  bool tainted) {
  if (collect_builtins) {
    auto& ms = report.mem_summary;
    if (ms.reads == 0 && ms.writes == 0) {
      ms.min_addr = addr;
      ms.max_addr = addr;
    } else {
      if (addr < ms.min_addr) ms.min_addr = addr;
      if (addr > ms.max_addr) ms.max_addr = addr;
    }
    if (is_write) {
      ++ms.writes;
    } else {
      ++ms.reads;
    }
  }

  const TraceEventKind kind = is_write ? TraceEventKind::MemWrite : TraceEventKind::MemRead;
  if ((event_mask & trace_event_bit(kind)) != 0) {
    TraceEvent ev{};
    ev.kind = kind;
    ev.step = step;
    ev.pc = pc;
    ev.addr = addr;
    ev.val = val;
    ev.width_bytes = width_bytes;
    ev.is_tainted = tainted;
    emit_event(*this, ev);
  }
}

void ObserverState::on_branch(uint64_t step, VA pc, VA target, bool taken, bool indirect, bool tainted) {
  if (indirect && (event_mask & trace_event_bit(TraceEventKind::IndirectJump)) != 0) {
    TraceEvent ev{};
    ev.kind = TraceEventKind::IndirectJump;
    ev.step = step;
    ev.pc = pc;
    ev.addr = target;
    ev.branch_taken = taken;
    ev.is_tainted = tainted;
    emit_event(*this, ev);
  }
  if ((event_mask & trace_event_bit(TraceEventKind::Branch)) != 0) {
    TraceEvent ev{};
    ev.kind = TraceEventKind::Branch;
    ev.step = step;
    ev.pc = pc;
    ev.addr = target;
    ev.aux = indirect ? 1ULL : 0ULL;
    ev.branch_taken = taken;
    ev.is_tainted = tainted;
    emit_event(*this, ev);
  }
}

void ObserverState::finalize(uint64_t steps, uint64_t unique_pcs, VA final_pc, const std::string& stop_reason,
                             const std::map<std::string, uint64_t>& final_regs, const std::string& error) {
  if (mul_cluster_open) {
    report.mul_clusters.push_back(cur_mul_cluster);
    mul_cluster_open = false;
  }
  report.steps_executed = steps;
  report.unique_pcs = unique_pcs;
  report.final_pc = final_pc;
  report.stop_reason = stop_reason;
  report.error = error;
  report.final_regs = final_regs;
}

}  // namespace karyo::trace_detail
