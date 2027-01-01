#include "ttd_internal.hpp"
#include "uc_internal.hpp"

#include <karyo/overlay.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/ttd.hpp>
#include <karyo/types.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace karyo {
namespace {

constexpr uint64_t kMaxMemAccessBytes = 32;

inline uint64_t page_key_of(VA va) {
  return va >> ttd_detail::kPageShift;
}

inline uint64_t arch_max_va(Arch arch) {
  return (arch == Arch::X86) ? std::numeric_limits<uint32_t>::max() : std::numeric_limits<uint64_t>::max();
}

inline VA clamped_end_incl(VA base, uint64_t size, uint64_t max_addr) {
  if (size == 0) return base;
  const uint64_t span = size - 1;
  return (span > max_addr - base) ? max_addr : (base + span);
}

void invalidate_tb_range(uc_engine* uc, ttd_detail::TbDecodeCache& tb_cache, VA va, size_t size) {
  tb_cache.invalidate_pages(va, size);
  if (!uc || size == 0) return;
  const uint64_t end = (static_cast<uint64_t>(size) > std::numeric_limits<uint64_t>::max() - va)
                           ? std::numeric_limits<uint64_t>::max()
                           : (va + static_cast<uint64_t>(size));
  if (end > va) uc_ctl(uc, KARYO_UC_CTL_TB_REMOVE_CACHE, static_cast<uint64_t>(va), end);
}

void flush_unicorn_tb_range(uc_engine* uc, VA va, size_t size) {
  if (!uc || size == 0) return;
  const uint64_t end = (static_cast<uint64_t>(size) > std::numeric_limits<uint64_t>::max() - va)
                           ? std::numeric_limits<uint64_t>::max()
                           : (va + static_cast<uint64_t>(size));
  if (end > va) uc_ctl(uc, KARYO_UC_CTL_TB_REMOVE_CACHE, static_cast<uint64_t>(va), end);
}

void erase_loaded_pages_in_range(std::unordered_map<uint64_t, uint32_t>& loaded_page_ver, VA va, size_t size) {
  if (size == 0 || loaded_page_ver.empty()) return;
  const uint64_t end_incl = clamped_end_incl(va, size, std::numeric_limits<uint64_t>::max());
  const uint64_t p_lo = page_key_of(va);
  const uint64_t p_hi = page_key_of(end_incl);
  const uint64_t count = (p_hi >= p_lo) ? (p_hi - p_lo + 1) : 0;
  if (count <= loaded_page_ver.size()) {
    for (uint64_t p = p_lo; p <= p_hi; ++p) {
      loaded_page_ver.erase(p);
      if (p == std::numeric_limits<uint64_t>::max()) break;
    }
  } else {
    for (auto it = loaded_page_ver.begin(); it != loaded_page_ver.end();) {
      it = (it->first >= p_lo && it->first <= p_hi) ? loaded_page_ver.erase(it) : std::next(it);
    }
  }
}

void sync_layout_from_uc(uc_engine* uc, std::vector<ttd_detail::MemRegionDesc>& out_layout) {
  out_layout.clear();
  if (!uc) return;
  karyo_uc_mem_region* regions = nullptr;
  uint32_t count = 0;
  if (uc_mem_regions(uc, &regions, &count) != KARYO_UC_ERR_OK) return;
  out_layout.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    if (regions[i].end < regions[i].begin) continue;
    const uint64_t span = (regions[i].end - regions[i].begin) + 1;
    out_layout.push_back(ttd_detail::MemRegionDesc{regions[i].begin, static_cast<size_t>(span), regions[i].perms});
  }
  if (regions) uc_free(regions);
  std::sort(out_layout.begin(), out_layout.end(),
            [](const ttd_detail::MemRegionDesc& a, const ttd_detail::MemRegionDesc& b) { return a.base < b.base; });
}

void invalidate_written_pages_for_span(const std::vector<ttd_detail::IntervalIndex>& intervals,
                                       std::unordered_map<uint64_t, uint32_t>& loaded_page_ver,
                                       ttd_detail::TbDecodeCache& tb_cache, uint64_t run_start, uint64_t run_end) {
  if (run_end <= run_start) return;
  if (intervals.empty()) {
    loaded_page_ver.clear();
    tb_cache.clear();
    return;
  }
  auto it = std::upper_bound(intervals.begin(), intervals.end(), run_start,
                             [](uint64_t step, const ttd_detail::IntervalIndex& iv) { return step < iv.start_step; });
  if (it != intervals.begin()) --it;
  bool covered = false;
  for (; it != intervals.end() && it->start_step < run_end; ++it) {
    if (it->end_step <= run_start) continue;
    covered = true;
    for (uint64_t pk : it->written_pages) {
      loaded_page_ver.erase(pk);
      tb_cache.invalidate_page_key(pk);
    }
  }
  if (!covered) {
    loaded_page_ver.clear();
    tb_cache.clear();
  }
}

void replay_tf_intr_cb(uc_engine* uc, uint32_t intno, void* user_data) {
  // Unicorn natively raises EXCP01_DB (intno=1) after retiring an instruction with EFLAGS.TF=1;
  // stopping cleanly avoids UC_ERR_EXCEPTION so step-scheduled replay advances to the logged event.
  if (intno == 1 && uc) {
    if (auto* impl = static_cast<TtdSession::Impl*>(user_data)) impl->tf_intr_fired = true;
    uc_emu_stop(uc);
  }
}

uint32_t replay_cpuid_hook_cb(uc_engine* uc, void* user_data) {
  const auto* impl = static_cast<const TtdSession::Impl*>(user_data);
  if (!impl || impl->cpuid.empty()) return 0;
  const bool is64 = (impl->arch == Arch::X86_64);
  uint64_t leaf = 0;
  uint64_t subleaf = 0;
  uc_reg_read(uc, is64 ? KARYO_UC_REG_RAX : KARYO_UC_REG_EAX, &leaf);
  uc_reg_read(uc, is64 ? KARYO_UC_REG_RCX : KARYO_UC_REG_ECX, &subleaf);
  auto hit = lookup_cpuid(impl->cpuid, static_cast<uint32_t>(leaf), static_cast<uint32_t>(subleaf));
  if (!hit) return 0;
  const int regs64[4] = {KARYO_UC_REG_RAX, KARYO_UC_REG_RBX, KARYO_UC_REG_RCX, KARYO_UC_REG_RDX};
  const int regs32[4] = {KARYO_UC_REG_EAX, KARYO_UC_REG_EBX, KARYO_UC_REG_ECX, KARYO_UC_REG_EDX};
  for (size_t i = 0; i < 4; ++i) {
    if (is64) {
      uint64_t v = (*hit)[i];
      uc_reg_write(uc, regs64[i], &v);
    } else {
      uint32_t v = (*hit)[i];
      uc_reg_write(uc, regs32[i], &v);
    }
  }
  return 1;
}

bool has_page_in_range(const std::vector<uint64_t>& sorted_pages, uint64_t p_lo, uint64_t p_hi) {
  auto it = std::lower_bound(sorted_pages.begin(), sorted_pages.end(), p_lo);
  return it != sorted_pages.end() && *it <= p_hi;
}

bool interval_may_write_range(const ttd_detail::IntervalIndex& iv,
                              const std::vector<ttd_detail::ReplayEvent>& replay_events, Arch arch,
                              uint64_t p_lo_filter, uint64_t p_hi, VA q_lo, VA q_hi) {
  if (has_page_in_range(iv.written_pages, p_lo_filter, p_hi)) return true;
  auto ev_it = std::lower_bound(replay_events.begin(), replay_events.end(), iv.start_step,
                                [](const ttd_detail::ReplayEvent& ev, uint64_t step) { return ev.step < step; });
  const uint64_t max_addr = arch_max_va(arch);
  for (; ev_it != replay_events.end() && ev_it->step < iv.end_step; ++ev_it) {
    for (const auto& mw : ev_it->mem_writes) {
      if (mw.new_bytes.empty()) continue;
      const VA mw_lo = emu_detail::mask_va(arch, mw.va);
      if (!(clamped_end_incl(mw_lo, mw.new_bytes.size(), max_addr) < q_lo || mw_lo > q_hi)) return true;
    }
  }
  return false;
}

bool interval_may_hit_pc(const ttd_detail::IntervalIndex& iv, const std::vector<ttd_detail::ReplayEvent>& replay_events,
                         VA pc) {
  auto ub = std::upper_bound(iv.executed_blocks.begin(), iv.executed_blocks.end(), pc,
                             [](VA target, const std::pair<VA, VA>& blk) { return target < blk.first; });
  for (auto it = iv.executed_blocks.begin(); it != ub; ++it) {
    if (pc < it->second) return true;
  }
  auto ev_it = std::lower_bound(replay_events.begin(), replay_events.end(), iv.start_step,
                                [](const ttd_detail::ReplayEvent& ev, uint64_t step) { return ev.step < step; });
  for (; ev_it != replay_events.end() && ev_it->step < iv.end_step; ++ev_it) {
    if (ev_it->pc == pc) return true;
  }
  return false;
}

uint64_t decode_le_u64(const std::vector<uint8_t>& bytes, size_t offset, size_t max_len) {
  if (offset >= bytes.size()) return 0;
  const size_t n = std::min<size_t>(std::min<size_t>(max_len, bytes.size() - offset), 8);
  uint64_t val = 0;
  for (size_t i = 0; i < n; ++i)
    val |= static_cast<uint64_t>(bytes[offset + i]) << (i * 8u);
  return val;
}

uint64_t read_uc_le_u64(uc_engine* uc, VA addr, size_t size) {
  const size_t read_sz = std::min<size_t>(size, 8);
  if (!uc || read_sz == 0) return 0;
  std::array<uint8_t, 8> buf{};
  if (uc_mem_read(uc, addr, buf.data(), read_sz) != KARYO_UC_ERR_OK) return 0;
  uint64_t val = 0;
  for (size_t i = 0; i < read_sz; ++i)
    val |= static_cast<uint64_t>(buf[i]) << (i * 8u);
  return val;
}

std::map<std::string, uint64_t> capture_regs_at_pc(uc_engine* uc, Arch arch,
                                                   const std::vector<emu_detail::RegMapEntry>& rtable, VA pc,
                                                   bool enabled) {
  if (!enabled || !uc) return {};
  auto regs = emu_detail::read_all_gprs(uc, arch, rtable);
  regs[arch == Arch::X86_64 ? "rip" : "eip"] = pc;
  return regs;
}

template <typename EventT>
bool append_query_event(std::vector<EventT>& events, EventT&& ev, bool want_last_only, size_t limit) {
  if (want_last_only) {
    if (events.empty()) {
      events.push_back(std::move(ev));
    } else {
      events[0] = std::move(ev);
    }
    return false;
  }
  events.push_back(std::move(ev));
  return events.size() >= limit;
}

template <typename T>
std::optional<T> first_or_nullopt(std::vector<T>&& vec) {
  if (vec.empty()) return std::nullopt;
  return std::move(vec.front());
}

bool interval_has_smc(const ttd_detail::IntervalIndex& iv) {
  if (iv.written_pages.empty() || iv.executed_blocks.empty()) return false;
  for (const auto& [lo, hi] : iv.executed_blocks) {
    if (hi <= lo) continue;
    if (has_page_in_range(iv.written_pages, page_key_of(lo), page_key_of(hi - 1))) return true;
  }
  return false;
}

void flush_all_exec_tbs(uc_engine* uc, const std::vector<ttd_detail::MemRegionDesc>& layout) {
  if (!uc) return;
  for (const auto& reg : layout) {
    if (reg.size > 0 && (reg.perms & KARYO_UC_PROT_EXEC) != 0) {
      flush_unicorn_tb_range(uc, reg.base, reg.size);
    }
  }
}

struct ScopedQueryHooks {
  uc_engine* uc = nullptr;
  const std::vector<ttd_detail::MemRegionDesc>* layout = nullptr;
  std::vector<uc_hook> hooks;

  bool add(int type, void* cb, void* user_data, uint64_t begin, uint64_t end) {
    uc_hook hh = 0;
    if (uc_hook_add(uc, &hh, type, cb, user_data, begin, end) != KARYO_UC_ERR_OK) return false;
    hooks.push_back(hh);
    return true;
  }

  void flush() const {
    if (uc && layout) flush_all_exec_tbs(uc, *layout);
  }

  ~ScopedQueryHooks() {
    if (!uc || hooks.empty()) return;
    for (uc_hook hh : hooks)
      uc_hook_del(uc, hh);
    flush();
  }
};

struct QueryCursorGuard {
  TtdSession::Impl& impl;
  uint64_t saved_step = 0;
  bool touched = false;
  explicit QueryCursorGuard(TtdSession::Impl& i) : impl(i), saved_step(i.current_step) {}
  ~QueryCursorGuard() {
    if (touched) {
      impl.current_step = saved_step;
      impl.replay_ready = false;
    }
  }
};

struct MemQueryHookCtx {
  Arch arch = Arch::X86_64;
  const std::vector<emu_detail::RegMapEntry>* rtable = nullptr;
  ttd_detail::TbDecodeCache* tb_cache = nullptr;
  ttd_detail::TbStepTracker tracker;
  VA q_lo = 0;
  VA q_hi = 0;
  uint64_t q_start_step = 0;
  uint64_t q_end_step = 0;
  uint64_t next_step = 0;
  uint64_t cur_insn_step = 0;
  VA cur_insn_pc = 0;
  size_t limit = 0;
  bool capture_regs = false;
  bool want_last_only = false;
  bool smc_fallback_active = false;
  bool stop_early = false;
  std::vector<TtdMemEvent>* events = nullptr;
};

void mem_query_block_cb(uc_engine* uc, uint64_t address, uint32_t size, void* user_data) {
  auto* ctx = static_cast<MemQueryHookCtx*>(user_data);
  if (ctx->stop_early || ctx->smc_fallback_active) return;
  const VA va = emu_detail::mask_va(ctx->arch, static_cast<VA>(address));
  ctx->tracker.commit_previous_open_block_on_transition(va);
  const auto& decoded = ctx->tb_cache->decode_or_get(uc, ctx->arch, va, size, false);
  ctx->tracker.open_borrowed(va, size, &decoded.insn_pcs);
}

void mem_query_smc_step_cb(uc_engine* /*uc*/, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<MemQueryHookCtx*>(user_data);
  if (ctx->stop_early) return;
  ctx->cur_insn_step = ctx->next_step++;
  ctx->cur_insn_pc = emu_detail::mask_va(ctx->arch, address);
}

template <bool IsWrite>
void mem_query_access_cb(uc_engine* uc, int /*type*/, uint64_t address, int size, int64_t value, void* user_data) {
  auto* ctx = static_cast<MemQueryHookCtx*>(user_data);
  if (ctx->stop_early) return;
  const VA cur_pc =
      ctx->smc_fallback_active ? ctx->cur_insn_pc : emu_detail::mask_va(ctx->arch, emu_detail::read_pc(uc, ctx->arch));
  const uint64_t step = ctx->smc_fallback_active ? ctx->cur_insn_step : ctx->tracker.peek_step_at(cur_pc);
  if (step < ctx->q_start_step || step >= ctx->q_end_step) return;
  const VA acc_lo = emu_detail::mask_va(ctx->arch, address);
  const uint32_t acc_sz = (size > 0) ? static_cast<uint32_t>(size) : 1u;
  if (clamped_end_incl(acc_lo, acc_sz, arch_max_va(ctx->arch)) < ctx->q_lo || acc_lo > ctx->q_hi) return;

  const uint64_t old_val = read_uc_le_u64(uc, acc_lo, acc_sz);
  uint64_t new_val = old_val;
  if constexpr (IsWrite) {
    if (size >= 8) {
      new_val = static_cast<uint64_t>(value);
    } else if (size > 0) {
      const uint64_t mask = (uint64_t{1} << (static_cast<unsigned>(size) * 8u)) - 1ULL;
      new_val = static_cast<uint64_t>(value) & mask;
    } else {
      new_val = 0;
    }
  }

  TtdMemEvent ev{step,
                 cur_pc,
                 acc_lo,
                 (size > 0) ? static_cast<uint32_t>(size) : 0u,
                 old_val,
                 new_val,
                 IsWrite,
                 false,
                 capture_regs_at_pc(uc, ctx->arch, *ctx->rtable, cur_pc, ctx->capture_regs)};
  if (append_query_event(*ctx->events, std::move(ev), ctx->want_last_only, ctx->limit)) {
    ctx->stop_early = true;
    uc_emu_stop(uc);
  }
}

struct PcQueryHookCtx {
  Arch arch = Arch::X86_64;
  const std::vector<emu_detail::RegMapEntry>* rtable = nullptr;
  ttd_detail::TbDecodeCache* tb_cache = nullptr;
  ttd_detail::TbStepTracker tracker;
  VA target_pc = 0;
  uint64_t q_start_step = 0;
  uint64_t q_end_step = 0;
  uint64_t next_step = 0;
  size_t limit = 0;
  bool capture_regs = false;
  bool want_last_only = false;
  bool smc_fallback_active = false;
  bool stop_early = false;
  std::vector<TtdPcEvent>* events = nullptr;
};

void pc_query_block_cb(uc_engine* uc, uint64_t address, uint32_t size, void* user_data) {
  auto* ctx = static_cast<PcQueryHookCtx*>(user_data);
  if (ctx->stop_early || ctx->smc_fallback_active) return;
  const VA va = emu_detail::mask_va(ctx->arch, static_cast<VA>(address));
  ctx->tracker.commit_previous_open_block_on_transition(va);
  const auto& decoded = ctx->tb_cache->decode_or_get(uc, ctx->arch, va, size, false);
  ctx->tracker.open_borrowed(va, size, &decoded.insn_pcs);
}

void pc_query_ranged_hit_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<PcQueryHookCtx*>(user_data);
  if (ctx->stop_early || ctx->smc_fallback_active) return;
  const VA cur_pc = emu_detail::mask_va(ctx->arch, address);
  if (cur_pc != ctx->target_pc) return;
  const uint64_t step = ctx->tracker.peek_step_at(cur_pc);
  if (step < ctx->q_start_step || step >= ctx->q_end_step) return;

  TtdPcEvent ev{step, cur_pc, capture_regs_at_pc(uc, ctx->arch, *ctx->rtable, cur_pc, ctx->capture_regs)};
  if (append_query_event(*ctx->events, std::move(ev), ctx->want_last_only, ctx->limit)) {
    ctx->stop_early = true;
    uc_emu_stop(uc);
  }
}

void pc_query_smc_step_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<PcQueryHookCtx*>(user_data);
  if (ctx->stop_early) return;
  const uint64_t step = ctx->next_step++;
  const VA cur_pc = emu_detail::mask_va(ctx->arch, address);
  if (cur_pc != ctx->target_pc || step < ctx->q_start_step || step >= ctx->q_end_step) return;

  TtdPcEvent ev{step, cur_pc, capture_regs_at_pc(uc, ctx->arch, *ctx->rtable, cur_pc, ctx->capture_regs)};
  if (append_query_event(*ctx->events, std::move(ev), ctx->want_last_only, ctx->limit)) {
    ctx->stop_early = true;
    uc_emu_stop(uc);
  }
}

uint64_t resolve_before_bound(const TtdSession::Impl& impl, std::optional<uint64_t> before_step) {
  if (before_step.has_value()) return std::min(*before_step, impl.total_steps);
  return (!impl.replay_ready && impl.current_step == 0) ? impl.total_steps : impl.current_step;
}

template <typename PrepareSegmentFn, typename OnReplayEventFn>
void run_interval_segments_locked(TtdSession::Impl& impl, uint64_t replay_end, bool& stop_early,
                                  PrepareSegmentFn&& prepare_segment, OnReplayEventFn&& on_replay_event) {
  std::string err;
  auto ev_it = std::lower_bound(impl.replay_events.begin(), impl.replay_events.end(), impl.current_step,
                                [](const ttd_detail::ReplayEvent& ev, uint64_t step) { return ev.step < step; });
  size_t ev_i = static_cast<size_t>(std::distance(impl.replay_events.begin(), ev_it));

  while (impl.current_step < replay_end && !stop_early) {
    bool stopped_by_event = false;
    while (ev_i < impl.replay_events.size() && impl.replay_events[ev_i].step == impl.current_step) {
      const auto& ev = impl.replay_events[ev_i];
      if (ev.step_advance > 0 && impl.current_step + ev.step_advance > replay_end) {
        stopped_by_event = true;
        break;
      }
      on_replay_event(ev);
      if (stop_early) break;
      if (!impl.apply_replay_event_locked(ev, err)) {
        stopped_by_event = true;
        break;
      }
      ++ev_i;
      if (ev.stops_execution || impl.current_step >= replay_end) {
        stopped_by_event = true;
        break;
      }
    }
    if (stopped_by_event || stop_early || impl.current_step >= replay_end) break;

    uint64_t next_stop = replay_end;
    if (ev_i < impl.replay_events.size() && impl.replay_events[ev_i].step < next_stop) {
      next_stop = impl.replay_events[ev_i].step;
    }
    const uint64_t run_steps = next_stop - impl.current_step;
    if (run_steps == 0) break;

    prepare_segment(impl.current_step);
    const VA start_pc = emu_detail::read_pc(impl.replay_uc.uc, impl.arch);
    const uc_err uerr = uc_emu_start(impl.replay_uc.uc, start_pc, impl.until_va, 0, static_cast<size_t>(run_steps));
    if (uerr != KARYO_UC_ERR_OK || stop_early) {
      prepare_segment(impl.current_step);
      break;
    }
    impl.current_step += run_steps;
    prepare_segment(impl.current_step);
  }
}

template <typename EventT, typename FilterFn, typename ReplayIntervalFn>
std::vector<EventT> scan_intervals_locked(TtdSession::Impl& impl, uint64_t q_start_step, uint64_t q_end_step,
                                          size_t limit, bool reverse_scan, bool want_last_only, FilterFn&& filter_fn,
                                          ReplayIntervalFn&& replay_fn) {
  std::vector<EventT> out;
  if (limit == 0 || q_start_step >= q_end_step || impl.checkpoints.empty() || impl.intervals.empty()) return out;

  QueryCursorGuard cursor_guard(impl);
  std::string err;
  const size_t n_iv = impl.intervals.size();
  for (size_t idx = 0; idx < n_iv; ++idx) {
    const auto& iv = impl.intervals[reverse_scan ? (n_iv - 1 - idx) : idx];
    if (reverse_scan) {
      if (iv.start_step >= q_end_step) continue;
      if (iv.end_step <= q_start_step) break;
    } else {
      if (iv.end_step <= q_start_step) continue;
      if (iv.start_step >= q_end_step) break;
    }
    if (!filter_fn(iv)) continue;

    cursor_guard.touched = true;
    if (!impl.restore_checkpoint(iv.start_ckpt_idx, err)) break;
    for (uint64_t pk : iv.written_pages) {
      impl.loaded_page_ver.erase(pk);
      impl.replay_tb_cache.invalidate_page_key(pk);
    }

    std::vector<EventT> iv_events;
    const size_t iv_limit = want_last_only ? std::numeric_limits<size_t>::max() : (limit - out.size());
    if (!replay_fn(iv, std::min(iv.end_step, q_end_step), iv_limit, iv_events)) break;

    if (want_last_only) {
      if (!iv_events.empty()) {
        out.push_back(std::move(iv_events.back()));
        return out;
      }
    } else {
      for (auto& e : iv_events) {
        out.push_back(std::move(e));
        if (out.size() >= limit) return out;
      }
    }
  }
  return out;
}

std::vector<TtdMemEvent> query_mem_locked(TtdSession::Impl& impl, VA va, size_t size, uint64_t q_start_step,
                                          uint64_t q_end_step, size_t limit, bool capture_regs, bool is_write,
                                          bool reverse_scan, bool want_last_only) {
  if (size == 0 || limit == 0 || q_start_step >= q_end_step || impl.checkpoints.empty() || impl.intervals.empty()) {
    return {};
  }
  std::string init_err;
  if (!impl.ensure_replay_engine(init_err)) return {};

  const VA q_lo = emu_detail::mask_va(impl.arch, va);
  const uint64_t max_addr = arch_max_va(impl.arch);
  const VA q_hi = clamped_end_incl(q_lo, size, max_addr);
  const VA hook_lo = (q_lo > kMaxMemAccessBytes) ? (q_lo - kMaxMemAccessBytes) : 0;
  const uint64_t p_lo_filter = page_key_of(hook_lo);
  const uint64_t p_hi = page_key_of(q_hi);

  // Hoist block + ranged memory hooks once across the entire query to avoid per-interval TB flushes
  // and eliminate per-instruction UC_HOOK_CODE overhead on normal (non-SMC) intervals.
  MemQueryHookCtx hctx;
  hctx.arch = impl.arch;
  hctx.rtable = &impl.replay_rtable;
  hctx.tb_cache = &impl.replay_tb_cache;
  hctx.q_lo = q_lo;
  hctx.q_hi = q_hi;
  hctx.q_start_step = q_start_step;
  hctx.q_end_step = q_end_step;
  hctx.capture_regs = capture_regs;
  hctx.want_last_only = want_last_only;

  ScopedQueryHooks hoisted{impl.replay_uc.uc, &impl.replay_layout, {}};
  const int hook_type = is_write ? KARYO_UC_HOOK_MEM_WRITE : KARYO_UC_HOOK_MEM_READ;
  void* mem_cb = is_write ? reinterpret_cast<void*>(&mem_query_access_cb<true>)
                          : reinterpret_cast<void*>(&mem_query_access_cb<false>);
  if (!hoisted.add(KARYO_UC_HOOK_BLOCK, reinterpret_cast<void*>(&mem_query_block_cb), &hctx, 1, 0) ||
      !hoisted.add(hook_type, mem_cb, &hctx, hook_lo, q_hi)) {
    return {};
  }
  hoisted.flush();

  return scan_intervals_locked<TtdMemEvent>(
      impl, q_start_step, q_end_step, limit, reverse_scan, want_last_only,
      [&](const ttd_detail::IntervalIndex& iv) {
        if (is_write) return interval_may_write_range(iv, impl.replay_events, impl.arch, p_lo_filter, p_hi, q_lo, q_hi);
        return !impl.index_reads || has_page_in_range(iv.read_pages, p_lo_filter, p_hi);
      },
      [&](const ttd_detail::IntervalIndex& iv, uint64_t replay_end, size_t iv_limit,
          std::vector<TtdMemEvent>& iv_events) {
        hctx.limit = iv_limit;
        hctx.stop_early = false;
        hctx.events = &iv_events;
        hctx.next_step = impl.current_step;
        hctx.cur_insn_step = impl.current_step;
        hctx.cur_insn_pc = emu_detail::read_pc(impl.replay_uc.uc, impl.arch);
        hctx.tracker.reset_segment(impl.current_step);

        const bool use_smc = interval_has_smc(iv);
        hctx.smc_fallback_active = use_smc;
        ScopedQueryHooks smc_guard{impl.replay_uc.uc, &impl.replay_layout, {}};
        if (use_smc) {
          if (!smc_guard.add(KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&mem_query_smc_step_cb), &hctx, 1, 0)) {
            return false;
          }
          smc_guard.flush();
        }

        run_interval_segments_locked(
            impl, replay_end, hctx.stop_early,
            [&](uint64_t seg_step) {
              hctx.next_step = seg_step;
              hctx.tracker.reset_segment(seg_step);
            },
            [&](const ttd_detail::ReplayEvent& ev) {
              if (!is_write || ev.step < q_start_step || ev.step >= q_end_step) return;
              for (const auto& mw : ev.mem_writes) {
                if (mw.new_bytes.empty()) continue;
                const VA mw_lo = emu_detail::mask_va(impl.arch, mw.va);
                const VA mw_hi = clamped_end_incl(mw_lo, mw.new_bytes.size(), max_addr);
                if (mw_hi < q_lo || mw_lo > q_hi) continue;
                const bool full_scalar = (mw.new_bytes.size() <= 8);
                const VA ev_addr = full_scalar ? mw_lo : std::max(mw_lo, q_lo);
                const uint64_t ov_end = full_scalar ? mw_hi : std::min(mw_hi, q_hi);
                const size_t slice_off = static_cast<size_t>(ev_addr - mw_lo);
                const uint64_t slice_len = (ov_end - ev_addr) + 1;
                const size_t le_len = static_cast<size_t>(std::min<uint64_t>(slice_len, 8));
                const VA ev_pc = emu_detail::mask_va(impl.arch, ev.pc);
                TtdMemEvent mev{
                    ev.step,
                    ev_pc,
                    ev_addr,
                    static_cast<uint32_t>(std::min<uint64_t>(slice_len, std::numeric_limits<uint32_t>::max())),
                    decode_le_u64(mw.old_bytes, slice_off, le_len),
                    decode_le_u64(mw.new_bytes, slice_off, le_len),
                    true,
                    true,
                    capture_regs_at_pc(impl.replay_uc.uc, impl.arch, impl.replay_rtable, ev_pc, capture_regs),
                };
                if (append_query_event(iv_events, std::move(mev), want_last_only, iv_limit)) {
                  hctx.stop_early = true;
                  return;
                }
              }
            });
        return true;
      });
}

std::vector<TtdPcEvent> query_pc_locked(TtdSession::Impl& impl, VA pc, uint64_t q_start_step, uint64_t q_end_step,
                                        size_t limit, bool capture_regs, bool reverse_scan, bool want_last_only) {
  if (limit == 0 || q_start_step >= q_end_step || impl.checkpoints.empty() || impl.intervals.empty()) return {};
  std::string init_err;
  if (!impl.ensure_replay_engine(init_err)) return {};

  const VA target_pc = emu_detail::mask_va(impl.arch, pc);

  PcQueryHookCtx hctx;
  hctx.arch = impl.arch;
  hctx.rtable = &impl.replay_rtable;
  hctx.tb_cache = &impl.replay_tb_cache;
  hctx.target_pc = target_pc;
  hctx.q_start_step = q_start_step;
  hctx.q_end_step = q_end_step;
  hctx.capture_regs = capture_regs;
  hctx.want_last_only = want_last_only;

  ScopedQueryHooks hoisted{impl.replay_uc.uc, &impl.replay_layout, {}};
  if (!hoisted.add(KARYO_UC_HOOK_BLOCK, reinterpret_cast<void*>(&pc_query_block_cb), &hctx, 1, 0) ||
      !hoisted.add(KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&pc_query_ranged_hit_cb), &hctx, target_pc, target_pc)) {
    return {};
  }
  hoisted.flush();

  return scan_intervals_locked<TtdPcEvent>(
      impl, q_start_step, q_end_step, limit, reverse_scan, want_last_only,
      [&](const ttd_detail::IntervalIndex& iv) { return interval_may_hit_pc(iv, impl.replay_events, target_pc); },
      [&](const ttd_detail::IntervalIndex& iv, uint64_t replay_end, size_t iv_limit,
          std::vector<TtdPcEvent>& iv_events) {
        hctx.limit = iv_limit;
        hctx.stop_early = false;
        hctx.events = &iv_events;
        hctx.next_step = impl.current_step;
        hctx.tracker.reset_segment(impl.current_step);

        const bool use_smc = interval_has_smc(iv);
        hctx.smc_fallback_active = use_smc;
        ScopedQueryHooks smc_guard{impl.replay_uc.uc, &impl.replay_layout, {}};
        if (use_smc) {
          if (!smc_guard.add(KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&pc_query_smc_step_cb), &hctx, 1, 0)) {
            return false;
          }
          smc_guard.flush();
        }

        run_interval_segments_locked(
            impl, replay_end, hctx.stop_early,
            [&](uint64_t seg_step) {
              hctx.next_step = seg_step;
              hctx.tracker.reset_segment(seg_step);
            },
            [&](const ttd_detail::ReplayEvent& ev) {
              // Record redirecting/nondet/exception/stopping events that bypass guest execution.
              // Fallthrough events still execute the guest instruction at `ev.pc`, recorded once by the code hook.
              if ((ev.step_advance > 0 || ev.stops_execution) && emu_detail::mask_va(impl.arch, ev.pc) == target_pc &&
                  ev.step >= q_start_step && ev.step < q_end_step) {
                TtdPcEvent pev{
                    ev.step, target_pc,
                    capture_regs_at_pc(impl.replay_uc.uc, impl.arch, impl.replay_rtable, target_pc, capture_regs)};
                if (append_query_event(iv_events, std::move(pev), want_last_only, iv_limit)) hctx.stop_early = true;
              }
            });
        return true;
      });
}

TtdStateSnapshot build_snapshot_locked(TtdSession::Impl& impl, std::optional<uint64_t> step,
                                       std::vector<MemProtectRange>* out_live_protects = nullptr,
                                       std::vector<uint8_t>* out_uc_ctx = nullptr) {
  const uint64_t target_step = step.value_or(impl.current_step);
  if (target_step > impl.total_steps) throw std::out_of_range("TtdSession::snapshot_at: step exceeds total_steps");
  std::string err;
  if (!impl.seek_locked(target_step, err)) throw std::runtime_error("TtdSession::snapshot_at failed: " + err);

  if (out_uc_ctx) {
    out_uc_ctx->clear();
    emu_detail::UcContextGuard ctx_guard;
    if (uc_context_alloc(impl.replay_uc.uc, &ctx_guard.ctx) == KARYO_UC_ERR_OK && ctx_guard.ctx &&
        uc_context_save(impl.replay_uc.uc, ctx_guard.ctx) == KARYO_UC_ERR_OK) {
      const size_t ctx_sz = uc_context_size(impl.replay_uc.uc);
      out_uc_ctx->resize(ctx_sz);
      if (ctx_sz > 0) std::memcpy(out_uc_ctx->data(), ctx_guard.ctx, ctx_sz);
    }
  }

  TtdStateSnapshot snap;
  snap.arch = impl.arch;
  snap.step = target_step;
  snap.entry_pc = emu_detail::read_pc(impl.replay_uc.uc, impl.arch);
  snap.regs = emu_detail::read_all_gprs(impl.replay_uc.uc, impl.arch, impl.replay_rtable);
  snap.memory = OverlayMap{};
  snap.cpuid = impl.cpuid;

  if (out_live_protects) {
    out_live_protects->clear();
    out_live_protects->reserve(impl.replay_layout.size());
  }
  for (const auto& reg : impl.replay_layout) {
    if (reg.size == 0) continue;
    std::vector<uint8_t> data(reg.size, 0);
    if (uc_mem_read(impl.replay_uc.uc, reg.base, data.data(), reg.size) != KARYO_UC_ERR_OK) continue;
    const bool is_ro_or_rx =
        ((reg.perms & KARYO_UC_PROT_WRITE) == 0) && ((reg.perms & (KARYO_UC_PROT_READ | KARYO_UC_PROT_EXEC)) != 0);
    snap.memory.add_region(reg.base, std::move(data),
                           is_ro_or_rx ? MemoryMutability::Constant : MemoryMutability::Mutable, "ttd_snapshot");
    if (out_live_protects) {
      out_live_protects->push_back(MemProtectRange{reg.base, reg.size, emu_detail::uc_prot_to_mem_perm(reg.perms)});
    }
  }
  // Preserve explicit Volatile annotations from base_overlay only for ranges still mapped at target_step.
  for (const auto& r : impl.base_overlay.regions()) {
    if (r.mutability == MemoryMutability::Volatile && !r.data.empty() && snap.memory.is_mapped(r.va, r.data.size())) {
      snap.memory.mark_volatile_range(r.va, r.data.size(), r.label);
    }
  }
  for (const auto& hit : impl.bp_hits) {
    if (hit.step <= target_step) snap.bp_hits.push_back(hit);
  }
  return snap;
}

}  // namespace

// ---------------------------------------------------------------------------
// TtdSession::Impl replay engine helpers
// ---------------------------------------------------------------------------

bool TtdSession::Impl::ensure_replay_engine(std::string& out_err) {
  if (replay_uc.uc) return true;
  const unsigned int mode = (arch == Arch::X86_64) ? KARYO_UC_MODE_64 : KARYO_UC_MODE_32;
  if (uc_err err = uc_open(KARYO_UC_ARCH_X86, mode, &replay_uc.uc); err != KARYO_UC_ERR_OK || !replay_uc.uc) {
    out_err = std::string("TTD replay uc_open failed: ") + uc_strerror(err);
    replay_uc.uc = nullptr;
    return false;
  }
  if (uc_err err = uc_ctl(replay_uc.uc, KARYO_UC_CTL_SET_CPU_MODEL, KARYO_UC_CPU_X86_HASWELL); err != KARYO_UC_ERR_OK) {
    out_err = std::string("TTD replay uc_ctl(SET_CPU_MODEL) failed: ") + uc_strerror(err);
    uc_close(replay_uc.uc);
    replay_uc.uc = nullptr;
    return false;
  }
  replay_rtable = emu_detail::build_reg_table(arch);
  replay_tb_cache.init(arch);
  replay_tb_cache.clear();
  {
    uc_hook hh_tf = 0;
    if (uc_err err = uc_hook_add(replay_uc.uc, &hh_tf, KARYO_UC_HOOK_INTR, reinterpret_cast<void*>(&replay_tf_intr_cb),
                                 this, 1, 0);
        err != KARYO_UC_ERR_OK) {
      out_err = std::string("TTD replay intr hook failed: ") + uc_strerror(err);
      uc_close(replay_uc.uc);
      replay_uc.uc = nullptr;
      return false;
    }
  }
  if (!cpuid.empty()) {
    uc_hook hh = 0;
    if (uc_err err = uc_hook_add(replay_uc.uc, &hh, KARYO_UC_HOOK_INSN, reinterpret_cast<void*>(&replay_cpuid_hook_cb),
                                 this, 1, 0, KARYO_UC_X86_INS_CPUID);
        err != KARYO_UC_ERR_OK) {
      out_err = std::string("TTD replay cpuid hook failed: ") + uc_strerror(err);
      uc_close(replay_uc.uc);
      replay_uc.uc = nullptr;
      return false;
    }
  }
  replay_layout.clear();
  loaded_page_ver.clear();
  return true;
}

const ttd_detail::StoredPage* TtdSession::Impl::find_page_version(uint64_t page_key, uint32_t ckpt_idx) const {
  auto it = page_versions.find(page_key);
  if (it == page_versions.end() || it->second.empty()) return nullptr;
  const auto& versions = it->second;
  auto ub = std::upper_bound(versions.begin(), versions.end(), ckpt_idx,
                             [](uint32_t target, const ttd_detail::StoredPage& sp) { return target < sp.ckpt_idx; });
  return (ub == versions.begin()) ? nullptr : &(*std::prev(ub));
}

bool TtdSession::Impl::apply_layout_locked(const std::vector<ttd_detail::MemRegionDesc>& target_layout,
                                           std::string& out_err) {
  std::vector<ttd_detail::MemRegionDesc> tgt;
  tgt.reserve(target_layout.size());
  for (const auto& r : target_layout) {
    if (r.size > 0) tgt.push_back(r);
  }
  std::sort(tgt.begin(), tgt.end(),
            [](const ttd_detail::MemRegionDesc& a, const ttd_detail::MemRegionDesc& b) { return a.base < b.base; });

  if (replay_layout.size() == tgt.size() &&
      std::equal(replay_layout.begin(), replay_layout.end(), tgt.begin(),
                 [](const ttd_detail::MemRegionDesc& a, const ttd_detail::MemRegionDesc& b) {
                   return a.base == b.base && a.size == b.size && a.perms == b.perms;
                 })) {
    return true;
  }

  const auto& cur = replay_layout;
  std::vector<uint64_t> coords;
  coords.reserve((cur.size() + tgt.size()) * 2);
  for (const auto& r : cur) {
    coords.push_back(r.base);
    coords.push_back(r.base + r.size);
  }
  for (const auto& r : tgt) {
    coords.push_back(r.base);
    coords.push_back(r.base + r.size);
  }
  std::sort(coords.begin(), coords.end());
  coords.erase(std::unique(coords.begin(), coords.end()), coords.end());

  std::vector<std::pair<uint64_t, uint64_t>> unmaps;
  std::vector<ttd_detail::MemRegionDesc> maps;
  std::vector<ttd_detail::MemRegionDesc> prots;
  auto push_coalesced = [](std::vector<ttd_detail::MemRegionDesc>& vec, uint64_t a, uint64_t b, uint32_t perms) {
    if (!vec.empty() && vec.back().base + vec.back().size == a && vec.back().perms == perms) {
      vec.back().size += static_cast<size_t>(b - a);
    } else {
      vec.push_back(ttd_detail::MemRegionDesc{a, static_cast<size_t>(b - a), perms});
    }
  };

  size_t ci = 0;
  size_t ti = 0;
  for (size_t k = 0; k + 1 < coords.size(); ++k) {
    const uint64_t a = coords[k];
    const uint64_t b = coords[k + 1];
    if (b <= a) continue;
    while (ci < cur.size() && cur[ci].base + cur[ci].size <= a)
      ++ci;
    while (ti < tgt.size() && tgt[ti].base + tgt[ti].size <= a)
      ++ti;
    const bool in_cur = (ci < cur.size() && cur[ci].base <= a && b <= cur[ci].base + cur[ci].size);
    const bool in_tgt = (ti < tgt.size() && tgt[ti].base <= a && b <= tgt[ti].base + tgt[ti].size);
    if (in_cur && !in_tgt) {
      if (!unmaps.empty() && unmaps.back().second == a) {
        unmaps.back().second = b;
      } else {
        unmaps.emplace_back(a, b);
      }
    } else if (!in_cur && in_tgt) {
      push_coalesced(maps, a, b, tgt[ti].perms);
    } else if (in_cur && in_tgt && cur[ci].perms != tgt[ti].perms) {
      push_coalesced(prots, a, b, tgt[ti].perms);
    }
  }

  auto fail = [&](uc_err err, const char* label) {
    sync_layout_from_uc(replay_uc.uc, replay_layout);
    loaded_page_ver.clear();
    replay_ready = false;
    out_err = std::string("TTD replay ") + label + " failed: " + uc_strerror(err);
    return false;
  };
  for (const auto& [lo, hi] : unmaps) {
    const size_t sz = static_cast<size_t>(hi - lo);
    if (uc_err err = uc_mem_unmap(replay_uc.uc, lo, sz); err != KARYO_UC_ERR_OK) return fail(err, "uc_mem_unmap");
    invalidate_tb_range(replay_uc.uc, replay_tb_cache, lo, sz);
    erase_loaded_pages_in_range(loaded_page_ver, lo, sz);
  }
  for (const auto& m : maps) {
    if (uc_err err = uc_mem_map(replay_uc.uc, m.base, m.size, m.perms); err != KARYO_UC_ERR_OK) {
      return fail(err, "uc_mem_map");
    }
    erase_loaded_pages_in_range(loaded_page_ver, m.base, m.size);
  }
  for (const auto& p : prots) {
    if (uc_err err = uc_mem_protect(replay_uc.uc, p.base, p.size, p.perms); err != KARYO_UC_ERR_OK) {
      return fail(err, "uc_mem_protect");
    }
    invalidate_tb_range(replay_uc.uc, replay_tb_cache, p.base, p.size);
  }
  replay_layout = std::move(tgt);
  return true;
}

bool TtdSession::Impl::restore_checkpoint(uint32_t ckpt_idx, std::string& out_err) {
  if (ckpt_idx >= checkpoints.size()) {
    out_err = "TTD checkpoint index out of range";
    return false;
  }
  if (!ensure_replay_engine(out_err)) return false;
  const auto& ckpt = checkpoints[ckpt_idx];
  if (!apply_layout_locked(ckpt.layout, out_err)) return false;

  static const std::array<uint8_t, ttd_detail::kPageSize> kZeroPage{};
  std::array<uint8_t, ttd_detail::kPageSize> decoded_buf{};
  for (const auto& reg : replay_layout) {
    for (size_t off = 0; off < reg.size; off += ttd_detail::kPageSize) {
      const VA page_va = reg.base + off;
      const uint64_t pk = page_key_of(page_va);
      const ttd_detail::StoredPage* sp = find_page_version(pk, ckpt_idx);
      if (!sp) {
        loaded_page_ver.erase(pk);
        if (uc_err werr = uc_mem_write(replay_uc.uc, page_va, kZeroPage.data(), ttd_detail::kPageSize);
            werr != KARYO_UC_ERR_OK) {
          replay_ready = false;
          out_err = std::string("TTD replay zero-page write failed: ") + uc_strerror(werr);
          return false;
        }
        invalidate_tb_range(replay_uc.uc, replay_tb_cache, page_va, ttd_detail::kPageSize);
        continue;
      }
      if (auto it = loaded_page_ver.find(pk); it != loaded_page_ver.end() && it->second == sp->ckpt_idx) continue;
      if (!ttd_detail::decode_page(*sp, decoded_buf)) {
        replay_ready = false;
        out_err = "TTD replay failed to decode checkpoint page";
        return false;
      }
      if (uc_err werr = uc_mem_write(replay_uc.uc, page_va, decoded_buf.data(), ttd_detail::kPageSize);
          werr != KARYO_UC_ERR_OK) {
        replay_ready = false;
        out_err = std::string("TTD replay uc_mem_write failed: ") + uc_strerror(werr);
        return false;
      }
      invalidate_tb_range(replay_uc.uc, replay_tb_cache, page_va, ttd_detail::kPageSize);
      loaded_page_ver[pk] = sp->ckpt_idx;
    }
  }

  const size_t expected_ctx_sz = uc_context_size(replay_uc.uc);
  if (ckpt.uc_ctx_bytes.size() != expected_ctx_sz) {
    replay_ready = false;
    out_err = "TTD checkpoint context size mismatch";
    return false;
  }
  emu_detail::UcContextGuard ctx_guard;
  if (uc_err cerr = uc_context_alloc(replay_uc.uc, &ctx_guard.ctx); cerr != KARYO_UC_ERR_OK || !ctx_guard.ctx) {
    replay_ready = false;
    out_err = std::string("TTD replay uc_context_alloc failed: ") + uc_strerror(cerr);
    return false;
  }
  std::memcpy(ctx_guard.ctx, ckpt.uc_ctx_bytes.data(), expected_ctx_sz);
  if (uc_err cerr = uc_context_restore(replay_uc.uc, ctx_guard.ctx); cerr != KARYO_UC_ERR_OK) {
    replay_ready = false;
    out_err = std::string("TTD replay uc_context_restore failed: ") + uc_strerror(cerr);
    return false;
  }
  current_step = ckpt.step;
  replay_ready = true;
  return true;
}

bool TtdSession::Impl::apply_replay_event_locked(const ttd_detail::ReplayEvent& ev, std::string& out_err) {
  bool had_mem_op = false;
  for (const auto& op : ev.mem_ops) {
    if (op.size == 0) continue;
    had_mem_op = true;
    const VA op_va = emu_detail::mask_va(arch, op.va);
    uc_err err = KARYO_UC_ERR_OK;
    switch (op.kind) {
      case ttd_detail::ReplayMemMapOp::Kind::Map:
        err = uc_mem_map(replay_uc.uc, op_va, op.size, op.perms);
        if (err == KARYO_UC_ERR_OK) erase_loaded_pages_in_range(loaded_page_ver, op_va, op.size);
        break;
      case ttd_detail::ReplayMemMapOp::Kind::Unmap:
        err = uc_mem_unmap(replay_uc.uc, op_va, op.size);
        if (err == KARYO_UC_ERR_OK) {
          invalidate_tb_range(replay_uc.uc, replay_tb_cache, op_va, op.size);
          erase_loaded_pages_in_range(loaded_page_ver, op_va, op.size);
        }
        break;
      case ttd_detail::ReplayMemMapOp::Kind::Protect:
        err = uc_mem_protect(replay_uc.uc, op_va, op.size, op.perms);
        if (err == KARYO_UC_ERR_OK) invalidate_tb_range(replay_uc.uc, replay_tb_cache, op_va, op.size);
        break;
    }
    if (err != KARYO_UC_ERR_OK) {
      sync_layout_from_uc(replay_uc.uc, replay_layout);
      loaded_page_ver.clear();
      out_err = std::string("TTD replay mem_op failed: ") + uc_strerror(err);
      return false;
    }
  }
  if (had_mem_op) sync_layout_from_uc(replay_uc.uc, replay_layout);

  for (const auto& mw : ev.mem_writes) {
    if (mw.new_bytes.empty()) continue;
    const VA wva = emu_detail::mask_va(arch, mw.va);
    if (uc_err werr = uc_mem_write(replay_uc.uc, wva, mw.new_bytes.data(), mw.new_bytes.size());
        werr != KARYO_UC_ERR_OK) {
      out_err = std::string("TTD replay mem_write failed: ") + uc_strerror(werr);
      return false;
    }
    invalidate_tb_range(replay_uc.uc, replay_tb_cache, wva, mw.new_bytes.size());
    erase_loaded_pages_in_range(loaded_page_ver, wva, mw.new_bytes.size());
  }

  for (const auto& [reg_name, reg_val] : ev.reg_writes) {
    if (!emu_detail::write_reg_by_name(replay_uc.uc, arch, replay_rtable, reg_name, reg_val, &out_err)) return false;
  }
  if (ev.has_next_pc && !emu_detail::write_pc(replay_uc.uc, arch, ev.next_pc, &out_err)) return false;
  current_step += ev.step_advance;
  return true;
}

bool TtdSession::Impl::seek_locked(uint64_t target_step, std::string& out_err) {
  if (target_step > total_steps) {
    out_err = "TTD seek target exceeds total_steps";
    return false;
  }
  if (replay_ready && target_step == current_step) return true;
  if (checkpoints.empty()) {
    out_err = "TTD session has no checkpoints";
    return false;
  }

  auto ckpt_ub = std::upper_bound(checkpoints.begin(), checkpoints.end(), target_step,
                                  [](uint64_t step, const ttd_detail::TtdCheckpoint& c) { return step < c.step; });
  if (ckpt_ub == checkpoints.begin()) {
    out_err = "TTD seek found no checkpoint at or before target step";
    return false;
  }
  const uint32_t best_ckpt_idx = static_cast<uint32_t>(std::distance(checkpoints.begin(), std::prev(ckpt_ub)));
  const uint64_t best_ckpt_step = checkpoints[best_ckpt_idx].step;
  if (!replay_ready || target_step < current_step || best_ckpt_step > current_step) {
    if (!restore_checkpoint(best_ckpt_idx, out_err)) return false;
  }

  auto ev_it = std::lower_bound(replay_events.begin(), replay_events.end(), current_step,
                                [](const ttd_detail::ReplayEvent& ev, uint64_t step) { return ev.step < step; });
  size_t ev_i = static_cast<size_t>(std::distance(replay_events.begin(), ev_it));

  while (current_step < target_step) {
    bool stopped = false;
    while (ev_i < replay_events.size() && replay_events[ev_i].step == current_step) {
      const auto& ev = replay_events[ev_i];
      if (ev.step_advance > 0 && current_step + ev.step_advance > target_step) {
        stopped = true;
        break;
      }
      if (!apply_replay_event_locked(ev, out_err)) {
        replay_ready = false;
        return false;
      }
      ++ev_i;
      if (ev.stops_execution || current_step >= target_step) {
        stopped = true;
        break;
      }
    }
    if (stopped || current_step >= target_step) break;

    uint64_t next_stop = target_step;
    if (ev_i < replay_events.size() && replay_events[ev_i].step < next_stop) next_stop = replay_events[ev_i].step;
    const uint64_t run_steps = next_stop - current_step;
    if (run_steps == 0) break;

    invalidate_written_pages_for_span(intervals, loaded_page_ver, replay_tb_cache, current_step, next_stop);
    const VA start_pc = emu_detail::read_pc(replay_uc.uc, arch);
    tf_intr_fired = false;
    if (uc_err uerr = uc_emu_start(replay_uc.uc, start_pc, until_va, 0, static_cast<size_t>(run_steps));
        uerr != KARYO_UC_ERR_OK) {
      replay_ready = false;
      out_err = std::string("TTD replay uc_emu_start failed: ") + uc_strerror(uerr);
      return false;
    }
    if (tf_intr_fired) {
      const bool expected_at_end = (ev_i < replay_events.size() && replay_events[ev_i].step == next_stop) ||
                                   (next_stop == total_steps && stop_reason == "fault");
      if (!expected_at_end) {
        replay_ready = false;
        out_err = "TTD replay stopped early on unlogged TF single-step interrupt";
        return false;
      }
    }
    current_step += run_steps;
  }

  // Apply any terminal zero-step stopping event logged right at `target_step == total_steps`.
  if (current_step == target_step && target_step == total_steps) {
    while (ev_i < replay_events.size() && replay_events[ev_i].step == current_step) {
      const auto& ev = replay_events[ev_i++];
      if (ev.step_advance == 0 && ev.stops_execution) {
        if (!apply_replay_event_locked(ev, out_err)) {
          replay_ready = false;
          return false;
        }
        break;
      }
    }
  }
  replay_ready = true;
  return true;
}

// ---------------------------------------------------------------------------
// TtdSession construction, destruction, and metadata accessors
// ---------------------------------------------------------------------------

TtdSession::TtdSession(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
TtdSession::~TtdSession() = default;

Arch TtdSession::arch() const {
  return impl_->arch;
}
VA TtdSession::entry_pc() const {
  return impl_->entry_pc;
}
VA TtdSession::final_pc() const {
  return impl_->final_pc;
}
uint64_t TtdSession::total_steps() const {
  return impl_->total_steps;
}
size_t TtdSession::checkpoint_count() const {
  return impl_->checkpoints.size();
}
size_t TtdSession::checkpoint_bytes() const {
  return impl_->checkpoint_bytes;
}
bool TtdSession::halted_cleanly() const {
  return impl_->halted_cleanly;
}
bool TtdSession::hit_insn_limit() const {
  return impl_->hit_insn_limit;
}
bool TtdSession::halted_at_noreturn() const {
  return impl_->halted_at_noreturn;
}
const std::string& TtdSession::stop_reason() const {
  return impl_->stop_reason;
}
const std::string& TtdSession::error() const {
  return impl_->error;
}
std::optional<uint32_t> TtdSession::exit_code() const {
  return impl_->exit_code;
}
const std::vector<uint8_t>& TtdSession::stdout_bytes() const {
  return impl_->stdout_bytes;
}
const std::vector<uint8_t>& TtdSession::stderr_bytes() const {
  return impl_->stderr_bytes;
}
const std::vector<Win32CallEvent>& TtdSession::api_calls() const {
  return impl_->api_calls;
}
const std::vector<Win32ExceptionEvent>& TtdSession::exceptions() const {
  return impl_->exceptions;
}
const std::vector<BreakpointHit>& TtdSession::bp_hits() const {
  return impl_->bp_hits;
}

uint64_t TtdSession::current_step() const {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  return impl_->current_step;
}

// ---------------------------------------------------------------------------
// Cursor navigation, state inspection, snapshots, and scanning
// ---------------------------------------------------------------------------

bool TtdSession::seek(uint64_t step) {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  std::string err;
  return impl_->seek_locked(step, err);
}

bool TtdSession::step_forward(uint64_t n) {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  if (impl_->current_step > impl_->total_steps || n > impl_->total_steps - impl_->current_step) return false;
  std::string err;
  return impl_->seek_locked(impl_->current_step + n, err);
}

bool TtdSession::step_back(uint64_t n) {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  if (n > impl_->current_step) return false;
  std::string err;
  return impl_->seek_locked(impl_->current_step - n, err);
}

std::map<std::string, uint64_t> TtdSession::regs() {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  std::string err;
  if (!impl_->replay_ready && !impl_->seek_locked(impl_->current_step, err)) return {};
  return emu_detail::read_all_gprs(impl_->replay_uc.uc, impl_->arch, impl_->replay_rtable);
}

std::map<std::string, uint64_t> TtdSession::regs_at(uint64_t step) {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  std::string err;
  if (!impl_->seek_locked(step, err)) return {};
  return emu_detail::read_all_gprs(impl_->replay_uc.uc, impl_->arch, impl_->replay_rtable);
}

std::optional<std::vector<uint8_t>> TtdSession::read_mem(VA va, size_t size, std::optional<uint64_t> step) {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  std::string err;
  if (!impl_->seek_locked(step.value_or(impl_->current_step), err)) return std::nullopt;
  if (size == 0) return std::vector<uint8_t>{};
  std::vector<uint8_t> buf(size, 0);
  if (uc_mem_read(impl_->replay_uc.uc, emu_detail::mask_va(impl_->arch, va), buf.data(), size) != KARYO_UC_ERR_OK) {
    return std::nullopt;
  }
  return buf;
}

TtdStateSnapshot TtdSession::snapshot_at(std::optional<uint64_t> step) {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  return build_snapshot_locked(*impl_, step);
}

std::vector<VA> TtdSession::find_bytes(const std::vector<uint8_t>& pattern, std::optional<uint64_t> step,
                                       std::optional<VA> start_va, std::optional<VA> end_va, size_t max_hits) {
  std::vector<VA> hits;
  if (pattern.empty() || max_hits == 0) return hits;
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  const uint64_t target_step = step.value_or(impl_->current_step);
  if (target_step > impl_->total_steps) throw std::out_of_range("TtdSession::find_bytes: step exceeds total_steps");
  std::string err;
  if (!impl_->seek_locked(target_step, err)) throw std::runtime_error("TtdSession::find_bytes failed: " + err);

  const VA lo_bound = start_va.value_or(0);
  const VA hi_bound = end_va.value_or(std::numeric_limits<VA>::max());
  if (lo_bound >= hi_bound) return hits;

  // Scan contiguous runs of intersecting mapped regions directly from Unicorn without cloning the full image.
  const auto& layout = impl_->replay_layout;
  size_t i = 0;
  while (i < layout.size() && hits.size() < max_hits) {
    if (layout[i].size == 0) {
      ++i;
      continue;
    }
    const VA run_start = layout[i].base;
    VA run_end = run_start + layout[i].size;
    size_t j = i + 1;
    while (j < layout.size() && layout[j].base == run_end) {
      run_end += layout[j].size;
      ++j;
    }
    i = j;

    const VA scan_lo = std::max(run_start, lo_bound);
    const VA scan_hi = std::min(run_end, hi_bound);
    if (scan_hi <= scan_lo || (scan_hi - scan_lo) < pattern.size()) continue;

    constexpr size_t kChunkBytes = 256 * 1024;
    const size_t overlap = pattern.size() - 1;
    std::vector<uint8_t> buf;
    for (VA cur = scan_lo; cur < scan_hi && hits.size() < max_hits;) {
      const size_t chunk = static_cast<size_t>(std::min<uint64_t>(scan_hi - cur, kChunkBytes + overlap));
      buf.resize(chunk);
      if (uc_mem_read(impl_->replay_uc.uc, cur, buf.data(), chunk) != KARYO_UC_ERR_OK) break;
      const size_t search_end = (cur + chunk < scan_hi) ? (chunk - overlap) : chunk;
      size_t pos = 0;
      while (pos + pattern.size() <= chunk && hits.size() < max_hits) {
        auto it =
            std::search(buf.begin() + static_cast<std::ptrdiff_t>(pos), buf.end(), pattern.begin(), pattern.end());
        if (it == buf.end()) break;
        const size_t off = static_cast<size_t>(it - buf.begin());
        if (off >= search_end) break;
        hits.push_back(cur + off);
        pos = off + 1;
      }
      if (cur + chunk >= scan_hi) break;
      cur += search_end;
    }
  }
  return hits;
}

std::vector<VA> TtdSession::find_pattern(const std::string& pattern, std::optional<uint64_t> step,
                                         std::optional<VA> start_va, std::optional<VA> end_va, size_t max_hits) {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  const uint64_t target_step = step.value_or(impl_->current_step);
  if (target_step > impl_->total_steps) throw std::out_of_range("TtdSession::find_pattern: step exceeds total_steps");
  std::string err;
  if (!impl_->seek_locked(target_step, err)) throw std::runtime_error("TtdSession::find_pattern failed: " + err);

  const VA lo_bound = start_va.value_or(0);
  const VA hi_bound = end_va.value_or(std::numeric_limits<VA>::max());
  OverlayMap clipped;
  if (lo_bound < hi_bound) {
    for (const auto& reg : impl_->replay_layout) {
      if (reg.size == 0) continue;
      const VA scan_lo = std::max(reg.base, lo_bound);
      const VA scan_hi = std::min(reg.base + reg.size, hi_bound);
      if (scan_hi <= scan_lo) continue;
      std::vector<uint8_t> data(static_cast<size_t>(scan_hi - scan_lo), 0);
      if (uc_mem_read(impl_->replay_uc.uc, scan_lo, data.data(), data.size()) == KARYO_UC_ERR_OK) {
        clipped.add_region(scan_lo, std::move(data), MemoryMutability::Mutable, "ttd_scan");
      }
    }
  }
  return clipped.find_pattern(pattern, start_va, end_va, max_hits);
}

// ---------------------------------------------------------------------------
// Indexed reverse & forward memory and PC queries
// ---------------------------------------------------------------------------

std::vector<TtdMemEvent> TtdSession::write_history(VA va, size_t size, uint64_t start_step,
                                                   std::optional<uint64_t> end_step, size_t limit, bool capture_regs) {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  return query_mem_locked(*impl_, va, size, start_step,
                          std::min(end_step.value_or(impl_->total_steps), impl_->total_steps), limit, capture_regs,
                          true, false, false);
}

std::optional<TtdMemEvent> TtdSession::last_write(VA va, size_t size, std::optional<uint64_t> before_step,
                                                  bool capture_regs) {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  return first_or_nullopt(query_mem_locked(*impl_, va, size, 0, resolve_before_bound(*impl_, before_step), 1,
                                           capture_regs, true, true, true));
}

std::optional<TtdMemEvent> TtdSession::next_write(VA va, size_t size, std::optional<uint64_t> after_step,
                                                  bool capture_regs) {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  const uint64_t after = after_step.value_or(impl_->current_step);
  if (after >= impl_->total_steps) return std::nullopt;
  return first_or_nullopt(
      query_mem_locked(*impl_, va, size, after + 1, impl_->total_steps, 1, capture_regs, true, false, false));
}

std::vector<TtdMemEvent> TtdSession::read_history(VA va, size_t size, uint64_t start_step,
                                                  std::optional<uint64_t> end_step, size_t limit, bool capture_regs) {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  return query_mem_locked(*impl_, va, size, start_step,
                          std::min(end_step.value_or(impl_->total_steps), impl_->total_steps), limit, capture_regs,
                          false, false, false);
}

std::optional<TtdMemEvent> TtdSession::last_read(VA va, size_t size, std::optional<uint64_t> before_step,
                                                 bool capture_regs) {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  return first_or_nullopt(query_mem_locked(*impl_, va, size, 0, resolve_before_bound(*impl_, before_step), 1,
                                           capture_regs, false, true, true));
}

std::optional<TtdMemEvent> TtdSession::next_read(VA va, size_t size, std::optional<uint64_t> after_step,
                                                 bool capture_regs) {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  const uint64_t after = after_step.value_or(impl_->current_step);
  if (after >= impl_->total_steps) return std::nullopt;
  return first_or_nullopt(
      query_mem_locked(*impl_, va, size, after + 1, impl_->total_steps, 1, capture_regs, false, false, false));
}

std::vector<TtdPcEvent> TtdSession::pc_hits(VA pc, uint64_t start_step, std::optional<uint64_t> end_step, size_t limit,
                                            bool capture_regs) {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  return query_pc_locked(*impl_, pc, start_step, std::min(end_step.value_or(impl_->total_steps), impl_->total_steps),
                         limit, capture_regs, false, false);
}

std::optional<TtdPcEvent> TtdSession::prev_hit(VA pc, std::optional<uint64_t> before_step, bool capture_regs) {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  return first_or_nullopt(
      query_pc_locked(*impl_, pc, 0, resolve_before_bound(*impl_, before_step), 1, capture_regs, true, true));
}

std::optional<TtdPcEvent> TtdSession::next_hit(VA pc, std::optional<uint64_t> after_step, bool capture_regs) {
  std::lock_guard<std::mutex> lk(impl_->replay_mu);
  const uint64_t after = after_step.value_or(impl_->current_step);
  if (after >= impl_->total_steps) return std::nullopt;
  return first_or_nullopt(query_pc_locked(*impl_, pc, after + 1, impl_->total_steps, 1, capture_regs, false, false));
}

// ---------------------------------------------------------------------------
// API call log, replay hook summary, and execution forking
// ---------------------------------------------------------------------------

std::vector<Win32CallEvent> TtdSession::calls(const std::string& api_name, uint64_t start_step,
                                              std::optional<uint64_t> end_step) const {
  std::vector<Win32CallEvent> out;
  const std::string needle = emu_detail::to_lower_str(api_name);
  const bool has_bang = (needle.find('!') != std::string::npos);
  for (const auto& ev : impl_->api_calls) {
    if (ev.step < start_step) continue;
    if (end_step.has_value() && ev.step >= *end_step) continue;
    if (!needle.empty()) {
      const bool match = (emu_detail::to_lower_str(ev.name) == needle) ||
                         (has_bang && emu_detail::to_lower_str(ev.dll + "!" + ev.name) == needle);
      if (!match) continue;
    }
    out.push_back(ev);
  }
  return out;
}

std::vector<TtdReplayHookSummary> TtdSession::replay_events_in_range(uint64_t start_step, uint64_t end_step) const {
  std::vector<TtdReplayHookSummary> out;
  if (start_step >= end_step) return out;
  auto it = std::lower_bound(impl_->replay_events.begin(), impl_->replay_events.end(), start_step,
                             [](const ttd_detail::ReplayEvent& ev, uint64_t step) { return ev.step < step; });
  for (; it != impl_->replay_events.end() && it->step < end_step; ++it) {
    const auto& ev = *it;
    TtdReplayHookSummary summary;
    summary.step = ev.step;
    summary.pc = ev.pc;
    summary.next_pc = ev.has_next_pc ? ev.next_pc : ev.pc;
    summary.step_advance = ev.step_advance;
    summary.is_exception = ev.is_exception;
    summary.is_redirect = ev.has_next_pc && !ev.is_exception && !ev.is_nondet_insn;
    summary.is_nondet_insn = ev.is_nondet_insn;
    summary.label = ev.label;
    for (const auto& [rname, rval] : ev.reg_writes)
      summary.reg_writes[rname] = rval;
    summary.mem_writes.reserve(ev.mem_writes.size());
    for (const auto& mw : ev.mem_writes)
      summary.mem_writes.emplace_back(mw.va, mw.new_bytes);
    out.push_back(std::move(summary));
  }
  return out;
}

std::shared_ptr<TtdSession> TtdSession::create_from_impl(std::unique_ptr<Impl> impl) {
  return std::shared_ptr<TtdSession>(new TtdSession(std::move(impl)));
}

const std::vector<PcHookSpec>& TtdSession::recorded_pc_hooks() const {
  return impl_->record_opts.emu.pc_hooks;
}

void TtdSession::clear_recorded_pc_hooks() {
  impl_->record_opts.emu.pc_hooks.clear();
}

std::shared_ptr<TtdSession> TtdSession::fork_at(std::optional<uint64_t> step, const TtdForkOptions& opts) {
  std::vector<MemProtectRange> live_protects;
  std::vector<uint8_t> fork_uc_ctx;
  TtdStateSnapshot snap;
  {
    std::lock_guard<std::mutex> lk(impl_->replay_mu);
    snap = build_snapshot_locked(*impl_, step, &live_protects, &fork_uc_ctx);
  }
  for (const auto& [rname, rval] : opts.reg_overrides) {
    const std::string low = emu_detail::to_lower_str(rname);
    snap.regs[low] = rval;
    if ((snap.arch == Arch::X86_64 && low == "rip") || (snap.arch == Arch::X86 && low == "eip")) {
      snap.entry_pc = emu_detail::mask_va(snap.arch, rval);
    }
  }
  for (const auto& [va, bytes] : opts.mem_overrides) {
    if (!bytes.empty()) {
      snap.memory.add_region(emu_detail::mask_va(snap.arch, va), bytes, MemoryMutability::Mutable, "ttd_fork_override");
    }
  }

  TtdRecordOptions fork_rec = impl_->record_opts;
  fork_rec.emu.initial_regs = snap.regs;
  fork_rec.emu.stack_args.clear();
  fork_rec.emu.break_on_pcs.clear();
  fork_rec.emu.break_on_pc_hits.clear();
  fork_rec.emu.watch_pcs.clear();
  fork_rec.emu.protect_ranges = std::move(live_protects);
  // Keep deterministic TSC and RDRAND/RDSEED state continuous across the fork boundary.
  fork_rec.concrete_tsc_base =
      impl_->record_opts.concrete_tsc_base + snap.step * impl_->record_opts.concrete_tsc_stride;
  uint64_t prior_rdrand = 0;
  for (const auto& ev : impl_->replay_events) {
    if (ev.step >= snap.step) break;
    if (ev.is_nondet_insn && (ev.label == "rdrand" || ev.label == "rdseed")) ++prior_rdrand;
  }
  fork_rec.rdrand_seed = impl_->record_opts.rdrand_seed + prior_rdrand * 0x9e3779b97f4a7c15ULL;

  if (opts.stop_va.has_value()) fork_rec.emu.stop_va = opts.stop_va;
  if (opts.max_insns.has_value()) fork_rec.emu.max_insns = *opts.max_insns;
  if (opts.checkpoint_interval.has_value()) fork_rec.checkpoint_interval = *opts.checkpoint_interval;
  if (opts.replace_pc_hooks || !opts.pc_hooks.empty()) fork_rec.emu.pc_hooks = opts.pc_hooks;
  if (opts.win32_env.has_value()) fork_rec.emu.win32_env = opts.win32_env;

  const emu_detail::Win32ForkState* fork_w32 = nullptr;
  if (fork_rec.emu.win32_env.has_value() && !impl_->win32_fork_states.empty()) {
    auto ub = std::upper_bound(impl_->win32_fork_states.begin(), impl_->win32_fork_states.end(), snap.step,
                               [](uint64_t target, const std::pair<uint64_t, emu_detail::Win32ForkState>& entry) {
                                 return target < entry.first;
                               });
    if (ub != impl_->win32_fork_states.begin()) fork_w32 = &std::prev(ub)->second;
  }

  const std::vector<uint8_t>* ctx_ptr = fork_uc_ctx.empty() ? nullptr : &fork_uc_ctx;
  if (impl_->image_copy) {
    return ttd_detail::record_ttd_internal(*impl_->image_copy, snap.entry_pc, &snap.memory, fork_rec, fork_w32,
                                           ctx_ptr);
  }
  std::vector<uint8_t> fallback_code = snap.memory.read(snap.entry_pc, 16).value_or(std::vector<uint8_t>{0x90});
  auto fallback_img =
      PEImage::from_raw_code(impl_->arch, impl_->image_base, snap.entry_pc, fallback_code, "<ttd_fork>");
  return ttd_detail::record_ttd_internal(*fallback_img, snap.entry_pc, &snap.memory, fork_rec, fork_w32, ctx_ptr);
}

}  // namespace karyo
