#include "ttd_internal.hpp"

#include <karyo/x86_reg_layout.hpp>

#include <Zydis/Zydis.h>
#include <zstd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace karyo::ttd_detail {

StoredPage encode_page(uint32_t ckpt_idx, const uint8_t* raw_page, bool compress) {
  StoredPage sp;
  sp.ckpt_idx = ckpt_idx;
  if (compress) {
    std::vector<uint8_t> comp(ZSTD_compressBound(kPageSize));
    const size_t csz = ZSTD_compress(comp.data(), comp.size(), raw_page, kPageSize, 1);
    if (!ZSTD_isError(csz) && csz < kPageSize) {
      comp.resize(csz);
      sp.compressed = true;
      sp.data = std::move(comp);
      return sp;
    }
  }
  sp.compressed = false;
  sp.data.assign(raw_page, raw_page + kPageSize);
  return sp;
}

bool decode_page(const StoredPage& sp, std::array<uint8_t, kPageSize>& out_page) {
  if (!sp.compressed) {
    if (sp.data.size() != kPageSize) return false;
    std::memcpy(out_page.data(), sp.data.data(), kPageSize);
    return true;
  }
  const size_t dsz = ZSTD_decompress(out_page.data(), kPageSize, sp.data.data(), sp.data.size());
  return !ZSTD_isError(dsz) && dsz == kPageSize;
}

namespace {
bool is_nondet_mnemonic_shared(ZydisMnemonic m) {
  return m == ZYDIS_MNEMONIC_RDTSC || m == ZYDIS_MNEMONIC_RDTSCP || m == ZYDIS_MNEMONIC_RDRAND ||
         m == ZYDIS_MNEMONIC_RDSEED;
}
}  // namespace

void TbDecodeCache::init(Arch arch) {
  ZydisDecoderInit(&zydis_dec_, arch == Arch::X86_64 ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32,
                   arch == Arch::X86_64 ? ZYDIS_STACK_WIDTH_64 : ZYDIS_STACK_WIDTH_32);
  initialized_ = true;
}

const DecodedTb& TbDecodeCache::decode_or_get(uc_engine* uc, Arch arch, VA addr, uint32_t size, bool track_nondet) {
  const TbKey key{addr, size};
  if (auto it = tb_cache_.find(key); it != tb_cache_.end()) return it->second;

  if (!initialized_) init(arch);
  DecodedTb decoded;
  if (size > 0) {
    std::vector<uint8_t> buf(size, 0);
    if (uc_mem_read(uc, addr, buf.data(), size) == KARYO_UC_ERR_OK) {
      size_t off = 0;
      ZydisDecodedInstruction ins{};
      while (off < size) {
        const VA ins_va = emu_detail::mask_va(arch, addr + off);
        decoded.insn_pcs.push_back(ins_va);
        if (ZYAN_SUCCESS(ZydisDecoderDecodeInstruction(&zydis_dec_, nullptr, buf.data() + off, size - off, &ins))) {
          if (track_nondet && is_nondet_mnemonic_shared(ins.mnemonic)) decoded.nondet_pcs.push_back(ins_va);
          off += ins.length;
        } else {
          ++off;
        }
      }
    }
  }
  if (decoded.insn_pcs.empty()) decoded.insn_pcs.push_back(addr);

  const auto [p0, p1] = page_span(addr, size);
  for (uint64_t p = p0; p <= p1; ++p)
    tb_keys_by_page_[p].push_back(key);
  return tb_cache_.emplace(key, std::move(decoded)).first->second;
}

void TbDecodeCache::invalidate_pages(VA va, size_t size, uc_engine* flush_uc) {
  if (size == 0) return;
  const auto [p0, p1] = page_span(va, static_cast<uint64_t>(size));
  for (uint64_t p = p0; p <= p1; ++p) {
    auto it = tb_keys_by_page_.find(p);
    if (it == tb_keys_by_page_.end()) continue;
    for (const TbKey& k : it->second) {
      tb_cache_.erase(k);
      if (flush_uc && k.size > 0) {
        uc_ctl(flush_uc, KARYO_UC_CTL_TB_REMOVE_CACHE, k.addr, static_cast<uint64_t>(k.addr) + k.size);
      }
    }
    tb_keys_by_page_.erase(it);
  }
}

void TbDecodeCache::invalidate_page_key(uint64_t page_key) {
  auto it = tb_keys_by_page_.find(page_key);
  if (it == tb_keys_by_page_.end()) return;
  for (const TbKey& k : it->second)
    tb_cache_.erase(k);
  tb_keys_by_page_.erase(it);
}

void TbDecodeCache::clear() {
  tb_cache_.clear();
  tb_keys_by_page_.clear();
}

}  // namespace karyo::ttd_detail

namespace karyo {

namespace {

using ttd_detail::DecodedTb;
using ttd_detail::IntervalIndex;
using ttd_detail::kPageShift;
using ttd_detail::kPageSize;
using ttd_detail::MemRegionDesc;
using ttd_detail::page_span;
using ttd_detail::ReplayEvent;
using ttd_detail::ReplayMemMapOp;
using ttd_detail::ReplayMemWrite;
using ttd_detail::StoredPage;
using ttd_detail::TbDecodeCache;
using ttd_detail::TbKey;
using ttd_detail::TbKeyHash;
using ttd_detail::TbStepTracker;
using ttd_detail::TtdCheckpoint;

struct PcHitTracker {
  uint64_t hits = 0;
  uint64_t stop_on_hit = 0;
  bool watch_only = false;
};
struct ActivePcHook {
  const PcHookSpec* spec = nullptr;
  uint64_t hits = 0;
};

bool is_nondet_mnemonic(ZydisMnemonic m) {
  return m == ZYDIS_MNEMONIC_RDTSC || m == ZYDIS_MNEMONIC_RDTSCP || m == ZYDIS_MNEMONIC_RDRAND ||
         m == ZYDIS_MNEMONIC_RDSEED;
}

uint64_t next_splitmix64(uint64_t& state) {
  state += 0x9e3779b97f4a7c15ULL;
  uint64_t z = state;
  z = (z ^ (z >> 30)) * 0x517cc1b727220a95ULL;
  z = (z ^ (z >> 27)) * 0x9e3779b97f4a7c15ULL;
  return z ^ (z >> 31);
}

bool query_uc_layout(uc_engine* uc, std::vector<MemRegionDesc>& out_layout, std::string* out_err = nullptr) {
  out_layout.clear();
  karyo_uc_mem_region* regions = nullptr;
  uint32_t count = 0;
  const uc_err e = uc_mem_regions(uc, &regions, &count);
  if (e != KARYO_UC_ERR_OK) {
    if (out_err) *out_err = std::string("uc_mem_regions failed: ") + uc_strerror(e);
    return false;
  }
  out_layout.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    if (regions[i].end < regions[i].begin) continue;
    const size_t sz = static_cast<size_t>((regions[i].end - regions[i].begin) + 1ULL);
    out_layout.push_back(MemRegionDesc{regions[i].begin, sz, regions[i].perms});
  }
  if (regions) uc_free(regions);
  std::sort(out_layout.begin(), out_layout.end(),
            [](const MemRegionDesc& a, const MemRegionDesc& b) { return a.base < b.base; });
  return true;
}

bool is_page_in_layout(const std::vector<MemRegionDesc>& layout, uint64_t page_key) {
  const VA page_va = page_key << kPageShift;
  auto it =
      std::upper_bound(layout.begin(), layout.end(), page_va, [](VA v, const MemRegionDesc& r) { return v < r.base; });
  if (it == layout.begin()) return false;
  --it;
  return page_va >= it->base && (page_va - it->base) < it->size;
}

void merge_sorted_ranges(std::vector<std::pair<VA, VA>>& ranges) {
  if (ranges.empty()) return;
  std::sort(ranges.begin(), ranges.end());
  size_t w = 0;
  for (size_t i = 0; i < ranges.size(); ++i) {
    if (w > 0 && ranges[i].first <= ranges[w - 1].second) {
      ranges[w - 1].second = std::max(ranges[w - 1].second, ranges[i].second);
    } else {
      ranges[w++] = ranges[i];
    }
  }
  ranges.resize(w);
}

bool is_replay_writable_reg(std::string_view name) {
  return name != "rip" && name != "eip" && name != "gs_base" && name != "fs_base";
}

struct TtdRecordCtx;

class TtdRecordMutator final : public emu_detail::GuestMemMutator {
 public:
  TtdRecordMutator(uc_engine* uc, Arch arch, TtdRecordCtx& ctx) : GuestMemMutator(uc, arch), ctx_(ctx) {}

  void set_recording_active(bool active) { recording_active_ = active; }
  void set_active_event(ReplayEvent* ev) { active_event_ = ev; }
  ReplayEvent* active_event() const { return active_event_; }
  bool refresh_layout(std::string* out_err = nullptr) { return query_uc_layout(uc_, current_layout_, out_err); }

  uc_err write(VA va, const void* data, size_t size) override;
  uc_err map(VA va, size_t size, uint32_t perms) override;
  uc_err unmap(VA va, size_t size) override;
  uc_err protect(VA va, size_t size, uint32_t perms) override;
  void note_reg_write(std::string_view name, uint64_t value) override;
  void note_deferred_protect(VA va, size_t size, uint32_t perms) override;

 private:
  void record_mem_op(const ReplayMemMapOp& op);

  TtdRecordCtx& ctx_;
  bool recording_active_ = false;
  ReplayEvent* active_event_ = nullptr;
  std::vector<MemRegionDesc> current_layout_;
};

struct ScopedReplayEvent {
  TtdRecordMutator& mutator;
  ReplayEvent* prev = nullptr;
  ScopedReplayEvent(TtdRecordMutator& m, ReplayEvent* ev) : mutator(m), prev(m.active_event()) {
    mutator.set_active_event(ev);
  }
  ~ScopedReplayEvent() { mutator.set_active_event(prev); }
};

struct TtdRecordCtx {
  uc_engine* uc = nullptr;
  Arch arch = Arch::X86_64;
  TtdSession::Impl* impl = nullptr;
  const TtdRecordOptions* opts = nullptr;
  const std::vector<emu_detail::RegMapEntry>* rtable = nullptr;
  TtdRecordMutator* mutator = nullptr;

  VA ret_sentinel = emu_detail::kRetSentinelVa;
  VA until_va = emu_detail::kRetSentinelVa;
  bool has_stop_va = false;
  uint64_t max_insns = 0;
  uint64_t checkpoint_interval = 0;
  uint64_t rdrand_state = 0;

  uint64_t last_ckpt_step = 0;
  TbStepTracker tracker;
  TbDecodeCache tb_decode_cache;

  struct RecentGuestWrite {
    uint64_t block_seq = 0;
    VA pc = 0;
    VA addr = 0;
    uint32_t size = 0;
    uint64_t old_value = 0;
    uint64_t new_value = 0;
    bool valid = false;
  };
  std::array<RecentGuestWrite, 64> recent_guest_writes{};
  size_t recent_guest_write_pos = 0;

  std::unordered_map<VA, uc_hook> nondet_hooks;
  std::unordered_set<uint64_t> dirty_pages;
  std::unordered_set<uint64_t> interval_written_pages;
  std::unordered_set<uint64_t> interval_read_pages;
  std::unordered_set<TbKey, TbKeyHash> interval_executed_tbs;
  std::unordered_map<VA, PcHitTracker> pc_hit_trackers;
  std::unordered_map<VA, std::vector<ActivePcHook>> pc_hooks;

  bool retranslate_restart = false;
  VA retranslate_pc = 0;
  bool pending_checkpoint = false;
  VA pending_ckpt_pc = 0;
  bool pc_redirected = false;
  VA redirect_pc = 0;
  bool stopped_cleanly = false;
  bool halted_at_noreturn = false;
  bool hit_insn_limit = false;
  std::string stop_reason;
  std::string hook_error;

  bool stop_requested() const {
    return retranslate_restart || pending_checkpoint || pc_redirected || stopped_cleanly || hit_insn_limit ||
           !hook_error.empty();
  }

  void mark_pages_dirty(VA va, uint64_t len) {
    const auto [p0, p1] = page_span(va, len);
    for (uint64_t p = p0; p <= p1; ++p) {
      dirty_pages.insert(p);
      interval_written_pages.insert(p);
    }
  }

  void invalidate_tb_pages(VA va, size_t size, bool flush_unicorn_tb) {
    tb_decode_cache.invalidate_pages(va, size, flush_unicorn_tb ? uc : nullptr);
  }

  uint64_t peek_step_at(VA cur_pc) const { return tracker.peek_step_at(cur_pc); }
  uint64_t commit_open_block_up_to(VA cur_pc) { return tracker.commit_open_block_up_to(cur_pc); }
  void commit_previous_open_block_on_transition(VA next_block_addr) {
    tracker.commit_previous_open_block_on_transition(next_block_addr);
  }

  void finalize_current_interval(uint64_t end_step) {
    if (!impl || impl->intervals.empty()) return;
    IntervalIndex& iv = impl->intervals.back();
    iv.end_step = end_step;
    iv.written_pages.assign(interval_written_pages.begin(), interval_written_pages.end());
    std::sort(iv.written_pages.begin(), iv.written_pages.end());
    interval_written_pages.clear();
    if (impl->index_reads) {
      iv.read_pages.assign(interval_read_pages.begin(), interval_read_pages.end());
      std::sort(iv.read_pages.begin(), iv.read_pages.end());
    }
    interval_read_pages.clear();
    iv.executed_blocks.reserve(interval_executed_tbs.size());
    for (const TbKey& k : interval_executed_tbs)
      iv.executed_blocks.emplace_back(k.addr, k.addr + k.size);
    merge_sorted_ranges(iv.executed_blocks);
    interval_executed_tbs.clear();
    impl->checkpoint_bytes += iv.written_pages.size() * sizeof(uint64_t) + iv.read_pages.size() * sizeof(uint64_t) +
                              iv.executed_blocks.size() * sizeof(std::pair<VA, VA>);
  }

  bool take_checkpoint(uint64_t step, VA pc, std::string& out_err) {
    std::vector<MemRegionDesc> layout;
    if (!query_uc_layout(uc, layout, &out_err)) return false;
    emu_detail::UcContextGuard ctx_guard;
    if (uc_err e = uc_context_alloc(uc, &ctx_guard.ctx); e != KARYO_UC_ERR_OK) {
      out_err = std::string("uc_context_alloc failed: ") + uc_strerror(e);
      return false;
    }
    if (uc_err e = uc_context_save(uc, ctx_guard.ctx); e != KARYO_UC_ERR_OK) {
      out_err = std::string("uc_context_save failed: ") + uc_strerror(e);
      return false;
    }
    const size_t ctx_sz = uc_context_size(uc);
    std::vector<uint8_t> ctx_bytes(ctx_sz);
    if (ctx_sz > 0) std::memcpy(ctx_bytes.data(), ctx_guard.ctx, ctx_sz);

    const uint32_t ckpt_idx = static_cast<uint32_t>(impl->checkpoints.size());
    std::array<uint8_t, kPageSize> page_buf{};
    auto store_page = [&](uint64_t page_key) {
      StoredPage sp = ttd_detail::encode_page(ckpt_idx, page_buf.data(), opts->compress_checkpoints);
      impl->checkpoint_bytes += sp.data.size() + sizeof(StoredPage);
      impl->page_versions[page_key].push_back(std::move(sp));
    };

    if (ckpt_idx == 0) {
      for (const auto& r : layout) {
        for (size_t off = 0; off + kPageSize <= r.size; off += kPageSize) {
          const VA page_va = r.base + off;
          if (uc_err re = uc_mem_read(uc, page_va, page_buf.data(), kPageSize); re != KARYO_UC_ERR_OK) {
            out_err = std::string("uc_mem_read(ckpt0) failed: ") + uc_strerror(re);
            return false;
          }
          store_page(page_va >> kPageShift);
        }
      }
      dirty_pages.clear();
      interval_written_pages.clear();
      interval_read_pages.clear();
      interval_executed_tbs.clear();
    } else {
      std::vector<uint64_t> dirty_sorted(dirty_pages.begin(), dirty_pages.end());
      std::sort(dirty_sorted.begin(), dirty_sorted.end());
      for (uint64_t page_key : dirty_sorted) {
        if (!is_page_in_layout(layout, page_key)) continue;
        if (uc_mem_read(uc, page_key << kPageShift, page_buf.data(), kPageSize) == KARYO_UC_ERR_OK)
          store_page(page_key);
      }
      dirty_pages.clear();
      finalize_current_interval(step);
    }

    impl->checkpoint_bytes += ctx_bytes.size() + layout.size() * sizeof(MemRegionDesc);
    impl->checkpoints.push_back(TtdCheckpoint{ckpt_idx, step, pc, std::move(ctx_bytes), std::move(layout)});
    impl->intervals.push_back(IntervalIndex{ckpt_idx, step, step, {}, {}, {}});
    last_ckpt_step = step;
    return true;
  }

  void record_bp_hit(VA address, uint64_t step) {
    if (!opts || !impl || !rtable || impl->bp_hits.size() >= opts->emu.max_bp_hits) return;
    auto regs = emu_detail::read_all_gprs(uc, arch, *rtable);
    regs[arch == Arch::X86_64 ? "rip" : "eip"] = address;
    impl->bp_hits.push_back(BreakpointHit{step, address, std::move(regs)});
  }
};

void TtdRecordMutator::record_mem_op(const ReplayMemMapOp& op) {
  if (active_event_ != nullptr) {
    active_event_->mem_ops.push_back(op);
    return;
  }
  if (!recording_active_ || !ctx_.impl) return;
  const VA cur_pc = emu_detail::read_pc(uc_, arch_);
  ReplayEvent ev;
  ev.step = ctx_.peek_step_at(cur_pc);
  ev.pc = cur_pc;
  ev.label = "host_mem_op";
  ev.mem_ops.push_back(op);
  ctx_.impl->replay_events.push_back(std::move(ev));
}

uc_err TtdRecordMutator::write(VA va, const void* data, size_t size) {
  if (size == 0) return KARYO_UC_ERR_OK;
  const VA masked = emu_detail::mask_va(arch_, va);
  std::vector<uint8_t> old_bytes;
  if (active_event_ != nullptr || recording_active_) {
    old_bytes.resize(size, 0);
    if (uc_mem_read(uc_, masked, old_bytes.data(), size) != KARYO_UC_ERR_OK) old_bytes.assign(size, 0);
  }
  const uc_err e = uc_mem_write(uc_, masked, data, size);
  if (e != KARYO_UC_ERR_OK) return e;

  ctx_.mark_pages_dirty(masked, static_cast<uint64_t>(size));
  ctx_.invalidate_tb_pages(masked, size, true);

  if (active_event_ != nullptr || recording_active_) {
    const auto* raw = static_cast<const uint8_t*>(data);
    ReplayMemWrite mw{masked, std::move(old_bytes), std::vector<uint8_t>(raw, raw + size)};
    if (active_event_ != nullptr) {
      active_event_->mem_writes.push_back(std::move(mw));
    } else if (ctx_.impl) {
      const VA cur_pc = emu_detail::read_pc(uc_, arch_);
      ReplayEvent ev;
      ev.step = ctx_.peek_step_at(cur_pc);
      ev.pc = cur_pc;
      ev.label = "host_write";
      ev.mem_writes.push_back(std::move(mw));
      ctx_.impl->replay_events.push_back(std::move(ev));
    }
  }
  return KARYO_UC_ERR_OK;
}

uc_err TtdRecordMutator::map(VA va, size_t size, uint32_t perms) {
  const VA masked = emu_detail::mask_va(arch_, va);
  const uc_err e = uc_mem_map(uc_, masked, size, perms);
  if (e != KARYO_UC_ERR_OK) return e;
  if (size > 0) {
    ctx_.mark_pages_dirty(masked, static_cast<uint64_t>(size));
    ctx_.invalidate_tb_pages(masked, size, true);
  }
  query_uc_layout(uc_, current_layout_);
  record_mem_op(ReplayMemMapOp{ReplayMemMapOp::Kind::Map, masked, size, perms});
  return KARYO_UC_ERR_OK;
}

uc_err TtdRecordMutator::unmap(VA va, size_t size) {
  const VA masked = emu_detail::mask_va(arch_, va);
  const uc_err e = uc_mem_unmap(uc_, masked, size);
  if (e != KARYO_UC_ERR_OK) return e;
  if (size > 0) ctx_.invalidate_tb_pages(masked, size, true);
  query_uc_layout(uc_, current_layout_);
  record_mem_op(ReplayMemMapOp{ReplayMemMapOp::Kind::Unmap, masked, size, KARYO_UC_PROT_NONE});
  return KARYO_UC_ERR_OK;
}

uc_err TtdRecordMutator::protect(VA va, size_t size, uint32_t perms) {
  const VA masked = emu_detail::mask_va(arch_, va);
  const uc_err e = uc_mem_protect(uc_, masked, size, perms);
  if (e != KARYO_UC_ERR_OK) return e;
  query_uc_layout(uc_, current_layout_);
  record_mem_op(ReplayMemMapOp{ReplayMemMapOp::Kind::Protect, masked, size, perms});
  return KARYO_UC_ERR_OK;
}

void TtdRecordMutator::note_reg_write(std::string_view name, uint64_t value) {
  if (active_event_ == nullptr) return;
  const std::string low = emu_detail::to_lower_str(std::string(name));
  if (is_replay_writable_reg(low)) active_event_->reg_writes.emplace_back(low, value);
}

void TtdRecordMutator::note_deferred_protect(VA va, size_t size, uint32_t perms) {
  const VA masked = emu_detail::mask_va(arch_, va);
  record_mem_op(ReplayMemMapOp{ReplayMemMapOp::Kind::Protect, masked, size, perms});
}

void nondet_hook_cb(uc_engine* uc, uint64_t address, uint32_t size, void* user_data) {
  auto* ctx = static_cast<TtdRecordCtx*>(user_data);
  if (!ctx || ctx->stop_requested()) return;

  const VA va = emu_detail::mask_va(ctx->arch, static_cast<VA>(address));
  std::array<uint8_t, 16> insn_bytes{};
  const size_t fetch_sz = std::min<size_t>(size > 0 ? size : 15u, insn_bytes.size());
  ZydisDecodedInstruction zinsn{};
  ZydisDecodedOperand zops[ZYDIS_MAX_OPERAND_COUNT];
  const bool valid = uc_mem_read(uc, va, insn_bytes.data(), fetch_sz) == KARYO_UC_ERR_OK &&
                     ZYAN_SUCCESS(ZydisDecoderDecodeFull(&ctx->tb_decode_cache.decoder(), insn_bytes.data(), fetch_sz,
                                                         &zinsn, zops)) &&
                     is_nondet_mnemonic(zinsn.mnemonic);
  if (!valid) {
    if (auto it = ctx->nondet_hooks.find(va); it != ctx->nondet_hooks.end()) {
      uc_hook_del(uc, it->second);
      ctx->nondet_hooks.erase(it);
    }
    return;
  }

  const uint64_t step = ctx->commit_open_block_up_to(va);
  const VA next_pc = emu_detail::mask_va(ctx->arch, va + zinsn.length);
  const bool is64 = (ctx->arch == Arch::X86_64);

  ReplayEvent ev;
  ev.step = step;
  ev.pc = va;
  ev.step_advance = 1;
  ev.has_next_pc = true;
  ev.next_pc = next_pc;
  ev.is_nondet_insn = true;

  auto set_reg = [&](const std::string& name, uint64_t val) {
    emu_detail::write_reg_by_name(uc, ctx->arch, *ctx->rtable, name, val);
    ev.reg_writes.emplace_back(name, val);
  };

  if (zinsn.mnemonic == ZYDIS_MNEMONIC_RDTSC || zinsn.mnemonic == ZYDIS_MNEMONIC_RDTSCP) {
    ev.label = (zinsn.mnemonic == ZYDIS_MNEMONIC_RDTSCP) ? "rdtscp" : "rdtsc";
    const uint64_t tsc = ctx->opts->concrete_tsc_base + step * ctx->opts->concrete_tsc_stride;
    set_reg(is64 ? "rax" : "eax", tsc & 0xFFFFFFFFULL);
    set_reg(is64 ? "rdx" : "edx", (tsc >> 32) & 0xFFFFFFFFULL);
    if (zinsn.mnemonic == ZYDIS_MNEMONIC_RDTSCP) set_reg(is64 ? "rcx" : "ecx", 0);
  } else {
    ev.label = (zinsn.mnemonic == ZYDIS_MNEMONIC_RDSEED) ? "rdseed" : "rdrand";
    const uint64_t rnd = next_splitmix64(ctx->rdrand_state);
    if (zinsn.operand_count_visible >= 1 && zops[0].type == ZYDIS_OPERAND_TYPE_REGISTER) {
      const char* rstr = ZydisRegisterGetString(zops[0].reg.value);
      const std::string_view canon = rstr ? canonical_gpr(rstr, ctx->arch) : std::string_view{};
      if (!canon.empty()) {
        const std::string canon_low = emu_detail::to_lower_str(std::string(canon));
        uint64_t new_val = rnd;
        if (zops[0].size == 16) {
          const uint64_t cur = emu_detail::read_reg_by_name(uc, ctx->arch, *ctx->rtable, canon_low);
          new_val = (cur & ~uint64_t{0xFFFF}) | (rnd & 0xFFFFULL);
          if (!is64) new_val &= 0xFFFFFFFFULL;
        } else if (zops[0].size == 32 || !is64) {
          new_val = rnd & 0xFFFFFFFFULL;
        }
        set_reg(canon_low, new_val);
      }
    }
    uint64_t efl = 0;
    uc_reg_read(uc, KARYO_UC_REG_EFLAGS, &efl);
    constexpr uint64_t kClearFlags =
        (uint64_t{1} << 11) | (uint64_t{1} << 7) | (uint64_t{1} << 6) | (uint64_t{1} << 4) | (uint64_t{1} << 2);
    efl = (efl & ~kClearFlags) | uint64_t{1};
    if (!is64) efl &= 0xFFFFFFFFULL;
    set_reg("eflags", efl);
  }

  ctx->impl->replay_events.push_back(std::move(ev));
  ctx->tracker.committed_steps += 1;
  ctx->pc_redirected = true;
  ctx->redirect_pc = next_pc;
  uc_emu_stop(uc);
}

void block_hook_cb(uc_engine* uc, uint64_t address, uint32_t size, void* user_data) {
  auto* ctx = static_cast<TtdRecordCtx*>(user_data);
  if (!ctx || ctx->stop_requested()) return;

  const VA va = emu_detail::mask_va(ctx->arch, static_cast<VA>(address));
  ctx->commit_previous_open_block_on_transition(va);

  if (va == ctx->ret_sentinel || (ctx->has_stop_va && va == ctx->until_va)) {
    ctx->stopped_cleanly = true;
    ctx->stop_reason = (va == ctx->ret_sentinel) ? "ret" : "stop_va";
    uc_emu_stop(uc);
    return;
  }
  if (ctx->max_insns > 0 && ctx->tracker.committed_steps >= ctx->max_insns) {
    ctx->hit_insn_limit = true;
    ctx->stop_reason = "max_insns";
    uc_emu_stop(uc);
    return;
  }
  if (ctx->checkpoint_interval > 0 &&
      (ctx->tracker.committed_steps - ctx->last_ckpt_step) >= ctx->checkpoint_interval) {
    ctx->pending_checkpoint = true;
    ctx->pending_ckpt_pc = va;
    uc_emu_stop(uc);
    return;
  }

  const DecodedTb& decoded = ctx->tb_decode_cache.decode_or_get(uc, ctx->arch, va, size, true);
  bool installed_new_nondet = false;
  for (VA nd_va : decoded.nondet_pcs) {
    if (ctx->nondet_hooks.contains(nd_va)) continue;
    uc_hook hh = 0;
    const uc_err he =
        uc_hook_add(uc, &hh, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&nondet_hook_cb), ctx, nd_va, nd_va);
    if (he != KARYO_UC_ERR_OK) {
      ctx->hook_error = std::string("uc_hook_add(nondet) failed: ") + uc_strerror(he);
      uc_emu_stop(uc);
      return;
    }
    ctx->nondet_hooks.emplace(nd_va, hh);
    installed_new_nondet = true;
  }
  if (installed_new_nondet) {
    uc_ctl(uc, KARYO_UC_CTL_TB_REMOVE_CACHE, va, static_cast<uint64_t>(va) + size);
    ctx->retranslate_restart = true;
    ctx->retranslate_pc = va;
    uc_emu_stop(uc);
    return;
  }

  ctx->tracker.open_owned(va, size, decoded.insn_pcs);
  ctx->interval_executed_tbs.insert(TbKey{va, size});
}

void mem_write_hook_cb(uc_engine* uc, int /*type*/, uint64_t address, int size, int64_t value, void* user_data) {
  auto* ctx = static_cast<TtdRecordCtx*>(user_data);
  if (!ctx) return;

  const uint32_t acc_sz = (size > 0) ? static_cast<uint32_t>(size) : 1u;
  const VA write_va = emu_detail::mask_va(ctx->arch, static_cast<VA>(address));
  const VA write_pc = emu_detail::mask_va(ctx->arch, emu_detail::read_pc(uc, ctx->arch));
  uint64_t old_val = 0;
  {
    const size_t rsz = std::min<size_t>(acc_sz, 8u);
    std::array<uint8_t, 8> old_buf{};
    if (uc_mem_read(uc, write_va, old_buf.data(), rsz) == KARYO_UC_ERR_OK) {
      for (size_t bi = 0; bi < rsz; ++bi)
        old_val |= static_cast<uint64_t>(old_buf[bi]) << (bi * 8u);
    } else {
      for (size_t bi = 0; bi < rsz; ++bi) {
        uint8_t b = 0;
        if (uc_mem_read(uc, emu_detail::mask_va(ctx->arch, write_va + bi), &b, 1) == KARYO_UC_ERR_OK) {
          old_val |= static_cast<uint64_t>(b) << (bi * 8u);
        }
      }
    }
  }
  uint64_t uval = static_cast<uint64_t>(value);
  if (acc_sz < 8u) uval &= (uint64_t{1} << (acc_sz * 8u)) - 1ULL;
  ctx->recent_guest_writes[ctx->recent_guest_write_pos] = {
      ctx->tracker.block_seq, write_pc, write_va, acc_sz, old_val, uval, true};
  ctx->recent_guest_write_pos = (ctx->recent_guest_write_pos + 1u) % ctx->recent_guest_writes.size();

  const auto [p0, p1] = page_span(write_va, static_cast<uint64_t>(acc_sz));
  bool hit_open_block = false;
  const auto [ob_p0, ob_p1] =
      ctx->tracker.active ? page_span(ctx->tracker.start_va, ctx->tracker.size) : std::pair<uint64_t, uint64_t>{1, 0};

  for (uint64_t p = p0; p <= p1; ++p) {
    ctx->dirty_pages.insert(p);
    ctx->interval_written_pages.insert(p);
    ctx->tb_decode_cache.invalidate_page_key(p);
    if (ctx->tracker.active && p >= ob_p0 && p <= ob_p1) hit_open_block = true;
  }
  if (hit_open_block) {
    ctx->tracker.smc_hit_in_open_block = true;
    ctx->tracker.smc_rip = write_pc;
  }
}

void mem_read_hook_cb(uc_engine* /*uc*/, int /*type*/, uint64_t address, int size, int64_t /*value*/, void* user_data) {
  auto* ctx = static_cast<TtdRecordCtx*>(user_data);
  if (!ctx) return;
  const auto [p0, p1] = page_span(static_cast<VA>(address), static_cast<uint64_t>(std::max(size, 1)));
  for (uint64_t p = p0; p <= p1; ++p)
    ctx->interval_read_pages.insert(p);
}

uint32_t ttd_cpuid_hook_cb(uc_engine* uc, void* user_data) {
  auto* ctx = static_cast<TtdRecordCtx*>(user_data);
  if (!ctx || !ctx->opts) return 0;
  const bool is64 = (ctx->arch == Arch::X86_64);
  uint64_t leaf = 0;
  uint64_t subleaf = 0;
  uc_reg_read(uc, is64 ? KARYO_UC_REG_RAX : KARYO_UC_REG_EAX, &leaf);
  uc_reg_read(uc, is64 ? KARYO_UC_REG_RCX : KARYO_UC_REG_ECX, &subleaf);
  auto hit = lookup_cpuid(ctx->opts->emu.cpuid, static_cast<uint32_t>(leaf), static_cast<uint32_t>(subleaf));
  if (!hit) return 0;
  const int regs64[4] = {KARYO_UC_REG_RAX, KARYO_UC_REG_RBX, KARYO_UC_REG_RCX, KARYO_UC_REG_RDX};
  const int regs32[4] = {KARYO_UC_REG_EAX, KARYO_UC_REG_EBX, KARYO_UC_REG_ECX, KARYO_UC_REG_EDX};
  for (int i = 0; i < 4; ++i) {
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

void bp_watch_hook_cb(uc_engine* /*uc*/, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TtdRecordCtx*>(user_data);
  if (!ctx || ctx->stop_requested()) return;
  const VA va = emu_detail::mask_va(ctx->arch, static_cast<VA>(address));
  ctx->record_bp_hit(va, ctx->peek_step_at(va));
}

void bp_stop_hook_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TtdRecordCtx*>(user_data);
  if (!ctx || ctx->stop_requested()) return;
  const VA va = emu_detail::mask_va(ctx->arch, static_cast<VA>(address));
  ctx->record_bp_hit(va, ctx->commit_open_block_up_to(va));
  ctx->stopped_cleanly = true;
  ctx->stop_reason = "breakpoint";
  uc_emu_stop(uc);
}

void bp_hit_hook_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TtdRecordCtx*>(user_data);
  if (!ctx || ctx->stop_requested()) return;
  const VA va = emu_detail::mask_va(ctx->arch, static_cast<VA>(address));
  auto it = ctx->pc_hit_trackers.find(va);
  if (it == ctx->pc_hit_trackers.end()) return;
  const uint64_t hits = ++it->second.hits;
  if (it->second.stop_on_hit > 0 && hits == it->second.stop_on_hit) {
    ctx->record_bp_hit(va, ctx->commit_open_block_up_to(va));
    ctx->stopped_cleanly = true;
    ctx->stop_reason = "breakpoint";
    uc_emu_stop(uc);
  } else if (it->second.watch_only) {
    ctx->record_bp_hit(va, ctx->peek_step_at(va));
  }
}

void noreturn_stop_hook_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TtdRecordCtx*>(user_data);
  if (!ctx || ctx->stop_requested()) return;
  ctx->commit_open_block_up_to(emu_detail::mask_va(ctx->arch, static_cast<VA>(address)));
  ctx->stopped_cleanly = true;
  ctx->halted_at_noreturn = true;
  ctx->stop_reason = "noreturn";
  uc_emu_stop(uc);
}

void pc_hook_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TtdRecordCtx*>(user_data);
  if (!ctx || !ctx->rtable || !ctx->mutator || ctx->stop_requested()) return;
  const VA va = emu_detail::mask_va(ctx->arch, static_cast<VA>(address));
  auto it = ctx->pc_hooks.find(va);
  if (it == ctx->pc_hooks.end()) return;

  ReplayEvent ev;
  ev.step = ctx->peek_step_at(va);
  ev.pc = va;
  ev.label = "pc_hook";

  bool any_stopped = false;
  bool any_redirected = false;
  VA redirect_target = 0;

  {
    ScopedReplayEvent scope(*ctx->mutator, &ev);
    for (auto& ah : it->second) {
      if (!ah.spec) continue;
      emu_detail::UnicornPcHookContext uctx(*ctx->mutator, *ctx->rtable, va, ++ah.hits, ev.step);
      try {
        if (ah.spec->callback) {
          ah.spec->callback(uctx);
        } else if (ah.spec->fast_return) {
          uctx.return_from_call(ah.spec->ret_value, ah.spec->pop_bytes);
        }
      } catch (const std::exception& ex) {
        ctx->commit_open_block_up_to(va);
        ctx->hook_error = ex.what();
        uc_emu_stop(uc);
        return;
      }
      if (uctx.redirected) {
        any_redirected = true;
        redirect_target = emu_detail::mask_va(ctx->arch, uctx.next_va);
        if (!uctx.stopped) break;
      }
      if (uctx.stopped) {
        any_stopped = true;
        break;
      }
    }
  }

  if (any_stopped) {
    ctx->commit_open_block_up_to(va);
    ev.step_advance = 0;
    ev.stops_execution = true;
    if (any_redirected) {
      emu_detail::write_pc(uc, ctx->arch, redirect_target);
      ev.has_next_pc = true;
      ev.next_pc = redirect_target;
    }
    ctx->impl->replay_events.push_back(std::move(ev));
    ctx->stopped_cleanly = true;
    ctx->stop_reason = "pc_hook";
    uc_emu_stop(uc);
    return;
  }
  if (any_redirected) {
    ctx->commit_open_block_up_to(va);
    ev.step_advance = 1;
    ev.has_next_pc = true;
    ev.next_pc = redirect_target;
    ctx->impl->replay_events.push_back(std::move(ev));
    ctx->tracker.committed_steps += 1;
    ctx->pc_redirected = true;
    ctx->redirect_pc = redirect_target;
    uc_emu_stop(uc);
    return;
  }
  // Always emit a step_advance=0 ReplayEvent on fallthrough pc_hook hits so `lift_slice`
  // per-PC hit indices remain aligned 1-to-1 even for conditional no-op callbacks.
  ev.step_advance = 0;
  ctx->impl->replay_events.push_back(std::move(ev));
}

void merge_missing_reg_deltas(const std::map<std::string, uint64_t>& pre_regs,
                              const std::map<std::string, uint64_t>& post_regs,
                              std::vector<std::pair<std::string, uint64_t>>& reg_writes) {
  std::unordered_map<std::string, uint64_t> recorded;
  recorded.reserve(reg_writes.size());
  for (const auto& [k, v] : reg_writes)
    recorded[k] = v;
  for (const auto& [name, post_val] : post_regs) {
    if (!is_replay_writable_reg(name)) continue;
    if (auto it = pre_regs.find(name); it != pre_regs.end() && it->second == post_val) continue;
    if (auto it = recorded.find(name); it != recorded.end() && it->second == post_val) continue;
    reg_writes.emplace_back(name, post_val);
  }
}

}  // namespace

std::shared_ptr<TtdSession> TtdSession::record(const PEImage& image, VA start_va, const OverlayMap* overlay,
                                               const TtdRecordOptions& opts) {
  return ttd_detail::record_ttd_internal(image, start_va, overlay, opts, nullptr, nullptr);
}

namespace ttd_detail {

std::shared_ptr<TtdSession> record_ttd_internal(const PEImage& image, VA start_va, const OverlayMap* overlay,
                                                const TtdRecordOptions& opts,
                                                const emu_detail::Win32ForkState* fork_win32_state,
                                                const std::vector<uint8_t>* fork_uc_ctx) {
  auto impl = std::make_unique<TtdSession::Impl>();
  const Arch arch = image.arch();
  const OverlayMap& mem = overlay ? *overlay : image.base_overlay();
  const VA masked_start = emu_detail::mask_va(arch, start_va);

  impl->arch = arch;
  impl->entry_pc = masked_start;
  impl->final_pc = masked_start;
  impl->index_reads = opts.index_reads;
  impl->image_copy = std::make_shared<PEImage>(image);
  impl->image_base = image.image_base();
  impl->base_overlay = mem.clone();
  impl->cpuid = opts.emu.cpuid;
  impl->record_opts = opts;

  auto fail_init = [&](std::string msg) {
    impl->halted_cleanly = false;
    impl->stop_reason = "init_error";
    impl->error = std::move(msg);
    return TtdSession::create_from_impl(std::move(impl));
  };

  emu_detail::UcGuard uc_guard;
  emu_detail::UnicornMachineLayout layout;
  std::string init_err;
  if (!emu_detail::init_unicorn_machine(uc_guard.uc, arch, image, mem, opts.emu, layout, init_err)) {
    return fail_init(std::move(init_err));
  }

  // On fork_at(), restore full parent Unicorn CPU context (MXCSR, FPCW, FPTAG, x87 ST, upper YMM,
  // segment descriptors) and then re-apply opts.emu.initial_regs (which includes any reg_overrides).
  if (fork_uc_ctx && !fork_uc_ctx->empty() && fork_uc_ctx->size() == uc_context_size(uc_guard.uc)) {
    emu_detail::UcContextGuard ctx_guard;
    if (uc_err cerr = uc_context_alloc(uc_guard.uc, &ctx_guard.ctx); cerr != KARYO_UC_ERR_OK || !ctx_guard.ctx) {
      return fail_init(std::string("fork uc_context_alloc failed: ") + uc_strerror(cerr));
    }
    std::memcpy(ctx_guard.ctx, fork_uc_ctx->data(), fork_uc_ctx->size());
    if (uc_err cerr = uc_context_restore(uc_guard.uc, ctx_guard.ctx); cerr != KARYO_UC_ERR_OK) {
      return fail_init(std::string("fork uc_context_restore failed: ") + uc_strerror(cerr));
    }
    for (const auto& [rname, rval] : opts.emu.initial_regs) {
      std::string rerr;
      emu_detail::write_reg_by_name(uc_guard.uc, arch, layout.rtable, rname, rval, &rerr);
    }
  }

  uc_hook fault_sync_hh = 0;
  if (!emu_detail::install_fault_pc_sync_sentinel(uc_guard.uc, arch, &fault_sync_hh, init_err)) {
    return fail_init(std::move(init_err));
  }

  const VA ret_sentinel = layout.ret_sentinel;
  const VA until_va = opts.emu.stop_va.has_value() ? emu_detail::mask_va(arch, *opts.emu.stop_va) : ret_sentinel;
  impl->until_va = until_va;

  TtdRecordCtx ctx;
  ctx.uc = uc_guard.uc;
  ctx.arch = arch;
  ctx.impl = impl.get();
  ctx.opts = &opts;
  ctx.rtable = &layout.rtable;
  ctx.ret_sentinel = ret_sentinel;
  ctx.until_va = until_va;
  ctx.has_stop_va = opts.emu.stop_va.has_value();
  ctx.max_insns = opts.emu.max_insns;
  ctx.checkpoint_interval = opts.checkpoint_interval;
  ctx.rdrand_state = opts.rdrand_seed;
  ctx.tb_decode_cache.init(arch);

  TtdRecordMutator mutator(uc_guard.uc, arch, ctx);
  ctx.mutator = &mutator;
  if (!mutator.refresh_layout(&init_err)) return fail_init(std::move(init_err));

  auto add_hook = [&](int type, void* cb, uint64_t begin, uint64_t end, const char* label) -> bool {
    uc_hook hh = 0;
    const uc_err e = uc_hook_add(uc_guard.uc, &hh, type, cb, &ctx, begin, end);
    if (e != KARYO_UC_ERR_OK) {
      init_err = std::string(label) + " failed: " + uc_strerror(e);
      return false;
    }
    return true;
  };

  if (!add_hook(KARYO_UC_HOOK_BLOCK, reinterpret_cast<void*>(&block_hook_cb), 1, 0, "uc_hook_add(block)") ||
      !add_hook(KARYO_UC_HOOK_MEM_WRITE, reinterpret_cast<void*>(&mem_write_hook_cb), 1, 0, "uc_hook_add(mem_write)")) {
    return fail_init(std::move(init_err));
  }
  if (opts.index_reads &&
      !add_hook(KARYO_UC_HOOK_MEM_READ, reinterpret_cast<void*>(&mem_read_hook_cb), 1, 0, "uc_hook_add(mem_read)")) {
    return fail_init(std::move(init_err));
  }
  if (!opts.emu.cpuid.empty()) {
    uc_hook hh_cpuid = 0;
    const uc_err ce = uc_hook_add(uc_guard.uc, &hh_cpuid, KARYO_UC_HOOK_INSN,
                                  reinterpret_cast<void*>(&ttd_cpuid_hook_cb), &ctx, 1, 0, KARYO_UC_X86_INS_CPUID);
    if (ce != KARYO_UC_ERR_OK) return fail_init(std::string("uc_hook_add(cpuid) failed: ") + uc_strerror(ce));
  }

  auto add_unique_code_hooks = [&](const std::vector<VA>& pcs, void* cb, const char* label) -> bool {
    std::set<VA> seen;
    for (VA pc : pcs) {
      const VA mpc = emu_detail::mask_va(arch, pc);
      if (seen.insert(mpc).second && !add_hook(KARYO_UC_HOOK_CODE, cb, mpc, mpc, label)) return false;
    }
    return true;
  };
  if (!add_unique_code_hooks(opts.emu.watch_pcs, reinterpret_cast<void*>(&bp_watch_hook_cb), "uc_hook_add(watch_pc)") ||
      !add_unique_code_hooks(opts.emu.break_on_pcs, reinterpret_cast<void*>(&bp_stop_hook_cb),
                             "uc_hook_add(break_pc)")) {
    return fail_init(std::move(init_err));
  }
  if (!opts.emu.win32_env.has_value() &&
      !add_unique_code_hooks(layout.noreturn_stub_vas, reinterpret_cast<void*>(&noreturn_stop_hook_cb),
                             "uc_hook_add(noreturn_iat)")) {
    return fail_init(std::move(init_err));
  }
  for (const auto& spec : opts.emu.break_on_pc_hits) {
    const VA mpc = emu_detail::mask_va(arch, spec.pc);
    auto [it, inserted] = ctx.pc_hit_trackers.emplace(mpc, PcHitTracker{});
    if (spec.stop_on_hit == 0) {
      it->second.watch_only = true;
    } else if (it->second.stop_on_hit == 0 || spec.stop_on_hit < it->second.stop_on_hit) {
      it->second.stop_on_hit = spec.stop_on_hit;
    }
    if (inserted &&
        !add_hook(KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&bp_hit_hook_cb), mpc, mpc, "uc_hook_add(break_hit)")) {
      return fail_init(std::move(init_err));
    }
  }
  // Install user pc_hooks before Win32Env stubs so redirecting/stopping user hooks override Win32Env.
  for (const auto& hspec : opts.emu.pc_hooks) {
    const VA hpc = emu_detail::mask_va(arch, hspec.pc);
    auto [it, inserted] = ctx.pc_hooks.emplace(hpc, std::vector<ActivePcHook>{});
    it->second.push_back(ActivePcHook{&hspec, 0});
    if (inserted &&
        !add_hook(KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&pc_hook_cb), hpc, hpc, "uc_hook_add(pc_hook)")) {
      return fail_init(std::move(init_err));
    }
  }

  std::unique_ptr<emu_detail::Win32EnvRuntime> win32_env;
  if (opts.emu.win32_env.has_value()) {
    win32_env =
        std::make_unique<emu_detail::Win32EnvRuntime>(arch, mutator, layout.rtable, image, layout, *opts.emu.win32_env);
    win32_env->set_skip_stub_predicate([&ctx]() { return ctx.stop_requested(); });
    const bool win32_ok = fork_win32_state ? win32_env->initialize_from_fork_state(*fork_win32_state, init_err)
                                           : win32_env->initialize(init_err);
    if (!win32_ok) return fail_init(std::move(init_err));
    impl->win32_fork_states.emplace_back(0ULL, win32_env->capture_fork_state());

    win32_env->set_step_provider(
        [&ctx]() -> uint64_t { return ctx.peek_step_at(emu_detail::read_pc(ctx.uc, ctx.arch)); });

    win32_env->set_api_event_hook(
        [&ctx, &mutator, &win32_env](VA api_va, const std::string& label,
                                     const std::function<void(bool&, VA&, bool&, bool&)>& exec_fn) {
          const VA masked_api = emu_detail::mask_va(ctx.arch, api_va);
          const uint64_t step = ctx.commit_open_block_up_to(masked_api);
          const auto pre_regs = emu_detail::read_all_gprs(ctx.uc, ctx.arch, *ctx.rtable);

          ReplayEvent ev;
          ev.step = step;
          ev.pc = masked_api;
          ev.step_advance = 1;
          ev.label = label;

          bool redirected = false;
          VA next_pc = 0;
          bool stopped = false;
          bool noreturn = false;
          {
            ScopedReplayEvent scope(mutator, &ev);
            exec_fn(redirected, next_pc, stopped, noreturn);
          }

          merge_missing_reg_deltas(pre_regs, emu_detail::read_all_gprs(ctx.uc, ctx.arch, *ctx.rtable), ev.reg_writes);
          if (redirected) {
            ev.has_next_pc = true;
            ev.next_pc = emu_detail::mask_va(ctx.arch, next_pc);
            ev.step_advance = 1;
            ctx.tracker.committed_steps += 1;
          } else {
            ev.step_advance = 0;
            ev.stops_execution = stopped || noreturn;
          }
          ctx.impl->replay_events.push_back(std::move(ev));
          ctx.impl->win32_fork_states.emplace_back(ctx.tracker.committed_steps, win32_env->capture_fork_state());
        });

    win32_env->set_seh_event_hook([&ctx, &mutator, &win32_env](VA event_pc, VA next_pc, bool is_exception,
                                                               bool /*is_trampoline*/, const std::string& label,
                                                               const std::function<void()>& apply_fn) {
      const VA masked_ev_pc = emu_detail::mask_va(ctx.arch, event_pc);
      const uint64_t ev_block_seq = ctx.tracker.block_seq;
      const uint64_t step = ctx.commit_open_block_up_to(masked_ev_pc);

      ReplayEvent ev;
      ev.step = step;
      ev.pc = masked_ev_pc;
      ev.step_advance = 1;
      ev.has_next_pc = true;
      ev.is_exception = is_exception;
      ev.label = label;

      // Capture only bytes that actually committed to live Unicorn RAM before the faulting
      // byte (Unicorn fires UC_HOOK_MEM_WRITE before permission checks, so unwritten/faulted
      // bytes remain equal to old_value and must NOT be replayed).
      if (is_exception) {
        for (size_t i = 0; i < ctx.recent_guest_writes.size(); ++i) {
          const size_t idx = (ctx.recent_guest_write_pos + i) % ctx.recent_guest_writes.size();
          auto& rw = ctx.recent_guest_writes[idx];
          if (!rw.valid || rw.block_seq != ev_block_seq || rw.pc != masked_ev_pc || rw.size == 0) continue;
          const size_t n = std::min<size_t>(rw.size, 8);
          std::array<uint8_t, 8> old_b{};
          std::array<uint8_t, 8> cur_b{};
          std::array<bool, 8> readable{};
          for (size_t bi = 0; bi < n; ++bi) {
            old_b[bi] = static_cast<uint8_t>((rw.old_value >> (bi * 8u)) & 0xFFu);
          }
          if (uc_mem_read(ctx.uc, rw.addr, cur_b.data(), n) == KARYO_UC_ERR_OK) {
            for (size_t bi = 0; bi < n; ++bi)
              readable[bi] = true;
          } else {
            for (size_t bi = 0; bi < n; ++bi) {
              uint8_t b = 0;
              if (uc_mem_read(ctx.uc, emu_detail::mask_va(ctx.arch, rw.addr + bi), &b, 1) == KARYO_UC_ERR_OK) {
                cur_b[bi] = b;
                readable[bi] = true;
              }
            }
          }
          size_t bi = 0;
          while (bi < n) {
            if (!readable[bi] || cur_b[bi] == old_b[bi]) {
              ++bi;
              continue;
            }
            const size_t run_lo = bi;
            while (bi < n && readable[bi] && cur_b[bi] != old_b[bi])
              ++bi;
            const size_t run_len = bi - run_lo;
            const VA run_va = emu_detail::mask_va(ctx.arch, rw.addr + run_lo);
            ev.mem_writes.push_back(ReplayMemWrite{
                run_va,
                std::vector<uint8_t>(old_b.begin() + static_cast<std::ptrdiff_t>(run_lo),
                                     old_b.begin() + static_cast<std::ptrdiff_t>(bi)),
                std::vector<uint8_t>(cur_b.begin() + static_cast<std::ptrdiff_t>(run_lo),
                                     cur_b.begin() + static_cast<std::ptrdiff_t>(bi)),
            });
            ctx.mark_pages_dirty(run_va, run_len);
          }
          rw.valid = false;
        }
      }

      {
        ScopedReplayEvent scope(mutator, &ev);
        apply_fn();
      }

      ev.next_pc = (next_pc != 0) ? emu_detail::mask_va(ctx.arch, next_pc) : emu_detail::read_pc(ctx.uc, ctx.arch);
      ev.reg_writes.clear();
      const auto post_regs = emu_detail::read_all_gprs(ctx.uc, ctx.arch, *ctx.rtable);
      ev.reg_writes.reserve(post_regs.size());
      for (const auto& [rname, rval] : post_regs) {
        if (is_replay_writable_reg(rname)) ev.reg_writes.emplace_back(rname, rval);
      }
      ctx.impl->replay_events.push_back(std::move(ev));
      ctx.tracker.committed_steps += 1;
      ctx.impl->win32_fork_states.emplace_back(ctx.tracker.committed_steps, win32_env->capture_fork_state());
    });
  }

  VA run_pc = masked_start;
  if (!emu_detail::write_pc(uc_guard.uc, arch, run_pc, &init_err) || !ctx.take_checkpoint(0, run_pc, init_err)) {
    return fail_init(std::move(init_err));
  }
  mutator.set_recording_active(true);

  const size_t max_mem_bytes =
      (opts.max_memory_mb > 0 && opts.max_memory_mb <= std::numeric_limits<size_t>::max() / (size_t{1024} * 1024))
          ? (opts.max_memory_mb * size_t{1024} * 1024)
          : 0;

  auto stop_err = [&](const char* reason, std::string msg, bool hit_limit = false) {
    impl->halted_cleanly = false;
    impl->hit_insn_limit = hit_limit;
    impl->stop_reason = reason;
    impl->error = std::move(msg);
  };
  auto set_run_pc = [&](VA next_pc) -> bool {
    run_pc = emu_detail::mask_va(arch, next_pc);
    std::string pc_err;
    if (!emu_detail::write_pc(uc_guard.uc, arch, run_pc, &pc_err)) {
      stop_err("fault", std::move(pc_err));
      return false;
    }
    return true;
  };

  if (opts.emu.max_insns == 0) {
    stop_err("max_insns", "max_insns is 0", true);
  } else {
    emu_detail::SehDispatcher* seh = win32_env ? win32_env->seh() : nullptr;

    while (true) {
      if (run_pc == ret_sentinel || (ctx.has_stop_va && run_pc == until_va)) {
        impl->halted_cleanly = true;
        impl->stop_reason = (run_pc == ret_sentinel) ? "ret" : "stop_va";
        break;
      }
      if (ctx.tracker.committed_steps >= ctx.max_insns) {
        stop_err("max_insns", "Exceeded max_insns without reaching stop address", true);
        break;
      }

      const size_t remaining_insns = static_cast<size_t>(ctx.max_insns - ctx.tracker.committed_steps);
      ctx.retranslate_restart = false;
      ctx.pending_checkpoint = false;
      ctx.pc_redirected = false;
      ctx.redirect_pc = 0;
      if (seh) seh->clear_fault_latch();

      const uc_err run_err = uc_emu_start(uc_guard.uc, run_pc, until_va, 0, remaining_insns);

      if (!ctx.hook_error.empty()) {
        stop_err("hook_error", ctx.hook_error);
        break;
      }
      if (ctx.retranslate_restart) {
        if (!set_run_pc(ctx.retranslate_pc)) break;
        continue;
      }
      if (ctx.pending_checkpoint) {
        if (!set_run_pc(ctx.pending_ckpt_pc)) break;
        std::string ckpt_err;
        if (!ctx.take_checkpoint(ctx.tracker.committed_steps, run_pc, ckpt_err)) {
          stop_err("checkpoint_error", std::move(ckpt_err));
          break;
        }
        if (max_mem_bytes > 0 && impl->checkpoint_bytes >= max_mem_bytes) {
          stop_err("memory_budget", "");
          break;
        }
        continue;
      }
      if (seh && seh->has_pending_dispatch()) {
        auto outcome = seh->take_pending();
        if (outcome.fatal) {
          ctx.commit_open_block_up_to(emu_detail::read_pc(uc_guard.uc, arch));
          stop_err(outcome.is_fastfail ? "fastfail" : "unhandled_exception",
                   outcome.error.empty() ? "Unhandled exception" : std::move(outcome.error));
          break;
        }
        if (!set_run_pc(outcome.next_pc)) break;
        continue;
      }
      if (win32_env && win32_env->has_pending_api_redirect()) {
        VA next_pc = 0;
        bool stopped = false;
        bool noreturn = false;
        std::string api_err;
        win32_env->consume_api_redirect(next_pc, stopped, noreturn, api_err);
        if (!api_err.empty()) {
          stop_err("win32_error", std::move(api_err));
          break;
        }
        if (stopped || noreturn) {
          impl->halted_cleanly = true;
          impl->halted_at_noreturn = noreturn;
          impl->stop_reason = noreturn ? "noreturn" : "win32_exit";
          break;
        }
        if (!set_run_pc(next_pc)) break;
        continue;
      }
      if (ctx.stopped_cleanly) {
        impl->halted_cleanly = true;
        impl->halted_at_noreturn = ctx.halted_at_noreturn;
        impl->stop_reason = ctx.stop_reason.empty() ? "stopped" : ctx.stop_reason;
        break;
      }
      if (ctx.pc_redirected) {
        if (!set_run_pc(ctx.redirect_pc)) break;
        continue;
      }
      if (ctx.hit_insn_limit) {
        stop_err("max_insns", "Exceeded max_insns without reaching stop address", true);
        break;
      }

      const VA cur_pc = emu_detail::read_pc(uc_guard.uc, arch);
      if (run_err == KARYO_UC_ERR_OK) {
        if (cur_pc == ret_sentinel || (ctx.has_stop_va && cur_pc == until_va)) {
          ctx.commit_open_block_up_to(cur_pc);
          impl->halted_cleanly = true;
          impl->stop_reason = (cur_pc == ret_sentinel) ? "ret" : "stop_va";
          break;
        }
        if (ctx.tracker.active && cur_pc == ctx.tracker.start_va) {
          ctx.tracker.committed_steps += ctx.tracker.active_pcs().size();
          ctx.tracker.active = false;
          ctx.tracker.insn_pcs_ref = nullptr;
          ctx.tracker.smc_hit_in_open_block = false;
        } else {
          ctx.commit_open_block_up_to(cur_pc);
        }
        stop_err("max_insns", "Exceeded max_insns without reaching stop address", true);
        break;
      }

      ctx.commit_open_block_up_to(cur_pc);
      stop_err("fault", uc_strerror(run_err), ctx.tracker.committed_steps >= ctx.max_insns);
      break;
    }
  }

  mutator.set_recording_active(false);
  const VA final_pc = emu_detail::read_pc(uc_guard.uc, arch);
  ctx.commit_open_block_up_to(final_pc);
  impl->final_pc = final_pc;
  impl->total_steps = ctx.tracker.committed_steps;
  ctx.finalize_current_interval(impl->total_steps);

  if (win32_env) {
    impl->api_calls = win32_env->api_calls();
    impl->exceptions = win32_env->exceptions();
    impl->stdout_bytes = win32_env->stdout_bytes();
    impl->stderr_bytes = win32_env->stderr_bytes();
    impl->exit_code = win32_env->exit_code();
  }

  return TtdSession::create_from_impl(std::move(impl));
}

}  // namespace ttd_detail

}  // namespace karyo
