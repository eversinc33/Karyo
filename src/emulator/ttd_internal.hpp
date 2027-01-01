#pragma once

#include "uc_internal.hpp"
#include "win32_env.hpp"

#include <karyo/ttd.hpp>

#include <Zydis/Zydis.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace karyo::ttd_detail {

inline constexpr size_t kPageSize = 4096;
inline constexpr uint64_t kPageShift = 12;
inline constexpr uint64_t kPageMask = kPageSize - 1;

inline std::pair<uint64_t, uint64_t> page_span(VA va, uint64_t len) {
  const uint64_t eff_len = (len > 0) ? len : 1ULL;
  const uint64_t end_addr = (eff_len - 1ULL > ~uint64_t{0} - va) ? ~uint64_t{0} : (va + eff_len - 1ULL);
  return {va >> kPageShift, end_addr >> kPageShift};
}

struct TbKey {
  VA addr = 0;
  uint32_t size = 0;
  bool operator==(const TbKey&) const = default;
};

struct TbKeyHash {
  size_t operator()(const TbKey& k) const noexcept {
    uint64_t h = k.addr;
    h ^= (static_cast<uint64_t>(k.size) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
    return static_cast<size_t>(h);
  }
};

struct DecodedTb {
  std::vector<VA> insn_pcs;
  std::vector<VA> nondet_pcs;
};

/// Shared Zydis basic-block instruction-PC cache used by both TTD recording and TTD query replay.
class TbDecodeCache {
 public:
  void init(Arch arch);
  const DecodedTb& decode_or_get(uc_engine* uc, Arch arch, VA addr, uint32_t size, bool track_nondet);
  void invalidate_pages(VA va, size_t size, uc_engine* flush_uc = nullptr);
  void invalidate_page_key(uint64_t page_key);
  void clear();
  ZydisDecoder& decoder() { return zydis_dec_; }

 private:
  ZydisDecoder zydis_dec_{};
  bool initialized_ = false;
  std::unordered_map<TbKey, DecodedTb, TbKeyHash> tb_cache_;
  std::unordered_map<uint64_t, std::vector<TbKey>> tb_keys_by_page_;
};

/// Shared per-TB step tracker mapping mid-TB instruction PCs to exact step counts.
struct TbStepTracker {
  uint64_t committed_steps = 0;
  uint64_t block_seq = 0;
  bool active = false;
  VA start_va = 0;
  uint32_t size = 0;
  const std::vector<VA>* insn_pcs_ref = nullptr;
  std::vector<VA> insn_pcs_owned;
  bool smc_hit_in_open_block = false;
  VA smc_rip = 0;

  void reset_segment(uint64_t start_step) {
    committed_steps = start_step;
    active = false;
    insn_pcs_ref = nullptr;
    smc_hit_in_open_block = false;
  }

  const std::vector<VA>& active_pcs() const { return insn_pcs_ref ? *insn_pcs_ref : insn_pcs_owned; }

  void open_owned(VA va, uint32_t sz, const std::vector<VA>& pcs) {
    ++block_seq;
    active = true;
    start_va = va;
    size = sz;
    insn_pcs_ref = nullptr;
    insn_pcs_owned.assign(pcs.begin(), pcs.end());
  }

  void open_borrowed(VA va, uint32_t sz, const std::vector<VA>* pcs) {
    ++block_seq;
    active = true;
    start_va = va;
    size = sz;
    insn_pcs_ref = pcs;
  }

  uint64_t peek_step_at(VA cur_pc) const {
    if (!active) return committed_steps;
    const auto& pcs = active_pcs();
    for (size_t i = 0; i < pcs.size(); ++i) {
      if (pcs[i] == cur_pc) return committed_steps + static_cast<uint64_t>(i);
    }
    if (cur_pc == start_va + size) return committed_steps + pcs.size();
    if (cur_pc > start_va && cur_pc < start_va + size) {
      uint64_t before = 0;
      for (VA p : pcs)
        if (p < cur_pc) ++before;
      return committed_steps + before;
    }
    return committed_steps + pcs.size();
  }

  uint64_t commit_open_block_up_to(VA cur_pc) {
    if (!active) return committed_steps;
    committed_steps = peek_step_at(cur_pc);
    active = false;
    insn_pcs_ref = nullptr;
    smc_hit_in_open_block = false;
    return committed_steps;
  }

  void commit_previous_open_block_on_transition(VA next_block_addr) {
    if (!active) return;
    const auto& pcs = active_pcs();
    uint64_t delta = pcs.size();
    if (smc_hit_in_open_block && next_block_addr == smc_rip) {
      for (size_t i = 0; i < pcs.size(); ++i) {
        if (pcs[i] == smc_rip) {
          delta = static_cast<uint64_t>(i) + 1ULL;
          break;
        }
      }
    }
    committed_steps += delta;
    active = false;
    insn_pcs_ref = nullptr;
    smc_hit_in_open_block = false;
  }
};

struct MemRegionDesc {
  VA base = 0;
  size_t size = 0;
  uint32_t perms = KARYO_UC_PROT_NONE;
};

struct ReplayMemWrite {
  VA va = 0;
  std::vector<uint8_t> old_bytes;
  std::vector<uint8_t> new_bytes;
};

struct ReplayMemMapOp {
  enum class Kind : uint8_t { Map = 0, Unmap = 1, Protect = 2 };
  Kind kind = Kind::Map;
  VA va = 0;
  size_t size = 0;
  uint32_t perms = KARYO_UC_PROT_NONE;
};

/// Deterministic step-scheduled host event logged during recording and replayed identically.
struct ReplayEvent {
  uint64_t step = 0;
  VA pc = 0;
  uint32_t step_advance = 0;  // 0 for fallthrough hooks, 1 for redirecting/nondet/exception events.
  bool has_next_pc = false;
  VA next_pc = 0;
  bool stops_execution = false;
  bool is_exception = false;
  bool is_nondet_insn = false;
  std::string label;
  /// Complete post-event register state (or deltas when `has_full_regs == false`).
  std::vector<std::pair<std::string, uint64_t>> reg_writes;
  std::vector<ReplayMemWrite> mem_writes;
  std::vector<ReplayMemMapOp> mem_ops;
};

struct StoredPage {
  uint32_t ckpt_idx = 0;
  bool compressed = false;
  std::vector<uint8_t> data;  // 4096 bytes raw or zstd-compressed.
};

struct TtdCheckpoint {
  uint32_t index = 0;
  uint64_t step = 0;
  VA pc = 0;
  std::vector<uint8_t> uc_ctx_bytes;
  std::vector<MemRegionDesc> layout;
};

struct IntervalIndex {
  uint32_t start_ckpt_idx = 0;
  uint64_t start_step = 0;
  uint64_t end_step = 0;                           // exclusive upper bound (next checkpoint step or total_steps)
  std::vector<uint64_t> written_pages;             // sorted unique 4KB page keys
  std::vector<uint64_t> read_pages;                // sorted unique 4KB page keys (when index_reads == true)
  std::vector<std::pair<VA, VA>> executed_blocks;  // sorted [start, end) block ranges
};

// Shared zstd 4KB page compression helpers and internal fork-recording entry point (defined in ttd_record.cpp).
StoredPage encode_page(uint32_t ckpt_idx, const uint8_t* raw_page, bool compress);
bool decode_page(const StoredPage& sp, std::array<uint8_t, kPageSize>& out_page);
std::shared_ptr<TtdSession> record_ttd_internal(const PEImage& image, VA start_va, const OverlayMap* overlay,
                                                const TtdRecordOptions& opts,
                                                const emu_detail::Win32ForkState* fork_win32_state,
                                                const std::vector<uint8_t>* fork_uc_ctx = nullptr);

}  // namespace karyo::ttd_detail

namespace karyo {

struct TtdSession::Impl {
  Arch arch = Arch::X86_64;
  VA entry_pc = 0;
  VA final_pc = 0;
  VA until_va = 0;
  uint64_t total_steps = 0;
  bool halted_cleanly = false;
  bool hit_insn_limit = false;
  bool halted_at_noreturn = false;
  std::string stop_reason;
  std::string error;
  std::optional<uint32_t> exit_code;
  bool index_reads = false;
  size_t checkpoint_bytes = 0;

  // Source image / options retained so `fork_at` can launch a clean independent recording.
  std::shared_ptr<PEImage> image_copy;  // optional synthetic/raw copy if needed; otherwise base_overlay + arch.
  VA image_base = 0;
  OverlayMap base_overlay;
  CpuidMap cpuid;
  TtdRecordOptions record_opts;

  // Recorded artifacts.
  std::vector<uint8_t> stdout_bytes;
  std::vector<uint8_t> stderr_bytes;
  std::vector<Win32CallEvent> api_calls;
  std::vector<Win32ExceptionEvent> exceptions;
  std::vector<BreakpointHit> bp_hits;

  // Sparse checkpoint store + per-interval indexes + deterministic replay log.
  std::vector<ttd_detail::TtdCheckpoint> checkpoints;
  std::unordered_map<uint64_t, std::vector<ttd_detail::StoredPage>> page_versions;
  std::vector<ttd_detail::IntervalIndex> intervals;
  std::vector<ttd_detail::ReplayEvent> replay_events;
  std::vector<std::pair<uint64_t, emu_detail::Win32ForkState>> win32_fork_states;

  // Reusable thread-safe replay cursor state (protected by `replay_mu`).
  mutable std::mutex replay_mu;
  emu_detail::UcGuard replay_uc;
  std::vector<emu_detail::RegMapEntry> replay_rtable;
  std::vector<ttd_detail::MemRegionDesc> replay_layout;
  std::unordered_map<uint64_t, uint32_t> loaded_page_ver;
  ttd_detail::TbDecodeCache replay_tb_cache;
  bool replay_ready = false;
  bool tf_intr_fired = false;
  uint64_t current_step = 0;

  // Replay helpers implemented in `src/emulator/ttd_query.cpp`.
  bool ensure_replay_engine(std::string& out_err);
  bool restore_checkpoint(uint32_t ckpt_idx, std::string& out_err);
  bool seek_locked(uint64_t target_step, std::string& out_err);
  bool apply_replay_event_locked(const ttd_detail::ReplayEvent& ev, std::string& out_err);
  bool apply_layout_locked(const std::vector<ttd_detail::MemRegionDesc>& target_layout, std::string& out_err);
  const ttd_detail::StoredPage* find_page_version(uint64_t page_key, uint32_t ckpt_idx) const;
};

}  // namespace karyo
