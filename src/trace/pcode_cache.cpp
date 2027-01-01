#include "trace_internal.hpp"

#include <opcodes.hh>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace karyo {

namespace {

constexpr size_t kMaxBlockInsns = 32;
constexpr size_t kMaxBlockFetchBytes = 512;

std::string to_lower_ascii(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return out;
}

std::string to_upper_ascii(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
  }
  return out;
}

bool parse_xmm_suffix(std::string_view low, std::string& base_upper, uint64_t& byte_delta, uint32_t& sub_size) {
  // Matches "xmm<N>_hi" (bytes 8..15) and "xmm<N>_32" (bytes 0..3).
  if (low.size() < 7 || low[0] != 'x' || low[1] != 'm' || low[2] != 'm') return false;
  const size_t us = low.rfind('_');
  if (us == std::string_view::npos || us <= 3) return false;
  const std::string_view digits = low.substr(3, us - 3);
  for (char c : digits) {
    if (c < '0' || c > '9') return false;
  }
  const std::string_view suffix = low.substr(us + 1);
  if (suffix == "hi") {
    byte_delta = 8;
    sub_size = 8;
  } else if (suffix == "32") {
    byte_delta = 0;
    sub_size = 4;
  } else {
    return false;
  }
  base_upper = "XMM";
  base_upper.append(digits);
  return true;
}

bool insn_ends_flat_block(const PCodeInsn& pi) {
  for (const auto& op : pi.ops) {
    const auto opc = static_cast<ghidra::OpCode>(op.opcode);
    switch (opc) {
      case ghidra::CPUI_BRANCHIND:
      case ghidra::CPUI_CALL:
      case ghidra::CPUI_CALLIND:
      case ghidra::CPUI_RETURN:
      case ghidra::CPUI_CALLOTHER:
        return true;
      case ghidra::CPUI_BRANCH:
      case ghidra::CPUI_CBRANCH:
        if (!op.inputs.empty() && op.inputs[0].space == VarnodeSpace::Ram) {
          return true;
        }
        break;
      default:
        break;
    }
  }
  return false;
}

std::vector<uint8_t> read_contiguous_code_window(const trace_detail::PagedMemory& mem, VA pc, Arch arch) {
  std::vector<uint8_t> buf;
  buf.reserve(kMaxBlockFetchBytes);

  VA cur = pc;
  const uint64_t x86_limit = uint64_t{1} << 32;
  while (buf.size() < kMaxBlockFetchBytes) {
    const uint64_t page_rem = trace_detail::PagedMemory::kPageSize - (cur & trace_detail::PagedMemory::kPageMask);
    size_t want = std::min<size_t>(kMaxBlockFetchBytes - buf.size(), static_cast<size_t>(page_rem));
    if (arch == Arch::X86) {
      if (cur >= x86_limit) break;
      want = std::min<size_t>(want, static_cast<size_t>(x86_limit - cur));
    }
    if (want == 0) break;

    const size_t prev_sz = buf.size();
    buf.resize(prev_sz + want);
    if (!mem.read_bytes(cur, buf.data() + prev_sz, want)) {
      buf.resize(prev_sz);
      break;
    }
    if (UINT64_MAX - cur < want) break;
    cur += want;
  }
  return buf;
}

}  // namespace

// ---------------------------------------------------------------------------
// TraceSnapshot
// ---------------------------------------------------------------------------

TraceSnapshot TraceSnapshot::from_emulation(const PEImage& image, const EmulationResult& emu,
                                            const OverlayMap* base_overlay) {
  TraceSnapshot snap;
  snap.arch = image.arch();
  snap.entry_pc = emu.final_pc;
  snap.regs = emu.final_regs;
  snap.memory = base_overlay ? base_overlay->clone() : image.base_overlay().clone();
  snap.bp_hits = emu.bp_hits;
  emu.apply_snapshots_to_overlay(snap.memory, MemoryMutability::Mutable, "trace_snap");
  return snap;
}

TraceSnapshot TraceSnapshot::from_ttd(const TtdStateSnapshot& ttd_snap) {
  TraceSnapshot snap;
  snap.arch = ttd_snap.arch;
  snap.entry_pc = ttd_snap.entry_pc;
  snap.regs = ttd_snap.regs;
  snap.memory = ttd_snap.memory.clone();
  snap.cpuid = ttd_snap.cpuid;
  snap.bp_hits = ttd_snap.bp_hits;
  snap.tags["ttd_step"] = ttd_snap.step;
  return snap;
}

// ---------------------------------------------------------------------------
// PCodeTraceCache & PCodeTraceCache::Impl
// ---------------------------------------------------------------------------

PCodeTraceCache::Impl::Impl(Arch a) : arch(a), sleigh(a) {
  if (auto vn = sleigh.register_varnode(ip_reg_name(arch))) {
    ip_reg_offset = vn->offset;
    ip_reg_size = vn->size;
  } else {
    ip_reg_offset = (arch == Arch::X86_64) ? 0x288ULL : 0x284ULL;
    ip_reg_size = (arch == Arch::X86_64) ? 8u : 4u;
  }
}

std::optional<trace_detail::ResolvedRegSlot> PCodeTraceCache::Impl::resolve_reg(std::string_view name) {
  if (name.empty()) return std::nullopt;
  const std::string low = to_lower_ascii(name);

  std::lock_guard<std::mutex> lk(mu);
  if (auto it = reg_slot_cache.find(low); it != reg_slot_cache.end()) {
    return it->second;
  }

  std::optional<trace_detail::ResolvedRegSlot> resolved;
  if (low == "eflags" || low == "rflags" || low == "flags") {
    resolved = trace_detail::ResolvedRegSlot{0x280ULL, (arch == Arch::X86_64) ? 8u : 4u,
                                             /*is_eflags=*/true, /*is_ip=*/false};
  } else if ((arch == Arch::X86_64 && (low == "rip" || low == "eip")) || (arch == Arch::X86 && low == "eip")) {
    const uint32_t sz = (low == "rip") ? 8u : 4u;
    resolved = trace_detail::ResolvedRegSlot{ip_reg_offset, sz, /*is_eflags=*/false, /*is_ip=*/true};
  } else if (low == "gs_base") {
    if (auto vn = sleigh.register_varnode("GS_OFFSET")) {
      resolved = trace_detail::ResolvedRegSlot{vn->offset, vn->size, false, false};
    }
  } else if (low == "fs_base") {
    if (auto vn = sleigh.register_varnode("FS_OFFSET")) {
      resolved = trace_detail::ResolvedRegSlot{vn->offset, vn->size, false, false};
    }
  } else {
    std::string xmm_base;
    uint64_t byte_delta = 0;
    uint32_t sub_size = 0;
    if (parse_xmm_suffix(low, xmm_base, byte_delta, sub_size)) {
      if (auto vn = sleigh.register_varnode(xmm_base); vn && byte_delta + sub_size <= vn->size) {
        resolved = trace_detail::ResolvedRegSlot{vn->offset + byte_delta, sub_size, false, false};
      }
    }
    if (!resolved) {
      const std::string upper = to_upper_ascii(name);
      if (auto vn = sleigh.register_varnode(upper)) {
        resolved = trace_detail::ResolvedRegSlot{vn->offset, vn->size, false, false};
      } else if (auto vn_low = sleigh.register_varnode(low)) {
        resolved = trace_detail::ResolvedRegSlot{vn_low->offset, vn_low->size, false, false};
      }
    }
  }

  if (resolved) {
    reg_slot_cache.emplace(low, *resolved);
  }
  return resolved;
}

const std::string& PCodeTraceCache::Impl::userop_name(uint16_t idx) {
  std::lock_guard<std::mutex> lk(mu);
  auto it = userop_names.find(idx);
  if (it != userop_names.end()) {
    return it->second;
  }
  auto [ins_it, _] = userop_names.emplace(idx, sleigh.userop_name(idx));
  return ins_it->second;
}

void PCodeTraceCache::Impl::clear() {
  std::lock_guard<std::mutex> lk(mu);
  blocks.clear();
  single_blocks.clear();
  total_insns = 0;
}

std::shared_ptr<const trace_detail::FlatBlock> PCodeTraceCache::Impl::get_or_lift_block(
    VA pc, const trace_detail::PagedMemory& mem, uint64_t& cold_lifts, double& lift_ms, bool single_insn) {
  pc = trace_detail::mask_va(pc, arch);

  {
    std::lock_guard<std::mutex> lk(mu);
    auto& table = single_insn ? single_blocks : blocks;
    if (auto it = table.find(pc); it != table.end()) {
      const auto& cached = it->second;
      if (!cached->code_bytes.empty()) {
        uint8_t probe[512];
        const size_t n = cached->code_bytes.size();
        if (n <= sizeof(probe) && mem.read_bytes(pc, probe, n) &&
            std::memcmp(probe, cached->code_bytes.data(), n) == 0) {
          return cached;
        }
      }
    }
  }

  const auto t0 = std::chrono::steady_clock::now();

  std::vector<uint8_t> code_bytes = read_contiguous_code_window(mem, pc, arch);
  if (code_bytes.empty()) {
    const auto t1 = std::chrono::steady_clock::now();
    lift_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return nullptr;
  }

  std::vector<uint8_t> window_copy = code_bytes;
  OverlayMap tmp_ov;
  tmp_ov.add_region(pc, std::move(code_bytes), MemoryMutability::Constant, "trace_block");

  const size_t max_insns = single_insn ? 1u : kMaxBlockInsns;
  std::vector<PCodeInsn> raw_insns;
  std::vector<bool> insn_terminates;
  raw_insns.reserve(max_insns);
  insn_terminates.reserve(max_insns);

  size_t total_code_len = 0;
  {
    std::lock_guard<std::mutex> lk(mu);
    VA cur_va = pc;
    for (size_t i = 0; i < max_insns; ++i) {
      if (!tmp_ov.is_mapped(cur_va, 1)) break;
      PCodeInsn pi;
      try {
        pi = sleigh.lift_insn(tmp_ov, cur_va);
      } catch (const std::exception&) {
        break;
      }
      if (pi.length == 0) break;

      // Collapse SLEIGH's multi-branch `cpuid_*` RAM-pointer dispatch into a single canonical
      // `CPUI_CALLOTHER("cpuid")` op handled directly by `run_trace_stepper`.
      for (const auto& op : pi.ops) {
        if (op.opcode == ghidra::CPUI_CALLOTHER && !op.inputs.empty() && op.inputs[0].space == VarnodeSpace::Const &&
            sleigh.userop_name(static_cast<uint32_t>(op.inputs[0].offset)) == "cpuid") {
          PCodeOp canon;
          canon.opcode = ghidra::CPUI_CALLOTHER;
          canon.inputs.push_back(op.inputs[0]);
          pi.ops.clear();
          pi.ops.push_back(std::move(canon));
          break;
        }
      }

      const bool terminates = single_insn || insn_ends_flat_block(pi);
      const VA next_va = trace_detail::mask_va(cur_va + pi.length, arch);
      total_code_len += pi.length;
      raw_insns.push_back(std::move(pi));
      insn_terminates.push_back(terminates);

      if (terminates || next_va <= cur_va) break;
      cur_va = next_va;
    }
  }

  if (raw_insns.empty()) {
    const auto t1 = std::chrono::steady_clock::now();
    lift_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return nullptr;
  }

  static const std::unordered_set<uint64_t> kCoreFlagOffs = {
      X86FlagOffsets::kCF, X86FlagOffsets::kPF, X86FlagOffsets::kAF,
      X86FlagOffsets::kZF, X86FlagOffsets::kSF, X86FlagOffsets::kOF,
  };
  std::vector<PCodeInsn*> ptrs;
  ptrs.reserve(raw_insns.size());
  for (auto& pi : raw_insns) {
    ptrs.push_back(&pi);
  }
  eliminate_dead_pcode_ops(ptrs, kCoreFlagOffs, /*flags_live_at_exit=*/true);

  auto blk = std::make_shared<trace_detail::FlatBlock>();
  blk->start_va = pc;
  const size_t keep_len = std::min(total_code_len, window_copy.size());
  blk->code_bytes.assign(window_copy.begin(), window_copy.begin() + static_cast<std::ptrdiff_t>(keep_len));
  blk->insns.reserve(raw_insns.size());

  size_t est_ops = 0;
  for (const auto& pi : raw_insns)
    est_ops += pi.ops.size();
  blk->ops.reserve(est_ops);

  for (size_t ii = 0; ii < raw_insns.size(); ++ii) {
    const PCodeInsn& pi = raw_insns[ii];

    // Pack all Unique varnode byte intervals for this instruction into compact byte offsets.
    std::vector<VarnodeByteSlot> raw_uniqs;
    for (const auto& op : pi.ops) {
      if (op.output && op.output->space == VarnodeSpace::Unique && op.output->size > 0) {
        raw_uniqs.push_back(VarnodeByteSlot{op.output->offset, op.output->size, {}});
      }
      for (const auto& in : op.inputs) {
        if (in.space == VarnodeSpace::Unique && in.size > 0) {
          raw_uniqs.push_back(VarnodeByteSlot{in.offset, in.size, {}});
        }
      }
    }
    const std::vector<VarnodeByteSlot> merged = merge_varnode_byte_intervals(std::move(raw_uniqs));
    std::vector<uint16_t> compact_base(merged.size(), 0);
    uint32_t total_uniq = 0;
    for (size_t k = 0; k < merged.size(); ++k) {
      if (total_uniq + merged[k].size > UINT16_MAX) {
        throw std::runtime_error("Instruction Unique temp space exceeds 64KB");
      }
      compact_base[k] = static_cast<uint16_t>(total_uniq);
      total_uniq += merged[k].size;
    }

    auto map_unique = [&](uint64_t raw_off) -> uint16_t {
      auto it = std::upper_bound(merged.begin(), merged.end(), raw_off,
                                 [](uint64_t v, const VarnodeByteSlot& s) { return v < s.offset; });
      if (it == merged.begin()) return 0;
      const size_t idx = static_cast<size_t>(std::distance(merged.begin(), std::prev(it)));
      return static_cast<uint16_t>(compact_base[idx] + (raw_off - merged[idx].offset));
    };

    auto flatten_vn = [&](const PCodeVarnode& vn) -> trace_detail::FlatVarnode {
      trace_detail::FlatVarnode fv;
      fv.space = vn.space;
      fv.size = static_cast<uint8_t>(std::min<uint32_t>(vn.size, 255u));
      fv.offset = vn.offset;
      if (vn.space == VarnodeSpace::Unique) {
        fv.unique_off = map_unique(vn.offset);
      }
      return fv;
    };

    trace_detail::FlatInsn fi;
    fi.va = pi.va;
    fi.length = pi.length;
    fi.op_begin = static_cast<uint32_t>(blk->ops.size());
    fi.uniq_bytes = static_cast<uint16_t>(total_uniq);
    fi.has_intra_branch = false;
    fi.ends_block = insn_terminates[ii];

    for (const auto& op : pi.ops) {
      trace_detail::FlatOp fop{};
      fop.opcode = op.opcode;
      if (op.output) {
        fop.has_output = 1;
        fop.out = flatten_vn(*op.output);
      }

      const auto opc = static_cast<ghidra::OpCode>(op.opcode);
      if ((opc == ghidra::CPUI_STORE || (op.output && op.output->space == VarnodeSpace::Ram)) &&
          ii + 1 < raw_insns.size()) {
        blk->has_early_store = true;
      }
      if (opc == ghidra::CPUI_CALLOTHER) {
        if (!op.inputs.empty()) {
          fop.userop_idx = static_cast<uint16_t>(op.inputs[0].offset);
          const size_t nargs = std::min<size_t>(op.inputs.size() - 1, 3);
          fop.num_inputs = static_cast<uint8_t>(nargs);
          for (size_t k = 0; k < nargs; ++k) {
            fop.in[k] = flatten_vn(op.inputs[k + 1]);
          }
        }
      } else {
        const size_t nargs = std::min<size_t>(op.inputs.size(), 3);
        fop.num_inputs = static_cast<uint8_t>(nargs);
        for (size_t k = 0; k < nargs; ++k) {
          fop.in[k] = flatten_vn(op.inputs[k]);
        }
        if (opc == ghidra::CPUI_SUBPIECE && op.inputs.size() >= 2) {
          fop.aux_bytes = op.inputs[1].offset;
        } else if (opc == ghidra::CPUI_PIECE && op.inputs.size() >= 2) {
          fop.aux_bytes = op.inputs[1].size;
        } else if ((opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH) && !op.inputs.empty() &&
                   op.inputs[0].space == VarnodeSpace::Const) {
          // Pre-sign-extend narrow SLEIGH relative branch deltas to 64-bit signed offsets.
          fop.in[0].offset = static_cast<uint64_t>(sext_pcode_rel(op.inputs[0]));
          fop.in[0].size = 8;
          fi.has_intra_branch = true;
        }
      }
      blk->ops.push_back(fop);
    }

    fi.op_end = static_cast<uint32_t>(blk->ops.size());
    blk->insns.push_back(fi);
  }

  const size_t lifted_insns = blk->insns.size();
  std::shared_ptr<const trace_detail::FlatBlock> result = blk;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto& table = single_insn ? single_blocks : blocks;
    auto it = table.find(pc);
    if (it == table.end()) {
      table.emplace(pc, result);
      if (!single_insn) {
        total_insns += lifted_insns;
      }
    } else {
      if (!single_insn) {
        total_insns -= it->second->insns.size();
        total_insns += lifted_insns;
      }
      it->second = result;
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  cold_lifts += lifted_insns;
  lift_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  return result;
}

PCodeTraceCache::PCodeTraceCache(Arch arch) : arch_(arch), impl_(std::make_unique<Impl>(arch)) {}

PCodeTraceCache::~PCodeTraceCache() = default;

void PCodeTraceCache::clear() {
  impl_->clear();
}

size_t PCodeTraceCache::cached_blocks() const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->blocks.size();
}

size_t PCodeTraceCache::cached_insns() const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->total_insns;
}

// ---------------------------------------------------------------------------
// PagedMemory
// ---------------------------------------------------------------------------

namespace trace_detail {

void PagedMemory::init_from_overlay(const OverlayMap& ov, Arch arch) {
  arch_ = arch;
  base_pages_.clear();
  dirty_pages_.clear();
  active_pages_.clear();
  dirty_keys_.clear();
  rd_tlb_key_ = UINT64_MAX;
  rd_tlb_ptr_ = nullptr;
  wr_tlb_key_ = UINT64_MAX;
  wr_tlb_ptr_ = nullptr;

  // Apply overlay regions in layer order so later layers overwrite earlier ones at byte granularity.
  for (const auto& reg : ov.regions()) {
    const size_t n = reg.data.size();
    if (n == 0) continue;
    size_t i = 0;
    while (i < n) {
      const VA cur = mask_va(reg.va + i, arch_);
      const uint64_t key = cur >> kPageShift;
      const uint64_t off = cur & kPageMask;
      const size_t chunk = std::min<size_t>(n - i, kPageSize - static_cast<size_t>(off));
      auto& page = base_pages_[key];
      std::memcpy(page.data() + off, reg.data.data() + i, chunk);
      i += chunk;
    }
  }

  active_pages_.reserve(base_pages_.size());
  for (auto& [key, page] : base_pages_) {
    active_pages_.emplace(key, page.data());
  }
}

void PagedMemory::reset_dirty() {
  for (uint64_t key : dirty_keys_) {
    auto bit = base_pages_.find(key);
    if (bit != base_pages_.end()) {
      active_pages_[key] = bit->second.data();
    } else {
      active_pages_.erase(key);
    }
  }
  dirty_pages_.clear();
  dirty_keys_.clear();
  rd_tlb_key_ = UINT64_MAX;
  rd_tlb_ptr_ = nullptr;
  wr_tlb_key_ = UINT64_MAX;
  wr_tlb_ptr_ = nullptr;
}

void PagedMemory::commit_dirty_to_base() {
  for (uint64_t key : dirty_keys_) {
    auto dit = dirty_pages_.find(key);
    if (dit != dirty_pages_.end()) {
      auto& base_pg = base_pages_[key];
      base_pg = dit->second;
      active_pages_[key] = base_pg.data();
    }
  }
  dirty_pages_.clear();
  dirty_keys_.clear();
  rd_tlb_key_ = UINT64_MAX;
  rd_tlb_ptr_ = nullptr;
  wr_tlb_key_ = UINT64_MAX;
  wr_tlb_ptr_ = nullptr;
}

OverlayMap PagedMemory::to_overlay() const {
  std::vector<uint64_t> keys;
  keys.reserve(base_pages_.size());
  for (const auto& [k, _] : base_pages_)
    keys.push_back(k);
  std::sort(keys.begin(), keys.end());

  OverlayMap ov;
  size_t i = 0;
  while (i < keys.size()) {
    size_t j = i + 1;
    while (j < keys.size() && keys[j] == keys[j - 1] + 1)
      ++j;
    const VA start_va = keys[i] << kPageShift;
    std::vector<uint8_t> buf((j - i) * kPageSize);
    for (size_t k = i; k < j; ++k) {
      const auto& pg = base_pages_.at(keys[k]);
      std::memcpy(buf.data() + (k - i) * kPageSize, pg.data(), kPageSize);
    }
    ov.add_region(start_va, std::move(buf), MemoryMutability::Mutable, "oracle_checkpoint");
    i = j;
  }
  return ov;
}

uint8_t* PagedMemory::ensure_writable_page(uint64_t page_key) {
  if (auto dit = dirty_pages_.find(page_key); dit != dirty_pages_.end()) {
    return dit->second.data();
  }
  auto bit = base_pages_.find(page_key);
  if (bit == base_pages_.end()) {
    return nullptr;
  }
  auto [dit, _] = dirty_pages_.emplace(page_key, bit->second);
  dirty_keys_.push_back(page_key);
  uint8_t* ptr = dit->second.data();
  active_pages_[page_key] = ptr;
  if (rd_tlb_key_ == page_key) {
    rd_tlb_ptr_ = ptr;
  }
  return ptr;
}

bool PagedMemory::read_bytes(VA va, uint8_t* dst, size_t n) const {
  if (n == 0) return true;
  size_t i = 0;
  while (i < n) {
    const VA cur = mask_va(va + i, arch_);
    const uint64_t key = cur >> kPageShift;
    const uint64_t off = cur & kPageMask;
    const size_t chunk = std::min<size_t>(n - i, kPageSize - static_cast<size_t>(off));

    const uint8_t* page_ptr = nullptr;
    if (key == rd_tlb_key_ && rd_tlb_ptr_ != nullptr) {
      page_ptr = rd_tlb_ptr_;
    } else {
      auto it = active_pages_.find(key);
      if (it == active_pages_.end()) return false;
      page_ptr = it->second;
      rd_tlb_key_ = key;
      rd_tlb_ptr_ = page_ptr;
    }
    std::memcpy(dst + i, page_ptr + off, chunk);
    i += chunk;
  }
  return true;
}

bool PagedMemory::write_bytes(VA va, const uint8_t* src, size_t n) {
  if (n == 0) return true;

  // Verify all spanned pages are mapped before performing a cross-page write.
  const VA first_va = mask_va(va, arch_);
  if (n > kPageSize - static_cast<size_t>(first_va & kPageMask)) {
    size_t probe = 0;
    while (probe < n) {
      const VA cur = mask_va(va + probe, arch_);
      const uint64_t key = cur >> kPageShift;
      const uint64_t off = cur & kPageMask;
      if (active_pages_.find(key) == active_pages_.end()) return false;
      probe += std::min<size_t>(n - probe, kPageSize - static_cast<size_t>(off));
    }
  }

  size_t i = 0;
  while (i < n) {
    const VA cur = mask_va(va + i, arch_);
    const uint64_t key = cur >> kPageShift;
    const uint64_t off = cur & kPageMask;
    const size_t chunk = std::min<size_t>(n - i, kPageSize - static_cast<size_t>(off));

    uint8_t* page_ptr = nullptr;
    if (key == wr_tlb_key_ && wr_tlb_ptr_ != nullptr) {
      page_ptr = wr_tlb_ptr_;
    } else {
      page_ptr = ensure_writable_page(key);
      if (!page_ptr) return false;
      wr_tlb_key_ = key;
      wr_tlb_ptr_ = page_ptr;
    }
    std::memcpy(page_ptr + off, src + i, chunk);
    i += chunk;
  }
  return true;
}

// ---------------------------------------------------------------------------
// RegFile
// ---------------------------------------------------------------------------

uint64_t RegFile::pack_eflags() const {
  uint64_t eflags = 0x2ULL;  // Reserved bit 1 is always set on x86/x86-64.
  auto bit = [&](uint64_t off, unsigned pos) {
    if (bytes[off] & 1u) eflags |= (1ULL << pos);
  };
  bit(X86FlagOffsets::kCF, 0);
  bit(X86FlagOffsets::kPF, 2);
  bit(X86FlagOffsets::kAF, 4);
  bit(X86FlagOffsets::kZF, 6);
  bit(X86FlagOffsets::kSF, 7);
  bit(X86FlagOffsets::kTF, 8);
  bit(X86FlagOffsets::kIF, 9);
  bit(X86FlagOffsets::kDF, 10);
  bit(X86FlagOffsets::kOF, 11);
  return eflags;
}

void RegFile::unpack_eflags(uint64_t eflags) {
  auto set_bit = [&](uint64_t off, unsigned pos) { bytes[off] = static_cast<uint8_t>((eflags >> pos) & 1ULL); };
  set_bit(X86FlagOffsets::kCF, 0);
  set_bit(X86FlagOffsets::kPF, 2);
  set_bit(X86FlagOffsets::kAF, 4);
  set_bit(X86FlagOffsets::kZF, 6);
  set_bit(X86FlagOffsets::kSF, 7);
  set_bit(X86FlagOffsets::kTF, 8);
  set_bit(X86FlagOffsets::kIF, 9);
  set_bit(X86FlagOffsets::kDF, 10);
  set_bit(X86FlagOffsets::kOF, 11);
}

void RegFile::load_from_snapshot(const TraceSnapshot& snap, PCodeTraceCache::Impl& cache) {
  clear();
  write_u64(cache.ip_reg_offset, static_cast<uint8_t>(cache.ip_reg_size), mask_va(snap.entry_pc, cache.arch));
  for (const auto& [name, val] : snap.regs) {
    auto slot = cache.resolve_reg(name);
    if (!slot) continue;
    if (slot->is_eflags) {
      unpack_eflags(val);
    } else if (!slot->is_ip) {
      const uint8_t w = static_cast<uint8_t>(std::min<uint32_t>(slot->size, 8u));
      write_u64(slot->offset, w, val);
    }
  }
  if (snap.entry_pc == 0) {
    // Allow snapshot regs to supply rip/eip when entry_pc was left at 0.
    for (const auto& [name, val] : snap.regs) {
      auto slot = cache.resolve_reg(name);
      if (slot && slot->is_ip) {
        write_u64(cache.ip_reg_offset, static_cast<uint8_t>(cache.ip_reg_size), mask_va(val, cache.arch));
        break;
      }
    }
  }
}

void RegFile::export_canonical_regs(PCodeTraceCache::Impl& cache, std::map<std::string, uint64_t>& out) const {
  out.clear();
  const Arch arch = cache.arch;
  for (const auto& desc : gpr_layout(arch)) {
    out[to_lower_ascii(desc.name)] = read_u64(desc.sleigh_offset, static_cast<uint8_t>(desc.width_bytes));
  }
  if (arch == Arch::X86_64) {
    out["rip"] = read_u64(cache.ip_reg_offset, 8);
  } else {
    out["eip"] = read_u64(cache.ip_reg_offset, 4);
  }
  out["eflags"] = pack_eflags();
  auto export_opt_reg = [&](const std::string& name) {
    if (auto slot = cache.resolve_reg(name)) {
      const uint8_t w = static_cast<uint8_t>(std::min<uint32_t>(slot->size, 8u));
      out[name] = read_u64(slot->offset, w);
    }
  };
  if (arch == Arch::X86_64) {
    export_opt_reg("gs_base");
    export_opt_reg("fs_base");
  } else {
    export_opt_reg("fs_base");
    export_opt_reg("gs_base");
  }
  const int max_xmm = (arch == Arch::X86_64) ? 16 : 8;
  for (int i = 0; i < max_xmm; ++i) {
    const std::string base = "xmm" + std::to_string(i);
    export_opt_reg(base);
    export_opt_reg(base + "_hi");
  }
}

}  // namespace trace_detail

}  // namespace karyo
