#include "trace_internal.hpp"

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/ArrayRef.h>

#include <opcodes.hh>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <random>
#include <sstream>
#include <stdexcept>

namespace karyo {

namespace trace_detail {

namespace {

constexpr size_t kMaxVnBytes = 64;

enum class VnStatus : uint8_t {
  Ok = 0,
  Unmapped = 1,
  Unsupported = 2,
};

std::string format_hex_va(VA va) {
  std::ostringstream oss;
  oss << "0x" << std::hex << va;
  return oss.str();
}

std::string format_unsupported_op(const FlatOp& op, VA va) {
  std::ostringstream oss;
  oss << "unsupported P-Code op " << SleighEngine::opcode_name(op.opcode) << " (opcode=" << op.opcode
      << ", inputs=" << static_cast<unsigned>(op.num_inputs) << ", out_bytes=" << static_cast<unsigned>(op.out.size)
      << ") at " << format_hex_va(va);
  return oss.str();
}

inline VnStatus read_vn_bytes(const FlatVarnode& vn, uint8_t* dst, const RegFile& regs, const uint8_t* uniq,
                              const PagedMemory& mem, Arch arch) {
  const uint8_t sz = vn.size;
  if (sz == 0) return VnStatus::Ok;
  if (sz > kMaxVnBytes) return VnStatus::Unsupported;
  switch (vn.space) {
    case VarnodeSpace::Const: {
      std::memset(dst, 0, sz);
      const uint8_t n = (sz > 8) ? 8 : sz;
      std::memcpy(dst, &vn.offset, n);
      return VnStatus::Ok;
    }
    case VarnodeSpace::Register:
      regs.read_bytes(vn.offset, dst, sz);
      return VnStatus::Ok;
    case VarnodeSpace::Unique:
      std::memcpy(dst, uniq + vn.unique_off, sz);
      return VnStatus::Ok;
    case VarnodeSpace::Ram:
      return mem.read_bytes(mask_va(vn.offset, arch), dst, sz) ? VnStatus::Ok : VnStatus::Unmapped;
    case VarnodeSpace::Other:
      return VnStatus::Unsupported;
  }
  return VnStatus::Unsupported;
}

inline VnStatus write_vn_bytes(const FlatVarnode& vn, const uint8_t* src, RegFile& regs, uint8_t* uniq,
                               PagedMemory& mem, Arch arch) {
  const uint8_t sz = vn.size;
  if (sz == 0) return VnStatus::Ok;
  if (sz > kMaxVnBytes) return VnStatus::Unsupported;
  switch (vn.space) {
    case VarnodeSpace::Register:
      regs.write_bytes(vn.offset, src, sz);
      return VnStatus::Ok;
    case VarnodeSpace::Unique:
      std::memcpy(uniq + vn.unique_off, src, sz);
      return VnStatus::Ok;
    case VarnodeSpace::Ram:
      return mem.write_bytes(mask_va(vn.offset, arch), src, sz) ? VnStatus::Ok : VnStatus::Unmapped;
    case VarnodeSpace::Const:
    case VarnodeSpace::Other:
      return VnStatus::Unsupported;
  }
  return VnStatus::Unsupported;
}

inline void clear_vn_taint(TaintState& taint, const FlatVarnode& vn, Arch arch) {
  if (vn.size == 0) return;
  switch (vn.space) {
    case VarnodeSpace::Register:
      taint.clear_reg_taint(vn.offset, vn.size);
      break;
    case VarnodeSpace::Unique:
      taint.clear_unique_taint(vn.unique_off, vn.size);
      break;
    case VarnodeSpace::Ram:
      taint.clear_mem_taint(mask_va(vn.offset, arch), vn.size);
      break;
    default:
      break;
  }
}

inline llvm::APInt bytes_to_apint(const uint8_t* buf, uint8_t size_bytes) {
  const unsigned bits = static_cast<unsigned>(size_bytes) * 8u;
  uint64_t words[8]{};
  const unsigned num_words = (static_cast<unsigned>(size_bytes) + 7u) / 8u;
  std::memcpy(words, buf, size_bytes);
  return llvm::APInt(bits, llvm::ArrayRef<uint64_t>(words, num_words));
}

inline void apint_to_bytes(const llvm::APInt& v, uint8_t* dst, uint8_t size_bytes) {
  std::memset(dst, 0, size_bytes);
  const uint64_t* raw = v.getRawData();
  const size_t avail = static_cast<size_t>(v.getNumWords()) * sizeof(uint64_t);
  std::memcpy(dst, raw, std::min<size_t>(size_bytes, avail));
}

bool is_div_or_rem_opcode(uint32_t opcode) {
  switch (static_cast<ghidra::OpCode>(opcode)) {
    case ghidra::CPUI_INT_DIV:
    case ghidra::CPUI_INT_REM:
    case ghidra::CPUI_INT_SDIV:
    case ghidra::CPUI_INT_SREM:
      return true;
    default:
      return false;
  }
}

bool write_hits_watch_addr(VA addr, uint8_t size, VA watch_addr, Arch arch) {
  if (size == 0) return false;
  if (arch == Arch::X86 && addr + size > (uint64_t{1} << 32)) {
    for (uint8_t i = 0; i < size; ++i) {
      if (mask_va(addr + i, arch) == watch_addr) return true;
    }
    return false;
  }
  return watch_addr >= addr && (watch_addr - addr) < size;
}

}  // namespace

uint32_t apply_inject_now(Arch arch, const InjectSpec& inj, llvm::Value* sym_arg, bool apply_concrete_always,
                          RegFile& regs, PagedMemory& mem, PCodeTraceCache::Impl& cache, TaintState* taint,
                          std::string* err_out) {
  const uint32_t bytes = inj.bit_width / 8u;
  if (bytes == 0 || bytes > 8) {
    if (err_out) *err_out = "InjectSpec '" + inj.name + "' has unsupported bit_width";
    return 0;
  }
  const bool do_concrete = apply_concrete_always || inj.override_snapshot;
  const uint64_t val = mask_bits(inj.concrete_value, inj.bit_width);

  if (inj.kind == InjectKind::Reg) {
    auto slot = cache.resolve_reg(inj.reg_name);
    if (!slot.has_value()) {
      if (err_out) *err_out = "InjectSpec '" + inj.name + "' references unknown register '" + inj.reg_name + "'";
      return 0;
    }
    if (slot->is_eflags) {
      if (do_concrete) {
        const uint64_t next_v = inj.xor_delta ? (regs.pack_eflags() ^ val) : val;
        regs.unpack_eflags(inj.xor_delta ? next_v : mask_bits(next_v, inj.bit_width));
      }
      if (taint != nullptr && sym_arg != nullptr) {
        taint->set_eflags_taint(sym_arg);
      }
    } else {
      const uint32_t write_sz = std::min<uint32_t>(bytes, slot->size);
      if (do_concrete) {
        const uint64_t cur = regs.read_u64(slot->offset, static_cast<uint8_t>(write_sz));
        const uint64_t next_v = inj.xor_delta ? (cur ^ val) : val;
        regs.write_u64(slot->offset, static_cast<uint8_t>(write_sz), mask_bits(next_v, write_sz * 8u));
      }
      if (taint != nullptr && sym_arg != nullptr) {
        taint->set_reg_taint(slot->offset, write_sz, sym_arg);
      }
    }
    return 1;
  }

  const VA va = mask_va(inj.addr, arch);
  if (do_concrete) {
    uint64_t next_v = val;
    if (inj.xor_delta) {
      uint64_t cur = 0;
      if (!mem.read_u64(va, static_cast<uint8_t>(bytes), cur)) {
        if (err_out) *err_out = "InjectSpec '" + inj.name + "' targets unmapped memory";
        return 0;
      }
      next_v = cur ^ val;
    }
    uint8_t buf[8]{};
    store_le_u64(buf, static_cast<uint8_t>(bytes), mask_bits(next_v, inj.bit_width));
    if (!mem.write_bytes(va, buf, bytes)) {
      if (err_out) *err_out = "InjectSpec '" + inj.name + "' targets unmapped memory";
      return 0;
    }
  }
  if (taint != nullptr && sym_arg != nullptr) {
    taint->set_mem_taint(va, bytes, sym_arg);
  }
  return 1;
}

constexpr uint32_t pack_le4(const char s[5]) {
  return static_cast<uint32_t>(static_cast<uint8_t>(s[0])) | (static_cast<uint32_t>(static_cast<uint8_t>(s[1])) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(s[2])) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(s[3])) << 24);
}

std::array<uint32_t, 4> default_x86_cpuid(uint32_t leaf, uint32_t subleaf) {
  constexpr uint32_t kExtBase = uint32_t{1} << 31;
  switch (leaf) {
    case 0u:
      return {0x0Du, pack_le4("Genu"), pack_le4("ntel"), pack_le4("ineI")};
    case 1u: {
      // Haswell signature + SSE3/PCLMULQDQ/SSSE3/SSE4.1/SSE4.2/MOVBE/POPCNT/AES-NI/XSAVE/OSXSAVE/AVX/F16C/RDRAND.
      constexpr uint32_t kEax = (0x3u << 16) | (0x6u << 8) | 0xC3u;
      constexpr uint32_t kEbx = (0x10u << 16) | (0x8u << 8);
      constexpr uint32_t kEcx = (1u << 0) | (1u << 1) | (1u << 9) | (1u << 12) | (1u << 13) | (1u << 19) | (1u << 20) |
                                (1u << 22) | (1u << 23) | (1u << 25) | (1u << 26) | (1u << 27) | (1u << 28) |
                                (1u << 29) | (1u << 30);
      constexpr uint32_t kEdx = (1u << 0) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 8) | (1u << 11) | (1u << 15) |
                                (1u << 23) | (1u << 24) | (1u << 25) | (1u << 26);
      return {kEax, kEbx, kEcx, kEdx};
    }
    case 7u:
      if (subleaf == 0u) {
        // FSGSBASE / BMI1 / AVX2 / SMEP / BMI2 / ERMS / RDSEED.
        constexpr uint32_t kEbx = (1u << 0) | (1u << 3) | (1u << 5) | (1u << 7) | (1u << 8) | (1u << 9) | (1u << 18);
        return {0u, kEbx, 0u, 0u};
      }
      return {0u, 0u, 0u, 0u};
    case kExtBase:
      return {kExtBase | 8u, 0u, 0u, 0u};
    case kExtBase | 1u: {
      // LAHF_LM / LZCNT (ECX), SYSCALL / NX / RDTSCP / LM (EDX).
      constexpr uint32_t kEcx = (1u << 0) | (1u << 5);
      constexpr uint32_t kEdx = (1u << 11) | (1u << 20) | (1u << 27) | (1u << 29);
      return {0u, 0u, kEcx, kEdx};
    }
    default:
      return {0u, 0u, 0u, 0u};
  }
}

uint64_t deterministic_rdrand_u64(uint64_t step, VA pc, bool is_rdseed) {
  std::seed_seq seq{static_cast<uint32_t>(step), static_cast<uint32_t>(step >> 32), static_cast<uint32_t>(pc),
                    static_cast<uint32_t>(pc >> 32), static_cast<uint32_t>(is_rdseed ? 2u : 1u)};
  std::mt19937_64 rng(seq);
  return rng();
}

class TracePcHookContext final : public PcHookContext {
 public:
  TracePcHookContext(Arch arch, PCodeTraceCache::Impl& cache, PagedMemory& mem, RegFile& regs, TaintState* taint, VA pc,
                     uint64_t hit_count, uint64_t step, bool allow_tainted,
                     const std::unordered_set<uint64_t>& code_pages, bool& modified_code)
      : arch_(arch),
        cache_(cache),
        mem_(mem),
        regs_(regs),
        taint_(taint),
        pc_(pc),
        hit_count_(hit_count),
        step_(step),
        allow_tainted_(allow_tainted),
        code_pages_(code_pages),
        modified_code_(modified_code) {}

  Arch arch() const override { return arch_; }
  VA pc() const override { return pc_; }
  uint64_t hit_count() const override { return hit_count_; }
  uint64_t step() const override { return step_; }

  uint64_t read_reg(std::string_view name) const override {
    auto slot = cache_.resolve_reg(std::string(name));
    if (!slot.has_value()) {
      throw std::invalid_argument("PcHookContext::read_reg: unknown register '" + std::string(name) + "'");
    }
    if (slot->is_eflags) {
      if (taint_ != nullptr && !allow_tainted_) {
        static constexpr uint64_t kFlags[] = {X86FlagOffsets::kCF, X86FlagOffsets::kPF, X86FlagOffsets::kAF,
                                              X86FlagOffsets::kZF, X86FlagOffsets::kSF, X86FlagOffsets::kTF,
                                              X86FlagOffsets::kIF, X86FlagOffsets::kDF, X86FlagOffsets::kOF};
        for (uint64_t fo : kFlags) {
          if (taint_->is_reg_tainted(fo, 1)) {
            throw std::runtime_error("pc_hook at " + format_hex_va(pc_) +
                                     " read tainted eflags (set allow_tainted_inputs=true to permit)");
          }
        }
      }
      const uint64_t ef = regs_.pack_eflags();
      return (arch_ == Arch::X86) ? (ef & 0xFFFFFFFFULL) : ef;
    }
    if (taint_ != nullptr && !allow_tainted_ && taint_->is_reg_tainted(slot->offset, slot->size)) {
      throw std::runtime_error("pc_hook at " + format_hex_va(pc_) + " read tainted register '" + std::string(name) +
                               "' (set allow_tainted_inputs=true to permit)");
    }
    return regs_.read_u64(slot->offset, static_cast<uint8_t>(std::min<uint32_t>(slot->size, 8u)));
  }

  void write_reg(std::string_view name, uint64_t value) override {
    auto slot = cache_.resolve_reg(std::string(name));
    if (!slot.has_value()) {
      throw std::invalid_argument("PcHookContext::write_reg: unknown register '" + std::string(name) + "'");
    }
    if (slot->is_ip) {
      set_pc((slot->size == 4u) ? (value & 0xFFFFFFFFULL) : value);
      return;
    }
    if (slot->is_eflags) {
      regs_.unpack_eflags(value);
      if (taint_ != nullptr) taint_->set_eflags_taint(nullptr);
      return;
    }
    const uint8_t sz = static_cast<uint8_t>(std::min<uint32_t>(slot->size, 8u));
    regs_.write_u64(slot->offset, sz, value);
    if (taint_ != nullptr) {
      taint_->clear_reg_taint(slot->offset, sz);
    }
    FlatVarnode vn{VarnodeSpace::Register, sz, 0, slot->offset};
    if (arch_ == Arch::X86_64 && TaintState::is_x64_gpr32_reg_vn(vn)) {
      regs_.write_u64(slot->offset + 4, 4, 0);
      if (taint_ != nullptr) taint_->clear_reg_taint(slot->offset + 4, 4);
    }
  }

  std::vector<uint8_t> read_mem(VA va, size_t size) const override {
    if (size == 0) return {};
    const VA mva = mask_va(va, arch_);
    std::vector<uint8_t> buf(size, 0);
    if (!mem_.read_bytes(mva, buf.data(), size)) {
      throw std::runtime_error("pc_hook read_mem unmapped at " + format_hex_va(mva));
    }
    if (taint_ != nullptr && !allow_tainted_) {
      for (size_t off = 0; off < size;) {
        const uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(size - off, 0x10000u));
        if (taint_->is_mem_tainted(mask_va(mva + off, arch_), chunk)) {
          throw std::runtime_error("pc_hook at " + format_hex_va(pc_) + " read tainted memory at " +
                                   format_hex_va(mva) + " (set allow_tainted_inputs=true to permit)");
        }
        off += chunk;
      }
    }
    return buf;
  }

  void write_mem(VA va, const uint8_t* data, size_t size) override {
    if (size == 0) return;
    if (data == nullptr) throw std::invalid_argument("PcHookContext::write_mem: null data pointer");
    const VA mva = mask_va(va, arch_);
    if (!mem_.write_bytes(mva, data, size)) {
      throw std::runtime_error("pc_hook write_mem unmapped at " + format_hex_va(mva));
    }
    if (taint_ != nullptr) {
      for (size_t off = 0; off < size;) {
        const uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(size - off, 0x10000u));
        taint_->clear_mem_taint(mask_va(mva + off, arch_), chunk);
        off += chunk;
      }
    }
    if (!code_pages_.empty()) {
      const uint64_t p0 = mva >> PagedMemory::kPageShift;
      const uint64_t p1 = mask_va(mva + size - 1u, arch_) >> PagedMemory::kPageShift;
      for (uint64_t p = p0; p <= p1; ++p) {
        if (code_pages_.count(p) != 0) {
          modified_code_ = true;
          break;
        }
      }
    }
  }

  void set_pc(VA next_pc) override {
    redirected = true;
    next_va = mask_va(next_pc, arch_);
  }

  void stop() override { stopped = true; }

  bool redirected = false;
  VA next_va = 0;
  bool stopped = false;

 private:
  Arch arch_;
  PCodeTraceCache::Impl& cache_;
  PagedMemory& mem_;
  RegFile& regs_;
  TaintState* taint_;
  VA pc_;
  uint64_t hit_count_;
  uint64_t step_;
  bool allow_tainted_;
  const std::unordered_set<uint64_t>& code_pages_;
  bool& modified_code_;
};

StepperResult run_trace_stepper(Arch arch, PCodeTraceCache::Impl& cache, PagedMemory& mem, RegFile& regs, VA start_pc,
                                const TraceStopSpec& stop, ObserverState* observer, TaintState* taint,
                                StepperHooks* hooks, const CpuidMap* cpuid) {
  const auto t_start = std::chrono::steady_clock::now();

  StepperResult res;
  std::vector<uint8_t> uniq_mem(512, 0);

  std::unordered_set<VA> stop_pc_set;
  stop_pc_set.reserve(stop.stop_pcs.size());
  for (VA spc : stop.stop_pcs) {
    stop_pc_set.insert(mask_va(spc, arch));
  }
  const uint64_t stop_pc_target_hit = std::max<uint64_t>(1, stop.stop_pc_hit);
  const uint64_t stop_write_target_hit = std::max<uint64_t>(1, stop.stop_on_write_hit);
  const std::optional<VA> stop_write_addr =
      stop.stop_on_write_addr ? std::optional<VA>(mask_va(*stop.stop_on_write_addr, arch)) : std::nullopt;

  uint64_t stop_pc_hits = 0;
  uint64_t stop_write_hits = 0;
  const bool track_unique = (observer != nullptr || taint != nullptr);
  std::unordered_set<const FlatBlock*> seen_blocks;
  std::unordered_set<VA> unique_pcs;

  // Direct-mapped lock-free local cache of pinned FlatBlock pointers for this stepping run.
  static constexpr size_t kLocalCacheSize = 4096;
  static constexpr size_t kLocalCacheMask = kLocalCacheSize - 1;
  std::array<const FlatBlock*, kLocalCacheSize> local_blk_cache{};
  std::vector<std::shared_ptr<const FlatBlock>> pinned_blocks;
  std::unordered_set<uint64_t> code_pages;

  VA pc = mask_va(start_pc, arch);
  uint64_t steps = 0;
  std::string stop_reason;
  bool done = false;

  auto record_code_pages = [&](const FlatBlock* b) {
    if (!b || b->code_bytes.empty()) return;
    const VA first_pg = b->start_va >> PagedMemory::kPageShift;
    const VA last_pg = mask_va(b->start_va + b->code_bytes.size() - 1u, arch) >> PagedMemory::kPageShift;
    code_pages.insert(first_pg);
    if (last_pg != first_pg) code_pages.insert(last_pg);
  };

  auto note_ram_write = [&](VA raw_addr, uint8_t size, uint64_t val, bool is_tainted, uint64_t cur_step, VA cur_va,
                            bool& smc_hit_flag, bool& stop_write_flag) {
    const VA addr = mask_va(raw_addr, arch);
    if (!code_pages.empty() && size > 0) {
      const uint64_t p0 = addr >> PagedMemory::kPageShift;
      const uint64_t p1 = mask_va(addr + size - 1u, arch) >> PagedMemory::kPageShift;
      if (code_pages.count(p0) != 0 || (p1 != p0 && code_pages.count(p1) != 0)) {
        local_blk_cache.fill(nullptr);
        smc_hit_flag = true;
      }
    }
    if (observer) {
      observer->on_mem_access(cur_step, cur_va, addr, val, size, /*is_write=*/true, is_tainted);
    }
    if (stop_write_addr && write_hits_watch_addr(addr, size, *stop_write_addr, arch)) {
      ++stop_write_hits;
      if (stop_write_hits >= stop_write_target_hit) {
        stop_write_flag = true;
      }
    }
  };

  std::unordered_map<VA, std::vector<size_t>> pc_hook_map;
  if (hooks != nullptr) {
    for (size_t hi = 0; hi < hooks->pc_hooks.size(); ++hi) {
      if (hooks->pc_hooks[hi].spec != nullptr) {
        pc_hook_map[mask_va(hooks->pc_hooks[hi].spec->pc, arch)].push_back(hi);
      }
    }
  }

  auto block_may_stop_mid = [&](const FlatBlock* b) -> bool {
    if (!b || b->insns.size() <= 1) return false;
    if (steps + b->insns.size() > stop.max_steps) return true;
    if (stop_write_addr.has_value() && b->has_early_store) return true;
    if (!stop_pc_set.empty()) {
      for (size_t i = 1; i < b->insns.size(); ++i) {
        if (stop_pc_set.count(b->insns[i].va) != 0) return true;
      }
    }
    if (!pc_hook_map.empty()) {
      for (size_t i = 1; i < b->insns.size(); ++i) {
        if (pc_hook_map.count(b->insns[i].va) != 0) return true;
      }
    }
    if (hooks != nullptr) {
      for (const auto& pi : hooks->injects) {
        if (pi.fired || pi.spec == nullptr) continue;
        if (pi.spec->at_pc.has_value()) {
          const VA target_pc = mask_va(*pi.spec->at_pc, arch);
          for (size_t i = 1; i < b->insns.size(); ++i) {
            if (b->insns[i].va == target_pc) return true;
          }
        } else if (pi.spec->at_step > steps && pi.spec->at_step < steps + b->insns.size()) {
          return true;
        }
      }
      for (const auto& pc_cap : hooks->captures) {
        if (pc_cap.captured || pc_cap.spec == nullptr) continue;
        const VA target_pc = mask_va(pc_cap.spec->at_pc, arch);
        for (size_t i = 1; i < b->insns.size(); ++i) {
          if (b->insns[i].va == target_pc) return true;
        }
      }
    }
    return false;
  };

  const bool observe_shift_or_mul =
      observer != nullptr &&
      (observer->collect_builtins ||
       (observer->event_mask & (trace_event_bit(TraceEventKind::Shift) | trace_event_bit(TraceEventKind::Mul))) != 0);

  auto fire_injects_and_captures = [&](VA cur_pc, bool& modified_code_out) {
    modified_code_out = false;
    if (hooks == nullptr) return;
    for (auto& pi : hooks->injects) {
      if (pi.fired || pi.spec == nullptr) continue;
      bool trigger = false;
      if (pi.spec->at_pc.has_value()) {
        if (cur_pc == mask_va(*pi.spec->at_pc, arch)) {
          ++pi.pc_hits;
          if (pi.pc_hits >= std::max<uint64_t>(1, pi.spec->at_pc_hit)) {
            trigger = true;
          }
        }
      } else if (steps >= pi.spec->at_step) {
        trigger = true;
      }
      if (trigger) {
        pi.fired = true;
        std::string ierr;
        const uint32_t h =
            apply_inject_now(arch, *pi.spec, pi.sym_arg, pi.apply_concrete_always, regs, mem, cache, taint, &ierr);
        hooks->inject_hits += h;
        if (!ierr.empty() && hooks->inject_error.empty()) {
          hooks->inject_error = std::move(ierr);
        }
        if (h > 0 && pi.spec->kind == InjectKind::Mem && !code_pages.empty()) {
          const VA va = mask_va(pi.spec->addr, arch);
          const uint32_t bytes = std::max<uint32_t>(1u, pi.spec->bit_width / 8u);
          const uint64_t p0 = va >> PagedMemory::kPageShift;
          const uint64_t p1 = mask_va(va + bytes - 1u, arch) >> PagedMemory::kPageShift;
          if (code_pages.count(p0) != 0 || (p1 != p0 && code_pages.count(p1) != 0)) {
            local_blk_cache.fill(nullptr);
            modified_code_out = true;
          }
        }
      }
    }
    for (auto& pc_cap : hooks->captures) {
      if (pc_cap.spec == nullptr || pc_cap.captured || steps < pc_cap.spec->min_step) continue;
      const auto& cspec = *pc_cap.spec;
      if (cur_pc != mask_va(cspec.at_pc, arch)) continue;
      ++pc_cap.pc_hits;
      if (pc_cap.pc_hits < std::max<uint64_t>(1, cspec.at_pc_hit)) continue;
      pc_cap.captured = true;
      const uint32_t bytes = cspec.bit_width / 8u;
      if (cspec.kind == CaptureKind::RegAtPc) {
        if (auto slot = cache.resolve_reg(cspec.reg_name)) {
          if (slot->is_eflags) {
            pc_cap.val = mask_bits(regs.pack_eflags(), cspec.bit_width);
            if (taint != nullptr) pc_cap.sym = taint->read_eflags_val(regs, cspec.bit_width);
          } else {
            const uint32_t rsz = std::min<uint32_t>(bytes, slot->size);
            uint8_t cbuf[8]{};
            regs.read_bytes(slot->offset, cbuf, rsz);
            pc_cap.val = mask_bits(load_le_u64(cbuf, static_cast<uint8_t>(rsz)), cspec.bit_width);
            if (taint != nullptr) {
              pc_cap.sym = taint->read_reg_val(slot->offset, rsz, cbuf);
            }
          }
        }
      } else if (cspec.kind == CaptureKind::MemAtPc) {
        const VA va = mask_va(cspec.addr, arch);
        uint8_t cbuf[8]{};
        if (mem.read_bytes(va, cbuf, bytes)) {
          pc_cap.val = mask_bits(load_le_u64(cbuf, static_cast<uint8_t>(bytes)), cspec.bit_width);
          if (taint != nullptr) {
            pc_cap.sym = taint->read_mem_val(va, bytes, cbuf);
          }
        }
      }
    }
  };

  while (!done && steps < stop.max_steps) {
    // Check stop_pc before lifting so unmapped stop targets (e.g. sentinel return addresses) stop cleanly.
    if (!stop_pc_set.empty() && stop_pc_set.count(pc) != 0) {
      ++stop_pc_hits;
      if (stop_pc_hits >= stop_pc_target_hit) {
        stop_reason = "stop_pc";
        done = true;
        break;
      }
    }

    // Fire PC/call hooks before lifting so both mapped functions and unmapped external API VAs can be hooked.
    bool hooks_fired_for_pc = false;
    if (hooks != nullptr && !pc_hook_map.empty()) {
      if (auto hit_it = pc_hook_map.find(pc); hit_it != pc_hook_map.end()) {
        bool inject_smc = false;
        fire_injects_and_captures(pc, inject_smc);
        hooks_fired_for_pc = true;
        if (!hooks->inject_error.empty()) {
          stop_reason = "unsupported";
          res.error = hooks->inject_error;
          done = true;
          break;
        }
        bool redirected_by_hook = false;
        bool stopped_by_hook = false;
        bool hook_failed = false;
        for (size_t hi : hit_it->second) {
          auto& ah = hooks->pc_hooks[hi];
          if (ah.spec == nullptr) continue;
          const uint64_t hit_no = ++ah.hits;
          bool hook_smc = false;
          TracePcHookContext tctx(arch, cache, mem, regs, taint, pc, hit_no, steps, ah.spec->allow_tainted_inputs,
                                  code_pages, hook_smc);
          try {
            if (ah.spec->callback) {
              ah.spec->callback(tctx);
            } else if (ah.spec->fast_return) {
              if (taint != nullptr && !ah.spec->allow_tainted_inputs) {
                const std::vector<const char*> arg_regs = (arch == Arch::X86_64)
                                                              ? std::vector<const char*>{"rcx", "rdx", "r8", "r9"}
                                                              : std::vector<const char*>{"ecx", "edx"};
                for (const char* arn : arg_regs) {
                  if (auto sl = cache.resolve_reg(arn); sl && taint->is_reg_tainted(sl->offset, sl->size)) {
                    throw std::runtime_error("pc_hook fast_return at " + format_hex_va(pc) +
                                             " invoked with tainted ABI argument '" + std::string(arn) +
                                             "' (set allow_tainted_inputs=true to permit)");
                  }
                }
                if (ah.spec->pop_bytes > 0) {
                  const uint32_t ptr_sz = (arch == Arch::X86_64) ? 8u : 4u;
                  const char* sp_name = (arch == Arch::X86_64) ? "rsp" : "esp";
                  const uint64_t sp = tctx.read_reg(sp_name);
                  const VA args_base = mask_va(sp + ptr_sz, arch);
                  for (uint32_t off = 0; off < ah.spec->pop_bytes;) {
                    const uint32_t chunk = std::min<uint32_t>(ah.spec->pop_bytes - off, 0x10000u);
                    if (taint->is_mem_tainted(mask_va(args_base + off, arch), chunk)) {
                      throw std::runtime_error("pc_hook fast_return at " + format_hex_va(pc) +
                                               " invoked with tainted stack argument memory"
                                               " (set allow_tainted_inputs=true to permit)");
                    }
                    off += chunk;
                  }
                }
              }
              tctx.return_from_call(ah.spec->ret_value, ah.spec->pop_bytes);
            }
          } catch (const std::exception& ex) {
            stop_reason = "unsupported";
            res.error = ex.what();
            hook_failed = true;
            done = true;
            break;
          }
          if (hook_smc) {
            local_blk_cache.fill(nullptr);
          }
          if (tctx.stopped) {
            if (tctx.redirected) {
              pc = tctx.next_va;
            }
            stop_reason = "hook_stop";
            stopped_by_hook = true;
            done = true;
            break;
          }
          if (tctx.redirected) {
            if (track_unique) unique_pcs.insert(pc);
            if (observer) observer->on_step(steps, pc);
            ++steps;
            pc = tctx.next_va;
            redirected_by_hook = true;
            break;
          }
        }
        if (hook_failed || stopped_by_hook) break;
        if (redirected_by_hook) continue;
      }
    }

    const size_t slot = static_cast<size_t>((pc ^ (pc >> 12)) & kLocalCacheMask);
    const FlatBlock* blk = local_blk_cache[slot];
    if (!blk || blk->start_va != pc) {
      auto sp = cache.get_or_lift_block(pc, mem, res.stats.cold_lifts, res.stats.lift_ms, /*single_insn=*/false);
      if (sp) {
        blk = sp.get();
        pinned_blocks.push_back(std::move(sp));
        local_blk_cache[slot] = blk;
        record_code_pages(blk);
      } else {
        blk = nullptr;
      }
    }
    if (blk && block_may_stop_mid(blk)) {
      auto sp = cache.get_or_lift_block(pc, mem, res.stats.cold_lifts, res.stats.lift_ms, /*single_insn=*/true);
      if (sp) {
        blk = sp.get();
        pinned_blocks.push_back(std::move(sp));
        record_code_pages(blk);
      } else {
        blk = nullptr;
      }
    }
    if (!blk || blk->insns.empty()) {
      stop_reason = "unmapped";
      done = true;
      break;
    }
    const bool new_block = track_unique && seen_blocks.insert(blk).second;

    for (size_t ii = 0; ii < blk->insns.size(); ++ii) {
      const FlatInsn& insn = blk->insns[ii];

      // For ii == 0 we already checked stop_pc at the top of the outer loop.
      if (ii > 0 && !stop_pc_set.empty() && stop_pc_set.count(insn.va) != 0) {
        ++stop_pc_hits;
        if (stop_pc_hits >= stop_pc_target_hit) {
          pc = insn.va;
          stop_reason = "stop_pc";
          done = true;
          break;
        }
      }

      if (steps >= stop.max_steps) {
        pc = insn.va;
        stop_reason = "max_steps";
        done = true;
        break;
      }

      if (new_block) {
        unique_pcs.insert(insn.va);
      }
      if (hooks != nullptr && !(ii == 0 && hooks_fired_for_pc)) {
        bool inject_modified_code = false;
        fire_injects_and_captures(insn.va, inject_modified_code);
        if (inject_modified_code) {
          // Re-fetch and re-validate instruction bytes at `insn.va` before executing it.
          pc = insn.va;
          break;
        }
      }
      if (observer) {
        observer->on_step(steps, insn.va);
      }

      if (insn.uniq_bytes > 0) {
        if (uniq_mem.size() < insn.uniq_bytes) {
          uniq_mem.resize(std::max<size_t>(insn.uniq_bytes, uniq_mem.size() * 2), 0);
        }
        std::memset(uniq_mem.data(), 0, insn.uniq_bytes);
      }
      if (taint) {
        taint->clear_unique(insn.uniq_bytes);
      }

      const VA next_pc = mask_va(insn.va + insn.length, arch);
      regs.write_u64(cache.ip_reg_offset, static_cast<uint8_t>(cache.ip_reg_size), next_pc);

      bool jumped = false;
      bool faulted = false;
      bool hit_stop_write = false;
      bool smc_hit = false;

      auto fail_unsupported = [&](VA va, std::string msg) {
        pc = va;
        stop_reason = "unsupported";
        res.error = std::move(msg);
        faulted = true;
      };
      auto fail_vn_status = [&](VnStatus st, VA va, const FlatOp& fop) {
        if (st == VnStatus::Unmapped) {
          pc = va;
          stop_reason = "unmapped";
          faulted = true;
        } else {
          fail_unsupported(va, "unsupported varnode access in " + format_unsupported_op(fop, va));
        }
      };

      for (uint32_t idx = insn.op_begin; idx < insn.op_end;) {
        const FlatOp& op = blk->ops[idx];
        ++res.stats.pcode_ops_executed;
        const auto opc = static_cast<ghidra::OpCode>(op.opcode);

        switch (opc) {
          case ghidra::CPUI_COPY: {
            uint8_t buf[kMaxVnBytes]{};
            if (const VnStatus rst = read_vn_bytes(op.in[0], buf, regs, uniq_mem.data(), mem, arch);
                rst != VnStatus::Ok) {
              fail_vn_status(rst, insn.va, op);
              break;
            }
            if (const VnStatus wst = write_vn_bytes(op.out, buf, regs, uniq_mem.data(), mem, arch);
                wst != VnStatus::Ok) {
              fail_vn_status(wst, insn.va, op);
              break;
            }
            bool val_tainted = false;
            if (taint) {
              if (taint->is_varnode_tainted(op.in[0])) {
                val_tainted = true;
                llvm::Value* v = taint->read_varnode_val(op.in[0], buf);
                taint->write_varnode_val(op.out, v);
              } else if (taint->is_varnode_tainted(op.out)) {
                clear_vn_taint(*taint, op.out, arch);
              }
            }
            if (op.out.space == VarnodeSpace::Ram) {
              note_ram_write(op.out.offset, op.out.size, load_le_u64(buf, op.out.size), val_tainted, steps, insn.va,
                             smc_hit, hit_stop_write);
            }
            ++idx;
            break;
          }

          case ghidra::CPUI_LOAD: {
            uint8_t addr_buf[kMaxVnBytes]{};
            if (const VnStatus ast = read_vn_bytes(op.in[1], addr_buf, regs, uniq_mem.data(), mem, arch);
                ast != VnStatus::Ok) {
              fail_vn_status(ast, insn.va, op);
              break;
            }
            if (op.out.size > kMaxVnBytes) {
              fail_unsupported(insn.va, format_unsupported_op(op, insn.va));
              break;
            }
            const VA addr = mask_va(load_le_u64(addr_buf, op.in[1].size), arch);
            bool addr_tainted = false;
            if (taint && taint->is_varnode_tainted(op.in[1])) {
              addr_tainted = true;
              llvm::Value* addr_val = taint->read_varnode_val(op.in[1], addr_buf);
              taint->record_tainted_mem_addr(steps, insn.va, addr, addr_val, /*is_write=*/false);
            }

            uint8_t val_buf[kMaxVnBytes]{};
            bool read_ok = false;
            if (op.out.size <= 8) {
              uint64_t tmp = 0;
              read_ok = mem.read_u64(addr, op.out.size, tmp);
              if (read_ok) store_le_u64(val_buf, op.out.size, tmp);
            } else {
              read_ok = mem.read_bytes(addr, val_buf, op.out.size);
            }
            if (!read_ok) {
              pc = insn.va;
              stop_reason = "unmapped";
              faulted = true;
              break;
            }
            if (const VnStatus wst = write_vn_bytes(op.out, val_buf, regs, uniq_mem.data(), mem, arch);
                wst != VnStatus::Ok) {
              fail_vn_status(wst, insn.va, op);
              break;
            }

            bool val_tainted = false;
            if (taint) {
              if (taint->is_mem_tainted(addr, op.out.size)) {
                val_tainted = true;
                llvm::Value* mv = taint->read_mem_val(addr, op.out.size, val_buf);
                taint->write_varnode_val(op.out, mv);
              } else if (taint->is_varnode_tainted(op.out)) {
                clear_vn_taint(*taint, op.out, arch);
              }
            }
            if (observer) {
              observer->on_mem_access(steps, insn.va, addr, load_le_u64(val_buf, op.out.size), op.out.size,
                                      /*is_write=*/false, addr_tainted || val_tainted);
            }
            if (op.out.space == VarnodeSpace::Ram) {
              note_ram_write(op.out.offset, op.out.size, load_le_u64(val_buf, op.out.size), addr_tainted || val_tainted,
                             steps, insn.va, smc_hit, hit_stop_write);
            }
            ++idx;
            break;
          }

          case ghidra::CPUI_STORE: {
            uint8_t addr_buf[kMaxVnBytes]{};
            uint8_t val_buf[kMaxVnBytes]{};
            if (const VnStatus ast = read_vn_bytes(op.in[1], addr_buf, regs, uniq_mem.data(), mem, arch);
                ast != VnStatus::Ok) {
              fail_vn_status(ast, insn.va, op);
              break;
            }
            if (const VnStatus vst = read_vn_bytes(op.in[2], val_buf, regs, uniq_mem.data(), mem, arch);
                vst != VnStatus::Ok) {
              fail_vn_status(vst, insn.va, op);
              break;
            }
            if (op.in[2].size > kMaxVnBytes) {
              fail_unsupported(insn.va, format_unsupported_op(op, insn.va));
              break;
            }
            const VA addr = mask_va(load_le_u64(addr_buf, op.in[1].size), arch);
            bool addr_tainted = false;
            if (taint && taint->is_varnode_tainted(op.in[1])) {
              addr_tainted = true;
              llvm::Value* addr_val = taint->read_varnode_val(op.in[1], addr_buf);
              taint->record_tainted_mem_addr(steps, insn.va, addr, addr_val, /*is_write=*/true);
            }

            bool write_ok = false;
            if (op.in[2].size <= 8) {
              write_ok = mem.write_u64(addr, op.in[2].size, load_le_u64(val_buf, op.in[2].size));
            } else {
              write_ok = mem.write_bytes(addr, val_buf, op.in[2].size);
            }
            if (!write_ok) {
              pc = insn.va;
              stop_reason = "unmapped";
              faulted = true;
              break;
            }
            bool val_tainted = false;
            if (taint) {
              if (taint->is_varnode_tainted(op.in[2])) {
                val_tainted = true;
                llvm::Value* vv = taint->read_varnode_val(op.in[2], val_buf);
                taint->set_mem_taint(addr, op.in[2].size, vv);
              } else if (taint->is_mem_tainted(addr, op.in[2].size)) {
                taint->clear_mem_taint(addr, op.in[2].size);
              }
            }
            note_ram_write(addr, op.in[2].size, load_le_u64(val_buf, op.in[2].size), addr_tainted || val_tainted, steps,
                           insn.va, smc_hit, hit_stop_write);
            ++idx;
            break;
          }

          case ghidra::CPUI_BRANCH: {
            if (op.in[0].space == VarnodeSpace::Const) {
              const int64_t delta = static_cast<int64_t>(op.in[0].offset);
              const int64_t next_idx = static_cast<int64_t>(idx) + delta;
              if (delta <= 0) {
                ++steps;
                if (steps >= stop.max_steps) {
                  pc = insn.va;
                  stop_reason = "max_steps";
                  faulted = true;
                  break;
                }
              }
              if (next_idx < static_cast<int64_t>(insn.op_begin) || next_idx >= static_cast<int64_t>(insn.op_end)) {
                idx = insn.op_end;
              } else {
                idx = static_cast<uint32_t>(next_idx);
              }
              break;
            }
            const VA target = mask_va(op.in[0].offset, arch);
            if (observer) {
              observer->on_branch(steps, insn.va, target, /*taken=*/true, /*indirect=*/false, /*tainted=*/false);
            }
            pc = target;
            jumped = true;
            idx = insn.op_end;
            break;
          }

          case ghidra::CPUI_CBRANCH: {
            uint8_t cond_buf[kMaxVnBytes]{};
            if (const VnStatus cst = read_vn_bytes(op.in[1], cond_buf, regs, uniq_mem.data(), mem, arch);
                cst != VnStatus::Ok) {
              fail_vn_status(cst, insn.va, op);
              break;
            }
            const bool taken = load_le_u64(cond_buf, op.in[1].size) != 0;
            const bool is_intra = (op.in[0].space == VarnodeSpace::Const);

            bool cond_tainted = false;
            if (taint && taint->is_varnode_tainted(op.in[1])) {
              // Branchless LLVM `select` lowering for forward-skip CMOVcc patterns
              // (`CBRANCH next_pc/op_end, !cond; COPY/INT_ZEXT ...`).
              const bool skips_to_end =
                  (is_intra && static_cast<int64_t>(op.in[0].offset) >= 2 &&
                   static_cast<int64_t>(idx) + static_cast<int64_t>(op.in[0].offset) >=
                       static_cast<int64_t>(insn.op_end)) ||
                  (!is_intra && mask_va(op.in[0].offset, arch) == next_pc && idx + 1 < insn.op_end);
              if (skips_to_end && idx + 2 == insn.op_end) {
                const FlatOp& skipped = blk->ops[idx + 1];
                const auto sopc = static_cast<ghidra::OpCode>(skipped.opcode);
                const bool is_cmov_op =
                    (sopc == ghidra::CPUI_COPY || sopc == ghidra::CPUI_INT_ZEXT) && skipped.has_output &&
                    skipped.num_inputs == 1 &&
                    (skipped.out.space == VarnodeSpace::Register || skipped.out.space == VarnodeSpace::Unique) &&
                    skipped.out.size > 0 && skipped.out.size <= 8 && skipped.in[0].size > 0 && skipped.in[0].size <= 8;
                if (is_cmov_op) {
                  uint8_t old_dst_buf[8]{};
                  uint8_t src_buf[8]{};
                  if (read_vn_bytes(skipped.out, old_dst_buf, regs, uniq_mem.data(), mem, arch) == VnStatus::Ok &&
                      read_vn_bytes(skipped.in[0], src_buf, regs, uniq_mem.data(), mem, arch) == VnStatus::Ok) {
                    const TaintState::EmitMark cmov_mark = taint->current_emit_mark();
                    llvm::Value* cond_val = taint->read_varnode_val(op.in[1], cond_buf);
                    auto& b = taint->builder();
                    llvm::Value* skip_i1 =
                        cond_val->getType()->isIntegerTy(1)
                            ? cond_val
                            : b.CreateICmpNE(cond_val, llvm::ConstantInt::get(cond_val->getType(), 0));
                    const unsigned dst_bits = static_cast<unsigned>(skipped.out.size) * 8u;
                    auto* dst_ty = llvm::Type::getIntNTy(b.getContext(), dst_bits);
                    llvm::Value* old_sym = taint->read_varnode_val(skipped.out, old_dst_buf);
                    if (!old_sym) {
                      old_sym = llvm::ConstantInt::get(dst_ty, load_le_u64(old_dst_buf, skipped.out.size));
                    }
                    llvm::Value* src_sym = taint->read_varnode_val(skipped.in[0], src_buf);
                    if (!src_sym) {
                      auto* src_ty =
                          llvm::Type::getIntNTy(b.getContext(), static_cast<unsigned>(skipped.in[0].size) * 8u);
                      src_sym = llvm::ConstantInt::get(src_ty, load_le_u64(src_buf, skipped.in[0].size));
                    }
                    llvm::Value* new_sym = coerce_pcode_int(b, src_sym, dst_bits);
                    if (!taken) {
                      const uint64_t sv = mask_bits(load_le_u64(src_buf, skipped.in[0].size),
                                                    static_cast<unsigned>(skipped.in[0].size) * 8u);
                      uint8_t dst_out_buf[8]{};
                      store_le_u64(dst_out_buf, skipped.out.size, mask_bits(sv, dst_bits));
                      (void)write_vn_bytes(skipped.out, dst_out_buf, regs, uniq_mem.data(), mem, arch);
                    }
                    taint->emit_cmov_select(skipped.out, skip_i1, coerce_pcode_int(b, old_sym, dst_bits), new_sym,
                                            cmov_mark);
                    idx = insn.op_end;
                    break;
                  }
                }
              }
              cond_tainted = true;
              llvm::Value* cond_val = taint->read_varnode_val(op.in[1], cond_buf);
              taint->record_tainted_branch(steps, insn.va, taken, cond_val, is_intra ? "intra_cbranch" : "cbranch");
              if (taint->branch_policy() == BranchPolicy::StopOnSymBranch) {
                pc = insn.va;
                stop_reason = "sym_branch";
                faulted = true;
                break;
              }
            }
            if (observer && !is_intra) {
              observer->on_branch(steps, insn.va, mask_va(op.in[0].offset, arch), taken, /*indirect=*/false,
                                  cond_tainted);
            }
            if (taken) {
              if (is_intra) {
                const int64_t delta = static_cast<int64_t>(op.in[0].offset);
                const int64_t next_idx = static_cast<int64_t>(idx) + delta;
                if (delta <= 0) {
                  ++steps;
                  if (steps >= stop.max_steps) {
                    pc = insn.va;
                    stop_reason = "max_steps";
                    faulted = true;
                    break;
                  }
                }
                if (next_idx < static_cast<int64_t>(insn.op_begin) || next_idx >= static_cast<int64_t>(insn.op_end)) {
                  idx = insn.op_end;
                } else {
                  idx = static_cast<uint32_t>(next_idx);
                }
                break;
              }
              pc = mask_va(op.in[0].offset, arch);
              jumped = true;
              idx = insn.op_end;
              break;
            }
            ++idx;
            break;
          }

          case ghidra::CPUI_BRANCHIND:
          case ghidra::CPUI_CALLIND:
          case ghidra::CPUI_RETURN: {
            uint8_t tgt_buf[kMaxVnBytes]{};
            if (const VnStatus tst = read_vn_bytes(op.in[0], tgt_buf, regs, uniq_mem.data(), mem, arch);
                tst != VnStatus::Ok) {
              fail_vn_status(tst, insn.va, op);
              break;
            }
            const VA target = mask_va(load_le_u64(tgt_buf, op.in[0].size), arch);
            bool tgt_tainted = false;
            if (taint && taint->is_varnode_tainted(op.in[0])) {
              tgt_tainted = true;
              llvm::Value* tgt_val = taint->read_varnode_val(op.in[0], tgt_buf);
              taint->record_tainted_branch(steps, insn.va, /*taken=*/true, tgt_val, "indirect_branch", target);
              if (taint->branch_policy() == BranchPolicy::StopOnSymBranch) {
                pc = insn.va;
                stop_reason = "sym_branch";
                faulted = true;
                break;
              }
            }
            if (observer) {
              observer->on_branch(steps, insn.va, target, /*taken=*/true, /*indirect=*/true, tgt_tainted);
            }
            pc = target;
            jumped = true;
            idx = insn.op_end;
            break;
          }

          case ghidra::CPUI_CALL: {
            const VA target = mask_va(op.in[0].offset, arch);
            if (observer) {
              observer->on_branch(steps, insn.va, target, /*taken=*/true, /*indirect=*/false, /*tainted=*/false);
            }
            pc = target;
            jumped = true;
            idx = insn.op_end;
            break;
          }

          case ghidra::CPUI_CALLOTHER: {
            const std::string& uname = cache.userop_name(op.userop_idx);
            if (is_benign_pcode_userop(uname) || uname == "MFENCE" || uname == "LFENCE" || uname == "SFENCE" ||
                uname == "LOCK" || uname == "UNLOCK" || uname == "XACQUIRE" || uname == "XRELEASE") {
              ++idx;
              break;
            }
            if (uname == "swi" || uname == "hlt" || uname == "halt" || uname == "invalidInstructionException") {
              pc = insn.va;
              stop_reason = "halt";
              faulted = true;
              break;
            }

            uint8_t in0_buf[kMaxVnBytes]{};
            uint8_t in1_buf[kMaxVnBytes]{};
            uint8_t in2_buf[kMaxVnBytes]{};
            uint8_t out_buf[kMaxVnBytes]{};
            if (op.num_inputs >= 1) {
              if (const VnStatus st0 = read_vn_bytes(op.in[0], in0_buf, regs, uniq_mem.data(), mem, arch);
                  st0 != VnStatus::Ok) {
                fail_vn_status(st0, insn.va, op);
                break;
              }
            }
            if (op.num_inputs >= 2) {
              if (const VnStatus st1 = read_vn_bytes(op.in[1], in1_buf, regs, uniq_mem.data(), mem, arch);
                  st1 != VnStatus::Ok) {
                fail_vn_status(st1, insn.va, op);
                break;
              }
            }
            if (op.num_inputs >= 3) {
              if (const VnStatus st2 = read_vn_bytes(op.in[2], in2_buf, regs, uniq_mem.data(), mem, arch);
                  st2 != VnStatus::Ok) {
                fail_vn_status(st2, insn.va, op);
                break;
              }
            }

            if (uname == "cpuid" || uname == "CPUID") {
              const uint8_t rw = (arch == Arch::X86_64) ? 8 : 4;
              const uint64_t rcx_off = (arch == Arch::X86_64) ? 0x08ULL : 0x04ULL;
              const uint64_t rdx_off = (arch == Arch::X86_64) ? 0x10ULL : 0x08ULL;
              const uint64_t rbx_off = (arch == Arch::X86_64) ? 0x18ULL : 0x0CULL;
              const uint32_t leaf = static_cast<uint32_t>(regs.read_u64(0x00ULL, 4));
              const uint32_t subleaf = static_cast<uint32_t>(regs.read_u64(rcx_off, 4));
              if (taint) {
                const bool eax_t = taint->is_reg_tainted(0x00ULL, 4);
                const bool ecx_t = taint->is_reg_tainted(rcx_off, 4);
                if (eax_t || ecx_t) {
                  if (eax_t) {
                    uint8_t lb[4]{};
                    store_le_u64(lb, 4, leaf);
                    llvm::Value* sym_eax = taint->read_reg_val(0x00ULL, 4, lb);
                    taint->record_tainted_branch(steps, insn.va, true, sym_eax, "cpuid_input", leaf);
                  }
                  if (ecx_t) {
                    uint8_t sb[4]{};
                    store_le_u64(sb, 4, subleaf);
                    llvm::Value* sym_ecx = taint->read_reg_val(rcx_off, 4, sb);
                    taint->record_tainted_branch(steps, insn.va, true, sym_ecx, "cpuid_input", subleaf);
                  }
                  if (taint->branch_policy() == BranchPolicy::StopOnSymBranch) {
                    pc = insn.va;
                    stop_reason = "sym_branch";
                    faulted = true;
                    break;
                  }
                }
              }
              std::array<uint32_t, 4> vals = default_x86_cpuid(leaf, subleaf);
              if (cpuid != nullptr && !cpuid->empty()) {
                if (auto hit = lookup_cpuid(*cpuid, leaf, subleaf)) {
                  vals = *hit;
                }
              }
              regs.write_u64(0x00ULL, rw, vals[0]);
              regs.write_u64(rbx_off, rw, vals[1]);
              regs.write_u64(rcx_off, rw, vals[2]);
              regs.write_u64(rdx_off, rw, vals[3]);
              if (taint) {
                taint->clear_reg_taint(0x00ULL, rw);
                taint->clear_reg_taint(rbx_off, rw);
                taint->clear_reg_taint(rcx_off, rw);
                taint->clear_reg_taint(rdx_off, rw);
              }
            } else if ((uname == "rdrand" || uname == "rdseed") && op.has_output &&
                       (op.out.size == 2 || op.out.size == 4 || op.out.size == 8)) {
              const uint64_t rv = deterministic_rdrand_u64(steps, insn.va, uname == "rdseed");
              store_le_u64(out_buf, op.out.size, rv);
              if (const VnStatus wst = write_vn_bytes(op.out, out_buf, regs, uniq_mem.data(), mem, arch);
                  wst != VnStatus::Ok) {
                fail_vn_status(wst, insn.va, op);
                break;
              }
              // On x86-64, 32-bit GPR writes (`rdrand r32` / `rdseed r32`) zero-extend the upper
              // 32 bits of the parent 64-bit register (SLEIGH omits a trailing `INT_ZEXT`).
              if (arch == Arch::X86_64 && TaintState::is_x64_gpr32_reg_vn(op.out)) {
                regs.write_u64(op.out.offset + 4, 4, 0);
                if (taint) taint->clear_reg_taint(op.out.offset + 4, 4);
              }
            } else if ((uname == "rdrandIsValid" || uname == "rdseedIsValid") && op.has_output && op.out.size == 1) {
              out_buf[0] = 1;
              if (const VnStatus wst = write_vn_bytes(op.out, out_buf, regs, uniq_mem.data(), mem, arch);
                  wst != VnStatus::Ok) {
                fail_vn_status(wst, insn.va, op);
                break;
              }
            } else if (uname == "rdtsc" || uname == "rdtscp" || uname == "RDTSC" || uname == "RDTSCP") {
              const uint64_t tsc = 0x10000ULL + steps * 16ULL;
              if (op.has_output) {
                if (op.out.size > 8) {
                  fail_unsupported(insn.va, "unsupported CALLOTHER userop '" + uname + "' output width at " +
                                                format_hex_va(insn.va));
                  break;
                }
                store_le_u64(out_buf, op.out.size, tsc);
                if (const VnStatus wst = write_vn_bytes(op.out, out_buf, regs, uniq_mem.data(), mem, arch);
                    wst != VnStatus::Ok) {
                  fail_vn_status(wst, insn.va, op);
                  break;
                }
              } else {
                const uint8_t rw = (arch == Arch::X86_64) ? 8 : 4;
                const uint64_t rdx_off = (arch == Arch::X86_64) ? 0x10ULL : 0x08ULL;
                regs.write_u64(0x00ULL, rw, tsc & 0xFFFFFFFFULL);
                regs.write_u64(rdx_off, rw, (tsc >> 32) & 0xFFFFFFFFULL);
                if (taint) {
                  taint->clear_reg_taint(0x00ULL, rw);
                  taint->clear_reg_taint(rdx_off, rw);
                }
                if (uname == "rdtscp" || uname == "RDTSCP") {
                  const uint64_t rcx_off = (arch == Arch::X86_64) ? 0x08ULL : 0x04ULL;
                  regs.write_u64(rcx_off, rw, 0);
                  if (taint) taint->clear_reg_taint(rcx_off, rw);
                }
              }
            } else if (const unsigned pure_arity = pure_pcode_userop_arity(uname);
                       pure_arity != 0 && op.has_output && op.num_inputs == pure_arity && op.out.size <= kMaxVnBytes &&
                       eval_pure_pcode_userop(uname, in0_buf, op.in[0].size, (op.num_inputs >= 2) ? in1_buf : nullptr,
                                              (op.num_inputs >= 2) ? op.in[1].size : 0, out_buf, op.out.size,
                                              (op.num_inputs >= 3) ? in2_buf : nullptr,
                                              (op.num_inputs >= 3) ? op.in[2].size : 0)) {
              if (const VnStatus wst = write_vn_bytes(op.out, out_buf, regs, uniq_mem.data(), mem, arch);
                  wst != VnStatus::Ok) {
                fail_vn_status(wst, insn.va, op);
                break;
              }
              if (arch == Arch::X86_64 && TaintState::is_x64_gpr32_reg_vn(op.out)) {
                regs.write_u64(op.out.offset + 4, 4, 0);
                if (taint) taint->clear_reg_taint(op.out.offset + 4, 4);
              }
            } else {
              fail_unsupported(insn.va, "unsupported CALLOTHER userop '" + uname + "' at " + format_hex_va(insn.va));
              break;
            }

            if (taint) {
              if (!taint->handle_callother(op, uname, in0_buf, in1_buf, in2_buf, out_buf)) {
                fail_unsupported(insn.va,
                                 "unsupported symbolic CALLOTHER userop '" + uname + "' at " + format_hex_va(insn.va));
                break;
              }
            }
            if (op.has_output && op.out.space == VarnodeSpace::Ram) {
              const bool out_t = taint && taint->is_varnode_tainted(op.out);
              note_ram_write(op.out.offset, op.out.size, load_le_u64(out_buf, op.out.size), out_t, steps, insn.va,
                             smc_hit, hit_stop_write);
            }
            ++idx;
            break;
          }

          default: {
            if (!op.has_output || op.num_inputs == 0 || op.out.size == 0 || op.out.size > kMaxVnBytes) {
              fail_unsupported(insn.va, format_unsupported_op(op, insn.va));
              break;
            }

            uint8_t in0_buf[kMaxVnBytes]{};
            uint8_t in1_buf[kMaxVnBytes]{};
            uint8_t out_buf[kMaxVnBytes]{};

            if (const VnStatus st0 = read_vn_bytes(op.in[0], in0_buf, regs, uniq_mem.data(), mem, arch);
                st0 != VnStatus::Ok) {
              fail_vn_status(st0, insn.va, op);
              break;
            }
            const bool has_in1 = (op.num_inputs >= 2);
            if (has_in1) {
              if (const VnStatus st1 = read_vn_bytes(op.in[1], in1_buf, regs, uniq_mem.data(), mem, arch);
                  st1 != VnStatus::Ok) {
                fail_vn_status(st1, insn.va, op);
                break;
              }
            }

            const uint8_t in0_sz = op.in[0].size;
            const uint8_t in1_sz = (has_in1 && opc != ghidra::CPUI_SUBPIECE) ? op.in[1].size : 0;
            const uint8_t out_sz = op.out.size;
            if (in0_sz == 0 || (has_in1 && opc != ghidra::CPUI_SUBPIECE && in1_sz == 0)) {
              fail_unsupported(insn.va, format_unsupported_op(op, insn.va));
              break;
            }

            bool evaluated = false;
            if (in0_sz <= 8 && in1_sz <= 8 && out_sz <= 8) {
              const uint64_t a = load_le_u64(in0_buf, in0_sz);
              const uint64_t b = (in1_sz > 0) ? load_le_u64(in1_buf, in1_sz) : 0ULL;
              if (auto r = eval_pure_pcode_op(op.opcode, a, static_cast<unsigned>(in0_sz) * 8u, b,
                                              static_cast<unsigned>(in1_sz) * 8u, static_cast<unsigned>(out_sz) * 8u,
                                              op.aux_bytes)) {
                store_le_u64(out_buf, out_sz, *r);
                evaluated = true;
              }
            } else {
              const llvm::APInt a_ap = bytes_to_apint(in0_buf, in0_sz);
              const std::optional<llvm::APInt> b_ap =
                  (in1_sz > 0) ? std::optional<llvm::APInt>(bytes_to_apint(in1_buf, in1_sz)) : std::nullopt;
              if (auto r = eval_pure_pcode_op_apint(op.opcode, a_ap, b_ap, static_cast<unsigned>(out_sz) * 8u,
                                                    op.aux_bytes)) {
                apint_to_bytes(*r, out_buf, out_sz);
                evaluated = true;
              }
            }

            if (!evaluated) {
              if (is_div_or_rem_opcode(op.opcode) && has_in1 && in0_sz <= kMaxVnBytes && in1_sz <= kMaxVnBytes &&
                  out_sz <= kMaxVnBytes) {
                pc = insn.va;
                stop_reason = "halt";
                faulted = true;
                break;
              }
              evaluated = eval_pure_pcode_float_op(op.opcode, in0_buf, in0_sz, has_in1 ? in1_buf : nullptr, in1_sz,
                                                   out_buf, out_sz);
            }

            if (!evaluated) {
              fail_unsupported(insn.va, format_unsupported_op(op, insn.va));
              break;
            }

            if (const VnStatus wst = write_vn_bytes(op.out, out_buf, regs, uniq_mem.data(), mem, arch);
                wst != VnStatus::Ok) {
              fail_vn_status(wst, insn.va, op);
              break;
            }

            const bool any_in_tainted = (taint != nullptr) && (taint->is_varnode_tainted(op.in[0]) ||
                                                               (has_in1 && taint->is_varnode_tainted(op.in[1])));

            if (observe_shift_or_mul) {
              if (opc == ghidra::CPUI_INT_LEFT || opc == ghidra::CPUI_INT_RIGHT || opc == ghidra::CPUI_INT_SRIGHT) {
                const uint8_t amt = static_cast<uint8_t>(load_le_u64(in1_buf, op.in[1].size) & 0xFFu);
                const bool is_right = (opc != ghidra::CPUI_INT_LEFT);
                const bool is_signed = (opc == ghidra::CPUI_INT_SRIGHT);
                observer->on_shift(steps, insn.va, amt, is_right, is_signed, load_le_u64(in0_buf, in0_sz), in0_sz,
                                   any_in_tainted);
              } else if (opc == ghidra::CPUI_INT_MULT && out_sz <= 8) {
                observer->on_mul(steps, insn.va, load_le_u64(in0_buf, in0_sz), load_le_u64(out_buf, out_sz), out_sz,
                                 any_in_tainted);
              }
            }

            if (taint) {
              if (any_in_tainted) {
                if (!taint->handle_pure_op(op, in0_buf, in1_buf, out_buf)) {
                  fail_unsupported(insn.va, "unsupported symbolic " + format_unsupported_op(op, insn.va));
                  break;
                }
              } else if (taint->is_varnode_tainted(op.out)) {
                clear_vn_taint(*taint, op.out, arch);
              }
            }
            if (op.out.space == VarnodeSpace::Ram) {
              note_ram_write(op.out.offset, op.out.size, load_le_u64(out_buf, out_sz), any_in_tainted, steps, insn.va,
                             smc_hit, hit_stop_write);
            }

            ++idx;
            break;
          }
        }

        if (!faulted && taint && taint->exceeded_taint_budget()) {
          pc = insn.va;
          stop_reason = "taint_budget";
          res.error = "TraceLifter: exceeded max_tainted_ops budget (" + std::to_string(taint->max_tainted_ops()) +
                      ") at " + format_hex_va(insn.va);
          faulted = true;
        }
        if (faulted) break;
      }

      if (faulted) {
        done = true;
        break;
      }

      ++steps;

      if (hit_stop_write) {
        pc = jumped ? pc : next_pc;
        stop_reason = "stop_write";
        done = true;
        break;
      }

      if (smc_hit && !jumped) {
        pc = next_pc;
        break;
      }

      if (jumped) {
        break;
      }
      pc = next_pc;
    }
  }

  if (stop_reason.empty()) {
    if (!stop_pc_set.empty() && stop_pc_set.count(pc) != 0) {
      ++stop_pc_hits;
      if (stop_pc_hits >= stop_pc_target_hit) {
        stop_reason = "stop_pc";
      }
    }
    if (stop_reason.empty()) {
      stop_reason = "max_steps";
    }
  }

  regs.write_u64(cache.ip_reg_offset, static_cast<uint8_t>(cache.ip_reg_size), pc);

  const auto t_end = std::chrono::steady_clock::now();
  const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

  res.stop_reason = stop_reason;
  res.final_pc = pc;
  res.stats.steps_executed = steps;
  res.stats.unique_pcs = unique_pcs.size();
  res.stats.step_ms = std::max(0.0, total_ms - res.stats.lift_ms);
  if (taint) {
    res.stats.tainted_ops_emitted = taint->tainted_ops_emitted();
    res.stats.tainted_branches = taint->tainted_branches().size();
    res.stats.tainted_mem_addrs = taint->tainted_mem_addrs();
  }
  return res;
}

}  // namespace trace_detail

// ---------------------------------------------------------------------------
// TraceLifter (constructor, destructor, observe)
// ---------------------------------------------------------------------------

TraceLifter::TraceLifter(Arch arch, std::shared_ptr<PCodeTraceCache> shared_cache)
    : arch_(arch), cache_(shared_cache ? std::move(shared_cache) : std::make_shared<PCodeTraceCache>(arch)) {
  if (cache_->arch() != arch_) {
    throw std::invalid_argument("TraceLifter: PCodeTraceCache architecture mismatch");
  }
}

TraceLifter::~TraceLifter() = default;

TraceObservationReport TraceLifter::observe(const TraceSnapshot& snap, const TraceStopSpec& stop,
                                            const TraceObserverSpec& observer, bool collect_builtins,
                                            const std::vector<InjectSpec>& perturbations,
                                            const std::vector<PcHookSpec>& pc_hooks) {
  trace_detail::PagedMemory mem;
  mem.init_from_overlay(snap.memory, arch_);

  trace_detail::RegFile regs;
  regs.load_from_snapshot(snap, cache_->impl());

  trace_detail::StepperHooks hooks;
  bool use_hooks = false;
  for (const auto& h : pc_hooks) {
    hooks.pc_hooks.push_back(trace_detail::StepperHooks::ActivePcHook{&h, 0});
    use_hooks = true;
  }
  for (const auto& p : perturbations) {
    if (p.bit_width != 8 && p.bit_width != 16 && p.bit_width != 32 && p.bit_width != 64) {
      throw std::invalid_argument("TraceLifter::observe: unsupported perturbation bit_width " +
                                  std::to_string(p.bit_width));
    }
    if (p.at_pc.has_value() || p.at_step > 0) {
      trace_detail::StepperHooks::PendingInject pi;
      pi.spec = &p;
      pi.sym_arg = nullptr;
      pi.apply_concrete_always = true;
      hooks.injects.push_back(pi);
      use_hooks = true;
    } else {
      std::string err;
      trace_detail::apply_inject_now(arch_, p, nullptr, /*apply_concrete_always=*/true, regs, mem, cache_->impl(),
                                     nullptr, &err);
      if (!err.empty()) {
        throw std::runtime_error("TraceLifter::observe: " + err);
      }
    }
  }

  const VA start_pc =
      (snap.entry_pc != 0)
          ? trace_detail::mask_va(snap.entry_pc, arch_)
          : trace_detail::mask_va(
                regs.read_u64(cache_->impl().ip_reg_offset, static_cast<uint8_t>(cache_->impl().ip_reg_size)), arch_);

  trace_detail::ObserverState obs;
  obs.init(arch_, observer, collect_builtins);
  const bool need_obs = collect_builtins || observer.event_mask != 0 || !observer.watch_pcs.empty();

  trace_detail::StepperResult sr =
      trace_detail::run_trace_stepper(arch_, cache_->impl(), mem, regs, start_pc, stop, need_obs ? &obs : nullptr,
                                      /*taint=*/nullptr, use_hooks ? &hooks : nullptr, &snap.cpuid);
  if (!hooks.inject_error.empty()) {
    throw std::runtime_error("TraceLifter::observe: " + hooks.inject_error);
  }

  std::map<std::string, uint64_t> final_regs;
  regs.export_canonical_regs(cache_->impl(), final_regs);
  obs.finalize(sr.stats.steps_executed, sr.stats.unique_pcs, sr.final_pc, sr.stop_reason, final_regs, sr.error);
  return std::move(obs.report);
}

}  // namespace karyo
