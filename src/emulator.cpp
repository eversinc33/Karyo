#include <karyo/coff_symbols.hpp>
#include <karyo/disasm.hpp>
#include <karyo/emulator.hpp>
#include <karyo/win32_abi_db.hpp>
#include <karyo/x86_reg_layout.hpp>

#include <Zydis/Zydis.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

// Minimal Unicorn 2.1 C ABI declarations (linked directly against system libunicorn.so.2)
extern "C" {
struct uc_struct;
typedef struct uc_struct uc_engine;
typedef size_t uc_hook;
typedef int uc_err;

constexpr unsigned int KARYO_UC_ARCH_X86 = 4;
constexpr unsigned int KARYO_UC_MODE_32 = 4;
constexpr unsigned int KARYO_UC_MODE_64 = 8;
constexpr int KARYO_UC_ERR_OK = 0;
constexpr int KARYO_UC_ERR_ARG = 15;
constexpr uint32_t KARYO_UC_PROT_NONE = 0;
constexpr uint32_t KARYO_UC_PROT_READ = 1;
constexpr uint32_t KARYO_UC_PROT_WRITE = 2;
constexpr uint32_t KARYO_UC_PROT_EXEC = 4;
constexpr uint32_t KARYO_UC_PROT_ALL = 7;
constexpr int KARYO_UC_HOOK_CODE = 4;
constexpr int KARYO_UC_HOOK_BLOCK = 8;
constexpr int KARYO_UC_HOOK_MEM_READ = 1024;
constexpr int KARYO_UC_HOOK_MEM_WRITE = 2048;
constexpr int KARYO_UC_HOOK_INSN = 2;
constexpr int KARYO_UC_X86_INS_CPUID = 113;
constexpr uint32_t KARYO_UC_CTL_SET_CPU_MODEL = (1u << 30) | (1u << 26) | 7u;
constexpr int KARYO_UC_CPU_X86_HASWELL = 19;

// Unicorn 2.1 x86 register IDs (verified from system unicorn/x86_const.py)
constexpr int KARYO_UC_REG_CS = 11;
constexpr int KARYO_UC_REG_DS = 17;
constexpr int KARYO_UC_REG_EAX = 19;
constexpr int KARYO_UC_REG_EBP = 20;
constexpr int KARYO_UC_REG_EBX = 21;
constexpr int KARYO_UC_REG_ECX = 22;
constexpr int KARYO_UC_REG_EDI = 23;
constexpr int KARYO_UC_REG_EDX = 24;
constexpr int KARYO_UC_REG_EFLAGS = 25;
constexpr int KARYO_UC_REG_EIP = 26;
constexpr int KARYO_UC_REG_ES = 28;
constexpr int KARYO_UC_REG_ESI = 29;
constexpr int KARYO_UC_REG_ESP = 30;
constexpr int KARYO_UC_REG_FS = 32;
constexpr int KARYO_UC_REG_GS = 33;
constexpr int KARYO_UC_REG_SS = 49;
constexpr int KARYO_UC_REG_XMM0 = 122;
constexpr int KARYO_UC_REG_XMM6 = 128;
constexpr int KARYO_UC_REG_GDTR = 243;
constexpr int KARYO_UC_REG_FPCW = 246;
constexpr int KARYO_UC_REG_FPTAG = 247;
constexpr int KARYO_UC_REG_MXCSR = 249;
constexpr int KARYO_UC_REG_FS_BASE = 250;
constexpr int KARYO_UC_REG_GS_BASE = 251;

struct karyo_uc_x86_mmr {
  uint16_t selector;
  uint64_t base;
  uint32_t limit;
  uint32_t flags;
};

constexpr int KARYO_UC_REG_RAX = 35;
constexpr int KARYO_UC_REG_RBP = 36;
constexpr int KARYO_UC_REG_RBX = 37;
constexpr int KARYO_UC_REG_RCX = 38;
constexpr int KARYO_UC_REG_RDI = 39;
constexpr int KARYO_UC_REG_RDX = 40;
constexpr int KARYO_UC_REG_RIP = 41;
constexpr int KARYO_UC_REG_RSI = 43;
constexpr int KARYO_UC_REG_RSP = 44;
constexpr int KARYO_UC_REG_R8 = 106;
constexpr int KARYO_UC_REG_R9 = 107;
constexpr int KARYO_UC_REG_R10 = 108;
constexpr int KARYO_UC_REG_R11 = 109;
constexpr int KARYO_UC_REG_R12 = 110;
constexpr int KARYO_UC_REG_R13 = 111;
constexpr int KARYO_UC_REG_R14 = 112;
constexpr int KARYO_UC_REG_R15 = 113;

uc_err uc_open(unsigned int arch, unsigned int mode, uc_engine** uc);
uc_err uc_ctl(uc_engine* uc, uint32_t control, ...);
uc_err uc_close(uc_engine* uc);
const char* uc_strerror(uc_err code);
uc_err uc_mem_map(uc_engine* uc, uint64_t address, size_t size, uint32_t perms);
uc_err uc_mem_protect(uc_engine* uc, uint64_t address, size_t size, uint32_t perms);
uc_err uc_mem_write(uc_engine* uc, uint64_t address, const void* bytes, size_t size);
uc_err uc_mem_read(uc_engine* uc, uint64_t address, void* bytes, size_t size);
uc_err uc_reg_write(uc_engine* uc, int regid, const void* value);
uc_err uc_reg_read(uc_engine* uc, int regid, void* value);
uc_err uc_hook_add(uc_engine* uc, uc_hook* hh, int type, void* callback, void* user_data, uint64_t begin, uint64_t end,
                   ...);
uc_err uc_emu_start(uc_engine* uc, uint64_t begin, uint64_t until, uint64_t timeout, size_t count);
uc_err uc_emu_stop(uc_engine* uc);
}

namespace karyo {

const VA MicroEmulator::kDefaultStackBase = 0x7FF00000ULL;  // KARYO-ALLOW: MicroEmulator synthetic memory layout
const VA MicroEmulator::kTebBase64 = 0x7FFDF0000000ULL;     // KARYO-ALLOW: MicroEmulator synthetic memory layout
const VA MicroEmulator::kPebBase64 = 0x7FFD80000000ULL;     // KARYO-ALLOW: MicroEmulator synthetic memory layout
const VA MicroEmulator::kTebBase32 = 0x7FFDF000ULL;         // KARYO-ALLOW: MicroEmulator synthetic memory layout
const VA MicroEmulator::kPebBase32 = 0x7FFD8000ULL;         // KARYO-ALLOW: MicroEmulator synthetic memory layout

void EmulationResult::apply_snapshots_to_overlay(OverlayMap& ov, MemoryMutability mut, const std::string& label) const {
  for (const auto& [va, bytes] : snapshots) {
    ov.add_region(va, bytes, mut, label);
  }
}

namespace {

std::string to_lower_str(std::string s) {
  for (char& c : s)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

struct RegMapEntry {
  std::string name;
  int uc_id;
};

int uc_id_for_reg(Arch arch, std::string_view canonical_name) {
  if (arch == Arch::X86_64) {
    if (canonical_name == "RAX") return KARYO_UC_REG_RAX;
    if (canonical_name == "RBX") return KARYO_UC_REG_RBX;
    if (canonical_name == "RCX") return KARYO_UC_REG_RCX;
    if (canonical_name == "RDX") return KARYO_UC_REG_RDX;
    if (canonical_name == "RSI") return KARYO_UC_REG_RSI;
    if (canonical_name == "RDI") return KARYO_UC_REG_RDI;
    if (canonical_name == "RBP") return KARYO_UC_REG_RBP;
    if (canonical_name == "RSP") return KARYO_UC_REG_RSP;
    if (canonical_name == "R8") return KARYO_UC_REG_R8;
    if (canonical_name == "R9") return KARYO_UC_REG_R9;
    if (canonical_name == "R10") return KARYO_UC_REG_R10;
    if (canonical_name == "R11") return KARYO_UC_REG_R11;
    if (canonical_name == "R12") return KARYO_UC_REG_R12;
    if (canonical_name == "R13") return KARYO_UC_REG_R13;
    if (canonical_name == "R14") return KARYO_UC_REG_R14;
    if (canonical_name == "R15") return KARYO_UC_REG_R15;
    if (canonical_name == "RIP") return KARYO_UC_REG_RIP;
  } else {
    if (canonical_name == "EAX") return KARYO_UC_REG_EAX;
    if (canonical_name == "EBX") return KARYO_UC_REG_EBX;
    if (canonical_name == "ECX") return KARYO_UC_REG_ECX;
    if (canonical_name == "EDX") return KARYO_UC_REG_EDX;
    if (canonical_name == "ESI") return KARYO_UC_REG_ESI;
    if (canonical_name == "EDI") return KARYO_UC_REG_EDI;
    if (canonical_name == "EBP") return KARYO_UC_REG_EBP;
    if (canonical_name == "ESP") return KARYO_UC_REG_ESP;
    if (canonical_name == "EIP") return KARYO_UC_REG_EIP;
  }
  throw std::logic_error("Unknown canonical register name in emulator reg_table");
}

std::vector<RegMapEntry> reg_table(Arch arch) {
  std::vector<RegMapEntry> out;
  const auto gprs = state_gpr_order(arch);
  out.reserve(gprs.size() + 1);
  for (const char* rn : gprs) {
    out.push_back({to_lower_str(rn), uc_id_for_reg(arch, rn)});
  }
  const char* ip = ip_reg_name(arch);
  out.push_back({to_lower_str(ip), uc_id_for_reg(arch, ip)});
  return out;
}

std::map<std::string, uint64_t> read_all_gprs(uc_engine* uc, Arch arch, const std::vector<RegMapEntry>& rtable) {
  std::map<std::string, uint64_t> regs;
  for (const auto& re : rtable) {
    if (arch == Arch::X86_64) {
      uint64_t v64 = 0;
      uc_reg_read(uc, re.uc_id, &v64);
      regs[re.name] = v64;
    } else {
      uint32_t v32 = 0;
      uc_reg_read(uc, re.uc_id, &v32);
      regs[re.name] = v32;
    }
  }
  if (arch == Arch::X86_64) {
    uint64_t efl = 0;
    if (uc_reg_read(uc, KARYO_UC_REG_EFLAGS, &efl) == KARYO_UC_ERR_OK) {
      regs["eflags"] = efl;
    }
    uint64_t gs_b = 0;
    if (uc_reg_read(uc, KARYO_UC_REG_GS_BASE, &gs_b) == KARYO_UC_ERR_OK) {
      regs["gs_base"] = gs_b;
    }
  } else {
    uint64_t efl = 0;
    if (uc_reg_read(uc, KARYO_UC_REG_EFLAGS, &efl) == KARYO_UC_ERR_OK) {
      regs["eflags"] = static_cast<uint32_t>(efl);
    }
    uint64_t fs_b = 0;
    if (uc_reg_read(uc, KARYO_UC_REG_FS_BASE, &fs_b) == KARYO_UC_ERR_OK) {
      regs["fs_base"] = fs_b;
    }
  }
  const int max_xmm = (arch == Arch::X86_64) ? 16 : 8;
  for (int i = 0; i < max_xmm; ++i) {
    uint64_t xmm[2] = {0, 0};
    if (uc_reg_read(uc, KARYO_UC_REG_XMM0 + i, xmm) == KARYO_UC_ERR_OK) {
      std::string base = "xmm" + std::to_string(i);
      regs[base] = xmm[0];
      regs[base + "_hi"] = xmm[1];
    }
  }
  return regs;
}

struct UcGuard {
  uc_engine* uc = nullptr;
  ~UcGuard() {
    if (uc) uc_close(uc);
  }
};

constexpr size_t kMaxTraceEntries = 250000;

struct PcHitTracker {
  uint64_t hits = 0;
  uint64_t stop_on_hit = 0;
  bool watch_only = false;
};

struct TraceHookCtx {
  uint64_t count = 0;
  bool record = true;
  bool stopped_cleanly = false;
  bool stopped_at_noreturn = false;
  bool trace_truncated = false;
  Arch arch = Arch::X86_64;
  const std::vector<RegMapEntry>* rtable = nullptr;
  std::vector<VA>* pcs = nullptr;
  VA last_pc = 0;
  const EmulationOptions* opts = nullptr;
  std::vector<MemWriteEvent>* mem_writes = nullptr;
  std::vector<MemReadEvent>* mem_reads = nullptr;
  std::vector<BreakpointHit>* bp_hits = nullptr;
  uint32_t indirect_jumps_seen = 0;
  uint64_t ret_sentinel = 0;
  uc_engine* uc = nullptr;
  struct ActivePcHook {
    const PcHookSpec* spec = nullptr;
    uint64_t hits = 0;
  };
  ZydisDecoder zydis_dec{};
  std::unordered_map<uint64_t, uint32_t> block_insn_cache;
  std::unordered_map<VA, PcHitTracker> pc_hit_trackers;
  std::unordered_map<VA, std::vector<ActivePcHook>> pc_hooks;
  bool pc_redirected = false;
  VA redirect_pc = 0;
  std::string hook_error;
};

void block_hook_cb(uc_engine* uc, uint64_t address, uint32_t size, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  if (address == ctx->ret_sentinel) {
    ctx->stopped_cleanly = true;
    uc_emu_stop(uc);
    return;
  }
  uint64_t key = address ^ (static_cast<uint64_t>(size) << 48);
  auto it = ctx->block_insn_cache.find(key);
  if (it != ctx->block_insn_cache.end()) {
    ctx->count += it->second;
    return;
  }
  uint32_t n = 0;
  if (size > 0 && size <= 4096) {
    std::array<uint8_t, 4096> buf;
    if (uc_mem_read(uc, address, buf.data(), size) == KARYO_UC_ERR_OK) {
      size_t off = 0;
      ZydisDecodedInstruction ins;
      while (off < size) {
        if (ZYAN_SUCCESS(ZydisDecoderDecodeInstruction(&ctx->zydis_dec, nullptr, buf.data() + off, size - off, &ins))) {
          ++n;
          off += ins.length;
        } else {
          ++n;
          ++off;
        }
      }
    }
  }
  if (n == 0) n = 1;
  ctx->block_insn_cache.emplace(key, n);
  ctx->count += n;
}

bool match_watch_range(const std::vector<std::pair<VA, size_t>>& ranges, uint64_t address) {
  for (const auto& [r_va, r_sz] : ranges) {
    if (r_sz == 0 || (address >= r_va && (address - r_va) < r_sz)) return true;
  }
  return false;
}

VA read_current_pc(uc_engine* uc, const TraceHookCtx* ctx) {
  VA pc = ctx->last_pc;
  if (uc) {
    if (ctx->arch == Arch::X86_64) {
      uint64_t rip = 0;
      if (uc_reg_read(uc, KARYO_UC_REG_RIP, &rip) == KARYO_UC_ERR_OK && rip != 0) pc = rip;
    } else {
      uint32_t eip = 0;
      if (uc_reg_read(uc, KARYO_UC_REG_EIP, &eip) == KARYO_UC_ERR_OK && eip != 0) pc = eip;
    }
  }
  return pc;
}

std::map<std::string, uint64_t> capture_event_regs(uc_engine* uc, const TraceHookCtx* ctx, VA pc, bool enabled) {
  std::map<std::string, uint64_t> regs;
  if (enabled && uc && ctx->rtable) {
    regs = read_all_gprs(uc, ctx->arch, *ctx->rtable);
    regs[ctx->arch == Arch::X86_64 ? "rip" : "eip"] = pc;
  }
  return regs;
}

template <typename CheckFn>
bool install_mem_watch_hooks(uc_engine* uc, int hook_type, void* cb, TraceHookCtx* hook_ctx,
                             const std::vector<std::pair<VA, size_t>>& ranges, const char* label, CheckFn&& check_uc) {
  if (ranges.empty()) return true;
  for (const auto& [r_va, r_sz] : ranges) {
    if (r_sz == 0) {
      uc_hook hh = 0;
      return check_uc(uc_hook_add(uc, &hh, hook_type, cb, hook_ctx, 1, 0), label);
    }
  }
  std::vector<std::pair<uint64_t, uint64_t>> intervals;
  intervals.reserve(ranges.size());
  for (const auto& [r_va, r_sz] : ranges) {
    const uint64_t r_end = (r_sz - 1 > std::numeric_limits<uint64_t>::max() - r_va)
                               ? std::numeric_limits<uint64_t>::max()
                               : (r_va + r_sz - 1);
    intervals.emplace_back(r_va, r_end);
  }
  std::sort(intervals.begin(), intervals.end());
  std::vector<std::pair<uint64_t, uint64_t>> merged;
  for (const auto& [lo, hi] : intervals) {
    if (!merged.empty() &&
        (merged.back().second == std::numeric_limits<uint64_t>::max() || lo <= merged.back().second + 1)) {
      merged.back().second = std::max(merged.back().second, hi);
    } else {
      merged.emplace_back(lo, hi);
    }
  }
  for (const auto& [lo, hi] : merged) {
    uc_hook hh = 0;
    if (!check_uc(uc_hook_add(uc, &hh, hook_type, cb, hook_ctx, lo, hi), label)) return false;
  }
  return true;
}

void mem_write_hook_cb(uc_engine* uc, int /*type*/, uint64_t address, int size, int64_t value, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  if (!ctx->opts || ctx->opts->watch_write_ranges.empty()) return;
  if (ctx->mem_writes && ctx->mem_writes->size() >= ctx->opts->max_write_events) return;
  if (!match_watch_range(ctx->opts->watch_write_ranges, address)) return;

  VA pc = read_current_pc(uc, ctx);
  uint64_t uval = (size >= 8) ? static_cast<uint64_t>(value)
                              : (size > 0 ? (static_cast<uint64_t>(value) & ((1ULL << (size * 8)) - 1)) : 0ULL);
  if (ctx->mem_writes) {
    auto regs = capture_event_regs(uc, ctx, pc, ctx->opts->capture_write_regs);
    ctx->mem_writes->push_back(MemWriteEvent{ctx->count, pc, static_cast<VA>(address),
                                             static_cast<uint32_t>(std::max(size, 0)), uval, std::move(regs)});
  }
}

void mem_read_hook_cb(uc_engine* uc, int /*type*/, uint64_t address, int size, int64_t /*value*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  if (!ctx->opts || ctx->opts->watch_read_ranges.empty()) return;
  if (ctx->mem_reads && ctx->mem_reads->size() >= ctx->opts->max_read_events) return;
  if (!match_watch_range(ctx->opts->watch_read_ranges, address)) return;

  VA pc = read_current_pc(uc, ctx);
  uint64_t uval = 0;
  const size_t read_sz = (size > 0) ? std::min<size_t>(static_cast<size_t>(size), 8) : 0;
  if (uc && read_sz > 0) {
    std::array<uint8_t, 8> buf{};
    if (uc_mem_read(uc, address, buf.data(), read_sz) == KARYO_UC_ERR_OK) {
      for (size_t i = 0; i < read_sz; ++i) {
        uval |= static_cast<uint64_t>(buf[i]) << (i * 8);
      }
    }
  }
  if (ctx->mem_reads) {
    auto regs = capture_event_regs(uc, ctx, pc, ctx->opts->capture_read_regs);
    ctx->mem_reads->push_back(MemReadEvent{ctx->count, pc, static_cast<VA>(address),
                                           static_cast<uint32_t>(std::max(size, 0)), uval, std::move(regs)});
  }
}

void record_bp_hit(uc_engine* uc, uint64_t address, TraceHookCtx* ctx) {
  if (ctx->opts && ctx->bp_hits && ctx->rtable && ctx->bp_hits->size() < ctx->opts->max_bp_hits) {
    auto regs = read_all_gprs(uc, ctx->arch, *ctx->rtable);
    regs[ctx->arch == Arch::X86_64 ? "rip" : "eip"] = static_cast<VA>(address);
    ctx->bp_hits->push_back(BreakpointHit{ctx->count, static_cast<VA>(address), std::move(regs)});
  }
}

void bp_watch_hook_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  record_bp_hit(uc, address, ctx);
}

uint32_t cpuid_hook_cb(uc_engine* uc, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  if (!ctx || !ctx->opts) return 0;
  const bool is64 = ctx->arch == Arch::X86_64;
  uint64_t leaf = 0;
  uint64_t subleaf = 0;
  uc_reg_read(uc, is64 ? KARYO_UC_REG_RAX : KARYO_UC_REG_EAX, &leaf);
  uc_reg_read(uc, is64 ? KARYO_UC_REG_RCX : KARYO_UC_REG_ECX, &subleaf);
  auto hit = lookup_cpuid(ctx->opts->cpuid, static_cast<uint32_t>(leaf), static_cast<uint32_t>(subleaf));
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

void bp_stop_hook_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  record_bp_hit(uc, address, ctx);
  ctx->stopped_cleanly = true;
  if (uc) uc_emu_stop(uc);
}

void bp_hit_hook_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  auto it = ctx->pc_hit_trackers.find(static_cast<VA>(address));
  if (it == ctx->pc_hit_trackers.end()) return;
  auto& tracker = it->second;
  const uint64_t hits = ++tracker.hits;
  const bool should_stop = (tracker.stop_on_hit > 0 && hits == tracker.stop_on_hit);
  if (should_stop || tracker.watch_only) {
    record_bp_hit(uc, address, ctx);
  }
  if (should_stop) {
    ctx->stopped_cleanly = true;
    if (uc) uc_emu_stop(uc);
  }
}

void ret_sentinel_stop_hook_cb(uc_engine* uc, uint64_t /*address*/, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  ctx->stopped_cleanly = true;
  if (uc) uc_emu_stop(uc);
}

class UnicornPcHookContext final : public PcHookContext {
 public:
  UnicornPcHookContext(uc_engine* uc, Arch arch, const std::vector<RegMapEntry>& rtable, VA pc, uint64_t hit_count)
      : uc_(uc), arch_(arch), rtable_(rtable), pc_(pc), hit_count_(hit_count) {}

  Arch arch() const override { return arch_; }
  VA pc() const override { return pc_; }
  uint64_t hit_count() const override { return hit_count_; }

  int resolve_reg_id(std::string_view name, std::string& label_out) const {
    label_out = to_lower_str(std::string(name));
    if (label_out == "eflags" || label_out == "rflags") return KARYO_UC_REG_EFLAGS;
    for (const auto& re : rtable_) {
      if (label_out == re.name) return re.uc_id;
    }
    throw std::invalid_argument("PcHookContext: unknown register '" + std::string(name) + "'");
  }

  uint64_t read_reg(std::string_view name) const override {
    std::string label;
    const int uc_id = resolve_reg_id(name, label);
    uint64_t v = 0;
    if (uc_reg_read(uc_, uc_id, &v) != KARYO_UC_ERR_OK) {
      throw std::runtime_error("PcHookContext::read_reg failed for " + label);
    }
    return (arch_ == Arch::X86) ? (v & 0xFFFFFFFFULL) : v;
  }

  void write_reg(std::string_view name, uint64_t value) override {
    std::string label;
    const int uc_id = resolve_reg_id(name, label);
    if ((arch_ == Arch::X86_64 && label == "rip") || (arch_ == Arch::X86 && label == "eip")) {
      set_pc(value);
      return;
    }
    uint32_t v32 = static_cast<uint32_t>(value);
    const void* src = (arch_ == Arch::X86_64) ? static_cast<const void*>(&value) : static_cast<const void*>(&v32);
    if (uc_reg_write(uc_, uc_id, src) != KARYO_UC_ERR_OK) {
      throw std::runtime_error("PcHookContext::write_reg failed for " + label);
    }
  }

  std::vector<uint8_t> read_mem(VA va, size_t size) const override {
    if (size == 0) return {};
    std::vector<uint8_t> buf(size, 0);
    uc_err e = uc_mem_read(uc_, (arch_ == Arch::X86) ? (va & 0xFFFFFFFFULL) : va, buf.data(), size);
    if (e != KARYO_UC_ERR_OK) {
      throw std::runtime_error(std::string("PcHookContext::read_mem failed: ") + uc_strerror(e));
    }
    return buf;
  }

  void write_mem(VA va, const uint8_t* data, size_t size) override {
    if (size == 0) return;
    if (data == nullptr) throw std::invalid_argument("PcHookContext::write_mem: null data pointer");
    uc_err e = uc_mem_write(uc_, (arch_ == Arch::X86) ? (va & 0xFFFFFFFFULL) : va, data, size);
    if (e != KARYO_UC_ERR_OK) {
      throw std::runtime_error(std::string("PcHookContext::write_mem failed: ") + uc_strerror(e));
    }
  }

  void set_pc(VA next_pc) override {
    redirected = true;
    next_va = (arch_ == Arch::X86) ? (next_pc & 0xFFFFFFFFULL) : next_pc;
  }

  void stop() override { stopped = true; }

  bool redirected = false;
  VA next_va = 0;
  bool stopped = false;

 private:
  uc_engine* uc_;
  Arch arch_;
  const std::vector<RegMapEntry>& rtable_;
  VA pc_;
  uint64_t hit_count_;
};

void pc_hook_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  if (!ctx || !ctx->rtable) return;
  auto it = ctx->pc_hooks.find(static_cast<VA>(address));
  if (it == ctx->pc_hooks.end()) return;
  for (auto& ah : it->second) {
    if (!ah.spec) continue;
    const uint64_t hit_no = ++ah.hits;
    UnicornPcHookContext uctx(uc, ctx->arch, *ctx->rtable, static_cast<VA>(address), hit_no);
    try {
      if (ah.spec->callback) {
        ah.spec->callback(uctx);
      } else if (ah.spec->fast_return) {
        uctx.return_from_call(ah.spec->ret_value, ah.spec->pop_bytes);
      }
    } catch (const std::exception& ex) {
      ctx->hook_error = ex.what();
      if (uc) uc_emu_stop(uc);
      return;
    }
    if (uctx.stopped) {
      ctx->stopped_cleanly = true;
      if (uc) uc_emu_stop(uc);
      return;
    }
    if (uctx.redirected) {
      ctx->pc_redirected = true;
      ctx->redirect_pc = uctx.next_va;
      if (uc) uc_emu_stop(uc);
      return;
    }
  }
}

void code_hook_cb(uc_engine* uc, uint64_t address, uint32_t size, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  ctx->last_pc = static_cast<VA>(address);
  ++ctx->count;
  if (ctx->record && ctx->pcs) {
    if (ctx->pcs->size() < kMaxTraceEntries) {
      ctx->pcs->push_back(static_cast<VA>(address));
    } else {
      ctx->trace_truncated = true;
    }
  }

  if (ctx->opts && ctx->opts->stop_after_indirect_jumps > 0 && ctx->uc) {
    if (ctx->indirect_jumps_seen >= ctx->opts->stop_after_indirect_jumps) {
      ctx->stopped_cleanly = true;
      uc_emu_stop(ctx->uc);
      return;
    }

    uint8_t insn_bytes[16] = {0};
    size_t fetch_sz = std::min<size_t>(size > 0 ? size : 15, sizeof(insn_bytes));
    if (uc_mem_read(uc, address, insn_bytes, fetch_sz) == KARYO_UC_ERR_OK) {
      ZydisDecodedInstruction zinsn;
      ZydisDecodedOperand zops[ZYDIS_MAX_OPERAND_COUNT];
      if (ZYAN_SUCCESS(ZydisDecoderDecodeFull(&ctx->zydis_dec, insn_bytes, fetch_sz, &zinsn, zops))) {
        bool is_indirect_branch = false;
        if (zinsn.mnemonic == ZYDIS_MNEMONIC_JMP || zinsn.mnemonic == ZYDIS_MNEMONIC_CALL) {
          if (zinsn.operand_count_visible >= 1 &&
              (zops[0].type == ZYDIS_OPERAND_TYPE_REGISTER || zops[0].type == ZYDIS_OPERAND_TYPE_MEMORY)) {
            is_indirect_branch = true;
          }
        } else if (zinsn.mnemonic == ZYDIS_MNEMONIC_RET) {
          uint64_t rsp_val = 0;
          int esp_reg = (ctx->arch == Arch::X86_64) ? KARYO_UC_REG_RSP : KARYO_UC_REG_ESP;
          if (uc_reg_read(uc, esp_reg, &rsp_val) == KARYO_UC_ERR_OK) {
            uint64_t ret_target = 0;
            size_t ptr_sz = (ctx->arch == Arch::X86_64) ? 8 : 4;
            if (uc_mem_read(uc, rsp_val, &ret_target, ptr_sz) == KARYO_UC_ERR_OK) {
              if (ret_target != ctx->ret_sentinel) {
                is_indirect_branch = true;
              }
            }
          }
        }

        if (is_indirect_branch) {
          ++ctx->indirect_jumps_seen;
        }
      }
    }
  }
}

void noreturn_stop_hook_cb(uc_engine* uc, uint64_t /*address*/, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  ctx->stopped_cleanly = true;
  ctx->stopped_at_noreturn = true;
  if (uc) uc_emu_stop(uc);
}

const VA& kDefaultStackBase = MicroEmulator::kDefaultStackBase;
constexpr size_t kDefaultStackSize = MicroEmulator::kDefaultStackSize;
constexpr VA kRetSentinelVa = 0x7FE00000ULL;  // KARYO-ALLOW: MicroEmulator synthetic memory layout
const VA& kTebBase64 = MicroEmulator::kTebBase64;
const VA& kPebBase64 = MicroEmulator::kPebBase64;
const VA& kTebBase32 = MicroEmulator::kTebBase32;
const VA& kPebBase32 = MicroEmulator::kPebBase32;
constexpr VA kGdtBase32 = 0x7FFC0000ULL;  // KARYO-ALLOW: MicroEmulator 32-bit GDT page
constexpr size_t kTebPebSize = MicroEmulator::kTebPebSize;
constexpr VA kDefaultScratchBase = 0x60000000ULL;   // KARYO-ALLOW: MicroEmulator synthetic memory layout
constexpr VA kFallbackScratchBase = 0x10000000ULL;  // KARYO-ALLOW: MicroEmulator synthetic memory layout
constexpr VA kX86UserLimitVa = 0xFFF00000ULL;       // KARYO-ALLOW: MicroEmulator synthetic memory layout
constexpr VA kX64UserLimitVa = 0x7FFFFFFFFFFFULL;   // KARYO-ALLOW: MicroEmulator synthetic memory layout

std::array<uint8_t, 8> encode_x86_gdt_desc(uint32_t base, uint32_t limit, uint8_t access, uint8_t flags) {
  return {
      static_cast<uint8_t>(limit & 0xFFU),
      static_cast<uint8_t>((limit >> 8) & 0xFFU),
      static_cast<uint8_t>(base & 0xFFU),
      static_cast<uint8_t>((base >> 8) & 0xFFU),
      static_cast<uint8_t>((base >> 16) & 0xFFU),
      access,
      static_cast<uint8_t>(((flags & 0x0FU) << 4) | ((limit >> 16) & 0x0FU)),
      static_cast<uint8_t>((base >> 24) & 0xFFU),
  };
}

bool has_reg_case_insensitive(const std::map<std::string, uint64_t>& regs, std::string_view needle) {
  for (const auto& [k, _] : regs) {
    if (detail::ascii_iequals(k, needle)) return true;
  }
  return false;
}

std::optional<uint64_t> lookup_reg_ci(const std::map<std::string, uint64_t>& regs, std::string_view needle) {
  for (const auto& [k, v] : regs) {
    if (detail::ascii_iequals(k, needle)) return v;
  }
  return std::nullopt;
}

void seed_callee_saved_canaries(Arch arch, EmulationOptions& opts) {
  auto set_if_absent = [&](const char* name, uint64_t val) {
    if (!has_reg_case_insensitive(opts.initial_regs, name)) {
      opts.initial_regs[name] = val;
    }
  };
  if (arch == Arch::X86_64) {
    // KARYO-ALLOW: Non-zero ABI callee-saved canaries detect clobbers to 0.
    static constexpr std::pair<const char*, uint64_t> kX64Canaries[] = {
        {"rbx", 0x1111222233334444ULL},  // KARYO-ALLOW: ABI canary
        {"rbp", 0x2222333344445555ULL},  // KARYO-ALLOW: ABI canary
        {"rsi", 0x3333444455556666ULL},  // KARYO-ALLOW: ABI canary
        {"rdi", 0x4444555566667777ULL},  // KARYO-ALLOW: ABI canary
        {"r12", 0x5555666677778888ULL},  // KARYO-ALLOW: ABI canary
        {"r13", 0x6666777788889999ULL},  // KARYO-ALLOW: ABI canary
        {"r14", 0x777788889999AAAAULL},  // KARYO-ALLOW: ABI canary
        {"r15", 0x88889999AAAABBBBULL},  // KARYO-ALLOW: ABI canary
    };
    for (const auto& [name, val] : kX64Canaries) {
      set_if_absent(name, val);
    }
    for (int i = 6; i <= 15; ++i) {
      std::string lo_name = "xmm" + std::to_string(i);
      std::string hi_name = lo_name + "_hi";
      uint64_t lo_val = 0x1020304050607000ULL + static_cast<uint64_t>(i);  // KARYO-ALLOW: ABI canary
      uint64_t hi_val = 0xA0B0C0D0E0F01000ULL + static_cast<uint64_t>(i);  // KARYO-ALLOW: ABI canary
      set_if_absent(lo_name.c_str(), lo_val);
      set_if_absent(hi_name.c_str(), hi_val);
    }
  } else {
    static constexpr std::pair<const char*, uint64_t> kX86Canaries[] = {
        {"ebx", 0x11223344ULL},  // KARYO-ALLOW: ABI canary
        {"ebp", 0x22334455ULL},  // KARYO-ALLOW: ABI canary
        {"esi", 0x33445566ULL},  // KARYO-ALLOW: ABI canary
        {"edi", 0x44556677ULL},  // KARYO-ALLOW: ABI canary
    };
    for (const auto& [name, val] : kX86Canaries) {
      set_if_absent(name, val);
    }
  }
}

bool compare_emulation_outputs(Arch arch, const EmulationResult& ra, const EmulationResult& rb,
                               bool compare_primary_ret, const std::vector<std::string>& compare_regs,
                               const std::vector<std::pair<VA, size_t>>& compare_mem, const std::string& label_prefix,
                               VectorDiffResult& vr) {
  if (!ra.halted_cleanly || !rb.halted_cleanly) {
    if (ra.hit_insn_limit || rb.hit_insn_limit) {
      vr.status = "budget_exceeded";
    } else if (!ra.halted_cleanly && !rb.halted_cleanly) {
      vr.status = "both_faulted";
    } else {
      vr.status = "one_faulted";
    }
    vr.reason = label_prefix + "emulation error: A='" + ra.error + "' B='" + rb.error + "'";
    return false;
  }

  if (ra.halted_at_noreturn || rb.halted_at_noreturn) {
    if (!ra.halted_at_noreturn || !rb.halted_at_noreturn || ra.final_pc != rb.final_pc) {
      vr.status = "ret_mismatch";
      vr.reason = label_prefix + "Mismatch on noreturn API termination";
      return false;
    }
  } else {
    if (compare_primary_ret && vr.expected_ret != vr.actual_ret) {
      vr.status = "ret_mismatch";
      vr.reason = label_prefix + "Return value mismatch";
      return false;
    }

    for (const auto& reg_spec : compare_regs) {
      std::string low = to_lower_str(reg_spec);
      if (low == "xmm0_32") {
        auto va = lookup_reg_ci(ra.final_regs, "xmm0");
        auto vb = lookup_reg_ci(rb.final_regs, "xmm0");
        if (!va || !vb || (static_cast<uint32_t>(*va) != static_cast<uint32_t>(*vb))) {
          vr.status = "ret_mismatch";
          vr.reason = label_prefix + "Register xmm0_32 mismatch";
          return false;
        }
      } else if (low == "xmm0_128") {
        auto va_lo = lookup_reg_ci(ra.final_regs, "xmm0");
        auto vb_lo = lookup_reg_ci(rb.final_regs, "xmm0");
        auto va_hi = lookup_reg_ci(ra.final_regs, "xmm0_hi");
        auto vb_hi = lookup_reg_ci(rb.final_regs, "xmm0_hi");
        if (!va_lo || !vb_lo || !va_hi || !vb_hi || *va_lo != *vb_lo || *va_hi != *vb_hi) {
          vr.status = "ret_mismatch";
          vr.reason = label_prefix + "Register xmm0_128 mismatch";
          return false;
        }
      } else {
        auto va = lookup_reg_ci(ra.final_regs, low);
        auto vb = lookup_reg_ci(rb.final_regs, low);
        if (!va || !vb || *va != *vb) {
          vr.status = "ret_mismatch";
          vr.reason = label_prefix + "Register '" + reg_spec + "' mismatch";
          return false;
        }
      }
    }

    const std::string sp_reg = to_lower_str(sp_reg_name(arch));
    if (lookup_reg_ci(ra.final_regs, sp_reg) != lookup_reg_ci(rb.final_regs, sp_reg)) {
      vr.status = "abi_mismatch";
      vr.reason = label_prefix + "Stack pointer (" + sp_reg + ") mismatch";
      return false;
    }

    for (const char* cs_canon : callee_saved_gprs(arch)) {
      const std::string cs = to_lower_str(cs_canon);
      if (lookup_reg_ci(ra.final_regs, cs) != lookup_reg_ci(rb.final_regs, cs)) {
        vr.status = "abi_mismatch";
        vr.reason = label_prefix + "Callee-saved register '" + cs + "' mismatch";
        return false;
      }
    }
    if (arch == Arch::X86_64) {
      for (int i = 6; i <= 15; ++i) {
        std::string lo_name = "xmm" + std::to_string(i);
        std::string hi_name = lo_name + "_hi";
        if (lookup_reg_ci(ra.final_regs, lo_name) != lookup_reg_ci(rb.final_regs, lo_name) ||
            lookup_reg_ci(ra.final_regs, hi_name) != lookup_reg_ci(rb.final_regs, hi_name)) {
          vr.status = "abi_mismatch";
          vr.reason = label_prefix + "Callee-saved register '" + lo_name + "' mismatch";
          return false;
        }
      }
    }

    constexpr uint64_t kDfMask = 0x400ULL;
    uint64_t df_a = lookup_reg_ci(ra.final_regs, "eflags").value_or(0) & kDfMask;
    uint64_t df_b = lookup_reg_ci(rb.final_regs, "eflags").value_or(0) & kDfMask;
    if (df_a != df_b) {
      vr.status = "abi_mismatch";
      vr.reason = label_prefix + "Direction Flag (DF) mismatch";
      return false;
    }
  }

  for (const auto& [cmp_va, cmp_sz] : compare_mem) {
    if (cmp_sz == 0) continue;
    auto ita = ra.snapshots.find(cmp_va);
    auto itb = rb.snapshots.find(cmp_va);
    if (ita == ra.snapshots.end() || itb == rb.snapshots.end() || ita->second.size() != cmp_sz ||
        itb->second.size() != cmp_sz || ita->second != itb->second) {
      std::ostringstream hs;
      hs << std::hex << cmp_va;
      vr.status = "mem_mismatch";
      vr.reason = label_prefix + "Memory/global mismatch at VA 0x" + hs.str();
      return false;
    }
  }

  vr.status = "match";
  vr.reason = "matched";
  return true;
}

}  // namespace

MicroEmulator::MicroEmulator(Arch arch) : arch_(arch) {}
MicroEmulator::~MicroEmulator() = default;

bool MicroEmulator::resolve_stack_layout(Arch arch, const EmulationOptions& opts, VA& out_base, size_t& out_size,
                                         std::string* out_err) {
  constexpr size_t kMinStackSize = 0x2000;
  size_t sz = opts.stack_size;
  if (sz == 0) {
    sz = kDefaultStackSize;
  } else {
    if (sz < kMinStackSize) {
      if (out_err) *out_err = "Invalid stack_size: must be at least 0x2000 bytes";
      return false;
    }
    if (sz > std::numeric_limits<size_t>::max() - 0xFFFULL) {
      if (out_err) *out_err = "Invalid stack_size: page-alignment overflow";
      return false;
    }
    sz = (sz + 0xFFFULL) & ~0xFFFULL;
  }

  VA base = 0;
  if (opts.stack_base_override.has_value()) {
    base = *opts.stack_base_override & ~0xFFFULL;
  } else if (sz <= kDefaultStackSize) {
    base = kDefaultStackBase;
  } else {
    // Grow large stacks strictly below `PEImage::kSyntheticImportBase` so they never collide with
    // synthetic IAT stubs, the return sentinel, 32-bit GDT/PEB/TEB pages, or `KUSER_SHARED_DATA`.
    const VA large_top = PEImage::kSyntheticImportBase - 0x100000ULL;
    constexpr VA kMinAutoStackBase = VA{16} << 20;
    if (sz > large_top - kMinAutoStackBase) {
      if (out_err) *out_err = "Invalid stack_size: exceeds available auto-placed stack space";
      return false;
    }
    base = large_top - sz;
  }

  // Keep `base + sz` strictly below 4 GB on x86-32 (so 32-bit `TEB.StackBase` never wraps to 0)
  // and below the top unmapped guard page on x86-64.
  const uint64_t max_end =
      (arch == Arch::X86) ? ((uint64_t{1} << 32) - 0x1000ULL) : (std::numeric_limits<uint64_t>::max() - 0xFFFULL);
  if (base >= max_end || static_cast<uint64_t>(sz) > max_end - base) {
    if (out_err) *out_err = "Invalid stack_size: stack range overflows address space";
    return false;
  }
  out_base = base;
  out_size = sz;
  return true;
}

EmulationResult MicroEmulator::emulate(const PEImage& image, VA start_va, const OverlayMap* overlay,
                                       const EmulationOptions& opts) const {
  EmulationResult res;
  const OverlayMap& mem = overlay ? *overlay : image.base_overlay();

  UcGuard guard;
  unsigned int mode = (arch_ == Arch::X86_64) ? KARYO_UC_MODE_64 : KARYO_UC_MODE_32;
  uc_err err = uc_open(KARYO_UC_ARCH_X86, mode, &guard.uc);
  if (err != KARYO_UC_ERR_OK) {
    res.error = std::string("uc_open failed: ") + uc_strerror(err);
    return res;
  }

  auto check_uc = [&](uc_err e, const char* what) -> bool {
    if (e != KARYO_UC_ERR_OK) {
      res.error = std::string(what) + " failed: " + uc_strerror(e);
      return false;
    }
    return true;
  };

  // Enable Haswell CPU model so AES-NI, PCLMULQDQ, RDTSCP, RDRAND, and BMI1/2 execute natively.
  if (!check_uc(uc_ctl(guard.uc, KARYO_UC_CTL_SET_CPU_MODEL, KARYO_UC_CPU_X86_HASWELL), "uc_ctl(CPU_MODEL)")) {
    return res;
  }

  // Coalesce all required page-aligned [start, end) intervals before calling uc_mem_map once per
  // contiguous range (avoids thousands of per-page uc_mem_map calls on large 10+ MB PE images),
  // while tracking per-page W^X permissions so PE sections retain their actual protection bits.
  uint64_t stack_base = 0;
  size_t stack_size = 0;
  if (!resolve_stack_layout(arch_, opts, stack_base, stack_size, &res.error)) {
    return res;
  }
  const uint64_t ret_sentinel = kRetSentinelVa;

  struct PermInterval {
    uint64_t start = 0;
    uint64_t end = 0;
    uint32_t perms = KARYO_UC_PROT_NONE;
  };
  std::vector<PermInterval> all_ivs;
  std::vector<std::pair<uint64_t, uint64_t>> sec_covered;

  auto queue_perm = [&](VA va, size_t sz, uint32_t perms) {
    uint64_t p_start = va & ~0xFFFULL;
    uint64_t p_end = (va + std::max<size_t>(1, sz) + 0xFFFULL) & ~0xFFFULL;
    if (p_end > p_start) all_ivs.push_back({p_start, p_end, perms});
  };
  auto queue_map = [&](VA va, size_t sz) { queue_perm(va, sz, KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE); };

  auto mem_perm_to_uc_prot = [](MemPerm perm) -> uint32_t {
    uint32_t uc_perms = KARYO_UC_PROT_NONE;
    if (has_perm(perm, MemPerm::Read)) uc_perms |= KARYO_UC_PROT_READ;
    if (has_perm(perm, MemPerm::Write)) uc_perms |= KARYO_UC_PROT_WRITE;
    if (has_perm(perm, MemPerm::Exec)) uc_perms |= KARYO_UC_PROT_EXEC;
    return uc_perms;
  };

  uint64_t first_sec_page = UINT64_MAX;
  for (const auto& sec : image.sections()) {
    size_t sz = static_cast<size_t>(std::max<uint64_t>(sec.virtual_size, sec.raw_size));
    uint32_t perms = mem_perm_to_uc_prot(sec.perm);
    uint64_t p_start = sec.va & ~0xFFFULL;
    uint64_t p_end = (sec.va + std::max<size_t>(1, sz == 0 ? 0x1000 : sz) + 0xFFFULL) & ~0xFFFULL;
    if (p_end > p_start) {
      first_sec_page = std::min(first_sec_page, p_start);
      sec_covered.emplace_back(p_start, p_end);
      all_ivs.push_back({p_start, p_end, perms});
    }
  }
  std::sort(sec_covered.begin(), sec_covered.end());
  {
    size_t sw = 0;
    for (size_t i = 0; i < sec_covered.size(); ++i) {
      if (sw > 0 && sec_covered[i].first <= sec_covered[sw - 1].second) {
        sec_covered[sw - 1].second = std::max(sec_covered[sw - 1].second, sec_covered[i].second);
      } else {
        sec_covered[sw++] = sec_covered[i];
      }
    }
    sec_covered.resize(sw);
  }

  const bool has_pe_headers = !image.raw_bytes().empty() && first_sec_page != UINT64_MAX;
  const uint64_t hdr_page_start = image.image_base() & ~0xFFFULL;
  for (const auto& reg : mem.regions()) {
    uint64_t p_start = reg.va & ~0xFFFULL;
    uint64_t p_end = (reg.va + std::max<size_t>(1, reg.data.size()) + 0xFFFULL) & ~0xFFFULL;
    if (p_end <= p_start) continue;

    // Subtract PE section ranges (which already carry exact PE section W^X permissions) and
    // assign permissions to any remaining overlay sub-ranges outside PE sections.
    uint64_t cur = p_start;
    auto emit_non_sec = [&](uint64_t lo, uint64_t hi) {
      if (hi <= lo) return;
      if (has_pe_headers && lo < first_sec_page && hi > hdr_page_start) {
        if (lo < hdr_page_start) {
          uint32_t p = (reg.mutability == MemoryMutability::Constant) ? (KARYO_UC_PROT_READ | KARYO_UC_PROT_EXEC)
                                                                      : (KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE);
          all_ivs.push_back({lo, hdr_page_start, p});
        }
        uint64_t h_lo = std::max(lo, hdr_page_start);
        uint64_t h_hi = std::min(hi, first_sec_page);
        if (h_hi > h_lo) {
          all_ivs.push_back({h_lo, h_hi, KARYO_UC_PROT_READ});
        }
        if (hi > first_sec_page) {
          uint32_t p = (reg.mutability == MemoryMutability::Constant) ? (KARYO_UC_PROT_READ | KARYO_UC_PROT_EXEC)
                                                                      : (KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE);
          all_ivs.push_back({first_sec_page, hi, p});
        }
      } else {
        uint32_t p = (reg.mutability == MemoryMutability::Constant) ? (KARYO_UC_PROT_READ | KARYO_UC_PROT_EXEC)
                                                                    : (KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE);
        all_ivs.push_back({lo, hi, p});
      }
    };
    for (const auto& [s_lo, s_hi] : sec_covered) {
      if (s_hi <= cur) continue;
      if (s_lo >= p_end) break;
      if (s_lo > cur) emit_non_sec(cur, s_lo);
      cur = std::max(cur, s_hi);
      if (cur >= p_end) break;
    }
    if (cur < p_end) emit_non_sec(cur, p_end);
  }
  queue_map(stack_base, stack_size);
  queue_perm(ret_sentinel, 0x1000, KARYO_UC_PROT_READ | KARYO_UC_PROT_EXEC);
  if (opts.map_teb_peb) {
    if (arch_ == Arch::X86_64) {
      queue_map(kTebBase64, kTebPebSize);
      queue_map(kPebBase64, kTebPebSize);
    } else {
      queue_map(kTebBase32, kTebPebSize32);
      queue_map(kPebBase32, kTebPebSize32);
      queue_map(kGdtBase32, 0x1000);
    }
    queue_perm(kKUserSharedDataVa, kKUserSharedDataSize, KARYO_UC_PROT_READ);
  }
  if (opts.stub_iat && !image.imports().empty()) {
    size_t stub_region_sz = image.imports().size() * PEImage::kSyntheticImportStride + 0x1000;
    queue_perm(PEImage::kSyntheticImportBase, stub_region_sz, KARYO_UC_PROT_READ | KARYO_UC_PROT_EXEC);
  }

  // Sweep-line over page boundaries to OR permissions on shared pages and coalesce runs.
  std::vector<uint64_t> coords;
  coords.reserve(all_ivs.size() * 2);
  for (const auto& iv : all_ivs) {
    coords.push_back(iv.start);
    coords.push_back(iv.end);
  }
  std::sort(coords.begin(), coords.end());
  coords.erase(std::unique(coords.begin(), coords.end()), coords.end());

  std::vector<PermInterval> coalesced_perms;
  std::vector<std::pair<uint64_t, uint64_t>> map_ivs;
  for (size_t i = 0; i + 1 < coords.size(); ++i) {
    uint64_t lo = coords[i];
    uint64_t hi = coords[i + 1];
    bool covered = false;
    uint32_t perms = KARYO_UC_PROT_NONE;
    for (const auto& iv : all_ivs) {
      if (iv.start <= lo && iv.end >= hi) {
        covered = true;
        perms |= iv.perms;
      }
    }
    if (!covered) continue;
    if (!map_ivs.empty() && map_ivs.back().second == lo) {
      map_ivs.back().second = hi;
    } else {
      map_ivs.emplace_back(lo, hi);
    }
    if (!coalesced_perms.empty() && coalesced_perms.back().end == lo && coalesced_perms.back().perms == perms) {
      coalesced_perms.back().end = hi;
    } else {
      coalesced_perms.push_back({lo, hi, perms});
    }
  }

  // Apply explicit VirtualProtect-style page protection overrides (last-writer-wins) on
  // already-mapped page-aligned ranges while keeping strict W^X defaults when empty.
  if (!opts.protect_ranges.empty()) {
    auto push_coalesced = [](std::vector<PermInterval>& dst, uint64_t lo, uint64_t hi, uint32_t perms) {
      if (hi <= lo) return;
      if (!dst.empty() && dst.back().end == lo && dst.back().perms == perms) {
        dst.back().end = hi;
      } else {
        dst.push_back({lo, hi, perms});
      }
    };

    for (const auto& pr : opts.protect_ranges) {
      if ((static_cast<uint8_t>(pr.perm) & ~0x7u) != 0) {
        res.error = "protect_ranges contains invalid MemPerm bits";
        return res;
      }
      if (pr.size == 0) continue;
      const uint64_t p_start = pr.va & ~0xFFFULL;
      const uint64_t sz = static_cast<uint64_t>(pr.size);
      if (sz > std::numeric_limits<uint64_t>::max() - pr.va) {
        res.error = "protect_ranges address + size overflow";
        return res;
      }
      const uint64_t end_va = pr.va + sz;
      uint64_t p_end = 0;
      if ((end_va & 0xFFFULL) == 0) {
        p_end = end_va;
      } else {
        if (end_va > std::numeric_limits<uint64_t>::max() - 0xFFFULL) {
          res.error = "protect_ranges page-aligned end overflow";
          return res;
        }
        p_end = (end_va + 0xFFFULL) & ~0xFFFULL;
      }
      if (arch_ == Arch::X86 && p_end > (uint64_t{1} << 32)) {
        std::ostringstream oss;
        oss << "protect_ranges [0x" << std::hex << p_start << ", 0x" << p_end << ") exceeds 32-bit x86 address space";
        res.error = oss.str();
        return res;
      }

      bool fully_mapped = false;
      for (const auto& [iv_lo, iv_hi] : map_ivs) {
        if (iv_lo <= p_start && iv_hi >= p_end) {
          fully_mapped = true;
          break;
        }
      }
      if (!fully_mapped) {
        std::ostringstream oss;
        oss << "protect_ranges covers unmapped memory [0x" << std::hex << p_start << ", 0x" << p_end << ")";
        res.error = oss.str();
        return res;
      }

      const uint32_t uc_perms = mem_perm_to_uc_prot(pr.perm);

      std::vector<PermInterval> next_perms;
      next_perms.reserve(coalesced_perms.size() + 2);
      for (const auto& iv : coalesced_perms) {
        if (iv.end <= p_start || iv.start >= p_end) {
          push_coalesced(next_perms, iv.start, iv.end, iv.perms);
        } else {
          if (iv.start < p_start) {
            push_coalesced(next_perms, iv.start, p_start, iv.perms);
          }
          push_coalesced(next_perms, std::max(iv.start, p_start), std::min(iv.end, p_end), uc_perms);
          if (iv.end > p_end) {
            push_coalesced(next_perms, p_end, iv.end, iv.perms);
          }
        }
      }
      coalesced_perms = std::move(next_perms);
    }
  }

  // Validate requested snapshot ranges upfront against the coalesced mapped intervals so an
  // unmapped or partially-out-of-bounds range fails closed instead of being silently omitted.
  for (const auto& [snap_va, snap_sz] : opts.snapshot_ranges) {
    if (snap_sz == 0) continue;
    const uint64_t sz = static_cast<uint64_t>(snap_sz);
    if (sz > std::numeric_limits<uint64_t>::max() - snap_va) {
      res.error = "snapshot_ranges address + size overflow";
      return res;
    }
    const uint64_t end_va = snap_va + sz;
    if (arch_ == Arch::X86 && end_va > (uint64_t{1} << 32)) {
      std::ostringstream oss;
      oss << "snapshot_ranges [0x" << std::hex << snap_va << ", 0x" << end_va << ") exceeds 32-bit x86 address space";
      res.error = oss.str();
      return res;
    }
    bool fully_mapped = false;
    for (const auto& [iv_lo, iv_hi] : map_ivs) {
      if (iv_lo <= snap_va && iv_hi >= end_va) {
        fully_mapped = true;
        break;
      }
    }
    if (!fully_mapped) {
      std::ostringstream oss;
      oss << "snapshot_ranges covers unmapped memory [0x" << std::hex << snap_va << ", 0x" << end_va << ")";
      res.error = oss.str();
      return res;
    }
  }

  for (const auto& [iv_lo, iv_hi] : map_ivs) {
    if (!check_uc(uc_mem_map(guard.uc, iv_lo, static_cast<size_t>(iv_hi - iv_lo), KARYO_UC_PROT_ALL), "uc_mem_map")) {
      return res;
    }
  }

  // Write synthetic TEB & PEB FIRST so explicit overlay regions override cleanly if desired
  if (opts.map_teb_peb) {
    if (arch_ == Arch::X86_64) {
      std::vector<uint8_t> teb(kTebPebSize, 0);
      uint64_t stack_limit = stack_base;
      uint64_t stack_top = stack_base + stack_size;
      std::memcpy(teb.data() + 0x08, &stack_top, 8);
      std::memcpy(teb.data() + 0x10, &stack_limit, 8);
      uint64_t teb_self = kTebBase64;
      std::memcpy(teb.data() + 0x30, &teb_self, 8);
      uint64_t peb_addr = kPebBase64;
      std::memcpy(teb.data() + 0x60, &peb_addr, 8);

      std::vector<uint8_t> peb(kTebPebSize, 0);
      uint64_t img_base = image.image_base();
      std::memcpy(peb.data() + 0x10, &img_base, 8);

      if (!check_uc(uc_mem_write(guard.uc, kTebBase64, teb.data(), teb.size()), "uc_mem_write(TEB)")) return res;
      if (!check_uc(uc_mem_write(guard.uc, kPebBase64, peb.data(), peb.size()), "uc_mem_write(PEB)")) return res;
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_GS_BASE, &kTebBase64), "uc_reg_write(GS_BASE)")) return res;
    } else {
      std::vector<uint8_t> teb(kTebPebSize32, 0);
      uint32_t seh_end = std::numeric_limits<uint32_t>::max();
      uint32_t stack_top = static_cast<uint32_t>(stack_base + stack_size);
      uint32_t stack_limit = static_cast<uint32_t>(stack_base);
      uint32_t teb_self = static_cast<uint32_t>(kTebBase32);
      uint32_t peb_addr = static_cast<uint32_t>(kPebBase32);
      std::memcpy(teb.data() + 0x00, &seh_end, 4);
      std::memcpy(teb.data() + 0x04, &stack_top, 4);
      std::memcpy(teb.data() + 0x08, &stack_limit, 4);
      std::memcpy(teb.data() + 0x18, &teb_self, 4);
      std::memcpy(teb.data() + 0x30, &peb_addr, 4);

      std::vector<uint8_t> peb(kTebPebSize32, 0);
      uint32_t img_base = static_cast<uint32_t>(image.image_base());
      std::memcpy(peb.data() + 0x08, &img_base, 4);

      if (!check_uc(uc_mem_write(guard.uc, kTebBase32, teb.data(), teb.size()), "uc_mem_write(TEB)")) return res;
      if (!check_uc(uc_mem_write(guard.uc, kPebBase32, peb.data(), peb.size()), "uc_mem_write(PEB)")) return res;

      // Populate a minimal 32-bit GDT with flat CS (0x08), DS/ES/SS (0x10), and FS (0x38) -> TEB.
      std::vector<uint8_t> gdt(64, 0);
      auto cs_desc = encode_x86_gdt_desc(0, 0xFFFFFU, 0x9A, 0xC);
      auto ds_desc = encode_x86_gdt_desc(0, 0xFFFFFU, 0x92, 0xC);
      auto fs_desc =
          encode_x86_gdt_desc(static_cast<uint32_t>(kTebBase32), static_cast<uint32_t>(kTebPebSize32 - 1), 0x92, 0x4);
      std::memcpy(gdt.data() + 1 * 8, cs_desc.data(), 8);
      std::memcpy(gdt.data() + 2 * 8, ds_desc.data(), 8);
      std::memcpy(gdt.data() + 7 * 8, fs_desc.data(), 8);
      if (!check_uc(uc_mem_write(guard.uc, kGdtBase32, gdt.data(), gdt.size()), "uc_mem_write(GDT)")) return res;

      karyo_uc_x86_mmr gdtr{0, kGdtBase32, 63, 0};
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_GDTR, &gdtr), "uc_reg_write(GDTR)")) return res;
      uint16_t sel_cs = 0x08;
      uint16_t sel_ds = 0x10;
      uint16_t sel_fs = 0x38;
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_CS, &sel_cs), "uc_reg_write(CS)")) return res;
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_DS, &sel_ds), "uc_reg_write(DS)")) return res;
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_ES, &sel_ds), "uc_reg_write(ES)")) return res;
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_SS, &sel_ds), "uc_reg_write(SS)")) return res;
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_FS, &sel_fs), "uc_reg_write(FS)")) return res;

      uint64_t fs_b = kTebBase32;
      uc_err fs_err = uc_reg_write(guard.uc, KARYO_UC_REG_FS_BASE, &fs_b);
      if (fs_err != KARYO_UC_ERR_OK && fs_err != KARYO_UC_ERR_ARG) {
        if (!check_uc(fs_err, "uc_reg_write(FS_BASE)")) return res;
      }
    }

    // Populate minimal read-only Windows KUSER_SHARED_DATA page before overlay writes.
    std::vector<uint8_t> kusd(kKUserSharedDataSize, 0);
    const uint32_t tick_mult = uint32_t{0xFA0} << 16;
    const uint32_t nt_product_win_nt = 1u;
    const uint32_t nt_major = 10u;
    const uint32_t nt_minor = 0u;
    std::memcpy(kusd.data() + 0x004, &tick_mult, 4);
    std::memcpy(kusd.data() + 0x264, &nt_product_win_nt, 4);
    kusd[0x268] = 1u;
    std::memcpy(kusd.data() + 0x26C, &nt_major, 4);
    std::memcpy(kusd.data() + 0x270, &nt_minor, 4);
    if (!check_uc(uc_mem_write(guard.uc, kKUserSharedDataVa, kusd.data(), kusd.size()),
                  "uc_mem_write(KUSER_SHARED_DATA)")) {
      return res;
    }
  }

  for (const auto& reg : mem.regions()) {
    if (!reg.data.empty()) {
      if (!check_uc(uc_mem_write(guard.uc, reg.va, reg.data.data(), reg.data.size()), "uc_mem_write(overlay)")) {
        return res;
      }
    }
  }
  const uint8_t ret_stub[2] = {0x90, 0xC3};
  if (!check_uc(uc_mem_write(guard.uc, ret_sentinel, ret_stub, sizeof(ret_stub)), "uc_mem_write(ret_sentinel)")) {
    return res;
  }

  // Optional deterministic stubs for imported Win32 IAT functions (`xor eax, eax; ret [N]`),
  // halting cleanly when control reaches a known `noreturn` API stub.
  std::vector<VA> noreturn_stub_vas;
  if (opts.stub_iat && !image.imports().empty()) {
    for (size_t idx = 0; idx < image.imports().size(); ++idx) {
      VA stub_va = PEImage::kSyntheticImportBase + idx * PEImage::kSyntheticImportStride;
      auto api_info = lookup_win32_api(image.imports()[idx].name);
      if (api_info && api_info->is_noreturn) {
        uint8_t stub_code[1] = {0x90};
        if (!check_uc(uc_mem_write(guard.uc, stub_va, stub_code, sizeof(stub_code)), "uc_mem_write(iat_stub)")) {
          return res;
        }
        noreturn_stub_vas.push_back(stub_va);
        continue;
      }
      uint16_t pop_n =
          (arch_ == Arch::X86) ? static_cast<uint16_t>(win32_stdcall_pop_bytes(image.imports()[idx].name)) : 0;
      if (pop_n > 0) {
        uint8_t stub_code[5] = {0x31, 0xC0, 0xC2, static_cast<uint8_t>(pop_n & 0xFF),
                                static_cast<uint8_t>((pop_n >> 8) & 0xFF)};
        if (!check_uc(uc_mem_write(guard.uc, stub_va, stub_code, sizeof(stub_code)), "uc_mem_write(iat_stub)")) {
          return res;
        }
      } else {
        uint8_t stub_code[3] = {0x31, 0xC0, 0xC3};
        if (!check_uc(uc_mem_write(guard.uc, stub_va, stub_code, sizeof(stub_code)), "uc_mem_write(iat_stub)")) {
          return res;
        }
      }
    }
  }

  const std::string sp_reg = to_lower_str(sp_reg_name(arch_));
  const bool caller_supplied_sp = has_reg_case_insensitive(opts.initial_regs, sp_reg);
  if (caller_supplied_sp && !opts.stack_args.empty()) {
    res.error = "Cannot combine explicit stack pointer (" + sp_reg + ") in initial_regs with stack_args";
    return res;
  }
  if (!caller_supplied_sp) {
    const uint32_t ptr_sz = arch_ptr_size(arch_);
    // RSP % 16 == 8 at Win64 function entry (simulating pushed return address), with room above
    // `sp_init` for Win64 shadow space (`+0x08..+0x20`) and arbitrary caller stack arguments!
    uint64_t sp_init = stack_base + stack_size - 0x1000 - ptr_sz;
    if (arch_ == Arch::X86_64) {
      uint64_t ret64 = ret_sentinel;
      if (!check_uc(uc_mem_write(guard.uc, sp_init, &ret64, 8), "uc_mem_write(ret_addr)")) return res;
      for (size_t i = 0; i < opts.stack_args.size(); ++i) {
        uint64_t sarg = opts.stack_args[i];
        if (!check_uc(uc_mem_write(guard.uc, sp_init + 0x28 + i * 8, &sarg, 8), "uc_mem_write(stack_arg)")) return res;
      }
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_RSP, &sp_init), "uc_reg_write(RSP)")) return res;
    } else {
      uint32_t ret32 = static_cast<uint32_t>(ret_sentinel);
      uint32_t sp32 = static_cast<uint32_t>(sp_init);
      if (!check_uc(uc_mem_write(guard.uc, sp_init, &ret32, 4), "uc_mem_write(ret_addr)")) return res;
      for (size_t i = 0; i < opts.stack_args.size(); ++i) {
        uint32_t sarg = static_cast<uint32_t>(opts.stack_args[i]);
        if (!check_uc(uc_mem_write(guard.uc, sp_init + 4 + i * 4, &sarg, 4), "uc_mem_write(stack_arg)")) return res;
      }
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_ESP, &sp32), "uc_reg_write(ESP)")) return res;
    }
  }

  // Apply W^X page permissions now that all initial memory contents have been populated.
  for (const auto& iv : coalesced_perms) {
    if (!check_uc(uc_mem_protect(guard.uc, iv.start, static_cast<size_t>(iv.end - iv.start), iv.perms),
                  "uc_mem_protect")) {
      return res;
    }
  }

  // Initialize architectural x86 x87/SSE control state (FINIT/reset defaults):
  // Unicorn leaves FPCW=0 (24-bit precision, unmasked exceptions), FPTAG=0x5555, and MXCSR=0,
  // so the first FLDCW after FNSTCW would silently downgrade x87 arithmetic to 24-bit precision.
  {
    uint64_t fpcw = 0x037FULL;
    uint64_t fptag = 0xFFFFULL;
    uint64_t mxcsr = 0x1F80ULL;
    if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_FPCW, &fpcw), "uc_reg_write(FPCW)")) return res;
    if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_FPTAG, &fptag), "uc_reg_write(FPTAG)")) return res;
    if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_MXCSR, &mxcsr), "uc_reg_write(MXCSR)")) return res;
  }

  // Apply caller-provided initial register values (GPRs + XMM0..XMM15 + EFLAGS + FPCW/MXCSR)
  auto rtable = reg_table(arch_);
  std::array<std::array<uint64_t, 2>, 16> xmm_init{};
  std::array<bool, 16> xmm_active{};
  for (const auto& [rname, rval] : opts.initial_regs) {
    std::string low = to_lower_str(rname);
    if (low == "fpcw") {
      uint64_t v = rval & 0xFFFFULL;
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_FPCW, &v), "uc_reg_write(FPCW)")) return res;
      continue;
    }
    if (low == "mxcsr") {
      uint64_t v = rval & 0xFFFFFFFFULL;
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_MXCSR, &v), "uc_reg_write(MXCSR)")) return res;
      continue;
    }
    if (low == "eflags") {
      if (arch_ == Arch::X86_64) {
        uint64_t v64 = rval;
        if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_EFLAGS, &v64), "uc_reg_write(EFLAGS)")) return res;
      } else {
        uint32_t v32 = static_cast<uint32_t>(rval);
        if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_EFLAGS, &v32), "uc_reg_write(EFLAGS)")) return res;
      }
      continue;
    }
    if (low.rfind("xmm", 0) == 0 && low.size() >= 4) {
      bool is_hi = (low.size() > 3 && low.compare(low.size() - 3, 3, "_hi") == 0);
      std::string idx_str = is_hi ? low.substr(3, low.size() - 6) : low.substr(3);
      if (!idx_str.empty() && idx_str.size() <= 2 && std::all_of(idx_str.begin(), idx_str.end(), ::isdigit)) {
        int idx = std::stoi(idx_str);
        if (idx >= 0 && idx < 16) {
          xmm_init[idx][is_hi ? 1 : 0] = rval;
          xmm_active[idx] = true;
          continue;
        }
      }
    }
    for (const auto& re : rtable) {
      if (low == re.name) {
        if (arch_ == Arch::X86_64) {
          uint64_t v64 = rval;
          if (!check_uc(uc_reg_write(guard.uc, re.uc_id, &v64), "uc_reg_write(initial_reg)")) return res;
        } else {
          uint32_t v32 = static_cast<uint32_t>(rval);
          if (!check_uc(uc_reg_write(guard.uc, re.uc_id, &v32), "uc_reg_write(initial_reg)")) return res;
        }
        break;
      }
    }
  }
  for (int xi = 0; xi < 16; ++xi) {
    if (xmm_active[xi]) {
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_XMM0 + xi, xmm_init[xi].data()), "uc_reg_write(XMM)")) {
        return res;
      }
    }
  }

  TraceHookCtx hook_ctx{
      0,
      opts.record_trace,
      false,
      false,
      false,
      arch_,
      &rtable,
      &res.executed_pcs,
      0,
      &opts,
      &res.mem_writes,
      &res.mem_reads,
      &res.bp_hits,
      0,
      ret_sentinel,
      guard.uc,
      {},
      {},
      {},
      {},
      false,
      0,
      {},
  };

  ZydisDecoderInit(&hook_ctx.zydis_dec,
                   arch_ == Arch::X86_64 ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32,
                   arch_ == Arch::X86_64 ? ZYDIS_STACK_WIDTH_64 : ZYDIS_STACK_WIDTH_32);

  // JIT Fast-Path: only attach global [1, 0] UC_HOOK_CODE when per-instruction tracing or
  // indirect-jump counting is requested; when `fast_forward` is enabled, skip UC_HOOK_BLOCK too
  // and rely on Unicorn's native instruction-count limit (`count = opts.max_insns`) for maximum JIT speed.
  const bool need_global_code_hook = opts.record_trace || opts.count_insns || opts.stop_after_indirect_jumps > 0;
  if (need_global_code_hook) {
    uc_hook hh_code = 0;
    if (!check_uc(uc_hook_add(guard.uc, &hh_code, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&code_hook_cb), &hook_ctx,
                              1, 0),
                  "uc_hook_add(code)")) {
      return res;
    }
  } else if (!opts.fast_forward) {
    uc_hook hh_block = 0;
    if (!check_uc(uc_hook_add(guard.uc, &hh_block, KARYO_UC_HOOK_BLOCK, reinterpret_cast<void*>(&block_hook_cb),
                              &hook_ctx, 1, 0),
                  "uc_hook_add(block)")) {
      return res;
    }
  } else if (opts.stop_va.has_value() && *opts.stop_va != ret_sentinel) {
    uc_hook hh_ret = 0;
    if (!check_uc(
            uc_hook_add(guard.uc, &hh_ret, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&ret_sentinel_stop_hook_cb),
                        &hook_ctx, ret_sentinel, ret_sentinel),
            "uc_hook_add(ret_sentinel)")) {
      return res;
    }
  }
  if (!opts.cpuid.empty()) {
    uc_hook hh_cpuid = 0;
    if (!check_uc(uc_hook_add(guard.uc, &hh_cpuid, KARYO_UC_HOOK_INSN, reinterpret_cast<void*>(&cpuid_hook_cb),
                              &hook_ctx, 1, 0, KARYO_UC_X86_INS_CPUID),
                  "uc_hook_add(cpuid)")) {
      return res;
    }
  }

  std::set<VA> seen_watch_pcs;
  for (VA pc : opts.watch_pcs) {
    if (seen_watch_pcs.insert(pc).second) {
      uc_hook hh_wp = 0;
      if (!check_uc(uc_hook_add(guard.uc, &hh_wp, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&bp_watch_hook_cb),
                                &hook_ctx, pc, pc),
                    "uc_hook_add(watch_pc)")) {
        return res;
      }
    }
  }

  std::set<VA> seen_break_pcs;
  for (VA pc : opts.break_on_pcs) {
    if (seen_break_pcs.insert(pc).second) {
      uc_hook hh_bp = 0;
      if (!check_uc(uc_hook_add(guard.uc, &hh_bp, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&bp_stop_hook_cb),
                                &hook_ctx, pc, pc),
                    "uc_hook_add(break_pc)")) {
        return res;
      }
    }
  }

  for (const auto& spec : opts.break_on_pc_hits) {
    auto [it, inserted] = hook_ctx.pc_hit_trackers.emplace(spec.pc, PcHitTracker{});
    if (spec.stop_on_hit == 0) {
      it->second.watch_only = true;
    } else if (it->second.stop_on_hit == 0 || spec.stop_on_hit < it->second.stop_on_hit) {
      it->second.stop_on_hit = spec.stop_on_hit;
    }
    if (inserted) {
      uc_hook hh_bp_hit = 0;
      if (!check_uc(uc_hook_add(guard.uc, &hh_bp_hit, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&bp_hit_hook_cb),
                                &hook_ctx, spec.pc, spec.pc),
                    "uc_hook_add(break_pc_hit)")) {
        return res;
      }
    }
  }

  if (!install_mem_watch_hooks(guard.uc, KARYO_UC_HOOK_MEM_WRITE, reinterpret_cast<void*>(&mem_write_hook_cb),
                               &hook_ctx, opts.watch_write_ranges, "uc_hook_add(mem_write)", check_uc)) {
    return res;
  }
  if (!install_mem_watch_hooks(guard.uc, KARYO_UC_HOOK_MEM_READ, reinterpret_cast<void*>(&mem_read_hook_cb), &hook_ctx,
                               opts.watch_read_ranges, "uc_hook_add(mem_read)", check_uc)) {
    return res;
  }

  for (VA nr_va : noreturn_stub_vas) {
    uc_hook hh_nr = 0;
    if (!check_uc(uc_hook_add(guard.uc, &hh_nr, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&noreturn_stop_hook_cb),
                              &hook_ctx, nr_va, nr_va),
                  "uc_hook_add(noreturn_iat)")) {
      return res;
    }
  }

  for (const auto& hspec : opts.pc_hooks) {
    const VA hpc = (arch_ == Arch::X86) ? (hspec.pc & 0xFFFFFFFFULL) : hspec.pc;
    auto [it, inserted] = hook_ctx.pc_hooks.emplace(hpc, std::vector<TraceHookCtx::ActivePcHook>{});
    it->second.push_back(TraceHookCtx::ActivePcHook{&hspec, 0});
    if (inserted) {
      uc_hook hh_pc = 0;
      if (!check_uc(uc_hook_add(guard.uc, &hh_pc, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&pc_hook_cb), &hook_ctx,
                                hpc, hpc),
                    "uc_hook_add(pc_hook)")) {
        return res;
      }
    }
  }

  if (opts.max_insns == 0) {
    if (arch_ == Arch::X86_64) {
      uint64_t pc64 = start_va;
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_RIP, &pc64), "uc_reg_write(RIP)")) return res;
    } else {
      uint32_t pc32 = static_cast<uint32_t>(start_va);
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_EIP, &pc32), "uc_reg_write(EIP)")) return res;
    }
    res.final_regs = read_all_gprs(guard.uc, arch_, rtable);
    res.final_pc = start_va;
    res.insns_executed = 0;
    res.halted_cleanly = false;
    res.hit_insn_limit = true;
    res.error = "max_insns is 0";
    return res;
  }

  uint64_t until_va = opts.stop_va.value_or(ret_sentinel);
  uint64_t run_pc = (arch_ == Arch::X86) ? (start_va & 0xFFFFFFFFULL) : start_va;
  size_t remaining_insns = opts.max_insns;
  bool hook_exhausted_budget = false;
  while (true) {
    hook_ctx.pc_redirected = false;
    hook_ctx.redirect_pc = 0;
    const uint64_t prev_count = hook_ctx.count;
    err = uc_emu_start(guard.uc, run_pc, until_va, 0, remaining_insns);
    if (err != KARYO_UC_ERR_OK || !hook_ctx.pc_redirected || hook_ctx.stopped_cleanly || !hook_ctx.hook_error.empty()) {
      break;
    }
    run_pc = hook_ctx.redirect_pc;
    if (arch_ == Arch::X86_64) {
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_RIP, &run_pc), "uc_reg_write(RIP)")) return res;
    } else {
      uint32_t pc32 = static_cast<uint32_t>(run_pc);
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_EIP, &pc32), "uc_reg_write(EIP)")) return res;
    }
    if (run_pc == until_va) {
      hook_ctx.stopped_cleanly = true;
      break;
    }
    const uint64_t delta = (hook_ctx.count > prev_count) ? (hook_ctx.count - prev_count) : 1ULL;
    if (delta >= remaining_insns) {
      hook_exhausted_budget = true;
      break;
    }
    remaining_insns -= static_cast<size_t>(delta);
  }
  res.insns_executed = hook_ctx.count;
  res.trace_truncated = hook_ctx.trace_truncated;
  res.halted_at_noreturn = hook_ctx.stopped_at_noreturn;
  res.final_regs = read_all_gprs(guard.uc, arch_, rtable);
  res.final_pc = res.final_regs[arch_ == Arch::X86_64 ? "rip" : "eip"];
  if (!hook_ctx.hook_error.empty()) {
    res.halted_cleanly = false;
    res.error = hook_ctx.hook_error;
  } else if (hook_exhausted_budget) {
    res.halted_cleanly = false;
    res.hit_insn_limit = true;
    res.error = "Exceeded max_insns without reaching stop address";
  } else if (err == KARYO_UC_ERR_OK) {
    if (hook_ctx.stopped_cleanly || res.final_pc == until_va) {
      res.halted_cleanly = true;
    } else {
      res.hit_insn_limit = true;
      if (opts.fast_forward && !need_global_code_hook) {
        res.insns_executed = opts.max_insns;
      }
      res.error = "Exceeded max_insns without reaching stop address";
    }
  } else if (hook_ctx.stopped_cleanly) {
    res.halted_cleanly = true;
  } else {
    if (res.insns_executed >= opts.max_insns) {
      res.hit_insn_limit = true;
    }
    res.error = uc_strerror(err);
  }

  // Capture requested memory snapshots (and overlay view for post-unpack disassembly!)
  OverlayMap post_mem = mem.clone();
  for (const auto& [snap_va, snap_sz] : opts.snapshot_ranges) {
    if (snap_sz == 0) continue;
    std::vector<uint8_t> buf(snap_sz, 0);
    uc_err snap_err = uc_mem_read(guard.uc, snap_va, buf.data(), snap_sz);
    if (snap_err == KARYO_UC_ERR_OK) {
      post_mem.add_region(snap_va, buf, MemoryMutability::Constant, "emu_snap");
      res.snapshots[snap_va] = std::move(buf);
    } else {
      res.halted_cleanly = false;
      std::ostringstream oss;
      oss << "snapshot_ranges read failed for [0x" << std::hex << snap_va << ", 0x" << (snap_va + snap_sz)
          << "): " << uc_strerror(snap_err);
      if (res.error.empty()) {
        res.error = oss.str();
      } else {
        res.error += "; " + oss.str();
      }
    }
  }

  // Extract observed indirect branch transitions from recorded PC trace
  if (opts.record_trace && res.executed_pcs.size() >= 2) {
    Disassembler dis(arch_);
    std::unordered_map<VA, std::optional<InstructionInfo>> decoded_cache;
    for (size_t i = 0; i + 1 < res.executed_pcs.size(); ++i) {
      VA cur_pc = res.executed_pcs[i];
      VA next_pc = res.executed_pcs[i + 1];
      if (next_pc == ret_sentinel) continue;

      auto it = decoded_cache.find(cur_pc);
      if (it == decoded_cache.end()) {
        it = decoded_cache.emplace(cur_pc, dis.decode_one(post_mem, cur_pc)).first;
      }
      if (it->second && ((it->second->is_branch && it->second->is_indirect) || it->second->is_ret)) {
        auto& vec = res.observed_indirect_edges[cur_pc];
        if (std::find(vec.begin(), vec.end(), next_pc) == vec.end()) {
          vec.push_back(next_pc);
        }
      }
    }
  }

  return res;
}

DifferentialTestResult MicroEmulator::differential_test(const PEImage& image_a, VA va_a, const PEImage& image_b,
                                                        VA va_b, uint32_t num_vectors, size_t max_insns,
                                                        const OverlayMap* base_overlay_a,
                                                        const OverlayMap* base_overlay_b, const CpuidMap& cpuid) {
  DifferentialTestResult out;
  if (image_a.arch() != image_b.arch()) {
    out.reason = "Architecture mismatch between images";
    return out;
  }

  Arch arch = image_a.arch();
  MicroEmulator emu(arch);
  const char* ret_reg = (arch == Arch::X86_64) ? "rax" : "eax";
  std::vector<std::string> arg_regs = (arch == Arch::X86_64) ? std::vector<std::string>{"rcx", "rdx", "r8", "r9"}
                                                             : std::vector<std::string>{"ecx", "edx"};

  static constexpr std::array<uint64_t, 8> kSeeds = {0ULL,  1ULL,          2ULL,          7ULL,
                                                     42ULL, 0xFFFFFFFFULL, 0x12345678ULL, 0xDEADBEEFULL};
  std::mt19937_64 rng(0x5EEDCAFE99887766ULL);

  for (uint32_t i = 0; i < num_vectors; ++i) {
    EmulationOptions opts;
    opts.record_trace = false;
    opts.count_insns = true;
    opts.max_insns = max_insns;
    opts.cpuid = cpuid;
    for (size_t k = 0; k < arg_regs.size(); ++k) {
      uint64_t val = (i < kSeeds.size()) ? kSeeds[(i + k) % kSeeds.size()] : (rng() & 0xFFFFFFFFULL);
      opts.initial_regs[arg_regs[k]] = val;
    }
    if (i == 1 && arg_regs.size() >= 2) opts.initial_regs[arg_regs[1]] = 0;
    seed_callee_saved_canaries(arch, opts);

    auto ra = emu.emulate(image_a, va_a, base_overlay_a, opts);
    auto rb = emu.emulate(image_b, va_b, base_overlay_b, opts);

    out.total_insns_a += ra.insns_executed;
    out.total_insns_b += rb.insns_executed;
    ++out.vectors_tested;

    uint64_t ret_a = ra.final_regs.contains(ret_reg) ? ra.final_regs[ret_reg] : 0;
    uint64_t ret_b = rb.final_regs.contains(ret_reg) ? rb.final_regs[ret_reg] : 0;
    VectorDiffResult vr;
    vr.expected_ret = ret_a;
    vr.actual_ret = ret_b;
    if (!compare_emulation_outputs(arch, ra, rb, true, {}, {}, "", vr)) {
      out.failing_input = opts.initial_regs;
      out.expected_ret = ret_a;
      out.actual_ret = ret_b;
      out.reason = vr.reason;
      return out;
    }
  }

  out.passed = true;
  out.reason = "All concrete Unicorn differential test vectors matched";
  return out;
}

void MicroEmulator::marshal_input_case(Arch arch, const EmulationInputCase& ic, EmulationOptions& opts, OverlayMap& ov,
                                       OverlayMap* mirror_ov, const PEImage* image_a, const PEImage* image_b,
                                       std::vector<std::pair<VA, size_t>>* out_arg_buffers) {
  static constexpr std::array<const char*, 4> kWin64ArgRegs = {"rcx", "rdx", "r8", "r9"};

  uint64_t total_scratch = 0;
  for (const auto& arg : ic.args) {
    if (!arg.is_buffer) continue;
    const uint64_t raw_sz = std::max<size_t>(1, arg.buffer.size());
    if (raw_sz > UINT64_MAX - 0xFFULL) {
      throw std::overflow_error("MicroEmulator::marshal_input_case: scratch buffer size overflow");
    }
    const uint64_t padded_sz = (raw_sz + 0xFFULL) & ~0xFFULL;
    if (padded_sz > UINT64_MAX - total_scratch) {
      throw std::overflow_error("MicroEmulator::marshal_input_case: total scratch size overflow");
    }
    total_scratch += padded_sz;
  }

  VA next_scratch_va = kDefaultScratchBase;
  if (total_scratch > 0) {
    std::vector<std::pair<VA, VA>> occupied;
    auto add_occupied = [&](VA start, uint64_t sz) {
      const uint64_t eff_sz = std::max<uint64_t>(1, sz);
      const VA p_lo = start & ~0xFFFULL;
      const VA end_plus = (eff_sz > UINT64_MAX - start) ? UINT64_MAX : (start + eff_sz);
      const VA p_hi = (end_plus > UINT64_MAX - 0xFFFULL) ? UINT64_MAX : ((end_plus + 0xFFFULL) & ~0xFFFULL);
      if (p_hi > p_lo) occupied.emplace_back(p_lo, p_hi);
    };
    auto add_overlay_regions = [&](const OverlayMap& map) {
      for (const auto& reg : map.regions()) {
        add_occupied(reg.va, reg.data.size());
      }
    };
    auto add_image_reservations = [&](const PEImage& img) {
      for (const auto& sec : img.sections()) {
        const uint64_t sec_sz = std::max<uint64_t>(sec.virtual_size, sec.raw_size);
        add_occupied(sec.va, std::max<uint64_t>(1, sec_sz == 0 ? 0x1000 : sec_sz));
      }
      if (!img.raw_bytes().empty()) {
        add_occupied(img.image_base(), 0x1000);
      }
      if (opts.stub_iat && !img.imports().empty()) {
        const uint64_t stub_sz = img.imports().size() * PEImage::kSyntheticImportStride + 0x1000;
        add_occupied(PEImage::kSyntheticImportBase, stub_sz);
      }
    };
    add_overlay_regions(ov);
    if (mirror_ov) add_overlay_regions(*mirror_ov);
    if (image_a) add_image_reservations(*image_a);
    if (image_b) add_image_reservations(*image_b);
    for (const auto& [mva, mbytes] : ic.mem) {
      add_occupied(mva, mbytes.size());
    }
    VA stack_base = 0;
    size_t stack_size = 0;
    std::string stack_err;
    if (!resolve_stack_layout(arch, opts, stack_base, stack_size, &stack_err)) {
      throw std::invalid_argument(stack_err);
    }
    add_occupied(stack_base, stack_size);
    add_occupied(kRetSentinelVa, 0x1000);
    if (opts.map_teb_peb) {
      if (arch == Arch::X86_64) {
        add_occupied(kTebBase64, kTebPebSize);
        add_occupied(kPebBase64, kTebPebSize);
      } else {
        add_occupied(kTebBase32, kTebPebSize32);
        add_occupied(kPebBase32, kTebPebSize32);
        add_occupied(kGdtBase32, 0x1000);
      }
      add_occupied(kKUserSharedDataVa, kKUserSharedDataSize);
    }
    std::sort(occupied.begin(), occupied.end());

    auto find_free_base = [&](VA start_va, VA limit_va) -> std::optional<VA> {
      VA cand = (start_va + 0xFFFULL) & ~0xFFFULL;
      while (cand <= limit_va && total_scratch <= (limit_va - cand)) {
        VA cand_end = cand + total_scratch;
        bool bumped = false;
        for (const auto& [occ_lo, occ_hi] : occupied) {
          if (occ_hi <= cand) continue;
          if (occ_lo >= cand_end) break;
          if (occ_hi > limit_va || occ_hi > UINT64_MAX - 0xFFFULL) return std::nullopt;
          cand = (occ_hi + 0xFFFULL) & ~0xFFFULL;
          bumped = true;
          break;
        }
        if (!bumped) return cand;
      }
      return std::nullopt;
    };

    const VA limit_va = (arch == Arch::X86) ? kX86UserLimitVa : kX64UserLimitVa;
    if (auto found = find_free_base(kDefaultScratchBase, limit_va)) {
      next_scratch_va = *found;
    } else if (auto fallback = find_free_base(kFallbackScratchBase, limit_va)) {
      next_scratch_va = *fallback;
    } else {
      throw std::runtime_error("MicroEmulator::marshal_input_case: unable to allocate conflict-free scratch region");
    }
  }

  std::map<std::string, uint64_t> caller_regs = std::move(opts.initial_regs);
  std::vector<uint64_t> caller_stack = std::move(opts.stack_args);
  opts.initial_regs.clear();
  opts.stack_args.clear();

  for (size_t ai = 0; ai < ic.args.size(); ++ai) {
    uint64_t arg_val = ic.args[ai].scalar;
    if (ic.args[ai].is_buffer) {
      arg_val = next_scratch_va;
      std::vector<uint8_t> padded = ic.args[ai].buffer;
      if (padded.empty()) padded.push_back(0);
      ov.add_region(arg_val, padded, MemoryMutability::Mutable, "emu_arg_buf");
      if (mirror_ov) {
        mirror_ov->add_region(arg_val, padded, MemoryMutability::Mutable, "emu_arg_buf");
      }
      if (out_arg_buffers) {
        out_arg_buffers->emplace_back(arg_val, padded.size());
        opts.snapshot_ranges.emplace_back(arg_val, padded.size());
      }
      next_scratch_va = (next_scratch_va + padded.size() + 0xFFULL) & ~0xFFULL;
    }

    if (arch == Arch::X86_64) {
      if (ai < 4) {
        opts.initial_regs[kWin64ArgRegs[ai]] = arg_val;
      } else {
        opts.stack_args.push_back(arg_val);
      }
    } else {
      opts.stack_args.push_back(arg_val);
      if (ai == 0 && !has_reg_case_insensitive(ic.regs, "ecx")) opts.initial_regs["ecx"] = arg_val;
      if (ai == 1 && !has_reg_case_insensitive(ic.regs, "edx")) opts.initial_regs["edx"] = arg_val;
    }
  }

  for (const auto& [rname, rval] : ic.regs) {
    opts.initial_regs[rname] = rval;
  }
  for (const auto& [rname, rval] : caller_regs) {
    opts.initial_regs[rname] = rval;
  }
  for (uint64_t sa : ic.stack_args) {
    opts.stack_args.push_back(sa);
  }
  for (uint64_t sa : caller_stack) {
    opts.stack_args.push_back(sa);
  }
  for (const auto& [mva, mbytes] : ic.mem) {
    ov.add_region(mva, mbytes, MemoryMutability::Mutable, "emu_case_mem");
    if (mirror_ov) {
      mirror_ov->add_region(mva, mbytes, MemoryMutability::Mutable, "emu_case_mem");
    }
  }
  opts.snapshot_ranges.insert(opts.snapshot_ranges.end(), ic.compare_mem.begin(), ic.compare_mem.end());
}

DifferentialTestResult MicroEmulator::verify_by_emulation(const PEImage& image_a, VA va_a, const PEImage& image_b,
                                                          VA va_b, const std::vector<EmulationInputCase>& cases,
                                                          const OverlayMap* base_overlay_a,
                                                          const OverlayMap* base_overlay_b, bool stub_iat,
                                                          size_t max_insns, const CpuidMap& cpuid) {
  if (cases.empty()) {
    return differential_test(image_a, va_a, image_b, va_b, 24, max_insns, base_overlay_a, base_overlay_b, cpuid);
  }

  DifferentialTestResult out;
  if (image_a.arch() != image_b.arch()) {
    out.reason = "Architecture mismatch between images";
    return out;
  }

  const Arch arch = image_a.arch();
  MicroEmulator emu(arch);
  const char* ret_reg = (arch == Arch::X86_64) ? "rax" : "eax";

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& ic = cases[ci];
    OverlayMap ova = base_overlay_a ? base_overlay_a->clone() : image_a.clone_overlay();
    OverlayMap ovb = base_overlay_b ? base_overlay_b->clone() : image_b.clone_overlay();

    EmulationOptions opts;
    opts.record_trace = false;
    opts.count_insns = true;
    opts.stub_iat = stub_iat;
    opts.max_insns = max_insns;
    opts.cpuid = cpuid;
    std::vector<std::pair<VA, size_t>> arg_buffers;
    marshal_input_case(arch, ic, opts, ova, &ovb, &image_a, &image_b, &arg_buffers);
    seed_callee_saved_canaries(arch, opts);

    auto ra = emu.emulate(image_a, va_a, &ova, opts);
    auto rb = emu.emulate(image_b, va_b, &ovb, opts);

    uint64_t ret_a = ra.final_regs.contains(ret_reg) ? ra.final_regs[ret_reg] : 0;
    uint64_t ret_b = rb.final_regs.contains(ret_reg) ? rb.final_regs[ret_reg] : 0;

    VectorDiffResult vr;
    vr.index = static_cast<uint32_t>(ci);
    vr.expected_ret = ret_a;
    vr.actual_ret = ret_b;
    vr.orig_halted = ra.halted_cleanly;
    vr.patched_halted = rb.halted_cleanly;
    vr.orig_insns = ra.insns_executed;
    vr.patched_insns = rb.insns_executed;

    out.total_insns_a += ra.insns_executed;
    out.total_insns_b += rb.insns_executed;
    ++out.vectors_tested;

    std::vector<std::pair<VA, size_t>> all_cmp_mem = ic.compare_mem;
    all_cmp_mem.insert(all_cmp_mem.end(), arg_buffers.begin(), arg_buffers.end());

    const std::string prefix = "Case #" + std::to_string(ci) + " ";
    if (!compare_emulation_outputs(arch, ra, rb, ic.compare_primary_ret, ic.compare_regs, all_cmp_mem, prefix, vr)) {
      if (out.reason.empty()) {
        out.failing_input = opts.initial_regs;
        out.failing_input["case_index"] = ci;
        out.expected_ret = ret_a;
        out.actual_ret = ret_b;
        out.reason = vr.reason;
      }
    }
    out.results.push_back(std::move(vr));
  }

  out.passed = out.reason.empty();
  if (out.passed) {
    out.reason = "All relocated-PE InputCase emulations matched";
  }
  return out;
}

}  // namespace karyo
