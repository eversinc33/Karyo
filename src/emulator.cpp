#include <karyo/disasm.hpp>
#include <karyo/emulator.hpp>
#include <karyo/win32_abi_db.hpp>

#include <Zydis/Zydis.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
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
constexpr uint32_t KARYO_UC_PROT_ALL = 7;
constexpr int KARYO_UC_HOOK_CODE = 4;
constexpr int KARYO_UC_HOOK_BLOCK = 8;
constexpr int KARYO_UC_HOOK_MEM_WRITE = 2048;

// Unicorn 2.1 x86 register IDs (verified from system unicorn/x86_const.py)
constexpr int KARYO_UC_REG_EAX = 19;
constexpr int KARYO_UC_REG_EBP = 20;
constexpr int KARYO_UC_REG_EBX = 21;
constexpr int KARYO_UC_REG_ECX = 22;
constexpr int KARYO_UC_REG_EDI = 23;
constexpr int KARYO_UC_REG_EDX = 24;
constexpr int KARYO_UC_REG_EFLAGS = 25;
constexpr int KARYO_UC_REG_EIP = 26;
constexpr int KARYO_UC_REG_ESI = 29;
constexpr int KARYO_UC_REG_ESP = 30;
constexpr int KARYO_UC_REG_FS_BASE = 250;
constexpr int KARYO_UC_REG_GS_BASE = 251;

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
uc_err uc_close(uc_engine* uc);
const char* uc_strerror(uc_err code);
uc_err uc_mem_map(uc_engine* uc, uint64_t address, size_t size, uint32_t perms);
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
  const char* name;
  int uc_id;
};

std::vector<RegMapEntry> reg_table(Arch arch) {
  if (arch == Arch::X86_64) {
    return {
        {"rax", KARYO_UC_REG_RAX}, {"rbx", KARYO_UC_REG_RBX}, {"rcx", KARYO_UC_REG_RCX}, {"rdx", KARYO_UC_REG_RDX},
        {"rsi", KARYO_UC_REG_RSI}, {"rdi", KARYO_UC_REG_RDI}, {"rbp", KARYO_UC_REG_RBP}, {"rsp", KARYO_UC_REG_RSP},
        {"r8", KARYO_UC_REG_R8},   {"r9", KARYO_UC_REG_R9},   {"r10", KARYO_UC_REG_R10}, {"r11", KARYO_UC_REG_R11},
        {"r12", KARYO_UC_REG_R12}, {"r13", KARYO_UC_REG_R13}, {"r14", KARYO_UC_REG_R14}, {"r15", KARYO_UC_REG_R15},
        {"rip", KARYO_UC_REG_RIP},
    };
  }
  return {
      {"eax", KARYO_UC_REG_EAX}, {"ebx", KARYO_UC_REG_EBX}, {"ecx", KARYO_UC_REG_ECX},
      {"edx", KARYO_UC_REG_EDX}, {"esi", KARYO_UC_REG_ESI}, {"edi", KARYO_UC_REG_EDI},
      {"ebp", KARYO_UC_REG_EBP}, {"esp", KARYO_UC_REG_ESP}, {"eip", KARYO_UC_REG_EIP},
  };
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
  return regs;
}

struct UcGuard {
  uc_engine* uc = nullptr;
  ~UcGuard() {
    if (uc) uc_close(uc);
  }
};

constexpr size_t kMaxTraceEntries = 250000;

struct TraceHookCtx {
  uint64_t count = 0;
  bool record = true;
  bool stopped_cleanly = false;
  bool trace_truncated = false;
  Arch arch = Arch::X86_64;
  const std::vector<RegMapEntry>* rtable = nullptr;
  std::vector<VA>* pcs = nullptr;
  VA last_pc = 0;
  const EmulationOptions* opts = nullptr;
  std::vector<MemWriteEvent>* mem_writes = nullptr;
  std::vector<BreakpointHit>* bp_hits = nullptr;
  uint32_t indirect_jumps_seen = 0;
  uint64_t ret_sentinel = 0;
  uc_engine* uc = nullptr;
  ZydisDecoder zydis_dec{};
  std::unordered_map<uint64_t, uint32_t> block_insn_cache;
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

void mem_write_hook_cb(uc_engine* uc, int /*type*/, uint64_t address, int size, int64_t value, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  if (!ctx->opts || ctx->opts->watch_write_ranges.empty()) return;
  if (ctx->mem_writes && ctx->mem_writes->size() >= ctx->opts->max_write_events) return;

  bool matched = false;
  for (const auto& [r_va, r_sz] : ctx->opts->watch_write_ranges) {
    if (r_sz == 0 || (address >= r_va && address < r_va + r_sz)) {
      matched = true;
      break;
    }
  }
  if (!matched) return;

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

  uint64_t uval =
      (size >= 8) ? static_cast<uint64_t>(value) : (static_cast<uint64_t>(value) & ((1ULL << (size * 8)) - 1));
  if (ctx->mem_writes) {
    MemWriteEvent ev{ctx->count, pc, static_cast<VA>(address), static_cast<uint32_t>(size), uval, {}};
    if (ctx->opts->capture_write_regs && uc && ctx->rtable) {
      ev.regs = read_all_gprs(uc, ctx->arch, *ctx->rtable);
      ev.regs[ctx->arch == Arch::X86_64 ? "rip" : "eip"] = pc;
    }
    ctx->mem_writes->push_back(std::move(ev));
  }
}

void bp_watch_hook_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  if (!ctx->opts || !ctx->bp_hits || !ctx->rtable) return;
  if (ctx->bp_hits->size() >= ctx->opts->max_bp_hits) return;
  auto regs = read_all_gprs(uc, ctx->arch, *ctx->rtable);
  regs[ctx->arch == Arch::X86_64 ? "rip" : "eip"] = static_cast<VA>(address);
  ctx->bp_hits->push_back(BreakpointHit{ctx->count, static_cast<VA>(address), std::move(regs)});
}

void bp_stop_hook_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  if (ctx->opts && ctx->bp_hits && ctx->rtable && ctx->bp_hits->size() < ctx->opts->max_bp_hits) {
    auto regs = read_all_gprs(uc, ctx->arch, *ctx->rtable);
    regs[ctx->arch == Arch::X86_64 ? "rip" : "eip"] = static_cast<VA>(address);
    ctx->bp_hits->push_back(BreakpointHit{ctx->count, static_cast<VA>(address), std::move(regs)});
  }
  ctx->stopped_cleanly = true;
  if (uc) uc_emu_stop(uc);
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
      bool is_indirect_branch = false;
      size_t idx = 0;
      if (fetch_sz > 0 && (insn_bytes[0] & 0xF0) == 0x40) {
        idx = 1;
      }
      if (idx < fetch_sz) {
        if (insn_bytes[idx] == 0xFF && (idx + 1 < fetch_sz)) {
          uint8_t modrm = insn_bytes[idx + 1];
          uint8_t reg_field = (modrm >> 3) & 0x07;
          if (reg_field == 4 || reg_field == 2) {
            is_indirect_branch = true;
          }
        } else if (insn_bytes[idx] == 0xC3) {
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
      }

      if (is_indirect_branch) {
        ++ctx->indirect_jumps_seen;
      }
    }
  }
}

}  // namespace

uint32_t win32_stdcall_pop_bytes(const std::string& raw_name) {
  std::string name = raw_name;
  // Strip optional @N stdcall suffix if decorated
  if (auto at = name.rfind('@'); at != std::string::npos && at > 0 && at + 1 < name.size()) {
    bool all_digits = true;
    for (size_t i = at + 1; i < name.size(); ++i) {
      if (name[i] < '0' || name[i] > '9') {
        all_digits = false;
        break;
      }
    }
    if (all_digits) {
      try {
        unsigned long val = std::stoul(name.substr(at + 1));
        if (val <= 0xFFFFul) return static_cast<uint32_t>(val);
      } catch (...) {
        return 0;
      }
    }
  }
  if (auto sig = lookup_win32_api(name)) {
    return sig->x86_stdcall_pop_bytes();
  }
  return 0;
}

MicroEmulator::MicroEmulator(Arch arch) : arch_(arch) {}
MicroEmulator::~MicroEmulator() = default;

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

  // Coalesce all required page-aligned [start, end) intervals before calling uc_mem_map once per
  // contiguous range (avoids thousands of per-page uc_mem_map calls on large 10+ MB PE images).
  const uint64_t stack_base = opts.stack_base_override.value_or(0x7FF00000ULL);
  const size_t stack_size = 0x80000;  // 512 KB
  const uint64_t ret_sentinel = 0x7FE00000ULL;

  std::vector<std::pair<uint64_t, uint64_t>> map_ivs;
  auto queue_map = [&](VA va, size_t sz) {
    uint64_t p_start = va & ~0xFFFULL;
    uint64_t p_end = (va + std::max<size_t>(1, sz) + 0xFFFULL) & ~0xFFFULL;
    if (p_end > p_start) map_ivs.emplace_back(p_start, p_end);
  };

  for (const auto& sec : image.sections()) {
    size_t sz = static_cast<size_t>(std::max<uint64_t>(sec.virtual_size, sec.raw_size));
    queue_map(sec.va, sz == 0 ? 0x1000 : sz);
  }
  for (const auto& reg : mem.regions()) {
    queue_map(reg.va, reg.data.size());
  }
  queue_map(stack_base, stack_size);
  queue_map(ret_sentinel, 0x1000);
  if (opts.map_teb_peb) {
    if (arch_ == Arch::X86_64) {
      queue_map(0x7FFDF0000000ULL, 0x2000);
      queue_map(0x7FFD80000000ULL, 0x2000);
    } else {
      queue_map(0x7FFDF000ULL, 0x2000);
      queue_map(0x7FFD8000ULL, 0x2000);
    }
  }
  if (opts.stub_iat && !image.imports().empty()) {
    size_t stub_region_sz = image.imports().size() * PEImage::kSyntheticImportStride + 0x1000;
    queue_map(PEImage::kSyntheticImportBase, stub_region_sz);
  }

  std::sort(map_ivs.begin(), map_ivs.end());
  size_t w = 0;
  for (size_t i = 0; i < map_ivs.size(); ++i) {
    if (w > 0 && map_ivs[i].first <= map_ivs[w - 1].second) {
      map_ivs[w - 1].second = std::max(map_ivs[w - 1].second, map_ivs[i].second);
    } else {
      map_ivs[w++] = map_ivs[i];
    }
  }
  map_ivs.resize(w);
  for (const auto& [iv_lo, iv_hi] : map_ivs) {
    uc_mem_map(guard.uc, iv_lo, static_cast<size_t>(iv_hi - iv_lo), KARYO_UC_PROT_ALL);
  }

  // Write synthetic TEB & PEB FIRST so explicit overlay regions override cleanly if desired
  if (opts.map_teb_peb) {
    if (arch_ == Arch::X86_64) {
      constexpr uint64_t kTebBase64 = 0x7FFDF0000000ULL;
      constexpr uint64_t kPebBase64 = 0x7FFD80000000ULL;
      std::vector<uint8_t> teb(0x2000, 0);
      uint64_t stack_limit = stack_base;
      uint64_t stack_top = stack_base + stack_size;
      std::memcpy(teb.data() + 0x08, &stack_top, 8);
      std::memcpy(teb.data() + 0x10, &stack_limit, 8);
      uint64_t teb_self = kTebBase64;
      std::memcpy(teb.data() + 0x30, &teb_self, 8);
      uint64_t peb_addr = kPebBase64;
      std::memcpy(teb.data() + 0x60, &peb_addr, 8);

      std::vector<uint8_t> peb(0x2000, 0);
      uint64_t img_base = image.image_base();
      std::memcpy(peb.data() + 0x10, &img_base, 8);

      uc_mem_write(guard.uc, kTebBase64, teb.data(), teb.size());
      uc_mem_write(guard.uc, kPebBase64, peb.data(), peb.size());
      uc_reg_write(guard.uc, KARYO_UC_REG_GS_BASE, &kTebBase64);
    } else {
      constexpr uint64_t kTebBase32 = 0x7FFDF000ULL;
      constexpr uint64_t kPebBase32 = 0x7FFD8000ULL;
      std::vector<uint8_t> teb(0x2000, 0);
      uint32_t stack_top = static_cast<uint32_t>(stack_base + stack_size);
      uint32_t stack_limit = static_cast<uint32_t>(stack_base);
      uint32_t teb_self = static_cast<uint32_t>(kTebBase32);
      uint32_t peb_addr = static_cast<uint32_t>(kPebBase32);
      std::memcpy(teb.data() + 0x04, &stack_top, 4);
      std::memcpy(teb.data() + 0x08, &stack_limit, 4);
      std::memcpy(teb.data() + 0x18, &teb_self, 4);
      std::memcpy(teb.data() + 0x30, &peb_addr, 4);

      std::vector<uint8_t> peb(0x2000, 0);
      uint32_t img_base = static_cast<uint32_t>(image.image_base());
      std::memcpy(peb.data() + 0x08, &img_base, 4);

      uc_mem_write(guard.uc, kTebBase32, teb.data(), teb.size());
      uc_mem_write(guard.uc, kPebBase32, peb.data(), peb.size());
      uint64_t fs_b = kTebBase32;
      uc_reg_write(guard.uc, KARYO_UC_REG_FS_BASE, &fs_b);
    }
  }

  for (const auto& reg : mem.regions()) {
    if (!reg.data.empty()) {
      uc_mem_write(guard.uc, reg.va, reg.data.data(), reg.data.size());
    }
  }
  const uint8_t ret_stub[2] = {0x90, 0xC3};
  uc_mem_write(guard.uc, ret_sentinel, ret_stub, sizeof(ret_stub));

  // Optional deterministic stubs for imported Win32 IAT functions (`xor eax, eax; ret [N]`)
  if (opts.stub_iat && !image.imports().empty()) {
    for (size_t idx = 0; idx < image.imports().size(); ++idx) {
      VA stub_va = PEImage::kSyntheticImportBase + idx * PEImage::kSyntheticImportStride;
      uint16_t pop_n =
          (arch_ == Arch::X86) ? static_cast<uint16_t>(win32_stdcall_pop_bytes(image.imports()[idx].name)) : 0;
      if (pop_n > 0) {
        uint8_t stub_code[5] = {0x31, 0xC0, 0xC2, static_cast<uint8_t>(pop_n & 0xFF),
                                static_cast<uint8_t>((pop_n >> 8) & 0xFF)};
        uc_mem_write(guard.uc, stub_va, stub_code, sizeof(stub_code));
      } else {
        uint8_t stub_code[3] = {0x31, 0xC0, 0xC3};
        uc_mem_write(guard.uc, stub_va, stub_code, sizeof(stub_code));
      }
    }
  }

  const uint32_t ptr_sz = arch_ptr_size(arch_);
  // RSP % 16 == 8 at Win64 function entry (simulating pushed return address), with room above
  // `sp_init` for Win64 shadow space (`+0x08..+0x20`) and arbitrary caller stack arguments!
  uint64_t sp_init = stack_base + stack_size - 0x1000 - ptr_sz;
  if (arch_ == Arch::X86_64) {
    uint64_t ret64 = ret_sentinel;
    uc_mem_write(guard.uc, sp_init, &ret64, 8);
    for (size_t i = 0; i < opts.stack_args.size(); ++i) {
      uint64_t sarg = opts.stack_args[i];
      uc_mem_write(guard.uc, sp_init + 0x28 + i * 8, &sarg, 8);
    }
    uc_reg_write(guard.uc, KARYO_UC_REG_RSP, &sp_init);
  } else {
    uint32_t ret32 = static_cast<uint32_t>(ret_sentinel);
    uint32_t sp32 = static_cast<uint32_t>(sp_init);
    uc_mem_write(guard.uc, sp_init, &ret32, 4);
    for (size_t i = 0; i < opts.stack_args.size(); ++i) {
      uint32_t sarg = static_cast<uint32_t>(opts.stack_args[i]);
      uc_mem_write(guard.uc, sp_init + 4 + i * 4, &sarg, 4);
    }
    uc_reg_write(guard.uc, KARYO_UC_REG_ESP, &sp32);
  }

  // Apply caller-provided initial register values
  auto rtable = reg_table(arch_);
  for (const auto& [rname, rval] : opts.initial_regs) {
    std::string low = to_lower_str(rname);
    for (const auto& re : rtable) {
      if (low == re.name) {
        if (arch_ == Arch::X86_64) {
          uint64_t v64 = rval;
          uc_reg_write(guard.uc, re.uc_id, &v64);
        } else {
          uint32_t v32 = static_cast<uint32_t>(rval);
          uc_reg_write(guard.uc, re.uc_id, &v32);
        }
        break;
      }
    }
  }

  TraceHookCtx hook_ctx{
      0, opts.record_trace, false,    false, arch_, &rtable, &res.executed_pcs, 0, &opts, &res.mem_writes, &res.bp_hits,
      0, ret_sentinel,      guard.uc, {},    {},
  };

  ZydisDecoderInit(&hook_ctx.zydis_dec,
                   arch_ == Arch::X86_64 ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32,
                   arch_ == Arch::X86_64 ? ZYDIS_STACK_WIDTH_64 : ZYDIS_STACK_WIDTH_32);

  // JIT Fast-Path: only attach global [1, 0] UC_HOOK_CODE when per-instruction tracing or
  // indirect-jump counting is requested; otherwise use UC_HOOK_BLOCK (once per basic block)
  // so Unicorn stays in TCG JIT while still reporting accurate `insns_executed`.
  const bool need_global_code_hook = opts.record_trace || opts.count_insns || opts.stop_after_indirect_jumps > 0;
  if (need_global_code_hook) {
    uc_hook hh_code = 0;
    uc_hook_add(guard.uc, &hh_code, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&code_hook_cb), &hook_ctx, 1, 0);
  } else {
    uc_hook hh_block = 0;
    uc_hook_add(guard.uc, &hh_block, KARYO_UC_HOOK_BLOCK, reinterpret_cast<void*>(&block_hook_cb), &hook_ctx, 1, 0);
  }

  std::set<VA> seen_watch_pcs;
  for (VA pc : opts.watch_pcs) {
    if (seen_watch_pcs.insert(pc).second) {
      uc_hook hh_wp = 0;
      uc_hook_add(guard.uc, &hh_wp, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&bp_watch_hook_cb), &hook_ctx, pc, pc);
    }
  }

  std::set<VA> seen_break_pcs;
  for (VA pc : opts.break_on_pcs) {
    if (seen_break_pcs.insert(pc).second) {
      uc_hook hh_bp = 0;
      uc_hook_add(guard.uc, &hh_bp, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&bp_stop_hook_cb), &hook_ctx, pc, pc);
    }
  }

  for (const auto& [r_va, r_sz] : opts.watch_write_ranges) {
    uc_hook hh_write = 0;
    if (r_sz == 0) {
      uc_hook_add(guard.uc, &hh_write, KARYO_UC_HOOK_MEM_WRITE, reinterpret_cast<void*>(&mem_write_hook_cb), &hook_ctx,
                  1, 0);
      break;
    }
    uc_hook_add(guard.uc, &hh_write, KARYO_UC_HOOK_MEM_WRITE, reinterpret_cast<void*>(&mem_write_hook_cb), &hook_ctx,
                r_va, r_va + r_sz - 1);
  }

  uint64_t until_va = opts.stop_va.value_or(ret_sentinel);
  err = uc_emu_start(guard.uc, start_va, until_va, 0, opts.max_insns);
  res.insns_executed = hook_ctx.count;
  res.trace_truncated = hook_ctx.trace_truncated;
  res.final_regs = read_all_gprs(guard.uc, arch_, rtable);
  res.final_pc = res.final_regs[arch_ == Arch::X86_64 ? "rip" : "eip"];
  if (err == KARYO_UC_ERR_OK) {
    if (hook_ctx.stopped_cleanly || res.final_pc == until_va || opts.max_insns == 0) {
      res.halted_cleanly = true;
    } else {
      res.error = "Exceeded max_insns without reaching stop address";
    }
  } else if (hook_ctx.stopped_cleanly) {
    res.halted_cleanly = true;
  } else {
    res.error = uc_strerror(err);
  }

  // Capture requested memory snapshots (and overlay view for post-unpack disassembly!)
  OverlayMap post_mem = mem.clone();
  for (const auto& [snap_va, snap_sz] : opts.snapshot_ranges) {
    if (snap_sz == 0) continue;
    std::vector<uint8_t> buf(snap_sz, 0);
    if (uc_mem_read(guard.uc, snap_va, buf.data(), snap_sz) == KARYO_UC_ERR_OK) {
      post_mem.add_region(snap_va, buf, MemoryMutability::Constant, "emu_snap");
      res.snapshots[snap_va] = std::move(buf);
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
                                                        const OverlayMap* base_overlay_b) {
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
    for (size_t k = 0; k < arg_regs.size(); ++k) {
      uint64_t val = (i < kSeeds.size()) ? kSeeds[(i + k) % kSeeds.size()] : (rng() & 0xFFFFFFFFULL);
      opts.initial_regs[arg_regs[k]] = val;
    }
    if (i == 1 && arg_regs.size() >= 2) opts.initial_regs[arg_regs[1]] = 0;

    auto ra = emu.emulate(image_a, va_a, base_overlay_a, opts);
    auto rb = emu.emulate(image_b, va_b, base_overlay_b, opts);

    if (!ra.halted_cleanly || !rb.halted_cleanly) {
      out.failing_input = opts.initial_regs;
      out.reason = "Emulation error: A='" + ra.error + "' B='" + rb.error + "'";
      return out;
    }

    out.total_insns_a += ra.insns_executed;
    out.total_insns_b += rb.insns_executed;
    ++out.vectors_tested;

    uint64_t ret_a = ra.final_regs[ret_reg];
    uint64_t ret_b = rb.final_regs[ret_reg];
    if (ret_a != ret_b) {
      out.failing_input = opts.initial_regs;
      out.expected_ret = ret_a;
      out.actual_ret = ret_b;
      out.reason = "Return value mismatch during Unicorn differential test";
      return out;
    }
  }

  out.passed = true;
  out.reason = "All concrete Unicorn differential test vectors matched";
  return out;
}

DifferentialTestResult MicroEmulator::verify_by_emulation(const PEImage& image_a, VA va_a, const PEImage& image_b,
                                                          VA va_b, const std::vector<EmulationInputCase>& cases,
                                                          const OverlayMap* base_overlay_a,
                                                          const OverlayMap* base_overlay_b, bool stub_iat,
                                                          size_t max_insns) {
  if (cases.empty()) {
    return differential_test(image_a, va_a, image_b, va_b, 24, max_insns, base_overlay_a, base_overlay_b);
  }

  DifferentialTestResult out;
  if (image_a.arch() != image_b.arch()) {
    out.reason = "Architecture mismatch between images";
    return out;
  }

  const Arch arch = image_a.arch();
  MicroEmulator emu(arch);
  const char* ret_reg = (arch == Arch::X86_64) ? "rax" : "eax";
  static const std::array<const char*, 4> kWin64ArgRegs = {"rcx", "rdx", "r8", "r9"};

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& ic = cases[ci];
    OverlayMap ova = base_overlay_a ? base_overlay_a->clone() : image_a.clone_overlay();
    OverlayMap ovb = base_overlay_b ? base_overlay_b->clone() : image_b.clone_overlay();

    EmulationOptions opts;
    opts.record_trace = false;
    opts.count_insns = true;
    opts.stub_iat = stub_iat;
    opts.max_insns = max_insns;
    opts.snapshot_ranges = ic.compare_mem;

    // Auto-allocate buffer arguments inside dedicated scratch arena `0x60000000+`
    VA next_scratch_va = 0x60000000ULL;
    for (size_t ai = 0; ai < ic.args.size(); ++ai) {
      uint64_t arg_val = ic.args[ai].scalar;
      if (ic.args[ai].is_buffer) {
        arg_val = next_scratch_va;
        std::vector<uint8_t> padded = ic.args[ai].buffer;
        if (padded.empty()) padded.push_back(0);
        ova.add_region(arg_val, padded, MemoryMutability::Mutable, "emu_arg_buf");
        ovb.add_region(arg_val, padded, MemoryMutability::Mutable, "emu_arg_buf");
        next_scratch_va = (next_scratch_va + padded.size() + 0xFFULL) & ~0xFFULL;
      }

      if (arch == Arch::X86_64) {
        if (ai < 4) {
          opts.initial_regs[kWin64ArgRegs[ai]] = arg_val;
        } else {
          opts.stack_args.push_back(arg_val);
        }
      } else {
        // On 32-bit x86, bind first 2 args to BOTH cdecl stack `[esp+4 + 4*i]` AND fastcall `ecx`/`edx`
        // when not explicitly overridden, so cdecl, stdcall, and fastcall functions all work!
        opts.stack_args.push_back(arg_val);
        if (ai == 0 && !ic.regs.contains("ecx")) opts.initial_regs["ecx"] = arg_val;
        if (ai == 1 && !ic.regs.contains("edx")) opts.initial_regs["edx"] = arg_val;
      }
    }

    for (const auto& [rname, rval] : ic.regs) {
      opts.initial_regs[rname] = rval;
    }
    for (uint64_t sa : ic.stack_args) {
      opts.stack_args.push_back(sa);
    }
    for (const auto& [mva, mbytes] : ic.mem) {
      ova.add_region(mva, mbytes, MemoryMutability::Mutable, "emu_case_mem");
      ovb.add_region(mva, mbytes, MemoryMutability::Mutable, "emu_case_mem");
    }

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

    auto record_first_failure = [&](const std::string& msg) {
      if (out.reason.empty()) {
        out.failing_input = opts.initial_regs;
        out.failing_input["case_index"] = ci;
        out.expected_ret = ret_a;
        out.actual_ret = ret_b;
        out.reason = msg;
      }
    };

    if (!ra.halted_cleanly || !rb.halted_cleanly) {
      bool a_budget =
          !ra.halted_cleanly && (ra.insns_executed >= max_insns || ra.error.find("max_insns") != std::string::npos ||
                                 ra.error.find("budget") != std::string::npos);
      bool b_budget =
          !rb.halted_cleanly && (rb.insns_executed >= max_insns || rb.error.find("max_insns") != std::string::npos ||
                                 rb.error.find("budget") != std::string::npos);
      if (a_budget || b_budget) {
        vr.status = "budget_exceeded";
      } else if (!ra.halted_cleanly && !rb.halted_cleanly) {
        vr.status = "both_faulted";
      } else {
        vr.status = "one_faulted";
      }
      vr.reason = "Case #" + std::to_string(ci) + " emulation error: A='" + ra.error + "' B='" + rb.error + "'";
      record_first_failure(vr.reason);
      out.results.push_back(std::move(vr));
      continue;
    }

    if (ret_a != ret_b) {
      vr.status = "ret_mismatch";
      vr.reason = "Return value mismatch on InputCase #" + std::to_string(ci);
      record_first_failure(vr.reason);
      out.results.push_back(std::move(vr));
      continue;
    }

    bool mem_ok = true;
    for (const auto& [cmp_va, cmp_sz] : ic.compare_mem) {
      auto ita = ra.snapshots.find(cmp_va);
      auto itb = rb.snapshots.find(cmp_va);
      if (ita == ra.snapshots.end() || itb == rb.snapshots.end() || ita->second.size() != cmp_sz ||
          itb->second.size() != cmp_sz || ita->second != itb->second) {
        std::ostringstream hs;
        hs << std::hex << cmp_va;
        vr.status = "mem_mismatch";
        vr.reason = "Memory/global mismatch at VA 0x" + hs.str() + " on InputCase #" + std::to_string(ci);
        record_first_failure(vr.reason);
        mem_ok = false;
        break;
      }
    }
    if (mem_ok) {
      vr.status = "match";
      vr.reason = "matched";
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
