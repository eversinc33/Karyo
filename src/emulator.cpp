#include <karyo/disasm.hpp>
#include <karyo/emulator.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>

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

// Unicorn 2.1 x86 register IDs (verified from system unicorn/x86_const.py)
constexpr int KARYO_UC_REG_EAX = 19;
constexpr int KARYO_UC_REG_EBP = 20;
constexpr int KARYO_UC_REG_EBX = 21;
constexpr int KARYO_UC_REG_ECX = 22;
constexpr int KARYO_UC_REG_EDI = 23;
constexpr int KARYO_UC_REG_EDX = 24;
constexpr int KARYO_UC_REG_EIP = 26;
constexpr int KARYO_UC_REG_ESI = 29;
constexpr int KARYO_UC_REG_ESP = 30;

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
uc_err uc_hook_add(uc_engine* uc, uc_hook* hh, int type, void* callback, void* user_data,
                   uint64_t begin, uint64_t end, ...);
uc_err uc_emu_start(uc_engine* uc, uint64_t begin, uint64_t until, uint64_t timeout, size_t count);
}

namespace karyo {

void EmulationResult::apply_snapshots_to_overlay(OverlayMap& ov, MemoryMutability mut,
                                                 const std::string& label) const {
  for (const auto& [va, bytes] : snapshots) {
    ov.add_region(va, bytes, mut, label);
  }
}

namespace {

std::string to_lower_str(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

struct RegMapEntry {
  const char* name;
  int uc_id;
};

std::vector<RegMapEntry> reg_table(Arch arch) {
  if (arch == Arch::X86_64) {
    return {
        {"rax", KARYO_UC_REG_RAX}, {"rbx", KARYO_UC_REG_RBX}, {"rcx", KARYO_UC_REG_RCX},
        {"rdx", KARYO_UC_REG_RDX}, {"rsi", KARYO_UC_REG_RSI}, {"rdi", KARYO_UC_REG_RDI},
        {"rbp", KARYO_UC_REG_RBP}, {"rsp", KARYO_UC_REG_RSP}, {"r8", KARYO_UC_REG_R8},
        {"r9", KARYO_UC_REG_R9},   {"r10", KARYO_UC_REG_R10}, {"r11", KARYO_UC_REG_R11},
        {"r12", KARYO_UC_REG_R12}, {"r13", KARYO_UC_REG_R13}, {"r14", KARYO_UC_REG_R14},
        {"r15", KARYO_UC_REG_R15}, {"rip", KARYO_UC_REG_RIP},
    };
  }
  return {
      {"eax", KARYO_UC_REG_EAX}, {"ebx", KARYO_UC_REG_EBX}, {"ecx", KARYO_UC_REG_ECX},
      {"edx", KARYO_UC_REG_EDX}, {"esi", KARYO_UC_REG_ESI}, {"edi", KARYO_UC_REG_EDI},
      {"ebp", KARYO_UC_REG_EBP}, {"esp", KARYO_UC_REG_ESP}, {"eip", KARYO_UC_REG_EIP},
  };
}

struct UcGuard {
  uc_engine* uc = nullptr;
  ~UcGuard() {
    if (uc) uc_close(uc);
  }
};

struct TraceHookCtx {
  uint64_t count = 0;
  bool record = true;
  std::vector<VA>* pcs = nullptr;
};

void code_hook_cb(uc_engine* /*uc*/, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  ++ctx->count;
  if (ctx->record && ctx->pcs && ctx->pcs->size() < 250000) {
    ctx->pcs->push_back(static_cast<VA>(address));
  }
}

}  // namespace

MicroEmulator::MicroEmulator(Arch arch) : arch_(arch) {}
MicroEmulator::~MicroEmulator() = default;

EmulationResult MicroEmulator::emulate(const PEImage& image, VA start_va,
                                       const OverlayMap* overlay,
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

  std::set<uint64_t> mapped_pages;
  auto ensure_mapped = [&](VA va, size_t sz) {
    uint64_t p_start = va & ~0xFFFULL;
    uint64_t p_end = (va + std::max<size_t>(1, sz) + 0xFFFULL) & ~0xFFFULL;
    for (uint64_t p = p_start; p < p_end; p += 0x1000ULL) {
      if (mapped_pages.insert(p).second) {
        uc_mem_map(guard.uc, p, 0x1000, KARYO_UC_PROT_ALL);
      }
    }
  };

  // Map all PE sections & overlay regions (RWX inside micro-emulator so self-modifying/unpacking
  // stubs can write decrypted code/bytecode freely)
  for (const auto& sec : image.sections()) {
    size_t sz = static_cast<size_t>(std::max<uint64_t>(sec.virtual_size, sec.raw_size));
    if (sz == 0) sz = 0x1000;
    ensure_mapped(sec.va, sz);
  }
  for (const auto& reg : mem.regions()) {
    ensure_mapped(reg.va, reg.data.size());
    if (!reg.data.empty()) {
      uc_mem_write(guard.uc, reg.va, reg.data.data(), reg.data.size());
    }
  }

  // Allocate dedicated stack & return sentinel page
  const uint64_t stack_base = 0x7FF00000ULL;
  const size_t stack_size = 0x80000;  // 512 KB
  const uint64_t ret_sentinel = 0x7FE00000ULL;
  ensure_mapped(stack_base, stack_size);
  ensure_mapped(ret_sentinel, 0x1000);
  const uint8_t ret_stub[2] = {0x90, 0xC3};
  uc_mem_write(guard.uc, ret_sentinel, ret_stub, sizeof(ret_stub));

  const uint32_t ptr_sz = arch_ptr_size(arch_);
  // RSP % 16 == 8 at Win64 function entry (simulating pushed return address)
  uint64_t sp_init = stack_base + stack_size - 0x100 - ptr_sz;
  if (arch_ == Arch::X86_64) {
    uint64_t ret64 = ret_sentinel;
    uc_mem_write(guard.uc, sp_init, &ret64, 8);
    uc_reg_write(guard.uc, KARYO_UC_REG_RSP, &sp_init);
  } else {
    uint32_t ret32 = static_cast<uint32_t>(ret_sentinel);
    uint32_t sp32 = static_cast<uint32_t>(sp_init);
    uc_mem_write(guard.uc, sp_init, &ret32, 4);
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

  TraceHookCtx hook_ctx{0, opts.record_trace, &res.executed_pcs};
  uc_hook hh = 0;
  uc_hook_add(guard.uc, &hh, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&code_hook_cb),
              &hook_ctx, 1, 0);

  uint64_t until_va = opts.stop_va.value_or(ret_sentinel);
  err = uc_emu_start(guard.uc, start_va, until_va, 0, opts.max_insns);
  res.insns_executed = hook_ctx.count;
  if (err == KARYO_UC_ERR_OK) {
    res.halted_cleanly = true;
  } else {
    res.error = uc_strerror(err);
  }

  // Read out final GPRs & PC
  for (const auto& re : rtable) {
    if (arch_ == Arch::X86_64) {
      uint64_t v64 = 0;
      uc_reg_read(guard.uc, re.uc_id, &v64);
      res.final_regs[re.name] = v64;
    } else {
      uint32_t v32 = 0;
      uc_reg_read(guard.uc, re.uc_id, &v32);
      res.final_regs[re.name] = v32;
    }
  }
  res.final_pc = res.final_regs[arch_ == Arch::X86_64 ? "rip" : "eip"];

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
      if (it->second && it->second->is_branch && it->second->is_indirect) {
        auto& vec = res.observed_indirect_edges[cur_pc];
        if (std::find(vec.begin(), vec.end(), next_pc) == vec.end()) {
          vec.push_back(next_pc);
        }
      }
    }
  }

  return res;
}

DifferentialTestResult MicroEmulator::differential_test(const PEImage& image_a, VA va_a,
                                                        const PEImage& image_b, VA va_b,
                                                        uint32_t num_vectors, size_t max_insns) {
  DifferentialTestResult out;
  if (image_a.arch() != image_b.arch()) {
    out.reason = "Architecture mismatch between images";
    return out;
  }

  Arch arch = image_a.arch();
  MicroEmulator emu(arch);
  const char* ret_reg = (arch == Arch::X86_64) ? "rax" : "eax";
  std::vector<std::string> arg_regs =
      (arch == Arch::X86_64) ? std::vector<std::string>{"rcx", "rdx", "r8", "r9"}
                             : std::vector<std::string>{"ecx", "edx"};

  static constexpr std::array<uint64_t, 8> kSeeds = {
      0ULL, 1ULL, 2ULL, 7ULL, 42ULL, 0xFFFFFFFFULL, 0x12345678ULL, 0xDEADBEEFULL};
  std::mt19937_64 rng(0x5EEDCAFE99887766ULL);

  for (uint32_t i = 0; i < num_vectors; ++i) {
    EmulationOptions opts;
    opts.record_trace = false;
    opts.max_insns = max_insns;
    for (size_t k = 0; k < arg_regs.size(); ++k) {
      uint64_t val = (i < kSeeds.size()) ? kSeeds[(i + k) % kSeeds.size()] : (rng() & 0xFFFFFFFFULL);
      opts.initial_regs[arg_regs[k]] = val;
    }
    if (i == 1 && arg_regs.size() >= 2) opts.initial_regs[arg_regs[1]] = 0;

    auto ra = emu.emulate(image_a, va_a, nullptr, opts);
    auto rb = emu.emulate(image_b, va_b, nullptr, opts);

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

}  // namespace karyo
