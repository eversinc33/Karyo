#pragma once

#include <karyo/emulator.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pc_hook.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/types.hpp>
#include <karyo/x86_reg_layout.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Minimal Unicorn 2.1 C ABI declarations (linked directly against system libunicorn.so.2).
extern "C" {
struct uc_struct;
typedef struct uc_struct uc_engine;
struct uc_context;
typedef struct uc_context uc_context;
typedef size_t uc_hook;
typedef int uc_err;

struct karyo_uc_mem_region {
  uint64_t begin;
  uint64_t end;
  uint32_t perms;
};

struct karyo_uc_x86_mmr {
  uint16_t selector;
  uint64_t base;
  uint32_t limit;
  uint32_t flags;
};

constexpr unsigned int KARYO_UC_ARCH_X86 = 4;
constexpr unsigned int KARYO_UC_MODE_32 = 4;
constexpr unsigned int KARYO_UC_MODE_64 = 8;

constexpr int KARYO_UC_ERR_OK = 0;
constexpr int KARYO_UC_ERR_READ_UNMAPPED = 6;
constexpr int KARYO_UC_ERR_WRITE_UNMAPPED = 7;
constexpr int KARYO_UC_ERR_FETCH_UNMAPPED = 8;
constexpr int KARYO_UC_ERR_INSN_INVALID = 10;
constexpr int KARYO_UC_ERR_WRITE_PROT = 12;
constexpr int KARYO_UC_ERR_READ_PROT = 13;
constexpr int KARYO_UC_ERR_FETCH_PROT = 14;
constexpr int KARYO_UC_ERR_ARG = 15;
constexpr int KARYO_UC_ERR_EXCEPTION = 21;

constexpr uint32_t KARYO_UC_PROT_NONE = 0;
constexpr uint32_t KARYO_UC_PROT_READ = 1;
constexpr uint32_t KARYO_UC_PROT_WRITE = 2;
constexpr uint32_t KARYO_UC_PROT_EXEC = 4;
constexpr uint32_t KARYO_UC_PROT_ALL = 7;

constexpr int KARYO_UC_HOOK_INTR = 1;
constexpr int KARYO_UC_HOOK_INSN = 2;
constexpr int KARYO_UC_HOOK_CODE = 4;
constexpr int KARYO_UC_HOOK_BLOCK = 8;
constexpr int KARYO_UC_HOOK_MEM_READ_UNMAPPED = 16;
constexpr int KARYO_UC_HOOK_MEM_WRITE_UNMAPPED = 32;
constexpr int KARYO_UC_HOOK_MEM_FETCH_UNMAPPED = 64;
constexpr int KARYO_UC_HOOK_MEM_READ_PROT = 128;
constexpr int KARYO_UC_HOOK_MEM_WRITE_PROT = 256;
constexpr int KARYO_UC_HOOK_MEM_FETCH_PROT = 512;
constexpr int KARYO_UC_HOOK_MEM_READ = 1024;
constexpr int KARYO_UC_HOOK_MEM_WRITE = 2048;
constexpr int KARYO_UC_HOOK_INSN_INVALID = 16384;

constexpr int KARYO_UC_MEM_READ = 16;
constexpr int KARYO_UC_MEM_WRITE = 17;
constexpr int KARYO_UC_MEM_FETCH = 18;
constexpr int KARYO_UC_MEM_READ_UNMAPPED = 19;
constexpr int KARYO_UC_MEM_WRITE_UNMAPPED = 20;
constexpr int KARYO_UC_MEM_FETCH_UNMAPPED = 21;
constexpr int KARYO_UC_MEM_WRITE_PROT = 22;
constexpr int KARYO_UC_MEM_READ_PROT = 23;
constexpr int KARYO_UC_MEM_FETCH_PROT = 24;

constexpr int KARYO_UC_X86_INS_CPUID = 113;

constexpr uint32_t KARYO_UC_CTL_SET_CPU_MODEL = (1u << 30) | (1u << 26) | 7u;
constexpr uint32_t KARYO_UC_CTL_TB_REMOVE_CACHE = (1u << 30) | (2u << 26) | 9u;
constexpr int KARYO_UC_CPU_X86_HASWELL = 19;

// Unicorn 2.1 x86 register IDs.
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
uc_err uc_mem_unmap(uc_engine* uc, uint64_t address, size_t size);
uc_err uc_mem_protect(uc_engine* uc, uint64_t address, size_t size, uint32_t perms);
uc_err uc_mem_write(uc_engine* uc, uint64_t address, const void* bytes, size_t size);
uc_err uc_mem_read(uc_engine* uc, uint64_t address, void* bytes, size_t size);
uc_err uc_mem_regions(uc_engine* uc, karyo_uc_mem_region** regions, uint32_t* count);
uc_err uc_reg_write(uc_engine* uc, int regid, const void* value);
uc_err uc_reg_read(uc_engine* uc, int regid, void* value);
uc_err uc_hook_add(uc_engine* uc, uc_hook* hh, int type, void* callback, void* user_data, uint64_t begin, uint64_t end,
                   ...);
uc_err uc_hook_del(uc_engine* uc, uc_hook hh);
uc_err uc_emu_start(uc_engine* uc, uint64_t begin, uint64_t until, uint64_t timeout, size_t count);
uc_err uc_emu_stop(uc_engine* uc);
uc_err uc_context_alloc(uc_engine* uc, uc_context** context);
uc_err uc_context_save(uc_engine* uc, uc_context* context);
uc_err uc_context_restore(uc_engine* uc, uc_context* context);
size_t uc_context_size(uc_engine* uc);
uc_err uc_context_free(uc_context* context);
void uc_free(void* mem);
}

namespace karyo::emu_detail {

constexpr uint32_t make_u32(uint16_t hi, uint16_t lo) {
  return (static_cast<uint32_t>(hi) << 16) | static_cast<uint32_t>(lo);
}

inline constexpr VA kRetSentinelVa = VA{0x7FE0} << 16;
inline constexpr VA kGdtBase32 = VA{0x7FFC} << 16;
inline constexpr VA kDefaultScratchBase = VA{0x6000} << 16;
inline constexpr VA kFallbackScratchBase = VA{0x1000} << 16;
inline constexpr VA kX86UserLimitVa = VA{0xFFF0} << 16;
inline constexpr VA kX64UserLimitVa = (VA{1} << 47) - 1;
inline constexpr VA kFaultPcSyncSentinel64 = (VA{1} << 63) - 0x1000ULL;
inline constexpr VA kFaultPcSyncSentinel32 = VA{0xFFFF} << 16;

struct UcGuard {
  uc_engine* uc = nullptr;
  ~UcGuard() {
    if (uc) uc_close(uc);
  }
};

struct UcContextGuard {
  uc_context* ctx = nullptr;
  ~UcContextGuard() {
    if (ctx) uc_context_free(ctx);
  }
};

struct RegMapEntry {
  std::string name;
  int uc_id = 0;
};

struct PermInterval {
  uint64_t start = 0;
  uint64_t end = 0;
  uint32_t perms = KARYO_UC_PROT_NONE;
};

inline VA mask_va(Arch arch, VA va) {
  return (arch == Arch::X86) ? (va & 0xFFFF'FFFFULL) : va;
}

inline uint32_t mem_perm_to_uc_prot(MemPerm perm) {
  uint32_t uc_perms = KARYO_UC_PROT_NONE;
  if (has_perm(perm, MemPerm::Read)) uc_perms |= KARYO_UC_PROT_READ;
  if (has_perm(perm, MemPerm::Write)) uc_perms |= KARYO_UC_PROT_WRITE;
  if (has_perm(perm, MemPerm::Exec)) uc_perms |= KARYO_UC_PROT_EXEC;
  return uc_perms;
}

inline MemPerm uc_prot_to_mem_perm(uint32_t prot) {
  MemPerm p = MemPerm::None;
  if ((prot & KARYO_UC_PROT_READ) != 0) p = p | MemPerm::Read;
  if ((prot & KARYO_UC_PROT_WRITE) != 0) p = p | MemPerm::Write;
  if ((prot & KARYO_UC_PROT_EXEC) != 0) p = p | MemPerm::Exec;
  return p;
}

std::string to_lower_str(std::string s);
bool has_reg_ci(const std::map<std::string, uint64_t>& regs, std::string_view needle);
std::optional<uint64_t> lookup_reg_ci(const std::map<std::string, uint64_t>& regs, std::string_view needle);
bool parse_xmm_reg_name(std::string_view low, Arch arch, int& idx_out, bool& is_hi_out);
int uc_id_for_reg(Arch arch, std::string_view canonical_name);
std::vector<RegMapEntry> build_reg_table(Arch arch);
std::map<std::string, uint64_t> read_all_gprs(uc_engine* uc, Arch arch, const std::vector<RegMapEntry>& rtable);
bool write_reg_by_name(uc_engine* uc, Arch arch, const std::vector<RegMapEntry>& rtable, std::string_view name,
                       uint64_t value, std::string* out_err = nullptr);
uint64_t read_reg_by_name(uc_engine* uc, Arch arch, const std::vector<RegMapEntry>& rtable, std::string_view name);
VA read_pc(uc_engine* uc, Arch arch);
bool write_pc(uc_engine* uc, Arch arch, VA pc, std::string* out_err = nullptr);
std::array<uint8_t, 8> encode_x86_gdt_desc(uint32_t base, uint32_t limit, uint8_t access, uint8_t flags);

/// Host-side guest memory/register mutation sink shared by `Win32EnvRuntime`, `SehDispatcher`,
/// `UnicornPcHookContext`, and `TtdSession`. Routes every host write/map/unmap/protect so TTD
/// tracks dirty pages, invalidates decoded TB caches, and captures exact replay mutations.
class GuestMemMutator {
 public:
  explicit GuestMemMutator(uc_engine* uc, Arch arch) : uc_(uc), arch_(arch) {}
  virtual ~GuestMemMutator() = default;

  uc_engine* uc() const { return uc_; }
  Arch arch() const { return arch_; }

  virtual uc_err write(VA va, const void* data, size_t size);
  virtual uc_err read(VA va, void* dst, size_t size) const;
  virtual uc_err map(VA va, size_t size, uint32_t perms);
  virtual uc_err unmap(VA va, size_t size);
  virtual uc_err protect(VA va, size_t size, uint32_t perms);
  virtual void note_reg_write(std::string_view name, uint64_t value) {
    (void)name;
    (void)value;
  }
  virtual void note_deferred_protect(VA va, size_t size, uint32_t perms) {
    (void)va;
    (void)size;
    (void)perms;
  }

 protected:
  uc_engine* uc_ = nullptr;
  Arch arch_ = Arch::X86_64;
};

/// Result of initializing a Unicorn engine from `(image, overlay, opts)` via `init_unicorn_machine`.
struct UnicornMachineLayout {
  VA stack_base = 0;
  size_t stack_size = 0;
  VA ret_sentinel = kRetSentinelVa;
  std::vector<std::pair<uint64_t, uint64_t>> mapped_intervals;
  std::vector<PermInterval> perm_intervals;
  std::vector<VA> noreturn_stub_vas;
  std::vector<RegMapEntry> rtable;
  bool effective_stub_iat = false;
};

/// Shared machine initialization for both `MicroEmulator::emulate` and `TtdSession::record`.
/// Opens Haswell CPU, maps coalesced PE/overlay/stack/TEB/PEB/GDT/KUSER_SHARED_DATA/IAT pages,
/// applies `protect_ranges`, validates `snapshot_ranges`, seeds x87/MXCSR and `initial_regs`.
bool init_unicorn_machine(uc_engine*& out_uc, Arch arch, const PEImage& image, const OverlayMap& mem,
                          const EmulationOptions& opts, UnicornMachineLayout& out_layout, std::string& out_err);

/// Installs an unreachable ranged `UC_HOOK_MEM_READ | UC_HOOK_MEM_WRITE` sentinel so Unicorn TCG
/// emits exact per-access PC sync on mid-TB memory faults with zero callback overhead on valid memory.
bool install_fault_pc_sync_sentinel(uc_engine* uc, Arch arch, uc_hook* out_hook, std::string& out_err);

/// Shared `PcHookContext` implementation backed by Unicorn + `GuestMemMutator`.
class UnicornPcHookContext final : public PcHookContext {
 public:
  UnicornPcHookContext(GuestMemMutator& mem, const std::vector<RegMapEntry>& rtable, VA pc, uint64_t hit_count,
                       uint64_t step = 0)
      : mem_(mem), rtable_(rtable), pc_(pc), hit_count_(hit_count), step_(step) {}

  Arch arch() const override { return mem_.arch(); }
  VA pc() const override { return pc_; }
  uint64_t hit_count() const override { return hit_count_; }
  uint64_t step() const override { return step_; }

  uint64_t read_reg(std::string_view name) const override;
  void write_reg(std::string_view name, uint64_t value) override;
  std::vector<uint8_t> read_mem(VA va, size_t size) const override;
  void write_mem(VA va, const uint8_t* data, size_t size) override;
  void set_pc(VA next_pc) override;
  void stop() override;

  bool redirected = false;
  VA next_va = 0;
  bool stopped = false;

 private:
  GuestMemMutator& mem_;
  const std::vector<RegMapEntry>& rtable_;
  VA pc_ = 0;
  uint64_t hit_count_ = 0;
  uint64_t step_ = 0;
};

}  // namespace karyo::emu_detail
