#pragma once

#include <karyo/types.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <string_view>

namespace karyo {

/// Canonical x86 / x86-64 architectural register layout shared across LLVMLifter,
/// ConcolicExplorer, SmtEngine, and func_summary.
struct X86RegDesc {
  const char* name;
  uint64_t sleigh_offset;  // Offset in SLEIGH x86/x86-64 register space
  uint32_t width_bytes;
  uint32_t state_slot;  // Index in State64 / State32 raw ABI struct
};

inline constexpr std::array<X86RegDesc, 16> kX64GprLayout = {{
    {"RAX", 0x00, 8, 0},
    {"RCX", 0x08, 8, 2},
    {"RDX", 0x10, 8, 3},
    {"RBX", 0x18, 8, 1},
    {"RSP", 0x20, 8, 7},
    {"RBP", 0x28, 8, 6},
    {"RSI", 0x30, 8, 4},
    {"RDI", 0x38, 8, 5},
    {"R8", 0x80, 8, 8},
    {"R9", 0x88, 8, 9},
    {"R10", 0x90, 8, 10},
    {"R11", 0x98, 8, 11},
    {"R12", 0xA0, 8, 12},
    {"R13", 0xA8, 8, 13},
    {"R14", 0xB0, 8, 14},
    {"R15", 0xB8, 8, 15},
}};

inline constexpr std::array<X86RegDesc, 8> kX86GprLayout = {{
    {"EAX", 0x00, 4, 0},
    {"ECX", 0x04, 4, 2},
    {"EDX", 0x08, 4, 3},
    {"EBX", 0x0C, 4, 1},
    {"ESP", 0x10, 4, 7},
    {"EBP", 0x14, 4, 6},
    {"ESI", 0x18, 4, 4},
    {"EDI", 0x1C, 4, 5},
}};

/// Canonical GPR names ordered by `state_slot` (matching State64 / State32 raw ABI struct layout).
inline constexpr std::array<const char*, 16> kX64StateGprOrder = {
    "RAX", "RBX", "RCX", "RDX", "RSI", "RDI", "RBP", "RSP", "R8", "R9", "R10", "R11", "R12", "R13", "R14", "R15",
};

inline constexpr std::array<const char*, 8> kX86StateGprOrder = {
    "EAX", "EBX", "ECX", "EDX", "ESI", "EDI", "EBP", "ESP",
};

/// Windows x64 / x86 caller-saved (volatile) GPRs.
inline constexpr std::array<const char*, 7> kX64VolatileGprs = {
    "RAX", "RCX", "RDX", "R8", "R9", "R10", "R11",
};

inline constexpr std::array<const char*, 3> kX86VolatileGprs = {
    "EAX",
    "ECX",
    "EDX",
};

/// Windows x64 / x86 callee-saved (non-volatile) GPRs.
inline constexpr std::array<const char*, 8> kX64CalleeSavedGprs = {
    "RBX", "RBP", "RSI", "RDI", "R12", "R13", "R14", "R15",
};

inline constexpr std::array<const char*, 4> kX86CalleeSavedGprs = {
    "EBX",
    "EBP",
    "ESI",
    "EDI",
};

static_assert(kX64GprLayout.size() == kX64StateGprOrder.size(), "x64 GPR count mismatch");
static_assert(kX86GprLayout.size() == kX86StateGprOrder.size(), "x86 GPR count mismatch");
static_assert(kX64VolatileGprs.size() + kX64CalleeSavedGprs.size() + 1 == kX64StateGprOrder.size(),
              "Win64 GPRs must partition into volatile + callee-saved + RSP");
static_assert(kX86VolatileGprs.size() + kX86CalleeSavedGprs.size() + 1 == kX86StateGprOrder.size(),
              "Win32 GPRs must partition into volatile + callee-saved + ESP");

inline constexpr std::span<const X86RegDesc> gpr_layout(Arch arch) {
  if (arch == Arch::X86_64) return kX64GprLayout;
  return kX86GprLayout;
}

inline constexpr std::span<const char* const> state_gpr_order(Arch arch) {
  if (arch == Arch::X86_64) return kX64StateGprOrder;
  return kX86StateGprOrder;
}

inline constexpr std::span<const char* const> volatile_gprs(Arch arch) {
  if (arch == Arch::X86_64) return kX64VolatileGprs;
  return kX86VolatileGprs;
}

inline constexpr std::span<const char* const> callee_saved_gprs(Arch arch) {
  if (arch == Arch::X86_64) return kX64CalleeSavedGprs;
  return kX86CalleeSavedGprs;
}

inline constexpr const char* sp_reg_name(Arch arch) {
  return (arch == Arch::X86_64) ? "RSP" : "ESP";
}
inline constexpr const char* ip_reg_name(Arch arch) {
  return (arch == Arch::X86_64) ? "RIP" : "EIP";
}
inline constexpr const char* ret_reg_name(Arch arch) {
  return (arch == Arch::X86_64) ? "RAX" : "EAX";
}

/// Local lifted stack frame buffer size and initial RSP/ESP byte offset within
/// `%karyo_stack` shared across LLVMLifter and StackPromotionPass.
inline constexpr uint64_t kLiftedStackBufSize = 65536;
inline constexpr uint64_t kLiftedEntryStackOff = 61440;
static_assert(kLiftedEntryStackOff < kLiftedStackBufSize, "Initial lifted stack offset must lie inside stack buffer");

/// Index of `RSP`/`ESP` within `state_gpr_order(arch)` (raw-state ABI slot index).
inline constexpr uint32_t sp_state_slot(Arch arch) {
  const auto order = state_gpr_order(arch);
  const std::string_view sp_name = sp_reg_name(arch);
  for (uint32_t i = 0; i < order.size(); ++i) {
    if (order[i] == sp_name) return i;
  }
  return 0;
}

static_assert(std::string_view(kX64StateGprOrder[sp_state_slot(Arch::X86_64)]) == "RSP",
              "x64 SP state slot must map to RSP");
static_assert(std::string_view(kX86StateGprOrder[sp_state_slot(Arch::X86)]) == "ESP",
              "x86 SP state slot must map to ESP");

namespace detail {

inline constexpr bool ascii_iequals(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    char ca = (a[i] >= 'a' && a[i] <= 'z') ? static_cast<char>(a[i] - 'a' + 'A') : a[i];
    char cb = (b[i] >= 'a' && b[i] <= 'z') ? static_cast<char>(b[i] - 'a' + 'A') : b[i];
    if (ca != cb) return false;
  }
  return true;
}

}  // namespace detail

/// Maps an x86 / x86-64 GPR or sub-register name (case-insensitive, e.g. `eax`, `AX`, `al`,
/// `ah`, `sil`, `r8d`) to its canonical full-width GPR name (`"RAX"`..`"R15"` on x86-64,
/// `"EAX"`..`"EDI"` on x86), or `""` if not an architectural GPR for `arch`.
inline constexpr std::string_view canonical_gpr(std::string_view tok, Arch arch) {
  struct GprAlias {
    std::string_view alias;
    std::string_view canon;
  };
  if (arch == Arch::X86_64) {
    constexpr std::array<GprAlias, 68> kX64Aliases = {{
        {"RAX", "RAX"},  {"EAX", "RAX"},  {"AX", "RAX"},   {"AL", "RAX"},   {"AH", "RAX"},   {"RBX", "RBX"},
        {"EBX", "RBX"},  {"BX", "RBX"},   {"BL", "RBX"},   {"BH", "RBX"},   {"RCX", "RCX"},  {"ECX", "RCX"},
        {"CX", "RCX"},   {"CL", "RCX"},   {"CH", "RCX"},   {"RDX", "RDX"},  {"EDX", "RDX"},  {"DX", "RDX"},
        {"DL", "RDX"},   {"DH", "RDX"},   {"RSI", "RSI"},  {"ESI", "RSI"},  {"SI", "RSI"},   {"SIL", "RSI"},
        {"RDI", "RDI"},  {"EDI", "RDI"},  {"DI", "RDI"},   {"DIL", "RDI"},  {"RBP", "RBP"},  {"EBP", "RBP"},
        {"BP", "RBP"},   {"BPL", "RBP"},  {"RSP", "RSP"},  {"ESP", "RSP"},  {"SP", "RSP"},   {"SPL", "RSP"},
        {"R8", "R8"},    {"R8D", "R8"},   {"R8W", "R8"},   {"R8B", "R8"},   {"R9", "R9"},    {"R9D", "R9"},
        {"R9W", "R9"},   {"R9B", "R9"},   {"R10", "R10"},  {"R10D", "R10"}, {"R10W", "R10"}, {"R10B", "R10"},
        {"R11", "R11"},  {"R11D", "R11"}, {"R11W", "R11"}, {"R11B", "R11"}, {"R12", "R12"},  {"R12D", "R12"},
        {"R12W", "R12"}, {"R12B", "R12"}, {"R13", "R13"},  {"R13D", "R13"}, {"R13W", "R13"}, {"R13B", "R13"},
        {"R14", "R14"},  {"R14D", "R14"}, {"R14W", "R14"}, {"R14B", "R14"}, {"R15", "R15"},  {"R15D", "R15"},
        {"R15W", "R15"}, {"R15B", "R15"},
    }};
    for (const auto& entry : kX64Aliases) {
      if (detail::ascii_iequals(tok, entry.alias)) return entry.canon;
    }
    return {};
  }

  constexpr std::array<GprAlias, 24> kX86Aliases = {{
      {"EAX", "EAX"}, {"AX", "EAX"}, {"AL", "EAX"},  {"AH", "EAX"}, {"EBX", "EBX"}, {"BX", "EBX"},
      {"BL", "EBX"},  {"BH", "EBX"}, {"ECX", "ECX"}, {"CX", "ECX"}, {"CL", "ECX"},  {"CH", "ECX"},
      {"EDX", "EDX"}, {"DX", "EDX"}, {"DL", "EDX"},  {"DH", "EDX"}, {"ESI", "ESI"}, {"SI", "ESI"},
      {"EDI", "EDI"}, {"DI", "EDI"}, {"EBP", "EBP"}, {"BP", "EBP"}, {"ESP", "ESP"}, {"SP", "ESP"},
  }};
  for (const auto& entry : kX86Aliases) {
    if (detail::ascii_iequals(tok, entry.alias)) return entry.canon;
  }
  return {};
}

/// Canonical SLEIGH register-space offsets for x86 / x86-64 EFLAGS/RFLAGS condition bits.
struct X86FlagOffsets {
  static constexpr uint64_t kCF = 0x200;
  static constexpr uint64_t kPF = 0x202;
  static constexpr uint64_t kAF = 0x204;
  static constexpr uint64_t kZF = 0x206;
  static constexpr uint64_t kSF = 0x207;
  static constexpr uint64_t kTF = 0x208;
  static constexpr uint64_t kIF = 0x209;
  static constexpr uint64_t kDF = 0x20A;
  static constexpr uint64_t kOF = 0x20B;
};

/// Core arithmetic/condition status flags (clobbered by calls/ALU and eligible for dead-flag elimination).
inline constexpr std::array<const char*, 6> kX86CoreStatusFlags = {
    "CF", "PF", "AF", "ZF", "SF", "OF",
};

/// Canonical group aliases referring to the full x86/x86-64 status-flags register.
inline constexpr std::array<const char*, 3> kX86FlagsGroupNames = {
    "RFLAGS",
    "EFLAGS",
    "FLAGS",
};

/// Status flags lifted as canonical allocas in LLVMLifter (core status flags plus direction flag DF).
inline constexpr std::array<const char*, 7> kX86LiftedFlags = {
    "CF", "PF", "AF", "ZF", "SF", "OF", "DF",
};

/// All individual EFLAGS/RFLAGS bit registers modeled in SLEIGH x86 / x86-64 register space.
inline constexpr std::array<const char*, 14> kX86AllFlagNames = {
    "CF", "PF", "AF", "ZF", "SF", "TF", "IF", "DF", "OF", "NT", "AC", "VIF", "VIP", "ID",
};

inline constexpr bool is_x86_core_status_flag(std::string_view name) {
  for (const char* fl : kX86CoreStatusFlags) {
    if (name == fl) return true;
  }
  return false;
}

inline constexpr bool is_x86_core_status_flag_offset(uint64_t off) {
  return off == X86FlagOffsets::kCF || off == X86FlagOffsets::kPF || off == X86FlagOffsets::kAF ||
         off == X86FlagOffsets::kZF || off == X86FlagOffsets::kSF || off == X86FlagOffsets::kOF;
}

inline constexpr bool is_x86_flag_offset(uint64_t off) {
  return is_x86_core_status_flag_offset(off) || off == X86FlagOffsets::kDF;
}

/// Canonical SLEIGH register-space base & stride for AVX/SSE/AVX-512 vector & x87 FPU registers.
struct X86SimdLayout {
  static constexpr uint64_t kMmxBase = 0x1100;
  static constexpr uint64_t kMmxStride = 0x10;
  static constexpr uint64_t kYmmBase = 0x1200;
  static constexpr uint64_t kYmmStride = 0x40;
  static constexpr uint32_t kMaxX86VecRegs = 8;
  static constexpr uint32_t kMaxYmmRegs = 16;
  static constexpr uint32_t kMaxZmmRegs = 32;
  static constexpr uint32_t kXmmWidthBytes = 16;
  static constexpr uint32_t kYmmWidthBytes = 32;
  static constexpr uint32_t kZmmWidthBytes = 64;
  static constexpr uint32_t kX87RegCount = 8;
  static constexpr uint32_t kX87WidthBytes = 10;
  static constexpr uint32_t kX64VolatileVecCount = 6;
  static constexpr uint32_t kX86VolatileVecCount = 8;

  static constexpr uint32_t max_vec_regs(Arch arch) { return (arch == Arch::X86_64) ? kMaxZmmRegs : kMaxX86VecRegs; }
  static constexpr uint32_t volatile_vec_count(Arch arch) {
    return (arch == Arch::X86_64) ? kX64VolatileVecCount : kX86VolatileVecCount;
  }
};

inline constexpr std::array<const char*, 8> kX87StackRegs = {
    "ST0", "ST1", "ST2", "ST3", "ST4", "ST5", "ST6", "ST7",
};

inline constexpr uint32_t next_clobber_chunk_size(uint32_t remaining) {
  if (remaining >= 16) return 16;
  if (remaining >= 8) return 8;
  if (remaining >= 4) return 4;
  if (remaining >= 2) return 2;
  return 1;
}

}  // namespace karyo
