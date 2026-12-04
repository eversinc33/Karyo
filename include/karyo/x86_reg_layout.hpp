#pragma once

#include <karyo/types.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <string_view>

namespace karyo {

/// Canonical x86 / x86-64 architectural register layout shared across LLVMLifter,
/// ConcolicExplorer, Z3Engine, and func_summary.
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

inline constexpr const char* sp_reg_name(Arch arch) {
  return (arch == Arch::X86_64) ? "RSP" : "ESP";
}
inline constexpr const char* ip_reg_name(Arch arch) {
  return (arch == Arch::X86_64) ? "RIP" : "EIP";
}
inline constexpr const char* ret_reg_name(Arch arch) {
  return (arch == Arch::X86_64) ? "RAX" : "EAX";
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

  static constexpr uint32_t max_vec_regs(Arch arch) { return (arch == Arch::X86_64) ? kMaxZmmRegs : kMaxX86VecRegs; }
};

}  // namespace karyo
