#pragma once

#include <karyo/types.hpp>

#include <array>
#include <cstdint>
#include <string_view>

namespace karyo {

/// Canonical x86 / x86-64 architectural register layout shared across LLVMLifter and ConcolicExplorer.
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

/// Canonical SLEIGH register-space base & stride for AVX/SSE/AVX-512 vector & x87 FPU registers.
struct X86SimdLayout {
  static constexpr uint64_t kYmmBase = 0x1200;
  static constexpr uint64_t kYmmStride = 0x20;
  static constexpr uint32_t kMaxYmmRegs = 16;
  static constexpr uint32_t kMaxZmmRegs = 32;
  static constexpr uint32_t kXmmWidthBytes = 16;
  static constexpr uint32_t kYmmWidthBytes = 32;
  static constexpr uint32_t kZmmWidthBytes = 64;
  static constexpr uint32_t kX87RegCount = 8;
  static constexpr uint32_t kX87WidthBytes = 10;
};

inline constexpr bool is_x86_flag_offset(uint64_t off) {
  return off == X86FlagOffsets::kCF || off == X86FlagOffsets::kPF || off == X86FlagOffsets::kAF ||
         off == X86FlagOffsets::kZF || off == X86FlagOffsets::kSF || off == X86FlagOffsets::kDF ||
         off == X86FlagOffsets::kOF;
}

}  // namespace karyo
