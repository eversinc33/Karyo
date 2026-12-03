#include <karyo/disasm.hpp>
#include <karyo/emulator.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/pe_patcher.hpp>

#include <Zydis/Zydis.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

using namespace karyo;

// Build a minimal valid PE64 image with one .text section at RVA 0x1000 (file offset 0x200, size 0x1000).
std::vector<uint8_t> build_pe64_template() {
  constexpr uint32_t kTextRawOff = 0x200;
  constexpr uint32_t kTextSize = 0x1000;
  std::vector<uint8_t> pe(kTextRawOff + kTextSize, 0);

  auto wr16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto wr32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };
  auto wr64 = [&](size_t off, uint64_t v) { std::memcpy(pe.data() + off, &v, 8); };

  // DOS header
  pe[0] = 'M';
  pe[1] = 'Z';
  wr32(0x3C, 0x80);  // e_lfanew

  // PE signature + COFF header at 0x80
  size_t off = 0x80;
  pe[off + 0] = 'P';
  pe[off + 1] = 'E';
  wr16(off + 4, 0x8664);   // Machine = AMD64
  wr16(off + 6, 1);        // NumberOfSections
  wr16(off + 20, 0xF0);    // SizeOfOptionalHeader
  wr16(off + 22, 0x0022);  // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

  // Optional header (PE32+) at 0x98
  size_t opt = off + 24;
  wr16(opt + 0, 0x020B);           // Magic PE32+
  wr32(opt + 4, kTextSize);        // SizeOfCode
  wr32(opt + 16, 0x1000);          // AddressOfEntryPoint
  wr32(opt + 20, 0x1000);          // BaseOfCode
  wr64(opt + 24, 0x140000000ULL);  // ImageBase
  wr32(opt + 32, 0x1000);          // SectionAlignment
  wr32(opt + 36, 0x200);           // FileAlignment
  wr16(opt + 40, 6);               // MajorOSVersion
  wr16(opt + 48, 6);               // MajorSubsystemVersion
  wr32(opt + 56, 0x2000);          // SizeOfImage
  wr32(opt + 60, 0x200);           // SizeOfHeaders
  wr16(opt + 68, 3);               // Subsystem = CONSOLE
  wr64(opt + 72, 0x100000);        // SizeOfStackReserve
  wr64(opt + 80, 0x1000);          // SizeOfStackCommit
  wr64(opt + 88, 0x100000);        // SizeOfHeapReserve
  wr64(opt + 96, 0x1000);          // SizeOfHeapCommit
  wr32(opt + 108, 16);             // NumberOfRvaAndSizes

  // Section header ".text" at opt + 0xF0
  size_t sh = opt + 0xF0;
  std::memcpy(pe.data() + sh, ".text", 5);
  wr32(sh + 8, kTextSize);     // VirtualSize
  wr32(sh + 12, 0x1000);       // VirtualAddress
  wr32(sh + 16, kTextSize);    // SizeOfRawData
  wr32(sh + 20, kTextRawOff);  // PointerToRawData
  wr32(sh + 36, 0x60000020);   // CNT_CODE | MEM_EXECUTE | MEM_READ

  std::memset(pe.data() + kTextRawOff, 0xCC, kTextSize);
  return pe;
}

std::vector<uint8_t> build_pe32_template() {
  constexpr uint32_t kTextRawOff = 0x200;
  constexpr uint32_t kTextSize = 0x1000;
  std::vector<uint8_t> pe(kTextRawOff + kTextSize, 0);

  auto wr16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto wr32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };

  pe[0] = 'M';
  pe[1] = 'Z';
  wr32(0x3C, 0x80);

  size_t off = 0x80;
  pe[off + 0] = 'P';
  pe[off + 1] = 'E';
  wr16(off + 4, 0x014C);   // Machine = I386
  wr16(off + 6, 1);        // NumberOfSections
  wr16(off + 20, 0xE0);    // SizeOfOptionalHeader
  wr16(off + 22, 0x0102);  // EXECUTABLE_IMAGE | 32BIT_MACHINE

  size_t opt = off + 24;
  wr16(opt + 0, 0x010B);        // Magic PE32
  wr32(opt + 4, kTextSize);     // SizeOfCode
  wr32(opt + 16, 0x1000);       // AddressOfEntryPoint
  wr32(opt + 20, 0x1000);       // BaseOfCode
  wr32(opt + 24, 0x2000);       // BaseOfData
  wr32(opt + 28, 0x00400000U);  // ImageBase
  wr32(opt + 32, 0x1000);       // SectionAlignment
  wr32(opt + 36, 0x200);        // FileAlignment
  wr16(opt + 40, 6);
  wr16(opt + 48, 6);
  wr32(opt + 56, 0x2000);  // SizeOfImage
  wr32(opt + 60, 0x200);   // SizeOfHeaders
  wr16(opt + 68, 3);       // Subsystem = CONSOLE
  wr32(opt + 72, 0x100000);
  wr32(opt + 76, 0x1000);
  wr32(opt + 80, 0x100000);
  wr32(opt + 84, 0x1000);
  wr32(opt + 92, 16);  // NumberOfRvaAndSizes

  size_t sh = opt + 0xE0;
  std::memcpy(pe.data() + sh, ".text", 5);
  wr32(sh + 8, kTextSize);
  wr32(sh + 12, 0x1000);
  wr32(sh + 16, kTextSize);
  wr32(sh + 20, kTextRawOff);
  wr32(sh + 36, 0x60000020);

  std::memset(pe.data() + kTextRawOff, 0xCC, kTextSize);
  return pe;
}

std::vector<uint8_t> stamp_code(const std::vector<uint8_t>& tmpl, const std::vector<uint8_t>& code) {
  std::vector<uint8_t> pe = tmpl;
  if (code.size() > 0xE00) return pe;
  std::memcpy(pe.data() + 0x200, code.data(), code.size());
  return pe;
}

struct EncodedInsn {
  std::vector<uint8_t> bytes;
  bool defines_all_arith_flags = false;
  bool is_branch = false;  // If true, shrinking keeps it intact or removes with its target
};

std::optional<std::vector<uint8_t>> encode_req(const ZydisEncoderRequest& req) {
  uint8_t buf[16]{};
  ZyanUSize len = sizeof(buf);
  if (!ZYAN_SUCCESS(ZydisEncoderEncodeInstruction(&req, buf, &len))) {
    return std::nullopt;
  }
  return std::vector<uint8_t>(buf, buf + len);
}

struct GeneratedFunc {
  bool has_stack_frame = false;
  std::vector<EncodedInsn> body;
  std::vector<uint8_t> assemble(Arch arch) const {
    std::vector<uint8_t> out;
    // Initialize volatile regs deterministically from inputs so no uninitialized reg noise exists:
    // On x64: rcx, rdx, r8, r9 are live args; initialize rax=rcx, r10=rdx^r8, r11=r9+1.
    // On x86: load args from [esp+4], [esp+8], [esp+12] into eax, ecx, edx.
    if (arch == Arch::X86_64) {
      if (has_stack_frame) {
        // sub rsp, 0x40; zero-init the 64-byte frame with rcx/rdx/r8/r9 so no uninit stack reads
        // 48 83 EC 40
        out.insert(out.end(), {0x48, 0x83, 0xEC, 0x40});
        // mov [rsp+0x00], rcx; mov [rsp+0x08], rdx; mov [rsp+0x10], r8; mov [rsp+0x18], r9
        // mov [rsp+0x20], rcx; mov [rsp+0x28], rdx; mov [rsp+0x30], r8; mov [rsp+0x38], r9
        out.insert(out.end(), {0x48, 0x89, 0x0C, 0x24, 0x48, 0x89, 0x54, 0x24, 0x08, 0x4C, 0x89, 0x44, 0x24,
                               0x10, 0x4C, 0x89, 0x4C, 0x24, 0x18, 0x48, 0x89, 0x4C, 0x24, 0x20, 0x48, 0x89,
                               0x54, 0x24, 0x28, 0x4C, 0x89, 0x44, 0x24, 0x30, 0x4C, 0x89, 0x4C, 0x24, 0x38});
      }
      // mov rax, rcx; mov r10, rdx; mov r11, r8; cmp rcx, rdx (defines all flags!)
      out.insert(out.end(), {0x48, 0x89, 0xC8, 0x49, 0x89, 0xD2, 0x4D, 0x89, 0xC3, 0x48, 0x39, 0xD1});
    } else {
      // mov eax, [esp+4]; mov ecx, [esp+8]; mov edx, [esp+12]; cmp eax, ecx
      out.insert(out.end(), {0x8B, 0x44, 0x24, 0x04, 0x8B, 0x4C, 0x24, 0x08, 0x8B, 0x54, 0x24, 0x0C, 0x39, 0xC8});
      if (has_stack_frame) {
        // sub esp, 0x20; store eax/ecx/edx into scratch slots
        out.insert(out.end(), {0x83, 0xEC, 0x20, 0x89, 0x04, 0x24, 0x89, 0x4C, 0x24, 0x04, 0x89, 0x54,
                               0x24, 0x08, 0x89, 0x44, 0x24, 0x0C, 0x89, 0x4C, 0x24, 0x10, 0x89, 0x54,
                               0x24, 0x14, 0x89, 0x44, 0x24, 0x18, 0x89, 0x4C, 0x24, 0x1C});
      }
    }

    for (const auto& ins : body) {
      out.insert(out.end(), ins.bytes.begin(), ins.bytes.end());
    }

    // Mix all volatile regs into RAX/EAX at the end so bugs in ANY register become observable!
    if (arch == Arch::X86_64) {
      // xor rax, rcx; add rax, rdx; xor rax, r8; add rax, r9; xor rax, r10; add rax, r11
      out.insert(out.end(), {0x48, 0x31, 0xC8, 0x48, 0x01, 0xD0, 0x4C, 0x31, 0xC0, 0x4C, 0x01, 0xC8, 0x4C, 0x31, 0xD0,
                             0x4C, 0x01, 0xD8});
      if (has_stack_frame) {
        // xor rax, [rsp+0x00]; add rax, [rsp+0x10]; add rsp, 0x40
        out.insert(out.end(), {0x48, 0x33, 0x04, 0x24, 0x48, 0x03, 0x44, 0x24, 0x10, 0x48, 0x83, 0xC4, 0x40});
      }
    } else {
      // xor eax, ecx; add eax, edx
      out.insert(out.end(), {0x31, 0xC8, 0x01, 0xD0});
      if (has_stack_frame) {
        // xor eax, [esp+0x00]; add eax, [esp+0x08]; add esp, 0x20
        out.insert(out.end(), {0x33, 0x04, 0x24, 0x03, 0x44, 0x24, 0x08, 0x83, 0xC4, 0x20});
      }
    }
    out.push_back(0xC3);  // ret
    return out;
  }
};

GeneratedFunc generate_random_func(Arch arch, std::mt19937_64& rng, size_t min_insns, size_t max_insns) {
  GeneratedFunc gf;
  gf.has_stack_frame = (rng() % 3) != 0;  // 2/3 of functions use scratch stack memory

  static constexpr ZydisRegister kRegs64[] = {ZYDIS_REGISTER_RAX, ZYDIS_REGISTER_RCX, ZYDIS_REGISTER_RDX,
                                              ZYDIS_REGISTER_R8,  ZYDIS_REGISTER_R9,  ZYDIS_REGISTER_R10,
                                              ZYDIS_REGISTER_R11};
  static constexpr ZydisRegister kRegs32_64[] = {ZYDIS_REGISTER_EAX, ZYDIS_REGISTER_ECX, ZYDIS_REGISTER_EDX,
                                                 ZYDIS_REGISTER_R8D, ZYDIS_REGISTER_R9D, ZYDIS_REGISTER_R10D,
                                                 ZYDIS_REGISTER_R11D};
  static constexpr ZydisRegister kRegs16_64[] = {ZYDIS_REGISTER_AX,  ZYDIS_REGISTER_CX,  ZYDIS_REGISTER_DX,
                                                 ZYDIS_REGISTER_R8W, ZYDIS_REGISTER_R9W, ZYDIS_REGISTER_R10W,
                                                 ZYDIS_REGISTER_R11W};
  static constexpr ZydisRegister kRegs8_64[] = {ZYDIS_REGISTER_AL,  ZYDIS_REGISTER_CL,  ZYDIS_REGISTER_DL,
                                                ZYDIS_REGISTER_R8B, ZYDIS_REGISTER_R9B, ZYDIS_REGISTER_R10B,
                                                ZYDIS_REGISTER_R11B};
  static constexpr ZydisRegister kHighRegs8[] = {ZYDIS_REGISTER_AH, ZYDIS_REGISTER_CH, ZYDIS_REGISTER_DH};

  static constexpr ZydisRegister kRegs32_32[] = {ZYDIS_REGISTER_EAX, ZYDIS_REGISTER_ECX, ZYDIS_REGISTER_EDX};
  static constexpr ZydisRegister kRegs16_32[] = {ZYDIS_REGISTER_AX, ZYDIS_REGISTER_CX, ZYDIS_REGISTER_DX};
  static constexpr ZydisRegister kRegs8_32[] = {ZYDIS_REGISTER_AL, ZYDIS_REGISTER_CL, ZYDIS_REGISTER_DL};

  auto pick_reg = [&](unsigned width) -> ZydisRegister {
    if (arch == Arch::X86_64) {
      if (width == 64) return kRegs64[rng() % 7];
      if (width == 32) return kRegs32_64[rng() % 7];
      if (width == 16) return kRegs16_64[rng() % 7];
      if ((rng() % 4) == 0) return kHighRegs8[rng() % 3];
      return kRegs8_64[rng() % 7];
    } else {
      if (width == 32) return kRegs32_32[rng() % 3];
      if (width == 16) return kRegs16_32[rng() % 3];
      if ((rng() % 3) == 0) return kHighRegs8[rng() % 3];
      return kRegs8_32[rng() % 3];
    }
  };

  auto pick_width = [&]() -> unsigned {
    static constexpr unsigned kW64[] = {8, 16, 32, 64, 64, 32};
    static constexpr unsigned kW32[] = {8, 16, 32, 32};
    return (arch == Arch::X86_64) ? kW64[rng() % 6] : kW32[rng() % 4];
  };

  auto pick_imm = [&](unsigned width) -> int64_t {
    static constexpr int64_t kEdge[] = {0, 1, -1, 2, 7, 8, 15, 16, 31, 32, 63, 64, 127, -128, 0xFF, 0x7FFF, 0x12345678};
    if ((rng() % 2) == 0) return kEdge[rng() % (sizeof(kEdge) / sizeof(kEdge[0]))];
    int64_t v = static_cast<int64_t>(rng());
    if (width == 8) return static_cast<int8_t>(v);
    if (width == 16) return static_cast<int16_t>(v);
    return static_cast<int32_t>(v);
  };

  const ZydisMachineMode mode = (arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
  const size_t n = min_insns + (rng() % (max_insns - min_insns + 1));

  // Track whether all standard arithmetic flags (CF, PF, ZF, SF, OF) are well-defined
  // so we never trigger false positives on x86 undefined-flag corner cases.
  bool flags_valid = true;

  for (size_t i = 0; i < n; ++i) {
    ZydisEncoderRequest req{};
    req.machine_mode = mode;

    unsigned kind = static_cast<unsigned>(rng() % 100);
    bool defines_all = false;
    bool clobbers_undef_flags = false;

    if (kind < 24) {
      // Binary ALU reg, reg
      static constexpr ZydisMnemonic kOps[] = {
          ZYDIS_MNEMONIC_ADD, ZYDIS_MNEMONIC_SUB,  ZYDIS_MNEMONIC_AND, ZYDIS_MNEMONIC_OR,  ZYDIS_MNEMONIC_XOR,
          ZYDIS_MNEMONIC_CMP, ZYDIS_MNEMONIC_TEST, ZYDIS_MNEMONIC_MOV, ZYDIS_MNEMONIC_ADC, ZYDIS_MNEMONIC_SBB};
      unsigned w = pick_width();
      ZydisMnemonic m = kOps[rng() % (flags_valid ? 10 : 8)];
      req.mnemonic = m;
      req.operand_count = 2;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = pick_reg(w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = pick_reg(w);
      // Avoid encoding AH/CH/DH with REX-prefixed r8b..r11b (invalid in x86-64)
      if (m != ZYDIS_MNEMONIC_MOV) defines_all = true;
    } else if (kind < 38) {
      // Binary ALU reg, imm
      static constexpr ZydisMnemonic kOps[] = {ZYDIS_MNEMONIC_ADD,  ZYDIS_MNEMONIC_SUB, ZYDIS_MNEMONIC_AND,
                                               ZYDIS_MNEMONIC_OR,   ZYDIS_MNEMONIC_XOR, ZYDIS_MNEMONIC_CMP,
                                               ZYDIS_MNEMONIC_TEST, ZYDIS_MNEMONIC_MOV};
      unsigned w = pick_width();
      ZydisMnemonic m = kOps[rng() % 8];
      req.mnemonic = m;
      req.operand_count = 2;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = pick_reg(w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
      req.operands[1].imm.s = pick_imm(w);
      if (m != ZYDIS_MNEMONIC_MOV) defines_all = true;
    } else if (kind < 54) {
      // Shifts & rotates (imm8 or CL)
      static constexpr ZydisMnemonic kOps[] = {ZYDIS_MNEMONIC_SHL, ZYDIS_MNEMONIC_SHR, ZYDIS_MNEMONIC_SAR,
                                               ZYDIS_MNEMONIC_ROL, ZYDIS_MNEMONIC_ROR};
      unsigned w = pick_width();
      req.mnemonic = kOps[rng() % 5];
      req.operand_count = 2;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = pick_reg(w);
      if ((rng() % 2) == 0) {
        req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[1].reg.value = ZYDIS_REGISTER_CL;
      } else {
        req.operands[1].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
        static constexpr int64_t kShiftImms[] = {0, 1, 2, 7, 8, 15, 16, 31, 32, 63, 64};
        req.operands[1].imm.u = static_cast<uint64_t>(kShiftImms[rng() % 11]);
      }
      clobbers_undef_flags = true;
    } else if (kind < 64) {
      // Unary ops: NEG, NOT, INC, DEC, BSWAP
      static constexpr ZydisMnemonic kOps[] = {ZYDIS_MNEMONIC_NEG, ZYDIS_MNEMONIC_NOT, ZYDIS_MNEMONIC_INC,
                                               ZYDIS_MNEMONIC_DEC, ZYDIS_MNEMONIC_BSWAP};
      ZydisMnemonic m = kOps[rng() % 5];
      unsigned w = (m == ZYDIS_MNEMONIC_BSWAP) ? ((arch == Arch::X86_64 && (rng() % 2)) ? 64 : 32) : pick_width();
      req.mnemonic = m;
      req.operand_count = 1;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = pick_reg(w);
      if (m == ZYDIS_MNEMONIC_NEG) defines_all = true;
    } else if (kind < 72) {
      // IMUL (2-op or 3-op) / MUL / SHLD / SHRD
      unsigned sub = static_cast<unsigned>(rng() % 4);
      unsigned w = (arch == Arch::X86_64 && (rng() % 2)) ? 64 : 32;
      if (sub == 0) {
        req.mnemonic = ZYDIS_MNEMONIC_IMUL;
        req.operand_count = 2;
        req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[0].reg.value = pick_reg(w);
        req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[1].reg.value = pick_reg(w);
      } else if (sub == 1) {
        req.mnemonic = ZYDIS_MNEMONIC_IMUL;
        req.operand_count = 3;
        req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[0].reg.value = pick_reg(w);
        req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[1].reg.value = pick_reg(w);
        req.operands[2].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
        req.operands[2].imm.s = pick_imm(32);
      } else if (sub == 2) {
        req.mnemonic = ZYDIS_MNEMONIC_MUL;
        req.operand_count = 1;
        req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[0].reg.value = pick_reg(w);
      } else {
        req.mnemonic = (rng() % 2) ? ZYDIS_MNEMONIC_SHLD : ZYDIS_MNEMONIC_SHRD;
        req.operand_count = 3;
        req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[0].reg.value = pick_reg(w);
        req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[1].reg.value = pick_reg(w);
        if (rng() % 2) {
          req.operands[2].type = ZYDIS_OPERAND_TYPE_REGISTER;
          req.operands[2].reg.value = ZYDIS_REGISTER_CL;
        } else {
          req.operands[2].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
          req.operands[2].imm.u = rng() % 65;
        }
      }
      clobbers_undef_flags = true;
    } else if (kind < 82) {
      // CMOVcc / SETcc (only when flags_valid so no undefined-flag noise!)
      if (!flags_valid) {
        // Emit a CMP first to make flags valid
        unsigned w = (arch == Arch::X86_64) ? 64 : 32;
        req.mnemonic = ZYDIS_MNEMONIC_CMP;
        req.operand_count = 2;
        req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[0].reg.value = pick_reg(w);
        req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[1].reg.value = pick_reg(w);
        defines_all = true;
      } else if ((rng() % 2) == 0) {
        static constexpr ZydisMnemonic kCmov[] = {
            ZYDIS_MNEMONIC_CMOVZ,  ZYDIS_MNEMONIC_CMOVNZ,  ZYDIS_MNEMONIC_CMOVB, ZYDIS_MNEMONIC_CMOVNB,
            ZYDIS_MNEMONIC_CMOVBE, ZYDIS_MNEMONIC_CMOVNBE, ZYDIS_MNEMONIC_CMOVL, ZYDIS_MNEMONIC_CMOVNL,
            ZYDIS_MNEMONIC_CMOVLE, ZYDIS_MNEMONIC_CMOVNLE, ZYDIS_MNEMONIC_CMOVS, ZYDIS_MNEMONIC_CMOVNS,
            ZYDIS_MNEMONIC_CMOVO,  ZYDIS_MNEMONIC_CMOVNO,  ZYDIS_MNEMONIC_CMOVP, ZYDIS_MNEMONIC_CMOVNP};
        unsigned w = (arch == Arch::X86_64 && (rng() % 2)) ? 64 : ((rng() % 3 == 0) ? 16 : 32);
        req.mnemonic = kCmov[rng() % 16];
        req.operand_count = 2;
        req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[0].reg.value = pick_reg(w);
        req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[1].reg.value = pick_reg(w);
      } else {
        static constexpr ZydisMnemonic kSet[] = {
            ZYDIS_MNEMONIC_SETZ,  ZYDIS_MNEMONIC_SETNZ,  ZYDIS_MNEMONIC_SETB, ZYDIS_MNEMONIC_SETNB,
            ZYDIS_MNEMONIC_SETBE, ZYDIS_MNEMONIC_SETNBE, ZYDIS_MNEMONIC_SETL, ZYDIS_MNEMONIC_SETNL,
            ZYDIS_MNEMONIC_SETLE, ZYDIS_MNEMONIC_SETNLE, ZYDIS_MNEMONIC_SETS, ZYDIS_MNEMONIC_SETNS,
            ZYDIS_MNEMONIC_SETO,  ZYDIS_MNEMONIC_SETNO,  ZYDIS_MNEMONIC_SETP, ZYDIS_MNEMONIC_SETNP};
        req.mnemonic = kSet[rng() % 16];
        req.operand_count = 1;
        req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[0].reg.value = pick_reg(8);
      }
    } else if (kind < 90) {
      // MOVSX / MOVZX / MOVSXD / XCHG / LEA / CDQE / CDQ / CQO / BT / BTS / BTR / BTC
      unsigned sub = static_cast<unsigned>(rng() % 6);
      if (sub == 0 || sub == 1) {
        req.mnemonic = (sub == 0) ? ZYDIS_MNEMONIC_MOVSX : ZYDIS_MNEMONIC_MOVZX;
        unsigned dst_w = (arch == Arch::X86_64 && (rng() % 2)) ? 64 : 32;
        unsigned src_w = (rng() % 2) ? 8 : 16;
        req.operand_count = 2;
        req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[0].reg.value = pick_reg(dst_w);
        req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[1].reg.value = pick_reg(src_w);
      } else if (sub == 2) {
        unsigned w = pick_width();
        req.mnemonic = ZYDIS_MNEMONIC_XCHG;
        req.operand_count = 2;
        req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[0].reg.value = pick_reg(w);
        req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[1].reg.value = pick_reg(w);
      } else if (sub == 3) {
        unsigned w = (arch == Arch::X86_64 && (rng() % 2)) ? 64 : 32;
        req.mnemonic = ZYDIS_MNEMONIC_LEA;
        req.operand_count = 2;
        req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[0].reg.value = pick_reg(w);
        req.operands[1].type = ZYDIS_OPERAND_TYPE_MEMORY;
        req.operands[1].mem.base = pick_reg(arch == Arch::X86_64 ? 64 : 32);
        if (rng() % 2) {
          req.operands[1].mem.index = pick_reg(arch == Arch::X86_64 ? 64 : 32);
          static constexpr uint8_t kScales[] = {1, 2, 4, 8};
          req.operands[1].mem.scale = kScales[rng() % 4];
        }
        req.operands[1].mem.displacement = pick_imm(32);
      } else if (sub == 4) {
        static constexpr ZydisMnemonic kBt[] = {ZYDIS_MNEMONIC_BT, ZYDIS_MNEMONIC_BTS, ZYDIS_MNEMONIC_BTR,
                                                ZYDIS_MNEMONIC_BTC};
        unsigned w = (arch == Arch::X86_64 && (rng() % 2)) ? 64 : 32;
        req.mnemonic = kBt[rng() % 4];
        req.operand_count = 2;
        req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[0].reg.value = pick_reg(w);
        req.operands[1].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
        req.operands[1].imm.u = rng() % w;
        clobbers_undef_flags = true;
      } else {
        if (arch == Arch::X86_64) {
          static constexpr ZydisMnemonic kCvt[] = {ZYDIS_MNEMONIC_CBW, ZYDIS_MNEMONIC_CWDE, ZYDIS_MNEMONIC_CDQE,
                                                   ZYDIS_MNEMONIC_CDQ, ZYDIS_MNEMONIC_CQO};
          req.mnemonic = kCvt[rng() % 5];
        } else {
          static constexpr ZydisMnemonic kCvt[] = {ZYDIS_MNEMONIC_CBW, ZYDIS_MNEMONIC_CWDE, ZYDIS_MNEMONIC_CDQ};
          req.mnemonic = kCvt[rng() % 3];
        }
        req.operand_count = 0;
      }
    } else if (gf.has_stack_frame) {
      // Scratch stack memory load / store / RMW (including unaligned offsets!)
      unsigned w = pick_width();
      uint16_t byte_w = static_cast<uint16_t>(w / 8);
      int64_t max_off = (arch == Arch::X86_64 ? 0x40 : 0x20) - byte_w;
      int64_t disp = static_cast<int64_t>(rng() % static_cast<uint64_t>(max_off + 1));

      ZydisEncoderOperand mem{};
      mem.type = ZYDIS_OPERAND_TYPE_MEMORY;
      mem.mem.base = (arch == Arch::X86_64) ? ZYDIS_REGISTER_RSP : ZYDIS_REGISTER_ESP;
      mem.mem.displacement = disp;
      mem.mem.size = byte_w;

      ZydisEncoderOperand reg{};
      reg.type = ZYDIS_OPERAND_TYPE_REGISTER;
      reg.reg.value = pick_reg(w);

      static constexpr ZydisMnemonic kMemOps[] = {ZYDIS_MNEMONIC_MOV, ZYDIS_MNEMONIC_ADD, ZYDIS_MNEMONIC_XOR,
                                                  ZYDIS_MNEMONIC_SUB};
      ZydisMnemonic m = kMemOps[rng() % 4];
      req.mnemonic = m;
      req.operand_count = 2;
      if (rng() % 2) {
        req.operands[0] = mem;
        req.operands[1] = reg;
      } else {
        req.operands[0] = reg;
        req.operands[1] = mem;
      }
      if (m != ZYDIS_MNEMONIC_MOV) defines_all = true;
    } else {
      // Fallback: ADD reg, reg
      unsigned w = pick_width();
      req.mnemonic = ZYDIS_MNEMONIC_ADD;
      req.operand_count = 2;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = pick_reg(w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = pick_reg(w);
      defines_all = true;
    }

    if (auto enc = encode_req(req)) {
      gf.body.push_back(EncodedInsn{std::move(*enc), defines_all, false});
      if (defines_all) flags_valid = true;
      if (clobbers_undef_flags) flags_valid = false;
    }
  }
  return gf;
}

std::vector<std::array<uint64_t, 4>> make_input_vectors(std::mt19937_64& rng) {
  std::vector<std::array<uint64_t, 4>> vecs = {
      {0, 0, 0, 0},
      {1, 1, 1, 1},
      {0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, 0x7FFFFFFFFFFFFFFFULL},
      {0x0123456789ABCDEFULL, 0, 0xFEDCBA9876543210ULL, 7},
      {0xDEADBEEFCAFEBABEULL, 8, 0x00000000FFFFFFFFULL, 16},
      {0x8000000000000001ULL, 31, 0x00FF00FF00FF00FFULL, 63},
      {0x5555555555555555ULL, 64, 0xAAAAAAAAAAAAAAAAULL, 0xFF},
  };
  for (int i = 0; i < 4; ++i) {
    vecs.push_back({rng(), rng(), rng(), rng()});
  }
  return vecs;
}

struct EvalOutcome {
  bool ok = true;
  bool skipped = false;
  std::string kind;  // "ir_verify_fail", "lift_exception", "patch_exception", "value_mismatch", "patched_crash"
  std::string detail;
  std::string ir_text;
};

EvalOutcome test_candidate(Arch arch, const std::vector<uint8_t>& pe_tmpl, const std::vector<uint8_t>& code,
                           const std::string& pipeline, const std::vector<std::array<uint64_t, 4>>& inputs,
                           Disassembler& disasm, LLVMLifter& lifter, MicroEmulator& emu) {
  EvalOutcome res;
  const VA entry_va = (arch == Arch::X86_64) ? 0x140001000ULL : 0x00401000ULL;

  std::vector<uint8_t> orig_pe_bytes = stamp_code(pe_tmpl, code);
  auto orig_img = PEImage::load_bytes(orig_pe_bytes, "fuzz_orig.exe");

  // 1. Run original in Unicorn across all inputs
  std::vector<uint64_t> expected_rets;
  expected_rets.reserve(inputs.size());
  for (const auto& args : inputs) {
    EmulationOptions eopts;
    eopts.max_insns = 4096;
    eopts.record_trace = false;
    eopts.stub_iat = false;
    if (arch == Arch::X86_64) {
      eopts.initial_regs["RCX"] = args[0];
      eopts.initial_regs["RDX"] = args[1];
      eopts.initial_regs["R8"] = args[2];
      eopts.initial_regs["R9"] = args[3];
    } else {
      eopts.stack_args = {args[0] & 0xFFFFFFFFULL, args[1] & 0xFFFFFFFFULL, args[2] & 0xFFFFFFFFULL};
    }
    auto er = emu.emulate(*orig_img, entry_va, nullptr, eopts);
    if (!er.halted_cleanly) {
      res.skipped = true;
      return res;
    }
    uint64_t ret_v = (arch == Arch::X86_64) ? er.final_regs["RAX"] : (er.final_regs["EAX"] & 0xFFFFFFFFULL);
    expected_rets.push_back(ret_v);
  }

  // 2. Lift + optimize + verify IR
  std::unique_ptr<LiftedModule> mod;
  try {
    auto cfg = disasm.build_cfg(orig_img->base_overlay(), entry_va, {}, 128);
    LiftOptions lopts;
    lopts.opt_pipeline = pipeline;
    mod = lifter.lift_cfg(cfg, orig_img->base_overlay(), "fuzz_fn", lopts);
  } catch (const std::exception& e) {
    res.ok = false;
    res.kind = "lift_exception";
    res.detail = e.what();
    return res;
  }

  std::string verr;
  if (!mod->verify(&verr)) {
    res.ok = false;
    res.kind = "ir_verify_fail";
    res.detail = verr;
    res.ir_text = mod->to_ir_string();
    return res;
  }

  // 3. Emit COFF + patch in-memory PE
  std::vector<uint8_t> patched_pe_bytes;
  try {
    auto coff = mod->emit_coff_object();
    FunctionPatchSpec spec;
    spec.original_va = entry_va;
    spec.symbol_name = "fuzz_fn";
    spec.coff_object = std::move(coff);
    auto [rep, out_bytes] = PEPatcher::patch_pe_to_memory(orig_pe_bytes, {spec});
    patched_pe_bytes = std::move(out_bytes);
  } catch (const std::exception& e) {
    res.ok = false;
    res.kind = "patch_exception";
    res.detail = e.what();
    res.ir_text = mod->to_ir_string();
    return res;
  }

  auto patched_img = PEImage::load_bytes(patched_pe_bytes, "fuzz_patched.exe");

  // 4. Emulate patched PE on the exact same inputs and compare return value
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& args = inputs[i];
    EmulationOptions eopts;
    eopts.max_insns = 4096;
    eopts.record_trace = false;
    eopts.stub_iat = false;
    if (arch == Arch::X86_64) {
      eopts.initial_regs["RCX"] = args[0];
      eopts.initial_regs["RDX"] = args[1];
      eopts.initial_regs["R8"] = args[2];
      eopts.initial_regs["R9"] = args[3];
    } else {
      eopts.stack_args = {args[0] & 0xFFFFFFFFULL, args[1] & 0xFFFFFFFFULL, args[2] & 0xFFFFFFFFULL};
    }
    auto er = emu.emulate(*patched_img, entry_va, nullptr, eopts);
    if (!er.halted_cleanly) {
      res.ok = false;
      res.kind = "patched_crash";
      res.detail = "Patched execution failed on input #" + std::to_string(i) + ": " + er.error;
      res.ir_text = mod->to_ir_string();
      return res;
    }
    uint64_t got = (arch == Arch::X86_64) ? er.final_regs["RAX"] : (er.final_regs["EAX"] & 0xFFFFFFFFULL);
    if (got != expected_rets[i]) {
      std::ostringstream oss;
      oss << "Mismatch on input #" << i << " (args=0x" << std::hex << args[0] << ", 0x" << args[1] << ", 0x" << args[2]
          << ", 0x" << args[3] << "): expected=0x" << expected_rets[i] << " got=0x" << got;
      res.ok = false;
      res.kind = "value_mismatch";
      res.detail = oss.str();
      res.ir_text = mod->to_ir_string();
      return res;
    }
  }
  return res;
}

// 1-minimal delta-debugging shrinker over gf.body
GeneratedFunc shrink_func(Arch arch, const std::vector<uint8_t>& pe_tmpl, GeneratedFunc gf, const std::string& pipeline,
                          const std::vector<std::array<uint64_t, 4>>& inputs, Disassembler& disasm, LLVMLifter& lifter,
                          MicroEmulator& emu, const std::string& target_kind) {
  bool progress = true;
  while (progress && gf.body.size() > 1) {
    progress = false;
    for (size_t i = 0; i < gf.body.size(); ++i) {
      GeneratedFunc cand = gf;
      cand.body.erase(cand.body.begin() + static_cast<ptrdiff_t>(i));
      auto ev = test_candidate(arch, pe_tmpl, cand.assemble(arch), pipeline, inputs, disasm, lifter, emu);
      if (!ev.ok && ev.kind == target_kind) {
        gf = std::move(cand);
        progress = true;
        break;
      }
    }
  }
  if (gf.has_stack_frame) {
    GeneratedFunc cand = gf;
    cand.has_stack_frame = false;
    auto ev = test_candidate(arch, pe_tmpl, cand.assemble(arch), pipeline, inputs, disasm, lifter, emu);
    if (!ev.ok && ev.kind == target_kind) {
      gf = std::move(cand);
    }
  }
  return gf;
}

std::string disasm_bytes_str(Disassembler& disasm, const std::vector<uint8_t>& code, VA base_va) {
  OverlayMap ov;
  ov.add_region(base_va, code, MemoryMutability::Constant, "fuzz");
  auto insns = disasm.disassemble_range(ov, base_va, 256);
  std::ostringstream oss;
  for (const auto& ii : insns) {
    oss << "  0x" << std::hex << ii.va << ": " << ii.text << "\n";
  }
  return oss.str();
}

std::string hex_str(const std::vector<uint8_t>& bytes) {
  std::ostringstream oss;
  oss << std::hex << std::setfill('0');
  for (size_t i = 0; i < bytes.size(); ++i) {
    if (i > 0) oss << ' ';
    oss << std::setw(2) << static_cast<unsigned>(bytes[i]);
  }
  return oss.str();
}

}  // namespace

int main(int argc, char** argv) {
  Arch arch = Arch::X86_64;
  uint64_t duration_sec = 60;
  size_t jobs = std::max<size_t>(1, std::min<size_t>(4, std::thread::hardware_concurrency()));
  uint64_t base_seed = 0x5EED123456789ABCULL;
  std::string out_dir = "fuzz_crashes";
  std::string fixed_pipeline;
  size_t min_insns = 4;
  size_t max_insns = 20;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--arch" && i + 1 < argc) {
      std::string v = argv[++i];
      arch = (v == "x86" || v == "x86_32" || v == "i386") ? Arch::X86 : Arch::X86_64;
    } else if (a == "--duration" && i + 1 < argc) {
      duration_sec = std::stoull(argv[++i]);
    } else if (a == "--jobs" && i + 1 < argc) {
      jobs = std::stoull(argv[++i]);
    } else if (a == "--seed" && i + 1 < argc) {
      base_seed = std::stoull(argv[++i]);
    } else if (a == "--out-dir" && i + 1 < argc) {
      out_dir = argv[++i];
    } else if (a == "--pipeline" && i + 1 < argc) {
      fixed_pipeline = argv[++i];
    } else if (a == "--min-insns" && i + 1 < argc) {
      min_insns = std::stoull(argv[++i]);
    } else if (a == "--max-insns" && i + 1 < argc) {
      max_insns = std::stoull(argv[++i]);
    } else if (a == "-h" || a == "--help") {
      std::cout << "Usage: karyo-fuzzer [--arch x86_64|x86] [--duration SEC] [--jobs N] [--seed SEED]\n"
                << "                    [--pipeline STR] [--out-dir DIR] [--min-insns N] [--max-insns N]\n";
      return 0;
    }
  }

  std::filesystem::create_directories(out_dir);
  const std::vector<uint8_t> pe_tmpl = (arch == Arch::X86_64) ? build_pe64_template() : build_pe32_template();
  const VA entry_va = (arch == Arch::X86_64) ? 0x140001000ULL : 0x00401000ULL;

  const std::vector<std::string> pipelines = fixed_pipeline.empty()
                                                 ? std::vector<std::string>{
                                                       "mem2reg,instcombine,dce",
                                                       "mem2reg,instcombine,mba_simplify,dce",
                                                       "stack_promote,mem2reg,partial_reg_cleanup,instcombine,mba_simplify,dce",
                                                   }
                                                 : std::vector<std::string>{fixed_pipeline};

  std::cout << "[karyo-fuzzer] arch=" << arch_name(arch) << " duration=" << duration_sec << "s jobs=" << jobs
            << " seed=0x" << std::hex << base_seed << std::dec << " out=" << out_dir << std::endl;

  std::atomic<uint64_t> total_tested{0};
  std::atomic<uint64_t> total_skipped{0};
  std::atomic<uint64_t> total_bugs{0};
  std::atomic<uint64_t> unique_bugs{0};
  std::atomic<bool> stop{false};

  std::mutex report_mu;
  std::unordered_set<std::string> seen_signatures;

  auto t_start = std::chrono::steady_clock::now();
  auto deadline = t_start + std::chrono::seconds(duration_sec);

  std::vector<std::thread> workers;
  workers.reserve(jobs);
  for (size_t tid = 0; tid < jobs; ++tid) {
    workers.emplace_back([&, tid]() {
      Disassembler disasm(arch);
      LLVMLifter lifter(arch);
      MicroEmulator emu(arch);
      std::mt19937_64 rng(base_seed ^ (0x9E3779B97F4A7C15ULL * (tid + 1)));

      while (!stop.load(std::memory_order_relaxed)) {
        if (std::chrono::steady_clock::now() >= deadline) break;

        uint64_t iter_seed = rng();
        std::mt19937_64 case_rng(iter_seed);
        auto gf = generate_random_func(arch, case_rng, min_insns, max_insns);
        auto inputs = make_input_vectors(case_rng);
        const std::string& pipe = pipelines[case_rng() % pipelines.size()];
        auto code = gf.assemble(arch);

        auto ev = test_candidate(arch, pe_tmpl, code, pipe, inputs, disasm, lifter, emu);
        if (ev.skipped) {
          total_skipped.fetch_add(1, std::memory_order_relaxed);
          continue;
        }
        total_tested.fetch_add(1, std::memory_order_relaxed);

        if (!ev.ok) {
          total_bugs.fetch_add(1, std::memory_order_relaxed);
          // Shrink to minimal failing instruction sequence
          auto min_gf = shrink_func(arch, pe_tmpl, std::move(gf), pipe, inputs, disasm, lifter, emu, ev.kind);
          auto min_code = min_gf.assemble(arch);
          auto min_ev = test_candidate(arch, pe_tmpl, min_code, pipe, inputs, disasm, lifter, emu);

          // Deduplicate by (kind + minimized body mnemonics)
          std::ostringstream sig_ss;
          sig_ss << min_ev.kind << ":";
          for (const auto& ins : min_gf.body) {
            OverlayMap tmp_ov;
            tmp_ov.add_region(entry_va, ins.bytes, MemoryMutability::Constant, "s");
            auto d = disasm.decode_one(tmp_ov, entry_va);
            sig_ss << (d ? d->mnemonic : "?") << ";";
          }
          std::string sig = sig_ss.str();

          std::lock_guard<std::mutex> lk(report_mu);
          if (seen_signatures.insert(sig).second) {
            uint64_t bug_id = unique_bugs.fetch_add(1, std::memory_order_relaxed) + 1;
            std::ostringstream fname;
            fname << out_dir << "/bug_" << std::setw(4) << std::setfill('0') << bug_id << "_" << min_ev.kind << ".txt";
            std::ofstream ofs(fname.str());
            ofs << "Bug #" << bug_id << " (" << min_ev.kind << ")\n"
                << "Arch: " << arch_name(arch) << "\n"
                << "Pipeline: " << pipe << "\n"
                << "Case Seed: 0x" << std::hex << iter_seed << std::dec << "\n"
                << "Signature: " << sig << "\n"
                << "Detail: " << min_ev.detail << "\n\n"
                << "Minimized Body (" << min_gf.body.size() << " insns, stack_frame=" << min_gf.has_stack_frame
                << "):\n";
            for (const auto& ins : min_gf.body) {
              ofs << disasm_bytes_str(disasm, ins.bytes, entry_va);
            }
            ofs << "\nFull Function Hex (" << min_code.size() << " bytes):\n"
                << hex_str(min_code) << "\n\n"
                << "Full Disassembly:\n"
                << disasm_bytes_str(disasm, min_code, entry_va) << "\n"
                << "Lifted IR:\n"
                << min_ev.ir_text << "\n";
            std::cout << "[BUG #" << bug_id << "] " << min_ev.kind << " | sig=" << sig << " | saved -> " << fname.str()
                      << std::endl;
          }
        }
      }
    });
  }

  // Periodic status reporter
  while (std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::seconds(10));
    auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t_start).count();
    uint64_t tested = total_tested.load(std::memory_order_relaxed);
    double rate = elapsed > 0 ? static_cast<double>(tested) / static_cast<double>(elapsed) : 0.0;
    std::cout << "[status] elapsed=" << elapsed << "s tested=" << tested << " (" << std::fixed << std::setprecision(1)
              << rate << "/s)"
              << " skipped=" << total_skipped.load(std::memory_order_relaxed)
              << " bugs=" << total_bugs.load(std::memory_order_relaxed)
              << " unique=" << unique_bugs.load(std::memory_order_relaxed) << std::endl;
  }
  stop.store(true, std::memory_order_relaxed);
  for (auto& t : workers)
    t.join();

  auto total_elapsed =
      std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t_start).count();
  std::cout << "[karyo-fuzzer] DONE elapsed=" << total_elapsed << "s tested=" << total_tested.load()
            << " skipped=" << total_skipped.load() << " bugs=" << total_bugs.load() << " unique=" << unique_bugs.load()
            << std::endl;
  return 0;
}
