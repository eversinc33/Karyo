#include <karyo/concolic_explorer.hpp>
#include <karyo/disasm.hpp>
#include <karyo/emulator.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/pe_patcher.hpp>
#include <karyo/smt_engine.hpp>

#include <Zydis/Zydis.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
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

std::vector<uint8_t> build_pe64_template() {
  constexpr uint32_t kTextRawOff = 0x200;
  constexpr uint32_t kTextSize = 0x1000;
  constexpr uint32_t kRdataRawOff = kTextRawOff + kTextSize;
  constexpr uint32_t kRdataSize = 0x200;
  constexpr uint32_t kDataRawOff = kRdataRawOff + kRdataSize;
  constexpr uint32_t kDataSize = 0x200;
  std::vector<uint8_t> pe(kDataRawOff + kDataSize, 0);

  auto wr16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto wr32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };
  auto wr64 = [&](size_t off, uint64_t v) { std::memcpy(pe.data() + off, &v, 8); };

  pe[0] = 'M';
  pe[1] = 'Z';
  wr32(0x3C, 0x80);

  size_t off = 0x80;
  pe[off + 0] = 'P';
  pe[off + 1] = 'E';
  wr16(off + 4, 0x8664);  // AMD64
  wr16(off + 6, 3);       // .text + .rdata + .data
  wr16(off + 20, 0xF0);
  wr16(off + 22, 0x0022);

  size_t opt = off + 24;
  wr16(opt + 0, 0x020B);
  wr32(opt + 4, kTextSize);
  wr32(opt + 16, 0x1000);
  wr32(opt + 20, 0x1000);
  wr64(opt + 24, 0x140000000ULL);
  wr32(opt + 32, 0x1000);
  wr32(opt + 36, 0x200);
  wr16(opt + 40, 6);
  wr16(opt + 48, 6);
  wr32(opt + 56, 0x4000);
  wr32(opt + 60, 0x200);
  wr16(opt + 68, 3);
  wr64(opt + 72, 0x100000);
  wr64(opt + 80, 0x1000);
  wr64(opt + 88, 0x100000);
  wr64(opt + 96, 0x1000);
  wr32(opt + 108, 16);

  size_t sh = opt + 0xF0;
  std::memcpy(pe.data() + sh, ".text", 5);
  wr32(sh + 8, kTextSize);
  wr32(sh + 12, 0x1000);
  wr32(sh + 16, kTextSize);
  wr32(sh + 20, kTextRawOff);
  wr32(sh + 36, 0x60000020);

  size_t sh2 = sh + 40;
  std::memcpy(pe.data() + sh2, ".rdata", 6);
  wr32(sh2 + 8, kRdataSize);
  wr32(sh2 + 12, 0x2000);
  wr32(sh2 + 16, kRdataSize);
  wr32(sh2 + 20, kRdataRawOff);
  wr32(sh2 + 36, 0x40000040);  // CNT_INITIALIZED_DATA | MEM_READ

  size_t sh3 = sh2 + 40;
  std::memcpy(pe.data() + sh3, ".data", 5);
  wr32(sh3 + 8, kDataSize);
  wr32(sh3 + 12, 0x3000);
  wr32(sh3 + 16, kDataSize);
  wr32(sh3 + 20, kDataRawOff);
  wr32(sh3 + 36, 0xC0000040);  // CNT_INITIALIZED_DATA | MEM_READ | MEM_WRITE

  std::memset(pe.data() + kTextRawOff, 0xCC, kTextSize);
  // Internal helper 1 at 0x140001E00: rax = (rcx ^ rdx) + (r8 * 3) + r9
  static constexpr uint8_t kHelper4[] = {0x48, 0x89, 0xC8, 0x48, 0x31, 0xD0, 0x4D, 0x8D, 0x14,
                                         0x40, 0x4C, 0x01, 0xD0, 0x4C, 0x01, 0xC8, 0xC3};
  std::memcpy(pe.data() + kTextRawOff + 0xE00, kHelper4, sizeof(kHelper4));
  // Internal helper 2 at 0x140001E40: rax = rcx + rdx + r8 + r9 + ([rsp+0x28] ^ [rsp+0x30])
  static constexpr uint8_t kHelper6[] = {0x48, 0x89, 0xC8, 0x48, 0x01, 0xD0, 0x4C, 0x01, 0xC0, 0x4C, 0x01, 0xC8, 0x4C,
                                         0x8B, 0x54, 0x24, 0x28, 0x4C, 0x33, 0x54, 0x24, 0x30, 0x4C, 0x01, 0xD0, 0xC3};
  std::memcpy(pe.data() + kTextRawOff + 0xE40, kHelper6, sizeof(kHelper6));

  for (uint32_t i = 0; i < kRdataSize; ++i) {
    pe[kRdataRawOff + i] = static_cast<uint8_t>((i * 73u + 19u) ^ (i >> 2));
  }
  wr64(kRdataRawOff + 0x100, 0x140001E00ULL);
  wr64(kRdataRawOff + 0x108, 0x140001E40ULL);

  for (uint32_t i = 0; i < kDataSize; ++i) {
    pe[kDataRawOff + i] = static_cast<uint8_t>((i * 37u + 0xA5u) ^ (i >> 1));
  }
  return pe;
}

std::vector<uint8_t> build_pe32_template() {
  constexpr uint32_t kTextRawOff = 0x200;
  constexpr uint32_t kTextSize = 0x1000;
  constexpr uint32_t kRdataRawOff = kTextRawOff + kTextSize;
  constexpr uint32_t kRdataSize = 0x200;
  constexpr uint32_t kDataRawOff = kRdataRawOff + kRdataSize;
  constexpr uint32_t kDataSize = 0x200;
  std::vector<uint8_t> pe(kDataRawOff + kDataSize, 0);

  auto wr16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto wr32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };

  pe[0] = 'M';
  pe[1] = 'Z';
  wr32(0x3C, 0x80);

  size_t off = 0x80;
  pe[off + 0] = 'P';
  pe[off + 1] = 'E';
  wr16(off + 4, 0x014C);  // I386
  wr16(off + 6, 3);       // .text + .rdata + .data
  wr16(off + 20, 0xE0);
  wr16(off + 22, 0x0102);

  size_t opt = off + 24;
  wr16(opt + 0, 0x010B);
  wr32(opt + 4, kTextSize);
  wr32(opt + 16, 0x1000);
  wr32(opt + 20, 0x1000);
  wr32(opt + 24, 0x2000);
  wr32(opt + 28, 0x00400000U);
  wr32(opt + 32, 0x1000);
  wr32(opt + 36, 0x200);
  wr16(opt + 40, 6);
  wr16(opt + 48, 6);
  wr32(opt + 56, 0x4000);
  wr32(opt + 60, 0x200);
  wr16(opt + 68, 3);
  wr32(opt + 72, 0x100000);
  wr32(opt + 76, 0x1000);
  wr32(opt + 80, 0x100000);
  wr32(opt + 84, 0x1000);
  wr32(opt + 92, 16);

  size_t sh = opt + 0xE0;
  std::memcpy(pe.data() + sh, ".text", 5);
  wr32(sh + 8, kTextSize);
  wr32(sh + 12, 0x1000);
  wr32(sh + 16, kTextSize);
  wr32(sh + 20, kTextRawOff);
  wr32(sh + 36, 0x60000020);

  size_t sh2 = sh + 40;
  std::memcpy(pe.data() + sh2, ".rdata", 6);
  wr32(sh2 + 8, kRdataSize);
  wr32(sh2 + 12, 0x2000);
  wr32(sh2 + 16, kRdataSize);
  wr32(sh2 + 20, kRdataRawOff);
  wr32(sh2 + 36, 0x40000040);

  size_t sh3 = sh2 + 40;
  std::memcpy(pe.data() + sh3, ".data", 5);
  wr32(sh3 + 8, kDataSize);
  wr32(sh3 + 12, 0x3000);
  wr32(sh3 + 16, kDataSize);
  wr32(sh3 + 20, kDataRawOff);
  wr32(sh3 + 36, 0xC0000040);

  std::memset(pe.data() + kTextRawOff, 0xCC, kTextSize);
  // Internal helper 1 at 0x00401E00 (cdecl 2-arg): eax = ([esp+4] ^ [esp+8]) + 0x1337
  static constexpr uint8_t kHelper2[] = {0x8B, 0x44, 0x24, 0x04, 0x33, 0x44, 0x24,
                                         0x08, 0x05, 0x37, 0x13, 0x00, 0x00, 0xC3};
  std::memcpy(pe.data() + kTextRawOff + 0xE00, kHelper2, sizeof(kHelper2));
  // Internal helper 2 at 0x00401E40 (cdecl 3-arg): eax = ([esp+4] + [esp+8]) ^ [esp+12]
  static constexpr uint8_t kHelper3[] = {0x8B, 0x44, 0x24, 0x04, 0x03, 0x44, 0x24, 0x08, 0x33, 0x44, 0x24, 0x0C, 0xC3};
  std::memcpy(pe.data() + kTextRawOff + 0xE40, kHelper3, sizeof(kHelper3));

  for (uint32_t i = 0; i < kRdataSize; ++i) {
    pe[kRdataRawOff + i] = static_cast<uint8_t>((i * 73u + 19u) ^ (i >> 2));
  }
  wr32(kRdataRawOff + 0x100, 0x00401E00U);
  wr32(kRdataRawOff + 0x104, 0x00401E40U);

  for (uint32_t i = 0; i < kDataSize; ++i) {
    pe[kDataRawOff + i] = static_cast<uint8_t>((i * 37u + 0xA5u) ^ (i >> 1));
  }
  return pe;
}

std::vector<uint8_t> stamp_code(const std::vector<uint8_t>& tmpl, const std::vector<uint8_t>& code) {
  std::vector<uint8_t> pe = tmpl;
  if (code.size() > 0xE00) return pe;
  std::memcpy(pe.data() + 0x200, code.data(), code.size());
  return pe;
}

// Each BodyUnit is a self-contained sequence of bytes (single instruction, guarded sequence like
// DIV/BSF/REP, or a complete self-contained diamond CFG `jcc +then; then; jmp +else; else`)
// so delta-debugging can remove any unit cleanly without breaking relative branch offsets.
struct Rel32Patch {
  size_t offset = 0;
  VA target_va = 0;
};

struct BodyUnit {
  std::vector<uint8_t> bytes;
  std::string tag;  // Compact label for bug deduplication (e.g. "shl", "diamond", "xmm:paddd", "div")
  std::vector<Rel32Patch> rel32_patches;
};

std::optional<std::vector<uint8_t>> encode_req(const ZydisEncoderRequest& req) {
  uint8_t buf[16]{};
  ZyanUSize len = sizeof(buf);
  if (!ZYAN_SUCCESS(ZydisEncoderEncodeInstruction(&req, buf, &len))) {
    return std::nullopt;
  }
  return std::vector<uint8_t>(buf, buf + len);
}

void append_xmm_init(Arch arch, std::vector<uint8_t>& out) {
  if (arch == Arch::X86_64) {
    // Initialize XMM0..XMM3 deterministically from rcx/rdx/r8/r9:
    // movq xmm0, rcx; movq xmm1, rdx; punpcklqdq xmm0, xmm1
    // movq xmm2, r8;  movq xmm3, r9;  punpcklqdq xmm2, xmm3
    // movdqa xmm1, xmm2; pxor xmm3, xmm0
    out.insert(out.end(), {0x66, 0x48, 0x0F, 0x6E, 0xC1,  // movq xmm0, rcx
                           0x66, 0x48, 0x0F, 0x6E, 0xCA,  // movq xmm1, rdx
                           0x66, 0x0F, 0x6C, 0xC1,        // punpcklqdq xmm0, xmm1
                           0x66, 0x49, 0x0F, 0x6E, 0xD0,  // movq xmm2, r8
                           0x66, 0x49, 0x0F, 0x6E, 0xD9,  // movq xmm3, r9
                           0x66, 0x0F, 0x6C, 0xD3,        // punpcklqdq xmm2, xmm3
                           0x66, 0x0F, 0x6F, 0xCA,        // movdqa xmm1, xmm2
                           0x66, 0x0F, 0xEF, 0xD8});      // pxor xmm3, xmm0
  } else {
    // movd xmm0, eax; movd xmm1, ecx; movd xmm2, edx; pshufd xmm0, xmm0, 0x1B; pxor xmm3, xmm3
    out.insert(out.end(), {0x66, 0x0F, 0x6E, 0xC0, 0x66, 0x0F, 0x6E, 0xC9, 0x66, 0x0F, 0x6E,
                           0xD2, 0x66, 0x0F, 0x70, 0xC0, 0x1B, 0x66, 0x0F, 0xEF, 0xDB});
  }
}

void append_encoded(const ZydisEncoderRequest& req, std::vector<uint8_t>& out) {
  uint8_t buf[16]{};
  ZyanUSize len = sizeof(buf);
  ZyanStatus st = ZydisEncoderEncodeInstruction(&req, buf, &len);
  if (!ZYAN_SUCCESS(st)) {
    std::ostringstream oss;
    oss << "Failed to encode corpus harness instruction: "
        << (ZydisMnemonicGetString(req.mnemonic) ? ZydisMnemonicGetString(req.mnemonic) : "?") << " status=0x"
        << std::hex << st;
    throw std::runtime_error(oss.str());
  }
  out.insert(out.end(), buf, buf + len);
}

void emit_push_pop(Arch arch, ZydisMnemonic mn, ZydisRegister reg, std::vector<uint8_t>& out) {
  ZydisEncoderRequest req{};
  req.machine_mode = (arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
  req.mnemonic = mn;
  req.operand_count = 1;
  req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
  req.operands[0].reg.value = reg;
  append_encoded(req, out);
}

void emit_rr(Arch arch, ZydisMnemonic mn, ZydisRegister dst, ZydisRegister src, std::vector<uint8_t>& out) {
  ZydisEncoderRequest req{};
  req.machine_mode = (arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
  req.mnemonic = mn;
  req.operand_count = 2;
  req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
  req.operands[0].reg.value = dst;
  req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
  req.operands[1].reg.value = src;
  append_encoded(req, out);
}

void emit_ri(Arch arch, ZydisMnemonic mn, ZydisRegister dst, uint64_t imm, std::vector<uint8_t>& out) {
  ZydisEncoderRequest req{};
  req.machine_mode = (arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
  req.mnemonic = mn;
  req.operand_count = 2;
  req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
  req.operands[0].reg.value = dst;
  req.operands[1].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
  req.operands[1].imm.u = imm;
  append_encoded(req, out);
}

void emit_sp_store(Arch arch, int32_t disp, ZydisRegister src, std::vector<uint8_t>& out) {
  ZydisEncoderRequest req{};
  req.machine_mode = (arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
  req.mnemonic = ZYDIS_MNEMONIC_MOV;
  req.operand_count = 2;
  req.operands[0].type = ZYDIS_OPERAND_TYPE_MEMORY;
  req.operands[0].mem.base = (arch == Arch::X86_64) ? ZYDIS_REGISTER_RSP : ZYDIS_REGISTER_ESP;
  req.operands[0].mem.displacement = disp;
  req.operands[0].mem.size = (arch == Arch::X86_64) ? 8 : 4;
  req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
  req.operands[1].reg.value = src;
  append_encoded(req, out);
}

void emit_sp_op_reg(Arch arch, ZydisMnemonic mn, ZydisRegister dst, int32_t disp, std::vector<uint8_t>& out) {
  ZydisEncoderRequest req{};
  req.machine_mode = (arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
  req.mnemonic = mn;
  req.operand_count = 2;
  req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
  req.operands[0].reg.value = dst;
  req.operands[1].type = ZYDIS_OPERAND_TYPE_MEMORY;
  req.operands[1].mem.base = (arch == Arch::X86_64) ? ZYDIS_REGISTER_RSP : ZYDIS_REGISTER_ESP;
  req.operands[1].mem.displacement = disp;
  req.operands[1].mem.size = (arch == Arch::X86_64) ? 8 : 4;
  append_encoded(req, out);
}

void emit_lea_bp_sp(Arch arch, int32_t disp, std::vector<uint8_t>& out) {
  ZydisEncoderRequest req{};
  req.machine_mode = (arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
  req.mnemonic = ZYDIS_MNEMONIC_LEA;
  req.operand_count = 2;
  req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
  req.operands[0].reg.value = (arch == Arch::X86_64) ? ZYDIS_REGISTER_RBP : ZYDIS_REGISTER_EBP;
  req.operands[1].type = ZYDIS_OPERAND_TYPE_MEMORY;
  req.operands[1].mem.base = (arch == Arch::X86_64) ? ZYDIS_REGISTER_RSP : ZYDIS_REGISTER_ESP;
  req.operands[1].mem.displacement = disp;
  req.operands[1].mem.size = (arch == Arch::X86_64) ? 8 : 4;
  append_encoded(req, out);
}

// Canonical bit index for non-stack GPRs in corpus_harness `data_ptr_reg_mask`.
// Returns -1 for stack/frame pointers or non-GPR registers.
int corpus_gpr_bit(Arch arch, ZydisRegister full_reg) {
  if (arch == Arch::X86_64) {
    switch (full_reg) {
      case ZYDIS_REGISTER_RAX:
        return 0;
      case ZYDIS_REGISTER_RCX:
        return 1;
      case ZYDIS_REGISTER_RDX:
        return 2;
      case ZYDIS_REGISTER_RBX:
        return 3;
      case ZYDIS_REGISTER_RSI:
        return 4;
      case ZYDIS_REGISTER_RDI:
        return 5;
      case ZYDIS_REGISTER_R8:
        return 6;
      case ZYDIS_REGISTER_R9:
        return 7;
      case ZYDIS_REGISTER_R10:
        return 8;
      case ZYDIS_REGISTER_R11:
        return 9;
      case ZYDIS_REGISTER_R12:
        return 10;
      case ZYDIS_REGISTER_R13:
        return 11;
      case ZYDIS_REGISTER_R14:
        return 12;
      case ZYDIS_REGISTER_R15:
        return 13;
      default:
        return -1;
    }
  }
  switch (full_reg) {
    case ZYDIS_REGISTER_EAX:
      return 0;
    case ZYDIS_REGISTER_ECX:
      return 1;
    case ZYDIS_REGISTER_EDX:
      return 2;
    case ZYDIS_REGISTER_EBX:
      return 3;
    case ZYDIS_REGISTER_ESI:
      return 4;
    case ZYDIS_REGISTER_EDI:
      return 5;
    default:
      return -1;
  }
}

ZydisRegister corpus_bit_to_gpr(Arch arch, int bit) {
  static constexpr ZydisRegister kMap64[] = {
      ZYDIS_REGISTER_RAX, ZYDIS_REGISTER_RCX, ZYDIS_REGISTER_RDX, ZYDIS_REGISTER_RBX, ZYDIS_REGISTER_RSI,
      ZYDIS_REGISTER_RDI, ZYDIS_REGISTER_R8,  ZYDIS_REGISTER_R9,  ZYDIS_REGISTER_R10, ZYDIS_REGISTER_R11,
      ZYDIS_REGISTER_R12, ZYDIS_REGISTER_R13, ZYDIS_REGISTER_R14, ZYDIS_REGISTER_R15};
  static constexpr ZydisRegister kMap32[] = {ZYDIS_REGISTER_EAX, ZYDIS_REGISTER_ECX, ZYDIS_REGISTER_EDX,
                                             ZYDIS_REGISTER_EBX, ZYDIS_REGISTER_ESI, ZYDIS_REGISTER_EDI};
  return (arch == Arch::X86_64) ? kMap64[bit] : kMap32[bit];
}

void emit_corpus_prologue(Arch arch, bool uses_xmm, uint32_t data_ptr_reg_mask, std::vector<uint8_t>& out) {
  const VA data_mid_va = (arch == Arch::X86_64) ? 0x140003100ULL : 0x00403100ULL;
  if (arch == Arch::X86_64) {
    static constexpr ZydisRegister kSaved[] = {ZYDIS_REGISTER_RBX, ZYDIS_REGISTER_RBP, ZYDIS_REGISTER_RSI,
                                               ZYDIS_REGISTER_RDI, ZYDIS_REGISTER_R12, ZYDIS_REGISTER_R13,
                                               ZYDIS_REGISTER_R14, ZYDIS_REGISTER_R15};
    for (auto r : kSaved)
      emit_push_pop(arch, ZYDIS_MNEMONIC_PUSH, r, out);
    // Entry RSP % 16 == 8; after 8 pushes RSP % 16 == 8; sub rsp, 0x88 -> RSP % 16 == 0.
    emit_ri(arch, ZYDIS_MNEMONIC_SUB, ZYDIS_REGISTER_RSP, 0x88, out);
    emit_lea_bp_sp(arch, 0x40, out);

    static constexpr ZydisRegister kArgs[] = {ZYDIS_REGISTER_RCX, ZYDIS_REGISTER_RDX, ZYDIS_REGISTER_R8,
                                              ZYDIS_REGISTER_R9};
    for (int i = 0; i < 16; ++i) {
      emit_sp_store(arch, i * 8, kArgs[i & 3], out);
    }
    if (uses_xmm) {
      append_xmm_init(arch, out);
      // Extend to volatile XMM4..XMM5 so harvested SSE snippets never read uninit regs.
      emit_rr(arch, ZYDIS_MNEMONIC_MOVDQA, ZYDIS_REGISTER_XMM4, ZYDIS_REGISTER_XMM0, out);
      emit_rr(arch, ZYDIS_MNEMONIC_PADDQ, ZYDIS_REGISTER_XMM4, ZYDIS_REGISTER_XMM2, out);
      emit_rr(arch, ZYDIS_MNEMONIC_MOVDQA, ZYDIS_REGISTER_XMM5, ZYDIS_REGISTER_XMM1, out);
      emit_rr(arch, ZYDIS_MNEMONIC_PXOR, ZYDIS_REGISTER_XMM5, ZYDIS_REGISTER_XMM3, out);
    }
    // Deterministically seed all remaining GPRs from the 4 Win64 input args.
    emit_rr(arch, ZYDIS_MNEMONIC_MOV, ZYDIS_REGISTER_RAX, ZYDIS_REGISTER_RCX, out);
    emit_rr(arch, ZYDIS_MNEMONIC_MOV, ZYDIS_REGISTER_RBX, ZYDIS_REGISTER_RDX, out);
    emit_rr(arch, ZYDIS_MNEMONIC_MOV, ZYDIS_REGISTER_RSI, ZYDIS_REGISTER_R8, out);
    emit_rr(arch, ZYDIS_MNEMONIC_MOV, ZYDIS_REGISTER_RDI, ZYDIS_REGISTER_R9, out);
    emit_rr(arch, ZYDIS_MNEMONIC_MOV, ZYDIS_REGISTER_R10, ZYDIS_REGISTER_RCX, out);
    emit_rr(arch, ZYDIS_MNEMONIC_MOV, ZYDIS_REGISTER_R11, ZYDIS_REGISTER_RDX, out);
    emit_rr(arch, ZYDIS_MNEMONIC_MOV, ZYDIS_REGISTER_R12, ZYDIS_REGISTER_R8, out);
    emit_rr(arch, ZYDIS_MNEMONIC_MOV, ZYDIS_REGISTER_R13, ZYDIS_REGISTER_R9, out);
    emit_rr(arch, ZYDIS_MNEMONIC_MOV, ZYDIS_REGISTER_R14, ZYDIS_REGISTER_RCX, out);
    emit_rr(arch, ZYDIS_MNEMONIC_MOV, ZYDIS_REGISTER_R15, ZYDIS_REGISTER_RDX, out);
    for (int bit = 0; bit < 14; ++bit) {
      if ((data_ptr_reg_mask & (1u << bit)) != 0) {
        emit_ri(arch, ZYDIS_MNEMONIC_MOV, corpus_bit_to_gpr(arch, bit), data_mid_va, out);
      }
    }
    // Define all arithmetic flags deterministically.
    emit_rr(arch, ZYDIS_MNEMONIC_CMP, ZYDIS_REGISTER_RCX, ZYDIS_REGISTER_RDX, out);
  } else {
    static constexpr ZydisRegister kSaved[] = {ZYDIS_REGISTER_EBX, ZYDIS_REGISTER_EBP, ZYDIS_REGISTER_ESI,
                                               ZYDIS_REGISTER_EDI};
    for (auto r : kSaved)
      emit_push_pop(arch, ZYDIS_MNEMONIC_PUSH, r, out);
    // Stack after 4 pushes (+16): [esp+0x14]=arg0, [esp+0x18]=arg1, [esp+0x1C]=arg2.
    emit_sp_op_reg(arch, ZYDIS_MNEMONIC_MOV, ZYDIS_REGISTER_EAX, 0x14, out);
    emit_sp_op_reg(arch, ZYDIS_MNEMONIC_MOV, ZYDIS_REGISTER_ECX, 0x18, out);
    emit_sp_op_reg(arch, ZYDIS_MNEMONIC_MOV, ZYDIS_REGISTER_EDX, 0x1C, out);
    emit_ri(arch, ZYDIS_MNEMONIC_SUB, ZYDIS_REGISTER_ESP, 0x80, out);
    emit_lea_bp_sp(arch, 0x40, out);

    static constexpr ZydisRegister kArgs[] = {ZYDIS_REGISTER_EAX, ZYDIS_REGISTER_ECX, ZYDIS_REGISTER_EDX};
    for (int i = 0; i < 32; ++i) {
      emit_sp_store(arch, i * 4, kArgs[i % 3], out);
    }
    if (uses_xmm) {
      append_xmm_init(arch, out);
      emit_rr(arch, ZYDIS_MNEMONIC_MOVDQA, ZYDIS_REGISTER_XMM3, ZYDIS_REGISTER_XMM0, out);
      emit_rr(arch, ZYDIS_MNEMONIC_PXOR, ZYDIS_REGISTER_XMM3, ZYDIS_REGISTER_XMM1, out);
      emit_rr(arch, ZYDIS_MNEMONIC_MOVDQA, ZYDIS_REGISTER_XMM4, ZYDIS_REGISTER_XMM1, out);
      emit_rr(arch, ZYDIS_MNEMONIC_PADDD, ZYDIS_REGISTER_XMM4, ZYDIS_REGISTER_XMM2, out);
      emit_rr(arch, ZYDIS_MNEMONIC_MOVDQA, ZYDIS_REGISTER_XMM5, ZYDIS_REGISTER_XMM2, out);
      emit_rr(arch, ZYDIS_MNEMONIC_PXOR, ZYDIS_REGISTER_XMM5, ZYDIS_REGISTER_XMM0, out);
    }
    emit_rr(arch, ZYDIS_MNEMONIC_MOV, ZYDIS_REGISTER_EBX, ZYDIS_REGISTER_EAX, out);
    emit_rr(arch, ZYDIS_MNEMONIC_MOV, ZYDIS_REGISTER_ESI, ZYDIS_REGISTER_ECX, out);
    emit_rr(arch, ZYDIS_MNEMONIC_MOV, ZYDIS_REGISTER_EDI, ZYDIS_REGISTER_EDX, out);
    for (int bit = 0; bit < 6; ++bit) {
      if ((data_ptr_reg_mask & (1u << bit)) != 0) {
        emit_ri(arch, ZYDIS_MNEMONIC_MOV, corpus_bit_to_gpr(arch, bit), data_mid_va, out);
      }
    }
    emit_rr(arch, ZYDIS_MNEMONIC_CMP, ZYDIS_REGISTER_EAX, ZYDIS_REGISTER_ECX, out);
  }
}

void emit_corpus_epilogue(Arch arch, bool uses_xmm, std::vector<uint8_t>& out) {
  if (arch == Arch::X86_64) {
    static constexpr ZydisRegister kFoldRegs[] = {
        ZYDIS_REGISTER_RCX, ZYDIS_REGISTER_RDX, ZYDIS_REGISTER_RBX, ZYDIS_REGISTER_RSI, ZYDIS_REGISTER_RDI,
        ZYDIS_REGISTER_R8,  ZYDIS_REGISTER_R9,  ZYDIS_REGISTER_R10, ZYDIS_REGISTER_R11, ZYDIS_REGISTER_R12,
        ZYDIS_REGISTER_R13, ZYDIS_REGISTER_R14, ZYDIS_REGISTER_R15};
    for (size_t i = 0; i < std::size(kFoldRegs); ++i) {
      emit_rr(arch, (i % 2 == 0) ? ZYDIS_MNEMONIC_XOR : ZYDIS_MNEMONIC_ADD, ZYDIS_REGISTER_RAX, kFoldRegs[i], out);
    }
    if (uses_xmm) {
      emit_rr(arch, ZYDIS_MNEMONIC_PXOR, ZYDIS_REGISTER_XMM0, ZYDIS_REGISTER_XMM1, out);
      emit_rr(arch, ZYDIS_MNEMONIC_PADDQ, ZYDIS_REGISTER_XMM0, ZYDIS_REGISTER_XMM2, out);
      emit_rr(arch, ZYDIS_MNEMONIC_PXOR, ZYDIS_REGISTER_XMM0, ZYDIS_REGISTER_XMM3, out);
      emit_rr(arch, ZYDIS_MNEMONIC_PADDQ, ZYDIS_REGISTER_XMM0, ZYDIS_REGISTER_XMM4, out);
      emit_rr(arch, ZYDIS_MNEMONIC_PXOR, ZYDIS_REGISTER_XMM0, ZYDIS_REGISTER_XMM5, out);
      emit_rr(arch, ZYDIS_MNEMONIC_MOVQ, ZYDIS_REGISTER_R10, ZYDIS_REGISTER_XMM0, out);
      emit_ri(arch, ZYDIS_MNEMONIC_PSRLDQ, ZYDIS_REGISTER_XMM0, 8, out);
      emit_rr(arch, ZYDIS_MNEMONIC_MOVQ, ZYDIS_REGISTER_R11, ZYDIS_REGISTER_XMM0, out);
      emit_rr(arch, ZYDIS_MNEMONIC_XOR, ZYDIS_REGISTER_RAX, ZYDIS_REGISTER_R10, out);
      emit_rr(arch, ZYDIS_MNEMONIC_ADD, ZYDIS_REGISTER_RAX, ZYDIS_REGISTER_R11, out);
    }
    for (int i = 0; i < 16; ++i) {
      emit_sp_op_reg(arch, (i % 2 == 0) ? ZYDIS_MNEMONIC_XOR : ZYDIS_MNEMONIC_ADD, ZYDIS_REGISTER_RAX, i * 8, out);
    }
    emit_ri(arch, ZYDIS_MNEMONIC_ADD, ZYDIS_REGISTER_RSP, 0x88, out);
    static constexpr ZydisRegister kPopOrder[] = {ZYDIS_REGISTER_R15, ZYDIS_REGISTER_R14, ZYDIS_REGISTER_R13,
                                                  ZYDIS_REGISTER_R12, ZYDIS_REGISTER_RDI, ZYDIS_REGISTER_RSI,
                                                  ZYDIS_REGISTER_RBP, ZYDIS_REGISTER_RBX};
    for (auto r : kPopOrder)
      emit_push_pop(arch, ZYDIS_MNEMONIC_POP, r, out);
  } else {
    static constexpr ZydisRegister kFoldRegs[] = {ZYDIS_REGISTER_ECX, ZYDIS_REGISTER_EDX, ZYDIS_REGISTER_EBX,
                                                  ZYDIS_REGISTER_ESI, ZYDIS_REGISTER_EDI};
    for (size_t i = 0; i < std::size(kFoldRegs); ++i) {
      emit_rr(arch, (i % 2 == 0) ? ZYDIS_MNEMONIC_XOR : ZYDIS_MNEMONIC_ADD, ZYDIS_REGISTER_EAX, kFoldRegs[i], out);
    }
    if (uses_xmm) {
      emit_rr(arch, ZYDIS_MNEMONIC_PXOR, ZYDIS_REGISTER_XMM0, ZYDIS_REGISTER_XMM1, out);
      emit_rr(arch, ZYDIS_MNEMONIC_PADDD, ZYDIS_REGISTER_XMM0, ZYDIS_REGISTER_XMM2, out);
      emit_rr(arch, ZYDIS_MNEMONIC_PXOR, ZYDIS_REGISTER_XMM0, ZYDIS_REGISTER_XMM3, out);
      emit_rr(arch, ZYDIS_MNEMONIC_PADDD, ZYDIS_REGISTER_XMM0, ZYDIS_REGISTER_XMM4, out);
      emit_rr(arch, ZYDIS_MNEMONIC_PXOR, ZYDIS_REGISTER_XMM0, ZYDIS_REGISTER_XMM5, out);
      for (int lane = 0; lane < 4; ++lane) {
        if (lane > 0) emit_ri(arch, ZYDIS_MNEMONIC_PSRLDQ, ZYDIS_REGISTER_XMM0, 4, out);
        emit_rr(arch, ZYDIS_MNEMONIC_MOVD, ZYDIS_REGISTER_ECX, ZYDIS_REGISTER_XMM0, out);
        emit_rr(arch, (lane % 2 == 0) ? ZYDIS_MNEMONIC_XOR : ZYDIS_MNEMONIC_ADD, ZYDIS_REGISTER_EAX, ZYDIS_REGISTER_ECX,
                out);
      }
    }
    for (int i = 0; i < 32; ++i) {
      emit_sp_op_reg(arch, (i % 2 == 0) ? ZYDIS_MNEMONIC_XOR : ZYDIS_MNEMONIC_ADD, ZYDIS_REGISTER_EAX, i * 4, out);
    }
    emit_ri(arch, ZYDIS_MNEMONIC_ADD, ZYDIS_REGISTER_ESP, 0x80, out);
    static constexpr ZydisRegister kPopOrder[] = {ZYDIS_REGISTER_EDI, ZYDIS_REGISTER_ESI, ZYDIS_REGISTER_EBP,
                                                  ZYDIS_REGISTER_EBX};
    for (auto r : kPopOrder)
      emit_push_pop(arch, ZYDIS_MNEMONIC_POP, r, out);
  }
}

struct GeneratedFunc {
  bool has_stack_frame = false;
  bool uses_xmm = false;
  bool corpus_harness = false;
  uint32_t data_ptr_reg_mask = 0;
  std::string source_name;
  std::vector<BodyUnit> body;

  std::vector<uint8_t> assemble(Arch arch) const {
    std::vector<uint8_t> out;
    if (corpus_harness) {
      emit_corpus_prologue(arch, uses_xmm, data_ptr_reg_mask, out);
    } else if (arch == Arch::X86_64) {
      if (has_stack_frame) {
        // sub rsp, 0x40; init all 8 qwords from rcx/rdx/r8/r9
        out.insert(out.end(), {0x48, 0x83, 0xEC, 0x40, 0x48, 0x89, 0x0C, 0x24, 0x48, 0x89, 0x54, 0x24, 0x08, 0x4C, 0x89,
                               0x44, 0x24, 0x10, 0x4C, 0x89, 0x4C, 0x24, 0x18, 0x48, 0x89, 0x4C, 0x24, 0x20, 0x48, 0x89,
                               0x54, 0x24, 0x28, 0x4C, 0x89, 0x44, 0x24, 0x30, 0x4C, 0x89, 0x4C, 0x24, 0x38});
      }
      if (uses_xmm) {
        append_xmm_init(arch, out);
      }
      // mov rax, rcx; mov r10, rdx; mov r11, r8; cmp rcx, rdx (defines all flags!)
      out.insert(out.end(), {0x48, 0x89, 0xC8, 0x49, 0x89, 0xD2, 0x4D, 0x89, 0xC3, 0x48, 0x39, 0xD1});
    } else {
      // mov eax, [esp+4]; mov ecx, [esp+8]; mov edx, [esp+12]
      out.insert(out.end(), {0x8B, 0x44, 0x24, 0x04, 0x8B, 0x4C, 0x24, 0x08, 0x8B, 0x54, 0x24, 0x0C});
      if (has_stack_frame) {
        out.insert(out.end(), {0x83, 0xEC, 0x20, 0x89, 0x04, 0x24, 0x89, 0x4C, 0x24, 0x04, 0x89, 0x54,
                               0x24, 0x08, 0x89, 0x44, 0x24, 0x0C, 0x89, 0x4C, 0x24, 0x10, 0x89, 0x54,
                               0x24, 0x14, 0x89, 0x44, 0x24, 0x18, 0x89, 0x4C, 0x24, 0x1C});
      }
      if (uses_xmm) {
        append_xmm_init(arch, out);
      }
      // cmp eax, ecx (defines all flags deterministically after sub esp, 0x20!)
      out.insert(out.end(), {0x39, 0xC8});
    }

    const VA entry_va = (arch == Arch::X86_64) ? 0x140001000ULL : 0x00401000ULL;
    for (const auto& u : body) {
      const size_t base_off = out.size();
      out.insert(out.end(), u.bytes.begin(), u.bytes.end());
      for (const auto& p : u.rel32_patches) {
        VA insn_next_va = entry_va + base_off + p.offset + 4;
        int32_t rel = static_cast<int32_t>(static_cast<int64_t>(p.target_va) - static_cast<int64_t>(insn_next_va));
        std::memcpy(out.data() + base_off + p.offset, &rel, 4);
      }
    }

    // Fold all volatile state into RAX/EAX so any bug is observable
    if (corpus_harness) {
      emit_corpus_epilogue(arch, uses_xmm, out);
    } else if (arch == Arch::X86_64) {
      out.insert(out.end(), {0x48, 0x31, 0xC8, 0x48, 0x01, 0xD0, 0x4C, 0x31, 0xC0, 0x4C, 0x01, 0xC8, 0x4C, 0x31, 0xD0,
                             0x4C, 0x01, 0xD8});
      if (uses_xmm) {
        // pxor xmm0, xmm1; paddq xmm0, xmm2; pxor xmm0, xmm3
        // movq r10, xmm0; psrldq xmm0, 8; movq r11, xmm0; xor rax, r10; add rax, r11
        out.insert(out.end(), {0x66, 0x0F, 0xEF, 0xC1, 0x66, 0x0F, 0xD4, 0xC2, 0x66, 0x0F, 0xEF,
                               0xC3, 0x66, 0x49, 0x0F, 0x7E, 0xC2, 0x66, 0x0F, 0x73, 0xD8, 0x08,
                               0x66, 0x49, 0x0F, 0x7E, 0xC3, 0x4C, 0x31, 0xD0, 0x4C, 0x01, 0xD8});
      }
      if (has_stack_frame) {
        out.insert(out.end(), {0x48, 0x33, 0x04, 0x24, 0x48, 0x03, 0x44, 0x24, 0x10, 0x48, 0x83, 0xC4, 0x40});
      }
    } else {
      out.insert(out.end(), {0x31, 0xC8, 0x01, 0xD0});
      if (uses_xmm) {
        // pxor xmm0, xmm1; paddd xmm0, xmm2; pxor xmm0, xmm3; movd ecx, xmm0; xor eax, ecx
        out.insert(out.end(), {0x66, 0x0F, 0xEF, 0xC1, 0x66, 0x0F, 0xFE, 0xC2, 0x66, 0x0F, 0xEF, 0xC3, 0x66, 0x0F, 0x7E,
                               0xC1, 0x31, 0xC8});
      }
      if (has_stack_frame) {
        out.insert(out.end(), {0x33, 0x04, 0x24, 0x03, 0x44, 0x24, 0x08, 0x83, 0xC4, 0x20});
      }
    }
    out.push_back(0xC3);
    return out;
  }
};

struct RegPool {
  Arch arch;
  std::mt19937_64& rng;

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
  static constexpr ZydisRegister kXmms[] = {ZYDIS_REGISTER_XMM0, ZYDIS_REGISTER_XMM1, ZYDIS_REGISTER_XMM2,
                                            ZYDIS_REGISTER_XMM3};

  ZydisRegister pick_reg(unsigned width) {
    if (arch == Arch::X86_64) {
      if (width == 64) return kRegs64[rng() % 7];
      if (width == 32) return kRegs32_64[rng() % 7];
      if (width == 16) return kRegs16_64[rng() % 7];
      if ((rng() % 4) == 0) return kHighRegs8[rng() % 3];
      return kRegs8_64[rng() % 7];
    }
    if (width == 32) return kRegs32_32[rng() % 3];
    if (width == 16) return kRegs16_32[rng() % 3];
    if ((rng() % 3) == 0) return kHighRegs8[rng() % 3];
    return kRegs8_32[rng() % 3];
  }

  ZydisRegister pick_xmm() { return kXmms[rng() % 4]; }

  unsigned pick_width() {
    static constexpr unsigned kW64[] = {8, 16, 32, 64, 64, 32};
    static constexpr unsigned kW32[] = {8, 16, 32, 32};
    return (arch == Arch::X86_64) ? kW64[rng() % 6] : kW32[rng() % 4];
  }

  int64_t pick_imm(unsigned width) {
    static constexpr int64_t kEdge[] = {0, 1, -1, 2, 7, 8, 15, 16, 31, 32, 63, 64, 127, -128, 0xFF, 0x7FFF, 0x12345678};
    if ((rng() % 2) == 0) return kEdge[rng() % (sizeof(kEdge) / sizeof(kEdge[0]))];
    int64_t v = static_cast<int64_t>(rng());
    if (width == 8) return static_cast<int8_t>(v);
    if (width == 16) return static_cast<int16_t>(v);
    return static_cast<int32_t>(v);
  }
};

std::optional<BodyUnit> generate_one_simple_insn(RegPool& rp, bool has_stack_frame, bool uses_xmm, bool& flags_valid) {
  const ZydisMachineMode mode = (rp.arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
  ZydisEncoderRequest req{};
  req.machine_mode = mode;

  unsigned kind = static_cast<unsigned>(rp.rng() % 100);
  bool defines_all = false;
  bool clobbers_undef_flags = false;
  std::string tag;

  if (kind < 20) {
    static constexpr ZydisMnemonic kOps[] = {
        ZYDIS_MNEMONIC_ADD, ZYDIS_MNEMONIC_SUB,  ZYDIS_MNEMONIC_AND, ZYDIS_MNEMONIC_OR,  ZYDIS_MNEMONIC_XOR,
        ZYDIS_MNEMONIC_CMP, ZYDIS_MNEMONIC_TEST, ZYDIS_MNEMONIC_MOV, ZYDIS_MNEMONIC_ADC, ZYDIS_MNEMONIC_SBB};
    unsigned w = rp.pick_width();
    ZydisMnemonic m = kOps[rp.rng() % (flags_valid ? 10 : 8)];
    req.mnemonic = m;
    req.operand_count = 2;
    req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
    req.operands[0].reg.value = rp.pick_reg(w);
    req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
    req.operands[1].reg.value = rp.pick_reg(w);
    if (m != ZYDIS_MNEMONIC_MOV) defines_all = true;
    tag = ZydisMnemonicGetString(m);
  } else if (kind < 32) {
    static constexpr ZydisMnemonic kOps[] = {ZYDIS_MNEMONIC_ADD,  ZYDIS_MNEMONIC_SUB, ZYDIS_MNEMONIC_AND,
                                             ZYDIS_MNEMONIC_OR,   ZYDIS_MNEMONIC_XOR, ZYDIS_MNEMONIC_CMP,
                                             ZYDIS_MNEMONIC_TEST, ZYDIS_MNEMONIC_MOV};
    unsigned w = rp.pick_width();
    ZydisMnemonic m = kOps[rp.rng() % 8];
    req.mnemonic = m;
    req.operand_count = 2;
    req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
    req.operands[0].reg.value = rp.pick_reg(w);
    req.operands[1].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
    req.operands[1].imm.s = rp.pick_imm(w);
    if (m != ZYDIS_MNEMONIC_MOV) defines_all = true;
    tag = ZydisMnemonicGetString(m);
  } else if (kind < 46) {
    // Shifts & rotates (including RCL/RCR when flags_valid!)
    static constexpr ZydisMnemonic kOps[] = {ZYDIS_MNEMONIC_SHL, ZYDIS_MNEMONIC_SHR, ZYDIS_MNEMONIC_SAR,
                                             ZYDIS_MNEMONIC_ROL, ZYDIS_MNEMONIC_ROR, ZYDIS_MNEMONIC_RCL,
                                             ZYDIS_MNEMONIC_RCR};
    unsigned w = rp.pick_width();
    ZydisMnemonic m = kOps[rp.rng() % (flags_valid ? 7 : 5)];
    req.mnemonic = m;
    req.operand_count = 2;
    req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
    req.operands[0].reg.value = rp.pick_reg(w);
    if ((rp.rng() % 2) == 0) {
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = ZYDIS_REGISTER_CL;
    } else {
      req.operands[1].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
      static constexpr int64_t kShiftImms[] = {0, 1, 2, 7, 8, 15, 16, 31, 32, 63, 64};
      req.operands[1].imm.u = static_cast<uint64_t>(kShiftImms[rp.rng() % 11]);
    }
    clobbers_undef_flags = true;
    tag = ZydisMnemonicGetString(m);
  } else if (kind < 55) {
    // Unary + bit-counting (NEG, NOT, INC, DEC, BSWAP, POPCNT)
    // Note: LZCNT/TZCNT omitted because Unicorn's default x86 CPU lacks ABM/BMI1 and executes them as rep bsr/bsf.
    static constexpr ZydisMnemonic kOps[] = {ZYDIS_MNEMONIC_NEG, ZYDIS_MNEMONIC_NOT,   ZYDIS_MNEMONIC_INC,
                                             ZYDIS_MNEMONIC_DEC, ZYDIS_MNEMONIC_BSWAP, ZYDIS_MNEMONIC_POPCNT};
    ZydisMnemonic m = kOps[rp.rng() % 6];
    if (m == ZYDIS_MNEMONIC_POPCNT) {
      unsigned w = (rp.arch == Arch::X86_64 && (rp.rng() % 2)) ? 64 : 32;
      req.mnemonic = m;
      req.operand_count = 2;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = rp.pick_reg(w);
      clobbers_undef_flags = true;
    } else {
      unsigned w =
          (m == ZYDIS_MNEMONIC_BSWAP) ? ((rp.arch == Arch::X86_64 && (rp.rng() % 2)) ? 64 : 32) : rp.pick_width();
      req.mnemonic = m;
      req.operand_count = 1;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(w);
      if (m == ZYDIS_MNEMONIC_NEG) defines_all = true;
    }
    tag = ZydisMnemonicGetString(m);
  } else if (kind < 64) {
    // IMUL / MUL / SHLD / SHRD
    unsigned sub = static_cast<unsigned>(rp.rng() % 4);
    unsigned w = (rp.arch == Arch::X86_64 && (rp.rng() % 2)) ? 64 : 32;
    if (sub == 0) {
      req.mnemonic = ZYDIS_MNEMONIC_IMUL;
      req.operand_count = 2;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = rp.pick_reg(w);
    } else if (sub == 1) {
      req.mnemonic = ZYDIS_MNEMONIC_IMUL;
      req.operand_count = 3;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = rp.pick_reg(w);
      req.operands[2].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
      req.operands[2].imm.s = rp.pick_imm(32);
    } else if (sub == 2) {
      req.mnemonic = ZYDIS_MNEMONIC_MUL;
      req.operand_count = 1;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(w);
    } else {
      req.mnemonic = (rp.rng() % 2) ? ZYDIS_MNEMONIC_SHLD : ZYDIS_MNEMONIC_SHRD;
      req.operand_count = 3;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = rp.pick_reg(w);
      if (rp.rng() % 2) {
        req.operands[2].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[2].reg.value = ZYDIS_REGISTER_CL;
      } else {
        req.operands[2].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
        req.operands[2].imm.u = rp.rng() % 65;
      }
    }
    clobbers_undef_flags = true;
    tag = ZydisMnemonicGetString(req.mnemonic);
  } else if (kind < 73) {
    // CMOVcc / SETcc
    if (!flags_valid) {
      unsigned w = (rp.arch == Arch::X86_64) ? 64 : 32;
      req.mnemonic = ZYDIS_MNEMONIC_CMP;
      req.operand_count = 2;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = rp.pick_reg(w);
      defines_all = true;
      tag = "cmp";
    } else if ((rp.rng() % 2) == 0) {
      static constexpr ZydisMnemonic kCmov[] = {
          ZYDIS_MNEMONIC_CMOVZ,  ZYDIS_MNEMONIC_CMOVNZ,  ZYDIS_MNEMONIC_CMOVB, ZYDIS_MNEMONIC_CMOVNB,
          ZYDIS_MNEMONIC_CMOVBE, ZYDIS_MNEMONIC_CMOVNBE, ZYDIS_MNEMONIC_CMOVL, ZYDIS_MNEMONIC_CMOVNL,
          ZYDIS_MNEMONIC_CMOVLE, ZYDIS_MNEMONIC_CMOVNLE, ZYDIS_MNEMONIC_CMOVS, ZYDIS_MNEMONIC_CMOVNS,
          ZYDIS_MNEMONIC_CMOVO,  ZYDIS_MNEMONIC_CMOVNO,  ZYDIS_MNEMONIC_CMOVP, ZYDIS_MNEMONIC_CMOVNP};
      unsigned w = (rp.arch == Arch::X86_64 && (rp.rng() % 2)) ? 64 : ((rp.rng() % 3 == 0) ? 16 : 32);
      req.mnemonic = kCmov[rp.rng() % 16];
      req.operand_count = 2;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = rp.pick_reg(w);
      tag = ZydisMnemonicGetString(req.mnemonic);
    } else {
      static constexpr ZydisMnemonic kSet[] = {
          ZYDIS_MNEMONIC_SETZ,  ZYDIS_MNEMONIC_SETNZ,  ZYDIS_MNEMONIC_SETB, ZYDIS_MNEMONIC_SETNB,
          ZYDIS_MNEMONIC_SETBE, ZYDIS_MNEMONIC_SETNBE, ZYDIS_MNEMONIC_SETL, ZYDIS_MNEMONIC_SETNL,
          ZYDIS_MNEMONIC_SETLE, ZYDIS_MNEMONIC_SETNLE, ZYDIS_MNEMONIC_SETS, ZYDIS_MNEMONIC_SETNS,
          ZYDIS_MNEMONIC_SETO,  ZYDIS_MNEMONIC_SETNO,  ZYDIS_MNEMONIC_SETP, ZYDIS_MNEMONIC_SETNP};
      req.mnemonic = kSet[rp.rng() % 16];
      req.operand_count = 1;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(8);
      tag = ZydisMnemonicGetString(req.mnemonic);
    }
  } else if (kind < 82) {
    // MOVSX / MOVZX / XCHG / LEA / BT* / CBW..CQO
    unsigned sub = static_cast<unsigned>(rp.rng() % 6);
    if (sub == 0 || sub == 1) {
      req.mnemonic = (sub == 0) ? ZYDIS_MNEMONIC_MOVSX : ZYDIS_MNEMONIC_MOVZX;
      unsigned dst_w = (rp.arch == Arch::X86_64 && (rp.rng() % 2)) ? 64 : 32;
      unsigned src_w = (rp.rng() % 2) ? 8 : 16;
      req.operand_count = 2;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(dst_w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = rp.pick_reg(src_w);
    } else if (sub == 2) {
      unsigned w = rp.pick_width();
      req.mnemonic = ZYDIS_MNEMONIC_XCHG;
      req.operand_count = 2;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = rp.pick_reg(w);
    } else if (sub == 3) {
      unsigned w = (rp.arch == Arch::X86_64 && (rp.rng() % 2)) ? 64 : 32;
      req.mnemonic = ZYDIS_MNEMONIC_LEA;
      req.operand_count = 2;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_MEMORY;
      req.operands[1].mem.base = rp.pick_reg(rp.arch == Arch::X86_64 ? 64 : 32);
      if (rp.rng() % 2) {
        req.operands[1].mem.index = rp.pick_reg(rp.arch == Arch::X86_64 ? 64 : 32);
        static constexpr uint8_t kScales[] = {1, 2, 4, 8};
        req.operands[1].mem.scale = kScales[rp.rng() % 4];
      }
      req.operands[1].mem.displacement = rp.pick_imm(32);
    } else if (sub == 4) {
      static constexpr ZydisMnemonic kBt[] = {ZYDIS_MNEMONIC_BT, ZYDIS_MNEMONIC_BTS, ZYDIS_MNEMONIC_BTR,
                                              ZYDIS_MNEMONIC_BTC};
      unsigned w = (rp.arch == Arch::X86_64 && (rp.rng() % 2)) ? 64 : 32;
      req.mnemonic = kBt[rp.rng() % 4];
      req.operand_count = 2;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
      req.operands[1].imm.u = rp.rng() % w;
      clobbers_undef_flags = true;
    } else {
      if (rp.arch == Arch::X86_64) {
        static constexpr ZydisMnemonic kCvt[] = {ZYDIS_MNEMONIC_CBW, ZYDIS_MNEMONIC_CWDE, ZYDIS_MNEMONIC_CDQE,
                                                 ZYDIS_MNEMONIC_CDQ, ZYDIS_MNEMONIC_CQO};
        req.mnemonic = kCvt[rp.rng() % 5];
      } else {
        static constexpr ZydisMnemonic kCvt[] = {ZYDIS_MNEMONIC_CBW, ZYDIS_MNEMONIC_CWDE, ZYDIS_MNEMONIC_CDQ};
        req.mnemonic = kCvt[rp.rng() % 3];
      }
      req.operand_count = 0;
    }
    tag = ZydisMnemonicGetString(req.mnemonic);
  } else if (kind < 92 && uses_xmm) {
    // SSE / XMM integer vector ops + unaligned stack MOVUPS
    unsigned sub = static_cast<unsigned>(rp.rng() % 5);
    if (sub < 3) {
      static constexpr ZydisMnemonic kXmmBin[] = {
          ZYDIS_MNEMONIC_PXOR,    ZYDIS_MNEMONIC_POR,     ZYDIS_MNEMONIC_PAND,       ZYDIS_MNEMONIC_PANDN,
          ZYDIS_MNEMONIC_PADDB,   ZYDIS_MNEMONIC_PADDW,   ZYDIS_MNEMONIC_PADDD,      ZYDIS_MNEMONIC_PADDQ,
          ZYDIS_MNEMONIC_PSUBB,   ZYDIS_MNEMONIC_PSUBW,   ZYDIS_MNEMONIC_PSUBD,      ZYDIS_MNEMONIC_PSUBQ,
          ZYDIS_MNEMONIC_PCMPEQD, ZYDIS_MNEMONIC_PCMPGTD, ZYDIS_MNEMONIC_PUNPCKLQDQ, ZYDIS_MNEMONIC_PUNPCKHQDQ,
          ZYDIS_MNEMONIC_PMULLD,  ZYDIS_MNEMONIC_MOVDQA};
      ZydisMnemonic m = kXmmBin[rp.rng() % 18];
      req.mnemonic = m;
      req.operand_count = 2;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_xmm();
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = rp.pick_xmm();
      tag = std::string("xmm:") + ZydisMnemonicGetString(m);
    } else if (sub == 3) {
      static constexpr ZydisMnemonic kXmmImm[] = {ZYDIS_MNEMONIC_PSLLD, ZYDIS_MNEMONIC_PSRLD, ZYDIS_MNEMONIC_PSRAD,
                                                  ZYDIS_MNEMONIC_PSLLQ, ZYDIS_MNEMONIC_PSRLQ, ZYDIS_MNEMONIC_PSHUFD};
      ZydisMnemonic m = kXmmImm[rp.rng() % 6];
      req.mnemonic = m;
      if (m == ZYDIS_MNEMONIC_PSHUFD) {
        req.operand_count = 3;
        req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[0].reg.value = rp.pick_xmm();
        req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[1].reg.value = rp.pick_xmm();
        req.operands[2].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
        req.operands[2].imm.u = rp.rng() & 0xFF;
      } else {
        req.operand_count = 2;
        req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
        req.operands[0].reg.value = rp.pick_xmm();
        req.operands[1].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
        req.operands[1].imm.u = rp.rng() % 65;
      }
      tag = std::string("xmm:") + ZydisMnemonicGetString(m);
    } else if (has_stack_frame) {
      // Unaligned 16-byte MOVUPS load/store on scratch stack
      int64_t max_off = (rp.arch == Arch::X86_64 ? 0x40 : 0x20) - 16;
      int64_t disp = static_cast<int64_t>(rp.rng() % static_cast<uint64_t>(max_off + 1));
      ZydisEncoderOperand mem{};
      mem.type = ZYDIS_OPERAND_TYPE_MEMORY;
      mem.mem.base = (rp.arch == Arch::X86_64) ? ZYDIS_REGISTER_RSP : ZYDIS_REGISTER_ESP;
      mem.mem.displacement = disp;
      mem.mem.size = 16;
      ZydisEncoderOperand xreg{};
      xreg.type = ZYDIS_OPERAND_TYPE_REGISTER;
      xreg.reg.value = rp.pick_xmm();
      req.mnemonic = ZYDIS_MNEMONIC_MOVUPS;
      req.operand_count = 2;
      if (rp.rng() % 2) {
        req.operands[0] = mem;
        req.operands[1] = xreg;
      } else {
        req.operands[0] = xreg;
        req.operands[1] = mem;
      }
      tag = "xmm:movups";
    } else {
      return std::nullopt;
    }
  } else if (has_stack_frame) {
    unsigned w = rp.pick_width();
    uint16_t byte_w = static_cast<uint16_t>(w / 8);
    int64_t max_off = (rp.arch == Arch::X86_64 ? 0x40 : 0x20) - byte_w;
    int64_t disp = static_cast<int64_t>(rp.rng() % static_cast<uint64_t>(max_off + 1));

    ZydisEncoderOperand mem{};
    mem.type = ZYDIS_OPERAND_TYPE_MEMORY;
    mem.mem.base = (rp.arch == Arch::X86_64) ? ZYDIS_REGISTER_RSP : ZYDIS_REGISTER_ESP;
    mem.mem.displacement = disp;
    mem.mem.size = byte_w;

    ZydisEncoderOperand reg{};
    reg.type = ZYDIS_OPERAND_TYPE_REGISTER;
    reg.reg.value = rp.pick_reg(w);

    static constexpr ZydisMnemonic kMemOps[] = {ZYDIS_MNEMONIC_MOV, ZYDIS_MNEMONIC_ADD, ZYDIS_MNEMONIC_XOR,
                                                ZYDIS_MNEMONIC_SUB};
    ZydisMnemonic m = kMemOps[rp.rng() % 4];
    req.mnemonic = m;
    req.operand_count = 2;
    if (rp.rng() % 2) {
      req.operands[0] = mem;
      req.operands[1] = reg;
    } else {
      req.operands[0] = reg;
      req.operands[1] = mem;
    }
    if (m != ZYDIS_MNEMONIC_MOV) defines_all = true;
    tag = std::string("mem:") + ZydisMnemonicGetString(m);
  } else {
    unsigned w = rp.pick_width();
    req.mnemonic = ZYDIS_MNEMONIC_ADD;
    req.operand_count = 2;
    req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
    req.operands[0].reg.value = rp.pick_reg(w);
    req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
    req.operands[1].reg.value = rp.pick_reg(w);
    defines_all = true;
    tag = "add";
  }

  if (auto enc = encode_req(req)) {
    if (defines_all) flags_valid = true;
    if (clobbers_undef_flags) flags_valid = false;
    return BodyUnit{std::move(*enc), std::move(tag)};
  }
  return std::nullopt;
}

// Guarded compound units: DIV, IDIV, BSF/BSR, REP MOVSB/STOSB, Diamond Jcc CFG,
// Bounded Counted Loop, Guarded Scalar FP SSE, Overlapping Stack Aliasing, Const .rdata Loads,
// XADD / CMPXCHG / BMI1 / BMI2, Direct & Indirect Calls, Mutable .data R/W,
// PC-Relative Push+Ret Trampoline, Inline Jump Table Switch, CFF State Machine,
// and Packed 128-bit SSE2 / FP UCOMI Comparisons!
std::optional<BodyUnit> generate_compound_unit(RegPool& rp, bool has_stack_frame, bool uses_xmm, bool use_concolic,
                                               bool& flags_valid) {
  unsigned choice = static_cast<unsigned>(rp.rng() % 19);
  const bool is64 = (rp.arch == Arch::X86_64);

  if (choice == 0) {
    // Guarded DIV (unsigned): xor rdx, rdx; or rcx, 1; div rcx (or 32-bit)
    BodyUnit u;
    if (is64 && (rp.rng() % 2)) {
      u.bytes = {0x48, 0x31, 0xD2,        // xor rdx, rdx
                 0x48, 0x83, 0xC9, 0x01,  // or rcx, 1
                 0x48, 0xF7, 0xF1};       // div rcx
      u.tag = "div64";
    } else {
      u.bytes = {0x31, 0xD2,        // xor edx, edx
                 0x83, 0xC9, 0x01,  // or ecx, 1
                 0xF7, 0xF1};       // div ecx
      u.tag = "div32";
    }
    flags_valid = false;
    return u;
  }

  if (choice == 1) {
    // Guarded IDIV (signed): sar rax, 1; or rcx, 3; cqo; idiv rcx (cannot #DE: divisor != 0 and != -1!)
    BodyUnit u;
    if (is64 && (rp.rng() % 2)) {
      u.bytes = {0x48, 0xD1, 0xF8,        // sar rax, 1
                 0x48, 0x83, 0xC9, 0x03,  // or rcx, 3 (never 0, never -1)
                 0x48, 0x99,              // cqo
                 0x48, 0xF7, 0xF9};       // idiv rcx
      u.tag = "idiv64";
    } else {
      u.bytes = {0xD1, 0xF8,        // sar eax, 1
                 0x83, 0xC9, 0x03,  // or ecx, 3
                 0x99,              // cdq
                 0xF7, 0xF9};       // idiv ecx
      u.tag = "idiv32";
    }
    flags_valid = false;
    return u;
  }

  if (choice == 2) {
    if (use_concolic) return std::nullopt;  // SLEIGH BSF/BSR uses an intra-insn P-Code loop
    // Guarded BSF / BSR (nonzero source): or rdx, 1; bsf/bsr rax, rdx
    BodyUnit u;
    bool is_bsr = (rp.rng() % 2) != 0;
    if (is64 && (rp.rng() % 2)) {
      u.bytes = {0x48, 0x83, 0xCA,
                 0x01,  // or rdx, 1
                 0x48, 0x0F, static_cast<uint8_t>(is_bsr ? 0xBD : 0xBC),
                 0xC2};  // bsr/bsf rax, rdx
      u.tag = is_bsr ? "bsr64" : "bsf64";
    } else {
      u.bytes = {0x83, 0xCA,
                 0x01,  // or edx, 1
                 0x0F, static_cast<uint8_t>(is_bsr ? 0xBD : 0xBC),
                 0xC2};  // bsr/bsf eax, edx
      u.tag = is_bsr ? "bsr32" : "bsf32";
    }
    flags_valid = false;
    return u;
  }

  if (choice == 3 && has_stack_frame && is64) {
    // Bounded REP STOSB or REP MOVSB inside [rsp+0..0x40), preserving rdi/rsi
    BodyUnit u;
    bool is_movsb = (rp.rng() % 2) != 0;
    if (is_movsb) {
      u.bytes = {
          0x57, 0x56,                    // push rdi; push rsi
          0x48, 0x8D, 0x7C, 0x24, 0x10,  // lea rdi, [rsp+0x10] (shifted by 16 for 2 pushes)
          0x48, 0x8D, 0x74, 0x24, 0x30,  // lea rsi, [rsp+0x30]
          0x48, 0x83, 0xE1, 0x0F,        // and rcx, 15
          0xFC, 0xF3, 0xA4,              // cld; rep movsb
          0x5E, 0x5F                     // pop rsi; pop rdi
      };
      u.tag = "rep_movsb";
    } else {
      u.bytes = {
          0x57,                          // push rdi
          0x48, 0x8D, 0x7C, 0x24, 0x08,  // lea rdi, [rsp+0x08] (shifted by 8 for push)
          0x48, 0x83, 0xE1, 0x0F,        // and rcx, 15
          0xFC, 0xF3, 0xAA,              // cld; rep stosb
          0x5F                           // pop rdi
      };
      u.tag = "rep_stosb";
    }
    flags_valid = false;
    return u;
  }

  if (choice == 5) {
    // Bounded counted loop (2..6 iterations) using callee-saved RBX/EBX as counter
    // so body instructions freely mutate volatile regs without risking infinite loops.
    uint8_t iters = static_cast<uint8_t>(2 + (rp.rng() % 5));
    bool fv_loop = true;
    std::vector<uint8_t> loop_body;
    size_t n_body = 2 + (rp.rng() % 3);
    for (size_t k = 0; k < n_body; ++k) {
      if (auto sub = generate_one_simple_insn(rp, /*has_stack_frame=*/false, uses_xmm, fv_loop)) {
        loop_body.insert(loop_body.end(), sub->bytes.begin(), sub->bytes.end());
      }
    }
    if (loop_body.empty() || loop_body.size() > 96) return std::nullopt;
    BodyUnit u;
    u.bytes.push_back(0x53);  // push rbx/ebx
    // mov ebx, iters (BB <u32>)
    u.bytes.push_back(0xBB);
    u.bytes.push_back(iters);
    u.bytes.push_back(0);
    u.bytes.push_back(0);
    u.bytes.push_back(0);
    size_t loop_start = u.bytes.size();
    u.bytes.insert(u.bytes.end(), loop_body.begin(), loop_body.end());
    // dec ebx (FF CB) + jnz rel8 (75 <delta>)
    u.bytes.push_back(0xFF);
    u.bytes.push_back(0xCB);
    u.bytes.push_back(0x75);
    int8_t rel = static_cast<int8_t>(static_cast<int>(loop_start) - static_cast<int>(u.bytes.size() + 1));
    u.bytes.push_back(static_cast<uint8_t>(rel));
    u.bytes.push_back(0x5B);  // pop rbx/ebx
    u.tag = "loop_cnt";
    flags_valid = false;
    return u;
  }

  if (choice == 6 && uses_xmm && is64) {
    // Guarded scalar FP SSE: convert bounded 15-bit signed ints -> double/float,
    // run addsd/subsd/mulsd/divsd/cvtsd2ss/cvtss2sd/ucomisd, and convert back via cvttsd2si.
    BodyUnit u;
    // movsx r10d, ax; cvtsi2sd xmm0, r10d; movsx r11d, dx; or r11d, 1; cvtsi2sd xmm1, r11d
    u.bytes = {
        0x44, 0x0F, 0xBF, 0xD0,        // movsx r10d, ax
        0xF2, 0x41, 0x0F, 0x2A, 0xC2,  // cvtsi2sd xmm0, r10d
        0x44, 0x0F, 0xBF, 0xDA,        // movsx r11d, dx
        0x41, 0x83, 0xCB, 0x01,        // or r11d, 1 (never 0!)
        0xF2, 0x41, 0x0F, 0x2A, 0xCB,  // cvtsi2sd xmm1, r11d
    };
    unsigned fop = static_cast<unsigned>(rp.rng() % 5);
    if (fop == 0) {
      u.bytes.insert(u.bytes.end(), {0xF2, 0x0F, 0x58, 0xC1});  // addsd xmm0, xmm1
      u.tag = "fp:addsd";
    } else if (fop == 1) {
      u.bytes.insert(u.bytes.end(), {0xF2, 0x0F, 0x5C, 0xC1});  // subsd xmm0, xmm1
      u.tag = "fp:subsd";
    } else if (fop == 2) {
      u.bytes.insert(u.bytes.end(), {0xF2, 0x0F, 0x59, 0xC1});  // mulsd xmm0, xmm1
      u.tag = "fp:mulsd";
    } else if (fop == 3) {
      u.bytes.insert(u.bytes.end(), {0xF2, 0x0F, 0x5E, 0xC1});  // divsd xmm0, xmm1 (xmm1 != 0)
      u.tag = "fp:divsd";
    } else {
      // Round-trip double -> float -> addss -> double
      u.bytes.insert(u.bytes.end(), {0xF2, 0x0F, 0x5A, 0xC0,    // cvtsd2ss xmm0, xmm0
                                     0xF2, 0x0F, 0x5A, 0xC9,    // cvtsd2ss xmm1, xmm1
                                     0xF3, 0x0F, 0x58, 0xC1,    // addss xmm0, xmm1
                                     0xF3, 0x0F, 0x5A, 0xC0});  // cvtss2sd xmm0, xmm0
      u.tag = "fp:cvt_addss";
    }
    // ucomisd xmm0, xmm1; setb al; movzx r10, al; cvttsd2si rax, xmm0; xor rax, r10
    u.bytes.insert(u.bytes.end(), {0x66, 0x0F, 0x2E, 0xC1,        // ucomisd xmm0, xmm1
                                   0x0F, 0x92, 0xC0,              // setb al
                                   0x4C, 0x0F, 0xB6, 0xD0,        // movzx r10, al
                                   0xF2, 0x48, 0x0F, 0x2C, 0xC0,  // cvttsd2si rax, xmm0
                                   0x4C, 0x31, 0xD0});            // xor rax, r10
    flags_valid = false;
    return u;
  }

  if (choice == 7 && has_stack_frame) {
    // Overlapping partial-width stack store/load aliasing (tests stack_promote & SymMemOverlay)
    BodyUnit u;
    if (is64) {
      uint8_t base = static_cast<uint8_t>(rp.rng() % 0x30);
      u.bytes = {
          0x48,
          0x89,
          0x44,
          0x24,
          base,  // mov [rsp+base], rax
          0x88,
          0x4C,
          0x24,
          static_cast<uint8_t>(base + 1),  // mov [rsp+base+1], cl
          0x66,
          0x89,
          0x54,
          0x24,
          static_cast<uint8_t>(base + 2),  // mov [rsp+base+2], dx
          0x8B,
          0x44,
          0x24,
          base,  // mov eax, [rsp+base]
          0x33,
          0x44,
          0x24,
          static_cast<uint8_t>(base + 1),  // xor eax, [rsp+base+1]
      };
      u.tag = "stack_alias64";
    } else {
      uint8_t base = static_cast<uint8_t>(rp.rng() % 0x14);
      u.bytes = {
          0x89,
          0x44,
          0x24,
          base,  // mov [esp+base], eax
          0x88,
          0x4C,
          0x24,
          static_cast<uint8_t>(base + 1),  // mov [esp+base+1], cl
          0x66,
          0x89,
          0x54,
          0x24,
          static_cast<uint8_t>(base + 2),  // mov [esp+base+2], dx
          0x8B,
          0x44,
          0x24,
          base,  // mov eax, [esp+base]
          0x33,
          0x44,
          0x24,
          static_cast<uint8_t>(base + 1),  // xor eax, [esp+base+1]
      };
      u.tag = "stack_alias32";
    }
    flags_valid = true;
    return u;
  }

  if (choice == 8) {
    // Indexed constant .rdata table load (tests overlay constant folding & PE relocs)
    BodyUnit u;
    if (is64) {
      // mov r10d, ecx; and r10d, 0x3F; mov r11, 0x140002000; xor rax, [r11 + r10*4]
      u.bytes = {
          0x41, 0x89, 0xCA,                                            // mov r10d, ecx
          0x41, 0x83, 0xE2, 0x3F,                                      // and r10d, 0x3F
          0x49, 0xBB, 0x00, 0x20, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00,  // mov r11, 0x140002000
          0x4B, 0x33, 0x04, 0x93,                                      // xor rax, [r11 + r10*4]
      };
      u.tag = "rdata_load64";
    } else {
      // mov edx, ecx; and edx, 0x3F; xor eax, [edx*4 + 0x00402000]
      u.bytes = {
          0x89, 0xCA,                                // mov edx, ecx
          0x83, 0xE2, 0x3F,                          // and edx, 0x3F
          0x33, 0x04, 0x95, 0x00, 0x20, 0x40, 0x00,  // xor eax, [edx*4 + 0x00402000]
      };
      u.tag = "rdata_load32";
    }
    flags_valid = true;
    return u;
  }

  if (choice == 9) {
    // Atomic RMW (XADD / CMPXCHG) & BMI1/BMI2 (ANDN, BLSI, BLSMSK, BLSR, RORX, SHLX, SHRX, SARX)
    const ZydisMachineMode mode = is64 ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
    ZydisEncoderRequest req{};
    req.machine_mode = mode;
    unsigned w = (is64 && (rp.rng() % 2)) ? 64 : 32;
    unsigned sub = static_cast<unsigned>(rp.rng() % 10);
    if (sub == 0) {
      req.mnemonic = ZYDIS_MNEMONIC_XADD;
      req.operand_count = 2;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = rp.pick_reg(w);
    } else if (sub == 1) {
      // Unicorn 2 unconditionally zero-extends RAX on 32-bit cmpxchg even when ZF=1 (CPU leaves RAX intact).
      unsigned cw = is64 ? 64 : 32;
      req.mnemonic = ZYDIS_MNEMONIC_CMPXCHG;
      req.operand_count = 2;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(cw);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = rp.pick_reg(cw);
    } else if (sub == 4) {
      // Unicorn 2.1.4 computes BLSI/BLSMSK CF incorrectly (inverted for BLSI, always 1 for
      // BLSMSK); BLSR agrees with hardware on CF/ZF/SF.
      req.mnemonic = ZYDIS_MNEMONIC_BLSR;
      req.operand_count = 2;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = rp.pick_reg(w);
    } else if (sub == 5) {
      req.mnemonic = ZYDIS_MNEMONIC_RORX;
      req.operand_count = 3;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = rp.pick_reg(w);
      req.operands[2].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
      req.operands[2].imm.u = rp.rng() % w;
    } else {
      static constexpr ZydisMnemonic kBmi3[] = {ZYDIS_MNEMONIC_ANDN, ZYDIS_MNEMONIC_SHLX, ZYDIS_MNEMONIC_SHRX,
                                                ZYDIS_MNEMONIC_SARX};
      req.mnemonic = kBmi3[(sub - 6) % 4];
      req.operand_count = 3;
      req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[0].reg.value = rp.pick_reg(w);
      req.operands[1].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[1].reg.value = rp.pick_reg(w);
      req.operands[2].type = ZYDIS_OPERAND_TYPE_REGISTER;
      req.operands[2].reg.value = rp.pick_reg(w);
    }
    if (auto enc = encode_req(req)) {
      flags_valid = false;
      return BodyUnit{std::move(*enc), std::string("bmi:") + ZydisMnemonicGetString(req.mnemonic)};
    }
    return std::nullopt;
  }

  if (choice == 10) {
    if (!is64 && !use_concolic) return std::nullopt;  // LLVMLifter x86 direct calls use fastcall-style arg layout
    // Direct CALL to internal helper (4-arg or 6-arg Win64; 2-arg or 3-arg x86 cdecl)
    // Re-initializes volatile regs from RAX/EAX post-call so ABI-clobbered regs stay deterministic.
    BodyUnit u;
    if (is64) {
      bool use6 = use_concolic && ((rp.rng() % 2) != 0);
      if (use6) {
        // sub rsp, 0x38; mov [rsp+0x20], r10; mov [rsp+0x28], r11; call rel32(0x140001E40); add rsp, 0x38
        u.bytes = {0x48, 0x83, 0xEC, 0x38, 0x4C, 0x89, 0x54, 0x24, 0x20, 0x4C, 0x89, 0x5C,
                   0x24, 0x28, 0xE8, 0x00, 0x00, 0x00, 0x00, 0x48, 0x83, 0xC4, 0x38};
        u.rel32_patches.push_back(Rel32Patch{15, 0x140001E40ULL});
        u.tag = "call_direct_6arg";
      } else {
        // sub rsp, 0x28; call rel32(0x140001E00); add rsp, 0x28
        u.bytes = {0x48, 0x83, 0xEC, 0x28, 0xE8, 0x00, 0x00, 0x00, 0x00, 0x48, 0x83, 0xC4, 0x28};
        u.rel32_patches.push_back(Rel32Patch{5, 0x140001E00ULL});
        u.tag = "call_direct_4arg";
      }
      // Deterministically re-populate volatile GPRs from RAX:
      // mov rcx, rax; lea rdx, [rax+0x11]; lea r8, [rax+0x22]; lea r9, [rax+0x33]; mov r10, rax; mov r11, rax
      u.bytes.insert(u.bytes.end(), {0x48, 0x89, 0xC1, 0x48, 0x8D, 0x50, 0x11, 0x4C, 0x8D, 0x40, 0x22,
                                     0x4C, 0x8D, 0x48, 0x33, 0x49, 0x89, 0xC2, 0x49, 0x89, 0xC3});
    } else {
      bool use3 = (rp.rng() % 2) != 0;
      if (use3) {
        // push edx; push ecx; push eax; call rel32(0x00401E40); add esp, 12
        u.bytes = {0x52, 0x51, 0x50, 0xE8, 0x00, 0x00, 0x00, 0x00, 0x83, 0xC4, 0x0C};
        u.rel32_patches.push_back(Rel32Patch{4, 0x00401E40ULL});
        u.tag = "call_direct_cdecl3";
      } else {
        // push ecx; push eax; call rel32(0x00401E00); add esp, 8
        u.bytes = {0x51, 0x50, 0xE8, 0x00, 0x00, 0x00, 0x00, 0x83, 0xC4, 0x08};
        u.rel32_patches.push_back(Rel32Patch{3, 0x00401E00ULL});
        u.tag = "call_direct_cdecl2";
      }
      // lea ecx, [eax+0x11]; lea edx, [eax+0x22]
      u.bytes.insert(u.bytes.end(), {0x8D, 0x48, 0x11, 0x8D, 0x50, 0x22});
    }
    if (uses_xmm) {
      append_xmm_init(rp.arch, u.bytes);
    }
    flags_valid = false;
    return u;
  }

  if (choice == 11) {
    if (!use_concolic) return std::nullopt;
    // Indirect CALL via register or .rdata function pointer table
    BodyUnit u;
    bool via_mem = (rp.rng() % 2) != 0;
    if (is64) {
      if (via_mem) {
        // sub rsp, 0x28; mov r10, 0x140002100; call qword ptr [r10]; add rsp, 0x28
        u.bytes = {0x48, 0x83, 0xEC, 0x28, 0x49, 0xBA, 0x00, 0x21, 0x00, 0x40, 0x01,
                   0x00, 0x00, 0x00, 0x41, 0xFF, 0x12, 0x48, 0x83, 0xC4, 0x28};
        u.tag = "call_indirect_mem";
      } else {
        // sub rsp, 0x28; mov r10, 0x140001E00; call r10; add rsp, 0x28
        u.bytes = {0x48, 0x83, 0xEC, 0x28, 0x49, 0xBA, 0x00, 0x1E, 0x00, 0x40, 0x01,
                   0x00, 0x00, 0x00, 0x41, 0xFF, 0xD2, 0x48, 0x83, 0xC4, 0x28};
        u.tag = "call_indirect_reg";
      }
      u.bytes.insert(u.bytes.end(), {0x48, 0x89, 0xC1, 0x48, 0x8D, 0x50, 0x11, 0x4C, 0x8D, 0x40, 0x22,
                                     0x4C, 0x8D, 0x48, 0x33, 0x49, 0x89, 0xC2, 0x49, 0x89, 0xC3});
    } else {
      if (via_mem) {
        // push ecx; push eax; call dword ptr [0x00402100]; add esp, 8
        u.bytes = {0x51, 0x50, 0xFF, 0x15, 0x00, 0x21, 0x40, 0x00, 0x83, 0xC4, 0x08};
        u.tag = "call_indirect_mem";
      } else {
        // push ecx; push eax; mov edx, 0x00401E00; call edx; add esp, 8
        u.bytes = {0x51, 0x50, 0xBA, 0x00, 0x1E, 0x40, 0x00, 0xFF, 0xD2, 0x83, 0xC4, 0x08};
        u.tag = "call_indirect_reg";
      }
      u.bytes.insert(u.bytes.end(), {0x8D, 0x48, 0x11, 0x8D, 0x50, 0x22});
    }
    if (uses_xmm) {
      append_xmm_init(rp.arch, u.bytes);
    }
    flags_valid = false;
    return u;
  }

  if (choice == 12) {
    // Mutable .data global read-modify-write + aliased store/reload
    BodyUnit u;
    uint32_t off = static_cast<uint32_t>((rp.rng() % 7) * 8);  // 0..48 inside first 64B of .data
    if (is64) {
      uint64_t va = 0x140003000ULL + off;
      // mov r10, va; xor rax, [r10]; add [r10], rdx; mov r11, [r10]; xor rax, r11
      u.bytes = {0x49, 0xBA};
      for (int b = 0; b < 8; ++b)
        u.bytes.push_back(static_cast<uint8_t>((va >> (b * 8)) & 0xFF));
      u.bytes.insert(u.bytes.end(), {0x49, 0x33, 0x02,    // xor rax, [r10]
                                     0x49, 0x01, 0x12,    // add [r10], rdx
                                     0x4D, 0x8B, 0x1A,    // mov r11, [r10]
                                     0x4C, 0x31, 0xD8});  // xor rax, r11
      u.tag = "data_rw64";
    } else {
      uint32_t va = 0x00403000U + off;
      // mov edx, va; xor eax, [edx]; add [edx], ecx; xor eax, [edx]
      u.bytes = {0xBA};
      for (int b = 0; b < 4; ++b)
        u.bytes.push_back(static_cast<uint8_t>((va >> (b * 8)) & 0xFF));
      u.bytes.insert(u.bytes.end(), {0x33, 0x02,    // xor eax, [edx]
                                     0x01, 0x0A,    // add [edx], ecx
                                     0x33, 0x02});  // xor eax, [edx]
      u.tag = "data_rw32";
    }
    flags_valid = false;
    return u;
  }

  if (choice == 13) {
    if (!use_concolic) return std::nullopt;
    // PC-relative push+ret trampoline: call $+5; add [rsp/esp], delta; ret; <dead>; xor rax/eax, 0x33
    BodyUnit u;
    if (is64) {
      u.bytes = {0xE8, 0x00, 0x00, 0x00, 0x00,  // call $+5
                 0x48, 0x83, 0x04, 0x24, 0x09,  // add qword ptr [rsp], 9
                 0xC3,                          // ret
                 0x90, 0x90, 0x90,              // dead bytes
                 0x48, 0x83, 0xF0, 0x33};       // xor rax, 0x33
    } else {
      u.bytes = {0xE8, 0x00, 0x00, 0x00, 0x00,  // call $+5
                 0x83, 0x04, 0x24, 0x08,        // add dword ptr [esp], 8
                 0xC3,                          // ret
                 0x90, 0x90, 0x90,              // dead bytes
                 0x83, 0xF0, 0x33};             // xor eax, 0x33
    }
    u.tag = "push_ret_tramp";
    flags_valid = false;
    return u;
  }

  if (choice == 14) {
    if (!use_concolic) return std::nullopt;
    // Self-contained 4-way PC-relative inline jump table switch
    BodyUnit u;
    if (is64) {
      u.bytes = {
          0x49,
          0x89,
          0xCA,  // mov r10, rcx
          0x49,
          0x83,
          0xE2,
          0x03,  // and r10, 3
          0x4C,
          0x8D,
          0x1D,
          0x0A,
          0x00,
          0x00,
          0x00,  // lea r11, [rip + 10] (-> tbl)
          0x4F,
          0x63,
          0x14,
          0x93,  // movsxd r10, dword ptr [r11 + r10*4]
          0x4D,
          0x01,
          0xD3,  // add r11, r10
          0x41,
          0xFF,
          0xE3,  // jmp r11
          // tbl (16 bytes): offsets relative to tbl -> 16, 22, 27, 33
          16,
          0,
          0,
          0,
          22,
          0,
          0,
          0,
          27,
          0,
          0,
          0,
          33,
          0,
          0,
          0,
          // case0 (offset 16..22): add rax, 0x11; jmp +15
          0x48,
          0x83,
          0xC0,
          0x11,
          0xEB,
          0x0F,
          // case1 (offset 22..27): xor rax, rdx; jmp +10
          0x48,
          0x31,
          0xD0,
          0xEB,
          0x0A,
          // case2 (offset 27..33): sub rax, 0x22; jmp +4
          0x48,
          0x83,
          0xE8,
          0x22,
          0xEB,
          0x04,
          // case3 (offset 33..37): imul rax, rax, 3
          0x48,
          0x6B,
          0xC0,
          0x03,
      };
    } else {
      u.bytes = {
          0x53,  // push ebx
          0xE8,
          0x00,
          0x00,
          0x00,
          0x00,  // call $+5
          0x5B,  // pop ebx (base = VA of pop ebx)
          0x89,
          0xC8,  // mov eax, ecx
          0x83,
          0xE0,
          0x03,  // and eax, 3
          0x8B,
          0x44,
          0x83,
          0x0E,  // mov eax, [ebx + eax*4 + 14]
          0x01,
          0xC3,  // add ebx, eax
          0xFF,
          0xE3,  // jmp ebx
          // tbl at base+14 (16 bytes): offsets relative to base -> 30, 35, 39, 44
          30,
          0,
          0,
          0,
          35,
          0,
          0,
          0,
          39,
          0,
          0,
          0,
          44,
          0,
          0,
          0,
          // case0 (base+30..35): add eax, 0x11; jmp +12
          0x83,
          0xC0,
          0x11,
          0xEB,
          0x0C,
          // case1 (base+35..39): xor eax, edx; jmp +8
          0x31,
          0xD0,
          0xEB,
          0x08,
          // case2 (base+39..44): sub eax, 0x22; jmp +3
          0x83,
          0xE8,
          0x22,
          0xEB,
          0x03,
          // case3 (base+44..47): imul eax, eax, 3
          0x6B,
          0xC0,
          0x03,
          // end (base+47): pop ebx
          0x5B,
      };
    }
    u.tag = "jump_table_switch";
    flags_valid = false;
    return u;
  }

  if (choice == 15) {
    // Small 3-state bounded OLLVM-style CFF state-machine dispatcher loop
    BodyUnit u;
    if (is64) {
      u.bytes = {
          0x41, 0xBA, 0x01, 0x00, 0x00, 0x00,  // mov r10d, 1
          // disp (off 6):
          0x41, 0x83, 0xFA, 0x01, 0x74, 0x0E,  // cmp r10d, 1; je st1 (off 26)
          0x41, 0x83, 0xFA, 0x02, 0x74, 0x17,  // cmp r10d, 2; je st2 (off 41)
          0x41, 0x83, 0xFA, 0x03, 0x74, 0x20,  // cmp r10d, 3; je st3 (off 56)
          0xEB, 0x26,                          // jmp exit (off 64)
          // st1 (off 26..41):
          0x48, 0x01, 0xC8,                    // add rax, rcx
          0x48, 0x83, 0xF0, 0x5A,              // xor rax, 0x5A
          0x41, 0xBA, 0x02, 0x00, 0x00, 0x00,  // mov r10d, 2
          0xEB, 0xDD,                          // jmp disp (6 - 41 = -35)
          // st2 (off 41..56):
          0x48, 0x31, 0xD0,                    // xor rax, rdx
          0x48, 0xC1, 0xC0, 0x03,              // rol rax, 3
          0x41, 0xBA, 0x03, 0x00, 0x00, 0x00,  // mov r10d, 3
          0xEB, 0xCE,                          // jmp disp (6 - 56 = -50)
          // st3 (off 56..64):
          0x4C, 0x01, 0xC0,  // add rax, r8
          0x41, 0x31, 0xD2,  // xor r10d, r10d
          0xEB, 0xC6,        // jmp disp (6 - 64 = -58)
      };
    } else {
      u.bytes = {
          0x53,                          // push ebx
          0xBB, 0x01, 0x00, 0x00, 0x00,  // mov ebx, 1
          // disp (off 6):
          0x83, 0xFB, 0x01, 0x74, 0x0C,  // cmp ebx, 1; je st1 (off 23)
          0x83, 0xFB, 0x02, 0x74, 0x13,  // cmp ebx, 2; je st2 (off 35)
          0x83, 0xFB, 0x03, 0x74, 0x1A,  // cmp ebx, 3; je st3 (off 47)
          0xEB, 0x1E,                    // jmp exit (off 53)
          // st1 (off 23..35):
          0x01, 0xC8,                    // add eax, ecx
          0x83, 0xF0, 0x5A,              // xor eax, 0x5A
          0xBB, 0x02, 0x00, 0x00, 0x00,  // mov ebx, 2
          0xEB, 0xE3,                    // jmp disp (6 - 35 = -29)
          // st2 (off 35..47):
          0x31, 0xD0,                    // xor eax, edx
          0xC1, 0xC0, 0x03,              // rol eax, 3
          0xBB, 0x03, 0x00, 0x00, 0x00,  // mov ebx, 3
          0xEB, 0xD7,                    // jmp disp (6 - 47 = -41)
          // st3 (off 47..53):
          0x03, 0xC1,  // add eax, ecx
          0x31, 0xDB,  // xor ebx, ebx
          0xEB, 0xD1,  // jmp disp (6 - 53 = -47)
          // exit (off 53):
          0x5B,  // pop ebx
      };
    }
    u.tag = "cff_state_machine";
    flags_valid = false;
    return u;
  }

  if (choice == 16 && uses_xmm) {
    // Packed 128-bit SSE2 SIMD ops OR guarded FP UCOMISD/UCOMISS + SETcc!
    BodyUnit u;
    if ((rp.rng() % 2) == 0) {
      // Packed 128-bit integer SSE2 sequence on xmm0..xmm3:
      // paddd xmm0, xmm1; pshufd xmm1, xmm2, 0xB1; pslld xmm1, 3; pxor xmm0, xmm1; pcmpeqd xmm2, xmm3; pand xmm0, xmm2
      unsigned sub = static_cast<unsigned>(rp.rng() % 4);
      if (sub == 0) {
        u.bytes = {0x66, 0x0F, 0xFE, 0xC1,        // paddd xmm0, xmm1
                   0x66, 0x0F, 0x70, 0xCA, 0xB1,  // pshufd xmm1, xmm2, 0xB1
                   0x66, 0x0F, 0x72, 0xF1, 0x03,  // pslld xmm1, 3
                   0x66, 0x0F, 0xEF, 0xC1};       // pxor xmm0, xmm1
        u.tag = "simd_paddd_pshufd";
      } else if (sub == 1) {
        u.bytes = {0x66, 0x0F, 0xFA, 0xC2,        // psubd xmm0, xmm2
                   0x66, 0x0F, 0x72, 0xD0, 0x05,  // psrld xmm0, 5
                   0x66, 0x0F, 0x62, 0xC3,        // punpckldq xmm0, xmm3
                   0x66, 0x0F, 0xEB, 0xC1};       // por xmm0, xmm1
        u.tag = "simd_psubd_punpck";
      } else if (sub == 2) {
        u.bytes = {0x66, 0x0F, 0x76, 0xCA,   // pcmpeqd xmm1, xmm2
                   0x66, 0x0F, 0xDB, 0xC1,   // pand xmm0, xmm1
                   0x66, 0x0F, 0xD4, 0xC3};  // paddq xmm0, xmm3
        u.tag = "simd_pcmpeqd_paddq";
      } else {
        u.bytes = {0x66, 0x0F, 0xF4, 0xC1,        // pmuludq xmm0, xmm1
                   0x66, 0x0F, 0x73, 0xD8, 0x04,  // psrldq xmm0, 4
                   0x66, 0x0F, 0xEF, 0xC2};       // pxor xmm0, xmm2
        u.tag = "simd_pmuludq_psrldq";
      }
      return u;
    } else {
      // Guarded finite FP comparison: cvtsi2sd xmm0, eax; cvtsi2sd xmm1, ecx; ucomisd xmm0, xmm1; seta/setb/sete cl;
      // movzx eax, cl
      static constexpr uint8_t kSetOps[] = {0x97, 0x92, 0x94, 0x93, 0x96};  // seta, setb, sete, setae, setbe
      uint8_t set_op = kSetOps[rp.rng() % 5];
      bool is_f64 = (rp.rng() % 2) != 0;
      if (is_f64) {
        u.bytes = {0xF2, 0x0F,   0x2A, 0xC0,  // cvtsi2sd xmm0, eax
                   0xF2, 0x0F,   0x2A, 0xC9,  // cvtsi2sd xmm1, ecx
                   0x66, 0x0F,   0x2E, 0xC1,  // ucomisd xmm0, xmm1
                   0x0F, set_op, 0xC1,        // setcc cl
                   0x0F, 0xB6,   0xC9,        // movzx ecx, cl
                   0x31, 0xC8};               // xor eax, ecx
        u.tag = "fp_ucomisd_setcc";
      } else {
        u.bytes = {0xF3, 0x0F,   0x2A, 0xC0,  // cvtsi2ss xmm0, eax
                   0xF3, 0x0F,   0x2A, 0xC9,  // cvtsi2ss xmm1, ecx
                   0x0F, 0x2E,   0xC1,        // ucomiss xmm0, xmm1
                   0x0F, set_op, 0xC1,        // setcc cl
                   0x0F, 0xB6,   0xC9,        // movzx ecx, cl
                   0x31, 0xC8};               // xor eax, ecx
        u.tag = "fp_ucomiss_setcc";
      }
      flags_valid = false;
      return u;
    }
  }

  if (choice == 17 && has_stack_frame) {
    // 80-bit x87 FPU arithmetic on exact 16-bit signed integer inputs (no rounding ambiguity, no overflow):
    // movsx eax, ax; mov [rsp/esp], eax; movsx edx, dx; mov [rsp/esp+4], edx;
    // fild dword [rsp/esp]; fild dword [rsp/esp+4]; faddp/fsubp/fmulp; fistp dword [rsp/esp]; xor eax, [rsp/esp]
    BodyUnit u;
    u.bytes = {
        0x0F, 0xBF, 0xC0,        // movsx eax, ax
        0x89, 0x04, 0x24,        // mov dword ptr [rsp/esp], eax
        0x0F, 0xBF, 0xD2,        // movsx edx, dx
        0x89, 0x54, 0x24, 0x04,  // mov dword ptr [rsp/esp+4], edx
        0xDB, 0x04, 0x24,        // fild dword ptr [rsp/esp]
        0xDB, 0x44, 0x24, 0x04,  // fild dword ptr [rsp/esp+4]
    };
    unsigned fop = static_cast<unsigned>(rp.rng() % 3);
    if (fop == 0) {
      u.bytes.insert(u.bytes.end(), {0xDE, 0xC1});  // faddp st(1), st(0)
      u.tag = "x87_faddp";
    } else if (fop == 1) {
      u.bytes.insert(u.bytes.end(), {0xDE, 0xE9});  // fsubp st(1), st(0)
      u.tag = "x87_fsubp";
    } else {
      u.bytes.insert(u.bytes.end(), {0xDE, 0xC9});  // fmulp st(1), st(0)
      u.tag = "x87_fmulp";
    }
    u.bytes.insert(u.bytes.end(), {
                                      0xDB, 0x1C, 0x24,  // fistp dword ptr [rsp/esp]
                                      0x33, 0x04, 0x24,  // xor eax, dword ptr [rsp/esp]
                                  });
    flags_valid = false;
    return u;
  }

  if (choice == 18 && uses_xmm && is64) {
    // 256-bit AVX2 integer SIMD on ymm0..ymm2, extracting upper 128-bit lane back into xmm0/eax
    BodyUnit u;
    u.bytes = {
        0xC4, 0xE2, 0x7D, 0x58, 0xC0,  // vpbroadcastd ymm0, xmm0
        0xC4, 0xE2, 0x7D, 0x58, 0xC9,  // vpbroadcastd ymm1, xmm1
        0xC4, 0xE2, 0x7D, 0x58, 0xD2,  // vpbroadcastd ymm2, xmm2
    };
    unsigned vop = static_cast<unsigned>(rp.rng() % 3);
    if (vop == 0) {
      u.bytes.insert(u.bytes.end(), {0xC5, 0xFD, 0xFE, 0xC1,    // vpaddd ymm0, ymm0, ymm1
                                     0xC5, 0xFD, 0xEF, 0xC2});  // vpxor ymm0, ymm0, ymm2
      u.tag = "avx2_vpaddd_vpxor";
    } else if (vop == 1) {
      u.bytes.insert(u.bytes.end(), {0xC5, 0xFD, 0xFA, 0xC1,    // vpsubd ymm0, ymm0, ymm1
                                     0xC5, 0xFD, 0xEB, 0xC2});  // vpor ymm0, ymm0, ymm2
      u.tag = "avx2_vpsubd_vpor";
    } else {
      u.bytes.insert(u.bytes.end(), {0xC5, 0xFD, 0xDB, 0xC1,    // vpand ymm0, ymm0, ymm1
                                     0xC5, 0xFD, 0xFE, 0xC2});  // vpaddd ymm0, ymm0, ymm2
      u.tag = "avx2_vpand_vpaddd";
    }
    u.bytes.insert(u.bytes.end(), {
                                      0xC4, 0xE3, 0x7D, 0x39, 0xC0, 0x01,  // vextracti128 xmm0, ymm0, 1
                                      0x66, 0x0F, 0x7E, 0xC2,              // movd edx, xmm0
                                      0x31, 0xD0,                          // xor eax, edx
                                      0xC5, 0xF8, 0x77,                    // vzeroupper
                                  });
    flags_valid = false;
    return u;
  }

  // choice == 4 (or fallback): Self-contained multi-block diamond Jcc CFG!
  //   cmp rA, rB
  //   jcc +len(else_blk + jmp)
  //   <else_blk (1..3 insns)>
  //   jmp +len(then_blk)
  //   <then_blk (1..3 insns)>
  {
    std::vector<uint8_t> cmp_bytes;
    if (is64) {
      cmp_bytes = {0x48, 0x39, 0xD0};  // cmp rax, rdx
    } else {
      cmp_bytes = {0x39, 0xD0};  // cmp eax, edx
    }
    bool fv_else = true;
    bool fv_then = true;
    std::vector<uint8_t> else_bytes, then_bytes;
    size_t n_else = 1 + (rp.rng() % 3);
    size_t n_then = 1 + (rp.rng() % 3);
    for (size_t k = 0; k < n_else; ++k) {
      if (auto sub = generate_one_simple_insn(rp, has_stack_frame, uses_xmm, fv_else)) {
        else_bytes.insert(else_bytes.end(), sub->bytes.begin(), sub->bytes.end());
      }
    }
    for (size_t k = 0; k < n_then; ++k) {
      if (auto sub = generate_one_simple_insn(rp, has_stack_frame, uses_xmm, fv_then)) {
        then_bytes.insert(then_bytes.end(), sub->bytes.begin(), sub->bytes.end());
      }
    }
    if (else_bytes.empty() || then_bytes.empty() || else_bytes.size() + 2 > 120 || then_bytes.size() > 120) {
      return std::nullopt;
    }

    static constexpr uint8_t kJccShortOpcodes[] = {0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77,
                                                   0x78, 0x79, 0x7A, 0x7B, 0x7C, 0x7D, 0x7E, 0x7F};
    uint8_t jcc_op = kJccShortOpcodes[rp.rng() % 16];

    BodyUnit u;
    u.bytes.insert(u.bytes.end(), cmp_bytes.begin(), cmp_bytes.end());
    u.bytes.push_back(jcc_op);
    u.bytes.push_back(static_cast<uint8_t>(else_bytes.size() + 2));  // skip else_bytes + 2-byte jmp
    u.bytes.insert(u.bytes.end(), else_bytes.begin(), else_bytes.end());
    u.bytes.push_back(0xEB);  // jmp rel8
    u.bytes.push_back(static_cast<uint8_t>(then_bytes.size()));
    u.bytes.insert(u.bytes.end(), then_bytes.begin(), then_bytes.end());
    u.tag = "diamond_jcc";
    flags_valid = fv_else && fv_then;
    return u;
  }
}

GeneratedFunc generate_random_func(Arch arch, std::mt19937_64& rng, size_t min_insns, size_t max_insns,
                                   bool use_concolic) {
  GeneratedFunc gf;
  gf.has_stack_frame = (rng() % 3) != 0;
  gf.uses_xmm = (rng() % 2) == 0;

  RegPool rp{arch, rng};
  const size_t n = min_insns + (rng() % (max_insns - min_insns + 1));
  bool flags_valid = true;

  for (size_t i = 0; i < n; ++i) {
    if ((rng() % 4) == 0) {
      if (auto u = generate_compound_unit(rp, gf.has_stack_frame, gf.uses_xmm, use_concolic, flags_valid)) {
        gf.body.push_back(std::move(*u));
        continue;
      }
    }
    if (auto u = generate_one_simple_insn(rp, gf.has_stack_frame, gf.uses_xmm, flags_valid)) {
      gf.body.push_back(std::move(*u));
    }
  }
  return gf;
}

struct CorpusCodeSection {
  VA base_va = 0;
  std::vector<uint8_t> bytes;
  std::vector<size_t> entry_offsets;
};

struct CorpusBinary {
  std::string name;
  std::vector<CorpusCodeSection> sections;
};

uint16_t rd_le16(const std::vector<uint8_t>& b, size_t off) {
  uint16_t v = 0;
  std::memcpy(&v, b.data() + off, sizeof(v));
  return v;
}

uint32_t rd_le32(const std::vector<uint8_t>& b, size_t off) {
  uint32_t v = 0;
  std::memcpy(&v, b.data() + off, sizeof(v));
  return v;
}

uint64_t rd_le64(const std::vector<uint8_t>& b, size_t off) {
  uint64_t v = 0;
  std::memcpy(&v, b.data() + off, sizeof(v));
  return v;
}

void scan_prologue_offsets(Arch arch, const std::vector<uint8_t>& bytes, std::vector<size_t>& out) {
  const size_t n = bytes.size();
  if (n < 4) return;
  if (arch == Arch::X86_64) {
    for (size_t i = 0; i + 4 <= n; ++i) {
      const uint8_t b0 = bytes[i];
      const uint8_t b1 = bytes[i + 1];
      const uint8_t b2 = bytes[i + 2];
      const uint8_t b3 = bytes[i + 3];
      // endbr64
      if (b0 == 0xF3 && b1 == 0x0F && b2 == 0x1E && b3 == 0xFA) {
        out.push_back(i);
        continue;
      }
      // push rbp; mov rbp, rsp
      if (b0 == 0x55 && b1 == 0x48 && b2 == 0x89 && b3 == 0xE5) {
        out.push_back(i);
        continue;
      }
      // sub rsp, imm8 / sub rsp, imm32 (MSVC frameless x64 prologues, aligned to 16 bytes)
      if ((i & 0xF) == 0 && b0 == 0x48 && (b1 == 0x83 || b1 == 0x81) && b2 == 0xEC) {
        out.push_back(i);
        continue;
      }
      // mov [rsp+disp8], rbx (MSVC x64 prologue, aligned to 16 bytes)
      if ((i & 0xF) == 0 && b0 == 0x48 && b1 == 0x89 && b2 == 0x5C && b3 == 0x24) {
        out.push_back(i);
        continue;
      }
    }
  } else {
    for (size_t i = 0; i + 4 <= n; ++i) {
      const uint8_t b0 = bytes[i];
      const uint8_t b1 = bytes[i + 1];
      const uint8_t b2 = bytes[i + 2];
      const uint8_t b3 = bytes[i + 3];
      // endbr32
      if (b0 == 0xF3 && b1 == 0x0F && b2 == 0x1E && b3 == 0xFB) {
        out.push_back(i);
        continue;
      }
      // push ebp; mov ebp, esp (GCC/Clang 55 89 e5 or MSVC 55 8b ec)
      if (b0 == 0x55 && ((b1 == 0x89 && b2 == 0xE5) || (b1 == 0x8B && b2 == 0xEC))) {
        out.push_back(i);
        continue;
      }
      // mov edi, edi; push ebp; mov ebp, esp (MSVC hotpatchable x86 prologue)
      if (i + 5 <= n && b0 == 0x8B && b1 == 0xFF && b2 == 0x55 && b3 == 0x8B && bytes[i + 4] == 0xEC) {
        out.push_back(i);
        continue;
      }
    }
  }
}

void finalize_entry_offsets(CorpusCodeSection& sec) {
  std::sort(sec.entry_offsets.begin(), sec.entry_offsets.end());
  sec.entry_offsets.erase(std::unique(sec.entry_offsets.begin(), sec.entry_offsets.end()), sec.entry_offsets.end());
}

std::optional<CorpusBinary> load_pe_corpus_binary(const std::string& path, const std::string& display_name, Arch arch) {
  constexpr uint64_t kMaxSectionBytes = 16ULL * 1024ULL * 1024ULL;
  try {
    auto img = PEImage::load_file(path);
    if (!img || img->arch() != arch) return std::nullopt;

    CorpusBinary bin;
    bin.name = display_name;
    for (const auto& sec : img->sections()) {
      if (!has_perm(sec.perm, MemPerm::Exec)) continue;
      uint64_t sz = (sec.raw_size > 0 && sec.virtual_size > 0) ? std::min(sec.raw_size, sec.virtual_size)
                                                               : std::max(sec.raw_size, sec.virtual_size);
      if (sz < 16) continue;
      sz = std::min(sz, kMaxSectionBytes);
      auto data = img->read(sec.va, static_cast<size_t>(sz));
      if (!data || data->size() < 16) continue;

      CorpusCodeSection cs;
      cs.base_va = sec.va;
      cs.bytes = std::move(*data);
      const VA sec_end = cs.base_va + cs.bytes.size();

      auto add_va = [&](VA va) {
        if (va >= cs.base_va && va + 4 <= sec_end) {
          cs.entry_offsets.push_back(static_cast<size_t>(va - cs.base_va));
        }
      };
      add_va(img->entry_point());
      for (const auto& pd : img->pdata_entries())
        add_va(pd.start_va);
      for (const auto& ex : img->exports())
        add_va(ex.va);
      if (cs.entry_offsets.size() < 64) {
        scan_prologue_offsets(arch, cs.bytes, cs.entry_offsets);
      }
      finalize_entry_offsets(cs);
      if (!cs.entry_offsets.empty()) {
        bin.sections.push_back(std::move(cs));
      }
    }
    if (bin.sections.empty()) return std::nullopt;
    return bin;
  } catch (...) {
    return std::nullopt;
  }
}

std::optional<CorpusBinary> load_elf_corpus_binary(const std::string& path, const std::string& display_name,
                                                   Arch arch) {
  constexpr size_t kMaxFileBytes = 64ULL * 1024ULL * 1024ULL;
  constexpr uint64_t kMaxSectionBytes = 16ULL * 1024ULL * 1024ULL;

  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) return std::nullopt;
  auto fsize_pos = ifs.tellg();
  if (fsize_pos < 64 || static_cast<size_t>(fsize_pos) > kMaxFileBytes) return std::nullopt;
  std::vector<uint8_t> buf(static_cast<size_t>(fsize_pos));
  ifs.seekg(0);
  if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) return std::nullopt;

  if (buf[0] != 0x7F || buf[1] != 'E' || buf[2] != 'L' || buf[3] != 'F') return std::nullopt;
  const uint8_t ei_class = buf[4];
  const uint8_t ei_data = buf[5];
  if (ei_data != 1) return std::nullopt;  // little-endian only
  const bool want64 = (arch == Arch::X86_64);
  if (want64 && ei_class != 2) return std::nullopt;
  if (!want64 && ei_class != 1) return std::nullopt;
  const uint16_t e_machine = rd_le16(buf, 18);
  if (want64 && e_machine != 62) return std::nullopt;  // EM_X86_64
  if (!want64 && e_machine != 3) return std::nullopt;  // EM_386

  const uint64_t e_shoff = want64 ? rd_le64(buf, 40) : rd_le32(buf, 32);
  const uint16_t e_shentsize = want64 ? rd_le16(buf, 58) : rd_le16(buf, 46);
  const uint16_t e_shnum = want64 ? rd_le16(buf, 60) : rd_le16(buf, 48);
  const uint16_t min_shent = want64 ? 64 : 40;
  if (e_shoff == 0 || e_shnum == 0 || e_shentsize < min_shent) return std::nullopt;
  if (e_shoff > buf.size() || static_cast<uint64_t>(e_shnum) * e_shentsize > buf.size() - e_shoff) {
    return std::nullopt;
  }

  struct ShdrInfo {
    uint32_t type = 0;
    uint64_t flags = 0;
    uint64_t addr = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint64_t entsize = 0;
  };
  std::vector<ShdrInfo> shdrs(e_shnum);
  for (uint16_t i = 0; i < e_shnum; ++i) {
    const size_t off = static_cast<size_t>(e_shoff + static_cast<uint64_t>(i) * e_shentsize);
    if (want64) {
      shdrs[i].type = rd_le32(buf, off + 4);
      shdrs[i].flags = rd_le64(buf, off + 8);
      shdrs[i].addr = rd_le64(buf, off + 16);
      shdrs[i].offset = rd_le64(buf, off + 24);
      shdrs[i].size = rd_le64(buf, off + 32);
      shdrs[i].entsize = rd_le64(buf, off + 56);
    } else {
      shdrs[i].type = rd_le32(buf, off + 4);
      shdrs[i].flags = rd_le32(buf, off + 8);
      shdrs[i].addr = rd_le32(buf, off + 12);
      shdrs[i].offset = rd_le32(buf, off + 16);
      shdrs[i].size = rd_le32(buf, off + 20);
      shdrs[i].entsize = rd_le32(buf, off + 36);
    }
  }

  // Collect STT_FUNC symbol VAs keyed by section index.
  std::unordered_map<uint16_t, std::vector<VA>> sym_vas_by_sec;
  const uint64_t min_sym_size = want64 ? 24 : 16;
  for (const auto& sh : shdrs) {
    if (sh.type != 2 && sh.type != 11) continue;  // SHT_SYMTAB or SHT_DYNSYM
    if (sh.entsize < min_sym_size || sh.offset > buf.size() || sh.size > buf.size() - sh.offset) continue;
    const uint64_t count = sh.size / sh.entsize;
    for (uint64_t k = 0; k < count; ++k) {
      const size_t soff = static_cast<size_t>(sh.offset + k * sh.entsize);
      uint8_t st_info = want64 ? buf[soff + 4] : buf[soff + 12];
      uint16_t st_shndx = want64 ? rd_le16(buf, soff + 6) : rd_le16(buf, soff + 14);
      uint64_t st_value = want64 ? rd_le64(buf, soff + 8) : rd_le32(buf, soff + 4);
      if ((st_info & 0x0F) == 2 && st_shndx < e_shnum) {  // STT_FUNC
        sym_vas_by_sec[st_shndx].push_back(st_value);
      }
    }
  }

  CorpusBinary bin;
  bin.name = display_name;
  for (uint16_t i = 0; i < e_shnum; ++i) {
    const auto& sh = shdrs[i];
    if (sh.type != 1 || (sh.flags & 0x4ULL) == 0) continue;  // SHT_PROGBITS | SHF_EXECINSTR
    if (sh.size < 16 || sh.offset > buf.size() || sh.size > buf.size() - sh.offset) continue;
    const size_t len = static_cast<size_t>(std::min(sh.size, kMaxSectionBytes));
    CorpusCodeSection cs;
    cs.base_va = sh.addr;
    cs.bytes.assign(buf.begin() + static_cast<ptrdiff_t>(sh.offset),
                    buf.begin() + static_cast<ptrdiff_t>(sh.offset + len));

    if (auto it = sym_vas_by_sec.find(i); it != sym_vas_by_sec.end()) {
      for (VA va : it->second) {
        if (va >= cs.base_va && va + 4 <= cs.base_va + cs.bytes.size()) {
          cs.entry_offsets.push_back(static_cast<size_t>(va - cs.base_va));
        }
      }
    }
    if (cs.entry_offsets.size() < 64) {
      scan_prologue_offsets(arch, cs.bytes, cs.entry_offsets);
    }
    finalize_entry_offsets(cs);
    if (!cs.entry_offsets.empty()) {
      bin.sections.push_back(std::move(cs));
    }
  }
  if (bin.sections.empty()) return std::nullopt;
  return bin;
}

std::vector<CorpusBinary> load_corpus_executables(const std::vector<std::string>& paths, Arch arch, size_t max_files,
                                                  uint64_t seed) {
  std::vector<std::filesystem::path> candidates;
  std::error_code ec;
  for (const auto& p_str : paths) {
    std::filesystem::path p(p_str);
    if (std::filesystem::is_regular_file(p, ec)) {
      candidates.push_back(p);
    } else if (std::filesystem::is_directory(p, ec)) {
      std::filesystem::recursive_directory_iterator it(p, std::filesystem::directory_options::skip_permission_denied,
                                                       ec);
      std::filesystem::recursive_directory_iterator end;
      while (it != end && !ec) {
        std::error_code f_ec;
        if (!it->is_symlink(f_ec) && it->is_regular_file(f_ec)) {
          candidates.push_back(it->path());
        }
        it.increment(ec);
      }
    }
  }
  std::sort(candidates.begin(), candidates.end());
  candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
  std::mt19937_64 shuffle_rng(seed ^ 0xC0FFEE123456789BULL);
  std::shuffle(candidates.begin(), candidates.end(), shuffle_rng);

  std::vector<CorpusBinary> loaded;
  for (const auto& cp : candidates) {
    if (loaded.size() >= max_files) break;
    std::ifstream peek(cp, std::ios::binary);
    if (!peek) continue;
    uint8_t magic[4]{};
    if (!peek.read(reinterpret_cast<char*>(magic), 4)) continue;
    peek.close();

    std::string disp = cp.filename().string();
    std::optional<CorpusBinary> bin;
    if (magic[0] == 'M' && magic[1] == 'Z') {
      bin = load_pe_corpus_binary(cp.string(), disp, arch);
    } else if (magic[0] == 0x7F && magic[1] == 'E' && magic[2] == 'L' && magic[3] == 'F') {
      bin = load_elf_corpus_binary(cp.string(), disp, arch);
    }
    if (bin) {
      loaded.push_back(std::move(*bin));
    }
  }
  return loaded;
}

bool is_allowed_corpus_category(const ZydisDecodedInstruction& zinsn) {
  if (zinsn.mnemonic == ZYDIS_MNEMONIC_LEA || zinsn.mnemonic == ZYDIS_MNEMONIC_POPCNT) return true;
  switch (zinsn.meta.category) {
    case ZYDIS_CATEGORY_BINARY:
    case ZYDIS_CATEGORY_BITBYTE:
    case ZYDIS_CATEGORY_BMI1:
    case ZYDIS_CATEGORY_BMI2:
    case ZYDIS_CATEGORY_CMOV:
    case ZYDIS_CATEGORY_CONVERT:
    case ZYDIS_CATEGORY_DATAXFER:
    case ZYDIS_CATEGORY_LOGICAL:
    case ZYDIS_CATEGORY_LOGICAL_FP:
    case ZYDIS_CATEGORY_LZCNT:
    case ZYDIS_CATEGORY_ROTATE:
    case ZYDIS_CATEGORY_SEMAPHORE:
    case ZYDIS_CATEGORY_SETCC:
    case ZYDIS_CATEGORY_SHIFT:
    case ZYDIS_CATEGORY_SSE:
    case ZYDIS_CATEGORY_ADOX_ADCX:
      return true;
    default:
      return false;
  }
}

bool is_forbidden_corpus_mnemonic(ZydisMnemonic mn) {
  switch (mn) {
    // Architectural undefined dst when src==0 (BSF/BSR); system/fence/non-temporal/mxcsr/legacy ops.
    case ZYDIS_MNEMONIC_BSF:
    case ZYDIS_MNEMONIC_BSR:
    case ZYDIS_MNEMONIC_LDMXCSR:
    case ZYDIS_MNEMONIC_STMXCSR:
    case ZYDIS_MNEMONIC_MASKMOVDQU:
    case ZYDIS_MNEMONIC_SFENCE:
    case ZYDIS_MNEMONIC_LFENCE:
    case ZYDIS_MNEMONIC_MFENCE:
    case ZYDIS_MNEMONIC_CLFLUSH:
    case ZYDIS_MNEMONIC_MOVNTDQ:
    case ZYDIS_MNEMONIC_MOVNTDQA:
    case ZYDIS_MNEMONIC_MOVNTI:
    case ZYDIS_MNEMONIC_MOVNTPD:
    case ZYDIS_MNEMONIC_MOVNTPS:
    case ZYDIS_MNEMONIC_MOVNTQ:
    case ZYDIS_MNEMONIC_MOVNTSD:
    case ZYDIS_MNEMONIC_MOVNTSS:
    case ZYDIS_MNEMONIC_XLAT:
    case ZYDIS_MNEMONIC_CMPXCHG16B:
    case ZYDIS_MNEMONIC_CMPXCHG8B:
    case ZYDIS_MNEMONIC_LOOP:
    case ZYDIS_MNEMONIC_LOOPE:
    case ZYDIS_MNEMONIC_LOOPNE:
    case ZYDIS_MNEMONIC_JCXZ:
    case ZYDIS_MNEMONIC_JECXZ:
    case ZYDIS_MNEMONIC_JRCXZ:
      return true;
    default:
      return false;
  }
}

struct CorpusInsnCheck {
  bool ok = false;
  bool uses_xmm = false;
  uint32_t written_gprs = 0;
  uint32_t ptr_gprs = 0;
};

CorpusInsnCheck validate_corpus_insn(Arch arch, const ZydisDecodedInstruction& zinsn, const ZydisDecodedOperand* zops,
                                     bool allow_nop) {
  CorpusInsnCheck res;
  if (zinsn.length == 0 || zinsn.length > 15) return res;
  if (zinsn.attributes & (ZYDIS_ATTRIB_HAS_XACQUIRE | ZYDIS_ATTRIB_HAS_XRELEASE | ZYDIS_ATTRIB_HAS_BND |
                          ZYDIS_ATTRIB_HAS_NOTRACK | ZYDIS_ATTRIB_HAS_SEGMENT_FS | ZYDIS_ATTRIB_HAS_SEGMENT_GS |
                          ZYDIS_ATTRIB_HAS_SEGMENT_CS | ZYDIS_ATTRIB_HAS_SEGMENT_ES)) {
    return res;
  }
  if (is_forbidden_corpus_mnemonic(zinsn.mnemonic)) return res;
  const bool is_nop = (zinsn.meta.category == ZYDIS_CATEGORY_NOP || zinsn.meta.category == ZYDIS_CATEGORY_WIDENOP);
  if (is_nop) {
    res.ok = allow_nop;
    return res;
  }
  if (!is_allowed_corpus_category(zinsn)) return res;

  const ZydisMachineMode mode = (arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
  const ZydisRegister sp_reg = (arch == Arch::X86_64) ? ZYDIS_REGISTER_RSP : ZYDIS_REGISTER_ESP;
  const ZydisRegister bp_reg = (arch == Arch::X86_64) ? ZYDIS_REGISTER_RBP : ZYDIS_REGISTER_EBP;

  for (ZyanU8 i = 0; i < zinsn.operand_count; ++i) {
    const auto& op = zops[i];
    if (op.type == ZYDIS_OPERAND_TYPE_IMMEDIATE) continue;
    if (op.type == ZYDIS_OPERAND_TYPE_REGISTER) {
      const ZydisRegister r = op.reg.value;
      if (r == ZYDIS_REGISTER_NONE) continue;
      if (r == ZYDIS_REGISTER_RFLAGS || r == ZYDIS_REGISTER_EFLAGS || r == ZYDIS_REGISTER_FLAGS ||
          r == ZYDIS_REGISTER_RIP || r == ZYDIS_REGISTER_EIP) {
        continue;
      }
      if (r == ZYDIS_REGISTER_MXCSR && op.visibility == ZYDIS_OPERAND_VISIBILITY_HIDDEN) {
        continue;
      }
      if (r >= ZYDIS_REGISTER_XMM0 && r <= ZYDIS_REGISTER_XMM5) {
        res.uses_xmm = true;
        continue;
      }
      const ZydisRegister full = ZydisRegisterGetLargestEnclosing(mode, r);
      const int bit = corpus_gpr_bit(arch, full);
      if (bit < 0) return res;  // Rejects RSP/RBP/XMM6..15/YMM/ZMM/ST/MM/CR/DR/segments.
      if ((op.actions & ZYDIS_OPERAND_ACTION_MASK_WRITE) != 0) {
        res.written_gprs |= (1u << bit);
      }
      continue;
    }
    if (op.type == ZYDIS_OPERAND_TYPE_MEMORY) {
      if (op.mem.segment == ZYDIS_REGISTER_FS || op.mem.segment == ZYDIS_REGISTER_GS) return res;
      if (zinsn.mnemonic == ZYDIS_MNEMONIC_LEA) {
        // Pure address arithmetic: forbid stack/frame/IP bases so runtime addresses never leak.
        auto bad_lea_reg = [&](ZydisRegister r) {
          if (r == ZYDIS_REGISTER_NONE) return false;
          if (r == ZYDIS_REGISTER_RIP || r == ZYDIS_REGISTER_EIP) return true;
          const ZydisRegister full = ZydisRegisterGetLargestEnclosing(mode, r);
          return corpus_gpr_bit(arch, full) < 0;
        };
        if (bad_lea_reg(op.mem.base) || bad_lea_reg(op.mem.index)) return res;
        continue;
      }
      if (op.mem.base == ZYDIS_REGISTER_NONE || op.mem.base == ZYDIS_REGISTER_RIP ||
          op.mem.base == ZYDIS_REGISTER_EIP) {
        return res;
      }
      if (op.mem.index != ZYDIS_REGISTER_NONE) return res;
      const ZydisRegister full_base = ZydisRegisterGetLargestEnclosing(mode, op.mem.base);
      const int64_t disp = op.mem.disp.has_displacement ? static_cast<int64_t>(op.mem.disp.value) : 0;
      const int64_t access_bytes = std::max<int64_t>(1, static_cast<int64_t>(op.size) / 8);
      if (full_base == sp_reg) {
        if (disp < 0 || disp + access_bytes > 0x80) return res;
      } else if (full_base == bp_reg) {
        if (disp < -0x40 || disp + access_bytes > 0x40) return res;
      } else {
        const int bit = corpus_gpr_bit(arch, full_base);
        if (bit < 0) return res;
        if (disp < -0x80 || disp + access_bytes > 0x80) return res;
        res.ptr_gprs |= (1u << bit);
      }
      continue;
    }
    return res;  // Reject POINTER or unknown operand types.
  }

  // A register used as a .data base pointer cannot also be overwritten by this instruction.
  if ((res.ptr_gprs & res.written_gprs) != 0) return res;
  res.ok = true;
  return res;
}

std::optional<GeneratedFunc> harvest_corpus_func(Arch arch, const std::vector<CorpusBinary>& corpus,
                                                 std::mt19937_64& rng, ZydisDecoder& decoder, size_t min_insns,
                                                 size_t max_insns) {
  if (corpus.empty()) return std::nullopt;
  const size_t target_units = min_insns + ((max_insns > min_insns) ? (rng() % (max_insns - min_insns + 1)) : 0);

  for (int attempt = 0; attempt < 64; ++attempt) {
    const auto& bin = corpus[rng() % corpus.size()];
    if (bin.sections.empty()) continue;
    const auto& sec = bin.sections[rng() % bin.sections.size()];
    if (sec.entry_offsets.empty()) continue;

    size_t off = sec.entry_offsets[rng() % sec.entry_offsets.size()];
    // Walk forward 0..24 aligned instructions inside the function to reach mid-function bodies.
    const size_t skip_insns = rng() % 25;
    for (size_t s = 0; s < skip_insns && off < sec.bytes.size(); ++s) {
      ZydisDecodedInstruction zi;
      ZydisDecodedOperand zo[ZYDIS_MAX_OPERAND_COUNT];
      if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder, sec.bytes.data() + off, sec.bytes.size() - off, &zi, zo))) {
        break;
      }
      if (zi.meta.category == ZYDIS_CATEGORY_RET || zi.meta.category == ZYDIS_CATEGORY_INTERRUPT ||
          zi.meta.category == ZYDIS_CATEGORY_UNCOND_BR || zi.mnemonic == ZYDIS_MNEMONIC_UD2) {
        break;
      }
      off += zi.length;
    }

    const size_t snippet_start_off = off;
    GeneratedFunc gf;
    gf.corpus_harness = true;
    gf.has_stack_frame = true;

    uint32_t written_gprs = 0;
    uint32_t ptr_gprs = 0;
    size_t body_bytes = 0;
    size_t scanned = 0;

    while (off < sec.bytes.size() && gf.body.size() < target_units && body_bytes < 0x800 && scanned < 64) {
      ++scanned;
      ZydisDecodedInstruction zi;
      ZydisDecodedOperand zo[ZYDIS_MAX_OPERAND_COUNT];
      if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder, sec.bytes.data() + off, sec.bytes.size() - off, &zi, zo))) {
        break;
      }
      if (zi.meta.category == ZYDIS_CATEGORY_RET || zi.meta.category == ZYDIS_CATEGORY_INTERRUPT ||
          zi.meta.category == ZYDIS_CATEGORY_UNCOND_BR || zi.mnemonic == ZYDIS_MNEMONIC_UD2) {
        break;
      }

      // Bundle short forward conditional branches (`jcc` + its 1..6 straight-line skipped insns)
      // into one shrink-safe BodyUnit whose relative offset remains exact.
      if (zi.meta.category == ZYDIS_CATEGORY_COND_BR && !is_forbidden_corpus_mnemonic(zi.mnemonic) &&
          zi.operand_width != 16 && zi.operand_count_visible >= 1 && zo[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
        ZyanU64 target_va = 0;
        const VA cur_va = sec.base_va + off;
        if (ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&zi, &zo[0], cur_va, &target_va)) && target_va > cur_va + zi.length &&
            target_va <= sec.base_va + sec.bytes.size()) {
          const size_t target_off = static_cast<size_t>(target_va - sec.base_va);
          size_t span_off = off + zi.length;
          uint32_t span_written = 0;
          uint32_t span_ptr = 0;
          bool span_xmm = false;
          bool span_ok = true;
          size_t span_count = 0;

          while (span_off < target_off && span_count < 6) {
            ZydisDecodedInstruction si;
            ZydisDecodedOperand so[ZYDIS_MAX_OPERAND_COUNT];
            if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder, sec.bytes.data() + span_off, sec.bytes.size() - span_off,
                                                     &si, so))) {
              span_ok = false;
              break;
            }
            auto chk = validate_corpus_insn(arch, si, so, /*allow_nop=*/true);
            if (!chk.ok) {
              span_ok = false;
              break;
            }
            span_written |= chk.written_gprs;
            span_ptr |= chk.ptr_gprs;
            span_xmm |= chk.uses_xmm;
            span_off += si.length;
            ++span_count;
          }

          if (span_ok && span_off == target_off && span_count >= 1 &&
              ((ptr_gprs | span_ptr) & (written_gprs | span_written)) == 0) {
            BodyUnit u;
            u.bytes.assign(sec.bytes.begin() + static_cast<ptrdiff_t>(off),
                           sec.bytes.begin() + static_cast<ptrdiff_t>(target_off));
            const char* mn = ZydisMnemonicGetString(zi.mnemonic);
            u.tag = std::string("jcc:") + (mn ? mn : "cond");
            body_bytes += u.bytes.size();
            gf.body.push_back(std::move(u));
            written_gprs |= span_written;
            ptr_gprs |= span_ptr;
            gf.uses_xmm |= span_xmm;
            off = target_off;
            continue;
          }
        }
        break;  // Don't skip past an unbundled branch (would misalign control flow).
      }

      if (zi.meta.category == ZYDIS_CATEGORY_NOP || zi.meta.category == ZYDIS_CATEGORY_WIDENOP) {
        off += zi.length;
        continue;
      }

      auto chk = validate_corpus_insn(arch, zi, zo, /*allow_nop=*/false);
      if (!chk.ok) {
        if (gf.body.size() >= min_insns) break;
        // Reset and keep looking forward for a clean contiguous run inside this function.
        gf.body.clear();
        gf.uses_xmm = false;
        written_gprs = 0;
        ptr_gprs = 0;
        body_bytes = 0;
        off += zi.length;
        continue;
      }
      if (((ptr_gprs | chk.ptr_gprs) & (written_gprs | chk.written_gprs)) != 0) {
        if (gf.body.size() >= min_insns) break;
        break;
      }

      BodyUnit u;
      u.bytes.assign(sec.bytes.begin() + static_cast<ptrdiff_t>(off),
                     sec.bytes.begin() + static_cast<ptrdiff_t>(off + zi.length));
      const char* mn = ZydisMnemonicGetString(zi.mnemonic);
      u.tag = mn ? mn : "insn";
      body_bytes += u.bytes.size();
      gf.body.push_back(std::move(u));
      written_gprs |= chk.written_gprs;
      ptr_gprs |= chk.ptr_gprs;
      gf.uses_xmm |= chk.uses_xmm;
      off += zi.length;
    }

    if (gf.body.size() >= min_insns) {
      gf.data_ptr_reg_mask = ptr_gprs;
      std::ostringstream src;
      src << bin.name << "@0x" << std::hex << (sec.base_va + snippet_start_off);
      gf.source_name = src.str();
      return gf;
    }
  }
  return std::nullopt;
}

std::vector<std::string> find_live_x86_userops(const llvm::Module& m) {
  std::vector<std::string> out;
  constexpr const char* kPrefix = "karyo.x86.userop.";
  const size_t kPrefixLen = std::strlen(kPrefix);
  for (const llvm::Function& fn : m) {
    if (fn.isDeclaration()) continue;
    for (const llvm::BasicBlock& bb : fn) {
      for (const llvm::Instruction& inst : bb) {
        if (const auto* ci = llvm::dyn_cast<llvm::CallInst>(&inst)) {
          if (const llvm::Function* callee = ci->getCalledFunction()) {
            llvm::StringRef nm = callee->getName();
            if (nm.starts_with(kPrefix)) {
              out.push_back(nm.substr(kPrefixLen).str());
            }
          }
        }
      }
    }
  }
  return out;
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

enum class FuzzMode { Lifter, Concolic, Both };

struct EvalOutcome {
  bool ok = true;
  bool skipped = false;
  std::string engine;  // "lifter" or "concolic"
  std::string kind;    // "ir_verify_fail", "lift_exception", "patch_exception", "value_mismatch", "patched_crash"
  std::string detail;
  std::string ir_text;
};

EvalOutcome test_candidate(Arch arch, const std::vector<uint8_t>& pe_tmpl, const std::vector<uint8_t>& code,
                           const std::string& pipeline, bool use_concolic, bool verify_smt,
                           const std::vector<std::array<uint64_t, 4>>& inputs, Disassembler& disasm, LLVMLifter& lifter,
                           MicroEmulator& emu, bool corpus_mode = false,
                           std::vector<std::string>* live_userops_out = nullptr) {
  EvalOutcome res;
  res.engine = use_concolic ? "concolic" : "lifter";
  if (code.size() > 0xE00) {
    res.skipped = true;
    return res;
  }
  const VA entry_va = (arch == Arch::X86_64) ? 0x140001000ULL : 0x00401000ULL;
  const VA data_va = (arch == Arch::X86_64) ? 0x140003000ULL : 0x00403000ULL;

  std::vector<uint8_t> orig_pe_bytes = stamp_code(pe_tmpl, code);
  auto orig_img = PEImage::load_bytes(orig_pe_bytes, "fuzz_orig.exe");

  auto make_eopts = [&](const std::array<uint64_t, 4>& args) {
    EmulationOptions eopts;
    eopts.max_insns = 65536;
    eopts.record_trace = false;
    eopts.stub_iat = false;
    eopts.snapshot_ranges = {{data_va, 0x200}};
    if (arch == Arch::X86_64) {
      eopts.initial_regs["RCX"] = args[0];
      eopts.initial_regs["RDX"] = args[1];
      eopts.initial_regs["R8"] = args[2];
      eopts.initial_regs["R9"] = args[3];
      // Non-zero callee-saved register canaries
      eopts.initial_regs["RBX"] = 0x1111222233334444ULL;
      eopts.initial_regs["RBP"] = 0x5555666677778888ULL;
      eopts.initial_regs["RSI"] = 0x9999AAAABBBBCCCCULL;
      eopts.initial_regs["RDI"] = 0xDDDDEEEEFFFF0001ULL;
      eopts.initial_regs["R12"] = 0x1212121234343434ULL;
      eopts.initial_regs["R13"] = 0x5656565678787878ULL;
      eopts.initial_regs["R14"] = 0x9A9A9A9ABCBCBCBCULL;
      eopts.initial_regs["R15"] = 0xDEDEDEDEF0F0F0F0ULL;
    } else {
      eopts.stack_args = {args[0] & 0xFFFFFFFFULL, args[1] & 0xFFFFFFFFULL, args[2] & 0xFFFFFFFFULL};
      eopts.initial_regs["EBX"] = 0x11223344ULL;
      eopts.initial_regs["EBP"] = 0x55667788ULL;
      eopts.initial_regs["ESI"] = 0x99AABBCCULL;
      eopts.initial_regs["EDI"] = 0xDDEEFF01ULL;
    }
    return eopts;
  };

  struct ExpectedState {
    uint64_t ret = 0;
    uint64_t sp = 0;
    std::map<std::string, uint64_t> callee_saved;
    std::vector<uint8_t> data_snap;
  };
  static const std::vector<std::string> kCalleeSaved64 = {"rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15"};
  static const std::vector<std::string> kCalleeSaved32 = {"ebx", "ebp", "esi", "edi"};
  const auto& callee_saved_names = (arch == Arch::X86_64) ? kCalleeSaved64 : kCalleeSaved32;

  // 1. Run original in Unicorn across all inputs
  std::vector<ExpectedState> expected_states;
  expected_states.reserve(inputs.size());
  for (const auto& args : inputs) {
    auto er = emu.emulate(*orig_img, entry_va, nullptr, make_eopts(args));
    if (!er.halted_cleanly) {
      res.skipped = true;
      return res;
    }
    ExpectedState es;
    es.ret = (arch == Arch::X86_64) ? er.final_regs.at("rax") : (er.final_regs.at("eax") & 0xFFFFFFFFULL);
    es.sp = (arch == Arch::X86_64) ? er.final_regs.at("rsp") : (er.final_regs.at("esp") & 0xFFFFFFFFULL);
    for (const auto& rn : callee_saved_names) {
      es.callee_saved[rn] = (arch == Arch::X86_64) ? er.final_regs.at(rn) : (er.final_regs.at(rn) & 0xFFFFFFFFULL);
    }
    if (auto it = er.snapshots.find(data_va); it != er.snapshots.end()) {
      es.data_snap = it->second;
    }
    expected_states.push_back(std::move(es));
  }

  // 2. Lift + optimize + verify IR (via LLVMLifter or ConcolicExplorer)
  std::unique_ptr<LiftedModule> mod;
  try {
    if (use_concolic) {
      ConcolicExplorer explorer(*orig_img, disasm, lifter.sleigh());
      ConcolicOptions copts;
      copts.entry_va = entry_va;
      copts.func_name = "fuzz_fn";
      copts.post_opt.level = ConcolicOptLevel::Full;
      copts.budgets.max_nodes = 256;
      if (arch == Arch::X86_64) {
        copts.num_args = 4;
        copts.symbolic_regs = {"RCX", "RDX", "R8", "R9"};
      } else {
        copts.stack_base = 0x500F0000ULL;
        copts.stack_top = 0x50100000ULL;
        copts.sentinel_va = 0x5000FFFFULL;
        copts.num_args = 3;
      }
      auto rep = explorer.explore(orig_img->base_overlay(), copts);
      mod = std::move(rep.module);
      if (!mod) {
        res.ok = false;
        res.kind = "lift_exception";
        res.detail = "ConcolicExplorer returned null module";
        return res;
      }
      if (!rep.unresolved_sites.empty()) {
        // Unresolved dynamic indirect jump (e.g. jump table after symbolic CFG blowup): skip unless
        // a folded sentinel_va call was left behind (which is always a bug).
        std::string ir_check = mod->to_ir_string();
        std::string sentinel_str = std::to_string(copts.sentinel_va);
        if (ir_check.find("karyo.jump_indirect(i64 " + sentinel_str) == std::string::npos &&
            ir_check.find("karyo.jump_indirect(i32 " + sentinel_str) == std::string::npos) {
          res.skipped = true;
          return res;
        }
      }
    } else {
      auto cfg = disasm.build_cfg(orig_img->base_overlay(), entry_va, {}, 128);
      LiftOptions lopts;
      lopts.opt_pipeline = pipeline;
      mod = lifter.lift_cfg(cfg, orig_img->base_overlay(), "fuzz_fn", lopts);
    }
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

  // In corpus mode, real binaries can contain exotic instructions whose SLEIGH p-code emits
  // unlowered `@karyo.x86.userop.*` stubs. Verify IR validity above, tally them, and skip COFF link.
  if (corpus_mode) {
    auto userops = find_live_x86_userops(mod->module());
    if (!userops.empty()) {
      if (live_userops_out) *live_userops_out = std::move(userops);
      res.skipped = true;
      return res;
    }
  }

  // Optional SMT equivalence oracle: compare raw unoptimized lifted IR vs optimized IR
  if (verify_smt && !use_concolic && !pipeline.empty()) {
    try {
      auto cfg = disasm.build_cfg(orig_img->base_overlay(), entry_va, {}, 128);
      LiftOptions raw_opts;
      raw_opts.opt_pipeline =
          (pipeline.find("stack_promote") != std::string::npos) ? "stack_promote,mem2reg" : "mem2reg";
      auto raw_mod = lifter.lift_cfg(cfg, orig_img->base_overlay(), "fuzz_fn", raw_opts);
      EquivOptions sopts;
      sopts.overlay = &orig_img->base_overlay();
      sopts.fuzz_rounds = 4;
      sopts.timeout_ms = 500;
      sopts.max_loop_iters = 4;
      auto sres = SmtEngine::verify_equiv(*raw_mod, *mod, sopts);
      if (sres.status == EquivStatus::CounterexampleFound) {
        res.ok = false;
        res.kind = "smt_counterexample";
        res.detail = "SMT found counterexample between raw and optimized IR: " + sres.reason;
        res.ir_text = mod->to_ir_string();
        return res;
      }
    } catch (const std::exception& e) {
      res.ok = false;
      res.kind = "smt_exception";
      res.detail = e.what();
      res.ir_text = mod->to_ir_string();
      return res;
    }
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

  // 4. Emulate patched PE on the exact same inputs and compare return value, SP, callee-saved regs & .data
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& args = inputs[i];
    const auto& exp = expected_states[i];
    auto er = emu.emulate(*patched_img, entry_va, nullptr, make_eopts(args));
    if (!er.halted_cleanly) {
      res.ok = false;
      res.kind = "patched_crash";
      res.detail = "Patched execution failed on input #" + std::to_string(i) + ": " + er.error;
      res.ir_text = mod->to_ir_string();
      return res;
    }
    uint64_t got = (arch == Arch::X86_64) ? er.final_regs.at("rax") : (er.final_regs.at("eax") & 0xFFFFFFFFULL);
    if (got != exp.ret) {
      std::ostringstream oss;
      oss << "Mismatch on input #" << i << " (args=0x" << std::hex << args[0] << ", 0x" << args[1] << ", 0x" << args[2]
          << ", 0x" << args[3] << "): expected=0x" << exp.ret << " got=0x" << got;
      res.ok = false;
      res.kind = "value_mismatch";
      res.detail = oss.str();
      res.ir_text = mod->to_ir_string();
      return res;
    }
    uint64_t got_sp = (arch == Arch::X86_64) ? er.final_regs.at("rsp") : (er.final_regs.at("esp") & 0xFFFFFFFFULL);
    if (got_sp != exp.sp) {
      std::ostringstream oss;
      oss << "SP mismatch on input #" << i << ": expected=0x" << std::hex << exp.sp << " got=0x" << got_sp;
      res.ok = false;
      res.kind = "sp_mismatch";
      res.detail = oss.str();
      res.ir_text = mod->to_ir_string();
      return res;
    }
    for (const auto& rn : callee_saved_names) {
      uint64_t got_r = (arch == Arch::X86_64) ? er.final_regs.at(rn) : (er.final_regs.at(rn) & 0xFFFFFFFFULL);
      uint64_t exp_r = exp.callee_saved.at(rn);
      if (got_r != exp_r) {
        std::ostringstream oss;
        oss << "Callee-saved " << rn << " mismatch on input #" << i << ": expected=0x" << std::hex << exp_r << " got=0x"
            << got_r;
        res.ok = false;
        res.kind = "abi_clobber";
        res.detail = oss.str();
        res.ir_text = mod->to_ir_string();
        return res;
      }
    }
    auto it = er.snapshots.find(data_va);
    if (it == er.snapshots.end() || it->second != exp.data_snap) {
      res.ok = false;
      res.kind = "data_mem_mismatch";
      res.detail = ".data 512-byte snapshot mismatch on input #" + std::to_string(i);
      res.ir_text = mod->to_ir_string();
      return res;
    }
  }
  return res;
}

GeneratedFunc shrink_func(Arch arch, const std::vector<uint8_t>& pe_tmpl, GeneratedFunc gf, const std::string& pipeline,
                          bool use_concolic, bool verify_smt, const std::vector<std::array<uint64_t, 4>>& inputs,
                          Disassembler& disasm, LLVMLifter& lifter, MicroEmulator& emu, const std::string& target_kind,
                          bool corpus_mode = false) {
  bool progress = true;
  while (progress && gf.body.size() > 1) {
    progress = false;
    for (size_t i = 0; i < gf.body.size(); ++i) {
      GeneratedFunc cand = gf;
      cand.body.erase(cand.body.begin() + static_cast<ptrdiff_t>(i));
      auto ev = test_candidate(arch, pe_tmpl, cand.assemble(arch), pipeline, use_concolic, verify_smt, inputs, disasm,
                               lifter, emu, corpus_mode);
      if (!ev.ok && ev.kind == target_kind) {
        gf = std::move(cand);
        progress = true;
        break;
      }
    }
  }
  if (!gf.corpus_harness && gf.has_stack_frame) {
    GeneratedFunc cand = gf;
    cand.has_stack_frame = false;
    auto ev = test_candidate(arch, pe_tmpl, cand.assemble(arch), pipeline, use_concolic, verify_smt, inputs, disasm,
                             lifter, emu, corpus_mode);
    if (!ev.ok && ev.kind == target_kind) {
      gf = std::move(cand);
    }
  }
  if (gf.uses_xmm) {
    GeneratedFunc cand = gf;
    cand.uses_xmm = false;
    auto ev = test_candidate(arch, pe_tmpl, cand.assemble(arch), pipeline, use_concolic, verify_smt, inputs, disasm,
                             lifter, emu, corpus_mode);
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
  FuzzMode mode = FuzzMode::Lifter;
  bool verify_smt = false;
  uint64_t duration_sec = 60;
  size_t jobs = std::max<size_t>(1, std::min<size_t>(4, std::thread::hardware_concurrency()));
  uint64_t base_seed = 0x5EED123456789ABCULL;
  std::string out_dir = "fuzz_crashes";
  std::string fixed_pipeline;
  size_t min_insns = 4;
  size_t max_insns = 20;
  std::vector<std::string> corpus_exe_paths;
  size_t corpus_max_files = 256;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--arch" && i + 1 < argc) {
      std::string v = argv[++i];
      arch = (v == "x86" || v == "x86_32" || v == "i386") ? Arch::X86 : Arch::X86_64;
    } else if (a == "--mode" && i + 1 < argc) {
      std::string v = argv[++i];
      if (v == "concolic") mode = FuzzMode::Concolic;
      else if (v == "both") mode = FuzzMode::Both;
      else mode = FuzzMode::Lifter;
    } else if (a == "--verify-smt") {
      verify_smt = true;
    } else if (a == "--duration" && i + 1 < argc) {
      duration_sec = std::stoull(argv[++i]);
    } else if (a == "--jobs" && i + 1 < argc) {
      jobs = std::stoull(argv[++i]);
    } else if (a == "--seed" && i + 1 < argc) {
      base_seed = std::stoull(argv[++i], nullptr, 0);
    } else if (a == "--out-dir" && i + 1 < argc) {
      out_dir = argv[++i];
    } else if (a == "--pipeline" && i + 1 < argc) {
      fixed_pipeline = argv[++i];
    } else if (a == "--min-insns" && i + 1 < argc) {
      min_insns = std::stoull(argv[++i]);
    } else if (a == "--max-insns" && i + 1 < argc) {
      max_insns = std::stoull(argv[++i]);
    } else if (a == "--corpus-exe" && i + 1 < argc) {
      corpus_exe_paths.push_back(argv[++i]);
    } else if (a == "--corpus-max-files" && i + 1 < argc) {
      corpus_max_files = std::stoull(argv[++i]);
    } else if (a == "-h" || a == "--help") {
      std::cout << "Usage: karyo-fuzzer [--arch x86_64|x86] [--mode lifter|concolic|both] [--verify-smt]\n"
                << "                    [--duration SEC] [--jobs N] [--seed SEED] [--pipeline STR]\n"
                << "                    [--out-dir DIR] [--min-insns N] [--max-insns N]\n"
                << "                    [--corpus-exe DIR_OR_FILE]... [--corpus-max-files N]\n";
      return 0;
    }
  }

  const bool corpus_mode = !corpus_exe_paths.empty();
  std::vector<CorpusBinary> corpus;
  if (corpus_mode) {
    corpus = load_corpus_executables(corpus_exe_paths, arch, corpus_max_files, base_seed);
    size_t total_entries = 0;
    for (const auto& b : corpus) {
      for (const auto& s : b.sections)
        total_entries += s.entry_offsets.size();
    }
    if (corpus.empty()) {
      std::cerr << "[karyo-fuzzer] ERROR: --corpus-exe found 0 matching " << arch_name(arch)
                << " PE/ELF binaries in the specified path(s).\n";
      return 1;
    }
    std::cout << "[karyo-fuzzer] corpus loaded: " << corpus.size() << " binaries, " << total_entries
              << " aligned entry points\n";
  }

  std::filesystem::create_directories(out_dir);
  const std::vector<uint8_t> pe_tmpl = (arch == Arch::X86_64) ? build_pe64_template() : build_pe32_template();
  const VA entry_va = (arch == Arch::X86_64) ? 0x140001000ULL : 0x00401000ULL;

  std::vector<std::string> pipelines;
  if (!fixed_pipeline.empty()) {
    pipelines.push_back(fixed_pipeline);
  } else {
    pipelines = {
        "mem2reg,instcombine,dce",
        "mem2reg,instcombine,mba_simplify,dce",
        "stack_promote,mem2reg,partial_reg_cleanup,instcombine,mba_simplify,dce",
        "stack_promote,mem2reg,partial_reg_cleanup,instcombine,path_specialize,mba_simplify,dce",
        "stack_promote,function(mem2reg,instcombine),overlay_fold,partial_reg_cleanup,mba_simplify,default<O2>",
    };
  }

  const char* mode_str = (mode == FuzzMode::Concolic) ? "concolic" : (mode == FuzzMode::Both ? "both" : "lifter");
  std::cout << "[karyo-fuzzer] arch=" << arch_name(arch) << " mode=" << mode_str << " duration=" << duration_sec
            << "s jobs=" << jobs << " seed=0x" << std::hex << base_seed << std::dec << " out=" << out_dir << std::endl;

  std::atomic<uint64_t> total_tested{0};
  std::atomic<uint64_t> total_skipped{0};
  std::atomic<uint64_t> total_bugs{0};
  std::atomic<uint64_t> unique_bugs{0};
  std::atomic<bool> stop{false};

  std::mutex report_mu;
  std::unordered_set<std::string> seen_signatures;
  std::map<std::string, uint64_t> userop_counts;

  auto t_start = std::chrono::steady_clock::now();
  auto deadline = t_start + std::chrono::seconds(duration_sec);

  std::vector<std::thread> workers;
  workers.reserve(jobs);
  for (size_t tid = 0; tid < jobs; ++tid) {
    workers.emplace_back([&, tid]() {
      Disassembler disasm(arch);
      LLVMLifter lifter(arch);
      MicroEmulator emu(arch);
      ZydisDecoder zdecoder;
      ZydisDecoderInit(&zdecoder, (arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32,
                       (arch == Arch::X86_64) ? ZYDIS_STACK_WIDTH_64 : ZYDIS_STACK_WIDTH_32);
      std::mt19937_64 rng(base_seed ^ (0x9E3779B97F4A7C15ULL * (tid + 1)));

      while (!stop.load(std::memory_order_relaxed)) {
        if (std::chrono::steady_clock::now() >= deadline) break;

        uint64_t iter_seed = rng();
        std::mt19937_64 case_rng(iter_seed);
        const bool use_concolic = (mode == FuzzMode::Concolic) || (mode == FuzzMode::Both && ((case_rng() % 2) == 1));
        GeneratedFunc gf;
        if (corpus_mode) {
          auto harvested = harvest_corpus_func(arch, corpus, case_rng, zdecoder, min_insns, max_insns);
          if (!harvested) {
            total_skipped.fetch_add(1, std::memory_order_relaxed);
            continue;
          }
          gf = std::move(*harvested);
        } else {
          gf = generate_random_func(arch, case_rng, min_insns, max_insns, use_concolic);
        }
        auto inputs = make_input_vectors(case_rng);
        const std::string& pipe = pipelines[case_rng() % pipelines.size()];
        auto code = gf.assemble(arch);

        std::vector<std::string> live_userops;
        auto ev = test_candidate(arch, pe_tmpl, code, pipe, use_concolic, verify_smt, inputs, disasm, lifter, emu,
                                 corpus_mode, corpus_mode ? &live_userops : nullptr);
        if (ev.skipped) {
          if (!live_userops.empty()) {
            std::lock_guard<std::mutex> lk(report_mu);
            for (const auto& uo : live_userops)
              userop_counts[uo]++;
          }
          total_skipped.fetch_add(1, std::memory_order_relaxed);
          continue;
        }
        total_tested.fetch_add(1, std::memory_order_relaxed);

        if (!ev.ok) {
          total_bugs.fetch_add(1, std::memory_order_relaxed);
          auto min_gf = shrink_func(arch, pe_tmpl, std::move(gf), pipe, use_concolic, verify_smt, inputs, disasm,
                                    lifter, emu, ev.kind, corpus_mode);
          auto min_code = min_gf.assemble(arch);
          auto min_ev = test_candidate(arch, pe_tmpl, min_code, pipe, use_concolic, verify_smt, inputs, disasm, lifter,
                                       emu, corpus_mode);

          std::ostringstream sig_ss;
          sig_ss << min_ev.engine << ":" << min_ev.kind << ":";
          for (const auto& u : min_gf.body) {
            sig_ss << u.tag << ";";
          }
          std::string sig = sig_ss.str();

          std::lock_guard<std::mutex> lk(report_mu);
          if (seen_signatures.insert(sig).second) {
            uint64_t bug_id = unique_bugs.fetch_add(1, std::memory_order_relaxed) + 1;
            std::ostringstream fname;
            fname << out_dir << "/bug_" << std::setw(4) << std::setfill('0') << bug_id << "_" << min_ev.engine << "_"
                  << min_ev.kind << ".txt";
            std::ofstream ofs(fname.str());
            ofs << "Bug #" << bug_id << " (" << min_ev.engine << " / " << min_ev.kind << ")\n"
                << "Arch: " << arch_name(arch) << "\n";
            if (!min_gf.source_name.empty()) {
              ofs << "Source: " << min_gf.source_name << "\n";
            }
            ofs << "Pipeline: " << (use_concolic ? "<concolic>" : pipe) << "\n"
                << "Case Seed: 0x" << std::hex << iter_seed << std::dec << "\n"
                << "Signature: " << sig << "\n"
                << "Detail: " << min_ev.detail << "\n\n"
                << "Minimized Body (" << min_gf.body.size() << " units, stack_frame=" << min_gf.has_stack_frame
                << ", xmm=" << min_gf.uses_xmm << "):\n";
            for (const auto& u : min_gf.body) {
              ofs << "  [" << u.tag << "]\n" << disasm_bytes_str(disasm, u.bytes, entry_va);
            }
            ofs << "\nFull Function Hex (" << min_code.size() << " bytes):\n"
                << hex_str(min_code) << "\n\n"
                << "Full Disassembly:\n"
                << disasm_bytes_str(disasm, min_code, entry_va) << "\n"
                << "Lifted IR:\n"
                << min_ev.ir_text << "\n";
            std::cout << "[BUG #" << bug_id << "] " << min_ev.engine << "/" << min_ev.kind << " | sig=" << sig
                      << " | saved -> " << fname.str() << std::endl;
          }
        }
      }
    });
  }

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
  if (!userop_counts.empty()) {
    std::vector<std::pair<std::string, uint64_t>> sorted_uo(userop_counts.begin(), userop_counts.end());
    std::sort(sorted_uo.begin(), sorted_uo.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    std::cout << "[karyo-fuzzer] skipped unlowered x86 userops (" << sorted_uo.size() << " distinct):";
    for (size_t i = 0; i < std::min<size_t>(12, sorted_uo.size()); ++i) {
      std::cout << " " << sorted_uo[i].first << "(" << sorted_uo[i].second << ")";
    }
    std::cout << std::endl;
  }
  return 0;
}
