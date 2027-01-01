#include <gtest/gtest.h>

#include <karyo/emulator.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pc_hook.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/pe_patcher.hpp>
#include <karyo/trace_lifter.hpp>
#include <karyo/ttd.hpp>
#include <karyo/win32_env.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace karyo;

constexpr VA kPe64Base = 0x140000000ULL;
constexpr VA kPe64TextVa = kPe64Base + 0x1000ULL;
constexpr VA kPe64RdataVa = kPe64Base + 0x2000ULL;
constexpr VA kPe64DataVa = kPe64Base + 0x3000ULL;

constexpr VA kPe32Base = 0x00400000ULL;
constexpr VA kPe32TextVa = kPe32Base + 0x1000ULL;
constexpr VA kPe32RdataVa = kPe32Base + 0x2000ULL;
constexpr VA kPe32DataVa = kPe32Base + 0x3000ULL;

constexpr VA kRawCodeBase = 0x140001000ULL;
constexpr VA kRawDataBase = 0x140010000ULL;

uint32_t read_u32_le(const std::vector<uint8_t>& buf, size_t off) {
  uint32_t v = 0;
  std::memcpy(&v, buf.data() + off, 4);
  return v;
}

uint64_t read_u64_le(const std::vector<uint8_t>& buf, size_t off) {
  uint64_t v = 0;
  std::memcpy(&v, buf.data() + off, 8);
  return v;
}

// Constructs a minimal valid PE32+ image with .text (RX), .rdata (R), and .data (RW).
std::vector<uint8_t> build_minimal_pe64() {
  std::vector<uint8_t> pe(0x3400, 0);
  auto w16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto w32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };
  auto w64 = [&](size_t off, uint64_t v) { std::memcpy(pe.data() + off, &v, 8); };

  pe[0] = 'M';
  pe[1] = 'Z';
  w32(0x3C, 0x80);

  constexpr size_t nt = 0x80;
  pe[nt + 0] = 'P';
  pe[nt + 1] = 'E';

  constexpr size_t coff = nt + 4;
  w16(coff + 0, 0x8664);   // AMD64
  w16(coff + 2, 3);        // .text, .rdata, .data
  w16(coff + 16, 0xF0);    // SizeOfOptionalHeader
  w16(coff + 18, 0x0022);  // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

  constexpr size_t opt = coff + 20;
  w16(opt + 0, 0x020B);      // PE32+
  w32(opt + 16, 0x1000);     // AddressOfEntryPoint
  w64(opt + 24, kPe64Base);  // ImageBase
  w32(opt + 32, 0x1000);     // SectionAlignment
  w32(opt + 36, 0x200);      // FileAlignment
  w16(opt + 40, 6);          // MajorOperatingSystemVersion
  w16(opt + 48, 6);          // MajorSubsystemVersion
  w32(opt + 56, 0x4000);     // SizeOfImage
  w32(opt + 60, 0x400);      // SizeOfHeaders
  w16(opt + 68, 3);          // Subsystem = CUI
  w32(opt + 108, 16);        // NumberOfRvaAndSizes

  auto write_sec = [&](size_t idx, const char* name, uint32_t rva, uint32_t raw_off, uint32_t ch) {
    const size_t s = opt + 0xF0 + idx * 40;
    std::memcpy(pe.data() + s, name, std::strlen(name));
    w32(s + 8, 0x1000);
    w32(s + 12, rva);
    w32(s + 16, 0x1000);
    w32(s + 20, raw_off);
    w32(s + 36, ch);
  };
  write_sec(0, ".text", 0x1000, 0x400, 0x60000020u);
  write_sec(1, ".rdata", 0x2000, 0x1400, 0x40000040u);
  write_sec(2, ".data", 0x3000, 0x2400, 0xC0000040u);

  pe[0x400] = 0xC3;  // placeholder ret
  return pe;
}

// Constructs a minimal valid PE32 image with .text (RX), .rdata (R), and .data (RW).
std::vector<uint8_t> build_minimal_pe32() {
  std::vector<uint8_t> pe(0x3400, 0);
  auto w16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto w32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };

  pe[0] = 'M';
  pe[1] = 'Z';
  w32(0x3C, 0x80);

  constexpr size_t nt = 0x80;
  pe[nt + 0] = 'P';
  pe[nt + 1] = 'E';

  constexpr size_t coff = nt + 4;
  w16(coff + 0, 0x014C);   // I386
  w16(coff + 2, 3);        // .text, .rdata, .data
  w16(coff + 16, 0xE0);    // SizeOfOptionalHeader
  w16(coff + 18, 0x0102);  // EXECUTABLE_IMAGE | 32BIT_MACHINE

  constexpr size_t opt = coff + 20;
  w16(opt + 0, 0x010B);                             // PE32
  w32(opt + 16, 0x1000);                            // AddressOfEntryPoint
  w32(opt + 28, static_cast<uint32_t>(kPe32Base));  // ImageBase
  w32(opt + 32, 0x1000);                            // SectionAlignment
  w32(opt + 36, 0x200);                             // FileAlignment
  w16(opt + 40, 6);                                 // MajorOperatingSystemVersion
  w16(opt + 48, 6);                                 // MajorSubsystemVersion
  w32(opt + 56, 0x4000);                            // SizeOfImage
  w32(opt + 60, 0x400);                             // SizeOfHeaders
  w16(opt + 68, 3);                                 // Subsystem = CUI
  w32(opt + 92, 16);                                // NumberOfRvaAndSizes

  auto write_sec = [&](size_t idx, const char* name, uint32_t rva, uint32_t raw_off, uint32_t ch) {
    const size_t s = opt + 0xE0 + idx * 40;
    std::memcpy(pe.data() + s, name, std::strlen(name));
    w32(s + 8, 0x1000);
    w32(s + 12, rva);
    w32(s + 16, 0x1000);
    w32(s + 20, raw_off);
    w32(s + 36, ch);
  };
  write_sec(0, ".text", 0x1000, 0x400, 0x60000020u);
  write_sec(1, ".rdata", 0x2000, 0x1400, 0x40000040u);
  write_sec(2, ".data", 0x3000, 0x2400, 0xC0000040u);

  pe[0x400] = 0xC3;  // placeholder ret
  return pe;
}

std::shared_ptr<PEImage> build_pe_with_imports(
    Arch arch, const std::map<std::string, std::vector<std::string>>& imports, const std::vector<uint8_t>& rdata,
    const std::function<std::vector<uint8_t>(const std::unordered_map<std::string, VA>&)>& build_code) {
  const std::vector<uint8_t> base_pe = (arch == Arch::X86_64) ? build_minimal_pe64() : build_minimal_pe32();
  PatchExtras add_imp;
  add_imp.add_imports = imports;
  auto [rep1, pe_imp] = PEPatcher::patch_pe_to_memory(base_pe, {}, {}, {}, add_imp);

  std::vector<uint8_t> code = build_code(rep1.import_iat_vas);
  PatchExtras patch_code;
  patch_code.raw_patches.emplace_back(arch == Arch::X86_64 ? kPe64TextVa : kPe32TextVa, std::move(code));
  if (!rdata.empty()) {
    patch_code.raw_patches.emplace_back(arch == Arch::X86_64 ? kPe64RdataVa : kPe32RdataVa, rdata);
  }
  auto [rep2, final_pe] = PEPatcher::patch_pe_to_memory(pe_imp, {}, {}, {}, patch_code);
  (void)rep2;
  return PEImage::load_bytes(final_pe, arch == Arch::X86_64 ? "synth_win32_x64.exe" : "synth_win32_x86.exe");
}

// Compact, auditable x86 / x86-64 machine-code emitter for test payloads.
struct AsmBuf {
  enum Reg : uint8_t {
    RAX = 0,
    RCX = 1,
    RDX = 2,
    RBX = 3,
    RSP = 4,
    RBP = 5,
    RSI = 6,
    RDI = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
  };

  VA base_va = 0;
  std::vector<uint8_t> code;

  explicit AsmBuf(VA base) : base_va(base) {}

  VA cur_va() const { return base_va + code.size(); }

  void u8(uint8_t v) { code.push_back(v); }
  void u16(uint16_t v) {
    u8(static_cast<uint8_t>(v & 0xFF));
    u8(static_cast<uint8_t>((v >> 8) & 0xFF));
  }
  void u32(uint32_t v) {
    for (int i = 0; i < 4; ++i)
      u8(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
  }
  void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
  void u64(uint64_t v) {
    for (int i = 0; i < 8; ++i)
      u8(static_cast<uint8_t>((v >> (i * 8)) & 0xFF));
  }
  void bytes(std::initializer_list<uint8_t> bs) { code.insert(code.end(), bs.begin(), bs.end()); }

  static uint8_t rex(bool w, bool r, bool x, bool b) {
    return static_cast<uint8_t>(0x40 | (w ? 8 : 0) | (r ? 4 : 0) | (x ? 2 : 0) | (b ? 1 : 0));
  }

  void modrm_disp32(uint8_t reg_field, uint8_t base, int32_t disp) {
    if ((base & 7) == 4) {
      u8(static_cast<uint8_t>(0x84 | ((reg_field & 7) << 3)));
      u8(0x24);
    } else {
      u8(static_cast<uint8_t>(0x80 | ((reg_field & 7) << 3) | (base & 7)));
    }
    i32(disp);
  }

  // --- Shared / x64 instructions ---
  void nop() { u8(0x90); }
  void ret() { u8(0xC3); }
  void int3() { u8(0xCC); }
  void ud2() { bytes({0x0F, 0x0B}); }
  void clc() { u8(0xF8); }
  void stc() { u8(0xF9); }
  void cld() { u8(0xFC); }

  size_t mov_r64_imm64(Reg r, uint64_t imm) {
    u8(rex(true, false, false, r >= 8));
    u8(static_cast<uint8_t>(0xB8 + (r & 7)));
    const size_t imm_off = code.size();
    u64(imm);
    return imm_off;
  }
  void patch_u64(size_t off, uint64_t val) { std::memcpy(code.data() + off, &val, 8); }

  void mov_r32_imm32(Reg r, uint32_t imm) {
    if (r >= 8) u8(0x41);
    u8(static_cast<uint8_t>(0xB8 + (r & 7)));
    u32(imm);
  }
  void mov_r64_r64(Reg dst, Reg src) {
    u8(rex(true, src >= 8, false, dst >= 8));
    u8(0x89);
    u8(static_cast<uint8_t>(0xC0 | ((src & 7) << 3) | (dst & 7)));
  }
  void mov_r32_r32(Reg dst, Reg src) {
    if (dst >= 8 || src >= 8) u8(rex(false, src >= 8, false, dst >= 8));
    u8(0x89);
    u8(static_cast<uint8_t>(0xC0 | ((src & 7) << 3) | (dst & 7)));
  }
  void xor_r32_r32(Reg dst, Reg src) {
    if (dst >= 8 || src >= 8) u8(rex(false, src >= 8, false, dst >= 8));
    u8(0x31);
    u8(static_cast<uint8_t>(0xC0 | ((src & 7) << 3) | (dst & 7)));
  }
  void xor_r64_r64(Reg dst, Reg src) {
    u8(rex(true, src >= 8, false, dst >= 8));
    u8(0x31);
    u8(static_cast<uint8_t>(0xC0 | ((src & 7) << 3) | (dst & 7)));
  }
  void add_r64_r64(Reg dst, Reg src) {
    u8(rex(true, src >= 8, false, dst >= 8));
    u8(0x01);
    u8(static_cast<uint8_t>(0xC0 | ((src & 7) << 3) | (dst & 7)));
  }
  void add_r32_r32(Reg dst, Reg src) {
    if (dst >= 8 || src >= 8) u8(rex(false, src >= 8, false, dst >= 8));
    u8(0x01);
    u8(static_cast<uint8_t>(0xC0 | ((src & 7) << 3) | (dst & 7)));
  }
  void sub_r32_r32(Reg dst, Reg src) {
    if (dst >= 8 || src >= 8) u8(rex(false, src >= 8, false, dst >= 8));
    u8(0x29);
    u8(static_cast<uint8_t>(0xC0 | ((src & 7) << 3) | (dst & 7)));
  }
  void add_r64_imm8(Reg r, int8_t imm) {
    u8(rex(true, false, false, r >= 8));
    u8(0x83);
    u8(static_cast<uint8_t>(0xC0 | (r & 7)));
    u8(static_cast<uint8_t>(imm));
  }
  void sub_r64_imm8(Reg r, int8_t imm) {
    u8(rex(true, false, false, r >= 8));
    u8(0x83);
    u8(static_cast<uint8_t>(0xE8 | (r & 7)));
    u8(static_cast<uint8_t>(imm));
  }
  void add_r32_imm8(Reg r, int8_t imm) {
    if (r >= 8) u8(0x41);
    u8(0x83);
    u8(static_cast<uint8_t>(0xC0 | (r & 7)));
    u8(static_cast<uint8_t>(imm));
  }
  void inc_r64(Reg r) {
    u8(rex(true, false, false, r >= 8));
    u8(0xFF);
    u8(static_cast<uint8_t>(0xC0 | (r & 7)));
  }
  void inc_r32(Reg r) {
    if (r >= 8) u8(0x41);
    u8(0xFF);
    u8(static_cast<uint8_t>(0xC0 | (r & 7)));
  }
  void rol_r64_imm8(Reg r, uint8_t shift) {
    u8(rex(true, false, false, r >= 8));
    u8(0xC1);
    u8(static_cast<uint8_t>(0xC0 | (r & 7)));
    u8(shift);
  }
  void cmp_r64_r64(Reg a, Reg b) {
    u8(rex(true, b >= 8, false, a >= 8));
    u8(0x39);
    u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7)));
  }
  void cmp_r32_r32(Reg a, Reg b) {
    if (a >= 8 || b >= 8) u8(rex(false, b >= 8, false, a >= 8));
    u8(0x39);
    u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7)));
  }
  void cmp_r64_imm8(Reg r, int8_t imm) {
    u8(rex(true, false, false, r >= 8));
    u8(0x83);
    u8(static_cast<uint8_t>(0xF8 | (r & 7)));
    u8(static_cast<uint8_t>(imm));
  }
  void cmp_r32_imm8(Reg r, int8_t imm) {
    if (r >= 8) u8(0x41);
    u8(0x83);
    u8(static_cast<uint8_t>(0xF8 | (r & 7)));
    u8(static_cast<uint8_t>(imm));
  }
  void cmp_r32_imm32(Reg r, uint32_t imm) {
    if (r >= 8) u8(0x41);
    u8(0x81);
    u8(static_cast<uint8_t>(0xF8 | (r & 7)));
    u32(imm);
  }
  void cmp_dword_mem_imm32(Reg base, int32_t disp, uint32_t imm) {
    if (base >= 8) u8(0x41);
    u8(0x81);
    modrm_disp32(7, base, disp);
    u32(imm);
  }

  void mov_mem64_r64(Reg base, int32_t disp, Reg src) {
    u8(rex(true, src >= 8, false, base >= 8));
    u8(0x89);
    modrm_disp32(src, base, disp);
  }
  void mov_r64_mem64(Reg dst, Reg base, int32_t disp) {
    u8(rex(true, dst >= 8, false, base >= 8));
    u8(0x8B);
    modrm_disp32(dst, base, disp);
  }
  void mov_mem32_r32(Reg base, int32_t disp, Reg src) {
    if (src >= 8 || base >= 8) u8(rex(false, src >= 8, false, base >= 8));
    u8(0x89);
    modrm_disp32(src, base, disp);
  }
  void mov_r32_mem32(Reg dst, Reg base, int32_t disp) {
    if (dst >= 8 || base >= 8) u8(rex(false, dst >= 8, false, base >= 8));
    u8(0x8B);
    modrm_disp32(dst, base, disp);
  }
  void mov_mem16_imm16(Reg base, int32_t disp, uint16_t imm) {
    u8(0x66);
    if (base >= 8) u8(0x41);
    u8(0xC7);
    modrm_disp32(0, base, disp);
    u16(imm);
  }
  void movzx_r32_mem16(Reg dst, Reg base, int32_t disp) {
    if (dst >= 8 || base >= 8) u8(rex(false, dst >= 8, false, base >= 8));
    bytes({0x0F, 0xB7});
    modrm_disp32(dst, base, disp);
  }
  void mov_mem32_imm32(Reg base, int32_t disp, uint32_t imm) {
    if (base >= 8) u8(0x41);
    u8(0xC7);
    modrm_disp32(0, base, disp);
    u32(imm);
  }
  void mov_mem64_imm32(Reg base, int32_t disp, int32_t imm) {
    u8(rex(true, false, false, base >= 8));
    u8(0xC7);
    modrm_disp32(0, base, disp);
    i32(imm);
  }
  void mov_mem8_imm8(Reg base, int32_t disp, uint8_t imm) {
    if (base >= 8) u8(0x41);
    u8(0xC6);
    modrm_disp32(0, base, disp);
    u8(imm);
  }
  void add_mem64_imm8(Reg base, int32_t disp, int8_t imm) {
    u8(rex(true, false, false, base >= 8));
    u8(0x83);
    modrm_disp32(0, base, disp);
    u8(static_cast<uint8_t>(imm));
  }
  void add_mem32_imm8(Reg base, int32_t disp, int8_t imm) {
    if (base >= 8) u8(0x41);
    u8(0x83);
    modrm_disp32(0, base, disp);
    u8(static_cast<uint8_t>(imm));
  }
  void or_mem32_imm32(Reg base, int32_t disp, uint32_t imm) {
    if (base >= 8) u8(0x41);
    u8(0x81);
    modrm_disp32(1, base, disp);
    u32(imm);
  }
  void lea_r64_mem(Reg dst, Reg base, int32_t disp) {
    u8(rex(true, dst >= 8, false, base >= 8));
    u8(0x8D);
    modrm_disp32(dst, base, disp);
  }
  void lea_r32_mem(Reg dst, Reg base, int32_t disp) {
    u8(0x8D);
    modrm_disp32(dst, base, disp);
  }

  void call_iat64(VA iat_slot_va) {
    const int32_t disp = static_cast<int32_t>(static_cast<int64_t>(iat_slot_va) - static_cast<int64_t>(cur_va() + 6));
    bytes({0xFF, 0x15});
    i32(disp);
  }
  void call_r64(Reg r) {
    if (r >= 8) u8(0x41);
    u8(0xFF);
    u8(static_cast<uint8_t>(0xD0 | (r & 7)));
  }

  void mov_r64_gs_disp32(Reg dst, uint32_t disp) {
    u8(0x65);
    u8(rex(true, dst >= 8, false, false));
    u8(0x8B);
    u8(static_cast<uint8_t>(0x04 | ((dst & 7) << 3)));
    u8(0x25);
    u32(disp);
  }
  void mov_r32_gs_disp32(Reg dst, uint32_t disp) {
    u8(0x65);
    if (dst >= 8) u8(0x44);
    u8(0x8B);
    u8(static_cast<uint8_t>(0x04 | ((dst & 7) << 3)));
    u8(0x25);
    u32(disp);
  }

  // --- x86-32 helpers ---
  void push_imm32(uint32_t imm) {
    u8(0x68);
    u32(imm);
  }
  void push_r32(Reg r) { u8(static_cast<uint8_t>(0x50 + (r & 7))); }
  void call_iat32(VA iat_slot_va) {
    bytes({0xFF, 0x15});
    u32(static_cast<uint32_t>(iat_slot_va));
  }
  void call_r32(Reg r) {
    u8(0xFF);
    u8(static_cast<uint8_t>(0xD0 | (r & 7)));
  }
  void mov_r32_fs_disp32(Reg dst, uint32_t disp) {
    u8(0x64);
    u8(0x8B);
    u8(static_cast<uint8_t>(0x05 | ((dst & 7) << 3)));
    u32(disp);
  }
  void push_fs_0() { bytes({0x64, 0xFF, 0x35, 0x00, 0x00, 0x00, 0x00}); }
  void mov_fs_0_r32(Reg src) {
    u8(0x64);
    u8(0x89);
    u8(static_cast<uint8_t>(0x05 | ((src & 7) << 3)));
    u32(0);
  }
  void inc_dword_abs32(VA addr) {
    bytes({0xFF, 0x05});
    u32(static_cast<uint32_t>(addr));
  }

  // --- Relative branches ---
  size_t jmp_rel32() {
    u8(0xE9);
    const size_t off = code.size();
    i32(0);
    return off;
  }
  size_t jcc_rel32(uint8_t cc_opcode) {
    u8(0x0F);
    u8(cc_opcode);
    const size_t off = code.size();
    i32(0);
    return off;
  }
  size_t je_rel32() { return jcc_rel32(0x84); }
  size_t jne_rel32() { return jcc_rel32(0x85); }
  size_t jb_rel32() { return jcc_rel32(0x82); }
  size_t jae_rel32() { return jcc_rel32(0x83); }
  void patch_rel32(size_t disp_off, VA target_va) {
    const VA next_ip = base_va + disp_off + 4;
    const int32_t disp = static_cast<int32_t>(static_cast<int64_t>(target_va) - static_cast<int64_t>(next_ip));
    std::memcpy(code.data() + disp_off, &disp, 4);
  }
};

// ===========================================================================
// 1. Win32 Mini-OS Tests
// ===========================================================================

TEST(Win32EnvTest, VirtualAllocHeapTlsLastErrorAndStdioX64) {
  const std::vector<std::string> k32_imports = {
      "VirtualAlloc", "VirtualProtect", "VirtualFree", "GetProcessHeap",    "HeapAlloc",    "HeapReAlloc",
      "HeapFree",     "TlsAlloc",       "TlsSetValue", "TlsGetValue",       "SetLastError", "GetLastError",
      "GetStdHandle", "ReadFile",       "WriteFile",   "IsDebuggerPresent", "ExitProcess",
  };

  auto img = build_pe_with_imports(Arch::X86_64, {{"KERNEL32.dll", k32_imports}}, {},
                                   [](const std::unordered_map<std::string, VA>& iat) {
                                     AsmBuf a(kPe64TextVa);
                                     // Reserve shadow space + 5th stack arg + local scratch.
                                     a.sub_r64_imm8(AsmBuf::RSP, 0x68);
                                     a.mov_r64_imm64(AsmBuf::RBP, kPe64DataVa);  // RBP = .data output block

                                     // 1. VirtualAlloc(NULL, 0x2000, MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE)
                                     a.xor_r32_r32(AsmBuf::RCX, AsmBuf::RCX);
                                     a.mov_r32_imm32(AsmBuf::RDX, 0x2000);
                                     a.mov_r32_imm32(AsmBuf::R8, 0x3000);
                                     a.mov_r32_imm32(AsmBuf::R9, 0x04);
                                     a.call_iat64(iat.at("VirtualAlloc"));
                                     a.mov_r64_r64(AsmBuf::R12, AsmBuf::RAX);
                                     a.mov_r64_imm64(AsmBuf::RAX, 0x1122334455667788ULL);
                                     a.mov_mem64_r64(AsmBuf::R12, 0, AsmBuf::RAX);

                                     // 2. VirtualProtect(r12, 0x1000, PAGE_READONLY, &data[0x60])
                                     a.mov_r64_r64(AsmBuf::RCX, AsmBuf::R12);
                                     a.mov_r32_imm32(AsmBuf::RDX, 0x1000);
                                     a.mov_r32_imm32(AsmBuf::R8, 0x02);
                                     a.lea_r64_mem(AsmBuf::R9, AsmBuf::RBP, 0x60);
                                     a.call_iat64(iat.at("VirtualProtect"));
                                     a.mov_mem64_r64(AsmBuf::RBP, 0x58, AsmBuf::RAX);  // VirtualProtect rc
                                     a.mov_r64_mem64(AsmBuf::RAX, AsmBuf::R12, 0);
                                     a.mov_mem64_r64(AsmBuf::RBP, 0x00, AsmBuf::RAX);  // read back written qword

                                     // 3. VirtualFree(r12, 0, MEM_RELEASE)
                                     a.mov_r64_r64(AsmBuf::RCX, AsmBuf::R12);
                                     a.xor_r32_r32(AsmBuf::RDX, AsmBuf::RDX);
                                     a.mov_r32_imm32(AsmBuf::R8, 0x8000);
                                     a.call_iat64(iat.at("VirtualFree"));
                                     a.mov_mem64_r64(AsmBuf::RBP, 0x08, AsmBuf::RAX);

                                     // 4. GetProcessHeap() -> r13
                                     a.call_iat64(iat.at("GetProcessHeap"));
                                     a.mov_r64_r64(AsmBuf::R13, AsmBuf::RAX);

                                     // 5. HeapAlloc(r13, HEAP_ZERO_MEMORY, 0x40) -> r14
                                     a.mov_r64_r64(AsmBuf::RCX, AsmBuf::R13);
                                     a.mov_r32_imm32(AsmBuf::RDX, 0x08);
                                     a.mov_r32_imm32(AsmBuf::R8, 0x40);
                                     a.call_iat64(iat.at("HeapAlloc"));
                                     a.mov_r64_r64(AsmBuf::R14, AsmBuf::RAX);
                                     a.mov_r64_imm64(AsmBuf::RAX, 0xDEADBEEFCAFEBABEULL);
                                     a.mov_mem64_r64(AsmBuf::R14, 0, AsmBuf::RAX);

                                     // 6. HeapReAlloc(r13, 0, r14, 0x100) -> r14
                                     a.mov_r64_r64(AsmBuf::RCX, AsmBuf::R13);
                                     a.xor_r32_r32(AsmBuf::RDX, AsmBuf::RDX);
                                     a.mov_r64_r64(AsmBuf::R8, AsmBuf::R14);
                                     a.mov_r32_imm32(AsmBuf::R9, 0x100);
                                     a.call_iat64(iat.at("HeapReAlloc"));
                                     a.mov_r64_r64(AsmBuf::R14, AsmBuf::RAX);
                                     a.mov_r64_mem64(AsmBuf::RAX, AsmBuf::R14, 0);
                                     a.mov_mem64_r64(AsmBuf::RBP, 0x10, AsmBuf::RAX);

                                     // 7. HeapFree(r13, 0, r14)
                                     a.mov_r64_r64(AsmBuf::RCX, AsmBuf::R13);
                                     a.xor_r32_r32(AsmBuf::RDX, AsmBuf::RDX);
                                     a.mov_r64_r64(AsmBuf::R8, AsmBuf::R14);
                                     a.call_iat64(iat.at("HeapFree"));
                                     a.mov_mem64_r64(AsmBuf::RBP, 0x18, AsmBuf::RAX);

                                     // 8-10. TlsAlloc / TlsSetValue / TlsGetValue
                                     a.call_iat64(iat.at("TlsAlloc"));
                                     a.mov_r64_r64(AsmBuf::R15, AsmBuf::RAX);
                                     a.mov_r64_r64(AsmBuf::RCX, AsmBuf::R15);
                                     a.mov_r64_imm64(AsmBuf::RDX, 0x1337C0DECAFE0042ULL);
                                     a.call_iat64(iat.at("TlsSetValue"));
                                     a.mov_mem64_r64(AsmBuf::RBP, 0x20, AsmBuf::RAX);
                                     a.mov_r64_r64(AsmBuf::RCX, AsmBuf::R15);
                                     a.call_iat64(iat.at("TlsGetValue"));
                                     a.mov_mem64_r64(AsmBuf::RBP, 0x28, AsmBuf::RAX);

                                     // 11-12. SetLastError(0x12345) -> verify TEB+0x68 and GetLastError()
                                     a.mov_r32_imm32(AsmBuf::RCX, 0x12345);
                                     a.call_iat64(iat.at("SetLastError"));
                                     a.mov_r32_gs_disp32(AsmBuf::RAX, 0x68);
                                     a.mov_mem64_r64(AsmBuf::RBP, 0x30, AsmBuf::RAX);
                                     a.call_iat64(iat.at("GetLastError"));
                                     a.mov_mem64_r64(AsmBuf::RBP, 0x38, AsmBuf::RAX);

                                     // 13. IsDebuggerPresent()
                                     a.call_iat64(iat.at("IsDebuggerPresent"));
                                     a.mov_mem64_r64(AsmBuf::RBP, 0x40, AsmBuf::RAX);

                                     // 14-15. GetStdHandle(-10) + ReadFile(hIn, data+0x80, 11, &data[0x48], NULL)
                                     a.mov_r32_imm32(AsmBuf::RCX, 0xFFFFFFF6u);  // STD_INPUT_HANDLE (-10)
                                     a.call_iat64(iat.at("GetStdHandle"));
                                     a.mov_r64_r64(AsmBuf::RCX, AsmBuf::RAX);
                                     a.lea_r64_mem(AsmBuf::RDX, AsmBuf::RBP, 0x80);
                                     a.mov_r32_imm32(AsmBuf::R8, 11);
                                     a.lea_r64_mem(AsmBuf::R9, AsmBuf::RBP, 0x48);
                                     a.mov_mem64_imm32(AsmBuf::RSP, 0x20, 0);  // lpOverlapped = NULL
                                     a.call_iat64(iat.at("ReadFile"));

                                     // 16-17. GetStdHandle(-11) + WriteFile(hOut, data+0x80, 11, &data[0x50], NULL)
                                     a.mov_r32_imm32(AsmBuf::RCX, 0xFFFFFFF5u);  // STD_OUTPUT_HANDLE (-11)
                                     a.call_iat64(iat.at("GetStdHandle"));
                                     a.mov_r64_r64(AsmBuf::RCX, AsmBuf::RAX);
                                     a.lea_r64_mem(AsmBuf::RDX, AsmBuf::RBP, 0x80);
                                     a.mov_r32_imm32(AsmBuf::R8, 11);
                                     a.lea_r64_mem(AsmBuf::R9, AsmBuf::RBP, 0x50);
                                     a.mov_mem64_imm32(AsmBuf::RSP, 0x20, 0);  // lpOverlapped = NULL
                                     a.call_iat64(iat.at("WriteFile"));

                                     // 18. ExitProcess(42)
                                     a.mov_r32_imm32(AsmBuf::RCX, 42);
                                     a.call_iat64(iat.at("ExitProcess"));
                                     a.ret();
                                     return a.code;
                                   });

  ASSERT_NE(img, nullptr);
  MicroEmulator emu(Arch::X86_64);
  EmulationOptions opts;
  opts.record_trace = false;
  opts.max_insns = 50000;
  opts.snapshot_ranges.emplace_back(kPe64DataVa, 0x100);
  Win32EnvConfig cfg;
  const std::string stdin_str = "HELLO_KARYO";
  cfg.stdin_bytes.assign(stdin_str.begin(), stdin_str.end());
  opts.win32_env = cfg;

  auto res = emu.emulate(*img, kPe64TextVa, nullptr, opts);
  EXPECT_TRUE(res.halted_cleanly) << res.error;
  EXPECT_TRUE(res.halted_at_noreturn);
  ASSERT_TRUE(res.exit_code.has_value());
  EXPECT_EQ(*res.exit_code, 42u);

  const std::string out_str(res.stdout_bytes.begin(), res.stdout_bytes.end());
  EXPECT_EQ(out_str, stdin_str);

  ASSERT_TRUE(res.snapshots.contains(kPe64DataVa));
  const auto& data = res.snapshots.at(kPe64DataVa);
  EXPECT_EQ(read_u64_le(data, 0x00), 0x1122334455667788ULL);
  EXPECT_EQ(read_u64_le(data, 0x58), 1ULL);                   // VirtualProtect succeeded
  EXPECT_EQ(read_u32_le(data, 0x60), 0x04u);                  // old_prot == PAGE_READWRITE
  EXPECT_EQ(read_u64_le(data, 0x08), 1ULL);                   // VirtualFree succeeded
  EXPECT_EQ(read_u64_le(data, 0x10), 0xDEADBEEFCAFEBABEULL);  // HeapReAlloc preserved data
  EXPECT_EQ(read_u64_le(data, 0x18), 1ULL);                   // HeapFree succeeded
  EXPECT_EQ(read_u64_le(data, 0x20), 1ULL);                   // TlsSetValue succeeded
  EXPECT_EQ(read_u64_le(data, 0x28), 0x1337C0DECAFE0042ULL);  // TlsGetValue round-trip
  EXPECT_EQ(read_u64_le(data, 0x30), 0x12345ULL);             // TEB+0x68 synced
  EXPECT_EQ(read_u64_le(data, 0x38), 0x12345ULL);             // GetLastError()
  EXPECT_EQ(read_u64_le(data, 0x40), 0ULL);                   // IsDebuggerPresent == 0
  EXPECT_EQ(read_u32_le(data, 0x48), 11u);                    // ReadFile bytes read
  EXPECT_EQ(read_u32_le(data, 0x50), 11u);                    // WriteFile bytes written

  ASSERT_EQ(res.api_calls.size(), 18U);
  EXPECT_EQ(res.api_calls.front().name, "VirtualAlloc");
  EXPECT_EQ(res.api_calls.back().name, "ExitProcess");
  for (const auto& ev : res.api_calls) {
    EXPECT_TRUE(ev.handled) << "Unhandled API call: " << ev.name;
  }
}

TEST(Win32EnvTest, PebLdrCircularityAndDynamicGetProcAddressX64AndX86) {
  // Prepare .rdata strings: "kernel32.dll\0", "VirtualAlloc\0", "GetCurrentProcessId\0"
  std::vector<uint8_t> rdata;
  auto add_str = [&](const std::string& s) -> uint32_t {
    const uint32_t off = static_cast<uint32_t>(rdata.size());
    rdata.insert(rdata.end(), s.begin(), s.end());
    rdata.push_back(0);
    return off;
  };
  const uint32_t off_k32 = add_str("kernel32.dll");
  const uint32_t off_va = add_str("VirtualAlloc");
  const uint32_t off_pid = add_str("GetCurrentProcessId");

  // --- Part A: x86-64 ---
  {
    auto img = build_pe_with_imports(Arch::X86_64, {{"KERNEL32.dll", {"GetModuleHandleA", "GetProcAddress"}}}, rdata,
                                     [&](const std::unordered_map<std::string, VA>& iat) {
                                       AsmBuf a(kPe64TextVa);
                                       a.sub_r64_imm8(AsmBuf::RSP, 0x48);
                                       a.mov_r64_imm64(AsmBuf::RBP, kPe64DataVa);

                                       // Walk PEB->Ldr->InMemoryOrderModuleList (gs:[0x60] -> +0x18 -> +0x20).
                                       a.mov_r64_gs_disp32(AsmBuf::RAX, 0x60);
                                       a.mov_r64_mem64(AsmBuf::RAX, AsmBuf::RAX, 0x18);
                                       a.lea_r64_mem(AsmBuf::RDX, AsmBuf::RAX, 0x20);  // head
                                       a.mov_r64_mem64(AsmBuf::RCX, AsmBuf::RDX, 0);   // cur = head->Flink
                                       a.xor_r32_r32(AsmBuf::R12, AsmBuf::R12);        // count = 0
                                       a.mov_r32_imm32(AsmBuf::R15, 1);                // circular_ok = 1
                                       a.lea_r64_mem(AsmBuf::RDI, AsmBuf::RBP, 0x00);  // DllBase array

                                       const VA loop_va = a.cur_va();
                                       a.cmp_r64_r64(AsmBuf::RCX, AsmBuf::RDX);
                                       const size_t j_done = a.je_rel32();
                                       a.cmp_r64_imm8(AsmBuf::R12, 16);
                                       const size_t j_cap = a.jae_rel32();
                                       // Verify Blink->Flink == cur
                                       a.mov_r64_mem64(AsmBuf::R8, AsmBuf::RCX, 8);
                                       a.mov_r64_mem64(AsmBuf::R9, AsmBuf::R8, 0);
                                       a.cmp_r64_r64(AsmBuf::R9, AsmBuf::RCX);
                                       const size_t j_blink_ok = a.je_rel32();
                                       a.xor_r32_r32(AsmBuf::R15, AsmBuf::R15);
                                       a.patch_rel32(j_blink_ok, a.cur_va());
                                       // Store DllBase ([cur + 0x20])
                                       a.mov_r64_mem64(AsmBuf::RAX, AsmBuf::RCX, 0x20);
                                       a.mov_mem64_r64(AsmBuf::RDI, 0, AsmBuf::RAX);
                                       a.add_r64_imm8(AsmBuf::RDI, 8);
                                       a.inc_r64(AsmBuf::R12);
                                       a.mov_r64_mem64(AsmBuf::RCX, AsmBuf::RCX, 0);
                                       const size_t j_back = a.jmp_rel32();
                                       a.patch_rel32(j_back, loop_va);

                                       const VA done_va = a.cur_va();
                                       a.patch_rel32(j_done, done_va);
                                       a.patch_rel32(j_cap, done_va);
                                       // Verify head->Blink->Flink == head
                                       a.mov_r64_mem64(AsmBuf::R8, AsmBuf::RDX, 8);
                                       a.mov_r64_mem64(AsmBuf::R9, AsmBuf::R8, 0);
                                       a.cmp_r64_r64(AsmBuf::R9, AsmBuf::RDX);
                                       const size_t j_tail_ok = a.je_rel32();
                                       a.xor_r32_r32(AsmBuf::R15, AsmBuf::R15);
                                       a.patch_rel32(j_tail_ok, a.cur_va());
                                       a.mov_mem64_r64(AsmBuf::RBP, 0x40, AsmBuf::R12);  // module count
                                       a.mov_mem64_r64(AsmBuf::RBP, 0x48, AsmBuf::R15);  // circular_ok

                                       // GetModuleHandleA("kernel32.dll") -> r13
                                       a.mov_r64_imm64(AsmBuf::RCX, kPe64RdataVa + off_k32);
                                       a.call_iat64(iat.at("GetModuleHandleA"));
                                       a.mov_r64_r64(AsmBuf::R13, AsmBuf::RAX);
                                       a.mov_mem64_r64(AsmBuf::RBP, 0x50, AsmBuf::R13);

                                       // Parse synthetic PE32+ IMAGE_EXPORT_DIRECTORY (e_lfanew -> +0x88 ExportDir RVA
                                       // -> +0x18 NumberOfNames).
                                       a.mov_r32_mem32(AsmBuf::RAX, AsmBuf::R13, 0x3C);
                                       a.add_r64_r64(AsmBuf::RAX, AsmBuf::R13);
                                       a.mov_r32_mem32(AsmBuf::RCX, AsmBuf::RAX, 0x88);
                                       a.add_r64_r64(AsmBuf::RCX, AsmBuf::R13);
                                       a.mov_r32_mem32(AsmBuf::RDX, AsmBuf::RCX, 0x18);
                                       a.mov_mem64_r64(AsmBuf::RBP, 0x58, AsmBuf::RDX);

                                       // Dynamically resolve VirtualAlloc via GetProcAddress and call it.
                                       a.mov_r64_r64(AsmBuf::RCX, AsmBuf::R13);
                                       a.mov_r64_imm64(AsmBuf::RDX, kPe64RdataVa + off_va);
                                       a.call_iat64(iat.at("GetProcAddress"));
                                       a.mov_r64_r64(AsmBuf::R14, AsmBuf::RAX);
                                       a.xor_r32_r32(AsmBuf::RCX, AsmBuf::RCX);
                                       a.mov_r32_imm32(AsmBuf::RDX, 0x1000);
                                       a.mov_r32_imm32(AsmBuf::R8, 0x3000);
                                       a.mov_r32_imm32(AsmBuf::R9, 0x04);
                                       a.call_r64(AsmBuf::R14);
                                       a.mov_mem64_r64(AsmBuf::RBP, 0x60, AsmBuf::RAX);
                                       a.mov_mem32_imm32(AsmBuf::RAX, 0, 0xCAFE1234u);
                                       a.mov_r32_mem32(AsmBuf::RDX, AsmBuf::RAX, 0);
                                       a.mov_mem64_r64(AsmBuf::RBP, 0x68, AsmBuf::RDX);

                                       // Dynamically resolve GetCurrentProcessId via GetProcAddress and call it.
                                       a.mov_r64_r64(AsmBuf::RCX, AsmBuf::R13);
                                       a.mov_r64_imm64(AsmBuf::RDX, kPe64RdataVa + off_pid);
                                       a.call_iat64(iat.at("GetProcAddress"));
                                       a.call_r64(AsmBuf::RAX);
                                       a.mov_mem64_r64(AsmBuf::RBP, 0x70, AsmBuf::RAX);

                                       a.add_r64_imm8(AsmBuf::RSP, 0x48);
                                       a.ret();
                                       return a.code;
                                     });

    MicroEmulator emu(Arch::X86_64);
    EmulationOptions opts;
    opts.record_trace = false;
    opts.snapshot_ranges.emplace_back(kPe64DataVa, 0x80);
    Win32EnvConfig cfg;
    cfg.process_id = 0x2222u;
    opts.win32_env = cfg;

    auto res = emu.emulate(*img, kPe64TextVa, nullptr, opts);
    ASSERT_TRUE(res.halted_cleanly) << res.error;
    const auto& data = res.snapshots.at(kPe64DataVa);
    EXPECT_EQ(read_u64_le(data, 0x40), 4ULL);  // target + ntdll + kernel32 + ucrtbase
    EXPECT_EQ(read_u64_le(data, 0x48), 1ULL);  // circular Flink/Blink ring verified
    const VA mod0 = read_u64_le(data, 0x00);
    const VA mod1 = read_u64_le(data, 0x08);
    const VA mod2 = read_u64_le(data, 0x10);
    const VA k32_handle = read_u64_le(data, 0x50);
    EXPECT_EQ(mod0, kPe64Base);
    EXPECT_NE(mod1, 0ULL);
    EXPECT_NE(mod1, mod0);
    EXPECT_EQ(mod2, k32_handle);
    EXPECT_GE(read_u64_le(data, 0x58), 50ULL);  // synthetic kernel32 EAT NumberOfNames
    EXPECT_NE(read_u64_le(data, 0x60), 0ULL);   // dynamic VirtualAlloc VA
    EXPECT_EQ(read_u64_le(data, 0x68), 0xCAFE1234ULL);
    EXPECT_EQ(read_u64_le(data, 0x70), 0x2222ULL);
  }

  // --- Part B: x86-32 ---
  {
    auto img = build_pe_with_imports(Arch::X86, {{"KERNEL32.dll", {"GetModuleHandleA", "GetProcAddress"}}}, rdata,
                                     [&](const std::unordered_map<std::string, VA>& iat) {
                                       AsmBuf a(kPe32TextVa);
                                       a.mov_r32_imm32(AsmBuf::RBP, static_cast<uint32_t>(kPe32DataVa));

                                       // Walk FS:[0x30] -> PEB32->Ldr (+0x0C) -> InMemoryOrderModuleList (+0x14).
                                       a.mov_r32_fs_disp32(AsmBuf::RAX, 0x30);
                                       a.mov_r32_mem32(AsmBuf::RAX, AsmBuf::RAX, 0x0C);
                                       a.lea_r32_mem(AsmBuf::RDX, AsmBuf::RAX, 0x14);  // head
                                       a.mov_r32_mem32(AsmBuf::RCX, AsmBuf::RDX, 0);   // cur = head->Flink
                                       a.xor_r32_r32(AsmBuf::RSI, AsmBuf::RSI);        // count = 0
                                       a.mov_r32_imm32(AsmBuf::RBX, 1);                // circular_ok = 1
                                       a.lea_r32_mem(AsmBuf::RDI, AsmBuf::RBP, 0x00);

                                       const VA loop_va = a.cur_va();
                                       a.cmp_r32_r32(AsmBuf::RCX, AsmBuf::RDX);
                                       const size_t j_done = a.je_rel32();
                                       a.cmp_r32_imm8(AsmBuf::RSI, 16);
                                       const size_t j_cap = a.jae_rel32();
                                       // Verify Blink->Flink == cur
                                       a.mov_r32_mem32(AsmBuf::RAX, AsmBuf::RCX, 4);
                                       a.mov_r32_mem32(AsmBuf::RAX, AsmBuf::RAX, 0);
                                       a.cmp_r32_r32(AsmBuf::RAX, AsmBuf::RCX);
                                       const size_t j_ok = a.je_rel32();
                                       a.xor_r32_r32(AsmBuf::RBX, AsmBuf::RBX);
                                       a.patch_rel32(j_ok, a.cur_va());
                                       // Store DllBase ([cur + 0x10])
                                       a.mov_r32_mem32(AsmBuf::RAX, AsmBuf::RCX, 0x10);
                                       a.mov_mem32_r32(AsmBuf::RDI, 0, AsmBuf::RAX);
                                       a.add_r32_imm8(AsmBuf::RDI, 4);
                                       a.inc_r32(AsmBuf::RSI);
                                       a.mov_r32_mem32(AsmBuf::RCX, AsmBuf::RCX, 0);
                                       const size_t j_back = a.jmp_rel32();
                                       a.patch_rel32(j_back, loop_va);

                                       const VA done_va = a.cur_va();
                                       a.patch_rel32(j_done, done_va);
                                       a.patch_rel32(j_cap, done_va);
                                       a.mov_mem32_r32(AsmBuf::RBP, 0x20, AsmBuf::RSI);  // count
                                       a.mov_mem32_r32(AsmBuf::RBP, 0x24, AsmBuf::RBX);  // circular_ok

                                       // GetModuleHandleA("kernel32.dll") -> esi
                                       a.push_imm32(static_cast<uint32_t>(kPe32RdataVa + off_k32));
                                       a.call_iat32(iat.at("GetModuleHandleA"));
                                       a.mov_r32_r32(AsmBuf::RSI, AsmBuf::RAX);
                                       a.mov_mem32_r32(AsmBuf::RBP, 0x28, AsmBuf::RSI);

                                       // Parse synthetic PE32 IMAGE_EXPORT_DIRECTORY (e_lfanew -> +0x78 ExportDir RVA
                                       // -> +0x18 NumberOfNames).
                                       a.mov_r32_mem32(AsmBuf::RAX, AsmBuf::RSI, 0x3C);
                                       a.add_r32_r32(AsmBuf::RAX, AsmBuf::RSI);
                                       a.mov_r32_mem32(AsmBuf::RCX, AsmBuf::RAX, 0x78);
                                       a.add_r32_r32(AsmBuf::RCX, AsmBuf::RSI);
                                       a.mov_r32_mem32(AsmBuf::RDX, AsmBuf::RCX, 0x18);
                                       a.mov_mem32_r32(AsmBuf::RBP, 0x2C, AsmBuf::RDX);

                                       // Dynamically resolve VirtualAlloc and call it (__stdcall, 4 args).
                                       a.push_imm32(static_cast<uint32_t>(kPe32RdataVa + off_va));
                                       a.push_r32(AsmBuf::RSI);
                                       a.call_iat32(iat.at("GetProcAddress"));
                                       a.push_imm32(0x04);
                                       a.push_imm32(0x3000);
                                       a.push_imm32(0x1000);
                                       a.push_imm32(0);
                                       a.call_r32(AsmBuf::RAX);
                                       a.mov_mem32_r32(AsmBuf::RBP, 0x30, AsmBuf::RAX);
                                       a.mov_mem32_imm32(AsmBuf::RAX, 0, 0x55AA1234u);
                                       a.mov_r32_mem32(AsmBuf::RDX, AsmBuf::RAX, 0);
                                       a.mov_mem32_r32(AsmBuf::RBP, 0x34, AsmBuf::RDX);

                                       // Dynamically resolve GetCurrentProcessId and call it.
                                       a.push_imm32(static_cast<uint32_t>(kPe32RdataVa + off_pid));
                                       a.push_r32(AsmBuf::RSI);
                                       a.call_iat32(iat.at("GetProcAddress"));
                                       a.call_r32(AsmBuf::RAX);
                                       a.mov_mem32_r32(AsmBuf::RBP, 0x38, AsmBuf::RAX);
                                       a.ret();
                                       return a.code;
                                     });

    MicroEmulator emu(Arch::X86);
    EmulationOptions opts;
    opts.record_trace = false;
    opts.snapshot_ranges.emplace_back(kPe32DataVa, 0x40);
    Win32EnvConfig cfg;
    cfg.process_id = 0x3333u;
    opts.win32_env = cfg;

    auto res = emu.emulate(*img, kPe32TextVa, nullptr, opts);
    ASSERT_TRUE(res.halted_cleanly) << res.error;
    const auto& data = res.snapshots.at(kPe32DataVa);
    EXPECT_EQ(read_u32_le(data, 0x20), 4u);
    EXPECT_EQ(read_u32_le(data, 0x24), 1u);
    EXPECT_EQ(read_u32_le(data, 0x00), static_cast<uint32_t>(kPe32Base));
    EXPECT_NE(read_u32_le(data, 0x04), 0u);
    EXPECT_EQ(read_u32_le(data, 0x08), read_u32_le(data, 0x28));
    EXPECT_GE(read_u32_le(data, 0x2C), 50u);
    EXPECT_NE(read_u32_le(data, 0x30), 0u);
    EXPECT_EQ(read_u32_le(data, 0x34), 0x55AA1234u);
    EXPECT_EQ(read_u32_le(data, 0x38), 0x3333u);
  }
}

TEST(Win32EnvTest, DynamicAllocBudgetAndOverflowFailClosed) {
  auto img = build_pe_with_imports(Arch::X86_64, {{"KERNEL32.dll", {"VirtualAlloc", "GetLastError"}}}, {},
                                   [](const std::unordered_map<std::string, VA>& iat) {
                                     AsmBuf a(kPe64TextVa);
                                     a.sub_r64_imm8(AsmBuf::RSP, 0x38);
                                     a.mov_r64_imm64(AsmBuf::RBP, kPe64DataVa);

                                     // 1. Over-budget request (32 KB > 16 KB budget) -> must return 0 and set
                                     // ERROR_NOT_ENOUGH_MEMORY (8).
                                     a.xor_r32_r32(AsmBuf::RCX, AsmBuf::RCX);
                                     a.mov_r32_imm32(AsmBuf::RDX, 0x8000);
                                     a.mov_r32_imm32(AsmBuf::R8, 0x3000);
                                     a.mov_r32_imm32(AsmBuf::R9, 0x04);
                                     a.call_iat64(iat.at("VirtualAlloc"));
                                     a.mov_mem64_r64(AsmBuf::RBP, 0x00, AsmBuf::RAX);
                                     a.call_iat64(iat.at("GetLastError"));
                                     a.mov_mem64_r64(AsmBuf::RBP, 0x08, AsmBuf::RAX);

                                     // 2. Near-SIZE_MAX page-alignment overflow request -> must fail closed returning
                                     // 0.
                                     a.xor_r32_r32(AsmBuf::RCX, AsmBuf::RCX);
                                     a.mov_r64_imm64(AsmBuf::RDX, 0xFFFFFFFFFFFFF800ULL);
                                     a.mov_r32_imm32(AsmBuf::R8, 0x3000);
                                     a.mov_r32_imm32(AsmBuf::R9, 0x04);
                                     a.call_iat64(iat.at("VirtualAlloc"));
                                     a.mov_mem64_r64(AsmBuf::RBP, 0x10, AsmBuf::RAX);

                                     // 3. Within-budget 8 KB allocation succeeds and is writable.
                                     a.xor_r32_r32(AsmBuf::RCX, AsmBuf::RCX);
                                     a.mov_r32_imm32(AsmBuf::RDX, 0x2000);
                                     a.mov_r32_imm32(AsmBuf::R8, 0x3000);
                                     a.mov_r32_imm32(AsmBuf::R9, 0x04);
                                     a.call_iat64(iat.at("VirtualAlloc"));
                                     a.mov_r64_r64(AsmBuf::R12, AsmBuf::RAX);
                                     a.mov_mem64_r64(AsmBuf::RBP, 0x18, AsmBuf::R12);
                                     a.mov_mem32_imm32(AsmBuf::R12, 0, 0xA1B2C3D4u);

                                     // 4. Cumulative over-budget 12 KB (8 + 12 = 20 KB > 16 KB) fails closed without
                                     // corrupting #3.
                                     a.xor_r32_r32(AsmBuf::RCX, AsmBuf::RCX);
                                     a.mov_r32_imm32(AsmBuf::RDX, 0x3000);
                                     a.mov_r32_imm32(AsmBuf::R8, 0x3000);
                                     a.mov_r32_imm32(AsmBuf::R9, 0x04);
                                     a.call_iat64(iat.at("VirtualAlloc"));
                                     a.mov_mem64_r64(AsmBuf::RBP, 0x20, AsmBuf::RAX);

                                     // Verify #3 is intact.
                                     a.mov_r32_mem32(AsmBuf::RAX, AsmBuf::R12, 0);
                                     a.mov_mem64_r64(AsmBuf::RBP, 0x28, AsmBuf::RAX);

                                     a.add_r64_imm8(AsmBuf::RSP, 0x38);
                                     a.ret();
                                     return a.code;
                                   });

  MicroEmulator emu(Arch::X86_64);
  EmulationOptions opts;
  opts.record_trace = false;
  opts.snapshot_ranges.emplace_back(kPe64DataVa, 0x40);
  Win32EnvConfig cfg;
  cfg.max_dynamic_alloc_bytes = 16 * 1024;
  opts.win32_env = cfg;

  auto res = emu.emulate(*img, kPe64TextVa, nullptr, opts);
  ASSERT_TRUE(res.halted_cleanly) << res.error;
  const auto& data = res.snapshots.at(kPe64DataVa);
  EXPECT_EQ(read_u64_le(data, 0x00), 0ULL);
  EXPECT_EQ(read_u64_le(data, 0x08), 8ULL);  // ERROR_NOT_ENOUGH_MEMORY
  EXPECT_EQ(read_u64_le(data, 0x10), 0ULL);  // overflow rejected
  EXPECT_NE(read_u64_le(data, 0x18), 0ULL);  // 8 KB alloc succeeded
  EXPECT_EQ(read_u64_le(data, 0x20), 0ULL);  // cumulative budget exceeded
  EXPECT_EQ(read_u64_le(data, 0x28), 0xA1B2C3D4ULL);
}

TEST(Win32EnvTest, X86StdcallVsCdeclStackBalance) {
  auto img = build_pe_with_imports(Arch::X86,
                                   {
                                       {"KERNEL32.dll", {"GetCurrentProcessId", "TlsAlloc", "VirtualAlloc"}},
                                       {"ucrtbase.dll", {"malloc", "memset", "strlen", "free"}},
                                   },
                                   {}, [](const std::unordered_map<std::string, VA>& iat) {
                                     AsmBuf a(kPe32TextVa);
                                     a.mov_r32_imm32(AsmBuf::RBP, static_cast<uint32_t>(kPe32DataVa));
                                     a.mov_r32_r32(AsmBuf::RBX, AsmBuf::RSP);  // RBX = baseline ESP
                                     a.mov_r32_imm32(AsmBuf::RDI, 1);          // RDI = all_sp_checks_ok

                                     auto check_esp_delta = [&](int32_t expected_delta) {
                                       a.mov_r32_r32(AsmBuf::RDX, AsmBuf::RBX);
                                       a.sub_r32_r32(AsmBuf::RDX,
                                                     AsmBuf::RSP);  // expected: baseline - current == expected_delta
                                       a.cmp_r32_imm32(AsmBuf::RDX, static_cast<uint32_t>(expected_delta));
                                       const size_t j_ok = a.je_rel32();
                                       a.xor_r32_r32(AsmBuf::RDI, AsmBuf::RDI);
                                       a.patch_rel32(j_ok, a.cur_va());
                                     };

                                     // 1. __stdcall 0-arg: GetCurrentProcessId()
                                     a.call_iat32(iat.at("GetCurrentProcessId"));
                                     check_esp_delta(0);
                                     a.mov_mem32_r32(AsmBuf::RBP, 0x00, AsmBuf::RAX);

                                     // 2. __stdcall 0-arg: TlsAlloc()
                                     a.call_iat32(iat.at("TlsAlloc"));
                                     check_esp_delta(0);
                                     a.mov_mem32_r32(AsmBuf::RBP, 0x04, AsmBuf::RAX);

                                     // 3. __stdcall 4-arg (16B callee cleanup): VirtualAlloc(0, 0x1000, 0x3000, 0x04)
                                     a.push_imm32(0x04);
                                     a.push_imm32(0x3000);
                                     a.push_imm32(0x1000);
                                     a.push_imm32(0);
                                     a.call_iat32(iat.at("VirtualAlloc"));
                                     check_esp_delta(0);
                                     a.mov_mem32_r32(AsmBuf::RBP, 0x08, AsmBuf::RAX);

                                     // 4. __cdecl 1-arg: malloc(0x40) -> caller cleans 4 bytes
                                     a.push_imm32(0x40);
                                     a.call_iat32(iat.at("malloc"));
                                     check_esp_delta(4);
                                     a.add_r32_imm8(AsmBuf::RSP, 4);
                                     a.mov_r32_r32(AsmBuf::RSI, AsmBuf::RAX);

                                     // 5. __cdecl 3-arg: memset(ptr, 'A', 15) -> caller cleans 12 bytes
                                     a.push_imm32(15);
                                     a.push_imm32('A');
                                     a.push_r32(AsmBuf::RSI);
                                     a.call_iat32(iat.at("memset"));
                                     check_esp_delta(12);
                                     a.add_r32_imm8(AsmBuf::RSP, 12);
                                     a.mov_mem8_imm8(AsmBuf::RSI, 15, 0);

                                     // 6. __cdecl 1-arg: strlen(ptr) -> caller cleans 4 bytes
                                     a.push_r32(AsmBuf::RSI);
                                     a.call_iat32(iat.at("strlen"));
                                     check_esp_delta(4);
                                     a.add_r32_imm8(AsmBuf::RSP, 4);
                                     a.mov_mem32_r32(AsmBuf::RBP, 0x0C, AsmBuf::RAX);

                                     // 7. __cdecl 1-arg: free(ptr) -> caller cleans 4 bytes
                                     a.push_r32(AsmBuf::RSI);
                                     a.call_iat32(iat.at("free"));
                                     check_esp_delta(4);
                                     a.add_r32_imm8(AsmBuf::RSP, 4);

                                     check_esp_delta(0);
                                     a.mov_r32_r32(AsmBuf::RAX, AsmBuf::RDI);
                                     a.ret();
                                     return a.code;
                                   });

  MicroEmulator emu(Arch::X86);
  EmulationOptions opts;
  opts.record_trace = false;
  opts.snapshot_ranges.emplace_back(kPe32DataVa, 0x20);
  Win32EnvConfig cfg;
  cfg.process_id = 0x4444u;
  opts.win32_env = cfg;

  auto res = emu.emulate(*img, kPe32TextVa, nullptr, opts);
  ASSERT_TRUE(res.halted_cleanly) << res.error;
  EXPECT_EQ(res.final_regs.at("eax"), 1ULL);
  const auto& data = res.snapshots.at(kPe32DataVa);
  EXPECT_EQ(read_u32_le(data, 0x00), 0x4444u);
  EXPECT_NE(read_u32_le(data, 0x08), 0u);
  EXPECT_EQ(read_u32_le(data, 0x0C), 15u);
}

// ===========================================================================
// 2. SEH / VEH / Guard Pages / Debug Register Tests
// ===========================================================================

TEST(SehVehTest, X64VehInt3Div0Ud2AndContextMutation) {
  VA pc_int3 = 0;
  VA pc_div = 0;
  VA pc_ud2 = 0;

  auto img = build_pe_with_imports(Arch::X86_64, {{"KERNEL32.dll", {"AddVectoredExceptionHandler"}}}, {},
                                   [&](const std::unordered_map<std::string, VA>& iat) {
                                     AsmBuf a(kPe64TextVa);
                                     a.sub_r64_imm8(AsmBuf::RSP, 0x28);

                                     // Register VEH handler.
                                     a.mov_r32_imm32(AsmBuf::RCX, 1);
                                     const size_t veh_imm_off = a.mov_r64_imm64(AsmBuf::RDX, 0);
                                     a.call_iat64(iat.at("AddVectoredExceptionHandler"));

                                     // 1. int3 (1 byte)
                                     a.xor_r32_r32(AsmBuf::RAX, AsmBuf::RAX);
                                     pc_int3 = a.cur_va();
                                     a.int3();
                                     a.mov_r64_r64(AsmBuf::R12, AsmBuf::RAX);

                                     // 2. div ecx with ecx == 0 (2 bytes: F7 F1)
                                     a.xor_r32_r32(AsmBuf::RDX, AsmBuf::RDX);
                                     a.mov_r32_imm32(AsmBuf::RAX, 100);
                                     a.xor_r32_r32(AsmBuf::RCX, AsmBuf::RCX);
                                     pc_div = a.cur_va();
                                     a.bytes({0xF7, 0xF1});
                                     a.mov_r64_r64(AsmBuf::R13, AsmBuf::RAX);

                                     // 3. ud2 (2 bytes: 0F 0B)
                                     pc_ud2 = a.cur_va();
                                     a.ud2();
                                     a.mov_r64_r64(AsmBuf::R14, AsmBuf::RAX);

                                     // Sum all mutated RAX values: 0x1111 + 0x2222 + 0x3333 = 0x6666.
                                     a.mov_r64_r64(AsmBuf::RAX, AsmBuf::R12);
                                     a.add_r64_r64(AsmBuf::RAX, AsmBuf::R13);
                                     a.add_r64_r64(AsmBuf::RAX, AsmBuf::R14);
                                     a.add_r64_imm8(AsmBuf::RSP, 0x28);
                                     a.ret();

                                     // VEH handler(PEXCEPTION_POINTERS rcx)
                                     const VA veh_va = a.cur_va();
                                     a.patch_u64(veh_imm_off, veh_va);
                                     a.mov_r64_mem64(AsmBuf::RDX, AsmBuf::RCX, 0);  // ExceptionRecord
                                     a.mov_r64_mem64(AsmBuf::R8, AsmBuf::RCX, 8);   // ContextRecord
                                     a.mov_r32_mem32(AsmBuf::RAX, AsmBuf::RDX, 0);  // ExceptionCode

                                     // Case 1: STATUS_BREAKPOINT -> verify Context->Rip == pc_int3, Rip += 1, Rax =
                                     // 0x1111
                                     a.cmp_r32_imm32(AsmBuf::RAX, ntstatus::kBreakpoint);
                                     const size_t j_not_bp = a.jne_rel32();
                                     a.mov_r64_imm64(AsmBuf::R9, pc_int3);
                                     a.mov_r64_mem64(AsmBuf::R10, AsmBuf::R8, 0xF8);
                                     a.cmp_r64_r64(AsmBuf::R10, AsmBuf::R9);
                                     const size_t j_bad_bp = a.jne_rel32();
                                     a.add_mem64_imm8(AsmBuf::R8, 0xF8, 1);
                                     a.mov_mem64_imm32(AsmBuf::R8, 0x78, 0x1111);
                                     a.mov_r32_imm32(AsmBuf::RAX, 0xFFFFFFFFu);
                                     a.ret();

                                     // Case 2: STATUS_INTEGER_DIVIDE_BY_ZERO -> Rip += 2, Rax = 0x2222
                                     a.patch_rel32(j_not_bp, a.cur_va());
                                     a.cmp_r32_imm32(AsmBuf::RAX, ntstatus::kIntegerDivideByZero);
                                     const size_t j_not_div = a.jne_rel32();
                                     a.add_mem64_imm8(AsmBuf::R8, 0xF8, 2);
                                     a.mov_mem64_imm32(AsmBuf::R8, 0x78, 0x2222);
                                     a.mov_r32_imm32(AsmBuf::RAX, 0xFFFFFFFFu);
                                     a.ret();

                                     // Case 3: STATUS_ILLEGAL_INSTRUCTION -> Rip += 2, Rax = 0x3333
                                     a.patch_rel32(j_not_div, a.cur_va());
                                     a.cmp_r32_imm32(AsmBuf::RAX, ntstatus::kIllegalInstruction);
                                     const size_t j_not_ud2 = a.jne_rel32();
                                     a.add_mem64_imm8(AsmBuf::R8, 0xF8, 2);
                                     a.mov_mem64_imm32(AsmBuf::R8, 0x78, 0x3333);
                                     a.mov_r32_imm32(AsmBuf::RAX, 0xFFFFFFFFu);
                                     a.ret();

                                     const VA bad_va = a.cur_va();
                                     a.patch_rel32(j_bad_bp, bad_va);
                                     a.patch_rel32(j_not_ud2, bad_va);
                                     a.xor_r32_r32(AsmBuf::RAX, AsmBuf::RAX);  // EXCEPTION_CONTINUE_SEARCH
                                     a.ret();
                                     return a.code;
                                   });

  MicroEmulator emu(Arch::X86_64);
  EmulationOptions opts;
  opts.record_trace = false;
  opts.win32_env = Win32EnvConfig{};

  auto res = emu.emulate(*img, kPe64TextVa, nullptr, opts);
  ASSERT_TRUE(res.halted_cleanly) << res.error;
  EXPECT_EQ(res.final_regs.at("r12"), 0x1111ULL);
  EXPECT_EQ(res.final_regs.at("r13"), 0x2222ULL);
  EXPECT_EQ(res.final_regs.at("r14"), 0x3333ULL);
  EXPECT_EQ(res.final_regs.at("rax"), 0x6666ULL);

  ASSERT_EQ(res.exceptions.size(), 3U);
  EXPECT_EQ(res.exceptions[0].code, ntstatus::kBreakpoint);
  EXPECT_EQ(res.exceptions[0].exception_address, pc_int3);
  EXPECT_EQ(res.exceptions[0].kind, "veh");
  EXPECT_TRUE(res.exceptions[0].handled);
  EXPECT_EQ(res.exceptions[1].code, ntstatus::kIntegerDivideByZero);
  EXPECT_EQ(res.exceptions[1].exception_address, pc_div);
  EXPECT_TRUE(res.exceptions[1].handled);
  EXPECT_EQ(res.exceptions[2].code, ntstatus::kIllegalInstruction);
  EXPECT_EQ(res.exceptions[2].exception_address, pc_ud2);
  EXPECT_TRUE(res.exceptions[2].handled);
}

TEST(SehVehTest, X64PageGuardMidTbExactRipSync) {
  VA fault_load_va = 0;

  auto img = build_pe_with_imports(Arch::X86_64, {{"KERNEL32.dll", {"AddVectoredExceptionHandler", "VirtualAlloc"}}},
                                   {}, [&](const std::unordered_map<std::string, VA>& iat) {
                                     AsmBuf a(kPe64TextVa);
                                     a.sub_r64_imm8(AsmBuf::RSP, 0x28);

                                     // Register VEH.
                                     a.mov_r32_imm32(AsmBuf::RCX, 1);
                                     const size_t veh_imm_off = a.mov_r64_imm64(AsmBuf::RDX, 0);
                                     a.call_iat64(iat.at("AddVectoredExceptionHandler"));

                                     // Allocate a PAGE_READWRITE | PAGE_GUARD (0x104) page -> RSI.
                                     a.xor_r32_r32(AsmBuf::RCX, AsmBuf::RCX);
                                     a.mov_r32_imm32(AsmBuf::RDX, 0x1000);
                                     a.mov_r32_imm32(AsmBuf::R8, 0x3000);
                                     a.mov_r32_imm32(AsmBuf::R9, 0x104);
                                     a.call_iat64(iat.at("VirtualAlloc"));
                                     a.mov_r64_r64(AsmBuf::RSI, AsmBuf::RAX);

                                     // Force a fresh multi-instruction TB beginning at `inc rbx; mov eax, [rsi]`.
                                     a.xor_r32_r32(AsmBuf::RBX, AsmBuf::RBX);
                                     a.bytes({0xEB, 0x00});  // jmp +0 -> starts new TB
                                     a.inc_r64(AsmBuf::RBX);
                                     fault_load_va = a.cur_va();
                                     a.bytes({0x8B, 0x06});  // mov eax, [rsi] (mid-TB guard page fault!)
                                     a.add_r64_imm8(AsmBuf::RSP, 0x28);
                                     a.ret();

                                     // VEH: verify STATUS_GUARD_PAGE_VIOLATION, write 0x5A5A5A5A to fault_addr
                                     // (one-shot guard already stripped), and return EXCEPTION_CONTINUE_EXECUTION
                                     // without modifying Context->Rip.
                                     const VA veh_va = a.cur_va();
                                     a.patch_u64(veh_imm_off, veh_va);
                                     a.mov_r64_mem64(AsmBuf::RDX, AsmBuf::RCX, 0);  // ExceptionRecord
                                     a.mov_r32_mem32(AsmBuf::RAX, AsmBuf::RDX, 0);  // ExceptionCode
                                     a.cmp_r32_imm32(AsmBuf::RAX, ntstatus::kGuardPageViolation);
                                     const size_t j_bad = a.jne_rel32();
                                     a.mov_r64_mem64(AsmBuf::R9, AsmBuf::RDX,
                                                     0x28);  // ExceptionInformation[1] = fault_address
                                     a.mov_mem32_imm32(AsmBuf::R9, 0, 0x5A5A5A5Au);
                                     a.mov_r32_imm32(AsmBuf::RAX, 0xFFFFFFFFu);
                                     a.ret();

                                     a.patch_rel32(j_bad, a.cur_va());
                                     a.xor_r32_r32(AsmBuf::RAX, AsmBuf::RAX);
                                     a.ret();
                                     return a.code;
                                   });

  MicroEmulator emu(Arch::X86_64);
  EmulationOptions opts;
  // Disable per-instruction tracing so Unicorn translates multi-instruction TBs.
  opts.record_trace = false;
  opts.count_insns = false;
  opts.win32_env = Win32EnvConfig{};

  auto res = emu.emulate(*img, kPe64TextVa, nullptr, opts);
  ASSERT_TRUE(res.halted_cleanly) << res.error;
  EXPECT_EQ(res.final_regs.at("rbx"), 1ULL);
  EXPECT_EQ(res.final_regs.at("rax"), 0x5A5A5A5AULL);
  ASSERT_EQ(res.exceptions.size(), 1U);
  EXPECT_EQ(res.exceptions[0].code, ntstatus::kGuardPageViolation);
  EXPECT_EQ(res.exceptions[0].exception_address, fault_load_va);
  EXPECT_EQ(res.exceptions[0].access_type, 0u);
  EXPECT_TRUE(res.exceptions[0].handled);
}

TEST(SehVehTest, X64VehHwBreakpointAndTrapFlagSingleStep) {
  // --- Sub-case A: Hardware execution breakpoint (DR0 + DR7 = 1) ---
  {
    VA target_pc = 0;
    auto img = build_pe_with_imports(Arch::X86_64, {{"KERNEL32.dll", {"AddVectoredExceptionHandler"}}}, {},
                                     [&](const std::unordered_map<std::string, VA>& iat) {
                                       AsmBuf a(kPe64TextVa);
                                       a.sub_r64_imm8(AsmBuf::RSP, 0x28);
                                       a.mov_r32_imm32(AsmBuf::RCX, 1);
                                       const size_t veh_imm_off = a.mov_r64_imm64(AsmBuf::RDX, 0);
                                       a.call_iat64(iat.at("AddVectoredExceptionHandler"));

                                       a.xor_r32_r32(AsmBuf::RBX, AsmBuf::RBX);
                                       a.int3();
                                       a.nop();
                                       a.nop();
                                       target_pc = a.cur_va();
                                       a.inc_r64(AsmBuf::RBX);
                                       a.add_r64_imm8(AsmBuf::RSP, 0x28);
                                       a.ret();

                                       const VA veh_va = a.cur_va();
                                       a.patch_u64(veh_imm_off, veh_va);
                                       a.mov_r64_mem64(AsmBuf::RDX, AsmBuf::RCX, 0);
                                       a.mov_r64_mem64(AsmBuf::R8, AsmBuf::RCX, 8);
                                       a.mov_r32_mem32(AsmBuf::RAX, AsmBuf::RDX, 0);

                                       a.cmp_r32_imm32(AsmBuf::RAX, ntstatus::kBreakpoint);
                                       const size_t j_not_bp = a.jne_rel32();
                                       a.add_mem64_imm8(AsmBuf::R8, 0xF8, 1);
                                       a.mov_r64_imm64(AsmBuf::R9, target_pc);
                                       a.mov_mem64_r64(AsmBuf::R8, 0x48, AsmBuf::R9);  // Context->Dr0 = target_pc
                                       a.mov_mem64_imm32(AsmBuf::R8, 0x70, 1);         // Context->Dr7 = 1 (L0 exec)
                                       a.mov_r32_imm32(AsmBuf::RAX, 0xFFFFFFFFu);
                                       a.ret();

                                       a.patch_rel32(j_not_bp, a.cur_va());
                                       a.cmp_r32_imm32(AsmBuf::RAX, ntstatus::kSingleStep);
                                       const size_t j_bad = a.jne_rel32();
                                       a.mov_r64_imm64(AsmBuf::R9, target_pc);
                                       a.mov_r64_mem64(AsmBuf::R10, AsmBuf::R8, 0xF8);
                                       a.cmp_r64_r64(AsmBuf::R10, AsmBuf::R9);
                                       const size_t j_bad_pc = a.jne_rel32();
                                       a.mov_mem64_imm32(AsmBuf::R8, 0x70, 0);  // clear Dr7
                                       a.mov_mem64_imm32(AsmBuf::R8, 0x78, 0x7777);
                                       a.mov_r32_imm32(AsmBuf::RAX, 0xFFFFFFFFu);
                                       a.ret();

                                       const VA bad_va = a.cur_va();
                                       a.patch_rel32(j_bad, bad_va);
                                       a.patch_rel32(j_bad_pc, bad_va);
                                       a.xor_r32_r32(AsmBuf::RAX, AsmBuf::RAX);
                                       a.ret();
                                       return a.code;
                                     });

    MicroEmulator emu(Arch::X86_64);
    EmulationOptions opts;
    opts.record_trace = false;
    opts.win32_env = Win32EnvConfig{};

    auto res = emu.emulate(*img, kPe64TextVa, nullptr, opts);
    ASSERT_TRUE(res.halted_cleanly) << res.error;
    EXPECT_EQ(res.final_regs.at("rax"), 0x7777ULL);
    EXPECT_EQ(res.final_regs.at("rbx"), 1ULL);
    ASSERT_EQ(res.exceptions.size(), 2U);
    EXPECT_EQ(res.exceptions[1].code, ntstatus::kSingleStep);
    EXPECT_EQ(res.exceptions[1].exception_address, target_pc);
  }

  // --- Sub-case B: Trap Flag single-step (EFlags |= 0x100) ---
  {
    VA insn2_va = 0;
    auto img = build_pe_with_imports(Arch::X86_64, {{"KERNEL32.dll", {"AddVectoredExceptionHandler"}}}, {},
                                     [&](const std::unordered_map<std::string, VA>& iat) {
                                       AsmBuf a(kPe64TextVa);
                                       a.sub_r64_imm8(AsmBuf::RSP, 0x28);
                                       a.mov_r32_imm32(AsmBuf::RCX, 1);
                                       const size_t veh_imm_off = a.mov_r64_imm64(AsmBuf::RDX, 0);
                                       a.call_iat64(iat.at("AddVectoredExceptionHandler"));

                                       a.xor_r32_r32(AsmBuf::RBX, AsmBuf::RBX);
                                       a.xor_r32_r32(AsmBuf::RCX, AsmBuf::RCX);
                                       a.int3();
                                       a.inc_r64(AsmBuf::RBX);  // insn1: executes under TF
                                       insn2_va = a.cur_va();
                                       a.inc_r64(AsmBuf::RCX);  // insn2: STATUS_SINGLE_STEP fires here
                                       a.add_r64_imm8(AsmBuf::RSP, 0x28);
                                       a.ret();

                                       const VA veh_va = a.cur_va();
                                       a.patch_u64(veh_imm_off, veh_va);
                                       a.mov_r64_mem64(AsmBuf::RDX, AsmBuf::RCX, 0);
                                       a.mov_r64_mem64(AsmBuf::R8, AsmBuf::RCX, 8);
                                       a.mov_r32_mem32(AsmBuf::RAX, AsmBuf::RDX, 0);

                                       a.cmp_r32_imm32(AsmBuf::RAX, ntstatus::kBreakpoint);
                                       const size_t j_not_bp = a.jne_rel32();
                                       a.add_mem64_imm8(AsmBuf::R8, 0xF8, 1);
                                       a.or_mem32_imm32(AsmBuf::R8, 0x44, 0x100u);  // Context->EFlags |= TF
                                       a.mov_r32_imm32(AsmBuf::RAX, 0xFFFFFFFFu);
                                       a.ret();

                                       a.patch_rel32(j_not_bp, a.cur_va());
                                       a.cmp_r32_imm32(AsmBuf::RAX, ntstatus::kSingleStep);
                                       const size_t j_bad = a.jne_rel32();
                                       a.mov_r64_imm64(AsmBuf::R9, insn2_va);
                                       a.mov_r64_mem64(AsmBuf::R10, AsmBuf::R8, 0xF8);
                                       a.cmp_r64_r64(AsmBuf::R10, AsmBuf::R9);
                                       const size_t j_bad_pc = a.jne_rel32();
                                       a.mov_r64_mem64(AsmBuf::R10, AsmBuf::R8, 0x90);  // Context->Rbx must be 1
                                       a.cmp_r64_imm8(AsmBuf::R10, 1);
                                       const size_t j_bad_rbx = a.jne_rel32();
                                       a.mov_mem64_imm32(AsmBuf::R8, 0x78, 0x8888);
                                       a.mov_r32_imm32(AsmBuf::RAX, 0xFFFFFFFFu);
                                       a.ret();

                                       const VA bad_va = a.cur_va();
                                       a.patch_rel32(j_bad, bad_va);
                                       a.patch_rel32(j_bad_pc, bad_va);
                                       a.patch_rel32(j_bad_rbx, bad_va);
                                       a.xor_r32_r32(AsmBuf::RAX, AsmBuf::RAX);
                                       a.ret();
                                       return a.code;
                                     });

    MicroEmulator emu(Arch::X86_64);
    EmulationOptions opts;
    opts.record_trace = false;
    opts.win32_env = Win32EnvConfig{};

    auto res = emu.emulate(*img, kPe64TextVa, nullptr, opts);
    ASSERT_TRUE(res.halted_cleanly) << res.error;
    EXPECT_EQ(res.final_regs.at("rax"), 0x8888ULL);
    EXPECT_EQ(res.final_regs.at("rbx"), 1ULL);
    EXPECT_EQ(res.final_regs.at("rcx"), 1ULL);
    ASSERT_EQ(res.exceptions.size(), 2U);
    EXPECT_EQ(res.exceptions[1].code, ntstatus::kSingleStep);
    EXPECT_EQ(res.exceptions[1].exception_address, insn2_va);
  }
}

TEST(SehVehTest, X86Fs0SehChainContinueSearchAndContinueExecution) {
  constexpr VA kCodeVa = 0x00401000ULL;
  constexpr VA kDataVa = 0x00403000ULL;
  VA handler1_va = 0;
  VA handler2_va = 0;

  AsmBuf a(kCodeVa);
  // Install Frame 2 (outer) on stack: [Next = fs:[0], Handler = handler2_va]
  const size_t h2_push_off = a.code.size() + 1;
  a.push_imm32(0);
  a.push_fs_0();
  a.mov_fs_0_r32(AsmBuf::RSP);

  // Install Frame 1 (inner) on stack: [Next = fs:[0], Handler = handler1_va]
  const size_t h1_push_off = a.code.size() + 1;
  a.push_imm32(0);
  a.push_fs_0();
  a.mov_fs_0_r32(AsmBuf::RSP);

  // Fault on 2-byte ud2.
  a.xor_r32_r32(AsmBuf::RAX, AsmBuf::RAX);
  a.ud2();
  a.add_r32_imm8(AsmBuf::RSP, 16);
  a.ret();

  // Handler 1: record invocation in [kDataVa], return ExceptionContinueSearch (1).
  handler1_va = a.cur_va();
  const uint32_t h1_u32 = static_cast<uint32_t>(handler1_va);
  std::memcpy(a.code.data() + h1_push_off, &h1_u32, 4);
  a.inc_dword_abs32(kDataVa);
  a.mov_r32_imm32(AsmBuf::RAX, 1);
  a.ret();

  // Handler 2: verify ExceptionCode, set Context.Eax = 0x1337, skip 2-byte ud2, return ExceptionContinueExecution (0).
  handler2_va = a.cur_va();
  const uint32_t h2_u32 = static_cast<uint32_t>(handler2_va);
  std::memcpy(a.code.data() + h2_push_off, &h2_u32, 4);
  a.mov_r32_mem32(AsmBuf::RCX, AsmBuf::RSP, 4);  // ExcRec
  a.cmp_dword_mem_imm32(AsmBuf::RCX, 0, ntstatus::kIllegalInstruction);
  const size_t j_bad = a.jne_rel32();
  a.mov_r32_mem32(AsmBuf::RDX, AsmBuf::RSP, 12);  // ContextRecord
  a.mov_mem32_imm32(AsmBuf::RDX, 0xB0, 0x1337u);  // Context.Eax = 0x1337
  a.add_mem32_imm8(AsmBuf::RDX, 0xB8, 2);         // Context.Eip += 2
  a.xor_r32_r32(AsmBuf::RAX, AsmBuf::RAX);        // ExceptionContinueExecution (0)
  a.ret();
  a.patch_rel32(j_bad, a.cur_va());
  a.mov_r32_imm32(AsmBuf::RAX, 1);
  a.ret();

  auto img = PEImage::from_raw_code(Arch::X86, 0x00400000ULL, kCodeVa, a.code);
  OverlayMap ov = img->clone_overlay();
  ov.add_region(kDataVa, std::vector<uint8_t>(0x1000, 0), MemoryMutability::Mutable, "data");

  MicroEmulator emu(Arch::X86);
  EmulationOptions opts;
  opts.record_trace = false;
  opts.snapshot_ranges.emplace_back(kDataVa, 0x10);
  opts.win32_env = Win32EnvConfig{};

  auto res = emu.emulate(*img, kCodeVa, &ov, opts);
  ASSERT_TRUE(res.halted_cleanly) << res.error;
  EXPECT_EQ(res.final_regs.at("eax"), 0x1337ULL);
  EXPECT_EQ(read_u32_le(res.snapshots.at(kDataVa), 0), 1u);
  ASSERT_EQ(res.exceptions.size(), 2U);
  EXPECT_EQ(res.exceptions[0].kind, "seh");
  EXPECT_EQ(res.exceptions[0].handler_va, handler1_va);
  EXPECT_TRUE(res.exceptions[0].handled);
  EXPECT_EQ(res.exceptions[1].kind, "seh");
  EXPECT_EQ(res.exceptions[1].handler_va, handler2_va);
  EXPECT_TRUE(res.exceptions[1].handled);
}

TEST(SehVehTest, FastfailInt29NonCatchableAndMaxExceptionsFailClosed) {
  // --- Sub-case A: int 0x29 fastfail must bypass VEH and halt at noreturn ---
  {
    auto img = build_pe_with_imports(Arch::X86_64, {{"KERNEL32.dll", {"AddVectoredExceptionHandler"}}}, {},
                                     [](const std::unordered_map<std::string, VA>& iat) {
                                       AsmBuf a(kPe64TextVa);
                                       a.sub_r64_imm8(AsmBuf::RSP, 0x28);
                                       a.mov_r32_imm32(AsmBuf::RCX, 1);
                                       const size_t veh_imm_off = a.mov_r64_imm64(AsmBuf::RDX, 0);
                                       a.call_iat64(iat.at("AddVectoredExceptionHandler"));

                                       a.mov_r32_imm32(AsmBuf::RCX, 2);  // FAST_FAIL_STACK_COOKIE_CHECK_FAILURE
                                       a.bytes({0xCD, 0x29});            // int 0x29
                                       a.add_r64_imm8(AsmBuf::RSP, 0x28);
                                       a.ret();

                                       // VEH handler writes sentinel if erroneously invoked and returns -1.
                                       const VA veh_va = a.cur_va();
                                       a.patch_u64(veh_imm_off, veh_va);
                                       a.mov_r64_imm64(AsmBuf::R9, kPe64DataVa);
                                       a.mov_mem32_imm32(AsmBuf::R9, 0, 0xDEADu);
                                       a.mov_r32_imm32(AsmBuf::RAX, 0xFFFFFFFFu);
                                       a.ret();
                                       return a.code;
                                     });

    MicroEmulator emu(Arch::X86_64);
    EmulationOptions opts;
    opts.record_trace = false;
    opts.snapshot_ranges.emplace_back(kPe64DataVa, 0x10);
    opts.win32_env = Win32EnvConfig{};

    auto res = emu.emulate(*img, kPe64TextVa, nullptr, opts);
    EXPECT_FALSE(res.halted_cleanly);
    EXPECT_TRUE(res.halted_at_noreturn);
    EXPECT_EQ(read_u32_le(res.snapshots.at(kPe64DataVa), 0), 0u);  // VEH was never called
    ASSERT_EQ(res.exceptions.size(), 1U);
    EXPECT_EQ(res.exceptions[0].kind, "fastfail");
    EXPECT_EQ(res.exceptions[0].code, ntstatus::kStackBufferOverrun);
    EXPECT_FALSE(res.exceptions[0].handled);
  }

  // --- Sub-case B: Infinite exception loop fails closed cleanly after max_exceptions ---
  {
    auto img = build_pe_with_imports(Arch::X86_64, {{"KERNEL32.dll", {"AddVectoredExceptionHandler"}}}, {},
                                     [](const std::unordered_map<std::string, VA>& iat) {
                                       AsmBuf a(kPe64TextVa);
                                       a.sub_r64_imm8(AsmBuf::RSP, 0x28);
                                       a.mov_r32_imm32(AsmBuf::RCX, 1);
                                       const size_t veh_imm_off = a.mov_r64_imm64(AsmBuf::RDX, 0);
                                       a.call_iat64(iat.at("AddVectoredExceptionHandler"));

                                       a.ud2();  // re-faults forever when VEH doesn't advance Rip
                                       a.add_r64_imm8(AsmBuf::RSP, 0x28);
                                       a.ret();

                                       const VA veh_va = a.cur_va();
                                       a.patch_u64(veh_imm_off, veh_va);
                                       a.mov_r32_imm32(AsmBuf::RAX, 0xFFFFFFFFu);
                                       a.ret();
                                       return a.code;
                                     });

    MicroEmulator emu(Arch::X86_64);
    EmulationOptions opts;
    opts.record_trace = false;
    Win32EnvConfig cfg;
    cfg.max_exceptions = 5;
    opts.win32_env = cfg;

    auto res = emu.emulate(*img, kPe64TextVa, nullptr, opts);
    EXPECT_FALSE(res.halted_cleanly);
    EXPECT_FALSE(res.halted_at_noreturn);
    EXPECT_NE(res.error.find("Maximum exception limit"), std::string::npos) << res.error;
    ASSERT_EQ(res.exceptions.size(), 6U);  // 5 handled + 1 limit-exceeded unhandled
    EXPECT_EQ(res.exceptions.back().kind, "unhandled");
    EXPECT_FALSE(res.exceptions.back().handled);
  }
}

// ===========================================================================
// 3. Native TTD Engine Tests
// ===========================================================================

TEST(TtdSessionTest, MultiCheckpointSeekStepForwardBackAndRegsMatchGroundTruth) {
  // Deterministic 100-iteration loop (6 insns/iter + 1 ret = 601 steps):
  //   loop: add rax, rbx; mov [rdi], eax; add rdi, 4; inc rcx; cmp rcx, 100; jb loop; ret
  AsmBuf a(kRawCodeBase);
  const VA pc0 = a.cur_va();
  a.add_r64_r64(AsmBuf::RAX, AsmBuf::RBX);
  const VA pc1 = a.cur_va();
  a.mov_mem32_r32(AsmBuf::RDI, 0, AsmBuf::RAX);
  const VA pc2 = a.cur_va();
  a.add_r64_imm8(AsmBuf::RDI, 4);
  const VA pc3 = a.cur_va();
  a.inc_r64(AsmBuf::RCX);
  const VA pc4 = a.cur_va();
  a.cmp_r64_imm8(AsmBuf::RCX, 100);
  const VA pc5 = a.cur_va();
  const size_t j_loop = a.jb_rel32();
  a.patch_rel32(j_loop, pc0);
  const VA pc_ret = a.cur_va();
  a.ret();

  struct GroundState {
    VA rip = 0;
    uint64_t rax = 0;
    uint64_t rcx = 0;
    uint64_t rdi = 0;
    uint32_t written_count = 0;
    uint32_t last_written_val = 0;
  };
  std::vector<GroundState> truth;
  {
    uint64_t rax = 0x100, rbx = 3, rcx = 0, rdi = kRawDataBase;
    uint32_t wcnt = 0, last_val = 0;
    for (int iter = 0; iter < 100; ++iter) {
      truth.push_back({pc0, rax, rcx, rdi, wcnt, last_val});
      rax += rbx;
      truth.push_back({pc1, rax, rcx, rdi, wcnt, last_val});
      last_val = static_cast<uint32_t>(rax);
      ++wcnt;
      truth.push_back({pc2, rax, rcx, rdi, wcnt, last_val});
      rdi += 4;
      truth.push_back({pc3, rax, rcx, rdi, wcnt, last_val});
      ++rcx;
      truth.push_back({pc4, rax, rcx, rdi, wcnt, last_val});
      truth.push_back({pc5, rax, rcx, rdi, wcnt, last_val});
    }
    truth.push_back({pc_ret, rax, rcx, rdi, wcnt, last_val});
    // Final state after `ret` reaches the return sentinel:
    truth.push_back({0, rax, rcx, rdi, wcnt, last_val});
  }

  auto img = PEImage::from_raw_code(Arch::X86_64, 0x140000000ULL, kRawCodeBase, a.code);
  OverlayMap ov = img->clone_overlay();
  ov.add_region(kRawDataBase, std::vector<uint8_t>(0x1000, 0), MemoryMutability::Mutable, "data");

  for (bool compress : {true, false}) {
    TtdRecordOptions opts;
    opts.checkpoint_interval = 40;
    opts.compress_checkpoints = compress;
    opts.emu.initial_regs["rax"] = 0x100;
    opts.emu.initial_regs["rbx"] = 3;
    opts.emu.initial_regs["rcx"] = 0;
    opts.emu.initial_regs["rdi"] = kRawDataBase;
    opts.emu.max_insns = 10000;

    auto ttd = TtdSession::record(*img, kRawCodeBase, &ov, opts);
    ASSERT_NE(ttd, nullptr);
    ASSERT_TRUE(ttd->halted_cleanly()) << ttd->error();
    EXPECT_EQ(ttd->total_steps(), 601ULL);
    EXPECT_GE(ttd->checkpoint_count(), 15U);

    // Out-of-bounds seeks & steps must fail closed.
    EXPECT_FALSE(ttd->seek(ttd->total_steps() + 1));
    EXPECT_FALSE(ttd->seek(ttd->total_steps() + 999));
    ASSERT_TRUE(ttd->seek(0));
    EXPECT_FALSE(ttd->step_back(1));
    ASSERT_TRUE(ttd->seek(ttd->total_steps()));
    EXPECT_FALSE(ttd->step_forward(1));

    auto verify_step = [&](uint64_t s) {
      SCOPED_TRACE("compress=" + std::to_string(compress) + " step=" + std::to_string(s));
      const auto& gt = truth.at(static_cast<size_t>(s));
      auto r = ttd->regs();
      EXPECT_EQ(ttd->current_step(), s);
      if (s < ttd->total_steps()) EXPECT_EQ(r.at("rip"), gt.rip);
      EXPECT_EQ(r.at("rax"), gt.rax);
      EXPECT_EQ(r.at("rcx"), gt.rcx);
      EXPECT_EQ(r.at("rdi"), gt.rdi);
      EXPECT_EQ(ttd->regs_at(s).at("rax"), gt.rax);
      if (gt.written_count > 0) {
        auto mem = ttd->read_mem(kRawDataBase + VA{gt.written_count - 1} * 4, 4);
        ASSERT_TRUE(mem.has_value());
        EXPECT_EQ(read_u32_le(*mem, 0), gt.last_written_val);
      } else {
        auto mem = ttd->read_mem(kRawDataBase, 4);
        ASSERT_TRUE(mem.has_value());
        EXPECT_EQ(read_u32_le(*mem, 0), 0u);
      }
    };

    const std::vector<uint64_t> jumps = {0, 1, 39, 40, 41, 125, 319, 599, 600, 601, 400, 17, 520, 40, 0};
    for (uint64_t s : jumps) {
      ASSERT_TRUE(ttd->seek(s));
      verify_step(s);
    }

    // Step forward and step back across checkpoint boundaries (39 -> 40 -> 41 -> 38).
    ASSERT_TRUE(ttd->seek(38));
    for (uint64_t s = 39; s <= 43; ++s) {
      ASSERT_TRUE(ttd->step_forward(1));
      verify_step(s);
    }
    ASSERT_TRUE(ttd->step_back(5));
    verify_step(38);
  }
}

TEST(TtdSessionTest, ReverseAndForwardMemoryWriteReadAndPcQueries) {
  VA w1_pc = 0, w2_pc = 0, r1_pc = 0, hook_pc = 0, r2_pc = 0, r3_pc = 0, loop_pc = 0;

  auto img = build_pe_with_imports(Arch::X86_64, {{"KERNEL32.dll", {"GetStdHandle", "ReadFile"}}}, {},
                                   [&](const std::unordered_map<std::string, VA>& iat) {
                                     AsmBuf a(kPe64TextVa);
                                     a.sub_r64_imm8(AsmBuf::RSP, 0x48);
                                     a.mov_r64_imm64(AsmBuf::RBP, kPe64DataVa);

                                     auto emit_call_rel32 = [&]() -> size_t {
                                       a.u8(0xE8);
                                       const size_t off = a.code.size();
                                       a.i32(0);
                                       return off;
                                     };

                                     // Write 1: aligned 4-byte guest write [kPe64DataVa] = 0x11223344
                                     w1_pc = a.cur_va();
                                     a.mov_mem32_imm32(AsmBuf::RBP, 0, 0x11223344u);
                                     const size_t c1 = emit_call_rel32();

                                     // Write 2: unaligned overlapping 2-byte guest write [kPe64DataVa + 1] = 0xAABB
                                     w2_pc = a.cur_va();
                                     a.mov_mem16_imm16(AsmBuf::RBP, 1, 0xAABBu);
                                     // Read 1: 4-byte read from [kPe64DataVa] -> 0x11AABB44
                                     r1_pc = a.cur_va();
                                     a.mov_r32_mem32(AsmBuf::R12, AsmBuf::RBP, 0);
                                     const size_t c2 = emit_call_rel32();

                                     // Write 3: host-side PcHookSpec write at `hook_pc` -> writes 0x88776655 to
                                     // [kPe64DataVa]
                                     hook_pc = a.cur_va();
                                     a.nop();
                                     // Read 2: 2-byte unaligned read from [kPe64DataVa + 1] -> 0x7766
                                     r2_pc = a.cur_va();
                                     a.movzx_r32_mem16(AsmBuf::R13, AsmBuf::RBP, 1);
                                     const size_t c3 = emit_call_rel32();

                                     // Write 4: host-side Win32Env ReadFile write -> writes 0xEFBEADDE to [kPe64DataVa]
                                     a.mov_r32_imm32(AsmBuf::RCX, 0xFFFFFFF6u);  // STD_INPUT_HANDLE
                                     a.call_iat64(iat.at("GetStdHandle"));
                                     a.mov_r64_r64(AsmBuf::RCX, AsmBuf::RAX);
                                     a.mov_r64_r64(AsmBuf::RDX, AsmBuf::RBP);
                                     a.mov_r32_imm32(AsmBuf::R8, 4);
                                     a.lea_r64_mem(AsmBuf::R9, AsmBuf::RBP, 0x40);
                                     a.mov_mem64_imm32(AsmBuf::RSP, 0x20, 0);
                                     a.call_iat64(iat.at("ReadFile"));

                                     // Read 3: 4-byte read from [kPe64DataVa] -> 0xEFBEADDE
                                     r3_pc = a.cur_va();
                                     a.mov_r32_mem32(AsmBuf::RAX, AsmBuf::RBP, 0);
                                     a.add_r64_imm8(AsmBuf::RSP, 0x48);
                                     a.ret();

                                     // Padding subroutine: runs `loop_pc` 10 times (30 steps) to cross checkpoint
                                     // intervals.
                                     const VA pad_fn = a.cur_va();
                                     a.patch_rel32(c1, pad_fn);
                                     a.patch_rel32(c2, pad_fn);
                                     a.patch_rel32(c3, pad_fn);
                                     a.xor_r32_r32(AsmBuf::RCX, AsmBuf::RCX);
                                     loop_pc = a.cur_va();
                                     a.inc_r64(AsmBuf::RCX);
                                     a.cmp_r64_imm8(AsmBuf::RCX, 10);
                                     const size_t j_back = a.jb_rel32();
                                     a.patch_rel32(j_back, loop_pc);
                                     a.ret();
                                     return a.code;
                                   });

  for (bool index_reads : {false, true}) {
    SCOPED_TRACE("index_reads=" + std::to_string(index_reads));
    TtdRecordOptions opts;
    opts.checkpoint_interval = 15;
    opts.index_reads = index_reads;
    opts.emu.max_insns = 20000;
    Win32EnvConfig cfg;
    cfg.stdin_bytes = {0xDE, 0xAD, 0xBE, 0xEF};
    opts.emu.win32_env = cfg;
    opts.emu.pc_hooks.push_back(PcHookSpec::from_callback(hook_pc, [](PcHookContext& ctx) {
      const uint8_t bytes[4] = {0x55, 0x66, 0x77, 0x88};
      ctx.write_mem(kPe64DataVa, bytes, 4);
    }));

    auto ttd = TtdSession::record(*img, kPe64TextVa, nullptr, opts);
    ASSERT_NE(ttd, nullptr);
    ASSERT_TRUE(ttd->halted_cleanly()) << ttd->error();
    EXPECT_GE(ttd->checkpoint_count(), 5U);
    EXPECT_EQ(ttd->regs_at(ttd->total_steps()).at("rax"), 0xEFBEADDEULL);

    // Pin cursor to a middle step and confirm queries NEVER clobber `current_step()`.
    const uint64_t pinned_step = 22;
    ASSERT_TRUE(ttd->seek(pinned_step));
    const auto pinned_regs = ttd->regs();

    // 1. Write history (guest aligned + guest unaligned overlap + PcHookSpec + ReadFile).
    auto writes = ttd->write_history(kPe64DataVa, 4);
    EXPECT_EQ(ttd->current_step(), pinned_step);
    ASSERT_EQ(writes.size(), 4U);

    EXPECT_EQ(writes[0].pc, w1_pc);
    EXPECT_EQ(writes[0].addr, kPe64DataVa);
    EXPECT_EQ(writes[0].size, 4u);
    EXPECT_EQ(writes[0].old_value, 0ULL);
    EXPECT_EQ(writes[0].new_value, 0x11223344ULL);
    EXPECT_FALSE(writes[0].from_host_hook);

    EXPECT_EQ(writes[1].pc, w2_pc);
    EXPECT_EQ(writes[1].addr, kPe64DataVa + 1);
    EXPECT_EQ(writes[1].size, 2u);
    EXPECT_EQ(writes[1].old_value, 0x2233ULL);
    EXPECT_EQ(writes[1].new_value, 0xAABBULL);
    EXPECT_FALSE(writes[1].from_host_hook);

    EXPECT_EQ(writes[2].pc, hook_pc);
    EXPECT_EQ(writes[2].addr, kPe64DataVa);
    EXPECT_EQ(writes[2].size, 4u);
    EXPECT_EQ(writes[2].old_value, 0x11AABB44ULL);
    EXPECT_EQ(writes[2].new_value, 0x88776655ULL);
    EXPECT_TRUE(writes[2].from_host_hook);

    EXPECT_EQ(writes[3].addr, kPe64DataVa);
    EXPECT_EQ(writes[3].size, 4u);
    EXPECT_EQ(writes[3].old_value, 0x88776655ULL);
    EXPECT_EQ(writes[3].new_value, 0xEFBEADDEULL);
    EXPECT_TRUE(writes[3].from_host_hook);

    // Reverse & forward write queries.
    auto lw = ttd->last_write(kPe64DataVa, 4, writes[2].step);
    ASSERT_TRUE(lw.has_value());
    EXPECT_EQ(lw->step, writes[1].step);
    EXPECT_FALSE(ttd->last_write(kPe64DataVa, 4, writes[0].step).has_value());
    auto nw = ttd->next_write(kPe64DataVa, 4, writes[1].step);
    ASSERT_TRUE(nw.has_value());
    EXPECT_EQ(nw->step, writes[2].step);
    EXPECT_FALSE(ttd->next_write(kPe64DataVa, 4, writes[3].step).has_value());
    EXPECT_EQ(ttd->current_step(), pinned_step);

    // 2. Read history & reverse/forward read queries.
    auto reads = ttd->read_history(kPe64DataVa, 4);
    EXPECT_EQ(ttd->current_step(), pinned_step);
    ASSERT_EQ(reads.size(), 3U);
    EXPECT_EQ(reads[0].pc, r1_pc);
    EXPECT_EQ(reads[0].new_value, 0x11AABB44ULL);
    EXPECT_EQ(reads[1].pc, r2_pc);
    EXPECT_EQ(reads[1].new_value, 0x7766ULL);
    EXPECT_EQ(reads[2].pc, r3_pc);
    EXPECT_EQ(reads[2].new_value, 0xEFBEADDEULL);

    auto lr = ttd->last_read(kPe64DataVa, 4, reads[2].step);
    ASSERT_TRUE(lr.has_value());
    EXPECT_EQ(lr->step, reads[1].step);
    auto nr = ttd->next_read(kPe64DataVa, 4, reads[0].step);
    ASSERT_TRUE(nr.has_value());
    EXPECT_EQ(nr->step, reads[1].step);
    EXPECT_EQ(ttd->current_step(), pinned_step);

    // 3. PC hit queries across multiple checkpoint intervals.
    auto hits = ttd->pc_hits(loop_pc);
    ASSERT_EQ(hits.size(), 30U);
    auto ph = ttd->prev_hit(loop_pc, hits[15].step);
    ASSERT_TRUE(ph.has_value());
    EXPECT_EQ(ph->step, hits[14].step);
    auto nh = ttd->next_hit(loop_pc, hits[15].step);
    ASSERT_TRUE(nh.has_value());
    EXPECT_EQ(nh->step, hits[16].step);

    // Cursor step and state at pinned step remain intact.
    EXPECT_EQ(ttd->current_step(), pinned_step);
    EXPECT_EQ(ttd->regs(), pinned_regs);
  }
}

TEST(TtdSessionTest, DeterministicRdtscRdrandRepStosbAndIntraTbSmc) {
  VA patch_va = 0;
  AsmBuf a(kRawCodeBase);
  a.mov_r64_imm64(AsmBuf::RBP, kRawDataBase);

  // 1. rdtsc (0F 31)
  a.bytes({0x0F, 0x31});
  a.mov_mem32_r32(AsmBuf::RBP, 0x00, AsmBuf::RAX);
  a.mov_mem32_r32(AsmBuf::RBP, 0x04, AsmBuf::RDX);

  // 2. rdtscp (0F 01 F9)
  a.bytes({0x0F, 0x01, 0xF9});
  a.mov_mem32_r32(AsmBuf::RBP, 0x08, AsmBuf::RAX);
  a.mov_mem32_r32(AsmBuf::RBP, 0x0C, AsmBuf::RDX);
  a.mov_mem32_r32(AsmBuf::RBP, 0x10, AsmBuf::RCX);

  // 3. rdrand rax (48 0F C7 F0)
  a.bytes({0x48, 0x0F, 0xC7, 0xF0});
  a.mov_mem64_r64(AsmBuf::RBP, 0x18, AsmBuf::RAX);

  // 4. rep stosb (rcx = 16, al = 0xAB -> kRawDataBase + 0x40)
  a.cld();
  a.lea_r64_mem(AsmBuf::RDI, AsmBuf::RBP, 0x40);
  a.mov_r32_imm32(AsmBuf::RAX, 0xAB);
  a.mov_r32_imm32(AsmBuf::RCX, 16);
  a.bytes({0xF3, 0xAA});  // rep stosb

  // 5. Intra-TB self-modifying code: clear CF, patch the next 1-byte `stc` (0xF9) to `nop` (0x90), then `adc eax, 0`.
  a.clc();
  a.mov_r32_imm32(AsmBuf::RAX, 0x1111);
  a.bytes({0xC6, 0x05, 0x00, 0x00, 0x00, 0x00, 0x90});  // mov byte ptr [rip+0], 0x90
  patch_va = a.cur_va();
  a.stc();                      // overwritten in-place to 0x90 (nop)
  a.bytes({0x83, 0xD0, 0x00});  // adc eax, 0 -> stays 0x1111 iff SMC took effect
  a.ret();

  auto img = PEImage::from_raw_code(Arch::X86_64, 0x140000000ULL, kRawCodeBase, a.code);
  OverlayMap ov = img->clone_overlay();
  ov.add_region(kRawDataBase, std::vector<uint8_t>(0x1000, 0), MemoryMutability::Mutable, "data");

  TtdRecordOptions opts;
  opts.checkpoint_interval = 4;
  opts.concrete_tsc_base = 0x1000000ULL;
  opts.concrete_tsc_stride = 250;
  opts.rdrand_seed = 0x123456789ABCDEF0ULL;
  opts.emu.protect_ranges.push_back(
      MemProtectRange{kRawCodeBase, 0x1000, MemPerm::Read | MemPerm::Write | MemPerm::Exec});

  auto ttd = TtdSession::record(*img, kRawCodeBase, &ov, opts);
  ASSERT_NE(ttd, nullptr);
  ASSERT_TRUE(ttd->halted_cleanly()) << ttd->error();
  const uint64_t total = ttd->total_steps();
  ASSERT_GT(total, 10ULL);

  // Verify final semantic results (SMC took effect, rep stosb filled 16 bytes, rdtsc/rdtscp monotonic, rdrand
  // non-zero).
  EXPECT_EQ(ttd->regs_at(total).at("rax"), 0x1111ULL);
  auto final_data = ttd->read_mem(kRawDataBase, 0x60, total);
  ASSERT_TRUE(final_data.has_value());
  const uint64_t tsc1 = static_cast<uint64_t>(read_u32_le(*final_data, 0x00)) |
                        (static_cast<uint64_t>(read_u32_le(*final_data, 0x04)) << 32);
  const uint64_t tsc2 = static_cast<uint64_t>(read_u32_le(*final_data, 0x08)) |
                        (static_cast<uint64_t>(read_u32_le(*final_data, 0x0C)) << 32);
  EXPECT_GT(tsc2, tsc1);
  EXPECT_EQ(read_u32_le(*final_data, 0x10), 0u);  // rdtscp aux ecx == 0
  EXPECT_NE(read_u64_le(*final_data, 0x18), 0ULL);
  for (size_t i = 0; i < 16; ++i) {
    EXPECT_EQ((*final_data)[0x40 + i], 0xABu);
  }
  EXPECT_EQ((*ttd->read_mem(patch_va, 1, 0))[0], 0xF9u);
  EXPECT_EQ((*ttd->read_mem(patch_va, 1, total))[0], 0x90u);

  // Capture complete forward sweep and verify backward sweep is bit-identical at every single step.
  std::vector<std::map<std::string, uint64_t>> fwd_regs(static_cast<size_t>(total + 1));
  std::vector<std::vector<uint8_t>> fwd_data(static_cast<size_t>(total + 1));
  std::vector<uint8_t> fwd_patch_byte(static_cast<size_t>(total + 1));
  for (uint64_t s = 0; s <= total; ++s) {
    ASSERT_TRUE(ttd->seek(s));
    fwd_regs[static_cast<size_t>(s)] = ttd->regs();
    fwd_data[static_cast<size_t>(s)] = *ttd->read_mem(kRawDataBase, 0x60);
    fwd_patch_byte[static_cast<size_t>(s)] = (*ttd->read_mem(patch_va, 1))[0];
  }
  for (uint64_t rev = 0; rev <= total; ++rev) {
    const uint64_t s = total - rev;
    ASSERT_TRUE(ttd->seek(s));
    EXPECT_EQ(ttd->regs(), fwd_regs[static_cast<size_t>(s)]) << "reg mismatch at step " << s;
    EXPECT_EQ(*ttd->read_mem(kRawDataBase, 0x60), fwd_data[static_cast<size_t>(s)]) << "data mismatch at step " << s;
    EXPECT_EQ((*ttd->read_mem(patch_va, 1))[0], fwd_patch_byte[static_cast<size_t>(s)])
        << "code mismatch at step " << s;
  }
}

TEST(TtdSessionTest, TtdAcrossVehInt3AndPageGuardAndForkAt) {
  VA int3_pc = 0;
  VA veh_va = 0;
  VA add_pc = 0;

  auto img = build_pe_with_imports(
      Arch::X86_64, {{"KERNEL32.dll", {"AddVectoredExceptionHandler", "VirtualAlloc"}}}, {},
      [&](const std::unordered_map<std::string, VA>& iat) {
        AsmBuf a(kPe64TextVa);
        a.sub_r64_imm8(AsmBuf::RSP, 0x28);

        // Register VEH.
        a.mov_r32_imm32(AsmBuf::RCX, 1);
        const size_t veh_imm_off = a.mov_r64_imm64(AsmBuf::RDX, 0);
        a.call_iat64(iat.at("AddVectoredExceptionHandler"));

        // Allocate a PAGE_READWRITE | PAGE_GUARD page -> RSI.
        a.xor_r32_r32(AsmBuf::RCX, AsmBuf::RCX);
        a.mov_r32_imm32(AsmBuf::RDX, 0x1000);
        a.mov_r32_imm32(AsmBuf::R8, 0x3000);
        a.mov_r32_imm32(AsmBuf::R9, 0x104);
        a.call_iat64(iat.at("VirtualAlloc"));
        a.mov_r64_r64(AsmBuf::RSI, AsmBuf::RAX);

        a.mov_r32_imm32(AsmBuf::RBX, 0x10);
        int3_pc = a.cur_va();
        a.int3();               // VEH advances Rip += 1 and sets Rbx = 0x30
        a.bytes({0x8B, 0x06});  // mov eax, [rsi] -> PAGE_GUARD, VEH writes 0x100, retry reads 0x100
        add_pc = a.cur_va();
        a.add_r64_r64(AsmBuf::RAX, AsmBuf::RBX);  // 0x100 + 0x30 = 0x130
        a.add_r64_imm8(AsmBuf::RSP, 0x28);
        a.ret();

        // VEH handler
        veh_va = a.cur_va();
        a.patch_u64(veh_imm_off, veh_va);
        a.mov_r64_mem64(AsmBuf::RDX, AsmBuf::RCX, 0);
        a.mov_r64_mem64(AsmBuf::R8, AsmBuf::RCX, 8);
        a.mov_r32_mem32(AsmBuf::RAX, AsmBuf::RDX, 0);

        a.cmp_r32_imm32(AsmBuf::RAX, ntstatus::kBreakpoint);
        const size_t j_not_bp = a.jne_rel32();
        a.add_mem64_imm8(AsmBuf::R8, 0xF8, 1);
        a.mov_mem64_imm32(AsmBuf::R8, 0x90, 0x30);  // Context->Rbx = 0x30
        a.mov_r32_imm32(AsmBuf::RAX, 0xFFFFFFFFu);
        a.ret();

        a.patch_rel32(j_not_bp, a.cur_va());
        a.cmp_r32_imm32(AsmBuf::RAX, ntstatus::kGuardPageViolation);
        const size_t j_bad = a.jne_rel32();
        a.mov_r64_mem64(AsmBuf::R9, AsmBuf::RDX, 0x28);
        a.mov_mem32_imm32(AsmBuf::R9, 0, 0x100u);
        a.mov_r32_imm32(AsmBuf::RAX, 0xFFFFFFFFu);
        a.ret();

        a.patch_rel32(j_bad, a.cur_va());
        a.xor_r32_r32(AsmBuf::RAX, AsmBuf::RAX);
        a.ret();
        return a.code;
      });

  TtdRecordOptions opts;
  opts.checkpoint_interval = 10;
  opts.emu.win32_env = Win32EnvConfig{};

  auto ttd = TtdSession::record(*img, kPe64TextVa, nullptr, opts);
  ASSERT_NE(ttd, nullptr);
  ASSERT_TRUE(ttd->halted_cleanly()) << ttd->error();
  EXPECT_EQ(ttd->regs_at(ttd->total_steps()).at("rax"), 0x130ULL);

  ASSERT_EQ(ttd->exceptions().size(), 2U);
  EXPECT_EQ(ttd->exceptions()[0].code, ntstatus::kBreakpoint);
  EXPECT_TRUE(ttd->exceptions()[0].handled);
  EXPECT_EQ(ttd->exceptions()[1].code, ntstatus::kGuardPageViolation);
  EXPECT_TRUE(ttd->exceptions()[1].handled);

  // Seek right before int3, inside VEH handler, and after both exceptions.
  auto int3_hits = ttd->pc_hits(int3_pc);
  ASSERT_EQ(int3_hits.size(), 1U);
  ASSERT_TRUE(ttd->seek(int3_hits[0].step));
  EXPECT_EQ(ttd->regs().at("rip"), int3_pc);
  EXPECT_EQ(ttd->regs().at("rbx"), 0x10ULL);

  auto veh_hits = ttd->pc_hits(veh_va);
  ASSERT_EQ(veh_hits.size(), 2U);
  ASSERT_TRUE(ttd->seek(veh_hits[0].step));
  EXPECT_EQ(ttd->regs().at("rip"), veh_va);

  auto add_hits = ttd->pc_hits(add_pc);
  ASSERT_EQ(add_hits.size(), 1U);
  const uint64_t mid_step = add_hits[0].step;
  ASSERT_TRUE(ttd->seek(mid_step));
  EXPECT_EQ(ttd->regs().at("rax"), 0x100ULL);
  EXPECT_EQ(ttd->regs().at("rbx"), 0x30ULL);

  // Fork at `mid_step` with overridden `rbx = 0x500` -> diverges to 0x600 without affecting original session.
  TtdForkOptions fopts;
  fopts.reg_overrides["rbx"] = 0x500ULL;
  auto forked = ttd->fork_at(mid_step, fopts);
  ASSERT_NE(forked, nullptr);
  ASSERT_TRUE(forked->halted_cleanly()) << forked->error();
  EXPECT_EQ(forked->regs_at(forked->total_steps()).at("rax"), 0x600ULL);
  EXPECT_EQ(ttd->regs_at(ttd->total_steps()).at("rax"), 0x130ULL);
}

TEST(TtdSessionTest, TtdSnapshotBridgesDirectlyToTraceLifterAndFindBytes) {
  constexpr uint64_t kInputVal = 0x0102030405060708ULL;
  constexpr uint64_t kXor1 = 0xA5A5A5A5A5A5A5A5ULL;
  constexpr uint64_t kAdd1 = 0x12345678ULL;
  constexpr uint64_t kXor2 = 0xDEADBEEF1337C0DEULL;

  auto expected_transform = [](uint64_t x) -> uint64_t {
    x ^= kXor1;
    x += kAdd1;
    x = (x << 7) | (x >> 57);
    x ^= kXor2;
    return x;
  };

  VA stage2_pc = 0;
  VA stop_pc = 0;
  AsmBuf a(kRawCodeBase);
  // Stage 1: write marker "KARYO_IN" and initial input qword into kRawDataBase.
  a.mov_r64_imm64(AsmBuf::RDI, kRawDataBase);
  a.mov_r64_imm64(AsmBuf::RAX, 0x4E495F4F5952414BULL);  // "KARYO_IN"
  a.mov_mem64_r64(AsmBuf::RDI, 0, AsmBuf::RAX);
  a.mov_r64_imm64(AsmBuf::RAX, kInputVal);
  a.mov_mem64_r64(AsmBuf::RDI, 8, AsmBuf::RAX);

  // Stage 2: multi-stage XOR / ADD / ROL / XOR transform.
  stage2_pc = a.cur_va();
  a.mov_r64_mem64(AsmBuf::RAX, AsmBuf::RDI, 8);
  a.mov_r64_imm64(AsmBuf::RCX, kXor1);
  a.xor_r64_r64(AsmBuf::RAX, AsmBuf::RCX);
  a.mov_r64_imm64(AsmBuf::RDX, kAdd1);
  a.add_r64_r64(AsmBuf::RAX, AsmBuf::RDX);
  a.rol_r64_imm8(AsmBuf::RAX, 7);
  a.mov_r64_imm64(AsmBuf::R8, kXor2);
  a.xor_r64_r64(AsmBuf::RAX, AsmBuf::R8);
  a.mov_mem64_r64(AsmBuf::RDI, 16, AsmBuf::RAX);
  stop_pc = a.cur_va();
  a.nop();
  a.ret();

  auto img = PEImage::from_raw_code(Arch::X86_64, 0x140000000ULL, kRawCodeBase, a.code);
  OverlayMap ov = img->clone_overlay();
  ov.add_region(kRawDataBase, std::vector<uint8_t>(0x1000, 0), MemoryMutability::Mutable, "data");

  TtdRecordOptions rec_opts;
  rec_opts.checkpoint_interval = 4;
  auto ttd = TtdSession::record(*img, kRawCodeBase, &ov, rec_opts);
  ASSERT_NE(ttd, nullptr);
  ASSERT_TRUE(ttd->halted_cleanly()) << ttd->error();

  // Locate marker via find_bytes and find_pattern.
  const std::vector<uint8_t> marker = {'K', 'A', 'R', 'Y', 'O', '_', 'I', 'N'};
  auto byte_hits = ttd->find_bytes(marker, ttd->total_steps(), kRawDataBase, kRawDataBase + 0x1000);
  ASSERT_EQ(byte_hits.size(), 1U);
  EXPECT_EQ(byte_hits[0], kRawDataBase);

  auto pat_hits = ttd->find_pattern("4B 41 52 ?? 4F 5F 49 4E", ttd->total_steps(), kRawDataBase, kRawDataBase + 0x1000);
  ASSERT_EQ(pat_hits.size(), 1U);
  EXPECT_EQ(pat_hits[0], kRawDataBase);

  // Locate exact step where input entered [kRawDataBase + 8], then export TraceSnapshot right after that write.
  auto in_write = ttd->last_write(kRawDataBase + 8, 8, ttd->total_steps());
  ASSERT_TRUE(in_write.has_value());
  EXPECT_EQ(in_write->new_value, kInputVal);
  const uint64_t after_write_step = in_write->step + 1;

  TraceSnapshot snap = TraceSnapshot::from_ttd(ttd->snapshot_at(after_write_step));
  EXPECT_EQ(snap.entry_pc, stage2_pc);

  TraceLifter lifter(Arch::X86_64);
  TraceLiftOptions lift_opts;
  lift_opts.injects.push_back(InjectSpec{"input", InjectKind::Mem, "", kRawDataBase + 8, 64, kInputVal, false});
  lift_opts.captures.push_back(CaptureSpec{"out", CaptureKind::Mem, "", kRawDataBase + 16, 64});
  lift_opts.stop.stop_pcs = {stop_pc};
  lift_opts.stop.max_steps = 1000;
  lift_opts.optimize_ir = true;

  auto lift_res = lifter.lift_trace(snap, lift_opts);
  ASSERT_TRUE(lift_res.ok) << lift_res.error;
  EXPECT_EQ(lift_res.stop_reason, "stop_pc");
  EXPECT_EQ(lift_res.concrete_outputs.at("out"), expected_transform(kInputVal));
  ASSERT_NE(lift_res.module, nullptr);

  std::string verify_err;
  EXPECT_TRUE(lift_res.module->verify(&verify_err)) << verify_err;
  EXPECT_TRUE(lift_res.module->verify_no_leaked_poison(&verify_err)) << verify_err;

  auto eval1 = eval_trace_slice(*lift_res.module, {kInputVal});
  ASSERT_TRUE(eval1.ok) << eval1.error;
  ASSERT_EQ(eval1.outputs.size(), 1U);
  EXPECT_EQ(eval1.outputs[0], expected_transform(kInputVal));

  constexpr uint64_t kAltInput = 0xFEDCBA9876543210ULL;
  auto eval2 = eval_trace_slice(*lift_res.module, {kAltInput});
  ASSERT_TRUE(eval2.ok) << eval2.error;
  ASSERT_EQ(eval2.outputs.size(), 1U);
  EXPECT_EQ(eval2.outputs[0], expected_transform(kAltInput));
}

}  // namespace
