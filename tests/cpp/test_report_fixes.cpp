#include <gtest/gtest.h>

#include <karyo/concolic_explorer.hpp>
#include <karyo/disasm.hpp>
#include <karyo/func_summary.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/pe_patcher.hpp>
#include <karyo/project.hpp>
#include <karyo/smt_engine.hpp>
#include <karyo/win32_abi_db.hpp>

#include <LIEF/PE.hpp>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/Object/COFF.h>
#include <llvm/Support/MemoryBuffer.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace karyo {
namespace {

TEST(ReportFixesTest, Win32AbiDbTypedFpAndLengthArgs) {
  // x86-64 CRT FP/XMM signatures
  auto sin64 = lookup_win32_api_typed_abi(Arch::X86_64, "sin");
  ASSERT_TRUE(sin64.has_value());
  EXPECT_EQ(sin64->param_kinds, (std::vector<AbiValKind>{AbiValKind::F64}));
  EXPECT_EQ(sin64->ret_kind, AbiValKind::F64);

  auto pow64 = lookup_win32_api_typed_abi(Arch::X86_64, "__karyo_iat_pow");
  ASSERT_TRUE(pow64.has_value());
  EXPECT_EQ(pow64->param_kinds, (std::vector<AbiValKind>{AbiValKind::F64, AbiValKind::F64}));
  EXPECT_EQ(pow64->ret_kind, AbiValKind::F64);

  auto fmaf64 = lookup_win32_api_typed_abi(Arch::X86_64, "fmaf");
  ASSERT_TRUE(fmaf64.has_value());
  EXPECT_EQ(fmaf64->param_kinds, (std::vector<AbiValKind>{AbiValKind::F32, AbiValKind::F32, AbiValKind::F32}));
  EXPECT_EQ(fmaf64->ret_kind, AbiValKind::F32);

  auto ldexp64 = lookup_win32_api_typed_abi(Arch::X86_64, "ldexp");
  ASSERT_TRUE(ldexp64.has_value());
  EXPECT_EQ(ldexp64->param_kinds, (std::vector<AbiValKind>{AbiValKind::F64, AbiValKind::Gpr}));
  EXPECT_EQ(ldexp64->ret_kind, AbiValKind::F64);

  // x86-32 cdecl math functions pass double on stack and return in x87 ST(0) — never XMM0.
  EXPECT_FALSE(lookup_win32_api_typed_abi(Arch::X86, "sin").has_value());
  EXPECT_FALSE(lookup_win32_api_typed_abi(Arch::X86, "pow").has_value());
  EXPECT_FALSE(lookup_win32_api_typed_abi(Arch::X86, "fmaf").has_value());

  // UCRT stdio helpers present with exact arities on x64 and marked x64-only for 64-bit arg 0.
  auto vfprintf = lookup_win32_api("__stdio_common_vfprintf");
  ASSERT_TRUE(vfprintf.has_value());
  EXPECT_EQ(vfprintf->num_args, 5u);
  EXPECT_FALSE(vfprintf->is_stdcall);
  EXPECT_TRUE(vfprintf->is_x64_only);
  EXPECT_EQ(classify_win32_api_abi(Arch::X86_64, "__stdio_common_vfprintf"), Win32ApiAbiStatus::Known);
  EXPECT_EQ(classify_win32_api_abi(Arch::X86, "__stdio_common_vfprintf"), Win32ApiAbiStatus::NotFound);

  auto iob = lookup_win32_api("__acrt_iob_func");
  ASSERT_TRUE(iob.has_value());
  EXPECT_EQ(iob->num_args, 1u);
  EXPECT_FALSE(iob->is_x64_only);

  // Buffer length-argument mappings (including RtlFillMemory arg 1 = Length, NOT arg 2 = Fill).
  EXPECT_EQ(win32_api_arg_write_len_arg("ReadFile", 1), std::optional<uint32_t>(2u));
  EXPECT_EQ(win32_api_arg_write_len_arg("__karyo_iat_ReadFile", 1), std::optional<uint32_t>(2u));
  EXPECT_FALSE(win32_api_arg_write_len_arg("ReadFile", 0).has_value());
  EXPECT_EQ(win32_api_arg_write_len_arg("DeviceIoControl", 4), std::optional<uint32_t>(5u));
  EXPECT_EQ(win32_api_arg_write_len_arg("memcpy", 0), std::optional<uint32_t>(2u));
  EXPECT_EQ(win32_api_arg_write_len_arg("RtlZeroMemory", 0), std::optional<uint32_t>(1u));
  EXPECT_EQ(win32_api_arg_write_len_arg("RtlFillMemory", 0), std::optional<uint32_t>(1u));
}

TEST(ReportFixesTest, FunctionSummaryNonAbiInputRegsAndKeptCalleeGuard) {
  constexpr VA kBase = 0x140000000ULL;
  constexpr VA kCaller = 0x140001000ULL;
  constexpr VA kCustomCallee = 0x140001020ULL;
  constexpr VA kStdCallee = 0x140001040ULL;

  // Caller at 0x140001000 (0x18 bytes):
  //   mov eax, ecx         (89 C8)
  //   mov r10d, edx        (41 89 D2)
  //   mov r11d, r8d        (45 89 C3)
  //   call kCustomCallee   (E8 12 00 00 00) ; next_pc = 0x14000100E, disp = 0x12 -> 0x140001020
  //   ret                  (C3)
  // Custom callee at 0x140001020:
  //   imul eax, eax, 3     (6B C0 03)
  //   add eax, r10d        (44 01 D0)
  //   add eax, r11d        (44 01 D8)
  //   ret                  (C3)
  // Standard Win64 callee at 0x140001040:
  //   xor eax, eax         (31 C0)  ; self-zeroing must NOT flag RAX
  //   add eax, ecx         (01 C8)
  //   add eax, edx         (01 D0)
  //   ret                  (C3)
  std::vector<uint8_t> code(0x60, 0x90);
  const std::vector<uint8_t> caller = {0x89, 0xC8, 0x41, 0x89, 0xD2, 0x45, 0x89,
                                       0xC3, 0xE8, 0x12, 0x00, 0x00, 0x00, 0xC3};
  const std::vector<uint8_t> custom_callee = {0x6B, 0xC0, 0x03, 0x44, 0x01, 0xD0, 0x44, 0x01, 0xD8, 0xC3};
  const std::vector<uint8_t> std_callee = {0x31, 0xC0, 0x01, 0xC8, 0x01, 0xD0, 0xC3};
  std::memcpy(code.data(), caller.data(), caller.size());
  std::memcpy(code.data() + 0x20, custom_callee.data(), custom_callee.size());
  std::memcpy(code.data() + 0x40, std_callee.data(), std_callee.size());

  auto img = PEImage::from_raw_code(Arch::X86_64, kBase, kCaller, code);
  Disassembler dis(Arch::X86_64);
  auto sum_custom = summarize_function(dis, img->base_overlay(), kCustomCallee);
  EXPECT_TRUE(sum_custom.analyzed);
  EXPECT_EQ(sum_custom.non_abi_input_regs, (std::vector<std::string>{"RAX", "R10", "R11"}));

  auto sum_std = summarize_function(dis, img->base_overlay(), kStdCallee);
  EXPECT_TRUE(sum_std.analyzed);
  EXPECT_TRUE(sum_std.non_abi_input_regs.empty());

  // Concolic exploration keeping custom callee external must warn + attach !karyo.custom_abi_call
  // and refuse production COFF, while allowing preview COFF and inlined exploration.
  SleighEngine sleigh(Arch::X86_64);
  ConcolicExplorer exp(*img, dis, sleigh);
  ConcolicOptions opts;
  opts.entry_va = kCaller;
  opts.num_args = 3;
  opts.call_boundary.internal_ranges = {{kCaller, kCaller + 0x18}};
  auto res = exp.explore(img->base_overlay(), opts);
  ASSERT_NE(res.module, nullptr);
  ASSERT_FALSE(res.unknown_apis.empty());
  EXPECT_NE(res.unknown_apis[0].message.find("RAX, R10, R11"), std::string::npos);
  EXPECT_THROW((void)res.module->emit_coff_object(false), std::runtime_error);
  EXPECT_NO_THROW({
    auto obj = res.module->emit_coff_object(true);
    EXPECT_FALSE(obj.empty());
  });

  // Inlining the custom callee succeeds and produces clean COFF.
  ConcolicOptions inline_opts;
  inline_opts.entry_va = kCaller;
  inline_opts.num_args = 3;
  auto inlined = exp.explore(img->base_overlay(), inline_opts);
  ASSERT_NE(inlined.module, nullptr);
  EXPECT_TRUE(inlined.unknown_apis.empty());
  EXPECT_NO_THROW({
    auto obj = inlined.module->emit_coff_object(false);
    EXPECT_FALSE(obj.empty());
  });
}

TEST(ReportFixesTest, DefaultXmmEntryRegFailClosedAndSelfZeroOk) {
  constexpr VA kBase = 0x140000000ULL;
  constexpr VA kCode = 0x140001000ULL;

  // Function 1: reads XMM0 without FuncAbi: `cvttsd2si eax, xmm0; ret`
  const std::vector<uint8_t> read_xmm0 = {0xF2, 0x0F, 0x2C, 0xC0, 0xC3};
  // Function 2: self-zeroes XMM0 then converts: `xorps xmm0, xmm0; cvttsd2si eax, xmm0; ret`
  const std::vector<uint8_t> zero_xmm0 = {0x0F, 0x57, 0xC0, 0xF2, 0x0F, 0x2C, 0xC0, 0xC3};

  Disassembler dis(Arch::X86_64);
  SleighEngine sleigh(Arch::X86_64);

  // Reading undeclared XMM0 fails closed at COFF emission (live entry_reg).
  {
    auto img = PEImage::from_raw_code(Arch::X86_64, kBase, kCode, read_xmm0);
    ConcolicExplorer exp(*img, dis, sleigh);
    ConcolicOptions opts;
    opts.entry_va = kCode;
    opts.num_args = 1;
    auto res = exp.explore(img->base_overlay(), opts);
    ASSERT_NE(res.module, nullptr);
    EXPECT_NE(res.module->to_ir_string().find("karyo.intrinsic.entry_reg"), std::string::npos);
    EXPECT_THROW((void)res.module->emit_coff_object(false), std::runtime_error);
  }

  // Self-zeroing `xorps xmm0, xmm0` folds to 0 cleanly even with XMM0 seeded as EntryReg.
  {
    auto img = PEImage::from_raw_code(Arch::X86_64, kBase, kCode, zero_xmm0);
    ConcolicExplorer exp(*img, dis, sleigh);
    ConcolicOptions opts;
    opts.entry_va = kCode;
    opts.num_args = 1;
    auto res = exp.explore(img->base_overlay(), opts);
    ASSERT_NE(res.module, nullptr);
    EXPECT_EQ(res.module->to_ir_string().find("karyo.intrinsic.entry_reg"), std::string::npos);
    EXPECT_NO_THROW({
      auto obj = res.module->emit_coff_object(false);
      EXPECT_FALSE(obj.empty());
    });
  }
}

TEST(ReportFixesTest, RawStateAbiOptInStackParamPreservesIndexedStackOps) {
  constexpr VA kBase = 0x140000000ULL;
  constexpr VA kCode = 0x140001000ULL;

  // VM handler reading and writing indexed caller stack slots via RSP:
  //   mov rax, [rsp + rcx*8]    (48 8B 04 CC)
  //   mov [rsp + rdx*8], rax    (48 89 04 D4)
  //   ret                       (C3)
  const std::vector<uint8_t> handler = {0x48, 0x8B, 0x04, 0xCC, 0x48, 0x89, 0x04, 0xD4, 0xC3};
  auto img = PEImage::from_raw_code(Arch::X86_64, kBase, kCode, handler);
  Disassembler dis(Arch::X86_64);
  CFG cfg = dis.build_cfg(img->base_overlay(), kCode);
  LLVMLifter lifter(Arch::X86_64);

  // 1. Default raw_state_abi=true keeps 1-arg signature `(ptr %state)` (opt-in, not default).
  {
    LiftOptions opts;
    opts.raw_state_abi = true;
    auto mod = lifter.lift_cfg(cfg, img->base_overlay(), "hdl_default", opts);
    const llvm::Function* fn = mod->module().getFunction("hdl_default");
    ASSERT_NE(fn, nullptr);
    EXPECT_EQ(fn->arg_size(), 1u);
    EXPECT_EQ(fn->getArg(0)->getName(), "state");
  }

  // 2. Opt-in `raw_state_stack_param=true` emits `(ptr noalias %state, ptr %karyo_stack)`
  //    with NO local stack alloca, so indexed RSP load & store survive instcombine/gvn/dse.
  {
    LiftOptions opts;
    opts.raw_state_abi = true;
    opts.raw_state_stack_param = true;
    opts.opt_pipeline = "mem2reg,instcombine,gvn,dse,dce";
    auto mod = lifter.lift_cfg(cfg, img->base_overlay(), "hdl_stack_param", opts);
    const llvm::Function* fn = mod->module().getFunction("hdl_stack_param");
    ASSERT_NE(fn, nullptr);
    EXPECT_EQ(fn->arg_size(), 2u);
    EXPECT_EQ(fn->getArg(0)->getName(), "state");
    EXPECT_TRUE(fn->hasParamAttribute(0, llvm::Attribute::NoAlias));
    EXPECT_EQ(fn->getArg(1)->getName(), "karyo_stack");

    const std::string ir = mod->to_ir_string();
    EXPECT_EQ(ir.find("alloca [65536 x i8]"), std::string::npos);
    EXPECT_EQ(ir.find("poison"), std::string::npos);
    EXPECT_EQ(ir.find(" undef"), std::string::npos);
    // Indexed load from addrspace(1) and indexed store to addrspace(1) must both survive.
    unsigned as1_loads = 0;
    unsigned as1_stores = 0;
    for (const llvm::BasicBlock& BB : *fn) {
      for (const llvm::Instruction& I : BB) {
        if (const auto* li = llvm::dyn_cast<llvm::LoadInst>(&I); li && li->getPointerAddressSpace() == 1) ++as1_loads;
        if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(&I); si && si->getPointerAddressSpace() == 1) ++as1_stores;
      }
    }
    EXPECT_GE(as1_loads, 1u);
    EXPECT_GE(as1_stores, 1u);
  }

  // 3. `raw_state_stack_param=true` without `raw_state_abi=true` fails closed.
  {
    LiftOptions bad_opts;
    bad_opts.raw_state_abi = false;
    bad_opts.raw_state_stack_param = true;
    EXPECT_THROW((void)lifter.lift_cfg(cfg, img->base_overlay(), "hdl_bad", bad_opts), std::invalid_argument);
  }
}

TEST(ReportFixesTest, ProvenanceRelocVasStaticConcolicAndNegativePlainInt) {
  constexpr VA kBase = 0x140000000ULL;
  constexpr VA kCode = 0x140001000ULL;
  // Function 1 at 0x140001000: `lea rax, [rip + 0x40]; ret` -> target VA = 0x140001047 (inside .text)
  // Function 2 at 0x140001010: `lea rax, [rip + 0x30]; add rax, 4; ret` -> target VA = 0x14000104B
  // Function 3 at 0x140001020: `movabs rax, 0x140001047; ret` (plain literal integer, NOT RIP-relative!)
  std::vector<uint8_t> code(0x80, 0x90);
  // 0x140001000: 48 8D 05 40 00 00 00  (next_pc = 0x140001007, target = 0x140001047) ; C3
  const std::vector<uint8_t> fn_lea = {0x48, 0x8D, 0x05, 0x40, 0x00, 0x00, 0x00, 0xC3};
  // 0x140001010: 48 8D 05 30 00 00 00  (next_pc = 0x140001017, target = 0x140001047) ; 48 83 C0 04 ; C3
  const std::vector<uint8_t> fn_lea_add = {0x48, 0x8D, 0x05, 0x30, 0x00, 0x00, 0x00, 0x48, 0x83, 0xC0, 0x04, 0xC3};
  // 0x140001020: 48 B8 47 10 00 40 01 00 00 00 ; C3
  const std::vector<uint8_t> fn_plain_int = {0x48, 0xB8, 0x47, 0x10, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00, 0xC3};
  std::memcpy(code.data(), fn_lea.data(), fn_lea.size());
  std::memcpy(code.data() + 0x10, fn_lea_add.data(), fn_lea_add.size());
  std::memcpy(code.data() + 0x20, fn_plain_int.data(), fn_plain_int.size());
  std::memcpy(code.data() + 0x47, "karyo_test", 11);

  auto img = PEImage::from_raw_code(Arch::X86_64, kBase, kCode, code);
  Disassembler dis(Arch::X86_64);
  LLVMLifter lifter(Arch::X86_64);
  SleighEngine sleigh(Arch::X86_64);
  ConcolicExplorer exp(*img, dis, sleigh);

  auto coff_has_symbol = [](const std::vector<uint8_t>& obj, const std::string& sym) -> bool {
    auto mb = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(reinterpret_cast<const char*>(obj.data()), obj.size()),
                                               "", false);
    auto parsed = llvm::object::ObjectFile::createCOFFObjectFile(*mb);
    if (!parsed) return false;
    for (const auto& s : (*parsed)->symbols()) {
      auto nm = s.getName();
      if (nm && *nm == sym) return true;
    }
    return false;
  };

  // Static + concolic `lea rax, [rip + 0x40]; ret` emits `__karyo_va_140001047` COFF symbol.
  {
    LiftOptions opts;
    opts.image_base = img->image_base();
    opts.image_end = img->image_end();
    opts.reloc_image = img.get();
    auto mod_s = lifter.lift_cfg(dis.build_cfg(img->base_overlay(), kCode), img->base_overlay(), "fn_lea", opts);
    EXPECT_NE(std::find(mod_s->reloc_vas().begin(), mod_s->reloc_vas().end(), 0x140001047ULL),
              mod_s->reloc_vas().end());
    EXPECT_TRUE(coff_has_symbol(mod_s->emit_coff_object(), "__karyo_va_140001047"));

    // Verify metadata propagation through from_ir_like().
    auto cloned = LiftedModule::from_ir_like(*mod_s, mod_s->to_ir_string());
    EXPECT_EQ(cloned->reloc_vas(), mod_s->reloc_vas());

    ConcolicOptions copts;
    copts.entry_va = kCode;
    auto dev = exp.explore(img->base_overlay(), copts);
    ASSERT_NE(dev.module, nullptr);
    EXPECT_TRUE(coff_has_symbol(dev.module->emit_coff_object(), "__karyo_va_140001047"));
  }

  // Static + concolic `lea rax, [rip + 0x30]; add rax, 4; ret` records 0x14000104b.
  {
    LiftOptions opts;
    opts.image_base = img->image_base();
    opts.image_end = img->image_end();
    opts.reloc_image = img.get();
    auto mod_s =
        lifter.lift_cfg(dis.build_cfg(img->base_overlay(), kCode + 0x10), img->base_overlay(), "fn_lea_add", opts);
    EXPECT_TRUE(coff_has_symbol(mod_s->emit_coff_object(), "__karyo_va_14000104b"));

    ConcolicOptions copts;
    copts.entry_va = kCode + 0x10;
    auto dev = exp.explore(img->base_overlay(), copts);
    ASSERT_NE(dev.module, nullptr);
    EXPECT_TRUE(coff_has_symbol(dev.module->emit_coff_object(), "__karyo_va_14000104b"));
  }

  // Negative test: plain literal `movabs rax, 0x140001047; ret` (no RIP-relative LEA, no .reloc)
  // must NOT be falsely symbolized as a relocatable image pointer.
  {
    LiftOptions opts;
    opts.image_base = img->image_base();
    opts.image_end = img->image_end();
    opts.reloc_image = img.get();
    auto mod_s =
        lifter.lift_cfg(dis.build_cfg(img->base_overlay(), kCode + 0x20), img->base_overlay(), "fn_plain", opts);
    EXPECT_TRUE(mod_s->reloc_vas().empty());
    EXPECT_FALSE(coff_has_symbol(mod_s->emit_coff_object(), "__karyo_va_140001047"));

    ConcolicOptions copts;
    copts.entry_va = kCode + 0x20;
    auto dev = exp.explore(img->base_overlay(), copts);
    ASSERT_NE(dev.module, nullptr);
    EXPECT_TRUE(dev.module->reloc_vas().empty());
    EXPECT_FALSE(coff_has_symbol(dev.module->emit_coff_object(), "__karyo_va_140001047"));
  }
}

TEST(ReportFixesTest, X86BaseRelocImmediatePreservesAslrRelocation) {
  // Synthesize a valid 32-bit PE32 with a HIGHLOW base relocation on `mov eax, 0x00401040; ret`,
  // lift statically & concolically, patch it, and verify PEPatcher emits a HIGHLOW relocation.
  constexpr VA kBase = 0x00400000ULL;
  constexpr VA kCode = 0x00401000ULL;
  constexpr VA kStrVa = 0x00401040ULL;

  std::vector<uint8_t> code(0x80, 0x90);
  // 0x00401000: B8 40 10 40 00  (mov eax, 0x00401040) ; C3 (ret)
  code[0] = 0xB8;
  uint32_t imm32 = static_cast<uint32_t>(kStrVa);
  std::memcpy(code.data() + 1, &imm32, 4);
  code[5] = 0xC3;
  std::memcpy(code.data() + 0x40, "karyo32", 8);

  // Build a minimal valid PE32 with `.text` (RVA 0x1000) and `.reloc` (RVA 0x2000) containing
  // a HIGHLOW base relocation on the imm32 operand of `mov eax, 0x00401040` at RVA 0x1001.
  std::vector<uint8_t> reloc_pe(0x600, 0);
  auto put16 = [&](size_t off, uint16_t v) { std::memcpy(reloc_pe.data() + off, &v, 2); };
  auto put32 = [&](size_t off, uint32_t v) { std::memcpy(reloc_pe.data() + off, &v, 4); };
  reloc_pe[0] = 'M';
  reloc_pe[1] = 'Z';
  put32(0x3C, 0x80);
  reloc_pe[0x80] = 'P';
  reloc_pe[0x81] = 'E';
  const size_t coff = 0x84;
  put16(coff + 0, 0x014C);   // IMAGE_FILE_MACHINE_I386
  put16(coff + 2, 2);        // NumberOfSections (.text, .reloc)
  put16(coff + 16, 0xE0);    // SizeOfOptionalHeader
  put16(coff + 18, 0x0102);  // EXECUTABLE_IMAGE | 32BIT_MACHINE
  const size_t opt = coff + 20;
  put16(opt + 0, 0x010B);   // PE32 magic
  put32(opt + 16, 0x1000);  // AddressOfEntryPoint
  put32(opt + 20, 0x1000);  // BaseOfCode
  put32(opt + 28, static_cast<uint32_t>(kBase));
  put32(opt + 32, 0x1000);          // SectionAlignment
  put32(opt + 36, 0x200);           // FileAlignment
  put16(opt + 48, 6);               // MajorSubsystemVersion
  put32(opt + 56, 0x3000);          // SizeOfImage
  put32(opt + 60, 0x200);           // SizeOfHeaders
  put16(opt + 68, 3);               // Subsystem (CUI)
  put16(opt + 70, 0x0040);          // DYNAMIC_BASE
  put32(opt + 92, 16);              // NumberOfRvaAndSizes
  put32(opt + 96 + 5 * 8, 0x2000);  // BASE_RELOCATION_TABLE RVA
  put32(opt + 96 + 5 * 8 + 4, 12);  // BASE_RELOCATION_TABLE Size
  // Section 0: .text @ file 0x200, RVA 0x1000
  const size_t s0 = opt + 0xE0;
  std::memcpy(reloc_pe.data() + s0, ".text", 5);
  put32(s0 + 8, 0x200);
  put32(s0 + 12, 0x1000);
  put32(s0 + 16, 0x200);
  put32(s0 + 20, 0x200);
  put32(s0 + 36, 0x60000020);
  std::memcpy(reloc_pe.data() + 0x200, code.data(), code.size());
  // Section 1: .reloc @ file 0x400, RVA 0x2000
  const size_t s1 = s0 + 40;
  std::memcpy(reloc_pe.data() + s1, ".reloc", 6);
  put32(s1 + 8, 12);
  put32(s1 + 12, 0x2000);
  put32(s1 + 16, 0x200);
  put32(s1 + 20, 0x400);
  put32(s1 + 36, 0x42000040);
  put32(0x400, 0x1000);                                       // PageRVA
  put32(0x404, 12);                                           // BlockSize
  put16(0x408, static_cast<uint16_t>((3u << 12) | 0x0001u));  // HIGHLOW @ 0x1001
  put16(0x40A, 0);                                            // ABS pad

  auto img = PEImage::load_bytes(reloc_pe, "<x86-reloc>");
  ASSERT_FALSE(img->base_relocations().empty());
  EXPECT_EQ(img->read_relocated_va_at(kCode + 1, 4), std::optional<VA>(kStrVa));

  Disassembler dis(Arch::X86);
  LLVMLifter lifter(Arch::X86);
  LiftOptions opts;
  opts.image_base = img->image_base();
  opts.image_end = img->image_end();
  opts.reloc_image = img.get();
  auto mod_s = lifter.lift_cfg(dis.build_cfg(img->base_overlay(), kCode), img->base_overlay(), "fn32", opts);
  EXPECT_EQ(mod_s->reloc_vas(), (std::vector<VA>{kStrVa}));

  FunctionPatchSpec ps;
  ps.original_va = kCode;
  ps.symbol_name = mod_s->func_name();
  ps.coff_object = mod_s->emit_coff_object();
  auto [rep, patched_bytes] = PEPatcher::patch_pe_to_memory(reloc_pe, {std::move(ps)});
  EXPECT_GE(rep.base_relocations_added, 1u);

  auto patched_img = PEImage::load_bytes(patched_bytes, "<x86-patched>");
  EXPECT_GE(patched_img->base_relocations().size(), 1u);
}

TEST(ReportFixesTest, AdversarialRegressionsImplicitReadCmovTailChainedAndDisjointOr) {
  constexpr VA kBase = 0x140000000ULL;
  constexpr VA kCode = 0x140001000ULL;
  Disassembler dis(Arch::X86_64);
  LLVMLifter lifter(Arch::X86_64);

  // 1. Implicit read (`cdq; idiv ecx; ret`), conditional write (`test ecx, ecx; cmovz rax, rdx; add rax, 1; ret`),
  //    narrow implicit write (`lahf; add rax, rcx; ret`), and tail-jump thunk (`jmp +0x10` -> `imul eax, eax, 3; ret`).
  std::vector<uint8_t> code(0xA0, 0x90);
  // 0x00: cdq (99); idiv ecx (F7 F9); ret (C3)
  const std::vector<uint8_t> fn_idiv = {0x99, 0xF7, 0xF9, 0xC3};
  // 0x10: test ecx, ecx (85 C9); cmovz rax, rdx (48 0F 44 C2); add rax, 1 (48 83 C0 01); ret (C3)
  const std::vector<uint8_t> fn_cmov = {0x85, 0xC9, 0x48, 0x0F, 0x44, 0xC2, 0x48, 0x83, 0xC0, 0x01, 0xC3};
  // 0x20: lahf (9F); add rax, rcx (48 01 C8); ret (C3)
  const std::vector<uint8_t> fn_lahf = {0x9F, 0x48, 0x01, 0xC8, 0xC3};
  // 0x30: jmp +0x0B -> 0x40 (E9 0B 00 00 00)
  const std::vector<uint8_t> fn_thunk = {0xE9, 0x0B, 0x00, 0x00, 0x00};
  // 0x40: imul eax, eax, 3 (6B C0 03); ret (C3)
  const std::vector<uint8_t> fn_impl = {0x6B, 0xC0, 0x03, 0xC3};
  // 0x50: chained LEA + 4 + 8:
  //   lea rax, [rip + 0x20] -> next_pc 0x57, target 0x77 (48 8D 05 20 00 00 00)
  //   add rax, 4 (48 83 C0 04); add rax, 8 (48 83 C0 08); ret (C3) -> 0x140001083
  const std::vector<uint8_t> fn_chain = {0x48, 0x8D, 0x05, 0x20, 0x00, 0x00, 0x00, 0x48,
                                         0x83, 0xC0, 0x04, 0x48, 0x83, 0xC0, 0x08, 0xC3};
  std::memcpy(code.data() + 0x00, fn_idiv.data(), fn_idiv.size());
  std::memcpy(code.data() + 0x10, fn_cmov.data(), fn_cmov.size());
  std::memcpy(code.data() + 0x20, fn_lahf.data(), fn_lahf.size());
  std::memcpy(code.data() + 0x30, fn_thunk.data(), fn_thunk.size());
  std::memcpy(code.data() + 0x40, fn_impl.data(), fn_impl.size());
  std::memcpy(code.data() + 0x50, fn_chain.data(), fn_chain.size());

  auto img = PEImage::from_raw_code(Arch::X86_64, kBase, kCode, code);
  EXPECT_EQ(summarize_function(dis, img->base_overlay(), kCode + 0x00).non_abi_input_regs,
            (std::vector<std::string>{"RAX"}));
  EXPECT_EQ(summarize_function(dis, img->base_overlay(), kCode + 0x10).non_abi_input_regs,
            (std::vector<std::string>{"RAX"}));
  EXPECT_EQ(summarize_function(dis, img->base_overlay(), kCode + 0x20).non_abi_input_regs,
            (std::vector<std::string>{"RAX"}));
  EXPECT_EQ(summarize_function(dis, img->base_overlay(), kCode + 0x30).non_abi_input_regs,
            (std::vector<std::string>{"RAX"}));

  // 2. Chained `lea + 4 + 8` must record `0x140001083` in `!karyo.reloc_vas` and emit COFF symbol.
  auto coff_has_symbol = [](const std::vector<uint8_t>& obj, const std::string& sym) -> bool {
    auto mb = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(reinterpret_cast<const char*>(obj.data()), obj.size()),
                                               "", false);
    auto parsed = llvm::object::ObjectFile::createCOFFObjectFile(*mb);
    if (!parsed) return false;
    for (const auto& s : (*parsed)->symbols()) {
      auto nm = s.getName();
      if (nm && *nm == sym) return true;
    }
    return false;
  };
  {
    LiftOptions opts;
    opts.image_base = img->image_base();
    opts.image_end = img->image_end();
    opts.reloc_image = img.get();
    auto mod = lifter.lift_cfg(dis.build_cfg(img->base_overlay(), kCode + 0x50), img->base_overlay(), "fn_chain", opts);
    EXPECT_TRUE(coff_has_symbol(mod->emit_coff_object(), "__karyo_va_140001083"));
  }

  // 3. `or disjoint` with a relocatable VA must lower to `add` (not `or`) and `@karyo.call_indirect`
  //    arguments carrying a relocatable VA must be symbolized.
  {
    auto mod_or = LiftedModule::from_ir(R"(
declare i64 @karyo.call_indirect(i64, i64, i64, i64, i64)
define i64 @disjoint_and_callind(i64 %rcx) {
entry:
  %m = and i64 %rcx, 65536
  %p = or disjoint i64 %m, 5368717312
  %c = call i64 @karyo.call_indirect(i64 %rcx, i64 5368717312, i64 0, i64 0, i64 0)
  %s = add i64 %p, %c
  ret i64 %s
}
)",
                                        Arch::X86_64, kCode);
    mod_or->set_image_bounds(0x140000000ULL, 0x140004000ULL);
    mod_or->add_reloc_vas({0x140002000ULL});
    auto obj = mod_or->emit_coff_object();
    EXPECT_TRUE(coff_has_symbol(obj, "__karyo_va_140002000"));
    // Disassemble `.text` in the COFF object and confirm there is NO `or` instruction (must be `add`/`lea`).
    auto mb = llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(reinterpret_cast<const char*>(obj.data()), obj.size()),
                                               "", false);
    auto parsed = llvm::object::ObjectFile::createCOFFObjectFile(*mb);
    ASSERT_TRUE(static_cast<bool>(parsed));
    for (const auto& sec : (*parsed)->sections()) {
      auto nm = sec.getName();
      if (nm && *nm == ".text") {
        auto contents = sec.getContents();
        ASSERT_TRUE(static_cast<bool>(contents));
        OverlayMap ov;
        std::vector<uint8_t> bytes(contents->begin(), contents->end());
        ov.add_region(0x1000, bytes, MemoryMutability::Constant, "obj");
        auto insns = dis.disassemble_range(ov, 0x1000, 64);
        for (const auto& ins : insns) {
          EXPECT_NE(ins.mnemonic, "or") << "disjoint OR was not converted to ADD: " << ins.text;
        }
      }
    }
  }

  // 4. `SmtEngine::verify_equiv` proves unoptimized vs optimized 2-arg `raw_state_stack_param` equivalent.
  {
    const std::vector<uint8_t> hdl = {0x48, 0x8B, 0x04, 0xCC, 0x48, 0x89, 0x04, 0xD4, 0xC3};
    auto himg = PEImage::from_raw_code(Arch::X86_64, kBase, kCode, hdl);
    CFG hcfg = dis.build_cfg(himg->base_overlay(), kCode);
    LiftOptions o_unopt;
    o_unopt.raw_state_abi = true;
    o_unopt.raw_state_stack_param = true;
    o_unopt.opt_pipeline = "mem2reg,dce";
    LiftOptions o_opt = o_unopt;
    o_opt.opt_pipeline = "mem2reg,instcombine,gvn,dse,dce";
    auto m_unopt = lifter.lift_cfg(hcfg, himg->base_overlay(), "hdl", o_unopt);
    auto m_opt = lifter.lift_cfg(hcfg, himg->base_overlay(), "hdl", o_opt);
    auto eq = SmtEngine::verify_equiv(*m_unopt, *m_opt);
    EXPECT_EQ(eq.status, EquivStatus::Proven) << eq.reason;
  }
}

}  // namespace
}  // namespace karyo
