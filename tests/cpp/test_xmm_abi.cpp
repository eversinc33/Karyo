#include <gtest/gtest.h>

#include <karyo/abi_spec.hpp>
#include <karyo/coff_symbols.hpp>
#include <karyo/concolic_explorer.hpp>
#include <karyo/disasm.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/sleigh_engine.hpp>
#include <karyo/smt_engine.hpp>
#include <karyo/win32_abi_db.hpp>

#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace karyo;

TEST(XmmAbiTest, AbiSpecSlotLayoutsWin64AndWin32) {
  // 1. Win64 ccc mixed 6-arg: (F64, Gpr, F32, Gpr, F64, F32) -> F64
  {
    const std::vector<AbiValKind> params = {AbiValKind::F64, AbiValKind::Gpr, AbiValKind::F32,
                                            AbiValKind::Gpr, AbiValKind::F64, AbiValKind::F32};
    const ResolvedAbiLayout lay = resolve_abi_layout(Arch::X86_64, CallingConv::Auto, params, AbiValKind::F64);
    EXPECT_EQ(lay.llvm_cc, llvm::CallingConv::C);
    ASSERT_EQ(lay.params.size(), 6u);
    EXPECT_TRUE(lay.params[0].in_reg);
    EXPECT_EQ(lay.params[0].reg_name, "XMM0");
    EXPECT_EQ(lay.params[0].byte_size, 8u);
    EXPECT_TRUE(lay.params[1].in_reg);
    EXPECT_EQ(lay.params[1].reg_name, "RDX");
    EXPECT_TRUE(lay.params[2].in_reg);
    EXPECT_EQ(lay.params[2].reg_name, "XMM2");
    EXPECT_EQ(lay.params[2].byte_size, 4u);
    EXPECT_TRUE(lay.params[3].in_reg);
    EXPECT_EQ(lay.params[3].reg_name, "R9");
    EXPECT_FALSE(lay.params[4].in_reg);
    EXPECT_EQ(lay.params[4].stack_offset, 0x28ULL);
    EXPECT_EQ(lay.params[4].byte_size, 8u);
    EXPECT_FALSE(lay.params[5].in_reg);
    EXPECT_EQ(lay.params[5].stack_offset, 0x30ULL);
    EXPECT_EQ(lay.params[5].byte_size, 4u);
    EXPECT_EQ(lay.ret.reg_lo, "XMM0");
    EXPECT_EQ(lay.ret.byte_size, 8u);
  }

  // 2. Win64 VectorCall mixed 7-arg: (Gpr, F64, Gpr, F32, Vec128, F64, F64) -> Vec128
  {
    const std::vector<AbiValKind> params = {AbiValKind::Gpr,    AbiValKind::F64, AbiValKind::Gpr, AbiValKind::F32,
                                            AbiValKind::Vec128, AbiValKind::F64, AbiValKind::F64};
    const ResolvedAbiLayout lay = resolve_abi_layout(Arch::X86_64, CallingConv::VectorCall, params, AbiValKind::Vec128);
    EXPECT_EQ(lay.llvm_cc, llvm::CallingConv::X86_VectorCall);
    ASSERT_EQ(lay.params.size(), 7u);
    EXPECT_EQ(lay.params[0].reg_name, "RCX");
    EXPECT_EQ(lay.params[1].reg_name, "XMM1");
    EXPECT_EQ(lay.params[2].reg_name, "R8");
    EXPECT_EQ(lay.params[3].reg_name, "XMM3");
    EXPECT_TRUE(lay.params[4].in_reg);
    EXPECT_EQ(lay.params[4].reg_name, "XMM4");
    EXPECT_EQ(lay.params[4].byte_size, 16u);
    EXPECT_TRUE(lay.params[5].in_reg);
    EXPECT_EQ(lay.params[5].reg_name, "XMM5");
    EXPECT_FALSE(lay.params[6].in_reg);
    EXPECT_EQ(lay.params[6].stack_offset, 0x38ULL);
    EXPECT_EQ(lay.ret.reg_lo, "XMM0");
    EXPECT_EQ(lay.ret.byte_size, 16u);
  }

  // 3. x86-32 StdCall: (Vec128 x3, Gpr, Vec128) -> Vec128 (16-byte stack alignment -> [ESP+20], ret 32)
  {
    const std::vector<AbiValKind> params = {AbiValKind::Vec128, AbiValKind::Vec128, AbiValKind::Vec128, AbiValKind::Gpr,
                                            AbiValKind::Vec128};
    const ResolvedAbiLayout lay = resolve_abi_layout(Arch::X86, CallingConv::StdCall, params, AbiValKind::Vec128);
    EXPECT_EQ(lay.llvm_cc, llvm::CallingConv::X86_StdCall);
    EXPECT_EQ(lay.params[0].reg_name, "XMM0");
    EXPECT_EQ(lay.params[1].reg_name, "XMM1");
    EXPECT_EQ(lay.params[2].reg_name, "XMM2");
    EXPECT_FALSE(lay.params[3].in_reg);
    EXPECT_EQ(lay.params[3].stack_offset, 4ULL);
    EXPECT_FALSE(lay.params[4].in_reg);
    EXPECT_EQ(lay.params[4].stack_offset, 20ULL);
    EXPECT_EQ(lay.stack_arg_bytes, 32u);
  }

  // 4. x86-32 ThisCall: (Vec128, Gpr, Gpr) -> Vec128 (XMM0, ECX, [ESP+4], ret 4)
  {
    const std::vector<AbiValKind> params = {AbiValKind::Vec128, AbiValKind::Gpr, AbiValKind::Gpr};
    const ResolvedAbiLayout lay = resolve_abi_layout(Arch::X86, CallingConv::ThisCall, params, AbiValKind::Vec128);
    EXPECT_EQ(lay.llvm_cc, llvm::CallingConv::X86_ThisCall);
    EXPECT_EQ(lay.params[0].reg_name, "XMM0");
    EXPECT_FALSE(lay.params[0].llvm_inreg);
    EXPECT_TRUE(lay.params[1].in_reg);
    EXPECT_EQ(lay.params[1].reg_name, "ECX");
    EXPECT_FALSE(lay.params[1].llvm_inreg);
    EXPECT_FALSE(lay.params[2].in_reg);
    EXPECT_EQ(lay.params[2].stack_offset, 4ULL);
    EXPECT_EQ(lay.stack_arg_bytes, 4u);
  }

  // 5. x86-32 VectorCall: (F32, Gpr, F64, Gpr, F32, F32, F32, F32, F64) -> F64
  //    inreg ONLY on indices 1 & 3 (ECX, EDX); XMM0..5 on the 6 FP args; 7th FP (F64) at [ESP+4], ret 8.
  {
    const std::vector<AbiValKind> params = {AbiValKind::F32, AbiValKind::Gpr, AbiValKind::F64,
                                            AbiValKind::Gpr, AbiValKind::F32, AbiValKind::F32,
                                            AbiValKind::F32, AbiValKind::F32, AbiValKind::F64};
    const ResolvedAbiLayout lay = resolve_abi_layout(Arch::X86, CallingConv::VectorCall, params, AbiValKind::F64);
    EXPECT_EQ(lay.llvm_cc, llvm::CallingConv::X86_VectorCall);
    EXPECT_EQ(lay.params[0].reg_name, "XMM0");
    EXPECT_FALSE(lay.params[0].llvm_inreg);
    EXPECT_EQ(lay.params[1].reg_name, "ECX");
    EXPECT_TRUE(lay.params[1].llvm_inreg);
    EXPECT_EQ(lay.params[2].reg_name, "XMM1");
    EXPECT_FALSE(lay.params[2].llvm_inreg);
    EXPECT_EQ(lay.params[3].reg_name, "EDX");
    EXPECT_TRUE(lay.params[3].llvm_inreg);
    EXPECT_EQ(lay.params[4].reg_name, "XMM2");
    EXPECT_EQ(lay.params[5].reg_name, "XMM3");
    EXPECT_EQ(lay.params[6].reg_name, "XMM4");
    EXPECT_EQ(lay.params[7].reg_name, "XMM5");
    EXPECT_FALSE(lay.params[8].in_reg);
    EXPECT_EQ(lay.params[8].stack_offset, 4ULL);
    EXPECT_EQ(lay.stack_arg_bytes, 8u);
  }
}

TEST(XmmAbiTest, AbiSpecValidationRejectsIllegalSignatures) {
  using VK = std::vector<AbiValKind>;
  // Win64 ccc rejects Vec128 param (by-pointer in GPR), but allows Vec128 return.
  EXPECT_THROW(resolve_abi_layout(Arch::X86_64, CallingConv::Auto, VK{AbiValKind::Vec128}, AbiValKind::Gpr),
               std::invalid_argument);
  EXPECT_NO_THROW(resolve_abi_layout(Arch::X86_64, CallingConv::Auto, VK{AbiValKind::Gpr}, AbiValKind::Vec128));

  // Win64 VectorCall rejects Vec128 at positional slot >= 6.
  EXPECT_THROW(resolve_abi_layout(Arch::X86_64, CallingConv::VectorCall,
                                  VK{AbiValKind::Gpr, AbiValKind::Gpr, AbiValKind::Gpr, AbiValKind::Gpr,
                                     AbiValKind::Gpr, AbiValKind::Gpr, AbiValKind::Vec128},
                                  AbiValKind::Vec128),
               std::invalid_argument);

  // x86-32 VectorCall rejects 7th XMM slot as Vec128 (passed by 4-byte stack pointer in LLVM 19).
  EXPECT_THROW(resolve_abi_layout(Arch::X86, CallingConv::VectorCall,
                                  VK{AbiValKind::F32, AbiValKind::F32, AbiValKind::F32, AbiValKind::F32,
                                     AbiValKind::F32, AbiValKind::F32, AbiValKind::Vec128},
                                  AbiValKind::Gpr),
               std::invalid_argument);

  // x86-32 non-VectorCall rejects F32/F64 params and returns (x87 ST0 out of scope).
  EXPECT_THROW(resolve_abi_layout(Arch::X86, CallingConv::Cdecl, VK{AbiValKind::F64}, AbiValKind::Gpr),
               std::invalid_argument);
  EXPECT_THROW(resolve_abi_layout(Arch::X86, CallingConv::StdCall, VK{AbiValKind::Gpr}, AbiValKind::F32),
               std::invalid_argument);

  // Void param, Gpr64 param / Gpr64 on x64, variadic VectorCall, x86 CC on x64.
  EXPECT_THROW(resolve_abi_layout(Arch::X86_64, CallingConv::Auto, VK{AbiValKind::Void}, AbiValKind::Void),
               std::invalid_argument);
  EXPECT_THROW(resolve_abi_layout(Arch::X86, CallingConv::Cdecl, VK{AbiValKind::Gpr64}, AbiValKind::Gpr),
               std::invalid_argument);
  EXPECT_THROW(resolve_abi_layout(Arch::X86_64, CallingConv::Auto, VK{}, AbiValKind::Gpr64), std::invalid_argument);
  EXPECT_THROW(resolve_abi_layout(Arch::X86_64, CallingConv::VectorCall, VK{AbiValKind::F64}, AbiValKind::F64,
                                  /*is_variadic=*/true),
               std::invalid_argument);
  EXPECT_THROW(resolve_abi_layout(Arch::X86_64, CallingConv::StdCall, VK{AbiValKind::Gpr}, AbiValKind::Gpr),
               std::invalid_argument);
}

TEST(XmmAbiTest, CoffVectorCallDemanglingAndSiblingIsolation) {
  // x64 and x86 vectorcall `@@N` demangling leaves `stack_bytes == nullopt`.
  const DemangledCoffSymbol d64 = demangle_coff_symbol("sub_140001000@@32", Arch::X86_64);
  EXPECT_EQ(d64.base_name, "sub_140001000");
  EXPECT_TRUE(d64.is_vectorcall);
  EXPECT_EQ(d64.vectorcall_arg_bytes, 32u);
  EXPECT_FALSE(d64.stack_bytes.has_value());

  const DemangledCoffSymbol d32 = demangle_coff_symbol("f@@40", Arch::X86);
  EXPECT_EQ(d32.base_name, "f");
  EXPECT_TRUE(d32.is_vectorcall);
  EXPECT_EQ(d32.vectorcall_arg_bytes, 40u);
  EXPECT_FALSE(d32.stack_bytes.has_value());

  // MSVC C++ mangled symbol containing `@@` with non-digit suffix is untouched.
  const DemangledCoffSymbol cpp = demangle_coff_symbol("?foo@@YAHXZ", Arch::X86_64);
  EXPECT_EQ(cpp.base_name, "?foo@@YAHXZ");
  EXPECT_FALSE(cpp.is_vectorcall);
  EXPECT_FALSE(cpp.vectorcall_arg_bytes.has_value());

  // Embedded `@@` uses `rfind("@@")`.
  const DemangledCoffSymbol emb = demangle_coff_symbol("a@@b@@16", Arch::X86_64);
  EXPECT_EQ(emb.base_name, "a@@b");
  EXPECT_TRUE(emb.is_vectorcall);
  EXPECT_EQ(emb.vectorcall_arg_bytes, 16u);

  // Karyo VA and IAT symbol parsers strip `@@N` cleanly.
  EXPECT_EQ(parse_karyo_va_symbol("__karyo_va_140001100@@32", Arch::X86_64), 0x140001100ULL);
  EXPECT_EQ(parse_karyo_iat_symbol("__karyo_iat_Foo@@16", Arch::X86), std::optional<std::string>("Foo"));

  // Sibling consumers MUST NOT misinterpret `@@N` as x86 stdcall pop bytes!
  EXPECT_EQ(win32_stdcall_pop_bytes("CustomVecFn@@24"), 0u);
  EXPECT_EQ(classify_win32_api_abi(Arch::X86, "CustomVecFn@@24"), Win32ApiAbiStatus::NotFound);
  IATImportBinding bind;
  bind.name = "CustomVecFn@@24";
  CallEffect eff;
  populate_iat_effect_base(bind, Arch::X86, eff);
  EXPECT_EQ(eff.calling_conv, CallingConv::Auto);
  EXPECT_EQ(eff.stdcall_pop_bytes, 0u);
}

TEST(XmmAbiTest, SmtVerifyEquivOptimizedVec128AndCounterexampleKeys) {
  // 1. Optimized `<2 x i64>` vector bitwise xor identity + zeroinitializer prove bit-exact in Bitwuzla.
  const std::string ir_xor_id = R"(
define x86_vectorcallcc <2 x i64> @sub_140001000(<2 x i64> %xmm0, <2 x i64> %xmm1) {
  %t = xor <2 x i64> %xmm0, %xmm1
  %r = xor <2 x i64> %t, %xmm1
  ret <2 x i64> %r
}
)";
  const std::string ir_id = R"(
define x86_vectorcallcc <2 x i64> @sub_140001000(<2 x i64> %xmm0, <2 x i64> %xmm1) {
  ret <2 x i64> %xmm0
}
)";
  auto ma = LiftedModule::from_ir(ir_xor_id, Arch::X86_64, 0x140001000ULL);
  auto mb = LiftedModule::from_ir(ir_id, Arch::X86_64, 0x140001000ULL);
  EquivResult eq = SmtEngine::verify_equiv(*ma, *mb);
  EXPECT_EQ(eq.status, EquivStatus::Proven) << eq.reason;
  EXPECT_TRUE(eq.equivalent);

  // 2. `xor %xmm0, %xmm0` vs `ret <2 x i64> zeroinitializer` (ConstantAggregateZero).
  const std::string ir_self_xor = R"(
define x86_vectorcallcc <2 x i64> @sub_140001000(<2 x i64> %xmm0) {
  %r = xor <2 x i64> %xmm0, %xmm0
  ret <2 x i64> %r
}
)";
  const std::string ir_zero = R"(
define x86_vectorcallcc <2 x i64> @sub_140001000(<2 x i64> %xmm0) {
  ret <2 x i64> zeroinitializer
}
)";
  auto mz1 = LiftedModule::from_ir(ir_self_xor, Arch::X86_64, 0x140001000ULL);
  auto mz2 = LiftedModule::from_ir(ir_zero, Arch::X86_64, 0x140001000ULL);
  EquivResult eq_z = SmtEngine::verify_equiv(*mz1, *mz2);
  EXPECT_EQ(eq_z.status, EquivStatus::Proven) << eq_z.reason;

  // 3. Deliberately broken `<2 x i64>` pair returns CounterexampleFound with `xmm0` & `xmm0_hi`.
  const std::string ir_bad = R"(
define x86_vectorcallcc <2 x i64> @sub_140001000(<2 x i64> %xmm0) {
  %r = xor <2 x i64> %xmm0, <i64 1, i64 2>
  ret <2 x i64> %r
}
)";
  auto mbad = LiftedModule::from_ir(ir_bad, Arch::X86_64, 0x140001000ULL);
  EquivResult cex = SmtEngine::verify_equiv(*mb, *mbad);
  // Note: mb has 2 args, compare mz2 (1 arg) vs mbad (1 arg).
  EquivResult cex1 = SmtEngine::verify_equiv(*mz2, *mbad);
  EXPECT_EQ(cex1.status, EquivStatus::CounterexampleFound) << cex1.reason;
  EXPECT_TRUE(cex1.counterexample.contains("xmm0"));
  EXPECT_TRUE(cex1.counterexample.contains("xmm0_hi"));
  (void)cex;
}

TEST(XmmAbiTest, RawStateAndResumeAbiConflictGuards) {
  // Minimal x64 ret stub.
  const std::vector<uint8_t> code = {0xC3};
  auto img = PEImage::from_raw_code(Arch::X86_64, 0x140000000ULL, 0x140001000ULL, code);
  Disassembler disasm(Arch::X86_64);
  LLVMLifter lifter(Arch::X86_64);
  SleighEngine& sleigh = lifter.sleigh();
  const OverlayMap ov = img->clone_overlay();
  CFG cfg = disasm.build_cfg(ov, 0x140001000ULL);

  LiftOptions lopts;
  lopts.raw_state_abi = true;
  lopts.abi.ret = AbiValKind::F64;
  EXPECT_THROW(lifter.lift_cfg(cfg, ov, "sub_140001000", lopts), std::invalid_argument);

  // Concolic stack-passed param requires `fresh_stack = true`.
  ConcolicExplorer ex(*img, disasm, sleigh);
  ConcolicOptions copts;
  copts.entry_va = 0x140001000ULL;
  copts.fresh_stack = false;
  copts.abi.params = {AbiValKind::Gpr, AbiValKind::Gpr, AbiValKind::Gpr, AbiValKind::Gpr, AbiValKind::F64};
  copts.abi.ret = AbiValKind::F64;
  EXPECT_THROW(ex.explore(ov, copts), std::invalid_argument);

  // Resume rejecting ABI change must restore `session` so a subsequent valid resume still succeeds!
  const std::vector<uint8_t> ind_code = {0xFF, 0xE1};  // jmp rcx (open indirect)
  auto ind_img = PEImage::from_raw_code(Arch::X86_64, 0x140000000ULL, 0x140001000ULL, ind_code);
  const OverlayMap ind_ov = ind_img->clone_overlay();
  ConcolicExplorer ex2(*ind_img, disasm, sleigh);
  ConcolicOptions c2;
  c2.entry_va = 0x140001000ULL;
  c2.abi.params = {AbiValKind::Gpr, AbiValKind::F64};
  c2.abi.ret = AbiValKind::F64;
  ConcolicReport rep = ex2.explore(ind_ov, c2);
  ASSERT_NE(rep.session, nullptr);

  ConcolicResumeOptions ropts;
  ConcolicOptions bad_upd = c2;
  bad_upd.abi.ret = AbiValKind::Gpr;
  ropts.updated_options = bad_upd;
  EXPECT_THROW(ex2.resume(ind_ov, rep.session, ropts), std::invalid_argument);

  ConcolicResumeOptions ok_opts;
  ok_opts.updated_options = c2;
  EXPECT_NO_THROW(ex2.resume(ind_ov, rep.session, ok_opts));

  // x86-32 variadic VectorCall external call MUST throw (never silently downgrade to Cdecl).
  std::vector<uint8_t> call32 = {0xE8, 0x1B, 0x00, 0x00, 0x00, 0xC3};
  call32.resize(0x20, 0x90);
  call32.push_back(0xC3);
  auto img32 = PEImage::from_raw_code(Arch::X86, 0x00400000ULL, 0x00401000ULL, call32);
  Disassembler dis32(Arch::X86);
  LLVMLifter lift32(Arch::X86);
  ConcolicExplorer ex32(*img32, dis32, lift32.sleigh());
  ConcolicOptions opts32;
  opts32.entry_va = 0x00401000ULL;
  opts32.num_args = 0;
  CallEffect bad_vc;
  bad_vc.symbol_name = "bad_vc_vararg";
  bad_vc.calling_conv = CallingConv::VectorCall;
  bad_vc.is_variadic = true;
  bad_vc.param_kinds = {AbiValKind::F64};
  bad_vc.ret_kind = AbiValKind::F64;
  opts32.call_boundary.callee_effects[0x00401020ULL] = bad_vc;
  EXPECT_THROW(ex32.explore(img32->clone_overlay(), opts32), std::invalid_argument);

  // x86-32 34-arg fastcall (`stdcall_pop_bytes = 128`) must stay within `kMaxAbiParams` without throwing.
  CallEffect fc34;
  fc34.symbol_name = "big_fc";
  fc34.calling_conv = CallingConv::FastCall;
  fc34.arity = -1;
  fc34.stdcall_pop_bytes = 128;
  opts32.call_boundary.callee_effects[0x00401020ULL] = fc34;
  EXPECT_NO_THROW(ex32.explore(img32->clone_overlay(), opts32));
}

}  // namespace
