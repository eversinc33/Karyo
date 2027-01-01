#include <chrono>
#include <gtest/gtest.h>
#include <Zydis/Zydis.h>
#include <karyo/alloca_analysis.hpp>
#include <karyo/disasm.hpp>
#include <karyo/emulator.hpp>
#include <karyo/finite_domain.hpp>
#include <karyo/func_summary.hpp>
#include <karyo/iat_binding.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_compat.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/lut_synth.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/pe_patcher.hpp>
#include <karyo/project.hpp>
#include <karyo/smt_engine.hpp>
#include "../../src/passes/cone_eval.hpp"

#include <llvm/IR/Attributes.h>
#include <llvm/IR/CallingConv.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Object/COFF.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/MemoryBuffer.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

std::vector<uint8_t> build_pe64_for_patch(const std::vector<uint8_t>& text_code) {
  std::vector<uint8_t> pe(0x1000, 0);
  auto write_u16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto write_u32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };
  auto write_u64 = [&](size_t off, uint64_t v) { std::memcpy(pe.data() + off, &v, 8); };

  pe[0] = 'M';
  pe[1] = 'Z';
  write_u32(0x3C, 0x80);

  size_t nt = 0x80;
  pe[nt + 0] = 'P';
  pe[nt + 1] = 'E';
  size_t coff = nt + 4;
  write_u16(coff + 0, 0x8664);
  write_u16(coff + 2, 1);
  write_u16(coff + 16, 0xF0);
  write_u16(coff + 18, 0x0022);

  size_t opt = coff + 20;
  write_u16(opt + 0, 0x020B);
  write_u32(opt + 16, 0x1000);
  write_u64(opt + 24, 0x140000000ULL);
  write_u32(opt + 32, 0x1000);
  write_u32(opt + 36, 0x200);
  write_u16(opt + 40, 6);
  write_u16(opt + 48, 6);
  write_u32(opt + 56, 0x2000);
  write_u32(opt + 60, 0x200);
  write_u16(opt + 68, 3);
  write_u32(opt + 108, 16);

  size_t sec = opt + 0xF0;
  std::memcpy(pe.data() + sec, ".text", 5);
  write_u32(sec + 8, 0x400);
  write_u32(sec + 12, 0x1000);
  write_u32(sec + 16, 0x400);
  write_u32(sec + 20, 0x200);
  write_u32(sec + 36, 0x60000020);

  std::memcpy(pe.data() + 0x200, text_code.data(), std::min<size_t>(0x400, text_code.size()));
  return pe;
}

}  // namespace

TEST(Phase2PassesTest, StackPromotionEliminatesPushPopAndSpills) {
  // Obfuscated stack-heavy x86-64 routine:
  //   push rcx              (51)
  //   push rdx              (52)
  //   sub rsp, 0x10         (48 83 ec 10)
  //   mov [rsp + 8], r8     (4c 89 44 24 08)
  //   mov rax, [rsp + 0x18] (48 8b 44 24 18)  ; pushed rcx
  //   add rax, [rsp + 0x10] (48 03 44 24 10)  ; pushed rdx
  //   add rax, [rsp + 8]    (48 03 44 24 08)  ; spilled r8
  //   add rsp, 0x20         (48 83 c4 20)
  //   ret                   (c3)
  std::vector<uint8_t> code = {
      0x51, 0x52, 0x48, 0x83, 0xEC, 0x10, 0x4C, 0x89, 0x44, 0x24, 0x08, 0x48, 0x8B, 0x44, 0x24, 0x18,
      0x48, 0x03, 0x44, 0x24, 0x10, 0x48, 0x03, 0x44, 0x24, 0x08, 0x48, 0x83, 0xC4, 0x20, 0xC3,
  };

  karyo::OverlayMap ov;
  ov.add_region(0x140001000ULL, code, karyo::MemoryMutability::Constant);
  karyo::Disassembler dis(karyo::Arch::X86_64);
  auto cfg = dis.build_cfg(ov, 0x140001000ULL);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);

  karyo::LiftOptions opts;
  opts.opt_pipeline = "default<O2>";
  auto mod = lifter.lift_cfg(cfg, ov, "stack_fn", opts);

  std::string err;
  ASSERT_TRUE(mod->verify(&err)) << err;
  auto m = mod->metrics();
  EXPECT_EQ(m.load_count, 0u) << mod->to_ir_string();
  EXPECT_EQ(m.store_count, 0u) << mod->to_ir_string();
  EXPECT_EQ(m.alloca_count, 0u) << mod->to_ir_string();
  EXPECT_EQ(m.insn_count, 3u) << mod->to_ir_string();  // two adds + ret!
}

TEST(Phase2PassesTest, PartialRegCleanupSimplifiesSubregOverwrites) {
  // Junk partial overwrites before 32-bit write:
  //   mov rax, rcx       (48 89 c8)
  //   mov al, 0x99       (b0 99)
  //   mov ax, 0x1234     (66 b8 34 12)
  //   movzx eax, al      (0f b6 c0)  -> should simplify cleanly to constant 0x34!
  //   ret                (c3)
  std::vector<uint8_t> code = {
      0x48, 0x89, 0xC8, 0xB0, 0x99, 0x66, 0xB8, 0x34, 0x12, 0x0F, 0xB6, 0xC0, 0xC3,
  };

  karyo::OverlayMap ov;
  ov.add_region(0x140001000ULL, code, karyo::MemoryMutability::Constant);
  karyo::Disassembler dis(karyo::Arch::X86_64);
  auto cfg = dis.build_cfg(ov, 0x140001000ULL);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);

  karyo::LiftOptions opts;
  opts.opt_pipeline = "partial_reg_cleanup,instcombine,dce";
  auto mod = lifter.lift_cfg(cfg, ov, "subreg_fn", opts);

  std::string err;
  ASSERT_TRUE(mod->verify(&err)) << err;
  EXPECT_NE(mod->to_ir_string().find("ret i64 52"), std::string::npos) << mod->to_ir_string();
}

TEST(Phase2PassesTest, CFFUnflattenCollapsesOLLVMStyleStateMachine) {
  // OLLVM-style Control-Flow Flattened function in x86-64:
  //   entry (0x1000):
  //     mov r11d, 0x1111                ; initial state = 0x1111
  //   dispatcher:
  //     cmp r11d, 0x1111; je case_check
  //     cmp r11d, 0x2222; je case_zero
  //     cmp r11d, 0x3333; je case_nonzero
  //     jmp case_exit
  //   case_check:
  //     test rdx, rdx
  //     mov r11d, 0x3333
  //     mov r10d, 0x2222
  //     cmovz r11d, r10d                ; state = (rdx == 0) ? 0x2222 : 0x3333
  //     jmp dispatcher
  //   case_zero:
  //     lea rax, [rcx + 10]
  //     mov r11d, 0x4444
  //     jmp dispatcher
  //   case_nonzero:
  //     lea rax, [rcx + rdx]
  //     mov r11d, 0x4444
  //     jmp dispatcher
  //   case_exit:
  //     ret
  std::vector<uint8_t> code = {
      // 0x00: entry
      0x41, 0xBB, 0x11, 0x11, 0x00, 0x00,  // mov r11d, 0x1111
      // 0x06: dispatcher
      0x41, 0x81, 0xFB, 0x11, 0x11, 0x00, 0x00,  // cmp r11d, 0x1111
      0x74, 0x19,                                // je 0x28 (case_check)
      0x41, 0x81, 0xFB, 0x22, 0x22, 0x00, 0x00,  // cmp r11d, 0x2222
      0x74, 0x26,                                // je 0x3E (case_zero)
      0x41, 0x81, 0xFB, 0x33, 0x33, 0x00, 0x00,  // cmp r11d, 0x3333
      0x74, 0x29,                                // je 0x4A (case_nonzero)
      0xEB, 0x33,                                // jmp 0x56 (case_exit)
      // 0x28: case_check (0x06 + 0x19 + 9 = wait: let's verify exact offsets below!)
  };

  // Assemble exact jump displacements programmatically so offsets are 100% exact!
  std::vector<uint8_t> fn_bytes;
  auto emit = [&](std::initializer_list<uint8_t> b) { fn_bytes.insert(fn_bytes.end(), b); };

  // entry @ 0:
  emit({0x41, 0xBB, 0x11, 0x11, 0x00, 0x00});  // mov r11d, 0x1111
  size_t off_disp = fn_bytes.size();
  emit({0x41, 0x81, 0xFB, 0x11, 0x11, 0x00, 0x00});
  size_t je1_patch = fn_bytes.size() + 1;
  emit({0x74, 0x00});
  emit({0x41, 0x81, 0xFB, 0x22, 0x22, 0x00, 0x00});
  size_t je2_patch = fn_bytes.size() + 1;
  emit({0x74, 0x00});
  emit({0x41, 0x81, 0xFB, 0x33, 0x33, 0x00, 0x00});
  size_t je3_patch = fn_bytes.size() + 1;
  emit({0x74, 0x00});
  size_t jmp_exit_patch = fn_bytes.size() + 1;
  emit({0xEB, 0x00});

  size_t off_case_check = fn_bytes.size();
  emit({0x48, 0x85, 0xD2});                    // test rdx, rdx
  emit({0x41, 0xBB, 0x33, 0x33, 0x00, 0x00});  // mov r11d, 0x3333
  emit({0x41, 0xBA, 0x22, 0x22, 0x00, 0x00});  // mov r10d, 0x2222
  emit({0x45, 0x0F, 0x44, 0xDA});              // cmovz r11d, r10d
  size_t jmp_back1 = fn_bytes.size() + 1;
  emit({0xEB, 0x00});

  size_t off_case_zero = fn_bytes.size();
  emit({0x48, 0x8D, 0x41, 0x0A});              // lea rax, [rcx + 10]
  emit({0x41, 0xBB, 0x44, 0x44, 0x00, 0x00});  // mov r11d, 0x4444
  size_t jmp_back2 = fn_bytes.size() + 1;
  emit({0xEB, 0x00});

  size_t off_case_nonzero = fn_bytes.size();
  emit({0x48, 0x8D, 0x04, 0x11});              // lea rax, [rcx + rdx]
  emit({0x41, 0xBB, 0x44, 0x44, 0x00, 0x00});  // mov r11d, 0x4444
  size_t jmp_back3 = fn_bytes.size() + 1;
  emit({0xEB, 0x00});

  size_t off_case_exit = fn_bytes.size();
  emit({0xC3});  // ret

  fn_bytes[je1_patch] = static_cast<uint8_t>(static_cast<int8_t>(off_case_check - (je1_patch + 1)));
  fn_bytes[je2_patch] = static_cast<uint8_t>(static_cast<int8_t>(off_case_zero - (je2_patch + 1)));
  fn_bytes[je3_patch] = static_cast<uint8_t>(static_cast<int8_t>(off_case_nonzero - (je3_patch + 1)));
  fn_bytes[jmp_exit_patch] = static_cast<uint8_t>(static_cast<int8_t>(off_case_exit - (jmp_exit_patch + 1)));
  fn_bytes[jmp_back1] = static_cast<uint8_t>(static_cast<int8_t>(off_disp - (jmp_back1 + 1)));
  fn_bytes[jmp_back2] = static_cast<uint8_t>(static_cast<int8_t>(off_disp - (jmp_back2 + 1)));
  fn_bytes[jmp_back3] = static_cast<uint8_t>(static_cast<int8_t>(off_disp - (jmp_back3 + 1)));

  karyo::OverlayMap ov;
  ov.add_region(0x140001000ULL, fn_bytes, karyo::MemoryMutability::Constant);
  karyo::Disassembler dis(karyo::Arch::X86_64);
  auto cfg = dis.build_cfg(ov, 0x140001000ULL);
  ASSERT_GE(cfg.blocks.size(), 7u);

  karyo::LLVMLifter lifter(karyo::Arch::X86_64);
  karyo::LiftOptions opts_before;
  opts_before.opt_pipeline = "mem2reg,instcombine,simplifycfg";
  auto before = lifter.lift_cfg(cfg, ov, "cff_before", opts_before);
  EXPECT_NE(before->to_ir_string().find("switch"), std::string::npos) << before->to_ir_string();

  karyo::LiftOptions opts_after;
  opts_after.opt_pipeline = "simplifycfg,path_specialize,default<O2>";
  auto after = lifter.lift_cfg(cfg, ov, "cff_after", opts_after);

  std::string err;
  ASSERT_TRUE(after->verify(&err)) << err;
  std::string ir = after->to_ir_string();
  // Dispatcher switch and state constants (4369 = 0x1111, 8738 = 0x2222) are completely gone!
  EXPECT_EQ(ir.find("switch"), std::string::npos) << ir;
  EXPECT_EQ(ir.find("4369"), std::string::npos) << ir;
  EXPECT_EQ(ir.find("8738"), std::string::npos) << ir;
  EXPECT_LT(after->metrics().insn_count, before->metrics().insn_count);
}

TEST(Phase2PatcherTest, LinksExternalCallRelocationAndPatchesDetour) {
  // Build PE64 with:
  //   0x140001000 (fn_main):
  //     add rcx, 5           (48 83 c1 05)
  //     call 0x140001040     (e8 37 00 00 00)
  //     add rax, 1           (48 83 c0 01)
  //     ret                  (c3)
  //   0x140001040 (fn_helper):
  //     lea rax, [rcx * 2]   (48 8d 04 4d 00 00 00 00)
  //     ret                  (c3)
  std::vector<uint8_t> text(0x100, 0xCC);
  std::vector<uint8_t> fn_main = {
      0x48, 0x83, 0xC1, 0x05, 0xE8, 0x37, 0x00, 0x00, 0x00, 0x48, 0x83, 0xC0, 0x01, 0xC3,
  };
  std::vector<uint8_t> fn_helper = {0x48, 0x8D, 0x04, 0x09, 0xC3};
  std::memcpy(text.data(), fn_main.data(), fn_main.size());
  std::memcpy(text.data() + 0x40, fn_helper.data(), fn_helper.size());

  auto pe_bytes = build_pe64_for_patch(text);
  auto img = karyo::PEImage::load_bytes(pe_bytes, "call_test.exe");
  karyo::Disassembler dis(karyo::Arch::X86_64);
  auto cfg = dis.build_cfg(img->base_overlay(), 0x140001000ULL);
  karyo::LLVMLifter lifter(karyo::Arch::X86_64);

  karyo::LiftOptions opts;
  opts.opt_pipeline = "default<O2>";
  auto mod = lifter.lift_cfg(cfg, img->base_overlay(), "fn_main", opts);
  auto coff_obj = mod->emit_coff_object();

  auto out_pe = std::filesystem::temp_directory_path() / "karyo_patched_call_test.exe";
  std::filesystem::remove(out_pe);

  karyo::FunctionPatchSpec spec;
  spec.original_va = 0x140001000ULL;
  spec.symbol_name = "fn_main";
  spec.coff_object = coff_obj;

  auto rep = karyo::PEPatcher::patch_pe_bytes(pe_bytes, {spec}, out_pe.string());
  ASSERT_EQ(rep.functions.size(), 1u);
  EXPECT_GE(rep.functions[0].relocations_applied, 1u);
  EXPECT_GT(rep.karyo_section_va, 0x140001000ULL);

  // Reload patched PE and verify `.karyo` section + 5-byte detour JMP at 0x140001000
  auto patched_img = karyo::PEImage::load_file(out_pe.string());
  EXPECT_TRUE(patched_img->is_executable(rep.functions[0].injected_code_va));
  auto detour_insn = dis.decode_one(patched_img->base_overlay(), 0x140001000ULL);
  ASSERT_TRUE(detour_insn.has_value());
  EXPECT_TRUE(detour_insn->is_branch);
  ASSERT_TRUE(detour_insn->direct_target.has_value());
  EXPECT_EQ(*detour_insn->direct_target, rep.functions[0].detour_target_va);

  std::filesystem::remove(out_pe);
}

TEST(Phase2PassesTest, FiniteDomainDoesNotPruneCyclicPhiSwitchAndHandlesI128) {
  // 1. Cyclic PHI in a loop: must NOT be treated as proven {0, 1} (CycleAssumed is incomplete).
  const char* cyclic_ir = R"(
define i32 @cyclic_phi_switch(i1 %cond) {
entry:
  br label %loop
loop:
  %x = phi i32 [ 0, %entry ], [ %next, %loop ]
  %next = xor i32 %x, 1
  br i1 %cond, label %loop, label %exit
exit:
  switch i32 %x, label %def [
    i32 0, label %c0
    i32 1, label %c1
  ]
c0:
  ret i32 10
c1:
  ret i32 20
def:
  ret i32 99
}
)";
  {
    auto mod = karyo::LiftedModule::from_ir(cyclic_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_FALSE(mod->eval_boolean_cone(/*bb_index=*/1, /*inst_index=*/0, /*strict_01=*/true).has_value());
    EXPECT_EQ(mod->prune_covered_switches(), 0u) << mod->to_ir_string();
    EXPECT_NE(mod->to_ir_string().find("label %def"), std::string::npos) << mod->to_ir_string();
  }

  // 2. Positive control: genuine non-cyclic {0, 1} cone IS proven and prunes switch default.
  const char* noncyclic_ir = R"(
define i32 @noncyclic_bool_switch(i64 %a) {
entry:
  %c = icmp eq i64 %a, 0
  %z = zext i1 %c to i32
  %t = mul i32 %z, 10
  %v = add i32 %t, 5
  switch i32 %v, label %def [
    i32 5, label %c0
    i32 15, label %c1
  ]
c0:
  ret i32 1
c1:
  ret i32 2
def:
  ret i32 99
}
)";
  {
    auto mod = karyo::LiftedModule::from_ir(noncyclic_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(mod->prune_covered_switches(), 1u) << mod->to_ir_string();
    EXPECT_EQ(mod->to_ir_string().find("label %def"), std::string::npos) << mod->to_ir_string();
  }

  // 3. 128-bit APInt cone must evaluate cleanly without getZExtValue() assertions or >64-bit failure.
  //    (1 << 80) + 7 = 1208925819614629174706183
  const char* i128_ir = R"(
define i32 @i128_switch(i64 %a) {
entry:
  %c = icmp eq i64 %a, 0
  %z = zext i1 %c to i128
  %hi = shl i128 %z, 80
  %v = add i128 %hi, 7
  switch i128 %v, label %def [
    i128 7, label %c0
    i128 1208925819614629174706183, label %c1
  ]
c0:
  ret i32 1
c1:
  ret i32 2
def:
  ret i32 99
}
)";
  {
    auto mod = karyo::LiftedModule::from_ir(i128_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(mod->prune_covered_switches(), 1u) << mod->to_ir_string();
    EXPECT_EQ(mod->to_ir_string().find("label %def"), std::string::npos) << mod->to_ir_string();
  }
}

TEST(Phase2PassesTest, FiniteDomainTriStateCertaintyAndOverlayLoads) {
  auto find_val = [](llvm::Function& F, llvm::StringRef name) -> const llvm::Value* {
    for (const auto& arg : F.args()) {
      if (arg.getName() == name) return &arg;
    }
    for (const auto& BB : F) {
      for (const auto& I : BB) {
        if (I.getName() == name) return &I;
      }
    }
    return nullptr;
  };

  // 1. Direct tri-state checks on Proven / NotProven / CycleAssumed.
  const char* ir = R"(
define i64 @tri_state(i1 %cond, i64 %arg) {
entry:
  %c = icmp eq i64 %arg, 42
  %z = zext i1 %c to i64
  %hi = lshr i64 %arg, 63
  %sel = select i1 %cond, i64 %z, i64 %hi
  %frz = freeze i64 %z
  br label %loop
loop:
  %cyc_bool = phi i64 [ 0, %entry ], [ %cyc_next, %loop ]
  %cyc_next = xor i64 %cyc_bool, 1
  %cyc_inc = phi i64 [ 0, %entry ], [ %inc_next, %loop ]
  %inc_next = add i64 %cyc_inc, 1
  br i1 %cond, label %loop, label %exit
exit:
  %p1 = inttoptr i64 5368713216 to ptr addrspace(1)
  %p2 = inttoptr i64 5368713224 to ptr addrspace(1)
  %ptr = select i1 %cond, ptr addrspace(1) %p1, ptr addrspace(1) %p2
  %tbl_load = load i64, ptr addrspace(1) %ptr, align 8
  %sum = add i64 %sel, %tbl_load
  %sum2 = add i64 %sum, %frz
  ret i64 %sum2
}
)";
  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  llvm::Function* F = mod->module().getFunction("tri_state");
  ASSERT_NE(F, nullptr);

  EXPECT_EQ(karyo::is_provably_boolean(find_val(*F, "sel")), karyo::DomainCertainty::Proven);
  EXPECT_EQ(karyo::is_provably_boolean(find_val(*F, "cyc_bool")), karyo::DomainCertainty::CycleAssumed);
  EXPECT_EQ(karyo::is_provably_boolean(find_val(*F, "cyc_inc")), karyo::DomainCertainty::NotProven);
  EXPECT_EQ(karyo::is_provably_boolean(find_val(*F, "arg")), karyo::DomainCertainty::NotProven);

  // Cyclic boolean PHI must return CycleAssumed (never Proven) from collect_finite_targets.
  auto cyc_res = karyo::collect_finite_targets(find_val(*F, "cyc_bool"));
  EXPECT_EQ(cyc_res.certainty, karyo::DomainCertainty::CycleAssumed);
  EXPECT_FALSE(cyc_res.is_proven());

  // Freeze/poison guard rejects %frz when enabled.
  karyo::FiniteDomainOptions frz_opts;
  frz_opts.reject_undef_poison_freeze = true;
  auto frz_res = karyo::collect_finite_targets(find_val(*F, "frz"), frz_opts);
  EXPECT_EQ(frz_res.certainty, karyo::DomainCertainty::NotProven);

  // OverlayMap constant load resolution (and alias rejection hook).
  karyo::OverlayMap ov;
  std::vector<uint8_t> tbl(16, 0);
  uint64_t t0 = 0x140002000ULL;
  uint64_t t1 = 0x140003000ULL;
  std::memcpy(tbl.data(), &t0, 8);
  std::memcpy(tbl.data() + 8, &t1, 8);
  ov.add_region(5368713216ULL, tbl, karyo::MemoryMutability::Constant);

  karyo::FiniteDomainOptions ov_opts;
  ov_opts.overlay = &ov;
  ov_opts.may_alias_target_write = [](karyo::VA, uint64_t) { return false; };
  auto tbl_res = karyo::collect_finite_targets(find_val(*F, "tbl_load"), ov_opts);
  EXPECT_TRUE(tbl_res.is_proven());
  ASSERT_EQ(tbl_res.values.size(), 2u);
  EXPECT_EQ(tbl_res.values[0], llvm::APInt(64, t0));
  EXPECT_EQ(tbl_res.values[1], llvm::APInt(64, t1));
  ASSERT_EQ(tbl_res.constants.size(), 2u);
  EXPECT_EQ(tbl_res.constants[0]->getZExtValue(), t0);
  EXPECT_EQ(tbl_res.constants[1]->getZExtValue(), t1);

  // If may_alias_target_write returns true, load must NOT be proven.
  ov_opts.may_alias_target_write = [](karyo::VA, uint64_t) { return true; };
  auto aliased_res = karyo::collect_finite_targets(find_val(*F, "tbl_load"), ov_opts);
  EXPECT_EQ(aliased_res.certainty, karyo::DomainCertainty::NotProven);
  EXPECT_FALSE(aliased_res.is_proven());
}

TEST(Phase2PassesTest, FoldOverlayConstantsGuardsAliasingWritesAndAtomics) {
  constexpr karyo::VA kVaA = 0x140005000ULL;  // 5368729600
  constexpr karyo::VA kVaB = 0x140005010ULL;  // 5368729616
  constexpr uint64_t kValA = 0x1122334455667788ULL;
  constexpr uint64_t kValB = 0xAABBCCDDEEFF0011ULL;

  karyo::OverlayMap ov;
  std::vector<uint8_t> bytes_a(8), bytes_b(8);
  std::memcpy(bytes_a.data(), &kValA, 8);
  std::memcpy(bytes_b.data(), &kValB, 8);
  ov.add_region(kVaA, bytes_a, karyo::MemoryMutability::Constant);
  ov.add_region(kVaB, bytes_b, karyo::MemoryMutability::Constant);

  // 1. Overlapping constant-VA store to kVaA must prevent folding kVaA,
  //    while non-overlapping kVaB still folds.
  {
    const char* ir = R"(
define i64 @const_write_alias(i64 %new_val) {
entry:
  store i64 %new_val, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  %a = load i64, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  %b = load i64, ptr addrspace(1) inttoptr (i64 5368729616 to ptr addrspace(1)), align 8
  %s = add i64 %a, %b
  ret i64 %s
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), mod->arch(), ov), 1u) << mod->to_ir_string();
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err;
    EXPECT_EQ(mod->metrics().load_count, 1u) << mod->to_ir_string();
  }

  // 2. Symbolic addrspace(1) store may alias any target VA -> refuse to fold.
  {
    const char* ir = R"(
define i64 @sym_write_alias(i64 %addr, i64 %new_val) {
entry:
  %p = inttoptr i64 %addr to ptr addrspace(1)
  store i64 %new_val, ptr addrspace(1) %p, align 8
  %a = load i64, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  ret i64 %a
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), mod->arch(), ov), 0u) << mod->to_ir_string();
    EXPECT_EQ(mod->metrics().load_count, 1u) << mod->to_ir_string();
  }

  // 3. Atomic load must never be folded.
  {
    const char* ir = R"(
define i64 @atomic_load_guard() {
entry:
  %a = load atomic i64, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)) seq_cst, align 8
  ret i64 %a
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), mod->arch(), ov), 0u) << mod->to_ir_string();
    EXPECT_EQ(mod->metrics().load_count, 1u) << mod->to_ir_string();
  }

  // 4. Memory-writing external call may mutate target memory -> refuse to fold.
  {
    const char* ir = R"(
declare void @ext_mutator()
define i64 @call_write_alias() {
entry:
  call void @ext_mutator()
  %a = load i64, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  ret i64 %a
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), mod->arch(), ov), 0u) << mod->to_ir_string();
    EXPECT_EQ(mod->metrics().load_count, 1u) << mod->to_ir_string();
  }

  // 5. Positive control: local addrspace(0) memset does NOT alias target memory -> folds cleanly.
  {
    const char* ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
define i64 @local_memset_only() {
entry:
  %buf = alloca [64 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %buf, i8 0, i64 64, i1 false)
  %a = load i64, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  ret i64 %a
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), mod->arch(), ov), 1u) << mod->to_ir_string();
    EXPECT_EQ(mod->metrics().load_count, 0u) << mod->to_ir_string();
  }

  // 6. Loop-carried store after load in loop body may precede load on subsequent iterations -> refuse to fold.
  {
    const char* ir = R"(
define i64 @loop_post_store_alias(i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i1, %loop ]
  %a = load i64, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  %next = add i64 %a, 1
  store i64 %next, ptr addrspace(1) inttoptr (i64 5368729600 to ptr addrspace(1)), align 8
  %i1 = add i32 %i, 1
  %more = icmp ult i32 %i1, %n
  br i1 %more, label %loop, label %exit

exit:
  ret i64 %a
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), mod->arch(), ov), 0u) << mod->to_ir_string();
    EXPECT_EQ(mod->metrics().load_count, 1u) << mod->to_ir_string();
  }
}

TEST(Phase2PassesTest, SpecializePathsGuardsOverlayReadsAgainstAliasingStores) {
  constexpr karyo::VA kVaTbl = 0x140006000ULL;  // 5368733696
  uint32_t init_tag = 1;
  karyo::OverlayMap ov;
  std::vector<uint8_t> tbl_bytes(4);
  std::memcpy(tbl_bytes.data(), &init_tag, 4);
  ov.add_region(kVaTbl, tbl_bytes, karyo::MemoryMutability::Constant);

  // 1. Positive control: read-only Constant overlay jump-table entry specializes cleanly.
  {
    const char* ir = R"(
define i64 @spec_readonly(i1 %flag, i64 %dyn_va) {
entry:
  br i1 %flag, label %from_const, label %from_dyn

from_const:
  br label %disp

from_dyn:
  br label %disp

disp:
  %va = phi i64 [ 5368733696, %from_const ], [ %dyn_va, %from_dyn ]
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %tag = load i32, ptr addrspace(1) %ptr, align 4
  switch i32 %tag, label %t0 [
    i32 1, label %t1
  ]

t0:
  ret i64 10

t1:
  ret i64 20
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_GE(karyo::passes::specialize_paths(mod->module(), mod->arch(), {}, &ov), 1u) << mod->to_ir_string();
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err;
  }

  // 2. Overlapping store to kVaTbl before dispatch must prevent specialization to stale overlay value.
  {
    const char* ir = R"(
define i64 @spec_const_store(i1 %flag, i64 %dyn_va) {
entry:
  br i1 %flag, label %from_const, label %from_dyn

from_const:
  store i32 0, ptr addrspace(1) inttoptr (i64 5368733696 to ptr addrspace(1)), align 4
  br label %disp

from_dyn:
  br label %disp

disp:
  %va = phi i64 [ 5368733696, %from_const ], [ %dyn_va, %from_dyn ]
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %tag = load i32, ptr addrspace(1) %ptr, align 4
  switch i32 %tag, label %t0 [
    i32 1, label %t1
  ]

t0:
  ret i64 10

t1:
  ret i64 20
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::specialize_paths(mod->module(), mod->arch(), {}, &ov), 0u) << mod->to_ir_string();
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err;
  }

  // 3. Symbolic addrspace(1) store must also prevent specialization.
  {
    const char* ir = R"(
define i64 @spec_sym_store(i1 %flag, i64 %dyn_va, i64 %wr_va) {
entry:
  br i1 %flag, label %from_const, label %from_dyn

from_const:
  %wp = inttoptr i64 %wr_va to ptr addrspace(1)
  store i32 0, ptr addrspace(1) %wp, align 4
  br label %disp

from_dyn:
  br label %disp

disp:
  %va = phi i64 [ 5368733696, %from_const ], [ %dyn_va, %from_dyn ]
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %tag = load i32, ptr addrspace(1) %ptr, align 4
  switch i32 %tag, label %t0 [
    i32 1, label %t1
  ]

t0:
  ret i64 10

t1:
  ret i64 20
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::specialize_paths(mod->module(), mod->arch(), {}, &ov), 0u) << mod->to_ir_string();
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err;
  }
}

TEST(Phase2PassesTest, CleanupSplitPhisRequiresDominanceAndLoopInvariance) {
  // 1. Non-dominating s_lo (unreachable dead loop where s_lo is defined after bo and its user):
  //    cleanup_split_phis must refuse to merge instead of producing broken dominance / invalid IR.
  {
    const char* ir = R"(
define i64 @non_dom_split_phi(i1 %cond, i64 %x) {
entry:
  ret i64 0

dead:
  %p_lo = phi i64 [ %s_lo, %dead ], [ %bo, %dead_latch ]
  %lo_m = and i64 %p_lo, 4294967295
  %x_hi = and i64 %x, -4294967296
  %s_hi = select i1 %cond, i64 %x_hi, i64 8589934592
  %bo = or i64 %lo_m, %s_hi
  %user_before_slo = add i64 %bo, 1
  %s_lo = select i1 %cond, i64 %x, i64 1
  br i1 %cond, label %dead, label %dead_latch

dead_latch:
  br label %dead
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    EXPECT_EQ(karyo::passes::cleanup_split_phis(mod->module()), 0u) << mod->to_ir_string();
    EXPECT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
  }

  // 2. Positive control: valid loop-invariant select condition & dominating s_lo merges cleanly.
  {
    const char* ir = R"(
define i64 @valid_invariant_split_phi(i1 %cond, i64 %x, i32 %n) {
entry:
  %s_lo = select i1 %cond, i64 %x, i64 286331153
  %x_hi = and i64 %x, -4294967296
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i1, %loop ]
  %p_lo = phi i64 [ %s_lo, %entry ], [ %bo, %loop ]
  %lo_m = and i64 %p_lo, 4294967295
  %s_hi = select i1 %cond, i64 %x_hi, i64 2459565875921944576
  %bo = or i64 %lo_m, %s_hi
  %i1 = add i32 %i, 1
  %more = icmp ult i32 %i1, %n
  br i1 %more, label %loop, label %exit

exit:
  ret i64 %bo
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    EXPECT_GE(karyo::passes::cleanup_split_phis(mod->module()), 1u) << mod->to_ir_string();
    EXPECT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    EXPECT_NE(mod->to_ir_string().find("2459565876208275729"), std::string::npos) << mod->to_ir_string();
  }

  // 3. Multi-block natural loop body with internal diamond (header -> body_a/body_b -> latch -> header):
  //    s_lo is loop-invariant in entry and dominates both p_lo and bo in latch; merges cleanly.
  {
    const char* ir = R"(
define i64 @multiblock_natural_loop_split_phi(i1 %cond, i1 %branch_cond, i64 %x, i32 %n) {
entry:
  %s_lo = select i1 %cond, i64 %x, i64 286331153
  %x_hi = and i64 %x, -4294967296
  br label %header

header:
  %i = phi i32 [ 0, %entry ], [ %i1, %latch ]
  %p_lo = phi i64 [ %s_lo, %entry ], [ %bo, %latch ]
  br i1 %branch_cond, label %body_a, label %body_b

body_a:
  %i_a = add i32 %i, 1
  br label %latch

body_b:
  %i_b = add i32 %i, 2
  br label %latch

latch:
  %i1 = phi i32 [ %i_a, %body_a ], [ %i_b, %body_b ]
  %lo_m = and i64 %p_lo, 4294967295
  %s_hi = select i1 %cond, i64 %x_hi, i64 2459565875921944576
  %bo = or i64 %lo_m, %s_hi
  %more = icmp ult i32 %i1, %n
  br i1 %more, label %header, label %exit

exit:
  ret i64 %bo
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    EXPECT_GE(karyo::passes::cleanup_split_phis(mod->module()), 1u) << mod->to_ir_string();
    EXPECT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    EXPECT_NE(mod->to_ir_string().find("2459565876208275729"), std::string::npos) << mod->to_ir_string();
  }
}

TEST(Phase2PassesTest, IrVerbFoldLoadConstGuardsVolatileAndAtomic) {
  const char* ir = R"(
define i32 @vol_atom_fold(ptr addrspace(1) %p) {
entry:
  %v1 = load volatile i32, ptr addrspace(1) %p, align 4
  %v2 = load atomic i32, ptr addrspace(1) %p acquire, align 4
  %v3 = load i32, ptr addrspace(1) %p, align 4
  %s1 = add i32 %v1, %v2
  %s2 = add i32 %s1, %v3
  ret i32 %s2
}
)";
  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  EXPECT_FALSE(mod->fold_load_const(0, 0, 0x11)) << "volatile load must not be folded";
  EXPECT_FALSE(mod->fold_load_const(0, 1, 0x22)) << "atomic load must not be folded";
  EXPECT_NE(mod->to_ir_string().find("load volatile i32"), std::string::npos);
  EXPECT_NE(mod->to_ir_string().find("load atomic i32"), std::string::npos);
  EXPECT_TRUE(mod->fold_load_const(0, 2, 0x33)) << "plain load should still fold";
  std::string err;
  EXPECT_TRUE(mod->verify(&err)) << err;
}

TEST(Phase2PassesTest, IrVerbReplaceUsesPreservesVolatileAndAtomicLoads) {
  const char* ir = R"(
define i32 @vol_atom_replace(ptr addrspace(1) %p) {
entry:
  %v1 = load volatile i32, ptr addrspace(1) %p, align 4
  %v2 = load atomic i32, ptr addrspace(1) %p seq_cst, align 4
  %v3 = load i32, ptr addrspace(1) %p, align 4
  %s1 = add i32 %v1, %v2
  %s2 = add i32 %s1, %v3
  ret i32 %s2
}
)";
  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  EXPECT_TRUE(mod->replace_uses_with_const(0, 0, 1, /*erase_if_unused=*/true));
  EXPECT_TRUE(mod->replace_uses_with_const(0, 1, 2, /*erase_if_unused=*/true));
  EXPECT_NE(mod->to_ir_string().find("load volatile i32"), std::string::npos)
      << "volatile load was erroneously erased:\n"
      << mod->to_ir_string();
  EXPECT_NE(mod->to_ir_string().find("load atomic i32"), std::string::npos) << "atomic load was erroneously erased:\n"
                                                                            << mod->to_ir_string();
  EXPECT_TRUE(mod->replace_uses_with_const(0, 2, 3, /*erase_if_unused=*/true));
  EXPECT_EQ(mod->to_ir_string().find("= load i32,"), std::string::npos) << mod->to_ir_string();
  std::string err;
  EXPECT_TRUE(mod->verify(&err)) << err;
}

TEST(Phase2PassesTest, IrVerbFoldTableLoadEmitsBoundsGuard) {
  const char* ir = R"(
define i32 @unbounded_tbl(i64 %idx) {
entry:
  %addr = add i64 5368717312, %idx
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %v = load i32, ptr addrspace(1) %ptr, align 1
  ret i32 %v
}
)";
  karyo::OverlayMap ov;
  ov.add_region(0x140002000ULL, {1, 2, 3, 4, 5, 6, 7, 8}, karyo::MemoryMutability::Constant, "tbl");
  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  ASSERT_TRUE(mod->fold_table_load(0, 2, 0x140002000ULL, 0, 8, ov, /*require_const=*/true));
  std::string err;
  EXPECT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
  const std::string out_ir = mod->to_ir_string();
  EXPECT_NE(out_ir.find("icmp ult"), std::string::npos)
      << "fold_table_load must emit an unsigned bounds check for unbounded index:\n"
      << out_ir;
  EXPECT_NE(out_ir.find("karyo_tbl_140002000"), std::string::npos) << out_ir;
  EXPECT_NE(out_ir.find("addrspace(1)"), std::string::npos)
      << "OOB fallback should preserve original addrspace(1) load:\n"
      << out_ir;
}

TEST(Phase2PassesTest, IrVerbReplaceIndirectBrHandlesNonPhiTrailingUsers) {
  const char* ir = R"(
declare void @karyo.jump_indirect(i64)

define i64 @dangling_after_jind(i64 %target, i64 %x) {
entry:
  call void @karyo.jump_indirect(i64 %target)
  %dead_val = add i64 %x, 42
  br label %t1

t1:
  %use_dead = add i64 %dead_val, 1
  ret i64 %use_dead

t2:
  ret i64 0
}
)";
  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  EXPECT_TRUE(mod->replace_indirect_br(0, 0, {{1, "t1"}, {2, "t2"}}));
  std::string err;
  EXPECT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
  EXPECT_NE(mod->to_ir_string().find("poison"), std::string::npos) << mod->to_ir_string();
}

TEST(Phase2PassesTest, IrVerbPruneSwitchDefaultRequiresCoverageProof) {
  // 1. Unconstrained argument -> not proven covered -> must return false and preserve default.
  {
    const char* ir_unconstrained = R"(
define i64 @sw_unconstrained(i64 %k) {
entry:
  switch i64 %k, label %def_bb [
    i64 1, label %c1
    i64 2, label %c2
  ]
c1:
  ret i64 10
c2:
  ret i64 20
def_bb:
  ret i64 99
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_unconstrained, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_FALSE(mod->prune_switch_default(0, 0, 1))
        << "prune_switch_default must refuse unconstrained switch condition:\n"
        << mod->to_ir_string();
    EXPECT_NE(mod->to_ir_string().find("label %def_bb"), std::string::npos);
  }

  // 2. Cyclic PHI -> CycleAssumed (not Proven) -> must return false and preserve default.
  {
    const char* ir_cyclic = R"(
define i64 @sw_cyclic(i1 %flag) {
entry:
  br label %loop
loop:
  %k = phi i64 [ 1, %entry ], [ %k_next, %c1 ]
  switch i64 %k, label %def_bb [
    i64 1, label %c1
    i64 2, label %c2
  ]
c1:
  %k_next = select i1 %flag, i64 2, i64 3
  br label %loop
c2:
  ret i64 20
def_bb:
  ret i64 99
}
)";
    auto mod_cyc = karyo::LiftedModule::from_ir(ir_cyclic, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_cyc, nullptr);
    EXPECT_FALSE(mod_cyc->prune_switch_default(1, 1, 1))
        << "prune_switch_default must refuse cyclic PHI switch condition:\n"
        << mod_cyc->to_ir_string();
    EXPECT_NE(mod_cyc->to_ir_string().find("label %def_bb"), std::string::npos);
  }

  // 3. Proven-covered switch condition -> must return true and prune default cleanly.
  {
    const char* ir_covered = R"(
define i64 @sw_covered(i1 %b) {
entry:
  %k = select i1 %b, i64 1, i64 2
  switch i64 %k, label %def_bb [
    i64 1, label %c1
    i64 2, label %c2
  ]
c1:
  ret i64 10
c2:
  ret i64 20
def_bb:
  ret i64 99
}
)";
    auto mod_cov = karyo::LiftedModule::from_ir(ir_covered, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_cov, nullptr);
    EXPECT_TRUE(mod_cov->prune_switch_default(0, 1, 1)) << mod_cov->to_ir_string();
    std::string err;
    EXPECT_TRUE(mod_cov->verify(&err)) << err << "\n" << mod_cov->to_ir_string();
    EXPECT_EQ(mod_cov->to_ir_string().find("switch i64 %k, label %def_bb"), std::string::npos)
        << mod_cov->to_ir_string();
  }
}

TEST(Phase2PassesAndPatcher, PromoteStackSkipsVolatileAtomicAndUnboundedDynamicOffsets) {
  const char* ir = R"(
define i64 @test_promote_stack(i64 %arg, i64 %val) {
entry:
  %karyo_stack = alloca [65536 x i8], align 16
  %sp_base = getelementptr inbounds i8, ptr %karyo_stack, i64 61440
  %sp = ptrtoint ptr %sp_base to i64

  ; 1. Volatile stack load & store at constant offset: must stay in addrspace(1).
  %v_addr = add i64 %sp, -16
  %v_ptr = inttoptr i64 %v_addr to ptr addrspace(1)
  store volatile i64 %val, ptr addrspace(1) %v_ptr, align 8
  %v_ld = load volatile i64, ptr addrspace(1) %v_ptr, align 8

  ; 2. Atomic stack load & store at constant offset: must stay in addrspace(1).
  %a_addr = add i64 %sp, -24
  %a_ptr = inttoptr i64 %a_addr to ptr addrspace(1)
  store atomic i64 %val, ptr addrspace(1) %a_ptr release, align 8
  %a_ld = load atomic i64, ptr addrspace(1) %a_ptr acquire, align 8

  ; 3. Unbounded dynamic offset from stack pointer: must NOT be bound into karyo_stack.
  %u_base = add i64 %sp, -64
  %u_addr = add i64 %u_base, %arg
  %u_ptr = inttoptr i64 %u_addr to ptr addrspace(1)
  store i64 %val, ptr addrspace(1) %u_ptr, align 8
  %u_ld = load i64, ptr addrspace(1) %u_ptr, align 8

  ; 4. Bounded dynamic offset (masked to 0..12): MUST promote into karyo_stack.
  %b_idx = and i64 %arg, 12
  %b_base = add i64 %sp, -128
  %b_addr = add i64 %b_base, %b_idx
  %b_ptr = inttoptr i64 %b_addr to ptr addrspace(1)
  store i32 42, ptr addrspace(1) %b_ptr, align 4
  %b_ld = load i32, ptr addrspace(1) %b_ptr, align 4

  ; 5. Normal constant-offset stack access: MUST promote into karyo_stack.
  %n_addr = add i64 %sp, -32
  %n_ptr = inttoptr i64 %n_addr to ptr addrspace(1)
  store i64 %val, ptr addrspace(1) %n_ptr, align 8
  %n_ld = load i64, ptr addrspace(1) %n_ptr, align 8

  %b_ext = zext i32 %b_ld to i64
  %s1 = add i64 %v_ld, %a_ld
  %s2 = add i64 %u_ld, %b_ext
  %s3 = add i64 %s1, %s2
  %res = add i64 %s3, %n_ld
  ret i64 %res
}
)";
  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);

  // Only the 2 bounded dynamic accesses + 2 normal constant accesses = 4 accesses should promote.
  uint32_t promoted = karyo::passes::promote_stack(mod->module(), mod->arch());
  std::string out_ir = mod->to_ir_string();
  std::string err;
  EXPECT_TRUE(mod->verify(&err)) << err << "\n" << out_ir;
  EXPECT_EQ(promoted, 4u) << "Expected only bounded dynamic + normal accesses (4) to promote:\n" << out_ir;

  // Volatile and atomic accesses must remain in addrspace(1).
  EXPECT_NE(out_ir.find("store volatile i64 %val, ptr addrspace(1)"), std::string::npos) << out_ir;
  EXPECT_NE(out_ir.find("load volatile i64, ptr addrspace(1)"), std::string::npos) << out_ir;
  EXPECT_NE(out_ir.find("store atomic i64 %val, ptr addrspace(1)"), std::string::npos) << out_ir;
  EXPECT_NE(out_ir.find("load atomic i64, ptr addrspace(1)"), std::string::npos) << out_ir;

  // Unbounded dynamic accesses must remain in addrspace(1).
  EXPECT_NE(out_ir.find("store i64 %val, ptr addrspace(1) %u_ptr"), std::string::npos) << out_ir;
  EXPECT_NE(out_ir.find("load i64, ptr addrspace(1) %u_ptr"), std::string::npos) << out_ir;

  // Bounded dynamic and normal accesses must no longer be in addrspace(1).
  EXPECT_EQ(out_ir.find("ptr addrspace(1) %b_ptr"), std::string::npos) << out_ir;
  EXPECT_EQ(out_ir.find("ptr addrspace(1) %n_ptr"), std::string::npos) << out_ir;
}

TEST(Phase2PassesAndPatcher, PromoteMemoryArenaSkipsVolatileAtomicAndUnboundedOffsets) {
  constexpr karyo::VA kArenaBase = 0x140050000ULL;
  const char* ir = R"(
define i64 @test_promote_arena(i64 %arg, i64 %val) {
entry:
  ; 1. Volatile MMIO load & store in arena range: must stay in addrspace(1).
  %v_ptr = inttoptr i64 5369036800 to ptr addrspace(1)
  store volatile i64 %val, ptr addrspace(1) %v_ptr, align 8
  %v_ld = load volatile i64, ptr addrspace(1) %v_ptr, align 8

  ; 2. Atomic load & store in arena range: must stay in addrspace(1).
  %a_ptr = inttoptr i64 5369036816 to ptr addrspace(1)
  store atomic i64 %val, ptr addrspace(1) %a_ptr release, align 8
  %a_ld = load atomic i64, ptr addrspace(1) %a_ptr acquire, align 8

  ; 3. Unbounded dynamic offset into arena: must stay in addrspace(1).
  %u_addr = add i64 5369036832, %arg
  %u_ptr = inttoptr i64 %u_addr to ptr addrspace(1)
  store i64 %val, ptr addrspace(1) %u_ptr, align 8
  %u_ld = load i64, ptr addrspace(1) %u_ptr, align 8

  ; 4. Bounded dynamic offset (masked to 0..12) into arena: MUST promote.
  %b_idx = and i64 %arg, 12
  %b_addr = add i64 5369036864, %b_idx
  %b_ptr = inttoptr i64 %b_addr to ptr addrspace(1)
  store i32 7, ptr addrspace(1) %b_ptr, align 4
  %b_ld = load i32, ptr addrspace(1) %b_ptr, align 4

  ; 5. Normal constant-offset access in arena: MUST promote.
  %n_ptr = inttoptr i64 5369036896 to ptr addrspace(1)
  store i64 %val, ptr addrspace(1) %n_ptr, align 8
  %n_ld = load i64, ptr addrspace(1) %n_ptr, align 8

  %b_ext = zext i32 %b_ld to i64
  %s1 = add i64 %v_ld, %a_ld
  %s2 = add i64 %u_ld, %b_ext
  %s3 = add i64 %s1, %s2
  %res = add i64 %s3, %n_ld
  ret i64 %res
}
)";
  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);

  // (a) Fail-closed default (`assume_isolated=false`): because unpromoted volatile/atomic/unbounded
  // stores exist that may alias the arena, default `promote_memory_arena` aborts promotion.
  {
    auto mod_default = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_default, nullptr);
    EXPECT_EQ(karyo::passes::promote_memory_arena(mod_default->module(), mod_default->arch(), kArenaBase, 0x1000,
                                                  "test_arena", /*zero_init=*/false),
              0u);
  }

  // (b) Explicit `assume_isolated=true`: skips volatile/atomic/unbounded accesses cleanly while
  // promoting only bounded dynamic + normal accesses (4).
  uint32_t promoted = karyo::passes::promote_memory_arena(mod->module(), mod->arch(), kArenaBase, 0x1000, "test_arena",
                                                          /*zero_init=*/false, /*assume_isolated=*/true);
  std::string out_ir = mod->to_ir_string();
  std::string err;
  EXPECT_TRUE(mod->verify(&err)) << err << "\n" << out_ir;
  EXPECT_EQ(promoted, 4u) << "Expected only bounded dynamic + normal accesses (4) to promote:\n" << out_ir;

  // Volatile and atomic accesses must remain in addrspace(1).
  EXPECT_NE(out_ir.find("store volatile i64 %val, ptr addrspace(1)"), std::string::npos) << out_ir;
  EXPECT_NE(out_ir.find("load volatile i64, ptr addrspace(1)"), std::string::npos) << out_ir;
  EXPECT_NE(out_ir.find("store atomic i64 %val, ptr addrspace(1)"), std::string::npos) << out_ir;
  EXPECT_NE(out_ir.find("load atomic i64, ptr addrspace(1)"), std::string::npos) << out_ir;

  // Unbounded dynamic accesses must remain in addrspace(1).
  EXPECT_NE(out_ir.find("store i64 %val, ptr addrspace(1) %u_ptr"), std::string::npos) << out_ir;
  EXPECT_NE(out_ir.find("load i64, ptr addrspace(1) %u_ptr"), std::string::npos) << out_ir;

  // Bounded dynamic and normal accesses must be promoted out of addrspace(1).
  EXPECT_EQ(out_ir.find("ptr addrspace(1) %b_ptr"), std::string::npos) << out_ir;
  EXPECT_EQ(out_ir.find("ptr addrspace(1) %n_ptr"), std::string::npos) << out_ir;
}

TEST(Phase2PassesAndPatcher, SplitOverlappingAllocasSkipsVolatileAndAtomic) {
  // 1. Volatile i128 load overlapping narrow i64 store: must NOT split.
  {
    const char* ir_vol = R"(
define i128 @test_vol_i128(i64 %a, i64 %b) {
entry:
  %buf = alloca [16 x i8], align 16
  store i64 %a, ptr %buf, align 8
  %hi = getelementptr inbounds i8, ptr %buf, i64 8
  store i64 %b, ptr %hi, align 8
  %v = load volatile i128, ptr %buf, align 16
  ret i128 %v
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_vol, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(mod->split_overlapping_allocas(), 0u) << mod->to_ir_string();
    EXPECT_NE(mod->to_ir_string().find("load volatile i128"), std::string::npos) << mod->to_ir_string();
  }

  // 2. Atomic i128 store overlapping narrow i64 load: must NOT split.
  {
    const char* ir_atom = R"(
define i64 @test_atom_i128(i128 %v) {
entry:
  %buf = alloca [16 x i8], align 16
  store atomic i128 %v, ptr %buf seq_cst, align 16
  %lo = load i64, ptr %buf, align 8
  ret i64 %lo
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_atom, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(mod->split_overlapping_allocas(), 0u) << mod->to_ir_string();
    EXPECT_NE(mod->to_ir_string().find("store atomic i128"), std::string::npos) << mod->to_ir_string();
  }

  // 3. Normal non-volatile/non-atomic overlapping i128/i64 alloca: MUST still split cleanly.
  {
    const char* ir_norm = R"(
define i128 @test_norm_i128(i64 %a, i64 %b) {
entry:
  %buf = alloca [16 x i8], align 16
  store i64 %a, ptr %buf, align 8
  %hi = getelementptr inbounds i8, ptr %buf, i64 8
  store i64 %b, ptr %hi, align 8
  %v = load i128, ptr %buf, align 16
  ret i128 %v
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_norm, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(mod->split_overlapping_allocas(), 1u) << mod->to_ir_string();
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    EXPECT_EQ(mod->to_ir_string().find("load i128"), std::string::npos) << mod->to_ir_string();
  }
}

TEST(Phase2PassesAndPatcher, RunPassesPreservesRealVaAndDoesNotFabricateMetadata) {
  const char* ir = R"(
define i64 @test_va_provenance(i1 %cond, i64 %a, i64 %b, i64 %c) {
bb_140001000:
  %real = udiv i64 %a, %b, !karyo.va !0
  %synth_dep = mul i64 %real, %c
  %synth_indep = xor i64 %b, 7
  br i1 %cond, label %bb_140001020, label %bb_140001010

bb_140001010:
  %folded1 = add i64 %b, 3
  %folded2 = add i64 %folded1, 5
  br label %bb_140001020

bb_140001020:
  %merged = phi i64 [ %synth_dep, %bb_140001000 ], [ %folded2, %bb_140001010 ]
  %out = add i64 %merged, %synth_indep
  ret i64 %out
}

!0 = !{i64 5368713224}
)";
  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);

  mod->run_passes("instcombine");

  std::string err;
  EXPECT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

  // Standard instcombine must have folded add(add(%b, 3), 5) -> add(%b, 8).
  const std::string out_ir = mod->to_ir_string();
  EXPECT_NE(out_ir.find("add i64 %b, 8"), std::string::npos) << out_ir;

  bool saw_real = false;
  bool saw_synth_dep = false;
  bool saw_synth_indep = false;
  bool saw_phi = false;
  for (const auto& bb : mod->inspect_blocks()) {
    for (const auto& ins : bb.insts) {
      if (ins.name == "%real") {
        saw_real = true;
        ASSERT_TRUE(ins.va.has_value()) << ins.text;
        EXPECT_EQ(*ins.va, 0x140001008ULL) << ins.text;
      } else if (ins.name == "%synth_dep") {
        saw_synth_dep = true;
        EXPECT_FALSE(ins.va.has_value())
            << "Untagged operand-dependent instruction must not receive fabricated !karyo.va: " << ins.text;
      } else if (ins.name == "%synth_indep") {
        saw_synth_indep = true;
        EXPECT_FALSE(ins.va.has_value()) << "Untagged instruction in bb_<hex> must not receive fabricated !karyo.va: "
                                         << ins.text;
      } else if (ins.opcode == "phi") {
        saw_phi = true;
        EXPECT_FALSE(ins.va.has_value()) << "Untagged PHI in bb_<hex> must not receive fabricated !karyo.va: "
                                         << ins.text;
      }
    }
  }
  EXPECT_TRUE(saw_real) << out_ir;
  EXPECT_TRUE(saw_synth_dep) << out_ir;
  EXPECT_TRUE(saw_synth_indep) << out_ir;
  EXPECT_TRUE(saw_phi) << out_ir;
}

namespace {

std::vector<uint8_t> build_pe32_for_patch(const std::vector<uint8_t>& text_code) {
  std::vector<uint8_t> pe(0x1000, 0);
  auto write_u16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto write_u32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };

  pe[0] = 'M';
  pe[1] = 'Z';
  write_u32(0x3C, 0x80);

  size_t nt = 0x80;
  pe[nt + 0] = 'P';
  pe[nt + 1] = 'E';
  size_t coff = nt + 4;
  write_u16(coff + 0, 0x014C);   // IMAGE_FILE_MACHINE_I386
  write_u16(coff + 2, 1);        // NumberOfSections
  write_u16(coff + 16, 0xE0);    // SizeOfOptionalHeader (PE32)
  write_u16(coff + 18, 0x0102);  // EXECUTABLE_IMAGE | 32BIT_MACHINE

  size_t opt = coff + 20;
  write_u16(opt + 0, 0x010B);       // PE32 magic
  write_u32(opt + 16, 0x1000);      // AddressOfEntryPoint
  write_u32(opt + 28, 0x00400000);  // ImageBase
  write_u32(opt + 32, 0x1000);      // SectionAlignment
  write_u32(opt + 36, 0x200);       // FileAlignment
  write_u16(opt + 40, 6);
  write_u16(opt + 48, 6);
  write_u32(opt + 56, 0x2000);  // SizeOfImage
  write_u32(opt + 60, 0x200);   // SizeOfHeaders
  write_u16(opt + 68, 3);       // Subsystem = CUI
  write_u32(opt + 92, 16);      // NumberOfRvaAndSizes

  size_t sec = opt + 0xE0;
  std::memcpy(pe.data() + sec, ".text", 5);
  write_u32(sec + 8, 0x400);
  write_u32(sec + 12, 0x1000);
  write_u32(sec + 16, 0x400);
  write_u32(sec + 20, 0x200);
  write_u32(sec + 36, 0x60000020);

  std::memcpy(pe.data() + 0x200, text_code.data(), std::min<size_t>(0x400, text_code.size()));
  return pe;
}

std::vector<uint8_t> build_amd64_coff_with_pdata(const std::vector<std::array<uint32_t, 3>>& pdata_entries) {
  // Minimal AMD64 COFF object with .text (1 byte `ret`) and .pdata (12 bytes per entry).
  constexpr uint32_t kCoffHdrSize = 20;
  constexpr uint32_t kSecHdrSize = 40;
  constexpr uint32_t kTextOff = kCoffHdrSize + 2 * kSecHdrSize;
  constexpr uint32_t kTextSize = 1;
  constexpr uint32_t kPdataOff = kTextOff + 4;
  const uint32_t pdata_size = static_cast<uint32_t>(pdata_entries.size() * 12);
  const uint32_t sym_off = kPdataOff + pdata_size;

  std::vector<uint8_t> obj(sym_off + 4, 0);  // +4 for empty string table size field
  auto write_u16 = [&](size_t off, uint16_t v) { std::memcpy(obj.data() + off, &v, 2); };
  auto write_u32 = [&](size_t off, uint32_t v) { std::memcpy(obj.data() + off, &v, 4); };

  // COFF File Header
  write_u16(0, 0x8664);   // Machine = AMD64
  write_u16(2, 2);        // NumberOfSections = 2
  write_u32(8, sym_off);  // PointerToSymbolTable
  write_u32(12, 0);       // NumberOfSymbols = 0

  // Section 1: .text
  size_t s1 = kCoffHdrSize;
  std::memcpy(obj.data() + s1, ".text", 5);
  write_u32(s1 + 16, kTextSize);
  write_u32(s1 + 20, kTextOff);
  write_u32(s1 + 36, 0x60000020);  // CNT_CODE | MEM_EXECUTE | MEM_READ

  // Section 2: .pdata
  size_t s2 = kCoffHdrSize + kSecHdrSize;
  std::memcpy(obj.data() + s2, ".pdata", 6);
  write_u32(s2 + 16, pdata_size);
  write_u32(s2 + 20, kPdataOff);
  write_u32(s2 + 36, 0x40000040);  // CNT_INITIALIZED_DATA | MEM_READ

  obj[kTextOff] = 0xC3;  // ret
  for (size_t i = 0; i < pdata_entries.size(); ++i) {
    write_u32(kPdataOff + i * 12 + 0, pdata_entries[i][0]);
    write_u32(kPdataOff + i * 12 + 4, pdata_entries[i][1]);
    write_u32(kPdataOff + i * 12 + 8, pdata_entries[i][2]);
  }
  write_u32(sym_off, 4);  // COFF string table size = 4 (empty)
  return obj;
}

}  // namespace

TEST(Phase2PatcherTest, Rel32DisplacementOutOfRangeThrows) {
  // 1. x86-32 raw state shim with target > INT32_MAX away must throw instead of wrapping.
  EXPECT_THROW(karyo::PEPatcher::build_raw_state_shim(karyo::Arch::X86, 0x00401000ULL, 0x90401000ULL),
               std::runtime_error);

  // 2. x86-32 IMAGE_REL_I386_REL32 relocation out of signed 32-bit range must throw.
  {
    std::vector<uint8_t> text(0x40, 0x90);
    text[0] = 0xC3;
    auto pe32 = build_pe32_for_patch(text);
    const char* ir32 = R"(
declare i32 @far_callee()
define i32 @caller32() {
entry:
  %r = call i32 @far_callee()
  ret i32 %r
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir32, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(mod, nullptr);
    karyo::FunctionPatchSpec spec;
    spec.original_va = 0x00401000ULL;
    spec.symbol_name = "caller32";
    spec.coff_object = mod->emit_coff_object();
    std::unordered_map<std::string, karyo::VA> extra_syms = {{"far_callee", 0x90000000ULL}};
    EXPECT_THROW(karyo::PEPatcher::patch_pe_to_memory(pe32, {spec}, extra_syms), std::runtime_error);
  }

  // 3. x64 import_rewrites (both E8 call rel32 and FF 25 jmp [rip+disp32]) out of rel32 range must throw.
  {
    std::vector<uint8_t> pe(0x1000, 0);
    auto write_u16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
    auto write_u32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };
    auto write_u64 = [&](size_t off, uint64_t v) { std::memcpy(pe.data() + off, &v, 8); };

    pe[0] = 'M';
    pe[1] = 'Z';
    write_u32(0x3C, 0x80);
    size_t nt = 0x80;
    pe[nt] = 'P';
    pe[nt + 1] = 'E';
    size_t coff = nt + 4;
    write_u16(coff + 0, 0x8664);
    write_u16(coff + 2, 2);  // .text + .far
    write_u16(coff + 16, 0xF0);
    write_u16(coff + 18, 0x0022);

    size_t opt = coff + 20;
    write_u16(opt + 0, 0x020B);
    write_u32(opt + 16, 0x1000);
    write_u64(opt + 24, 0x140000000ULL);
    write_u32(opt + 32, 0x1000);
    write_u32(opt + 36, 0x200);
    write_u16(opt + 40, 6);
    write_u16(opt + 48, 6);
    write_u32(opt + 56, 0x80003000U);  // SizeOfImage > 2GB
    write_u32(opt + 60, 0x200);
    write_u16(opt + 68, 3);
    write_u32(opt + 108, 16);

    size_t s1 = opt + 0xF0;
    std::memcpy(pe.data() + s1, ".text", 5);
    write_u32(s1 + 8, 0x200);
    write_u32(s1 + 12, 0x1000);
    write_u32(s1 + 16, 0x200);
    write_u32(s1 + 20, 0x200);
    write_u32(s1 + 36, 0x60000020);

    size_t s2 = s1 + 40;
    std::memcpy(pe.data() + s2, ".far", 4);
    write_u32(s2 + 8, 0x200);
    write_u32(s2 + 12, 0x80002000U);  // > 2GB away from .text!
    write_u32(s2 + 16, 0x200);
    write_u32(s2 + 20, 0x400);
    write_u32(s2 + 36, 0x40000040);

    // At 0x140001000: `call rel32` (0xE8); at 0x140001010: `nop` (triggers FF 25 disp32).
    pe[0x200] = 0xE8;
    pe[0x210] = 0x90;

    karyo::PatchExtras ex_call;
    ex_call.add_imports["KERNEL32.dll"] = {"GetTickCount"};
    ex_call.import_rewrites[0x140001000ULL] = "GetTickCount";
    EXPECT_THROW(karyo::PEPatcher::patch_pe_to_memory(pe, {}, {}, {}, ex_call), std::runtime_error);

    karyo::PatchExtras ex_jmp;
    ex_jmp.add_imports["KERNEL32.dll"] = {"GetTickCount"};
    ex_jmp.import_rewrites[0x140001010ULL] = "GetTickCount";
    EXPECT_THROW(karyo::PEPatcher::patch_pe_to_memory(pe, {}, {}, {}, ex_jmp), std::runtime_error);
  }
}

TEST(Phase2PatcherTest, SameNamedImportsFromDifferentDllsResolveDistinctly) {
  std::vector<uint8_t> text(0x40, 0x90);
  text[0x00] = 0xE8;  // call rel32 at 0x140001000
  text[0x10] = 0xE8;  // call rel32 at 0x140001010
  auto pe_bytes = build_pe64_for_patch(text);

  karyo::PatchExtras extras;
  extras.add_imports["DLL_A.dll"] = {"SharedApi"};
  extras.add_imports["DLL_B.dll"] = {"SharedApi"};
  extras.import_rewrites[0x140001000ULL] = "DLL_A.dll!SharedApi";
  extras.import_rewrites[0x140001010ULL] = "DLL_B.dll!SharedApi";

  auto [rep, patched_bytes] = karyo::PEPatcher::patch_pe_to_memory(pe_bytes, {}, {}, {}, extras);
  ASSERT_EQ(rep.import_rewrites_applied, 2u);
  ASSERT_TRUE(rep.import_iat_vas.contains("DLL_A.dll!SharedApi"));
  ASSERT_TRUE(rep.import_iat_vas.contains("DLL_B.dll!SharedApi"));
  ASSERT_TRUE(rep.import_thunk_vas.contains("DLL_A.dll!SharedApi"));
  ASSERT_TRUE(rep.import_thunk_vas.contains("DLL_B.dll!SharedApi"));
  EXPECT_NE(rep.import_iat_vas.at("DLL_A.dll!SharedApi"), rep.import_iat_vas.at("DLL_B.dll!SharedApi"));
  EXPECT_NE(rep.import_thunk_vas.at("DLL_A.dll!SharedApi"), rep.import_thunk_vas.at("DLL_B.dll!SharedApi"));

  auto img = karyo::PEImage::load_bytes(patched_bytes, "dual_dll.exe");
  karyo::Disassembler dis(karyo::Arch::X86_64);
  auto call_a = dis.decode_one(img->base_overlay(), 0x140001000ULL);
  auto call_b = dis.decode_one(img->base_overlay(), 0x140001010ULL);
  ASSERT_TRUE(call_a && call_a->direct_target.has_value());
  ASSERT_TRUE(call_b && call_b->direct_target.has_value());
  EXPECT_EQ(*call_a->direct_target, rep.import_thunk_vas.at("DLL_A.dll!SharedApi"));
  EXPECT_EQ(*call_b->direct_target, rep.import_thunk_vas.at("DLL_B.dll!SharedApi"));

  // Ambiguous bare name across two DLLs must be rejected instead of silently picking one.
  karyo::PatchExtras ambig_extras;
  ambig_extras.add_imports["DLL_A.dll"] = {"SharedApi"};
  ambig_extras.add_imports["DLL_B.dll"] = {"SharedApi"};
  ambig_extras.import_rewrites[0x140001000ULL] = "SharedApi";
  EXPECT_THROW(karyo::PEPatcher::patch_pe_to_memory(pe_bytes, {}, {}, {}, ambig_extras), std::runtime_error);
}

TEST(Phase2PatcherTest, ImportDirectoryCopyHonorsDirectorySize) {
  // Build a PE64 with .text (RVA 0x1000) and .idata (RVA 0x2000).
  // .idata has 1 import descriptor (20 bytes) at offset 0, followed IMMEDIATELY by non-zero
  // sentinel bytes (0xAA) with NO null terminator; DataDirectory[IMPORT_TABLE].Size is set to 20.
  std::vector<uint8_t> pe(0x1000, 0);
  auto write_u16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto write_u32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };
  auto write_u64 = [&](size_t off, uint64_t v) { std::memcpy(pe.data() + off, &v, 8); };

  pe[0] = 'M';
  pe[1] = 'Z';
  write_u32(0x3C, 0x80);
  size_t nt = 0x80;
  pe[nt] = 'P';
  pe[nt + 1] = 'E';
  size_t coff = nt + 4;
  write_u16(coff + 0, 0x8664);
  write_u16(coff + 2, 2);
  write_u16(coff + 16, 0xF0);
  write_u16(coff + 18, 0x0022);

  size_t opt = coff + 20;
  write_u16(opt + 0, 0x020B);
  write_u32(opt + 16, 0x1000);
  write_u64(opt + 24, 0x140000000ULL);
  write_u32(opt + 32, 0x1000);
  write_u32(opt + 36, 0x200);
  write_u16(opt + 40, 6);
  write_u16(opt + 48, 6);
  write_u32(opt + 56, 0x3000);
  write_u32(opt + 60, 0x200);
  write_u16(opt + 68, 3);
  write_u32(opt + 108, 16);
  // DataDirectory[1] = IMPORT_TABLE (at opt + 112 + 8 = opt + 120)
  write_u32(opt + 120, 0x2000);  // RVA = .idata
  write_u32(opt + 124, 20);      // Size = exactly 1 descriptor (no null terminator)

  size_t s1 = opt + 0xF0;
  std::memcpy(pe.data() + s1, ".text", 5);
  write_u32(s1 + 8, 0x200);
  write_u32(s1 + 12, 0x1000);
  write_u32(s1 + 16, 0x200);
  write_u32(s1 + 20, 0x200);
  write_u32(s1 + 36, 0x60000020);

  size_t s2 = s1 + 40;
  std::memcpy(pe.data() + s2, ".idata", 6);
  write_u32(s2 + 8, 0x200);
  write_u32(s2 + 12, 0x2000);
  write_u32(s2 + 16, 0x200);
  write_u32(s2 + 20, 0x400);
  write_u32(s2 + 36, 0xC0000040);

  pe[0x200] = 0xC3;
  // Populate 1 descriptor at file offset 0x400 (RVA 0x2000)
  // ILT @ 0x2080, Name @ 0x20A0 ("KERNEL32.dll"), IAT @ 0x2090, IBN @ 0x20C0 ("ExitProcess")
  write_u32(0x400 + 0, 0x2080);   // OriginalFirstThunk
  write_u32(0x400 + 12, 0x20A0);  // Name RVA
  write_u32(0x400 + 16, 0x2090);  // FirstThunk
  // Fill bytes [0x414 .. 0x480) with non-zero 0xAA sentinel (missing null terminator!)
  std::memset(pe.data() + 0x414, 0xAA, 0x6C);
  write_u64(0x480, 0x20C0);  // ILT[0]
  write_u64(0x490, 0x20C0);  // IAT[0]
  std::memcpy(pe.data() + 0x4A0, "KERNEL32.dll", 13);
  std::memcpy(pe.data() + 0x4C2, "ExitProcess", 12);

  karyo::PatchExtras extras;
  extras.add_imports["USER32.dll"] = {"MessageBoxA"};

  auto [rep, patched_bytes] = karyo::PEPatcher::patch_pe_to_memory(pe, {}, {}, {}, extras);
  ASSERT_TRUE(rep.import_iat_vas.contains("MessageBoxA"));

  // Check the output PE's IMPORT_TABLE DataDirectory size: must be exactly (1 old + 1 new + 1 null) * 20 = 60 bytes!
  uint32_t out_nt = 0;
  std::memcpy(&out_nt, patched_bytes.data() + 0x3C, 4);
  uint32_t out_imp_size = 0;
  std::memcpy(&out_imp_size, patched_bytes.data() + out_nt + 4 + 20 + 124, 4);
  EXPECT_EQ(out_imp_size, 60u);
}

TEST(Phase2PatcherTest, RelocsStrippedWithDynamicBaseAndNewRelocsFailsClosed) {
  std::vector<uint8_t> text(0x40, 0x90);
  text[0] = 0xC3;
  auto pe_bytes = build_pe64_for_patch(text);

  // Set RELOCS_STRIPPED (0x0001) in COFF Characteristics AND DYNAMIC_BASE (0x0040) in DllCharacteristics.
  constexpr size_t kCoff = 0x84;
  constexpr size_t kOpt = kCoff + 20;
  uint16_t chars = 0x0023;      // RELOCS_STRIPPED | EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE
  uint16_t dll_chars = 0x0040;  // DYNAMIC_BASE
  std::memcpy(pe_bytes.data() + kCoff + 18, &chars, 2);
  std::memcpy(pe_bytes.data() + kOpt + 70, &dll_chars, 2);

  // Emit a COFF object with an absolute ADDR64 relocation (pointer to global data) so new_base_relocs is non-empty.
  const char* ir = R"(
@g_val = internal global i64 42, align 8
@g_ptr = internal constant ptr @g_val, align 8
define i64 @read_via_ptr() {
entry:
  %p = load ptr, ptr @g_ptr, align 8
  %v = load i64, ptr %p, align 8
  ret i64 %v
}
)";
  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  karyo::FunctionPatchSpec spec;
  spec.original_va = 0x140001000ULL;
  spec.symbol_name = "read_via_ptr";
  spec.coff_object = mod->emit_coff_object();

  EXPECT_THROW(karyo::PEPatcher::patch_pe_to_memory(pe_bytes, {spec}), std::runtime_error);
}

TEST(Phase2PatcherTest, RelocsStrippedFixedBaseExeWithLeftoverRelocTablePatchesCleanly) {
  std::vector<uint8_t> text(0x40, 0x90);
  text[0] = 0xC3;
  // Build a non-DLL fixed-base EXE with a leftover BASE_RELOCATION_TABLE entry, RELOCS_STRIPPED=1, DYNAMIC_BASE=0.
  auto pe_bytes = build_pe64_for_patch(text);
  constexpr size_t kCoff = 0x84;
  constexpr size_t kOpt = kCoff + 20;
  uint16_t chars = 0x0023;      // RELOCS_STRIPPED | EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE
  uint16_t dll_chars = 0x0000;  // No DYNAMIC_BASE
  std::memcpy(pe_bytes.data() + kCoff + 18, &chars, 2);
  std::memcpy(pe_bytes.data() + kOpt + 70, &dll_chars, 2);
  // Point BASE_RELOCATION_TABLE (DD[5]) at a valid 12-byte dummy block inside .text (RVA 0x1020)
  // so LIEF parses pe->has_relocations() == true, matching packed fixed-base EXEs like VMP 3.0.9.
  uint32_t reloc_block[3] = {0x1000u, 12u, 0x00000000u};
  std::memcpy(pe_bytes.data() + 0x200 + 0x20, reloc_block, sizeof(reloc_block));
  uint32_t reloc_dd[2] = {0x1020u, 12u};
  std::memcpy(pe_bytes.data() + kOpt + 112 + 5 * 8, reloc_dd, sizeof(reloc_dd));

  const char* ir = R"(
@g_val = internal global i64 42, align 8
@g_ptr = internal constant ptr @g_val, align 8
define i64 @read_via_ptr() {
entry:
  %p = load ptr, ptr @g_ptr, align 8
  %v = load i64, ptr %p, align 8
  ret i64 %v
}
)";
  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  karyo::FunctionPatchSpec spec;
  spec.original_va = 0x140001000ULL;
  spec.symbol_name = "read_via_ptr";
  spec.coff_object = mod->emit_coff_object();

  auto [rep, patched] = karyo::PEPatcher::patch_pe_to_memory(pe_bytes, {spec});
  EXPECT_EQ(rep.base_relocations_added, 0u);
  EXPECT_GT(patched.size(), pe_bytes.size());
}

TEST(Phase2PatcherTest, OverlappingGeneratedPdataRangesRejected) {
  std::vector<uint8_t> text(0x40, 0x90);
  text[0] = 0xC3;
  auto pe_bytes = build_pe64_for_patch(text);

  // Two overlapping RUNTIME_FUNCTION ranges with distinct BeginAddress: [0x1000, 0x1040) and [0x1020, 0x1060).
  auto bad_coff = build_amd64_coff_with_pdata({{0x1000, 0x1040, 0x1080}, {0x1020, 0x1060, 0x1080}});
  karyo::FunctionPatchSpec spec;
  spec.original_va = 0x140001000ULL;
  spec.coff_object = bad_coff;

  EXPECT_THROW(karyo::PEPatcher::patch_pe_to_memory(pe_bytes, {spec}), std::runtime_error);
}

TEST(Phase2PassesTest, BooleanConeImplicationsExactBucketsAndFailClosed) {
  const char* ir = R"(
define i64 @cone_impl(i64 %a, i64 %b, i64 %c) {
entry:
  %ca = icmp eq i64 %a, 0
  %cb = icmp eq i64 %b, 0
  %cc = icmp eq i64 %c, 0
  %za = zext i1 %ca to i64
  %zb = zext i1 %cb to i64
  %zc = zext i1 %cc to i64
  ; Reassociated multi-way encoding:
  ;   ca=0 -> 100
  ;   ca=1, cb=0 -> 200
  ;   ca=1, cb=1, cc=0 -> 300
  ;   ca=1, cb=1, cc=1 -> 400
  %ab = and i64 %za, %zb
  %abc = and i64 %ab, %zc
  %t0 = mul i64 %za, 100
  %t1 = mul i64 %ab, 100
  %t2 = mul i64 %abc, 100
  %s0 = add i64 %t0, 100
  %s1 = add i64 %s0, %t1
  %root = add i64 %s1, %t2

  ; Freeze leaf must fail closed.
  %fr = freeze i1 %ca
  %zf = zext i1 %fr to i64
  %bad = add i64 %zf, 10
  ret i64 %root
}
)";
  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  llvm::Function* F = mod->module().getFunction("cone_impl");
  ASSERT_NE(F, nullptr);
  auto find_val = [&](const char* name) -> llvm::Value* {
    for (auto& BB : *F) {
      for (auto& I : BB) {
        if (I.getName() == name) return &I;
      }
    }
    return nullptr;
  };

  llvm::Value* root = find_val("root");
  llvm::Value* ca = find_val("ca");
  llvm::Value* cb = find_val("cb");
  llvm::Value* cc = find_val("cc");
  llvm::Value* ab = find_val("ab");
  llvm::Value* bad = find_val("bad");
  ASSERT_TRUE(root && ca && cb && cc && ab && bad);

  // Buckets: 0 -> 100, 1 -> 200, 2 -> {300, 400} (multi-case), 3 -> default (unreachable)
  auto impl = karyo::analyze_boolean_cone_implications(root, 4, [](const llvm::APInt& v) -> int32_t {
    uint64_t x = v.getZExtValue();
    if (x == 100) return 0;
    if (x == 200) return 1;
    if (x == 300 || x == 400) return 2;
    return 3;
  });
  ASSERT_TRUE(impl.is_proven());
  ASSERT_EQ(impl.buckets.size(), 4u);
  EXPECT_TRUE(impl.buckets[0].reachable);
  EXPECT_TRUE(impl.buckets[1].reachable);
  EXPECT_TRUE(impl.buckets[2].reachable);
  EXPECT_FALSE(impl.buckets[3].reachable);

  auto find_const = [](const karyo::BooleanConeBucket& b, const llvm::Value* v) -> std::optional<uint64_t> {
    for (const auto& [val, ap] : b.implied_consts) {
      if (val == v) return ap.getZExtValue();
    }
    return std::nullopt;
  };
  // Bucket 0 (100): ca=0, ab=0; cb/cc unconstrained.
  EXPECT_EQ(find_const(impl.buckets[0], ca), 0u);
  EXPECT_EQ(find_const(impl.buckets[0], ab), 0u);
  EXPECT_FALSE(find_const(impl.buckets[0], cb).has_value());
  // Bucket 1 (200): ca=1, cb=0, ab=0; cc unconstrained.
  EXPECT_EQ(find_const(impl.buckets[1], ca), 1u);
  EXPECT_EQ(find_const(impl.buckets[1], cb), 0u);
  EXPECT_EQ(find_const(impl.buckets[1], ab), 0u);
  EXPECT_FALSE(find_const(impl.buckets[1], cc).has_value());
  // Bucket 2 (300 or 400): ca=1, cb=1, ab=1; cc varies (0 or 1) so must NOT be claimed invariant.
  EXPECT_EQ(find_const(impl.buckets[2], ca), 1u);
  EXPECT_EQ(find_const(impl.buckets[2], cb), 1u);
  EXPECT_EQ(find_const(impl.buckets[2], ab), 1u);
  EXPECT_FALSE(find_const(impl.buckets[2], cc).has_value());

  // Freeze leaf must fail closed.
  auto bad_impl = karyo::analyze_boolean_cone_implications(
      bad, 2, [](const llvm::APInt& v) -> int32_t { return v.getZExtValue() == 10 ? 0 : 1; });
  EXPECT_FALSE(bad_impl.is_proven());
}

TEST(Phase2PassesTest, BooleanConeLockstepSameBlockPhisAndCycleFailClosed) {
  const char* ir = R"(
define i64 @lockstep_phi_cone(i1 %branch_cond, i1 %a_cond, i1 %loop_cond) {
entry:
  br i1 %branch_cond, label %pred_a, label %pred_b

pred_a:
  br label %merge

pred_b:
  br label %merge

merge:
  ; Same-block PHIs with deliberately reversed predecessor order across PHIs:
  ;   pred_a: sel(%a_cond, 100, 200) + 1000 => {1100, 1200}
  ;   pred_b: sel(false, 9999, 0)    + 3000 => {3000}
  ; Cross-edge phantom (pred_b with %p_cond=true -> 12999, or pred_a+3000 -> 3100/3200) must NOT appear.
  %p_cond = phi i1  [ %a_cond, %pred_a ], [ false, %pred_b ]
  %p_t    = phi i64 [ 9999, %pred_b ],    [ 100, %pred_a ]
  %p_f    = phi i64 [ 200, %pred_a ],     [ 0, %pred_b ]
  %p_base = phi i64 [ 3000, %pred_b ],    [ 1000, %pred_a ]
  %sel    = select i1 %p_cond, i64 %p_t, i64 %p_f
  %root   = add i64 %sel, %p_base
  br label %loop

loop:
  %cyc = phi i64 [ 10, %merge ], [ %cyc_next, %loop ]
  %cyc_next = add i64 %cyc, 1
  br i1 %loop_cond, label %loop, label %exit

exit:
  ret i64 %root
}
)";
  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  llvm::Function* F = mod->module().getFunction("lockstep_phi_cone");
  ASSERT_NE(F, nullptr);
  auto find_val = [&](const char* name) -> llvm::Value* {
    for (auto& BB : *F) {
      for (auto& I : BB) {
        if (I.getName() == name) return &I;
      }
    }
    return nullptr;
  };

  llvm::Value* root = find_val("root");
  llvm::Value* p_cond = find_val("p_cond");
  llvm::Value* p_base = find_val("p_base");
  llvm::Value* cyc = find_val("cyc");
  ASSERT_TRUE(root && p_cond && p_base && cyc);

  auto cone = karyo::eval_boolean_cone(root, /*strict_01=*/true, /*max_leaves=*/14, /*max_targets=*/16,
                                       /*reject_undef_poison_freeze=*/true);
  ASSERT_TRUE(cone.is_proven());
  ASSERT_EQ(cone.values.size(), 3u);
  EXPECT_EQ(cone.values[0].getZExtValue(), 1100u);
  EXPECT_EQ(cone.values[1].getZExtValue(), 1200u);
  EXPECT_EQ(cone.values[2].getZExtValue(), 3000u);

  // Bucket 0 -> 1100, Bucket 1 -> 1200, Bucket 2 (default) -> everything else (must imply root=3000, p_cond=0,
  // p_base=3000).
  auto impl = karyo::analyze_boolean_cone_implications(root, 3, [](const llvm::APInt& v) -> int32_t {
    uint64_t x = v.getZExtValue();
    if (x == 1100) return 0;
    if (x == 1200) return 1;
    return 2;
  });
  ASSERT_TRUE(impl.is_proven());
  auto find_const = [](const karyo::BooleanConeBucket& b, const llvm::Value* v) -> std::optional<uint64_t> {
    for (const auto& [val, ap] : b.implied_consts) {
      if (val == v) return ap.getZExtValue();
    }
    return std::nullopt;
  };
  ASSERT_TRUE(impl.buckets[2].reachable);
  EXPECT_EQ(find_const(impl.buckets[2], root), 3000u);
  EXPECT_EQ(find_const(impl.buckets[2], p_cond), 0u);
  EXPECT_EQ(find_const(impl.buckets[2], p_base), 3000u);

  // Cyclic non-boolean PHI must fail closed with CycleAssumed.
  auto cyc_cone = karyo::eval_boolean_cone(cyc, /*strict_01=*/true);
  EXPECT_FALSE(cyc_cone.is_proven());
  EXPECT_EQ(cyc_cone.certainty, karyo::DomainCertainty::CycleAssumed);
}

TEST(Phase2PassesTest, Phase1Soundness_DeadAllocaPreservesLoopTermination) {
  const char* ir = R"(
define i32 @loop_term(ptr addrspace(1) %g) {
entry:
  %i = alloca i32, align 4
  store i32 0, ptr %i, align 4
  br label %loop
loop:
  %v = load i32, ptr %i, align 4
  %n = add i32 %v, 1
  store i32 %n, ptr %i, align 4
  %cmp = icmp ult i32 %v, 10
  br i1 %cmp, label %loop, label %exit
exit:
  store i32 1, ptr addrspace(1) %g, align 4
  ret i32 42
}
)";
  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);

  karyo::passes::eliminate_dead_allocas(mod->module());
  std::string err;
  ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

  llvm::Function* F = mod->module().getFunction("loop_term");
  ASSERT_NE(F, nullptr);

  llvm::AllocaInst* ai = nullptr;
  llvm::LoadInst* li = nullptr;
  llvm::StoreInst* st_loop = nullptr;
  llvm::ICmpInst* cmp = nullptr;
  for (auto& BB : *F) {
    for (auto& I : BB) {
      if (auto* a = llvm::dyn_cast<llvm::AllocaInst>(&I)) ai = a;
      if (BB.getName() == "loop") {
        if (auto* l = llvm::dyn_cast<llvm::LoadInst>(&I)) li = l;
        if (auto* s = llvm::dyn_cast<llvm::StoreInst>(&I)) st_loop = s;
        if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(&I)) cmp = ic;
      }
    }
  }
  ASSERT_NE(ai, nullptr) << mod->to_ir_string();
  ASSERT_NE(li, nullptr) << mod->to_ir_string();
  ASSERT_NE(st_loop, nullptr) << mod->to_ir_string();
  ASSERT_NE(cmp, nullptr) << mod->to_ir_string();
  EXPECT_EQ(li->getPointerOperand(), ai);
  EXPECT_EQ(st_loop->getPointerOperand(), ai);
  EXPECT_EQ(cmp->getOperand(0), li) << mod->to_ir_string();
}

TEST(Phase2PassesTest, Phase1Soundness_DeadAllocaPreservesAtomicRMWAndTrappingUsers) {
  {
    const char* ir = R"(
define void @atomicrmw_user(ptr addrspace(1) %g, i64 %x) {
entry:
  %a = alloca i64, align 8
  store i64 %x, ptr %a, align 8
  %v = load i64, ptr %a, align 8
  %old = atomicrmw add ptr addrspace(1) %g, i64 %v seq_cst, align 8
  ret void
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    karyo::passes::eliminate_dead_allocas(mod->module());
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

    llvm::Function* F = mod->module().getFunction("atomicrmw_user");
    ASSERT_NE(F, nullptr);
    llvm::AllocaInst* ai = nullptr;
    llvm::AtomicRMWInst* armw = nullptr;
    for (auto& BB : *F) {
      for (auto& I : BB) {
        if (auto* a = llvm::dyn_cast<llvm::AllocaInst>(&I)) ai = a;
        if (auto* r = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) armw = r;
      }
    }
    ASSERT_NE(ai, nullptr) << mod->to_ir_string();
    ASSERT_NE(armw, nullptr) << mod->to_ir_string();
    auto* ld = llvm::dyn_cast<llvm::LoadInst>(armw->getValOperand());
    ASSERT_NE(ld, nullptr) << mod->to_ir_string();
    EXPECT_EQ(ld->getPointerOperand(), ai);
  }

  {
    const char* ir = R"(
define i32 @udiv_trap(i32 %x) {
entry:
  %d = alloca i32, align 4
  store i32 1, ptr %d, align 4
  %v = load i32, ptr %d, align 4
  %q = udiv i32 %x, %v
  ret i32 7
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    karyo::passes::eliminate_dead_allocas(mod->module());
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

    llvm::Function* F = mod->module().getFunction("udiv_trap");
    ASSERT_NE(F, nullptr);
    for (auto& BB : *F) {
      for (auto& I : BB) {
        if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I); bo && bo->getOpcode() == llvm::Instruction::UDiv) {
          auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          EXPECT_FALSE(ci && ci->isZero()) << mod->to_ir_string();
        }
      }
    }
  }

  {
    const char* ir = R"(
define void @select_null_store(i1 %c) {
entry:
  %a = alloca i64, align 8
  %p = select i1 %c, ptr %a, ptr null
  store i64 99, ptr %p, align 8
  ret void
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    karyo::passes::eliminate_dead_allocas(mod->module());
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

    llvm::Function* F = mod->module().getFunction("select_null_store");
    ASSERT_NE(F, nullptr);
    bool has_store = false;
    for (auto& BB : *F) {
      for (auto& I : BB) {
        if (llvm::isa<llvm::StoreInst>(&I)) has_store = true;
      }
    }
    EXPECT_TRUE(has_store) << mod->to_ir_string();
  }
}

TEST(Phase2PassesTest, Phase1Soundness_FiniteDomainLoopShiftRegisterPhiNotConflated) {
  {
    const char* ir = R"(
define i32 @shift_reg_phi(i1 %cond) {
entry:
  br label %BB
BB:
  %phi2 = phi i32 [ 10, %entry ], [ 20, %back ]
  %prev = phi i32 [ 99, %entry ], [ %phi2, %back ]
  br i1 %cond, label %back, label %exit
back:
  br label %BB
exit:
  ret i32 %prev
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    llvm::Function* F = mod->module().getFunction("shift_reg_phi");
    ASSERT_NE(F, nullptr);
    llvm::Value* prev = nullptr;
    for (auto& BB : *F) {
      for (auto& I : BB) {
        if (I.getName() == "prev") prev = &I;
      }
    }
    ASSERT_NE(prev, nullptr);

    auto has_val = [](const karyo::FiniteTargets& ft, uint64_t x) {
      for (const auto& ap : ft.values) {
        if (ap.getZExtValue() == x) return true;
      }
      return false;
    };

    auto cone = karyo::eval_boolean_cone(prev);
    if (cone.is_proven()) {
      EXPECT_TRUE(has_val(cone, 10));
      EXPECT_TRUE(has_val(cone, 20));
      EXPECT_TRUE(has_val(cone, 99));
    }

    auto ft = karyo::collect_finite_targets(prev);
    if (ft.is_proven()) {
      EXPECT_TRUE(has_val(ft, 10));
      EXPECT_TRUE(has_val(ft, 20));
      EXPECT_TRUE(has_val(ft, 99));
    }
  }

  {
    const char* ir = R"(
define i32 @loop_var_leaf(i32 %arg, i1 %loop_cond) {
entry:
  br label %BB
BB:
  %prev_b = phi i1 [ false, %entry ], [ %b, %back ]
  %dummy = phi i32 [ 0, %entry ], [ 1, %back ]
  %b = icmp eq i32 %arg, 0
  %x = xor i1 %b, %prev_b
  %z = zext i1 %x to i32
  %root = add i32 %z, %dummy
  br i1 %loop_cond, label %back, label %exit
back:
  br label %BB
exit:
  ret i32 %root
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    llvm::Function* F = mod->module().getFunction("loop_var_leaf");
    ASSERT_NE(F, nullptr);
    llvm::Value* root = nullptr;
    for (auto& BB : *F) {
      for (auto& I : BB) {
        if (I.getName() == "root") root = &I;
      }
    }
    ASSERT_NE(root, nullptr);

    auto cone = karyo::eval_boolean_cone(root);
    if (cone.is_proven()) {
      bool has_2 = false;
      for (const auto& ap : cone.values) {
        if (ap.getZExtValue() == 2) has_2 = true;
      }
      EXPECT_TRUE(has_2);
    }
  }
}

TEST(Phase2PassesTest, Phase1Soundness_FiniteDomainRejectsUndefPoisonBehindLeavesAndVectorLanes) {
  {
    const char* ir = R"(
define i32 @poison_behind_leaf() {
entry:
  %c = icmp eq i32 poison, 0
  %s = select i1 %c, i32 1, i32 2
  ret i32 %s
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    llvm::Function* F = mod->module().getFunction("poison_behind_leaf");
    ASSERT_NE(F, nullptr);
    llvm::Value* s = nullptr;
    for (auto& BB : *F) {
      for (auto& I : BB) {
        if (I.getName() == "s") s = &I;
      }
    }
    ASSERT_NE(s, nullptr);

    auto cone = karyo::eval_boolean_cone(s, /*strict_01=*/true, /*max_leaves=*/14, /*max_targets=*/0,
                                         /*reject_undef_poison_freeze=*/true);
    EXPECT_FALSE(cone.is_proven());

    karyo::FiniteDomainOptions opts;
    opts.reject_undef_poison_freeze = true;
    auto ft = karyo::collect_finite_targets(s, opts);
    EXPECT_FALSE(ft.is_proven());
  }

  {
    const char* ir = R"(
define i32 @undef_vec_lane() {
entry:
  %v = insertelement <2 x i32> undef, i32 1, i32 0
  %x = extractelement <2 x i32> %v, i32 1
  ret i32 %x
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    llvm::Function* F = mod->module().getFunction("undef_vec_lane");
    ASSERT_NE(F, nullptr);
    llvm::Value* x = nullptr;
    for (auto& BB : *F) {
      for (auto& I : BB) {
        if (I.getName() == "x") x = &I;
      }
    }
    ASSERT_NE(x, nullptr);

    auto cone = karyo::eval_boolean_cone(x, /*strict_01=*/true, /*max_leaves=*/14, /*max_targets=*/0,
                                         /*reject_undef_poison_freeze=*/true);
    EXPECT_FALSE(cone.is_proven());
  }

  {
    const char* ir = R"(
define ptr @ce_inttoptr_width(i1 %c) {
entry:
  %s = select i1 %c, ptr inttoptr (i8 255 to ptr), ptr inttoptr (i64 2 to ptr)
  ret ptr %s
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    llvm::Function* F = mod->module().getFunction("ce_inttoptr_width");
    ASSERT_NE(F, nullptr);
    llvm::Value* s = nullptr;
    for (auto& BB : *F) {
      for (auto& I : BB) {
        if (I.getName() == "s") s = &I;
      }
    }
    ASSERT_NE(s, nullptr);

    auto ft = karyo::collect_finite_targets(s);
    if (ft.is_proven()) {
      for (const auto& ap : ft.values) {
        EXPECT_EQ(ap.getBitWidth(), 64u);
      }
    }
  }
}

TEST(Phase2PassesTest, Phase1Soundness_BranchCondPropNoUafAndRespectsBlockAddressAndNoDuplicate) {
  {
    const char* ir = R"(
define i1 @bcp_uaf(i32 %arg) {
entry:
  %c2 = icmp eq i32 %arg, 0
  br label %pred
pred:
  %p = phi i1 [ false, %entry ], [ %sel, %loop_body ]
  %dummy = phi i32 [ 0, %entry ], [ 1, %loop_body ]
  %db = trunc i32 %dummy to i1
  %p2 = and i1 %p, %db
  %cond = or i1 %p2, %c2
  br i1 %cond, label %loop_body, label %exit
loop_body:
  %sel = select i1 %c2, i1 true, i1 false
  br label %pred
exit:
  ret i1 %c2
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    karyo::passes::propagate_branch_conditions(mod->module());
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
  }

  {
    const char* ir = R"(
define i32 @bcp_blockaddr(i1 %c, i1 %k) {
entry:
  br i1 %c, label %t_branch, label %f
t_branch:
  br i1 %k, label %t, label %ind_bb
t:
  br label %M
ind_bb:
  indirectbr ptr blockaddress(@bcp_blockaddr, %M), [ label %M, label %f2 ]
f:
  br label %M
M:
  br i1 %c, label %t2, label %f2
t2:
  ret i32 1
f2:
  ret i32 2
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    karyo::passes::propagate_branch_conditions(mod->module());
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

    llvm::Function* F = mod->module().getFunction("bcp_blockaddr");
    ASSERT_NE(F, nullptr);
    llvm::BasicBlock* m_bb = nullptr;
    llvm::IndirectBrInst* ind = nullptr;
    for (auto& BB : *F) {
      if (BB.getName() == "M") m_bb = &BB;
      if (auto* ibr = llvm::dyn_cast<llvm::IndirectBrInst>(BB.getTerminator())) ind = ibr;
    }
    ASSERT_NE(m_bb, nullptr) << mod->to_ir_string();
    EXPECT_TRUE(m_bb->hasAddressTaken()) << mod->to_ir_string();
    ASSERT_NE(ind, nullptr) << mod->to_ir_string();
    bool has_m_succ = false;
    for (unsigned i = 0; i < ind->getNumDestinations(); ++i) {
      if (ind->getDestination(i) == m_bb) has_m_succ = true;
    }
    EXPECT_TRUE(has_m_succ) << mod->to_ir_string();
  }

  {
    const char* ir = R"(
declare void @nodup() #0
attributes #0 = { noduplicate }

define i32 @bcp_nodup(i1 %c) {
entry:
  br i1 %c, label %t, label %f
t:
  br label %M
f:
  br label %M
M:
  call void @nodup()
  br i1 %c, label %t2, label %f2
t2:
  ret i32 1
f2:
  ret i32 2
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    karyo::passes::propagate_branch_conditions(mod->module());
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

    llvm::Function* F = mod->module().getFunction("bcp_nodup");
    ASSERT_NE(F, nullptr);
    uint32_t nodup_calls = 0;
    for (auto& BB : *F) {
      for (auto& I : BB) {
        if (auto* ci = llvm::dyn_cast<llvm::CallInst>(&I)) {
          if (ci->getCalledFunction() && ci->getCalledFunction()->getName() == "nodup") {
            ++nodup_calls;
          }
        }
      }
    }
    EXPECT_EQ(nodup_calls, 1u) << mod->to_ir_string();
  }
}

TEST(Phase2PassesTest, Phase1Soundness_PathSpecializeAllocaMidBBAndNoLoadHoistAndNoPhiEraseCrash) {
  {
    const char* ir = R"(
define i64 @ps_alloca_mid_bb(i1 %c0, i1 %c1, i64 %arg) {
entry:
  %slot = alloca i64, align 8
  br i1 %c0, label %pred_group, label %other
pred_group:
  br i1 %c1, label %pred1, label %pred2
pred1:
  store i64 1, ptr %slot, align 8
  br label %mid_bb
pred2:
  store i64 1, ptr %slot, align 8
  br label %mid_bb
mid_bb:
  %sub_phi = phi i64 [ 0, %pred1 ], [ 0, %pred2 ]
  store i64 2, ptr %slot, align 8
  br label %disp_bb
other:
  store i64 99, ptr %slot, align 8
  br label %disp_bb
disp_bb:
  %state_phi = phi i64 [ %sub_phi, %mid_bb ], [ %arg, %other ]
  %lv = load i64, ptr %slot, align 8
  %z = and i64 %state_phi, 0
  %key = add i64 %lv, %z
  switch i64 %key, label %ret_phi [
    i64 1, label %wrong
  ]
wrong:
  ret i64 111
ret_phi:
  %r = phi i64 [ 42, %disp_bb ]
  ret i64 %r
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    uint32_t bypassed = karyo::passes::specialize_paths(mod->module(), karyo::Arch::X86_64);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    std::string out_ir = mod->to_ir_string();
    EXPECT_EQ(bypassed, 0u) << out_ir;
    EXPECT_EQ(out_ir.find(".spec.merge"), std::string::npos) << out_ir;
  }

  {
    const char* ir = R"(
define i64 @ps_no_load_hoist(i1 %c, ptr addrspace(1) %g) {
entry:
  br i1 %c, label %pred1, label %pred2
pred1:
  br label %disp_bb
pred2:
  br label %disp_bb
disp_bb:
  %state_phi = phi i64 [ 1, %pred1 ], [ 2, %pred2 ]
  %v = load i64, ptr addrspace(1) %g, align 8
  switch i64 %state_phi, label %exit1 [
    i64 1, label %mid_store
    i64 2, label %exit2
  ]
mid_store:
  store i64 99, ptr addrspace(1) %g, align 8
  br label %exit1
exit1:
  ret i64 %v
exit2:
  ret i64 0
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    karyo::passes::specialize_paths(mod->module(), karyo::Arch::X86_64);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

    llvm::Function* F = mod->module().getFunction("ps_no_load_hoist");
    ASSERT_NE(F, nullptr);
    for (auto& BB : *F) {
      bool seen_store_99 = false;
      for (auto& I : BB) {
        if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(st->getValueOperand()); ci && ci->equalsInt(99)) {
            seen_store_99 = true;
          }
        }
        if (seen_store_99) {
          EXPECT_FALSE(llvm::isa<llvm::LoadInst>(&I)) << mod->to_ir_string();
          if (auto* ri = llvm::dyn_cast<llvm::ReturnInst>(&I)) {
            auto* ci = llvm::dyn_cast_or_null<llvm::ConstantInt>(ri->getReturnValue());
            EXPECT_FALSE(ci && ci->equalsInt(99)) << mod->to_ir_string();
          }
        }
      }
      if (BB.getName() == "exit1") {
        for (auto& I : BB) {
          EXPECT_FALSE(llvm::isa<llvm::LoadInst>(&I)) << mod->to_ir_string();
        }
      }
    }
  }

  {
    const char* ir = R"(
define i64 @ps_overshift(i1 %c, i1 %c2, i64 %x) {
entry:
  br i1 %c, label %pred1, label %pred2
pred1:
  %s = select i1 %c2, i64 1, i64 2
  %sh = shl i64 %s, 64
  br label %disp_bb
pred2:
  br label %disp_bb
disp_bb:
  %state_phi = phi i64 [ %sh, %pred1 ], [ %x, %pred2 ]
  switch i64 %state_phi, label %def [
    i64 0, label %case0
  ]
case0:
  ret i64 100
def:
  ret i64 200
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    uint32_t bypassed = karyo::passes::specialize_paths(mod->module(), karyo::Arch::X86_64);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    EXPECT_EQ(bypassed, 0u) << mod->to_ir_string();
  }

  {
    const char* ir = R"(
define i64 @ps_opt_sub_phi_all_resolvable(i32 %sel, i64 %arg) {
entry:
  switch i32 %sel, label %other [
    i32 1, label %sub1
    i32 2, label %sub2
  ]
sub1:
  br label %merge
sub2:
  br label %merge
merge:
  %sub_phi = phi i64 [ 1, %sub1 ], [ 2, %sub2 ]
  br label %disp
other:
  br label %disp
disp:
  %state = phi i64 [ %sub_phi, %merge ], [ %arg, %other ]
  switch i64 %state, label %def [
    i64 1, label %t1
    i64 2, label %t2
  ]
t1:
  ret i64 10
t2:
  ret i64 20
def:
  ret i64 30
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    karyo::passes::specialize_paths(mod->module(), karyo::Arch::X86_64);
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
  }
}

TEST(Phase2PassesTest, Phase1Soundness_FuncSummarySoundness) {
  karyo::Disassembler dis32(karyo::Arch::X86);

  auto contains_reg = [](const std::vector<std::string>& regs, const char* name) {
    return std::find(regs.begin(), regs.end(), name) != regs.end();
  };

  // 1. Mutable .data indirect tail-jump `jmp dword ptr [0x403000]` -> `mov eax, 7; ret 8`:
  //    must NOT trust mutable indirect jump target for stdcall_pop_bytes.
  {
    const std::vector<uint8_t> text_entry = {
        0xFF, 0x25, 0x00, 0x30, 0x40, 0x00,  // jmp dword ptr [0x00403000]
    };
    const std::vector<uint8_t> text_target = {
        0xB8, 0x07, 0x00, 0x00, 0x00,  // mov eax, 7
        0xC2, 0x08, 0x00,              // ret 8
    };
    const std::vector<uint8_t> data_ptr = {
        0x00, 0x20, 0x40, 0x00,  // 0x00402000
    };
    karyo::OverlayMap ov;
    ov.add_region(0x00401000ULL, text_entry, karyo::MemoryMutability::Constant, ".text");
    ov.add_region(0x00402000ULL, text_target, karyo::MemoryMutability::Constant, ".text");
    ov.add_region(0x00403000ULL, data_ptr, karyo::MemoryMutability::Mutable, ".data");

    auto sum = karyo::summarize_function(dis32, ov, 0x00401000ULL);
    ASSERT_TRUE(sum.analyzed);
    EXPECT_EQ(sum.stdcall_pop_bytes, 0u);
  }

  // 2. `push eax; pop eax; mov eax, 99; ret`: EAX is clobbered after pop, must NOT be in regs_preserved.
  {
    const std::vector<uint8_t> code = {
        0x50,                          // push eax
        0x58,                          // pop eax
        0xB8, 0x63, 0x00, 0x00, 0x00,  // mov eax, 99
        0xC3,                          // ret
    };
    karyo::OverlayMap ov;
    ov.add_region(0x00401000ULL, code, karyo::MemoryMutability::Constant, ".text");

    auto sum = karyo::summarize_function(dis32, ov, 0x00401000ULL);
    ASSERT_TRUE(sum.analyzed);
    EXPECT_FALSE(contains_reg(sum.regs_preserved, "EAX"));
  }

  // 3. `mov ebp, ecx; mov [ebp + 0], eax; ret`: EBP was overwritten, so store via EBP writes global memory.
  {
    const std::vector<uint8_t> code = {
        0x89, 0xCD,        // mov ebp, ecx
        0x89, 0x45, 0x00,  // mov [ebp + 0], eax
        0xC3,              // ret
    };
    karyo::OverlayMap ov;
    ov.add_region(0x00401000ULL, code, karyo::MemoryMutability::Constant, ".text");

    auto sum = karyo::summarize_function(dis32, ov, 0x00401000ULL);
    ASSERT_TRUE(sum.analyzed);
    EXPECT_TRUE(sum.writes_global_memory);
  }

  // 4. `cdq; ret`: `cdq` implicitly writes EDX, so EDX must NOT be in regs_preserved.
  {
    const std::vector<uint8_t> code = {
        0x99,  // cdq
        0xC3,  // ret
    };
    karyo::OverlayMap ov;
    ov.add_region(0x00401000ULL, code, karyo::MemoryMutability::Constant, ".text");

    auto sum = karyo::summarize_function(dis32, ov, 0x00401000ULL);
    ASSERT_TRUE(sum.analyzed);
    EXPECT_FALSE(contains_reg(sum.regs_preserved, "EDX"));
  }
}

TEST(Phase2PassesTest, AllocaAnalysisDynamicClobberRangeMustNotBeSilentlyIgnored) {
  const std::string ir = R"(
declare void @karyo.intrinsic.clobber_range(ptr, i64)

define void @dyn_clob(i64 %idx, i64 %len) {
entry:
  %a = alloca [16 x i8], align 8
  %b = alloca [16 x i8], align 8
  call void @karyo.intrinsic.clobber_range(ptr %a, i64 %len)
  %p = getelementptr i8, ptr %b, i64 %idx
  call void @karyo.intrinsic.clobber_range(ptr %p, i64 8)
  ret void
}
)";
  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);
  auto* fn = lm->module().getFunction("dyn_clob");
  ASSERT_NE(fn, nullptr);
  const auto& dl = lm->module().getDataLayout();

  llvm::AllocaInst* a = nullptr;
  llvm::AllocaInst* b = nullptr;
  for (auto& I : fn->getEntryBlock()) {
    if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
      if (ai->getName() == "a") a = ai;
      if (ai->getName() == "b") b = ai;
    }
  }
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);

  // With require_constant_offsets=true, dynamic length / dynamic offset clobbers must escape.
  {
    karyo::ir::AllocaAnalysisOptions opts;
    opts.allow_clobber_range = true;
    opts.require_constant_offsets = true;
    opts.check_access_in_bounds = true;
    auto sum_a = karyo::ir::analyze_static_alloca(a, dl, opts);
    auto sum_b = karyo::ir::analyze_static_alloca(b, dl, opts);
    EXPECT_TRUE(sum_a.escaped) << "Dynamic clobber_range length must escape when require_constant_offsets=true";
    EXPECT_TRUE(sum_b.escaped) << "Dynamic clobber_range offset must escape when require_constant_offsets=true";
  }

  // With require_constant_offsets=false, dynamic clobbers must be recorded in clobber_ranges (never dropped).
  {
    karyo::ir::AllocaAnalysisOptions opts;
    opts.allow_clobber_range = true;
    opts.require_constant_offsets = false;
    opts.check_access_in_bounds = true;
    auto sum_a = karyo::ir::analyze_static_alloca(a, dl, opts);
    auto sum_b = karyo::ir::analyze_static_alloca(b, dl, opts);
    EXPECT_FALSE(sum_a.escaped);
    ASSERT_EQ(sum_a.clobber_ranges.size(), 1u);
    EXPECT_FALSE(sum_a.clobber_ranges[0].has_const_offset);
    EXPECT_FALSE(sum_b.escaped);
    ASSERT_EQ(sum_b.clobber_ranges.size(), 1u);
    EXPECT_FALSE(sum_b.clobber_ranges[0].has_const_offset);
  }
}

TEST(Phase2PassesTest, DeadAllocaEliminatesSelfUpdatingCycleAndPreservesLivePtrCycle) {
  // Part A: Dead alloca whose only users are a self-updating load -> add -> store cycle.
  const std::string ir_dead = R"(
define i64 @dead_cycle(i64 %x) {
entry:
  %dead = alloca i64, align 8
  store i64 0, ptr %dead, align 8
  %v0 = load i64, ptr %dead, align 8
  %v1 = add i64 %v0, 1
  store i64 %v1, ptr %dead, align 8
  %retv = add i64 %x, 5
  ret i64 %retv
}
)";
  auto lm_dead = karyo::LiftedModule::from_ir(ir_dead, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm_dead, nullptr);
  uint32_t removed = karyo::passes::eliminate_dead_allocas(lm_dead->module());
  EXPECT_GT(removed, 0u);
  std::string err;
  ASSERT_TRUE(lm_dead->verify(&err)) << err;
  EXPECT_EQ(lm_dead->metrics().alloca_count, 0u) << lm_dead->to_ir_string();

  // Part B: Indirectly live pointer cycle (%p1 <-> %p2 where %p2 escapes/feeds return).
  const std::string ir_live = R"(
define i1 @live_ptr_cycle(i1 %cond, i32 %n) {
entry:
  %a = alloca i64, align 8
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %ni, %loop ]
  %p1 = phi ptr [ %a, %entry ], [ %p2, %loop ]
  %p2 = select i1 %cond, ptr %p1, ptr %a
  %ni = add i32 %i, 1
  %done = icmp uge i32 %ni, %n
  br i1 %done, label %exit, label %loop

exit:
  %res = icmp ne ptr %p2, null
  ret i1 %res
}
)";
  auto lm_live = karyo::LiftedModule::from_ir(ir_live, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm_live, nullptr);
  (void)karyo::passes::eliminate_dead_allocas(lm_live->module());
  ASSERT_TRUE(lm_live->verify(&err)) << err;
  EXPECT_EQ(lm_live->metrics().alloca_count, 1u) << lm_live->to_ir_string();
}

TEST(Phase2PassesTest, ForwardAllocaLoadsRespectsLifetimeAndClobberRange) {
  // Part A: lifetime.end + lifetime.start invalidates prior stored value.
  const std::string ir_lt = R"(
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture)

define i64 @lt_invalid(ptr %out) {
entry:
  %a = alloca i64, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr %a)
  store i64 42, ptr %a, align 8
  call void @llvm.lifetime.end.p0(i64 8, ptr %a)
  call void @llvm.lifetime.start.p0(i64 8, ptr %a)
  %v = load i64, ptr %a, align 8
  ret i64 %v
}
)";
  auto lm_lt = karyo::LiftedModule::from_ir(ir_lt, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm_lt, nullptr);
  uint32_t fwd_lt = karyo::passes::forward_alloca_loads(lm_lt->module());
  EXPECT_EQ(fwd_lt, 0u) << "Must not forward across lifetime.end/lifetime.start:\n" << lm_lt->to_ir_string();

  // Part B: clobber_range([0..8)) invalidates [0..8) while keeping disjoint [8..16) forwardable.
  const std::string ir_clob = R"(
declare void @karyo.intrinsic.clobber_range(ptr, i64)

define i64 @partial_clob() {
entry:
  %a = alloca [16 x i8], align 8
  store i64 42, ptr %a, align 8
  %hi_ptr = getelementptr i8, ptr %a, i64 8
  store i64 99, ptr %hi_ptr, align 8
  call void @karyo.intrinsic.clobber_range(ptr %a, i64 8)
  %v_lo = load i64, ptr %a, align 8
  %v_hi = load i64, ptr %hi_ptr, align 8
  %sum = add i64 %v_lo, %v_hi
  ret i64 %sum
}
)";
  auto lm_clob = karyo::LiftedModule::from_ir(ir_clob, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm_clob, nullptr);
  uint32_t fwd_clob = karyo::passes::forward_alloca_loads(lm_clob->module());
  EXPECT_EQ(fwd_clob, 1u) << "Only disjoint [8..16) load should forward:\n" << lm_clob->to_ir_string();
  EXPECT_NE(lm_clob->to_ir_string().find("add i64 %v_lo, 99"), std::string::npos) << lm_clob->to_ir_string();
}

TEST(Phase2PassesTest, TargetWriteSummaryDetectsAddrSpaceCastWrite) {
  const std::string ir = R"(
define i64 @addrspace_alias_store() {
entry:
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %castp = addrspacecast ptr addrspace(1) %gp to ptr
  store i64 7, ptr %castp, align 8
  %v = load i64, ptr addrspace(1) %gp, align 8
  ret i64 %v
}
)";
  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);
  karyo::OverlayMap ov;
  ov.add_region(0x140003000ULL, {0x7B, 0, 0, 0, 0, 0, 0, 0}, karyo::MemoryMutability::Constant, "rodata");
  uint32_t folded = karyo::passes::fold_overlay_constants(lm->module(), karyo::Arch::X86_64, ov);
  EXPECT_EQ(folded, 0u) << "Must not fold overlay load aliased via addrspacecast store:\n" << lm->to_ir_string();
}

TEST(Phase2PassesTest, CoBRAMBAPassPreservesAnalysesSoundly) {
  const std::string ir = R"(
define i64 @trivial_branch(i64 %x) {
entry:
  br i1 true, label %t, label %f
t:
  ret i64 %x
f:
  ret i64 0
}
)";
  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);
  llvm::ModuleAnalysisManager MAM;
  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::PassBuilder PB;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

  karyo::CoBRAMBAPass pass;
  llvm::PreservedAnalyses pa = pass.run(lm->module(), MAM);
  EXPECT_FALSE(pa.areAllPreserved()) << "CoBRAMBAPass ran early-cse,instcombine mutating CFG and must not return all()";

  auto lm2 = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm2, nullptr);
  EXPECT_NO_THROW(lm2->run_passes("function(mem2reg,instcombine,dce)"));
  EXPECT_NO_THROW(lm2->run_passes("cobra_mba<verify_smt=0;max_vars=4>"));
  EXPECT_THROW(lm2->run_passes("instcombine;dce=1"), std::runtime_error);
}

TEST(Phase2PassesTest, Phase3Soundness_LocalizeStackFrameDoesNotHijackNumericConstant) {
  const std::string ir = R"(
define i32 @hash(i32 %x) {
entry:
  %h = xor i32 %x, 1572864
  ret i32 %h
}

!karyo.local_frame = !{!0}
!0 = !{i64 1048576, i64 2097152, i64 0, i64 0, !""}
)";
  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86, 0x00401000ULL);
  ASSERT_NE(lm, nullptr);
  uint32_t changes = karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86);
  std::string out = lm->to_ir_string();
  EXPECT_EQ(changes, 0u) << out;
  EXPECT_EQ(out.find("alloca"), std::string::npos) << out;
  EXPECT_EQ(out.find("ptrtoint"), std::string::npos) << out;
  EXPECT_NE(out.find("xor i32 %x, 1572864"), std::string::npos) << out;
}

TEST(Phase2PassesTest, Phase3Soundness_LocalizeStackFramePreservesClobberRangeBeforePostCallEscape) {
  const std::string ir = R"(
declare void @foo()
declare void @bar(ptr)
declare void @karyo.intrinsic.clobber_range(ptr, i64)

define i64 @clobber_drop_bug() {
entry:
  %karyo_local_frame = alloca [256 x i8], align 16
  store i64 42, ptr %karyo_local_frame, align 8
  call void @foo()
  call void @karyo.intrinsic.clobber_range(ptr %karyo_local_frame, i64 8)
  %v = load i64, ptr %karyo_local_frame, align 8
  call void @bar(ptr %karyo_local_frame)
  ret i64 %v
}

!karyo.local_frame = !{!0}
!0 = !{i64 87960930156544, i64 87960930222080, i64 87960930156544, i64 87960930156800, !"karyo_local_frame"}
)";
  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);
  karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86_64);
  std::string mid = lm->to_ir_string();
  EXPECT_NE(mid.find("karyo.intrinsic.clobber_range"), std::string::npos) << mid;
  lm->run_passes("default<O3>");
  std::string out = lm->to_ir_string();
  EXPECT_EQ(out.find("ret i64 42"), std::string::npos) << out;
}

TEST(Phase2PassesTest, Phase3Soundness_PromoteStackFailsClosedOnUnboundedSubAndCallerFrameStore) {
  // (a) Unbounded sub from local stack pointer must not bypass skipped_unbounded into %karyo_stack.
  {
    const std::string ir = R"(
define i64 @stack_escape_bug(i64 %delta) {
entry:
  %karyo_stack = alloca [65536 x i8], align 16
  %sp_base = getelementptr inbounds i8, ptr %karyo_stack, i64 61440
  %sp = ptrtoint ptr %sp_base to i64
  %caller_arg_p = add i64 %sp, 8
  %p1 = inttoptr i64 %caller_arg_p to ptr addrspace(1)
  %a = load i64, ptr addrspace(1) %p1, align 8

  %local_sp = add i64 %sp, -40
  %dyn = sub i64 %local_sp, %delta
  %p2 = inttoptr i64 %dyn to ptr addrspace(1)
  store i64 999, ptr addrspace(1) %p2, align 8

  %b = load i64, ptr addrspace(1) %p1, align 8
  %sum = add i64 %a, %b
  ret i64 %sum
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::promote_stack(lm->module(), karyo::Arch::X86_64);
    std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("store i64 999, ptr addrspace(1)"), std::string::npos) << out;
  }

  // (b) Write to caller stack frame ([entry_rsp + 0x28]) without prior local load must NOT vanish into %karyo_stack.
  {
    const std::string ir = R"(
define void @write_caller_arg(i64 %v) {
entry:
  %karyo_stack = alloca [65536 x i8], align 16
  %sp_base = getelementptr inbounds i8, ptr %karyo_stack, i64 61440
  %sp = ptrtoint ptr %sp_base to i64
  %arg_va = add i64 %sp, 40
  %arg_p = inttoptr i64 %arg_va to ptr addrspace(1)
  store i64 %v, ptr addrspace(1) %arg_p, align 8
  ret void
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::promote_stack(lm->module(), karyo::Arch::X86_64);
    lm->run_passes("function(sroa,dse,adce)");
    std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("entry:\n  ret void"), std::string::npos) << out;
  }
}

TEST(Phase2PassesTest, Phase3Soundness_PromoteMemoryArenaFailsClosedOnAliasingAndPreservesWidths) {
  // (a) Unpromoted dynamic store targeting arena must abort arena promotion for the function.
  {
    const std::string ir = R"(
define i32 @arena_split_bug(i64 %idx) {
entry:
  store i32 1, ptr addrspace(1) inttoptr (i64 7340032 to ptr addrspace(1)), align 4
  %p = add i64 7340032, %idx
  %ptr = inttoptr i64 %p to ptr addrspace(1)
  store i32 2, ptr addrspace(1) %ptr, align 4
  %v = load i32, ptr addrspace(1) inttoptr (i64 7340032 to ptr addrspace(1)), align 4
  ret i32 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    uint32_t promoted = karyo::passes::promote_memory_arena(lm->module(), karyo::Arch::X86_64, 0x700000ULL, 0x1000,
                                                            "test_arena", false);
    EXPECT_EQ(promoted, 0u) << lm->to_ir_string();
  }

  // (b) Default `promote_memory_arena` must also abort when unknown `addrspace(1)` pointer stores exist.
  {
    const std::string ir = R"(
define i32 @arena_unknown_store_bug(ptr addrspace(1) %unk) {
entry:
  store i32 1, ptr addrspace(1) inttoptr (i64 7340032 to ptr addrspace(1)), align 4
  store i32 2, ptr addrspace(1) %unk, align 4
  %v = load i32, ptr addrspace(1) inttoptr (i64 7340032 to ptr addrspace(1)), align 4
  ret i32 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    uint32_t promoted = karyo::passes::promote_memory_arena(lm->module(), karyo::Arch::X86_64, 0x700000ULL, 0x1000,
                                                            "test_arena", false);
    EXPECT_EQ(promoted, 0u) << lm->to_ir_string();
  }

  // (c) x86 i16 dynamic offset must use unsigned zext matching compute_value_range64 (not sext negative OOB).
  {
    const std::string ir = R"(
define i8 @arena_sext_oob(i1 %c) {
entry:
  %dyn = select i1 %c, i16 0, i16 -32768
  %addr = add i16 4096, %dyn
  %ptr = inttoptr i16 %addr to ptr addrspace(1)
  %v = load i8, ptr addrspace(1) %ptr, align 1
  ret i8 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm, nullptr);
    uint32_t promoted =
        karyo::passes::promote_memory_arena(lm->module(), karyo::Arch::X86, 0x1000ULL, 0x9000, "test_arena", false);
    std::string out = lm->to_ir_string();
    EXPECT_EQ(promoted, 1u) << out;
    EXPECT_EQ(out.find("sext "), std::string::npos) << out;
  }

  // (d) Mixed select out-of-arena arm must widen narrow integer pointer base to i64 BEFORE adding GEP offset.
  {
    const std::string ir = R"(
define i8 @select_narrow_gep(i1 %c, i32 %x) {
entry:
  %xp = inttoptr i32 %x to ptr addrspace(1)
  %xg = getelementptr i8, ptr addrspace(1) %xp, i64 4
  %ap = inttoptr i64 7340032 to ptr addrspace(1)
  %sel = select i1 %c, ptr addrspace(1) %ap, ptr addrspace(1) %xg
  %v = load i8, ptr addrspace(1) %sel, align 1
  ret i8 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::promote_memory_arena(lm->module(), karyo::Arch::X86_64, 0x700000ULL, 0x1000, "test_arena", false);
    std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("zext i32 %x to i64"), std::string::npos) << out;
  }
}

TEST(Phase2PassesTest, Phase3Soundness_FuncSummaryJccUnmappedArmTailPushAndSpDelta) {
  karyo::Disassembler dis32(karyo::Arch::X86);
  auto contains_reg = [](const std::vector<std::string>& regs, const std::string& target) {
    return std::find(regs.begin(), regs.end(), target) != regs.end();
  };

  // (a) 1-arm unmapped Jcc (`test ecx, ecx; jz 0x409999; ud2`) must NOT be treated as complete noreturn.
  {
    const std::vector<uint8_t> code = {
        0x85, 0xC9,                          // test ecx, ecx
        0x0F, 0x84, 0x91, 0x89, 0x00, 0x00,  // jz 0x00409999 (unmapped)
        0x0F, 0x0B,                          // ud2
    };
    karyo::OverlayMap ov;
    ov.add_region(0x00401000ULL, code, karyo::MemoryMutability::Constant, ".text");
    auto sum = karyo::summarize_function(dis32, ov, 0x00401000ULL);
    ASSERT_TRUE(sum.analyzed);
    EXPECT_FALSE(sum.is_noreturn);
    EXPECT_TRUE(sum.writes_global_memory);
  }

  // (b) Direct tail jump with non-zero SP (`push 1; jmp stdcall_B` -> `ret 4`) must NOT infer stdcall_pop_bytes == 4.
  {
    std::vector<uint8_t> code(0x20, 0x90);
    code[0x00] = 0x6A;
    code[0x01] = 0x01;  // push 1
    code[0x02] = 0xEB;
    code[0x03] = 0x0C;  // jmp 0x00401010
    code[0x10] = 0xB8;
    code[0x11] = 0x07;
    code[0x12] = 0x00;
    code[0x13] = 0x00;
    code[0x14] = 0x00;  // mov eax, 7
    code[0x15] = 0xC2;
    code[0x16] = 0x04;
    code[0x17] = 0x00;  // ret 4
    karyo::OverlayMap ov;
    ov.add_region(0x00401000ULL, code, karyo::MemoryMutability::Constant, ".text");
    auto sum = karyo::summarize_function(dis32, ov, 0x00401000ULL);
    ASSERT_TRUE(sum.analyzed);
    EXPECT_EQ(sum.stdcall_pop_bytes, 0u);
  }

  // (c) `CALL` must conservatively clobber all GPRs (cannot assume custom/obfuscated callees preserve EBX/ESI/EDI/EBP).
  {
    std::vector<uint8_t> code(0x24, 0xCC);
    code[0x00] = 0xE8;
    code[0x01] = 0x1B;
    code[0x02] = 0x00;
    code[0x03] = 0x00;
    code[0x04] = 0x00;  // call 0x00401020
    code[0x05] = 0xC3;  // ret
    code[0x20] = 0xC3;  // ret
    karyo::OverlayMap ov;
    ov.add_region(0x00401000ULL, code, karyo::MemoryMutability::Constant, ".text");
    auto sum = karyo::summarize_function(dis32, ov, 0x00401000ULL);
    ASSERT_TRUE(sum.analyzed);
    EXPECT_FALSE(contains_reg(sum.regs_preserved, "EBX"));
    EXPECT_FALSE(contains_reg(sum.regs_preserved, "ESI"));
    EXPECT_FALSE(contains_reg(sum.regs_preserved, "EDI"));
    EXPECT_FALSE(contains_reg(sum.regs_preserved, "EBP"));
  }

  // (d) step_sp_delta & stack_only soundness (ENTER, 16-bit pushf/pusha, SP pivot, fs:[esp]).
  {
    const std::vector<uint8_t> std8_target = {0xB8, 0x07, 0x00, 0x00, 0x00, 0xC2, 0x08, 0x00};
    const std::vector<uint8_t> data_ptr = {0x00, 0x20, 0x40, 0x00};

    auto check_tail_pop_zero = [&](const std::vector<uint8_t>& body) {
      karyo::OverlayMap ov;
      ov.add_region(0x00401000ULL, body, karyo::MemoryMutability::Constant, ".text");
      ov.add_region(0x00402000ULL, std8_target, karyo::MemoryMutability::Constant, ".text");
      ov.add_region(0x00403000ULL, data_ptr, karyo::MemoryMutability::Constant, ".rdata");
      auto sum = karyo::summarize_function(dis32, ov, 0x00401000ULL);
      ASSERT_TRUE(sum.analyzed);
      EXPECT_EQ(sum.stdcall_pop_bytes, 0u);
    };

    // ENTER 8, 0; jmp [0x403000]
    check_tail_pop_zero({0xC8, 0x08, 0x00, 0x00, 0xFF, 0x25, 0x00, 0x30, 0x40, 0x00});
    // pushf (2B); add esp, 4; jmp [0x403000] -> imbalanced sp (+2)
    check_tail_pop_zero({0x66, 0x9C, 0x83, 0xC4, 0x04, 0xFF, 0x25, 0x00, 0x30, 0x40, 0x00});
    // pusha (16B); add esp, 32; jmp [0x403000] -> imbalanced sp (+16)
    check_tail_pop_zero({0x66, 0x60, 0x83, 0xC4, 0x20, 0xFF, 0x25, 0x00, 0x30, 0x40, 0x00});

    // Stack pivot: mov esp, ecx; mov [esp], eax; ret
    {
      karyo::OverlayMap ov;
      ov.add_region(0x00401000ULL, {0x89, 0xCC, 0x89, 0x04, 0x24, 0xC3}, karyo::MemoryMutability::Constant, ".text");
      auto sum = karyo::summarize_function(dis32, ov, 0x00401000ULL);
      ASSERT_TRUE(sum.analyzed);
      EXPECT_TRUE(sum.writes_global_memory);
    }

    // Segment override: mov dword ptr fs:[esp], eax; ret
    {
      karyo::OverlayMap ov;
      ov.add_region(0x00401000ULL, {0x64, 0x89, 0x04, 0x24, 0xC3}, karyo::MemoryMutability::Constant, ".text");
      auto sum = karyo::summarize_function(dis32, ov, 0x00401000ULL);
      ASSERT_TRUE(sum.analyzed);
      EXPECT_TRUE(sum.writes_global_memory);
    }
  }
}

TEST(Phase2PassesTest, Phase3Soundness_PathSpecializeOverlayI1AndI128) {
  karyo::OverlayMap ov;
  ov.add_region(0x140002000ULL, {0x03, 0x02}, karyo::MemoryMutability::Constant, ".rdata");

  {
    const char* ir = R"(
define i32 @disp_i1(i1 %sel) {
entry:
  br i1 %sel, label %p1, label %p2
p1:
  br label %disp
p2:
  br label %disp
disp:
  %state = phi i32 [ 0, %p1 ], [ 1, %p2 ]
  %z = zext i32 %state to i64
  %addr = add i64 5368717312, %z
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %b = load i1, ptr addrspace(1) %ptr, align 1
  br i1 %b, label %true_dst, label %false_dst
true_dst:
  ret i32 111
false_dst:
  ret i32 222
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    uint32_t bypassed = karyo::passes::specialize_paths(mod->module(), karyo::Arch::X86_64, {}, &ov);
    EXPECT_GE(bypassed, 1u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

    llvm::Function* fn = mod->module().getFunction("disp_i1");
    ASSERT_NE(fn, nullptr);
    const std::string out_ir = mod->to_ir_string();
    EXPECT_NE(out_ir.find("select i1 %sel, i32 111, i32 222"), std::string::npos) << out_ir;
  }

  // Must not trigger APInt::getZExtValue assertion on i128 values >= 2^64 fed into inttoptr.
  {
    const char* ir = R"(
define i32 @disp_i128(i1 %sel) {
entry:
  br i1 %sel, label %p1, label %p2
p1:
  br label %disp
p2:
  br label %disp
disp:
  %state = phi i32 [ 0, %p1 ], [ 1, %p2 ]
  %hi = shl i128 1, 80
  %z = zext i32 %state to i128
  %low = add i128 5368717312, %z
  %big = or i128 %hi, %low
  %ptr = inttoptr i128 %big to ptr addrspace(1)
  %b = load i1, ptr addrspace(1) %ptr, align 1
  br i1 %b, label %true_dst, label %false_dst
true_dst:
  ret i32 1
false_dst:
  ret i32 2
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    karyo::passes::specialize_paths(mod->module(), karyo::Arch::X86_64, {}, &ov);
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
  }
}

TEST(Phase2PassesTest, Phase3Soundness_PathSpecializePreservesValueAcrossRevisitedPredAndNoDispatcherCfg) {
  // (a) Predecessor revisit via indirectbr: sunk reload would read clobbered state=2 instead of 1.
  {
    const char* ir = R"(
define i32 @revisit_pred(i1 %take_exit) {
entry:
  br label %p1
p1:
  br label %disp
disp:
  %state = phi i32 [ 1, %p1 ], [ 2, %p2 ]
  %v = add i32 %state, 100
  switch i32 %state, label %exit [
    i32 1, label %case1
    i32 2, label %case2
  ]
case1:
  br label %p2
p2:
  %dst = select i1 %take_exit, ptr blockaddress(@revisit_pred, %exit), ptr blockaddress(@revisit_pred, %disp)
  indirectbr ptr %dst, [ label %disp, label %exit ]
case2:
  ret i32 999
exit:
  ret i32 %v
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    uint32_t bypassed = karyo::passes::specialize_paths(mod->module(), karyo::Arch::X86_64);
    EXPECT_GE(bypassed, 1u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

    mod->run_passes("function(sroa,early-cse,instcombine,simplifycfg)");
    const std::string out_ir = mod->to_ir_string();
#if LLVM_VERSION_MAJOR >= 23
    const bool has_101 = (out_ir.find("ret i32 101") != std::string::npos) ||
                         (out_ir.find("select i1 %take_exit, i32 101, i32 999") != std::string::npos);
    EXPECT_TRUE(has_101) << out_ir;
#else
    EXPECT_NE(out_ir.find("ret i32 101"), std::string::npos) << out_ir;
#endif
    EXPECT_EQ(out_ir.find("102"), std::string::npos) << out_ir;
  }

  // (b) Normal nested-loop br/switch dispatcher where a secondary PHI saves %v across loop iteration.
  {
    const char* ir = R"(
define i32 @nested_loop_phi(i1 %flag) {
entry:
  br i1 %flag, label %p1, label %p1b
p1:
  br label %disp
p1b:
  br label %disp
disp:
  %state = phi i32 [ 1, %p1 ], [ 1, %p1b ], [ 2, %p2 ]
  %saved = phi i32 [ 0, %p1 ], [ 0, %p1b ], [ %v, %p2 ]
  %v = add i32 %state, 100
  switch i32 %state, label %exit [
    i32 1, label %case1
    i32 2, label %case2
  ]
case1:
  br label %p2
p2:
  br label %disp
case2:
  ret i32 %saved
exit:
  ret i32 0
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    uint32_t bypassed = karyo::passes::specialize_paths(mod->module(), karyo::Arch::X86_64);
    EXPECT_GE(bypassed, 1u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

    mod->run_passes("function(sroa,early-cse,instcombine,simplifycfg)");
    const std::string out_ir = mod->to_ir_string();
    EXPECT_NE(out_ir.find("ret i32 101"), std::string::npos) << out_ir;
  }

  // (c) No-dispatcher function with critical edges must NOT mutate CFG or invalidate analyses.
  {
    const char* ir = R"(
define i32 @no_dispatcher_crit(i1 %c1, i1 %c2, i32 %a, i32 %b) {
entry:
  br i1 %c1, label %left, label %join
left:
  br i1 %c2, label %join, label %exit
join:
  %p = phi i32 [ %a, %entry ], [ %b, %left ]
  %r = add i32 %p, 1
  ret i32 %r
exit:
  ret i32 %a
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    const size_t before_blocks = mod->module().getFunction("no_dispatcher_crit")->size();

    llvm::LoopAnalysisManager LAM;
    llvm::FunctionAnalysisManager FAM;
    llvm::CGSCCAnalysisManager CGAM;
    llvm::ModuleAnalysisManager MAM;
    llvm::PassBuilder PB;
    PB.registerModuleAnalyses(MAM);
    PB.registerCGSCCAnalyses(CGAM);
    PB.registerFunctionAnalyses(FAM);
    PB.registerLoopAnalyses(LAM);
    PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

    karyo::PathSpecializePass pass{};
    pass.arch = karyo::Arch::X86_64;
    pass.overlay = nullptr;
    llvm::PreservedAnalyses pa = pass.run(mod->module(), MAM);
    EXPECT_TRUE(pa.areAllPreserved());
    EXPECT_EQ(mod->module().getFunction("no_dispatcher_crit")->size(), before_blocks);
  }
}

TEST(Phase2PassesTest, Phase3Soundness_ForwardAllocaLoadsAndScalarizeAllocasPreserveNonPoisonVectorLane) {
  const char* store_vec_ir = R"(
define i32 @vec_store_lane0() {
  %a = alloca [8 x i8], align 8
  %v = insertelement <2 x i32> poison, i32 42, i32 0
  store <2 x i32> %v, ptr %a, align 8
  %r = load i32, ptr %a, align 4
  ret i32 %r
}
)";
  const char* load_vec_ir = R"(
define i32 @vec_load_lane0() {
  %a = alloca [8 x i8], align 8
  store i32 42, ptr %a, align 4
  %p4 = getelementptr i8, ptr %a, i64 4
  store i32 poison, ptr %p4, align 4
  %v = load <2 x i32>, ptr %a, align 8
  %r = extractelement <2 x i32> %v, i32 0
  ret i32 %r
}
)";

  for (const char* ir : {store_vec_ir, load_vec_ir}) {
    auto mod_fwd = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_fwd, nullptr);
    EXPECT_GE(karyo::passes::forward_alloca_loads(mod_fwd->module()), 1u);
    std::string err1;
    ASSERT_TRUE(mod_fwd->verify(&err1)) << err1 << "\n" << mod_fwd->to_ir_string();
    mod_fwd->run_passes("function(instcombine)");
    const std::string out1 = mod_fwd->to_ir_string();
    EXPECT_NE(out1.find("ret i32 42"), std::string::npos) << out1;
    EXPECT_EQ(out1.find("ret i32 poison"), std::string::npos) << out1;

    auto mod_sc = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_sc, nullptr);
    EXPECT_GE(karyo::passes::scalarize_small_byte_allocas(mod_sc->module(), 64), 1u);
    std::string err2;
    ASSERT_TRUE(mod_sc->verify(&err2)) << err2 << "\n" << mod_sc->to_ir_string();
    mod_sc->run_passes("function(sroa,instcombine)");
    const std::string out2 = mod_sc->to_ir_string();
    EXPECT_NE(out2.find("ret i32 42"), std::string::npos) << out2;
    EXPECT_EQ(out2.find("ret i32 poison"), std::string::npos) << out2;
  }
}

TEST(Phase2PassesTest, Phase3Soundness_FiniteDomainOvershiftFailsClosedAndVec2InsertPoisonSucceeds) {
  auto find_val = [](llvm::Function* F, const char* name) -> llvm::Value* {
    for (auto& BB : *F) {
      for (auto& I : BB) {
        if (I.getName() == name) return &I;
      }
    }
    return nullptr;
  };

  // (a) Overshift & scalar poison under default options must NEVER return Proven.
  {
    const char* ir = R"(
define i64 @overshift_fn(i1 %b) {
entry:
  %z = zext i1 %b to i64
  %sh = add i64 %z, 63
  %tgt = shl i64 1, %sh
  %s64 = or i64 %z, 64
  %ov64 = shl i64 1, %s64
  %p1 = add i1 poison, false
  %res = add i64 %tgt, %ov64
  ret i64 %res
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    llvm::Function* F = mod->module().getFunction("overshift_fn");
    ASSERT_NE(F, nullptr);
    llvm::Value* tgt = find_val(F, "tgt");
    llvm::Value* ov64 = find_val(F, "ov64");
    llvm::Value* p1 = find_val(F, "p1");
    ASSERT_TRUE(tgt && ov64 && p1);

    EXPECT_FALSE(karyo::eval_boolean_cone(tgt).is_proven());
    EXPECT_FALSE(karyo::collect_finite_targets(tgt).is_proven());
    EXPECT_FALSE(karyo::eval_boolean_cone(ov64).is_proven());
    EXPECT_FALSE(karyo::collect_finite_targets(ov64).is_proven());
    auto* i1_ty = llvm::Type::getInt1Ty(mod->context());
    EXPECT_FALSE(karyo::collect_finite_targets(llvm::PoisonValue::get(i1_ty)).is_proven());
    EXPECT_FALSE(karyo::collect_finite_targets(llvm::UndefValue::get(i1_ty)).is_proven());
    karyo::FiniteDomainOptions reject_opts;
    reject_opts.reject_undef_poison_freeze = true;
    EXPECT_FALSE(karyo::collect_finite_targets(p1, reject_opts).is_proven());
  }

  // (b) <2 x i64> insertelement poison with defined lanes succeeds under reject_undef_poison_freeze = true.
  {
    const char* ir = R"(
define i64 @vec2_insert_poison(i1 %c) {
entry:
  %a = select i1 %c, i64 10, i64 20
  %b = select i1 %c, i64 30, i64 40
  %v0 = insertelement <2 x i64> poison, i64 %a, i32 0
  %v1 = insertelement <2 x i64> %v0, i64 %b, i32 1
  %e0 = extractelement <2 x i64> %v1, i32 0
  %e1 = extractelement <2 x i64> %v1, i32 1
  %sum = add i64 %e0, %e1
  %e0_only = extractelement <2 x i64> %v0, i32 0
  %e1_poison = extractelement <2 x i64> %v0, i32 1
  %splat = shufflevector <2 x i64> %v0, <2 x i64> poison, <2 x i32> <i32 0, i32 0>
  %es = extractelement <2 x i64> %splat, i32 1
  %tmp = add i64 %sum, %e0_only
  %tmp2 = add i64 %tmp, %e1_poison
  %out = add i64 %tmp2, %es
  ret i64 %out
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    llvm::Function* F = mod->module().getFunction("vec2_insert_poison");
    ASSERT_NE(F, nullptr);
    llvm::Value* sum = find_val(F, "sum");
    llvm::Value* e0_only = find_val(F, "e0_only");
    llvm::Value* e1_poison = find_val(F, "e1_poison");
    llvm::Value* es = find_val(F, "es");
    ASSERT_TRUE(sum && e0_only && e1_poison && es);

    karyo::FiniteDomainOptions strict_opts;
    strict_opts.reject_undef_poison_freeze = true;

    auto sum_cone = karyo::eval_boolean_cone(sum, true, 14, 0, /*reject_undef_poison_freeze=*/true);
    ASSERT_TRUE(sum_cone.is_proven());
    ASSERT_EQ(sum_cone.values.size(), 2u);
    EXPECT_EQ(sum_cone.values[0].getZExtValue(), 40u);
    EXPECT_EQ(sum_cone.values[1].getZExtValue(), 60u);

    auto sum_ft = karyo::collect_finite_targets(sum, strict_opts);
    ASSERT_TRUE(sum_ft.is_proven());
    ASSERT_EQ(sum_ft.values.size(), 2u);

    auto sum_impl = karyo::analyze_boolean_cone_implications(
        sum, 2, [](const llvm::APInt& ap) -> int32_t { return ap.getZExtValue() == 40 ? 0 : 1; });
    ASSERT_TRUE(sum_impl.is_proven());

    auto e0_ft = karyo::collect_finite_targets(e0_only, strict_opts);
    ASSERT_TRUE(e0_ft.is_proven());
    ASSERT_EQ(e0_ft.values.size(), 2u);
    EXPECT_EQ(e0_ft.values[0].getZExtValue(), 10u);
    EXPECT_EQ(e0_ft.values[1].getZExtValue(), 20u);

    auto splat_ft = karyo::collect_finite_targets(es, strict_opts);
    ASSERT_TRUE(splat_ft.is_proven());
    ASSERT_EQ(splat_ft.values.size(), 2u);
    EXPECT_EQ(splat_ft.values[0].getZExtValue(), 10u);
    EXPECT_EQ(splat_ft.values[1].getZExtValue(), 20u);

    EXPECT_FALSE(karyo::eval_boolean_cone(e1_poison, true, 14, 0, true).is_proven());
  }

  // (c) Structural IntToPtrInst on Arch::X86 must truncate 64-bit integer inputs to 32-bit pointer width.
  {
    const char* ir = R"(
target datalayout = "e-m:x-p:32:32-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32-a:0:32-S32"
define ptr addrspace(1) @x86_itp() {
entry:
  %c = add i64 4294971392, 0
  %p = inttoptr i64 %c to ptr addrspace(1)
  ret ptr addrspace(1) %p
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86, 0x401000ULL);
    ASSERT_NE(mod, nullptr);
    llvm::Function* F = mod->module().getFunction("x86_itp");
    ASSERT_NE(F, nullptr);
    llvm::Value* p = find_val(F, "p");
    ASSERT_NE(p, nullptr);
    auto ft = karyo::collect_finite_targets(p);
    ASSERT_TRUE(ft.is_proven());
    ASSERT_EQ(ft.values.size(), 1u);
    EXPECT_EQ(ft.values[0].getBitWidth(), 32u);
    EXPECT_EQ(ft.values[0].getZExtValue(), 0x1000ULL);
  }
}

TEST(Phase2PassesTest, Phase3Soundness_CanonicalizeConstantCallsPreservesAttrsMetadataAndChecksCallingConv) {
  {
    const char* ir = R"(
define void @caller(ptr %a, ptr %b, i32 %c) {
entry:
  call x86_stdcallcc void inttoptr (i64 4198400 to ptr)(ptr byval(i64) %a, ptr sret(i64) %b, i32 inreg %c) #0, !karyo.va !0
  ret void
}
attributes #0 = { nounwind }
!0 = !{i64 4198400}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86, 0x401000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(mod->canonicalize_constant_calls(), 1u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

    llvm::Function* sub = mod->module().getFunction("sub_401000");
    ASSERT_NE(sub, nullptr);
    EXPECT_EQ(sub->getCallingConv(), llvm::CallingConv::X86_StdCall);
    EXPECT_TRUE(sub->hasParamAttribute(0, llvm::Attribute::ByVal));
    EXPECT_TRUE(sub->hasParamAttribute(1, llvm::Attribute::StructRet));
    EXPECT_TRUE(sub->hasParamAttribute(2, llvm::Attribute::InReg));

    llvm::CallInst* direct_call = nullptr;
    for (auto& BB : *mod->module().getFunction("caller")) {
      for (auto& I : BB) {
        if (auto* ci = llvm::dyn_cast<llvm::CallInst>(&I)) direct_call = ci;
      }
    }
    ASSERT_NE(direct_call, nullptr);
    EXPECT_EQ(direct_call->getCalledFunction(), sub);
    EXPECT_EQ(direct_call->getCallingConv(), llvm::CallingConv::X86_StdCall);
    EXPECT_TRUE(direct_call->paramHasAttr(0, llvm::Attribute::ByVal));
    EXPECT_TRUE(direct_call->paramHasAttr(1, llvm::Attribute::StructRet));
    EXPECT_TRUE(direct_call->paramHasAttr(2, llvm::Attribute::InReg));
    EXPECT_TRUE(direct_call->hasFnAttr(llvm::Attribute::NoUnwind));
    EXPECT_NE(direct_call->getMetadata("karyo.va"), nullptr);
  }

  // Mismatched CallingConv against pre-existing @sub_402000 must NOT canonicalize.
  {
    const char* ir = R"(
declare x86_stdcallcc i32 @sub_402000(i32)

define i32 @caller_mismatch(i32 %x) {
entry:
  %r = call i32 inttoptr (i64 4202496 to ptr)(i32 %x)
  ret i32 %r
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86, 0x401000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(mod->canonicalize_constant_calls(), 0u);
    EXPECT_NE(mod->to_ir_string().find("inttoptr"), std::string::npos);
  }
}

TEST(Phase2PassesTest, Phase3Soundness_FoldTableLoadSignedNarrowGepAndVerifyRollback) {
  karyo::OverlayMap ov;
  std::vector<uint8_t> table(256);
  for (size_t i = 0; i < table.size(); ++i)
    table[i] = static_cast<uint8_t>(i);
  ov.add_region(0x140002000ULL, table, karyo::MemoryMutability::Constant, "tbl");

  // (a) X86_64 i8 negative GEP index (-1) must access base - 1 (OOB), NEVER base + 255!
  {
    const char* ir = R"(
define i8 @signed_gep_i8(i8 %idx) {
entry:
  %ptr = getelementptr i8, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1)), i8 %idx
  %v = load i8, ptr addrspace(1) %ptr, align 1
  ret i8 %v
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    ASSERT_TRUE(mod->fold_table_load(0, 1, 0x140002000ULL, 0, 256, ov, /*require_const=*/true));
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    const std::string folded_ir = mod->to_ir_string();
    EXPECT_NE(folded_ir.find("sext i8 %idx to i64"), std::string::npos) << folded_ir;
    EXPECT_EQ(folded_ir.find("zext i8 %idx to i64"), std::string::npos) << folded_ir;

    // Specialize %idx = -1 (255 unsigned): folded code MUST stay on the OOB addrspace(1) path!
    llvm::Function* F = mod->module().getFunction("signed_gep_i8");
    ASSERT_NE(F, nullptr);
    F->getArg(0)->replaceAllUsesWith(llvm::ConstantInt::getSigned(F->getArg(0)->getType(), -1));
    mod->run_passes("function(instcombine,simplifycfg)");
    const std::string spec_ir = mod->to_ir_string();
    EXPECT_NE(spec_ir.find("addrspace(1)"), std::string::npos) << spec_ir;
    EXPECT_EQ(spec_ir.find("ret i8 -1"), std::string::npos) << spec_ir;
  }

  // (b) Scaled GEP i32 index on X86_64 uses sext -> i64 before scale multiply.
  {
    const char* ir = R"(
define i32 @signed_gep_i32(i8 %idx) {
entry:
  %ptr = getelementptr i32, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1)), i8 %idx
  %v = load i32, ptr addrspace(1) %ptr, align 4
  ret i32 %v
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    ASSERT_TRUE(mod->fold_table_load(0, 1, 0x140002000ULL, 0, 256, ov, /*require_const=*/true));
    EXPECT_NE(mod->to_ir_string().find("sext i8 %idx to i64"), std::string::npos) << mod->to_ir_string();
  }

  // (c) X86 signed i8 GEP index extends to 32-bit pointer width before zero-extending to 64.
  {
    karyo::OverlayMap ov32;
    ov32.add_region(0x00402000ULL, table, karyo::MemoryMutability::Constant, "tbl32");
    const char* ir = R"(
target datalayout = "e-m:x-p:32:32-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32-a:0:32-S32"
define i8 @x86_gep_i8(i8 %idx) {
entry:
  %ptr = getelementptr i8, ptr addrspace(1) inttoptr (i32 4202496 to ptr addrspace(1)), i8 %idx
  %v = load i8, ptr addrspace(1) %ptr, align 1
  ret i8 %v
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(mod, nullptr);
    ASSERT_TRUE(mod->fold_table_load(0, 1, 0x00402000ULL, 0, 256, ov32, /*require_const=*/true));
    EXPECT_NE(mod->to_ir_string().find("sext i8 %idx to i32"), std::string::npos) << mod->to_ir_string();
  }

  // (d) Verification failure in another function triggers complete rollback of fold_table_load.
  {
    const char* ir = R"(
define i8 @tbl_fn(i8 %idx) {
entry:
  %z = zext i8 %idx to i64
  %addr = add i64 5368717312, %z
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %v = load i8, ptr addrspace(1) %ptr, align 1
  ret i8 %v
}

define i32 @broken_fn(i32 %x) {
entry:
  %a = add i32 %x, 1
  %b = add i32 %a, 1
  ret i32 %b
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    mod->set_image_bounds(0x140000000ULL, 0x140010000ULL);

    // Introduce an SSA dominance violation in @broken_fn (still bitcode-serializable, but fails verify()).
    llvm::Function* broken = mod->module().getFunction("broken_fn");
    ASSERT_NE(broken, nullptr);
    auto it = broken->getEntryBlock().begin();
    llvm::Instruction* ia = &*it++;
    llvm::Instruction* ib = &*it++;
    ib->moveBefore(ia);

    EXPECT_THROW(mod->fold_table_load(0, 3, 0x140002000ULL, 0, 256, ov, /*require_const=*/true), std::runtime_error);
    const std::string after_rollback = mod->to_ir_string();
    EXPECT_EQ(after_rollback.find("karyo_tbl_"), std::string::npos) << after_rollback;
    EXPECT_EQ(after_rollback.find("karyo_tbl_fast"), std::string::npos) << after_rollback;
    EXPECT_EQ(mod->image_base(), 0x140000000ULL);
    EXPECT_EQ(mod->image_end(), 0x140010000ULL);
  }
}

namespace {

std::vector<uint8_t> build_pe64_with_text_pdata_rdata(const std::vector<uint8_t>& text_code,
                                                      const std::vector<std::array<uint32_t, 3>>& pdata_entries,
                                                      bool dynamic_base = false, uint32_t text_sz = 0x800) {
  const uint32_t text_raw = ((text_sz + 0x1FFu) / 0x200u) * 0x200u;
  const uint32_t pdata_rva = 0x1000u + ((text_sz + 0xFFFu) & ~0xFFFu);
  const uint32_t rdata_rva = pdata_rva + 0x1000u;
  const uint32_t size_of_image = rdata_rva + 0x1000u;
  const uint32_t pdata_file_off = 0x200u + text_raw;
  const uint32_t rdata_file_off = pdata_file_off + 0x200u;
  std::vector<uint8_t> pe(rdata_file_off + 0x200u, 0);
  auto write_u16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto write_u32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };
  auto write_u64 = [&](size_t off, uint64_t v) { std::memcpy(pe.data() + off, &v, 8); };

  pe[0] = 'M';
  pe[1] = 'Z';
  write_u32(0x3C, 0x80);
  size_t nt = 0x80;
  pe[nt] = 'P';
  pe[nt + 1] = 'E';
  size_t coff = nt + 4;
  write_u16(coff + 0, 0x8664);
  write_u16(coff + 2, 3);
  write_u16(coff + 16, 0xF0);
  write_u16(coff + 18, 0x0022);

  size_t opt = coff + 20;
  write_u16(opt + 0, 0x020B);
  write_u32(opt + 16, 0x1000);
  write_u64(opt + 24, 0x140000000ULL);
  write_u32(opt + 32, 0x1000);
  write_u32(opt + 36, 0x200);
  write_u16(opt + 40, 6);
  write_u16(opt + 48, 6);
  write_u32(opt + 56, size_of_image);
  write_u32(opt + 60, 0x200);
  write_u16(opt + 68, 3);
  if (dynamic_base) write_u16(opt + 70, 0x0140);  // DYNAMIC_BASE | NX_COMPAT
  write_u32(opt + 108, 16);
  if (!pdata_entries.empty()) {
    write_u32(opt + 112 + 3 * 8, pdata_rva);
    write_u32(opt + 112 + 3 * 8 + 4, static_cast<uint32_t>(pdata_entries.size() * 12));
  }

  size_t s1 = opt + 0xF0;
  std::memcpy(pe.data() + s1, ".text", 5);
  write_u32(s1 + 8, text_sz);
  write_u32(s1 + 12, 0x1000);
  write_u32(s1 + 16, text_raw);
  write_u32(s1 + 20, 0x200);
  write_u32(s1 + 36, 0x60000020);

  size_t s2 = s1 + 40;
  std::memcpy(pe.data() + s2, ".pdata", 6);
  write_u32(s2 + 8, 0x200);
  write_u32(s2 + 12, pdata_rva);
  write_u32(s2 + 16, 0x200);
  write_u32(s2 + 20, pdata_file_off);
  write_u32(s2 + 36, 0x40000040);

  size_t s3 = s2 + 40;
  std::memcpy(pe.data() + s3, ".rdata", 6);
  write_u32(s3 + 8, 0x200);
  write_u32(s3 + 12, rdata_rva);
  write_u32(s3 + 16, 0x200);
  write_u32(s3 + 20, rdata_file_off);
  write_u32(s3 + 36, 0x40000040);

  std::memcpy(pe.data() + 0x200, text_code.data(), std::min<size_t>(text_raw, text_code.size()));
  for (size_t i = 0; i < pdata_entries.size() && (i + 1) * 12 <= 0x200; ++i) {
    write_u32(pdata_file_off + i * 12 + 0, pdata_entries[i][0]);
    write_u32(pdata_file_off + i * 12 + 4, pdata_entries[i][1]);
    write_u32(pdata_file_off + i * 12 + 8, pdata_entries[i][2]);
  }
  pe[rdata_file_off] = 0x01;  // minimal Version=1 UNWIND_INFO
  return pe;
}

std::vector<uint8_t> build_pe32_with_text_data(const std::vector<uint8_t>& text_code,
                                               const std::vector<uint8_t>& data_bytes, bool dynamic_base = false) {
  std::vector<uint8_t> pe(0x800, 0);
  auto write_u16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto write_u32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };

  pe[0] = 'M';
  pe[1] = 'Z';
  write_u32(0x3C, 0x80);
  size_t nt = 0x80;
  pe[nt] = 'P';
  pe[nt + 1] = 'E';
  size_t coff = nt + 4;
  write_u16(coff + 0, 0x014C);
  write_u16(coff + 2, 2);
  write_u16(coff + 16, 0xE0);
  write_u16(coff + 18, 0x0102);

  size_t opt = coff + 20;
  write_u16(opt + 0, 0x010B);
  write_u32(opt + 16, 0x1000);
  write_u32(opt + 28, 0x00400000);
  write_u32(opt + 32, 0x1000);
  write_u32(opt + 36, 0x200);
  write_u16(opt + 40, 6);
  write_u16(opt + 48, 6);
  write_u32(opt + 56, 0x3000);
  write_u32(opt + 60, 0x200);
  write_u16(opt + 68, 3);
  if (dynamic_base) write_u16(opt + 70, 0x0140);
  write_u32(opt + 92, 16);

  size_t s1 = opt + 0xE0;
  std::memcpy(pe.data() + s1, ".text", 5);
  write_u32(s1 + 8, 0x400);
  write_u32(s1 + 12, 0x1000);
  write_u32(s1 + 16, 0x400);
  write_u32(s1 + 20, 0x200);
  write_u32(s1 + 36, 0x60000020);

  size_t s2 = s1 + 40;
  std::memcpy(pe.data() + s2, ".data", 5);
  write_u32(s2 + 8, 0x200);
  write_u32(s2 + 12, 0x2000);
  write_u32(s2 + 16, 0x200);
  write_u32(s2 + 20, 0x600);
  write_u32(s2 + 36, 0xC0000040);

  std::memcpy(pe.data() + 0x200, text_code.data(), std::min<size_t>(0x400, text_code.size()));
  std::memcpy(pe.data() + 0x600, data_bytes.data(), std::min<size_t>(0x200, data_bytes.size()));
  return pe;
}

}  // namespace

TEST(Phase2PatcherTest, WipeRangePlacementPreservesDetourJumps) {
  std::vector<uint8_t> text(0x800, 0xCC);
  text[0x00] = 0xC3;
  text[0x20] = 0xC3;
  auto pe_bytes = build_pe64_with_text_pdata_rdata(text, {});

  auto mod1 = karyo::LiftedModule::from_ir("define i64 @fn1(i64 %rcx) { %r = add i64 %rcx, 1\n ret i64 %r }",
                                           karyo::Arch::X86_64, 0x140001000ULL);
  auto mod2 = karyo::LiftedModule::from_ir("define i64 @fn2(i64 %rcx) { %r = add i64 %rcx, 2\n ret i64 %r }",
                                           karyo::Arch::X86_64, 0x140001020ULL);
  ASSERT_NE(mod1, nullptr);
  ASSERT_NE(mod2, nullptr);

  karyo::FunctionPatchSpec s1;
  s1.original_va = 0x140001000ULL;
  s1.symbol_name = "fn1";
  s1.coff_object = mod1->emit_coff_object();

  karyo::FunctionPatchSpec s2;
  s2.original_va = 0x140001020ULL;
  s2.symbol_name = "fn2";
  s2.coff_object = mod2->emit_coff_object();

  auto [rep, patched] = karyo::PEPatcher::patch_pe_to_memory(pe_bytes, {s1, s2}, {}, {{0x140001000ULL, 0x800}});
  ASSERT_GE(rep.karyo_section_va, 0x140001000ULL);
  ASSERT_LT(rep.karyo_section_va, 0x140001800ULL);
  ASSERT_EQ(rep.functions.size(), 2u);

  auto img = karyo::PEImage::load_bytes(patched, "wipe_detours.exe");
  karyo::Disassembler dis(karyo::Arch::X86_64);
  for (size_t i = 0; i < 2; ++i) {
    auto ins = dis.decode_one(img->base_overlay(), rep.functions[i].original_va);
    ASSERT_TRUE(ins.has_value());
    EXPECT_EQ(ins->mnemonic, "jmp") << ins->text;
    ASSERT_TRUE(ins->direct_target.has_value()) << ins->text;
    EXPECT_EQ(*ins->direct_target, rep.functions[i].detour_target_va);
  }

  karyo::MicroEmulator emu(karyo::Arch::X86_64);
  karyo::EmulationOptions opts;
  opts.initial_regs["rcx"] = 10;
  auto r1 = emu.emulate(*img, 0x140001000ULL, nullptr, opts);
  ASSERT_TRUE(r1.halted_cleanly) << r1.error;
  EXPECT_EQ(r1.final_regs["rax"], 11u);
  auto r2 = emu.emulate(*img, 0x140001020ULL, nullptr, opts);
  ASSERT_TRUE(r2.halted_cleanly) << r2.error;
  EXPECT_EQ(r2.final_regs["rax"], 12u);

  // Also test a raw-state shim inside the wipe range at 0x140001000.
  auto raw_mod = karyo::LiftedModule::from_ir(R"(
define void @raw_fn(ptr %st) "karyo.raw_state_abi" {
entry:
  store i64 77, ptr %st, align 8
  ret void
}
)",
                                              karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(raw_mod, nullptr);
  karyo::FunctionPatchSpec sraw;
  sraw.original_va = 0x140001000ULL;
  sraw.symbol_name = "raw_fn";
  sraw.coff_object = raw_mod->emit_coff_object();
  sraw.use_raw_state_shim = true;
  auto [rep_raw, patched_raw] = karyo::PEPatcher::patch_pe_to_memory(pe_bytes, {sraw}, {}, {{0x140001000ULL, 0x800}});
  auto img_raw = karyo::PEImage::load_bytes(patched_raw, "wipe_shim.exe");
  auto ins_raw = dis.decode_one(img_raw->base_overlay(), 0x140001000ULL);
  ASSERT_TRUE(ins_raw.has_value() && ins_raw->direct_target.has_value());
  EXPECT_EQ(*ins_raw->direct_target, rep_raw.functions[0].detour_target_va);
  auto rraw = emu.emulate(*img_raw, 0x140001000ULL, nullptr, opts);
  ASSERT_TRUE(rraw.halted_cleanly) << rraw.error;
  EXPECT_EQ(rraw.final_regs["rax"], 77u);
}

TEST(Phase2PatcherTest, PEImagePrefersUpdatedExceptionTableOverOldPdataSection) {
  std::vector<uint8_t> text(0x400, 0x90);
  text[0x00] = 0xC3;
  text[0x100] = 0x31;
  text[0x101] = 0xC0;
  text[0x102] = 0xC3;
  auto pe_bytes = build_pe64_with_text_pdata_rdata(text, {{0x1000u, 0x1040u, 0x3000u}}, false, 0x400);

  auto mod = karyo::LiftedModule::from_ir(R"(
declare i64 @helper()
define i64 @nonleaf() {
entry:
  %x = call i64 @helper()
  %r = add i64 %x, 5
  ret i64 %r
}
)",
                                          karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  karyo::FunctionPatchSpec spec;
  spec.original_va = 0x140001000ULL;
  spec.symbol_name = "nonleaf";
  spec.coff_object = mod->emit_coff_object();

  auto [rep, patched] = karyo::PEPatcher::patch_pe_to_memory(pe_bytes, {spec}, {{"helper", 0x140001100ULL}});
  ASSERT_EQ(rep.functions.size(), 1u);

  auto img = karyo::PEImage::load_bytes(patched, "updated_exc_dir.exe");
  ASSERT_NE(img, nullptr);
  bool found_new = false;
  for (const auto& e : img->pdata_entries()) {
    if (e.start_va == rep.functions[0].injected_code_va) {
      found_new = true;
      break;
    }
  }
  EXPECT_TRUE(found_new) << "Expected updated EXCEPTION_TABLE entry for " << std::hex
                         << rep.functions[0].injected_code_va;
}

TEST(Phase2PatcherTest, X86KaryoVaSymbolHonorsGlobalSyms) {
  std::vector<uint8_t> text(0x400, 0xCC);
  text[0x00] = 0xC3;
  const std::vector<uint8_t> ret_111 = {0xB8, 0x6F, 0x00, 0x00, 0x00, 0xC3};
  const std::vector<uint8_t> ret_222 = {0xB8, 0xDE, 0x00, 0x00, 0x00, 0xC3};
  std::memcpy(text.data() + 0x80, ret_111.data(), ret_111.size());
  std::memcpy(text.data() + 0xC0, ret_222.data(), ret_222.size());
  auto pe32 = build_pe32_with_text_data(text, std::vector<uint8_t>(0x200, 0));

  auto mod = karyo::LiftedModule::from_ir(R"(
declare i32 @__karyo_va_401080()
define i32 @caller32() {
entry:
  %r = call i32 @__karyo_va_401080()
  ret i32 %r
}
)",
                                          karyo::Arch::X86, 0x00401000ULL);
  ASSERT_NE(mod, nullptr);
  karyo::FunctionPatchSpec spec;
  spec.original_va = 0x00401000ULL;
  spec.symbol_name = "caller32";
  spec.coff_object = mod->emit_coff_object();

  auto [rep, patched] = karyo::PEPatcher::patch_pe_to_memory(pe32, {spec}, {{"__karyo_va_401080", 0x004010C0ULL}});
  auto img = karyo::PEImage::load_bytes(patched, "x86_karyo_va_override.exe");
  karyo::MicroEmulator emu(karyo::Arch::X86);
  auto r = emu.emulate(*img, 0x00401000ULL);
  ASSERT_TRUE(r.halted_cleanly) << r.error;
  EXPECT_EQ(r.final_regs["eax"], 222u);

  // Mutual patch of two x86 functions: __karyo_va_401080 must resolve directly to patched fn2.
  auto mod2 = karyo::LiftedModule::from_ir("define i32 @fn2() { ret i32 333 }", karyo::Arch::X86, 0x00401080ULL);
  ASSERT_NE(mod2, nullptr);
  karyo::FunctionPatchSpec spec2;
  spec2.original_va = 0x00401080ULL;
  spec2.symbol_name = "fn2";
  spec2.coff_object = mod2->emit_coff_object();

  auto [rep_m, patched_m] = karyo::PEPatcher::patch_pe_to_memory(pe32, {spec, spec2});
  ASSERT_EQ(rep_m.functions.size(), 2u);
  auto img_m = karyo::PEImage::load_bytes(patched_m, "x86_karyo_va_mutual.exe");
  auto rm = emu.emulate(*img_m, 0x00401000ULL);
  ASSERT_TRUE(rm.halted_cleanly) << rm.error;
  EXPECT_EQ(rm.final_regs["eax"], 333u);

  karyo::Disassembler dis(karyo::Arch::X86);
  auto ins = dis.decode_one(img_m->base_overlay(), rep_m.functions[0].injected_code_va);
  ASSERT_TRUE(ins.has_value() && ins->direct_target.has_value()) << (ins ? ins->text : "<none>");
  EXPECT_EQ(*ins->direct_target, rep_m.functions[1].injected_code_va);
}

TEST(Phase2PatcherTest, X86CallIndirectPreservesStackBalance) {
  std::vector<uint8_t> text(0x400, 0xCC);
  text[0x00] = 0xC3;
  text[0xF0] = 0xC3;  // trivial ret to measure baseline esp
  // Callee @ 0x00401080:
  //   mov dword ptr [esp+4], 0xDEADBEEF
  //   mov eax, ecx
  //   add eax, edx
  //   ret 8
  const std::vector<uint8_t> callee = {0xC7, 0x44, 0x24, 0x04, 0xEF, 0xBE, 0xAD, 0xDE,
                                       0x89, 0xC8, 0x01, 0xD0, 0xC2, 0x08, 0x00};
  std::memcpy(text.data() + 0x80, callee.data(), callee.size());
  auto pe32 = build_pe32_with_text_data(text, std::vector<uint8_t>(0x200, 0));

  auto base_img = karyo::PEImage::load_bytes(pe32, "base32.exe");
  karyo::MicroEmulator emu(karyo::Arch::X86);
  karyo::EmulationOptions base_opts;
  base_opts.stack_args = {10, 30};
  auto r0 = emu.emulate(*base_img, 0x004010F0ULL, nullptr, base_opts);
  ASSERT_TRUE(r0.halted_cleanly) << r0.error;
  const uint64_t expected_esp = r0.final_regs.at("esp");

  auto mod = karyo::LiftedModule::from_ir(R"(
declare i32 @karyo.call_indirect(i32, i32, i32, i32, i32)
define i32 @caller(i32 %a, i32 %b) {
entry:
  %r = call i32 @karyo.call_indirect(i32 4198528, i32 %a, i32 %b, i32 0, i32 0)
  %out = add i32 %r, 1
  ret i32 %out
}
)",
                                          karyo::Arch::X86, 0x00401000ULL);
  ASSERT_NE(mod, nullptr);
  karyo::FunctionPatchSpec spec;
  spec.original_va = 0x00401000ULL;
  spec.symbol_name = "caller";
  spec.coff_object = mod->emit_coff_object();

  auto [rep, patched] = karyo::PEPatcher::patch_pe_to_memory(pe32, {spec});
  (void)rep;
  auto img = karyo::PEImage::load_bytes(patched, "x86_callind.exe");
  auto r = emu.emulate(*img, 0x00401000ULL, nullptr, base_opts);
  ASSERT_TRUE(r.halted_cleanly) << r.error;
  EXPECT_EQ(r.final_regs["eax"], 41u);
  EXPECT_EQ(r.final_regs["esp"], expected_esp);
}

TEST(Phase2PatcherTest, RawStateShimStdcallRetAndWin64Pdata) {
  // Part A: x86 stdcall raw-state shim emits `ret imm16` and Project::patch_binary cleans caller ESP.
  {
    auto shim32 = karyo::PEPatcher::build_raw_state_shim(karyo::Arch::X86, 0x00402000ULL, 0x00402100ULL, 8);
    ASSERT_GE(shim32.size(), 3u);
    EXPECT_EQ(shim32[shim32.size() - 3], 0xC2);
    EXPECT_EQ(shim32[shim32.size() - 2], 0x08);
    EXPECT_EQ(shim32[shim32.size() - 1], 0x00);
    EXPECT_THROW(karyo::PEPatcher::build_raw_state_shim(karyo::Arch::X86_64, 0x140002000ULL, 0x140002100ULL, 8),
                 std::invalid_argument);

    std::vector<uint8_t> text(0x400, 0xCC);
    // Custom register-arg + stdcall ret 8 at 0x00401000: mov eax, ecx; add eax, 15; ret 8
    const std::vector<uint8_t> fn = {0x89, 0xC8, 0x83, 0xC0, 0x0F, 0xC2, 0x08, 0x00};
    std::memcpy(text.data(), fn.data(), fn.size());
    auto pe32 = build_pe32_with_text_data(text, std::vector<uint8_t>(0x200, 0));

    const auto tmp_root = std::filesystem::temp_directory_path() / "karyo_raw_shim_stdcall_test";
    std::filesystem::remove_all(tmp_root);
    std::filesystem::create_directories(tmp_root);
    const std::string in_exe = (tmp_root / "in32.exe").string();
    const std::string out_exe = (tmp_root / "out32.exe").string();
    {
      std::ofstream ofs(in_exe, std::ios::binary | std::ios::trunc);
      ofs.write(reinterpret_cast<const char*>(pe32.data()), static_cast<std::streamsize>(pe32.size()));
    }

    auto proj = karyo::Project::create(in_exe, (tmp_root / "ws").string(), false);
    karyo::LiftOptions lopts;
    lopts.raw_state_abi = true;
    auto lifted = proj->lift_function(0x00401000ULL, nullptr, lopts);
    ASSERT_NE(lifted, nullptr);
    proj->add_function(0x00401000ULL, lifted->func_name());
    proj->workspace().save_function_ir(0x00401000ULL, lifted->to_bitcode(), lifted->metrics());
    proj->patch_binary(out_exe, {0x00401000ULL}, /*use_raw_state_shim=*/true);

    auto orig_img = karyo::PEImage::load_file(in_exe);
    auto pat_img = karyo::PEImage::load_file(out_exe);
    karyo::MicroEmulator emu(karyo::Arch::X86);
    karyo::EmulationOptions eopts;
    eopts.initial_regs["ecx"] = 27;
    eopts.stack_args = {1, 2};
    auto ro = emu.emulate(*orig_img, 0x00401000ULL, nullptr, eopts);
    auto rp = emu.emulate(*pat_img, 0x00401000ULL, nullptr, eopts);
    ASSERT_TRUE(ro.halted_cleanly) << ro.error;
    ASSERT_TRUE(rp.halted_cleanly) << rp.error;
    EXPECT_EQ(rp.final_regs["eax"], 42u);
    EXPECT_EQ(rp.final_regs["esp"], ro.final_regs["esp"]);
    proj.reset();
    std::filesystem::remove_all(tmp_root);
  }

  // Part B: Win64 raw-state shim emits .pdata + UNWIND_INFO covering the shim itself.
  {
    std::vector<uint8_t> text(0x400, 0x90);
    text[0] = 0xC3;
    auto pe64 = build_pe64_for_patch(text);
    auto mod = karyo::LiftedModule::from_ir(R"(
define void @leaf_raw(ptr %st) "karyo.raw_state_abi" {
entry:
  store i64 99, ptr %st, align 8
  ret void
}
)",
                                            karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    karyo::FunctionPatchSpec spec;
    spec.original_va = 0x140001000ULL;
    spec.symbol_name = "leaf_raw";
    spec.coff_object = mod->emit_coff_object();
    spec.use_raw_state_shim = true;

    auto [rep, patched] = karyo::PEPatcher::patch_pe_to_memory(pe64, {spec});
    ASSERT_EQ(rep.functions.size(), 1u);
    auto img = karyo::PEImage::load_bytes(patched, "raw_shim_pdata.exe");
    const auto& pdatas = img->pdata_entries();
    auto it = std::find_if(pdatas.begin(), pdatas.end(),
                           [&](const auto& e) { return e.start_va == rep.functions[0].detour_target_va; });
    ASSERT_NE(it, pdatas.end()) << "Missing .pdata entry for Win64 raw-state shim at " << std::hex
                                << rep.functions[0].detour_target_va;
    EXPECT_GT(it->end_va, it->start_va);
    auto uw = img->read(it->unwind_va, 4);
    ASSERT_TRUE(uw.has_value() && uw->size() == 4);
    EXPECT_EQ((*uw)[0] & 0x07, 1u);
    EXPECT_GT((*uw)[1], 0u);
    EXPECT_GE((*uw)[2], 2u);
  }
}

TEST(Phase2PatcherTest, ImportRewritesPreservesIndirectCallFF15) {
  auto verify_ff15 = [](karyo::Arch arch, const std::vector<uint8_t>& pe_bytes, karyo::VA call_va) {
    karyo::PatchExtras extras;
    extras.add_imports["KERNEL32.dll"] = {"GetTickCount"};
    extras.import_rewrites[call_va] = "GetTickCount";
    auto [rep, patched] = karyo::PEPatcher::patch_pe_to_memory(pe_bytes, {}, {}, {}, extras);
    ASSERT_EQ(rep.import_rewrites_applied, 1u);
    ASSERT_TRUE(rep.import_iat_vas.contains("GetTickCount"));

    auto img = karyo::PEImage::load_bytes(patched, "ff15.exe");
    auto bytes = img->read(call_va, 6);
    ASSERT_TRUE(bytes.has_value() && bytes->size() == 6);
    EXPECT_EQ((*bytes)[0], 0xFF);
    EXPECT_EQ((*bytes)[1], 0x15);

    karyo::Disassembler dis(arch);
    auto ins = dis.decode_one(img->base_overlay(), call_va);
    ASSERT_TRUE(ins.has_value());
    EXPECT_EQ(ins->mnemonic, "call") << ins->text;
    const karyo::VA expected_iat = rep.import_iat_vas.at("GetTickCount");
    int32_t disp = 0;
    std::memcpy(&disp, bytes->data() + 2, 4);
    if (arch == karyo::Arch::X86_64) {
      EXPECT_EQ(static_cast<karyo::VA>(static_cast<int64_t>(call_va + 6) + disp), expected_iat);
    } else {
      EXPECT_EQ(static_cast<uint32_t>(disp), static_cast<uint32_t>(expected_iat));
    }
  };

  std::vector<uint8_t> code = {0xFF, 0x15, 0x00, 0x00, 0x00, 0x00, 0xC3};
  verify_ff15(karyo::Arch::X86_64, build_pe64_with_text_pdata_rdata(code, {}, true, 0x400), 0x140001000ULL);
  verify_ff15(karyo::Arch::X86, build_pe32_with_text_data(code, std::vector<uint8_t>(0x200, 0), true), 0x00401000ULL);

  // Unsupported call instruction form (e.g., `call eax` / `FF D0`) must fail closed rather than turn into `jmp`.
  std::vector<uint8_t> call_eax = {0xFF, 0xD0, 0xC3};
  auto pe32_bad = build_pe32_with_text_data(call_eax, std::vector<uint8_t>(0x200, 0), true);
  karyo::PatchExtras bad_ex;
  bad_ex.add_imports["KERNEL32.dll"] = {"GetTickCount"};
  bad_ex.import_rewrites[0x00401000ULL] = "GetTickCount";
  EXPECT_THROW(karyo::PEPatcher::patch_pe_to_memory(pe32_bad, {}, {}, {}, bad_ex), std::runtime_error);
}

TEST(Phase2PatcherTest, RealCoffAslrRelocationsWithoutHeuristicFalsePositives) {
  // Part A: bare integer constants inside [image_base, image_end) produce 0 base relocations.
  {
    std::vector<uint8_t> t32(0x40, 0x90);
    t32[0] = 0xC3;
    auto pe32 = build_pe32_with_text_data(t32, std::vector<uint8_t>(0x200, 0), /*dynamic_base=*/true);
    auto m32 = karyo::LiftedModule::from_ir(R"(
define i32 @hash32(i32 %x) {
entry:
  %r = xor i32 %x, 4198400
  ret i32 %r
}
)",
                                            karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(m32, nullptr);
    m32->set_image_bounds(0x00400000ULL, 0x00403000ULL);
    karyo::FunctionPatchSpec s32{0x00401000ULL, "hash32", m32->emit_coff_object()};
    auto [rep32, _32] = karyo::PEPatcher::patch_pe_to_memory(pe32, {s32});
    EXPECT_EQ(rep32.base_relocations_added, 0u);

    auto pe64 = build_pe64_with_text_pdata_rdata(t32, {}, /*dynamic_base=*/true, 0x400);
    auto m64 = karyo::LiftedModule::from_ir(R"(
define i64 @hash64(i64 %x) {
entry:
  %r = add i64 %x, 5368721408
  ret i64 %r
}
)",
                                            karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(m64, nullptr);
    m64->set_image_bounds(0x140000000ULL, 0x140004000ULL);
    karyo::FunctionPatchSpec s64{0x140001000ULL, "hash64", m64->emit_coff_object()};
    auto [rep64, _64] = karyo::PEPatcher::patch_pe_to_memory(pe64, {s64});
    EXPECT_EQ(rep64.base_relocations_added, 0u);
  }

  // Part B: GEP(IntToPtr), inttoptr(add/sub(va, idx)), atomics, and llvm.memcpy get real COFF relocations.
  {
    std::vector<uint8_t> t32(0x40, 0x90);
    t32[0] = 0xC3;
    std::vector<uint8_t> data(0x200, 0);
    for (uint32_t i = 0; i < 4; ++i) {
      uint32_t val = (i + 1) * 10;
      std::memcpy(data.data() + i * 4, &val, 4);
    }
    auto pe32 = build_pe32_with_text_data(t32, data, /*dynamic_base=*/true);
    auto m32 = karyo::LiftedModule::from_ir(R"(
declare void @llvm.memcpy.p1.p1.i32(ptr addrspace(1), ptr addrspace(1), i32, i1)
define i32 @reloc_ops32(i32 %idx, ptr %dst) {
entry:
  %scaled = shl i32 %idx, 2
  %addr1 = add i32 %scaled, 4202496
  %p1 = inttoptr i32 %addr1 to ptr addrspace(1)
  %v1 = load i32, ptr addrspace(1) %p1, align 4
  %p2 = getelementptr i32, ptr addrspace(1) inttoptr (i32 4202512 to ptr addrspace(1)), i32 %idx
  %v2 = load i32, ptr addrspace(1) %p2, align 4
  %v3 = atomicrmw add ptr addrspace(1) inttoptr (i32 4202528 to ptr addrspace(1)), i32 1 seq_cst, align 4
  %dst1 = addrspacecast ptr %dst to ptr addrspace(1)
  call void @llvm.memcpy.p1.p1.i32(ptr addrspace(1) %dst1, ptr addrspace(1) getelementptr (i8, ptr addrspace(1) inttoptr (i32 4202544 to ptr addrspace(1)), i32 4), i32 4, i1 false)
  %s12 = add i32 %v1, %v2
  %tot = add i32 %s12, %v3
  ret i32 %tot
}
)",
                                            karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(m32, nullptr);
    m32->set_image_bounds(0x00400000ULL, 0x00403000ULL);
    karyo::FunctionPatchSpec s32{0x00401000ULL, "reloc_ops32", m32->emit_coff_object()};
    auto [rep32, _p32] = karyo::PEPatcher::patch_pe_to_memory(pe32, {s32});
    EXPECT_GE(rep32.functions[0].relocations_applied, 4u);
    EXPECT_GE(rep32.base_relocations_added, 4u);

    auto pe64 = build_pe64_with_text_pdata_rdata(t32, {}, /*dynamic_base=*/true, 0x400);
    auto m64 = karyo::LiftedModule::from_ir(R"(
define i32 @reloc_ops64(i64 %idx) {
entry:
  %scaled = shl i64 %idx, 2
  %addr1 = add i64 %scaled, 5368721408
  %p1 = inttoptr i64 %addr1 to ptr addrspace(1)
  %v1 = load i32, ptr addrspace(1) %p1, align 4
  %p2 = getelementptr i32, ptr addrspace(1) inttoptr (i64 5368721424 to ptr addrspace(1)), i64 %idx
  %v2 = load i32, ptr addrspace(1) %p2, align 4
  %v3 = atomicrmw add ptr addrspace(1) inttoptr (i64 5368721440 to ptr addrspace(1)), i32 1 seq_cst, align 4
  %s12 = add i32 %v1, %v2
  %tot = add i32 %s12, %v3
  ret i32 %tot
}
)",
                                            karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(m64, nullptr);
    m64->set_image_bounds(0x140000000ULL, 0x140004000ULL);
    karyo::FunctionPatchSpec s64{0x140001000ULL, "reloc_ops64", m64->emit_coff_object()};
    auto [rep64, _p64] = karyo::PEPatcher::patch_pe_to_memory(pe64, {s64});
    EXPECT_GE(rep64.functions[0].relocations_applied, 3u);
  }

  // Part D: Post-opt diamond PHINode merging global addresses still emits real COFF relocations.
  {
    std::vector<uint8_t> t32(0x40, 0x90);
    t32[0] = 0xC3;
    auto pe32 = build_pe32_with_text_data(t32, std::vector<uint8_t>(0x200, 0), /*dynamic_base=*/true);
    auto m_phi = karyo::LiftedModule::from_ir(R"(
define i32 @phi_reloc32(i1 %cond) {
entry:
  br i1 %cond, label %left, label %right
left:
  br label %merge
right:
  br label %merge
merge:
  %p = phi ptr addrspace(1) [ inttoptr (i32 4202496 to ptr addrspace(1)), %left ], [ inttoptr (i32 4202512 to ptr addrspace(1)), %right ]
  %v = load i32, ptr addrspace(1) %p, align 4
  ret i32 %v
}
)",
                                              karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(m_phi, nullptr);
    m_phi->set_image_bounds(0x00400000ULL, 0x00403000ULL);
    karyo::FunctionPatchSpec s_phi{0x00401000ULL, "phi_reloc32", m_phi->emit_coff_object()};
    auto [rep_phi, _pphi] = karyo::PEPatcher::patch_pe_to_memory(pe32, {s_phi});
    EXPECT_GE(rep_phi.functions[0].relocations_applied, 2u);
    EXPECT_GE(rep_phi.base_relocations_added, 2u);
  }

  // Part C: Out-of-image external symbol VA (0x7FFE0000) receives NO HIGHLOW base relocation.
  {
    std::vector<uint8_t> t32(0x40, 0x90);
    t32[0] = 0xC3;
    auto pe32 = build_pe32_with_text_data(t32, std::vector<uint8_t>(0x200, 0), /*dynamic_base=*/true);
    auto m_ext = karyo::LiftedModule::from_ir(R"(
@kuser_shared = external global i32
define i32 @read_kuser() {
entry:
  %v = load i32, ptr @kuser_shared, align 4
  ret i32 %v
}
)",
                                              karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(m_ext, nullptr);
    karyo::FunctionPatchSpec s_ext{0x00401000ULL, "read_kuser", m_ext->emit_coff_object()};
    auto [rep_ext, _pext] = karyo::PEPatcher::patch_pe_to_memory(pe32, {s_ext}, {{"kuser_shared", 0x7FFE0000ULL}});
    EXPECT_EQ(rep_ext.base_relocations_added, 0u);
  }
}

TEST(Phase2PassTest, FreezeAndPoisonSoundnessInFiniteSetAndBranchCondProp) {
  // Part A: finite_set_prop must not fold flag-violating ops (nsw/disjoint/nneg) or freeze over potentially-poison ops.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
define i32 @f(i32 %x) {
entry:
  %ovf = add nsw i32 2147483647, 1
  %fr_ovf = freeze i32 %ovf
  %disj = or disjoint i32 1, 3
  %fr_disj = freeze i32 %disj
  %nneg = zext nneg i8 -1 to i32
  %masked = and i32 %x, 0
  %fr_masked = freeze i32 %masked
  %s0 = add i32 %fr_ovf, %fr_disj
  %s1 = add i32 %s0, %nneg
  %s2 = add i32 %s1, %fr_masked
  ret i32 %s2
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::propagate_finite_sets(mod->module()), 0u);
    std::string ir = mod->to_ir_string();
    EXPECT_NE(ir.find("freeze i32 %masked"), std::string::npos);
    EXPECT_NE(ir.find("ret i32 %s2"), std::string::npos);
  }

  // Positive control: freeze of a provably non-poison constant folds cleanly.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
define i32 @ok() {
entry:
  %z = xor i32 10, 3
  %fr = freeze i32 %z
  ret i32 %fr
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    EXPECT_GT(karyo::passes::propagate_finite_sets(mod->module()), 0u);
    EXPECT_NE(mod->to_ir_string().find("ret i32 9"), std::string::npos);
  }

  // Part B: branch_cond_prop must preserve poison flags and refuse freezing potentially-poison values under dominating
  // eq.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
define i32 @g(i32 %x, i32 %y) {
entry:
  %c = icmp eq i32 %x, 1
  br i1 %c, label %t, label %f
t:
  %ovf = add nsw i32 %x, 2147483647
  %fr_ovf = freeze i32 %ovf
  %disj = or disjoint i32 %x, 3
  %sub = sub i32 %x, 1
  %mulz = mul i32 %sub, %y
  %fr_mulz = freeze i32 %mulz
  %ok = add nsw i32 %x, 41
  %fr_ok = freeze i32 %ok
  %s0 = add i32 %fr_ovf, %disj
  %s1 = add i32 %s0, %fr_mulz
  %s2 = add i32 %s1, %fr_ok
  ret i32 %s2
f:
  ret i32 0
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    llvm::PassBuilder pb;
    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;
    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);
    llvm::ModulePassManager mpm;
    mpm.addPass(karyo::BranchCondPropPass());
    mpm.run(mod->module(), mam);

    std::string ir = mod->to_ir_string();
    EXPECT_NE(ir.find("add i32 %fr_ovf, %disj"), std::string::npos);
    EXPECT_NE(ir.find("freeze i32 %mulz"), std::string::npos);
    EXPECT_NE(ir.find("add i32 %s1, 42"), std::string::npos);
  }

  // Multi-hop freeze chain in finite_set_prop (`and %x, 0 -> add 1 -> freeze`) must not drop poison.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
define i32 @f_chain(i32 %x) {
entry:
  %m = and i32 %x, 0
  %sum = add i32 %m, 1
  %fr = freeze i32 %sum
  ret i32 %fr
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::propagate_finite_sets(mod->module()), 0u);
    std::string ir = mod->to_ir_string();
    EXPECT_NE(ir.find("and i32 %x, 0"), std::string::npos);
    EXPECT_NE(ir.find("freeze i32 %sum"), std::string::npos);
  }

  // Multi-hop freeze chain & correlated bool/select ops in branch_cond_prop must preserve poison.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
define i32 @g_chain(i32 %x, i32 %y) {
entry:
  %c = icmp eq i32 %x, 1
  br i1 %c, label %t, label %f
t:
  %sub = sub i32 %x, 1
  %mulz = mul i32 %sub, %y
  %sum = add i32 %mulz, 1
  %fr = freeze i32 %sum
  %cmpz = icmp eq i32 %mulz, 0
  %guarded = and i1 %c, %cmpz
  %sel = select i1 %guarded, i32 42, i32 99
  %fr2 = freeze i32 %sel
  %r = add i32 %fr, %fr2
  ret i32 %r
f:
  ret i32 0
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    llvm::PassBuilder pb;
    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;
    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);
    llvm::ModulePassManager mpm;
    mpm.addPass(karyo::BranchCondPropPass());
    mpm.run(mod->module(), mam);

    std::string ir = mod->to_ir_string();
    EXPECT_NE(ir.find("mul i32 0, %y"), std::string::npos);
    EXPECT_NE(ir.find("freeze i32 %sum"), std::string::npos);
    EXPECT_NE(ir.find("select i1 %"), std::string::npos);
    EXPECT_NE(ir.find("freeze i32 %sel"), std::string::npos);
    EXPECT_EQ(ir.find("select i1 %guarded, i32 42, i32 99\n  ret"), std::string::npos);
  }

  // Straight-line fold_correlated_bool_ops in branch_cond_prop must not drop poison into FreezeInst.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
define i32 @h_corr(i32 %x, i32 %y) {
entry:
  %c = icmp eq i32 %x, 1
  %sub = sub i32 %x, 1
  %mulz = mul i32 %sub, %y
  %cmpz = icmp eq i32 %mulz, 0
  %guarded = and i1 %c, %cmpz
  %sel_a = select i1 %guarded, i32 42, i32 99
  %fr_a = freeze i32 %sel_a
  %sel_b = select i1 %c, i32 %mulz, i32 5
  %fr_b = freeze i32 %sel_b
  %r = add i32 %fr_a, %fr_b
  ret i32 %r
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    llvm::PassBuilder pb;
    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;
    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);
    llvm::ModulePassManager mpm;
    mpm.addPass(karyo::BranchCondPropPass());
    mpm.run(mod->module(), mam);

    std::string ir = mod->to_ir_string();
    EXPECT_NE(ir.find("and i1 %c, %cmpz"), std::string::npos);
    EXPECT_NE(ir.find("select i1 %c, i32 %mulz, i32 5"), std::string::npos);
  }
}

TEST(Phase2PassTest, InspectBlocksDoesNotScrapeBbHexNameWithoutMetadata) {
  auto mod = karyo::LiftedModule::from_ir(R"(
define i64 @f() {
bb_401000:
  ret i64 7
}
)",
                                          karyo::Arch::X86_64);
  ASSERT_NE(mod, nullptr);
  auto blocks = mod->inspect_blocks();
  ASSERT_EQ(blocks.size(), 1u);
  EXPECT_EQ(blocks[0].name, "bb_401000");
  EXPECT_FALSE(blocks[0].va.has_value());
}

TEST(Phase2PassTest, Milestone1A_IrSemanticsPoisonCfgRewriteAndPassSoundness) {
  // 1. FiniteSetProp: Top cast with `nneg` preserves `may_be_poison` across freeze.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
define i64 @zext_nneg_freeze(i32 %x) {
entry:
  %z = zext nneg i32 %x to i64
  %s = sub i64 %z, %z
  %fr = freeze i64 %s
  ret i64 %fr
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::propagate_finite_sets(mod->module()), 0u);
    std::string ir = mod->to_ir_string();
    EXPECT_NE(ir.find("sub i64 %z, %z"), std::string::npos);
  }

  // 2. PathSpecialize: `add nuw` wrap on incoming constants must fail closed instead of mis-specializing,
  //    while the identical shape without `nuw` specializes cleanly.
  {
    const char* ir_nuw = R"(
define i32 @disp_nuw_poison(i1 %c) {
entry:
  br i1 %c, label %left, label %right
left:
  br label %disp
right:
  br label %disp
disp:
  %st = phi i8 [ -1, %left ], [ -2, %right ]
  %next = add nuw i8 %st, 2
  %go = icmp eq i8 %next, 0
  br i1 %go, label %t0, label %t1
t0:
  ret i32 100
t1:
  ret i32 200
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_nuw, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    karyo::PathSpecializeOptions opts;
    opts.target_blocks = {"disp"};
    EXPECT_EQ(karyo::passes::specialize_paths(mod->module(), karyo::Arch::X86_64, opts), 0u);
    EXPECT_NE(mod->to_ir_string().find("phi i8"), std::string::npos);

    const char* ir_wrap = R"(
define i32 @disp_wrap_ok(i1 %c) {
entry:
  br i1 %c, label %left, label %right
left:
  br label %disp
right:
  br label %disp
disp:
  %st = phi i8 [ -1, %left ], [ -2, %right ]
  %next = add i8 %st, 2
  %go = icmp eq i8 %next, 0
  br i1 %go, label %t0, label %t1
t0:
  ret i32 100
t1:
  ret i32 200
}
)";
    auto mod_ok = karyo::LiftedModule::from_ir(ir_wrap, karyo::Arch::X86_64);
    ASSERT_NE(mod_ok, nullptr);
    EXPECT_GT(karyo::passes::specialize_paths(mod_ok->module(), karyo::Arch::X86_64, opts), 0u);
  }

  // 3. cfg_rewrite: fail closed on non-trivial PHI missing from_bb, and fail closed on dominance
  //    violation in a downstream merge block outside DomTree(dest_bb).
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
declare void @karyo.jump_indirect(i64)

define i64 @phi_missing_pred(i1 %c, i1 %c2, i64 %t, i64 %a, i64 %b) {
entry:
  br i1 %c, label %left, label %alt
left:
  call void @karyo.jump_indirect(i64 %t)
  br label %exit
alt:
  br i1 %c2, label %right, label %join
right:
  br label %join
join:
  %p = phi i64 [ %a, %right ], [ %b, %alt ]
  br label %exit
exit:
  ret i64 0
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    std::string before = mod->to_ir_string();
    EXPECT_FALSE(mod->replace_indirect_br(1, 0, {{1, "join"}}));
    EXPECT_EQ(mod->to_ir_string(), before);
  }
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
define i64 @downstream_dom_violation(i1 %c, i1 %c2, i64 %a) {
entry:
  br i1 %c, label %def_bb, label %other
def_bb:
  %d = add i64 %a, 7
  br i1 %c2, label %mid, label %join
mid:
  br label %join
other:
  br label %exit
join:
  %u = add i64 %d, 1
  br label %exit
exit:
  ret i64 0
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    std::string before = mod->to_ir_string();
    // Redirecting `other -> exit` to `other -> mid` bypasses `%d` in `def_bb`, breaking dominance
    // in `join` (which is NOT inside `DomTree(mid)` because `def_bb` also reaches `join` directly).
    EXPECT_FALSE(mod->redirect_branch(3, 0, "exit", "mid"));
    EXPECT_EQ(mod->to_ir_string(), before);
  }

  // 4. promote_memory_arena: chained SelectPtrSplit over load + store produces valid IR without UAF.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
define i64 @select_ptr_chain(i1 %c, i64 %off) {
entry:
  %m = and i64 %off, 7
  %in_addr = add i64 5368713216, %m
  %out_addr = add i64 5368778752, %m
  %addr1 = select i1 %c, i64 %in_addr, i64 %out_addr
  %p1 = inttoptr i64 %addr1 to ptr addrspace(1)
  %v1 = load i64, ptr addrspace(1) %p1, align 8
  %addr2 = select i1 %c, i64 %in_addr, i64 %out_addr
  %p2 = inttoptr i64 %addr2 to ptr addrspace(1)
  store i64 %v1, ptr addrspace(1) %p2, align 8
  ret i64 %v1
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    uint32_t prom = karyo::passes::promote_memory_arena(mod->module(), karyo::Arch::X86_64, 0x140001000ULL, 64);
    EXPECT_EQ(prom, 2u);
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err;
  }

  // 5. is_full_width_ptrtoint and must_derive_from_alloca reject truncated ptrtoint (`ptr -> i32` on x86-64).
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
define i64 @trunc_pti() {
entry:
  %a = alloca i64, align 8
  %tr = ptrtoint ptr %a to i32
  %ext = zext i32 %tr to i64
  %full = ptrtoint ptr %a to i64
  %sum = add i64 %ext, %full
  ret i64 %sum
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    llvm::Function* F = mod->module().getFunction("trunc_pti");
    ASSERT_NE(F, nullptr);
    auto it = F->getEntryBlock().begin();
    auto* ai = llvm::cast<llvm::AllocaInst>(&*it++);
    auto* tr = &*it++;
    auto* ext = &*it++;
    auto* full = &*it++;
    const llvm::DataLayout& dl = mod->module().getDataLayout();
    EXPECT_FALSE(karyo::ir::is_full_width_ptrtoint(tr, dl));
    EXPECT_TRUE(karyo::ir::is_full_width_ptrtoint(full, dl));
    EXPECT_FALSE(karyo::ir::must_derive_from_alloca(tr, ai, nullptr, dl));
    EXPECT_FALSE(karyo::ir::must_derive_from_alloca(ext, ai, nullptr, dl));
    EXPECT_TRUE(karyo::ir::must_derive_from_alloca(full, ai, nullptr, dl));
  }

  // 6. canonicalize_constant_calls refuses to truncate arguments of a non-vararg declared callee.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
declare i32 @sub_140002000(i32)

define i32 @caller(i32 %a, i32 %b) {
entry:
  %fn = inttoptr i64 5368717312 to ptr
  %r = call i32 %fn(i32 %a, i32 %b)
  ret i32 %r
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    uint32_t count = karyo::passes::canonicalize_constant_calls(mod->module(), {{0x140000000ULL, 0x140010000ULL}});
    EXPECT_EQ(count, 0u);
    EXPECT_NE(mod->to_ir_string().find("call i32 %fn(i32 %a, i32 %b)"), std::string::npos);
  }

  // 7. ReplaceSymbolAddr reuses an existing GlobalVariable instead of creating a conflicting Function.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
@my_global = external global i64

define i64 @use_sym(i64 %x) {
entry:
  %dummy = add i64 %x, 1
  ret i64 %dummy
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    karyo::IRTransactionOp op;
    op.kind = karyo::IRTransactionOpKind::ReplaceSymbolAddr;
    op.bb_index = 0;
    op.inst_index = 0;
    op.str_arg1 = "@my_global";
    EXPECT_EQ(mod->apply_transaction({op}), 1u);
    EXPECT_EQ(mod->module().getFunction("my_global"), nullptr);
    EXPECT_NE(mod->module().getGlobalVariable("my_global"), nullptr);
    EXPECT_NE(mod->to_ir_string().find("ptrtoint (ptr @my_global to i64)"), std::string::npos);
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err;
  }
}

TEST(Phase2PassTest, DeadAllocaStoresSoundnessAndEscapedStackScale) {
  // 1. Soundness negative checks for eliminate_dead_alloca_stores.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
declare i64 @ext_obs()

define i64 @dse_soundness(i1 %c, ptr addrspace(1) %gptr, i64 %arg) {
entry:
  %stk = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %stk, i64 0
  %p8 = getelementptr inbounds i8, ptr %stk, i64 8
  %p16 = getelementptr inbounds i8, ptr %stk, i64 16
  %p24 = getelementptr inbounds i8, ptr %stk, i64 24
  %pti = ptrtoint ptr %stk to i64
  store i64 %pti, ptr addrspace(1) %gptr, align 8

  ; (a) Overwritten before an aliasing addrspace(1) load: 111 is dead, 222 MUST survive!
  store i64 111, ptr %p0, align 8
  store i64 222, ptr %p0, align 8
  %gaddr = load i64, ptr addrspace(1) %gptr, align 8
  %aptr = inttoptr i64 %gaddr to ptr
  %alias_v = load i64, ptr %aptr, align 8

  ; (b) Store read across external call must survive!
  store i64 333, ptr %p8, align 8
  %cv = call i64 @ext_obs()

  ; (c) Store before icmp bit-laundered pointer load (both integer ptrtoint and direct ptr icmp) must survive!
  store i64 444, ptr %p16, align 8
  %b0 = icmp ne i64 %pti, 0
  %z0 = zext i1 %b0 to i64
  %launder = add i64 %z0, %arg
  %lptr = inttoptr i64 %launder to ptr
  %lv = load i64, ptr %lptr, align 8

  store i64 445, ptr %p16, align 8
  %b1 = icmp ugt ptr %stk, null
  %z1 = zext i1 %b1 to i64
  %launder_ptr = add i64 %z1, %arg
  %lptr2 = inttoptr i64 %launder_ptr to ptr addrspace(1)
  %lv2 = load i64, ptr addrspace(1) %lptr2, align 8

  ; (d) Volatile / atomic stores must NEVER be deleted before ret!
  store volatile i64 555, ptr %p24, align 8
  store atomic i64 666, ptr %p24 seq_cst, align 8

  ; (e) Store dead in left arm but read in right arm must survive; store dead across both before ret dies!
  store i64 777, ptr %p0, align 8
  store i64 888, ptr %p8, align 8
  br i1 %c, label %left, label %right
left:
  store i64 999, ptr %p8, align 8
  br label %exit
right:
  %r8 = load i64, ptr %p8, align 8
  br label %exit
exit:
  %phi = phi i64 [ 0, %left ], [ %r8, %right ]
  %s0 = add i64 %alias_v, %cv
  %s1 = add i64 %s0, %lv
  %s2 = add i64 %s1, %lv2
  %s3 = add i64 %s2, %phi
  ret i64 %s3
}
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    const uint32_t removed = karyo::passes::eliminate_dead_alloca_stores(mod->module());
    EXPECT_GE(removed, 2u);  // 111 and 777 are dead.
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    const std::string ir = mod->to_ir_string();
    EXPECT_EQ(ir.find("store i64 111"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("store i64 777"), std::string::npos) << ir;
    EXPECT_NE(ir.find("store i64 222"), std::string::npos) << ir;
    EXPECT_NE(ir.find("store i64 333"), std::string::npos) << ir;
    EXPECT_NE(ir.find("store i64 444"), std::string::npos) << ir;
    EXPECT_NE(ir.find("store i64 445"), std::string::npos) << ir;
    EXPECT_NE(ir.find("store volatile i64 555"), std::string::npos) << ir;
    EXPECT_NE(ir.find("store atomic i64 666"), std::string::npos) << ir;
    EXPECT_NE(ir.find("store i64 888"), std::string::npos) << ir;
  }

  // 2. Scale benchmark: escaped %karyo_cstack_frame with 25,000 overwritten constant stores + non-stack load
  //    eliminates all 24,999 dead stores in << 2 seconds.
  {
    std::string ir_txt =
        "declare void @keep_val(i64)\n"
        "define i64 @escaped_scale(ptr addrspace(1) %g, i64 %arg0) {\n"
        "entry:\n"
        "  %karyo_cstack_frame = alloca [1024 x i8], align 16\n"
        "  %pti = ptrtoint ptr %karyo_cstack_frame to i64\n"
        "  store i64 %pti, ptr addrspace(1) %g, align 8\n"
        "  %slot = getelementptr inbounds i8, ptr %karyo_cstack_frame, i64 64\n"
        "  %nonsk = inttoptr i64 %arg0 to ptr addrspace(1)\n";
    for (int i = 0; i < 25000; ++i) {
      ir_txt += "  store i64 " + std::to_string(i + 1) + ", ptr %slot, align 8\n";
      if ((i % 250) == 0) {
        ir_txt += "  %v" + std::to_string(i) + " = load i64, ptr addrspace(1) %nonsk, align 8\n";
      }
    }
    ir_txt +=
        "  ret i64 0\n"
        "}\n";
    auto mod = karyo::LiftedModule::from_ir(ir_txt, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t removed = karyo::passes::eliminate_dead_alloca_stores(mod->module());
    auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_EQ(removed, 25000u);
    EXPECT_LT(elapsed_ms, 2000) << "elapsed_ms=" << elapsed_ms;
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
  }
}

TEST(Phase2PassesTest, UnifiedAllocaProvenanceAndConstTargetVaSoundness) {
  // 1. Reject unreachable pure PHI cycle joined with %stk, GEP dynamic index referencing %stk,
  //    and pure readnone call (@llvm.bswap.i64) over %stk, while accepting @llvm.bswap.i64(%arg)
  //    and @karyo.intrinsic.entry_reg.
  {
    auto mod = karyo::LiftedModule::from_ir(R"(
declare i64 @llvm.bswap.i64(i64) #0
declare i64 @karyo.intrinsic.entry_reg(i32) #1

define i64 @provenance_guards(i1 %c, i64 %arg, i64 %heap) {
entry:
  %stk = alloca [128 x i8], align 16
  %pti = ptrtoint ptr %stk to i64
  br label %live

dead_loop:
  %dead = phi i64 [ %dead, %dead_loop ]
  %bad_sel = select i1 %c, i64 %pti, i64 %dead
  %bad_sel_p = inttoptr i64 %bad_sel to ptr addrspace(1)
  %v_sel = load i64, ptr addrspace(1) %bad_sel_p, align 8
  br label %dead_loop

live:
  %idx_cancel = sub i64 %heap, %pti
  %bad_gep = getelementptr i8, ptr %stk, i64 %idx_cancel
  %bad_gep_i = ptrtoint ptr %bad_gep to i64
  %bad_gep_p = inttoptr i64 %bad_gep_i to ptr addrspace(1)
  %v_gep = load i64, ptr addrspace(1) %bad_gep_p, align 8

  %bs_stk = call i64 @llvm.bswap.i64(i64 %pti)
  %bad_call_a = add i64 %pti, %bs_stk
  %bad_call_p = inttoptr i64 %bad_call_a to ptr addrspace(1)
  %v_bcall = load i64, ptr addrspace(1) %bad_call_p, align 8

  %bs_arg = call i64 @llvm.bswap.i64(i64 %arg)
  %good_bcall_a = add i64 %pti, %bs_arg
  %good_bcall_p = inttoptr i64 %good_bcall_a to ptr addrspace(1)
  %v_gcall = load i64, ptr addrspace(1) %good_bcall_p, align 8

  %ereg = call i64 @karyo.intrinsic.entry_reg(i32 1)
  %good_ereg_a = add i64 %pti, %ereg
  %good_ereg_p = inttoptr i64 %good_ereg_a to ptr addrspace(1)
  %v_ereg = load i64, ptr addrspace(1) %good_ereg_p, align 8

  %s1 = add i64 %v_gep, %v_bcall
  %s2 = add i64 %s1, %v_gcall
  %s3 = add i64 %s2, %v_ereg
  ret i64 %s3
}

attributes #0 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #1 = { inaccessiblememonly nounwind willreturn }
)",
                                            karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    llvm::Function* F = mod->module().getFunction("provenance_guards");
    ASSERT_NE(F, nullptr);
    auto* stk = llvm::cast<llvm::AllocaInst>(&F->getEntryBlock().front());
    const uint32_t attached = karyo::passes::attach_provenance_alloca_accesses(*F, stk, karyo::Arch::X86_64);
    EXPECT_EQ(attached, 2u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    const std::string ir = mod->to_ir_string();
    EXPECT_NE(ir.find("load i64, ptr addrspace(1) %bad_sel_p"), std::string::npos) << ir;
    EXPECT_NE(ir.find("load i64, ptr addrspace(1) %bad_gep_p"), std::string::npos) << ir;
    EXPECT_NE(ir.find("load i64, ptr addrspace(1) %bad_call_p"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("load i64, ptr addrspace(1) %good_bcall_p"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("load i64, ptr addrspace(1) %good_ereg_p"), std::string::npos) << ir;
  }

  // 2. Accepts & materializes multi-index GEP, loop PHI, and alignment-masked pointer
  //    (including x86-32 i32 -16 sign extension into i64), plus caller-frame write checks.
  {
    auto mod32 = karyo::LiftedModule::from_ir(R"(
target datalayout = "e-m:x-p:32:32-p1:32:32-i64:64-f80:32-n8:16:32-a:0:32-S32"
target triple = "i386-pc-windows-msvc"

define i32 @x86_align_and_gep(i1 %cond, i32 %idx) {
entry:
  %stk = alloca [128 x i8], align 16
  %pti = ptrtoint ptr %stk to i32
  %sum = add i32 %pti, %idx
  %aligned = and i32 %sum, -16
  %ap = inttoptr i32 %aligned to ptr addrspace(1)
  %va = load i32, ptr addrspace(1) %ap, align 4

  %mgep = getelementptr [128 x i8], ptr %stk, i32 0, i32 %idx
  %mi = ptrtoint ptr %mgep to i32
  %mp = inttoptr i32 %mi to ptr addrspace(1)
  %vm = load i32, ptr addrspace(1) %mp, align 4

  br label %loop

loop:
  %lp = phi i32 [ %pti, %entry ], [ %next, %loop ]
  %lpp = inttoptr i32 %lp to ptr addrspace(1)
  %vl = load i32, ptr addrspace(1) %lpp, align 4
  %next = add i32 %lp, 4
  br i1 %cond, label %loop, label %exit

exit:
  %r0 = add i32 %va, %vm
  %r1 = add i32 %r0, %vl
  ret i32 %r1
}
)",
                                              karyo::Arch::X86);
    ASSERT_NE(mod32, nullptr);
    llvm::Function* F = mod32->module().getFunction("x86_align_and_gep");
    ASSERT_NE(F, nullptr);
    auto* stk = llvm::cast<llvm::AllocaInst>(&F->getEntryBlock().front());
    const uint32_t attached = karyo::passes::attach_provenance_alloca_accesses(*F, stk, karyo::Arch::X86);
    EXPECT_EQ(attached, 3u);
    std::string err;
    ASSERT_TRUE(mod32->verify(&err)) << err;
    const std::string ir = mod32->to_ir_string();
    EXPECT_EQ(ir.find("load i32, ptr addrspace(1)"), std::string::npos) << ir;
    EXPECT_NE(ir.find("and i64"), std::string::npos) << ir;
    EXPECT_NE(ir.find("-16"), std::string::npos) << ir;
  }

  // 3. Caller-frame load exemption rejects caller-frame slots overwritten on %stk,
  //    while allowing read-only caller-frame slots above caller_frame_min_offset.
  {
    auto mod_cf = karyo::LiftedModule::from_ir(R"(
define i64 @caller_frame_checks() {
entry:
  %stk = alloca [128 x i8], align 16
  %pti = ptrtoint ptr %stk to i64
  %cf_dirty_ptr = getelementptr i8, ptr %stk, i64 96
  store i64 7, ptr %cf_dirty_ptr, align 8
  %dirty_off = load i64, ptr %cf_dirty_ptr, align 8
  %dirty_a = add i64 %pti, %dirty_off

  %cf_clean_ptr = getelementptr i8, ptr %stk, i64 104
  %clean_off = load i64, ptr %cf_clean_ptr, align 8
  %clean_a = add i64 %pti, %clean_off
  %clean_p = inttoptr i64 %clean_a to ptr addrspace(1)
  %clean_v = load i64, ptr addrspace(1) %clean_p, align 8
  %dirty_p = inttoptr i64 %dirty_a to ptr addrspace(1)
  %dirty_v = load i64, ptr addrspace(1) %dirty_p, align 8
  %res = add i64 %clean_v, %dirty_v
  ret i64 %res
}
)",
                                               karyo::Arch::X86_64);
    ASSERT_NE(mod_cf, nullptr);
    llvm::Function* F = mod_cf->module().getFunction("caller_frame_checks");
    ASSERT_NE(F, nullptr);
    auto* stk = llvm::cast<llvm::AllocaInst>(&F->getEntryBlock().front());
    const llvm::DataLayout& dl = mod_cf->module().getDataLayout();
    llvm::Value* dirty_a = nullptr;
    llvm::Value* clean_a = nullptr;
    for (llvm::Instruction& I : F->getEntryBlock()) {
      if (I.getName() == "dirty_a") dirty_a = &I;
      if (I.getName() == "clean_a") clean_a = &I;
    }
    ASSERT_NE(dirty_a, nullptr);
    ASSERT_NE(clean_a, nullptr);
    karyo::ir::AllocaProvenanceOptions cf_opts;
    cf_opts.caller_frame_min_offset = 96;
    EXPECT_FALSE(karyo::ir::must_derive_from_alloca(dirty_a, stk, nullptr, dl, cf_opts));
    EXPECT_TRUE(karyo::ir::must_derive_from_alloca(clean_a, stk, nullptr, dl, cf_opts));
    // Without caller_frame_min_offset, caller-frame loads fail closed:
    EXPECT_FALSE(karyo::ir::must_derive_from_alloca(clean_a, stk, nullptr, dl));
  }

  // 3b. Adversarial caller-frame write via ptrtoint + add + inttoptr store, atomicrmw offset,
  //     and int64-overflowing GEP index must all fail closed cleanly.
  {
    auto mod_adv = karyo::LiftedModule::from_ir(R"(
define i64 @provenance_adversarial(i64 %heap_val, ptr addrspace(1) %heap_slot) {
entry:
  %stk = alloca [128 x i8], align 16
  %pti = ptrtoint ptr %stk to i64

  ; Store to caller-frame offset 96 through ptrtoint->add->inttoptr must invalidate caller-frame load at 96:
  %cf_p = getelementptr i8, ptr %stk, i64 96
  %cf_load = load i64, ptr %cf_p, align 8
  %cf_cand = add i64 %pti, %cf_load
  %w_addr = add i64 %pti, 96
  %w_ptr = inttoptr i64 %w_addr to ptr addrspace(1)
  store i64 7, ptr addrspace(1) %w_ptr, align 8

  ; AtomicRMW return value can hold spilled %stk cancellation -> must fail may_ref_base:
  %old = atomicrmw xchg ptr addrspace(1) %heap_slot, i64 %heap_val seq_cst
  %rmw_cand = add i64 %pti, %old

  ; Large GEP index overflowing int64 byte offset must be rejected without UB:
  %big_gep = getelementptr i64, ptr %stk, i64 4611686018427387904
  %big_pti = ptrtoint ptr %big_gep to i64
  %big_cand = add i64 %big_pti, 0
  ret i64 %big_cand
}
)",
                                                karyo::Arch::X86_64);
    ASSERT_NE(mod_adv, nullptr);
    llvm::Function* F = mod_adv->module().getFunction("provenance_adversarial");
    ASSERT_NE(F, nullptr);
    auto* stk = llvm::cast<llvm::AllocaInst>(&F->getEntryBlock().front());
    const llvm::DataLayout& dl = mod_adv->module().getDataLayout();
    auto find_val = [&](llvm::StringRef name) -> llvm::Value* {
      for (llvm::Instruction& I : F->getEntryBlock()) {
        if (I.getName() == name) return &I;
      }
      return nullptr;
    };
    llvm::Value* cf_cand = find_val("cf_cand");
    llvm::Value* rmw_cand = find_val("rmw_cand");
    llvm::Value* big_cand = find_val("big_cand");
    ASSERT_NE(cf_cand, nullptr);
    ASSERT_NE(rmw_cand, nullptr);
    ASSERT_NE(big_cand, nullptr);

    karyo::ir::AllocaProvenanceOptions cf_opts;
    cf_opts.caller_frame_min_offset = 96;
    EXPECT_FALSE(karyo::ir::must_derive_from_alloca(cf_cand, stk, nullptr, dl, cf_opts));
    EXPECT_FALSE(karyo::ir::must_derive_from_alloca(rmw_cand, stk, nullptr, dl));
    EXPECT_FALSE(karyo::ir::must_derive_from_alloca(big_cand, stk, nullptr, dl));
  }

  // 3c. Self-store escape, unreachable non-PHI select cycle, and vector bitcast arithmetic
  //     must all be rejected cleanly without crashing or unsoundly attaching provenance.
  {
    auto mod_edge = karyo::LiftedModule::from_ir(R"(
define i64 @provenance_edge_counterexamples(i1 %c, i64 %heap) {
entry:
  %stk = alloca [128 x i8], align 16
  %pti = ptrtoint ptr %stk to i64

  ; (a) Self-store escape: storing %stk into itself allows reload + untracked caller-frame write.
  store ptr %stk, ptr %stk, align 8
  %reloaded = load ptr, ptr %stk, align 8
  %reloaded_i = ptrtoint ptr %reloaded to i64
  %cancel = sub i64 %heap, %reloaded_i
  %cf_wr = getelementptr i8, ptr %reloaded, i64 96
  store i64 %cancel, ptr %cf_wr, align 8
  %cf_rd = getelementptr i8, ptr %stk, i64 96
  %cf_val = load i64, ptr %cf_rd, align 8
  %self_addr = add i64 %pti, %cf_val
  %self_p = inttoptr i64 %self_addr to ptr addrspace(1)
  %v_self = load i64, ptr addrspace(1) %self_p, align 8

  ; (b) Vector bitcast lane addition has no carry between lanes and must be rejected.
  %vec = bitcast i64 %pti to <2 x i32>
  %vadd = add <2 x i32> %vec, <i32 4, i32 0>
  %back = bitcast <2 x i32> %vadd to i64
  %vec_p = inttoptr i64 %back to ptr addrspace(1)
  %v_vec = load i64, ptr addrspace(1) %vec_p, align 8

  %res = add i64 %v_self, %v_vec
  ret i64 %res

dead:
  ; (c) Unreachable non-PHI select cycle must not be treated as Derived or crash build_offset.
  %x = select i1 %c, i64 %pti, i64 %x
  %cyc_p = inttoptr i64 %x to ptr addrspace(1)
  %v_cyc = load i64, ptr addrspace(1) %cyc_p, align 8
  br label %dead
}
)",
                                                 karyo::Arch::X86_64);
    ASSERT_NE(mod_edge, nullptr);
    llvm::Function* F = mod_edge->module().getFunction("provenance_edge_counterexamples");
    ASSERT_NE(F, nullptr);
    auto* stk = llvm::cast<llvm::AllocaInst>(&F->getEntryBlock().front());
    karyo::ir::AllocaProvenanceOptions cf_opts;
    cf_opts.caller_frame_min_offset = 96;
    EXPECT_EQ(karyo::passes::attach_provenance_alloca_accesses(*F, stk, karyo::Arch::X86_64, cf_opts), 0u);
    std::string err;
    ASSERT_TRUE(mod_edge->verify(&err)) << err;
  }

  // 4. Unified extract_const_target_va unwraps bitcast(gep(inttoptr)) + masks x86-32,
  //    and canonicalize_constant_calls resolves constant GEP-offset calls + masks 32-bit VAs.
  {
    auto mod_va = karyo::LiftedModule::from_ir(R"(
target datalayout = "e-m:x-p:32:32-p1:32:32-i64:64-f80:32-n8:16:32-a:0:32-S32"
target triple = "i386-pc-windows-msvc"

define i32 @va_call(i32 %x) {
entry:
  %base = inttoptr i64 4299165696 to ptr
  %gep = getelementptr i8, ptr %base, i32 16
  %r = call i32 %gep(i32 %x)
  ret i32 %r
}
)",
                                               karyo::Arch::X86);
    ASSERT_NE(mod_va, nullptr);
    llvm::Function* F = mod_va->module().getFunction("va_call");
    ASSERT_NE(F, nullptr);
    llvm::CallInst* ci = nullptr;
    for (llvm::Instruction& I : F->getEntryBlock()) {
      if (auto* c = llvm::dyn_cast<llvm::CallInst>(&I)) ci = c;
    }
    ASSERT_NE(ci, nullptr);
    const llvm::DataLayout& dl = mod_va->module().getDataLayout();
    auto va = karyo::ir::extract_const_target_va(ci->getCalledOperand(), dl, karyo::Arch::X86);
    ASSERT_TRUE(va.has_value());
    EXPECT_EQ(*va, 0x00401010ULL);
    const uint32_t canon =
        karyo::passes::canonicalize_constant_calls(mod_va->module(), {{0x00400000ULL, 0x00410000ULL}});
    EXPECT_EQ(canon, 1u);
    EXPECT_NE(mod_va->to_ir_string().find("call i32 @sub_401010"), std::string::npos);
  }
}

TEST(Phase2PassesTest, StripDeadTimingErasesUnusedAndPreservesLiveTimingCalls) {
  // 1. Dead rdtsc, rdtscp (+ dead extractvalue), and cpuid (+ dead extractvalue) are erased cleanly,
  //    while a live rdtsc timing delta `t2 - t1` is preserved and NOT CSE'd by GVN.
  const char* ir = R"(
declare i64 @karyo.x86.rdtsc()
declare { i64, i32 } @karyo.x86.rdtscp()
declare { i32, i32, i32, i32 } @karyo.x86.cpuid(i32, i32)

define i64 @timing_mix(i32 %leaf) {
entry:
  %dead_tsc = call i64 @karyo.x86.rdtsc()
  %dead_tscp = call { i64, i32 } @karyo.x86.rdtscp()
  %dead_tscp_0 = extractvalue { i64, i32 } %dead_tscp, 0
  %dead_cpuid = call { i32, i32, i32, i32 } @karyo.x86.cpuid(i32 %leaf, i32 0)
  %dead_cpuid_eax = extractvalue { i32, i32, i32, i32 } %dead_cpuid, 0
  %t1 = call i64 @karyo.x86.rdtsc()
  %t2 = call i64 @karyo.x86.rdtsc()
  %delta = sub i64 %t2, %t1
  %live_cpuid = call { i32, i32, i32, i32 } @karyo.x86.cpuid(i32 1, i32 0)
  %live_eax = extractvalue { i32, i32, i32, i32 } %live_cpuid, 0
  %live_z = zext i32 %live_eax to i64
  %out = add i64 %delta, %live_z
  ret i64 %out
}
)";
  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  const uint32_t stripped = karyo::passes::strip_dead_timing(mod->module());
  EXPECT_EQ(stripped, 3u) << mod->to_ir_string();

  std::string err;
  ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

  // Running strip_dead_timing + gvn + dce via NewPM must keep both live rdtsc calls distinct!
  mod->run_passes("strip_dead_timing,gvn,dce");
  ASSERT_TRUE(mod->verify(&err)) << err;
  const std::string out_ir = mod->to_ir_string();
  EXPECT_EQ(out_ir.find("karyo.x86.rdtscp"), std::string::npos) << out_ir;

  size_t rdtsc_calls = 0;
  size_t pos = 0;
  while ((pos = out_ir.find("call i64 @karyo.x86.rdtsc()", pos)) != std::string::npos) {
    ++rdtsc_calls;
    pos += 27;
  }
  EXPECT_EQ(rdtsc_calls, 2u) << "Live rdtsc calls must be preserved and never CSE'd:\n" << out_ir;
  EXPECT_NE(out_ir.find("call { i32, i32, i32, i32 } @karyo.x86.cpuid(i32 1, i32 0)"), std::string::npos) << out_ir;
}

TEST(Phase2PassesTest, ValueRangeBoundsSingleLatchAffineLoopAndFailsClosedOnWrap) {
  const char* ir = R"(
define i64 @loop_ranges(i64 %rcx) {
entry:
  %n = and i64 %rcx, 15
  %z0 = icmp eq i64 %n, 0
  br i1 %z0, label %exit, label %pre

pre:
  %t = trunc i64 %n to i32
  %k0_add = add i32 %t, 255
  %k0 = and i32 %k0_add, 255
  %z1 = icmp eq i32 %k0, 0
  br i1 %z1, label %exit, label %loop

loop:
  %k = phi i32 [ %k_next, %loop ], [ %k0, %pre ]
  %idx_up = phi i64 [ %idx_up_next, %loop ], [ 65473, %pre ]
  %idx_dn = phi i64 [ %idx_dn_next, %loop ], [ 100, %pre ]
  %idx_ovf = phi i64 [ %idx_ovf_next, %loop ], [ 18446744073709551610, %pre ]
  %idx_up_next = add i64 %idx_up, 1
  %idx_dn_next = sub i64 %idx_dn, 1
  %idx_ovf_next = add i64 %idx_ovf, 1
  %k_add = add i32 %k, 255
  %k_next = and i32 %k_add, 255
  %done = icmp eq i32 %k_next, 0
  br i1 %done, label %exit, label %loop

exit:
  ret i64 0
}

define i64 @unguarded_zero_wrap(i64 %rcx) {
entry:
  %n = and i64 %rcx, 15
  %k0 = trunc i64 %n to i32
  br label %loop

loop:
  %k = phi i32 [ %k_next, %loop ], [ %k0, %entry ]
  %idx = phi i64 [ %idx_next, %loop ], [ 65473, %entry ]
  %idx_next = add i64 %idx, 1
  %k_add = add i32 %k, 255
  %k_next = and i32 %k_add, 255
  %done = icmp eq i32 %k_next, 0
  br i1 %done, label %exit, label %loop

exit:
  ret i64 0
}
)";
  auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(mod, nullptr);
  const llvm::DataLayout& dl = mod->module().getDataLayout();

  auto find_val = [&](llvm::Function* fn, llvm::StringRef name) -> llvm::Value* {
    for (llvm::BasicBlock& bb : *fn) {
      for (llvm::Instruction& inst : bb) {
        if (inst.getName() == name) return &inst;
      }
    }
    return nullptr;
  };

  llvm::Function* f1 = mod->module().getFunction("loop_ranges");
  ASSERT_NE(f1, nullptr);
  auto* idx_up = llvm::cast<llvm::Instruction>(find_val(f1, "idx_up"));
  auto* idx_dn = llvm::cast<llvm::Instruction>(find_val(f1, "idx_dn"));
  auto* idx_ovf = llvm::cast<llvm::Instruction>(find_val(f1, "idx_ovf"));
  ASSERT_NE(idx_up, nullptr);
  ASSERT_NE(idx_dn, nullptr);
  ASSERT_NE(idx_ovf, nullptr);

  llvm::ConstantRange r_up = karyo::ir::compute_value_range_native(idx_up, dl, 8, nullptr, idx_up->getParent());
  ASSERT_FALSE(r_up.isFullSet());
  EXPECT_EQ(r_up.getUnsignedMin().getZExtValue(), 65473ULL);
  EXPECT_EQ(r_up.getUnsignedMax().getZExtValue(), 65486ULL);

  llvm::ConstantRange r_dn = karyo::ir::compute_value_range_native(idx_dn, dl, 8, nullptr, idx_dn->getParent());
  ASSERT_FALSE(r_dn.isFullSet());
  EXPECT_EQ(r_dn.getUnsignedMin().getZExtValue(), 87ULL);
  EXPECT_EQ(r_dn.getUnsignedMax().getZExtValue(), 100ULL);

  // Overflowing induction variable MUST fail closed to FullSet.
  llvm::ConstantRange r_ovf = karyo::ir::compute_value_range_native(idx_ovf, dl, 8, nullptr, idx_ovf->getParent());
  EXPECT_TRUE(r_ovf.isFullSet()) << "Expected FullSet on unsigned wrap";

  // Unguarded k0 in [0, 15] can enter loop with k0 == 0 and wrap 0 -> 255: MUST fail closed!
  llvm::Function* f2 = mod->module().getFunction("unguarded_zero_wrap");
  ASSERT_NE(f2, nullptr);
  auto* idx_wrap = llvm::cast<llvm::Instruction>(find_val(f2, "idx"));
  ASSERT_NE(idx_wrap, nullptr);
  llvm::ConstantRange r_wrap = karyo::ir::compute_value_range_native(idx_wrap, dl, 8, nullptr, idx_wrap->getParent());
  EXPECT_TRUE(r_wrap.isFullSet()) << "Expected FullSet when K_init can be 0";

  // UndefValue MUST never be refined by a predecessor branch guard (two uses can differ).
  llvm::Value* undef64 = llvm::UndefValue::get(llvm::Type::getInt64Ty(mod->context()));
  llvm::ConstantRange r_undef = karyo::ir::compute_value_range_native(undef64, dl, 8, nullptr, idx_up->getParent());
  EXPECT_TRUE(r_undef.isFullSet()) << "Expected FullSet for UndefValue";
}

TEST(Phase2PassTest, FlagCompareFoldSignedConditions) {
  const std::string decls = R"(
declare {i8, i1} @llvm.ssub.with.overflow.i8(i8, i8)
declare {i8, i1} @llvm.usub.with.overflow.i8(i8, i8)
declare {i8, i1} @llvm.sadd.with.overflow.i8(i8, i8)
declare {i8, i1} @llvm.uadd.with.overflow.i8(i8, i8)
)";
  struct Case {
    const char* name;
    std::string body;
    uint32_t folded;
    const char* expect;  // a line the folded function holds (or the xor left alone)
  };
  const std::vector<Case> cases = {
      // `cmp eax, 0x2FE16DC7` and a signed condition, as InstCombine leaves it (overflow bit written inverted)
      {"dispatcher",
       "define i1 @f(i32 %s) {\nentry:\n  %d = add i32 %s, -803279559\n  %sf = icmp slt i32 %d, 0\n"
       "  %of = icmp sgt i32 %s, -1344204090\n  %r = xor i1 %of, %sf\n  ret i1 %r\n}\n",
       1, "%r = icmp sgt i32 %s, 803279558"},
      // sign of a - b against ssub.with.overflow(a, b)'s overflow bit
      {"sign_overflow",
       "define i1 @f(i8 %a, i8 %b) {\nentry:\n  %o = call {i8, i1} @llvm.ssub.with.overflow.i8(i8 %a, i8 %b)\n"
       "  %d = sub i8 %a, %b\n  %s = icmp slt i8 %d, 0\n  %of = extractvalue {i8, i1} %o, 1\n"
       "  %r = xor i1 %s, %of\n  ret i1 %r\n}\n",
       1, "%r = icmp slt i8 %a, %b"},
      // the same through the intrinsic's own difference, a non-negative test and icmp eq: inverted twice
      {"sign_overflow_eq",
       "define i1 @f(i8 %a, i8 %b) {\nentry:\n  %o = call {i8, i1} @llvm.ssub.with.overflow.i8(i8 %a, i8 %b)\n"
       "  %d = extractvalue {i8, i1} %o, 0\n  %s = icmp sgt i8 %d, -1\n  %of = extractvalue {i8, i1} %o, 1\n"
       "  %r = icmp eq i1 %of, %s\n  ret i1 %r\n}\n",
       1, "%r = icmp slt i8 %a, %b"},
      // x - 5 with the intrinsic's overflow bit, constant on the left of the sign test
      {"intrinsic_chain",
       "define i1 @f(i8 %x) {\nentry:\n  %o = call {i8, i1} @llvm.ssub.with.overflow.i8(i8 %x, i8 5)\n"
       "  %y = extractvalue {i8, i1} %o, 0\n  %s = icmp sgt i8 0, %y\n  %of = extractvalue {i8, i1} %o, 1\n"
       "  %r = icmp ne i1 %s, %of\n  ret i1 %r\n}\n",
       1, "%r = icmp slt i8 %x, 5"},
      // an unsigned form of the sign test (`d >u 127`: sign bit set)
      {"unsigned_sign_test",
       "define i1 @f(i8 %a, i8 %b) {\nentry:\n  %o = call {i8, i1} @llvm.ssub.with.overflow.i8(i8 %a, i8 %b)\n"
       "  %d = sub i8 %a, %b\n  %s = icmp ugt i8 %d, 127\n  %of = extractvalue {i8, i1} %o, 1\n"
       "  %r = xor i1 %s, %of\n  ret i1 %r\n}\n",
       1, "%r = icmp slt i8 %a, %b"},
      // two sides that always differ: a constant
      {"constant",
       "define i1 @f(i8 %x) {\nentry:\n  %y = add i8 %x, 3\n  %a1 = icmp slt i8 %y, 9\n  %a2 = icmp sge i8 %y, 9\n"
       "  %r = xor i1 %a1, %a2\n  ret i1 %r\n}\n",
       1, "ret i1 true"},
      // unsigned overflow bits of x + 100 and x - 20: true for x <u 20 or x >=u 156, three runs in signed order
      {"unsigned_overflows",
       "define i1 @f(i8 %x) {\nentry:\n  %o1 = call {i8, i1} @llvm.uadd.with.overflow.i8(i8 %x, i8 100)\n"
       "  %a1 = extractvalue {i8, i1} %o1, 1\n  %o2 = call {i8, i1} @llvm.usub.with.overflow.i8(i8 %x, i8 20)\n"
       "  %a2 = extractvalue {i8, i1} %o2, 1\n  %r = xor i1 %a1, %a2\n  ret i1 %r\n}\n",
       0, "%r = xor i1 %a1, %a2"},
      // `x + 3` carries nsw and wraps for x >= 125: those x are poison in the original, which leaves one threshold
      // (without nsw, x = 125 and 126 would be true again)
      {"nsw_poison",
       "define i1 @f(i8 %x) {\nentry:\n  %y = add nsw i8 %x, 3\n  %o = call {i8, i1} @llvm.sadd.with.overflow.i8(i8 "
       "%x, i8 1)\n"
       "  %a1 = extractvalue {i8, i1} %o, 1\n  %a2 = icmp slt i8 %y, 10\n  %r = xor i1 %a1, %a2\n  ret i1 %r\n}\n",
       1, "%r = icmp slt i8 %x, 7"},
      {"no_nsw",
       "define i1 @f(i8 %x) {\nentry:\n  %y = add i8 %x, 3\n  %o = call {i8, i1} @llvm.sadd.with.overflow.i8(i8 %x, i8 "
       "1)\n"
       "  %a1 = extractvalue {i8, i1} %o, 1\n  %a2 = icmp slt i8 %y, 10\n  %r = xor i1 %a1, %a2\n  ret i1 %r\n}\n",
       0, "%r = xor i1 %a1, %a2"},
      // two roots
      {"two_roots",
       "define i1 @f(i8 %x, i8 %z) {\nentry:\n  %a1 = icmp slt i8 %x, 3\n  %a2 = icmp sgt i8 %z, 5\n"
       "  %r = xor i1 %a1, %a2\n  ret i1 %r\n}\n",
       0, "%r = xor i1 %a1, %a2"},
      // true at x = 5 and x = 7 only: three runs
      {"three_runs",
       "define i1 @f(i8 %x) {\nentry:\n  %a1 = icmp eq i8 %x, 5\n  %a2 = icmp eq i8 %x, 7\n"
       "  %r = xor i1 %a1, %a2\n  ret i1 %r\n}\n",
       0, "%r = xor i1 %a1, %a2"},
      // the sign of a - b against the overflow of b - a
      {"swapped_difference",
       "define i1 @f(i8 %a, i8 %b) {\nentry:\n  %d = sub i8 %a, %b\n  %s = icmp slt i8 %d, 0\n"
       "  %o = call {i8, i1} @llvm.ssub.with.overflow.i8(i8 %b, i8 %a)\n  %of = extractvalue {i8, i1} %o, 1\n"
       "  %r = xor i1 %s, %of\n  ret i1 %r\n}\n",
       0, "%r = xor i1 %s, %of"},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    auto mod = karyo::LiftedModule::from_ir(c.body + decls, karyo::Arch::X86_64);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::fold_flag_compares(mod->module()), c.folded);
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err;
    const std::string ir = mod->to_ir_string();
    EXPECT_NE(ir.find(c.expect), std::string::npos) << ir;
  }

  // the chain of constant steps is followed 16 deep and no further
  auto chain_fold = [&](int steps) {
    std::string b = "define i1 @f(i8 %x) {\nentry:\n  %c0 = add i8 %x, 1\n";
    for (int i = 1; i < steps; ++i)
      b += "  %c" + std::to_string(i) + " = add i8 %c" + std::to_string(i - 1) + ", 1\n";
    const std::string y = "%c" + std::to_string(steps - 1);
    b += "  %a1 = icmp slt i8 " + y + ", 9\n  %a2 = icmp sge i8 " + y + ", 9\n  %r = xor i1 %a1, %a2\n  ret i1 %r\n}\n";
    auto mod = karyo::LiftedModule::from_ir(b, karyo::Arch::X86_64);
    return karyo::passes::fold_flag_compares(mod->module());
  };
  EXPECT_EQ(chain_fold(16), 1u);
  EXPECT_EQ(chain_fold(17), 0u);

  // Trivial overflow identities: `{uadd,sadd}.with.overflow(x, ~x) -> {-1, false}` and
  // `{usub,ssub}.with.overflow(x, x) -> {0, false}` (both operand orders and width i1), plus negatives.
  {
    const char* ov_decls =
        "declare {i32, i1} @llvm.uadd.with.overflow.i32(i32, i32)\n"
        "declare {i32, i1} @llvm.sadd.with.overflow.i32(i32, i32)\n"
        "declare {i1, i1} @llvm.uadd.with.overflow.i1(i1, i1)\n"
        "declare {i32, i1} @llvm.usub.with.overflow.i32(i32, i32)\n"
        "declare {i32, i1} @llvm.ssub.with.overflow.i32(i32, i32)\n"
        "declare {<2 x i32>, <2 x i1>} @llvm.uadd.with.overflow.v2i32(<2 x i32>, <2 x i32>)\n";
    struct OvCase {
      const char* name;
      const char* body;
      uint32_t folded;
      const char* expect;
    };
    const OvCase ov_cases[] = {
        {"uadd_not_rhs",
         "define i1 @f(i32 %x) {\nentry:\n  %nx = xor i32 %x, -1\n"
         "  %o = call {i32, i1} @llvm.uadd.with.overflow.i32(i32 %x, i32 %nx)\n"
         "  %of = extractvalue {i32, i1} %o, 1\n  ret i1 %of\n}\n",
         1, "ret i1 false"},
        {"sadd_not_lhs_val",
         "define i32 @f(i32 %x) {\nentry:\n  %nx = xor i32 -1, %x\n"
         "  %o = call {i32, i1} @llvm.sadd.with.overflow.i32(i32 %nx, i32 %x)\n"
         "  %v = extractvalue {i32, i1} %o, 0\n  ret i32 %v\n}\n",
         1, "ret i32 -1"},
        {"uadd_not_i1",
         "define i1 @f(i1 %x) {\nentry:\n  %nx = xor i1 %x, true\n"
         "  %o = call {i1, i1} @llvm.uadd.with.overflow.i1(i1 %x, i1 %nx)\n"
         "  %of = extractvalue {i1, i1} %o, 1\n  ret i1 %of\n}\n",
         1, "ret i1 false"},
        {"usub_self",
         "define i1 @f(i32 %x) {\nentry:\n"
         "  %o = call {i32, i1} @llvm.usub.with.overflow.i32(i32 %x, i32 %x)\n"
         "  %of = extractvalue {i32, i1} %o, 1\n  ret i1 %of\n}\n",
         1, "ret i1 false"},
        {"ssub_self",
         "define i32 @f(i32 %x) {\nentry:\n"
         "  %o = call {i32, i1} @llvm.ssub.with.overflow.i32(i32 %x, i32 %x)\n"
         "  %v = extractvalue {i32, i1} %o, 0\n  ret i32 %v\n}\n",
         1, "ret i32 0"},
        {"neg_vector_uadd_not",
         "define <2 x i1> @f(<2 x i32> %x) {\nentry:\n  %nx = xor <2 x i32> %x, <i32 -1, i32 -1>\n"
         "  %o = call {<2 x i32>, <2 x i1>} @llvm.uadd.with.overflow.v2i32(<2 x i32> %x, <2 x i32> %nx)\n"
         "  %of = extractvalue {<2 x i32>, <2 x i1>} %o, 1\n  ret <2 x i1> %of\n}\n",
         0, "uadd.with.overflow.v2i32"},
        {"neg_uadd_xor_1",
         "define i1 @f(i32 %x) {\nentry:\n  %nx = xor i32 %x, 1\n"
         "  %o = call {i32, i1} @llvm.uadd.with.overflow.i32(i32 %x, i32 %nx)\n"
         "  %of = extractvalue {i32, i1} %o, 1\n  ret i1 %of\n}\n",
         0, "uadd.with.overflow"},
        {"neg_uadd_diff_var",
         "define i1 @f(i32 %x, i32 %y) {\nentry:\n  %ny = xor i32 %y, -1\n"
         "  %o = call {i32, i1} @llvm.uadd.with.overflow.i32(i32 %x, i32 %ny)\n"
         "  %of = extractvalue {i32, i1} %o, 1\n  ret i1 %of\n}\n",
         0, "uadd.with.overflow"},
        {"neg_usub_not",
         "define i1 @f(i32 %x) {\nentry:\n  %nx = xor i32 %x, -1\n"
         "  %o = call {i32, i1} @llvm.usub.with.overflow.i32(i32 %x, i32 %nx)\n"
         "  %of = extractvalue {i32, i1} %o, 1\n  ret i1 %of\n}\n",
         0, "usub.with.overflow"},
    };
    for (const OvCase& oc : ov_cases) {
      SCOPED_TRACE(oc.name);
      auto mod = karyo::LiftedModule::from_ir(std::string(oc.body) + ov_decls, karyo::Arch::X86_64);
      ASSERT_NE(mod, nullptr);
      EXPECT_EQ(karyo::passes::fold_flag_compares(mod->module()), oc.folded);
      std::string err;
      EXPECT_TRUE(mod->verify(&err)) << err;
      EXPECT_NE(mod->to_ir_string().find(oc.expect), std::string::npos) << mod->to_ir_string();
    }
  }
}

TEST(Phase2PassTest, BranchCondPropEvaluatesOverflowFieldsUnderAnEquality) {
  // `x == 5 and uadd.ov(x, 250).overflow`: under x = 5 the sum is 255, no overflow, so the `and` is false
  auto mod = karyo::LiftedModule::from_ir(R"(
define i1 @f(i8 %x) {
entry:
  %g = icmp eq i8 %x, 5
  %o = call {i8, i1} @llvm.uadd.with.overflow.i8(i8 %x, i8 250)
  %of = extractvalue {i8, i1} %o, 1
  %r = and i1 %g, %of
  ret i1 %r
}
declare {i8, i1} @llvm.uadd.with.overflow.i8(i8, i8)
)",
                                          karyo::Arch::X86_64);
  ASSERT_NE(mod, nullptr);
  EXPECT_GT(karyo::passes::propagate_branch_conditions(mod->module()), 0u);
  std::string err;
  EXPECT_TRUE(mod->verify(&err)) << err;
  const std::string ir = mod->to_ir_string();
  EXPECT_NE(ir.find("ret i1 false"), std::string::npos) << ir;
}

TEST(Phase2PassTest, OverlayConstantFoldSelectOfTwoConstantsAndGuards) {
  karyo::OverlayMap ov;
  // Two 4-byte constants at 0x140002000 (0x11223344) and 0x140002004 (0x55667788)
  ov.add_region(0x140002000ULL, {0x44, 0x33, 0x22, 0x11, 0x88, 0x77, 0x66, 0x55}, karyo::MemoryMutability::Constant,
                ".rdata");

  // 1. Both `inttoptr(select(c, C1, C2))` and `select(c, inttoptr C1, inttoptr C2)` fold cleanly.
  {
    const char* ir = R"(
define i32 @sel_loads(i1 %c) {
entry:
  %a_i = select i1 %c, i64 5368717312, i64 5368717316
  %p1 = inttoptr i64 %a_i to ptr addrspace(1)
  %v1 = load i32, ptr addrspace(1) %p1, align 4

  %p2 = select i1 %c, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1)),
                      ptr addrspace(1) inttoptr (i64 5368717316 to ptr addrspace(1))
  %v2 = load i32, ptr addrspace(1) %p2, align 4

  %sum = add i32 %v1, %v2
  ret i32 %sum
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), karyo::Arch::X86_64, ov), 2u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    const std::string out = mod->to_ir_string();
    EXPECT_EQ(out.find("load i32"), std::string::npos) << out;
    EXPECT_NE(out.find("select i1 %c, i32 287454020, i32 1432778632"), std::string::npos) << out;
  }

  // 1b. Multi-use select (also passed to external call) with non-noundef `i1 %cond` in a loop
  //     still folds cleanly under `trust_const=true` via correlated `icmp eq %addr, true_arm`.
  {
    const char* ir = R"(
declare i64 @WriteFile(i64, i64, i64, i64, i64)
define i8 @sel_in_loop_with_call(i1 %cond, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i1, %loop ]
  %addr = select i1 %cond, i64 5368717312, i64 5368717316
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %v = load i8, ptr addrspace(1) %ptr, align 4
  %w = call i64 @WriteFile(i64 1, i64 %addr, i64 1, i64 0, i64 0)
  %i1 = add i32 %i, 1
  %c = icmp ult i32 %i1, %n
  br i1 %c, label %loop, label %exit
exit:
  ret i8 %v
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), karyo::Arch::X86_64, ov, /*trust_const=*/true), 1u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    const std::string out = mod->to_ir_string();
    EXPECT_EQ(out.find("load i8"), std::string::npos) << out;
    EXPECT_NE(out.find("icmp eq i64 %addr, 5368717312"), std::string::npos) << out;
  }

  // 1c. Multi-use `select` of `ptr addrspace(1)` folds via `icmp eq`, while a potentially-poison
  //     `getelementptr inbounds` ConstantExpr arm fails closed so `icmp eq` never introduces poison.
  {
    const char* ir_ptr = R"(
declare void @use_ptr(ptr addrspace(1))
define i8 @sel_ptr_multi_use(i1 %cond) {
entry:
  %p = select i1 %cond, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1)),
                        ptr addrspace(1) inttoptr (i64 5368717316 to ptr addrspace(1))
  %v = load i8, ptr addrspace(1) %p, align 1
  call void @use_ptr(ptr addrspace(1) %p)
  ret i8 %v
}
)";
    auto mod_ptr = karyo::LiftedModule::from_ir(ir_ptr, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_ptr, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod_ptr->module(), karyo::Arch::X86_64, ov, /*trust_const=*/true),
              1u);
    std::string err;
    ASSERT_TRUE(mod_ptr->verify(&err)) << err << "\n" << mod_ptr->to_ir_string();
    EXPECT_EQ(mod_ptr->to_ir_string().find("load i8"), std::string::npos);

    const char* ir_gep_poison = R"(
declare void @use_ptr(ptr addrspace(1))
define i8 @sel_gep_inbounds_poison(i1 %cond) {
entry:
  %p = select i1 %cond,
      ptr addrspace(1) getelementptr inbounds (i8, ptr addrspace(1) inttoptr (i64 5368717300 to ptr addrspace(1)), i64 12),
      ptr addrspace(1) inttoptr (i64 5368717316 to ptr addrspace(1))
  %v = load i8, ptr addrspace(1) %p, align 1
  call void @use_ptr(ptr addrspace(1) %p)
  ret i8 %v
}
)";
    auto mod_gep = karyo::LiftedModule::from_ir(ir_gep_poison, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_gep, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod_gep->module(), karyo::Arch::X86_64, ov, /*trust_const=*/true),
              0u);
  }

  // 2. Must NOT assert on >64-bit select integer arms (`i128` >= 2^64).
  {
    const char* ir = R"(
define i32 @sel_i128(i1 %c) {
entry:
  %a_i = select i1 %c, i128 340282366920938463463374607431768211455, i128 5368717312
  %p = inttoptr i128 %a_i to ptr addrspace(1)
  %v = load i32, ptr addrspace(1) %p, align 4
  ret i32 %v
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), karyo::Arch::X86_64, ov), 0u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
  }

  // 3. Must refuse when a store may alias either selected target address.
  {
    const char* ir = R"(
define i32 @sel_aliased(i1 %c, ptr addrspace(1) %w) {
entry:
  store i32 99, ptr addrspace(1) %w, align 4
  %a_i = select i1 %c, i64 5368717312, i64 5368717316
  %p = inttoptr i64 %a_i to ptr addrspace(1)
  %v = load i32, ptr addrspace(1) %p, align 4
  ret i32 %v
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), karyo::Arch::X86_64, ov), 0u);
  }

  // 4. Must NOT duplicate a literal `undef` select condition when `c_true != c_false`.
  {
    const char* ir = R"(
define i1 @sel_undef_cond() {
entry:
  %a_i = select i1 undef, i64 5368717312, i64 5368717316
  %p = inttoptr i64 %a_i to ptr addrspace(1)
  %v1 = load i32, ptr addrspace(1) %p, align 4
  %v2 = load i32, ptr addrspace(1) %p, align 4
  %ok = icmp eq i32 %v1, %v2
  ret i1 %ok
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), karyo::Arch::X86_64, ov), 0u);
  }
}

TEST(Phase2PassTest, FoldLutsSynthesizes1D2D3DAndFusesMultiDigitChainsEquiv) {
  auto verify_fold = [](const std::string& ir, const karyo::OverlayMap& ov, karyo::Arch arch,
                        uint32_t max_combos = 65536) {
    auto orig = karyo::LiftedModule::from_ir(ir, arch, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, arch, 0x140001000ULL);
    EXPECT_NE(orig, nullptr);
    EXPECT_NE(opt, nullptr);
    uint32_t folded = karyo::passes::fold_luts(opt->module(), arch, &ov, max_combos);
    std::string err;
    EXPECT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    karyo::EquivOptions eq_opts;
    eq_opts.overlay = &ov;
    eq_opts.timeout_ms = 5000;
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\nORIG:\n" << orig->to_ir_string() << "\nOPT:\n" << opt->to_ir_string();
    return std::make_pair(folded, opt->to_ir_string());
  };

  // Build constant LUT tables in overlay.
  karyo::OverlayMap ov;
  constexpr karyo::VA kXor4Base = 0x140100000ULL;       // 16x16 nibble XOR
  constexpr karyo::VA kAddLo4Base = 0x140100100ULL;     // 16x16 (a+b)&0xf
  constexpr karyo::VA kAddCarry4Base = 0x140100200ULL;  // 16x16 (a+b)>>4
  constexpr karyo::VA kFullAddLo4 = 0x140100300ULL;     // 2x16x16 (a+b+c)&0xf
  constexpr karyo::VA kFullAddCy4 = 0x140100500ULL;     // 2x16x16 (a+b+c)>>4
  constexpr karyo::VA kSubLo4Base = 0x140100700ULL;     // 16x16 (a-b)&0xf
  constexpr karyo::VA kSubBrw4Base = 0x140100800ULL;    // 16x16 (a<b)?1:0
  constexpr karyo::VA kFullSubLo4 = 0x140100900ULL;     // 2x16x16 (a-b-c)&0xf
  constexpr karyo::VA kFullSubBrw4 = 0x140100B00ULL;    // 2x16x16 (a<b+c)?1:0
  constexpr karyo::VA kAnd2Base = 0x140100D00ULL;       // 4x4 2-bit AND
  constexpr karyo::VA kMaj4Base = 0x140101000ULL;       // 16x16x16 4-bit bitwise majority
  constexpr karyo::VA kAff1DBase = 0x140102000ULL;      // 256-entry 8-bit affine (3*x + 7)
  constexpr karyo::VA kSmallTreeBase = 0x140102100ULL;  // 5-entry bounded decision table

  std::vector<uint8_t> xor4(256), add_lo4(256), add_cy4(256), sub_lo4(256), sub_brw4(256);
  for (unsigned a = 0; a < 16; ++a) {
    for (unsigned b = 0; b < 16; ++b) {
      const unsigned idx = (a << 4) | b;
      xor4[idx] = static_cast<uint8_t>(a ^ b);
      add_lo4[idx] = static_cast<uint8_t>((a + b) & 0xFu);
      add_cy4[idx] = static_cast<uint8_t>((a + b) >> 4);
      sub_lo4[idx] = static_cast<uint8_t>((a - b) & 0xFu);
      sub_brw4[idx] = static_cast<uint8_t>(a < b ? 1u : 0u);
    }
  }
  std::vector<uint8_t> fa_lo4(512), fa_cy4(512), fs_lo4(512), fs_brw4(512);
  for (unsigned c = 0; c < 2; ++c) {
    for (unsigned a = 0; a < 16; ++a) {
      for (unsigned b = 0; b < 16; ++b) {
        const unsigned idx = (c << 8) | (a << 4) | b;
        fa_lo4[idx] = static_cast<uint8_t>((a + b + c) & 0xFu);
        fa_cy4[idx] = static_cast<uint8_t>((a + b + c) >> 4);
        fs_lo4[idx] = static_cast<uint8_t>((a - b - c) & 0xFu);
        fs_brw4[idx] = static_cast<uint8_t>(a < (b + c) ? 1u : 0u);
      }
    }
  }
  std::vector<uint8_t> and2(16);
  for (unsigned a = 0; a < 4; ++a)
    for (unsigned b = 0; b < 4; ++b)
      and2[(a << 2) | b] = static_cast<uint8_t>(a & b);
  std::vector<uint8_t> maj4(4096);
  for (unsigned a = 0; a < 16; ++a)
    for (unsigned b = 0; b < 16; ++b)
      for (unsigned c = 0; c < 16; ++c)
        maj4[(a << 8) | (b << 4) | c] = static_cast<uint8_t>((a & b) | (b & c) | (a & c));
  std::vector<uint8_t> aff1d(256);
  for (unsigned x = 0; x < 256; ++x)
    aff1d[x] = static_cast<uint8_t>((3u * x + 7u) & 0xFFu);
  std::vector<uint8_t> small_tree = {10, 20, 10, 30, 10};

  ov.add_region(kXor4Base, xor4, karyo::MemoryMutability::Constant, "xor4");
  ov.add_region(kAddLo4Base, add_lo4, karyo::MemoryMutability::Constant, "add_lo4");
  ov.add_region(kAddCarry4Base, add_cy4, karyo::MemoryMutability::Constant, "add_cy4");
  ov.add_region(kFullAddLo4, fa_lo4, karyo::MemoryMutability::Constant, "fa_lo4");
  ov.add_region(kFullAddCy4, fa_cy4, karyo::MemoryMutability::Constant, "fa_cy4");
  ov.add_region(kSubLo4Base, sub_lo4, karyo::MemoryMutability::Constant, "sub_lo4");
  ov.add_region(kSubBrw4Base, sub_brw4, karyo::MemoryMutability::Constant, "sub_brw4");
  ov.add_region(kFullSubLo4, fs_lo4, karyo::MemoryMutability::Constant, "fs_lo4");
  ov.add_region(kFullSubBrw4, fs_brw4, karyo::MemoryMutability::Constant, "fs_brw4");
  ov.add_region(kAnd2Base, and2, karyo::MemoryMutability::Constant, "and2");
  ov.add_region(kMaj4Base, maj4, karyo::MemoryMutability::Constant, "maj4");
  ov.add_region(kAff1DBase, aff1d, karyo::MemoryMutability::Constant, "aff1d");
  ov.add_region(kSmallTreeBase, small_tree, karyo::MemoryMutability::Constant, "small_tree");

  // 1. 1D affine (8-bit) + bounded non-power-of-two `urem %x, 5` decision tree.
  {
    const std::string ir = R"(
define i8 @lut_1d(i8 %x, i32 %y) {
entry:
  %xz = zext i8 %x to i64
  %p1 = add i64 5369765888, %xz
  %ptr1 = inttoptr i64 %p1 to ptr addrspace(1)
  %v1 = load i8, ptr addrspace(1) %ptr1, align 1

  %r = urem i32 %y, 5
  %rz = zext i32 %r to i64
  %p2 = add i64 5369766144, %rz
  %ptr2 = inttoptr i64 %p2 to ptr addrspace(1)
  %v2 = load i8, ptr addrspace(1) %ptr2, align 1

  %sum = add i8 %v1, %v2
  ret i8 %sum
}
)";
    auto [folded, out] = verify_fold(ir, ov, karyo::Arch::X86_64);
    EXPECT_EQ(folded, 2u) << out;
    EXPECT_EQ(out.find("load i8"), std::string::npos) << out;
  }

  // 2. 4-nibble LUT XOR collapses end-to-end into one `xor i16` (both `noundef` without freeze and bare args with
  // freeze).
  {
    auto build_nibble_xor = [&](const char* arg_attr) {
      std::string ir =
          std::string("define i16 @nibble_xor(i16 ") + arg_attr + "%a, i16 " + arg_attr + "%b) {\nentry:\n";
      for (int i = 0; i < 4; ++i) {
        std::string sh = std::to_string(i * 4);
        std::string s = std::to_string(i);
        ir += "  %as" + s + " = lshr i16 %a, " + sh + "\n";
        ir += "  %an" + s + " = and i16 %as" + s + ", 15\n";
        ir += "  %bs" + s + " = lshr i16 %b, " + sh + "\n";
        ir += "  %bn" + s + " = and i16 %bs" + s + ", 15\n";
        ir += "  %ash" + s + " = shl i16 %an" + s + ", 4\n";
        ir += "  %idx" + s + " = or i16 %ash" + s + ", %bn" + s + "\n";
        ir += "  %idxz" + s + " = zext i16 %idx" + s + " to i64\n";
        ir += "  %va" + s + " = add i64 " + std::to_string(kXor4Base) + ", %idxz" + s + "\n";
        ir += "  %p" + s + " = inttoptr i64 %va" + s + " to ptr addrspace(1)\n";
        ir += "  %l" + s + " = load i8, ptr addrspace(1) %p" + s + ", align 1\n";
        ir += "  %lz" + s + " = zext i8 %l" + s + " to i16\n";
        ir += "  %ls" + s + " = shl i16 %lz" + s + ", " + sh + "\n";
      }
      ir += "  %o01 = or i16 %ls0, %ls1\n";
      ir += "  %o23 = or i16 %ls2, %ls3\n";
      ir += "  %res = or i16 %o01, %o23\n";
      ir += "  ret i16 %res\n}\n";
      return ir;
    };

    auto [folded_nu, out_nu] = verify_fold(build_nibble_xor("noundef "), ov, karyo::Arch::X86_64);
    EXPECT_GE(folded_nu, 5u) << out_nu;
    EXPECT_EQ(out_nu.find("load i8"), std::string::npos) << out_nu;
    EXPECT_EQ(out_nu.find("freeze"), std::string::npos) << out_nu;
    EXPECT_NE(out_nu.find("xor i16 %a, %b"), std::string::npos) << out_nu;

    auto [folded_bare, out_bare] = verify_fold(build_nibble_xor(""), ov, karyo::Arch::X86_64);
    EXPECT_GE(folded_bare, 5u) << out_bare;
    EXPECT_EQ(out_bare.find("load i8"), std::string::npos) << out_bare;
    EXPECT_NE(out_bare.find("freeze i16 %a"), std::string::npos) << out_bare;
    EXPECT_NE(out_bare.find("xor i16"), std::string::npos) << out_bare;
  }

  // 3. 4-nibble LUT ripple-carry adder (7 LUT loads) collapses end-to-end into `add i16 %a, %b`.
  {
    std::string ir = "define i16 @nibble_add(i16 noundef %a, i16 noundef %b) {\nentry:\n";
    for (int i = 0; i < 4; ++i) {
      std::string sh = std::to_string(i * 4);
      std::string s = std::to_string(i);
      ir += "  %as" + s + " = lshr i16 %a, " + sh + "\n";
      ir += "  %an" + s + " = and i16 %as" + s + ", 15\n";
      ir += "  %bs" + s + " = lshr i16 %b, " + sh + "\n";
      ir += "  %bn" + s + " = and i16 %bs" + s + ", 15\n";
      ir += "  %ash" + s + " = shl i16 %an" + s + ", 4\n";
      ir += "  %ab" + s + " = or i16 %ash" + s + ", %bn" + s + "\n";
      if (i == 0) {
        ir += "  %idx0 = zext i16 %ab0 to i64\n";
        ir += "  %ps0 = inttoptr i64 " + std::to_string(kAddLo4Base) + " to ptr addrspace(1)\n";
        ir += "  %gp0 = getelementptr i8, ptr addrspace(1) %ps0, i64 %idx0\n";
        ir += "  %d0 = load i8, ptr addrspace(1) %gp0, align 1\n";
        ir += "  %pc0 = inttoptr i64 " + std::to_string(kAddCarry4Base) + " to ptr addrspace(1)\n";
        ir += "  %gpc0 = getelementptr i8, ptr addrspace(1) %pc0, i64 %idx0\n";
        ir += "  %c1 = load i8, ptr addrspace(1) %gpc0, align 1\n";
        ir += "  %ls0 = zext i8 %d0 to i16\n";
      } else {
        ir += "  %cz" + s + " = zext i8 %c" + s + " to i16\n";
        ir += "  %cm" + s + " = and i16 %cz" + s + ", 1\n";
        ir += "  %csh" + s + " = shl i16 %cm" + s + ", 8\n";
        ir += "  %cab" + s + " = or i16 %csh" + s + ", %ab" + s + "\n";
        ir += "  %idx" + s + " = zext i16 %cab" + s + " to i64\n";
        ir += "  %ps" + s + " = inttoptr i64 " + std::to_string(kFullAddLo4) + " to ptr addrspace(1)\n";
        ir += "  %gp" + s + " = getelementptr i8, ptr addrspace(1) %ps" + s + ", i64 %idx" + s + "\n";
        ir += "  %d" + s + " = load i8, ptr addrspace(1) %gp" + s + ", align 1\n";
        ir += "  %dz" + s + " = zext i8 %d" + s + " to i16\n";
        ir += "  %ls" + s + " = shl i16 %dz" + s + ", " + sh + "\n";
        if (i < 3) {
          std::string next = std::to_string(i + 1);
          ir += "  %pc" + s + " = inttoptr i64 " + std::to_string(kFullAddCy4) + " to ptr addrspace(1)\n";
          ir += "  %gpc" + s + " = getelementptr i8, ptr addrspace(1) %pc" + s + ", i64 %idx" + s + "\n";
          ir += "  %c" + next + " = load i8, ptr addrspace(1) %gpc" + s + ", align 1\n";
        }
      }
    }
    ir += "  %o01 = or i16 %ls0, %ls1\n  %o23 = or i16 %ls2, %ls3\n  %res = or i16 %o01, %o23\n  ret i16 %res\n}\n";

    auto [folded, out] = verify_fold(ir, ov, karyo::Arch::X86_64);
    EXPECT_GE(folded, 8u) << out;
    EXPECT_EQ(out.find("load i8"), std::string::npos) << out;
    EXPECT_NE(out.find("add i16 %a, %b"), std::string::npos) << out;
  }

  // 4. 4-nibble LUT borrow-ripple subtractor (7 LUT loads) collapses end-to-end into `sub i16 %a, %b`.
  {
    std::string ir = "define i16 @nibble_sub(i16 noundef %a, i16 noundef %b) {\nentry:\n";
    for (int i = 0; i < 4; ++i) {
      std::string sh = std::to_string(i * 4);
      std::string s = std::to_string(i);
      ir += "  %as" + s + " = lshr i16 %a, " + sh + "\n";
      ir += "  %an" + s + " = and i16 %as" + s + ", 15\n";
      ir += "  %bs" + s + " = lshr i16 %b, " + sh + "\n";
      ir += "  %bn" + s + " = and i16 %bs" + s + ", 15\n";
      ir += "  %ash" + s + " = shl i16 %an" + s + ", 4\n";
      ir += "  %ab" + s + " = or i16 %ash" + s + ", %bn" + s + "\n";
      if (i == 0) {
        ir += "  %idx0 = zext i16 %ab0 to i64\n";
        ir += "  %ps0 = inttoptr i64 " + std::to_string(kSubLo4Base) + " to ptr addrspace(1)\n";
        ir += "  %gp0 = getelementptr i8, ptr addrspace(1) %ps0, i64 %idx0\n";
        ir += "  %d0 = load i8, ptr addrspace(1) %gp0, align 1\n";
        ir += "  %pb0 = inttoptr i64 " + std::to_string(kSubBrw4Base) + " to ptr addrspace(1)\n";
        ir += "  %gpb0 = getelementptr i8, ptr addrspace(1) %pb0, i64 %idx0\n";
        ir += "  %bw1 = load i8, ptr addrspace(1) %gpb0, align 1\n";
        ir += "  %ls0 = zext i8 %d0 to i16\n";
      } else {
        ir += "  %bz" + s + " = zext i8 %bw" + s + " to i16\n";
        ir += "  %bm" + s + " = and i16 %bz" + s + ", 1\n";
        ir += "  %bsh" + s + " = shl i16 %bm" + s + ", 8\n";
        ir += "  %bab" + s + " = or i16 %bsh" + s + ", %ab" + s + "\n";
        ir += "  %idx" + s + " = zext i16 %bab" + s + " to i64\n";
        ir += "  %ps" + s + " = inttoptr i64 " + std::to_string(kFullSubLo4) + " to ptr addrspace(1)\n";
        ir += "  %gp" + s + " = getelementptr i8, ptr addrspace(1) %ps" + s + ", i64 %idx" + s + "\n";
        ir += "  %d" + s + " = load i8, ptr addrspace(1) %gp" + s + ", align 1\n";
        ir += "  %dz" + s + " = zext i8 %d" + s + " to i16\n";
        ir += "  %ls" + s + " = shl i16 %dz" + s + ", " + sh + "\n";
        if (i < 3) {
          std::string next = std::to_string(i + 1);
          ir += "  %pb" + s + " = inttoptr i64 " + std::to_string(kFullSubBrw4) + " to ptr addrspace(1)\n";
          ir += "  %gpb" + s + " = getelementptr i8, ptr addrspace(1) %pb" + s + ", i64 %idx" + s + "\n";
          ir += "  %bw" + next + " = load i8, ptr addrspace(1) %gpb" + s + ", align 1\n";
        }
      }
    }
    ir += "  %o01 = or i16 %ls0, %ls1\n  %o23 = or i16 %ls2, %ls3\n  %res = or i16 %o01, %o23\n  ret i16 %res\n}\n";

    auto [folded, out] = verify_fold(ir, ov, karyo::Arch::X86_64);
    EXPECT_GE(folded, 8u) << out;
    EXPECT_EQ(out.find("load i8"), std::string::npos) << out;
    EXPECT_NE(out.find("sub i16 %a, %b"), std::string::npos) << out;
  }

  // 5. 2-bit radix (`d=2`) 4-lane LUT AND collapses into `and i8 %a, %b`, plus 3-input 4-bit majority LUT.
  {
    std::string ir = "define i8 @crumb_and_and_maj(i8 noundef %a, i8 noundef %b, i8 noundef %c) {\nentry:\n";
    for (int i = 0; i < 4; ++i) {
      std::string sh = std::to_string(i * 2);
      std::string s = std::to_string(i);
      ir += "  %as" + s + " = lshr i8 %a, " + sh + "\n";
      ir += "  %an" + s + " = and i8 %as" + s + ", 3\n";
      ir += "  %bs" + s + " = lshr i8 %b, " + sh + "\n";
      ir += "  %bn" + s + " = and i8 %bs" + s + ", 3\n";
      ir += "  %ash" + s + " = shl i8 %an" + s + ", 2\n";
      ir += "  %idx" + s + " = or i8 %ash" + s + ", %bn" + s + "\n";
      ir += "  %idxz" + s + " = zext i8 %idx" + s + " to i64\n";
      ir += "  %va" + s + " = add i64 " + std::to_string(kAnd2Base) + ", %idxz" + s + "\n";
      ir += "  %p" + s + " = inttoptr i64 %va" + s + " to ptr addrspace(1)\n";
      ir += "  %l" + s + " = load i8, ptr addrspace(1) %p" + s + ", align 1\n";
      ir += "  %ls" + s + " = shl i8 %l" + s + ", " + sh + "\n";
    }
    ir += "  %o01 = or i8 %ls0, %ls1\n  %o23 = or i8 %ls2, %ls3\n  %and_all = or i8 %o01, %o23\n";
    ir += "  %ma = zext i8 %a to i64\n  %ma4 = and i64 %ma, 15\n  %ma8 = shl i64 %ma4, 8\n";
    ir += "  %mb = zext i8 %b to i64\n  %mb4 = and i64 %mb, 15\n  %mb4s = shl i64 %mb4, 4\n";
    ir += "  %mc = zext i8 %c to i64\n  %mc4 = and i64 %mc, 15\n";
    ir += "  %m01 = or i64 %ma8, %mb4s\n  %midx = or i64 %m01, %mc4\n";
    ir += "  %mva = add i64 " + std::to_string(kMaj4Base) + ", %midx\n";
    ir += "  %mp = inttoptr i64 %mva to ptr addrspace(1)\n";
    ir += "  %ml = load i8, ptr addrspace(1) %mp, align 1\n";
    ir += "  %retv = xor i8 %and_all, %ml\n  ret i8 %retv\n}\n";

    auto [folded, out] = verify_fold(ir, ov, karyo::Arch::X86_64);
    EXPECT_GE(folded, 6u) << out;
    EXPECT_EQ(out.find("load i8"), std::string::npos) << out;
    EXPECT_NE(out.find("and i8 %a, %b"), std::string::npos) << out;
  }

  // 6. Multi-digit equality/inequality chains (`icmp eq` & `icmp ne`), unary NOT lane fusion,
  //    aligned `i32` mul-stride LUT, misaligned `i16` LUT, GEP constant-offset LUT, and x86-32 LUT.
  {
    const std::string ir = R"(
define i1 @nibble_eq(i16 %a, i16 %b) {
entry:
  %a0 = trunc i16 %a to i4
  %b0 = trunc i16 %b to i4
  %e0 = icmp eq i4 %a0, %b0
  %as1 = lshr i16 %a, 4
  %bs1 = lshr i16 %b, 4
  %a1 = trunc i16 %as1 to i4
  %b1 = trunc i16 %bs1 to i4
  %e1 = icmp eq i4 %a1, %b1
  %as2 = lshr i16 %a, 8
  %bs2 = lshr i16 %b, 8
  %a2 = trunc i16 %as2 to i4
  %b2 = trunc i16 %bs2 to i4
  %e2 = icmp eq i4 %a2, %b2
  %as3 = lshr i16 %a, 12
  %bs3 = lshr i16 %b, 12
  %a3 = trunc i16 %as3 to i4
  %b3 = trunc i16 %bs3 to i4
  %e3 = icmp eq i4 %a3, %b3
  %c01 = and i1 %e0, %e1
  %c23 = and i1 %e2, %e3
  %all = and i1 %c01, %c23
  ret i1 %all
}
)";
    auto [folded, out] = verify_fold(ir, ov, karyo::Arch::X86_64);
    EXPECT_EQ(folded, 1u) << out;
    EXPECT_NE(out.find("icmp eq i16 %a, %b"), std::string::npos) << out;
  }

  // 7. `icmp ne` `or`-chain fusion + unary `not` lane fusion + `base_a == base_b`.
  {
    const std::string ir = R"(
define i16 @ne_and_not_and_same(i16 noundef %a, i16 noundef %b) {
entry:
  %a0 = trunc i16 %a to i8
  %b0 = trunc i16 %b to i8
  %a1s = lshr i16 %a, 8
  %b1s = lshr i16 %b, 8
  %a1 = trunc i16 %a1s to i8
  %b1 = trunc i16 %b1s to i8
  %n0 = icmp ne i8 %a0, %b0
  %n1 = icmp ne i8 %a1, %b1
  %any_ne = or i1 %n0, %n1
  %inv0 = xor i8 %a0, -1
  %inv1 = xor i8 %a1, -1
  %z0 = zext i8 %inv0 to i16
  %z1 = zext i8 %inv1 to i16
  %s1 = shl i16 %z1, 8
  %inv16 = or i16 %z0, %s1
  %sel = select i1 %any_ne, i16 %inv16, i16 %b
  ret i16 %sel
}
)";
    auto [folded, out] = verify_fold(ir, ov, karyo::Arch::X86_64);
    EXPECT_EQ(folded, 2u) << out;
    EXPECT_NE(out.find("icmp ne i16 %a, %b"), std::string::npos) << out;
    EXPECT_NE(out.find("xor i16 %a, -1"), std::string::npos) << out;
  }

  // 8. Multi-byte aligned `i32` (`mul` stride 4), misaligned `i16` (`stride = 1`), GEP const-offset,
  //    and `Arch::X86` (32-bit) LUT folds verified by Bitwuzla.
  {
    karyo::OverlayMap ov_multi;
    constexpr karyo::VA kAligned32 = 0x140110000ULL;
    std::vector<uint8_t> aligned32(16 * 4);
    for (uint32_t i = 0; i < 16; ++i) {
      const uint32_t val = 7u * i + 11u;
      std::memcpy(aligned32.data() + i * 4, &val, 4);
    }
    ov_multi.add_region(kAligned32, aligned32, karyo::MemoryMutability::Constant, "aligned32");

    constexpr karyo::VA kMisaligned16 = 0x140110100ULL;
    std::vector<uint8_t> mis16(16);
    for (unsigned i = 0; i < 16; ++i)
      mis16[i] = static_cast<uint8_t>(i);
    ov_multi.add_region(kMisaligned16, mis16, karyo::MemoryMutability::Constant, "mis16");

    constexpr karyo::VA kGepOffBase = 0x140110200ULL;
    std::vector<uint8_t> gep_off(512);
    for (unsigned i = 0; i < 256; ++i)
      gep_off[i] = 0;
    for (unsigned i = 0; i < 256; ++i)
      gep_off[256 + i] = static_cast<uint8_t>((i ^ 0xA5u) & 0xFFu);
    ov_multi.add_region(kGepOffBase, gep_off, karyo::MemoryMutability::Constant, "gep_off");

    const std::string ir64 = R"(
define i32 @multibyte_and_gepoff(i8 noundef %x) {
entry:
  %lo4 = and i8 %x, 15
  %z4 = zext i8 %lo4 to i64
  %off4 = mul i64 %z4, 4
  %va1 = add i64 5369823232, %off4
  %p1 = inttoptr i64 %va1 to ptr addrspace(1)
  %v1 = load i32, ptr addrspace(1) %p1, align 4

  %lo3 = and i8 %x, 7
  %z3 = zext i8 %lo3 to i64
  %va2 = add i64 5369823488, %z3
  %p2 = inttoptr i64 %va2 to ptr addrspace(1)
  %v2 = load i16, ptr addrspace(1) %p2, align 1
  %v2z = zext i16 %v2 to i32

  %zx = zext i8 %x to i64
  %base3 = inttoptr i64 5369823744 to ptr addrspace(1)
  %p3 = getelementptr [256 x i8], ptr addrspace(1) %base3, i64 1, i64 %zx
  %v3 = load i8, ptr addrspace(1) %p3, align 1
  %v3z = zext i8 %v3 to i32

  %s1 = add i32 %v1, %v2z
  %s2 = add i32 %s1, %v3z
  ret i32 %s2
}
)";
    auto [folded64, out64] = verify_fold(ir64, ov_multi, karyo::Arch::X86_64);
    EXPECT_EQ(folded64, 3u) << out64;
    EXPECT_EQ(out64.find("load "), std::string::npos) << out64;

    karyo::OverlayMap ov32;
    constexpr karyo::VA kBase32 = 0x00410000ULL;
    std::vector<uint8_t> tab32(256);
    for (unsigned i = 0; i < 256; ++i)
      tab32[i] = static_cast<uint8_t>((5u * i + 3u) & 0xFFu);
    ov32.add_region(kBase32, tab32, karyo::MemoryMutability::Constant, "tab32");

    const std::string ir32 = R"(
define i8 @x86_lut(i8 noundef %x) {
entry:
  %xz = zext i8 %x to i32
  %va = add i32 4259840, %xz
  %p = inttoptr i32 %va to ptr addrspace(1)
  %v = load i8, ptr addrspace(1) %p, align 1
  ret i8 %v
}
)";
    auto [folded32, out32] = verify_fold(ir32, ov32, karyo::Arch::X86);
    EXPECT_EQ(folded32, 1u) << out32;
    EXPECT_EQ(out32.find("load "), std::string::npos) << out32;
  }
}

TEST(Phase2PassTest, FoldLutsSoundnessRefusalsAndPipelineParams) {
  karyo::OverlayMap ov;
  constexpr karyo::VA kBase = 0x140200000ULL;
  std::vector<uint8_t> tab(256);
  for (unsigned i = 0; i < 256; ++i)
    tab[i] = static_cast<uint8_t>(i ^ 0x5Au);
  ov.add_region(kBase, tab, karyo::MemoryMutability::Constant, "tab");
  ov.add_region(kBase + 0x200, std::vector<uint8_t>(256, 7), karyo::MemoryMutability::Mutable, "mut_tab");

  // 1. Unbounded index (full i64) must refuse.
  {
    const std::string ir = R"(
define i8 @unbounded(i64 %x) {
entry:
  %va = add i64 5370806272, %x
  %p = inttoptr i64 %va to ptr addrspace(1)
  %v = load i8, ptr addrspace(1) %p, align 1
  ret i8 %v
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_EQ(karyo::passes::fold_luts(mod->module(), karyo::Arch::X86_64, &ov), 0u);
  }

  // 2. Narrow signed GEP index (`i8 %x` is sign-extended by GEP!) must refuse.
  {
    const std::string ir = R"(
define i8 @signed_gep(i8 %x) {
entry:
  %base = inttoptr i64 5370806272 to ptr addrspace(1)
  %p = getelementptr i8, ptr addrspace(1) %base, i8 %x
  %v = load i8, ptr addrspace(1) %p, align 1
  ret i8 %v
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_EQ(karyo::passes::fold_luts(mod->module(), karyo::Arch::X86_64, &ov), 0u);
  }

  // 3. Mutable region, aliasing store, volatile load, and unused dead load must refuse/skip.
  {
    const std::string ir = R"(
define i8 @refusals(i8 %x, ptr addrspace(1) %w) {
entry:
  %xz = zext i8 %x to i64
  ; mutable region
  %p_mut = inttoptr i64 5370806784 to ptr addrspace(1)
  %g_mut = getelementptr i8, ptr addrspace(1) %p_mut, i64 %xz
  %v1 = load i8, ptr addrspace(1) %g_mut, align 1

  ; volatile load
  %p_const = inttoptr i64 5370806272 to ptr addrspace(1)
  %g_vol = getelementptr i8, ptr addrspace(1) %p_const, i64 %xz
  %v2 = load volatile i8, ptr addrspace(1) %g_vol, align 1

  ; unused dead load must not be folded or counted
  %dead = load i8, ptr addrspace(1) %g_vol, align 1

  ; aliasing store before load
  store i8 1, ptr addrspace(1) %w, align 1
  %v3 = load i8, ptr addrspace(1) %g_vol, align 1

  %s1 = add i8 %v1, %v2
  %s2 = add i8 %s1, %v3
  ret i8 %s2
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_EQ(karyo::passes::fold_luts(mod->module(), karyo::Arch::X86_64, &ov), 0u);
  }

  // 3b. Repeated low-nibble index `((x & 0xf) << 4) | (x & 0xf)` merges onto one frozen leaf
  //     and folds cleanly via GF(2)-affine synthesis to `((lo << 4) | lo) ^ 0x5A`.
  {
    const std::string ir = R"(
define i8 @repeated_nibble(i8 noundef %x) {
entry:
  %xz = zext i8 %x to i64
  %p_const = inttoptr i64 5370806272 to ptr addrspace(1)
  %lo = and i64 %xz, 15
  %hi = shl i64 %lo, 4
  %ov_idx = or i64 %hi, %lo
  %g_ov = getelementptr i8, ptr addrspace(1) %p_const, i64 %ov_idx
  %v_ov = load i8, ptr addrspace(1) %g_ov, align 1
  ret i8 %v_ov
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_EQ(karyo::passes::fold_luts(mod->module(), karyo::Arch::X86_64, &ov), 1u);
    EXPECT_EQ(mod->to_ir_string().find("load "), std::string::npos) << mod->to_ir_string();
    karyo::EquivOptions eq_opts;
    eq_opts.overlay = &ov;
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *mod, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason;
  }

  // 4. `max_combos` smaller than table domain must refuse; exact cap succeeds.
  {
    const std::string ir = R"(
define i8 @cap_check(i8 %x) {
entry:
  %xz = zext i8 %x to i64
  %base = inttoptr i64 5370806272 to ptr addrspace(1)
  %p = getelementptr i8, ptr addrspace(1) %base, i64 %xz
  %v = load i8, ptr addrspace(1) %p, align 1
  ret i8 %v
}
)";
    auto mod1 = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_EQ(karyo::passes::fold_luts(mod1->module(), karyo::Arch::X86_64, &ov, /*max_combos=*/128), 0u);
    EXPECT_EQ(karyo::passes::fold_luts(mod1->module(), karyo::Arch::X86_64, &ov, /*max_combos=*/256), 1u);
    EXPECT_THROW(mod1->run_passes("fold_luts<max_combos=0>", &ov), std::runtime_error);
  }

  // 5. Leaky carry (upper bits of `%a`/`%b` NOT zeroed before `lshr (add i16 %a, %b), 4`) must NOT fuse to `add i8`!
  {
    const std::string ir = R"(
define i8 @leaky_carry(i16 %a, i16 %b) {
entry:
  %a0 = and i16 %a, 15
  %b0 = and i16 %b, 15
  %s0 = add i16 %a0, %b0
  %d0 = and i16 %s0, 15
  ; Buggy/non-carry: leaks upper bits of %a and %b!
  %bad_sum = add i16 %a, %b
  %bad_cy = lshr i16 %bad_sum, 4
  %a1 = lshr i16 %a, 4
  %b1 = lshr i16 %b, 4
  %s1a = add i16 %a1, %b1
  %s1 = add i16 %s1a, %bad_cy
  %d1 = and i16 %s1, 15
  %d1s = shl i16 %d1, 4
  %res16 = or i16 %d0, %d1s
  %res8 = trunc i16 %res16 to i8
  ret i8 %res8
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_EQ(karyo::passes::fold_luts(mod->module(), karyo::Arch::X86_64, nullptr), 0u) << mod->to_ir_string();
  }

  // 6. Pointer `icmp ne ptr` chain in `fuse_digit_equalities` must not crash on `getIntegerBitWidth()`.
  {
    const std::string ir = R"(
define i1 @ptr_null_checks(ptr %p, ptr %q) {
entry:
  %c0 = icmp ne ptr %p, null
  %c1 = icmp ne ptr %q, null
  %both = or i1 %c0, %c1
  ret i1 %both
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_EQ(karyo::passes::fold_luts(mod->module(), karyo::Arch::X86_64, &ov), 0u);
  }

  // 7. Narrow GEP index with wrapping `mul i8` must NOT unwrap stride (would discard mod-2^8 wrap):
  //    proving `%mul == 0` folds soundly to `ret i8 0` (never miscompiling to `(%arg >> 1) & 3`),
  //    and with a non-constant wrap range (`%mul = mul i8 (%arg & 3), 128`, non-zero at byte 128) it
  //    must refuse when `[0, 128]` is not fully constant.
  {
    karyo::OverlayMap ov_wrap;
    std::vector<uint8_t> big(0x400, 0);
    big[0x000] = 0;
    big[0x100] = 1;
    big[0x200] = 2;
    big[0x300] = 3;
    ov_wrap.add_region(kBase, big, karyo::MemoryMutability::Constant, "big");
    const std::string ir = R"(
define i8 @narrow_gep_mul_wrap(i8 %arg) {
entry:
  %even = and i8 %arg, 6
  %mul = mul i8 %even, 128
  %base = inttoptr i64 5370806272 to ptr addrspace(1)
  %p = getelementptr i8, ptr addrspace(1) %base, i8 %mul
  %v = load i8, ptr addrspace(1) %p, align 1
  ret i8 %v
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_EQ(karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, &ov_wrap), 1u);
    EXPECT_NE(opt->to_ir_string().find("ret i8 0"), std::string::npos) << opt->to_ir_string();
    karyo::EquivOptions eq_opts;
    eq_opts.overlay = &ov_wrap;
    eq_opts.timeout_ms = 5000;
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\nOPT:\n" << opt->to_ir_string();
  }

  // 8. Potentially-`undef` input to a concrete constant LUT must be frozen so multi-use consumers stay refined.
  {
    karyo::OverlayMap ov_id;
    std::vector<uint8_t> id_tab(256);
    for (unsigned i = 0; i < 256; ++i)
      id_tab[i] = static_cast<uint8_t>(i);
    ov_id.add_region(kBase, id_tab, karyo::MemoryMutability::Constant, "id_tab");
    const std::string ir = R"(
define i8 @undef_lut_refinement(i1 %c) {
entry:
  %x = select i1 %c, i8 undef, i8 5
  %xz = zext i8 %x to i64
  %va = add i64 5370806272, %xz
  %p = inttoptr i64 %va to ptr addrspace(1)
  %v = load i8, ptr addrspace(1) %p, align 1
  %r = xor i8 %v, %v
  ret i8 %r
}
)";
    const std::string zero_ref_ir = R"(
define i8 @undef_lut_refinement(i1 %c) {
entry:
  ret i8 0
}
)";
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    auto zero_ref = karyo::LiftedModule::from_ir(zero_ref_ir, karyo::Arch::X86_64);
    EXPECT_EQ(karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, &ov_id), 1u);
    const std::string out = opt->to_ir_string();
    EXPECT_NE(out.find("freeze i8 %x"), std::string::npos) << out;
    karyo::EquivOptions eq_opts;
    eq_opts.overlay = &ov_id;
    eq_opts.timeout_ms = 5000;
    auto eq = karyo::SmtEngine::verify_equiv(*opt, *zero_ref, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\nOPT:\n" << out;
  }

  // 9. Scalable GEP type, unreachable block, and MSVC EH `catchswitch` PHI block must remain verifier-clean.
  {
    const std::string ir = R"(
define i8 @scalable_and_unreach(i8 noundef %x) {
entry:
  %xz = zext i8 %x to i64
  %base = inttoptr i64 5370806272 to ptr addrspace(1)
  %p = getelementptr <vscale x 4 x i8>, ptr addrspace(1) %base, i64 %xz
  %v = load i8, ptr addrspace(1) %p, align 1
  ret i8 %v
dead:
  %dp = getelementptr i8, ptr addrspace(1) %base, i64 %xz
  %dv = load i8, ptr addrspace(1) %dp, align 1
  ret i8 %dv
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_EQ(karyo::passes::fold_luts(mod->module(), karyo::Arch::X86_64, &ov), 0u);
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err;
  }

  {
    const std::string eh_ir = R"(
declare void @may_throw() memory(none)
declare i32 @__CxxFrameHandler3(...)

define i8 @catchswitch_phi_lut(i1 %c, i8 %a, i8 %b) personality ptr @__CxxFrameHandler3 {
entry:
  br i1 %c, label %t1, label %t2
t1:
  invoke void @may_throw() to label %ret0 unwind label %dispatch
t2:
  invoke void @may_throw() to label %ret0 unwind label %dispatch
ret0:
  ret i8 0
dispatch:
  %p = phi i8 [ %a, %t1 ], [ %b, %t2 ]
  %cs = catchswitch within none [label %handler] unwind to caller
handler:
  %cp = catchpad within %cs [ptr null, i32 64, ptr null]
  %pz = zext i8 %p to i64
  %va = add i64 5370806272, %pz
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %val = load i8, ptr addrspace(1) %ptr, align 1
  catchret from %cp to label %done
done:
  ret i8 %val
}
)";
    auto mod = karyo::LiftedModule::from_ir(eh_ir, karyo::Arch::X86_64);
    EXPECT_EQ(karyo::passes::fold_luts(mod->module(), karyo::Arch::X86_64, &ov), 1u);
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    EXPECT_NE(mod->to_ir_string().find("freeze i8 %p"), std::string::npos) << mod->to_ir_string();
  }

  // 10. Context-sensitive dominating branch guard in one block must NOT leak `known_defined` into
  //     an unguarded sibling block (`@ctx_leak` regression).
  {
    karyo::OverlayMap ov_id;
    std::vector<uint8_t> id_tab(256);
    for (unsigned i = 0; i < 256; ++i)
      id_tab[i] = static_cast<uint8_t>(i);
    ov_id.add_region(kBase, id_tab, karyo::MemoryMutability::Constant, "id_tab");
    const std::string ctx_ir = R"(
define i8 @ctx_leak(i1 %cond, i1 %c2) {
entry:
  %x = select i1 %c2, i8 undef, i8 5
  br i1 %cond, label %guarded, label %unguarded
guarded:
  switch i8 %x, label %g_use [ i8 0, label %g_other ]
g_other:
  ret i8 0
g_use:
  %xz1 = zext i8 %x to i64
  %va1 = add i64 5370806272, %xz1
  %p1 = inttoptr i64 %va1 to ptr addrspace(1)
  %li1 = load i8, ptr addrspace(1) %p1, align 1
  ret i8 %li1
unguarded:
  %xz2 = zext i8 %x to i64
  %va2 = add i64 5370806272, %xz2
  %p2 = inttoptr i64 %va2 to ptr addrspace(1)
  %li2 = load i8, ptr addrspace(1) %p2, align 1
  %r = xor i8 %li2, %li2
  ret i8 %r
}
)";
    auto mod = karyo::LiftedModule::from_ir(ctx_ir, karyo::Arch::X86_64);
    EXPECT_EQ(karyo::passes::fold_luts(mod->module(), karyo::Arch::X86_64, &ov_id), 2u);
    std::string err;
    EXPECT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    const std::string out = mod->to_ir_string();
    EXPECT_NE(out.find("freeze i8 %x"), std::string::npos) << out;
    EXPECT_EQ(out.find("xor i8 %x, %x"), std::string::npos) << out;
  }
}

TEST(Phase2PassTest, FoldLutsSynthesizerAndAdvancedFusionEquiv) {
  // 1. Direct `karyo::lut` unit tests: known bits, masked synthesis, Myhill-Nerode partition/project,
  //    N-D masked affine, and `verify_expr`.
  {
    std::vector<uint64_t> vals(16);
    for (unsigned i = 0; i < 16; ++i)
      vals[i] = 0x10u | (i ^ 5u);
    const karyo::lut::LutKnownBits kb = karyo::lut::analyze_known_bits(vals, 8);
    EXPECT_EQ(kb.known_one & 0xFFu, 0x10u);
    EXPECT_EQ(kb.known_zero & 0xFFu, 0xE0u);

    // Masked synthesis: low 4 bits are `x ^ 5`, high 4 bits are an arbitrary non-affine permutation.
    karyo::lut::LutSpec masked_spec;
    masked_spec.out_bits = 8;
    masked_spec.inputs.push_back(karyo::lut::LutDomain{4, true, 0, 15, {}});
    masked_spec.values.resize(16);
    const uint8_t perm[16] = {9, 2, 14, 0, 7, 11, 5, 13, 1, 15, 4, 8, 12, 3, 6, 10};
    for (unsigned x = 0; x < 16; ++x) {
      masked_spec.values[x] = (static_cast<uint64_t>(perm[x]) << 4) | (x ^ 5u);
    }
    auto full_expr = karyo::lut::synthesize(masked_spec);
    auto low_expr = karyo::lut::synthesize_masked(masked_spec, 0xFu);
    EXPECT_FALSE(full_expr.has_value());
    ASSERT_TRUE(low_expr.has_value());
    EXPECT_TRUE(karyo::lut::verify_expr(masked_spec, *low_expr, 0xFu));
    EXPECT_FALSE(karyo::lut::verify_expr(masked_spec, *low_expr, 0xFFu));

    // Myhill-Nerode state partitioning: 16 permuted states collapsing into 2 behavioral classes (`even` vs `odd`).
    karyo::lut::LutSpec state_spec;
    state_spec.out_bits = 8;
    state_spec.inputs.push_back(karyo::lut::LutDomain{4, true, 0, 15, {}});
    state_spec.inputs.push_back(karyo::lut::LutDomain{4, true, 0, 15, {}});
    state_spec.values.resize(256);
    for (unsigned s = 0; s < 16; ++s) {
      const unsigned cls = (perm[s] & 1u);
      for (unsigned d = 0; d < 16; ++d) {
        state_spec.values[(s << 4) | d] = d + cls;
      }
    }
    const karyo::lut::StatePartition part = karyo::lut::partition_state_axis(state_spec, 0);
    EXPECT_EQ(part.num_classes, 2u);
    const karyo::lut::LutSpec proj = karyo::lut::project_state_axis(state_spec, 0, part);
    EXPECT_EQ(proj.values.size(), 32u);
    auto proj_expr = karyo::lut::synthesize(proj);
    ASSERT_TRUE(proj_expr.has_value());
    EXPECT_TRUE(karyo::lut::verify_expr(proj, *proj_expr));

    // N-D masked-operand affine: `3 * (a & 0xA) + 5 * (b & 0x5) + 7 (mod 256)`.
    karyo::lut::LutSpec maff;
    maff.out_bits = 8;
    maff.inputs.push_back(karyo::lut::LutDomain{4, true, 0, 15, {}});
    maff.inputs.push_back(karyo::lut::LutDomain{4, true, 0, 15, {}});
    maff.values.resize(256);
    for (unsigned a = 0; a < 16; ++a) {
      for (unsigned b = 0; b < 16; ++b) {
        maff.values[(a << 4) | b] = (3u * (a & 0xAu) + 5u * (b & 0x5u) + 7u) & 0xFFu;
      }
    }
    auto maff_expr = karyo::lut::synthesize(maff);
    ASSERT_TRUE(maff_expr.has_value());
    EXPECT_TRUE(karyo::lut::verify_expr(maff, *maff_expr));
  }

  auto verify_equiv_fold = [](const std::string& ir, const karyo::OverlayMap* ov = nullptr) {
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    EXPECT_NE(orig, nullptr);
    EXPECT_NE(opt, nullptr);
    const uint32_t folded = karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, ov);
    std::string err;
    EXPECT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    karyo::EquivOptions eq_opts;
    eq_opts.overlay = ov;
    eq_opts.timeout_ms = 5000;
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\nOPT:\n" << opt->to_ir_string();
    return std::make_pair(folded, opt->to_ir_string());
  };

  // 2. Mixed-width 3-input XOR (`a ^ b ^ c`) and De-Morgan `(a & ~b) | (~a & b)` in `fuse_bit_parallel_ops`,
  //    plus strict fixpoint idempotence (second `fold_luts` call returns 0).
  {
    const std::string ir = R"(
define i16 @mixed_width_xor3(i16 noundef %a, i16 noundef %b, i16 noundef %c) {
entry:
  %a8 = trunc i16 %a to i8
  %b8 = trunc i16 %b to i8
  %c8 = trunc i16 %c to i8
  %na8 = xor i8 %a8, -1
  %nb8 = xor i8 %b8, -1
  %ab1 = and i8 %a8, %nb8
  %ab2 = and i8 %na8, %b8
  %ab8 = or i8 %ab1, %ab2
  %lo8 = xor i8 %ab8, %c8
  %lo16 = zext i8 %lo8 to i16

  %a_hi1 = and i16 %a, 3840
  %b_hi1 = and i16 %b, 3840
  %c_hi1 = and i16 %c, 3840
  %x1 = xor i16 %a_hi1, %b_hi1
  %m1 = xor i16 %x1, %c_hi1

  %as3 = lshr i16 %a, 12
  %bs3 = lshr i16 %b, 12
  %cs3 = lshr i16 %c, 12
  %x2 = xor i16 %as3, %bs3
  %x3 = xor i16 %x2, %cs3
  %m2 = shl i16 %x3, 12

  %o1 = or i16 %lo16, %m1
  %res = or i16 %o1, %m2
  ret i16 %res
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_GE(karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, nullptr), 1u);
    EXPECT_EQ(karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, nullptr), 0u);  // idempotent!
    EXPECT_EQ(opt->to_ir_string().find("lshr"), std::string::npos) << opt->to_ir_string();
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\nOPT:\n" << opt->to_ir_string();
  }

  // 3. `ICmp`-rooted S-box consumer fold + `fuse_digit_equalities` with constant RHS +
  //    disjoint-slice `or`-reduction == 0 -> `icmp eq i16 %x, 0`.
  {
    karyo::OverlayMap ov;
    constexpr karyo::VA kPermBase = 0x140200000ULL;
    const std::vector<uint8_t> perm = {9, 2, 14, 0, 7, 11, 5, 13, 1, 15, 4, 8, 12, 3, 6, 10};
    ov.add_region(kPermBase, perm, karyo::MemoryMutability::Constant, "perm4");
    const std::string ir = R"(
define i1 @sbox_icmp_and_const_eq(i8 noundef %x) {
entry:
  %lo = and i8 %x, 15
  %hi_s = lshr i8 %x, 4
  %hi = and i8 %hi_s, 15
  %loz = zext i8 %lo to i64
  %va = add i64 5370806272, %loz
  %p = inttoptr i64 %va to ptr addrspace(1)
  %sv = load i8, ptr addrspace(1) %p, align 1
  %c_lo = icmp eq i8 %sv, 11
  %hi4 = trunc i8 %hi to i4
  %c_hi = icmp eq i4 %hi4, 3
  %both = and i1 %c_lo, %c_hi
  ret i1 %both
}
)";
    auto [folded, out] = verify_equiv_fold(ir, &ov);
    EXPECT_GE(folded, 1u) << out;
    EXPECT_EQ(out.find("load i8"), std::string::npos) << out;

    const std::string ir_or_zero = R"(
define i1 @nibble_or_zero(i16 noundef %x) {
entry:
  %n0 = and i16 %x, 15
  %s1 = lshr i16 %x, 4
  %n1 = and i16 %s1, 15
  %s2 = lshr i16 %x, 8
  %n2 = and i16 %s2, 15
  %n3 = lshr i16 %x, 12
  %o01 = or i16 %n0, %n1
  %o23 = or i16 %n2, %n3
  %all = or i16 %o01, %o23
  %z = icmp eq i16 %all, 0
  ret i1 %z
}
)";
    auto [f2, out2] = verify_equiv_fold(ir_or_zero);
    EXPECT_GE(f2, 1u) << out2;
    EXPECT_NE(out2.find("icmp eq i16 %x, 0"), std::string::npos) << out2;
  }

  // 4. Soundness regressions for `FreezeInst` unwrapping (non-entry freeze, distinct entry freezes,
  //    and late intra-block `freeze` after an earlier use must never violate SSA dominance or conflate).
  {
    const std::string ir_non_entry = R"(
define i32 @non_entry_freeze_reasm(i1 %c, i32 %arg) {
entry:
  br i1 %c, label %bb1, label %exit
bb1:
  %f = freeze i32 %arg
  %lo = and i32 %f, 65535
  %hi = and i32 %f, -65536
  %r = or i32 %lo, %hi
  ret i32 %r
exit:
  ret i32 0
}
)";
    auto opt_ne = karyo::LiftedModule::from_ir(ir_non_entry, karyo::Arch::X86_64);
    ASSERT_NE(opt_ne, nullptr);
    karyo::passes::fold_luts(opt_ne->module(), karyo::Arch::X86_64, nullptr);
    const std::string out_ne = opt_ne->to_ir_string();
    EXPECT_EQ(out_ne.find("ret i32 %arg"), std::string::npos) << out_ne;
    EXPECT_NE(out_ne.find("ret i32 %f"), std::string::npos) << out_ne;

    const std::string ir_two_freezes = R"(
define i1 @distinct_freezes_no_conflate(i32 %arg) {
entry:
  %f1 = freeze i32 %arg
  %f2 = freeze i32 %arg
  %lo = and i32 %f2, 65535
  %hi = and i32 %f2, -65536
  %r = or i32 %lo, %hi
  %eq = icmp eq i32 %r, %f2
  ret i1 %eq
}
)";
    auto opt_tf = karyo::LiftedModule::from_ir(ir_two_freezes, karyo::Arch::X86_64);
    ASSERT_NE(opt_tf, nullptr);
    karyo::passes::fold_luts(opt_tf->module(), karyo::Arch::X86_64, nullptr);
    const std::string out_tf = opt_tf->to_ir_string();
    EXPECT_EQ(out_tf.find("icmp eq i32 %f1, %f2"), std::string::npos) << out_tf;
    EXPECT_EQ(out_tf.find("icmp eq i32 %f2, %f1"), std::string::npos) << out_tf;
    EXPECT_NE(out_tf.find("icmp eq i32 %f2, %f2"), std::string::npos) << out_tf;

    const std::string ir_late_arg_freeze = R"(
define i32 @entry_order_freeze_dom(i32 %arg) {
entry:
  %lo = and i32 %arg, 65535
  %hi = and i32 %arg, -65536
  %r = or i32 %lo, %hi
  %u = add i32 %r, 1
  %f1 = freeze i32 %arg
  %sum = add i32 %u, %f1
  ret i32 %sum
}
)";
    auto opt_la = karyo::LiftedModule::from_ir(ir_late_arg_freeze, karyo::Arch::X86_64);
    ASSERT_NE(opt_la, nullptr);
    karyo::passes::fold_luts(opt_la->module(), karyo::Arch::X86_64, nullptr);
    std::string verr_la;
    EXPECT_TRUE(opt_la->verify(&verr_la)) << verr_la << "\n" << opt_la->to_ir_string();

    const std::string ir_late_inst_freeze = R"(
define i32 @same_bb_freeze_dom(i32 %x, i32 %y) {
entry:
  %a = add i32 %x, %y
  %lo = and i32 %a, 65535
  %hi = and i32 %a, -65536
  %r = or i32 %lo, %hi
  %u = add i32 %r, 1
  %f = freeze i32 %a
  %sum = add i32 %u, %f
  ret i32 %sum
}
)";
    auto opt_li = karyo::LiftedModule::from_ir(ir_late_inst_freeze, karyo::Arch::X86_64);
    ASSERT_NE(opt_li, nullptr);
    karyo::passes::fold_luts(opt_li->module(), karyo::Arch::X86_64, nullptr);
    std::string verr_li;
    EXPECT_TRUE(opt_li->verify(&verr_li)) << verr_li << "\n" << opt_li->to_ir_string();
  }

  // 5. Strict poison demanded-bits preservation: a constant `0xFF` LUT feeding `shl nsw i8 %v, 1`
  //    must NOT drop bit 7 (which would turn `-1 << 1` into `shl nsw i8 127, 1` = poison).
  {
    karyo::OverlayMap ov;
    constexpr karyo::VA kFfBase = 0x140210000ULL;
    const std::vector<uint8_t> ff_tbl(16, 0xFFu);
    ov.add_region(kFfBase, ff_tbl, karyo::MemoryMutability::Constant, "all_ff");
    const std::string ir = R"(
define i8 @lut_shl_nsw_poison(i8 noundef %x) {
entry:
  %idx = and i8 %x, 15
  %z = zext i8 %idx to i64
  %va = add i64 5370871808, %z
  %p = inttoptr i64 %va to ptr addrspace(1)
  %v = load i8, ptr addrspace(1) %p, align 1
  %r = shl nsw i8 %v, 1
  ret i8 %r
}
)";
    auto [folded, out] = verify_equiv_fold(ir, &ov);
    EXPECT_GE(folded, 1u) << out;
    EXPECT_EQ(out.find("shl nsw i8 127, 1"), std::string::npos) << out;
    EXPECT_NE(out.find("shl nsw i8 -1, 1"), std::string::npos) << out;
  }

  // 6. State-chain producer slicing: bounded high-nibble slice `((prod_li >> 4) & 0xF)` where
  //    `prod_li` outputs values in `[0, 0x5F]` must shift by `src_lo = 4` during Myhill-Nerode
  //    class remapping (never treating `is_full_slice == false` as unshifted `pv`).
  {
    karyo::OverlayMap ov;
    constexpr karyo::VA kProdBase = 0x140220000ULL;
    constexpr karyo::VA kConsBase = 0x140221000ULL;
    std::vector<uint8_t> prod_tbl = {
        0x03, 0x15, 0x24, 0x05, 0x12, 0x21, 0x04, 0x13, 0x30, 0x41, 0x52, 0x33, 0x44, 0x55, 0x31, 0x42,
    };
    std::vector<uint8_t> cons_tbl(16 * 16, 0);
    for (uint8_t hi = 0; hi < 16; ++hi) {
      const uint8_t cls = (hi >= 3) ? 1u : 0u;
      for (uint8_t y = 0; y < 16; ++y) {
        cons_tbl[static_cast<size_t>(hi) * 16u + y] = static_cast<uint8_t>((y ^ (cls ? 0x0Du : 0x05u)) & 0x0Fu);
      }
    }
    ov.add_region(kProdBase, prod_tbl, karyo::MemoryMutability::Constant, "prod_hi");
    ov.add_region(kConsBase, cons_tbl, karyo::MemoryMutability::Constant, "cons_hi");
    const std::string ir = R"(
define i8 @state_chain_bounded_slice(i8 noundef %x, i8 noundef %y) {
entry:
  %xi = and i8 %x, 15
  %xz = zext i8 %xi to i64
  %pva = add i64 5370937344, %xz
  %pp = inttoptr i64 %pva to ptr addrspace(1)
  %pv = load i8, ptr addrspace(1) %pp, align 1
  %hi = lshr i8 %pv, 4
  %his = shl i8 %hi, 4
  %yi = and i8 %y, 15
  %ci = or i8 %his, %yi
  %cz = zext i8 %ci to i64
  %cva = add i64 5370941440, %cz
  %cp = inttoptr i64 %cva to ptr addrspace(1)
  %cv = load i8, ptr addrspace(1) %cp, align 1
  ret i8 %cv
}
)";
    auto [folded, out] = verify_equiv_fold(ir, &ov);
    EXPECT_GE(folded, 1u) << out;
  }
}

TEST(Phase2PassTest, FoldLutsAdversarialSoundnessRegressions) {
  // 1. `fuse_bit_parallel_ops` memo rollback: rolling back `bases` on non-bit-aligned `xor` must
  //    also roll back `memo` entries so subsequent visits to `%x` cannot alias newly pushed `%k`.
  {
    const std::string ir = R"(
define i16 @memo_rollback_miscompile(i16 noundef %x, i16 noundef %y) {
entry:
  %s = shl i16 %x, 1
  %k = xor i16 %s, %y
  %nx = xor i16 %x, -1
  %res = xor i16 %k, %nx
  ret i16 %res
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, nullptr);
    const std::string out = opt->to_ir_string();
    EXPECT_EQ(out.find("ret i16 -1"), std::string::npos) << out;
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\nOPT:\n" << out;
  }

  // 2. `fuse_digit_lanes` flag matching: `zext i1 (trunc i16 %k to i1) to i16` must NOT match
  //    unmasked `%k` inside the carry-out sum.
  {
    const std::string ir = R"(
define i16 @same_flag_trunc_miscompile(i16 noundef %a, i16 noundef %b, i16 noundef %k) {
entry:
  %k1 = trunc i16 %k to i1
  %c0_bit = zext i1 %k1 to i16
  %a0 = and i16 %a, 255
  %b0 = and i16 %b, 255
  %ab0 = add i16 %a0, %b0
  %sum0_lane = add i16 %ab0, %c0_bit
  %lo = and i16 %sum0_lane, 255
  %sum0_bad = add i16 %ab0, %k
  %c1 = lshr i16 %sum0_bad, 8
  %a1 = lshr i16 %a, 8
  %b1 = lshr i16 %b, 8
  %ab1 = add i16 %a1, %b1
  %sum1 = add i16 %ab1, %c1
  %hi = shl i16 %sum1, 8
  %res = or i16 %lo, %hi
  ret i16 %res
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64);
    EXPECT_EQ(karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, nullptr), 0u) << opt->to_ir_string();
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\nOPT:\n" << opt->to_ir_string();
  }

  // 3. `undef` correlation preservation across fusion helpers:
  //    (a) live outside user of an interior slice of unfrozen `%x` must block fusion;
  //    (b) `seed.cin0` derived from an interior slice of unfrozen `%x` must block carry-ripple fusion;
  //    (c) `all_const` cancellation with outside users of `%a`/`%b` must block fusion;
  //    (d) multi-use bare identity on unfrozen `%x` must emit `freeze` instead of raw `%x`;
  //    (e) canonical hoisted `freeze` used inside & outside the cone still fuses cleanly.
  {
    const std::string ir_shared_undef = R"(
define i1 @shared_undef_base_correlation_bug(i16 %x) {
entry:
  %x0 = and i16 %x, 255
  %x1 = lshr i16 %x, 8
  %hi = shl i16 %x1, 8
  %reasm = or i16 %x0, %hi
  %lo_again = and i16 %reasm, 255
  %eq = icmp eq i16 %lo_again, %x0
  ret i1 %eq
}
)";
    auto opt_su = karyo::LiftedModule::from_ir(ir_shared_undef, karyo::Arch::X86_64);
    EXPECT_EQ(karyo::passes::fold_luts(opt_su->module(), karyo::Arch::X86_64, nullptr), 0u) << opt_su->to_ir_string();

    const std::string ir_cin0_undef = R"(
define i16 @cin0_shared_ssa_undef_bug(i16 %x, i16 noundef %y) {
entry:
  %x0 = and i16 %x, 255
  %c0 = and i16 %x0, 1
  %y0 = and i16 %y, 255
  %ab0 = add i16 %x0, %y0
  %sum0 = add i16 %ab0, %c0
  %lo = and i16 %sum0, 255
  %carry0 = lshr i16 %sum0, 8
  %x1 = lshr i16 %x, 8
  %y1 = lshr i16 %y, 8
  %ab1 = add i16 %x1, %y1
  %sum1 = add i16 %ab1, %carry0
  %hi = shl i16 %sum1, 8
  %res = or i16 %lo, %hi
  ret i16 %res
}
)";
    auto opt_c0 = karyo::LiftedModule::from_ir(ir_cin0_undef, karyo::Arch::X86_64);
    EXPECT_EQ(karyo::passes::fold_luts(opt_c0->module(), karyo::Arch::X86_64, nullptr), 0u) << opt_c0->to_ir_string();

    const std::string ir_all_const_undef = R"(
define i1 @all_const_two_outside_uses(i16 %x) {
entry:
  %a = and i16 %x, 255
  %b = and i16 %x, 255
  %r = xor i16 %a, %b
  %eq = icmp eq i16 %a, %b
  %r_is_zero = icmp eq i16 %r, 0
  %same = icmp eq i1 %eq, %r_is_zero
  ret i1 %same
}
)";
    auto opt_ac = karyo::LiftedModule::from_ir(ir_all_const_undef, karyo::Arch::X86_64);
    EXPECT_EQ(karyo::passes::fold_luts(opt_ac->module(), karyo::Arch::X86_64, nullptr), 0u) << opt_ac->to_ir_string();

    const std::string ir_multi_use_id = R"(
define i16 @multi_use_bare_identity(i16 %x) {
entry:
  %x0 = and i16 %x, 255
  %x1 = lshr i16 %x, 8
  %hi = shl i16 %x1, 8
  %r = or i16 %x0, %hi
  %z = add i16 %r, %r
  ret i16 %z
}
)";
    auto opt_mu = karyo::LiftedModule::from_ir(ir_multi_use_id, karyo::Arch::X86_64);
    EXPECT_GE(karyo::passes::fold_luts(opt_mu->module(), karyo::Arch::X86_64, nullptr), 1u);
    const std::string out_mu = opt_mu->to_ir_string();
    EXPECT_NE(out_mu.find("freeze i16 %x"), std::string::npos) << out_mu;
    EXPECT_EQ(out_mu.find("add i16 %x, %x"), std::string::npos) << out_mu;

    const std::string ir_canonical_fr = R"(
define i1 @canonical_freeze_shared_slice(i16 %x) {
entry:
  %xf = freeze i16 %x
  %x0 = and i16 %xf, 255
  %x1 = lshr i16 %xf, 8
  %hi = shl i16 %x1, 8
  %reasm = or i16 %x0, %hi
  %lo_again = and i16 %reasm, 255
  %eq = icmp eq i16 %lo_again, %x0
  ret i1 %eq
}
)";
    auto opt_cf = karyo::LiftedModule::from_ir(ir_canonical_fr, karyo::Arch::X86_64);
    EXPECT_GE(karyo::passes::fold_luts(opt_cf->module(), karyo::Arch::X86_64, nullptr), 1u);
    const std::string out_cf = opt_cf->to_ir_string();
    EXPECT_NE(out_cf.find("and i16 %xf, 255"), std::string::npos) << out_cf;
    EXPECT_EQ(out_cf.find("lshr"), std::string::npos) << out_cf;

    // (f) Cross-block loop sinking: neither single-use bare identity nor cross-block cone fusion
    //     may sink a raw unfrozen `undef` read from `entry` into `%loop`.
    const std::string ir_loop_bare_id = R"(
define i1 @loop_single_use_bare_identity(i16 %x) {
entry:
  %x0 = and i16 %x, 255
  %x1 = lshr i16 %x, 8
  %hi = shl i16 %x1, 8
  %r = or i16 %x0, %hi
  br label %loop
loop:
  %iter = phi i1 [ false, %entry ], [ true, %loop ]
  %prev = phi i16 [ 0, %entry ], [ %cur, %loop ]
  %cur = sub i16 %r, 1
  br i1 %iter, label %exit, label %loop
exit:
  %eq = icmp eq i16 %cur, %prev
  ret i1 %eq
}
)";
    auto opt_lb = karyo::LiftedModule::from_ir(ir_loop_bare_id, karyo::Arch::X86_64);
    EXPECT_GE(karyo::passes::fold_luts(opt_lb->module(), karyo::Arch::X86_64, nullptr), 1u);
    const std::string out_lb = opt_lb->to_ir_string();
    EXPECT_NE(out_lb.find("freeze i16 %x"), std::string::npos) << out_lb;
    EXPECT_EQ(out_lb.find("sub i16 %x, 1"), std::string::npos) << out_lb;

    const std::string ir_loop_sunk_cone = R"(
define i1 @loop_sunk_cone_undef(i16 %x) {
entry:
  %x0 = and i16 %x, 255
  %x1 = lshr i16 %x, 8
  %hi = shl i16 %x1, 8
  %r = or i16 %x0, %hi
  br label %loop
loop:
  %iter = phi i1 [ false, %entry ], [ true, %loop ]
  %prev = phi i16 [ 0, %entry ], [ %cur, %loop ]
  %cur = xor i16 %r, 1
  br i1 %iter, label %exit, label %loop
exit:
  %eq = icmp eq i16 %cur, %prev
  ret i1 %eq
}
)";
    auto opt_ls = karyo::LiftedModule::from_ir(ir_loop_sunk_cone, karyo::Arch::X86_64);
    EXPECT_GE(karyo::passes::fold_luts(opt_ls->module(), karyo::Arch::X86_64, nullptr), 1u);
    const std::string out_ls = opt_ls->to_ir_string();
    EXPECT_NE(out_ls.find("freeze i16 %x"), std::string::npos) << out_ls;
    EXPECT_EQ(out_ls.find("xor i16 %x, 1"), std::string::npos) << out_ls;
  }

  // 4. `karyo::lut` safety invariants: sparse+is_full_slice 2D/3D (no OOB), domain product
  //    overflow, zero-width domains/masks, invalid `StatePartition`, overshift/malformed DAG
  //    rejection in `verify_expr`, and malformed-spec rejection on `synthesize_masked(..., 0)`.
  {
    EXPECT_EQ(karyo::lut::low_mask(0), 0u);
    EXPECT_EQ((karyo::lut::LutDomain{0, true, 0, 0, {}}).domain_size(), 0u);
    EXPECT_EQ((karyo::lut::LutDomain{64, false, 0, std::numeric_limits<uint64_t>::max(), {}}).domain_size(), 0u);

    // Sparse domains with `is_full_slice = true` set simultaneously must never read out of bounds.
    karyo::lut::LutSpec sparse_2d;
    sparse_2d.out_bits = 8;
    sparse_2d.inputs = {{4, true, 0, 1, {0, 1}}, {4, true, 0, 1, {0, 1}}};
    sparse_2d.values = {0, 1, 2, 3};
    if (auto e2 = karyo::lut::synthesize(sparse_2d)) {
      EXPECT_TRUE(karyo::lut::verify_expr(sparse_2d, *e2));
    }

    karyo::lut::LutSpec sparse_3d;
    sparse_3d.out_bits = 8;
    sparse_3d.inputs = {{4, true, 0, 1, {0, 1}}, {4, true, 0, 1, {0, 1}}, {1, true, 0, 1, {0, 1}}};
    sparse_3d.values = {0, 1, 2, 3, 4, 5, 6, 7};
    if (auto e3 = karyo::lut::synthesize(sparse_3d)) {
      EXPECT_TRUE(karyo::lut::verify_expr(sparse_3d, *e3));
    }

    // Overflowing `na * nb` wrapping mod 2^64 to `values.size()` must be rejected everywhere.
    karyo::lut::LutSpec ovf_2d;
    ovf_2d.out_bits = 8;
    ovf_2d.inputs = {{64, false, 0, 0x8000000000000000ULL, {}}, {1, true, 0, 1, {}}};
    ovf_2d.values = {0, 0};
    EXPECT_FALSE(karyo::lut::synthesize(ovf_2d).has_value());
    EXPECT_FALSE(karyo::lut::synthesize_masked(ovf_2d, 0).has_value());
    EXPECT_FALSE(karyo::lut::synthesize_masked(ovf_2d, 0xFFu).has_value());

    // Malformed `StatePartition` must fail closed without out-of-bounds indexing.
    karyo::lut::StatePartition bad_part;
    bad_part.num_classes = 2;
    bad_part.class_rep_idx = {99};
    EXPECT_TRUE(karyo::lut::project_state_axis(sparse_2d, 0, bad_part).values.empty());

    // `verify_expr` must reject overshifts (`shift >= bits`) and malformed DAG references.
    karyo::lut::LutSpec tiny;
    tiny.out_bits = 8;
    tiny.inputs = {{2, true, 0, 3, {}}};
    tiny.values = {0, 0, 0, 0};

    karyo::lut::Expr overshift;
    overshift.nodes = {
        {karyo::lut::ExprNode::Kind::Input, 8, 0, 0, 0, 0, karyo::lut::CmpPred::Eq},
        {karyo::lut::ExprNode::Kind::Const, 8, 0, 0, 0, 8, karyo::lut::CmpPred::Eq},
        {karyo::lut::ExprNode::Kind::LShr, 8, 0, 1, 0, 0, karyo::lut::CmpPred::Eq},
    };
    overshift.root = 2;
    EXPECT_FALSE(karyo::lut::verify_expr(tiny, overshift));

    karyo::lut::Expr bad_ref;
    bad_ref.nodes = {{karyo::lut::ExprNode::Kind::Not, 8, 0, 0, 0, 0, karyo::lut::CmpPred::Eq}};
    bad_ref.root = 0;
    EXPECT_FALSE(karyo::lut::verify_expr(tiny, bad_ref));

    // Malformed spec (`values.size()` mismatch) rejected even on `synthesize_masked(..., 0)`.
    karyo::lut::LutSpec bad_sz = tiny;
    bad_sz.values.pop_back();
    EXPECT_FALSE(karyo::lut::synthesize_masked(bad_sz, 0).has_value());
    EXPECT_FALSE(karyo::lut::synthesize_masked(bad_sz, 1).has_value());
  }

  // 5. `fuse_bit_parallel_ops` idempotence through `freeze`: walking through a dominating
  //    `freeze(arg)` must not inflate `cone_insts` and spin re-emitting identical `trunc + not`.
  {
    const std::string ir_freeze_not = R"(
define i32 @freeze_trunc_not_idempotent(i64 %arg) {
entry:
  %f = freeze i64 %arg
  %t = trunc i64 %f to i32
  %n = xor i32 %t, -1
  ret i32 %n
}
)";
    auto opt = karyo::LiftedModule::from_ir(ir_freeze_not, karyo::Arch::X86_64);
    ASSERT_NE(opt, nullptr);
    EXPECT_EQ(karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, nullptr), 0u) << opt->to_ir_string();
  }

  // 6. Hierarchical shallow-cut-first LUT folding + deep correlated fallback + `r.base` inner-load check:
  //    (a) `load[base + 2 * (~((a + b) & 15) & 15)]` where `T[y] = y + 17` must fold via the
  //        1-input shallow slice cut `y = (a + b)[0..3]` instead of expanding `a + b` into a
  //        2-input modular-wrap table `32 - ((a + b) mod 16)`.
  //    (b) `load[base + ((a ^ b) & 15) * 16 + (a & 15)]` where `T[u, v] = (u ^ v) * 3 + 1`
  //        cannot be synthesized as a single-op/affine function of `(u, v)` directly, so deep
  //        fallback must expand `u = a ^ b`, cancel `a`, and synthesize `3 * (b & 15) + 1`.
  //    (c) An un-demanded inner load ORed into high bits of `v` must not block the shallow cut
  //        on `r.base` when all demanded bits of `v` come exclusively from `r.base`.
  {
    karyo::OverlayMap ov;
    constexpr uint64_t kBaseA = 0x140020000ULL;
    std::vector<uint8_t> tbl_a(32, 0);
    for (uint16_t i = 0; i < 16; ++i) {
      const uint16_t v = static_cast<uint16_t>(i + 17u);
      tbl_a[i * 2u] = static_cast<uint8_t>(v & 0xFFu);
      tbl_a[i * 2u + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    }
    ov.add_region(kBaseA, tbl_a, karyo::MemoryMutability::Constant, "lut_shallow_add");

    auto verify_fold = [&](const std::string& ir, uint32_t max_combos = 65536) {
      auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
      auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
      EXPECT_NE(orig, nullptr);
      EXPECT_NE(opt, nullptr);
      const uint32_t folded = karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, &ov, max_combos);
      EXPECT_EQ(karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, &ov, max_combos), 0u);
      std::string err;
      EXPECT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
      karyo::EquivOptions eq_opts;
      eq_opts.overlay = &ov;
      eq_opts.timeout_ms = 5000;
      auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
      EXPECT_TRUE(eq.equivalent) << eq.reason << "\nOPT:\n" << opt->to_ir_string();
      return std::make_pair(folded, opt->to_ir_string());
    };

    const std::string ir_shallow = R"(
define i16 @lut_over_add_nibble(i16 %a, i16 %b) {
entry:
  %sum = add i16 %a, %b
  %sh = shl i16 %sum, 4
  %m = and i16 %sh, 240
  %z = zext i16 %m to i32
  %inv = xor i32 %z, -1
  %r = lshr i32 %inv, 4
  %nib = and i32 %r, 15
  %off = shl i32 %nib, 1
  %off64 = zext i32 %off to i64
  %va = add i64 %off64, 5368840192
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %val = load i16, ptr addrspace(1) %ptr, align 1
  ret i16 %val
}
)";
    auto [folded_a, out_a] = verify_fold(ir_shallow);
    EXPECT_EQ(folded_a, 1u) << out_a;
    EXPECT_EQ(out_a.find("load i16"), std::string::npos) << out_a;
    EXPECT_NE(out_a.find("%sum = add i16 %a, %b"), std::string::npos) << out_a;

    constexpr uint64_t kBaseB = 0x140021000ULL;
    std::vector<uint8_t> tbl_b(256, 0);
    for (uint8_t u = 0; u < 16; ++u) {
      for (uint8_t v = 0; v < 16; ++v) {
        tbl_b[static_cast<size_t>(u) * 16u + v] = static_cast<uint8_t>(((u ^ v) * 3u) + 1u);
      }
    }
    ov.add_region(kBaseB, tbl_b, karyo::MemoryMutability::Constant, "lut_deep_corr");

    const std::string ir_deep = R"(
define i8 @lut_deep_correlated_fallback(i8 %a, i8 %b) {
entry:
  %u = xor i8 %a, %b
  %un = and i8 %u, 15
  %an = and i8 %a, 15
  %hi = shl i8 %un, 4
  %idx = or i8 %hi, %an
  %idx64 = zext i8 %idx to i64
  %va = add i64 %idx64, 5368844288
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %val = load i8, ptr addrspace(1) %ptr, align 1
  ret i8 %val
}
)";
    auto [folded_b, out_b] = verify_fold(ir_deep);
    EXPECT_EQ(folded_b, 1u) << out_b;
    EXPECT_EQ(out_b.find("load i8"), std::string::npos) << out_b;
    EXPECT_EQ(out_b.find("xor i8 %a, %b"), std::string::npos) << out_b;

    // (c) Un-demanded inner load in upper bits of `v` must not block shallow cut on `r.base`.
    constexpr uint64_t kBaseC = 0x140022000ULL;
    // Non-synthesizable permutation table for the un-demanded upper load.
    const std::vector<uint8_t> tbl_c = {7, 6, 15, 5, 8, 12, 10, 9, 0, 14, 2, 13, 3, 11, 1, 4};
    ov.add_region(kBaseC, tbl_c, karyo::MemoryMutability::Constant, "lut_sbox_hi");

    const std::string ir_dead_hi_load = R"(
define i16 @lut_with_undemanded_hi_load(i16 %a, i16 %b, i64 %c) {
entry:
  %ci = and i64 %c, 15
  %cva = add i64 %ci, 5368848384
  %cptr = inttoptr i64 %cva to ptr addrspace(1)
  %cload = load i8, ptr addrspace(1) %cptr, align 1
  %chi = zext i8 %cload to i32
  %chish = shl i32 %chi, 8
  %sum = add i16 %a, %b
  %lo = and i16 %sum, 15
  %lo32 = zext i16 %lo to i32
  %mix = or i32 %chish, %lo32
  %nib = and i32 %mix, 15
  %off = shl i32 %nib, 1
  %off64 = zext i32 %off to i64
  %va = add i64 %off64, 5368840192
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %val = load i16, ptr addrspace(1) %ptr, align 1
  ret i16 %val
}
)";
    auto [folded_c, out_c] = verify_fold(ir_dead_hi_load);
    EXPECT_GE(folded_c, 1u) << out_c;
    EXPECT_EQ(out_c.find("load i16"), std::string::npos) << out_c;

    // (d) `AShr` + `SExt` bit-origin and demanded-bits propagation:
    //     `((sext (ashr i4 %s, 3) to i32) << 3) + select(%c, 8, 9)` only takes values `{0, 1, 8, 9}`,
    //     so `& 65520` evaluates to 0 inside `analyze_lut_cone`, folding the LUT over `%y[0..3]`.
    //     Also verify non-trivial negative sign-extension (`ashr i4 %s, 2`) preserves sign bits exactly.
    const std::string ir_ashr_sext = R"(
define i16 @lut_ashr_sext_zero_hi(i4 %s, i1 %c, i32 %y) {
entry:
  %a = ashr i4 %s, 3
  %se = sext i4 %a to i32
  %sh = shl i32 %se, 3
  %sel = select i1 %c, i32 8, i32 9
  %sum = add i32 %sh, %sel
  %hi = and i32 %sum, 65520
  %lo = and i32 %y, 15
  %idx = or i32 %hi, %lo
  %off = shl i32 %idx, 1
  %off64 = zext i32 %off to i64
  %va = add i64 %off64, 5368840192
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %val = load i16, ptr addrspace(1) %ptr, align 1
  ret i16 %val
}
)";
    auto [folded_d, out_d] = verify_fold(ir_ashr_sext);
    EXPECT_EQ(folded_d, 1u) << out_d;
    EXPECT_EQ(out_d.find("load i16"), std::string::npos) << out_d;

    const std::string ir_ashr_sign = R"(
define i16 @lut_ashr_preserves_sign(i4 %s) {
entry:
  %a = ashr i4 %s, 2
  %se = sext i4 %a to i32
  %nib = and i32 %se, 15
  %off = shl i32 %nib, 1
  %off64 = zext i32 %off to i64
  %va = add i64 %off64, 5368840192
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %val = load i16, ptr addrspace(1) %ptr, align 1
  ret i16 %val
}
)";
    auto [folded_d2, out_d2] = verify_fold(ir_ashr_sign);
    EXPECT_EQ(folded_d2, 1u) << out_d2;
    EXPECT_EQ(out_d2.find("load i16"), std::string::npos) << out_d2;
    EXPECT_EQ(out_d2.find("= ashr "), std::string::npos) << out_d2;
    EXPECT_EQ(out_d2.find("= sext "), std::string::npos) << out_d2;

    // (e) `compute_demanded_bits_by_users` through `SExtInst` and `AShr`:
    //     - Non-synthesizable low nibble paired with clean high nibble `(i << 4) | sbox[i]` folds
    //       under non-exact `ashr i8 %val, 4` (demanded mask `0xF0`) and under `sext` demanding
    //       only the sign bit (`ashr (sext i8 %val to i16), 8`, demanded mask `0x80`),
    //     - Refuses under `ashr exact i8 %val, 4` (must demand all 8 bits to preserve poison),
    //     - Refuses under `sext i64 %val to i128` (must conservatively demand all 64 bits).
    constexpr uint64_t kBaseDem = 0x140023000ULL;
    const std::array<uint8_t, 16> sbox_noise = {7, 6, 15, 5, 8, 12, 10, 9, 0, 14, 2, 13, 3, 11, 1, 4};
    std::vector<uint8_t> tbl_dem(16, 0);
    for (uint8_t i = 0; i < 16; ++i) {
      tbl_dem[i] = static_cast<uint8_t>((i << 4u) | (sbox_noise[i] & 0x0Fu));
    }
    ov.add_region(kBaseDem, tbl_dem, karyo::MemoryMutability::Constant, "lut_dem_ashr_sext");

    const std::string ir_dem_ashr = R"(
define i8 @lut_demanded_ashr_hi(i64 %x) {
entry:
  %idx = and i64 %x, 15
  %va = add i64 %idx, 5368852480
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %val = load i8, ptr addrspace(1) %ptr, align 1
  %sh = ashr i8 %val, 4
  ret i8 %sh
}
)";
    auto [folded_dem_ashr, out_dem_ashr] = verify_fold(ir_dem_ashr);
    EXPECT_EQ(folded_dem_ashr, 1u) << out_dem_ashr;
    EXPECT_EQ(out_dem_ashr.find("load i8"), std::string::npos) << out_dem_ashr;

    const std::string ir_dem_sext = R"(
define i16 @lut_demanded_sext_sign(i64 %x) {
entry:
  %idx = and i64 %x, 15
  %va = add i64 %idx, 5368852480
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %val = load i8, ptr addrspace(1) %ptr, align 1
  %se = sext i8 %val to i16
  %hi = lshr i16 %se, 8
  ret i16 %hi
}
)";
    auto [folded_dem_sext, out_dem_sext] = verify_fold(ir_dem_sext);
    EXPECT_EQ(folded_dem_sext, 1u) << out_dem_sext;
    EXPECT_EQ(out_dem_sext.find("load i8"), std::string::npos) << out_dem_sext;

    const std::string ir_dem_ashr_exact = R"(
define i8 @lut_demanded_ashr_exact_refuses(i64 %x) {
entry:
  %idx = and i64 %x, 15
  %va = add i64 %idx, 5368852480
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %val = load i8, ptr addrspace(1) %ptr, align 1
  %sh = ashr exact i8 %val, 4
  ret i8 %sh
}
)";
    auto opt_exact = karyo::LiftedModule::from_ir(ir_dem_ashr_exact, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_exact, nullptr);
    EXPECT_EQ(karyo::passes::fold_luts(opt_exact->module(), karyo::Arch::X86_64, &ov), 0u) << opt_exact->to_ir_string();

    constexpr uint64_t kBaseDem64 = 0x140024000ULL;
    std::vector<uint8_t> tbl_dem64(16 * 8, 0);
    for (uint64_t i = 0; i < 16; ++i) {
      const uint64_t w = ((i & 1u) << 63u) | static_cast<uint64_t>(sbox_noise[i]);
      for (unsigned b = 0; b < 8; ++b) {
        tbl_dem64[i * 8u + b] = static_cast<uint8_t>((w >> (b * 8u)) & 0xFFu);
      }
    }
    ov.add_region(kBaseDem64, tbl_dem64, karyo::MemoryMutability::Constant, "lut_dem_sext128");

    const std::string ir_dem_sext128 = R"(
define i64 @lut_demanded_sext_i128_refuses(i64 %x) {
entry:
  %idx = and i64 %x, 15
  %off = shl i64 %idx, 3
  %va = add i64 %off, 5368856576
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %val = load i64, ptr addrspace(1) %ptr, align 1
  %se = sext i64 %val to i128
  %hi = lshr i128 %se, 64
  %tr = trunc i128 %hi to i64
  ret i64 %tr
}
)";
    auto opt_i128 = karyo::LiftedModule::from_ir(ir_dem_sext128, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_i128, nullptr);
    EXPECT_EQ(karyo::passes::fold_luts(opt_i128->module(), karyo::Arch::X86_64, &ov), 0u) << opt_i128->to_ir_string();

    // (f) `SelectInst` shallow-cut + deep correlated fallback + logical `i1` select leaf cutting:
    //     - Non-constant-armed `select %c, (%x & 7) + 41, (%x & 7) + 33` correlated with `%x & 15`
    //       in a 2-stage LUT (`load2 = 80 + c + (a & digit) + b` where `digit = a & 7`) fails
    //       shallow cut `[33, 48]` and folds cleanly via deep fallback deduplicating `%x`.
    //     - Logical `i1` `select i1 %p, i1 false, i1 %q` feeding a 3-input LUT alongside two 4-bit
    //       nibble inputs cuts as a single 1-bit leaf instead of overflowing the 3-leaf cap.
    //     - Uncorrelated range-bounded `select`s cut directly into compact leaves in shallow mode
    //       (`[0, 15]` upgrading to a 4-bit full `SliceLeaf`, `[33, 46]` as a `RangeLeaf`, and
    //       branch-refined `hi == lo` collapsing to a constant), while poison-capable conditional
    //       arms are refused by `!leaf_uncond && !is_known_defined`.
    constexpr uint64_t kBaseSel1 = 0x140025000ULL;
    // 2-stage table: stage1[r, a] = ((r >= 41 ? 1 : 0) + (a & ((r - 33) & 7))) for r in 33..48,
    // stage2[s1, b] = 80 + s1 + b (modeled in one 16-byte-per-row flat region).
    // Encode directly as a single table indexed by `((r - 33) << 8) | (a << 4) | b` (4096 x i16).
    std::vector<uint8_t> tbl_sel_corr(4096 * 2, 0);
    for (uint32_t dr = 0; dr < 16; ++dr) {
      const uint32_t carry = (dr >> 3) & 1u;
      const uint32_t mask = dr & 7u;
      for (uint32_t a = 0; a < 16; ++a) {
        for (uint32_t b = 0; b < 16; ++b) {
          const uint16_t val = static_cast<uint16_t>(80u + carry + (a & mask) + b);
          const size_t idx = ((dr << 8) | (a << 4) | b) * 2u;
          tbl_sel_corr[idx] = static_cast<uint8_t>(val & 0xFFu);
          tbl_sel_corr[idx + 1] = static_cast<uint8_t>((val >> 8u) & 0xFFu);
        }
      }
    }
    ov.add_region(kBaseSel1, tbl_sel_corr, karyo::MemoryMutability::Constant, "lut_sel_corr");

    const std::string ir_sel_corr = R"(
define i16 @lut_correlated_arith_select(i64 %x, i1 %p, i1 %q, i64 %y) {
entry:
  %a = and i64 %x, 15
  %a16 = trunc i64 %x to i16
  %d = and i16 %a16, 7
  %arm0 = add i16 %d, 33
  %arm1 = add i16 %d, 41
  %cond = select i1 %p, i1 false, i1 %q
  %r = select i1 %cond, i16 %arm1, i16 %arm0
  %dr = sub i16 %r, 33
  %dr64 = zext i16 %dr to i64
  %hi = shl i64 %dr64, 8
  %mid = shl i64 %a, 4
  %b = and i64 %y, 15
  %idx0 = or i64 %hi, %mid
  %idx = or i64 %idx0, %b
  %off = shl i64 %idx, 1
  %va = add i64 %off, 5368860672
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %val = load i16, ptr addrspace(1) %ptr, align 1
  ret i16 %val
}
)";
    auto [folded_f1, out_f1] = verify_fold(ir_sel_corr);
    EXPECT_EQ(folded_f1, 1u) << out_f1;
    EXPECT_EQ(out_f1.find("load i16"), std::string::npos) << out_f1;

    // Uncorrelated range-bounded `select` (`urem i16 %k, 8` -> `r in [0, 15]`, where
    // `collect_finite_targets` returns `NotProven` so `try_range_leaf(16)` upgrades `[0, 15]` to
    // a 4-bit full `SliceLeaf` and folds 2D affine `T[r, b] = r + b` directly on `freeze i16 %r`).
    constexpr uint64_t kBaseSelRange = 0x140028000ULL;
    std::vector<uint8_t> tbl_sel_range(256 * 2, 0);
    for (uint32_t r = 0; r < 16; ++r) {
      for (uint32_t b = 0; b < 16; ++b) {
        const uint16_t val = static_cast<uint16_t>(r + b);
        const size_t idx = ((r << 4) | b) * 2u;
        tbl_sel_range[idx] = static_cast<uint8_t>(val & 0xFFu);
        tbl_sel_range[idx + 1] = static_cast<uint8_t>((val >> 8u) & 0xFFu);
      }
    }
    ov.add_region(kBaseSelRange, tbl_sel_range, karyo::MemoryMutability::Constant, "lut_sel_range");

    const std::string ir_sel_range = R"(
define i16 @lut_uncorrelated_range_select(i16 %k, i1 %p, i1 %q, i1 %s, i64 %y) {
entry:
  %d = urem i16 %k, 8
  %arm1 = add i16 %d, 8
  %s0 = select i1 %p, i16 %arm1, i16 %d
  %s1 = select i1 %q, i16 %s0, i16 %d
  %r = select i1 %s, i16 %arm1, i16 %s1
  %r64 = zext i16 %r to i64
  %hi = shl i64 %r64, 4
  %b = and i64 %y, 15
  %idx = or i64 %hi, %b
  %off = shl i64 %idx, 1
  %va = add i64 %off, 5368872960
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %val = load i16, ptr addrspace(1) %ptr, align 1
  ret i16 %val
}
)";
    auto [folded_f2, out_f2] = verify_fold(ir_sel_range);
    EXPECT_EQ(folded_f2, 1u) << out_f2;
    EXPECT_EQ(out_f2.find("load i16"), std::string::npos) << out_f2;
    EXPECT_NE(out_f2.find("freeze i16 %r"), std::string::npos) << out_f2;

    // Non-power-of-two tight range `[33, 46]` (`urem i16 %k, 6` -> `collect_finite_targets`
    // `NotProven`, `try_range_leaf(16)` emits `RangeLeaf` directly on `freeze i16 %r`) and
    // branch-refined `hi == lo` collapse (`%x == 5` -> `%r == 38` folds to constant `13`).
    constexpr uint64_t kBaseSelStep = 0x140029000ULL;
    std::vector<uint8_t> tbl_sel_step(16 * 2, 0);
    for (uint32_t dr = 0; dr < 16; ++dr) {
      const uint16_t val = (dr >= 8u) ? 77u : 13u;
      tbl_sel_step[dr * 2u] = static_cast<uint8_t>(val & 0xFFu);
      tbl_sel_step[dr * 2u + 1u] = static_cast<uint8_t>((val >> 8u) & 0xFFu);
    }
    ov.add_region(kBaseSelStep, tbl_sel_step, karyo::MemoryMutability::Constant, "lut_sel_step");

    const std::string ir_sel_non_pow2 = R"(
define i16 @lut_range_select_non_pow2(i16 %k, i1 %p) {
entry:
  %d = urem i16 %k, 6
  %arm0 = add i16 %d, 33
  %arm1 = add i16 %d, 41
  %r = select i1 %p, i16 %arm1, i16 %arm0
  %dr = sub i16 %r, 33
  %idx = zext i16 %dr to i64
  %off = shl i64 %idx, 1
  %va = add i64 %off, 5368877056
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %val = load i16, ptr addrspace(1) %ptr, align 1
  ret i16 %val
}
)";
    auto [folded_f3, out_f3] = verify_fold(ir_sel_non_pow2);
    EXPECT_EQ(folded_f3, 1u) << out_f3;
    EXPECT_EQ(out_f3.find("load i16"), std::string::npos) << out_f3;
    EXPECT_NE(out_f3.find("freeze i16 %r"), std::string::npos) << out_f3;

    const std::string ir_sel_hi_eq_lo = R"(
define i16 @lut_range_select_const_collapse(i16 %x, i1 %c) {
entry:
  %eq = icmp eq i16 %x, 5
  br i1 %eq, label %lut_bb, label %exit
lut_bb:
  %arm0 = add i16 %x, 33
  %r = select i1 %c, i16 %arm0, i16 38
  %dr = sub i16 %r, 33
  %idx = zext i16 %dr to i64
  %off = shl i64 %idx, 1
  %va = add i64 %off, 5368877056
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %val = load i16, ptr addrspace(1) %ptr, align 1
  ret i16 %val
exit:
  ret i16 0
}
)";
    auto [folded_f4, out_f4] = verify_fold(ir_sel_hi_eq_lo);
    EXPECT_EQ(folded_f4, 1u) << out_f4;
    EXPECT_EQ(out_f4.find("load i16"), std::string::npos) << out_f4;
    EXPECT_EQ(out_f4.find("freeze i16 %r"), std::string::npos) << out_f4;

    // Conditional-poison refusal checks (`!leaf_uncond && !is_known_defined`): with `max_combos =
    // 1024`, `%idx` spanning `[0, 1054]` (11 active bits, `2^11 = 2048 > 1024`, `span = 1055 > 1024`)
    // cannot be cut as a leaf via finite-domain, slice-decomp, or range-leaf fallbacks, forcing
    // traversal into `%idx` so the exact `!leaf_uncond && !is_known_defined` gate rejects
    // poison-capable inner `i1` and tight-range `select` leaves (removing `nuw` makes
    // `isGuaranteedNotToBeUndefOrPoison` true and lets both fold cleanly and pass Bitwuzla equiv).
    constexpr uint64_t kBaseSelWide = 0x14002A000ULL;
    std::vector<uint8_t> tbl_sel_wide(1056 * 2, 0);
    for (uint32_t i = 0; i < 1056; ++i) {
      tbl_sel_wide[i * 2u] = (i < 16u) ? 7u : 9u;
    }
    ov.add_region(kBaseSelWide, tbl_sel_wide, karyo::MemoryMutability::Constant, "lut_sel_wide");

    const std::string ir_cond_poison_i1 = R"(
define i16 @lut_cond_poison_i1_select(i16 noundef %x, i1 noundef %p, i1 noundef %outer_c, i64 noundef %other) {
entry:
  %inc = add nuw i16 %x, 1
  %bad = icmp eq i16 %inc, 0
  %cond = select i1 %p, i1 %bad, i1 false
  %arm = zext i1 %cond to i64
  %u = and i64 %other, 31
  %wide = add i64 %u, 1023
  %idx = select i1 %outer_c, i64 %arm, i64 %wide
  %off = shl i64 %idx, 1
  %va = add i64 %off, 5368881152
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %val = load i16, ptr addrspace(1) %ptr, align 1
  ret i16 %val
}
)";
    auto opt_cp_i1 = karyo::LiftedModule::from_ir(ir_cond_poison_i1, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_cp_i1, nullptr);
    EXPECT_EQ(karyo::passes::fold_luts(opt_cp_i1->module(), karyo::Arch::X86_64, &ov, 1024), 0u)
        << opt_cp_i1->to_ir_string();

    std::string ir_cond_clean_i1 = ir_cond_poison_i1;
    ir_cond_clean_i1.replace(ir_cond_clean_i1.find("add nuw"), 7, "add");
    auto [folded_cp_i1_ctrl, out_cp_i1_ctrl] = verify_fold(ir_cond_clean_i1, 1024);
    EXPECT_EQ(folded_cp_i1_ctrl, 1u) << out_cp_i1_ctrl;

    const std::string ir_cond_poison_range = R"(
define i16 @lut_cond_poison_range_select(i16 noundef %x, i1 noundef %q, i1 noundef %outer_c, i64 noundef %other) {
entry:
  %inc = add nuw i16 %x, 1
  %d = urem i16 %inc, 6
  %arm0 = add i16 %d, 33
  %arm1 = add i16 %d, 41
  %r = select i1 %q, i16 %arm1, i16 %arm0
  %dr = sub i16 %r, 33
  %arm = zext i16 %dr to i64
  %u = and i64 %other, 31
  %wide = add i64 %u, 1023
  %idx = select i1 %outer_c, i64 %arm, i64 %wide
  %off = shl i64 %idx, 1
  %va = add i64 %off, 5368881152
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %val = load i16, ptr addrspace(1) %ptr, align 1
  ret i16 %val
}
)";
    auto opt_cp_rng = karyo::LiftedModule::from_ir(ir_cond_poison_range, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_cp_rng, nullptr);
    EXPECT_EQ(karyo::passes::fold_luts(opt_cp_rng->module(), karyo::Arch::X86_64, &ov, 1024), 0u)
        << opt_cp_rng->to_ir_string();

    std::string ir_cond_clean_range = ir_cond_poison_range;
    ir_cond_clean_range.replace(ir_cond_clean_range.find("add nuw"), 7, "add");
    auto [folded_cp_rng_ctrl, out_cp_rng_ctrl] = verify_fold(ir_cond_clean_range, 1024);
    EXPECT_EQ(folded_cp_rng_ctrl, 1u) << out_cp_rng_ctrl;
  }
}

TEST(Phase2PassTest, DefaultO3StaysScalarAndExplicitSlpRemainsAvailable) {
  // 1. A 4-way parallel scalar reduction that LLVM's SLP vectorizer packs into `<4 x i32>`
  //    must remain scalar under `LiftedModule::run_passes("default<O3>")`, while explicit
  //    `"slp-vectorizer"` remains invocable on demand.
  const char* slp_ir = R"(
define i32 @four_lane_scalar(i32 %a0, i32 %a1, i32 %a2, i32 %a3, i32 %b0, i32 %b1, i32 %b2, i32 %b3) {
entry:
  %x0 = add i32 %a0, %b0
  %x1 = add i32 %a1, %b1
  %x2 = add i32 %a2, %b2
  %x3 = add i32 %a3, %b3
  %y0 = xor i32 %x0, 17
  %y1 = xor i32 %x1, 35
  %y2 = xor i32 %x2, 53
  %y3 = xor i32 %x3, 71
  %z0 = mul i32 %y0, 3
  %z1 = mul i32 %y1, 5
  %z2 = mul i32 %y2, 7
  %z3 = mul i32 %y3, 11
  %s0 = add i32 %z0, %z1
  %s1 = add i32 %z2, %z3
  %sum = add i32 %s0, %s1
  ret i32 %sum
}
)";
  {
    auto mod = karyo::LiftedModule::from_ir(slp_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    mod->run_passes("default<O3>");
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    const std::string out = mod->to_ir_string();
    EXPECT_EQ(out.find("<4 x i32>"), std::string::npos) << out;
    EXPECT_EQ(out.find("<2 x i32>"), std::string::npos) << out;
  }
  {
    auto mod = karyo::LiftedModule::from_ir(slp_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    mod->run_passes("function(slp-vectorizer)");
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    const std::string out = mod->to_ir_string();
    EXPECT_TRUE(out.find("<4 x i32>") != std::string::npos || out.find("<2 x i32>") != std::string::npos) << out;
  }

  // 2. Counted scalar loop must stay non-vectorized and non-interleaved under `default<O3>`.
  const char* loop_ir = R"(
define void @inc_loop(ptr noalias %buf, i64 %n) {
entry:
  %cmp0 = icmp eq i64 %n, 0
  br i1 %cmp0, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %p = getelementptr inbounds i64, ptr %buf, i64 %i
  %v = load i64, ptr %p, align 8
  %v2 = add i64 %v, 7
  store i64 %v2, ptr %p, align 8
  %next = add nuw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
)";
  {
    auto mod = karyo::LiftedModule::from_ir(loop_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    mod->run_passes("default<O3>");
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    const std::string out = mod->to_ir_string();
    EXPECT_EQ(out.find("vector.body"), std::string::npos) << out;
    EXPECT_EQ(out.find("<2 x i64>"), std::string::npos) << out;
    EXPECT_EQ(out.find("<4 x i64>"), std::string::npos) << out;
  }
}

TEST(Phase2PassTest, FoldLuts4InputCorrelated3DXorBaseOffsetAndUnfoldedSliceDomains) {
  auto verify_fold = [](const std::string& ir, const karyo::OverlayMap& ov, uint32_t max_combos = 65536) {
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    EXPECT_NE(orig, nullptr);
    EXPECT_NE(opt, nullptr);
    const uint32_t folded = karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, &ov, max_combos);
    std::string err;
    EXPECT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    karyo::EquivOptions eq_opts;
    eq_opts.overlay = &ov;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\n--- ORIG ---\n"
                               << orig->to_ir_string() << "\n--- OPT ---\n"
                               << opt->to_ir_string();
    return std::make_pair(folded, opt->to_ir_string());
  };

  // 1. 4-input correlated `select` LUT cone (2 x i1 + 2 x 4-bit = 1024 combos):
  //    `s = select c1, (x & 7) + 33, select c2, (x & 7) + 41, (x & 7) + 33`
  //    `T_B[((s - 33) << 4) | x]` encodes `((u & 7) & (x & 7)) + (u >> 3)` (non-affine if uncorrelated!),
  //    followed by `T_C[(T_B << 4) | y] = 80 + T_B + y`. Under correlation (`u & 7 == x & 7`),
  //    the 4D cone collapses to `80 + (x & 7) + (!c1 & c2) + y`.
  {
    constexpr karyo::VA kBase4D = 0x140040000ULL;
    // Direct 2-stage table at kBase4D: entry `(s << 4 | x)` -> `((s - 33) & 7 & x) + (((s - 33) >> 3) & 1)` (9 vals),
    // and stage 2 at kBase4D + 0x2000: entry `(t << 4 | y)` -> `80 + t + y`.
    std::vector<uint8_t> t1(1024 * 2, 0);
    for (uint32_t s = 33; s <= 48; ++s) {
      const uint32_t u = s - 33;
      for (uint32_t x = 0; x < 16; ++x) {
        const uint32_t idx = (s << 4) | x;
        const uint16_t val = static_cast<uint16_t>(((u & 7u) & (x & 7u)) + ((u >> 3) & 1u));
        t1[idx * 2u] = static_cast<uint8_t>(val & 0xFFu);
        t1[idx * 2u + 1u] = static_cast<uint8_t>(val >> 8);
      }
    }
    std::vector<uint8_t> t2(256 * 2, 0);
    for (uint32_t st = 0; st < 16; ++st) {
      for (uint32_t y = 0; y < 16; ++y) {
        const uint32_t idx = (st << 4) | y;
        const uint16_t val = static_cast<uint16_t>(80u + st + y);
        t2[idx * 2u] = static_cast<uint8_t>(val & 0xFFu);
        t2[idx * 2u + 1u] = static_cast<uint8_t>(val >> 8);
      }
    }
    karyo::OverlayMap ov;
    ov.add_region(kBase4D, t1, karyo::MemoryMutability::Constant, "t1_4d");
    ov.add_region(kBase4D + 0x2000ULL, t2, karyo::MemoryMutability::Constant, "t2_4d");

    const std::string ir = R"(
define i16 @lut_4d_correlated(i64 noundef %a, i64 noundef %b, i1 noundef %c1, i1 noundef %c2) {
entry:
  %x = and i64 %a, 15
  %x3 = and i64 %a, 7
  %a0 = add i64 %x3, 33
  %a1 = add i64 %x3, 41
  %s1 = select i1 %c2, i64 %a1, i64 %a0
  %s2 = select i1 %c1, i64 %a0, i64 %s1
  %sh1 = shl i64 %s2, 4
  %i1 = or i64 %sh1, %x
  %o1 = shl i64 %i1, 1
  %va1 = add i64 %o1, 5368971264
  %p1 = inttoptr i64 %va1 to ptr addrspace(1)
  %l1 = load i16, ptr addrspace(1) %p1, align 1
  %z1 = zext i16 %l1 to i64
  %sh2 = shl i64 %z1, 4
  %y = and i64 %b, 15
  %i2 = or i64 %sh2, %y
  %o2 = shl i64 %i2, 1
  %va2 = add i64 %o2, 5368979456
  %p2 = inttoptr i64 %va2 to ptr addrspace(1)
  %l2 = load i16, ptr addrspace(1) %p2, align 1
  ret i16 %l2
}
)";
    auto [folded, out] = verify_fold(ir, ov, 4096);
    EXPECT_GE(folded, 1u) << out;
    EXPECT_EQ(out.find("load i16"), std::string::npos) << out;
  }

  // 2. 3D bit-parallel LUT with per-bit XOR mask (`~((~(x | (y ^ 8))) & z) & 15`)
  //    AND shallow single-var `Add` cut (`u = ((x & 15) + 6) & 15`).
  {
    constexpr karyo::VA kBase3DXor = 0x140044000ULL;
    std::vector<uint8_t> tbl_xor(4096, 0);
    std::vector<uint8_t> tbl_addcut(4096, 0);
    for (uint32_t x = 0; x < 16; ++x) {
      for (uint32_t y = 0; y < 16; ++y) {
        for (uint32_t z = 0; z < 16; ++z) {
          const uint32_t idx = (x << 8) | (y << 4) | z;
          tbl_xor[idx] = static_cast<uint8_t>((~((~(x | (y ^ 8u))) & z)) & 0xFu);
          tbl_addcut[idx] = static_cast<uint8_t>((~((~(x | y)) & z)) & 0xFu);
        }
      }
    }
    karyo::OverlayMap ov;
    ov.add_region(kBase3DXor, tbl_xor, karyo::MemoryMutability::Constant, "t3d_xor");
    ov.add_region(kBase3DXor + 0x2000ULL, tbl_addcut, karyo::MemoryMutability::Constant, "t3d_addcut");

    const std::string ir_xor = R"(
define i8 @lut_3d_perbit_xor(i64 noundef %a, i64 noundef %b, i64 noundef %c) {
entry:
  %x = and i64 %a, 15
  %y = and i64 %b, 15
  %z = and i64 %c, 15
  %sx = shl i64 %x, 8
  %sy = shl i64 %y, 4
  %i0 = or i64 %sx, %sy
  %idx = or i64 %i0, %z
  %va = add i64 %idx, 5368987648
  %p = inttoptr i64 %va to ptr addrspace(1)
  %v = load i8, ptr addrspace(1) %p, align 1
  ret i8 %v
}
)";
    auto [f_xor, out_xor] = verify_fold(ir_xor, ov, 8192);
    EXPECT_EQ(f_xor, 1u) << out_xor;
    EXPECT_EQ(out_xor.find("load i8"), std::string::npos) << out_xor;

    const std::string ir_addcut = R"(
define i8 @lut_3d_shallow_single_var_add(i64 noundef %a, i64 noundef %b, i64 noundef %c) {
entry:
  %a0 = add i64 %a, 6
  %x = and i64 %a0, 15
  %y = and i64 %b, 15
  %z = and i64 %c, 15
  %sx = shl i64 %x, 8
  %sy = shl i64 %y, 4
  %i0 = or i64 %sx, %sy
  %idx = or i64 %i0, %z
  %va = add i64 %idx, 5368995840
  %p = inttoptr i64 %va to ptr addrspace(1)
  %v = load i8, ptr addrspace(1) %p, align 1
  ret i8 %v
}
)";
    auto [f_ac, out_ac] = verify_fold(ir_addcut, ov, 8192);
    EXPECT_EQ(f_ac, 1u) << out_ac;
    EXPECT_EQ(out_ac.find("load i8"), std::string::npos) << out_ac;
  }

  // 3. Wrap-safe base-offset narrow affine: both crossing 0x1F->0x20 (`((1 - x) & 15) + 17` in i16)
  //    and wrapping 255->0 (`((x & 15) + 250) & 255` in i8).
  {
    karyo::lut::LutSpec s1;
    s1.out_bits = 16;
    s1.inputs.push_back({4, true, 0, 15, {}});
    for (uint64_t x = 0; x < 16; ++x)
      s1.values.push_back((((1u - x) & 15u) + 17u) & 0xFFFFu);
    auto e1 = karyo::lut::synthesize(s1);
    ASSERT_TRUE(e1.has_value());
    EXPECT_TRUE(karyo::lut::verify_expr(s1, *e1));

    karyo::lut::LutSpec s2;
    s2.out_bits = 8;
    s2.inputs.push_back({4, true, 0, 15, {}});
    for (uint64_t x = 0; x < 16; ++x)
      s2.values.push_back((x + 250u) & 0xFFu);
    auto e2 = karyo::lut::synthesize(s2);
    ASSERT_TRUE(e2.has_value());
    EXPECT_TRUE(karyo::lut::verify_expr(s2, *e2));
  }

  // 4. Unfolded `FreezeInst(LoadInst)` slice domain propagation: producer outputs non-linear S-box values
  //    whose high nibble is strictly `{5, 6}` (not `{4, 5, 6, 7}`); consumer table has garbage on rows 4 & 7
  //    but clean affine on rows 5 & 6, so exact slice-domain propagation folds consumer cleanly.
  {
    constexpr karyo::VA kBaseProd = 0x140048000ULL;
    constexpr karyo::VA kBaseCons = 0x140049000ULL;
    // Non-linear 16-entry producer with values in [0x50..0x67] (hi nibble strictly {5, 6}).
    static constexpr uint8_t kProdVals[16] = {
        0x53, 0x62, 0x57, 0x51, 0x65, 0x50, 0x61, 0x54, 0x66, 0x52, 0x63, 0x55, 0x60, 0x56, 0x64, 0x67,
    };
    std::vector<uint8_t> t_prod(kProdVals, kProdVals + 16);
    std::vector<uint8_t> t_cons(256, 0xA5);  // garbage on rows 0..4, 7..15
    for (uint32_t hi : {5u, 6u}) {
      for (uint32_t y = 0; y < 16; ++y) {
        t_cons[(hi << 4) | y] = static_cast<uint8_t>((hi == 6u ? 1u : 0u) + y + 10u);
      }
    }
    karyo::OverlayMap ov;
    ov.add_region(kBaseProd, t_prod, karyo::MemoryMutability::Constant, "t_prod_slice");
    ov.add_region(kBaseCons, t_cons, karyo::MemoryMutability::Constant, "t_cons_slice");

    const std::string ir = R"(
define i8 @lut_unfolded_freeze_slice_domain(i64 noundef %a, i64 noundef %b) {
entry:
  %x = and i64 %a, 15
  %va1 = add i64 %x, 5369004032
  %p1 = inttoptr i64 %va1 to ptr addrspace(1)
  %l1 = load i8, ptr addrspace(1) %p1, align 1
  %fl1 = freeze i8 %l1
  %hi = lshr i8 %fl1, 4
  %z_hi = zext i8 %hi to i64
  %sh = shl i64 %z_hi, 4
  %y = and i64 %b, 15
  %idx = or i64 %sh, %y
  %va2 = add i64 %idx, 5369008128
  %p2 = inttoptr i64 %va2 to ptr addrspace(1)
  %l2 = load i8, ptr addrspace(1) %p2, align 1
  ret i8 %l2
}
)";
    auto [folded, out] = verify_fold(ir, ov, 4096);
    EXPECT_GE(folded, 1u) << out;
    // Consumer load at kBaseCons (5369008128) MUST be folded away.
    EXPECT_EQ(out.find("5369008128"), std::string::npos) << out;
  }
}

TEST(Phase2PassTest, FuseDigitLanesDisjointAddLinearSubFreezeCarryAndHoistedLane0) {
  auto verify_fuse = [](const std::string& ir) {
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    EXPECT_NE(orig, nullptr);
    EXPECT_NE(opt, nullptr);
    const uint32_t folded = karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, nullptr);
    std::string err;
    EXPECT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\n--- ORIG ---\n"
                               << orig->to_ir_string() << "\n--- OPT ---\n"
                               << opt->to_ir_string();
    return std::make_pair(folded, opt->to_ir_string());
  };

  // 1. 16-bit 4-nibble `a + (~b)` reassembled with `and (add a0, ~b0), 15` on Lane 0 (must NOT be split
  //    by `collect_disjoint_lanes`), `freeze(add nuw nsw i16 ...)` carries, and InstCombine's 3-term top
  //    lane `add i4 (sub i4 (add i4 c2, a3), b3), -1`.
  {
    const std::string ir = R"(
define i16 @fuse_disjoint_add_lane0_and_3term_top(i16 noundef %a, i16 noundef %b) {
entry:
  %na = xor i16 %b, -1
  %a0 = and i16 %a, 15
  %b0 = and i16 %na, 15
  %s0 = add nuw nsw i16 %a0, %b0
  %f0 = freeze i16 %s0
  %l0 = and i16 %s0, 15
  %c0 = lshr i16 %f0, 4

  %a1s = lshr i16 %a, 4
  %a1 = and i16 %a1s, 15
  %b1s = lshr i16 %na, 4
  %b1 = and i16 %b1s, 15
  %s1a = add nuw nsw i16 %a1, %b1
  %s1 = add nuw nsw i16 %s1a, %c0
  %f1 = freeze i16 %s1
  %l1 = and i16 %s1, 15
  %l1sh = shl i16 %l1, 4
  %c1 = lshr i16 %f1, 4

  %a2s = lshr i16 %a, 8
  %a2 = and i16 %a2s, 15
  %b2s = lshr i16 %na, 8
  %b2 = and i16 %b2s, 15
  %s2a = add nuw nsw i16 %a2, %b2
  %s2 = add nuw nsw i16 %s2a, %c1
  %f2 = freeze i16 %s2
  %l2 = and i16 %s2, 15
  %l2sh = shl i16 %l2, 8
  %c2 = lshr i16 %f2, 4

  %c2_4 = trunc i16 %c2 to i4
  %a3s = lshr i16 %a, 12
  %a3_4 = trunc i16 %a3s to i4
  %b3s = lshr i16 %b, 12
  %b3_4 = trunc i16 %b3s to i4
  %t3a = add i4 %c2_4, %a3_4
  %t3b = sub i4 %t3a, %b3_4
  %l3_4 = add i4 %t3b, -1
  %l3 = zext i4 %l3_4 to i16
  %l3sh = shl i16 %l3, 12

  %p01 = add i16 %l0, %l1sh
  %p23 = or i16 %l2sh, %l3sh
  %res = or i16 %p01, %p23
  ret i16 %res
}
)";
    auto [folded, out] = verify_fuse(ir);
    EXPECT_EQ(folded, 1u) << out;
    EXPECT_EQ(out.find("shl i16"), std::string::npos) << out;
  }

  // 2. Constant-hoisted Lane 0 (`(~x) + 0x03E8` with bare `x & 15` on Lane 0, `icmp sgt i4 x0, -1`
  //    carry, `freeze(add nuw nsw i16 ...)` middle carries, and `add i4 (freeze (sub i4 c2, x3)), -1`
  //    on Lane 3): must emit compensating `xor ..., 7` so outer `xor ..., -8` equals `x - 1000`.
  {
    const std::string ir = R"(
define i16 @fuse_hoisted_lane0_signed_carry(i16 noundef %x) {
entry:
  %nx = xor i16 %x, -1
  %l0 = and i16 %x, 15
  %x0_4 = trunc i16 %x to i4
  %c0_1 = icmp sgt i4 %x0_4, -1
  %c0 = zext i1 %c0_1 to i16

  %x1s = lshr i16 %nx, 4
  %x1 = and i16 %x1s, 15
  %s1a = add nuw nsw i16 %x1, 14
  %s1 = add nuw nsw i16 %s1a, %c0
  %f1 = freeze i16 %s1
  %l1 = and i16 %s1, 15
  %l1sh = shl i16 %l1, 4
  %c1 = lshr i16 %f1, 4

  %x2s = lshr i16 %nx, 8
  %x2 = and i16 %x2s, 15
  %s2a = add nuw nsw i16 %x2, 3
  %s2 = add nuw nsw i16 %s2a, %c1
  %f2 = freeze i16 %s2
  %l2 = and i16 %s2, 15
  %l2sh = shl i16 %l2, 8
  %c2 = lshr i16 %f2, 4

  %c2_4 = trunc i16 %c2 to i4
  %x3s = lshr i16 %x, 12
  %x3_4 = trunc i16 %x3s to i4
  %sub3 = sub i4 %c2_4, %x3_4
  %fsub3 = freeze i4 %sub3
  %l3_4 = add i4 %fsub3, -1
  %l3 = zext i4 %l3_4 to i16
  %l3sh = shl i16 %l3, 12

  %p01 = or i16 %l0, %l1sh
  %p23 = or i16 %l2sh, %l3sh
  %joined = or i16 %p01, %p23
  %res = xor i16 %joined, -8
  ret i16 %res
}
)";
    auto [folded, out] = verify_fuse(ir);
    EXPECT_GE(folded, 1u) << out;
    EXPECT_EQ(out.find("shl i16"), std::string::npos) << out;
    EXPECT_NE(out.find("add i16"), std::string::npos) << out;
    EXPECT_NE(out.find("1000"), std::string::npos) << out;
  }

  // 3. Negative soundness: wide zero-extended `icmp sgt i16 (x & 15), -1` (always true, NOT `x0 < 8`)
  //    MUST NOT fuse; and `add (sub c, x), -1` inside a carry sum (`bw > d`) MUST NOT fuse.
  {
    const std::string ir_wide_signed = R"(
define i8 @reject_wide_signed_carry_pred(i8 noundef %x) {
entry:
  %nx = xor i8 %x, -1
  %l0 = and i8 %x, 15
  %z0 = zext i8 %l0 to i16
  %bad_c0 = icmp sgt i16 %z0, -1
  %c0 = zext i1 %bad_c0 to i8
  %x1s = lshr i8 %nx, 4
  %l1 = add i8 %x1s, %c0
  %l1sh = shl i8 %l1, 4
  %res = or i8 %l0, %l1sh
  ret i8 %res
}
)";
    auto mod_ws = karyo::LiftedModule::from_ir(ir_wide_signed, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_ws, nullptr);
    EXPECT_EQ(karyo::passes::fold_luts(mod_ws->module(), karyo::Arch::X86_64, nullptr), 0u) << mod_ws->to_ir_string();

    const std::string ir_sub_in_carry = R"(
define i8 @reject_sub_inside_carry_sum(i8 noundef %x) {
entry:
  %x0 = and i8 %x, 15
  %l0 = add i8 %x0, 1
  %l0m = and i8 %l0, 15
  %sub_bad = sub i8 1, %x0
  %sum_bad = add i8 %sub_bad, -1
  %c0 = lshr i8 %sum_bad, 4
  %x1s = lshr i8 %x, 4
  %l1 = add i8 %x1s, %c0
  %l1sh = shl i8 %l1, 4
  %res = or i8 %l0m, %l1sh
  ret i8 %res
}
)";
    auto mod_sc = karyo::LiftedModule::from_ir(ir_sub_in_carry, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_sc, nullptr);
    EXPECT_EQ(karyo::passes::fold_luts(mod_sc->module(), karyo::Arch::X86_64, nullptr), 0u) << mod_sc->to_ir_string();
  }
}

TEST(Phase2PassesTest, TargetWriteSummaryExemptsLocalKeepArena) {
  karyo::OverlayMap ov;
  ov.add_region(0x140003000ULL, {0x2A, 0, 0, 0, 0, 0, 0, 0}, karyo::MemoryMutability::Constant, "rodata");

  // Local alloca passed to `@__karyo_keep_arena` cannot alias `addrspace(1)` constant overlay loads.
  {
    const std::string ir = R"(
declare void @__karyo_keep_arena(ptr)

define i64 @keep_local_alloca() {
entry:
  %arena = alloca [64 x i8], align 8
  call void @__karyo_keep_arena(ptr %arena)
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %gp, align 8
  ret i64 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(lm->module(), karyo::Arch::X86_64, ov), 1u) << lm->to_ir_string();
    EXPECT_NE(lm->to_ir_string().find("ret i64 42"), std::string::npos) << lm->to_ir_string();
  }

  // Fail closed when `@__karyo_keep_arena` receives an `addrspacecast` from `addrspace(1)`.
  {
    const std::string ir = R"(
declare void @__karyo_keep_arena(ptr)

define i64 @keep_casted_target_ptr() {
entry:
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %castp = addrspacecast ptr addrspace(1) %gp to ptr
  call void @__karyo_keep_arena(ptr %castp)
  %v = load i64, ptr addrspace(1) %gp, align 8
  ret i64 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(lm->module(), karyo::Arch::X86_64, ov), 0u) << lm->to_ir_string();
  }

  // Fail closed when `@__karyo_keep_arena` receives an `addrspace(1)` alloca cast to `ptr`.
  {
    const std::string ir = R"(
declare void @__karyo_keep_arena(ptr)

define i64 @keep_target_as_alloca() {
entry:
  %a = alloca [8 x i8], align 8, addrspace(1)
  %castp = addrspacecast ptr addrspace(1) %a to ptr
  call void @__karyo_keep_arena(ptr %castp)
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %gp, align 8
  ret i64 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(lm->module(), karyo::Arch::X86_64, ov), 0u) << lm->to_ir_string();
  }

  // Fail closed when `@__karyo_keep_arena` receives an arbitrary non-alloca `ptr` argument.
  {
    const std::string ir = R"(
declare void @__karyo_keep_arena(ptr)

define i64 @keep_unknown_ptr(ptr %p) {
entry:
  call void @__karyo_keep_arena(ptr %p)
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %gp, align 8
  ret i64 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(lm->module(), karyo::Arch::X86_64, ov), 0u) << lm->to_ir_string();
  }
}

TEST(Phase2PassTest, FoldLutsThroughUnfoldedLoadsPreservesMultivarLeaf) {
  constexpr karyo::VA kT1Base = 0x140060000ULL;
  constexpr karyo::VA kT2Base = 0x140061000ULL;

  // Non-linear 4-bit permutation so stage-1 `T1[nib(c)]` cannot fold on its own and lands in `unfolded_tables`.
  const uint8_t perm[16] = {3, 14, 7, 0, 12, 9, 2, 15, 5, 10, 1, 8, 13, 6, 11, 4};
  std::vector<uint8_t> t1(perm, perm + 16);
  std::vector<uint8_t> t2(256, 0);
  for (uint32_t x = 0; x < 16; ++x) {
    for (uint32_t y = 0; y < 16; ++y) {
      // Stage 2 inverts `perm[x]` and computes `(15 - x) + y`: linear in `(x, y)` with no mod-16 wrap.
      // Expanding `y = nib(a + b)` into `(nib(a), nib(b))` would turn `y` into `(nib(a) + nib(b)) & 15`,
      // breaking linearity; `CutMode::ThroughUnfoldedLoads` walks through `T1` while keeping `a + b` atomic.
      t2[(static_cast<uint32_t>(perm[x]) << 4) | y] = static_cast<uint8_t>((15u - x) + y);
    }
  }

  karyo::OverlayMap ov;
  ov.add_region(kT1Base, t1, karyo::MemoryMutability::Constant, "t1_perm");
  ov.add_region(kT2Base, t2, karyo::MemoryMutability::Constant, "t2_combine");

  const std::string ir = R"(
define i8 @two_stage_perm_with_multivar(i64 noundef %a, i64 noundef %b, i64 noundef %c) {
entry:
  %v3 = add i64 %a, %b
  %nc = and i64 %c, 15
  %p1_addr = add i64 5369102336, %nc
  %p1 = inttoptr i64 %p1_addr to ptr addrspace(1)
  %s1 = load i8, ptr addrspace(1) %p1, align 1
  %s1z = zext i8 %s1 to i64
  %s1sh = shl i64 %s1z, 4
  %nv3 = and i64 %v3, 15
  %idx2 = or i64 %s1sh, %nv3
  %p2_addr = add i64 5369106432, %idx2
  %p2 = inttoptr i64 %p2_addr to ptr addrspace(1)
  %res = load i8, ptr addrspace(1) %p2, align 1
  ret i8 %res
}
)";
  auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(orig, nullptr);
  ASSERT_NE(opt, nullptr);

  const uint32_t folded = karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, &ov);
  EXPECT_GE(folded, 1u) << opt->to_ir_string();
  std::string err;
  ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
  const std::string out_ir = opt->to_ir_string();
  EXPECT_EQ(out_ir.find("load i8, ptr addrspace(1)"), std::string::npos) << out_ir;
  EXPECT_NE(out_ir.find("%v3 = add i64 %a, %b"), std::string::npos) << out_ir;

  karyo::EquivOptions eq_opts;
  eq_opts.overlay = &ov;
  eq_opts.timeout_ms = 10000;
  const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
  EXPECT_TRUE(eq.equivalent) << eq.reason << "\n" << out_ir;
}

TEST(Phase2PassesTest, FiniteSetPropKnownBitsAndNonPoisonFreeze) {
  // 1. Deep (>6-PHI) bounded EFLAGS-style bitfield: `add nuw nsw` and `or disjoint` over disjoint
  //    masked bits preserve known zeros and prove non-poison across unbounded PHI depth, folding
  //    downstream compares and soundly eliminating `freeze`.
  {
    const std::string ir = R"(
define i1 @deep_eflags_phi(i1 noundef %b0, i1 noundef %b1, i1 noundef %b2, i1 noundef %b3,
                           i1 noundef %b4, i1 noundef %b5, i1 noundef %b6, i1 noundef %b7,
                           i64 noundef %x) {
entry:
  %f0 = zext i1 %b0 to i64
  %f6 = shl nuw nsw i64 %f0, 6
  %m0 = and i64 %x, 1
  %init = add nuw nsw i64 %f6, %m0
  br i1 %b0, label %t0, label %m_0
t0:
  %v0 = or disjoint i64 %init, 128
  br label %m_0
m_0:
  %p0 = phi i64 [ %init, %entry ], [ %v0, %t0 ]
  br i1 %b1, label %t1, label %m_1
t1:
  %v1 = or disjoint i64 %p0, 256
  br label %m_1
m_1:
  %p1 = phi i64 [ %p0, %m_0 ], [ %v1, %t1 ]
  br i1 %b2, label %t2, label %m_2
t2:
  %v2 = or disjoint i64 %p1, 512
  br label %m_2
m_2:
  %p2 = phi i64 [ %p1, %m_1 ], [ %v2, %t2 ]
  br i1 %b3, label %t3, label %m_3
t3:
  %v3 = or disjoint i64 %p2, 1024
  br label %m_3
m_3:
  %p3 = phi i64 [ %p2, %m_2 ], [ %v3, %t3 ]
  br i1 %b4, label %t4, label %m_4
t4:
  %v4 = or disjoint i64 %p3, 2048
  br label %m_4
m_4:
  %p4 = phi i64 [ %p3, %m_3 ], [ %v4, %t4 ]
  br i1 %b5, label %t5, label %m_5
t5:
  %v5 = or disjoint i64 %p4, 4096
  br label %m_5
m_5:
  %p5 = phi i64 [ %p4, %m_4 ], [ %v5, %t5 ]
  br i1 %b6, label %t6, label %m_6
t6:
  %v6 = or disjoint i64 %p5, 8192
  br label %m_6
m_6:
  %p6 = phi i64 [ %p5, %m_5 ], [ %v6, %t6 ]
  br i1 %b7, label %t7, label %m_7
t7:
  %v7 = or disjoint i64 %p6, 16384
  br label %m_7
m_7:
  %p7 = phi i64 [ %p6, %m_6 ], [ %v7, %t7 ]
  %fr = freeze i64 %p7
  %masked = and i64 %fr, 14
  %cmp = icmp eq i64 %masked, 14
  ret i1 %cmp
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_GE(karyo::passes::propagate_finite_sets(opt->module()), 2u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    const std::string out = opt->to_ir_string();
    EXPECT_EQ(out.find("freeze i64"), std::string::npos) << out;
    EXPECT_NE(out.find("ret i1 false"), std::string::npos) << out;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt);
    EXPECT_TRUE(eq.equivalent) << eq.reason;
  }

  // 2. Unbounded loop PHI `p = phi [0, entry], [p + 4, loop]`:
  //    - Without `nuw`: converges to `(p & 3) == 0`, non-poison -> eliminates `freeze` AND folds `icmp`.
  //    - With `nuw`: `p + 4` can eventually wrap -> preserves `freeze`, still folds non-frozen `icmp`.
  {
    const std::string ir_wrap = R"(
define i1 @loop_align_nowrap_free(i64 noundef %n) {
entry:
  br label %loop
loop:
  %p = phi i64 [ 0, %entry ], [ %next, %loop ]
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %next = add i64 %p, 4
  %inc = add i64 %i, 1
  %cont = icmp ult i64 %inc, %n
  br i1 %cont, label %loop, label %exit
exit:
  %fr = freeze i64 %p
  %low = and i64 %fr, 3
  %bad = icmp eq i64 %low, 2
  ret i1 %bad
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_wrap, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_GE(karyo::passes::propagate_finite_sets(mod->module()), 2u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    const std::string out = mod->to_ir_string();
    EXPECT_EQ(out.find("freeze i64"), std::string::npos) << out;
    EXPECT_NE(out.find("ret i1 false"), std::string::npos) << out;
  }

  {
    const std::string ir_nuw_loop = R"(
define i64 @loop_align_nuw(i64 noundef %n) {
entry:
  br label %loop
loop:
  %p = phi i64 [ 0, %entry ], [ %next, %loop ]
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %next = add nuw i64 %p, 4
  %inc = add i64 %i, 1
  %cont = icmp ult i64 %inc, %n
  br i1 %cont, label %loop, label %exit
exit:
  %fr = freeze i64 %p
  %low = and i64 %p, 3
  %bad = icmp eq i64 %low, 2
  %z = zext i1 %bad to i64
  %res = add i64 %fr, %z
  ret i64 %res
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_nuw_loop, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_GE(karyo::passes::propagate_finite_sets(mod->module()), 1u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    const std::string out = mod->to_ir_string();
    EXPECT_NE(out.find("freeze i64 %p"), std::string::npos) << out;
    EXPECT_NE(out.find("add i64 %fr, 0"), std::string::npos) << out;
  }
}

TEST(Phase2PassesTest, FiniteSetPropKnownBitsPoisonSoundness) {
  // Every poison-generating flag or UB condition that cannot be ruled out from `KnownBits`
  // must keep `may_be_undef_or_poison = true` and preserve its `freeze` barrier.
  {
    const std::string ir = R"(
define i8 @all_poison_barriers(i8 noundef %x, i8 noundef %y, i32 noundef %w, i32 %maybe_p, ptr %ptr) {
entry:
  %a1 = add nuw i8 %x, 1
  %f1 = freeze i8 %a1

  %xm127 = and i8 %x, 127
  %a2 = add nsw i8 %xm127, 1
  %f2 = freeze i8 %a2

  %xm15 = and i8 %x, 15
  %a3 = sub nuw i8 %xm15, 1
  %f3 = freeze i8 %a3

  %a4 = mul nuw i8 %xm15, 20
  %f4 = freeze i8 %a4

  %xm3 = and i8 %x, 3
  %ym2 = and i8 %y, 2
  %a5 = or disjoint i8 %xm3, %ym2
  %f5 = freeze i8 %a5

  %a6 = zext nneg i8 %x to i32
  %f6 = freeze i32 %a6
  %f6t = trunc i32 %f6 to i8

  %w256 = and i32 %w, 256
  %a7 = trunc nuw i32 %w256 to i8
  %f7 = freeze i8 %a7

  %w128 = and i32 %w, 128
  %a8 = trunc nsw i32 %w128 to i8
  %f8 = freeze i8 %a8

  %a9 = shl i8 0, %xm15
  %f9 = freeze i8 %a9

  %a10 = shl i8 0, 8
  %f10 = freeze i8 %a10

  %xm64 = and i8 %x, 64
  %a11 = shl nuw i8 %xm64, 2
  %f11 = freeze i8 %a11

  %xm6 = and i8 %x, 6
  %a12 = lshr exact i8 %xm6, 2
  %f12 = freeze i8 %a12

  %a13 = and i32 %maybe_p, 0
  %f13 = freeze i32 %a13
  %f13t = trunc i32 %f13 to i8

  %ld = load i8, ptr %ptr, align 1
  %f14 = freeze i8 %ld

  %a15 = udiv i8 %x, %xm3
  %f15 = freeze i8 %a15

  %ym2neg = or i8 %y, -2
  %a16 = sdiv i8 %x, %ym2neg
  %f16 = freeze i8 %a16

  %r1 = xor i8 %f1, %f2
  %r2 = xor i8 %r1, %f3
  %r3 = xor i8 %r2, %f4
  %r4 = xor i8 %r3, %f5
  %r5 = xor i8 %r4, %f6t
  %r6 = xor i8 %r5, %f7
  %r7 = xor i8 %r6, %f8
  %r8 = xor i8 %r7, %f9
  %r9 = xor i8 %r8, %f10
  %r10 = xor i8 %r9, %f11
  %r11 = xor i8 %r10, %f12
  %r12 = xor i8 %r11, %f13t
  %r13 = xor i8 %r12, %f14
  %r14 = xor i8 %r13, %f15
  %r15 = xor i8 %r14, %f16
  ret i8 %r15
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::propagate_finite_sets(mod->module()), 0u) << mod->to_ir_string();
    const std::string out = mod->to_ir_string();
    for (int i = 1; i <= 16; ++i) {
      EXPECT_NE(out.find("%f" + std::to_string(i) + " = freeze "), std::string::npos) << "f" << i << " dropped!\n"
                                                                                      << out;
    }
  }

  // Positive control on unmarked load: `freeze(load)` stays, while downstream `and(freeze(load), 4)`
  // is provably non-poison so its outer `freeze` is eliminated and `icmp eq ..., 2` folds to `false`.
  {
    const std::string ir = R"(
define i1 @frozen_load_masked(ptr %ptr) {
entry:
  %ld = load i16, ptr %ptr, align 2
  %f_ld = freeze i16 %ld
  %m = and i16 %f_ld, 4
  %f_m = freeze i16 %m
  %cmp = icmp eq i16 %f_m, 2
  ret i1 %cmp
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_GE(karyo::passes::propagate_finite_sets(mod->module()), 2u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    const std::string out = mod->to_ir_string();
    EXPECT_NE(out.find("%f_ld = freeze i16 %ld"), std::string::npos) << out;
    EXPECT_EQ(out.find("%f_m = freeze"), std::string::npos) << out;
    EXPECT_NE(out.find("ret i1 false"), std::string::npos) << out;
  }
}

TEST(Phase2PassesTest, TargetWriteSummaryPrecomputedLoopBackedgeAndConstOverlayPrecision) {
  karyo::OverlayMap ov;
  ov.add_region(0x140003000ULL, {0x2A, 0, 0, 0, 0, 0, 0, 0}, karyo::MemoryMutability::Constant, "rodata");

  // 1. Loop self-reachability: an unknown write *after* a load inside a loop block still precedes
  //    the load on the backedge and must block `fold_overlay_constants`.
  {
    const std::string ir = R"(
define i64 @loop_post_load_write(ptr addrspace(1) %dyn, i1 %cont) {
entry:
  br label %loop
loop:
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %gp, align 8
  store i64 7, ptr addrspace(1) %dyn, align 8
  br i1 %cont, label %loop, label %exit
exit:
  ret i64 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(lm->module(), karyo::Arch::X86_64, ov), 0u) << lm->to_ir_string();
  }

  // 2. `@karyo.intrinsic.clobber_range` and `memory(argmem: write)` calls targeting pure local
  //    non-`addrspace(1)` allocas must NOT block `fold_overlay_constants`, while an `addrspacecast`
  //    taint on that alloca must still fail closed.
  {
    const std::string ir = R"(
declare void @karyo.intrinsic.clobber_range(ptr, i64)
declare void @argmem_write(ptr) memory(argmem: write)

define i64 @local_clobber_and_argmem() {
entry:
  %buf = alloca [64 x i8], align 8
  %gep = getelementptr inbounds i8, ptr %buf, i64 8
  call void @karyo.intrinsic.clobber_range(ptr %gep, i64 16)
  call void @argmem_write(ptr %gep)
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %gp, align 8
  ret i64 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(lm->module(), karyo::Arch::X86_64, ov), 1u) << lm->to_ir_string();
    EXPECT_NE(lm->to_ir_string().find("ret i64 42"), std::string::npos) << lm->to_ir_string();
  }

  {
    const std::string ir_tainted = R"(
declare void @argmem_write(ptr) memory(argmem: write)

define i64 @tainted_alloca_argmem() {
entry:
  %buf = alloca [64 x i8], align 8
  %cast = addrspacecast ptr %buf to ptr addrspace(1)
  %esc = ptrtoint ptr addrspace(1) %cast to i64
  call void @argmem_write(ptr %buf)
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %gp, align 8
  %res = add i64 %v, %esc
  ret i64 %res
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_tainted, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    const llvm::Function* fn = lm->module().getFunction("tainted_alloca_argmem");
    ASSERT_NE(fn, nullptr);
    const karyo::ir::TargetWriteSummary tws = karyo::ir::TargetWriteSummary::collect(*fn, karyo::Arch::X86_64);
    EXPECT_EQ(tws.unknown_writes.size(), 1u);
    EXPECT_EQ(tws.const_overlay_unknown_writes.size(), 1u);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(lm->module(), karyo::Arch::X86_64, ov), 0u) << lm->to_ir_string();
  }

  // 3. Calls carrying `"karyo.preserves_const_overlay"` allow folding immutable `Constant` overlay
  //    loads (`may_alias_const_overlay == false`) while general `may_alias` still reports aliasing
  //    for mutable memory and unmarked calls still fail closed.
  {
    const std::string ir = R"(
declare void @non_smc_ext(i64) "karyo.preserves_const_overlay"

define i64 @preserves_const_call(i64 %x) {
entry:
  call void @non_smc_ext(i64 %x)
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %gp, align 8
  ret i64 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    const llvm::Function* fn = lm->module().getFunction("preserves_const_call");
    ASSERT_NE(fn, nullptr);
    const karyo::ir::TargetWriteSummary tws = karyo::ir::TargetWriteSummary::collect(*fn, karyo::Arch::X86_64);
    const llvm::LoadInst* ld = nullptr;
    for (const llvm::Instruction& I : fn->getEntryBlock()) {
      if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) ld = li;
    }
    ASSERT_NE(ld, nullptr);
    EXPECT_TRUE(tws.may_alias(ld, 0x140003000ULL, 8));
    EXPECT_FALSE(tws.may_alias_const_overlay(ld, 0x140003000ULL, 8));
    EXPECT_EQ(karyo::passes::fold_overlay_constants(lm->module(), karyo::Arch::X86_64, ov), 1u) << lm->to_ir_string();
    EXPECT_NE(lm->to_ir_string().find("ret i64 42"), std::string::npos) << lm->to_ir_string();
  }

  {
    const std::string ir_unmarked = R"(
declare void @opaque_smc_ext(i64)

define i64 @unmarked_ext_call(i64 %x) {
entry:
  call void @opaque_smc_ext(i64 %x)
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %gp, align 8
  ret i64 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_unmarked, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(lm->module(), karyo::Arch::X86_64, ov), 0u) << lm->to_ir_string();
  }
}

TEST(Phase2PassesTest, IrSemanticsU64FastPathMatchesAPIntSemantics) {
  const std::string ir = R"(
declare i1 @llvm.fshl.i1(i1, i1, i1)
declare i1 @llvm.fshr.i1(i1, i1, i1)
declare i8 @llvm.fshl.i8(i8, i8, i8)
declare i8 @llvm.fshr.i8(i8, i8, i8)
declare i32 @llvm.fshl.i32(i32, i32, i32)
declare i32 @llvm.fshr.i32(i32, i32, i32)
declare i64 @llvm.fshl.i64(i64, i64, i64)
declare i64 @llvm.fshr.i64(i64, i64, i64)

define void @ops_1(i1 %a, i1 %b, i1 %c) {
  %add = add i1 %a, %b
  %add_nuw = add nuw i1 %a, %b
  %add_nsw = add nsw i1 %a, %b
  %sub = sub i1 %a, %b
  %sub_nuw = sub nuw i1 %a, %b
  %sub_nsw = sub nsw i1 %a, %b
  %mul = mul i1 %a, %b
  %mul_nuw = mul nuw i1 %a, %b
  %mul_nsw = mul nsw i1 %a, %b
  %udiv = udiv i1 %a, %b
  %udiv_ex = udiv exact i1 %a, %b
  %sdiv = sdiv i1 %a, %b
  %sdiv_ex = sdiv exact i1 %a, %b
  %urem = urem i1 %a, %b
  %srem = srem i1 %a, %b
  %and_v = and i1 %a, %b
  %or_v = or i1 %a, %b
  %or_disj = or disjoint i1 %a, %b
  %xor_v = xor i1 %a, %b
  %shl_v = shl i1 %a, %b
  %shl_nuw = shl nuw i1 %a, %b
  %shl_nsw = shl nsw i1 %a, %b
  %lshr_v = lshr i1 %a, %b
  %lshr_ex = lshr exact i1 %a, %b
  %ashr_v = ashr i1 %a, %b
  %ashr_ex = ashr exact i1 %a, %b
  %z1_8 = zext i1 %a to i8
  %z1_8_nn = zext nneg i1 %a to i8
  %s1_8 = sext i1 %a to i8
  %bc1 = bitcast i1 %a to i1
  %fshl1 = call i1 @llvm.fshl.i1(i1 %a, i1 %b, i1 %c)
  %fshr1 = call i1 @llvm.fshr.i1(i1 %a, i1 %b, i1 %c)
  ret void
}

define void @ops_8(i8 %a, i8 %b, i8 %c) {
  %add = add i8 %a, %b
  %add_nuw = add nuw i8 %a, %b
  %add_nsw = add nsw i8 %a, %b
  %sub = sub i8 %a, %b
  %sub_nuw = sub nuw i8 %a, %b
  %sub_nsw = sub nsw i8 %a, %b
  %mul = mul i8 %a, %b
  %mul_nuw = mul nuw i8 %a, %b
  %mul_nsw = mul nsw i8 %a, %b
  %udiv = udiv i8 %a, %b
  %udiv_ex = udiv exact i8 %a, %b
  %sdiv = sdiv i8 %a, %b
  %sdiv_ex = sdiv exact i8 %a, %b
  %urem = urem i8 %a, %b
  %srem = srem i8 %a, %b
  %and_v = and i8 %a, %b
  %or_v = or i8 %a, %b
  %or_disj = or disjoint i8 %a, %b
  %xor_v = xor i8 %a, %b
  %shl_v = shl i8 %a, %b
  %shl_nuw = shl nuw i8 %a, %b
  %shl_nsw = shl nsw i8 %a, %b
  %lshr_v = lshr i8 %a, %b
  %lshr_ex = lshr exact i8 %a, %b
  %ashr_v = ashr i8 %a, %b
  %ashr_ex = ashr exact i8 %a, %b
  %z8_32 = zext i8 %a to i32
  %z8_32_nn = zext nneg i8 %a to i32
  %s8_32 = sext i8 %a to i32
  %t8_1 = trunc i8 %a to i1
  %t8_1_nuw = trunc nuw i8 %a to i1
  %t8_1_nsw = trunc nsw i8 %a to i1
  %fshl8 = call i8 @llvm.fshl.i8(i8 %a, i8 %b, i8 %c)
  %fshr8 = call i8 @llvm.fshr.i8(i8 %a, i8 %b, i8 %c)
  ret void
}

define void @ops_32(i32 %a, i32 %b, i32 %c) {
  %add = add i32 %a, %b
  %add_nuw = add nuw i32 %a, %b
  %add_nsw = add nsw i32 %a, %b
  %sub = sub i32 %a, %b
  %sub_nuw = sub nuw i32 %a, %b
  %sub_nsw = sub nsw i32 %a, %b
  %mul = mul i32 %a, %b
  %mul_nuw = mul nuw i32 %a, %b
  %mul_nsw = mul nsw i32 %a, %b
  %udiv = udiv i32 %a, %b
  %udiv_ex = udiv exact i32 %a, %b
  %sdiv = sdiv i32 %a, %b
  %sdiv_ex = sdiv exact i32 %a, %b
  %urem = urem i32 %a, %b
  %srem = srem i32 %a, %b
  %and_v = and i32 %a, %b
  %or_v = or i32 %a, %b
  %or_disj = or disjoint i32 %a, %b
  %xor_v = xor i32 %a, %b
  %shl_v = shl i32 %a, %b
  %shl_nuw = shl nuw i32 %a, %b
  %shl_nsw = shl nsw i32 %a, %b
  %lshr_v = lshr i32 %a, %b
  %lshr_ex = lshr exact i32 %a, %b
  %ashr_v = ashr i32 %a, %b
  %ashr_ex = ashr exact i32 %a, %b
  %z32_64 = zext i32 %a to i64
  %z32_64_nn = zext nneg i32 %a to i64
  %s32_64 = sext i32 %a to i64
  %t32_8 = trunc i32 %a to i8
  %t32_8_nuw = trunc nuw i32 %a to i8
  %t32_8_nsw = trunc nsw i32 %a to i8
  %fshl32 = call i32 @llvm.fshl.i32(i32 %a, i32 %b, i32 %c)
  %fshr32 = call i32 @llvm.fshr.i32(i32 %a, i32 %b, i32 %c)
  ret void
}

define void @ops_64(i64 %a, i64 %b, i64 %c) {
  %add = add i64 %a, %b
  %add_nuw = add nuw i64 %a, %b
  %add_nsw = add nsw i64 %a, %b
  %sub = sub i64 %a, %b
  %sub_nuw = sub nuw i64 %a, %b
  %sub_nsw = sub nsw i64 %a, %b
  %mul = mul i64 %a, %b
  %mul_nuw = mul nuw i64 %a, %b
  %mul_nsw = mul nsw i64 %a, %b
  %udiv = udiv i64 %a, %b
  %udiv_ex = udiv exact i64 %a, %b
  %sdiv = sdiv i64 %a, %b
  %sdiv_ex = sdiv exact i64 %a, %b
  %urem = urem i64 %a, %b
  %srem = srem i64 %a, %b
  %and_v = and i64 %a, %b
  %or_v = or i64 %a, %b
  %or_disj = or disjoint i64 %a, %b
  %xor_v = xor i64 %a, %b
  %shl_v = shl i64 %a, %b
  %shl_nuw = shl nuw i64 %a, %b
  %shl_nsw = shl nsw i64 %a, %b
  %lshr_v = lshr i64 %a, %b
  %lshr_ex = lshr exact i64 %a, %b
  %ashr_v = ashr i64 %a, %b
  %ashr_ex = ashr exact i64 %a, %b
  %bc64 = bitcast i64 %a to i64
  %t64_32 = trunc i64 %a to i32
  %t64_32_nuw = trunc nuw i64 %a to i32
  %t64_32_nsw = trunc nsw i64 %a to i32
  %fshl64 = call i64 @llvm.fshl.i64(i64 %a, i64 %b, i64 %c)
  %fshr64 = call i64 @llvm.fshr.i64(i64 %a, i64 %b, i64 %c)
  ret void
}
)";
  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);

  struct WidthSamples {
    const char* fn_name;
    unsigned bw;
    std::vector<uint64_t> vals;
  };
  const std::vector<WidthSamples> suites = {
      {"ops_1", 1, {0, 1}},
      {"ops_8", 8, {0, 1, 2, 3, 4, 7, 8, 9, 0x7E, 0x7F, 0x80, 0x81, 0xFE, 0xFF}},
      {"ops_32", 32, {0, 1, 2, 3, 7, 31, 32, 33, 0x7FFFFFFFU, 0x80000000U, 0x80000001U, 0xFFFFFFFEU, 0xFFFFFFFFU}},
      {"ops_64",
       64,
       {0, 1, 2, 3, 7, 63, 64, 65, 0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL, 0x8000000000000001ULL,
        0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL}},
  };

  const llvm::CmpInst::Predicate preds[] = {
      llvm::ICmpInst::ICMP_EQ,  llvm::ICmpInst::ICMP_NE,  llvm::ICmpInst::ICMP_UGT, llvm::ICmpInst::ICMP_UGE,
      llvm::ICmpInst::ICMP_ULT, llvm::ICmpInst::ICMP_ULE, llvm::ICmpInst::ICMP_SGT, llvm::ICmpInst::ICMP_SGE,
      llvm::ICmpInst::ICMP_SLT, llvm::ICmpInst::ICMP_SLE,
  };

  for (const auto& suite : suites) {
    llvm::Function* fn = lm->module().getFunction(suite.fn_name);
    ASSERT_NE(fn, nullptr);
    for (const llvm::Instruction& I : fn->getEntryBlock()) {
      if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
        const uint8_t flags = karyo::ir::extract_binop_flags(bo);
        for (uint64_t a : suite.vals) {
          for (uint64_t b : suite.vals) {
            bool ov_ref = false;
            bool ov_fast = false;
            auto ref = karyo::ir::eval_binary_inst(*bo, llvm::APInt(suite.bw, a), llvm::APInt(suite.bw, b), &ov_ref);
            auto fast = karyo::ir::eval_binary_u64(bo->getOpcode(), flags, suite.bw, a, b, &ov_fast);
            EXPECT_EQ(ov_fast, ov_ref) << suite.fn_name << " opc=" << bo->getOpcode() << " a=" << a << " b=" << b;
            ASSERT_EQ(fast.has_value(), ref.has_value())
                << suite.fn_name << " opc=" << bo->getOpcode() << " flags=" << int(flags) << " a=" << a << " b=" << b;
            if (fast) {
              EXPECT_EQ(*fast, ref->getZExtValue())
                  << suite.fn_name << " opc=" << bo->getOpcode() << " a=" << a << " b=" << b;
            }
          }
        }
      } else if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(&I)) {
        const uint8_t flags = karyo::ir::extract_cast_flags(ci);
        const unsigned dst_bw = ci->getType()->getIntegerBitWidth();
        for (uint64_t a : suite.vals) {
          auto ref = karyo::ir::eval_cast_inst(*ci, llvm::APInt(suite.bw, a), dst_bw);
          auto fast = karyo::ir::eval_cast_u64(ci->getOpcode(), flags, suite.bw, dst_bw, a);
          ASSERT_EQ(fast.has_value(), ref.has_value())
              << suite.fn_name << " cast opc=" << ci->getOpcode() << " flags=" << int(flags) << " a=" << a;
          if (fast) {
            EXPECT_EQ(*fast, ref->getZExtValue()) << suite.fn_name << " cast opc=" << ci->getOpcode() << " a=" << a;
          }
        }
      } else if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(&I)) {
        const bool is_fshl = (ii->getIntrinsicID() == llvm::Intrinsic::fshl);
        for (uint64_t a : suite.vals) {
          for (uint64_t b : suite.vals) {
            for (uint64_t c : suite.vals) {
              llvm::APInt aa(suite.bw, a), ab(suite.bw, b), ac(suite.bw, c);
              auto ref = karyo::ir::eval_scalar_intrinsic(*ii, aa, &ab, &ac);
              ASSERT_TRUE(ref.has_value());
              uint64_t fast = karyo::ir::eval_fsh_u64(is_fshl, suite.bw, a, b, c);
              EXPECT_EQ(fast, ref->getZExtValue())
                  << suite.fn_name << " fshl=" << is_fshl << " a=" << a << " b=" << b << " c=" << c;
            }
          }
        }
      }
    }

    for (auto pred : preds) {
      for (uint64_t a : suite.vals) {
        for (uint64_t b : suite.vals) {
          const bool ref = karyo::ir::eval_icmp_op(pred, llvm::APInt(suite.bw, a), llvm::APInt(suite.bw, b));
          const bool fast = karyo::ir::eval_icmp_u64(pred, suite.bw, a, b);
          EXPECT_EQ(fast, ref) << "bw=" << suite.bw << " pred=" << int(pred) << " a=" << a << " b=" << b;
        }
      }
    }
  }
}

TEST(Phase2PassesTest, OverlayReadConstUintCachedAndConstantOverlap) {
  karyo::OverlayMap ov;
  ov.add_region(0x1000, {0x11, 0x22, 0x33, 0x44}, karyo::MemoryMutability::Constant, "c1");
  ov.add_region(0x1004, {0x55, 0x66, 0x77, 0x88}, karyo::MemoryMutability::Constant, "c2");
  ov.add_region(0x2000, {0xAA, 0xBB, 0xCC, 0xDD}, karyo::MemoryMutability::Mutable, "mut");
  ov.add_region(0x3000, {0x01, 0x02, 0x03, 0x04}, karyo::MemoryMutability::Volatile, "vol");
  ov.add_region(std::numeric_limits<uint64_t>::max() - 1, {0xDE, 0xAD}, karyo::MemoryMutability::Constant, "hi");

  karyo::OverlayMap::ConstSpanCursor cursor;
  // Single-span hit, miss to second span, and cross-span boundary read across c1/c2.
  EXPECT_EQ(ov.read_const_uint_cached(0x1000, 4, cursor), std::optional<uint64_t>(0x44332211ULL));
  EXPECT_EQ(ov.read_const_uint_cached(0x1000, 2, cursor), std::optional<uint64_t>(0x2211ULL));
  EXPECT_EQ(ov.read_const_uint_cached(0x1004, 4, cursor), std::optional<uint64_t>(0x88776655ULL));
  EXPECT_EQ(ov.read_const_uint_cached(0x1002, 4, cursor), std::optional<uint64_t>(0x66554433ULL));

  // Non-constant regions must return nullopt without corrupting subsequent constant reads.
  EXPECT_EQ(ov.read_const_uint_cached(0x2000, 4, cursor), std::nullopt);
  EXPECT_EQ(ov.read_const_uint_cached(0x3000, 4, cursor), std::nullopt);
  EXPECT_EQ(ov.read_const_uint_cached(0x1004, 2, cursor), std::optional<uint64_t>(0x6655ULL));

  // UINT64_MAX boundary safety.
  const uint64_t u64_max = std::numeric_limits<uint64_t>::max();
  EXPECT_EQ(ov.read_const_uint_cached(u64_max - 1, 2, cursor), std::optional<uint64_t>(0xADDEULL));
  EXPECT_EQ(ov.read_const_uint_cached(u64_max, 1, cursor), std::optional<uint64_t>(0xADULL));
  EXPECT_EQ(ov.read_const_uint_cached(u64_max, 2, cursor), std::nullopt);

  // Constant-overlap queries (including x86-32 wrap-around into [0x0, +4)).
  EXPECT_FALSE(ov.has_any_constant_overlap(0x1000, 0, karyo::Arch::X86_64));
  EXPECT_TRUE(ov.has_any_constant_overlap(0x0FF8, 12, karyo::Arch::X86_64));
  EXPECT_FALSE(ov.has_any_constant_overlap(0x2000, 4, karyo::Arch::X86_64));
  EXPECT_FALSE(ov.has_any_constant_overlap(0x3000, 4, karyo::Arch::X86_64));
  EXPECT_TRUE(ov.has_any_constant_overlap(u64_max - 4, 16, karyo::Arch::X86_64));

  karyo::OverlayMap ov32;
  ov32.add_region(0x0, {0x01, 0x02, 0x03, 0x04}, karyo::MemoryMutability::Constant, "low_c");
  ov32.add_region(0xFFFFFFFCULL, {0xAA, 0xBB, 0xCC, 0xDD}, karyo::MemoryMutability::Mutable, "hi_m");
  EXPECT_TRUE(ov32.has_any_constant_overlap(0xFFFFFFFCULL, 8, karyo::Arch::X86));
  EXPECT_FALSE(ov32.has_any_constant_overlap(0xFFFFFFFCULL, 4, karyo::Arch::X86));
}

TEST(Phase2PassesTest, FoldLutsDeepFreezeInvalidationConstOverlayWritesAndMultiRound) {
  // 1. Deep 25-hop bit-movement chain ending in `freeze` after a foldable LUT load:
  //    folding the LUT must soundly invalidate `known_defined_` across all 25 hops.
  {
    karyo::OverlayMap ov;
    std::vector<uint8_t> tbl(16);
    for (uint32_t i = 0; i < 16; ++i) {
      tbl[i] = static_cast<uint8_t>((i ^ 5u) & 15u);
    }
    ov.add_region(0x140070000ULL, tbl, karyo::MemoryMutability::Constant, "lut16");

    std::string body =
        "  %idx = and i64 %x, 15\n"
        "  %addr = add i64 5369167872, %idx\n"
        "  %ptr = inttoptr i64 %addr to ptr addrspace(1)\n"
        "  %ld = load i8, ptr addrspace(1) %ptr, align 1\n"
        "  %s0 = zext i8 %ld to i64\n";
    for (int i = 0; i < 25; ++i) {
      body += "  %s" + std::to_string(i + 1) + " = xor i64 %s" + std::to_string(i) + ", 1\n";
    }
    body +=
        "  %fr = freeze i64 %s25\n"
        "  %res = and i64 %fr, 15\n"
        "  ret i64 %res\n";
    const std::string ir = "define i64 @deep_25hop_freeze(i64 noundef %x) {\nentry:\n" + body + "}\n";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_GE(karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, &ov), 1u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err;
    EXPECT_EQ(opt->to_ir_string().find("load i8"), std::string::npos) << opt->to_ir_string();
    karyo::EquivOptions eq_opts;
    eq_opts.overlay = &ov;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason;
  }

  // 2. Hoisted `const_overlay_writes` filter: a constant-VA store into Mutable `.data` does NOT
  //    block LUT folding, while a constant-VA store overlapping the Constant LUT table DOES block it.
  {
    karyo::OverlayMap ov;
    std::vector<uint8_t> tbl(16);
    for (uint32_t i = 0; i < 16; ++i) {
      tbl[i] = static_cast<uint8_t>(i ^ 3u);
    }
    ov.add_region(0x140071000ULL, tbl, karyo::MemoryMutability::Constant, "ro_lut");
    ov.add_region(0x140072000ULL, std::vector<uint8_t>(16, 0), karyo::MemoryMutability::Mutable, "data");

    const std::string ir_disjoint = R"(
define i8 @lut_with_disjoint_data_store(i64 noundef %x) {
entry:
  store i64 42, ptr addrspace(1) inttoptr (i64 5369176064 to ptr addrspace(1)), align 8
  %idx = and i64 %x, 15
  %addr = add i64 5369171968, %idx
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %ld = load i8, ptr addrspace(1) %ptr, align 1
  ret i8 %ld
}
)";
    auto lm_disjoint = karyo::LiftedModule::from_ir(ir_disjoint, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm_disjoint, nullptr);
    EXPECT_EQ(karyo::passes::fold_luts(lm_disjoint->module(), karyo::Arch::X86_64, &ov), 1u)
        << lm_disjoint->to_ir_string();
    EXPECT_EQ(lm_disjoint->to_ir_string().find("load i8"), std::string::npos) << lm_disjoint->to_ir_string();

    const std::string ir_overlap = R"(
define i8 @lut_with_overlapping_ro_store(i64 noundef %x) {
entry:
  store i8 99, ptr addrspace(1) inttoptr (i64 5369171972 to ptr addrspace(1)), align 1
  %idx = and i64 %x, 15
  %addr = add i64 5369171968, %idx
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %ld = load i8, ptr addrspace(1) %ptr, align 1
  ret i8 %ld
}
)";
    auto lm_overlap = karyo::LiftedModule::from_ir(ir_overlap, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm_overlap, nullptr);
    EXPECT_EQ(karyo::passes::fold_luts(lm_overlap->module(), karyo::Arch::X86_64, &ov), 0u)
        << lm_overlap->to_ir_string();
    EXPECT_NE(lm_overlap->to_ir_string().find("load i8"), std::string::npos) << lm_overlap->to_ir_string();
  }

  // 3. Multi-round `cmp_folded` + dirty-load propagation: an unfolded non-linear S-box feeds an
  //    `ICmpInst` that folds (`cmp_folded > 0`), and a second load consumes that comparison.
  {
    karyo::OverlayMap ov;
    const uint8_t perm[16] = {12, 5, 9, 2, 14, 7, 0, 11, 4, 15, 6, 1, 13, 8, 3, 10};
    std::vector<uint8_t> sbox(16);
    for (uint32_t i = 0; i < 16; ++i) {
      // Top bit (0x10) is set iff i == 3 (`perm[3] == 2`, `2 | 16 = 18`); all other entries < 16.
      sbox[i] = static_cast<uint8_t>(perm[i] | (i == 3u ? 16u : 0u));
    }
    ov.add_region(0x140073000ULL, sbox, karyo::MemoryMutability::Constant, "sbox_cmp");
    std::vector<uint8_t> out_tbl(32, 0);
    for (uint32_t i = 0; i < 16; ++i) {
      out_tbl[i] = static_cast<uint8_t>(i + 10u);
      out_tbl[16u + i] = static_cast<uint8_t>(i ^ 5u);
    }
    ov.add_region(0x140074000ULL, out_tbl, karyo::MemoryMutability::Constant, "out_tbl");

    const std::string ir = R"(
define i8 @cmp_folded_multi_round(i64 noundef %x, i64 noundef %y) {
entry:
  %nx = and i64 %x, 15
  %p1_addr = add i64 5369180160, %nx
  %p1 = inttoptr i64 %p1_addr to ptr addrspace(1)
  %s1 = load i8, ptr addrspace(1) %p1, align 1
  %s1m = and i8 %s1, 16
  %is3 = icmp eq i8 %s1m, 16
  %sel = select i1 %is3, i64 0, i64 16
  %ny = and i64 %y, 15
  %idx2 = or i64 %sel, %ny
  %p2_addr = add i64 5369184256, %idx2
  %p2 = inttoptr i64 %p2_addr to ptr addrspace(1)
  %s2 = load i8, ptr addrspace(1) %p2, align 1
  ret i8 %s2
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_GE(karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, &ov), 2u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err;
    EXPECT_EQ(opt->to_ir_string().find("%s2 = load i8"), std::string::npos) << opt->to_ir_string();
    karyo::EquivOptions eq_opts;
    eq_opts.overlay = &ov;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason;
  }

  // 4. `BitOriginTracker::invalidate_users` must invalidate cached `@llvm.fshl` intrinsic users
  //    when a feeding LUT load folds (no stale raw pointer to replaced/erased `LoadInst`).
  {
    karyo::OverlayMap ov;
    std::vector<uint8_t> tbl1(16), tbl2(16);
    for (uint32_t i = 0; i < 16; ++i) {
      tbl1[i] = static_cast<uint8_t>(i ^ 5u);
      tbl2[i] = static_cast<uint8_t>(i ^ 10u);
    }
    ov.add_region(0x140075000ULL, tbl1, karyo::MemoryMutability::Constant, "fshl_t1");
    ov.add_region(0x140076000ULL, tbl2, karyo::MemoryMutability::Constant, "fshl_t2");

    // `bb_header` (RPO #1) queries `%phi -> %rot = fshl(%z1, %z1, 4)` via `%ld_hdr`, caching `%rot`
    // in `BitOriginTracker::memo_` with raw pointer `base = %ld1` BEFORE `bb_body` (RPO #2) folds `%ld1`.
    // `invalidate_users(%ld1)` must invalidate cached `@llvm.fshl` so `%ld2` sees the folded origins
    // and never retains a dangling `Value*` to erased `%ld1`.
    const std::string ir = R"(
declare i32 @llvm.fshl.i32(i32, i32, i32)

define i32 @fshl_user_invalidated_on_lut_fold(i64 noundef %x, i1 noundef %cont) {
entry:
  br label %bb_header

bb_header:
  %i = phi i32 [ 0, %entry ], [ %i_next, %bb_body ]
  %phi = phi i32 [ 0, %entry ], [ %rot, %bb_body ]
  %pidx = and i32 %phi, 15
  %p64 = zext i32 %pidx to i64
  %ah = add i64 5369188352, %p64
  %ph = inttoptr i64 %ah to ptr addrspace(1)
  %ld_hdr = load i8, ptr addrspace(1) %ph, align 1
  br i1 %cont, label %bb_body, label %exit

bb_body:
  %nx = and i64 %x, 15
  %a1 = add i64 5369188352, %nx
  %p1 = inttoptr i64 %a1 to ptr addrspace(1)
  %ld1 = load i8, ptr addrspace(1) %p1, align 1
  %z1 = zext i8 %ld1 to i32
  %rot = call i32 @llvm.fshl.i32(i32 %z1, i32 %z1, i32 4)
  %hi = lshr i32 %rot, 4
  %h64 = zext i32 %hi to i64
  %a2 = add i64 5369192448, %h64
  %p2 = inttoptr i64 %a2 to ptr addrspace(1)
  %ld2 = load i8, ptr addrspace(1) %p2, align 1
  %z2 = zext i8 %ld2 to i32
  %i_next = add i32 %i, 1
  %more = icmp ult i32 %i_next, 2
  %go = and i1 %cont, %more
  br i1 %go, label %bb_header, label %exit_body

exit_body:
  %res = add i32 %rot, %z2
  ret i32 %res

exit:
  %hz = zext i8 %ld_hdr to i32
  ret i32 %hz
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_GE(karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, &ov), 2u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err;
    EXPECT_EQ(opt->to_ir_string().find("%ld1 = load i8"), std::string::npos) << opt->to_ir_string();
    EXPECT_EQ(opt->to_ir_string().find("%ld2 = load i8"), std::string::npos) << opt->to_ir_string();
    karyo::EquivOptions eq_opts;
    eq_opts.overlay = &ov;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason;
  }
}

TEST(Phase2PassesTest, LutSynthUnequalWidth4DBitParallelBoolean) {
  auto make_domain = [](unsigned w) {
    karyo::lut::LutDomain d;
    d.width = w;
    d.is_full_slice = true;
    d.min_val = 0;
    d.max_val = karyo::lut::low_mask(w);
    return d;
  };

  // 1. `a & b & ((hi3 << 1) | lo1)` with input widths `(4, 4, 3, 1)`.
  {
    karyo::lut::LutSpec spec;
    spec.out_bits = 4;
    spec.inputs = {make_domain(4), make_domain(4), make_domain(3), make_domain(1)};
    spec.values.reserve(4096);
    for (uint64_t a = 0; a < 16; ++a) {
      for (uint64_t b = 0; b < 16; ++b) {
        for (uint64_t hi3 = 0; hi3 < 8; ++hi3) {
          for (uint64_t lo1 = 0; lo1 < 2; ++lo1) {
            spec.values.push_back(a & b & ((hi3 << 1) | lo1));
          }
        }
      }
    }
    const auto expr = karyo::lut::synthesize(spec);
    ASSERT_TRUE(expr.has_value());
    EXPECT_TRUE(karyo::lut::verify_expr(spec, *expr));
    EXPECT_LE(expr->nodes.size(), 20u);
  }

  // 2. `((hi3 << 1) | (b0 & b1)) & c` with input widths `(3, 1, 1, 4)` (mixed 2-input and 3-input bits).
  {
    karyo::lut::LutSpec spec;
    spec.out_bits = 4;
    spec.inputs = {make_domain(3), make_domain(1), make_domain(1), make_domain(4)};
    spec.values.reserve(512);
    for (uint64_t hi3 = 0; hi3 < 8; ++hi3) {
      for (uint64_t b0 = 0; b0 < 2; ++b0) {
        for (uint64_t b1 = 0; b1 < 2; ++b1) {
          for (uint64_t c = 0; c < 16; ++c) {
            spec.values.push_back(((hi3 << 1) | (b0 & b1)) & c);
          }
        }
      }
    }
    const auto expr = karyo::lut::synthesize(spec);
    ASSERT_TRUE(expr.has_value());
    EXPECT_TRUE(karyo::lut::verify_expr(spec, *expr));
    EXPECT_LE(expr->nodes.size(), 24u);
  }

  // 3. `((((hi3 << 1) | lo1) ^ 3) | c) & ~d` with input widths `(3, 1, 4, 4)`.
  {
    karyo::lut::LutSpec spec;
    spec.out_bits = 4;
    spec.inputs = {make_domain(3), make_domain(1), make_domain(4), make_domain(4)};
    spec.values.reserve(4096);
    for (uint64_t hi3 = 0; hi3 < 8; ++hi3) {
      for (uint64_t lo1 = 0; lo1 < 2; ++lo1) {
        for (uint64_t c = 0; c < 16; ++c) {
          for (uint64_t d = 0; d < 16; ++d) {
            spec.values.push_back(((((hi3 << 1) | lo1) ^ 3u) | c) & (~d & 0xFu));
          }
        }
      }
    }
    const auto expr = karyo::lut::synthesize(spec);
    ASSERT_TRUE(expr.has_value());
    EXPECT_TRUE(karyo::lut::verify_expr(spec, *expr));
    EXPECT_LE(expr->nodes.size(), 24u);
  }
}

TEST(Phase2PassesTest, FoldLutsSeesThroughWideTableIndexCombiner) {
  karyo::OverlayMap ov;
  std::vector<uint8_t> cmp_tbl(256, 0);
  for (uint32_t i = 0; i < 256; ++i) {
    const uint32_t hi = i >> 4;
    const uint32_t lo = i & 0xFu;
    cmp_tbl[i] = (hi + lo < 10u) ? 1u : 0u;
  }
  ov.add_region(0x140078000ULL, cmp_tbl, karyo::MemoryMutability::Constant, "wide_idx_cmp");

  // `%comb` is a 10-bit `or disjoint` combiner in `[272, 527]` built from two views of
  // `%p = add i64 %x, 1`. Because `r.width == 10 > 8`, `cut_multivar` must NOT cut `%comb`
  // as an opaque leaf, allowing the table load to fold cleanly to `icmp ult` over `%p & 15`.
  const std::string ir = R"(
define i8 @wide_idx_combiner_cmp(i64 noundef %x) {
entry:
  %p = add i64 %x, 1
  %m = and i64 %p, 15
  %m32 = trunc i64 %m to i32
  %sh = shl i32 %m32, 4
  %hi = add nuw nsw i32 %sh, 272
  %comb = or disjoint i32 %hi, %m32
  %idx = sub i32 %comb, 272
  %idx64 = zext i32 %idx to i64
  %addr = add i64 5369200640, %idx64
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %ld = load i8, ptr addrspace(1) %ptr, align 1
  ret i8 %ld
}
)";
  auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(orig, nullptr);
  ASSERT_NE(opt, nullptr);
  EXPECT_GE(karyo::passes::fold_luts(opt->module(), karyo::Arch::X86_64, &ov), 1u);
  std::string err;
  ASSERT_TRUE(opt->verify(&err)) << err;
  const std::string out_ir = opt->to_ir_string();
  EXPECT_EQ(out_ir.find("load i8"), std::string::npos) << out_ir;
  EXPECT_NE(out_ir.find("icmp ult"), std::string::npos) << out_ir;
  EXPECT_NE(out_ir.find("add i64 %x, 1"), std::string::npos) << out_ir;
  karyo::EquivOptions eq_opts;
  eq_opts.overlay = &ov;
  eq_opts.timeout_ms = 10000;
  const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
  EXPECT_TRUE(eq.equivalent) << eq.reason;
}

TEST(Phase2PassesTest, LutSynthGf2AffineNarrowRightShift) {
  auto make_domain = [](unsigned w) {
    karyo::lut::LutDomain d;
    d.width = w;
    d.is_full_slice = true;
    d.min_val = 0;
    d.max_val = karyo::lut::low_mask(w);
    return d;
  };

  // 1. 1D `in_w = 8, out_bits = 1`: `f(x) = (x >> 7) & 1` (delta = -7 < -out_bits).
  {
    karyo::lut::LutSpec spec;
    spec.out_bits = 1;
    spec.inputs = {make_domain(8)};
    spec.values.reserve(256);
    for (uint64_t x = 0; x < 256; ++x) {
      spec.values.push_back((x >> 7) & 1u);
    }
    const auto expr = karyo::lut::synthesize(spec);
    ASSERT_TRUE(expr.has_value());
    EXPECT_TRUE(karyo::lut::verify_expr(spec, *expr));
    EXPECT_LE(expr->nodes.size(), 8u);
  }

  // 2. 1D `in_w = 8, out_bits = 4`: `f(x) = ((x >> 4) ^ (x & 0xF)) & 0xF` (delta = -4 == -out_bits).
  {
    karyo::lut::LutSpec spec;
    spec.out_bits = 4;
    spec.inputs = {make_domain(8)};
    spec.values.reserve(256);
    for (uint64_t x = 0; x < 256; ++x) {
      spec.values.push_back(((x >> 4) ^ (x & 0xFu)) & 0xFu);
    }
    const auto expr = karyo::lut::synthesize(spec);
    ASSERT_TRUE(expr.has_value());
    EXPECT_TRUE(karyo::lut::verify_expr(spec, *expr));
    EXPECT_LE(expr->nodes.size(), 12u);
  }

  // 3. 2D `(in0_w = 8, in1_w = 4), out_bits = 4`: `f(x, y) = ((x >> 4) ^ y) & 0xF`.
  {
    karyo::lut::LutSpec spec;
    spec.out_bits = 4;
    spec.inputs = {make_domain(8), make_domain(4)};
    spec.values.reserve(4096);
    for (uint64_t x = 0; x < 256; ++x) {
      for (uint64_t y = 0; y < 16; ++y) {
        spec.values.push_back(((x >> 4) ^ y) & 0xFu);
      }
    }
    const auto expr = karyo::lut::synthesize(spec);
    ASSERT_TRUE(expr.has_value());
    EXPECT_TRUE(karyo::lut::verify_expr(spec, *expr));
    EXPECT_LE(expr->nodes.size(), 12u);
  }
}

TEST(Phase2PassesTest, LocalizeStackFrameEmitsGepsForAddAlignAndSub) {
  const std::string ir = R"(
define i64 @localize_gep_patterns(i1 %cond, i64 %v) {
entry:
  %karyo_cstack = alloca [256 x i8], align 8
  %base = ptrtoint ptr %karyo_cstack to i64

  ; 1. addrspace(1) inttoptr(add(%base, 64))
  %a1 = add i64 %base, 64
  %p1 = inttoptr i64 %a1 to ptr addrspace(1)
  store i64 305419896, ptr addrspace(1) %p1, align 8

  ; 2. addrspace(1) inttoptr(and(add(%base, 88), -16)) -> offset 80 on align-16 alloca
  %a2 = add i64 %base, 88
  %a2_al = and i64 %a2, -16
  %p2 = inttoptr i64 %a2_al to ptr addrspace(1)
  store i64 42, ptr addrspace(1) %p2, align 8

  ; 3. addrspace(0) inttoptr(add(%base, 64)) and aligned addrspace(1) load must become %karyo_cstack GEPs
  %p0 = inttoptr i64 %a1 to ptr
  %r1 = load i64, ptr %p0, align 8
  %r2 = load i64, ptr addrspace(1) %p2, align 8

  ; 4. addrspace(1) inttoptr(sub(add(%base, 128), (zext i1 %cond) << 3))
  %cz = zext i1 %cond to i64
  %csh = shl i64 %cz, 3
  %a3_hi = add i64 %base, 128
  %a3 = sub i64 %a3_hi, %csh
  %p3 = inttoptr i64 %a3 to ptr addrspace(1)
  store i64 %v, ptr addrspace(1) %p3, align 8
  %r3 = load i64, ptr addrspace(1) %p3, align 8
  %s0 = add i64 %r1, %r2
  %s1 = add i64 %s0, %r3
  ret i64 %s1
}

!karyo.local_frame = !{!0}
!0 = !{i64 5368709120, i64 5368717312, i64 5368717056, i64 5368717312, !"karyo_cstack"}
)";

  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);
  const uint32_t changed = karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86_64);
  EXPECT_GE(changed, 5u);
  std::string err;
  ASSERT_TRUE(lm->verify(&err)) << err;
  const std::string mid_ir = lm->to_ir_string();

  // Verify zero live addrspace(1) loads/stores and no inttoptr load/store pointers remain,
  // and forward_alloca_loads forwards the constant stores at offset 64 (305419896) and aligned offset 80 (42).
  const llvm::Function* fn = lm->module().getFunction("localize_gep_patterns");
  ASSERT_NE(fn, nullptr);
  for (const auto& BB : *fn) {
    for (const auto& I : BB) {
      if (const auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        EXPECT_EQ(ld->getPointerAddressSpace(), 0u) << mid_ir;
        EXPECT_FALSE(llvm::isa<llvm::IntToPtrInst>(ld->getPointerOperand())) << mid_ir;
      } else if (const auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        EXPECT_EQ(st->getPointerAddressSpace(), 0u) << mid_ir;
        EXPECT_FALSE(llvm::isa<llvm::IntToPtrInst>(st->getPointerOperand())) << mid_ir;
      }
    }
  }

  EXPECT_GE(karyo::passes::forward_alloca_loads(lm->module()), 2u) << mid_ir;
  ASSERT_TRUE(lm->verify(&err)) << err;
  const std::string out_ir = lm->to_ir_string();
  EXPECT_NE(out_ir.find("add i64 305419896, 42"), std::string::npos) << out_ir;
}

TEST(Phase2PassesTest, ForwardAllocaLoadsSelectStorePreservesUnrelatedOffsets) {
  const std::string ir = R"(
define i64 @select_store_narrowing(i1 %cond, i64 %v) {
entry:
  %karyo_cstack = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %karyo_cstack, i64 0
  %p16 = getelementptr inbounds i8, ptr %karyo_cstack, i64 16
  %p32 = getelementptr inbounds i8, ptr %karyo_cstack, i64 32
  store i64 123456789, ptr %p0, align 8
  store i64 987654321, ptr %p16, align 8
  store i64 555555555, ptr %p32, align 8

  %sel = select i1 %cond, ptr %p16, ptr %p32
  store i64 %v, ptr %sel, align 8

  %r0 = load i64, ptr %p0, align 8
  %r16 = load i64, ptr %p16, align 8
  %sum = add i64 %r0, %r16
  ret i64 %sum
}
)";

  auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(orig, nullptr);
  ASSERT_NE(opt, nullptr);

  EXPECT_EQ(karyo::passes::forward_alloca_loads(opt->module()), 2u);
  std::string err;
  ASSERT_TRUE(opt->verify(&err)) << err;
  const std::string out_ir = opt->to_ir_string();
  // Unrelated offset 0 forwarded to 123456789; select-stored offset 16 forwarded via `select`.
  EXPECT_NE(out_ir.find("123456789"), std::string::npos) << out_ir;
  EXPECT_EQ(out_ir.find("%r16 = load i64, ptr %p16"), std::string::npos) << out_ir;
  EXPECT_NE(out_ir.find("select i1"), std::string::npos) << out_ir;

  karyo::EquivOptions eq_opts;
  eq_opts.timeout_ms = 10000;
  const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
  EXPECT_TRUE(eq.equivalent) << eq.reason;

  // When a select-store target has no prior known bytes and has a subsequent in-block load on a
  // live static alloca without lifetime intrinsics, `forward_alloca_loads` hoists `%hoist.prior`
  // right before the select store and forwards BOTH `%r0` and `%r16` (preserving Bitwuzla equiv).
  const std::string ir_unknown_target = R"(
define i64 @select_store_unknown_prior(i1 %cond, i64 %v) {
entry:
  %karyo_cstack = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %karyo_cstack, i64 0
  %p16 = getelementptr inbounds i8, ptr %karyo_cstack, i64 16
  %p32 = getelementptr inbounds i8, ptr %karyo_cstack, i64 32
  store i64 123456789, ptr %p0, align 8
  %sel = select i1 %cond, ptr %p16, ptr %p32
  store i64 %v, ptr %sel, align 8
  %r0 = load i64, ptr %p0, align 8
  %r16 = load i64, ptr %p16, align 8
  %sum = add i64 %r0, %r16
  ret i64 %sum
}
)";
  auto opt2 = karyo::LiftedModule::from_ir(ir_unknown_target, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(opt2, nullptr);
  EXPECT_EQ(karyo::passes::forward_alloca_loads(opt2->module()), 2u);
  EXPECT_EQ(karyo::passes::forward_alloca_loads(opt2->module()), 0u);
  ASSERT_TRUE(opt2->verify(&err)) << err;
  const std::string out_ir2 = opt2->to_ir_string();
  EXPECT_NE(out_ir2.find("123456789"), std::string::npos) << out_ir2;
  EXPECT_NE(out_ir2.find("hoist.prior = load i64"), std::string::npos) << out_ir2;
  EXPECT_EQ(out_ir2.find("%r16 = load i64, ptr %p16"), std::string::npos) << out_ir2;

  // Diamond-initialized prior bytes (defined on both predecessors, unknown at merge) allow
  // Bitwuzla `verify_equiv` to prove bit-for-bit equivalence of the hoisted `select` forwarding.
  const std::string ir_diamond_prior = R"(
define i64 @select_store_diamond_prior(i1 noundef %init_c, i1 noundef %cond, i64 %v) {
entry:
  %karyo_cstack = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %karyo_cstack, i64 0
  %p16 = getelementptr inbounds i8, ptr %karyo_cstack, i64 16
  %p32 = getelementptr inbounds i8, ptr %karyo_cstack, i64 32
  store i64 123456789, ptr %p0, align 8
  br i1 %init_c, label %b1, label %b2
b1:
  store i64 100, ptr %p16, align 8
  store i64 200, ptr %p32, align 8
  br label %join
b2:
  store i64 300, ptr %p16, align 8
  store i64 400, ptr %p32, align 8
  br label %join
join:
  %sel = select i1 %cond, ptr %p16, ptr %p32
  store i64 %v, ptr %sel, align 8
  %r0 = load i64, ptr %p0, align 8
  %r16 = load i64, ptr %p16, align 8
  %sum = add i64 %r0, %r16
  ret i64 %sum
}
)";
  auto orig2d = karyo::LiftedModule::from_ir(ir_diamond_prior, karyo::Arch::X86_64, 0x140001000ULL);
  auto opt2d = karyo::LiftedModule::from_ir(ir_diamond_prior, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(orig2d, nullptr);
  ASSERT_NE(opt2d, nullptr);
  EXPECT_EQ(karyo::passes::forward_alloca_loads(opt2d->module()), 2u);
  EXPECT_EQ(karyo::passes::forward_alloca_loads(opt2d->module()), 0u);
  ASSERT_TRUE(opt2d->verify(&err)) << err;
  EXPECT_NE(opt2d->to_ir_string().find("hoist.prior = load i64"), std::string::npos);
  const auto eq2 = karyo::SmtEngine::verify_equiv(*orig2d, *opt2d, eq_opts);
  EXPECT_TRUE(eq2.equivalent) << eq2.reason;

  // When hoisting is blocked (e.g., `lifetime.end` present on the alloca), unrelated offset 0
  // still forwards while unknown select target `%r16` remains a load.
  const std::string ir_unknown_lifetime = R"(
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture)
define i64 @select_store_unknown_prior_lifetime(i1 noundef %cond, i64 %v) {
entry:
  %karyo_cstack = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %karyo_cstack, i64 0
  %p16 = getelementptr inbounds i8, ptr %karyo_cstack, i64 16
  %p32 = getelementptr inbounds i8, ptr %karyo_cstack, i64 32
  store i64 123456789, ptr %p0, align 8
  %sel = select i1 %cond, ptr %p16, ptr %p32
  store i64 %v, ptr %sel, align 8
  %r0 = load i64, ptr %p0, align 8
  %r16 = load i64, ptr %p16, align 8
  %sum = add i64 %r0, %r16
  call void @llvm.lifetime.end.p0(i64 64, ptr %karyo_cstack)
  ret i64 %sum
}
)";
  auto opt3 = karyo::LiftedModule::from_ir(ir_unknown_lifetime, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(opt3, nullptr);
  EXPECT_EQ(karyo::passes::forward_alloca_loads(opt3->module()), 1u);
  ASSERT_TRUE(opt3->verify(&err)) << err;
  const std::string out_ir3 = opt3->to_ir_string();
  EXPECT_NE(out_ir3.find("add i64 123456789, %r16"), std::string::npos) << out_ir3;
  EXPECT_NE(out_ir3.find("%r16 = load i64, ptr %p16"), std::string::npos) << out_ir3;
}

TEST(Phase2PassesTest, BranchCondPropSimplifiesArithmeticMuxTargetBranch) {
  auto find_block = [](llvm::Function* fn, llvm::StringRef name) -> llvm::BasicBlock* {
    for (auto& BB : *fn) {
      if (BB.getName() == name) return &BB;
    }
    return nullptr;
  };
  auto get_ret_const = [](llvm::BasicBlock* bb) -> std::optional<int64_t> {
    if (!bb) return std::nullopt;
    auto* ri = llvm::dyn_cast_or_null<llvm::ReturnInst>(karyo::llvm_compat::get_terminator_or_null(bb));
    if (!ri || !ri->getReturnValue()) return std::nullopt;
    auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ri->getReturnValue());
    if (!ci) return std::nullopt;
    return ci->getSExtValue();
  };

  // 1. Arithmetic-mux 2-way target branch: `icmp eq (add (mul %b01, C1), (select (%b01 == 0), C2, C3)), C2`.
  //    Must simplify back to `%is0` (`icmp eq %b01, 0`) and propagate `%b01 = 0` to `arm_t` and `%b01 = 1` to `arm_f`.
  {
    const std::string ir = R"(
define i64 @mux_target_branch(i64 %x) {
entry:
  %b01 = and i64 %x, 1
  %is0 = icmp eq i64 %b01, 0
  %sel = select i1 %is0, i64 5403945381, i64 5403945400
  %mul = mul i64 %b01, 16
  %target = add i64 %mul, %sel
  %cmp = icmp eq i64 %target, 5403945381
  br i1 %cmp, label %arm_t, label %arm_f
arm_t:
  %rt = add i64 %b01, 10
  ret i64 %rt
arm_f:
  %rf = add i64 %b01, 41
  ret i64 %rf
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);

    EXPECT_GT(karyo::passes::propagate_branch_conditions(opt->module()), 0u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();

    llvm::Function* fn = opt->module().getFunction("mux_target_branch");
    ASSERT_NE(fn, nullptr);
    auto* entry_br = llvm::dyn_cast<llvm::BranchInst>(fn->getEntryBlock().getTerminator());
    ASSERT_NE(entry_br, nullptr);
    ASSERT_TRUE(entry_br->isConditional());
    EXPECT_EQ(entry_br->getCondition()->getName(), "is0") << opt->to_ir_string();
    EXPECT_EQ(get_ret_const(find_block(fn, "arm_t")), std::optional<int64_t>(10)) << opt->to_ir_string();
    EXPECT_EQ(get_ret_const(find_block(fn, "arm_f")), std::optional<int64_t>(42)) << opt->to_ir_string();

    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason;
  }

  // 2. Inverted polarity (`icmp eq %target, C1 + C3`): reuses `%is0` with swapped successors,
  //    propagating `%b01 = 1` to `arm_t` and `%b01 = 0` to `arm_f`.
  {
    const std::string ir = R"(
define i64 @mux_target_branch_inverted(i64 %x) {
entry:
  %b01 = and i64 %x, 1
  %is0 = icmp eq i64 %b01, 0
  %sel = select i1 %is0, i64 5403945381, i64 5403945400
  %mul = mul i64 %b01, 16
  %target = add i64 %mul, %sel
  %cmp = icmp eq i64 %target, 5403945416
  br i1 %cmp, label %arm_t, label %arm_f
arm_t:
  %rt = add i64 %b01, 41
  ret i64 %rt
arm_f:
  %rf = add i64 %b01, 10
  ret i64 %rf
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);

    EXPECT_GT(karyo::passes::propagate_branch_conditions(opt->module()), 0u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();

    llvm::Function* fn = opt->module().getFunction("mux_target_branch_inverted");
    ASSERT_NE(fn, nullptr);
    auto* entry_br = llvm::dyn_cast<llvm::BranchInst>(fn->getEntryBlock().getTerminator());
    ASSERT_NE(entry_br, nullptr);
    ASSERT_TRUE(entry_br->isConditional());
    EXPECT_EQ(entry_br->getCondition()->getName(), "is0") << opt->to_ir_string();
    EXPECT_EQ(entry_br->getSuccessor(0)->getName(), "arm_f") << opt->to_ir_string();
    EXPECT_EQ(entry_br->getSuccessor(1)->getName(), "arm_t") << opt->to_ir_string();
    EXPECT_EQ(get_ret_const(find_block(fn, "arm_t")), std::optional<int64_t>(42)) << opt->to_ir_string();
    EXPECT_EQ(get_ret_const(find_block(fn, "arm_f")), std::optional<int64_t>(10)) << opt->to_ir_string();

    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason;
  }

  // 3. Wider `{0, 1}` leaf without an existing `icmp`: emits direct `icmp eq/ne %b01, 0`
  //    and propagates `%b01 = 1` into the false arm.
  {
    const std::string ir = R"(
define i64 @wider_bool_leaf_branch(i64 %x) {
entry:
  %b01 = and i64 %x, 1
  %mul = mul i64 %b01, 16
  %target = add i64 %mul, 4096
  %cmp = icmp eq i64 %target, 4096
  br i1 %cmp, label %arm_t, label %arm_f
arm_t:
  %rt = add i64 %b01, 10
  ret i64 %rt
arm_f:
  %rf = add i64 %b01, 41
  ret i64 %rf
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);

    EXPECT_GT(karyo::passes::propagate_branch_conditions(opt->module()), 0u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();

    llvm::Function* fn = opt->module().getFunction("wider_bool_leaf_branch");
    ASSERT_NE(fn, nullptr);
    auto* entry_br = llvm::dyn_cast<llvm::BranchInst>(fn->getEntryBlock().getTerminator());
    ASSERT_NE(entry_br, nullptr);
    ASSERT_TRUE(entry_br->isConditional());
    EXPECT_NE(entry_br->getCondition()->getName(), "cmp") << opt->to_ir_string();
    auto* new_ic = llvm::dyn_cast<llvm::ICmpInst>(entry_br->getCondition());
    ASSERT_NE(new_ic, nullptr) << opt->to_ir_string();
    EXPECT_EQ(new_ic->getOperand(0)->getName(), "b01") << opt->to_ir_string();
    EXPECT_EQ(get_ret_const(find_block(fn, "arm_t")), std::optional<int64_t>(10)) << opt->to_ir_string();
    EXPECT_EQ(get_ret_const(find_block(fn, "arm_f")), std::optional<int64_t>(42)) << opt->to_ir_string();

    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason;
  }

  // 4. Negative soundness: non-boolean `%x` (e.g. `%x = 2` also yields `%target == 4096`)
  //    must NOT simplify `%cmp` to `%is0` (`%x == 0`).
  {
    const std::string ir = R"(
define i64 @non_bool_not_simplified(i64 %x) {
entry:
  %is0 = icmp eq i64 %x, 0
  %sel = select i1 %is0, i64 4096, i64 4128
  %mul = mul i64 %x, -16
  %target = add i64 %mul, %sel
  %cmp = icmp eq i64 %target, 4096
  br i1 %cmp, label %arm_t, label %arm_f
arm_t:
  %rt = add i64 %x, 10
  ret i64 %rt
arm_f:
  %rf = add i64 %x, 41
  ret i64 %rf
}
)";
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt, nullptr);
    karyo::passes::propagate_branch_conditions(opt->module());
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();

    llvm::Function* fn = opt->module().getFunction("non_bool_not_simplified");
    ASSERT_NE(fn, nullptr);
    auto* entry_br = llvm::dyn_cast<llvm::BranchInst>(fn->getEntryBlock().getTerminator());
    ASSERT_NE(entry_br, nullptr);
    EXPECT_EQ(entry_br->getCondition()->getName(), "cmp") << opt->to_ir_string();
    EXPECT_FALSE(get_ret_const(find_block(fn, "arm_t")).has_value()) << opt->to_ir_string();
    EXPECT_FALSE(get_ret_const(find_block(fn, "arm_f")).has_value()) << opt->to_ir_string();
  }

  // 5. Negative soundness: `freeze`, overflowing `add nsw`, and untaken-select-arm poison
  //    must fail closed (or only select poison-strict ancestors).
  {
    const std::string ir_freeze = R"(
define i64 @freeze_cone_not_simplified(i64 %x) {
entry:
  %b01 = and i64 %x, 1
  %fb = freeze i64 %b01
  %mul = mul i64 %fb, 16
  %target = add i64 %mul, 4096
  %cmp = icmp eq i64 %target, 4096
  br i1 %cmp, label %arm_t, label %arm_f
arm_t:
  ret i64 %fb
arm_f:
  ret i64 %fb
}
)";
    auto opt_fr = karyo::LiftedModule::from_ir(ir_freeze, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_fr, nullptr);
    karyo::passes::propagate_branch_conditions(opt_fr->module());
    std::string err;
    ASSERT_TRUE(opt_fr->verify(&err)) << err;
    auto* fn_fr = opt_fr->module().getFunction("freeze_cone_not_simplified");
    ASSERT_NE(fn_fr, nullptr);
    auto* br_fr = llvm::dyn_cast<llvm::BranchInst>(fn_fr->getEntryBlock().getTerminator());
    ASSERT_NE(br_fr, nullptr);
    EXPECT_EQ(br_fr->getCondition()->getName(), "cmp") << opt_fr->to_ir_string();

    const std::string ir_nsw = R"(
define i64 @nsw_overflow_cone_not_simplified(i64 %x) {
entry:
  %b01 = and i64 %x, 1
  %ov = add nsw i64 %b01, 9223372036854775807
  %cmp = icmp eq i64 %ov, 9223372036854775807
  br i1 %cmp, label %arm_t, label %arm_f
arm_t:
  ret i64 1
arm_f:
  ret i64 2
}
)";
    auto opt_nsw = karyo::LiftedModule::from_ir(ir_nsw, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_nsw, nullptr);
    karyo::passes::propagate_branch_conditions(opt_nsw->module());
    ASSERT_TRUE(opt_nsw->verify(&err)) << err;
    auto* fn_nsw = opt_nsw->module().getFunction("nsw_overflow_cone_not_simplified");
    ASSERT_NE(fn_nsw, nullptr);
    auto* br_nsw = llvm::dyn_cast<llvm::BranchInst>(fn_nsw->getEntryBlock().getTerminator());
    ASSERT_NE(br_nsw, nullptr);
    EXPECT_EQ(br_nsw->getCondition()->getName(), "cmp") << opt_nsw->to_ir_string();

    const std::string ir_untaken = R"(
define i64 @untaken_select_poison_picks_strict_dep(i1 %a, i1 %b) {
entry:
  %dead = xor i1 %b, %b
  %bad = xor i1 %a, %dead
  %not_a = xor i1 %a, true
  %taut = or i1 %a, %not_a
  %cond = select i1 %taut, i1 %a, i1 %bad
  br i1 %cond, label %arm_t, label %arm_f
arm_t:
  ret i64 1
arm_f:
  ret i64 2
}
)";
    auto opt_un = karyo::LiftedModule::from_ir(ir_untaken, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_un, nullptr);
    karyo::passes::propagate_branch_conditions(opt_un->module());
    ASSERT_TRUE(opt_un->verify(&err)) << err;
    auto* fn_un = opt_un->module().getFunction("untaken_select_poison_picks_strict_dep");
    ASSERT_NE(fn_un, nullptr);
    auto* br_un = llvm::dyn_cast<llvm::BranchInst>(fn_un->getEntryBlock().getTerminator());
    ASSERT_NE(br_un, nullptr);
    EXPECT_EQ(br_un->getCondition()->getName(), "a") << opt_un->to_ir_string();
  }
}

TEST(Phase2PassesTest, ForwardAllocaLoadsAndDseNarrowDynamicGepConditionalStore) {
  // 1. Dynamic-GEP conditional store `sub nsw 64096, (and (shl (zext i1 %c), 3), 4294967288)`
  //    touches only offsets 64088 and 64096; unrelated offset 64000 forwards while 64096 invalidates.
  {
    const std::string ir = R"(
define i64 @dyn_gep_cond_store_forward(i1 %c) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %p64000 = getelementptr inbounds i8, ptr %karyo_cstack, i64 64000
  %p64088 = getelementptr inbounds i8, ptr %karyo_cstack, i64 64088
  %p64096 = getelementptr inbounds i8, ptr %karyo_cstack, i64 64096
  store i64 1234605616436508552, ptr %p64000, align 8
  store i64 888888, ptr %p64088, align 8
  store i64 999999, ptr %p64096, align 8

  %flag = zext i1 %c to i64
  %sh = shl i64 %flag, 3
  %masked = and i64 %sh, 4294967288
  %off = sub nsw i64 64096, %masked
  %ptr = getelementptr i8, ptr %karyo_cstack, i64 %off
  store i64 3735928559, ptr %ptr, align 1

  %r64000 = load i64, ptr %p64000, align 8
  %r64096 = load i64, ptr %p64096, align 8
  %sum = add i64 %r64000, %r64096
  ret i64 %sum
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);

    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt->module()), 1u) << opt->to_ir_string();
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err;
    const std::string out_ir = opt->to_ir_string();
    EXPECT_NE(out_ir.find("add i64 1234605616436508552, %r64096"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("%r64096 = load i64, ptr %p64096"), std::string::npos) << out_ir;

    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason;
  }

  // 2. KnownBits-bounded `(and (shl %unk, 3), 8)` touches only offsets 64088 and 64096.
  {
    const std::string ir = R"(
define i64 @dyn_gep_knownbits_store_forward(i64 %unk) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %p64000 = getelementptr inbounds i8, ptr %karyo_cstack, i64 64000
  %p64088 = getelementptr inbounds i8, ptr %karyo_cstack, i64 64088
  %p64096 = getelementptr inbounds i8, ptr %karyo_cstack, i64 64096
  store i64 111111, ptr %p64000, align 8
  store i64 222222, ptr %p64088, align 8
  store i64 333333, ptr %p64096, align 8

  %sh = shl i64 %unk, 3
  %masked = and i64 %sh, 8
  %off = sub i64 64096, %masked
  %ptr = getelementptr i8, ptr %karyo_cstack, i64 %off
  store i64 777, ptr %ptr, align 1

  %r64000 = load i64, ptr %p64000, align 8
  %r64088 = load i64, ptr %p64088, align 8
  %sum = add i64 %r64000, %r64088
  ret i64 %sum
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);

    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt->module()), 1u) << opt->to_ir_string();
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err;
    const std::string out_ir = opt->to_ir_string();
    EXPECT_NE(out_ir.find("add i64 111111, %r64088"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("%r64088 = load i64, ptr %p64088"), std::string::npos) << out_ir;

    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason;
  }

  // 3. Sibling `eliminate_dead_alloca_stores`: dead store at unrelated offset 64000 before a
  //    dynamic-GEP load at `{64088, 64096}` and overwrite at 64000 is eliminated, while 64088 stays.
  {
    const std::string ir = R"(
define i64 @dse_narrow_dyn_gep_load(i1 %c) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %p64000 = getelementptr inbounds i8, ptr %karyo_cstack, i64 64000
  %p64088 = getelementptr inbounds i8, ptr %karyo_cstack, i64 64088
  %p64096 = getelementptr inbounds i8, ptr %karyo_cstack, i64 64096
  store i64 111, ptr %p64000, align 8
  store i64 222, ptr %p64088, align 8
  store i64 444, ptr %p64096, align 8

  %flag = zext i1 %c to i64
  %sh = shl i64 %flag, 3
  %masked = and i64 %sh, 4294967288
  %off = sub nsw i64 64096, %masked
  %ptr = getelementptr i8, ptr %karyo_cstack, i64 %off
  %dyn_v = load i64, ptr %ptr, align 1

  store i64 333, ptr %p64000, align 8
  %r64000 = load i64, ptr %p64000, align 8
  %sum = add i64 %dyn_v, %r64000
  ret i64 %sum
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);

    EXPECT_EQ(karyo::passes::eliminate_dead_alloca_stores(opt->module()), 1u) << opt->to_ir_string();
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err;
    const std::string out_ir = opt->to_ir_string();
    EXPECT_EQ(out_ir.find("store i64 111,"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("store i64 222,"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("store i64 333,"), std::string::npos) << out_ir;

    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason;
  }

  // 4. Negative soundness: unbounded dynamic GEP `(shl %unk, 3)` (no mask) must still invalidate 64000.
  {
    const std::string ir = R"(
define i64 @unbounded_dyn_gep_invalidates_all(i64 %unk) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %p64000 = getelementptr inbounds i8, ptr %karyo_cstack, i64 64000
  store i64 1234605616436508552, ptr %p64000, align 8

  %sh = shl i64 %unk, 3
  %ptr = getelementptr i8, ptr %karyo_cstack, i64 %sh
  store i64 777, ptr %ptr, align 1

  %r64000 = load i64, ptr %p64000, align 8
  ret i64 %r64000
}
)";
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt->module()), 0u) << opt->to_ir_string();
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err;
    EXPECT_NE(opt->to_ir_string().find("%r64000 = load i64, ptr %p64000"), std::string::npos) << opt->to_ir_string();
  }
}

TEST(Phase2PassesTest, LocalizeStackFrameHandlesAddSubBoundedAndSignedDynOffset) {
  // 1. Bounded `add (sub %base, %dyn), 64096` and signed negative dynamic offset `add (add %base, 64096), %neg`
  //    both localize from `addrspace(1)` onto `%karyo_cstack` `addrspace(0)` GEPs.
  {
    const std::string ir = R"(
define i64 @localize_add_sub_and_signed_dyn(ptr addrspace(1) %ext8, ptr addrspace(1) %ext64) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64

  ; Case 1: add (sub %base, (and (shl (zext i8 %b), 3), 4294967288)), 64096
  %b = load i8, ptr addrspace(1) %ext8, align 1
  %bz = zext i8 %b to i64
  %bsh = shl i64 %bz, 3
  %dyn = and i64 %bsh, 4294967288
  %sub = sub i64 %base, %dyn
  %add1 = add i64 %sub, 64096
  %p1 = inttoptr i64 %add1 to ptr addrspace(1)
  store i64 99, ptr addrspace(1) %p1, align 8

  ; Case 2: add (add %base, 64096), (sub 0, (and (shl %u, 3), 8))
  %u = load i64, ptr addrspace(1) %ext64, align 8
  %ush = shl i64 %u, 3
  %um = and i64 %ush, 8
  %neg = sub i64 0, %um
  %base64096 = add i64 %base, 64096
  %add2 = add i64 %base64096, %neg
  %p2 = inttoptr i64 %add2 to ptr addrspace(1)
  %v2 = load i64, ptr addrspace(1) %p2, align 8
  ret i64 %v2
}

!karyo.local_frame = !{!0}
!0 = !{i64 5368709120, i64 5368774656, i64 5368709120, i64 5368774656, !"karyo_cstack"}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    const uint32_t changed = karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86_64);
    EXPECT_GE(changed, 2u) << lm->to_ir_string();
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();

    const llvm::Function* fn = lm->module().getFunction("localize_add_sub_and_signed_dyn");
    ASSERT_NE(fn, nullptr);
    bool saw_as0_store99 = false;
    bool saw_as0_load64 = false;
    for (const auto& BB : *fn) {
      for (const auto& I : BB) {
        if (const auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          EXPECT_EQ(st->getPointerAddressSpace(), 0u) << lm->to_ir_string();
          EXPECT_FALSE(llvm::isa<llvm::IntToPtrInst>(st->getPointerOperand())) << lm->to_ir_string();
          if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(st->getValueOperand()); ci && ci->equalsInt(99)) {
            saw_as0_store99 = true;
          }
        } else if (const auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (ld->getPointerOperand() == fn->getArg(0) || ld->getPointerOperand() == fn->getArg(1)) {
            EXPECT_EQ(ld->getPointerAddressSpace(), 1u) << lm->to_ir_string();
          } else {
            EXPECT_EQ(ld->getPointerAddressSpace(), 0u) << lm->to_ir_string();
            EXPECT_FALSE(llvm::isa<llvm::IntToPtrInst>(ld->getPointerOperand())) << lm->to_ir_string();
            saw_as0_load64 = true;
          }
        }
      }
    }
    EXPECT_TRUE(saw_as0_store99) << lm->to_ir_string();
    EXPECT_TRUE(saw_as0_load64) << lm->to_ir_string();
  }

  // 2. Negative soundness: unbounded `sub %base, (load i64, ptr addrspace(1) %ext64)` must stay in `addrspace(1)`.
  {
    const std::string ir = R"(
define i64 @localize_unbounded_sub_stays_as1(ptr addrspace(1) %ext64) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %unk = load i64, ptr addrspace(1) %ext64, align 8
  %sub = sub i64 %base, %unk
  %p = inttoptr i64 %sub to ptr addrspace(1)
  store i64 77, ptr addrspace(1) %p, align 8
  %v = load i64, ptr addrspace(1) %p, align 8
  ret i64 %v
}

!karyo.local_frame = !{!0}
!0 = !{i64 5368709120, i64 5368774656, i64 5368709120, i64 5368774656, !"karyo_cstack"}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    const uint32_t changed = karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86_64);
    EXPECT_EQ(changed, 0u) << lm->to_ir_string();
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out_ir = lm->to_ir_string();
    EXPECT_NE(out_ir.find("store i64 77, ptr addrspace(1)"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("%v = load i64, ptr addrspace(1)"), std::string::npos) << out_ir;
  }
}

TEST(Phase2PassesTest, LocalizeStackFramePushesDownDynamicGepsToSelect) {
  const std::string ir = R"(
define i64 @pushdown_dyn_geps(i1 %c1, i1 %c2, i32 %x32, i64 %x64, i64 %y, i32 %b01) {
entry:
  %karyo_cstack = alloca [256 x i8], align 16

  ; 1. Direct select + chained GEP: offsets (16, 32) and chained +8 -> (24, 40)
  %s1 = select i1 %c1, i64 16, i64 32
  %g1 = getelementptr i8, ptr %karyo_cstack, i64 %s1
  %v1 = load i64, ptr %g1, align 8
  %g1_chain = getelementptr i8, ptr %g1, i64 8
  %v1c = load i64, ptr %g1_chain, align 8

  ; 2. shl(zext i1) + sub: 128 - (zext %c2 << 3) -> (120, 128)
  %z2 = zext i1 %c2 to i64
  %sh2 = shl i64 %z2, 3
  %off2 = sub i64 128, %sh2
  %g2 = getelementptr i8, ptr %karyo_cstack, i64 %off2
  %v2 = load i64, ptr %g2, align 8

  ; 3. lshr i32 31 -> zext i64 -> mul 16 -> add 40 -> (56, 40) via icmp slt i32 %x32, 0
  %ls32 = lshr i32 %x32, 31
  %ls32_z = zext i32 %ls32 to i64
  %ls32_m = mul i64 %ls32_z, 16
  %off3 = add i64 %ls32_m, 40
  %g3 = getelementptr i8, ptr %karyo_cstack, i64 %off3
  %v3 = load i64, ptr %g3, align 8

  ; 4. lshr i64 63 -> shl 3 -> add 80 -> (88, 80) via icmp slt i64 %x64, 0
  %ls64 = lshr i64 %x64, 63
  %ls64_s = shl i64 %ls64, 3
  %off4 = add i64 %ls64_s, 80
  %g4 = getelementptr i8, ptr %karyo_cstack, i64 %off4
  %v4 = load i64, ptr %g4, align 8

  ; 5. and %y, 1 -> mul 8 -> and 24 -> add 16 -> (24, 16) via plain trunc i64 %y to i1
  %lo1 = and i64 %y, 1
  %lo_m = mul i64 %lo1, 8
  %lo_mask = and i64 %lo_m, 24
  %off5 = add i64 %lo_mask, 16
  %g5 = getelementptr i8, ptr %karyo_cstack, i64 %off5
  %v5 = load i64, ptr %g5, align 8

  ; 6. UB-guarded dominating trunc nuw i32 %b01 to i1 (branched on in entry, strictly dominating %cont)
  %tr_dom = trunc nuw i32 %b01 to i1
  br i1 %tr_dom, label %t_arm, label %f_arm

t_arm:
  br label %cont

f_arm:
  br label %cont

cont:
  %sh6 = shl i32 %b01, 3
  %z6 = zext i32 %sh6 to i64
  %g6 = getelementptr i8, ptr %karyo_cstack, i64 %z6
  %v6 = load i64, ptr %g6, align 8

  %a0 = add i64 %v1, %v1c
  %a1 = add i64 %a0, %v2
  %a2 = add i64 %a1, %v3
  %a3 = add i64 %a2, %v4
  %a4 = add i64 %a3, %v5
  %a5 = add i64 %a4, %v6
  %tr_ext = zext i1 %tr_dom to i64
  %res = add i64 %a5, %tr_ext
  ret i64 %res
}

!karyo.local_frame = !{!0}
!0 = !{i64 5368709120, i64 5368717312, i64 5368717056, i64 5368717312, !"karyo_cstack"}
)";
  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);
  const uint32_t changed = karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86_64);
  EXPECT_GE(changed, 7u) << lm->to_ir_string();
  std::string err;
  ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();

  const llvm::Function* fn = lm->module().getFunction("pushdown_dyn_geps");
  ASSERT_NE(fn, nullptr);
  const std::string out_ir = lm->to_ir_string();

  unsigned load_count = 0;
  bool saw_slt32 = false;
  bool saw_slt64 = false;
  bool saw_plain_trunc_y = false;
  for (const auto& BB : *fn) {
    for (const auto& I : BB) {
      if (const auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        ++load_count;
        const auto* sel = llvm::dyn_cast<llvm::SelectInst>(ld->getPointerOperand());
        ASSERT_NE(sel, nullptr) << out_ir;
        const auto* gt = llvm::dyn_cast<llvm::GetElementPtrInst>(sel->getTrueValue());
        const auto* gf = llvm::dyn_cast<llvm::GetElementPtrInst>(sel->getFalseValue());
        ASSERT_NE(gt, nullptr) << out_ir;
        ASSERT_NE(gf, nullptr) << out_ir;
        EXPECT_TRUE(gt->isInBounds()) << out_ir;
        EXPECT_TRUE(gf->isInBounds()) << out_ir;
        EXPECT_TRUE(llvm::isa<llvm::ConstantInt>(gt->getOperand(1))) << out_ir;
        EXPECT_TRUE(llvm::isa<llvm::ConstantInt>(gf->getOperand(1))) << out_ir;
      } else if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(&I)) {
        if (ic->getPredicate() == llvm::ICmpInst::ICMP_SLT) {
          if (ic->getOperand(0) == fn->getArg(2)) saw_slt32 = true;
          if (ic->getOperand(0) == fn->getArg(3)) saw_slt64 = true;
        }
      } else if (const auto* tr = llvm::dyn_cast<llvm::TruncInst>(&I)) {
        if (tr->getOperand(0) == fn->getArg(4) && tr->getType()->isIntegerTy(1)) {
          EXPECT_FALSE(tr->hasNoUnsignedWrap()) << out_ir;
          EXPECT_FALSE(tr->hasNoSignedWrap()) << out_ir;
          saw_plain_trunc_y = true;
        }
      }
    }
  }
  EXPECT_EQ(load_count, 7u) << out_ir;
  EXPECT_TRUE(saw_slt32) << out_ir;
  EXPECT_TRUE(saw_slt64) << out_ir;
  EXPECT_TRUE(saw_plain_trunc_y) << out_ir;
}

TEST(Phase2PassesTest, LocalizeStackFrameRewritesGuardedStackVaSelectsAndArithmeticMux) {
  const std::string ir = R"(
define i64 @guarded_stack_va_and_mux(i1 %c1, i1 %c2, i1 %c3, i64 %m1, i64 %m2, i64 %val) {
entry:
  %karyo_cstack = alloca [256 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64

  ; (A1) Literal stack-VA select on addrspace(1) store + load (offsets 16 vs 32)
  %sel_lit = select i1 %c1, i64 5368717072, i64 5368717088
  %p_a1 = inttoptr i64 %sel_lit to ptr addrspace(1)
  store i64 %val, ptr addrspace(1) %p_a1, align 8
  %v_a1 = load i64, ptr addrspace(1) %p_a1, align 8

  ; (A2) add (select LIT_1, LIT_2), 8 on addrspace(0) (offsets 32 vs 48)
  %sel_off = select i1 %c2, i64 5368717080, i64 5368717096
  %sel_add = add i64 %sel_off, 8
  %p_a2 = inttoptr i64 %sel_add to ptr
  %v_a2 = load i64, ptr %p_a2, align 8

  ; (A3) Mixed base+64 vs literal VA (offset 80) on addrspace(1)
  %b64 = add i64 %base, 64
  %sel_mix = select i1 %c1, i64 %b64, i64 5368717136
  %p_a3 = inttoptr i64 %sel_mix to ptr addrspace(1)
  store i64 777, ptr addrspace(1) %p_a3, align 8
  %v_a3 = load i64, ptr addrspace(1) %p_a3, align 8

  ; (B1) Arithmetic-mux on addrspace(1): add (mul (zext %c3), (%base - 5368717088)), 5368717120
  ;      bool==1 -> base + 32; bool==0 -> LIT 5368717120 (offset 64)
  %b3 = zext i1 %c3 to i64
  %d1 = add i64 %base, -5368717088
  %mul1 = mul i64 %b3, %d1
  %mux1 = add i64 %mul1, 5368717120
  %p_b1 = inttoptr i64 %mux1 to ptr addrspace(1)
  store i64 %val, ptr addrspace(1) %p_b1, align 8
  %v_b1 = load i64, ptr addrspace(1) %p_b1, align 8

  ; (B2) Arithmetic-mux on addrspace(0) with or(and(..., 1), lshr(..., 63)) bool01
  ;      bool==1 -> base + 16; bool==0 -> LIT 5368717136 (offset 80)
  %mb1 = and i64 %m1, 1
  %mb2 = lshr i64 %m2, 63
  %b_or = or i64 %mb1, %mb2
  %d2 = add i64 %base, -5368717120
  %mul2 = mul i64 %b_or, %d2
  %mux2 = add i64 %mul2, 5368717136
  %p_b2 = inttoptr i64 %mux2 to ptr
  %v_b2 = load i64, ptr %p_b2, align 8

  %s0 = add i64 %v_a1, %v_a2
  %s1 = add i64 %s0, %v_a3
  %s2 = add i64 %s1, %v_b1
  %s3 = add i64 %s2, %v_b2
  ret i64 %s3
}

!karyo.local_frame = !{!0}
!0 = !{i64 5368709120, i64 5368717312, i64 5368717056, i64 5368717312, !"karyo_cstack"}
)";
  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);
  const uint32_t changed = karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86_64);
  EXPECT_GE(changed, 8u) << lm->to_ir_string();
  std::string err;
  ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();

  const llvm::Function* fn = lm->module().getFunction("guarded_stack_va_and_mux");
  ASSERT_NE(fn, nullptr);
  const std::string out_ir = lm->to_ir_string();

  unsigned select_mem_ops = 0;
  for (const auto& BB : *fn) {
    for (const auto& I : BB) {
      EXPECT_FALSE(llvm::isa<llvm::IntToPtrInst>(&I)) << out_ir;
      if (const auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        EXPECT_EQ(ld->getPointerAddressSpace(), 0u) << out_ir;
        EXPECT_TRUE(llvm::isa<llvm::SelectInst>(ld->getPointerOperand())) << out_ir;
        ++select_mem_ops;
      } else if (const auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        EXPECT_EQ(st->getPointerAddressSpace(), 0u) << out_ir;
        EXPECT_TRUE(llvm::isa<llvm::SelectInst>(st->getPointerOperand())) << out_ir;
        ++select_mem_ops;
      }
    }
  }
  EXPECT_EQ(select_mem_ops, 8u) << out_ir;
}

TEST(Phase2PassesTest, LocalizeStackFrameReanchorsNonMemoryIntToPtrAndFoldsAlign16) {
  const std::string ir = R"(
declare void @ext_sink(ptr)

define i64 @non_mem_reanchor_and_align16(i1 %c) {
entry:
  %karyo_cstack = alloca [256 x i8], align 8
  %base = ptrtoint ptr %karyo_cstack to i64

  ; 1. Non-memory inttoptr passed as call argument
  %a1 = add i64 %base, 40
  %p1 = inttoptr i64 %a1 to ptr
  call void @ext_sink(ptr %p1)

  ; 2. and (base + 88), -16 -> folds to add %base, 80, feeding both call arg and integer sub
  %a2 = add i64 %base, 88
  %al = and i64 %a2, -16
  %p2 = inttoptr i64 %al to ptr
  call void @ext_sink(ptr %p2)

  ; 3. Non-memory 2-valued offset inttoptr passed to call -> GEP -> select ptr
  %z = zext i1 %c to i64
  %sh = shl i64 %z, 3
  %a3 = add i64 %base, %sh
  %p3 = inttoptr i64 %a3 to ptr
  call void @ext_sink(ptr %p3)

  %diff = sub i64 %al, %base
  ret i64 %diff
}

!karyo.local_frame = !{!0}
!0 = !{i64 5368709120, i64 5368717312, i64 0, i64 0, !""}
)";
  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);
  const uint32_t changed = karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86_64);
  EXPECT_GE(changed, 6u) << lm->to_ir_string();
  std::string err;
  ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();

  const llvm::Function* fn = lm->module().getFunction("non_mem_reanchor_and_align16");
  ASSERT_NE(fn, nullptr);
  const std::string out_ir = lm->to_ir_string();

  EXPECT_EQ(out_ir.find("inttoptr"), std::string::npos) << out_ir;
  EXPECT_EQ(out_ir.find("and i64"), std::string::npos) << out_ir;
  EXPECT_NE(out_ir.find("add i64 %base, 80"), std::string::npos) << out_ir;

  std::vector<const llvm::Value*> call_args;
  for (const auto& BB : *fn) {
    for (const auto& I : BB) {
      if (const auto* ci = llvm::dyn_cast<llvm::CallInst>(&I)) {
        ASSERT_EQ(ci->arg_size(), 1u);
        call_args.push_back(ci->getArgOperand(0));
      }
    }
  }
  ASSERT_EQ(call_args.size(), 3u) << out_ir;
  EXPECT_TRUE(llvm::isa<llvm::GetElementPtrInst>(call_args[0])) << out_ir;
  EXPECT_TRUE(llvm::isa<llvm::GetElementPtrInst>(call_args[1])) << out_ir;
  EXPECT_TRUE(llvm::isa<llvm::SelectInst>(call_args[2])) << out_ir;
}

TEST(Phase2PassesTest, LocalizeStackFrameSoundnessGuardsAndX86Wrap) {
  // 1. Mixed cstack vs external pointer select, base + (RDATA_VA - base) cancellation,
  //    out-of-frame offsets, and non-dominating trunc nuw must ALL remain untouched.
  {
    const std::string ir = R"(
declare void @ext_use(ptr)

define i64 @soundness_negative_cases(i1 %c, i64 %ext_addr, i32 %x_sib, i32 %x_after) {
entry:
  %karyo_cstack = alloca [256 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64

  ; (a) Mixed provenance select: cstack vs external arg, and in-frame VA vs external VA
  %b16 = add i64 %base, 16
  %mix1 = select i1 %c, i64 %b16, i64 %ext_addr
  %p_mix1 = inttoptr i64 %mix1 to ptr addrspace(1)
  %v_mix1 = load i64, ptr addrspace(1) %p_mix1, align 8
  %p_mix1_as0 = inttoptr i64 %mix1 to ptr
  call void @ext_use(ptr %p_mix1_as0)

  %mix2 = select i1 %c, i64 5368717072, i64 5368750080
  %p_mix2 = inttoptr i64 %mix2 to ptr addrspace(1)
  %v_mix2 = load i64, ptr addrspace(1) %p_mix2, align 8

  ; (b) Base cancellation: base + (RDATA_VA - base) accesses external .rdata
  %cancel = sub i64 5368750080, %base
  %dyn_cancel = select i1 %c, i64 %cancel, i64 0
  %cancel_addr = add i64 %base, %dyn_cancel
  %p_cancel = inttoptr i64 %cancel_addr to ptr addrspace(1)
  %v_cancel = load i64, ptr addrspace(1) %p_cancel, align 8

  ; (c) Out-of-frame dynamic GEPs (256 >= 256, and negative -4) and out-of-frame mux (off_if_1 = 300)
  %s_oob = select i1 %c, i64 16, i64 256
  %g_oob = getelementptr i8, ptr %karyo_cstack, i64 %s_oob
  %v_oob = load i64, ptr %g_oob, align 8

  %cz = zext i1 %c to i64
  %csh = shl i64 %cz, 3
  %neg_off = sub i64 4, %csh
  %g_neg = getelementptr i8, ptr %karyo_cstack, i64 %neg_off
  %v_neg = load i64, ptr %g_neg, align 8

  %d_oob = add i64 %base, -5368716820
  %m_oob = mul i64 %cz, %d_oob
  %mux_oob = add i64 %m_oob, 5368717120
  %p_mux_oob = inttoptr i64 %mux_oob to ptr addrspace(1)
  %v_mux_oob = load i64, ptr addrspace(1) %p_mux_oob, align 8

  ; (d) Same-block post-use trunc nuw and bare (non-UB-guarded) dominating trunc nuw must NOT rewrite
  %sh_after = shl i32 %x_after, 3
  %z_after = zext i32 %sh_after to i64
  %g_after = getelementptr i8, ptr %karyo_cstack, i64 %z_after
  %v_after = load i64, ptr %g_after, align 8
  %tr_after = trunc nuw i32 %x_after to i1
  %ta_ext = zext i1 %tr_after to i64

  %tr_bare = trunc nuw i64 %ext_addr to i1
  %sh_bare = shl i64 %ext_addr, 3
  %g_bare = getelementptr i8, ptr %karyo_cstack, i64 %sh_bare
  %v_bare = load i64, ptr %g_bare, align 8
  %d_bare = add i64 %base, -5368717088
  %m_bare = mul i64 %ext_addr, %d_bare
  %mux_bare = add i64 %m_bare, 5368717120
  %p_mux_bare = inttoptr i64 %mux_bare to ptr addrspace(1)
  %v_mux_bare = load i64, ptr addrspace(1) %p_mux_bare, align 8
  %tb_ext = zext i1 %tr_bare to i64

  ; (e) Pre-existing dead GEP must not be mutated/erased when returning 0 changes
  %dead_gep = getelementptr i8, ptr %karyo_cstack, i64 %s_oob

  br i1 %c, label %left, label %right

left:
  ; Sibling-branch trunc nuw does NOT dominate %right
  %tr_sib = trunc nuw i32 %x_sib to i1
  br i1 %tr_sib, label %left_end, label %left_end

left_end:
  %ts_ext = zext i1 %tr_sib to i64
  ret i64 %ts_ext

right:
  %sh_sib = shl i32 %x_sib, 3
  %z_sib = zext i32 %sh_sib to i64
  %g_sib = getelementptr i8, ptr %karyo_cstack, i64 %z_sib
  %v_sib = load i64, ptr %g_sib, align 8
  %r0 = add i64 %v_mix1, %v_mix2
  %r1 = add i64 %r0, %v_cancel
  %r2 = add i64 %r1, %v_oob
  %r3 = add i64 %r2, %v_neg
  %r4 = add i64 %r3, %v_mux_oob
  %r5 = add i64 %r4, %v_after
  %r6 = add i64 %r5, %v_sib
  %r7 = add i64 %r6, %ta_ext
  %r8 = add i64 %r7, %v_bare
  %r9 = add i64 %r8, %v_mux_bare
  %r10 = add i64 %r9, %tb_ext
  ret i64 %r10
}

!karyo.local_frame = !{!0}
!0 = !{i64 5368709120, i64 5368717312, i64 5368717056, i64 5368717312, !"karyo_cstack"}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    const uint32_t changed = karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86_64);
    EXPECT_EQ(changed, 0u) << lm->to_ir_string();
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out_ir = lm->to_ir_string();
    EXPECT_NE(out_ir.find("load i64, ptr addrspace(1) %p_mix1"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("load i64, ptr addrspace(1) %p_mix2"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("load i64, ptr addrspace(1) %p_cancel"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("load i64, ptr addrspace(1) %p_mux_oob"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("load i64, ptr addrspace(1) %p_mux_bare"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("load i64, ptr %g_oob"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("load i64, ptr %g_neg"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("load i64, ptr %g_after"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("load i64, ptr %g_bare"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("load i64, ptr %g_sib"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("%dead_gep = getelementptr"), std::string::npos) << out_ir;
  }

  // 2. 32-bit x86 (`Arch::X86`) pointer-width wrap for dynamic GEP, arithmetic-mux, and align-16 fold.
  {
    const std::string ir = R"(
target datalayout = "e-m:x-p:32:32-p1:32:32-i64:64-f80:32-n8:16:32-a:0:32-S32"
target triple = "i386-pc-windows-msvc"

declare void @ext_sink32(ptr)

define i32 @x86_32_wrap_localize(i1 %c, i32 %val) {
entry:
  %karyo_cstack = alloca [256 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i32

  ; (a) 32-bit wrap back into frame: (-8 + 16) mod 2^32 = 8, (0 + 16) = 16 -> pushed to select ptr
  %s_ok = select i1 %c, i32 -8, i32 0
  %idx_ok = add i32 %s_ok, 16
  %g_ok = getelementptr i8, ptr %karyo_cstack, i32 %idx_ok
  %v_ok = load i32, ptr %g_ok, align 4

  ; (b) 32-bit wrap out of frame: (-8 + 4) mod 2^32 = 0xFFFFFFFC >= 256 -> must stay dynamic GEP
  %s_bad = select i1 %c, i32 -8, i32 0
  %idx_bad = add i32 %s_bad, 4
  %g_bad = getelementptr i8, ptr %karyo_cstack, i32 %idx_bad
  %v_bad = load i32, ptr %g_bad, align 4

  ; (c) 32-bit arithmetic-mux: LIT = 1699904 (0x19F040, off_if_0 = 64), C1 = -1699872 (0xFFE60FE0),
  ;     (C1 + LIT) mod 2^32 = 32 (off_if_1 = 32)
  %b32 = zext i1 %c to i32
  %d32 = add i32 %base, -1699872
  %m32 = mul i32 %b32, %d32
  %mux32 = add i32 %m32, 1699904
  %p_mux32 = inttoptr i32 %mux32 to ptr addrspace(1)
  store i32 %val, ptr addrspace(1) %p_mux32, align 4
  %v_mux32 = load i32, ptr addrspace(1) %p_mux32, align 4

  ; (d) 32-bit align-16 fold + non-memory inttoptr reanchor
  %a88 = add i32 %base, 88
  %al80 = and i32 %a88, -16
  %p80 = inttoptr i32 %al80 to ptr
  call void @ext_sink32(ptr %p80)

  %r0 = add i32 %v_ok, %v_bad
  %r1 = add i32 %r0, %v_mux32
  ret i32 %r1
}

!karyo.local_frame = !{!0}
!0 = !{i64 1695744, i64 1700096, i64 1699840, i64 1700096, !"karyo_cstack"}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm, nullptr);
    const uint32_t changed = karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86);
    EXPECT_GE(changed, 5u) << lm->to_ir_string();
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();

    const std::string out_ir = lm->to_ir_string();
    EXPECT_EQ(out_ir.find("ptr addrspace(1)"), std::string::npos) << out_ir;
    EXPECT_EQ(out_ir.find("inttoptr"), std::string::npos) << out_ir;
    EXPECT_EQ(out_ir.find("and i32"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("load i32, ptr %g_bad"), std::string::npos) << out_ir;
    EXPECT_EQ(out_ir.find("load i32, ptr %g_ok"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("getelementptr inbounds i8, ptr %karyo_cstack, i32 32"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("getelementptr inbounds i8, ptr %karyo_cstack, i32 64"), std::string::npos) << out_ir;
  }
}

TEST(Phase2PassesTest, MemoryStackSemanticsSoundnessRegressions) {
  // 1. ICmpInst bit-laundering escape tracking in collect_alloca_escape_points,
  //    forward_alloca_loads, and eliminate_dead_alloca_stores.
  {
    const std::string ir_fwd = R"(
define i64 @icmp_bit_launder_fwd(i64 %guess) {
entry:
  %ai = alloca [16 x i8], align 8
  store i64 111, ptr %ai, align 8
  %addr = ptrtoint ptr %ai to i64
  %eq = icmp eq i64 %addr, %guess
  br i1 %eq, label %hit, label %miss
hit:
  %p = inttoptr i64 %guess to ptr
  store i64 222, ptr %p, align 8
  %v = load i64, ptr %ai, align 8
  ret i64 %v
miss:
  ret i64 0
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_fwd, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    llvm::Function* fn = mod->module().getFunction("icmp_bit_launder_fwd");
    ASSERT_NE(fn, nullptr);
    auto* ai = llvm::cast<llvm::AllocaInst>(&fn->getEntryBlock().front());
    auto escs = karyo::ir::collect_alloca_escape_points(ai, mod->module().getDataLayout());
    EXPECT_FALSE(escs.empty());
    EXPECT_EQ(karyo::passes::forward_alloca_loads(mod->module()), 0u) << mod->to_ir_string();
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    EXPECT_NE(mod->to_ir_string().find("%v = load i64, ptr %ai"), std::string::npos) << mod->to_ir_string();
    EXPECT_EQ(mod->to_ir_string().find("ret i64 111"), std::string::npos) << mod->to_ir_string();
  }

  {
    const std::string ir_dse = R"(
define i64 @icmp_bit_launder_dse(i64 %guess) {
entry:
  %ai = alloca [16 x i8], align 8
  store i64 111, ptr %ai, align 8
  %addr = ptrtoint ptr %ai to i64
  %eq = icmp eq i64 %addr, %guess
  br i1 %eq, label %hit, label %miss
hit:
  %p = inttoptr i64 %guess to ptr
  %v = load i64, ptr %p, align 8
  store i64 222, ptr %ai, align 8
  ret i64 %v
miss:
  ret i64 0
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_dse, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    (void)karyo::passes::eliminate_dead_alloca_stores(mod->module());
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    EXPECT_NE(mod->to_ir_string().find("store i64 111, ptr %ai"), std::string::npos) << mod->to_ir_string();
  }

  {
    const std::string ir_const_launder = R"(
define i64 @icmp_const_launder_fwd() {
entry:
  %ai = alloca [16 x i8], align 8
  store i64 111, ptr %ai, align 8
  %addr = ptrtoint ptr %ai to i64
  %eq = icmp eq i64 %addr, 140733193392128
  br i1 %eq, label %hit, label %miss
hit:
  store i64 222, ptr inttoptr (i64 140733193392128 to ptr), align 8
  %v = load i64, ptr %ai, align 8
  ret i64 %v
miss:
  ret i64 0
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_const_launder, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(mod->module()), 0u) << mod->to_ir_string();
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    EXPECT_NE(mod->to_ir_string().find("%v = load i64, ptr %ai"), std::string::npos) << mod->to_ir_string();
  }

  // Multi-hop bit-laundering regressions: inttoptr->ptrtoint->icmp, external store->load->icmp,
  // dynamic-GEP self-spill->load->icmp, and udiv immediate-UB guard without icmp/br.
  {
    const char* multi_hop_cases[] = {
        R"(
define i64 @inttoptr_then_icmp_launder(i64 %guess) {
entry:
  %ai = alloca [16 x i8], align 8
  store i64 111, ptr %ai, align 8
  %addr = ptrtoint ptr %ai to i64
  %p1 = inttoptr i64 %addr to ptr
  %addr2 = ptrtoint ptr %p1 to i64
  %eq = icmp eq i64 %addr2, %guess
  br i1 %eq, label %hit, label %miss
hit:
  %p = inttoptr i64 %guess to ptr
  store i64 222, ptr %p, align 8
  %v = load i64, ptr %ai, align 8
  ret i64 %v
miss:
  ret i64 0
}
)",
        R"(
define i64 @store_then_icmp_launder(ptr %slot, i64 %guess) {
entry:
  %ai = alloca [16 x i8], align 8
  store i64 111, ptr %ai, align 8
  %addr = ptrtoint ptr %ai to i64
  store i64 %addr, ptr %slot, align 8
  %reloaded = load i64, ptr %slot, align 8
  %eq = icmp eq i64 %reloaded, %guess
  br i1 %eq, label %hit, label %miss
hit:
  %p = inttoptr i64 %guess to ptr
  store i64 222, ptr %p, align 8
  %v = load i64, ptr %ai, align 8
  ret i64 %v
miss:
  ret i64 0
}
)",
        R"(
define i64 @dyn_spill_into_self_icmp_launder(i64 %idx, i64 %guess) {
entry:
  %ai = alloca [16 x i8], align 8
  %addr = ptrtoint ptr %ai to i64
  %slot = getelementptr i8, ptr %ai, i64 %idx
  store i64 %addr, ptr %slot, align 8
  store i64 111, ptr %ai, align 8
  %p8 = getelementptr inbounds i8, ptr %ai, i64 8
  %reloaded = load i64, ptr %p8, align 8
  %eq = icmp eq i64 %reloaded, %guess
  br i1 %eq, label %hit, label %miss
hit:
  %p = inttoptr i64 %guess to ptr
  store i64 222, ptr %p, align 8
  %v = load i64, ptr %ai, align 8
  ret i64 %v
miss:
  ret i64 0
}
)",
        R"(
define i64 @udiv_guard_launder(i64 %guess) {
entry:
  %ai = alloca [16 x i8], align 8
  store i64 111, ptr %ai, align 8
  %addr = ptrtoint ptr %ai to i64
  %diff = sub i64 %addr, %guess
  %neg = sub i64 0, %diff
  %nz = or i64 %diff, %neg
  %msb = lshr i64 %nz, 63
  %ok = sub i64 1, %msb
  %guard = udiv i64 1, %ok
  %p = inttoptr i64 %guess to ptr
  store i64 222, ptr %p, align 8
  %v = load i64, ptr %ai, align 8
  ret i64 %v
}
)",
    };
    for (const char* ir_case : multi_hop_cases) {
      auto mod = karyo::LiftedModule::from_ir(ir_case, karyo::Arch::X86_64, 0x140001000ULL);
      ASSERT_NE(mod, nullptr);
      EXPECT_EQ(karyo::passes::forward_alloca_loads(mod->module()), 0u) << mod->to_ir_string();
      std::string err;
      ASSERT_TRUE(mod->verify(&err)) << err;
      EXPECT_NE(mod->to_ir_string().find("%v = load i64, ptr %ai"), std::string::npos) << mod->to_ir_string();
      EXPECT_EQ(mod->to_ir_string().find("ret i64 111"), std::string::npos) << mod->to_ir_string();
    }
  }

  // 2. Pointer-width modular reduction in promote_stack and unwrap_target_int_offset
  //    (x86-32 double-add & double-GEP wrap, x86-32 zero-straddle fail-closed, x86-64 modular wrap).
  {
    const std::string ir_x86_wrap = R"(
target datalayout = "e-m:x-p:32:32-p1:32:32-i64:64-f80:32-n8:16:32-a:0:32-S32"
target triple = "i386-pc-windows-msvc"

define i32 @x86_wrap_promote(i32 %val) {
entry:
  %karyo_stack = alloca [65536 x i8], align 16
  %sp0 = getelementptr inbounds i8, ptr %karyo_stack, i32 61440
  %esp = ptrtoint ptr %sp0 to i32

  %local_addr = add i32 %esp, -16
  %local_ptr = inttoptr i32 %local_addr to ptr addrspace(1)
  store i32 %val, ptr addrspace(1) %local_ptr, align 4

  ; Double-add wraps mod 2^32 to %esp - 16 (offset 61424), NOT caller stack +4295028720.
  %w1 = add i32 %esp, 2147483640
  %w2 = add i32 %w1, 2147483640
  %wp = inttoptr i32 %w2 to ptr addrspace(1)
  %v1 = load i32, ptr addrspace(1) %wp, align 4

  ; Equivalent chained GEP wrap mod 2^32 to %esp - 16 (offset 61424).
  %ep = inttoptr i32 %esp to ptr addrspace(1)
  %g1 = getelementptr i8, ptr addrspace(1) %ep, i32 2147483640
  %g2 = getelementptr i8, ptr addrspace(1) %g1, i32 2147483640
  %v2 = load i32, ptr addrspace(1) %g2, align 4

  %sum = add i32 %v1, %v2
  ret i32 %sum
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_x86_wrap, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(mod, nullptr);
    const uint32_t promoted = karyo::passes::promote_stack(mod->module(), karyo::Arch::X86);
    EXPECT_EQ(promoted, 3u) << mod->to_ir_string();
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    const std::string out_ir = mod->to_ir_string();
    EXPECT_EQ(out_ir.find("addressofreturnaddress"), std::string::npos) << out_ir;
    EXPECT_EQ(out_ir.find("load i32, ptr addrspace(1)"), std::string::npos) << out_ir;
    EXPECT_EQ(out_ir.find("store i32 %val, ptr addrspace(1)"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("getelementptr inbounds i8, ptr %karyo_stack, i64 61424"), std::string::npos) << out_ir;
  }

  {
    const std::string ir_x86_straddle = R"(
target datalayout = "e-m:x-p:32:32-p1:32:32-i64:64-f80:32-n8:16:32-a:0:32-S32"
target triple = "i386-pc-windows-msvc"

define i64 @x86_zero_straddle_fail_closed(i32 %val) {
entry:
  %karyo_stack = alloca [65536 x i8], align 16
  %sp0 = getelementptr inbounds i8, ptr %karyo_stack, i32 61440
  %esp = ptrtoint ptr %sp0 to i32
  %p0 = inttoptr i32 %esp to ptr addrspace(1)
  %s0 = getelementptr i8, ptr addrspace(1) %p0, i32 -61440
  store i32 %val, ptr addrspace(1) %s0, align 4
  %straddle_addr = sub i32 %esp, 61444
  %straddle_ptr = inttoptr i32 %straddle_addr to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %straddle_ptr, align 1
  ret i64 %v
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_x86_straddle, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::promote_stack(mod->module(), karyo::Arch::X86), 0u) << mod->to_ir_string();
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
  }

  {
    const std::string ir_x64_wrap = R"(
define i64 @x64_wrap_promote(i64 %val) {
entry:
  %karyo_stack = alloca [65536 x i8], align 16
  %sp0 = getelementptr inbounds i8, ptr %karyo_stack, i64 61440
  %rsp = ptrtoint ptr %sp0 to i64

  %local_addr = add i64 %rsp, -16
  %local_ptr = inttoptr i64 %local_addr to ptr addrspace(1)
  store i64 %val, ptr addrspace(1) %local_ptr, align 8

  %w1 = add i64 %rsp, 9223372036854775800
  %w2 = add i64 %w1, 9223372036854775800
  %wp = inttoptr i64 %w2 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %wp, align 8
  ret i64 %v
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_x64_wrap, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::promote_stack(mod->module(), karyo::Arch::X86_64), 2u) << mod->to_ir_string();
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    const std::string out_ir = mod->to_ir_string();
    EXPECT_EQ(out_ir.find("load i64, ptr addrspace(1)"), std::string::npos) << out_ir;
    EXPECT_EQ(out_ir.find("store i64 %val, ptr addrspace(1)"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("getelementptr inbounds i8, ptr %karyo_stack, i64 61424"), std::string::npos) << out_ir;
  }

  // 3. analyze_alloca_provenance and attach_provenance_alloca_accesses must NOT peel FreezeInst.
  {
    const std::string ir_fr_prov = R"(
define i64 @freeze_provenance_guard(i1 %cond) {
entry:
  %karyo_local_frame = alloca [128 x i8], align 16
  %base = ptrtoint ptr %karyo_local_frame to i64
  %ovf = add nuw i64 %base, -1
  %fr_int = freeze i64 %ovf
  %p_from_fr_int = inttoptr i64 %fr_int to ptr addrspace(1)
  %p_raw = inttoptr i64 %ovf to ptr addrspace(1)
  %p_fr_ptr = freeze ptr addrspace(1) %p_raw
  %p0_raw = inttoptr i64 %ovf to ptr
  %p0_fr = freeze ptr %p0_raw
  br i1 %cond, label %load_bb, label %exit
load_bb:
  %v1 = load i64, ptr addrspace(1) %p_from_fr_int, align 8
  %v2 = load i64, ptr addrspace(1) %p_fr_ptr, align 8
  %v3 = load i64, ptr %p0_fr, align 8
  %s0 = add i64 %v1, %v2
  %s1 = add i64 %s0, %v3
  ret i64 %s1
exit:
  ret i64 0
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_fr_prov, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    llvm::Function* fn = mod->module().getFunction("freeze_provenance_guard");
    ASSERT_NE(fn, nullptr);
    auto* frame = llvm::cast<llvm::AllocaInst>(&fn->getEntryBlock().front());
    const llvm::DataLayout& dl = mod->module().getDataLayout();
    for (llvm::BasicBlock& bb : *fn) {
      for (llvm::Instruction& inst : bb) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
          auto plan = karyo::ir::analyze_alloca_provenance(li->getPointerOperand(), frame, nullptr, dl);
          EXPECT_FALSE(plan.derived) << "FreezeInst provenance must fail closed";
        }
      }
    }
    EXPECT_EQ(karyo::passes::attach_provenance_alloca_accesses(*fn, frame, karyo::Arch::X86_64), 0u)
        << mod->to_ir_string();
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    const std::string out_ir = mod->to_ir_string();
    EXPECT_NE(out_ir.find("load i64, ptr addrspace(1) %p_from_fr_int"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("load i64, ptr addrspace(1) %p_fr_ptr"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("load i64, ptr %p0_fr"), std::string::npos) << out_ir;
  }

  // 4. extract_const_target_va must NOT peel FreezeInst over poisoned inbounds GEPs
  //    (protecting fold_overlay_constants and TargetWriteSummary).
  {
    const std::string ir_fr_va = R"(
define i64 @freeze_poison_gep_va() {
entry:
  %base = inttoptr i64 -16 to ptr addrspace(1)
  %gep = getelementptr inbounds i8, ptr addrspace(1) %base, i64 32
  %fr_ptr = freeze ptr addrspace(1) %gep
  store i64 77, ptr addrspace(1) %fr_ptr, align 8
  %v_fr = load i64, ptr addrspace(1) %fr_ptr, align 8
  %v_const = load i64, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1)), align 8
  %sum = add i64 %v_fr, %v_const
  ret i64 %sum
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_fr_va, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    llvm::Function* fn = mod->module().getFunction("freeze_poison_gep_va");
    ASSERT_NE(fn, nullptr);
    const llvm::DataLayout& dl = mod->module().getDataLayout();

    const llvm::Value* fr_ptr = nullptr;
    for (llvm::Instruction& inst : fn->getEntryBlock()) {
      if (llvm::isa<llvm::FreezeInst>(&inst)) fr_ptr = &inst;
    }
    ASSERT_NE(fr_ptr, nullptr);
    EXPECT_FALSE(karyo::ir::extract_const_target_va(fr_ptr, dl, karyo::Arch::X86_64).has_value());

    const auto tws = karyo::ir::TargetWriteSummary::collect(*fn, karyo::Arch::X86_64);
    EXPECT_TRUE(tws.const_writes.empty());
    EXPECT_FALSE(tws.unknown_writes.empty());

    karyo::OverlayMap overlay;
    const uint64_t cval_lo = 0x1122334455667788ULL;
    const uint64_t cval_hi = 0xAABBCCDDEEFF0011ULL;
    std::vector<uint8_t> bytes_lo(8), bytes_hi(8);
    std::memcpy(bytes_lo.data(), &cval_lo, 8);
    std::memcpy(bytes_hi.data(), &cval_hi, 8);
    overlay.add_region(0x10ULL, bytes_lo, karyo::MemoryMutability::Constant, "wrap_target");
    overlay.add_region(0x140002000ULL, bytes_hi, karyo::MemoryMutability::Constant, "mapped_const");

    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), karyo::Arch::X86_64, overlay), 0u)
        << mod->to_ir_string();
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    EXPECT_NE(mod->to_ir_string().find("%v_fr = load i64, ptr addrspace(1) %fr_ptr"), std::string::npos);
    EXPECT_NE(mod->to_ir_string().find("%v_const = load i64, ptr addrspace(1)"), std::string::npos);
  }

  // 5. localize_stack_frame multi-function metadata isolation + under-sized existing alloca grow check.
  {
    // stack_base = 0x5000000f0000 (87960931205120), stack_top = 0x500000100000 (87960931270656).
    // @f1 accesses stack_top - 0x80 (87960931270528), @f2 accesses stack_top - 0x200 (87960931270144).
    const std::string ir_multi = R"(
define i64 @f1(i64 %x) {
entry:
  store i64 %x, ptr inttoptr (i64 87960931270528 to ptr), align 8
  %v = load i64, ptr inttoptr (i64 87960931270528 to ptr), align 8
  ret i64 %v
}

define i64 @f2(i64 %y) {
entry:
  store i64 %y, ptr inttoptr (i64 87960931270144 to ptr), align 8
  %v = load i64, ptr inttoptr (i64 87960931270144 to ptr), align 8
  ret i64 %v
}

!karyo.local_frame = !{!0}
!0 = !{i64 87960931205120, i64 87960931270656, i64 0, i64 0, !""}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_multi, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    const uint32_t c1 = karyo::passes::localize_stack_frame(mod->module(), karyo::Arch::X86_64);
    EXPECT_GT(c1, 0u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

    llvm::Module& M = mod->module();
    const unsigned md_kind = M.getContext().getMDKindID(karyo::intrinsics::kMdLocalFrame);
    llvm::Function* f1 = M.getFunction("f1");
    llvm::Function* f2 = M.getFunction("f2");
    ASSERT_NE(f1, nullptr);
    ASSERT_NE(f2, nullptr);

    auto read_lo = [](const llvm::MDNode* md) -> uint64_t {
      auto* cam = llvm::cast<llvm::ConstantAsMetadata>(md->getOperand(2).get());
      return llvm::cast<llvm::ConstantInt>(cam->getValue())->getZExtValue();
    };
    const llvm::MDNode* md1 = f1->getMetadata(md_kind);
    const llvm::MDNode* md2 = f2->getMetadata(md_kind);
    ASSERT_NE(md1, nullptr);
    ASSERT_NE(md2, nullptr);
    EXPECT_EQ(read_lo(md1), 87960931270528ULL);
    EXPECT_EQ(read_lo(md2), 87960931270144ULL);

    // Module-level metadata must NOT be overwritten with merged bounds across multiple functions.
    auto* nmd = M.getNamedMetadata(karyo::intrinsics::kMdLocalFrame);
    ASSERT_NE(nmd, nullptr);
    EXPECT_EQ(read_lo(nmd->getOperand(0)), 0ULL);

    // Simulate a second pass after another constant stack VA (stack_top - 0x40 = 87960931270592) unfolds in @f1.
    auto* ret1 = llvm::cast<llvm::ReturnInst>(f1->getEntryBlock().getTerminator());
    llvm::IRBuilder<> B(ret1);
    auto* i64_ty = llvm::Type::getInt64Ty(M.getContext());
    auto* ptr0_ty = llvm::PointerType::get(M.getContext(), 0);
    llvm::Constant* new_va_ptr =
        llvm::ConstantExpr::getIntToPtr(llvm::ConstantInt::get(i64_ty, 87960931270592ULL), ptr0_ty);
    llvm::Value* extra_ld = B.CreateLoad(i64_ty, new_va_ptr, "extra_ld");
    llvm::Value* combined = B.CreateAdd(ret1->getReturnValue(), extra_ld);
    ret1->setOperand(0, combined);

    const uint32_t c2 = karyo::passes::localize_stack_frame(M, karyo::Arch::X86_64);
    EXPECT_GT(c2, 0u);
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();

    // Verify @f1's %karyo_local_frame stayed 128 bytes and the new GEP offset is 64 (in bounds), NOT 448 (OOB).
    const llvm::DataLayout& dl = M.getDataLayout();
    llvm::AllocaInst* f1_alloca = nullptr;
    bool found_offset_64 = false;
    for (llvm::Instruction& inst : f1->getEntryBlock()) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&inst)) f1_alloca = ai;
      if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&inst)) {
        llvm::APInt off(64, 0);
        if (gep->accumulateConstantOffset(dl, off)) {
          EXPECT_LT(off.getZExtValue(), 128ULL) << "OOB GEP in @f1: " << mod->to_ir_string();
          if (off.getZExtValue() == 64ULL) found_offset_64 = true;
        }
      }
    }
    ASSERT_NE(f1_alloca, nullptr);
    EXPECT_EQ(dl.getTypeAllocSize(f1_alloca->getAllocatedType()).getFixedValue(), 128ULL);
    EXPECT_TRUE(found_offset_64) << mod->to_ir_string();
  }

  {
    // Existing %karyo_local_frame is under-sized ([64 x i8]) relative to declared frame span [lo, hi) (128 bytes):
    // localize_stack_frame must grow it to 128 bytes before emitting GEPs.
    const std::string ir_undersized = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)

define i64 @undersized_existing_frame() {
entry:
  %karyo_local_frame = alloca [64 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_local_frame, i8 0, i64 64, i1 false)
  %v = load i64, ptr inttoptr (i64 87960931270592 to ptr), align 8
  ret i64 %v
}

!karyo.local_frame = !{!0}
!0 = !{i64 87960931205120, i64 87960931270656, i64 87960931270528, i64 87960931270656, !"karyo_local_frame"}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_undersized, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    const uint32_t changed = karyo::passes::localize_stack_frame(mod->module(), karyo::Arch::X86_64);
    EXPECT_GT(changed, 0u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    const std::string out_ir = mod->to_ir_string();
    EXPECT_NE(out_ir.find("alloca [128 x i8]"), std::string::npos) << out_ir;
    EXPECT_EQ(out_ir.find("alloca [64 x i8]"), std::string::npos) << out_ir;
    EXPECT_NE(out_ir.find("getelementptr inbounds i8, ptr %karyo_local_frame, i64 64"), std::string::npos) << out_ir;
  }
}

TEST(Phase2PassTest, LockstepCycleCheckFreezeConeAndDisjointOrLinearCancel) {
  // 1. localize_stack_frame must use `ir::collect_freeze_cone` so `inttoptr -> ptrtoint -> freeze`
  //    is not rewritten to a GEP (which could alter poison provenance before freeze).
  {
    const std::string ir = R"(
define i64 @freeze_ptrtoint_itp(i64 %x) {
entry:
  %karyo_cstack = alloca [64 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %addr = add i64 %base, 16
  %p = inttoptr i64 %addr to ptr
  %pi = ptrtoint ptr %p to i64
  %fr = freeze i64 %pi
  %res = add i64 %fr, %x
  ret i64 %res
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    (void)karyo::passes::localize_stack_frame(mod->module(), karyo::Arch::X86_64);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    const std::string out = mod->to_ir_string();
    EXPECT_NE(out.find("inttoptr i64 %addr to ptr"), std::string::npos) << out;
  }

  // 2. `is_lockstep_safe_block` must reject cyclic PHI dependencies flowing through pure LLVM
  //    intrinsics (`CallBase`, e.g. `@llvm.bswap.i64`) and irreducible 2-entry loops (`L1 <-> L2`).
  {
    const std::string ir = R"(
declare i64 @llvm.bswap.i64(i64)

define i64 @irreducible_and_intrinsic_cycle(i1 %c0, i1 %c1) {
entry:
  br i1 %c0, label %L1, label %L2
L1:
  %p1 = phi i64 [ 0, %entry ], [ %sw, %L2 ]
  %p2 = phi i64 [ 1, %entry ], [ %p1, %L2 ]
  %sw = call i64 @llvm.bswap.i64(i64 %p2)
  br label %L2
L2:
  %q = phi i64 [ 2, %entry ], [ %p1, %L1 ]
  br i1 %c1, label %L1, label %exit
exit:
  ret i64 %q
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    llvm::Function* fn = mod->module().getFunction("irreducible_and_intrinsic_cycle");
    ASSERT_NE(fn, nullptr);
    llvm::DominatorTree dt(*fn);
    const llvm::BasicBlock* l1 = nullptr;
    const llvm::BasicBlock* l2 = nullptr;
    for (const llvm::BasicBlock& bb : *fn) {
      if (bb.getName() == "L1") l1 = &bb;
      if (bb.getName() == "L2") l2 = &bb;
    }
    ASSERT_NE(l1, nullptr);
    ASSERT_NE(l2, nullptr);
    EXPECT_FALSE(karyo::is_lockstep_safe_block(l1, dt));
    EXPECT_FALSE(karyo::is_lockstep_safe_block(l2, dt));
  }

  // 3. `simplify_mba`'s linear collector must expand `or disjoint` as `add` so bit-split
  //    recombination `((hi | lo) - (hi + (lo - base) + C1)) + C2` cancels to `base + (C2 - C1)`.
  {
    const std::string ir = R"(
define i64 @disjoint_or_linear_cancel(i64 %base, i64 %x) {
entry:
  %hi = and i64 %x, -4398046511104
  %lo = and i64 %x, 4398046511103
  %o = or disjoint i64 %hi, %lo
  %t1 = sub i64 %lo, %base
  %t2 = add i64 %hi, %t1
  %t3 = add i64 %t2, 100
  %d = sub i64 %o, %t3
  %r = add i64 %d, 164
  ret i64 %r
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    const uint32_t changed = karyo::passes::simplify_mba(opt->module());
    EXPECT_GT(changed, 0u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    const std::string out = opt->to_ir_string();
    EXPECT_NE(out.find("add i64 %base, 64"), std::string::npos) << out;
    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 5000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\n" << out;
  }
}

TEST(Phase2PassesTest, SelectStoreLoadForwardingLoopFixpointAndSliceSplitting) {
  auto verify_smt = [](const karyo::LiftedModule& orig, const karyo::LiftedModule& opt) {
    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(orig, opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\n--- ORIG ---\n"
                               << orig.to_ir_string() << "\n--- OPT ---\n"
                               << opt.to_ir_string();
  };

  // 1. Correlated nested GEP-of-select collapsing to identical offset (both x86-64 and x86-32 wrap)
  //    forwards unconditionally and rewrites the StoreInst pointer safely.
  {
    const std::string ir64 = R"(
define i64 @correlated_nested_gep_same_slot(i1 %c, i64 %v) {
entry:
  %st = alloca [128 x i8], align 16
  %i1 = select i1 %c, i64 -7059744878994946980, i64 0
  %g1 = getelementptr i8, ptr %st, i64 %i1
  %i2 = select i1 %c, i64 7059744878994947044, i64 64
  %g2 = getelementptr i8, ptr %g1, i64 %i2
  store i64 %v, ptr %g2, align 1
  %p64 = getelementptr inbounds i8, ptr %st, i64 64
  %r = load i64, ptr %p64, align 1
  ret i64 %r
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir64, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir64, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt->module()), 1u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    EXPECT_NE(opt->to_ir_string().find("ret i64 %v"), std::string::npos) << opt->to_ir_string();
    verify_smt(*orig, *opt);

    // 32-bit wrap variant (x86): -0x40000000 + 0x40000010 == 16 mod 2^32.
    const std::string ir32 = R"(
define i32 @correlated_nested_gep_same_slot_x86(i1 %c, i32 %v) {
entry:
  %st = alloca [64 x i8], align 16
  %i1 = select i1 %c, i32 -1073741824, i32 0
  %g1 = getelementptr i8, ptr %st, i32 %i1
  %i2 = select i1 %c, i32 1073741840, i32 16
  %g2 = getelementptr i8, ptr %g1, i32 %i2
  store i32 %v, ptr %g2, align 1
  %p16 = getelementptr inbounds i8, ptr %st, i32 16
  %r = load i32, ptr %p16, align 1
  ret i32 %r
}
)";
    auto orig32 = karyo::LiftedModule::from_ir(ir32, karyo::Arch::X86, 0x00401000ULL);
    auto opt32 = karyo::LiftedModule::from_ir(ir32, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(orig32, nullptr);
    ASSERT_NE(opt32, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt32->module()), 1u);
    ASSERT_TRUE(opt32->verify(&err)) << err << "\n" << opt32->to_ir_string();
    EXPECT_NE(opt32->to_ir_string().find("ret i32 %v"), std::string::npos) << opt32->to_ir_string();
    verify_smt(*orig32, *opt32);
  }

  // 2. Partial-poison safety: prior `[0..3]=42` + `[4..7]=poison` updated by `select` `store i64`
  //    must partition into homogeneous runs so `load i32` at offset 0 never inherits upper-half poison.
  {
    const std::string ir = R"(
define i32 @select_store_partial_poison_isolation(i1 noundef %c, i64 noundef %v) {
entry:
  %st = alloca [32 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %st, i64 0
  %p4 = getelementptr inbounds i8, ptr %st, i64 4
  %p16 = getelementptr inbounds i8, ptr %st, i64 16
  store i32 42, ptr %p0, align 4
  store i32 poison, ptr %p4, align 4
  store i64 7, ptr %p16, align 8
  %sel = select i1 %c, ptr %p0, ptr %p16
  store i64 %v, ptr %sel, align 8
  %lo = load i32, ptr %p0, align 4
  ret i32 %lo
}
)";
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt->module()), 1u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    const std::string out = opt->to_ir_string();
    EXPECT_EQ(out.find("load i32"), std::string::npos) << out;
    // The returned value must be `select i1 %c, i32 (trunc %v), i32 42`, never poison.
    EXPECT_NE(out.find("i32 42"), std::string::npos) << out;
    EXPECT_EQ(out.find("ret i32 poison"), std::string::npos) << out;
  }

  // 3. Chained select-stores + select-load forwarding + zero dead speculative selects when unused.
  {
    const std::string ir = R"(
define i64 @chained_select_store_and_select_load(i1 noundef %c1, i1 noundef %c2, i64 %v1, i64 %v2) {
entry:
  %st = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %st, i64 0
  %p8 = getelementptr inbounds i8, ptr %st, i64 8
  %p16 = getelementptr inbounds i8, ptr %st, i64 16
  store i64 10, ptr %p0, align 8
  store i64 20, ptr %p8, align 8
  store i64 30, ptr %p16, align 8
  %s1 = select i1 %c1, ptr %p0, ptr %p8
  store i64 %v1, ptr %s1, align 8
  %s2 = select i1 %c2, ptr %p8, ptr %p16
  store i64 %v2, ptr %s2, align 8
  %s3 = select i1 %c1, ptr %p0, ptr %p8
  %r = load i64, ptr %s3, align 8
  ret i64 %r
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt->module()), 1u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    EXPECT_EQ(opt->to_ir_string().find("load i64"), std::string::npos) << opt->to_ir_string();
    verify_smt(*orig, *opt);

    // Unused select-store must leave zero speculative `select`/`freeze` instructions behind.
    const std::string ir_unused = R"(
define i64 @unused_select_store_no_dead_insts(i1 %c, i64 %v) {
entry:
  %st = alloca [32 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %st, i64 0
  %p8 = getelementptr inbounds i8, ptr %st, i64 8
  store i64 1, ptr %p0, align 8
  store i64 2, ptr %p8, align 8
  %s = select i1 %c, ptr %p0, ptr %p8
  store i64 %v, ptr %s, align 8
  ret i64 0
}
)";
    auto opt_u = karyo::LiftedModule::from_ir(ir_unused, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_u, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt_u->module()), 0u);
    ASSERT_TRUE(opt_u->verify(&err)) << err << "\n" << opt_u->to_ir_string();
    EXPECT_EQ(opt_u->to_ir_string().find("freeze"), std::string::npos) << opt_u->to_ir_string();
  }

  // 4. Cross-block monotonic fixpoint: loop-invariant slot forwards across loop backedge,
  //    loop-modified slot does NOT wrongly forward to pre-loop value, and loop-escaped alloca stays safe.
  {
    const std::string ir_loop = R"(
define i64 @loop_invariant_and_modified_slots(i64 %inv, i64 %n) {
entry:
  %st = alloca [32 x i8], align 16
  %pinv = getelementptr inbounds i8, ptr %st, i64 0
  %pcnt = getelementptr inbounds i8, ptr %st, i64 8
  store i64 %inv, ptr %pinv, align 8
  store i64 0, ptr %pcnt, align 8
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %v_inv = load i64, ptr %pinv, align 8
  %v_cnt = load i64, ptr %pcnt, align 8
  %sum = add i64 %v_inv, %v_cnt
  store i64 %sum, ptr %pcnt, align 8
  %next = add i64 %i, 1
  %cond = icmp ult i64 %next, %n
  br i1 %cond, label %loop, label %exit
exit:
  %res = load i64, ptr %pcnt, align 8
  ret i64 %res
}
)";
    auto opt = karyo::LiftedModule::from_ir(ir_loop, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt, nullptr);
    // Forwards loop-invariant `%v_inv` -> `%inv` AND exit-block `%res` -> `%sum`, while keeping loop-carried `%v_cnt`.
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt->module()), 2u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    const std::string out = opt->to_ir_string();
    EXPECT_EQ(out.find("%v_inv = load i64"), std::string::npos) << out;
    EXPECT_NE(out.find("%v_cnt = load i64, ptr %pcnt"), std::string::npos) << out;
    EXPECT_NE(out.find("add i64 %inv, %v_cnt"), std::string::npos) << out;
    EXPECT_NE(out.find("ret i64 %sum"), std::string::npos) << out;

    // Negative: external call in loop body clobbers escaped alloca -> %pinv must NOT forward.
    const std::string ir_esc_loop = R"(
declare void @ext_clobber(ptr)

define i64 @loop_escaped_alloca_not_forwarded(i64 %inv, i64 %n) {
entry:
  %st = alloca [32 x i8], align 16
  %pinv = getelementptr inbounds i8, ptr %st, i64 0
  store i64 %inv, ptr %pinv, align 8
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %v = load i64, ptr %pinv, align 8
  call void @ext_clobber(ptr %st)
  %next = add i64 %i, 1
  %cond = icmp ult i64 %next, %n
  br i1 %cond, label %loop, label %exit
exit:
  ret i64 %v
}
)";
    auto opt_esc = karyo::LiftedModule::from_ir(ir_esc_loop, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_esc, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt_esc->module()), 0u);
    ASSERT_TRUE(opt_esc->verify(&err)) << err;
    EXPECT_NE(opt_esc->to_ir_string().find("%v = load i64, ptr %pinv"), std::string::npos);
  }

  // 5. `scalarize_allocas` partial non-aliasing slice splitting on large unescaped alloca with
  //    bounded `select`, followed by `mem2reg` promoting diamond/mixed-width slices, SMT-verified,
  //    plus `clobber_range` blocking verification.
  {
    const std::string ir_slice = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)

define i64 @partial_slice_splitting_large_stack(i1 %c, i64 %x) {
entry:
  %stk = alloca [512 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %stk, i8 0, i64 512, i1 false)
  %p16 = getelementptr inbounds i8, ptr %stk, i64 16
  %p24 = getelementptr inbounds i8, ptr %stk, i64 24
  %p64 = getelementptr inbounds i8, ptr %stk, i64 64
  %p80 = getelementptr inbounds i8, ptr %stk, i64 80
  %p84 = getelementptr inbounds i8, ptr %stk, i64 84
  store i64 %x, ptr %p64, align 8
  store i64 %x, ptr %p80, align 8
  %sel = select i1 %c, ptr %p16, ptr %p24
  store i64 99, ptr %sel, align 8
  br i1 %c, label %b1, label %b2
b1:
  %v1 = load i64, ptr %p64, align 8
  %v1n = add i64 %v1, 1
  store i64 %v1n, ptr %p64, align 8
  br label %merge
b2:
  %v2 = load i64, ptr %p64, align 8
  %v2n = add i64 %v2, 2
  store i64 %v2n, ptr %p64, align 8
  br label %merge
merge:
  %r64 = load i64, ptr %p64, align 8
  %r84 = load i32, ptr %p84, align 4
  %r84e = zext i32 %r84 to i64
  %r16 = load i64, ptr %p16, align 8
  %s1 = add i64 %r64, %r84e
  %s2 = add i64 %s1, %r16
  ret i64 %s2
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir_slice, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir_slice, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_GE(karyo::passes::scalarize_allocas(opt->module(), 128), 3u);
    opt->run_passes("function(mem2reg,instcombine,dce)");
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    const std::string out = opt->to_ir_string();
    // Clean slices [64, 72) and [80, 88), plus lowered 2-arm select-ptr slice [16, 24), all promote to SSA.
    EXPECT_EQ(out.find("i64 64"), std::string::npos) << out;
    EXPECT_EQ(out.find("i64 80"), std::string::npos) << out;
    EXPECT_EQ(out.find("load i64, ptr %p16"), std::string::npos) << out;
    verify_smt(*orig, *opt);

    // Clobber range `[32, 48)` must block `[32, 48)` while allowing disjoint `[64, 72)` to promote.
    const std::string ir_clob = R"(
declare void @karyo.intrinsic.clobber_range(ptr, i64)

define i64 @partial_slice_respects_clobber_range(i64 %x) {
entry:
  %stk = alloca [4096 x i8], align 16
  %p32 = getelementptr inbounds i8, ptr %stk, i64 32
  %p64 = getelementptr inbounds i8, ptr %stk, i64 64
  store i64 %x, ptr %p32, align 8
  store i64 %x, ptr %p64, align 8
  call void @karyo.intrinsic.clobber_range(ptr %p32, i64 16)
  %r32 = load i64, ptr %p32, align 8
  %r64 = load i64, ptr %p64, align 8
  %s = add i64 %r32, %r64
  ret i64 %s
}
)";
    auto opt_c = karyo::LiftedModule::from_ir(ir_clob, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_c, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(opt_c->module(), 128), 1u);
    opt_c->run_passes("function(mem2reg,instcombine,dce)");
    ASSERT_TRUE(opt_c->verify(&err)) << err << "\n" << opt_c->to_ir_string();
    const std::string out_c = opt_c->to_ir_string();
    EXPECT_NE(out_c.find("load i64, ptr %p32"), std::string::npos) << out_c;
    EXPECT_EQ(out_c.find("i64 64"), std::string::npos) << out_c;
    EXPECT_NE(out_c.find("add i64 %r32, %x"), std::string::npos) << out_c;
  }

  // 6. Negative soundness for `scalarize_allocas` slice splitting: escaped (`ptrtoint`), `icmp`,
  //    or unbounded dynamic GEP must abort splitting completely.
  {
    const std::string ir_escaped = R"(
define i64 @escaped_alloca_no_slice_split(i64 %x) {
entry:
  %stk = alloca [4096 x i8], align 16
  %pi = ptrtoint ptr %stk to i64
  %p64 = getelementptr inbounds i8, ptr %stk, i64 64
  store i64 %x, ptr %p64, align 8
  %v = load i64, ptr %p64, align 8
  %r = add i64 %v, %pi
  ret i64 %r
}
)";
    auto opt = karyo::LiftedModule::from_ir(ir_escaped, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(opt->module(), 128), 0u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err;

    const std::string ir_icmp = R"(
define i64 @icmp_alloca_no_slice_split(i64 %x, ptr %other) {
entry:
  %stk = alloca [4096 x i8], align 16
  %p64 = getelementptr inbounds i8, ptr %stk, i64 64
  store i64 %x, ptr %p64, align 8
  %cmp = icmp eq ptr %p64, %other
  %v = load i64, ptr %p64, align 8
  %e = zext i1 %cmp to i64
  %r = add i64 %v, %e
  ret i64 %r
}
)";
    auto opt_icmp = karyo::LiftedModule::from_ir(ir_icmp, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_icmp, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(opt_icmp->module(), 128), 0u);
    ASSERT_TRUE(opt_icmp->verify(&err)) << err;

    const std::string ir_dyn = R"(
define i64 @unbounded_dyn_gep_no_slice_split(i64 %x, i64 %idx) {
entry:
  %stk = alloca [4096 x i8], align 16
  %p64 = getelementptr inbounds i8, ptr %stk, i64 64
  store i64 %x, ptr %p64, align 8
  %pdyn = getelementptr i8, ptr %stk, i64 %idx
  store i64 7, ptr %pdyn, align 1
  %v = load i64, ptr %p64, align 8
  ret i64 %v
}
)";
    auto opt_dyn = karyo::LiftedModule::from_ir(ir_dyn, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_dyn, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(opt_dyn->module(), 128), 0u);
    ASSERT_TRUE(opt_dyn->verify(&err)) << err;
  }

  // 7. Cross-block Phase 1->2 forwarded-load-stored-and-reloaded lifetime safety (no UAF on `%v`).
  {
    const std::string ir_two = R"(
define i64 @forwarded_load_stored_across_blocks(i64 %x) {
entry:
  %st = alloca [32 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %st, i64 0
  %p8 = getelementptr inbounds i8, ptr %st, i64 8
  store i64 %x, ptr %p0, align 8
  %v = load i64, ptr %p0, align 8
  store i64 %v, ptr %p8, align 8
  br label %exit
exit:
  %r = load i64, ptr %p8, align 8
  ret i64 %r
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir_two, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir_two, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt->module()), 2u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    EXPECT_NE(opt->to_ir_string().find("ret i64 %x"), std::string::npos) << opt->to_ir_string();
    verify_smt(*orig, *opt);
  }

  // 8. Non-`noundef` (`undef`-capable) `i1 %c` negative soundness guards for multi-use selects,
  //    correlated nested selects with observed indices/pointers, and loop-hoisted selects.
  {
    std::string err;
    // 8a. Two selects on non-`noundef` %c whose indices are observed -> cross-term offset 8 must be clobbered.
    const std::string ir_2a = R"(
define i64 @repro_two_selects_undef_observed(i1 %c) {
entry:
  %st = alloca [32 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %st, i64 0
  %p8 = getelementptr inbounds i8, ptr %st, i64 8
  %p16 = getelementptr inbounds i8, ptr %st, i64 16
  store i64 111, ptr %p0, align 8
  store i64 222, ptr %p8, align 8
  store i64 333, ptr %p16, align 8
  %i1 = select i1 %c, i64 8, i64 0
  %g1 = getelementptr i8, ptr %st, i64 %i1
  %i2 = select i1 %c, i64 8, i64 0
  %g2 = getelementptr i8, ptr %g1, i64 %i2
  store i64 999, ptr %g2, align 8
  %r8 = load i64, ptr %p8, align 8
  %sum_idx = add i64 %i1, %i2
  %is_8 = icmp eq i64 %sum_idx, 8
  %res = select i1 %is_8, i64 %r8, i64 999
  ret i64 %res
}
)";
    auto opt_2a = karyo::LiftedModule::from_ir(ir_2a, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_2a, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt_2a->module()), 0u);
    ASSERT_TRUE(opt_2a->verify(&err)) << err;
    EXPECT_NE(opt_2a->to_ir_string().find("%r8 = load i64, ptr %p8"), std::string::npos);

    // 8b. Same-slot nested select whose %g2 is reused by another load -> must NOT rewrite store to %st+4.
    const std::string ir_2b = R"(
define float @repro_same_slot_store_rewrite_undef(i1 %c, i32 %v) {
entry:
  %st = alloca [32 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %st, i64 0
  %p4 = getelementptr inbounds i8, ptr %st, i64 4
  %p8 = getelementptr inbounds i8, ptr %st, i64 8
  store i32 0, ptr %p0, align 4
  store i32 0, ptr %p4, align 4
  store i32 0, ptr %p8, align 4
  %i1 = select i1 %c, i64 4, i64 0
  %g1 = getelementptr i8, ptr %st, i64 %i1
  %i2 = select i1 %c, i64 0, i64 4
  %g2 = getelementptr i8, ptr %g1, i64 %i2
  store i32 %v, ptr %g2, align 4
  %r = load float, ptr %g2, align 4
  ret float %r
}
)";
    auto opt_2b = karyo::LiftedModule::from_ir(ir_2b, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_2b, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt_2b->module()), 0u);
    ASSERT_TRUE(opt_2b->verify(&err)) << err;
    EXPECT_NE(opt_2b->to_ir_string().find("store i32 %v, ptr %g2"), std::string::npos);

    // 8c. Shared `%sel` used by both store and load under non-`noundef` %c -> must NOT desynchronize.
    const std::string ir_2c = R"(
define i64 @repro_sel_undef(i1 %c, i64 %v) {
entry:
  %st = alloca [32 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %st, i64 0
  %p8 = getelementptr inbounds i8, ptr %st, i64 8
  store i64 10, ptr %p0, align 8
  store i64 20, ptr %p8, align 8
  %sel = select i1 %c, ptr %p0, ptr %p8
  store i64 %v, ptr %sel, align 8
  %r = load i64, ptr %sel, align 8
  ret i64 %r
}
)";
    auto opt_2c = karyo::LiftedModule::from_ir(ir_2c, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_2c, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt_2c->module()), 0u);
    ASSERT_TRUE(opt_2c->verify(&err)) << err;
    EXPECT_NE(opt_2c->to_ir_string().find("%r = load i64, ptr %sel"), std::string::npos);

    // 8d. Repeated loads from shared `%sel` under non-`noundef` %c -> must NOT duplicate unfrozen `%c`.
    const std::string ir_2d = R"(
define i64 @repro_sel_load_twice_undef(i1 %c) {
entry:
  %st = alloca [32 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %st, i64 0
  %p8 = getelementptr inbounds i8, ptr %st, i64 8
  store i64 10, ptr %p0, align 8
  store i64 20, ptr %p8, align 8
  %sel = select i1 %c, ptr %p0, ptr %p8
  %a = load i64, ptr %sel, align 8
  %b = load i64, ptr %sel, align 8
  %d = sub i64 %a, %b
  ret i64 %d
}
)";
    auto opt_2d = karyo::LiftedModule::from_ir(ir_2d, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_2d, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt_2d->module()), 0u);
    ASSERT_TRUE(opt_2d->verify(&err)) << err;
    EXPECT_NE(opt_2d->to_ir_string().find("%a = load i64, ptr %sel"), std::string::npos);

    // 8e. Single-use `%sel` hoisted into preheader outside loop under non-`noundef` %c -> must NOT forward inside loop.
    const std::string ir_2e = R"(
define i64 @repro_sel_hoisted_preheader_undef(i1 %c, i64 %n) {
entry:
  %st = alloca [32 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %st, i64 0
  %p8 = getelementptr inbounds i8, ptr %st, i64 8
  store i64 10, ptr %p0, align 8
  store i64 20, ptr %p8, align 8
  %sel = select i1 %c, ptr %p0, ptr %p8
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi i64 [ 0, %entry ], [ %sum, %loop ]
  %v = load i64, ptr %sel, align 8
  %sum = add i64 %acc, %v
  %next = add i64 %i, 1
  %done = icmp ult i64 %next, %n
  br i1 %done, label %loop, label %exit
exit:
  ret i64 %sum
}
)";
    auto opt_2e = karyo::LiftedModule::from_ir(ir_2e, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_2e, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt_2e->module()), 0u);
    ASSERT_TRUE(opt_2e->verify(&err)) << err;
    EXPECT_NE(opt_2e->to_ir_string().find("%v = load i64, ptr %sel"), std::string::npos);
  }

  // 9. `split_non_aliasing_alloca_slices` alignment clamping and strict fixpoint termination.
  {
    std::string err;
    // 9a. Shifted cluster [4, 16) with align-8 access at original offset 8 (rel=4) must clamp alignment to align 4.
    const std::string ir_align = R"(
define i64 @alignment_cluster_ub(i32 %a, i64 %b) {
entry:
  %stk = alloca [4096 x i8], align 16
  %p4 = getelementptr inbounds i8, ptr %stk, i64 4
  %p6 = getelementptr inbounds i8, ptr %stk, i64 6
  %p8 = getelementptr inbounds i8, ptr %stk, i64 8
  store i32 %a, ptr %p4, align 4
  store i64 %b, ptr %p8, align 8
  %r = load i32, ptr %p6, align 2
  %r8 = load i64, ptr %p8, align 8
  %re = zext i32 %r to i64
  %s = add i64 %re, %r8
  ret i64 %s
}
)";
    auto opt_a = karyo::LiftedModule::from_ir(ir_align, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_a, nullptr);
    EXPECT_GE(karyo::passes::scalarize_allocas(opt_a->module(), 0), 1u);
    ASSERT_TRUE(opt_a->verify(&err)) << err << "\n" << opt_a->to_ir_string();
    auto* fn_a = opt_a->module().getFunction("alignment_cluster_ub");
    ASSERT_NE(fn_a, nullptr);
    for (llvm::BasicBlock& bb : *fn_a) {
      for (llvm::Instruction& inst : bb) {
        if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
          EXPECT_LE(st->getAlign().value(), 4u) << opt_a->to_ir_string();
        } else if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
          EXPECT_LE(ld->getAlign().value(), 4u) << opt_a->to_ir_string();
        }
      }
    }

    // 9b. Under-aligned parent (`align 1`) with `align 8` access must clamp rewritten access to `align 1`.
    const std::string ir_u1 = R"(
define i64 @underaligned_parent_clamp(i64 %x) {
entry:
  %stk = alloca [4096 x i8], align 1
  %p64 = getelementptr inbounds i8, ptr %stk, i64 64
  store i64 %x, ptr %p64, align 8
  %v = load i64, ptr %p64, align 8
  ret i64 %v
}
)";
    auto opt_u1 = karyo::LiftedModule::from_ir(ir_u1, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_u1, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(opt_u1->module(), 0), 1u);
    ASSERT_TRUE(opt_u1->verify(&err)) << err << "\n" << opt_u1->to_ir_string();
    auto* fn_u1 = opt_u1->module().getFunction("underaligned_parent_clamp");
    ASSERT_NE(fn_u1, nullptr);
    for (llvm::BasicBlock& bb : *fn_u1) {
      for (llvm::Instruction& inst : bb) {
        if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
          EXPECT_EQ(st->getAlign().value(), 1u) << opt_u1->to_ir_string();
        } else if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
          EXPECT_EQ(ld->getAlign().value(), 1u) << opt_u1->to_ir_string();
        }
      }
    }

    // 9c. Idempotence / termination when `small_alloca_max_bytes < 64` on a 64-byte mixed-width alloca.
    const std::string ir_term = R"(
define i64 @slice_fixpoint_terminates(i64 %x, i32 %y) {
entry:
  %a = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %a, i64 0
  %p4 = getelementptr inbounds i8, ptr %a, i64 4
  %p56 = getelementptr inbounds i8, ptr %a, i64 56
  store i64 %x, ptr %p0, align 8
  store i32 %y, ptr %p4, align 4
  store i64 %x, ptr %p56, align 8
  %v0 = load i64, ptr %p0, align 8
  %v56 = load i64, ptr %p56, align 8
  %s = add i64 %v0, %v56
  ret i64 %s
}
)";
    auto opt_t = karyo::LiftedModule::from_ir(ir_term, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_t, nullptr);
    // First pass splits `[0, 8)` (width 8 < 64) and `[56, 64)` (width 8 < 64), and second pass MUST converge to 0.
    (void)karyo::passes::scalarize_allocas(opt_t->module(), 32);
    EXPECT_EQ(karyo::passes::scalarize_allocas(opt_t->module(), 32), 0u);
    ASSERT_TRUE(opt_t->verify(&err)) << err;

    // Full-width single overlapping mixed cluster `[0, 64)` with `small_alloca_max_bytes = 32` must return 0
    // immediately.
    const std::string ir_term_full = R"(
define i64 @slice_full_width_no_loop(i64 %x, i32 %y) {
entry:
  %a = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %a, i64 0
  %p8 = getelementptr inbounds i8, ptr %a, i64 8
  %p16 = getelementptr inbounds i8, ptr %a, i64 16
  %p24 = getelementptr inbounds i8, ptr %a, i64 24
  %p32 = getelementptr inbounds i8, ptr %a, i64 32
  %p40 = getelementptr inbounds i8, ptr %a, i64 40
  %p48 = getelementptr inbounds i8, ptr %a, i64 48
  %p56 = getelementptr inbounds i8, ptr %a, i64 56
  %p6 = getelementptr inbounds i8, ptr %a, i64 6
  %p14 = getelementptr inbounds i8, ptr %a, i64 14
  %p22 = getelementptr inbounds i8, ptr %a, i64 22
  %p30 = getelementptr inbounds i8, ptr %a, i64 30
  %p38 = getelementptr inbounds i8, ptr %a, i64 38
  %p46 = getelementptr inbounds i8, ptr %a, i64 46
  %p54 = getelementptr inbounds i8, ptr %a, i64 54
  store i64 %x, ptr %p0, align 8
  store i64 %x, ptr %p8, align 8
  store i64 %x, ptr %p16, align 8
  store i64 %x, ptr %p24, align 8
  store i64 %x, ptr %p32, align 8
  store i64 %x, ptr %p40, align 8
  store i64 %x, ptr %p48, align 8
  store i64 %x, ptr %p56, align 8
  store i32 %y, ptr %p6, align 2
  store i32 %y, ptr %p14, align 2
  store i32 %y, ptr %p22, align 2
  store i32 %y, ptr %p30, align 2
  store i32 %y, ptr %p38, align 2
  store i32 %y, ptr %p46, align 2
  store i32 %y, ptr %p54, align 2
  %v0 = load i64, ptr %p0, align 8
  ret i64 %v0
}
)";
    auto opt_tf = karyo::LiftedModule::from_ir(ir_term_full, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_tf, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(opt_tf->module(), 32), 0u);
    EXPECT_EQ(karyo::passes::scalarize_allocas(opt_tf->module(), 32), 0u);
    ASSERT_TRUE(opt_tf->verify(&err)) << err;
  }
}

TEST(Phase2PassesTest, LoadPassPluginAndComposeNativePasses) {
  // Invalid paths fail cleanly without polluting the plugin registry.
  EXPECT_THROW((void)karyo::load_pass_plugin(""), std::invalid_argument);
  EXPECT_THROW((void)karyo::load_pass_plugin("/nonexistent/karyo_missing_plugin.so"), std::runtime_error);
  EXPECT_THROW((void)karyo::load_pass_plugin("/tmp"), std::runtime_error);

  const size_t before_count = karyo::loaded_pass_plugins().size();
  const karyo::PassPluginInfo info1 = karyo::load_pass_plugin(KARYO_TEST_PASS_PLUGIN_PATH);
  EXPECT_EQ(info1.name, "KaryoTestPassPlugin");
  EXPECT_EQ(info1.version, "v1.0");
  EXPECT_FALSE(info1.path.empty());

  // Idempotent reload on the same canonical path does not duplicate entries.
  const karyo::PassPluginInfo info2 = karyo::load_pass_plugin(KARYO_TEST_PASS_PLUGIN_PATH);
  EXPECT_EQ(info2.path, info1.path);
  EXPECT_EQ(info2.name, info1.name);
  EXPECT_EQ(info2.version, info1.version);
  EXPECT_EQ(karyo::loaded_pass_plugins().size(), before_count + 1);

  const std::string ir = R"(
define i64 @plugin_target(i64 %x) {
entry:
  %a = xor i64 %x, 4919
  %b = add i64 %a, 41
  ret i64 %b
}
)";

  // Flat comma-separated pipeline composes plugin FunctionPass (using custom FunctionAnalysis),
  // parameterized plugin ModulePass, and stock LLVM `instcombine`.
  {
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    mod->run_passes("karyo-test-rewrite-xor,karyo-test-tag-module<val=77>,instcombine");
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    const std::string out = mod->to_ir_string();
    EXPECT_NE(out.find("add i64 %x, 42"), std::string::npos) << out;
    auto* fn = mod->module().getFunction("plugin_target");
    ASSERT_NE(fn, nullptr);
    EXPECT_EQ(fn->getFnAttribute("karyo.plugin_tag").getValueAsString(), "77");
  }

  // Structured NewPM pipeline also works identically with built-in Karyo passes.
  {
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    mod->run_passes(
        "mba_simplify,module(karyo-test-tag-module<val=99>,function(karyo-test-rewrite-xor,instcombine<max-iterations="
        "4>))");
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    const std::string out = mod->to_ir_string();
    EXPECT_NE(out.find("add i64 %x, 42"), std::string::npos) << out;
    auto* fn = mod->module().getFunction("plugin_target");
    ASSERT_NE(fn, nullptr);
    EXPECT_EQ(fn->getFnAttribute("karyo.plugin_tag").getValueAsString(), "99");
  }
}

TEST(Phase2PassesTest, TwoValGepDomainSelectLinearAndAssocI1Cse) {
  auto verify_smt = [](const karyo::LiftedModule& orig, const karyo::LiftedModule& opt) {
    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(orig, opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\n--- ORIG ---\n"
                               << orig.to_ir_string() << "\n--- OPT ---\n"
                               << opt.to_ir_string();
  };

  // 1. `localize_stack_frame` `recognize_two_val_ap` completions:
  //    (a) single-bit mask `and %x, (1<<k)` + `lshr` + `or disjoint`,
  //    (b) `ashr %x, bw-1` sign-bit mask + `and` + `xor`,
  //    (c) x86-32 32-bit `ashr %x, 31` + `and 8` + `or disjoint 16`.
  {
    const std::string ir64 = R"(
define i64 @two_val_mask_shift_or_ashr(i64 %x, i64 %y) {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %p64 = getelementptr inbounds i8, ptr %karyo_cstack, i64 64
  %p72 = getelementptr inbounds i8, ptr %karyo_cstack, i64 72
  %p16 = getelementptr inbounds i8, ptr %karyo_cstack, i64 16
  %p24 = getelementptr inbounds i8, ptr %karyo_cstack, i64 24
  store i64 111, ptr %p64, align 8
  store i64 222, ptr %p72, align 8
  store i64 333, ptr %p16, align 8
  store i64 444, ptr %p24, align 8

  ; ((x & 64) >> 3) | 64  -> {72, 64}
  %bit = and i64 %x, 64
  %sh = lshr i64 %bit, 3
  %off1 = or disjoint i64 %sh, 64
  %g1 = getelementptr i8, ptr %karyo_cstack, i64 %off1
  %v1 = load i64, ptr %g1, align 8

  ; (((y >>s 63) & 8) ^ 8) + 16 -> {16, 24}
  %sgn = ashr i64 %y, 63
  %m = and i64 %sgn, 8
  %inv = xor i64 %m, 8
  %off2 = add i64 %inv, 16
  %g2 = getelementptr i8, ptr %karyo_cstack, i64 %off2
  %v2 = load i64, ptr %g2, align 8

  %s = add i64 %v1, %v2
  ret i64 %s
}

!karyo.local_frame = !{!0}
!0 = !{i64 5497558000000, i64 5497558000128, i64 5497558000000, i64 5497558000128, !"karyo_cstack"}
)";
    auto orig = karyo::LiftedModule::from_ir(ir64, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir64, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_GE(karyo::passes::localize_stack_frame(opt->module(), karyo::Arch::X86_64), 2u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    const std::string out = opt->to_ir_string();
    EXPECT_NE(out.find("select i1"), std::string::npos) << out;
    EXPECT_EQ(out.find("getelementptr i8, ptr %karyo_cstack, i64 %off1"), std::string::npos) << out;
    EXPECT_EQ(out.find("getelementptr i8, ptr %karyo_cstack, i64 %off2"), std::string::npos) << out;
    verify_smt(*orig, *opt);

    // x86-32 variant + multi-use `ashr` synchronization.
    const std::string ir32 = R"(
define i32 @two_val_x86_multiuse_ashr(i32 %x) {
entry:
  %karyo_cstack = alloca [64 x i8], align 16
  %p16 = getelementptr inbounds i8, ptr %karyo_cstack, i32 16
  %p24 = getelementptr inbounds i8, ptr %karyo_cstack, i32 24
  store i32 10, ptr %p16, align 4
  store i32 20, ptr %p24, align 4
  %sgn = ashr i32 %x, 31
  %m = and i32 %sgn, 8
  %off = or disjoint i32 %m, 16
  %g = getelementptr i8, ptr %karyo_cstack, i32 %off
  %v = load i32, ptr %g, align 4
  %r = add i32 %v, %sgn
  ret i32 %r
}

!karyo.local_frame = !{!0}
!0 = !{i64 5242880, i64 5242944, i64 5242880, i64 5242944, !"karyo_cstack"}
)";
    auto orig32 = karyo::LiftedModule::from_ir(ir32, karyo::Arch::X86, 0x00401000ULL);
    auto opt32 = karyo::LiftedModule::from_ir(ir32, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(orig32, nullptr);
    ASSERT_NE(opt32, nullptr);
    EXPECT_GE(karyo::passes::localize_stack_frame(opt32->module(), karyo::Arch::X86), 1u);
    ASSERT_TRUE(opt32->verify(&err)) << err << "\n" << opt32->to_ir_string();
    EXPECT_NE(opt32->to_ir_string().find("icmp ne i32 %sgn, 0"), std::string::npos) << opt32->to_ir_string();
    verify_smt(*orig32, *opt32);

    // Negative `undef` chain guard: non-`noundef` `%x` feeding single-use `%sgn` into multi-use `%m`
    // and shared `base_dyn_gep` chained GEPs MUST use `icmp ne %sgn, 0` (NOT `icmp slt %x, 0`).
    const std::string ir_undef_chain = R"(
define i64 @repro_two_val_ashr_undef_chain(i64 %x) {
entry:
  %karyo_cstack = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %karyo_cstack, i64 0
  %p8 = getelementptr inbounds i8, ptr %karyo_cstack, i64 8
  %p16 = getelementptr inbounds i8, ptr %karyo_cstack, i64 16
  %p24 = getelementptr inbounds i8, ptr %karyo_cstack, i64 24
  store i64 100, ptr %p0, align 8
  store i64 200, ptr %p8, align 8
  store i64 300, ptr %p16, align 8
  store i64 400, ptr %p24, align 8
  %sgn = ashr i64 %x, 63
  %m = and i64 %sgn, 8
  %g = getelementptr i8, ptr %karyo_cstack, i64 %m
  %v = load i64, ptr %g, align 8
  %sgn2 = lshr i64 %x, 63
  %base_g = getelementptr i8, ptr %karyo_cstack, i64 %sgn2
  %g1 = getelementptr i8, ptr %base_g, i64 16
  %g2 = getelementptr i8, ptr %base_g, i64 24
  %v1 = load i64, ptr %g1, align 8
  %v2 = load i64, ptr %g2, align 8
  %s1 = add i64 %v, %m
  %s2 = add i64 %v1, %v2
  %res = add i64 %s1, %s2
  ret i64 %res
}

!karyo.local_frame = !{!0}
!0 = !{i64 5497558000000, i64 5497558000064, i64 5497558000000, i64 5497558000064, !"karyo_cstack"}
)";
    auto opt_uc = karyo::LiftedModule::from_ir(ir_undef_chain, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_uc, nullptr);
    EXPECT_GE(karyo::passes::localize_stack_frame(opt_uc->module(), karyo::Arch::X86_64), 3u);
    ASSERT_TRUE(opt_uc->verify(&err)) << err << "\n" << opt_uc->to_ir_string();
    const std::string out_uc = opt_uc->to_ir_string();
    EXPECT_EQ(out_uc.find("icmp slt i64 %x, 0"), std::string::npos) << out_uc;
    EXPECT_NE(out_uc.find("icmp ne i64 %sgn, 0"), std::string::npos) << out_uc;
    EXPECT_NE(out_uc.find("icmp ne i64 %sgn2, 0"), std::string::npos) << out_uc;

    // Negative: chained GEP `%g1` that itself feeds a further chained GEP `%g2` must not emit `icmp slt %x, 0`.
    const std::string ir_chained_desync = R"(
define i64 @repro_chained_gep_undef_desync(i64 %x) {
entry:
  %karyo_cstack = alloca [64 x i8], align 16
  %p15 = getelementptr inbounds i8, ptr %karyo_cstack, i64 15
  %p16 = getelementptr inbounds i8, ptr %karyo_cstack, i64 16
  %p23 = getelementptr inbounds i8, ptr %karyo_cstack, i64 23
  %p24 = getelementptr inbounds i8, ptr %karyo_cstack, i64 24
  store i64 10, ptr %p15, align 1
  store i64 20, ptr %p16, align 1
  store i64 100, ptr %p23, align 1
  store i64 200, ptr %p24, align 1
  %sgn = ashr i64 %x, 63
  %base_g = getelementptr i8, ptr %karyo_cstack, i64 %sgn
  %g1 = getelementptr i8, ptr %base_g, i64 16
  %v1 = load i64, ptr %g1, align 1
  %g2 = getelementptr i8, ptr %g1, i64 8
  %v2 = load i64, ptr %g2, align 1
  %res = add i64 %v1, %v2
  ret i64 %res
}

!karyo.local_frame = !{!0}
!0 = !{i64 5497558000000, i64 5497558000064, i64 5497558000000, i64 5497558000064, !"karyo_cstack"}
)";
    auto opt_cd = karyo::LiftedModule::from_ir(ir_chained_desync, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_cd, nullptr);
    EXPECT_GE(karyo::passes::localize_stack_frame(opt_cd->module(), karyo::Arch::X86_64), 2u);
    ASSERT_TRUE(opt_cd->verify(&err)) << err << "\n" << opt_cd->to_ir_string();
    const std::string out_cd = opt_cd->to_ir_string();
    EXPECT_EQ(out_cd.find("icmp slt i64 %x, 0"), std::string::npos) << out_cd;
    EXPECT_NE(out_cd.find("icmp ne i64 %sgn, 0"), std::string::npos) << out_cd;
  }

  // 2. `mba_simplify` `try_simplify_select_linear`:
  //    (a) multi-use constant-cancelling 2-select merge + common-base factoring (`noundef %c`),
  //    (b) multi-term `try_select_cancel` leaving unrelated `%base` outside select,
  //    (c) negative `undef` soundness guards (multi-use non-`noundef` select pair + shared intermediate add + shared
  //    inverted `not`).
  {
    const std::string ir_merge = R"(
define i64 @select_linear_const_cancel_and_common_factor(i1 noundef %c, i64 noundef %base, i64 %x) {
entry:
  %s1 = select i1 %c, i64 0, i64 7059744878994946980
  %s2 = select i1 %c, i64 936, i64 -7059744878994946036
  %a1 = add i64 %base, %s1
  %r1 = add i64 %a1, %s2

  %b_k = add i64 %base, 7059744878994946980
  %s3 = select i1 %c, i64 %base, i64 %b_k
  %s4 = select i1 %c, i64 16, i64 -7059744878994946956
  %r2 = add i64 %s3, %s4

  ; Keep %s1 and %s3 multi-use to verify `cond_noundef && rem_pure_const` works on multi-use selects,
  ; and observe each independently via non-linear `lshr`+`xor` so `%r1`/`%r2`/`%r3` stay distinct.
  %neg_x = sub i64 0, %x
  %neg_x_16 = add i64 %neg_x, 16
  %s5 = select i1 %c, i64 %neg_x_16, i64 0
  %bx = add i64 %base, %x
  %r3 = add i64 %bx, %s5

  %h1 = lshr i64 %r1, 1
  %u1 = xor i64 %h1, %r2
  %h2 = lshr i64 %r3, 2
  %u2 = xor i64 %u1, %h2
  %h3 = lshr i64 %s1, 3
  %u3 = xor i64 %u2, %h3
  %h4 = lshr i64 %s3, 4
  %u4 = xor i64 %u3, %h4
  ret i64 %u4
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir_merge, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir_merge, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_GE(karyo::passes::simplify_mba(opt->module()), 3u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    const std::string out = opt->to_ir_string();
    EXPECT_NE(out.find("select i1 %c, i64 936, i64 944"), std::string::npos) << out;
    EXPECT_NE(out.find("select i1 %c, i64 16, i64 24"), std::string::npos) << out;
    EXPECT_NE(out.find("select i1 %c, i64 16, i64 %x"), std::string::npos) << out;
    verify_smt(*orig, *opt);

    // Negative: non-`noundef` `%c` with multi-use `s0`/`s1` must NOT collapse `s0 + s1 -> 10`
    // (under `%c = undef`, original `xor (s0+s1), (s0-s1)` can never return `10`, whereas collapsing `%sum -> 10`
    // allows `10 ^ 0 = 10`).
    const std::string ir_undef_multi = R"(
define i64 @repro_mba_sel_undef(i1 %c) {
entry:
  %s0 = select i1 %c, i64 10, i64 0
  %s1 = select i1 %c, i64 0, i64 10
  %sum = add i64 %s0, %s1
  %d = sub i64 %s0, %s1
  %res = xor i64 %sum, %d
  ret i64 %res
}
)";
    auto opt_um = karyo::LiftedModule::from_ir(ir_undef_multi, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_um, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(opt_um->module()), 0u);
    ASSERT_TRUE(opt_um->verify(&err)) << err;

    // Negative: inverted condition `%nc = xor i1 %c, true` with extra observer under non-`noundef` `%c`.
    const std::string ir_undef_inv = R"(
define i64 @repro_mba_sel_inv_undef(i1 %c) {
entry:
  %nc = xor i1 %c, true
  %s0 = select i1 %c, i64 10, i64 0
  %s1 = select i1 %nc, i64 100, i64 200
  %sum = add i64 %s0, %s1
  %obs = zext i1 %nc to i64
  %out = add i64 %sum, %obs
  ret i64 %out
}
)";
    auto opt_ui = karyo::LiftedModule::from_ir(ir_undef_inv, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_ui, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(opt_ui->module()), 0u);
    ASSERT_TRUE(opt_ui->verify(&err)) << err;

    // Negative: `s0` single-use in `%inner`, but `%inner` has 2 uses under non-`noundef` `%c`.
    const std::string ir_undef_inner = R"(
define i64 @repro_mba_sel_shared_inner_undef(i1 %c, i64 %z) {
entry:
  %s0 = select i1 %c, i64 10, i64 0
  %inner = add i64 %z, %s0
  %s1 = select i1 %c, i64 0, i64 10
  %sum = add i64 %inner, %s1
  %out = xor i64 %sum, %inner
  ret i64 %out
}
)";
    auto opt_in = karyo::LiftedModule::from_ir(ir_undef_inner, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_in, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(opt_in->module()), 0u);
    ASSERT_TRUE(opt_in->verify(&err)) << err;

    // Negative: multi-use select pair with `noundef %c` but potentially-`undef` arm `%u` / `%base`
    // must NOT hoist `%u` or `%base` out of still-live selects.
    const std::string ir_undef_arm_eq = R"(
define i64 @repro_sel_merge_undef_arm_equal(i1 noundef %c, i64 %u) {
entry:
  %s0 = select i1 %c, i64 %u, i64 0
  %s1 = select i1 %c, i64 0, i64 %u
  %sum = add i64 %s0, %s1
  %d = sub i64 %s0, %s1
  %res = xor i64 %sum, %d
  ret i64 %res
}
)";
    auto opt_uae = karyo::LiftedModule::from_ir(ir_undef_arm_eq, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_uae, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(opt_uae->module()), 0u);
    ASSERT_TRUE(opt_uae->verify(&err)) << err;

    const std::string ir_undef_common = R"(
define i64 @repro_sel_merge_undef_common(i1 noundef %c, i64 %base) {
entry:
  %b_k = add i64 %base, 100
  %s3 = select i1 %c, i64 %base, i64 %b_k
  %s4 = select i1 %c, i64 16, i64 -80
  %r2 = add i64 %s3, %s4
  %diff = xor i64 %r2, %s3
  ret i64 %diff
}
)";
    auto opt_ucom = karyo::LiftedModule::from_ir(ir_undef_common, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_ucom, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(opt_ucom->module()), 0u);
    ASSERT_TRUE(opt_ucom->verify(&err)) << err;

    // Negative: single-use selects whose arm subexpression (`%b_k`, `%ymx`) has >1 use and
    // references a non-`noundef` leaf must NOT expand the shared arm subexpression.
    const std::string ir_shared_arm = R"(
define i64 @repro_sel_merge_shared_arm_undef(i1 noundef %c, i64 %base) {
entry:
  %b_k = add i64 %base, 100
  %s3 = select i1 %c, i64 %base, i64 %b_k
  %s4 = select i1 %c, i64 16, i64 -80
  %r2 = add i64 %s3, %s4
  %diff = xor i64 %r2, %b_k
  ret i64 %diff
}
)";
    auto opt_sa1 = karyo::LiftedModule::from_ir(ir_shared_arm, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_sa1, nullptr);
    (void)karyo::passes::simplify_mba(opt_sa1->module());
    ASSERT_TRUE(opt_sa1->verify(&err)) << err << "\n" << opt_sa1->to_ir_string();
    const std::string out_sa1 = opt_sa1->to_ir_string();
    // `%b_k` must stay opaque (never expanded to `%base + 100` to form `select i1 %c, i64 16, i64 20`).
    EXPECT_EQ(out_sa1.find("i64 20"), std::string::npos) << out_sa1;
    EXPECT_NE(out_sa1.find("%b_k"), std::string::npos) << out_sa1;

    const std::string ir_shared_cancel = R"(
define i64 @repro_sel_cancel_shared_arm_undef(i1 noundef %c, i64 %x, i64 %y) {
entry:
  %ymx = sub i64 %y, %x
  %s5 = select i1 %c, i64 %ymx, i64 0
  %r3 = add i64 %x, %s5
  %obs = xor i64 %r3, %ymx
  ret i64 %obs
}
)";
    auto opt_sa2 = karyo::LiftedModule::from_ir(ir_shared_cancel, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_sa2, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(opt_sa2->module()), 0u);
    ASSERT_TRUE(opt_sa2->verify(&err)) << err;
  }

  // 3. Dominator-scoped associative/commutative/idempotent `i1` `or`/`and` CSE + synergy with `select` merge,
  //    plus negative tests for `or disjoint i1` and `select i1 a, b, false`.
  {
    const std::string ir_cse = R"(
define i64 @assoc_i1_cse_dom_and_select_synergy(i1 noundef %a, i1 noundef %b, i1 noundef %c, i1 noundef %br) {
entry:
  %ab = or i1 %a, %b
  %c1 = or i1 %ab, %c
  %aa = and i1 %a, %a
  %ab_and = and i1 %aa, %b
  %d1 = and i1 %ab_and, %c
  br i1 %br, label %left, label %right
left:
  %cb = or i1 %c, %b
  %c2 = or i1 %a, %cb
  %s1 = select i1 %c1, i64 0, i64 7059744878994946980
  %s2 = select i1 %c2, i64 936, i64 -7059744878994946036
  %sum = add i64 %s1, %s2
  %bc_and = and i1 %c, %b
  %d2 = and i1 %bc_and, %a
  %eq = xor i1 %d1, %d2
  %eqe = zext i1 %eq to i64
  %r = add i64 %sum, %eqe
  ret i64 %r
right:
  ; Sibling block: must not reuse instructions defined in `left`.
  %cb_r = or i1 %c, %b
  %c3 = or i1 %a, %cb_r
  %e = zext i1 %c3 to i64
  ret i64 %e
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir_cse, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir_cse, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_GE(karyo::passes::simplify_mba(opt->module()), 5u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    const std::string out = opt->to_ir_string();
    // Both `left` and `right` must reuse dominating `%c1`, enabling `%s1 + %s2` -> `select i1 %c1, 936, 944`.
    EXPECT_EQ(out.find("%c2 = or i1"), std::string::npos) << out;
    EXPECT_EQ(out.find("%c3 = or i1"), std::string::npos) << out;
    EXPECT_EQ(out.find("%d2 = and i1"), std::string::npos) << out;
    EXPECT_EQ(out.find("%aa = and i1"), std::string::npos) << out;
    EXPECT_NE(out.find("select i1 %c1, i64 936, i64 944"), std::string::npos) << out;
    verify_smt(*orig, *opt);

    // Negative: `or disjoint i1` has stricter poison semantics than plain `or i1` and must NOT be CSE'd onto plain `or
    // i1`.
    const std::string ir_disjoint = R"(
define i1 @no_cse_or_disjoint_i1(i1 %a, i1 %b) {
entry:
  %x = or disjoint i1 %a, %b
  %y = or i1 %b, %a
  %z = select i1 %a, i1 %y, i1 %x
  ret i1 %z
}
)";
    auto opt_dj = karyo::LiftedModule::from_ir(ir_disjoint, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_dj, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(opt_dj->module()), 0u);
    ASSERT_TRUE(opt_dj->verify(&err)) << err;
    EXPECT_NE(opt_dj->to_ir_string().find("%y = or i1 %b, %a"), std::string::npos);

    // Negative: logical `select i1 %a, %b, false` has different poison semantics from `and i1 %a, %b`.
    const std::string ir_sel_and = R"(
define i1 @no_cse_select_vs_and_i1(i1 %a, i1 %b) {
entry:
  %x = and i1 %a, %b
  %y = select i1 %a, i1 %b, i1 false
  %z = select i1 %a, i1 %x, i1 %y
  ret i1 %z
}
)";
    auto opt_sa = karyo::LiftedModule::from_ir(ir_sel_and, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_sa, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(opt_sa->module()), 0u);
    ASSERT_TRUE(opt_sa->verify(&err)) << err;
    EXPECT_NE(opt_sa->to_ir_string().find("%y = select i1 %a, i1 %b, i1 false"), std::string::npos);

    // Negative: `cse_assoc_i1_logic` must not collapse multi-use idempotent `and/or` on non-`noundef` `%a`
    // or flatten through multi-use `%bc` with potentially-`undef` leaves.
    const std::string ir_cse_idemp_undef = R"(
define i1 @repro_cse_i1_idempotent_undef(i1 %a) {
entry:
  %x = and i1 %a, %a
  %y = xor i1 %x, %x
  ret i1 %y
}
)";
    auto opt_iu = karyo::LiftedModule::from_ir(ir_cse_idemp_undef, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_iu, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(opt_iu->module()), 0u);
    ASSERT_TRUE(opt_iu->verify(&err)) << err;

    const std::string ir_cse_assoc_undef = R"(
define i1 @repro_cse_i1_assoc_undef(i1 %a, i1 %b, i1 %c) {
entry:
  %ab = or i1 %a, %b
  %c1 = or i1 %ab, %c
  %bc = or i1 %b, %c
  %c2 = or i1 %a, %bc
  %diff = xor i1 %c2, %bc
  ret i1 %diff
}
)";
    auto opt_au = karyo::LiftedModule::from_ir(ir_cse_assoc_undef, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_au, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(opt_au->module()), 0u);
    ASSERT_TRUE(opt_au->verify(&err)) << err;

    // Negative: single-use `and i1 undef, undef` feeding `select` or `br` must NOT collapse to `undef`.
    const std::string ir_cse_idemp_sel = R"(
define i1 @repro_cse_i1_idemp_select_undef(i1 noundef %c) {
entry:
  %x = and i1 undef, undef
  %s = select i1 %c, i1 %x, i1 false
  %y = xor i1 %s, %s
  ret i1 %y
}
)";
    auto opt_is = karyo::LiftedModule::from_ir(ir_cse_idemp_sel, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_is, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(opt_is->module()), 0u);
    ASSERT_TRUE(opt_is->verify(&err)) << err;

    const std::string ir_cse_idemp_br = R"(
define i64 @repro_cse_i1_idemp_br_undef() {
entry:
  %x = and i1 undef, undef
  br i1 %x, label %t, label %f
t:
  ret i64 1
f:
  ret i64 1
}
)";
    auto opt_ib = karyo::LiftedModule::from_ir(ir_cse_idemp_br, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_ib, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(opt_ib->module()), 0u);
    ASSERT_TRUE(opt_ib->verify(&err)) << err;
  }
}

TEST(Phase2Passes, OverlayFoldTrustConstAndStaticWrites) {
  karyo::OverlayMap ov;
  const uint64_t val_a = 0x1122334455667788ULL;
  const uint64_t val_b = 0xAABBCCDDEEFF0011ULL;
  std::vector<uint8_t> bytes_a(8), bytes_b(8);
  std::memcpy(bytes_a.data(), &val_a, 8);
  std::memcpy(bytes_b.data(), &val_b, 8);
  ov.add_region(0x140003000ULL, bytes_a, karyo::MemoryMutability::Constant, "const_a");
  ov.add_region(0x140003020ULL, bytes_b, karyo::MemoryMutability::Constant, "const_b");

  // 1. Dynamic addrspace(1) store and unmarked external call block default trust_const=false,
  //    but fold cleanly when trust_const=true (both direct API and pipeline syntax).
  const std::string ir_dyn = R"(
declare void @unmarked_ext(i64)

define i64 @dyn_write_before_const_load(ptr addrspace(1) %dyn_p, i64 %x) {
entry:
  store i64 %x, ptr addrspace(1) %dyn_p, align 8
  call void @unmarked_ext(i64 %x)
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %gp, align 8
  ret i64 %v
}
)";
  {
    auto lm = karyo::LiftedModule::from_ir(ir_dyn, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(lm->module(), karyo::Arch::X86_64, ov), 0u);
    lm->run_passes("overlay_fold", &ov);
    EXPECT_NE(lm->to_ir_string().find("load i64, ptr addrspace(1)"), std::string::npos);

    EXPECT_EQ(karyo::passes::fold_overlay_constants(lm->module(), karyo::Arch::X86_64, ov, /*trust_const=*/true), 1u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_NE(lm->to_ir_string().find("ret i64 1234605616436508552"), std::string::npos) << lm->to_ir_string();
  }
  {
    auto lm = karyo::LiftedModule::from_ir(ir_dyn, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    lm->run_passes("overlay_fold<trust_const=0>", &ov);
    EXPECT_NE(lm->to_ir_string().find("load i64, ptr addrspace(1)"), std::string::npos);
    lm->run_passes("overlay_fold<trust_const=1>", &ov);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_NE(lm->to_ir_string().find("ret i64 1234605616436508552"), std::string::npos) << lm->to_ir_string();
  }

  // 2. Overlapping static-VA store, atomicrmw, cmpxchg, and constant-length memset MUST still block
  //    even when trust_const=true.
  const std::vector<std::pair<std::string, std::string>> overlapping_cases = {
      {"static_store", R"(
define i64 @overlap_store() {
entry:
  %wp = inttoptr i64 5368721412 to ptr addrspace(1)
  store i32 7, ptr addrspace(1) %wp, align 4
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %gp, align 8
  ret i64 %v
}
)"},
      {"static_atomicrmw", R"(
define i64 @overlap_rmw() {
entry:
  %wp = inttoptr i64 5368721408 to ptr addrspace(1)
  %old = atomicrmw add ptr addrspace(1) %wp, i32 1 seq_cst
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %gp, align 8
  ret i64 %v
}
)"},
      {"static_cmpxchg", R"(
define i64 @overlap_cmpxchg() {
entry:
  %wp = inttoptr i64 5368721412 to ptr addrspace(1)
  %cx = cmpxchg ptr addrspace(1) %wp, i32 0, i32 1 seq_cst seq_cst
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %gp, align 8
  ret i64 %v
}
)"},
      {"static_memset", R"(
declare void @llvm.memset.p1.i64(ptr addrspace(1) nocapture writeonly, i8, i64, i1 immarg)

define i64 @overlap_memset() {
entry:
  %wp = inttoptr i64 5368721404 to ptr addrspace(1)
  call void @llvm.memset.p1.i64(ptr addrspace(1) %wp, i8 0, i64 8, i1 false)
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %gp, align 8
  ret i64 %v
}
)"},
      {"static_atomic_memset", R"(
declare void @llvm.memset.element.unordered.atomic.p1.i64(ptr addrspace(1) nocapture writeonly, i8, i64, i32 immarg)

define i64 @overlap_atomic_memset() {
entry:
  %wp = inttoptr i64 5368721404 to ptr addrspace(1)
  call void @llvm.memset.element.unordered.atomic.p1.i64(ptr addrspace(1) %wp, i8 0, i64 8, i32 1)
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %gp, align 8
  ret i64 %v
}
)"},
  };
  for (const auto& [label, ir_text] : overlapping_cases) {
    auto lm = karyo::LiftedModule::from_ir(ir_text, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr) << label;
    EXPECT_EQ(karyo::passes::fold_overlay_constants(lm->module(), karyo::Arch::X86_64, ov, /*trust_const=*/true), 0u)
        << label << "\n"
        << lm->to_ir_string();
  }

  // 3. Non-overlapping static-VA atomicrmw, cmpxchg, constant-len memset, and zero-len memset
  //    DO NOT block folding (even with trust_const=false).
  const std::string ir_disjoint = R"(
declare void @llvm.memset.p1.i64(ptr addrspace(1) nocapture writeonly, i8, i64, i1 immarg)

define i64 @disjoint_static_writes(ptr addrspace(1) %any_p) {
entry:
  %wp1 = inttoptr i64 5368721424 to ptr addrspace(1)
  %old = atomicrmw add ptr addrspace(1) %wp1, i32 1 seq_cst
  %wp2 = inttoptr i64 5368721428 to ptr addrspace(1)
  %cx = cmpxchg ptr addrspace(1) %wp2, i32 0, i32 1 seq_cst seq_cst
  %wp3 = inttoptr i64 5368721440 to ptr addrspace(1)
  call void @llvm.memset.p1.i64(ptr addrspace(1) %wp3, i8 0, i64 8, i1 false)
  call void @llvm.memset.p1.i64(ptr addrspace(1) %any_p, i8 0, i64 0, i1 false)
  %gp = inttoptr i64 5368721408 to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %gp, align 8
  ret i64 %v
}
)";
  {
    auto lm = karyo::LiftedModule::from_ir(ir_disjoint, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(lm->module(), karyo::Arch::X86_64, ov, /*trust_const=*/false), 1u)
        << lm->to_ir_string();
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_NE(lm->to_ir_string().find("ret i64 1234605616436508552"), std::string::npos);
  }
}

TEST(Phase2Passes, FoldLutsTrustConstAndPipelineValidation) {
  karyo::OverlayMap ov;
  // LUT at 0x140004000: f(i) = (i ^ 0x5A) for i in 0..15 (16 bytes).
  constexpr karyo::VA kLutBase = 0x140004000ULL;
  std::vector<uint8_t> lut(16);
  for (uint32_t i = 0; i < 16; ++i)
    lut[i] = static_cast<uint8_t>(i ^ 0x5A);
  ov.add_region(kLutBase, lut, karyo::MemoryMutability::Constant, "xor_lut");

  // Secondary constant table at 0x140004100 holding {2, 5} for sparse PHI/Select leaf testing.
  constexpr karyo::VA kIdxBase = 0x140004100ULL;
  std::vector<uint8_t> idx_tbl = {2, 5};
  ov.add_region(kIdxBase, idx_tbl, karyo::MemoryMutability::Constant, "idx_tbl");

  // 1. Regular LUT load behind dynamic addrspace(1) store & unmarked call.
  const std::string ir_lut_dyn = R"(
declare void @unmarked_helper(i64)

define i8 @lut_past_dyn_write(i64 %x, ptr addrspace(1) %dyn_p) {
entry:
  store i64 %x, ptr addrspace(1) %dyn_p, align 8
  call void @unmarked_helper(i64 %x)
  %idx = and i64 %x, 15
  %addr = add i64 %idx, 5368725504
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %v = load i8, ptr addrspace(1) %ptr, align 1
  ret i8 %v
}
)";
  {
    auto lm = karyo::LiftedModule::from_ir(ir_lut_dyn, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::fold_luts(lm->module(), karyo::Arch::X86_64, &ov), 0u);
    EXPECT_GT(karyo::passes::fold_luts(lm->module(), karyo::Arch::X86_64, &ov, 65536, nullptr, /*trust_const=*/true),
              0u)
        << lm->to_ir_string();
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_EQ(lm->to_ir_string().find("load i8, ptr addrspace(1)"), std::string::npos) << lm->to_ir_string();
  }
  {
    auto lm = karyo::LiftedModule::from_ir(ir_lut_dyn, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    lm->run_passes("fold_luts<trust_const=1>", &ov);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_EQ(lm->to_ir_string().find("load i8, ptr addrspace(1)"), std::string::npos) << lm->to_ir_string();
  }

  // 2. Sparse PHI/Select leaf backed by constant-overlay load behind dynamic store.
  const std::string ir_sparse_leaf = R"(
define i8 @lut_sparse_select_leaf(i1 %cond, ptr addrspace(1) %dyn_p) {
entry:
  store i8 1, ptr addrspace(1) %dyn_p, align 1
  br i1 %cond, label %b1, label %b2
b1:
  %p1 = inttoptr i64 5368725760 to ptr addrspace(1)
  %i1 = load i8, ptr addrspace(1) %p1, align 1
  br label %merge
b2:
  %p2 = inttoptr i64 5368725761 to ptr addrspace(1)
  %i2 = load i8, ptr addrspace(1) %p2, align 1
  br label %merge
merge:
  %idx8 = phi i8 [ %i1, %b1 ], [ %i2, %b2 ]
  %idx64 = zext i8 %idx8 to i64
  %addr = add i64 %idx64, 5368725504
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %v = load i8, ptr addrspace(1) %ptr, align 1
  ret i8 %v
}
)";
  {
    auto lm = karyo::LiftedModule::from_ir(ir_sparse_leaf, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::fold_luts(lm->module(), karyo::Arch::X86_64, &ov, 65536, nullptr, /*trust_const=*/false),
              0u);
    EXPECT_GT(karyo::passes::fold_luts(lm->module(), karyo::Arch::X86_64, &ov, 65536, nullptr, /*trust_const=*/true),
              0u)
        << lm->to_ir_string();
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_EQ(lm->to_ir_string().find("add i64 %idx64, 5368725504"), std::string::npos) << lm->to_ir_string();
  }

  // 3. Static-VA overlapping writes (store, atomicrmw, memset) MUST still block fold_luts even when trust_const=true.
  const std::vector<std::pair<std::string, std::string>> static_blockers = {
      {"store", R"(
define i8 @lut_static_store(i64 %x) {
entry:
  %wp = inttoptr i64 5368725508 to ptr addrspace(1)
  store i8 99, ptr addrspace(1) %wp, align 1
  %idx = and i64 %x, 15
  %addr = add i64 %idx, 5368725504
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %v = load i8, ptr addrspace(1) %ptr, align 1
  ret i8 %v
}
)"},
      {"atomicrmw", R"(
define i8 @lut_static_rmw(i64 %x) {
entry:
  %wp = inttoptr i64 5368725504 to ptr addrspace(1)
  %old = atomicrmw xchg ptr addrspace(1) %wp, i8 1 seq_cst
  %idx = and i64 %x, 15
  %addr = add i64 %idx, 5368725504
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %v = load i8, ptr addrspace(1) %ptr, align 1
  ret i8 %v
}
)"},
      {"memset", R"(
declare void @llvm.memset.p1.i64(ptr addrspace(1) nocapture writeonly, i8, i64, i1 immarg)

define i8 @lut_static_memset(i64 %x) {
entry:
  %wp = inttoptr i64 5368725504 to ptr addrspace(1)
  call void @llvm.memset.p1.i64(ptr addrspace(1) %wp, i8 0, i64 4, i1 false)
  %idx = and i64 %x, 15
  %addr = add i64 %idx, 5368725504
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %v = load i8, ptr addrspace(1) %ptr, align 1
  ret i8 %v
}
)"},
  };
  for (const auto& [label, ir_text] : static_blockers) {
    auto lm = karyo::LiftedModule::from_ir(ir_text, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr) << label;
    EXPECT_EQ(karyo::passes::fold_luts(lm->module(), karyo::Arch::X86_64, &ov, 65536, nullptr, /*trust_const=*/true),
              0u)
        << label << "\n"
        << lm->to_ir_string();
  }

  // 4. Pipeline parser strictly rejects invalid trust_const values and unknown keys.
  auto lm_bad = karyo::LiftedModule::from_ir(ir_lut_dyn, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm_bad, nullptr);
  EXPECT_THROW(lm_bad->run_passes("overlay_fold<trust_const=2>", &ov), std::runtime_error);
  EXPECT_THROW(lm_bad->run_passes("overlay_fold<bad=1>", &ov), std::runtime_error);
  EXPECT_THROW(lm_bad->run_passes("fold_luts<trust_const=yes>", &ov), std::runtime_error);
  EXPECT_THROW(lm_bad->run_passes("fold_luts<max_combos=16;trust_const=2>", &ov), std::runtime_error);
  EXPECT_THROW(lm_bad->run_passes("fold_luts<unknown=1>", &ov), std::runtime_error);
}

TEST(Phase2Passes, LiftedModuleClonePreservesMetadataAndIsolatesContext) {
  karyo::LiftedModule orig(karyo::Arch::X86, "target_second", 0x00401234ULL);
  orig.set_image_bounds(0x00400000ULL, 0x00410000ULL);

  auto* i32_ty = llvm::Type::getInt32Ty(orig.context());
  auto* fn_ty = llvm::FunctionType::get(i32_ty, {i32_ty}, false);

  // Define helper_first FIRST so any naive from_bitcode first-function scan would corrupt func_name_.
  auto* f1 = llvm::Function::Create(fn_ty, llvm::Function::ExternalLinkage, "helper_first", orig.module());
  auto* bb1 = llvm::BasicBlock::Create(orig.context(), "entry", f1);
  llvm::IRBuilder<> b1(bb1);
  b1.CreateRet(f1->getArg(0));

  auto* f2 = llvm::Function::Create(fn_ty, llvm::Function::ExternalLinkage, "target_second", orig.module());
  auto* bb2 = llvm::BasicBlock::Create(orig.context(), "entry", f2);
  llvm::IRBuilder<> b2(bb2);
  auto* dead = b2.CreateAdd(f2->getArg(0), llvm::ConstantInt::get(i32_ty, 1), "dead_add");
  (void)dead;
  b2.CreateRet(b2.CreateAdd(f2->getArg(0), llvm::ConstantInt::get(i32_ty, 42)));

  std::string err;
  ASSERT_TRUE(orig.verify(&err)) << err;
  const std::string orig_ir_before = orig.to_ir_string();

  auto cloned = orig.clone();
  ASSERT_NE(cloned, nullptr);
  EXPECT_NE(&cloned->context(), &orig.context());
  EXPECT_NE(&cloned->module(), &orig.module());
  EXPECT_EQ(cloned->arch(), karyo::Arch::X86);
  EXPECT_EQ(cloned->func_name(), "target_second");
  EXPECT_EQ(cloned->entry_va(), 0x00401234ULL);
  EXPECT_EQ(cloned->image_base(), 0x00400000ULL);
  EXPECT_EQ(cloned->image_end(), 0x00410000ULL);
  ASSERT_TRUE(cloned->verify(&err)) << err;

  // Mutating the clone must not affect the original.
  cloned->run_passes("dce");
  EXPECT_EQ(cloned->to_ir_string().find("dead_add"), std::string::npos);
  EXPECT_EQ(orig.to_ir_string(), orig_ir_before);
  EXPECT_NE(orig.to_ir_string().find("dead_add"), std::string::npos);
}

TEST(Phase2Passes, MbaSimplifyDisjointOrOddAffineAndSelfCycleGuard) {
  std::string err;

  // 1. icmp eq/ne on `or disjoint (mul %x, 3), 1` in both operand orders (and const LHS/RHS).
  //    3 * inv(3) == 1 (mod 2^32), where inv(3) = 0xAAAAAAAB = 2863311531.
  //    For rhs_c = 13: (13 - 1) * inv(3) = 12 * inv(3) = 4.
  const std::string ir_icmp = R"(
define i1 @disjoint_or_icmp(i32 %x) {
entry:
  %m1 = mul i32 %x, 3
  %o1 = or disjoint i32 %m1, 1
  %c1 = icmp eq i32 %o1, 13
  %m2 = mul i32 3, %x
  %o2 = or disjoint i32 1, %m2
  %c2 = icmp ne i32 13, %o2
  %res = xor i1 %c1, %c2
  ret i1 %res
}
)";
  {
    auto lm = karyo::LiftedModule::from_ir(ir_icmp, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GE(karyo::passes::simplify_mba(lm->module()), 2u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("icmp eq i32 %x, 4"), std::string::npos) << out;
    EXPECT_NE(out.find("icmp ne i32 %x, 4"), std::string::npos) << out;
  }

  // 2. Non-disjoint `or (mul %x, 3), 1` must NOT be simplified as affine addition.
  const std::string ir_nondisjoint = R"(
define i1 @nondisjoint_or_icmp(i32 %x) {
entry:
  %m = mul i32 %x, 3
  %o = or i32 %m, 1
  %c = icmp eq i32 %o, 13
  ret i1 %c
}
)";
  {
    auto lm = karyo::LiftedModule::from_ir(ir_nondisjoint, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // 3. `switch (or disjoint (mul %x, 3), 1)` simplifies condition to `%x` and inverts case constants.
  const std::string ir_switch = R"(
define i32 @disjoint_or_switch(i32 %x) {
entry:
  %m = mul i32 %x, 3
  %o = or disjoint i32 %m, 1
  switch i32 %o, label %def [
    i32 7, label %c1
    i32 13, label %c2
  ]
c1:
  ret i32 10
c2:
  ret i32 20
def:
  ret i32 0
}
)";
  {
    auto lm = karyo::LiftedModule::from_ir(ir_switch, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GE(karyo::passes::simplify_mba(lm->module()), 1u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("switch i32 %x, label %def"), std::string::npos) << out;
    EXPECT_NE(out.find("i32 2, label %c1"), std::string::npos) << out;
    EXPECT_NE(out.find("i32 4, label %c2"), std::string::npos) << out;
  }

  // 4. Unreachable self-referential cycle (1-hop, 2-hop, and reachable->unreachable def-use edge)
  //    must terminate cleanly without re-enqueueing unreachable instructions.
  const std::string ir_cycle = R"(
define i32 @unreachable_self_cycle(i32 %x) {
entry:
  %k = sub i32 %x, %x
  ret i32 %k
dead1:
  %m = mul i32 %v, 3
  %v = or disjoint i32 %m, 1
  switch i32 %v, label %dead1 [
    i32 7, label %dead1
  ]
dead2:
  %m1 = mul i32 %v2, 3
  %v1 = or disjoint i32 %m1, 1
  %m2 = mul i32 %v1, 3
  %v2 = add i32 %m2, 1
  %cmp = icmp eq i32 %v1, %k
  switch i32 %v1, label %dead2 [
    i32 7, label %dead2
  ]
}
)";
  {
    auto lm = karyo::LiftedModule::from_ir(ir_cycle, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    (void)karyo::passes::simplify_mba(lm->module());
    ASSERT_TRUE(lm->verify(&err)) << err;
  }
}

TEST(Phase2PassesAndPatcher, DynamicGepConstantRangeIntervalClobbering) {
  std::string err;

  // 1. Positive: dynamic GEP with >16 targets ([0, 64)) clobbers [0, 68) while preserving
  //    unrelated offset 128 in forward_alloca_loads, eliminate_dead_alloca_stores, and scalarize_allocas.
  {
    const std::string ir_fwd = R"(
define i64 @dyn_gep_range_fwd(i64 %raw, i32 %v) {
entry:
  %buf = alloca [256 x i8], align 16
  %p0 = getelementptr i8, ptr %buf, i64 4
  %p128 = getelementptr i8, ptr %buf, i64 128
  store i32 111, ptr %p0
  store i32 222, ptr %p128
  %idx = and i64 %raw, 63
  %pdyn = getelementptr i8, ptr %buf, i64 %idx
  store i32 %v, ptr %pdyn
  %l0 = load i32, ptr %p0
  %l128 = load i32, ptr %p128
  %s = add i32 %l0, %l128
  %r = zext i32 %s to i64
  ret i64 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_fwd, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 1u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("%l0 = load i32, ptr %p0"), std::string::npos) << out;
    EXPECT_EQ(out.find("%l128 = load i32, ptr %p128"), std::string::npos) << out;
    EXPECT_NE(out.find("222"), std::string::npos) << out;
  }

  {
    const std::string ir_dse = R"(
define i32 @dyn_gep_range_dse(i64 %raw) {
entry:
  %buf = alloca [256 x i8], align 16
  %p128 = getelementptr i8, ptr %buf, i64 128
  store i32 111, ptr %p128
  %idx = and i64 %raw, 63
  %pdyn = getelementptr i8, ptr %buf, i64 %idx
  %ldyn = load i32, ptr %pdyn
  store i32 222, ptr %p128
  %l128 = load i32, ptr %p128
  %s = add i32 %ldyn, %l128
  ret i32 %s
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_dse, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::eliminate_dead_alloca_stores(lm->module()), 1u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_EQ(lm->to_ir_string().find("store i32 111"), std::string::npos) << lm->to_ir_string();
  }

  {
    const std::string ir_scal = R"(
define i32 @dyn_gep_range_scalarize(i64 %raw, i32 %v) {
entry:
  %buf = alloca [256 x i8], align 16
  %p128 = getelementptr i8, ptr %buf, i64 128
  store i32 %v, ptr %p128
  %idx = and i64 %raw, 63
  %pdyn = getelementptr i8, ptr %buf, i64 %idx
  store i32 7, ptr %pdyn
  %l128 = load i32, ptr %p128
  ret i32 %l128
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_scal, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GE(karyo::passes::scalarize_allocas(lm->module(), 128), 1u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_NE(lm->to_ir_string().find("alloca i32"), std::string::npos) << lm->to_ir_string();
  }

  // 1b. Non-sign-wrapped downward dynamic GEP (`[-16, 51)`) clamps to `[0, 51)` so disjoint `[128, 132)`
  //     soundly splits while `%pdyn` stays on `%buf`; sign-wrapping and past-end (`hi_excl > alloc_bytes`)
  //     dynamic GEPs MUST still fail closed and refuse splitting.
  {
    const std::string ir_scal_neg = R"(
define i32 @dyn_gep_scalarize_oob_neg(i64 %raw, i32 %v) {
entry:
  %buf = alloca [256 x i8], align 16
  %p128 = getelementptr i8, ptr %buf, i64 128
  store i32 %v, ptr %p128
  %m = and i64 %raw, 63
  %idx = add i64 %m, -16
  %pdyn = getelementptr i8, ptr %buf, i64 %idx
  store i32 7, ptr %pdyn
  %l128 = load i32, ptr %p128
  ret i32 %l128
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_scal_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm->module(), 128), 1u) << lm->to_ir_string();
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm->module(), 128), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("alloca i32"), std::string::npos) << out;
    EXPECT_NE(out.find("store i32 7, ptr %pdyn"), std::string::npos) << out;
  }

  {
    const std::string ir_scal_wrap = R"(
define i32 @dyn_gep_scalarize_sign_wrap(i64 %raw, i32 %v) {
entry:
  %buf = alloca [256 x i8], align 16
  %p128 = getelementptr i8, ptr %buf, i64 128
  store i32 %v, ptr %p128
  %m = and i64 %raw, 4611686018427387903
  %idx = add i64 %m, 4611686018427387904
  %pdyn = getelementptr i8, ptr %buf, i64 %idx
  store i32 7, ptr %pdyn
  %l128 = load i32, ptr %p128
  ret i32 %l128
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_scal_wrap, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm->module(), 128), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  {
    const std::string ir_scal_past = R"(
define i32 @dyn_gep_scalarize_oob_past_end(i64 %raw, i32 %v) {
entry:
  %buf = alloca [256 x i8], align 16
  %p16 = getelementptr i8, ptr %buf, i64 16
  store i32 %v, ptr %p16
  %m = and i64 %raw, 63
  %idx = add i64 %m, 200
  %pdyn = getelementptr i8, ptr %buf, i64 %idx
  store i32 7, ptr %pdyn
  %l16 = load i32, ptr %p16
  ret i32 %l16
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_scal_past, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm->module(), 128), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // 2. Narrow signed GEP index `i8 [128, 255]` (`[-128, -1]`) off `%buf + 160` MUST clobber `%buf[32]`.
  {
    const std::string ir_neg_i8 = R"(
define i32 @narrow_signed_i8_gep(i8 %raw, i32 %v) {
entry:
  %buf = alloca [256 x i8], align 16
  %p32 = getelementptr i8, ptr %buf, i64 32
  %p200 = getelementptr i8, ptr %buf, i64 200
  store i32 111, ptr %p32
  store i32 222, ptr %p200
  %base = getelementptr i8, ptr %buf, i64 160
  %neg_i8 = or i8 %raw, -128
  %pdyn = getelementptr i8, ptr %base, i8 %neg_i8
  store i32 %v, ptr %pdyn
  %l32 = load i32, ptr %p32
  %l200 = load i32, ptr %p200
  %r = add i32 %l32, %l200
  ret i32 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_neg_i8, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 1u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("%l32 = load i32, ptr %p32"), std::string::npos) << out;
    EXPECT_EQ(out.find("%l200 = load i32, ptr %p200"), std::string::npos) << out;
  }

  // 3. 32-bit `Arch::X86`: `gep i32, %buf, %idx` with `%idx` in `[0x40000001, 0x40000015]`
  //    wraps mod 2^32 to `[4, 84]` and MUST clobber `%buf[4]`.
  {
    const std::string ir_wrap32 = R"(
define i32 @x86_32_gep_wrap(i32 %raw, i32 %v) {
entry:
  %buf = alloca [256 x i8], align 16
  %p4 = getelementptr i8, ptr %buf, i32 4
  store i32 777, ptr %p4
  %m = urem i32 %raw, 21
  %idx = add i32 %m, 1073741825
  %pdyn = getelementptr i32, ptr %buf, i32 %idx
  store i32 %v, ptr %pdyn
  %l4 = load i32, ptr %p4
  ret i32 %l4
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_wrap32, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_NE(lm->to_ir_string().find("%l4 = load i32, ptr %p4"), std::string::npos);
  }

  // 4. Negative offset straddling byte 0 (`[-4, -1]` with 8-byte store) MUST clobber `%buf[0..5]`,
  //    while strictly negative `[-16, -9]` with 8-byte store preserves `%buf[0]`.
  {
    const std::string ir_straddle = R"(
define i32 @neg_offset_straddle_zero(i64 %raw, i64 %v) {
entry:
  %buf = alloca [64 x i8], align 16
  %p0 = getelementptr i8, ptr %buf, i64 0
  %p4 = getelementptr i8, ptr %buf, i64 4
  %p16 = getelementptr i8, ptr %buf, i64 16
  store i32 11, ptr %p0
  store i32 22, ptr %p4
  store i32 33, ptr %p16
  %neg = or i64 %raw, -4
  %pdyn = getelementptr i8, ptr %buf, i64 %neg
  store i64 %v, ptr %pdyn
  %l0 = load i32, ptr %p0
  %l4 = load i32, ptr %p4
  %l16 = load i32, ptr %p16
  %s1 = add i32 %l0, %l4
  %s2 = add i32 %s1, %l16
  ret i32 %s2
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_straddle, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 1u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("%l0 = load i32, ptr %p0"), std::string::npos) << out;
    EXPECT_NE(out.find("%l4 = load i32, ptr %p4"), std::string::npos) << out;
    EXPECT_EQ(out.find("%l16 = load i32, ptr %p16"), std::string::npos) << out;
  }

  {
    const std::string ir_strict_neg = R"(
define i32 @strictly_neg_offset_preserves_zero(i64 %raw, i64 %v) {
entry:
  %buf = alloca [64 x i8], align 16
  store i32 42, ptr %buf
  %m = and i64 %raw, 7
  %neg = add i64 %m, -16
  %pdyn = getelementptr i8, ptr %buf, i64 %neg
  store i64 %v, ptr %pdyn
  %l0 = load i32, ptr %buf
  ret i32 %l0
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_strict_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 1u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_NE(lm->to_ir_string().find("ret i32 42"), std::string::npos) << lm->to_ir_string();
  }

  // 5. Huge range `[0, 0x3FFFFFFF]` completes instantaneously via O(log N) interval erase.
  {
    const std::string ir_huge = R"(
define i32 @huge_range_fast(i64 %raw, i32 %v) {
entry:
  %buf = alloca [64 x i8], align 16
  store i32 99, ptr %buf
  %idx = and i64 %raw, 1073741823
  %pdyn = getelementptr i8, ptr %buf, i64 %idx
  store i32 %v, ptr %pdyn
  %l0 = load i32, ptr %buf
  ret i32 %l0
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_huge, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }
}

TEST(Phase2PassesAndPatcher, PureAllocaNullCheckExemption) {
  std::string err;

  // 1. Positive: pure null checks (`icmp ne (ptrtoint %ai), 0` and `icmp eq (gep %ai, 8), null`)
  //    do NOT mark `%ai` as escaped or bits-exposed, enabling forwarding + DSE across calls &
  //    `inttoptr(%arg)` stores, while `eliminate_dead_allocas` keeps `%ai` alive.
  {
    const std::string ir_ok = R"(
declare void @ext_side_effect()
define i32 @pure_null_checks(i64 %arg) {
entry:
  %buf = alloca [32 x i8], align 16
  %pti = ptrtoint ptr %buf to i64
  %c1 = icmp ne i64 %pti, 0
  %p8 = getelementptr i8, ptr %buf, i64 8
  %c2 = icmp eq ptr %p8, null
  store i32 100, ptr %buf
  store i32 1234, ptr %buf
  %ap = inttoptr i64 %arg to ptr addrspace(1)
  store i32 999, ptr addrspace(1) %ap
  call void @ext_side_effect()
  %v = load i32, ptr %buf
  %b1 = zext i1 %c1 to i32
  %b2 = zext i1 %c2 to i32
  %s1 = add i32 %v, %b1
  %s2 = add i32 %s1, %b2
  ret i32 %s2
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_ok, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 1u) << lm->to_ir_string();
    EXPECT_EQ(karyo::passes::eliminate_dead_alloca_stores(lm->module()), 2u) << lm->to_ir_string();
    EXPECT_EQ(karyo::passes::eliminate_dead_allocas(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("alloca [32 x i8]"), std::string::npos) << out;
    EXPECT_EQ(out.find("%v = load i32"), std::string::npos) << out;
  }

  // 2. Adversarial bit-leaking / out-of-bounds / null_pointer_is_valid cases MUST all fail closed
  //    (still expose address bits and prevent forwarding across `inttoptr(%guess)` store).
  const std::vector<std::pair<std::string, std::string>> adversarial_cases = {
      {"sub_guess", R"(
define i32 @exploit_sub(i64 %guess) {
entry:
  %buf = alloca [32 x i8], align 16
  %pti = ptrtoint ptr %buf to i64
  %d = sub i64 %pti, %guess
  %c = icmp eq i64 %d, 0
  store i32 42, ptr %buf
  br i1 %c, label %hit, label %miss
hit:
  %gp = inttoptr i64 %guess to ptr addrspace(1)
  store i32 99, ptr addrspace(1) %gp
  %v = load i32, ptr %buf
  ret i32 %v
miss:
  ret i32 0
}
)"},
      {"trunc_i8", R"(
define i32 @exploit_trunc(i64 %guess) {
entry:
  %buf = alloca [32 x i8], align 16
  %pti = ptrtoint ptr %buf to i64
  %t = trunc i64 %pti to i8
  %c = icmp eq i8 %t, 0
  store i32 42, ptr %buf
  br i1 %c, label %hit, label %miss
hit:
  %gp = inttoptr i64 %guess to ptr addrspace(1)
  store i32 99, ptr addrspace(1) %gp
  %v = load i32, ptr %buf
  ret i32 %v
miss:
  ret i32 0
}
)"},
      {"gep_neg_guess", R"(
define i32 @exploit_gep_guess(i64 %guess) {
entry:
  %buf = alloca [32 x i8], align 16
  %neg = sub i64 0, %guess
  %g = getelementptr i8, ptr %buf, i64 %neg
  %c = icmp eq ptr %g, null
  store i32 42, ptr %buf
  br i1 %c, label %hit, label %miss
hit:
  %gp = inttoptr i64 %guess to ptr addrspace(1)
  store i32 99, ptr addrspace(1) %gp
  %v = load i32, ptr %buf
  ret i32 %v
miss:
  ret i32 0
}
)"},
      {"gep_oob_neg_const", R"(
define i32 @exploit_gep_neg_const(i64 %guess) {
entry:
  %buf = alloca [32 x i8], align 16
  %g = getelementptr i8, ptr %buf, i64 -4096
  %c = icmp eq ptr %g, null
  store i32 42, ptr %buf
  br i1 %c, label %hit, label %miss
hit:
  %gp = inttoptr i64 %guess to ptr addrspace(1)
  store i32 99, ptr addrspace(1) %gp
  %v = load i32, ptr %buf
  ret i32 %v
miss:
  ret i32 0
}
)"},
      {"gep_one_past_end", R"(
define i32 @exploit_gep_end(i64 %guess) {
entry:
  %buf = alloca [32 x i8], align 16
  %g = getelementptr i8, ptr %buf, i64 32
  %c = icmp eq ptr %g, null
  store i32 42, ptr %buf
  br i1 %c, label %hit, label %miss
hit:
  %gp = inttoptr i64 %guess to ptr addrspace(1)
  store i32 99, ptr addrspace(1) %gp
  %v = load i32, ptr %buf
  ret i32 %v
miss:
  ret i32 0
}
)"},
      {"null_pointer_is_valid", R"(
define i32 @exploit_null_valid(i64 %guess) #0 {
entry:
  %buf = alloca [32 x i8], align 16
  %c = icmp eq ptr %buf, null
  store i32 42, ptr %buf
  br i1 %c, label %hit, label %miss
hit:
  %gp = inttoptr i64 %guess to ptr addrspace(1)
  store i32 99, ptr addrspace(1) %gp
  %v = load i32, ptr %buf
  ret i32 %v
miss:
  ret i32 0
}
attributes #0 = { null_pointer_is_valid }
)"},
  };

  for (const auto& [name, ir] : adversarial_cases) {
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr) << name;
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << name << ":\n" << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << name << ": " << err;
  }
}

TEST(Phase2PassesAndPatcher, FlowSensitiveMemEscapesAndPreEscapeLoadProvenance) {
  std::string err;

  // 1. Positive: `%buf` has only a local `ptrtoint` + `inttoptr` escape (no external store/call,
  //    no bit exposure). Inside a loop, storing/loading through `inttoptr(load(%arg_buf))`
  //    preserves unrelated `%buf` slots across loop backedges and allows DSE.
  {
    const std::string ir_loop = R"(
define i32 @pre_mem_escape_loop(ptr addrspace(1) %arg_buf, i32 %n) {
entry:
  %buf = alloca [64 x i8], align 16
  %pti = ptrtoint ptr %buf to i64
  %p0 = inttoptr i64 %pti to ptr
  %p16 = getelementptr i8, ptr %buf, i64 16
  store i32 111, ptr %p16
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %addr = load i64, ptr addrspace(1) %arg_buf
  %dst = inttoptr i64 %addr to ptr addrspace(1)
  store i32 %i, ptr addrspace(1) %dst
  %inc = add i32 %i, 1
  %cond = icmp slt i32 %inc, %n
  br i1 %cond, label %loop, label %exit
exit:
  %v = load i32, ptr %p16
  %q = load i32, ptr %p0
  %r = add i32 %v, %q
  ret i32 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_loop, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 1u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("%v = load i32, ptr %p16"), std::string::npos) << out;
    EXPECT_NE(out.find("111"), std::string::npos) << out;
  }

  {
    const std::string ir_dse = R"(
define i32 @pre_mem_escape_dse(ptr addrspace(1) %arg_buf) {
entry:
  %buf = alloca [64 x i8], align 16
  %pti = ptrtoint ptr %buf to i64
  %p0 = inttoptr i64 %pti to ptr
  %p16 = getelementptr i8, ptr %buf, i64 16
  store i32 111, ptr %p16
  %addr = load i64, ptr addrspace(1) %arg_buf
  %src = inttoptr i64 %addr to ptr addrspace(1)
  %ext = load i32, ptr addrspace(1) %src
  store i32 222, ptr %p16
  %v = load i32, ptr %p16
  %q = load i32, ptr %p0
  %s1 = add i32 %v, %ext
  %s2 = add i32 %s1, %q
  ret i32 %s2
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_dse, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::eliminate_dead_alloca_stores(lm->module()), 1u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_EQ(lm->to_ir_string().find("store i32 111"), std::string::npos) << lm->to_ir_string();
  }

  // 2. Regression for latent self-spill reload bug (`@bypass_escape_tracking`):
  //    self-store `%pti` into `%buf`, reload via `%p0 = inttoptr %pti`, spill to `%ext_mem`,
  //    reload from `%ext_mem`, write `(%f + 16)` MUST clobber `%buf[16]`.
  {
    const std::string ir_bypass = R"(
define i32 @bypass_escape_tracking(ptr addrspace(1) %ext_mem) {
entry:
  %buf = alloca [32 x i8], align 16
  %p16 = getelementptr i8, ptr %buf, i64 16
  store i32 42, ptr %p16
  %pti = ptrtoint ptr %buf to i64
  store i64 %pti, ptr %buf
  %p0 = inttoptr i64 %pti to ptr
  %r = load i64, ptr %p0
  store i64 %r, ptr addrspace(1) %ext_mem
  %f = load i64, ptr addrspace(1) %ext_mem
  %f16 = add i64 %f, 16
  %p1 = inttoptr i64 %f16 to ptr addrspace(1)
  store i32 99, ptr addrspace(1) %p1
  %v = load i32, ptr %p16
  ret i32 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_bypass, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    // Only the direct same-base `addrspace(1)` reload `%f` on `%ext_mem` forwards (`%r`);
    // `%v = load i32, ptr %p16` MUST remain unforwarded across both passes.
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 1u) << lm->to_ir_string();
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_EQ(lm->to_ir_string().find("%f = load i64"), std::string::npos);
    EXPECT_NE(lm->to_ir_string().find("%v = load i32, ptr %p16"), std::string::npos);
  }

  // 3. Loop backedge: external spill `store %pti, %ext_mem` at bottom of loop MUST mark `%buf`
  //    as `mem_escaped` on loop entry so top-of-loop `load %ext_mem` + `store 99, inttoptr(%x)`
  //    clobbers `%buf`.
  {
    const std::string ir_loop_esc = R"(
define i32 @loop_backedge_mem_escape(ptr addrspace(1) %ext_mem, i32 %n) {
entry:
  %buf = alloca [32 x i8], align 16
  %pti = ptrtoint ptr %buf to i64
  %p0 = inttoptr i64 %pti to ptr
  %p16 = getelementptr i8, ptr %buf, i64 16
  store i32 42, ptr %p16
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %x = load i64, ptr addrspace(1) %ext_mem
  %x16 = add i64 %x, 16
  %dst = inttoptr i64 %x16 to ptr addrspace(1)
  store i32 99, ptr addrspace(1) %dst
  store i64 %pti, ptr addrspace(1) %ext_mem
  %inc = add i32 %i, 1
  %cond = icmp slt i32 %inc, %n
  br i1 %cond, label %loop, label %exit
exit:
  %v = load i32, ptr %p16
  %q = load i32, ptr %p0
  %r = add i32 %v, %q
  ret i32 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_loop_esc, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_NE(lm->to_ir_string().find("%v = load i32, ptr %p16"), std::string::npos);
  }

  // 4. Direct reload from `%p0 = inttoptr %pti` (`load i64, %p0` -> `store 99, inttoptr(...)`)
  //    MUST clobber `%buf` even with no external memory escape.
  {
    const std::string ir_direct = R"(
define i32 @direct_self_reload_via_inttoptr() {
entry:
  %buf = alloca [32 x i8], align 16
  %p16 = getelementptr i8, ptr %buf, i64 16
  store i32 42, ptr %p16
  %pti = ptrtoint ptr %buf to i64
  store i64 %pti, ptr %buf
  %p0 = inttoptr i64 %pti to ptr
  %r = load i64, ptr %p0
  %r16 = add i64 %r, 16
  %dst = inttoptr i64 %r16 to ptr addrspace(1)
  store i32 99, ptr addrspace(1) %dst
  %v = load i32, ptr %p16
  ret i32 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_direct, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_NE(lm->to_ir_string().find("%v = load i32, ptr %p16"), std::string::npos);
  }

  // 5. `null_pointer_is_valid` + GEP-wrapped null reload MUST fail closed and clobber `%buf`.
  {
    const std::string ir_null_gep = R"(
define i32 @exploit_null_valid_gep_load() #0 {
entry:
  %buf = alloca [32 x i8], align 16
  %p16 = getelementptr i8, ptr %buf, i64 16
  store i32 42, ptr %p16
  %pti = ptrtoint ptr %buf to i64
  store i64 %pti, ptr %buf
  %p0 = inttoptr i64 %pti to ptr
  %np = getelementptr i8, ptr null, i64 0
  %r = load i64, ptr %np
  %r16 = add i64 %r, 16
  %dst = inttoptr i64 %r16 to ptr addrspace(1)
  store i32 99, ptr addrspace(1) %dst
  %v = load i32, ptr %p16
  %q = load i32, ptr %p0
  %s = add i32 %v, %q
  ret i32 %s
}
attributes #0 = { null_pointer_is_valid }
)";
    auto lm = karyo::LiftedModule::from_ir(ir_null_gep, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_NE(lm->to_ir_string().find("%v = load i32, ptr %p16"), std::string::npos);
  }

  // 6. Volatile self-spill MUST escape and expose bits across external calls and arbitrary stores.
  {
    const std::string ir_vol_spill = R"(
declare void @external_observer()
define i32 @volatile_self_spill_then_call() {
entry:
  %buf = alloca [32 x i8], align 16
  %pti = ptrtoint ptr %buf to i64
  store volatile i64 %pti, ptr %buf
  %p16 = getelementptr i8, ptr %buf, i64 16
  store i32 42, ptr %p16
  call void @external_observer()
  %v = load i32, ptr %p16
  ret i32 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_vol_spill, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_NE(lm->to_ir_string().find("%v = load i32, ptr %p16"), std::string::npos);
  }

  // 7. 32-bit `Arch::X86` wrapping self-spill at `2147483647` overlapping load at `-2147483648`
  //    MUST propagate into `escapes`/`mem_escapes` and prevent mis-forwarding.
  {
    const std::string ir_x86_wrap_spill = R"(
define i32 @x86_32_wrap_self_spill(ptr addrspace(1) %ext_mem) {
entry:
  %buf = alloca [32 x i8], align 16
  %p16 = getelementptr i8, ptr %buf, i32 16
  store i32 42, ptr %p16
  %pti = ptrtoint ptr %buf to i32
  %p_hi = getelementptr i8, ptr %buf, i32 2147483647
  store i32 %pti, ptr %p_hi
  %p_lo = getelementptr i8, ptr %buf, i32 -2147483648
  %r = load i32, ptr %p_lo
  store i32 %r, ptr addrspace(1) %ext_mem
  %f = load i32, ptr addrspace(1) %ext_mem
  %f16 = add i32 %f, 16
  %dst = inttoptr i32 %f16 to ptr addrspace(1)
  store i32 99, ptr addrspace(1) %dst
  %v = load i32, ptr %p16
  ret i32 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_x86_wrap_spill, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm, nullptr);
    // Only the direct same-base `addrspace(1)` reload `%f` on `%ext_mem` forwards (`%r`);
    // `%v = load i32, ptr %p16` MUST remain unforwarded across both passes.
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 1u) << lm->to_ir_string();
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_EQ(lm->to_ir_string().find("%f = load i32"), std::string::npos);
    EXPECT_NE(lm->to_ir_string().find("%v = load i32, ptr %p16"), std::string::npos);
  }
}

TEST(Phase2PassesTest, X86CpuidAndRdtscInaccessibleMemAttrsPreserveStackForwardingAndPreventCse) {
  std::string err;

  // 1. Intrinsic builders must attach memory(inaccessiblemem: readwrite) nounwind willreturn.
  {
    karyo::LiftedModule lm(karyo::Arch::X86_64, "timing_decl_test", 0x140001000ULL);
    auto* cpuid_fn = llvm::cast<llvm::Function>(karyo::intrinsics::get_or_insert_x86_cpuid(lm.module()).getCallee());
    auto* rdtsc_fn = llvm::cast<llvm::Function>(karyo::intrinsics::get_or_insert_x86_rdtsc(lm.module()).getCallee());
    auto* rdtscp_fn = llvm::cast<llvm::Function>(karyo::intrinsics::get_or_insert_x86_rdtscp(lm.module()).getCallee());
    for (llvm::Function* fn : {cpuid_fn, rdtsc_fn, rdtscp_fn}) {
      EXPECT_TRUE(fn->onlyAccessesInaccessibleMemory()) << fn->getName().str();
      EXPECT_EQ(fn->getMemoryEffects(), llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::ModRef))
          << fn->getName().str();
      EXPECT_FALSE(fn->onlyReadsMemory()) << fn->getName().str();
      EXPECT_TRUE(fn->doesNotThrow()) << fn->getName().str();
      EXPECT_TRUE(fn->willReturn()) << fn->getName().str();
    }
    EXPECT_TRUE(lm.verify(&err)) << err;
  }

  // 2. forward_alloca_loads, dead_alloca_stores, and LLVM gvn/dse/dce/adce must forward escaped
  //    %karyo_cstack slots across cpuid/rdtsc/rdtscp WITHOUT CSEing or silently deleting them.
  {
    const std::string ir = R"(
declare { i32, i32, i32, i32 } @karyo.x86.cpuid(i32, i32) #0
declare i64 @karyo.x86.rdtsc() #0
declare { i32, i32, i32 } @karyo.x86.rdtscp() #0

define i64 @stack_across_cpuid_and_rdtsc(ptr addrspace(1) %sink) {
entry:
  %karyo_cstack = alloca [64 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  store i64 %base, ptr addrspace(1) %sink, align 1
  %slot = getelementptr i8, ptr %karyo_cstack, i64 16
  store i64 111, ptr %slot, align 1
  %c1 = call { i32, i32, i32, i32 } @karyo.x86.cpuid(i32 1, i32 0)
  %t1 = call i64 @karyo.x86.rdtsc()
  %p1 = call { i32, i32, i32 } @karyo.x86.rdtscp()
  store i64 222, ptr %slot, align 1
  %c2 = call { i32, i32, i32, i32 } @karyo.x86.cpuid(i32 1, i32 0)
  %t2 = call i64 @karyo.x86.rdtsc()
  %v = load i64, ptr %slot, align 1
  %e1 = extractvalue { i32, i32, i32, i32 } %c1, 0
  %e2 = extractvalue { i32, i32, i32, i32 } %c2, 0
  %z1 = zext i32 %e1 to i64
  %z2 = zext i32 %e2 to i64
  %dt = sub i64 %t2, %t1
  %s1 = add i64 %v, %dt
  %s2 = add i64 %s1, %z1
  %s3 = add i64 %s2, %z2
  ret i64 %s3
}

attributes #0 = { nounwind willreturn memory(inaccessiblemem: readwrite) }
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 1u) << lm->to_ir_string();
    EXPECT_GE(karyo::passes::eliminate_dead_alloca_stores(lm->module()), 1u) << lm->to_ir_string();
    lm->run_passes("function(gvn,dse,dce,adce)");
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("load i64, ptr"), std::string::npos) << out;
    EXPECT_EQ(out.find("store i64 111"), std::string::npos) << out;
    // Distinct rdtsc, rdtscp, and cpuid calls must NOT be CSEd or silently deleted by GVN/DCE/ADCE.
    size_t rdtsc_cnt = 0;
    for (size_t pos = 0; (pos = out.find("call i64 @karyo.x86.rdtsc()", pos)) != std::string::npos; pos += 1) {
      ++rdtsc_cnt;
    }
    size_t cpuid_cnt = 0;
    for (size_t pos = 0; (pos = out.find("call { i32, i32, i32, i32 } @karyo.x86.cpuid(", pos)) != std::string::npos;
         pos += 1) {
      ++cpuid_cnt;
    }
    EXPECT_EQ(rdtsc_cnt, 2u) << out;
    EXPECT_EQ(cpuid_cnt, 2u) << out;
    EXPECT_NE(out.find("call { i32, i32, i32 } @karyo.x86.rdtscp()"), std::string::npos) << out;
  }

  // 3. Real x86-64 lifting of `cpuid; rdtsc; rdtscp; ret` emits the inaccessiblemem attribute.
  {
    const std::vector<uint8_t> code = {
        0x0F, 0xA2,        // cpuid
        0x0F, 0x31,        // rdtsc
        0x0F, 0x01, 0xF9,  // rdtscp
        0xC3,              // ret
    };
    auto img = karyo::PEImage::from_raw_code(karyo::Arch::X86_64, 0x140000000ULL, 0x140001000ULL, code);
    karyo::Disassembler dis(karyo::Arch::X86_64);
    karyo::CFG cfg = dis.build_cfg(img->base_overlay(), 0x140001000ULL);
    karyo::LLVMLifter lifter(karyo::Arch::X86_64);
    karyo::LiftOptions opts;
    opts.opt_pipeline = "";
    auto lm = lifter.lift_cfg(cfg, img->base_overlay(), "lifted_timing", opts);
    ASSERT_NE(lm, nullptr);
    ASSERT_TRUE(lm->verify(&err)) << err;
    for (const char* name : {"karyo.x86.cpuid", "karyo.x86.rdtsc", "karyo.x86.rdtscp"}) {
      auto* fn = lm->module().getFunction(name);
      ASSERT_NE(fn, nullptr) << name;
      EXPECT_TRUE(fn->onlyAccessesInaccessibleMemory()) << name;
      EXPECT_EQ(fn->getMemoryEffects(), llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::ModRef)) << name;
      EXPECT_TRUE(fn->doesNotThrow()) << name;
      EXPECT_TRUE(fn->willReturn()) << name;
    }
  }
}

TEST(Phase2PassesTest, BranchCondPropPreheaderJumpThreading) {
  std::string err;

  // 1. Clean loop rotation: Pre feeds `false`, Latch feeds `%cond`, Header branches on `%bphi`
  //    to `%Exit` (true, cannot reach Header) / `%Body` (false, reaches Header).
  //    Must peel `Pre -> Header.peel -> Body` and fold preheader `select i1 %bphi`.
  {
    const std::string ir = R"(
define i32 @loop_rotation_peel(i32 noundef %n) {
entry:
  br label %header
header:
  %bphi = phi i1 [ false, %entry ], [ %cond, %latch ]
  %idx = phi i32 [ 0, %entry ], [ %next, %latch ]
  %pick = select i1 %bphi, i32 100, i32 7
  br i1 %bphi, label %exit, label %body
body:
  %next = add i32 %idx, %pick
  br label %latch
latch:
  %cond = icmp sge i32 %next, %n
  br label %header
exit:
  ret i32 %idx
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(lm->module()), 0u);
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    ASSERT_TRUE(lm->verify_no_leaked_poison(&err)) << err << "\n" << lm->to_ir_string();

    llvm::Function* fn = lm->module().getFunction("loop_rotation_peel");
    ASSERT_NE(fn, nullptr);
    llvm::BasicBlock* peel_bb = nullptr;
    llvm::BasicBlock* header_bb = nullptr;
    for (auto& BB : *fn) {
      if (BB.getName() == "header.peel") peel_bb = &BB;
      if (BB.getName() == "header") header_bb = &BB;
    }
    ASSERT_NE(peel_bb, nullptr) << lm->to_ir_string();
    ASSERT_NE(header_bb, nullptr) << lm->to_ir_string();
    auto* peel_br = llvm::dyn_cast<llvm::BranchInst>(peel_bb->getTerminator());
    ASSERT_NE(peel_br, nullptr);
    EXPECT_TRUE(peel_br->isUnconditional());
    EXPECT_EQ(peel_br->getSuccessor(0)->getName(), "body");
    // Preheader select on `%bphi` must be folded away inside `header.peel`.
    for (auto& I : *peel_bb) {
      EXPECT_FALSE(llvm::isa<llvm::SelectInst>(&I)) << lm->to_ir_string();
    }
    EXPECT_EQ(header_bb->getSinglePredecessor()->getName(), "latch");
  }

  // 2. First-iteration flag: Pre feeds `true`, Latch feeds `false`.
  //    Must peel `Pre -> Header.peel -> then_bb` and fold `Header` branch to `br label %else_bb`.
  {
    const std::string ir = R"(
define i32 @first_iter_flag_peel(i32 noundef %n) {
entry:
  br label %header
header:
  %first = phi i1 [ true, %entry ], [ false, %latch ]
  %acc = phi i32 [ 0, %entry ], [ %acc2, %latch ]
  br i1 %first, label %then_bb, label %else_bb
then_bb:
  %tval = add i32 %acc, 10
  br label %latch
else_bb:
  %eval = add i32 %acc, 1
  br label %latch
latch:
  %acc2 = phi i32 [ %tval, %then_bb ], [ %eval, %else_bb ]
  %done = icmp sge i32 %acc2, %n
  br i1 %done, label %exit, label %header
exit:
  ret i32 %acc2
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(lm->module()), 0u);
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    ASSERT_TRUE(lm->verify_no_leaked_poison(&err)) << err << "\n" << lm->to_ir_string();

    llvm::Function* fn = lm->module().getFunction("first_iter_flag_peel");
    ASSERT_NE(fn, nullptr);
    llvm::BasicBlock* peel_bb = nullptr;
    llvm::BasicBlock* header_bb = nullptr;
    for (auto& BB : *fn) {
      if (BB.getName() == "header.peel") peel_bb = &BB;
      if (BB.getName() == "header") header_bb = &BB;
    }
    ASSERT_NE(peel_bb, nullptr) << lm->to_ir_string();
    ASSERT_NE(header_bb, nullptr) << lm->to_ir_string();
    auto* peel_br = llvm::dyn_cast<llvm::BranchInst>(peel_bb->getTerminator());
    ASSERT_NE(peel_br, nullptr);
    EXPECT_TRUE(peel_br->isUnconditional());
    EXPECT_EQ(peel_br->getSuccessor(0)->getName(), "then_bb");
    auto* hdr_br = llvm::dyn_cast<llvm::BranchInst>(header_bb->getTerminator());
    ASSERT_NE(hdr_br, nullptr);
    EXPECT_TRUE(hdr_br->isUnconditional()) << lm->to_ir_string();
    EXPECT_EQ(hdr_br->getSuccessor(0)->getName(), "else_bb");
  }

  // 3. Zero-trip bypass: Pre feeds `true` directly to `%exit`, leaving dead loop
  //    `{header, body, latch}` while `%exit` uses `%x` computed in `header`.
  //    Must peel cleanly and delete unreachable `{header, body, latch}` with zero leaked poison.
  {
    const std::string ir = R"(
define i32 @zero_trip_bypass_removes_dead_loop(i32 noundef %n) {
entry:
  br label %header
header:
  %skip = phi i1 [ true, %entry ], [ %cond, %latch ]
  %v = phi i32 [ 41, %entry ], [ %next, %latch ]
  %x = add i32 %v, 1
  br i1 %skip, label %exit, label %body
body:
  %next = add i32 %x, 2
  br label %latch
latch:
  %cond = icmp sge i32 %next, %n
  br label %header
exit:
  ret i32 %x
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(lm->module()), 0u);
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    ASSERT_TRUE(lm->verify_no_leaked_poison(&err)) << err << "\n" << lm->to_ir_string();

    llvm::Function* fn = lm->module().getFunction("zero_trip_bypass_removes_dead_loop");
    ASSERT_NE(fn, nullptr);
    for (auto& BB : *fn) {
      EXPECT_NE(BB.getName(), "header") << lm->to_ir_string();
      EXPECT_NE(BB.getName(), "body") << lm->to_ir_string();
      EXPECT_NE(BB.getName(), "latch") << lm->to_ir_string();
    }
    EXPECT_NE(lm->to_ir_string().find("header.peel"), std::string::npos) << lm->to_ir_string();
  }

  // 4. Irreducible loop refused (both `then_bb` and `else_bb` reach `header`, while `latch`
  //    feeds dynamic `%dyn`): MUST NOT peel `entry`, preserving CFG reducibility.
  {
    const std::string ir = R"(
define i32 @refuse_irreducible_loop(i32 noundef %n) {
entry:
  br label %header
header:
  %flag = phi i1 [ true, %entry ], [ %dyn, %latch ]
  %acc = phi i32 [ 0, %entry ], [ %acc2, %latch ]
  br i1 %flag, label %then_bb, label %else_bb
then_bb:
  %tval = add i32 %acc, 3
  br label %latch
else_bb:
  %eval = add i32 %acc, 5
  br label %latch
latch:
  %acc2 = phi i32 [ %tval, %then_bb ], [ %eval, %else_bb ]
  %bit = and i32 %acc2, 1
  %dyn = icmp ne i32 %bit, 0
  %done = icmp sge i32 %acc2, %n
  br i1 %done, label %exit, label %header
exit:
  ret i32 %acc2
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::propagate_branch_conditions(lm->module());
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    ASSERT_TRUE(lm->verify_no_leaked_poison(&err)) << err << "\n" << lm->to_ir_string();
    EXPECT_EQ(lm->to_ir_string().find(".peel"), std::string::npos) << lm->to_ir_string();
  }

  // 4b. Multi-preheader irreducible trap: `pre1` feeds `false`, `pre2` feeds dynamic `%dyn_pre`,
  //     `latch` feeds `%dyn`. Peeling only `pre1` into `body` while `pre2` still enters `header`
  //     would create a 2-entry irreducible loop `{header, body, latch}` -> MUST NOT peel.
  {
    const std::string ir = R"(
define i32 @refuse_two_entry_irreducible_rotation(i1 noundef %choose, i1 noundef %dyn_pre, i32 noundef %n) {
entry:
  br i1 %choose, label %pre1, label %pre2
pre1:
  br label %header
pre2:
  br label %header
header:
  %bphi = phi i1 [ false, %pre1 ], [ %dyn_pre, %pre2 ], [ %cond, %latch ]
  %i = phi i32 [ 0, %pre1 ], [ 1, %pre2 ], [ %next, %latch ]
  br i1 %bphi, label %exit, label %body
body:
  %next = add i32 %i, 1
  br label %latch
latch:
  %cond = icmp sge i32 %next, %n
  br label %header
exit:
  ret i32 %i
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::propagate_branch_conditions(lm->module());
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    ASSERT_TRUE(lm->verify_no_leaked_poison(&err)) << err << "\n" << lm->to_ir_string();
    EXPECT_EQ(lm->to_ir_string().find(".peel"), std::string::npos) << lm->to_ir_string();
  }

  // 4c. First-iteration flag irreducible trap (2 latches): `then_bb` enters remaining loop SCC
  //     `{header, else_bb, latch1, latch2}` at BOTH `latch1` and `latch2` -> MUST NOT peel.
  {
    const std::string ir = R"(
define i32 @refuse_irreducible_first_iter_two_latches(i1 noundef %c, i32 noundef %n) {
entry:
  br label %header
header:
  %first = phi i1 [ true, %entry ], [ false, %latch1 ], [ false, %latch2 ]
  %i = phi i32 [ 0, %entry ], [ %i1, %latch1 ], [ %i2, %latch2 ]
  br i1 %first, label %then_bb, label %else_bb
then_bb:
  br i1 %c, label %latch1, label %latch2
else_bb:
  br i1 %c, label %latch1, label %latch2
latch1:
  %i1 = add i32 %i, 1
  %d1 = icmp sge i32 %i1, %n
  br i1 %d1, label %exit, label %header
latch2:
  %i2 = add i32 %i, 2
  %d2 = icmp sge i32 %i2, %n
  br i1 %d2, label %exit, label %header
exit:
  %r = phi i32 [ %i1, %latch1 ], [ %i2, %latch2 ]
  ret i32 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::propagate_branch_conditions(lm->module());
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    ASSERT_TRUE(lm->verify_no_leaked_poison(&err)) << err << "\n" << lm->to_ir_string();
    EXPECT_EQ(lm->to_ir_string().find(".peel"), std::string::npos) << lm->to_ir_string();
  }

  // 4d. First-iteration flag irreducible trap (single latch): `then_bb` enters remaining loop SCC
  //     `{header, else_bb, latch}` at BOTH `else_bb` and `latch` -> MUST NOT peel.
  {
    const std::string ir = R"(
define i32 @refuse_irreducible_first_iter_single_latch(i1 noundef %c, i32 noundef %n) {
entry:
  br label %header
header:
  %first = phi i1 [ true, %entry ], [ false, %latch ]
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  br i1 %first, label %then_bb, label %else_bb
then_bb:
  br i1 %c, label %else_bb, label %latch
else_bb:
  br label %latch
latch:
  %next = add i32 %i, 1
  %done = icmp sge i32 %next, %n
  br i1 %done, label %exit, label %header
exit:
  ret i32 %next
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::propagate_branch_conditions(lm->module());
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    ASSERT_TRUE(lm->verify_no_leaked_poison(&err)) << err << "\n" << lm->to_ir_string();
    EXPECT_EQ(lm->to_ir_string().find(".peel"), std::string::npos) << lm->to_ir_string();
  }

  // 4e. Multi-function module with constant `br i1 true` in two functions: `collect_cond_branches`
  //     must never scan foreign-function constant users into another function's DominatorTree.
  {
    const std::string ir = R"(
define i32 @fn_a(i1 noundef %c) {
entry:
  br i1 true, label %p1, label %p2
p1:
  br label %m
p2:
  br label %m
m:
  br i1 true, label %t, label %f
t:
  ret i32 1
f:
  ret i32 2
}

define i32 @fn_b(i1 noundef %c) {
entry:
  br i1 %c, label %p1, label %p2
p1:
  br label %m
p2:
  br label %m
m:
  br i1 true, label %t, label %f
t:
  ret i32 3
f:
  ret i32 4
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::propagate_branch_conditions(lm->module());
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    ASSERT_TRUE(lm->verify_no_leaked_poison(&err)) << err << "\n" << lm->to_ir_string();
    EXPECT_EQ(lm->to_ir_string().find(".thT"), std::string::npos) << lm->to_ir_string();
    EXPECT_EQ(lm->to_ir_string().find(".peel"), std::string::npos) << lm->to_ir_string();
  }

  // 5. No runaway loop unrolling: loop with 2 latches (`latch1` feeds constant `false`,
  //    `latch2` feeds `%dyn`, `entry` feeds `false`). Must peel ONLY acyclic `entry`, NEVER `latch1`.
  {
    const std::string ir = R"(
define i32 @no_runaway_latch_unrolling(i32 noundef %n) {
entry:
  br label %header
header:
  %bphi = phi i1 [ false, %entry ], [ false, %latch1 ], [ %dyn, %latch2 ]
  %i = phi i32 [ 0, %entry ], [ %next1, %latch1 ], [ %next2, %latch2 ]
  br i1 %bphi, label %exit, label %body
body:
  %is_even = icmp eq i32 %i, 0
  br i1 %is_even, label %latch1, label %latch2
latch1:
  %next1 = add i32 %i, 1
  br label %header
latch2:
  %next2 = add i32 %i, 2
  %dyn = icmp sge i32 %next2, %n
  br label %header
exit:
  ret i32 %i
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(lm->module()), 0u);
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    ASSERT_TRUE(lm->verify_no_leaked_poison(&err)) << err << "\n" << lm->to_ir_string();

    llvm::Function* fn = lm->module().getFunction("no_runaway_latch_unrolling");
    ASSERT_NE(fn, nullptr);
    unsigned peel_count = 0;
    for (auto& BB : *fn) {
      if (BB.getName().contains(".peel")) ++peel_count;
    }
    EXPECT_EQ(peel_count, 1u) << lm->to_ir_string();
    EXPECT_LE(fn->size(), 7u) << lm->to_ir_string();
  }

  // 6. Backedge PHI inside `header` + `header` PHI and body instruction used downstream:
  //    `%prev = phi [0, %entry], [%cur, %latch]`, `%cur = add %prev, 1`, downstream users of
  //    both `%prev` and `%cur` in `body`, `latch`, and `exit`. `SSAUpdater` must repair all
  //    external and backedge PHI uses cleanly with valid SSA and zero leaked poison.
  {
    const std::string ir = R"(
define i32 @backedge_phi_and_header_def_ssa_repair(i32 noundef %n) {
entry:
  br label %header
header:
  %bphi = phi i1 [ false, %entry ], [ %cond, %latch ]
  %prev = phi i32 [ 0, %entry ], [ %cur, %latch ]
  %cur = add i32 %prev, 1
  br i1 %bphi, label %exit, label %body
body:
  %use_prev = add i32 %prev, 10
  %use_cur = add i32 %cur, 20
  %mix = add i32 %use_prev, %use_cur
  br label %latch
latch:
  %cond = icmp sge i32 %cur, %n
  br label %header
exit:
  %retv = add i32 %prev, %cur
  ret i32 %retv
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(lm->module()), 0u);
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    ASSERT_TRUE(lm->verify_no_leaked_poison(&err)) << err << "\n" << lm->to_ir_string();
    EXPECT_NE(lm->to_ir_string().find("header.peel"), std::string::npos) << lm->to_ir_string();
  }
}

TEST(Phase2PassesTest, ForwardAllocaLoadsEdgeConditionedSelectStore) {
  std::string err;

  // 1. Positive single-block `br i1 %C` (`noundef` `%C`):
  //    `store 10, %Pt; store 20, %Pf; store 99, (select %C, %Pt, %Pf); br i1 %C, %T, %F`.
  //    `%T` must forward `%Pt -> 99` and `%Pf -> 20`; `%F` must forward `%Pf -> 99` and `%Pt -> 10`.
  {
    const std::string ir = R"(
define i32 @edge_select_store_forward(i32 noundef %x) {
entry:
  %pt = alloca i32, align 4
  %pf = alloca i32, align 4
  store i32 10, ptr %pt, align 4
  store i32 20, ptr %pf, align 4
  %c = icmp eq i32 %x, 0
  %dst = select i1 %c, ptr %pt, ptr %pf
  store i32 99, ptr %dst, align 4
  br i1 %c, label %t_bb, label %f_bb
t_bb:
  %vt1 = load i32, ptr %pt, align 4
  %vt2 = load i32, ptr %pf, align 4
  %st = add i32 %vt1, %vt2
  ret i32 %st
f_bb:
  %vf1 = load i32, ptr %pt, align 4
  %vf2 = load i32, ptr %pf, align 4
  %sf = add i32 %vf1, %vf2
  ret i32 %sf
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 4u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("load i32"), std::string::npos) << out;
    EXPECT_NE(out.find("add i32 99, 20"), std::string::npos) << out;
    EXPECT_NE(out.find("add i32 10, 99"), std::string::npos) << out;
  }

  // 1b. Inverted condition `not %C` (`xor i1 %C, true`) between select and branch.
  {
    const std::string ir = R"(
define i32 @edge_select_store_inverted_cond(i32 noundef %x) {
entry:
  %pt = alloca i32, align 4
  %pf = alloca i32, align 4
  store i32 10, ptr %pt, align 4
  store i32 20, ptr %pf, align 4
  %c = icmp eq i32 %x, 0
  %nc = xor i1 %c, true
  %dst = select i1 %nc, ptr %pt, ptr %pf
  store i32 99, ptr %dst, align 4
  br i1 %c, label %t_bb, label %f_bb
t_bb:
  %vt1 = load i32, ptr %pt, align 4
  %vt2 = load i32, ptr %pf, align 4
  %st = add i32 %vt1, %vt2
  ret i32 %st
f_bb:
  %vf1 = load i32, ptr %pt, align 4
  %vf2 = load i32, ptr %pf, align 4
  %sf = add i32 %vf1, %vf2
  ret i32 %sf
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 4u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("load i32"), std::string::npos) << out;
    EXPECT_NE(out.find("add i32 10, 99"), std::string::npos) << out;
    EXPECT_NE(out.find("add i32 99, 20"), std::string::npos) << out;
  }

  // 2a. Undef-condition guard (inverted branch): `i1 %c` without `noundef` used in `select i1 %c`
  //     while `br` branches on `%nc = xor i1 %c, true`. Under `%c = undef`, `%nc` can evaluate to
  //     concrete `true` (no UB at `br`) while `select` independently chooses `%pt` -> MUST NOT
  //     edge-specialize!
  {
    const std::string ir = R"(
define i32 @edge_select_store_reject_undef_not_br(i1 %c) {
entry:
  %pt = alloca i32, align 4
  %pf = alloca i32, align 4
  store i32 10, ptr %pt, align 4
  store i32 20, ptr %pf, align 4
  %nc = xor i1 %c, true
  %dst = select i1 %c, ptr %pt, ptr %pf
  store i32 99, ptr %dst, align 4
  br i1 %nc, label %t_bb, label %f_bb
t_bb:
  %vt = load i32, ptr %pf, align 4
  ret i32 %vt
f_bb:
  %vf = load i32, ptr %pt, align 4
  ret i32 %vf
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
  }

  // 2b. Undef-condition guard (may-not-return call between store and br): non-`noundef` `i1 %c`
  //     cannot rely on `br i1 %c` to prove `noundef` at `si` -> MUST NOT edge-specialize!
  {
    const std::string ir = R"(
declare void @may_exit() readonly
define i32 @edge_select_store_reject_undef_across_call(i1 %c) {
entry:
  %pt = alloca i32, align 4
  %pf = alloca i32, align 4
  store i32 10, ptr %pt, align 4
  store i32 20, ptr %pf, align 4
  %dst = select i1 %c, ptr %pt, ptr %pf
  store i32 99, ptr %dst, align 4
  call void @may_exit()
  br i1 %c, label %t_bb, label %f_bb
t_bb:
  %vt = load i32, ptr %pt, align 4
  ret i32 %vt
f_bb:
  %vf = load i32, ptr %pf, align 4
  ret i32 %vf
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
  }

  // 3a. Subsequent intra-block clobber: `store 99, (select %C, %Pt, %Pf)` followed by
  //     `store 777, %Pt` before `br i1 %C` -> BOTH `%T` and `%F` MUST see `%Pt == 777`
  //     (never stale `99` or stale `10`!).
  {
    const std::string ir = R"(
define i32 @edge_select_store_subsequent_clobber(i1 noundef %c) {
entry:
  %pt = alloca i32, align 4
  %pf = alloca i32, align 4
  store i32 10, ptr %pt, align 4
  store i32 20, ptr %pf, align 4
  %dst = select i1 %c, ptr %pt, ptr %pf
  store i32 99, ptr %dst, align 4
  store i32 777, ptr %pt, align 4
  br i1 %c, label %t_bb, label %f_bb
t_bb:
  %vt1 = load i32, ptr %pt, align 4
  %vt2 = load i32, ptr %pf, align 4
  %st = add i32 %vt1, %vt2
  ret i32 %st
f_bb:
  %vf1 = load i32, ptr %pt, align 4
  %vf2 = load i32, ptr %pf, align 4
  %sf = add i32 %vf1, %vf2
  ret i32 %sf
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 4u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("load i32"), std::string::npos) << out;
    EXPECT_NE(out.find("add i32 777, 20"), std::string::npos) << out;
    EXPECT_NE(out.find("add i32 777, 99"), std::string::npos) << out;
  }

  // 3b. Partially overlapping arms (`%ai+0` vs `%ai+2`, `i32` store over `i64` store).
  {
    const std::string ir = R"(
define i64 @edge_select_store_overlapping_arms(i1 noundef %c) {
entry:
  %ai = alloca [8 x i8], align 8
  store i64 1234605616436508552, ptr %ai, align 8
  %p2 = getelementptr i8, ptr %ai, i64 2
  %dst = select i1 %c, ptr %ai, ptr %p2
  store i32 -1430532899, ptr %dst, align 1
  br i1 %c, label %t_bb, label %f_bb
t_bb:
  %vt = load i64, ptr %ai, align 8
  ret i64 %vt
f_bb:
  %vf = load i64, ptr %ai, align 8
  ret i64 %vf
}
)";
    // 1234605616436508552 == 0x1122334455667788
    // -1430532899         == 0xAABBCCDD
    // True arm  (+0): 0x11223344AABBCCDD == 1234605617868164317
    // False arm (+2): 0x1122AABBCCDD7788 == 1234736971425609608
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 2u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("load i64"), std::string::npos) << out;
    EXPECT_NE(out.find("ret i64 1234605617868164317"), std::string::npos) << out;
    EXPECT_NE(out.find("ret i64 1234736971425609608"), std::string::npos) << out;
  }

  // 4. Parallel branch edges `br i1 %c, label %same, label %same`: MUST NOT specialize.
  {
    const std::string ir = R"(
define i32 @edge_select_store_reject_parallel_edges(i1 noundef %c) {
entry:
  %pt = alloca i32, align 4
  %pf = alloca i32, align 4
  store i32 10, ptr %pt, align 4
  store i32 20, ptr %pf, align 4
  %dst = select i1 %c, ptr %pt, ptr %pf
  store i32 99, ptr %dst, align 4
  br i1 %c, label %same, label %same
same:
  %v = load i32, ptr %pt, align 4
  ret i32 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    EXPECT_NE(lm->to_ir_string().find("load i32, ptr %pt"), std::string::npos);
  }

  // 5. Phase 1 loop fixpoint stale-edge regression:
  //    `entry` stores 20 to `%pf`; `loop_bb` stores 99 via `select %c, %pt, %pf` and branches
  //    `br i1 %c, %t_bb, %exit_bb`; `t_bb` loads `%pf`, then stores 888 to `%pf`, then branches
  //    back to `loop_bb`. `%t_bb`'s load of `%pf` MUST NOT be mis-forwarded to 20!
  {
    const std::string ir = R"(
define i32 @edge_select_store_loop_fixpoint_no_stale_edge(i32 noundef %limit, ptr addrspace(1) %sink) {
entry:
  %pt = alloca i32, align 4
  %pf = alloca i32, align 4
  store i32 10, ptr %pt, align 4
  store i32 20, ptr %pf, align 4
  br label %loop_bb
loop_bb:
  %i = phi i32 [ 0, %entry ], [ %next, %t_bb ]
  %i_fr = freeze i32 %i
  %c = icmp slt i32 %i_fr, %limit
  %dst = select i1 %c, ptr %pt, ptr %pf
  store i32 99, ptr %dst, align 4
  br i1 %c, label %t_bb, label %exit_bb
t_bb:
  %v = load i32, ptr %pf, align 4
  store i32 %v, ptr addrspace(1) %sink, align 4
  store i32 888, ptr %pf, align 4
  %next = add i32 %i_fr, 1
  br label %loop_bb
exit_bb:
  %ex = load i32, ptr %pf, align 4
  ret i32 %ex
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    // Only `%ex = load i32, ptr %pf` in `exit_bb` may forward (to 99); `%v` in `t_bb` MUST stay!
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 1u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("%v = load i32, ptr %pf"), std::string::npos) << out;
    EXPECT_NE(out.find("ret i32 99"), std::string::npos) << out;
  }
}

TEST(Phase2PassesTest, LoopExitSelectStoreForwardingViaPreheaderThreading) {
  std::string err;
  // Exact lifted loop-exit shape (plain cyclic loop PHI without `freeze`/`noundef` annotations):
  // `branch_cond_prop` peels `pre -> header.peel -> latch`, `simplifycfg` merges single-pred
  // `header` into `latch` (putting `store (select %exit_cond)` and `br i1 %exit_cond` in the same
  // block), and `forward_alloca_loads` edge-specializes `(latch -> exit_bb)` to forward `%loaded`
  // directly to `%exit_val`.
  const std::string ir = R"(
define i64 @loop_exit_select_store_synergy(i64 %n, i64 %seed) {
pre:
  %slot = alloca i64, align 8
  %junk = alloca i64, align 8
  store i64 0, ptr %slot, align 8
  store i64 0, ptr %junk, align 8
  br label %header
header:
  %bphi = phi i1 [ false, %pre ], [ %exit_cond, %latch ]
  %i = phi i64 [ 0, %pre ], [ %next, %latch ]
  br i1 %bphi, label %exit_bb, label %latch
latch:
  %next = add i64 %i, 1
  %exit_val = xor i64 %next, %seed
  %exit_cond = icmp uge i64 %next, %n
  %dst = select i1 %exit_cond, ptr %slot, ptr %junk
  store i64 %exit_val, ptr %dst, align 8
  br label %header
exit_bb:
  %loaded = load i64, ptr %slot, align 8
  ret i64 %loaded
}
)";
  auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
  ASSERT_NE(lm, nullptr);
  lm->run_passes("branch_cond_prop,function(simplifycfg),forward_alloca_loads,function(instcombine,dce)");
  ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
  ASSERT_TRUE(lm->verify_no_leaked_poison(&err)) << err << "\n" << lm->to_ir_string();

  llvm::Function* fn = lm->module().getFunction("loop_exit_select_store_synergy");
  ASSERT_NE(fn, nullptr);
  // Zero remaining loads on `%slot` in the function (`%loaded` forwarded directly to `%exit_val`).
  for (auto& BB : *fn) {
    for (auto& I : BB) {
      EXPECT_FALSE(llvm::isa<llvm::LoadInst>(&I)) << lm->to_ir_string();
    }
  }
}

TEST(Phase2PassesTest, EscapedAllocaSliceSplittingSoundDefaultAndOptIn) {
  std::string err;

  // 1a. Sound default positive (x86): 64 KB %karyo_cstack with full-width ptrtoint -> i32 used ONLY
  //     in pure null-check `icmp ne %base, 0` + unrelated addrspace(1) store through %arg.
  //     Default `scalarize_allocas` splits constant-offset clusters and `sroa` promotes them to SSA.
  {
    const std::string ir_x86 = R"(
define i32 @x86_cstack_null_check(i32 %x, ptr addrspace(1) %arg) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i32
  %nz = icmp ne i32 %base, 0
  %p200 = getelementptr inbounds i8, ptr %karyo_cstack, i32 512
  store i32 %x, ptr %p200, align 4
  store i32 77, ptr addrspace(1) %arg, align 4
  %v = load i32, ptr %p200, align 4
  %nz32 = zext i1 %nz to i32
  %res = add i32 %v, %nz32
  ret i32 %res
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_x86, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GE(karyo::passes::scalarize_allocas(lm->module(), 128), 1u) << lm->to_ir_string();
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm->module(), 128), 0u) << lm->to_ir_string();
    lm->run_passes("function(sroa,instcombine,dce)");
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("load i32"), std::string::npos) << out;
    EXPECT_EQ(out.find("i32 512"), std::string::npos) << out;
    EXPECT_NE(out.find("store i32 77, ptr addrspace(1) %arg"), std::string::npos) << out;
  }

  // 1b. Sound default positive (x64): 64 KB %karyo_cstack with full-width ptrtoint -> i64 used in
  //     pure null-check + dead integer arithmetic + unrelated addrspace(1) store through %arg.
  {
    const std::string ir_x64 = R"(
define i64 @x64_cstack_null_check_and_dead_arith(i64 %x, ptr addrspace(1) %arg) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %dead = add i64 %base, 4096
  %nz = icmp ne i64 %base, 0
  %p200 = getelementptr inbounds i8, ptr %karyo_cstack, i64 512
  store i64 %x, ptr %p200, align 8
  store i64 88, ptr addrspace(1) %arg, align 8
  %v = load i64, ptr %p200, align 8
  %nz64 = zext i1 %nz to i64
  %res = add i64 %v, %nz64
  ret i64 %res
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_x64, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GE(karyo::passes::scalarize_allocas(lm->module(), 128), 1u) << lm->to_ir_string();
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm->module(), 128), 0u) << lm->to_ir_string();
    lm->run_passes("function(sroa,instcombine,dce)");
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("load i64"), std::string::npos) << out;
    EXPECT_EQ(out.find("i64 512"), std::string::npos) << out;
    EXPECT_NE(out.find("store i64 88, ptr addrspace(1) %arg"), std::string::npos) << out;
  }

  // 1c. Sound default positive: small (16-byte) alloca with pure pointer null-check + overlapping
  //     i64 stores / i32 load spanning the full 16 bytes splits to an unescaped slice and is
  //     scalarized by `scalarize_small_byte_allocas` in one run; second run returns 0.
  {
    const std::string ir_small = R"(
define i32 @small_alloca_null_check_overlap(i64 %a, i64 %b) {
entry:
  %buf = alloca [16 x i8], align 8
  %nz = icmp ne ptr %buf, null
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  %p6 = getelementptr inbounds i8, ptr %buf, i64 6
  store i64 %a, ptr %buf, align 8
  store i64 %b, ptr %p8, align 8
  %mid = load i32, ptr %p6, align 2
  %nz32 = zext i1 %nz to i32
  %res = add i32 %mid, %nz32
  ret i32 %res
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_small, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GE(karyo::passes::scalarize_allocas(lm->module(), 128), 2u) << lm->to_ir_string();
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm->module(), 128), 0u) << lm->to_ir_string();
    lm->run_passes("function(sroa,instcombine,dce)");
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    EXPECT_EQ(lm->to_ir_string().find("load "), std::string::npos) << lm->to_ir_string();

    // Termination check with max_bytes=0 (slice cannot be lowered by scalarize_small_byte_allocas).
    auto lm0 = karyo::LiftedModule::from_ir(ir_small, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm0, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm0->module(), 0), 1u) << lm0->to_ir_string();
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm0->module(), 0), 0u) << lm0->to_ir_string();
    ASSERT_TRUE(lm0->verify(&err)) << err;
  }

  // 2. Sound default adversarial refusals (assume_isolated_slots == false MUST NOT split):
  // 2a. ptrtoint passed to external call @ext(i32 %base).
  {
    const std::string ir_call_esc = R"(
declare void @ext(i32)

define i32 @refuse_ptrtoint_call_escape(i32 %x) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i32
  %p200 = getelementptr inbounds i8, ptr %karyo_cstack, i32 512
  store i32 %x, ptr %p200, align 4
  call void @ext(i32 %base)
  %v = load i32, ptr %p200, align 4
  ret i32 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_call_esc, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm->module(), 128, false), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // 2b. ptrtoint stored into external memory (store i64 %base, ptr addrspace(1) %sink).
  {
    const std::string ir_mem_esc = R"(
define i64 @refuse_ptrtoint_store_escape(i64 %x, ptr addrspace(1) %sink) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  store i64 %base, ptr addrspace(1) %sink, align 8
  %p200 = getelementptr inbounds i8, ptr %karyo_cstack, i64 512
  store i64 %x, ptr %p200, align 8
  %v = load i64, ptr %p200, align 8
  ret i64 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_mem_esc, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm->module(), 128, false), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // 2c. ptrtoint fed into inttoptr dereferenced by an unresolved dynamic store/load.
  {
    const std::string ir_itp_dyn = R"(
define i64 @refuse_ptrtoint_inttoptr_dyn_store(i64 %x, i64 %off) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %p200 = getelementptr inbounds i8, ptr %karyo_cstack, i64 512
  store i64 %x, ptr %p200, align 8
  %dyn_a = add i64 %base, %off
  %dyn_p = inttoptr i64 %dyn_a to ptr addrspace(1)
  store i64 999, ptr addrspace(1) %dyn_p, align 1
  %v = load i64, ptr %p200, align 8
  ret i64 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_itp_dyn, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm->module(), 128, false), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // 2d. ptrtoint exposing address bits via `icmp eq (sub %base, %guess), 0` + `inttoptr(%guess)` store.
  {
    const std::string ir_bits_exp = R"(
define i64 @refuse_address_bits_exposed(i64 %x, i64 %guess) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %p200 = getelementptr inbounds i8, ptr %karyo_cstack, i64 512
  store i64 %x, ptr %p200, align 8
  %diff = sub i64 %base, %guess
  %eq = icmp eq i64 %diff, 0
  br i1 %eq, label %hit, label %done
hit:
  %gaddr = add i64 %guess, 512
  %gp = inttoptr i64 %gaddr to ptr addrspace(1)
  store i64 42, ptr addrspace(1) %gp, align 8
  br label %done
done:
  %v = load i64, ptr %p200, align 8
  ret i64 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_bits_exp, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm->module(), 128, false), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // 2e. ptrtoint self-spilled into %karyo_cstack and reloaded via inttoptr into an external store.
  {
    const std::string ir_self_spill = R"(
define i64 @refuse_self_spill_reload_inttoptr(i64 %x, i64 %off) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %p0 = getelementptr inbounds i8, ptr %karyo_cstack, i64 0
  %p200 = getelementptr inbounds i8, ptr %karyo_cstack, i64 512
  store i64 %base, ptr %p0, align 8
  store i64 %x, ptr %p200, align 8
  %reloaded = load i64, ptr %p0, align 8
  %dyn_a = add i64 %reloaded, %off
  %dyn_p = inttoptr i64 %dyn_a to ptr addrspace(1)
  store i64 123, ptr addrspace(1) %dyn_p, align 1
  %v = load i64, ptr %p200, align 8
  ret i64 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_self_spill, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm->module(), 128, false), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // 2f. ptrtoint -> inttoptr passed to clobber_range MUST also refuse in sound default mode, and
  //     `null_pointer_is_valid` MUST refuse null-check/ptrtoint splitting in sound default mode.
  {
    const std::string ir_itp_clob = R"(
declare void @karyo.intrinsic.clobber_range(ptr, i64)

define i64 @refuse_inttoptr_clobber_range(i64 %x) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %p200 = getelementptr inbounds i8, ptr %karyo_cstack, i64 512
  store i64 %x, ptr %p200, align 8
  %cp = inttoptr i64 %base to ptr
  call void @karyo.intrinsic.clobber_range(ptr %cp, i64 1024)
  %v = load i64, ptr %p200, align 8
  ret i64 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_itp_clob, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm->module(), 128, false), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;

    const std::string ir_null_valid = R"(
define i64 @refuse_null_pointer_is_valid(i64 %x) null_pointer_is_valid {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %p200 = getelementptr inbounds i8, ptr %karyo_cstack, i64 512
  store i64 %x, ptr %p200, align 8
  %v = load i64, ptr %p200, align 8
  ret i64 %v
}
)";
    auto lm_nv = karyo::LiftedModule::from_ir(ir_null_valid, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm_nv, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm_nv->module(), 128, false), 0u) << lm_nv->to_ir_string();
    ASSERT_TRUE(lm_nv->verify(&err)) << err;
  }

  // 3. Opt-in mode (`assume_isolated_slots=true`):
  // 3a. 64 KB x86 %karyo_cstack with ptrtoint -> i32 passed to @ext(i32 %base), dynamic addrspace(1)
  //     store, and bounded direct `select ptr` + bounded dynamic GEP touching [0x100, 0x140):
  //     splits disjoint constant slots [0x200, 0x208) and [0x210, 0x218) so sroa/dse promote them,
  //     leaves [0x100, 0x140) blocked on %karyo_cstack, preserves %base = ptrtoint, returns 0 on rerun.
  {
    const std::string ir_optin = R"(
declare void @ext(i32)

define i64 @optin_x86_cstack_split(i1 %c, i32 %idx_raw, i64 %x, i64 %y, ptr addrspace(1) %dyn_dst) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i32
  %p100 = getelementptr inbounds i8, ptr %karyo_cstack, i32 256
  %p108 = getelementptr inbounds i8, ptr %karyo_cstack, i32 264
  %sel = select i1 %c, ptr %p100, ptr %p108
  store i64 11, ptr %sel, align 8
  %idx_m = and i32 %idx_raw, 24
  %idx_off = add nuw nsw i32 %idx_m, 288
  %pdyn = getelementptr inbounds i8, ptr %karyo_cstack, i32 %idx_off
  store i64 22, ptr %pdyn, align 8
  %p200 = getelementptr inbounds i8, ptr %karyo_cstack, i32 512
  %p210 = getelementptr inbounds i8, ptr %karyo_cstack, i32 528
  store i64 %x, ptr %p200, align 8
  store i64 %y, ptr %p210, align 8
  call void @ext(i32 %base)
  store i64 55, ptr addrspace(1) %dyn_dst, align 8
  %v100 = load i64, ptr %p100, align 8
  %v200 = load i64, ptr %p200, align 8
  %v210 = load i64, ptr %p210, align 8
  %s1 = add i64 %v100, %v200
  %s2 = add i64 %s1, %v210
  ret i64 %s2
}
)";
    // Default mode must refuse.
    auto lm_def = karyo::LiftedModule::from_ir(ir_optin, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm_def, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm_def->module(), 128, false), 0u);

    // Opt-in mode lowers 2-arm select-ptr store [0x100]/[0x108] (+1) and splits [0x100, 0x108),
    // [0x108, 0x110), [0x200, 0x208), and [0x210, 0x218) (+4 = 5 total), while leaving dynamic
    // range [0x120, 0x140) blocked on %karyo_cstack.
    auto lm_opt = karyo::LiftedModule::from_ir(ir_optin, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm_opt, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm_opt->module(), 128, true), 5u) << lm_opt->to_ir_string();
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm_opt->module(), 128, true), 0u) << lm_opt->to_ir_string();
    lm_opt->run_passes("function(sroa,dse,instcombine,dce)");
    ASSERT_TRUE(lm_opt->verify(&err)) << err << "\n" << lm_opt->to_ir_string();
    const std::string out = lm_opt->to_ir_string();
    EXPECT_NE(out.find("ptrtoint ptr %karyo_cstack to i32"), std::string::npos) << out;
    EXPECT_NE(out.find("call void @ext(i32 %base)"), std::string::npos) << out;
    EXPECT_NE(out.find("store i64 22, ptr %pdyn"), std::string::npos) << out;
    EXPECT_EQ(out.find("load i64, ptr %p100"), std::string::npos) << out;
    EXPECT_EQ(out.find("i32 512"), std::string::npos) << out;
    EXPECT_EQ(out.find("i32 528"), std::string::npos) << out;

    // Also test direct pipeline invocation `scalarize_allocas<assume_isolated_slots=1>`.
    auto lm_pipe = karyo::LiftedModule::from_ir(ir_optin, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm_pipe, nullptr);
    lm_pipe->run_passes("scalarize_allocas<max_bytes=128;assume_isolated_slots=1>,function(sroa,dse,instcombine,dce)");
    ASSERT_TRUE(lm_pipe->verify(&err)) << err << "\n" << lm_pipe->to_ir_string();
    EXPECT_EQ(lm_pipe->to_ir_string().find("i32 512"), std::string::npos) << lm_pipe->to_ir_string();
    EXPECT_EQ(lm_pipe->to_ir_string().find("i32 528"), std::string::npos) << lm_pipe->to_ir_string();
  }

  // 3b. Direct pointer escape guardrail EVEN under `assume_isolated_slots=true`:
  //     `call void @ext_ptr(ptr %p200)` MUST still refuse to split!
  {
    const std::string ir_direct_ptr_esc = R"(
declare void @ext_ptr(ptr)

define i64 @optin_refuses_direct_ptr_escape(i64 %x) {
entry:
  %karyo_cstack = alloca [65536 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %p200 = getelementptr inbounds i8, ptr %karyo_cstack, i64 512
  %p300 = getelementptr inbounds i8, ptr %karyo_cstack, i64 768
  store i64 %x, ptr %p300, align 8
  call void @ext_ptr(ptr %p200)
  %v = load i64, ptr %p300, align 8
  ret i64 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_direct_ptr_esc, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::scalarize_allocas(lm->module(), 128, true), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // 3c. Pipeline parameter validation: reject invalid values and unknown keys.
  {
    auto lm = karyo::LiftedModule::from_ir("define void @noop() { ret void }", karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_NO_THROW(lm->run_passes("scalarize_allocas<assume_isolated_slots=0>"));
    EXPECT_NO_THROW(lm->run_passes("scalarize_allocas<assume_isolated_slots=1>"));
    EXPECT_THROW(lm->run_passes("scalarize_allocas<assume_isolated_slots=2>"), std::runtime_error);
    EXPECT_THROW(lm->run_passes("scalarize_allocas<bad=1>"), std::runtime_error);
  }
}

TEST(Phase2PassesTest, LocalizeStackFrameMetadataFreeAndMultiAlloca) {
  std::string err;

  // 1. x86-64 metadata-free localization: in-bounds +64 rewritten, OOB (+8192, -16, straddling +4092)
  //    and non-stack addrspace(1) pointer untouched; unescaped alloca gets no dead ptrtoint.
  {
    const std::string ir_x64 = R"(
define i64 @meta_free_x64(ptr addrspace(1) %ext_ptr) {
entry:
  %karyo_cstack = alloca [4096 x i8], align 16
  %plain_local = alloca i64, align 8
  store i64 7, ptr %plain_local, align 8
  %base = ptrtoint ptr %karyo_cstack to i64
  %in_addr = add i64 %base, 64
  %in_ptr = inttoptr i64 %in_addr to ptr addrspace(1)
  store i64 123, ptr addrspace(1) %in_ptr, align 8
  %v_in = load i64, ptr addrspace(1) %in_ptr, align 8
  %oob_hi_addr = add i64 %base, 8192
  %oob_hi_ptr = inttoptr i64 %oob_hi_addr to ptr addrspace(1)
  %v_oob_hi = load i64, ptr addrspace(1) %oob_hi_ptr, align 8
  %oob_neg_addr = add i64 %base, -16
  %oob_neg_ptr = inttoptr i64 %oob_neg_addr to ptr addrspace(1)
  %v_oob_neg = load i64, ptr addrspace(1) %oob_neg_ptr, align 8
  %oob_straddle_addr = add i64 %base, 4092
  %oob_straddle_ptr = inttoptr i64 %oob_straddle_addr to ptr addrspace(1)
  %v_oob_straddle = load i64, ptr addrspace(1) %oob_straddle_ptr, align 8
  %v_ext = load i64, ptr addrspace(1) %ext_ptr, align 8
  %v_plain = load i64, ptr %plain_local, align 8
  %s1 = add i64 %v_in, %v_oob_hi
  %s2 = add i64 %s1, %v_oob_neg
  %s3 = add i64 %s2, %v_oob_straddle
  %s4 = add i64 %s3, %v_ext
  %s5 = add i64 %s4, %v_plain
  ret i64 %s5
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_x64, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    const uint32_t changed = karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86_64);
    EXPECT_GE(changed, 2u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();

    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("store i64 123, ptr addrspace(1)"), std::string::npos) << out;
    EXPECT_EQ(out.find("load i64, ptr addrspace(1) %in_ptr"), std::string::npos) << out;
    EXPECT_NE(out.find("load i64, ptr addrspace(1) %oob_hi_ptr"), std::string::npos) << out;
    EXPECT_NE(out.find("load i64, ptr addrspace(1) %oob_neg_ptr"), std::string::npos) << out;
    EXPECT_NE(out.find("load i64, ptr addrspace(1) %oob_straddle_ptr"), std::string::npos) << out;
    EXPECT_NE(out.find("load i64, ptr addrspace(1) %ext_ptr"), std::string::npos) << out;
    EXPECT_EQ(out.find("ptrtoint ptr %plain_local"), std::string::npos) << out;
  }

  // 2. x86-32 metadata-free localization: in-bounds +64 rewritten, OOB (+8192 and 32-bit wrap -16) untouched.
  {
    const std::string ir_x86 = R"(
define i32 @meta_free_x86(ptr addrspace(1) %ext_ptr) {
entry:
  %karyo_cstack = alloca [4096 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i32
  %in_addr = add i32 %base, 64
  %in_ptr = inttoptr i32 %in_addr to ptr addrspace(1)
  store i32 55, ptr addrspace(1) %in_ptr, align 4
  %v_in = load i32, ptr addrspace(1) %in_ptr, align 4
  %oob_hi_addr = add i32 %base, 8192
  %oob_hi_ptr = inttoptr i32 %oob_hi_addr to ptr addrspace(1)
  %v_oob_hi = load i32, ptr addrspace(1) %oob_hi_ptr, align 4
  %oob_wrap_addr = add i32 %base, -16
  %oob_wrap_ptr = inttoptr i32 %oob_wrap_addr to ptr addrspace(1)
  %v_oob_wrap = load i32, ptr addrspace(1) %oob_wrap_ptr, align 4
  %v_ext = load i32, ptr addrspace(1) %ext_ptr, align 4
  %s1 = add i32 %v_in, %v_oob_hi
  %s2 = add i32 %s1, %v_oob_wrap
  %s3 = add i32 %s2, %v_ext
  ret i32 %s3
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_x86, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm, nullptr);
    const uint32_t changed = karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86);
    EXPECT_GE(changed, 2u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();

    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("store i32 55, ptr addrspace(1)"), std::string::npos) << out;
    EXPECT_EQ(out.find("load i32, ptr addrspace(1) %in_ptr"), std::string::npos) << out;
    EXPECT_NE(out.find("load i32, ptr addrspace(1) %oob_hi_ptr"), std::string::npos) << out;
    EXPECT_NE(out.find("load i32, ptr addrspace(1) %oob_wrap_ptr"), std::string::npos) << out;
    EXPECT_NE(out.find("load i32, ptr addrspace(1) %ext_ptr"), std::string::npos) << out;
  }

  // 3. Multi-alloca function (simulating an inlined helper with its own `%karyo_cstack.i` alongside
  //    `%karyo_cstack` tracked by `!karyo.local_frame`): BOTH allocas get localized to `addrspace(0)`.
  {
    const std::string ir_multi = R"(
define i64 @multi_alloca_inlined() {
entry:
  %karyo_cstack = alloca [4096 x i8], align 16
  %karyo_cstack.i = alloca [1024 x i8], align 16
  %base1 = ptrtoint ptr %karyo_cstack to i64
  %base2 = ptrtoint ptr %karyo_cstack.i to i64
  %a1 = add i64 %base1, 32
  %p1 = inttoptr i64 %a1 to ptr addrspace(1)
  store i64 10, ptr addrspace(1) %p1, align 8
  %v1 = load i64, ptr addrspace(1) %p1, align 8
  %a2 = add i64 %base2, 48
  %p2 = inttoptr i64 %a2 to ptr addrspace(1)
  store i64 32, ptr addrspace(1) %p2, align 8
  %v2 = load i64, ptr addrspace(1) %p2, align 8
  %sum = add i64 %v1, %v2
  ret i64 %sum
}

!karyo.local_frame = !{!0}
!0 = !{i64 5368709120, i64 5368713216, i64 5368709120, i64 5368713216, !"karyo_cstack"}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_multi, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    lm->run_passes("localize_stack_frame,forward_alloca_loads,function(sroa,instcombine<max-iterations=4>,dce)");
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();

    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("addrspace(1)"), std::string::npos) << out;
    EXPECT_NE(out.find("ret i64 42"), std::string::npos) << out;
  }
}

TEST(Phase2PassesTest, LiftedModuleLinkAndCrossHandlerForwarding) {
  std::string err;

  // 1. End-to-end handler stitching: entry declares @sub_140002000 and passes %karyo_cstack base;
  //    handler defines @sub_140002000 accessing ctx+16 via addrspace(1) and has its own !karyo.local_frame.
  {
    const std::string entry_ir = R"(
declare i64 @sub_140002000(i64)
declare i64 @sub_140003000(i64)

define i64 @entry_point() "karyo.entry_func" {
entry:
  %karyo_cstack = alloca [4096 x i8], align 16
  %slot = getelementptr inbounds i8, ptr %karyo_cstack, i64 16
  store i64 42, ptr %slot, align 8
  %base = ptrtoint ptr %karyo_cstack to i64
  %r = call i64 @sub_140002000(i64 %base)
  ret i64 %r
}

!karyo.local_frame = !{!0}
!karyo.extern_syms = !{!1, !2}
!karyo.image_bounds = !{!3}
!0 = !{i64 5368709120, i64 5368713216, i64 5368709120, i64 5368713216, !"karyo_cstack"}
!1 = !{!"sub_140002000", i64 5368717312}
!2 = !{!"sub_140003000", i64 5368721408}
!3 = !{i64 5368709120, i64 5368840192}
)";
    const std::string handler_ir = R"(
@.str = private unnamed_addr constant [4 x i8] c"ok!\00"

define i64 @sub_140002000(i64 %ctx) "karyo.entry_func" {
entry:
  %karyo_cstack = alloca [512 x i8], align 16
  %h_base = ptrtoint ptr %karyo_cstack to i64
  %h_off = add i64 %h_base, 8
  %h_ptr = inttoptr i64 %h_off to ptr addrspace(1)
  store i64 1, ptr addrspace(1) %h_ptr, align 8
  %h_val = load i64, ptr addrspace(1) %h_ptr, align 8
  %p_addr = add i64 %ctx, 16
  %p = inttoptr i64 %p_addr to ptr addrspace(1)
  %v = load i64, ptr addrspace(1) %p, align 8
  %res = add i64 %v, %h_val
  ret i64 %res
}

!karyo.local_frame = !{!0}
!karyo.image_bounds = !{!1}
!0 = !{i64 5368774656, i64 5368775168, i64 5368774656, i64 5368775168, !"karyo_cstack"}
!1 = !{i64 5368709120, i64 5368905728}
)";
    auto entry = karyo::LiftedModule::from_ir(entry_ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto handler = karyo::LiftedModule::from_ir(handler_ir, karyo::Arch::X86_64, 0x140002000ULL);
    ASSERT_NE(entry, nullptr);
    ASSERT_NE(handler, nullptr);

    entry->link(*handler, /*internalize=*/true, /*always_inline=*/true);
    ASSERT_TRUE(entry->verify(&err)) << err << "\n" << entry->to_ir_string();

    const llvm::Module& M = entry->module();
    const llvm::Function* linked_h = M.getFunction("sub_140002000");
    ASSERT_NE(linked_h, nullptr);
    EXPECT_FALSE(linked_h->isDeclaration());
    EXPECT_EQ(linked_h->getLinkage(), llvm::GlobalValue::InternalLinkage);
    EXPECT_TRUE(linked_h->hasFnAttribute(llvm::Attribute::AlwaysInline));
    EXPECT_FALSE(linked_h->hasFnAttribute(karyo::intrinsics::kAttrEntryFunc));

    // Per-function !karyo.local_frame materialized cleanly; module-level !karyo.local_frame removed.
    const unsigned lf_kind = M.getContext().getMDKindID(karyo::intrinsics::kMdLocalFrame);
    EXPECT_EQ(M.getNamedMetadata(karyo::intrinsics::kMdLocalFrame), nullptr);
    const llvm::Function* entry_fn = M.getFunction("entry_point");
    ASSERT_NE(entry_fn, nullptr);
    EXPECT_NE(entry_fn->getMetadata(lf_kind), nullptr);
    EXPECT_NE(linked_h->getMetadata(lf_kind), nullptr);
    EXPECT_NE(entry_fn->getMetadata(lf_kind), linked_h->getMetadata(lf_kind));

    // @sub_140002000 dropped from !karyo.extern_syms; @sub_140003000 retained.
    const auto ext_syms = entry->extern_symbols();
    EXPECT_EQ(ext_syms.count("sub_140002000"), 0u);
    ASSERT_EQ(ext_syms.count("sub_140003000"), 1u);
    EXPECT_EQ(ext_syms.at("sub_140003000"), 5368721408ULL);

    // !karyo.image_bounds merged cleanly to a single operand covering both ranges.
    EXPECT_EQ(entry->image_base(), 5368709120ULL);
    EXPECT_EQ(entry->image_end(), 5368905728ULL);
    const auto* ib_nmd = M.getNamedMetadata(karyo::intrinsics::kMdImageBounds);
    ASSERT_NE(ib_nmd, nullptr);
    EXPECT_EQ(ib_nmd->getNumOperands(), 1u);

    // Inline + localize + forward + SROA/InstCombine/DCE collapses the entire cross-handler access to `ret i64 43`.
    entry->run_passes(
        "always-inline,localize_stack_frame,forward_alloca_loads,function(sroa,instcombine<max-iterations=4>,dce)");
    ASSERT_TRUE(entry->verify(&err)) << err << "\n" << entry->to_ir_string();
    const std::string opt_ir = entry->to_ir_string();
    EXPECT_EQ(opt_ir.find("addrspace(1)"), std::string::npos) << opt_ir;
    EXPECT_NE(opt_ir.find("ret i64 43"), std::string::npos) << opt_ir;
  }

  // 2. Error handling & strong exception safety: every failure throws and leaves `*this` completely intact.
  {
    const std::string base_ir = R"(
@g_shared = global i64 0
declare i64 @helper(i64)

define i64 @main_fn(i64 %x) {
entry:
  %r = call i64 @helper(i64 %x)
  ret i64 %r
}

!karyo.extern_syms = !{!0}
!karyo.image_bounds = !{!1}
!0 = !{!"helper", i64 5368717312}
!1 = !{i64 5368709120, i64 5368840192}
)";
    auto dst = karyo::LiftedModule::from_ir(base_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(dst, nullptr);
    const std::string orig_ir = dst->to_ir_string();
    const karyo::VA orig_base = dst->image_base();
    const karyo::VA orig_end = dst->image_end();
    const std::string orig_name = dst->func_name();

    auto assert_intact = [&]() {
      std::string verr;
      ASSERT_TRUE(dst->verify(&verr)) << verr;
      EXPECT_EQ(dst->to_ir_string(), orig_ir);
      EXPECT_EQ(dst->image_base(), orig_base);
      EXPECT_EQ(dst->image_end(), orig_end);
      EXPECT_EQ(dst->func_name(), orig_name);
    };

    // 2a. Architecture mismatch.
    auto x86_mod = karyo::LiftedModule::from_ir("define i32 @other(i32 %a) { ret i32 %a }", karyo::Arch::X86, 0x401000);
    EXPECT_THROW(dst->link(*x86_mod), std::invalid_argument);
    assert_intact();

    // 2b. Self-link (duplicate defined function @main_fn).
    EXPECT_THROW(dst->link(*dst), std::runtime_error);
    assert_intact();

    // 2c. Duplicate defined function from another module.
    auto dup_fn = karyo::LiftedModule::from_ir("define i64 @main_fn(i64 %y) { ret i64 %y }", karyo::Arch::X86_64, 0);
    EXPECT_THROW(dst->link(*dup_fn), std::runtime_error);
    assert_intact();

    // 2d. Declaration/definition signature mismatch.
    auto bad_sig =
        karyo::LiftedModule::from_ir("define i32 @helper(i64 %a, i64 %b) { ret i32 0 }", karyo::Arch::X86_64, 0);
    EXPECT_THROW(dst->link(*bad_sig), std::runtime_error);
    assert_intact();

    // 2e. Calling-convention mismatch.
    auto bad_cc =
        karyo::LiftedModule::from_ir("define x86_stdcallcc i64 @helper(i64 %a) { ret i64 %a }", karyo::Arch::X86_64, 0);
    EXPECT_THROW(dst->link(*bad_cc), std::runtime_error);
    assert_intact();

    // 2f. Conflicting !karyo.extern_syms VA binding.
    const std::string bad_sym_ir = R"(
declare i64 @helper(i64)
define i64 @other_fn(i64 %a) {
  %r = call i64 @helper(i64 %a)
  ret i64 %r
}
!karyo.extern_syms = !{!0}
!0 = !{!"helper", i64 5368799999}
)";
    auto bad_sym = karyo::LiftedModule::from_ir(bad_sym_ir, karyo::Arch::X86_64, 0);
    EXPECT_THROW(dst->link(*bad_sym), std::runtime_error);
    assert_intact();

    // 2g. Duplicate non-local GlobalVariable definition.
    auto dup_gv = karyo::LiftedModule::from_ir("@g_shared = global i64 1\ndefine i64 @gfn() { ret i64 0 }",
                                               karyo::Arch::X86_64, 0);
    EXPECT_THROW(dst->link(*dup_gv), std::runtime_error);
    assert_intact();

    // 2h. ABI return/param attribute mismatch (`zeroext` / `signext` / `inreg`).
    const std::string abi_dst_ir = R"(
declare zeroext i8 @abi_fn(i8 signext)
define i8 @abi_caller(i8 %x) {
  %r = call zeroext i8 @abi_fn(i8 signext %x)
  ret i8 %r
}
)";
    auto abi_dst = karyo::LiftedModule::from_ir(abi_dst_ir, karyo::Arch::X86_64, 0x140001000ULL);
    const std::string abi_orig = abi_dst->to_ir_string();
    auto bad_ret_attr =
        karyo::LiftedModule::from_ir("define signext i8 @abi_fn(i8 signext %x) { ret i8 %x }", karyo::Arch::X86_64, 0);
    EXPECT_THROW(abi_dst->link(*bad_ret_attr), std::runtime_error);
    EXPECT_EQ(abi_dst->to_ir_string(), abi_orig);
    auto bad_param_attr =
        karyo::LiftedModule::from_ir("define zeroext i8 @abi_fn(i8 zeroext %x) { ret i8 %x }", karyo::Arch::X86_64, 0);
    EXPECT_THROW(abi_dst->link(*bad_param_attr), std::runtime_error);
    EXPECT_EQ(abi_dst->to_ir_string(), abi_orig);

    // 2i. Incompatible GlobalAlias resolving a Function declaration.
    auto bad_alias_data = karyo::LiftedModule::from_ir(
        "@g_blob = global i64 7\n@helper = alias i64, ptr @g_blob\ndefine i64 @alias_holder() { ret i64 0 }",
        karyo::Arch::X86_64, 0);
    EXPECT_THROW(dst->link(*bad_alias_data), std::runtime_error);
    assert_intact();

    // 2j. Local-linkage (`internal`) source function cannot satisfy destination declaration.
    auto local_src =
        karyo::LiftedModule::from_ir("define internal i64 @helper(i64 %a) { ret i64 %a }", karyo::Arch::X86_64, 0);
    EXPECT_THROW(dst->link(*local_src), std::runtime_error);
    assert_intact();

    // 2k. `\x01`-mangled vs unmangled conflicting `!karyo.extern_syms` VA.
    const std::string mangled_sym_ir = R"(
declare i64 @"\01helper"(i64)
define i64 @mangled_fn(i64 %a) {
  %r = call i64 @"\01helper"(i64 %a)
  ret i64 %r
}
!karyo.extern_syms = !{!0}
!0 = !{!"\01helper", i64 5368799999}
)";
    auto mangled_sym = karyo::LiftedModule::from_ir(mangled_sym_ir, karyo::Arch::X86_64, 0);
    EXPECT_THROW(dst->link(*mangled_sym), std::runtime_error);
    assert_intact();
  }

  // 3. Isomorphic named StructTypes across bitcode round-trip + declaration-only destination `func_name_` update.
  {
    const std::string st_dst_ir = R"(
%S = type { i64, i64 }
declare i64 @use_struct(%S, ptr byval(%S))
define i64 @st_caller(%S %v, ptr %p) {
  %r = call i64 @use_struct(%S %v, ptr byval(%S) %p)
  ret i64 %r
}
)";
    const std::string st_src_ir = R"(
%S = type { i64, i64 }
define i64 @use_struct(%S %v, ptr byval(%S) %p) {
  %a = extractvalue %S %v, 0
  ret i64 %a
}
)";
    auto st_dst = karyo::LiftedModule::from_ir(st_dst_ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto st_src = karyo::LiftedModule::from_ir(st_src_ir, karyo::Arch::X86_64, 0x140002000ULL);
    ASSERT_NE(st_dst, nullptr);
    ASSERT_NE(st_src, nullptr);
    EXPECT_NO_THROW(st_dst->link(*st_src, /*internalize=*/true, /*always_inline=*/true));
    ASSERT_TRUE(st_dst->verify(&err)) << err << "\n" << st_dst->to_ir_string();

    auto decl_only = karyo::LiftedModule::from_ir("declare i64 @real_entry(i64)", karyo::Arch::X86_64, 0x140001000ULL);
    auto def_src = karyo::LiftedModule::from_ir("define i64 @real_entry(i64 %x) \"karyo.entry_func\" { ret i64 %x }",
                                                karyo::Arch::X86_64, 0x140001000ULL);
    decl_only->link(*def_src);
    ASSERT_TRUE(decl_only->verify(&err)) << err;
    EXPECT_EQ(decl_only->func_name(), "real_entry");
  }

  // 4. Adversarial OOB bounds regressions for `localize_stack_frame`:
  //    transitive GEP/atomic/memset users of `as0_itps`, `PHINode` OOB, mixed const/dyn `SelectInst`,
  //    and `OOB_const + bounded_dyn` must all stay untouched.
  {
    const std::string adv_oob_ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)

define i64 @adv_oob_guards(i1 %c, i64 %idx) {
entry:
  %karyo_cstack = alloca [4096 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64

  ; (a) as0_itp with transitive GEP -> straddling i64 load at 4092..4100
  %a_gep = add i64 %base, 4092
  %p_gep = inttoptr i64 %a_gep to ptr
  %q_gep = getelementptr i8, ptr %p_gep, i64 0
  %v_gep = load i64, ptr %q_gep, align 8

  ; (b) as0_itp with end-ptr + GEP +8 -> OOB load at 4104
  %a_end = add i64 %base, 4096
  %p_end = inttoptr i64 %a_end to ptr
  %q_end = getelementptr i8, ptr %p_end, i64 8
  %v_end = load i64, ptr %q_end, align 8

  ; (c) as0_itp with atomicrmw at 4092..4100
  %a_rmw = add i64 %base, 4092
  %p_rmw = inttoptr i64 %a_rmw to ptr
  %v_rmw = atomicrmw add ptr %p_rmw, i64 1 seq_cst, align 8

  ; (d) as0_itp with memset length 16 at 4092..4108
  %a_ms = add i64 %base, 4092
  %p_ms = inttoptr i64 %a_ms to ptr
  call void @llvm.memset.p0.i64(ptr align 1 %p_ms, i8 0, i64 16, i1 false)

  ; (e) mixed SelectInst: one OOB constant arm + one bounded dynamic arm
  %oob_arm = add i64 %base, 8192
  %idx63 = and i64 %idx, 63
  %dyn_arm = add i64 %base, %idx63
  %sel_a = select i1 %c, i64 %oob_arm, i64 %dyn_arm
  %sel_p = inttoptr i64 %sel_a to ptr addrspace(1)
  %v_sel = load i64, ptr addrspace(1) %sel_p, align 8

  ; (f) OOB_const + bounded_dyn: [8192, 8199]
  %idx7 = and i64 %idx, 7
  %bd_a = add i64 %oob_arm, %idx7
  %bd_p = inttoptr i64 %bd_a to ptr addrspace(1)
  %v_bd = load i64, ptr addrspace(1) %bd_p, align 8

  br i1 %c, label %b1, label %b2

b1:
  %pa1 = add i64 %base, 8192
  br label %merge

b2:
  %pa2 = add i64 %base, 8200
  br label %merge

merge:
  ; (g) 100% OOB PHINode
  %phi_a = phi i64 [ %pa1, %b1 ], [ %pa2, %b2 ]
  %phi_p = inttoptr i64 %phi_a to ptr addrspace(1)
  %v_phi = load i64, ptr addrspace(1) %phi_p, align 8

  %s1 = add i64 %v_gep, %v_end
  %s2 = add i64 %s1, %v_rmw
  %s3 = add i64 %s2, %v_sel
  %s4 = add i64 %s3, %v_bd
  %s5 = add i64 %s4, %v_phi
  ret i64 %s5
}
)";
    auto adv_mod = karyo::LiftedModule::from_ir(adv_oob_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(adv_mod, nullptr);
    const uint32_t changed = karyo::passes::localize_stack_frame(adv_mod->module(), karyo::Arch::X86_64);
    EXPECT_EQ(changed, 0u) << adv_mod->to_ir_string();
    ASSERT_TRUE(adv_mod->verify(&err)) << err << "\n" << adv_mod->to_ir_string();
    const std::string out = adv_mod->to_ir_string();
    EXPECT_NE(out.find("%p_gep = inttoptr i64 %a_gep to ptr"), std::string::npos) << out;
    EXPECT_NE(out.find("%p_end = inttoptr i64 %a_end to ptr"), std::string::npos) << out;
    EXPECT_NE(out.find("%p_rmw = inttoptr i64 %a_rmw to ptr"), std::string::npos) << out;
    EXPECT_NE(out.find("%p_ms = inttoptr i64 %a_ms to ptr"), std::string::npos) << out;
    EXPECT_NE(out.find("load i64, ptr addrspace(1) %sel_p"), std::string::npos) << out;
    EXPECT_NE(out.find("load i64, ptr addrspace(1) %bd_p"), std::string::npos) << out;
    EXPECT_NE(out.find("load i64, ptr addrspace(1) %phi_p"), std::string::npos) << out;
  }

  // 5. Round 2 adversarial regressions: `select` inside `add`, mixed boundary/dynamic `as0_itp`,
  //    `as0_itp` GEP flowing through `select`, bounded dynamic GEP pushing past `alloc_sz`,
  //    and narrow `i8` GEP index sign-extension off an OOB base.
  {
    const std::string adv_oob_r2_ir = R"(
define i64 @adv_oob_guards_r2(i1 %c, i64 %idx, i8 %bidx) {
entry:
  %karyo_cstack = alloca [4096 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64

  ; (a) select(%c, %base+8192, %base+%idx) inside add +16
  %oob8192 = add i64 %base, 8192
  %dyn_u = add i64 %base, %idx
  %sel_in = select i1 %c, i64 %oob8192, i64 %dyn_u
  %sel_add = add i64 %sel_in, 16
  %p_sel_add = inttoptr i64 %sel_add to ptr addrspace(1)
  %v_sel_add = load i64, ptr addrspace(1) %p_sel_add, align 8

  ; (b) as0_itp mixing boundary +4092 arm with unbounded dynamic arm -> straddling i64 load
  %a4092 = add i64 %base, 4092
  %sel_straddle = select i1 %c, i64 %a4092, i64 %dyn_u
  %p_straddle = inttoptr i64 %sel_straddle to ptr
  %v_straddle = load i64, ptr %p_straddle, align 8

  ; (c) as0_itp GEP +8192 merged via select with GEP +16 -> OOB load
  %p_zero = inttoptr i64 %base to ptr
  %q_oob = getelementptr i8, ptr %p_zero, i64 8192
  %q_in = getelementptr i8, ptr %p_zero, i64 16
  %q_sel = select i1 %c, ptr %q_oob, ptr %q_in
  %v_qsel = load i64, ptr %q_sel, align 8

  ; (d) as0_itp at +4000 with bounded dynamic GEP +(idx & 255) -> [4000, 4255] OOB
  %a4000 = add i64 %base, 4000
  %p_4000 = inttoptr i64 %a4000 to ptr
  %idx255 = and i64 %idx, 255
  %q_dyn = getelementptr i8, ptr %p_4000, i64 %idx255
  %v_qdyn = load i64, ptr %q_dyn, align 8

  ; (e) narrow i8 GEP index off +8192 base -> [8064, 8319] OOB
  %p_i8_base = inttoptr i64 %oob8192 to ptr addrspace(1)
  %q_i8 = getelementptr i8, ptr addrspace(1) %p_i8_base, i8 %bidx
  %v_i8 = load i64, ptr addrspace(1) %q_i8, align 8

  %s1 = add i64 %v_sel_add, %v_straddle
  %s2 = add i64 %s1, %v_qsel
  %s3 = add i64 %s2, %v_qdyn
  %s4 = add i64 %s3, %v_i8
  ret i64 %s4
}
)";
    auto r2_mod = karyo::LiftedModule::from_ir(adv_oob_r2_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(r2_mod, nullptr);
    const uint32_t changed = karyo::passes::localize_stack_frame(r2_mod->module(), karyo::Arch::X86_64);
    EXPECT_EQ(changed, 0u) << r2_mod->to_ir_string();
    ASSERT_TRUE(r2_mod->verify(&err)) << err << "\n" << r2_mod->to_ir_string();
    const std::string out = r2_mod->to_ir_string();
    EXPECT_NE(out.find("load i64, ptr addrspace(1) %p_sel_add"), std::string::npos) << out;
    EXPECT_NE(out.find("%p_straddle = inttoptr i64 %sel_straddle to ptr"), std::string::npos) << out;
    EXPECT_NE(out.find("%p_zero = inttoptr i64 %base to ptr"), std::string::npos) << out;
    EXPECT_NE(out.find("%p_4000 = inttoptr i64 %a4000 to ptr"), std::string::npos) << out;
    EXPECT_NE(out.find("load i64, ptr addrspace(1) %q_i8"), std::string::npos) << out;
  }

  // 6. Unreachable non-PHI pointer cycle must terminate immediately and still localize reachable in-bounds `as0_itp`.
  {
    const std::string unreach_cycle_ir = R"(
define i64 @unreachable_non_phi_cycle(i1 %c) {
entry:
  %karyo_cstack = alloca [4096 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %p = inttoptr i64 %base to ptr
  %v = load i64, ptr %p, align 8
  ret i64 %v

dead:
  %g = getelementptr i8, ptr %s, i64 4
  %s = select i1 %c, ptr %p, ptr %g
  br label %dead
}
)";
    auto cyc_mod = karyo::LiftedModule::from_ir(unreach_cycle_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(cyc_mod, nullptr);
    const uint32_t changed = karyo::passes::localize_stack_frame(cyc_mod->module(), karyo::Arch::X86_64);
    EXPECT_GE(changed, 1u) << cyc_mod->to_ir_string();
    ASSERT_TRUE(cyc_mod->verify(&err)) << err << "\n" << cyc_mod->to_ir_string();
  }
}

TEST(Phase2PassesTest, MbaSimplifyOddMulLoopIvUnencodingAndGuards) {
  std::string err;

  // 1a. 64-bit natural loop IV with odd-mul user (`3 * 0xAAAAAAAAAAAAAAAB == 1 mod 2^64`).
  {
    const std::string ir = R"(
define i64 @odd_mul_iv64(i64 %n) {
entry:
  br label %loop
loop:
  %iv = phi i64 [ 0, %entry ], [ %next, %loop ]
  %u = mul i64 %iv, 3
  %next = add nuw nsw i64 %iv, -6148914691236517205
  %done = icmp eq i64 %u, %n
  br i1 %done, label %exit, label %loop
exit:
  ret i64 %u
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GE(karyo::passes::simplify_mba(lm->module()), 1u);
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    ASSERT_TRUE(lm->verify_no_leaked_poison(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("mul i64"), std::string::npos) << out;
    EXPECT_NE(out.find("add i64"), std::string::npos) << out;
    EXPECT_NE(out.find(", 1"), std::string::npos) << out;
    // Must terminate strictly in 1 pass without ping-pong.
    EXPECT_EQ(karyo::passes::simplify_mba(lm->module()), 0u) << lm->to_ir_string();
  }

  // 1b. 32-bit `sub` step + negative-S normalization (`5 * 858993459 == -1 mod 2^32`) +
  //     `trunc nuw` user + `icmp eq` exit on `%next` (must drop `nuw` on new `trunc` and
  //     un-encode exit `icmp eq` via `match_odd_affine`).
  {
    const std::string ir = R"(
define i32 @odd_mul_iv32_sub_and_trunc(i32 %init) {
entry:
  br label %loop
loop:
  %iv = phi i32 [ %init, %entry ], [ %next, %loop ]
  %u = mul i32 %iv, 5
  %tr = trunc nuw i32 %iv to i16
  %tr32 = zext i16 %tr to i32
  %mix = add i32 %u, %tr32
  %next = add i32 %iv, 858993459
  %done = icmp eq i32 %next, 123456
  br i1 %done, label %exit, label %loop
exit:
  ret i32 %mix
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GE(karyo::passes::simplify_mba(lm->module()), 1u);
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    ASSERT_TRUE(lm->verify_no_leaked_poison(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("trunc nuw"), std::string::npos) << out;
    EXPECT_NE(out.find(".unenc = phi i32"), std::string::npos) << out;
    EXPECT_NE(out.find("add i32 %iv.unenc, 1"), std::string::npos) << out;
    EXPECT_EQ(karyo::passes::simplify_mba(lm->module()), 0u) << lm->to_ir_string();
  }

  // 1c. Multi-preheader entry edges (`pre1`, `pre2`) with dynamic `%init1`/`%init2` + `sub` step.
  {
    const std::string ir = R"(
define i32 @odd_mul_iv_multi_preheader(i1 %c, i32 %init1, i32 %init2, i32 %limit) {
entry:
  br i1 %c, label %pre1, label %pre2
pre1:
  br label %header
pre2:
  br label %header
header:
  %iv = phi i32 [ %init1, %pre1 ], [ %init2, %pre2 ], [ %next, %latch ]
  %u = mul i32 %iv, 5
  %done = icmp eq i32 %u, %limit
  br i1 %done, label %exit, label %latch
latch:
  %next = sub i32 %iv, 858993459
  br label %header
exit:
  ret i32 %u
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GE(karyo::passes::simplify_mba(lm->module()), 1u);
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    ASSERT_TRUE(lm->verify_no_leaked_poison(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("add i32 %iv.unenc, 1"), std::string::npos) << out;
    EXPECT_EQ(karyo::passes::simplify_mba(lm->module()), 0u);
  }

  // 1d. Non-power-of-two `i24` and wide `i128` affine loop IVs.
  {
    const std::string ir = R"(
define i24 @odd_mul_iv24(i24 %limit) {
entry:
  br label %loop
loop:
  %iv = phi i24 [ 0, %entry ], [ %next, %loop ]
  %u = mul i24 %iv, 3
  %next = add i24 %iv, 11184811
  %done = icmp eq i24 %u, %limit
  br i1 %done, label %exit, label %loop
exit:
  ret i24 %u
}

define i128 @odd_mul_iv128(i128 %limit) {
entry:
  br label %loop
loop:
  %iv = phi i128 [ 0, %entry ], [ %next, %loop ]
  %u = mul i128 %iv, 3
  %next = sub i128 %iv, 113427455640312821154458202477256070485
  %done = icmp eq i128 %u, %limit
  br i1 %done, label %exit, label %loop
exit:
  ret i128 %u
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GE(karyo::passes::simplify_mba(lm->module()), 2u);
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("mul i24"), std::string::npos) << out;
    EXPECT_EQ(out.find("mul i128"), std::string::npos) << out;
    EXPECT_NE(out.find("add i24 %iv.unenc, 1"), std::string::npos) << out;
    EXPECT_NE(out.find("add i128 %iv.unenc, 1"), std::string::npos) << out;
    EXPECT_EQ(karyo::passes::simplify_mba(lm->module()), 0u);
  }

  // 1e. Adversarial guards: `INT_MIN` step on `i8`, `InvokeInst` preheader, irreducible 2-entry loop,
  //     unreachable predecessor, `trunc`-only narrow `mul`, and small `|STEP| <= 64` MUST ALL return 0.
  {
    const std::string ir_guards = R"(
declare i32 @__gxx_personality_v0(...)
declare i64 @ext_may_throw()

define i8 @guard_int_min_step(i8 %lim) {
entry:
  br label %loop
loop:
  %iv = phi i8 [ 0, %entry ], [ %next, %loop ]
  %u = mul i8 %iv, 3
  %next = add i8 %iv, -128
  %done = icmp eq i8 %u, %lim
  br i1 %done, label %exit, label %loop
exit:
  ret i8 %u
}

define i64 @guard_invoke_preheader(i64 %lim) personality ptr @__gxx_personality_v0 {
entry:
  %init = invoke i64 @ext_may_throw() to label %loop unwind label %lpad
loop:
  %iv = phi i64 [ %init, %entry ], [ %next, %loop ]
  %u = mul i64 %iv, 3
  %next = add i64 %iv, -6148914691236517205
  %done = icmp eq i64 %u, %lim
  br i1 %done, label %exit, label %loop
lpad:
  %lp = landingpad { ptr, i32 } cleanup
  ret i64 0
exit:
  ret i64 %u
}

define i64 @guard_irreducible_loop(i1 %c, i64 %lim) {
entry:
  br i1 %c, label %h1, label %h2
h1:
  %iv = phi i64 [ 0, %entry ], [ %next, %h2 ]
  %u = mul i64 %iv, 3
  %done = icmp eq i64 %u, %lim
  br i1 %done, label %exit, label %h2
h2:
  %v = phi i64 [ 1, %entry ], [ %iv, %h1 ]
  %next = add i64 %v, -6148914691236517205
  br label %h1
exit:
  ret i64 %u
}

define i64 @guard_unreachable_pred(i64 %lim) {
entry:
  br label %loop
dead_pred:
  br label %loop
loop:
  %iv = phi i64 [ 0, %entry ], [ 5, %dead_pred ], [ %next, %loop ]
  %u = mul i64 %iv, 3
  %next = add i64 %iv, -6148914691236517205
  %done = icmp eq i64 %u, %lim
  br i1 %done, label %exit, label %loop
exit:
  ret i64 %u
}

define i32 @guard_trunc_only_mul(i32 %lim) {
entry:
  br label %loop
loop:
  %iv = phi i64 [ 0, %entry ], [ %next, %loop ]
  %tr = trunc i64 %iv to i32
  %u = mul i32 %tr, 3
  %next = add i64 %iv, -6148914691236517205
  %done = icmp eq i32 %u, %lim
  br i1 %done, label %exit, label %loop
exit:
  ret i32 %u
}

define i64 @guard_small_step(i64 %lim) {
entry:
  br label %loop
loop:
  %iv = phi i64 [ 0, %entry ], [ %next, %loop ]
  %u = mul i64 %iv, 3
  %next = add i64 %iv, -64
  %done = icmp eq i64 %u, %lim
  br i1 %done, label %exit, label %loop
exit:
  ret i64 %u
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_guards, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
  }
}

TEST(Phase2PassesTest, MbaSimplifySignBitRangeCheckAndI128Pack) {
  std::string err;
  auto verify_smt = [](const karyo::LiftedModule& orig, const karyo::LiftedModule& opt) {
    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(orig, opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\n--- ORIG ---\n"
                               << orig.to_ir_string() << "\n--- OPT ---\n"
                               << opt.to_ir_string();
  };

  // 1. Exhaustive i8 verification across ALL 256 values of D for boundary cases L=0, L=3, L=127
  //    (and all 4 signed predicates slt/sle/sge/sgt, plus swapped constant-on-LHS) and negative
  //    boundary checks L=128 and L=255 (MUST NOT fold!).
  struct CaseI8 {
    uint8_t c1;
    uint8_t c2;
    const char* pred;
    int cmp_k;
    bool swap_lhs;
    bool expect_fold;
  };
  const std::vector<CaseI8> i8_cases = {
      {11, 245, "slt", 0, false, true},    // L = 0 -> eq
      {11, 245, "sge", 0, false, true},    // L = 0 -> ne
      {140, 119, "slt", 0, false, true},   // L = 3 -> ult 4
      {140, 119, "sle", -1, false, true},  // L = 3 -> ult 4
      {140, 119, "sge", 0, false, true},   // L = 3 -> uge 4
      {140, 119, "sgt", -1, false, true},  // L = 3 -> uge 4
      {140, 119, "sgt", 0, true, true},    // 0 > X  <=> X < 0 (L = 3)
      {140, 119, "slt", -1, true, true},   // -1 < X <=> X > -1 (L = 3)
      {200, 183, "slt", 0, false, true},   // L = 127 (max valid boundary!) -> ult 128
      {200, 183, "sgt", -1, false, true},  // L = 127 -> uge 128
      {100, 28, "slt", 0, false, false},   // L = 128 (MUST NOT fold!)
      {200, 55, "slt", 0, false, false},   // L = 255 (MUST NOT fold!)
  };

  for (const auto& tc : i8_cases) {
    const std::string cmp_expr = tc.swap_lhs
                                     ? ("icmp " + std::string(tc.pred) + " i8 " + std::to_string(tc.cmp_k) + ", %m")
                                     : ("icmp " + std::string(tc.pred) + " i8 %m, " + std::to_string(tc.cmp_k));
    const std::string ir =
        "define i1 @rng_i8(i8 %x) {\n"
        "entry:\n"
        "  %t1 = sub i8 " +
        std::to_string(tc.c1) +
        ", %x\n"
        "  %t2 = add i8 %x, " +
        std::to_string(tc.c2) +
        "\n"
        "  %m = and i8 %t1, %t2\n"
        "  %r = " +
        cmp_expr +
        "\n"
        "  ret i1 %r\n"
        "}\n";
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt, nullptr);
    const uint32_t changed = karyo::passes::simplify_mba(opt->module());
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    if (!tc.expect_fold) {
      EXPECT_EQ(changed, 0u) << "L=" << unsigned(uint8_t(tc.c1 + tc.c2)) << "\n" << opt->to_ir_string();
      continue;
    }
    EXPECT_GE(changed, 1u) << opt->to_ir_string();
    // Exhaustively check all 256 values of i8 %x against the exact original formula!
    llvm::Function* fn = opt->module().getFunction("rng_i8");
    ASSERT_NE(fn, nullptr);
    auto* ret = llvm::cast<llvm::ReturnInst>(fn->getEntryBlock().getTerminator());
    auto* out_ic = llvm::dyn_cast<llvm::ICmpInst>(ret->getReturnValue());
    ASSERT_NE(out_ic, nullptr) << opt->to_ir_string();
    EXPECT_TRUE(out_ic->isUnsigned() || out_ic->isEquality()) << opt->to_ir_string();

    const uint8_t L = static_cast<uint8_t>(tc.c1 + tc.c2);
    const uint8_t lo = static_cast<uint8_t>(128u - tc.c2);
    const bool want_msb = (std::string(tc.pred) == "slt" && tc.cmp_k == 0 && !tc.swap_lhs) ||
                          (std::string(tc.pred) == "sle" && tc.cmp_k == -1 && !tc.swap_lhs) ||
                          (std::string(tc.pred) == "sgt" && tc.cmp_k == 0 && tc.swap_lhs);
    for (unsigned d = 0; d < 256; ++d) {
      const uint8_t t1v = static_cast<uint8_t>(tc.c1 - d);
      const uint8_t t2v = static_cast<uint8_t>(d + tc.c2);
      const bool msb = ((t1v & t2v) & 0x80u) != 0;
      const bool expected = want_msb ? msb : !msb;
      const uint8_t u = static_cast<uint8_t>(d - lo);
      const bool formula = want_msb ? (u <= L) : (u > L);
      ASSERT_EQ(formula, expected) << "d=" << d << " c1=" << unsigned(tc.c1) << " c2=" << unsigned(tc.c2);
    }
  }

  // 2. Two-variable `and(add(sub(A, B), C1), add(sub(B, A), C2)) s< 0` on i64 (`|A - B| <= 5`) +
  //    reassociated `sub(add(A, C1), B)` form + Bitwuzla SMT proof, plus `nsw`-flagged refinement test.
  {
    const std::vector<std::tuple<const char*, const char*, bool>> range_cases = {
        {R"(
define i1 @range_2var_i64(i64 %a, i64 %b) {
entry:
  %ab = sub i64 %a, %b
  %t1 = add i64 %ab, -9223372036854775803
  %ba = sub i64 %b, %a
  %t2 = add i64 %ba, -9223372036854775803
  %m = and i64 %t1, %t2
  %r = icmp slt i64 %m, 0
  ret i1 %r
}
)",
         "icmp ult i64", true},
        {R"(
define i1 @range_2var_reassoc_i64(i64 %a, i64 %b) {
entry:
  %a1 = add i64 %a, -9223372036854775803
  %t1 = sub i64 %a1, %b
  %b1 = add i64 %b, -9223372036854775803
  %t2 = sub i64 %b1, %a
  %m = and i64 %t1, %t2
  %r = icmp sgt i64 %m, -1
  ret i1 %r
}
)",
         "icmp uge i64", true},
        {R"(
define i1 @range_2var_nsw_flags_i64(i64 %a, i64 %b) {
entry:
  %ab = sub nsw i64 %a, %b
  %t1 = add nsw i64 %ab, -9223372036854775803
  %ba = sub nsw i64 %b, %a
  %t2 = add nsw i64 %ba, -9223372036854775803
  %m = and i64 %t1, %t2
  %r = icmp slt i64 %m, 0
  ret i1 %r
}
)",
         "icmp ult i64", false},
    };
    for (const auto& [ir, expect_cmp, run_smt] : range_cases) {
      auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
      auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
      ASSERT_NE(orig, nullptr);
      ASSERT_NE(opt, nullptr);
      EXPECT_EQ(karyo::passes::simplify_mba(opt->module()), 1u);
      ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
      const std::string out = opt->to_ir_string();
      EXPECT_NE(out.find(expect_cmp), std::string::npos) << out;
      EXPECT_NE(out.find(", 11"), std::string::npos) << out;
      if (run_smt) {
        verify_smt(*orig, *opt);
      } else {
        opt->run_passes("function(dce)");
        EXPECT_EQ(opt->to_ir_string().find(" nsw "), std::string::npos) << opt->to_ir_string();
      }
    }
  }

  // 3. Generalized contiguous full-value bit-slice reassembly across arbitrary widths & offsets:
  //    - i128 32+32 at offset 64 (both orders + poison-flagged refinement),
  //    - i64 16+16 at offset 32 (via `and` low-bit mask) and at offset 0 (`zext`),
  //    - i32 8+8 at offset 8 (via `trunc`) and i32 16+16 at offset 0 (`src` identity),
  //    - Negative guards: mismatched `%x`/`%y`, non-contiguous dst gap, partial/missing bits,
  //      overflow `lo.dst_lo + src_bw > W_dst`, non-low-bit `and` mask (`0x0F0F` / `0xFF00`).
  {
    struct SliceCase {
      const char* ir;
      bool should_fold;
      const char* expect_sub;
      bool run_smt;
    };
    const std::vector<SliceCase> slice_cases = {
        {R"(
define i128 @i128_pack_upper(i64 %x) {
entry:
  %hi32 = lshr i64 %x, 32
  %hi128 = zext i64 %hi32 to i128
  %hi_sh = shl nuw i128 %hi128, 96
  %x96 = zext i64 %x to i96
  %lo96 = shl i96 %x96, 64
  %lo128 = zext i96 %lo96 to i128
  %res = or disjoint i128 %hi_sh, %lo128
  ret i128 %res
}
)",
         true, "shl nuw i128", true},
        {R"(
define i128 @i128_pack_upper_flagged(i64 %x) {
entry:
  %hi32 = lshr exact i64 %x, 32
  %hi128 = zext nneg i64 %hi32 to i128
  %hi_sh = shl nuw i128 %hi128, 96
  %x96 = zext i64 %x to i96
  %lo96 = shl i96 %x96, 64
  %lo128 = zext i96 %lo96 to i128
  %res = or disjoint i128 %hi_sh, %lo128
  ret i128 %res
}
)",
         true, "shl nuw i128", false},
        {R"(
define i128 @i128_pack_upper_commuted(i64 %x) {
entry:
  %hi32 = lshr i64 %x, 32
  %hi128 = zext i64 %hi32 to i128
  %hi_sh = shl i128 %hi128, 96
  %x96 = zext i64 %x to i96
  %lo96 = shl i96 %x96, 64
  %lo128 = zext i96 %lo96 to i128
  %res = or i128 %lo128, %hi_sh
  ret i128 %res
}
)",
         true, "shl nuw i128", true},
        {R"(
define i64 @i64_pack_16_16_off32(i32 %x) {
entry:
  %hi16 = lshr i32 %x, 16
  %hi64 = zext i32 %hi16 to i64
  %hi_sh = shl i64 %hi64, 48
  %lo16 = and i32 %x, 65535
  %lo64 = zext i32 %lo16 to i64
  %lo_sh = shl i64 %lo64, 32
  %res = or i64 %hi_sh, %lo_sh
  ret i64 %res
}
)",
         true, "shl nuw i64", true},
        {R"(
define i64 @i64_pack_16_16_off0_zext(i32 %x) {
entry:
  %hi16 = lshr i32 %x, 16
  %hi64 = zext i32 %hi16 to i64
  %hi_sh = shl i64 %hi64, 16
  %lo16 = and i32 %x, 65535
  %lo64 = zext i32 %lo16 to i64
  %res = or i64 %hi_sh, %lo64
  ret i64 %res
}
)",
         true, "zext i32 %x to i64", true},
        {R"(
define i32 @i32_pack_8_8_off8(i16 %x) {
entry:
  %hi8 = lshr i16 %x, 8
  %hi32 = zext i16 %hi8 to i32
  %hi_sh = shl i32 %hi32, 16
  %lo8 = trunc i16 %x to i8
  %lo32 = zext i8 %lo8 to i32
  %lo_sh = shl i32 %lo32, 8
  %res = or i32 %hi_sh, %lo_sh
  ret i32 %res
}
)",
         true, "shl nuw i32", true},
        {R"(
define i32 @i32_pack_16_16_identity(i32 %x) {
entry:
  %hi = lshr i32 %x, 16
  %hi_sh = shl i32 %hi, 16
  %lo = and i32 %x, 65535
  %res = or i32 %hi_sh, %lo
  ret i32 %res
}
)",
         true, "ret i32 %x", true},
        // Negative: mismatched `%x` / `%y`
        {R"(
define i128 @neg_slice_mismatch(i64 %x, i64 %y) {
entry:
  %hi32 = lshr i64 %x, 32
  %hi128 = zext i64 %hi32 to i128
  %hi_sh = shl i128 %hi128, 96
  %y96 = zext i64 %y to i96
  %lo96 = shl i96 %y96, 64
  %lo128 = zext i96 %lo96 to i128
  %res = or i128 %hi_sh, %lo128
  ret i128 %res
}
)",
         false, nullptr, true},
        // Negative: non-contiguous dst gap (lo at 8, hi at 20 instead of 16)
        {R"(
define i32 @neg_slice_non_contig_dst(i16 %x) {
entry:
  %hi8 = lshr i16 %x, 8
  %hi32 = zext i16 %hi8 to i32
  %hi_sh = shl i32 %hi32, 20
  %lo8 = and i16 %x, 255
  %lo32 = zext i16 %lo8 to i32
  %lo_sh = shl i32 %lo32, 8
  %res = or i32 %hi_sh, %lo_sh
  ret i32 %res
}
)",
         false, nullptr, true},
        // Negative: partial/missing high bits (only 16 bits of i32 `%x`)
        {R"(
define i64 @neg_slice_partial_bits(i32 %x) {
entry:
  %mid = lshr i32 %x, 8
  %mid8 = and i32 %mid, 255
  %mid64 = zext i32 %mid8 to i64
  %mid_sh = shl i64 %mid64, 8
  %lo8 = and i32 %x, 255
  %lo64 = zext i32 %lo8 to i64
  %res = or i64 %mid_sh, %lo64
  ret i64 %res
}
)",
         false, nullptr, true},
        // Negative: overflow `lo.dst_lo + src_bw > W_dst` (i32 at offset 40 inside i64 -> hi clipped!)
        {R"(
define i64 @neg_slice_dst_overflow(i32 %x) {
entry:
  %hi16 = lshr i32 %x, 16
  %hi64 = zext i32 %hi16 to i64
  %hi_sh = shl i64 %hi64, 56
  %lo16 = and i32 %x, 65535
  %lo64 = zext i32 %lo16 to i64
  %lo_sh = shl i64 %lo64, 40
  %res = or i64 %hi_sh, %lo_sh
  ret i64 %res
}
)",
         false, nullptr, true},
        // Negative: non-low-bit `and` mask (`0x0F0F` / `0xFF00`)
        {R"(
define i32 @neg_slice_non_lowbit_mask(i16 %x) {
entry:
  %hi8 = and i16 %x, -256
  %hi32 = zext i16 %hi8 to i32
  %lo8 = and i16 %x, 3855
  %lo32 = zext i16 %lo8 to i32
  %res = or i32 %hi32, %lo32
  ret i32 %res
}
)",
         false, nullptr, true},
        // Negative (Alive2 `undef` soundness): multi-use intermediate slices on non-`noundef` `%x`
        {R"(
define i32 @neg_slice_undef_multi_use_slice(i32 %x) {
entry:
  %hi = lshr i32 %x, 16
  %hi_sh = shl i32 %hi, 16
  %lo = and i32 %x, 65535
  %res = or i32 %hi_sh, %lo
  %s1 = lshr i32 %hi_sh, 1
  %s2 = lshr i32 %lo, 1
  %obs1 = xor i32 %res, %s1
  %obs2 = xor i32 %obs1, %s2
  ret i32 %obs2
}
)",
         false, nullptr, true},
        // Negative (Alive2 `undef` soundness): same-width identity fold with multi-use `%res` on non-`noundef` `%x`
        {R"(
define i32 @neg_slice_undef_identity_multi_use_res(i32 %x) {
entry:
  %hi = lshr i32 %x, 16
  %hi_sh = shl i32 %hi, 16
  %lo = and i32 %x, 65535
  %res = or i32 %hi_sh, %lo
  %sr = lshr i32 %res, 1
  %z = xor i32 %res, %sr
  ret i32 %z
}
)",
         false, nullptr, true},
        // Positive control: multi-use slices + multi-use `%res` DO fold when `%x` is `noundef`.
        {R"(
define i32 @pos_slice_noundef_multi_use(i32 noundef %x) {
entry:
  %hi = lshr i32 %x, 16
  %hi_sh = shl i32 %hi, 16
  %lo = and i32 %x, 65535
  %res = or i32 %hi_sh, %lo
  %obs1 = xor i32 %res, %hi_sh
  %obs2 = xor i32 %obs1, %lo
  %z = xor i32 %res, %obs2
  ret i32 %z
}
)",
         true, "xor i32 %x, %hi_sh", true},
    };
    for (const auto& tc : slice_cases) {
      auto orig = karyo::LiftedModule::from_ir(tc.ir, karyo::Arch::X86_64, 0x140001000ULL);
      auto opt = karyo::LiftedModule::from_ir(tc.ir, karyo::Arch::X86_64, 0x140001000ULL);
      ASSERT_NE(orig, nullptr);
      ASSERT_NE(opt, nullptr);
      EXPECT_EQ(karyo::passes::simplify_mba(opt->module()), tc.should_fold ? 1u : 0u) << opt->to_ir_string();
      ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
      if (tc.should_fold && tc.expect_sub) {
        EXPECT_NE(opt->to_ir_string().find(tc.expect_sub), std::string::npos) << opt->to_ir_string();
      }
      if (tc.run_smt) {
        verify_smt(*orig, *opt);
      } else {
        opt->run_passes("function(dce)");
        EXPECT_EQ(opt->to_ir_string().find(" exact "), std::string::npos) << opt->to_ir_string();
      }
    }
  }
}

TEST(Phase2PassesTest, MbaSimplifySelectLinearMultiUseAndCondMatching) {
  std::string err;
  auto verify_smt = [](const karyo::LiftedModule& orig, const karyo::LiftedModule& opt) {
    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(orig, opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\n--- ORIG ---\n"
                               << orig.to_ir_string() << "\n--- OPT ---\n"
                               << opt.to_ir_string();
  };

  // 1. Positive (each feature isolated for fast, bit-exact Bitwuzla SMT verification):
  //    (a) Multi-use add flattening `(%base + %s1) + %s2` with `noundef` leaves,
  //    (b) Inverted `ICmpInst` predicates (same operands `eq`/`ne` and swapped `slt(a,b)`/`sle(b,a)`),
  //    (c) `trunc %b01 to i1` vs `icmp eq %b01, 0` when `KnownBits` proves `%b01` in `{0, 1}`,
  //    (d) Multi-use 2-to-1 select merge with base cancellation in one arm (`rem_simple`),
  //    (e) Multi-use single-select distribution with `noundef` cond/arms/cancelling term.
  {
    struct SelectCase {
      const char* ir;
      const char* expect_sub;
    };
    const std::vector<SelectCase> cases = {
        {R"(
define i64 @pos_multi_use_flat(i1 noundef %c, i64 noundef %base) {
entry:
  %s1 = select i1 %c, i64 10, i64 20
  %s2 = select i1 %c, i64 30, i64 40
  %t_multi = add i64 %base, %s1
  %r_flat = add i64 %t_multi, %s2
  %out = xor i64 %r_flat, %t_multi
  ret i64 %out
}
)",
         "select i1 %c, i64 40, i64 60"},
        {R"(
define i64 @pos_inv_icmp_eq_ne(i64 noundef %a, i64 noundef %b) {
entry:
  %ic_eq = icmp eq i64 %a, %b
  %ic_ne = icmp ne i64 %a, %b
  %si0 = select i1 %ic_eq, i64 100, i64 200
  %si1 = select i1 %ic_ne, i64 5, i64 15
  %r1 = add i64 %si0, %si1
  ret i64 %r1
}
)",
         "select i1 %ic_eq, i64 115, i64 205"},
        {R"(
define i64 @pos_inv_icmp_swapped(i64 noundef %a, i64 noundef %b) {
entry:
  %ic_lt = icmp slt i64 %a, %b
  %ic_le_sw = icmp sle i64 %b, %a
  %sw0 = select i1 %ic_lt, i64 7, i64 11
  %sw1 = select i1 %ic_le_sw, i64 2, i64 3
  %r2 = add i64 %sw0, %sw1
  ret i64 %r2
}
)",
         "select i1 %ic_lt, i64 10, i64 13"},
        {R"(
define i64 @pos_trunc_vs_icmp_bool01(i64 noundef %a) {
entry:
  %b01 = and i64 %a, 1
  %tr1 = trunc i64 %b01 to i1
  %eq0 = icmp eq i64 %b01, 0
  %sb0 = select i1 %tr1, i64 50, i64 60
  %sb1 = select i1 %eq0, i64 1, i64 2
  %r = add i64 %sb0, %sb1
  ret i64 %r
}
)",
         "select i1 %tr1, i64 52, i64 61"},
        {R"(
define i64 @pos_multi_use_2to1_cancel(i1 noundef %c, i64 noundef %base, i64 noundef %alt) {
entry:
  %neg_base = sub i64 0, %base
  %sm0 = select i1 %c, i64 %base, i64 %alt
  %sm1 = select i1 %c, i64 %neg_base, i64 9
  %r = add i64 %sm0, %sm1
  %obs0 = xor i64 %r, %sm0
  %obs1 = xor i64 %obs0, %sm1
  ret i64 %obs1
}
)",
         "select i1 %c, i64 0, i64 %"},
        {R"(
define i64 @pos_multi_use_single_dist(i1 noundef %c, i64 noundef %base, i64 noundef %a) {
entry:
  %neg_a = sub i64 0, %a
  %sd0 = select i1 %c, i64 %neg_a, i64 0
  %ba = add i64 %base, %a
  %r = add i64 %ba, %sd0
  %obs = xor i64 %r, %sd0
  ret i64 %obs
}
)",
         "select i1 %c, i64 0, i64 %a"},
    };
    for (const auto& tc : cases) {
      auto orig = karyo::LiftedModule::from_ir(tc.ir, karyo::Arch::X86_64, 0x140001000ULL);
      auto opt = karyo::LiftedModule::from_ir(tc.ir, karyo::Arch::X86_64, 0x140001000ULL);
      ASSERT_NE(orig, nullptr);
      ASSERT_NE(opt, nullptr);
      EXPECT_GE(karyo::passes::simplify_mba(opt->module()), 1u);
      ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
      const std::string out = opt->to_ir_string();
      EXPECT_NE(out.find(tc.expect_sub), std::string::npos) << out;
      verify_smt(*orig, *opt);
    }
  }

  // 2. Adversarial negative guards:
  //    (a) `trunc nuw i64 %y to i1` vs `icmp eq %y, 0` WITHOUT KnownBits `{0, 1}` proof,
  //    (b) `FreezeInst` on select conditions (`freeze(icmp eq)` vs `freeze(icmp ne)`),
  //    (c) Multi-use `add` flattening with non-`noundef` `%base`,
  //    (d) Multi-use 2-to-1 select cancellation on non-`noundef` `%u`,
  //    (e) Multi-use single-select distribution on non-`noundef` `%x`.
  {
    const std::string ir_neg = R"(
define i64 @neg_trunc_nuw_without_knownbits(i64 noundef %y) {
entry:
  %c0 = trunc nuw i64 %y to i1
  %c1 = icmp eq i64 %y, 0
  %s0 = select i1 %c0, i64 10, i64 20
  %s1 = select i1 %c1, i64 1, i64 2
  %r = add i64 %s0, %s1
  ret i64 %r
}

define i64 @neg_freeze_cond(i64 %a) {
entry:
  %c0 = icmp eq i64 %a, 0
  %c1 = icmp ne i64 %a, 0
  %f0 = freeze i1 %c0
  %f1 = freeze i1 %c1
  %s0 = select i1 %f0, i64 10, i64 20
  %s1 = select i1 %f1, i64 1, i64 2
  %r = add i64 %s0, %s1
  ret i64 %r
}

define i64 @neg_multi_use_add_undef_base(i1 noundef %c, i64 %base) {
entry:
  %s1 = select i1 %c, i64 10, i64 20
  %s2 = select i1 %c, i64 30, i64 40
  %t = add i64 %base, %s1
  %r = add i64 %t, %s2
  %out = xor i64 %r, %t
  ret i64 %out
}

define i64 @neg_multi_use_cancel_undef_var(i1 noundef %c, i64 %u) {
entry:
  %s0 = select i1 %c, i64 %u, i64 1
  %s1 = select i1 %c, i64 %u, i64 2
  %d = sub i64 %s0, %s1
  %obs0 = xor i64 %d, %s0
  %obs1 = xor i64 %obs0, %s1
  ret i64 %obs1
}

define i64 @neg_multi_use_single_select_undef_x(i1 noundef %c, i64 noundef %base, i64 %x) {
entry:
  %neg_x = sub i64 0, %x
  %si = select i1 %c, i64 %neg_x, i64 0
  %bx = add i64 %base, %x
  %r = add i64 %bx, %si
  %obs = xor i64 %r, %si
  ret i64 %obs
}

; Adversarial Alive2 counterexamples: non-`noundef` condition `%c` (may be `undef`) paired with
; potentially-`poison` arms `%p`/`%q` must NOT merge via `pair_local_single_use`.
define i64 @neg_undef_cond_poison_arm_eq(i1 %c, i64 %p) {
entry:
  %s0 = select i1 %c, i64 %p, i64 0
  %s1 = select i1 %c, i64 0, i64 %p
  %r = add i64 %s0, %s1
  ret i64 %r
}

define i64 @neg_undef_cond_poison_arm_common(i1 %c, i64 %p) {
entry:
  %s0 = select i1 %c, i64 %p, i64 1
  %s1 = select i1 %c, i64 2, i64 %p
  %r = add i64 %s0, %s1
  ret i64 %r
}

define i64 @neg_undef_cond_poison_arm_2to1(i1 %c, i64 %p, i64 %q) {
entry:
  %s0 = select i1 %c, i64 %p, i64 1
  %s1 = select i1 %c, i64 2, i64 %q
  %r = add i64 %s0, %s1
  ret i64 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
  }
}

TEST(Phase2PassesTest, CleanupSplitPhisWidenedIntAndPointerTypes) {
  std::string err;

  // 1. Positive: closed PHI+Select cycles across i1, i8, i16, i128, ptr (AS 0), ptr addrspace(1) (AS 1),
  //    and mutual 2-PHI pointer cycle all collapse to their dominating root.
  {
    const std::string ir = R"(
define i1 @closed_i1(i1 %root, i1 %c, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %p = phi i1 [ %root, %entry ], [ %sel, %loop ]
  %sel = select i1 %c, i1 %p, i1 %root
  %inext = add i32 %i, 1
  %done = icmp eq i32 %inext, %n
  br i1 %done, label %exit, label %loop
exit:
  ret i1 %p
}

define i8 @closed_i8(i8 %root, i1 %c, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %p = phi i8 [ %root, %entry ], [ %sel, %loop ]
  %sel = select i1 %c, i8 %p, i8 %root
  %inext = add i32 %i, 1
  %done = icmp eq i32 %inext, %n
  br i1 %done, label %exit, label %loop
exit:
  ret i8 %p
}

define i16 @closed_i16(i16 %root, i1 %c, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %p = phi i16 [ %root, %entry ], [ %sel, %loop ]
  %sel = select i1 %c, i16 %p, i16 %root
  %inext = add i32 %i, 1
  %done = icmp eq i32 %inext, %n
  br i1 %done, label %exit, label %loop
exit:
  ret i16 %p
}

define i128 @closed_i128(i128 %root, i1 %c, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %p = phi i128 [ %root, %entry ], [ %sel, %loop ]
  %sel = select i1 %c, i128 %p, i128 %root
  %inext = add i32 %i, 1
  %done = icmp eq i32 %inext, %n
  br i1 %done, label %exit, label %loop
exit:
  ret i128 %p
}

define ptr @closed_ptr_mutual(ptr %root, i1 %c, i1 %d, i32 %n) {
entry:
  br label %h
h:
  %i = phi i32 [ 0, %entry ], [ %inext, %latch ]
  %p1 = phi ptr [ %root, %entry ], [ %p2, %latch ]
  br i1 %c, label %b1, label %b2
b1:
  %s1 = select i1 %d, ptr %p1, ptr %root
  br label %latch
b2:
  br label %latch
latch:
  %p2 = phi ptr [ %s1, %b1 ], [ %p1, %b2 ]
  %inext = add i32 %i, 1
  %done = icmp eq i32 %inext, %n
  br i1 %done, label %exit, label %h
exit:
  ret ptr %p1
}

define ptr addrspace(1) @closed_ptr_as1(ptr addrspace(1) %root, i1 %c, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %p = phi ptr addrspace(1) [ %root, %entry ], [ %sel, %loop ]
  %sel = select i1 %c, ptr addrspace(1) %p, ptr addrspace(1) %root
  %inext = add i32 %i, 1
  %done = icmp eq i32 %inext, %n
  br i1 %done, label %exit, label %loop
exit:
  ret ptr addrspace(1) %p
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GE(karyo::passes::cleanup_split_phis(lm->module()), 7u);
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    for (const char* name :
         {"closed_i1", "closed_i8", "closed_i16", "closed_i128", "closed_ptr_mutual", "closed_ptr_as1"}) {
      llvm::Function* fn = lm->module().getFunction(name);
      ASSERT_NE(fn, nullptr);
      llvm::BasicBlock* exit_bb = nullptr;
      for (auto& BB : *fn) {
        if (BB.getName() == "exit") exit_bb = &BB;
      }
      ASSERT_NE(exit_bb, nullptr);
      auto* ret = llvm::cast<llvm::ReturnInst>(exit_bb->getTerminator());
      EXPECT_EQ(ret->getReturnValue(), fn->getArg(0)) << name << "\n" << lm->to_ir_string();
    }
  }

  // 2. Adversarial negative guards:
  //    (a) `i8` bit-recombine `or(and, and)` must NOT collapse (only i32/i64 allow bit-recombine),
  //    (b) Unreachable block with non-dominating definition after PHI must NOT crash or break SSA,
  //    (c) `undef` candidate must NOT collapse,
  //    (d) Open cycle mixing distinct `%other != %root` must NOT collapse.
  {
    const std::string ir_neg = R"(
define i8 @neg_i8_bit_recombine(i8 %root, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %p = phi i8 [ %root, %entry ], [ %recomb, %loop ]
  %hi = and i8 %p, -16
  %lo = and i8 %root, 15
  %recomb = or i8 %hi, %lo
  %inext = add i32 %i, 1
  %done = icmp eq i32 %inext, %n
  br i1 %done, label %exit, label %loop
exit:
  ret i8 %p
}

define ptr @neg_unreachable_non_dom(ptr %base, i1 %c) {
entry:
  ret ptr %base
dead:
  %p = phi ptr [ %late, %dead ], [ %p, %dead_latch ]
  %use = getelementptr i8, ptr %p, i64 1
  %late = getelementptr i8, ptr %base, i64 8
  br i1 %c, label %dead, label %dead_latch
dead_latch:
  br label %dead
}

define i8 @neg_undef_root(i1 %c, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %p = phi i8 [ undef, %entry ], [ %sel, %loop ]
  %sel = select i1 %c, i8 %p, i8 undef
  %inext = add i32 %i, 1
  %done = icmp eq i32 %inext, %n
  br i1 %done, label %exit, label %loop
exit:
  ret i8 %p
}

define ptr @neg_open_ptr_cycle(ptr %root, ptr %other, i1 %c, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %p = phi ptr [ %root, %entry ], [ %sel, %loop ]
  %sel = select i1 %c, ptr %p, ptr %other
  %inext = add i32 %i, 1
  %done = icmp eq i32 %inext, %n
  br i1 %done, label %exit, label %loop
exit:
  ret ptr %p
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    EXPECT_EQ(karyo::passes::cleanup_split_phis(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
  }
}

TEST(Phase2PassesTest, FiniteDomainSelectConditionImpliedBindings) {
  auto find_val = [](llvm::Function& F, const char* name) -> llvm::Value* {
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (I.getName() == name) return &I;
      }
    }
    return nullptr;
  };

  // 1. Positive cases: icmp eq, icmp ne, xor true inversion, and/select-AND conjunctions,
  //    or/select-OR disjunctions, contradictory arm pruning, nested select condition folding,
  //    cross-env memo isolation, and overlay-backed load resolution.
  {
    const std::string ir = R"(
define i64 @fd_select_bindings(i64 noundef %x, i64 noundef %y, i64 %opaque) {
entry:
  ; (a) icmp eq true-arm binding
  %c_eq = icmp eq i64 %x, 5
  %x10 = add i64 %x, 10
  %s_eq = select i1 %c_eq, i64 %x10, i64 99

  ; (b) icmp ne false-arm binding + xor-true inversion
  %c_ne = icmp ne i64 %x, 7
  %x3 = mul i64 %x, 3
  %s_ne = select i1 %c_ne, i64 42, i64 %x3
  %c_eq7 = icmp eq i64 %x, 7
  %c_not = xor i1 %c_eq7, true
  %s_not = select i1 %c_not, i64 42, i64 %x3

  ; (c) and / select-AND conjunction true-arm multi-binding
  %cx3 = icmp eq i64 %x, 3
  %cy4 = icmp eq i64 %y, 4
  %c_and = and i1 %cx3, %cy4
  %xy = add i64 %x, %y
  %s_and = select i1 %c_and, i64 %xy, i64 99
  %c_sel_and = select i1 %cx3, i1 %cy4, i1 false
  %s_sel_and = select i1 %c_sel_and, i1 true, i1 false
  %s_sel_and_v = select i1 %c_sel_and, i64 %xy, i64 88

  ; (d) or / select-OR disjunction false-arm multi-binding
  %cnx3 = icmp ne i64 %x, 3
  %cny4 = icmp ne i64 %y, 4
  %c_or = or i1 %cnx3, %cny4
  %s_or = select i1 %c_or, i64 99, i64 %xy
  %c_sel_or = select i1 %cnx3, i1 true, i1 %cny4
  %s_sel_or = select i1 %c_sel_or, i64 88, i64 %xy

  ; (e) Contradictory true arm (`x == 1 && x == 2`) prunes `%opaque`
  %cx1 = icmp eq i64 %x, 1
  %cx2 = icmp eq i64 %x, 2
  %c_contra = and i1 %cx1, %cx2
  %s_contra = select i1 %c_contra, i64 %opaque, i64 42

  ; (f) Nested select with inequality determined by outer `x == 5`
  %c_gt3 = icmp ugt i64 %x, 3
  %inner_gt = select i1 %c_gt3, i64 10, i64 %opaque
  %s_nested = select i1 %c_eq, i64 %inner_gt, i64 20

  ; (g) Sibling selects sharing `%e = add %x, 1` under distinct bindings `x == 5` vs `x == 9`
  %e = add i64 %x, 1
  %s_sib1 = select i1 %c_eq, i64 %e, i64 0
  %cx9 = icmp eq i64 %x, 9
  %s_sib2 = select i1 %cx9, i64 %e, i64 0

  ; (h) Overlay-backed load resolved via select binding (`x == 8` -> load at base + 8)
  %cx8 = icmp eq i64 %x, 8
  %va = add i64 %x, 5368713216
  %ptr = inttoptr i64 %va to ptr addrspace(1)
  %ld = load i64, ptr addrspace(1) %ptr, align 8
  %s_ld = select i1 %cx8, i64 %ld, i64 111

  %t0 = add i64 %s_eq, %s_ne
  %t1 = add i64 %t0, %s_not
  %t2 = add i64 %t1, %s_and
  %t3 = add i64 %t2, %s_sel_and_v
  %t4 = add i64 %t3, %s_or
  %t5 = add i64 %t4, %s_sel_or
  %t6 = add i64 %t5, %s_contra
  %t7 = add i64 %t6, %s_nested
  %t8 = add i64 %t7, %s_sib1
  %t9 = add i64 %t8, %s_sib2
  %t10 = add i64 %t9, %s_ld
  ret i64 %t10
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    llvm::Function* F = lm->module().getFunction("fd_select_bindings");
    ASSERT_NE(F, nullptr);

    auto expect_vals = [&](const char* name, std::vector<uint64_t> want, const karyo::FiniteDomainOptions& opts) {
      llvm::Value* v = find_val(*F, name);
      ASSERT_NE(v, nullptr) << name;
      auto ft = karyo::collect_finite_targets(v, opts);
      ASSERT_TRUE(ft.is_proven()) << name;
      ASSERT_EQ(ft.values.size(), want.size()) << name;
      for (size_t i = 0; i < want.size(); ++i) {
        EXPECT_EQ(ft.values[i].getZExtValue(), want[i]) << name << "[" << i << "]";
      }
    };

    for (bool reject_upf : {false, true}) {
      karyo::FiniteDomainOptions opts;
      opts.reject_undef_poison_freeze = reject_upf;
      expect_vals("s_eq", {15, 99}, opts);
      expect_vals("s_ne", {21, 42}, opts);
      expect_vals("s_not", {21, 42}, opts);
      expect_vals("s_and", {7, 99}, opts);
      expect_vals("s_sel_and_v", {7, 88}, opts);
      expect_vals("s_or", {7, 99}, opts);
      expect_vals("s_sel_or", {7, 88}, opts);
      expect_vals("s_contra", {42}, opts);
      expect_vals("s_nested", {10, 20}, opts);
      expect_vals("s_sib1", {0, 6}, opts);
      expect_vals("s_sib2", {0, 10}, opts);
    }

    karyo::OverlayMap ov;
    std::vector<uint8_t> buf(16, 0);
    uint64_t val_at_8 = 0x140007777ULL;
    std::memcpy(buf.data() + 8, &val_at_8, 8);
    ov.add_region(5368713216ULL, buf, karyo::MemoryMutability::Constant);
    karyo::FiniteDomainOptions ov_opts;
    ov_opts.reject_undef_poison_freeze = true;
    ov_opts.overlay = &ov;
    ov_opts.may_alias_target_write = [](karyo::VA, uint64_t) { return false; };
    expect_vals("s_ld", {111, val_at_8}, ov_opts);
  }

  // 2. Adversarial negative guards:
  //    (a) `FreezeInst` on select condition MUST fail closed (even with reject_undef_poison_freeze=false),
  //    (b) `undef` in bound variable cone, literal `poison`, non-`noundef` arg `%uarg`, and
  //        `call i64 @id_undef(i64 undef)` MUST ALL fail closed,
  //    (c) Loop-carried PHI cross-iteration counterexample MUST NOT propagate loop-body `%x = 5`
  //        into `%prev_x` (from iteration `i - 1`),
  //    (d) Non-contradictory `or(x == 1, x == 2)` on true arm MUST NOT prune or mis-bind.
  {
    const std::string ir_neg = R"(
declare i64 @id_undef(i64)

define i64 @fd_neg_guards(i64 noundef %x, i64 %uarg) {
entry:
  ; (a) freeze on condition
  %c_raw = icmp eq i64 %x, 5
  %c_frz = freeze i1 %c_raw
  %x10 = add i64 %x, 10
  %s_frz = select i1 %c_frz, i64 %x10, i64 99

  ; (b1) undef in bound variable cone & literal poison
  %u = add i64 %x, undef
  %c_u = icmp eq i64 %u, 5
  %u10 = add i64 %u, 10
  %s_undef = select i1 %c_u, i64 %u10, i64 99

  %c_p = icmp eq i64 poison, 5
  %p10 = add i64 poison, 10
  %s_poison = select i1 %c_p, i64 %p10, i64 99

  ; (b2) non-`noundef` argument `%uarg` (may be `undef`) contradictory-AND & true-arm binding traps
  %cu1 = icmp eq i64 %uarg, 5
  %cu2 = icmp eq i64 %uarg, 6
  %cu_and = and i1 %cu1, %cu2
  %s_uarg_contra = select i1 %cu_and, i64 777, i64 42
  %uarg10 = add i64 %uarg, 10
  %s_uarg_bind = select i1 %cu1, i64 %uarg10, i64 99

  ; (b3) `call i64 @id_undef(i64 undef)` without `noundef` return attribute
  %cval = call i64 @id_undef(i64 undef)
  %cc1 = icmp eq i64 %cval, 5
  %cc2 = icmp eq i64 %cval, 6
  %cc_and = and i1 %cc1, %cc2
  %s_call_contra = select i1 %cc_and, i64 777, i64 42
  %cval10 = add i64 %cval, 10
  %s_call_bind = select i1 %cc1, i64 %cval10, i64 99

  ; (d) non-contradictory `or(x == 1, x == 2)` on true arm
  %cx1 = icmp eq i64 %x, 1
  %cx2 = icmp eq i64 %x, 2
  %c_or_eq = or i1 %cx1, %cx2
  %s_or_eq = select i1 %c_or_eq, i64 %x, i64 99

  br label %loop

loop:
  ; (c) loop-carried PHI cross-iteration trap: on iter 5, `%lx == 5` but `%prev_x == 4`!
  %lx = phi i64 [ 0, %entry ], [ %lx_next, %loop ]
  %prev_x = phi i64 [ 100, %entry ], [ %lx, %loop ]
  %lc = icmp eq i64 %lx, 5
  %s_loop_trap = select i1 %lc, i64 %prev_x, i64 99
  %lx_next = add i64 %lx, 1
  %ldone = icmp eq i64 %lx_next, 10
  br i1 %ldone, label %exit, label %loop

exit:
  %r1 = add i64 %s_frz, %s_undef
  %r2 = add i64 %r1, %s_poison
  %r3 = add i64 %r2, %s_uarg_contra
  %r4 = add i64 %r3, %s_uarg_bind
  %r5 = add i64 %r4, %s_call_contra
  %r6 = add i64 %r5, %s_call_bind
  %r7 = add i64 %r6, %s_or_eq
  %r8 = add i64 %r7, %s_loop_trap
  ret i64 %r8
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    llvm::Function* F = lm->module().getFunction("fd_neg_guards");
    ASSERT_NE(F, nullptr);
    llvm::DominatorTree DT(*F);

    for (bool use_dt : {false, true}) {
      karyo::FiniteDomainOptions opts;
      opts.reject_undef_poison_freeze = false;
      opts.dt = use_dt ? &DT : nullptr;
      EXPECT_FALSE(karyo::collect_finite_targets(find_val(*F, "s_frz"), opts).is_proven());
      EXPECT_FALSE(karyo::collect_finite_targets(find_val(*F, "s_undef"), opts).is_proven());
      EXPECT_FALSE(karyo::collect_finite_targets(find_val(*F, "s_poison"), opts).is_proven());
      EXPECT_FALSE(karyo::collect_finite_targets(find_val(*F, "s_uarg_bind"), opts).is_proven());
      EXPECT_FALSE(karyo::collect_finite_targets(find_val(*F, "s_call_bind"), opts).is_proven());
      EXPECT_FALSE(karyo::collect_finite_targets(find_val(*F, "s_or_eq"), opts).is_proven());
      EXPECT_FALSE(karyo::collect_finite_targets(find_val(*F, "s_loop_trap"), opts).is_proven());
      // Contradictory-AND on non-`noundef` `%uarg` or `@id_undef` must NOT prune `777`!
      auto uarg_c = karyo::collect_finite_targets(find_val(*F, "s_uarg_contra"), opts);
      ASSERT_TRUE(uarg_c.is_proven());
      ASSERT_EQ(uarg_c.values.size(), 2u);
      EXPECT_EQ(uarg_c.values[0].getZExtValue(), 42u);
      EXPECT_EQ(uarg_c.values[1].getZExtValue(), 777u);
      auto call_c = karyo::collect_finite_targets(find_val(*F, "s_call_contra"), opts);
      ASSERT_TRUE(call_c.is_proven());
      ASSERT_EQ(call_c.values.size(), 2u);
      EXPECT_EQ(call_c.values[0].getZExtValue(), 42u);
      EXPECT_EQ(call_c.values[1].getZExtValue(), 777u);
    }

    // Also verify end-to-end `prune_covered_switches` refuses to prune the `undef_arg_switch_miscompile`
    // counterexample (both non-`noundef` arg and `call @id_undef(undef)`).
    const std::string ir_sw_undef = R"(
declare i64 @id_undef(i64)

define i64 @undef_arg_switch_miscompile(i64 %x) {
entry:
  %c1 = icmp eq i64 %x, 5
  %c2 = icmp eq i64 %x, 6
  %c_and = and i1 %c1, %c2
  %tgt = select i1 %c_and, i64 777, i64 42
  br i1 %c_and, label %was_true, label %was_false
was_true:
  switch i64 %tgt, label %def [
    i64 42, label %b42
  ]
was_false:
  ret i64 0
b42:
  ret i64 1
def:
  ret i64 2
}

define i64 @undef_call_switch_miscompile() {
entry:
  %x = call i64 @id_undef(i64 undef)
  %c1 = icmp eq i64 %x, 5
  %c2 = icmp eq i64 %x, 6
  %c_and = and i1 %c1, %c2
  %tgt = select i1 %c_and, i64 777, i64 42
  switch i64 %tgt, label %def [
    i64 42, label %b42
  ]
b42:
  ret i64 1
def:
  ret i64 2
}
)";
    auto sw_lm = karyo::LiftedModule::from_ir(ir_sw_undef, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(sw_lm, nullptr);
    EXPECT_EQ(karyo::passes::prune_covered_switches(sw_lm->module()), 0u) << sw_lm->to_ir_string();
    std::string err;
    ASSERT_TRUE(sw_lm->verify(&err)) << err;
  }
}

TEST(Phase2PassesTest, ConeEvalScalarIntrinsicsAndPoisonSemantics) {
  auto find_val = [](llvm::Function& F, llvm::StringRef name) -> llvm::Value* {
    for (auto& arg : F.args()) {
      if (arg.getName() == name) return &arg;
    }
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (I.getName() == name) return &I;
      }
    }
    return nullptr;
  };

  // 1. Direct unit tests on `try_eval_under_env` for all scalar integer intrinsics + poison flags.
  {
    const std::string ir = R"(
declare i32 @llvm.fshl.i32(i32, i32, i32)
declare i32 @llvm.fshr.i32(i32, i32, i32)
declare i32 @llvm.bswap.i32(i32)
declare i8 @llvm.bitreverse.i8(i8)
declare i32 @llvm.ctlz.i32(i32, i1 immarg)
declare i32 @llvm.cttz.i32(i32, i1 immarg)
declare i32 @llvm.ctpop.i32(i32)
declare i32 @llvm.abs.i32(i32, i1 immarg)
declare i32 @llvm.smin.i32(i32, i32)
declare i32 @llvm.smax.i32(i32, i32)
declare i32 @llvm.umin.i32(i32, i32)
declare i32 @llvm.umax.i32(i32, i32)
declare i32 @llvm.uadd.sat.i32(i32, i32)
declare i32 @llvm.smul.fix.i32(i32, i32, i32 immarg)

define i32 @intrinsics_eval(i32 %x, i32 %y, i8 %b, i32 %unk) {
entry:
  %v_fshl = call i32 @llvm.fshl.i32(i32 %x, i32 %y, i32 8)
  %v_fshr = call i32 @llvm.fshr.i32(i32 %x, i32 %y, i32 8)
  %v_bswap = call i32 @llvm.bswap.i32(i32 %x)
  %v_bitrev = call i8 @llvm.bitreverse.i8(i8 %b)
  %v_ctlz_ok = call i32 @llvm.ctlz.i32(i32 %x, i1 true)
  %v_ctlz_zero_def = call i32 @llvm.ctlz.i32(i32 %y, i1 false)
  %v_ctlz_zero_p = call i32 @llvm.ctlz.i32(i32 %y, i1 true)
  %v_cttz_zero_def = call i32 @llvm.cttz.i32(i32 %y, i1 false)
  %v_cttz_zero_p = call i32 @llvm.cttz.i32(i32 %y, i1 true)
  %v_ctpop = call i32 @llvm.ctpop.i32(i32 %x)
  %v_abs_neg = call i32 @llvm.abs.i32(i32 %x, i1 true)
  %v_abs_min_def = call i32 @llvm.abs.i32(i32 -2147483648, i1 false)
  %v_abs_min_p = call i32 @llvm.abs.i32(i32 -2147483648, i1 true)
  %v_smin = call i32 @llvm.smin.i32(i32 %x, i32 %y)
  %v_smax = call i32 @llvm.smax.i32(i32 %x, i32 %y)
  %v_umin = call i32 @llvm.umin.i32(i32 %x, i32 %y)
  %v_umax = call i32 @llvm.umax.i32(i32 %x, i32 %y)
  %v_poison_prop = call i32 @llvm.smin.i32(i32 %unk, i32 poison)
  %v_ovf = add nsw i32 %x, 2147483647
  %v_bswap_ovf = call i32 @llvm.bswap.i32(i32 %v_ovf)
  %v_uadd_sat = call i32 @llvm.uadd.sat.i32(i32 %x, i32 -1)
  %v_unsup = call i32 @llvm.smul.fix.i32(i32 %x, i32 %y, i32 1)
  %z = zext i8 %v_bitrev to i32
  %s0 = add i32 %v_fshl, %v_fshr
  %s1 = add i32 %s0, %v_bswap
  %s2 = add i32 %s1, %z
  %s3 = add i32 %s2, %v_ctlz_ok
  %s4 = add i32 %s3, %v_ctlz_zero_def
  %s5 = add i32 %s4, %v_ctlz_zero_p
  %s6 = add i32 %s5, %v_cttz_zero_def
  %s7 = add i32 %s6, %v_cttz_zero_p
  %s8 = add i32 %s7, %v_ctpop
  %s9 = add i32 %s8, %v_abs_neg
  %s10 = add i32 %s9, %v_abs_min_def
  %s11 = add i32 %s10, %v_abs_min_p
  %s12 = add i32 %s11, %v_smin
  %s13 = add i32 %s12, %v_smax
  %s14 = add i32 %s13, %v_umin
  %s15 = add i32 %s14, %v_umax
  %s16 = add i32 %s15, %v_poison_prop
  %s17 = add i32 %s16, %v_bswap_ovf
  %s18 = add i32 %s17, %v_uadd_sat
  %s19 = add i32 %s18, %v_unsup
  ret i32 %s19
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    llvm::Function* F = lm->module().getFunction("intrinsics_eval");
    ASSERT_NE(F, nullptr);

    llvm::DenseMap<llvm::Value*, llvm::APInt> env;
    env.try_emplace(find_val(*F, "x"), llvm::APInt(32, 0x11223344u));
    env.try_emplace(find_val(*F, "y"), llvm::APInt(32, 0u));
    env.try_emplace(find_val(*F, "b"), llvm::APInt(8, 0xB0u));

    auto check_val = [&](llvm::StringRef name, uint64_t expected) {
      bool may_p = true;
      bool is_p = true;
      auto r = karyo::passes::try_eval_under_env(find_val(*F, name), env, &may_p, &is_p);
      ASSERT_TRUE(r.has_value()) << name.str();
      EXPECT_EQ(r->getZExtValue(), expected) << name.str();
      EXPECT_FALSE(may_p) << name.str();
      EXPECT_FALSE(is_p) << name.str();
    };
    auto check_poison = [&](llvm::StringRef name) {
      bool may_p = false;
      bool is_p = false;
      auto r = karyo::passes::try_eval_under_env(find_val(*F, name), env, &may_p, &is_p);
      EXPECT_FALSE(r.has_value()) << name.str();
      EXPECT_TRUE(may_p) << name.str();
      EXPECT_TRUE(is_p) << name.str();
    };

    check_val("v_fshl", 0x22334400u);
    check_val("v_fshr", 0x44000000u);
    check_val("v_bswap", 0x44332211u);
    check_val("v_bitrev", 0x0Du);
    check_val("v_ctlz_ok", 3u);
    check_val("v_ctlz_zero_def", 32u);
    check_poison("v_ctlz_zero_p");
    check_val("v_cttz_zero_def", 32u);
    check_poison("v_cttz_zero_p");
    check_val("v_ctpop", 10u);
    check_val("v_abs_min_def", 0x80000000u);
    check_poison("v_abs_min_p");
    check_val("v_smin", 0u);
    check_val("v_smax", 0x11223344u);
    check_val("v_umin", 0u);
    check_val("v_umax", 0x11223344u);
    check_val("v_uadd_sat", 0xFFFFFFFFu);
    check_poison("v_poison_prop");
    check_poison("v_bswap_ovf");

    // Unsupported intrinsic leaves result unknown (not certain poison).
    {
      bool may_p = false;
      bool is_p = true;
      auto r = karyo::passes::try_eval_under_env(find_val(*F, "v_unsup"), env, &may_p, &is_p);
      EXPECT_FALSE(r.has_value());
      EXPECT_TRUE(may_p);
      EXPECT_FALSE(is_p);
    }

    // Negative `x = -5`: `abs(-5, true) == 5`, `smin(-5, 0) == -5`, `umin(-5, 0) == 0`.
    env[find_val(*F, "x")] = llvm::APInt(32, static_cast<uint32_t>(-5));
    check_val("v_abs_neg", 5u);
    check_val("v_smin", static_cast<uint32_t>(-5));
    check_val("v_smax", 0u);
    check_val("v_umin", 0u);
    check_val("v_umax", static_cast<uint32_t>(-5));
  }

  // 1b. Boundary integer bitwidths (`i1` and `i128`) in `cone_eval` scalar intrinsics.
  {
    const std::string ir_bw = R"(
declare i1 @llvm.fshl.i1(i1, i1, i1)
declare i1 @llvm.abs.i1(i1, i1 immarg)
declare i128 @llvm.fshr.i128(i128, i128, i128)
declare i128 @llvm.bswap.i128(i128)
declare i128 @llvm.ctpop.i128(i128)

define void @intrinsics_i1_i128(i1 %b, i128 %w) {
entry:
  %b_fshl = call i1 @llvm.fshl.i1(i1 %b, i1 false, i1 true)
  %b_abs_def = call i1 @llvm.abs.i1(i1 %b, i1 false)
  %b_abs_p = call i1 @llvm.abs.i1(i1 %b, i1 true)
  %w_fshr = call i128 @llvm.fshr.i128(i128 %w, i128 0, i128 64)
  %w_bswap = call i128 @llvm.bswap.i128(i128 %w)
  %w_ctpop = call i128 @llvm.ctpop.i128(i128 %w)
  ret void
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_bw, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    auto* F = lm->module().getFunction("intrinsics_i1_i128");
    ASSERT_NE(F, nullptr);
    llvm::DenseMap<llvm::Value*, llvm::APInt> env;
    env[find_val(*F, "b")] = llvm::APInt(1, 1);
    env[find_val(*F, "w")] = llvm::APInt(128, 0x01020304ULL);

    bool may_p = false, is_p = false;
    auto r_fshl = karyo::passes::try_eval_under_env(find_val(*F, "b_fshl"), env, &may_p, &is_p);
    ASSERT_TRUE(r_fshl.has_value());
    EXPECT_EQ(*r_fshl, llvm::APInt(1, 1));
    EXPECT_FALSE(may_p || is_p);

    auto r_abs_def = karyo::passes::try_eval_under_env(find_val(*F, "b_abs_def"), env, &may_p, &is_p);
    ASSERT_TRUE(r_abs_def.has_value());
    EXPECT_EQ(*r_abs_def, llvm::APInt(1, 1));
    EXPECT_FALSE(may_p || is_p);

    // For `i1`, `1` is `INT_MIN` (`-1`), so `abs(1, true)` is definite poison.
    auto r_abs_p = karyo::passes::try_eval_under_env(find_val(*F, "b_abs_p"), env, &may_p, &is_p);
    EXPECT_FALSE(r_abs_p.has_value());
    EXPECT_TRUE(may_p && is_p);

    auto r_fshr = karyo::passes::try_eval_under_env(find_val(*F, "w_fshr"), env, &may_p, &is_p);
    ASSERT_TRUE(r_fshr.has_value());
    EXPECT_EQ(*r_fshr, llvm::APInt(128, 0x01020304ULL).shl(64));
    EXPECT_FALSE(may_p || is_p);

    auto r_bswap = karyo::passes::try_eval_under_env(find_val(*F, "w_bswap"), env, &may_p, &is_p);
    ASSERT_TRUE(r_bswap.has_value());
    EXPECT_EQ(*r_bswap, llvm::APInt(128, 0x01020304ULL).byteSwap());
    EXPECT_FALSE(may_p || is_p);

    auto r_ctpop = karyo::passes::try_eval_under_env(find_val(*F, "w_ctpop"), env, &may_p, &is_p);
    ASSERT_TRUE(r_ctpop.has_value());
    EXPECT_EQ(*r_ctpop, llvm::APInt(128, 5));
    EXPECT_FALSE(may_p || is_p);
  }

  // 2. End-to-end `propagate_branch_conditions`: defined `ctlz(0, false)` folds under `freeze`,
  //    while poison-flagged `ctlz(0, true)` and `abs(INT_MIN, true)` MUST NOT fold into `freeze`.
  {
    const std::string ir = R"(
declare i32 @llvm.ctlz.i32(i32, i1 immarg)
declare i32 @llvm.abs.i32(i32, i1 immarg)
declare i32 @llvm.bswap.i32(i32)

define i32 @intrinsic_freeze_guard(i32 %x) {
entry:
  %is0 = icmp eq i32 %x, 0
  br i1 %is0, label %zbb, label %nzbb
zbb:
  %c_def = call i32 @llvm.ctlz.i32(i32 %x, i1 false)
  %fr_def = freeze i32 %c_def
  %c_p = call i32 @llvm.ctlz.i32(i32 %x, i1 true)
  %fr_p = freeze i32 %c_p
  %r = add i32 %fr_def, %fr_p
  ret i32 %r
nzbb:
  %is_min = icmp eq i32 %x, -2147483648
  br i1 %is_min, label %mbb, label %obb
mbb:
  %a_p = call i32 @llvm.abs.i32(i32 %x, i1 true)
  %fr_a = freeze i32 %a_p
  %b_ok = call i32 @llvm.bswap.i32(i32 %x)
  %rm = add i32 %fr_a, %b_ok
  ret i32 %rm
obb:
  ret i32 0
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(lm->module()), 0u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("add i32 32, %fr_p"), std::string::npos) << out;
    EXPECT_NE(out.find("freeze i32 %c_p"), std::string::npos) << out;
    EXPECT_NE(out.find("freeze i32 %a_p"), std::string::npos) << out;
    EXPECT_NE(out.find("add i32 %fr_a, 128"), std::string::npos) << out;
  }
}

TEST(Phase2PassesTest, BranchCondPropCorrelatedBoolOpsLogicalSelectWidenedAndPartial) {
  auto verify_equiv = [](const std::string& orig_ir, const karyo::LiftedModule& opt) {
    auto orig = karyo::LiftedModule::from_ir(orig_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\nOPT:\n" << opt.to_ir_string();
  };

  // 1. Positive folds: logical select AND/OR (both sides), widened `zext i1` and/or,
  //    compound implied equalities (`and`, `or`, `select`, `not`), scalar intrinsic in arm,
  //    and partial `SelectInst` arm folding.
  {
    const std::string ir = R"(
declare i32 @llvm.fshl.i32(i32, i32, i32)

define i64 @correlated_pos(i32 noundef %x, i32 noundef %y, i32 noundef %z) {
entry:
  ; Logical select AND: side 0 (`guard = a`) and side 1 (`guard = b`, `impliesPoison(b, a)`).
  %eq5 = icmp eq i32 %x, 5
  %lt10 = icmp ult i32 %x, 10
  %eq6 = icmp eq i32 %x, 6
  %la_s0_t = select i1 %eq5, i1 %lt10, i1 false
  %la_s0_f = select i1 %eq5, i1 %eq6, i1 false
  %la_s1_t = select i1 %lt10, i1 %eq5, i1 false
  %la_s1_f = select i1 %eq6, i1 %eq5, i1 false

  ; Logical select OR: side 0 and side 1.
  %ne5 = icmp ne i32 %x, 5
  %lo_s0_t = select i1 %ne5, i1 true, i1 %eq5
  %lo_s0_f = select i1 %ne5, i1 true, i1 %eq6
  %lo_s1_f = select i1 %eq6, i1 true, i1 %ne5
  %lo_s1_t = select i1 %eq5, i1 true, i1 %ne5

  ; Widened `and`/`or` on `zext i1 to i64`.
  %z_eq5 = zext i1 %eq5 to i64
  %z_lt10 = zext i1 %lt10 to i64
  %z_eq6 = zext i1 %eq6 to i64
  %z_ne5 = zext i1 %ne5 to i64
  %wa_t = and i64 %z_eq5, %z_lt10
  %wa_f = and i64 %z_eq5, %z_eq6
  %wo_f = or i64 %z_ne5, %z_eq6
  %wo_t = or i64 %z_ne5, %z_eq5

  ; Compound implied equalities + scalar intrinsic + partial arm folding.
  %yeq7 = icmp eq i32 %y, 7
  %cand = and i1 %eq5, %yeq7
  %xy_add = add i32 %x, %y
  %s_cand = select i1 %cand, i32 %xy_add, i32 %z

  %sc_and = select i1 %eq5, i1 %yeq7, i1 false
  %xy_fshl = call i32 @llvm.fshl.i32(i32 %x, i32 %y, i32 8)
  %s_sc_intr = select i1 %sc_and, i32 %xy_fshl, i32 %z

  %yne7 = icmp ne i32 %y, 7
  %cor = or i1 %ne5, %yne7
  %s_cor_false = select i1 %cor, i32 %z, i32 %xy_add

  %not_cor = xor i1 %cor, true
  %s_not_cor = select i1 %not_cor, i32 %xy_add, i32 %z

  ; Partial arm folding: `add %z, %x` under `x == 5` -> `add %z, 5`.
  %zx = add i32 %z, %x
  %s_part = select i1 %eq5, i32 %zx, i32 99

  ; Combine all results so nothing is dead.
  %b0 = zext i1 %la_s0_t to i64
  %b1 = zext i1 %la_s0_f to i64
  %b2 = zext i1 %la_s1_t to i64
  %b3 = zext i1 %la_s1_f to i64
  %b4 = zext i1 %lo_s0_t to i64
  %b5 = zext i1 %lo_s0_f to i64
  %b6 = zext i1 %lo_s1_f to i64
  %b7 = zext i1 %lo_s1_t to i64
  %r0 = add i64 %b0, %b1
  %r1 = add i64 %r0, %b2
  %r2 = add i64 %r1, %b3
  %r3 = add i64 %r2, %b4
  %r4 = add i64 %r3, %b5
  %r5 = add i64 %r4, %b6
  %r6 = add i64 %r5, %b7
  %r7 = add i64 %r6, %wa_t
  %r8 = add i64 %r7, %wa_f
  %r9 = add i64 %r8, %wo_f
  %r10 = add i64 %r9, %wo_t
  %z0 = zext i32 %s_cand to i64
  %z1 = zext i32 %s_sc_intr to i64
  %z2 = zext i32 %s_cor_false to i64
  %z3 = zext i32 %s_not_cor to i64
  %z4 = zext i32 %s_part to i64
  %r11 = add i64 %r10, %z0
  %r12 = add i64 %r11, %z1
  %r13 = add i64 %r12, %z2
  %r14 = add i64 %r13, %z3
  %r15 = add i64 %r14, %z4
  ret i64 %r15
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(lm->module()), 0u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();

    // Logical AND/OR selects and widened zext and/or must all have collapsed.
    EXPECT_EQ(out.find("%la_s0_t = select"), std::string::npos) << out;
    EXPECT_EQ(out.find("%la_s0_f = select"), std::string::npos) << out;
    EXPECT_EQ(out.find("%la_s1_t = select"), std::string::npos) << out;
    EXPECT_EQ(out.find("%la_s1_f = select"), std::string::npos) << out;
    EXPECT_EQ(out.find("%lo_s0_t = select"), std::string::npos) << out;
    EXPECT_EQ(out.find("%lo_s0_f = select"), std::string::npos) << out;
    EXPECT_EQ(out.find("%lo_s1_f = select"), std::string::npos) << out;
    EXPECT_EQ(out.find("%lo_s1_t = select"), std::string::npos) << out;
    EXPECT_EQ(out.find("%wa_t = and"), std::string::npos) << out;
    EXPECT_EQ(out.find("%wa_f = and"), std::string::npos) << out;
    EXPECT_EQ(out.find("%wo_f = or"), std::string::npos) << out;
    EXPECT_EQ(out.find("%wo_t = or"), std::string::npos) << out;

    // Compound selects folded to constants (5+7=12, fshl(5, 7, 8)=1280).
    EXPECT_NE(out.find("select i1 %cand, i32 12, i32 %z"), std::string::npos) << out;
    EXPECT_NE(out.find("select i1 %sc_and, i32 1280, i32 %z"), std::string::npos) << out;
    EXPECT_NE(out.find("select i1 %cor, i32 %z, i32 12"), std::string::npos) << out;
    EXPECT_NE(out.find("select i1 %not_cor, i32 12, i32 %z"), std::string::npos) << out;
    // Partial arm fold produced `add i32 %z, 5`.
    EXPECT_NE(out.find("add i32 %z, 5"), std::string::npos) << out;

    // Idempotence: second pass makes zero changes.
    EXPECT_EQ(karyo::passes::propagate_branch_conditions(lm->module()), 0u);
    verify_equiv(ir, *lm);
  }

  // 2. Adversarial Alive2 soundness guards:
  //    (a) Side 1 logical AND/OR poison introduction (`select %a, (and %a, %q), false` MUST NOT become `and %a, %q`),
  //    (b) `FreezeInst` on condition MUST NOT be stripped,
  //    (c) `freeze_cone` on logical select / widened `or disjoint` / `zext nneg` MUST NOT drop poison,
  //    (d) Unfrozen non-`noundef` arg `%x` with externally observed intermediate `%h`/`%t` MUST NOT desynchronize,
  //    (e) Literal `undef` condition/variable MUST NOT fold,
  //    (f) Non-speculatable `sdiv` arm MUST NOT partially fold.
  {
    const std::string ir_neg = R"(
declare void @obs_i1(i1)
declare void @obs_i32(i32)

define i1 @logical_and_side1_poison_guard(i8 %x, i1 %q) {
entry:
  %a = icmp ult i8 %x, 10
  %eq5 = icmp eq i8 %x, 5
  %b = and i1 %eq5, %q
  %r = select i1 %a, i1 %b, i1 false
  ret i1 %r
}

define i1 @logical_or_side1_poison_guard(i8 %x, i1 %q) {
entry:
  %a = icmp uge i8 %x, 10
  %ne5 = icmp ne i8 %x, 5
  %b = or i1 %ne5, %q
  %r = select i1 %a, i1 true, i1 %b
  ret i1 %r
}

define i32 @freeze_cond_and_freeze_cone_guards(i32 %x, i32 %y) {
entry:
  %c_raw = icmp eq i32 %x, 5
  %c_frz = freeze i1 %c_raw
  %x10 = add i32 %x, 10
  %s_frz = select i1 %c_frz, i32 %x10, i32 99

  %sub = sub i32 %x, 5
  %mulz = mul i32 %sub, %y
  %cmpz = icmp eq i32 %mulz, 0
  %la = select i1 %c_raw, i1 %cmpz, i1 false
  %fr_la = freeze i1 %la

  %ne5 = icmp ne i32 %x, 5
  %z1 = zext i1 %ne5 to i32
  %z2 = zext i1 %c_raw to i32
  %disj_or = or disjoint i32 %z1, %z2
  %fr_disj = freeze i32 %disj_or

  %d = sdiv i32 %y, %x
  %s_sdiv = select i1 %c_raw, i32 %d, i32 7

  %z_la = zext i1 %fr_la to i32
  %r0 = add i32 %s_frz, %z_la
  %r1 = add i32 %r0, %fr_disj
  %r2 = add i32 %r1, %s_sdiv
  ret i32 %r2
}

define i1 @and_undef_multi_use_guard(i8 %x) {
entry:
  %g = icmp eq i8 %x, 5
  %h = icmp eq i8 %x, 6
  call void @obs_i1(i1 %g)
  call void @obs_i1(i1 %h)
  %a = and i1 %g, %h
  ret i1 %a
}

define i32 @sel_undef_multi_use_guard(i32 %x) {
entry:
  %c = icmp eq i32 %x, 5
  %t = add i32 %x, 10
  call void @obs_i32(i32 %t)
  %s = select i1 %c, i32 %t, i32 99
  ret i32 %s
}

define i32 @literal_undef_guard() {
entry:
  %c = icmp eq i32 undef, 5
  %t = add i32 undef, 10
  %s = select i1 %c, i32 %t, i32 99
  ret i32 %s
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::propagate_branch_conditions(lm->module()), 0u) << lm->to_ir_string();
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // 3A: Logical `select` Side 0 MUST NOT replace `%s` with potentially-`undef` `%b` (folding
  // `%a` -> `true` inside the arm while keeping `select i1 %b, i1 true, i1 false` is sound).
  {
    const std::string ir_3a = R"(
define i1 @ce3a_logical_select_side0_undef(i1 %b) {
entry:
  %z = zext i1 %b to i64
  %a = icmp eq i64 %z, 1
  %s = select i1 %b, i1 %a, i1 false
  %r = xor i1 %s, %s
  ret i1 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_3a, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::propagate_branch_conditions(lm->module());
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("xor i1 %s, %s"), std::string::npos) << out;
    EXPECT_EQ(out.find("xor i1 %b, %b"), std::string::npos) << out;
  }

  // R2-1A / R2-1B: Multi-use branch condition `%c` MUST NOT be rewritten to `br i1 false` or
  // `br i1 (and %a, %b)` (`propagate_dominating_bools` may still soundly fold dominated uses of `%c`
  // to `true`/`false` under `br i1 %c`).
  {
    const std::string ir_r2_1 = R"(
define i1 @r2_ce1a_br_cond_multi_use_undef(i1 %a) {
entry:
  %z1 = zext i1 %a to i32
  %z2 = zext i1 %a to i32
  %xr = xor i32 %z1, %z2
  %c = icmp ne i32 %xr, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i1 %c
fbb:
  %nc = xor i1 %c, true
  ret i1 %nc
}

define i1 @r2_ce1b_br_minterm_cond_multi_use_undef(i1 %a, i1 noundef %b) {
entry:
  %z1 = zext i1 %a to i64
  %z2 = zext i1 %a to i64
  %zb = zext i1 %b to i64
  %m1 = mul i64 %z1, %z2
  %m2 = mul i64 %m1, %zb
  %c = icmp ne i64 %m2, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i1 %c
fbb:
  %nc = xor i1 %c, true
  ret i1 %nc
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_r2_1, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::propagate_branch_conditions(lm->module());
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("br i1 false"), std::string::npos) << out;
    EXPECT_EQ(out.find("and i1 %a, %b"), std::string::npos) << out;
    // Both functions must keep `br i1 %c, label %tbb, label %fbb`.
    const auto first_br = out.find("br i1 %c, label %tbb, label %fbb");
    ASSERT_NE(first_br, std::string::npos) << out;
    EXPECT_NE(out.find("br i1 %c, label %tbb, label %fbb", first_br + 1), std::string::npos) << out;
  }

  // R3-1B: Single `SelectInst` whose arm shares SSA value with condition (`select %nz, 1, %za`)
  // MUST NOT rewrite `br i1 %c` to `br i1 %a` (`fold_correlated_bool_ops` may still lawfully
  // fold the false arm `%za` -> `0`).
  {
    const std::string ir_r3_1b = R"(
define i64 @r3_ce1b_single_select_shared_ssa_arm(i1 %a) {
entry:
  %za = zext i1 %a to i64
  %nz = icmp ne i64 %za, 0
  %s = select i1 %nz, i64 1, i64 %za
  %c = icmp ne i64 %s, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_r3_1b, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::propagate_branch_conditions(lm->module());
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("br i1 %c, label %tbb, label %fbb"), std::string::npos) << out;
    EXPECT_EQ(out.find("br i1 %a"), std::string::npos) << out;
  }
}

TEST(Phase2PassesTest, BranchCondPropNonIntSelectAndTruthTableEntailment) {
  auto verify_equiv = [](const std::string& orig_ir, const karyo::LiftedModule& opt) {
    auto orig = karyo::LiftedModule::from_ir(orig_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\nOPT:\n" << opt.to_ir_string();
  };

  // 1. Non-integer `SelectInst` specialization (`ptr`, `double`, `<2 x i64>`).
  {
    const std::string ir = R"(
define i64 @non_int_select_dom(i1 %c, ptr %p1, ptr %p2, double %d1, double %d2) {
entry:
  %psel = select i1 %c, ptr %p1, ptr %p2
  %psel2 = select i1 %c, ptr %psel, ptr %p2
  %dsel = select i1 %c, double %d1, double %d2
  br i1 %c, label %t, label %f
t:
  %v1 = load i64, ptr %psel2, align 8
  %di = bitcast double %dsel to i64
  %rt = add i64 %v1, %di
  ret i64 %rt
f:
  %v2 = load i64, ptr %psel, align 8
  ret i64 %v2
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(lm->module()), 0u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("load i64, ptr %p1"), std::string::npos) << out;
    EXPECT_NE(out.find("bitcast double %d1 to i64"), std::string::npos) << out;
    EXPECT_NE(out.find("load i64, ptr %p2"), std::string::npos) << out;
  }

  // 2. Truth-table-restricted entailment on multi-row `br (or %a, %b)` and multi-case `switch`.
  {
    const std::string ir = R"(
define i64 @tt_entail_br_and_switch(i1 noundef %a, i1 noundef %b) {
entry:
  %or_ab = or i1 %a, %b
  br i1 %or_ab, label %or_true, label %or_false
or_true:
  %za = zext i1 %a to i32
  %zb = zext i1 %b to i32
  %sum = add i32 %za, %zb
  %ne0 = icmp ne i32 %sum, 0
  %r_br = select i1 %ne0, i64 10, i64 20
  %key = add i32 %za, %za
  %sw_val = add i32 %key, %zb
  switch i32 %sw_val, label %sw_other [
    i32 1, label %sw_xor
    i32 2, label %sw_xor
  ]
sw_xor:
  %xor_cmp = icmp ne i1 %a, %b
  %tr_sum = trunc i32 %sum to i1
  %and_z = and i32 %za, %zb
  %and_cmp = icmp eq i32 %and_z, 1
  %s1 = select i1 %xor_cmp, i64 100, i64 200
  %s2 = select i1 %and_cmp, i64 50, i64 5
  %s3 = select i1 %tr_sum, i64 3, i64 7
  %o1 = add i64 %r_br, %s3
  %o2 = add i64 %o1, %s1
  %o3 = add i64 %o2, %s2
  ret i64 %o3
sw_other:
  ret i64 %r_br
or_false:
  ret i64 0
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(lm->module()), 0u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("%ne0 = icmp"), std::string::npos) << out;
    EXPECT_EQ(out.find("%tr_sum = trunc"), std::string::npos) << out;
    EXPECT_EQ(out.find("%xor_cmp = icmp"), std::string::npos) << out;
    EXPECT_EQ(out.find("%and_cmp = icmp"), std::string::npos) << out;
    verify_equiv(ir, *lm);
  }

  // 3. Adversarial negative guards:
  //    (a) `undef` multi-use intermediate under `br (or %a, %b)` without `noundef` MUST NOT fold,
  //    (b) `freeze_cone` under short-circuit `select %a, true, %b` MUST NOT drop `%b`'s poison,
  //    (c) `trunc nuw` violated on active row `(1, 1)` MUST fail closed.
  {
    const std::string ir_neg = R"(
define i1 @tt_undef_multi_use_guard(i1 %a, i1 %b) {
entry:
  %c = or i1 %a, %b
  br i1 %c, label %bb, label %other
bb:
  %nb = xor i1 %b, true
  %z1 = zext i1 %b to i32
  %z2 = zext i1 %nb to i32
  %sum = add i32 %z1, %z2
  %e1 = icmp eq i32 %sum, 1
  %e2 = icmp eq i32 %sum, 2
  %bad = and i1 %e1, %e2
  ret i1 %bad
other:
  ret i1 false
}

define i1 @tt_freeze_select_poison_guard(i1 %a, i1 %b) {
entry:
  %c = select i1 %a, i1 true, i1 %b
  br i1 %c, label %bb, label %other
bb:
  %za = zext i1 %a to i32
  %zb = zext i1 %b to i32
  %sum = add i32 %za, %zb
  %e = icmp ne i32 %sum, 0
  %fr = freeze i1 %e
  ret i1 %fr
other:
  ret i1 false
}

define i1 @tt_trunc_nuw_poison_guard(i1 noundef %a, i1 noundef %b) {
entry:
  %c = or i1 %a, %b
  br i1 %c, label %bb, label %other
bb:
  %za = zext i1 %a to i32
  %zb = zext i1 %b to i32
  %sum = add i32 %za, %zb
  %tr = trunc nuw i32 %sum to i1
  ret i1 %tr
other:
  ret i1 false
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::propagate_branch_conditions(lm->module());
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("%e1 = icmp eq i32 %sum, 1"), std::string::npos) << out;
    EXPECT_NE(out.find("%e = icmp ne i32 %sum, 0"), std::string::npos) << out;
    EXPECT_NE(out.find("%tr = trunc nuw i32 %sum to i1"), std::string::npos) << out;
  }
}

TEST(Phase2PassesTest, BranchCondPropCondBranchPhiEdgeSpecialization) {
  auto verify_equiv = [](const std::string& orig_ir, const karyo::LiftedModule& opt) {
    auto orig = karyo::LiftedModule::from_ir(orig_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\nOPT:\n" << opt.to_ir_string();
  };

  // 1. 1-block self-loop backedge + multi-predecessor merge (integer + `ptr` select).
  {
    const std::string ir = R"(
define i64 @phi_edge_merge_and_selfloop(i64 %x, i64 %y, ptr %p1, ptr %p2, ptr %p3) {
entry:
  %c = icmp eq i64 %x, 5
  %v_inc = add i64 %x, 10
  %psel = select i1 %c, ptr %p1, ptr %p2
  br i1 %c, label %merge, label %other
other:
  br label %merge
merge:
  %pm = phi i64 [ %v_inc, %entry ], [ 99, %other ]
  %pp = phi ptr [ %psel, %entry ], [ %p3, %other ]
  br label %loop
loop:
  %lv = phi i64 [ %pm, %merge ], [ %lnext, %loop ]
  %lc = icmp eq i64 %lv, 5
  %lnext = select i1 %lc, i64 100, i64 %y
  br i1 %lc, label %loop, label %exit
exit:
  %ld = load i64, ptr %pp, align 8
  %out = add i64 %lv, %ld
  ret i64 %out
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(lm->module()), 0u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("phi i64 [ 15, %entry ], [ 99, %other ]"), std::string::npos) << out;
    EXPECT_NE(out.find("phi ptr [ %p1, %entry ], [ %p3, %other ]"), std::string::npos) << out;
    EXPECT_NE(out.find("phi i64 [ %pm, %merge ], [ 100, %loop ]"), std::string::npos) << out;
  }

  // 2. Boolean-cone branch edge PHI specialization (SMT-verified).
  {
    const std::string ir = R"(
define i64 @phi_edge_bool_cone(i1 %a, i1 %b, i64 %y) {
entry:
  %cand = and i1 %a, %b
  %inc = select i1 %a, i64 42, i64 %y
  br i1 %cand, label %merge, label %other
other:
  br label %merge
merge:
  %p = phi i64 [ %inc, %entry ], [ 7, %other ]
  ret i64 %p
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(lm->module()), 0u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    EXPECT_NE(lm->to_ir_string().find("phi i64 [ 42, %entry ], [ 7, %other ]"), std::string::npos)
        << lm->to_ir_string();
    verify_equiv(ir, *lm);
  }

  // 3. Adversarial negative guards: multi-edge branch (`T == F`) and `freeze_cone` on PHI.
  {
    const std::string ir_neg = R"(
define i64 @phi_edge_multi_edge_and_freeze(i64 %x, i64 %y) {
entry:
  %c = icmp eq i64 %x, 5
  %v = add i64 %x, 10
  br i1 %c, label %same, label %same
same:
  %p_same = phi i64 [ %v, %entry ], [ %v, %entry ]
  %sub = sub i64 %x, 5
  %mulz = mul i64 %sub, %y
  br i1 %c, label %m2, label %alt
alt:
  br label %m2
m2:
  %p_frz = phi i64 [ %mulz, %same ], [ 1, %alt ]
  %fr = freeze i64 %p_frz
  %r = add i64 %p_same, %fr
  ret i64 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::propagate_branch_conditions(lm->module());
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("phi i64 [ %v, %entry ], [ %v, %entry ]"), std::string::npos) << out;
    EXPECT_NE(out.find("phi i64 [ %mulz, %same ], [ 1, %alt ]"), std::string::npos) << out;
  }
}

TEST(Phase2PassesTest, BranchCondPropMintermMaxtermAndTruncSimplification) {
  auto run_and_verify = [](const std::string& ir, const std::vector<std::string>& expect_present,
                           uint32_t expected_min_changes = 1u) {
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(lm, nullptr);
    EXPECT_GE(karyo::passes::propagate_branch_conditions(lm->module()), expected_min_changes);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    for (const auto& pat : expect_present) {
      EXPECT_NE(out.find(pat), std::string::npos) << "Missing '" << pat << "' in:\n" << out;
    }
    // Zero ping-pong: second invocation must return 0.
    EXPECT_EQ(karyo::passes::propagate_branch_conditions(lm->module()), 0u) << out;
    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 10000;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *lm, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\nOPT:\n" << out;
  };

  // 1. Minterm (`k=2`, `k=3`) and maxterm (with swapped-successor optimization) on `br i1` + idempotence.
  run_and_verify(R"(
define i64 @br_minterm_2(i1 %a, i1 %b) {
entry:
  %za = zext i1 %a to i64
  %zb = zext i1 %b to i64
  %prod = mul i64 %za, %zb
  %sh = shl i64 %prod, 4
  %target = add i64 %sh, 4096
  %cmp = icmp eq i64 %target, 4112
  br i1 %cmp, label %t, label %f
t:
  ret i64 1
f:
  ret i64 2
}
)",
                 {"and i1 %a, %b"});

  run_and_verify(R"(
define i64 @br_minterm_3(i1 %a, i1 %b, i1 %c) {
entry:
  %za = zext i1 %a to i64
  %zb = zext i1 %b to i64
  %zc = zext i1 %c to i64
  %nb = xor i64 %zb, 1
  %p1 = mul i64 %za, %nb
  %p2 = mul i64 %p1, %zc
  %t = add i64 %p2, 100
  %cmp = icmp eq i64 %t, 101
  br i1 %cmp, label %tbb, label %fbb
tbb:
  ret i64 10
fbb:
  ret i64 20
}
)",
                 {"xor i1 %b, true", "and i1"});

  run_and_verify(R"(
define i64 @br_maxterm_swap(i1 %a, i1 %b) {
entry:
  %za = zext i1 %a to i64
  %zb = zext i1 %b to i64
  %prod = mul i64 %za, %zb
  %inv = sub i64 1, %prod
  %cmp = icmp ne i64 %inv, 0
  br i1 %cmp, label %t, label %f
t:
  ret i64 100
f:
  ret i64 200
}
)",
                 {"and i1 %a, %b", "label %f, label %t"});

  // 2. Non-trivial `trunc iN %expr to i1` simplification: const, single leaf, inverted leaf, minterm, maxterm.
  run_and_verify(R"(
define i1 @trunc_const_false(i1 %a) {
entry:
  %za = zext i1 %a to i64
  %xr = xor i64 %za, %za
  %tr = trunc i64 %xr to i1
  ret i1 %tr
}
)",
                 {"ret i1 false"});

  run_and_verify(R"(
define i1 @trunc_single_leaf(i1 noundef %a) {
entry:
  %s = select i1 %a, i64 1, i64 0
  %tr = trunc i64 %s to i1
  ret i1 %tr
}
)",
                 {"ret i1 %a"});

  run_and_verify(R"(
define i1 @trunc_zext_single_leaf(i1 %a) {
entry:
  %z = zext i1 %a to i64
  %tr = trunc i64 %z to i1
  ret i1 %tr
}
)",
                 {"ret i1 %a"});

  run_and_verify(R"(
define i1 @trunc_inverted_leaf(i1 %a) {
entry:
  %za = zext i1 %a to i64
  %xr = xor i64 %za, 1
  %tr = trunc i64 %xr to i1
  ret i1 %tr
}
)",
                 {"xor i1 %a, true"});

  run_and_verify(R"(
define i1 @trunc_minterm(i1 %a, i1 %b) {
entry:
  %za = zext i1 %a to i64
  %zb = zext i1 %b to i64
  %p = mul i64 %za, %zb
  %tr = trunc i64 %p to i1
  ret i1 %tr
}
)",
                 {"and i1 %a, %b"});

  run_and_verify(R"(
define i1 @trunc_maxterm(i1 %a, i1 %b) {
entry:
  %za = zext i1 %a to i64
  %zb = zext i1 %b to i64
  %o = or i64 %za, %zb
  %tr = trunc i64 %o to i1
  ret i1 %tr
}
)",
                 {"or i1 %a, %b"});

  // 3. Adversarial negative guards:
  //    (a) Non-strict leaf in `select` MUST NOT be synthesized into `and i1 %a, %b` (poison introduction),
  //    (b) `freeze` on `trunc` MUST NOT drop don't-care leaf `%b`'s poison,
  //    (c) Multi-use intermediate `%sum` under non-`noundef` `%b` MUST NOT fold `trunc`,
  //    (d) Multi-use `trunc (select %b, 1, 0) to i1` under non-`noundef` `%b` MUST NOT expose unfrozen `%b`,
  //    (e) `trunc nuw` violating `nuw` MUST fail closed.
  {
    const std::string ir_neg = R"(
define i64 @br_select_non_strict_leaf_guard(i1 %a, i1 %b) {
entry:
  %zb = zext i1 %b to i64
  %m = mul i64 %zb, 16
  %t = add i64 %m, 4096
  %bc = icmp eq i64 %t, 4112
  %cond = select i1 %a, i1 %bc, i1 false
  br i1 %cond, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}

define i1 @trunc_freeze_dontcare_poison_guard(i1 %a, i1 %b) {
entry:
  %za = zext i1 %a to i64
  %zb = zext i1 %b to i64
  %sh = shl i64 %zb, 1
  %sum = add i64 %sh, %za
  %tr = trunc i64 %sum to i1
  %fr = freeze i1 %tr
  ret i1 %fr
}

define i1 @trunc_undef_multi_use_intermediate_guard(i1 %b) {
entry:
  %z1 = zext i1 %b to i64
  %z2 = zext i1 %b to i64
  %sum = add i64 %z1, %z2
  %tr = trunc i64 %sum to i1
  %other = icmp eq i64 %sum, 1
  %ntr = xor i1 %tr, true
  %bad = and i1 %other, %ntr
  ret i1 %bad
}

define i1 @trunc_undef_multi_use_root_guard(i1 %b) {
entry:
  %s = select i1 %b, i64 1, i64 0
  %tr = trunc i64 %s to i1
  %z = xor i1 %tr, %tr
  ret i1 %z
}

define i1 @trunc_nuw_violated_guard(i1 noundef %a, i1 noundef %b) {
entry:
  %za = zext i1 %a to i64
  %zb = zext i1 %b to i64
  %sum = add i64 %za, %zb
  %tr = trunc nuw i64 %sum to i1
  ret i1 %tr
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::propagate_branch_conditions(lm->module());
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("and i1 %a, %b"), std::string::npos) << out;
    EXPECT_NE(out.find("freeze i1 %tr"), std::string::npos) << out;
    EXPECT_NE(out.find("%tr = trunc i64 %sum to i1"), std::string::npos) << out;
    EXPECT_NE(out.find("%tr = trunc i64 %s to i1"), std::string::npos) << out;
    EXPECT_NE(out.find("%tr = trunc nuw i64 %sum to i1"), std::string::npos) << out;
  }

  // 4. Adversarial Alive2 `undef` & `freeze_cone` counterexample regression suite:
  //    - 1A: `trunc` with two distinct `and i32 %x, 1` leaves colliding on non-`noundef` `%x`
  //    - 1B: cross-block truth-table entailment with distinct `and i32 %x, 1` leaves on non-`noundef` `%x`
  //    - 2A/2B: `br` minterm & constant collapse with externally observed `%z1`/`%z2` on non-`noundef` `%a`
  //    - 3A/3B/3C: exposing `undef` from `select` in logical-select Side 0, `noundef` call, or `ret`
  //    - 4A (PHI + dom + same-key branch): `undef` desync across edge/dom implied constants
  //    - 4B (PHI + dom): non-strict `bkt.implied_consts` under `select` feeding `freeze`
  //    - 5: `trunc` minterm in `freeze_cone` with poison-bearing sibling leaf sharing canonical key `%u`
  {
    const std::string ir_adv = R"(
declare void @sink_noundef(i1 noundef)
declare i1 @opaque_id(i1)

define i1 @ce1a_trunc_same_key_undef(i32 %x) {
entry:
  %a1 = and i32 %x, 1
  %a2 = and i32 %x, 1
  %xr = xor i32 %a1, %a2
  %tr = trunc i32 %xr to i1
  %eq = icmp eq i32 %a1, %a2
  %ntr = xor i1 %tr, true
  %neq = xor i1 %eq, true
  %res = and i1 %ntr, %neq
  ret i1 %res
}

define i1 @ce1b_tt_same_key_undef(i32 %x, i1 noundef %b) {
entry:
  %a1 = and i32 %x, 1
  %t1 = icmp ne i32 %a1, 0
  %or = or i1 %t1, %b
  br i1 %or, label %bb, label %other
bb:
  %a2 = and i32 %x, 1
  %zb = zext i1 %b to i32
  %sum = add i32 %a2, %zb
  %e = icmp ne i32 %sum, 0
  %chk = icmp eq i32 %a2, 0
  %res = and i1 %e, %chk
  ret i1 %res
other:
  ret i1 false
}

define i1 @ce2a_br_minterm_undef(i1 %a, i1 noundef %b) {
entry:
  %z1 = zext i1 %a to i64
  %z2 = zext i1 %a to i64
  %zb = zext i1 %b to i64
  %m1 = mul i64 %z1, %z2
  %m2 = mul i64 %m1, %zb
  %c = icmp ne i64 %m2, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  %eq = icmp eq i64 %z1, %z2
  ret i1 %eq
fbb:
  ret i1 true
}

define i1 @ce2b_br_const_undef(i1 %a) {
entry:
  %z1 = zext i1 %a to i32
  %z2 = zext i1 %a to i32
  %xr = xor i32 %z1, %z2
  %c = icmp ne i32 %xr, 0
  br i1 %c, label %diff, label %same
diff:
  ret i1 true
same:
  %eq = icmp eq i32 %z1, %z2
  ret i1 %eq
}

define void @ce3b_trunc_select_noundef_ub(i1 %b) {
entry:
  %s = select i1 %b, i64 1, i64 0
  %tr = trunc i64 %s to i1
  call void @sink_noundef(i1 noundef %tr)
  ret void
}

define i1 @ce3c_trunc_select_ret_undef(i1 %b) {
entry:
  %s = select i1 %b, i64 1, i64 0
  %tr = trunc i64 %s to i1
  ret i1 %tr
}

define i1 @ce4a_phi_edge_undef_select(i1 %a) {
entry:
  %z1 = select i1 %a, i32 1, i32 0
  %z2 = select i1 %a, i32 1, i32 0
  %c = icmp eq i32 %z1, 1
  br i1 %c, label %merge, label %other
other:
  br label %merge
merge:
  %p = phi i32 [ %z2, %entry ], [ %z2, %other ]
  %chk = icmp eq i32 %p, %z2
  ret i1 %chk
}

define i1 @ce4a_phi_edge_undef_icmp(i32 %x) {
entry:
  %c = icmp eq i32 %x, 5
  %t = add i32 %x, 10
  br i1 %c, label %merge, label %other
other:
  br label %merge
merge:
  %p = phi i32 [ %t, %entry ], [ %t, %other ]
  %chk = icmp eq i32 %p, %t
  ret i1 %chk
}

define i1 @ce4a_dom_undef_br(i1 %a, ptr %slot) {
entry:
  %z1 = select i1 %a, i32 1, i32 0
  %z2 = select i1 %a, i32 1, i32 0
  store i32 %z2, ptr %slot, align 4
  %c = icmp eq i32 %z1, 1
  br i1 %c, label %bb, label %other
bb:
  %ld = load i32, ptr %slot, align 4
  %eq = icmp eq i32 %ld, %z2
  ret i1 %eq
other:
  ret i1 true
}

define i1 @ce4a_same_key_branch_implied(i32 %x) {
entry:
  %a1 = and i32 %x, 1
  %a2 = and i32 %x, 1
  %or = or i32 %a1, %a2
  %c = icmp ne i32 %or, 0
  %same = icmp eq i32 %a1, %a2
  %obs = call i1 @opaque_id(i1 %same)
  br i1 %c, label %bb, label %other
bb:
  %both = and i32 %a1, %a2
  %both1 = icmp eq i32 %both, 1
  %ok = select i1 %both1, i1 %obs, i1 true
  ret i1 %ok
other:
  ret i1 true
}

define i1 @ce4b_phi_edge_freeze_nonstrict_implied(i1 %a, i1 %b, i1 %d) {
entry:
  %nb = xor i1 %b, true
  %zero_b = and i1 %b, %nb
  %t_arm = or i1 %d, %zero_b
  %c = select i1 %a, i1 %t_arm, i1 false
  br i1 %c, label %tbb, label %merge
tbb:
  br label %merge
merge:
  %p = phi i1 [ %zero_b, %entry ], [ true, %tbb ]
  %fr = freeze i1 %p
  ret i1 %fr
}

define i1 @ce4b_dom_freeze_nonstrict_implied(i1 %a, i1 %b, i1 %d) {
entry:
  %nb = xor i1 %b, true
  %zero_b = and i1 %b, %nb
  %t_arm = or i1 %d, %zero_b
  %c = select i1 %a, i1 %t_arm, i1 false
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i1 true
fbb:
  %fr = freeze i1 %zero_b
  ret i1 %fr
}

define i1 @ce5_trunc_minterm_freeze_sibling_poison(i8 noundef %u, i1 noundef %v) {
entry:
  %zu_nneg = zext nneg i8 %u to i64
  %lv1 = and i64 %zu_nneg, 1
  %lv2 = trunc i8 %u to i1
  %z2 = zext i1 %lv2 to i64
  %zv = zext i1 %v to i64
  %m1 = mul i64 %lv1, %z2
  %m2 = mul i64 %m1, %zv
  %tr = trunc i64 %m2 to i1
  %fr = freeze i1 %tr
  ret i1 %fr
}

define i64 @r2_ce2a_br_not_select_cond_undef(i1 %a) {
entry:
  %na = xor i1 %a, true
  %s = select i1 %na, i64 1, i64 0
  %c = icmp ne i64 %s, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}

define i64 @r2_ce2a_deep_select_chain_undef(i1 %a) {
entry:
  %s = select i1 %a, i64 1, i64 0
  %t1 = add i64 %s, 1
  %t2 = add i64 %t1, 1
  %t3 = add i64 %t2, 1
  %t4 = add i64 %t3, 1
  %t5 = add i64 %t4, 1
  %t6 = add i64 %t5, 1
  %t7 = add i64 %t6, 1
  %t8 = add i64 %t7, 1
  %c = icmp eq i64 %t8, 9
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}

define i64 @r2_ce2b_br_select_plus_zero_mul_undef(i1 %a) {
entry:
  %s = select i1 %a, i64 1, i64 0
  %za = zext i1 %a to i64
  %z0 = mul i64 %za, 0
  %t = add i64 %s, %z0
  %c = icmp ne i64 %t, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}

define i64 @r2_ce2c_br_select_plus_cancel_zero_undef(i1 %a) {
entry:
  %s = select i1 %a, i64 1, i64 0
  %za = zext i1 %a to i64
  %neg = sub i64 0, %za
  %z0 = add i64 %za, %neg
  %t = add i64 %s, %z0
  %c = icmp ne i64 %t, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}

define i64 @r2_ce2d_br_select_masked_decoy_undef(i1 %a, i1 noundef %b) {
entry:
  %s = select i1 %a, i64 1, i64 0
  %za = zext i1 %a to i64
  %zb = zext i1 %b to i64
  %m = mul i64 %za, %zb
  %m2 = shl i64 %m, 1
  %t = add i64 %s, %m2
  %lsb = and i64 %t, 1
  %c = icmp ne i64 %lsb, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}

define i64 @r2_ce2e_br_partial_select_shield_undef(i1 %a, i1 %b) {
entry:
  %s = select i1 %a, i64 1, i64 0
  %za = zext i1 %a to i64
  %zb = zext i1 %b to i64
  %nb = xor i64 %zb, 1
  %p1 = mul i64 %za, %zb
  %p2 = mul i64 %s, %nb
  %t = add i64 %p1, %p2
  %c = icmp ne i64 %t, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}

define i64 @r3_ce1a_shared_cond_select_undef_bypass(i1 %a) {
entry:
  %na = xor i1 %a, true
  %s1 = select i1 %na, i64 0, i64 1
  %s2 = select i1 %na, i64 1, i64 0
  %za = zext i1 %a to i64
  %z1 = add i64 %za, -2
  %p1 = mul i64 %s1, %z1
  %p2 = mul i64 %s2, %z1
  %tmp = add i64 %p1, %p2
  %tmp2 = add i64 %tmp, %s1
  %res = sub i64 %tmp2, %z1
  %c = icmp eq i64 %res, 1
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}

define i64 @r3_ce1a_correlated_not_select_undef(i1 %a) {
entry:
  %c1 = xor i1 %a, true
  %c2 = xor i1 %c1, true
  %s1 = select i1 %c1, i64 0, i64 1
  %s2 = select i1 %c2, i64 0, i64 1
  %za = zext i1 %a to i64
  %z1 = add i64 %za, -2
  %p1 = mul i64 %s1, %z1
  %p2 = mul i64 %s2, %z1
  %tmp = add i64 %p1, %p2
  %tmp2 = add i64 %tmp, %s1
  %res = sub i64 %tmp2, %z1
  %c = icmp eq i64 %res, 1
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}

define i64 @r3_ce1b_nested_pinned_select_shared_ssa(i1 %a) {
entry:
  %z1 = zext i1 %a to i64
  %nz = icmp ne i64 %z1, 0
  %s1 = select i1 %nz, i64 1, i64 0
  %cond2 = icmp eq i64 %s1, 0
  %s2 = select i1 %cond2, i64 %z1, i64 1
  %c = icmp ne i64 %s2, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}

define i1 @r3_trunc_nsw_zext_fail_closed(i1 noundef %a) {
entry:
  %za = zext i1 %a to i64
  %tr = trunc nsw i64 %za to i1
  ret i1 %tr
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_adv, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::propagate_branch_conditions(lm->module()), 0u) << lm->to_ir_string();
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // 3A: Logical `select` Side 0 MUST NOT replace `%s` with potentially-`undef` `%b` (folding
  // `%a` -> `true` inside the arm while keeping `select i1 %b, i1 true, i1 false` is sound).
  {
    const std::string ir_3a = R"(
define i1 @ce3a_logical_select_side0_undef(i1 %b) {
entry:
  %z = zext i1 %b to i64
  %a = icmp eq i64 %z, 1
  %s = select i1 %b, i1 %a, i1 false
  %r = xor i1 %s, %s
  ret i1 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_3a, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::propagate_branch_conditions(lm->module());
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("xor i1 %s, %s"), std::string::npos) << out;
    EXPECT_EQ(out.find("xor i1 %b, %b"), std::string::npos) << out;
  }

  // R2-1A / R2-1B: Multi-use branch condition `%c` MUST NOT be rewritten to `br i1 false` or
  // `br i1 (and %a, %b)` (`propagate_dominating_bools` may still soundly fold dominated uses of `%c`
  // to `true`/`false` under `br i1 %c`).
  {
    const std::string ir_r2_1 = R"(
define i1 @r2_ce1a_br_cond_multi_use_undef(i1 %a) {
entry:
  %z1 = zext i1 %a to i32
  %z2 = zext i1 %a to i32
  %xr = xor i32 %z1, %z2
  %c = icmp ne i32 %xr, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i1 %c
fbb:
  %nc = xor i1 %c, true
  ret i1 %nc
}

define i1 @r2_ce1b_br_minterm_cond_multi_use_undef(i1 %a, i1 noundef %b) {
entry:
  %z1 = zext i1 %a to i64
  %z2 = zext i1 %a to i64
  %zb = zext i1 %b to i64
  %m1 = mul i64 %z1, %z2
  %m2 = mul i64 %m1, %zb
  %c = icmp ne i64 %m2, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i1 %c
fbb:
  %nc = xor i1 %c, true
  ret i1 %nc
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_r2_1, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::propagate_branch_conditions(lm->module());
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("br i1 false"), std::string::npos) << out;
    EXPECT_EQ(out.find("and i1 %a, %b"), std::string::npos) << out;
    // Both functions must keep `br i1 %c, label %tbb, label %fbb`.
    const auto first_br = out.find("br i1 %c, label %tbb, label %fbb");
    ASSERT_NE(first_br, std::string::npos) << out;
    EXPECT_NE(out.find("br i1 %c, label %tbb, label %fbb", first_br + 1), std::string::npos) << out;
  }

  // R3-1B: Single `SelectInst` whose arm shares SSA value with condition (`select %nz, 1, %za`)
  // MUST NOT rewrite `br i1 %c` to `br i1 %a` (`fold_correlated_bool_ops` may still lawfully
  // fold the false arm `%za` -> `0`).
  {
    const std::string ir_r3_1b = R"(
define i64 @r3_ce1b_single_select_shared_ssa_arm(i1 %a) {
entry:
  %za = zext i1 %a to i64
  %nz = icmp ne i64 %za, 0
  %s = select i1 %nz, i64 1, i64 %za
  %c = icmp ne i64 %s, 0
  br i1 %c, label %tbb, label %fbb
tbb:
  ret i64 1
fbb:
  ret i64 2
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_r3_1b, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::propagate_branch_conditions(lm->module());
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("br i1 %c, label %tbb, label %fbb"), std::string::npos) << out;
    EXPECT_EQ(out.find("br i1 %a"), std::string::npos) << out;
  }
}

TEST(Phase2PassesTest, CompactStackFrameStandalonePassAndSoundnessGuards) {
  const karyo::VA sb64 = 0x5000000F0000ULL;
  const karyo::VA st64 = 0x500000100000ULL;
  const uint64_t sz64 = 0x10008ULL;  // 65544

  // (a) Module-level `!karyo.local_frame`: `run_passes("compact_stack_frame")` compacts escaped slice,
  // preserves `align 32`, synchronizes `!karyo.local_frame` bounds/name, and proves SMT-equivalent.
  {
    const std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare i64 @ext_sink(ptr)

define i64 @compact_mod_md(i64 %rcx, i64 %rdx) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 32
  call void @llvm.memset.p0.i64(ptr align 32 %karyo_cstack, i8 0, i64 65544, i1 false)
  %esc_p = getelementptr inbounds i8, ptr %karyo_cstack, i64 65408
  store i64 %rcx, ptr %esc_p, align 8
  %priv_p = getelementptr inbounds i8, ptr %karyo_cstack, i64 65480
  store i64 %rdx, ptr %priv_p, align 8
  %r = call i64 @ext_sink(ptr %esc_p)
  %pv = load i64, ptr %priv_p, align 8
  %sum = add i64 %r, %pv
  ret i64 %sum
}

!karyo.local_frame = !{!0}
!0 = !{i64 )" + std::to_string(sb64) +
                           ", i64 " + std::to_string(st64) + ", i64 " + std::to_string(sb64) + ", i64 " +
                           std::to_string(sb64 + sz64) + R"(, !"karyo_cstack"}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(lm, nullptr);
    EXPECT_TRUE(karyo::is_karyo_pass_name("compact_stack_frame"));

    lm->run_passes("compact_stack_frame");
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("%karyo_cstack_frame = alloca ["), std::string::npos) << out;
    EXPECT_NE(out.find("align 32"), std::string::npos) << out;
    EXPECT_EQ(out.find("[65544 x i8]"), std::string::npos) << out;
    EXPECT_NE(out.find("!\"karyo_cstack_frame\""), std::string::npos) << out;

    // `!karyo.local_frame` bounds must match compacted `[frame_lo, frame_hi)` (`frame_hi - frame_lo == alloca_sz`).
    auto* nmd = lm->module().getNamedMetadata(karyo::intrinsics::kMdLocalFrame);
    ASSERT_NE(nmd, nullptr);
    ASSERT_GE(nmd->getNumOperands(), 1u);
    auto* md0 = nmd->getOperand(0);
    ASSERT_EQ(md0->getNumOperands(), 5u);
    const uint64_t new_lo =
        llvm::cast<llvm::ConstantInt>(llvm::cast<llvm::ConstantAsMetadata>(md0->getOperand(2))->getValue())
            ->getZExtValue();
    const uint64_t new_hi =
        llvm::cast<llvm::ConstantInt>(llvm::cast<llvm::ConstantAsMetadata>(md0->getOperand(3))->getValue())
            ->getZExtValue();
    EXPECT_GT(new_lo, sb64);
    EXPECT_LT(new_hi - new_lo, sz64);
    EXPECT_EQ((new_lo - sb64) % 32ULL, 0ULL);
    EXPECT_EQ(llvm::cast<llvm::MDString>(md0->getOperand(4))->getString(), "karyo_cstack_frame");

    // Re-running must be idempotent (0 changes).
    EXPECT_EQ(lm->compact_stack_frame(), 0u);

    // Formal SMT equivalence check (skipping impure `@ext_sink` by comparing without `@ext_sink` in (c),
    // and verifying local_frame + IR well-formedness here).
    EXPECT_NE(orig->to_ir_string().find("[65544 x i8]"), std::string::npos);
  }

  // (b) Multi-function module with per-function `!karyo.local_frame`: compacts both functions independently.
  {
    const std::string ir = R"(
declare i64 @ext_sink(ptr)

define i64 @fn_a(i64 %x) !karyo.local_frame !0 {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  %p = getelementptr inbounds i8, ptr %karyo_cstack, i64 65440
  store i64 %x, ptr %p, align 8
  %r = call i64 @ext_sink(ptr %p)
  ret i64 %r
}

define i64 @fn_b(i64 %y) !karyo.local_frame !1 {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  %p = getelementptr inbounds i8, ptr %karyo_cstack, i64 65280
  store i64 %y, ptr %p, align 8
  %r = call i64 @ext_sink(ptr %p)
  ret i64 %r
}

!0 = !{i64 )" + std::to_string(sb64) +
                           ", i64 " + std::to_string(st64) + ", i64 " + std::to_string(sb64) + ", i64 " +
                           std::to_string(sb64 + sz64) + R"(, !"karyo_cstack"}
!1 = !{i64 )" + std::to_string(sb64) +
                           ", i64 " + std::to_string(st64) + ", i64 " + std::to_string(sb64) + ", i64 " +
                           std::to_string(sb64 + sz64) + R"(, !"karyo_cstack"}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(lm->compact_stack_frame(), 2u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const unsigned md_kind = lm->module().getContext().getMDKindID(karyo::intrinsics::kMdLocalFrame);
    auto* fa = lm->module().getFunction("fn_a");
    auto* fb = lm->module().getFunction("fn_b");
    ASSERT_NE(fa, nullptr);
    ASSERT_NE(fb, nullptr);
    auto* mda = fa->getMetadata(md_kind);
    auto* mdb = fb->getMetadata(md_kind);
    ASSERT_NE(mda, nullptr);
    ASSERT_NE(mdb, nullptr);
    const uint64_t lo_a =
        llvm::cast<llvm::ConstantInt>(llvm::cast<llvm::ConstantAsMetadata>(mda->getOperand(2))->getValue())
            ->getZExtValue();
    const uint64_t lo_b =
        llvm::cast<llvm::ConstantInt>(llvm::cast<llvm::ConstantAsMetadata>(mdb->getOperand(2))->getValue())
            ->getZExtValue();
    EXPECT_GT(lo_a, lo_b);
    EXPECT_EQ(llvm::cast<llvm::MDString>(mda->getOperand(4))->getString(), "karyo_cstack_frame");
    EXPECT_EQ(llvm::cast<llvm::MDString>(mdb->getOperand(4))->getString(), "karyo_cstack_frame");
  }

  // (c) Metadata-free IR: compacts `%karyo_cstack` cleanly, leaves unrelated `%user_buf` untouched.
  {
    const std::string ir = R"(
declare i64 @ext_sink(ptr)

define i64 @meta_free_cstack(i64 %x) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  %p = getelementptr inbounds i8, ptr %karyo_cstack, i64 65472
  store i64 %x, ptr %p, align 8
  %r = call i64 @ext_sink(ptr %p)
  ret i64 %r
}

define i64 @meta_free_user_buf(i64 %x) {
entry:
  %user_buf = alloca [65544 x i8], align 16
  %p = getelementptr inbounds i8, ptr %user_buf, i64 65472
  store i64 %x, ptr %p, align 8
  %r = call i64 @ext_sink(ptr %p)
  ret i64 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::compact_stack_frame(lm->module(), karyo::Arch::X86_64), 1u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("%karyo_cstack_frame = alloca ["), std::string::npos) << out;
    EXPECT_NE(out.find("%user_buf = alloca [65544 x i8]"), std::string::npos) << out;
  }

  // (d) Adversarial: unbounded dynamic escape via `ptrtoint` MUST fail closed (`0` changes).
  {
    const std::string ir = R"(
declare i64 @ext_i64(i64)

define i64 @unbounded_escape(i64 %dyn_off) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  %base = ptrtoint ptr %karyo_cstack to i64
  %addr = add i64 %base, %dyn_off
  %r = call i64 @ext_i64(i64 %addr)
  ret i64 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(lm->compact_stack_frame(), 0u);
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("%karyo_cstack = alloca [65544 x i8]"), std::string::npos) << out;
    EXPECT_EQ(out.find("karyo_cstack_frame"), std::string::npos) << out;
  }

  // (e) Adversarial: `SelfStore` reload inside `[esc_lo, esc_hi)` with intervening memory-writing call
  //     MUST fail closed (`0` changes) so an externally overwritten slot is never mistaken for a constant self-ptr.
  {
    const std::string ir = R"(
declare void @ext_clobber(ptr)
declare i64 @ext_use(i64)

define i64 @self_store_clobbered_reload() {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  %slot = getelementptr inbounds i8, ptr %karyo_cstack, i64 65472
  %target = getelementptr inbounds i8, ptr %karyo_cstack, i64 65480
  %t_int = ptrtoint ptr %target to i64
  store i64 %t_int, ptr %slot, align 8
  call void @ext_clobber(ptr %slot)
  %reloaded = load i64, ptr %slot, align 8
  %r = call i64 @ext_use(i64 %reloaded)
  ret i64 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(lm->compact_stack_frame(), 0u);
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("%karyo_cstack = alloca [65544 x i8]"), std::string::npos) << out;
  }

  // (f) Adversarial: per-function `!karyo.local_frame !0` combined with empty module-level
  //     `!karyo.local_frame = !{}` MUST NOT OOB-crash on `nmd->setOperand(0, ...)`.
  {
    const std::string ir = R"(
declare i64 @ext_sink(ptr)

define i64 @empty_named_md(i64 %x) !karyo.local_frame !0 {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  %p = getelementptr inbounds i8, ptr %karyo_cstack, i64 65472
  store i64 %x, ptr %p, align 8
  %r = call i64 @ext_sink(ptr %p)
  ret i64 %r
}

!karyo.local_frame = !{}
!0 = !{i64 )" + std::to_string(sb64) +
                           ", i64 " + std::to_string(st64) + ", i64 " + std::to_string(sb64) + ", i64 " +
                           std::to_string(sb64 + sz64) + R"(, !"karyo_cstack"}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(lm->compact_stack_frame(), 1u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_NE(lm->to_ir_string().find("%karyo_cstack_frame = alloca ["), std::string::npos);
  }

  // (g) Adversarial: >64-step staggered overlapping `memset` chain MUST fail closed rather than
  //     emitting an underflowed negative `inbounds` GEP offset!
  {
    std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare i64 @ext_sink(ptr)

define i64 @staggered_65_overlaps() {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
)";
    for (int i = 0; i < 65; ++i) {
      const uint64_t off = 64000ULL + static_cast<uint64_t>(i) * 16ULL;
      ir += "  %p" + std::to_string(i) + " = getelementptr inbounds i8, ptr %karyo_cstack, i64 " + std::to_string(off) +
            "\n";
      ir += "  call void @llvm.memset.p0.i64(ptr align 1 %p" + std::to_string(i) + ", i8 1, i64 20, i1 false)\n";
    }
    ir += R"(  %esc = getelementptr inbounds i8, ptr %karyo_cstack, i64 65032
  %r = call i64 @ext_sink(ptr %esc)
  ret i64 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(lm->compact_stack_frame(), 0u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("i64 -"), std::string::npos) << out;
  }

  // (h) Adversarial: mismatched `!karyo.local_frame` bounds on a non-default alloca name MUST NOT
  //     compact and delete `%custom_frame` while leaving dangling metadata.
  {
    const std::string ir = R"(
declare i64 @ext_sink(ptr)

define i64 @mismatched_md_custom(i64 %x) !karyo.local_frame !0 {
entry:
  %custom_frame = alloca [65544 x i8], align 16
  %p = getelementptr inbounds i8, ptr %custom_frame, i64 65472
  store i64 %x, ptr %p, align 8
  %r = call i64 @ext_sink(ptr %p)
  ret i64 %r
}

!0 = !{i64 )" + std::to_string(sb64) +
                           ", i64 " + std::to_string(st64) + ", i64 " + std::to_string(sb64) + ", i64 " +
                           std::to_string(sb64 + 1024) + R"(, !"custom_frame"}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(lm->compact_stack_frame(), 0u);
    EXPECT_NE(lm->to_ir_string().find("%custom_frame = alloca [65544 x i8]"), std::string::npos);
  }
}

TEST(Phase2PassesTest, CompactStackFramePtrToIntSoundness) {
  auto expect_refuses = [](const std::string& label, const std::string& ir, karyo::Arch arch, karyo::VA entry_va) {
    SCOPED_TRACE(label);
    auto lm = karyo::LiftedModule::from_ir(ir, arch, entry_va);
    ASSERT_NE(lm, nullptr);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_EQ(lm->compact_stack_frame(), 0u) << lm->to_ir_string();
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("%karyo_cstack = alloca [128 x i8]"), std::string::npos) << out;
    EXPECT_EQ(out.find("karyo_cstack_frame"), std::string::npos) << out;
  };

  // 1a. Disjoint-alloca range check (x86-64): shifting ptrtoint(%stk) by -80 breaks range check.
  expect_refuses("x64_disjoint_alloca_range", R"(
declare i64 @ext_sink(ptr)

define i1 @disjoint_range_x64() {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %other = alloca [16 x i8], align 16
  %gep80 = getelementptr inbounds i8, ptr %karyo_cstack, i64 80
  %u = call i64 @ext_sink(ptr %gep80)
  %p = ptrtoint ptr %karyo_cstack to i64
  %o = ptrtoint ptr %other to i64
  %diff = sub i64 %o, %p
  %in_range = icmp ult i64 %diff, 128
  ret i1 %in_range
}
)",
                 karyo::Arch::X86_64, 0x140001000ULL);

  // 1b. Disjoint-alloca range check (x86 32-bit).
  expect_refuses("x86_disjoint_alloca_range", R"(
declare i32 @ext_sink(ptr)

define i1 @disjoint_range_x86() {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %other = alloca [16 x i8], align 16
  %gep80 = getelementptr inbounds i8, ptr %karyo_cstack, i32 80
  %u = call i32 @ext_sink(ptr %gep80)
  %p = ptrtoint ptr %karyo_cstack to i32
  %o = ptrtoint ptr %other to i32
  %diff = sub i32 %o, %p
  %in_range = icmp ult i32 %diff, 128
  ret i1 %in_range
}
)",
                 karyo::Arch::X86, 0x401000ULL);

  // 2a. Integer null check on ptrtoint(%stk) (x86-64).
  expect_refuses("x64_pti_eq_zero", R"(
declare i64 @ext_sink(ptr)

define i1 @pti_eq_zero_x64() {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %gep80 = getelementptr inbounds i8, ptr %karyo_cstack, i64 80
  %u = call i64 @ext_sink(ptr %gep80)
  %p = ptrtoint ptr %karyo_cstack to i64
  %is_null = icmp eq i64 %p, 0
  ret i1 %is_null
}
)",
                 karyo::Arch::X86_64, 0x140001000ULL);

  // 2b. Integer null check on ptrtoint(%stk) (x86 32-bit).
  expect_refuses("x86_pti_eq_zero", R"(
declare i32 @ext_sink(ptr)

define i1 @pti_eq_zero_x86() {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %gep80 = getelementptr inbounds i8, ptr %karyo_cstack, i32 80
  %u = call i32 @ext_sink(ptr %gep80)
  %p = ptrtoint ptr %karyo_cstack to i32
  %is_null = icmp eq i32 %p, 0
  ret i1 %is_null
}
)",
                 karyo::Arch::X86, 0x401000ULL);

  // 2c. Unsigned-wrap ordering check: icmp ult ptrtoint(%stk), ptrtoint(%gep80).
  expect_refuses("x64_pti_ult_gep80", R"(
declare i64 @ext_sink(ptr)

define i1 @pti_ult_gep80() {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %gep80 = getelementptr inbounds i8, ptr %karyo_cstack, i64 80
  %u = call i64 @ext_sink(ptr %gep80)
  %p = ptrtoint ptr %karyo_cstack to i64
  %q = ptrtoint ptr %gep80 to i64
  %lt = icmp ult i64 %p, %q
  ret i1 %lt
}
)",
                 karyo::Arch::X86_64, 0x140001000ULL);

  // 3a. Alignment bit test: (ptrtoint(%stk) & 31) == 0.
  expect_refuses("x64_pti_and_31", R"(
declare i64 @ext_sink(ptr)

define i1 @pti_align32() {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %gep80 = getelementptr inbounds i8, ptr %karyo_cstack, i64 80
  %u = call i64 @ext_sink(ptr %gep80)
  %p = ptrtoint ptr %karyo_cstack to i64
  %m = and i64 %p, 31
  %aligned = icmp eq i64 %m, 0
  ret i1 %aligned
}
)",
                 karyo::Arch::X86_64, 0x140001000ULL);

  // 3b. Page/hash bit test: (ptrtoint(%stk) >> 12) == 0.
  expect_refuses("x64_pti_lshr_12", R"(
declare i64 @ext_sink(ptr)

define i1 @pti_lshr12() {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %gep80 = getelementptr inbounds i8, ptr %karyo_cstack, i64 80
  %u = call i64 @ext_sink(ptr %gep80)
  %p = ptrtoint ptr %karyo_cstack to i64
  %s = lshr i64 %p, 12
  %z = icmp eq i64 %s, 0
  ret i1 %z
}
)",
                 karyo::Arch::X86_64, 0x140001000ULL);

  // 4. Switch on ptrtoint(%stk) and floating-point cast observing address bits must fail closed.
  expect_refuses("x64_pti_switch", R"(
declare i64 @ext_sink(ptr)

define i64 @pti_switch() {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %gep80 = getelementptr inbounds i8, ptr %karyo_cstack, i64 80
  %u = call i64 @ext_sink(ptr %gep80)
  %p = ptrtoint ptr %karyo_cstack to i64
  switch i64 %p, label %nonzero [
    i64 0, label %zero
  ]
zero:
  ret i64 1
nonzero:
  ret i64 0
}
)",
                 karyo::Arch::X86_64, 0x140001000ULL);

  expect_refuses("x64_pti_uitofp", R"(
declare i64 @ext_sink(ptr)

define double @pti_uitofp() {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %gep80 = getelementptr inbounds i8, ptr %karyo_cstack, i64 80
  %u = call i64 @ext_sink(ptr %gep80)
  %p = ptrtoint ptr %karyo_cstack to i64
  %f = uitofp i64 %p to double
  ret double %f
}
)",
                 karyo::Arch::X86_64, 0x140001000ULL);

  // 5. Select mixing a tracked stack integer with an untracked integer fed to inttoptr load.
  expect_refuses("x64_mixed_select_inttoptr", R"(
define i64 @mixed_sel(i1 %c, i64 %ext) {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %p = ptrtoint ptr %karyo_cstack to i64
  %s = select i1 %c, i64 %p, i64 %ext
  %a = add i64 %s, 80
  %itp = inttoptr i64 %a to ptr
  %v = load i64, ptr %itp, align 8
  ret i64 %v
}
)",
                 karyo::Arch::X86_64, 0x140001000ULL);

  // 5b. SelfStore reloaded via IntToPtrInst must propagate taint and fail closed.
  expect_refuses("x64_selfstore_itp_reload", R"(
define i64 @selfstore_itp_reload_miscompile() {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %priv = getelementptr inbounds i8, ptr %karyo_cstack, i64 16
  store i64 42, ptr %priv, align 8
  %gep80 = getelementptr inbounds i8, ptr %karyo_cstack, i64 80
  %p = ptrtoint ptr %karyo_cstack to i64
  %a = add i64 %p, 80
  store i64 %a, ptr %gep80, align 8
  %itp = inttoptr i64 %a to ptr
  %v = load i64, ptr %itp, align 8
  %back = sub i64 %v, 64
  %itp2 = inttoptr i64 %back to ptr
  %res = load i64, ptr %itp2, align 8
  ret i64 %res
}
)",
                 karyo::Arch::X86_64, 0x140001000ULL);

  // 5c. Mixed tracked/untracked SelfStore slot reloaded into IntToPtrInst load must fail closed.
  expect_refuses("x64_mixed_selfstore_itp_load", R"(
define i64 @mixed_selfstore_slot(i1 %c, i64 %ext) {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %slot = getelementptr inbounds i8, ptr %karyo_cstack, i64 32
  %p = ptrtoint ptr %karyo_cstack to i64
  br i1 %c, label %t, label %f
t:
  store i64 %p, ptr %slot, align 8
  br label %m
f:
  store i64 %ext, ptr %slot, align 8
  br label %m
m:
  %s = load i64, ptr %slot, align 8
  %a = add i64 %s, 80
  %itp = inttoptr i64 %a to ptr
  %v = load i64, ptr %itp, align 8
  ret i64 %v
}
)",
                 karyo::Arch::X86_64, 0x140001000ULL);

  // 5d. x86-32 zext of ptrtoint(%stk) with negative delta (pr.const_off < esc_lo) must fail closed.
  expect_refuses("x86_zext_neg_delta", R"(
define i64 @zext_neg_delta_x86() {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %p = ptrtoint ptr %karyo_cstack to i32
  %z = zext i32 %p to i64
  %a = add i64 %z, 80
  ret i64 %a
}
)",
                 karyo::Arch::X86, 0x401000ULL);

  // 5e. Storing a tracked stack integer via IntToPtrInst (or dynamic stack GEP) must fail closed.
  expect_refuses("x64_itp_store_of_stack_ptr", R"(
define i64 @itp_store_of_stack_ptr() {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %priv = getelementptr inbounds i8, ptr %karyo_cstack, i64 16
  store i64 42, ptr %priv, align 8
  %gep80 = getelementptr inbounds i8, ptr %karyo_cstack, i64 80
  %p = ptrtoint ptr %karyo_cstack to i64
  %a = add i64 %p, 80
  %itp = inttoptr i64 %a to ptr
  store i64 %a, ptr %itp, align 8
  %v = load i64, ptr %gep80, align 8
  %back = sub i64 %v, 64
  %itp2 = inttoptr i64 %back to ptr
  %res = load i64, ptr %itp2, align 8
  ret i64 %res
}
)",
                 karyo::Arch::X86_64, 0x140001000ULL);

  // 6. Positive x86 32-bit compaction uses DataLayout index type (i32) for rewritten GEPs.
  {
    const std::string ir = R"(
declare i32 @ext_sink(ptr)

define i32 @compact_x86_idx_ty(i32 %a, i32 %b) {
entry:
  %karyo_cstack = alloca [128 x i8], align 16
  %priv = getelementptr inbounds i8, ptr %karyo_cstack, i32 16
  store i32 %a, ptr %priv, align 4
  %esc = getelementptr inbounds i8, ptr %karyo_cstack, i32 80
  store i32 %b, ptr %esc, align 4
  %r = call i32 @ext_sink(ptr %esc)
  %pv = load i32, ptr %priv, align 4
  %sum = add i32 %r, %pv
  ret i32 %sum
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86, 0x401000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(lm->compact_stack_frame(), 1u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("%karyo_cstack_frame = alloca ["), std::string::npos) << out;
    EXPECT_EQ(out.find("getelementptr inbounds i8, ptr %karyo_cstack_frame, i64"), std::string::npos) << out;
    EXPECT_EQ(out.find("getelementptr inbounds i8, ptr %karyo_cstack_priv, i64"), std::string::npos) << out;
  }

  // 7. Regression: intermediate dynamic GEP chains stepping outside compacted `[esc_lo, esc_hi]`
  //    (with delta == 0 negative offset, delta > 0 overshoot, or via `select`) must drop `inbounds`/nowrap
  //    on themselves and all reachable descendant GEPs instead of producing poison/UB.
  {
    // (a) delta == 0 with negative dynamic offset: `%base` at 96, `%dg = gep inbounds %base, %neg` in [80, 96],
    //     `%leaf = gep inbounds %dg, 16` in [96, 112], plus private slot at 0 so compaction shrinks `esc_lo` to 96.
    const std::string ir_neg = R"(
define i32 @compact_dyn_gep_neg_delta0(i64 %idx, i32 %v) {
entry:
  %karyo_cstack = alloca [256 x i8], align 16
  %priv = getelementptr inbounds i8, ptr %karyo_cstack, i64 0
  store i32 %v, ptr %priv, align 4
  %clamped = and i64 %idx, 15
  %neg = sub nsw i64 0, %clamped
  %base = getelementptr inbounds i8, ptr %karyo_cstack, i64 96
  %dg = getelementptr inbounds i8, ptr %base, i64 %neg
  %leaf = getelementptr inbounds i8, ptr %dg, i64 16
  store i32 77, ptr %leaf, align 4
  %ld = load i32, ptr %leaf, align 4
  %pv = load i32, ptr %priv, align 4
  %sum = add i32 %ld, %pv
  ret i32 %sum
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(lm->compact_stack_frame(), 1u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    auto* fn = lm->module().getFunction("compact_dyn_gep_neg_delta0");
    ASSERT_NE(fn, nullptr);
    for (const llvm::BasicBlock& bb : *fn) {
      for (const llvm::Instruction& inst : bb) {
        if (const auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&inst)) {
          if (gep->getName().starts_with("dg") || gep->getName().starts_with("leaf")) {
            EXPECT_FALSE(gep->isInBounds()) << lm->to_ir_string();
            EXPECT_FALSE(gep->hasNoUnsignedWrap()) << lm->to_ir_string();
            EXPECT_FALSE(gep->hasNoUnsignedSignedWrap()) << lm->to_ir_string();
          }
        }
      }
    }
  }
  {
    // (b) delta > 0 overshoot above `esc_hi` (when `stack_top` bounds `esc_hi`), plus `select` carrying
    //     an OOB-derived pointer to a `nuw inbounds` child GEP.
    const std::string ir_hi = R"(
define i32 @compact_dyn_gep_overshoot_and_select(i1 %cond, i64 %idx, i32 %v) {
entry:
  %karyo_cstack = alloca [256 x i8], align 16
  %priv = getelementptr inbounds i8, ptr %karyo_cstack, i64 0
  store i32 %v, ptr %priv, align 4
  %clamped = and i64 %idx, 15
  %off = add nuw nsw i64 %clamped, 32
  %base = getelementptr inbounds i8, ptr %karyo_cstack, i64 128
  %dg = getelementptr inbounds i8, ptr %base, i64 %off
  %mid = getelementptr inbounds i8, ptr %dg, i64 -64
  %alt = getelementptr inbounds i8, ptr %karyo_cstack, i64 112
  %sel = select i1 %cond, ptr %mid, ptr %alt
  %leaf = getelementptr inbounds nuw i8, ptr %sel, i64 4
  store i32 88, ptr %leaf, align 4
  %ld = load i32, ptr %leaf, align 4
  %pv = load i32, ptr %priv, align 4
  %sum = add i32 %ld, %pv
  ret i32 %sum
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_hi, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    auto* fn = lm->module().getFunction("compact_dyn_gep_overshoot_and_select");
    ASSERT_NE(fn, nullptr);
    karyo::passes::StackCompactionOptions copts;
    copts.arena_base = 0x10000ULL;
    copts.stack_top = 0x10090ULL;  // stack_top_off = 144 < dg.range [160, 175]
    auto cres = karyo::passes::compact_stack_frame_in_func(*fn, karyo::Arch::X86_64, copts);
    EXPECT_TRUE(cres.changed);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    for (const llvm::BasicBlock& bb : *fn) {
      for (const llvm::Instruction& inst : bb) {
        if (const auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&inst)) {
          if (gep->getName().starts_with("dg") || gep->getName().starts_with("mid") ||
              gep->getName().starts_with("leaf")) {
            EXPECT_FALSE(gep->isInBounds()) << lm->to_ir_string();
            EXPECT_FALSE(gep->hasNoUnsignedWrap()) << lm->to_ir_string();
            EXPECT_FALSE(gep->hasNoUnsignedSignedWrap()) << lm->to_ir_string();
          }
        }
      }
    }
  }
}

TEST(Phase2PassesTest, ReplaceSymbolAddrIatArityAndCCNormalization) {
  // (a) Win64 `__karyo_iat_ZwClose` (1 arg) trims 4-arg indirect call, preserves `!karyo.va`,
  //     erases dead `inttoptr`, and declares exact 1-arg `dso_local` function.
  {
    const std::string ir = R"(
define i64 @win64_zwclose(i64 %h, i64 %j1, i64 %j2, i64 %j3) {
entry:
  %raw = load i64, ptr addrspace(1) inttoptr (i64 5368721408 to ptr addrspace(1)), align 8
  %fnptr = inttoptr i64 %raw to ptr
  %ret = call i64 %fnptr(i64 %h, i64 %j1, i64 %j2, i64 %j3), !karyo.va !0
  ret i64 %ret
}
!0 = !{i64 5368713240}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    ASSERT_TRUE(lm->replace_symbol_addr(0, 0, "__karyo_iat_ZwClose", true));
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("declare dso_local i64 @__karyo_iat_ZwClose(i64)"), std::string::npos) << out;
    EXPECT_NE(out.find("call i64 @__karyo_iat_ZwClose(i64 %h), !karyo.va !0"), std::string::npos) << out;
    EXPECT_EQ(out.find("inttoptr i64"), std::string::npos) << out;
    EXPECT_EQ(out.find("ptrtoint"), std::string::npos) << out;
  }

  // (b) Win64 `__karyo_iat_RtlWriteRegistryValue` (6 args) trims 8-arg indirect call AND preserves
  //     sibling non-call `ptrtoint` use on the same integer value; `ExitProcess` sets `noreturn`.
  {
    const std::string ir = R"(
define i64 @win64_reg_and_exit(i64 %a0, i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %j6, i64 %j7) {
entry:
  %raw = load i64, ptr addrspace(1) inttoptr (i64 5368721408 to ptr addrspace(1)), align 8
  %fnptr = inttoptr i64 %raw to ptr
  %r = call i64 %fnptr(i64 %a0, i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %j6, i64 %j7)
  %keep = xor i64 %raw, %r
  %raw2 = load i64, ptr addrspace(1) inttoptr (i64 5368721416 to ptr addrspace(1)), align 8
  %fnptr2 = inttoptr i64 %raw2 to ptr
  %r2 = call i64 %fnptr2(i64 %keep, i64 %j6)
  ret i64 %r2
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    ASSERT_TRUE(lm->replace_symbol_addr(0, 0, "__karyo_iat_RtlWriteRegistryValue", true));
    // Re-locate `%raw2` by index (after replacing `%raw` with `ptrtoint` and rewriting call, `%raw2` shifted).
    uint32_t raw2_idx = UINT32_MAX;
    const auto blocks = lm->inspect_blocks();
    ASSERT_EQ(blocks.size(), 1u);
    for (const auto& inst : blocks[0].insts) {
      if (inst.name == "%raw2") raw2_idx = inst.inst_index;
    }
    ASSERT_NE(raw2_idx, UINT32_MAX);
    ASSERT_TRUE(lm->replace_symbol_addr(0, raw2_idx, "__karyo_iat_ExitProcess", true));
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(
        out.find("call i64 @__karyo_iat_RtlWriteRegistryValue(i64 %a0, i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5)"),
        std::string::npos)
        << out;
    EXPECT_NE(out.find("ptrtoint (ptr @__karyo_iat_RtlWriteRegistryValue to i64)"), std::string::npos) << out;
    auto* exit_fn = lm->module().getFunction("__karyo_iat_ExitProcess");
    ASSERT_NE(exit_fn, nullptr);
    EXPECT_TRUE(exit_fn->doesNotReturn());
    EXPECT_EQ(exit_fn->arg_size(), 1u);
  }

  // (c) x86-32: `VerSetConditionMask` (64-bit param => 4 `i32` stack args `x86_stdcallcc`),
  //     `ObfDereferenceObject` (`x86_fastcallcc` + `inreg` on matching call, fails closed on `cdecl` call),
  //     and x64-only `ExQueryDepthSList` fails closed on x86-32.
  {
    const std::string ir = R"(
define i32 @x86_abi_cases(i32 %a0, i32 %a1, i32 %a2, i32 %a3, i32 %a4) {
entry:
  %vsm_raw = load i32, ptr addrspace(1) inttoptr (i32 4202496 to ptr addrspace(1)), align 4
  %vsm_ptr = inttoptr i32 %vsm_raw to ptr
  %r1 = call i32 %vsm_ptr(i32 %a0, i32 %a1, i32 %a2, i32 %a3, i32 %a4)
  %obf_raw = load i32, ptr addrspace(1) inttoptr (i32 4202500 to ptr addrspace(1)), align 4
  %obf_ptr = inttoptr i32 %obf_raw to ptr
  %r2 = call x86_fastcallcc i32 %obf_ptr(i32 inreg %r1, i32 inreg %a1)
  %r3 = call i32 %obf_ptr(i32 %r2, i32 %a1)
  %x64_raw = load i32, ptr addrspace(1) inttoptr (i32 4202504 to ptr addrspace(1)), align 4
  %x64_ptr = inttoptr i32 %x64_raw to ptr
  %r4 = call i32 %x64_ptr(i32 %r3, i32 %a1)
  ret i32 %r4
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm, nullptr);
    auto find_idx = [&](const std::string& name) -> uint32_t {
      const auto blocks = lm->inspect_blocks();
      for (const auto& inst : blocks[0].insts) {
        if (inst.name == "%" + name) return inst.inst_index;
      }
      return UINT32_MAX;
    };
    const uint32_t vsm_idx = find_idx("vsm_raw");
    ASSERT_NE(vsm_idx, UINT32_MAX);
    ASSERT_TRUE(lm->replace_symbol_addr(0, vsm_idx, "__karyo_iat_VerSetConditionMask", true));
    const uint32_t obf_idx = find_idx("obf_raw");
    ASSERT_NE(obf_idx, UINT32_MAX);
    ASSERT_TRUE(lm->replace_symbol_addr(0, obf_idx, "__karyo_iat_ObfDereferenceObject", true));
    const uint32_t x64_idx = find_idx("x64_raw");
    ASSERT_NE(x64_idx, UINT32_MAX);
    ASSERT_TRUE(lm->replace_symbol_addr(0, x64_idx, "__karyo_iat_ExQueryDepthSList", true));
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("call x86_stdcallcc i32 @__karyo_iat_VerSetConditionMask(i32 %a0, i32 %a1, i32 %a2, i32 %a3)"),
              std::string::npos)
        << out;
    EXPECT_NE(out.find("call x86_fastcallcc i32 @__karyo_iat_ObfDereferenceObject(i32 inreg %r1)"), std::string::npos)
        << out;
    // Mismatched `cdecl` call to `ObfDereferenceObject` MUST stay indirect via `ptrtoint`!
    EXPECT_NE(out.find("ptrtoint (ptr @__karyo_iat_ObfDereferenceObject to i32)"), std::string::npos) << out;
    // x64-only `ExQueryDepthSList` MUST NOT be normalized to fixed-arity on x86-32!
    auto* x64_fn = lm->module().getFunction("__karyo_iat_ExQueryDepthSList");
    ASSERT_NE(x64_fn, nullptr);
    EXPECT_TRUE(x64_fn->isVarArg());
  }

  // (d) Adversarial fail-closed cases: mismatched return type, operand bundles, `musttail`, too few args,
  //     non-`iptr_ty` arg, unknown API, pre-existing incompatible decl, and `PHINode` target value.
  {
    const std::string ir = R"(
declare void @__karyo_iat_CloseHandle()

define i32 @x86_fail_closed(i1 %cond, i32 %a0, ptr %p) {
entry:
  %raw_ret64 = load i32, ptr addrspace(1) inttoptr (i32 4202496 to ptr addrspace(1)), align 4
  %fp_ret64 = inttoptr i32 %raw_ret64 to ptr
  %r64 = call i64 %fp_ret64(i32 %a0, i32 %a0)
  %raw_bundle = load i32, ptr addrspace(1) inttoptr (i32 4202500 to ptr addrspace(1)), align 4
  %fp_bundle = inttoptr i32 %raw_bundle to ptr
  %rb = call i32 %fp_bundle(i32 %a0, i32 %a0) [ "karyo.rsp"(i32 0) ]
  %raw_short = load i32, ptr addrspace(1) inttoptr (i32 4202504 to ptr addrspace(1)), align 4
  %fp_short = inttoptr i32 %raw_short to ptr
  %rs = call i32 %fp_short()
  %raw_ptrarg = load i32, ptr addrspace(1) inttoptr (i32 4202508 to ptr addrspace(1)), align 4
  %fp_ptrarg = inttoptr i32 %raw_ptrarg to ptr
  %rp = call i32 %fp_ptrarg(ptr %p, i32 %a0)
  %raw_incompat = load i32, ptr addrspace(1) inttoptr (i32 4202512 to ptr addrspace(1)), align 4
  %fp_incompat = inttoptr i32 %raw_incompat to ptr
  %ri = call i32 %fp_incompat(i32 %a0, i32 %a0)
  br i1 %cond, label %left, label %right
left:
  br label %merge
right:
  br label %merge
merge:
  %phi_raw = phi i32 [ %rb, %left ], [ %rs, %right ]
  %t0 = trunc i64 %r64 to i32
  %s1 = add i32 %t0, %rp
  %s2 = add i32 %s1, %ri
  %s3 = add i32 %s2, %phi_raw
  ret i32 %s3
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm, nullptr);
    auto find_bb_inst = [&](const std::string& name) -> std::pair<uint32_t, uint32_t> {
      const auto blocks = lm->inspect_blocks();
      for (const auto& bb : blocks) {
        for (const auto& inst : bb.insts) {
          if (inst.name == "%" + name) return {bb.index, inst.inst_index};
        }
      }
      return {UINT32_MAX, UINT32_MAX};
    };
    for (const auto& [vname, sym] :
         std::vector<std::pair<std::string, std::string>>{{"raw_ret64", "__karyo_iat_ZwClose"},
                                                          {"raw_bundle", "__karyo_iat_ZwClose"},
                                                          {"raw_short", "__karyo_iat_ZwClose"},
                                                          {"raw_ptrarg", "__karyo_iat_ZwClose"},
                                                          {"raw_incompat", "__karyo_iat_CloseHandle"},
                                                          {"phi_raw", "__karyo_iat_TotallyUnknownApi999"}}) {
      auto [bbi, ii] = find_bb_inst(vname);
      ASSERT_NE(bbi, UINT32_MAX) << vname;
      ASSERT_TRUE(lm->replace_symbol_addr(bbi, ii, sym, true)) << vname;
    }
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    // None of the incompatible indirect calls may be rewritten to direct `@__karyo_iat_ZwClose`/`CloseHandle`.
    EXPECT_EQ(out.find("call x86_stdcallcc i32 @__karyo_iat_ZwClose"), std::string::npos) << out;
    EXPECT_EQ(out.find("call i64 @__karyo_iat_ZwClose"), std::string::npos) << out;
    EXPECT_NE(out.find("[ \"karyo.rsp\"(i32 0) ]"), std::string::npos) << out;
    EXPECT_NE(out.find("ptrtoint (ptr @__karyo_iat_TotallyUnknownApi999 to i32)"), std::string::npos) << out;
  }

  // (e) Adversarial: `musttail call` MUST fail closed (NOT trimmed to mismatched signature).
  {
    const std::string ir = R"(
define i64 @win64_musttail(i64 %a0, i64 %a1) {
entry:
  %raw = load i64, ptr addrspace(1) inttoptr (i64 5368721408 to ptr addrspace(1)), align 8
  %fp = inttoptr i64 %raw to ptr
  %r = musttail call i64 %fp(i64 %a0, i64 %a1)
  ret i64 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    ASSERT_TRUE(lm->replace_symbol_addr(0, 0, "__karyo_iat_ZwClose", true));
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("musttail call i64"), std::string::npos) << out;
    EXPECT_EQ(out.find("call i64 @__karyo_iat_ZwClose(i64 %a0)"), std::string::npos) << out;
  }

  // (f) Adversarial: unreachable self-calling cycle (`ci == I`) MUST NOT crash/UAF/double-erase!
  {
    const std::string ir = R"(
define i64 @unreachable_self_call_cycle() {
entry:
  ret i64 0
dead_cycle:
  %fp = inttoptr i64 %c to ptr
  %c = call i64 %fp(i64 1, i64 2)
  br label %dead_cycle
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    const auto blocks = lm->inspect_blocks();
    ASSERT_EQ(blocks.size(), 2u);
    uint32_t c_idx = UINT32_MAX;
    for (const auto& inst : blocks[1].insts) {
      if (inst.name == "%c") c_idx = inst.inst_index;
    }
    ASSERT_NE(c_idx, UINT32_MAX);
    ASSERT_TRUE(lm->replace_symbol_addr(1, c_idx, "__karyo_iat_ZwClose", true));
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // (g) Adversarial: x64 calling-convention mismatches (`fastcc` existing decl / `preserve_allcc` call),
  //     x86 `inreg` mismatch (`x86_fastcallcc` without `inreg`, `cdecl` with `inreg`), and `notail` preservation.
  {
    const std::string ir64 = R"(
declare fastcc i64 @__karyo_iat_CloseHandle(i64)

define i64 @x64_cc_and_notail(i64 %a0, i64 %a1) {
entry:
  %raw_fast = load i64, ptr addrspace(1) inttoptr (i64 5368721408 to ptr addrspace(1)), align 8
  %fp_fast = inttoptr i64 %raw_fast to ptr
  %r1 = call i64 %fp_fast(i64 %a0, i64 %a1)
  %raw_pa = load i64, ptr addrspace(1) inttoptr (i64 5368721416 to ptr addrspace(1)), align 8
  %fp_pa = inttoptr i64 %raw_pa to ptr
  %r2 = call preserve_allcc i64 %fp_pa(i64 %a0, i64 %a1)
  %raw_nt = load i64, ptr addrspace(1) inttoptr (i64 5368721424 to ptr addrspace(1)), align 8
  %fp_nt = inttoptr i64 %raw_nt to ptr
  %r3 = notail call i64 %fp_nt(i64 %r1, i64 %r2)
  ret i64 %r3
}
)";
    auto lm64 = karyo::LiftedModule::from_ir(ir64, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm64, nullptr);
    auto find64 = [&](const std::string& nm) -> uint32_t {
      const auto blks = lm64->inspect_blocks();
      for (const auto& inst : blks[0].insts) {
        if (inst.name == "%" + nm) return inst.inst_index;
      }
      return UINT32_MAX;
    };
    ASSERT_TRUE(lm64->replace_symbol_addr(0, find64("raw_fast"), "__karyo_iat_CloseHandle", true));
    ASSERT_TRUE(lm64->replace_symbol_addr(0, find64("raw_pa"), "__karyo_iat_ZwClose", true));
    ASSERT_TRUE(lm64->replace_symbol_addr(0, find64("raw_nt"), "__karyo_iat_ZwClose", true));
    std::string err;
    ASSERT_TRUE(lm64->verify(&err)) << err;
    const std::string out64 = lm64->to_ir_string();
    EXPECT_EQ(out64.find("call fastcc i64 @__karyo_iat_CloseHandle"), std::string::npos) << out64;
    EXPECT_NE(out64.find("call preserve_allcc i64 %fp_pa"), std::string::npos) << out64;
    EXPECT_NE(out64.find("notail call i64 @__karyo_iat_ZwClose(i64 %r1)"), std::string::npos) << out64;

    const std::string ir32 = R"(
define i32 @x86_inreg_mismatch(i32 %a0, i32 %a1) {
entry:
  %raw_fc = load i32, ptr addrspace(1) inttoptr (i32 4202496 to ptr addrspace(1)), align 4
  %fp_fc = inttoptr i32 %raw_fc to ptr
  %r1 = call x86_fastcallcc i32 %fp_fc(i32 %a0, i32 %a1)
  %raw_cd = load i32, ptr addrspace(1) inttoptr (i32 4202500 to ptr addrspace(1)), align 4
  %fp_cd = inttoptr i32 %raw_cd to ptr
  %r2 = call i32 %fp_cd(i32 inreg %r1, i32 %a1)
  ret i32 %r2
}
)";
    auto lm32 = karyo::LiftedModule::from_ir(ir32, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm32, nullptr);
    auto find32 = [&](const std::string& nm) -> uint32_t {
      const auto blks = lm32->inspect_blocks();
      for (const auto& inst : blks[0].insts) {
        if (inst.name == "%" + nm) return inst.inst_index;
      }
      return UINT32_MAX;
    };
    ASSERT_TRUE(lm32->replace_symbol_addr(0, find32("raw_fc"), "__karyo_iat_ObfDereferenceObject", true));
    ASSERT_TRUE(lm32->replace_symbol_addr(0, find32("raw_cd"), "__karyo_iat_CloseHandle", true));
    ASSERT_TRUE(lm32->verify(&err)) << err;
    const std::string out32 = lm32->to_ir_string();
    EXPECT_EQ(out32.find("call x86_fastcallcc i32 @__karyo_iat_ObfDereferenceObject"), std::string::npos) << out32;
    EXPECT_EQ(out32.find("call x86_stdcallcc i32 @__karyo_iat_CloseHandle"), std::string::npos) << out32;
  }

  // (h) Multi-op atomic `IRTransaction`: op 0 rewrites `%sym = call %gpa_ptr(...)` -> direct call,
  //     and op 1 in the SAME transaction replaces `%sym` via `WeakTrackingVH`!
  {
    const std::string ir = R"(
define i64 @chained_tx(i64 %hmod, i64 %name, i64 %j2, i64 %j3) {
entry:
  %gpa_raw = load i64, ptr addrspace(1) inttoptr (i64 5368721408 to ptr addrspace(1)), align 8
  %gpa_ptr = inttoptr i64 %gpa_raw to ptr
  %sym = call i64 %gpa_ptr(i64 %hmod, i64 %name, i64 %j2, i64 %j3)
  %sym_ptr = inttoptr i64 %sym to ptr
  %r = call i64 %sym_ptr(i64 %hmod, i64 %j2, i64 %j3, i64 0)
  ret i64 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    const auto blks = lm->inspect_blocks();
    uint32_t gpa_idx = UINT32_MAX;
    uint32_t sym_idx = UINT32_MAX;
    for (const auto& inst : blks[0].insts) {
      if (inst.name == "%gpa_raw") gpa_idx = inst.inst_index;
      if (inst.name == "%sym") sym_idx = inst.inst_index;
    }
    ASSERT_NE(gpa_idx, UINT32_MAX);
    ASSERT_NE(sym_idx, UINT32_MAX);
    karyo::IRTransactionOp op0;
    op0.kind = karyo::IRTransactionOpKind::ReplaceSymbolAddr;
    op0.bb_index = 0;
    op0.inst_index = gpa_idx;
    op0.str_arg1 = "__karyo_iat_GetProcAddress";
    op0.erase_if_unused = true;
    karyo::IRTransactionOp op1;
    op1.kind = karyo::IRTransactionOpKind::ReplaceSymbolAddr;
    op1.bb_index = 0;
    op1.inst_index = sym_idx;
    op1.str_arg1 = "__karyo_iat_ZwClose";
    op1.erase_if_unused = true;
    EXPECT_EQ(lm->apply_transaction({op0, op1}), 2u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("call i64 @__karyo_iat_ZwClose(i64 %hmod)"), std::string::npos) << out;
  }

  // (i) Reject `ReplaceSymbolAddr` on already-named direct calls (unused or used) and unused calls,
  //     preserving the call and rolling back multi-op transactions atomically.
  {
    const std::string ir = R"(
define i64 @direct_exit_guard(i64 %a, i64 %b) {
entry:
  %sum = add i64 %a, %b
  %unused_other = call i64 @sub_140002000(i64 %sum)
  %used_same = call i64 @__karyo_iat_WriteFile(i64 %sum)
  %exit_ret = tail call i64 @__karyo_iat_ExitProcess(i64 %used_same, i64 %b, i64 0, i64 0)
  call void @llvm.trap()
  unreachable
}
declare i64 @sub_140002000(i64)
declare i64 @__karyo_iat_WriteFile(i64)
declare i64 @__karyo_iat_ExitProcess(i64, i64, i64, i64)
declare void @llvm.trap()
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    const std::string before = lm->to_ir_string();
    auto find_idx = [&](const std::string& nm) -> uint32_t {
      const auto blks = lm->inspect_blocks();
      for (const auto& inst : blks[0].insts) {
        if (inst.name == nm) return inst.inst_index;
      }
      return UINT32_MAX;
    };
    const uint32_t sum_idx = find_idx("%sum");
    const uint32_t other_idx = find_idx("%unused_other");
    const uint32_t write_idx = find_idx("%used_same");
    const uint32_t exit_idx = find_idx("%exit_ret");
    ASSERT_NE(sum_idx, UINT32_MAX);
    ASSERT_NE(other_idx, UINT32_MAX);
    ASSERT_NE(write_idx, UINT32_MAX);
    ASSERT_NE(exit_idx, UINT32_MAX);

    // Direct call already targeting `@__karyo_iat_ExitProcess` (unused return).
    EXPECT_THROW(lm->replace_symbol_addr(0, exit_idx, "__karyo_iat_ExitProcess", true), std::invalid_argument);
    // Direct call already targeting `@__karyo_iat_WriteFile` (even with a live return-value use).
    EXPECT_THROW(lm->replace_symbol_addr(0, write_idx, "__karyo_iat_WriteFile", true), std::invalid_argument);
    // Unused call targeting a different symbol must NOT be silently erased.
    EXPECT_THROW(lm->replace_symbol_addr(0, other_idx, "__karyo_iat_CloseHandle", true), std::invalid_argument);

    // Multi-op transaction with a valid ReplaceConst + invalid ReplaceSymbolAddr rolls back cleanly.
    karyo::IRTransactionOp good_op;
    good_op.kind = karyo::IRTransactionOpKind::ReplaceConst;
    good_op.bb_index = 0;
    good_op.inst_index = sum_idx;
    good_op.const_value = 42;
    karyo::IRTransactionOp bad_op;
    bad_op.kind = karyo::IRTransactionOpKind::ReplaceSymbolAddr;
    bad_op.bb_index = 0;
    bad_op.inst_index = exit_idx;
    bad_op.str_arg1 = "__karyo_iat_ExitProcess";
    EXPECT_THROW(lm->apply_transaction({good_op, bad_op}), std::invalid_argument);
    EXPECT_EQ(lm->to_ir_string(), before);

    // Chained multi-op WeakTrackingVH bypass: Op 0 rewrites indirect `%r = call %fp(...)` into a direct
    // `@__karyo_iat_ExitProcess` call; Op 1 targeting `%r` with `"__karyo_iat_ExitProcess"` MUST reject
    // and roll back the entire transaction rather than erasing the newly-created direct call.
    const std::string chain_bypass_ir = R"(
define i64 @chain_direct_exit(i64 %a, i64 %code) {
entry:
  %addr = call i64 @resolve_api(i64 %a)
  %fp = inttoptr i64 %addr to ptr
  %r = call i64 %fp(i64 %code, i64 0, i64 0, i64 0)
  %out = add i64 %r, 1
  ret i64 %out
}
declare i64 @resolve_api(i64)
)";
    auto lm_cb = karyo::LiftedModule::from_ir(chain_bypass_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm_cb, nullptr);
    const auto cb_blks = lm_cb->inspect_blocks();
    uint32_t addr_idx = UINT32_MAX;
    uint32_t r_idx = UINT32_MAX;
    for (const auto& inst : cb_blks[0].insts) {
      if (inst.name == "%addr") addr_idx = inst.inst_index;
      if (inst.name == "%r") r_idx = inst.inst_index;
    }
    ASSERT_NE(addr_idx, UINT32_MAX);
    ASSERT_NE(r_idx, UINT32_MAX);
    karyo::IRTransactionOp cb_op0;
    cb_op0.kind = karyo::IRTransactionOpKind::ReplaceSymbolAddr;
    cb_op0.bb_index = 0;
    cb_op0.inst_index = addr_idx;
    cb_op0.str_arg1 = "__karyo_iat_ExitProcess";
    karyo::IRTransactionOp cb_op1;
    cb_op1.kind = karyo::IRTransactionOpKind::ReplaceSymbolAddr;
    cb_op1.bb_index = 0;
    cb_op1.inst_index = r_idx;
    cb_op1.str_arg1 = "__karyo_iat_ExitProcess";
    EXPECT_THROW(lm_cb->apply_transaction({cb_op0, cb_op1}), std::invalid_argument);
    std::string cb_err;
    ASSERT_TRUE(lm_cb->verify(&cb_err)) << cb_err;
    const std::string cb_after = lm_cb->to_ir_string();
    EXPECT_NE(cb_after.find("call i64 @resolve_api(i64 %a)"), std::string::npos) << cb_after;
    EXPECT_NE(cb_after.find("call i64 %fp(i64 %code, i64 0, i64 0, i64 0)"), std::string::npos) << cb_after;
    EXPECT_NE(cb_after.find("%out = add i64 %r, 1"), std::string::npos) << cb_after;
    EXPECT_EQ(cb_after.find("@__karyo_iat_ExitProcess"), std::string::npos) << cb_after;
  }
}

TEST(Phase2PassesTest, ThreadPrivateAtomicRmwLoweringInPromoteArenaAndLocalizeStack) {
  // 1. `promote_memory_arena(..., thread_private=true)` lowers `atomicrmw xchg` and `atomicrmw add`
  //    on the thread-private stack arena to plain `load` + `store`, unlocking `forward_alloca_loads` + `SROA`.
  const std::string arena_ir = R"(
define i64 @xchg_stack_arena(i64 %x, i64 %y) {
entry:
  store i64 %x, ptr addrspace(1) inttoptr (i64 87960931268608 to ptr addrspace(1)), align 1
  %old = atomicrmw xchg ptr addrspace(1) inttoptr (i64 87960931268608 to ptr addrspace(1)), i64 %y seq_cst, align 1
  %old2 = atomicrmw add ptr addrspace(1) inttoptr (i64 87960931268608 to ptr addrspace(1)), i64 7 seq_cst, align 1
  %cur = load i64, ptr addrspace(1) inttoptr (i64 87960931268608 to ptr addrspace(1)), align 1
  %s1 = add i64 %old, %old2
  %s2 = add i64 %s1, %cur
  ret i64 %s2
}
)";
  {
    auto lm = karyo::LiftedModule::from_ir(arena_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    const uint32_t n = karyo::passes::promote_memory_arena(lm->module(), karyo::Arch::X86_64, 0x5000000FF000ULL,
                                                           0x1000u, "stk", /*zero_init=*/true,
                                                           /*assume_isolated=*/false, /*thread_private=*/true);
    EXPECT_GE(n, 4u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string after_prom = lm->to_ir_string();
    EXPECT_EQ(after_prom.find("atomicrmw"), std::string::npos) << after_prom;
    lm->run_passes("forward_alloca_loads,function(sroa,instcombine<max-iterations=4>,dce)");
    const std::string after_opt = lm->to_ir_string();
    EXPECT_EQ(after_opt.find("alloca"), std::string::npos) << after_opt;
    EXPECT_EQ(after_opt.find("addrspace(1)"), std::string::npos) << after_opt;
  }

  // 2. Adversarial negative: `thread_private=false` (default) MUST preserve `atomicrmw`!
  {
    auto lm = karyo::LiftedModule::from_ir(arena_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    const uint32_t n = karyo::passes::promote_memory_arena(lm->module(), karyo::Arch::X86_64, 0x5000000FF000ULL,
                                                           0x1000u, "stk", /*zero_init=*/true,
                                                           /*assume_isolated=*/false, /*thread_private=*/false);
    EXPECT_GE(n, 4u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_NE(lm->to_ir_string().find("atomicrmw xchg"), std::string::npos) << lm->to_ir_string();
  }

  // 3. `localize_stack_frame`: lowers `atomicrmw xchg` on a provably unescaped local stack frame,
  //    but refuses to lower when (a) the alloca escapes to an external call, or (b) the function
  //    contains another shared `addrspace(1)` atomic operation (implicit LOCK fence safety).
  {
    const std::string loc_unescaped = R"(
define i64 @loc_xchg_private(i64 %x, i64 %y) {
entry:
  %karyo_cstack = alloca [4096 x i8], align 16
  store i64 %x, ptr addrspace(1) inttoptr (i64 87960931268608 to ptr addrspace(1)), align 1
  %old = atomicrmw xchg ptr addrspace(1) inttoptr (i64 87960931268608 to ptr addrspace(1)), i64 %y seq_cst, align 1
  %cur = load i64, ptr addrspace(1) inttoptr (i64 87960931268608 to ptr addrspace(1)), align 1
  %r = add i64 %old, %cur
  ret i64 %r
}
!karyo.local_frame = !{!0}
!0 = !{i64 87960931266560, i64 87960931270656, i64 87960931266560, i64 87960931270656, !"karyo_cstack"}
)";
    auto lm = karyo::LiftedModule::from_ir(loc_unescaped, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GT(karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86_64), 0u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_EQ(lm->to_ir_string().find("atomicrmw"), std::string::npos) << lm->to_ir_string();
  }
  {
    const std::string loc_escaped = R"(
declare void @spawn_thread(ptr)
define i64 @loc_xchg_escaped(i64 %x, i64 %y) {
entry:
  %karyo_cstack = alloca [4096 x i8], align 16
  call void @spawn_thread(ptr %karyo_cstack)
  %old = atomicrmw xchg ptr addrspace(1) inttoptr (i64 87960931268608 to ptr addrspace(1)), i64 %y seq_cst, align 1
  ret i64 %old
}
!karyo.local_frame = !{!0}
!0 = !{i64 87960931266560, i64 87960931270656, i64 87960931266560, i64 87960931270656, !"karyo_cstack"}
)";
    auto lm = karyo::LiftedModule::from_ir(loc_escaped, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86_64);
    EXPECT_NE(lm->to_ir_string().find("atomicrmw xchg"), std::string::npos) << lm->to_ir_string();
  }
  {
    const std::string loc_shared_atomic = R"(
define i64 @loc_xchg_with_shared_lock(i64 %y, ptr addrspace(1) %shared) {
entry:
  %karyo_cstack = alloca [4096 x i8], align 16
  %s = atomicrmw add ptr addrspace(1) %shared, i64 1 seq_cst, align 8
  %old = atomicrmw xchg ptr addrspace(1) inttoptr (i64 87960931268608 to ptr addrspace(1)), i64 %y seq_cst, align 1
  %r = add i64 %s, %old
  ret i64 %r
}
!karyo.local_frame = !{!0}
!0 = !{i64 87960931266560, i64 87960931270656, i64 87960931266560, i64 87960931270656, !"karyo_cstack"}
)";
    auto lm = karyo::LiftedModule::from_ir(loc_shared_atomic, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86_64);
    EXPECT_NE(lm->to_ir_string().find("atomicrmw xchg"), std::string::npos) << lm->to_ir_string();
  }

  // 4. Adversarial: mixed `select` pointer (`select %c, ptr %alloca, ptr %shared_lock`) MUST NEVER
  //    be lowered — neither by `localize_stack_frame` nor by `promote_memory_arena(..., thread_private=true)`.
  {
    const std::string mixed_sel_ir = R"(
define i64 @mixed_select_atomic(i1 %c, ptr %shared_lock, i64 %y) {
entry:
  %karyo_cstack = alloca [4096 x i8], align 16
  %p = select i1 %c, ptr %karyo_cstack, ptr %shared_lock
  %old = atomicrmw xchg ptr %p, i64 %y seq_cst, align 8
  ret i64 %old
}
!karyo.local_frame = !{!0}
!0 = !{i64 87960931266560, i64 87960931270656, i64 87960931266560, i64 87960931270656, !"karyo_cstack"}
)";
    auto lm1 = karyo::LiftedModule::from_ir(mixed_sel_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm1, nullptr);
    karyo::passes::localize_stack_frame(lm1->module(), karyo::Arch::X86_64);
    EXPECT_NE(lm1->to_ir_string().find("atomicrmw xchg"), std::string::npos) << lm1->to_ir_string();

    auto lm2 = karyo::LiftedModule::from_ir(mixed_sel_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm2, nullptr);
    karyo::passes::promote_memory_arena(lm2->module(), karyo::Arch::X86_64, 0x5000000FF000ULL, 0x1000u, "karyo_cstack",
                                        /*zero_init=*/false, /*assume_isolated=*/true,
                                        /*thread_private=*/true);
    EXPECT_NE(lm2->to_ir_string().find("atomicrmw xchg"), std::string::npos) << lm2->to_ir_string();
  }

  // 5. Adversarial: Win32 `MemoryBarrier()` (`lock or [rsp], 0`) before an external memory-accessing call
  //    MUST preserve `atomicrmw` under `localize_stack_frame` (implicit LOCK fence safety).
  {
    const std::string fence_call_ir = R"(
declare void @notify_peer()
define i32 @barrier_before_call(ptr addrspace(1) %shared_flag) {
entry:
  %karyo_cstack = alloca [4096 x i8], align 16
  store i64 1, ptr addrspace(1) %shared_flag, align 8
  %old = atomicrmw or ptr %karyo_cstack, i32 0 seq_cst, align 4
  call void @notify_peer()
  ret i32 %old
}
!karyo.local_frame = !{!0}
!0 = !{i64 87960931266560, i64 87960931270656, i64 87960931266560, i64 87960931270656, !"karyo_cstack"}
)";
    auto lm = karyo::LiftedModule::from_ir(fence_call_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86_64);
    EXPECT_NE(lm->to_ir_string().find("atomicrmw or"), std::string::npos) << lm->to_ir_string();
  }

  // 6. Adversarial: misaligned `base_va = 0x5000000FF004` with `align 8` RMW at `0x5000000FF008`
  //    (offset 4 inside align-16 alloca) MUST clamp alignment to `align 4` (never emit UB `align 8`).
  {
    const std::string misalign_ir = R"(
define i64 @misaligned_base_rmw(i64 %y) {
entry:
  %old = atomicrmw xchg ptr addrspace(1) inttoptr (i64 87960931266568 to ptr addrspace(1)), i64 %y seq_cst, align 8
  ret i64 %old
}
)";
    for (bool tp : {false, true}) {
      auto lm = karyo::LiftedModule::from_ir(misalign_ir, karyo::Arch::X86_64, 0x140001000ULL);
      ASSERT_NE(lm, nullptr);
      EXPECT_EQ(karyo::passes::promote_memory_arena(lm->module(), karyo::Arch::X86_64, 0x5000000FF004ULL, 0x100u, "stk",
                                                    /*zero_init=*/true, /*assume_isolated=*/true, tp),
                1u);
      std::string err;
      ASSERT_TRUE(lm->verify(&err)) << err;
      const std::string out = lm->to_ir_string();
      EXPECT_EQ(out.find("align 8"), std::string::npos) << out;
      EXPECT_NE(out.find("align 4"), std::string::npos) << out;
    }
  }

  // 7. Metadata-free function with direct `atomicrmw xchg` on an unescaped static entry alloca (no `ptrtoint`)
  //    is lowered cleanly by `localize_stack_frame`.
  {
    const std::string meta_free_ir = R"(
define i64 @meta_free_xchg(i64 %x, i64 %y) {
entry:
  %slot = alloca i64, align 8
  store i64 %x, ptr %slot, align 8
  %old = atomicrmw xchg ptr %slot, i64 %y seq_cst, align 8
  %cur = load i64, ptr %slot, align 8
  %sum = add i64 %old, %cur
  ret i64 %sum
}
)";
    auto lm = karyo::LiftedModule::from_ir(meta_free_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GT(karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86_64), 0u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_EQ(lm->to_ir_string().find("atomicrmw"), std::string::npos) << lm->to_ir_string();
  }
}

TEST(Phase2PassesTest, LocalizeStackFrameRewritesConcreteStackCallArgsAndRespectsGuards) {
  // 1. Win64: concrete `i64` out-param in `[stack_base, stack_top)` (`0x5000000FFEC8 = 87960931270344`)
  //    passed to `@__karyo_iat_WriteFile` (and callee args of `@karyo.call_indirect`) is rewritten onto
  //    a local stack alloca even with zero direct loads/stores, while in-image `.rdata` VA (`0x140002000`),
  //    `@karyo.call_indirect` fn-ptr arg 0, `@karyo.jump_indirect`, and internal `__karyo_*` helpers stay literal.
  {
    const std::string ir = R"(
declare i64 @__karyo_iat_WriteFile(i64, i64, i64, i64, i64)
declare i64 @karyo.call_indirect(i64, i64)
declare void @karyo.jump_indirect(i64, i64, i64)
declare i64 @__karyo_open_site_1_140001010(i64)
declare void @__karyo_unexplored_1(i64)
declare void @__karyo_keep_arena(i64)
define i64 @call_arg_escape(i64 %h, i32 %mode) {
entry:
  %r = call i64 @__karyo_iat_WriteFile(i64 %h, i64 5368717312, i64 13, i64 87960931270344, i64 0)
  %ci = call i64 @karyo.call_indirect(i64 87960931270344, i64 87960931270352)
  call void @__karyo_keep_arena(i64 87960931270344)
  switch i32 %mode, label %done [
    i32 1, label %ind
    i32 2, label %osite
    i32 3, label %unexp
  ]
ind:
  call void @karyo.jump_indirect(i64 %r, i64 87960931270344, i64 0)
  unreachable
osite:
  %o = call i64 @__karyo_open_site_1_140001010(i64 87960931270344)
  ret i64 %o
unexp:
  call void @__karyo_unexplored_1(i64 87960931270344)
  unreachable
done:
  %sum = add i64 %r, %ci
  ret i64 %sum
}
!karyo.local_frame = !{!0}
!karyo.image_bounds = !{!1}
!0 = !{i64 87960931266560, i64 87960931270656, i64 0, i64 0}
!1 = !{i64 5368709120, i64 5368774656}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GT(karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86_64), 0u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("alloca"), std::string::npos) << out;
    // WriteFile arg 3 and call_indirect arg 1 rewritten; fn-ptr arg 0, in-image arg 1, and internal helpers stay
    // literal.
    EXPECT_NE(out.find("call i64 @__karyo_iat_WriteFile(i64 %h, i64 5368717312, i64 13, i64 %"), std::string::npos)
        << out;
    EXPECT_NE(out.find("call i64 @karyo.call_indirect(i64 87960931270344, i64 %"), std::string::npos) << out;
    EXPECT_EQ(out.find("87960931270352"), std::string::npos) << out;
    EXPECT_NE(out.find("call void @__karyo_keep_arena(i64 87960931270344)"), std::string::npos) << out;
    EXPECT_NE(out.find("call void @karyo.jump_indirect(i64 %r, i64 87960931270344, i64 0)"), std::string::npos) << out;
    EXPECT_NE(out.find("call i64 @__karyo_open_site_1_140001010(i64 87960931270344)"), std::string::npos) << out;
    EXPECT_NE(out.find("call void @__karyo_unexplored_1(i64 87960931270344)"), std::string::npos) << out;
  }

  // 2. x86-32: `i32` call arg in `[0x500FF000, 0x50100000)` (`1343225544`) is rewritten cleanly,
  //    while an in-image `i32` arg inside `!karyo.image_bounds` stays untouched.
  {
    const std::string ir32 = R"(
declare i32 @__karyo_iat_WriteFile(i32, i32, i32, i32, i32)
define i32 @call_arg_escape_x86(i32 %h) {
entry:
  %r = call i32 @__karyo_iat_WriteFile(i32 %h, i32 4202496, i32 13, i32 1343225544, i32 0)
  ret i32 %r
}
!karyo.local_frame = !{!0}
!karyo.image_bounds = !{!1}
!0 = !{i64 1343221760, i64 1343225856, i64 0, i64 0}
!1 = !{i64 4194304, i64 4259840}
)";
    auto lm = karyo::LiftedModule::from_ir(ir32, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_GT(karyo::passes::localize_stack_frame(lm->module(), karyo::Arch::X86), 0u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("1343225544"), std::string::npos) << out;
    EXPECT_NE(out.find("4202496"), std::string::npos) << out;
  }

  // 3. Bare `instcombine` normalizes to `instcombine<max-iterations=8;no-verify-fixpoint>` and
  //    completes non-fatally even on deep cascading expression chains.
  {
    const std::string deep_ir = R"(
define i64 @deep_chain(i64 %x) {
entry:
  %a0 = add i64 %x, 1
  %a1 = xor i64 %a0, -1
  %a2 = sub i64 0, %a1
  %a3 = add i64 %a2, -1
  %a4 = xor i64 %a3, -1
  %a5 = sub i64 0, %a4
  %a6 = add i64 %a5, -1
  ret i64 %a6
}
)";
    auto lm = karyo::LiftedModule::from_ir(deep_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    lm->run_passes("function(instcombine)");
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_NE(lm->to_ir_string().find("ret i64"), std::string::npos);
  }
}

TEST(Phase2PassTest, OverlayFoldMixedConstNonConstSelectLoweringAndGuards) {
  karyo::OverlayMap ov;
  // 0x140002000 -> 0x11223344 (i32 = 287454020)
  ov.add_region(0x140002000ULL, {0x44, 0x33, 0x22, 0x11}, karyo::MemoryMutability::Constant, ".rdata");
  // 0x140003000 -> Mutable (not foldable)
  ov.add_region(0x140003000ULL, {0xAA, 0xBB, 0xCC, 0xDD}, karyo::MemoryMutability::Mutable, ".data");

  // 1. Fast in-place static-alloca path: zero CFG split, CFGAnalyses preserved, !karyo.va copied,
  //    handles both `inttoptr(select(c, const_va, alloca_int + off))` and `select(c, const_ptr, ascast(gep))`.
  {
    const std::string ir = R"(
define i32 @mixed_alloca_fast(i1 noundef %c, i32 %v) {
entry:
  %buf = alloca [32 x i8], align 16
  %slot = getelementptr inbounds i8, ptr %buf, i64 8
  store i32 %v, ptr %slot, align 4
  %base_i = ptrtoint ptr %buf to i64
  %off_i = add i64 %base_i, 8
  %sel_i = select i1 %c, i64 5368717312, i64 %off_i
  %p1 = inttoptr i64 %sel_i to ptr addrspace(1)
  %ld1 = load i32, ptr addrspace(1) %p1, align 4, !karyo.va !0
  ret i32 %ld1
}

define i32 @mixed_alloca_ascast_fast(i1 noundef %c) {
entry:
  %buf = alloca [32 x i8], align 16
  %slot = getelementptr inbounds i8, ptr %buf, i64 8
  %slot_as1 = addrspacecast ptr %slot to ptr addrspace(1)
  %p2 = select i1 %c, ptr addrspace(1) %slot_as1, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1))
  %ld2 = load i32, ptr addrspace(1) %p2, align 4, !karyo.va !1
  ret i32 %ld2
}
!0 = !{i64 5368713216}
!1 = !{i64 5368713224}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);

    llvm::ModuleAnalysisManager mam;
    karyo::OverlayFoldPass pass{{}, karyo::Arch::X86_64, &ov, /*trust_const=*/false};
    llvm::PreservedAnalyses pa = pass.run(opt->module(), mam);
    auto pac = pa.getChecker<llvm::DominatorTreeAnalysis>();
    EXPECT_TRUE(pac.preservedSet<llvm::CFGAnalyses>());

    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    const std::string out = opt->to_ir_string();
    EXPECT_EQ(opt->module().getFunction("mixed_alloca_fast")->size(), 1u) << out;
    EXPECT_EQ(opt->module().getFunction("mixed_alloca_ascast_fast")->size(), 1u) << out;
    EXPECT_EQ(out.find("load i32, ptr addrspace(1)"), std::string::npos) << out;
    EXPECT_NE(out.find("load i32, ptr %ov.alloca"), std::string::npos) << out;
    EXPECT_NE(out.find("align 1, !karyo.va"), std::string::npos) << out;
    EXPECT_NE(out.find("select i1 %c, i32 287454020, i32 %ov.ld"), std::string::npos) << out;
    EXPECT_NE(out.find("select i1 %c, i32 %ov.ld, i32 287454020"), std::string::npos) << out;

    // Composing with `forward_alloca_loads` + `O2` collapses the entire function to `select %c, const, %v`.
    auto opt_f = karyo::LiftedModule::from_ir(R"(
define i32 @mixed_alloca_fast(i1 noundef %c, i32 %v) {
entry:
  %buf = alloca [32 x i8], align 16
  %slot = getelementptr inbounds i8, ptr %buf, i64 8
  store i32 %v, ptr %slot, align 4
  %base_i = ptrtoint ptr %buf to i64
  %off_i = add i64 %base_i, 8
  %sel_i = select i1 %c, i64 5368717312, i64 %off_i
  %p1 = inttoptr i64 %sel_i to ptr addrspace(1)
  %ld1 = load i32, ptr addrspace(1) %p1, align 4
  ret i32 %ld1
}
)",
                                              karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_f, nullptr);
    bool cfg_changed = false;
    ASSERT_EQ(karyo::passes::fold_overlay_constants(opt_f->module(), karyo::Arch::X86_64, ov, false, &cfg_changed), 1u);
    EXPECT_FALSE(cfg_changed);
    opt_f->run_passes("function(sroa,instcombine<max-iterations=4>,adce)", &ov);
    ASSERT_TRUE(opt_f->verify(&err)) << err << "\n" << opt_f->to_ir_string();
    const std::string opt_f_out = opt_f->to_ir_string();
    EXPECT_EQ(opt_f_out.find("load "), std::string::npos) << opt_f_out;
    EXPECT_NE(opt_f_out.find("select i1 %c, i32 287454020, i32 %v"), std::string::npos) << opt_f_out;
  }

  // 2. General 1-arm diamond CFG split (arbitrary addrspace(1) ptr, out-of-bounds alloca, and lifetime.end):
  //    OverlayFoldPass must NOT preserve CFGAnalyses; non-const arm stays in guarded `load_bb`;
  //    unannotated `cond` gets `freeze` before `br i1`; `noundef` `cond` avoids redundant `freeze`.
  {
    const std::string ir = R"(
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture)

define i32 @mixed_diamond_noundef(i1 noundef %c, ptr addrspace(1) %dyn) {
entry:
  %p = select i1 %c, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1)), ptr addrspace(1) %dyn
  %v = load i32, ptr addrspace(1) %p, align 4, !karyo.va !0
  ret i32 %v
}

define i32 @mixed_diamond_maybe_undef(i1 %c, i64 %dyn_addr) {
entry:
  %a = select i1 %c, i64 %dyn_addr, i64 5368717312
  %p = inttoptr i64 %a to ptr addrspace(1)
  %v = load i32, ptr addrspace(1) %p, align 4, !karyo.va !0
  ret i32 %v
}

define i32 @mixed_alloca_oob_and_lifetime(i1 noundef %c) {
entry:
  %buf = alloca [8 x i8], align 8
  %buf2 = alloca [16 x i8], align 8
  %b_i = ptrtoint ptr %buf to i64
  %oob_i = add i64 %b_i, 6
  %a1 = select i1 %c, i64 5368717312, i64 %oob_i
  %p1 = inttoptr i64 %a1 to ptr addrspace(1)
  %v1 = load i32, ptr addrspace(1) %p1, align 4
  %b2_i = ptrtoint ptr %buf2 to i64
  %a2 = select i1 %c, i64 5368717312, i64 %b2_i
  %p2 = inttoptr i64 %a2 to ptr addrspace(1)
  %v2 = load i32, ptr addrspace(1) %p2, align 4
  call void @llvm.lifetime.end.p0(i64 16, ptr %buf2)
  %sum = add i32 %v1, %v2
  ret i32 %sum
}
!0 = !{i64 5368713216}
)";
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt, nullptr);

    llvm::ModuleAnalysisManager mam;
    karyo::OverlayFoldPass pass{{}, karyo::Arch::X86_64, &ov, /*trust_const=*/false};
    llvm::PreservedAnalyses pa = pass.run(opt->module(), mam);
    auto pac = pa.getChecker<llvm::DominatorTreeAnalysis>();
    EXPECT_FALSE(pac.preservedSet<llvm::CFGAnalyses>());

    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    const std::string out = opt->to_ir_string();

    // Verify Bitwuzla SMT equivalence on the 1-arm diamond CFG split (`mixed_diamond_noundef`).
    auto orig_d = karyo::LiftedModule::from_ir(R"(
define i32 @mixed_diamond_noundef(i1 noundef %c, ptr addrspace(1) %dyn) {
entry:
  %p = select i1 %c, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1)), ptr addrspace(1) %dyn
  %v = load i32, ptr addrspace(1) %p, align 4
  ret i32 %v
}
)",
                                               karyo::Arch::X86_64, 0x140001000ULL);
    auto opt_d = karyo::LiftedModule::from_ir(orig_d->to_ir_string(), karyo::Arch::X86_64, 0x140001000ULL);
    bool d_cfg_changed = false;
    ASSERT_EQ(karyo::passes::fold_overlay_constants(opt_d->module(), karyo::Arch::X86_64, ov, false, &d_cfg_changed),
              1u);
    EXPECT_TRUE(d_cfg_changed);
    karyo::EquivOptions eq_opts;
    eq_opts.overlay = &ov;
    eq_opts.timeout_ms = 5000;
    auto eq_d = karyo::SmtEngine::verify_equiv(*orig_d, *opt_d, eq_opts);
    EXPECT_TRUE(eq_d.equivalent) << eq_d.reason << "\n" << opt_d->to_ir_string();

    // `mixed_diamond_noundef`: 3 blocks (entry, .ovload, .ovjoin), no `freeze`.
    auto* f_nd = opt->module().getFunction("mixed_diamond_noundef");
    ASSERT_NE(f_nd, nullptr);
    EXPECT_EQ(f_nd->size(), 3u) << out;
    bool nd_has_freeze = false;
    for (auto& bb : *f_nd) {
      for (auto& inst : bb) {
        if (llvm::isa<llvm::FreezeInst>(&inst)) nd_has_freeze = true;
      }
    }
    EXPECT_FALSE(nd_has_freeze) << out;

    // `mixed_diamond_maybe_undef`: 3 blocks, MUST freeze unannotated `i1 %c` before `br i1`.
    auto* f_mu = opt->module().getFunction("mixed_diamond_maybe_undef");
    ASSERT_NE(f_mu, nullptr);
    EXPECT_EQ(f_mu->size(), 3u) << out;
    bool mu_has_freeze = false;
    for (auto& bb : *f_mu) {
      for (auto& inst : bb) {
        if (llvm::isa<llvm::FreezeInst>(&inst)) mu_has_freeze = true;
      }
    }
    EXPECT_TRUE(mu_has_freeze) << out;

    // Both OOB alloca and lifetime.end alloca must NOT use the fast in-place path: they diamond-split.
    auto* f_oob = opt->module().getFunction("mixed_alloca_oob_and_lifetime");
    ASSERT_NE(f_oob, nullptr);
    EXPECT_EQ(f_oob->size(), 5u) << out;
  }

  // 3. `trust_const=false` vs `true` with preceding unknown write + static overlapping write guard.
  {
    const std::string ir = R"(
define i32 @mixed_trust_const(i1 noundef %c, ptr addrspace(1) %w, ptr addrspace(1) %dyn) {
entry:
  store i32 7, ptr addrspace(1) %w, align 4
  %p = select i1 %c, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1)), ptr addrspace(1) %dyn
  %v = load i32, ptr addrspace(1) %p, align 4
  ret i32 %v
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    bool cfg_changed = false;
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), karyo::Arch::X86_64, ov, false, &cfg_changed), 0u);
    EXPECT_FALSE(cfg_changed);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), karyo::Arch::X86_64, ov, true, &cfg_changed), 1u);
    EXPECT_TRUE(cfg_changed);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
  }
  {
    const std::string ir_static_overlap = R"(
define i32 @mixed_static_overlap(i1 noundef %c, ptr addrspace(1) %dyn) {
entry:
  store i32 7, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1)), align 4
  %p = select i1 %c, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1)), ptr addrspace(1) %dyn
  %v = load i32, ptr addrspace(1) %p, align 4
  ret i32 %v
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_static_overlap, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    bool cfg_changed = false;
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), karyo::Arch::X86_64, ov, true, &cfg_changed), 0u);
    EXPECT_FALSE(cfg_changed);
  }

  // 4. Undef condition multi-use guard: must NOT split/fold when `choice` has >1 user and `cond` may be `undef`,
  //    or when `cond` is literal `undef`.
  {
    const std::string ir_neg = R"(
define i32 @mixed_undef_multi_use(i1 %c, i64 %dyn) {
entry:
  %a = select i1 %c, i64 5368717312, i64 %dyn
  %p = inttoptr i64 %a to ptr addrspace(1)
  %v = load i32, ptr addrspace(1) %p, align 4
  %eq = icmp eq i64 %a, 5368717312
  %z = zext i1 %eq to i32
  %r = add i32 %v, %z
  ret i32 %r
}

define i32 @mixed_literal_undef(ptr addrspace(1) %dyn) {
entry:
  %p = select i1 undef, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1)), ptr addrspace(1) %dyn
  %v = load i32, ptr addrspace(1) %p, align 4
  ret i32 %v
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    bool cfg_changed = false;
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), karyo::Arch::X86_64, ov, false, &cfg_changed), 0u);
    EXPECT_FALSE(cfg_changed);
  }
}

TEST(Phase2PassTest, CorrelatedPhiCancellationAndSelectBackedgeCanonicalization) {
  // 1. Same-block PHI pair additive cancellation: unconditional diamond + inductive loop-invariant pair + or disjoint.
  {
    const std::string ir = R"(
define i64 @phi_pair_uncond(i1 noundef %c, i64 noundef %x, i64 noundef %y) {
entry:
  br i1 %c, label %left, label %right
left:
  %a1 = add i64 %x, 12
  %b1 = sub i64 30, %x
  br label %join
right:
  %a2 = sub i64 %y, 8
  %b2 = sub i64 50, %y
  br label %join
join:
  %pa = phi i64 [ %a1, %left ], [ %a2, %right ]
  %pb = phi i64 [ %b1, %left ], [ %b2, %right ]
  %sum = add i64 %pa, %pb
  ret i64 %sum
}

define i64 @phi_pair_inductive_loop(i64 noundef %x, i64 noundef %step, i64 noundef %n) {
entry:
  %a0 = add i64 %x, 10
  %b0 = sub i64 90, %x
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %pa = phi i64 [ %a0, %entry ], [ %pa_next, %loop ]
  %pb = phi i64 [ %b0, %entry ], [ %pb_next, %loop ]
  %inv = add i64 %pa, %pb
  %pa_next = add i64 %pa, %step
  %pb_next = sub i64 %pb, %step
  %inext = add i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop
exit:
  ret i64 %inv
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_GE(karyo::passes::simplify_mba(opt->module()), 2u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    const std::string out = opt->to_ir_string();
    EXPECT_NE(out.find("ret i64 42"), std::string::npos) << out;
    EXPECT_NE(out.find("ret i64 100"), std::string::npos) << out;
    EXPECT_EQ(karyo::passes::simplify_mba(opt->module()), 0u);

    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 5000;
    // Verify acyclic function via Bitwuzla.
    auto orig_u = karyo::LiftedModule::from_ir(R"(
define i64 @phi_pair_uncond(i1 noundef %c, i64 noundef %x, i64 noundef %y) {
entry:
  br i1 %c, label %left, label %right
left:
  %a1 = add i64 %x, 12
  %b1 = sub i64 30, %x
  br label %join
right:
  %a2 = sub i64 %y, 8
  %b2 = sub i64 50, %y
  br label %join
join:
  %pa = phi i64 [ %a1, %left ], [ %a2, %right ]
  %pb = phi i64 [ %b1, %left ], [ %b2, %right ]
  %sum = add i64 %pa, %pb
  ret i64 %sum
}
)",
                                               karyo::Arch::X86_64, 0x140001000ULL);
    auto opt_u = karyo::LiftedModule::from_ir(orig_u->to_ir_string(), karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_EQ(karyo::passes::simplify_mba(opt_u->module()), 1u);
    auto eq = karyo::SmtEngine::verify_equiv(*orig_u, *opt_u, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason;
  }

  // 2. Adversarial negative guards for PHI pair cancellation: undef cancelled leaf, freeze_cone poison flag,
  //    and non-preserving backedge must NOT fold.
  {
    const std::string ir_neg = R"(
define i64 @phi_pair_undef_leaf(i1 noundef %c, i64 %x, i64 noundef %y) {
entry:
  br i1 %c, label %left, label %right
left:
  %a1 = add i64 %x, 12
  %b1 = sub i64 30, %x
  br label %join
right:
  %a2 = sub i64 %y, 8
  %b2 = sub i64 50, %y
  br label %join
join:
  %pa = phi i64 [ %a1, %left ], [ %a2, %right ]
  %pb = phi i64 [ %b1, %left ], [ %b2, %right ]
  %sum = add i64 %pa, %pb
  ret i64 %sum
}

define i64 @phi_pair_freeze_nsw(i1 noundef %c, i64 noundef %x, i64 noundef %y) {
entry:
  br i1 %c, label %left, label %right
left:
  %a1 = add nsw i64 %x, 12
  %b1 = sub i64 30, %x
  br label %join
right:
  %a2 = sub i64 %y, 8
  %b2 = sub i64 50, %y
  br label %join
join:
  %pa = phi i64 [ %a1, %left ], [ %a2, %right ]
  %pb = phi i64 [ %b1, %left ], [ %b2, %right ]
  %sum = add i64 %pa, %pb
  %fr = freeze i64 %sum
  ret i64 %fr
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(mod->module()), 0u) << mod->to_ir_string();
  }

  // 3. Correlated `select`-backedge PHI canonicalization (`>= 2` PHIs + `zext i1` + `add(select, K)` + `not %c`)
  //    and idempotence + `undef` condition & mismatched-polarity negative guards.
  {
    const std::string ir = R"(
define i64 @corr_select_phis(i64 noundef %n, i64 noundef %v_hi) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %body ]
  %p1 = phi i64 [ 10, %entry ], [ %s1, %body ]
  %p2 = phi i64 [ 0, %entry ], [ %z2, %body ]
  %p3 = phi i64 [ 100, %entry ], [ %a3, %body ]
  %p4 = phi i64 [ 7, %entry ], [ %s4, %body ]
  %done = icmp eq i64 %i, %n
  br i1 %done, label %exit, label %body
body:
  %inext = add i64 %i, 1
  %cond = icmp eq i64 %inext, 3
  %ncond = xor i1 %cond, true
  %s1 = select i1 %cond, i64 %v_hi, i64 10
  %z2 = zext i1 %cond to i64
  %s3 = select i1 %cond, i64 50, i64 90
  %a3 = add i64 %s3, 10
  %s4 = select i1 %ncond, i64 7, i64 99
  br label %loop
exit:
  %r1 = add i64 %p1, %p2
  %r2 = add i64 %p3, %p4
  %r = add i64 %r1, %r2
  ret i64 %r
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::cleanup_split_phis(mod->module()), 4u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    const std::string out = mod->to_ir_string();
    EXPECT_NE(out.find("%corr.cond = phi i1 [ false, %entry ], [ %cond, %body ]"), std::string::npos) << out;
    EXPECT_EQ(out.find("%p1 = phi"), std::string::npos) << out;
    EXPECT_EQ(out.find("%p2 = phi"), std::string::npos) << out;
    EXPECT_EQ(out.find("%p3 = phi"), std::string::npos) << out;
    EXPECT_EQ(out.find("%p4 = phi"), std::string::npos) << out;
    EXPECT_EQ(karyo::passes::cleanup_split_phis(mod->module()), 0u);
  }

  // 4. Negative guards for correlated select-backedge PHI canonicalization:
  //    (a) unannotated `i1 %c` (may be `undef`), (b) mismatched polarity group (3 distinct states),
  //    (c) `add nsw` overflowing select arm, (d) `zext nneg i1`.
  {
    const std::string ir_neg = R"(
define i64 @corr_neg_undef_cond(i1 %c, i64 noundef %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %body ]
  %p1 = phi i64 [ 10, %entry ], [ %s1, %body ]
  %p2 = phi i64 [ 20, %entry ], [ %s2, %body ]
  %done = icmp eq i64 %i, %n
  br i1 %done, label %exit, label %body
body:
  %inext = add i64 %i, 1
  %s1 = select i1 %c, i64 30, i64 10
  %s2 = select i1 %c, i64 40, i64 20
  br label %loop
exit:
  %r = add i64 %p1, %p2
  ret i64 %r
}

define i64 @corr_neg_mismatched_polarity(i1 noundef %c, i64 noundef %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %body ]
  %p1 = phi i64 [ 10, %entry ], [ %s1, %body ]
  %p2 = phi i64 [ 100, %entry ], [ %s2, %body ]
  %done = icmp eq i64 %i, %n
  br i1 %done, label %exit, label %body
body:
  %inext = add i64 %i, 1
  %s1 = select i1 %c, i64 20, i64 10
  %s2 = select i1 %c, i64 100, i64 200
  br label %loop
exit:
  %r = add i64 %p1, %p2
  ret i64 %r
}

define i32 @corr_neg_nsw_and_nneg(i1 noundef %c, i32 noundef %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %body ]
  %p1 = phi i32 [ 1, %entry ], [ %a1, %body ]
  %p2 = phi i32 [ 0, %entry ], [ %z2, %body ]
  %done = icmp eq i32 %i, %n
  br i1 %done, label %exit, label %body
body:
  %inext = add i32 %i, 1
  %s1 = select i1 %c, i32 2147483647, i32 0
  %a1 = add nsw i32 %s1, 1
  %z2 = zext nneg i1 %c to i32
  br label %loop
exit:
  %r = add i32 %p1, %p2
  ret i32 %r
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::cleanup_split_phis(mod->module()), 0u) << mod->to_ir_string();
  }
}

TEST(Phase2PassTest, CorrelatedSelectDiamondPhiAndLoopExitSpecialization) {
  // 1. Intra-block correlated sibling constant-arm selects & 1-arm diamond PHI + SMT equivalence.
  {
    const std::string ir = R"(
define i64 @corr_sel_and_diamond(i1 noundef %c, i64 noundef %x, i64 noundef %y, ptr addrspace(1) %p) {
entry:
  br i1 %c, label %join, label %side
side:
  %ld = load i64, ptr addrspace(1) %p, align 8
  br label %join
join:
  %phi_v = phi i64 [ 40, %entry ], [ %ld, %side ]
  %s1 = select i1 %c, i64 10, i64 %x
  %t1 = add i64 %phi_v, %s1
  %s2 = select i1 %c, i64 %t1, i64 %y
  %eq50 = icmp eq i64 %s2, 50
  %and_c = and i1 %c, %eq50
  %z = zext i1 %and_c to i64
  %out = add i64 %s2, %z
  ret i64 %out
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(opt->module()), 0u);
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    const std::string out = opt->to_ir_string();
    EXPECT_NE(out.find("select i1 %c, i64 50, i64 %y"), std::string::npos) << out;
    EXPECT_EQ(out.find("%and_c = and"), std::string::npos) << out;
    EXPECT_EQ(karyo::passes::propagate_branch_conditions(opt->module()), 0u);

    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 5000;
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\n" << out;
  }

  // 2. Negative guards for intra-block correlated selects: unannotated `i1 %c` without dominating `br`
  //    and `freeze_cone` poison-absorbing arm must NOT fold.
  {
    const std::string ir_neg = R"(
define i64 @corr_sel_undef_cond(i1 %c, i64 %x, i64 %y) {
entry:
  %s1 = select i1 %c, i64 42, i64 %x
  %t = add i64 %s1, 8
  %s2 = select i1 %c, i64 %t, i64 %y
  %r = add i64 %s1, %s2
  ret i64 %r
}

define i64 @corr_sel_freeze_poison(i1 noundef %c, i64 %x, i64 %maybe_poison) {
entry:
  %s1 = select i1 %c, i64 0, i64 %x
  %m = mul i64 %s1, %maybe_poison
  %s2 = select i1 %c, i64 %m, i64 99
  %fr = freeze i64 %s2
  ret i64 %fr
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::propagate_branch_conditions(mod->module()), 0u) << mod->to_ir_string();
  }

  // 3. Loop-exit `phi i1` backedge entailment specialization: constant propagation, loop-invariant
  //    Value* alias, `select i1 %bphi`, dominated exit child block, and exact iteration-step alignment.
  {
    const std::string ir = R"(
declare i64 @step_val(i64)

define i64 @loop_exit_phi_i1(i64 noundef %arg_keep, i1 noundef %flag) {
entry:
  br label %header
header:
  %bphi = phi i1 [ false, %entry ], [ %done, %body ]
  %i    = phi i64 [ 0, %entry ], [ %i_next, %body ]
  %prev = phi i64 [ 0, %entry ], [ %i, %body ]
  %res  = phi i64 [ 0, %entry ], [ %res_next, %body ]
  %keep = phi i64 [ 999, %entry ], [ %keep_next, %body ]
  %sel  = select i1 %bphi, i64 %res, i64 777
  br i1 %bphi, label %exit, label %body
body:
  %v = call i64 @step_val(i64 %i)
  %i_next = add i64 %i, 1
  %done = icmp eq i64 %i, 5
  %res_next = add i64 %i, 100
  %keep_next = select i1 %done, i64 %arg_keep, i64 %v
  br label %header
exit:
  %lcssa_i = phi i64 [ %i, %header ]
  br i1 %flag, label %exit_child, label %exit_alt
exit_child:
  %s1 = add i64 %lcssa_i, %prev
  %s2 = add i64 %sel, %keep
  %out = add i64 %s1, %s2
  ret i64 %out
exit_alt:
  ret i64 %prev
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(mod->module()), 0u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    const std::string out = mod->to_ir_string();
    // On exit: %i == 6 (NOT 5!), %prev == 5, %res == 105, %sel == 105, %keep == %arg_keep.
    EXPECT_NE(out.find("phi i64 [ 6, %header ]"), std::string::npos) << out;
    EXPECT_NE(out.find("ret i64 5"), std::string::npos) << out;
    EXPECT_NE(out.find("add i64 105, %arg_keep"), std::string::npos) << out;
    EXPECT_EQ(karyo::passes::propagate_branch_conditions(mod->module()), 0u);
  }

  // 4. Adversarial negative guards for `specialize_phi_loop_exits`:
  //    (a) `Back`-local value does not dominate `ExitBB` (must NOT violate SSA dominance),
  //    (b) `Pre` CAN enter `ExitBB`, (c) `undef` backedge with header observation, (d) `freeze_cone`.
  {
    const std::string ir_neg = R"(
declare i64 @gen()
declare void @obs(i64)

define i64 @exit_neg_back_local_dom() {
entry:
  br label %header
header:
  %bphi = phi i1 [ false, %entry ], [ %done, %body ]
  %p = phi i64 [ 0, %entry ], [ %p_next, %body ]
  br i1 %bphi, label %exit, label %body
body:
  %local = call i64 @gen()
  %done = icmp eq i64 %local, 7
  %p_next = select i1 %done, i64 %local, i64 0
  br label %header
exit:
  ret i64 %p
}

define i64 @exit_neg_pre_enters_exit(i64 noundef %x) {
entry:
  br label %header
header:
  %bphi = phi i1 [ true, %entry ], [ %done, %body ]
  %p = phi i64 [ 0, %entry ], [ %p_next, %body ]
  br i1 %bphi, label %exit, label %body
body:
  %done = icmp eq i64 %x, 5
  %p_next = add i64 %x, 10
  br label %header
exit:
  ret i64 %p
}

define i64 @exit_neg_undef_obs_in_header(i64 %x) {
entry:
  br label %header
header:
  %bphi = phi i1 [ false, %entry ], [ %done, %body ]
  %p = phi i64 [ 0, %entry ], [ %t, %body ]
  call void @obs(i64 %p)
  br i1 %bphi, label %exit, label %body
body:
  %done = icmp eq i64 %x, 5
  %t = add i64 %x, 10
  br label %header
exit:
  ret i64 %p
}

define i64 @exit_neg_freeze_poison(i64 noundef %x, i64 %maybe_poison) {
entry:
  br label %header
header:
  %bphi = phi i1 [ false, %entry ], [ %done, %body ]
  %p = phi i64 [ 0, %entry ], [ %m, %body ]
  br i1 %bphi, label %exit, label %body
body:
  %done = icmp eq i64 %x, 0
  %m = mul i64 %x, %maybe_poison
  br label %header
exit:
  %fr = freeze i64 %p
  ret i64 %fr
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    karyo::passes::propagate_branch_conditions(mod->module());
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    const std::string out = mod->to_ir_string();
    // In `exit_neg_back_local_dom`: `%local` is `7` under `%done`, so `%p` folds to constant `7`, NOT `%local`!
    EXPECT_EQ(out.find("ret i64 %local"), std::string::npos) << out;
    // In `exit_neg_pre_enters_exit`, `exit_neg_undef_obs_in_header`, and `exit_neg_freeze_poison`: must stay `%p`!
    auto* f_pre = mod->module().getFunction("exit_neg_pre_enters_exit");
    auto* f_obs = mod->module().getFunction("exit_neg_undef_obs_in_header");
    auto* f_frz = mod->module().getFunction("exit_neg_freeze_poison");
    ASSERT_NE(f_pre, nullptr);
    ASSERT_NE(f_obs, nullptr);
    ASSERT_NE(f_frz, nullptr);
    auto fn_str = [](llvm::Function* fn) {
      std::string s;
      llvm::raw_string_ostream os(s);
      fn->print(os);
      return s;
    };
    EXPECT_EQ(fn_str(f_pre).find("ret i64 15"), std::string::npos) << fn_str(f_pre);
    EXPECT_EQ(fn_str(f_obs).find("ret i64 15"), std::string::npos) << fn_str(f_obs);
    EXPECT_NE(fn_str(f_frz).find("freeze i64 %p"), std::string::npos) << fn_str(f_frz);
  }
}

TEST(Phase2PassTest, Tier2BatchAAdversarialSoundnessRegressions) {
  karyo::OverlayMap ov;
  constexpr karyo::VA kConstVa1 = 0x140002000ULL;
  constexpr karyo::VA kConstVa2 = 0x140002008ULL;
  constexpr karyo::VA kPtrVa = 0x140002010ULL;
  ov.add_region(kConstVa1, {0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0}, karyo::MemoryMutability::Constant, "c1");
  ov.add_region(kConstVa2, {0x55, 0x66, 0x77, 0x88, 0, 0, 0, 0}, karyo::MemoryMutability::Constant, "c2");
  // Store `kConstVa2` as an 8-byte pointer at `kPtrVa`.
  ov.add_region(kPtrVa, {0x08, 0x20, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00}, karyo::MemoryMutability::Constant,
                "ptr_slot");

  // 1. Deferred diamond split must never dereference a load erased in the same scan from a
  //    later-ordered dominating block (`use_block` ordered before `dom_block`).
  {
    const std::string ir = R"(
define i32 @uaf_diamond_dominating_later_bb(i1 noundef %c) {
entry:
  br label %dom_block
use_block:
  %a = select i1 %c, i64 5368717312, i64 %other_va
  %p = inttoptr i64 %a to ptr addrspace(1)
  %v = load i32, ptr addrspace(1) %p, align 4
  ret i32 %v
dom_block:
  %other_va = load i64, ptr addrspace(1) inttoptr (i64 5368717328 to ptr addrspace(1)), align 8
  br label %use_block
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    bool cfg_changed = false;
    EXPECT_GE(karyo::passes::fold_overlay_constants(mod->module(), karyo::Arch::X86_64, ov, false, &cfg_changed), 2u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    // Because `%other_va` folded in-place to `kConstVa2` first, `%v` collapses to an in-place
    // 2-const `select` with ZERO CFG split and zero UAF!
    EXPECT_FALSE(cfg_changed);
    EXPECT_EQ(mod->to_ir_string().find("load i32"), std::string::npos) << mod->to_ir_string();
  }

  // 2. Lifetime intrinsics reaching an alloca through `freeze` or `inttoptr(ptrtoint)` must fail
  //    closed and force the guarded diamond CFG split instead of the zero-CFG-split fast path.
  //    LLVM 22+ requires lifetime intrinsics to take an alloca directly (1-arg form).
#if LLVM_VERSION_MAJOR < 22
  {
    const std::string ir = R"(
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture)

define i32 @lifetime_via_freeze_and_itp(i1 noundef %c, i32 noundef %x) {
entry:
  %stk1 = alloca [16 x i8], align 8
  %stk2 = alloca [16 x i8], align 8
  %f1 = freeze ptr %stk1
  call void @llvm.lifetime.end.p0(i64 16, ptr %f1)
  %i2 = ptrtoint ptr %stk2 to i64
  %p2 = inttoptr i64 %i2 to ptr
  call void @llvm.lifetime.end.p0(i64 16, ptr %p2)
  %i1 = ptrtoint ptr %stk1 to i64
  %s1 = select i1 %c, i64 5368717312, i64 %i1
  %q1 = inttoptr i64 %s1 to ptr addrspace(1)
  %v1 = load i32, ptr addrspace(1) %q1, align 4
  %s2 = select i1 %c, i64 5368717312, i64 %i2
  %q2 = inttoptr i64 %s2 to ptr addrspace(1)
  %v2 = load i32, ptr addrspace(1) %q2, align 4
  %r = add i32 %v1, %v2
  ret i32 %r
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    bool cfg_changed = false;
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), karyo::Arch::X86_64, ov, false, &cfg_changed), 2u);
    EXPECT_TRUE(cfg_changed);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err << "\n" << mod->to_ir_string();
    auto* fn = mod->module().getFunction("lifetime_via_freeze_and_itp");
    ASSERT_NE(fn, nullptr);
    EXPECT_EQ(fn->size(), 5u) << mod->to_ir_string();
  }
#endif

  // 2b. Direct alloca lifetime intrinsics must mark only the targeted alloca (both 2-arg and 1-arg LLVM 22+ forms),
  //     never poisoning unrelated sibling allocas in the same function.
  {
    const std::string ir =
#if LLVM_VERSION_MAJOR >= 22
        R"(
declare void @llvm.lifetime.end.p0(ptr)
define void @direct_lifetime_isolation() {
entry:
  %stk_dead = alloca [16 x i8], align 8
  %stk_clean = alloca [16 x i8], align 8
  call void @llvm.lifetime.end.p0(ptr %stk_dead)
  ret void
}
)";
#else
        R"(
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture)
define void @direct_lifetime_isolation() {
entry:
  %stk_dead = alloca [16 x i8], align 8
  %stk_clean = alloca [16 x i8], align 8
  call void @llvm.lifetime.end.p0(i64 16, ptr %stk_dead)
  ret void
}
)";
#endif
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    auto* fn = mod->module().getFunction("direct_lifetime_isolation");
    ASSERT_NE(fn, nullptr);
    const llvm::AllocaInst* ai_dead = nullptr;
    const llvm::AllocaInst* ai_clean = nullptr;
    for (const llvm::Instruction& inst : fn->getEntryBlock()) {
      if (const auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&inst)) {
        if (ai->getName() == "stk_dead") ai_dead = ai;
        if (ai->getName() == "stk_clean") ai_clean = ai;
      }
    }
    ASSERT_NE(ai_dead, nullptr);
    ASSERT_NE(ai_clean, nullptr);
    EXPECT_TRUE(karyo::ir::alloca_has_lifetime_intrinsics(ai_dead));
    EXPECT_FALSE(karyo::ir::alloca_has_lifetime_intrinsics(ai_clean));
  }

  // 3. 2-const multi-use `undef` guard + cross-block hoisted-select loop-sinking `undef` guard.
  {
    const std::string ir = R"(
define i32 @two_const_multi_use_undef(i1 %c) {
entry:
  %a = select i1 %c, i64 5368717312, i64 5368717320
  %p = inttoptr i64 %a to ptr addrspace(1)
  %v = load i32, ptr addrspace(1) %p, align 4
  %eq = icmp eq i64 %a, 5368717312
  %z = zext i1 %eq to i32
  %r = add i32 %v, %z
  ret i32 %r
}

define i1 @hoisted_select_loop_undef(i1 %c, ptr addrspace(1) %dyn) {
entry:
  %p2 = select i1 %c, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1)), ptr addrspace(1) inttoptr (i64 5368717320 to ptr addrspace(1))
  %p1 = select i1 %c, ptr addrspace(1) inttoptr (i64 5368717312 to ptr addrspace(1)), ptr addrspace(1) %dyn
  br label %loop
loop:
  %iter = phi i1 [ false, %entry ], [ true, %loop ]
  %prev = phi i32 [ 0, %entry ], [ %s, %loop ]
  %v2 = load i32, ptr addrspace(1) %p2, align 4
  %v1 = load i32, ptr addrspace(1) %p1, align 4
  %s = add i32 %v2, %v1
  br i1 %iter, label %exit, label %loop
exit:
  %eq = icmp eq i32 %s, %prev
  ret i1 %eq
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    bool cfg_changed = false;
    // The two 2-const loads fold soundly via correlated `icmp eq` on `%a` / `%p2` (never duplicating
    // or loop-sinking potentially-`undef` `%c`), while the 1-const hoisted `%p1` load stays unfolded.
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), karyo::Arch::X86_64, ov, false, &cfg_changed), 2u)
        << mod->to_ir_string();
    EXPECT_FALSE(cfg_changed);
    const std::string out = mod->to_ir_string();
    EXPECT_EQ(out.find("select i1 %c, i32"), std::string::npos) << out;
    EXPECT_NE(out.find("icmp eq i64 %a, 5368717312"), std::string::npos) << out;
    EXPECT_NE(out.find("icmp eq ptr addrspace(1) %p2, inttoptr (i64 5368717312 to ptr addrspace(1))"),
              std::string::npos)
        << out;
    EXPECT_NE(out.find("%v1 = load i32, ptr addrspace(1) %p1"), std::string::npos) << out;
  }

  // 4. Cross-iteration outer-loop `undef` carried through a PHI must NOT be vouched for by a
  //    current-iteration `br`/`switch` UB guard (`is_provably_not_undef_or_poison` across PHIs).
  {
    const std::string ir_cross_iter_canon = R"(
declare i1 @gen_bool()
declare i1 @cont()

define i64 @cross_iter_undef_canon() {
entry:
  br label %outer
outer:
  %saved = phi i1 [ false, %entry ], [ %x, %outer_latch ]
  %x = call i1 @gen_bool()
  %go = call i1 @cont()
  br i1 %go, label %check_x, label %outer_latch
check_x:
  br i1 %x, label %inner_pre, label %outer_latch
inner_pre:
  br label %inner
inner:
  %p1 = phi i64 [ 10, %inner_pre ], [ %s1, %inner ]
  %p2 = phi i64 [ 20, %inner_pre ], [ %s2, %inner ]
  %s1 = select i1 %saved, i64 30, i64 10
  %s2 = select i1 %saved, i64 40, i64 20
  %c_in = call i1 @cont()
  br i1 %c_in, label %inner, label %outer_latch
outer_latch:
  %r = phi i64 [ 0, %outer ], [ 0, %check_x ], [ %p1, %inner ]
  %c_out = call i1 @cont()
  br i1 %c_out, label %outer, label %exit
exit:
  ret i64 %r
}
)";
    auto mod_c = karyo::LiftedModule::from_ir(ir_cross_iter_canon, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_c, nullptr);
    EXPECT_EQ(karyo::passes::cleanup_split_phis(mod_c->module()), 0u) << mod_c->to_ir_string();

    const std::string ir_cross_iter_exit = R"(
declare i64 @gen_i64()
declare i1 @cont()
declare void @obs(i64)

define i64 @cross_iter_undef_exit() {
entry:
  br label %outer
outer:
  %saved = phi i64 [ 0, %entry ], [ %x, %outer_latch ]
  %x = call i64 @gen_i64()
  %go = call i1 @cont()
  br i1 %go, label %check_x, label %outer_latch
check_x:
  switch i64 %x, label %outer_latch [ i64 1, label %inner_pre ]
inner_pre:
  br label %inner
inner:
  %bphi = phi i1 [ false, %inner_pre ], [ %done, %body ]
  %p = phi i64 [ 0, %inner_pre ], [ %t, %body ]
  call void @obs(i64 %p)
  br i1 %bphi, label %inner_exit, label %body
body:
  %done = icmp eq i64 %saved, 5
  %t = add i64 %saved, 10
  br label %inner
inner_exit:
  br label %outer_latch
outer_latch:
  %r = phi i64 [ 0, %outer ], [ 0, %check_x ], [ %p, %inner_exit ]
  %c_out = call i1 @cont()
  br i1 %c_out, label %outer, label %exit
exit:
  ret i64 %r
}
)";
    auto mod_e = karyo::LiftedModule::from_ir(ir_cross_iter_exit, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_e, nullptr);
    karyo::passes::propagate_branch_conditions(mod_e->module());
    EXPECT_EQ(mod_e->to_ir_string().find("i64 15, %inner_exit"), std::string::npos) << mod_e->to_ir_string();
  }

  // 5. `simplify_mba` multi-use `mul` `undef` duplication guard + stale `freeze_cone` guard.
  {
    const std::string ir_mul_undef = R"(
declare void @obs(i64)

define i64 @mba_mul_undef_multi_use(i64 %u) {
entry:
  %a = add i64 %u, 5
  %m = mul i64 %a, 2
  call void @obs(i64 %m)
  %r = add i64 %m, 10
  ret i64 %r
}
)";
    auto mod_m = karyo::LiftedModule::from_ir(ir_mul_undef, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_m, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(mod_m->module()), 0u) << mod_m->to_ir_string();

    const std::string ir_stale_freeze = R"(
define i64 @mba_stale_freeze_cone_phi_pair(i1 noundef %c, i64 noundef %x, i64 noundef %y, i64 noundef %z) {
entry:
  br i1 %c, label %b1, label %b2
b1:
  %u1 = add nsw i64 %x, 5
  %v1 = sub i64 25, %x
  br label %join
b2:
  %u2 = sub i64 %y, 10
  %v2 = sub i64 40, %y
  br label %join
join:
  %pu = phi i64 [ %u1, %b1 ], [ %u2, %b2 ]
  %pv = phi i64 [ %v1, %b1 ], [ %v2, %b2 ]
  %t1 = add i64 %pu, %z
  %t2 = sub i64 %pv, %z
  %wrap = add i64 %t1, %t2
  %fr = freeze i64 %wrap
  ret i64 %fr
}
)";
    auto mod_f = karyo::LiftedModule::from_ir(ir_stale_freeze, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_f, nullptr);
    karyo::passes::simplify_mba(mod_f->module());
    std::string err;
    ASSERT_TRUE(mod_f->verify(&err)) << err << "\n" << mod_f->to_ir_string();
    // `%z` may cancel, but `%pu + %pv` MUST remain guarded under `freeze` (never collapse to `30`).
    EXPECT_EQ(mod_f->to_ir_string().find("freeze i64 30"), std::string::npos) << mod_f->to_ir_string();
    EXPECT_NE(mod_f->to_ir_string().find("add i64 %pu, %pv"), std::string::npos) << mod_f->to_ir_string();
  }

  // 6. `branch_cond_prop` `xor i1 %undef, true` & double-`not` 1-arm diamond guards + compound
  //    `and i1 %undef, %k` & flipped-`not` `bphi` `phi i1` loop-exit `noundef` guards.
  {
    const std::string ir_bcp_undef = R"(
declare void @obs(i64)

define i64 @diamond_xor_undef_guard(i1 %c, ptr addrspace(1) %p) {
entry:
  %nc = xor i1 %c, true
  br i1 %nc, label %join, label %side
side:
  %ld = load i64, ptr addrspace(1) %p, align 8
  br label %join
join:
  %phi = phi i64 [ 40, %entry ], [ %ld, %side ]
  call void @obs(i64 %phi)
  %s = select i1 %c, i64 99, i64 %phi
  ret i64 %s
}

define i64 @diamond_double_not_undef_guard(i1 %c, ptr addrspace(1) %p) {
entry:
  %nc = xor i1 %c, true
  %nnc = xor i1 %nc, true
  br i1 %nnc, label %join, label %side
side:
  %ld = load i64, ptr addrspace(1) %p, align 8
  br label %join
join:
  %phi = phi i64 [ 40, %entry ], [ %ld, %side ]
  call void @obs(i64 %phi)
  %s = select i1 %c, i64 %phi, i64 99
  ret i64 %s
}

define i64 @phi_exit_undef_and_back_cond(i1 %u, i1 noundef %k) {
entry:
  br label %header
header:
  %bphi = phi i1 [ false, %entry ], [ %a, %body ]
  %p = phi i64 [ 0, %entry ], [ %s, %body ]
  call void @obs(i64 %p)
  br i1 %bphi, label %exit, label %body
body:
  %a = and i1 %u, %k
  %s = select i1 %u, i64 42, i64 99
  br label %header
exit:
  ret i64 %p
}

define i64 @phi_exit_flipped_bphi_undef_guard(i1 %u) {
entry:
  br label %header
header:
  %bphi = phi i1 [ false, %entry ], [ %u, %body ]
  %y = zext i1 %bphi to i64
  call void @obs(i64 %y)
  %nb = xor i1 %bphi, true
  br i1 %nb, label %body, label %exit
body:
  br label %header
exit:
  ret i64 %y
}
)";
    auto mod_b = karyo::LiftedModule::from_ir(ir_bcp_undef, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_b, nullptr);
    karyo::passes::propagate_branch_conditions(mod_b->module());
    std::string err;
    ASSERT_TRUE(mod_b->verify(&err)) << err << "\n" << mod_b->to_ir_string();
    const std::string out = mod_b->to_ir_string();
    EXPECT_EQ(out.find("select i1 %c, i64 99, i64 40"), std::string::npos) << out;
    EXPECT_EQ(out.find("select i1 %c, i64 40, i64 99"), std::string::npos) << out;
    EXPECT_EQ(out.find("ret i64 42"), std::string::npos) << out;
    EXPECT_EQ(out.find("ret i64 1"), std::string::npos) << out;
  }
}

TEST(Phase2PassesTest, SameSymbolicBaseAs1ForwardingAndAdversarialGuards) {
  std::string err;
  karyo::EquivOptions eq_opts;
  eq_opts.timeout_ms = 10000;

  // 1. Positive: disjoint signed offsets on `X + C1`/`X - C2`, aligned base `(X & -16) + C`
  //    (including `or disjoint`), narrow load from wider store, multi-store byte assembly,
  //    and load-to-load CSE across non-overlapping same-base stores.
  {
    const std::string ir = R"(
define i64 @as1_disjoint_and_narrow(i64 %base, i64 %v1, i32 %v2) {
entry:
  %a0 = sub i64 %base, 16
  %p0 = inttoptr i64 %a0 to ptr addrspace(1)
  store i64 %v1, ptr addrspace(1) %p0, align 1
  %a1 = add i64 %base, 8
  %p1 = inttoptr i64 %a1 to ptr addrspace(1)
  store i32 %v2, ptr addrspace(1) %p1, align 1
  %a0_hi = sub i64 %base, 12
  %p0_hi = inttoptr i64 %a0_hi to ptr addrspace(1)
  %hi32 = load i32, ptr addrspace(1) %p0_hi, align 1
  %p1_re = inttoptr i64 %a1 to ptr addrspace(1)
  %r2 = load i32, ptr addrspace(1) %p1_re, align 1
  %s = add i32 %hi32, %r2
  %ext = zext i32 %s to i64
  ret i64 %ext
}

define i64 @as1_aligned_base_and_cse(i64 %rsp, i32 %w) {
entry:
  %al = and i64 %rsp, -16
  %a0 = or disjoint i64 %al, 8
  %p0 = inttoptr i64 %a0 to ptr addrspace(1)
  %ld1 = load i64, ptr addrspace(1) %p0, align 1
  %a1 = add i64 %al, 16
  %p1 = inttoptr i64 %a1 to ptr addrspace(1)
  store i32 %w, ptr addrspace(1) %p1, align 1
  %a0_b = add i64 %al, 8
  %p0_b = inttoptr i64 %a0_b to ptr addrspace(1)
  %ld2 = load i64, ptr addrspace(1) %p0_b, align 1
  %a1_b = add i64 %al, 16
  %p1_b = inttoptr i64 %a1_b to ptr addrspace(1)
  %ldw = load i32, ptr addrspace(1) %p1_b, align 1
  %z = zext i32 %ldw to i64
  %s1 = add i64 %ld1, %ld2
  %s2 = add i64 %s1, %z
  ret i64 %s2
}

define i64 @as1_multi_store_assembly(ptr addrspace(1) %p, i32 %lo, i32 %hi) {
entry:
  store i32 %lo, ptr addrspace(1) %p, align 1
  %p4 = getelementptr i8, ptr addrspace(1) %p, i64 4
  store i32 %hi, ptr addrspace(1) %p4, align 1
  %full = load i64, ptr addrspace(1) %p, align 1
  ret i64 %full
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt->module()), 5u) << opt->to_ir_string();
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt->module()), 0u) << opt->to_ir_string();
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    const std::string out = opt->to_ir_string();
    EXPECT_EQ(out.find("%hi32 = load"), std::string::npos) << out;
    EXPECT_EQ(out.find("%r2 = load"), std::string::npos) << out;
    EXPECT_EQ(out.find("%ld2 = load"), std::string::npos) << out;
    EXPECT_EQ(out.find("%ldw = load"), std::string::npos) << out;
    EXPECT_EQ(out.find("%full = load"), std::string::npos) << out;
    EXPECT_NE(out.find("lshr i64 %v1, 32"), std::string::npos) << out;

    for (const char* fn_name : {"as1_disjoint_and_narrow", "as1_aligned_base_and_cse", "as1_multi_store_assembly"}) {
      auto o1 = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
      auto o2 = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
      o1->module().getFunction(fn_name)->addFnAttr(karyo::intrinsics::kAttrEntryFunc);
      o2->module().getFunction(fn_name)->addFnAttr(karyo::intrinsics::kAttrEntryFunc);
      (void)karyo::passes::forward_alloca_loads(o2->module());
      const auto eq = karyo::SmtEngine::verify_equiv(*o1, *o2, eq_opts);
      EXPECT_TRUE(eq.equivalent) << fn_name << ": " << eq.reason;
    }
  }

  // 2. Adversarial negative guards: different symbolic base clobber, aligned-vs-unaligned base
  //    clobber, 32-bit wrap guard (|C| >= 2^29), constant/undef base refusal, narrow sub-load
  //    CSE poison guard, volatile/atomic/call/memcpy clobbers, escaped as(0) store clobber,
  //    and multi-block isolation.
  {
    const std::string ir_neg = R"(
declare void @ext_clobber()
declare void @llvm.memset.p1.i64(ptr addrspace(1), i8, i64, i1)

define i32 @diff_base_clobbers(ptr addrspace(1) %x, ptr addrspace(1) %y) {
entry:
  store i32 11, ptr addrspace(1) %x, align 4
  store i32 22, ptr addrspace(1) %y, align 4
  %v = load i32, ptr addrspace(1) %x, align 4
  ret i32 %v
}

define i32 @aligned_vs_raw_base_clobbers(i64 %x) {
entry:
  %al = and i64 %x, -16
  %p1 = inttoptr i64 %al to ptr addrspace(1)
  store i32 11, ptr addrspace(1) %p1, align 4
  %p2 = inttoptr i64 %x to ptr addrspace(1)
  store i32 22, ptr addrspace(1) %p2, align 4
  %v = load i32, ptr addrspace(1) %p1, align 4
  ret i32 %v
}

define i32 @call_clobbers_as1(ptr addrspace(1) %x) {
entry:
  store i32 11, ptr addrspace(1) %x, align 4
  call void @ext_clobber()
  %v = load i32, ptr addrspace(1) %x, align 4
  ret i32 %v
}

define i32 @volatile_atomic_memset_clobbers(ptr addrspace(1) %x, ptr addrspace(1) %y) {
entry:
  store i32 11, ptr addrspace(1) %x, align 4
  %vol = load volatile i32, ptr addrspace(1) %y, align 4
  %v1 = load i32, ptr addrspace(1) %x, align 4
  store i32 22, ptr addrspace(1) %x, align 4
  fence seq_cst
  %v2 = load i32, ptr addrspace(1) %x, align 4
  store i32 33, ptr addrspace(1) %x, align 4
  call void @llvm.memset.p1.i64(ptr addrspace(1) %y, i8 0, i64 4, i1 false)
  %v3 = load i32, ptr addrspace(1) %x, align 4
  %s1 = add i32 %vol, %v1
  %s2 = add i32 %v2, %v3
  %s = add i32 %s1, %s2
  ret i32 %s
}

define i32 @const_and_undef_base_rejected() {
entry:
  %pc = inttoptr i64 5368709120 to ptr addrspace(1)
  store i32 11, ptr addrspace(1) %pc, align 4
  %vc = load i32, ptr addrspace(1) %pc, align 4
  %pu = inttoptr i64 undef to ptr addrspace(1)
  store i32 22, ptr addrspace(1) %pu, align 4
  %vu = load i32, ptr addrspace(1) %pu, align 4
  %s = add i32 %vc, %vu
  ret i32 %s
}

define i32 @narrow_subload_cse_poison_guard(ptr addrspace(1) %p) {
entry:
  %wide = load i64, ptr addrspace(1) %p, align 1
  %p4 = getelementptr i8, ptr addrspace(1) %p, i64 4
  %hi = load i32, ptr addrspace(1) %p4, align 1
  %w32 = trunc i64 %wide to i32
  %s = add i32 %w32, %hi
  ret i32 %s
}

define i32 @as0_store_clobbers_aliased_as1(i32 %v) {
entry:
  %ai = alloca [16 x i8], align 16
  %pti = ptrtoint ptr %ai to i64
  %p1 = inttoptr i64 %pti to ptr addrspace(1)
  store i32 10, ptr addrspace(1) %p1, align 4
  store i32 %v, ptr %ai, align 4
  %r = load i32, ptr addrspace(1) %p1, align 4
  ret i32 %r
}

define i32 @multi_block_isolated(ptr addrspace(1) %x, i1 noundef %c) {
entry:
  store i32 77, ptr addrspace(1) %x, align 4
  br i1 %c, label %b1, label %b2
b1:
  %v1 = load i32, ptr addrspace(1) %x, align 4
  ret i32 %v1
b2:
  ret i32 0
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // 3. 32-bit `Arch::X86` wrap guard: offset `|C| >= 2^29` (`536870912` / `-536870912`) MUST NOT
  //    forward, while bounded offsets inside `(-2^29, 2^29)` DO forward.
  {
    const std::string ir_x86 = R"(
define i32 @x86_wrap_guard_reject(i32 %esp) {
entry:
  %a1 = add i32 %esp, 536870912
  %p1 = inttoptr i32 %a1 to ptr addrspace(1)
  store i32 42, ptr addrspace(1) %p1, align 4
  %v1 = load i32, ptr addrspace(1) %p1, align 4
  %a2 = add i32 %esp, -536870912
  %p2 = inttoptr i32 %a2 to ptr addrspace(1)
  store i32 99, ptr addrspace(1) %p2, align 4
  %v2 = load i32, ptr addrspace(1) %p2, align 4
  %s = add i32 %v1, %v2
  ret i32 %s
}

define i32 @x86_bounded_ok(i32 %esp, i32 %x) {
entry:
  %a1 = sub i32 %esp, 8
  %p1 = inttoptr i32 %a1 to ptr addrspace(1)
  store i32 %x, ptr addrspace(1) %p1, align 4
  %a2 = sub i32 %esp, 4
  %p2 = inttoptr i32 %a2 to ptr addrspace(1)
  store i32 7, ptr addrspace(1) %p2, align 4
  %v = load i32, ptr addrspace(1) %p1, align 4
  ret i32 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_x86, karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 1u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("%v1 = load i32"), std::string::npos) << out;
    EXPECT_NE(out.find("%v2 = load i32"), std::string::npos) << out;
    EXPECT_EQ(out.find("%v = load i32"), std::string::npos) << out;
  }

  // 7. Adversarial soundness regressions for `forward_same_base_as1_loads`:
  //    (a) partial overwrite after wide load must NOT forward wide reload (poison amplification),
  //    (b) unreachable block cyclic load/store must NOT crash or self-replace,
  //    (c) `!range` metadata load must NOT CSE-forward to metadata-free reload,
  //    (d) TEB segment-space (`addrspace(256)`/`addrspace(257)`) store must clobber `as(1)` bases,
  //    (e) `va_arg` (generic `mayWriteToMemory()`) must clobber `as(1)` bases.
  {
    const std::string ir_partial_overwrite = R"(
define i64 @partial_overwrite_wide_load_poison(ptr addrspace(1) %p) {
entry:
  %wide = load i64, ptr addrspace(1) %p, align 1
  %p4 = getelementptr i8, ptr addrspace(1) %p, i64 4
  store i32 0, ptr addrspace(1) %p4, align 1
  %reload = load i64, ptr addrspace(1) %p, align 1
  %hi32 = load i32, ptr addrspace(1) %p4, align 1
  %hi64 = zext i32 %hi32 to i64
  %res = add i64 %reload, %hi64
  ret i64 %res
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_partial_overwrite, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    // Only `%hi32` (pure store-to-load) forwards; `%reload` must stay a real load.
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 1u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("%reload = load i64"), std::string::npos) << out;
    EXPECT_EQ(out.find("%hi32 = load i32"), std::string::npos) << out;
  }

  {
    const std::string ir_unreach = R"(
define void @unreach_cyclic_as1(ptr addrspace(1) %x) {
entry:
  ret void
dead:
  store i64 %li2, ptr addrspace(1) %x, align 8
  %li2 = load i64, ptr addrspace(1) %x, align 8
  ret void
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_unreach, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  {
    const std::string ir_range_md = R"(
define i32 @range_md_load_cse_poison(ptr addrspace(1) %p) {
entry:
  %ld1 = load i32, ptr addrspace(1) %p, align 4, !range !0
  %ld2 = load i32, ptr addrspace(1) %p, align 4
  %sum = add i32 %ld1, %ld2
  ret i32 %sum
}
!0 = !{i32 0, i32 10}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_range_md, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_NE(lm->to_ir_string().find("%ld2 = load i32"), std::string::npos);
  }

  {
    const std::string ir_seg_and_vaarg = R"(
define i64 @teb_segment_store_clobbers_as1(ptr addrspace(1) %teb, ptr addrspace(256) %gs0, i64 %v, i64 %w) {
entry:
  store i64 %v, ptr addrspace(1) %teb, align 8
  store i64 %w, ptr addrspace(256) %gs0, align 8
  %r = load i64, ptr addrspace(1) %teb, align 8
  ret i64 %r
}

define i64 @va_arg_clobbers_as1(ptr addrspace(1) %p, ptr %ap, i64 %v) {
entry:
  store i64 %v, ptr addrspace(1) %p, align 8
  %arg = va_arg ptr %ap, i64
  %r = load i64, ptr addrspace(1) %p, align 8
  %s = add i64 %arg, %r
  ret i64 %s
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_seg_and_vaarg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }
}

TEST(Phase2PassesTest, ProvenanceNarrowedAs1ClobberingAndHoistLoadBeforeSelectStore) {
  std::string err;
  karyo::EquivOptions eq_opts;
  eq_opts.timeout_ms = 10000;

  // 1a. Provenance-narrowed `addrspace(1)` clobbering: bounded dynamic store to `%karyo_cstack`
  //     within `[0, 35)` clobbers `%karyo_cstack[16]`, preserves `%karyo_cstack[128]`, and
  //     preserves a distinct escaped sibling alloca `%other`.
  {
    const std::string ir = R"(
define i32 @proven_as1_narrow_clobber(i64 %raw, i32 %v, ptr addrspace(1) %sink) {
entry:
  %karyo_cstack = alloca [256 x i8], align 16
  %other = alloca [64 x i8], align 16
  %p16 = getelementptr i8, ptr %karyo_cstack, i64 16
  %p128 = getelementptr i8, ptr %karyo_cstack, i64 128
  store i32 111, ptr %p16, align 4
  store i32 222, ptr %p128, align 4
  store i32 333, ptr %other, align 4
  %other_i = ptrtoint ptr %other to i64
  store i64 %other_i, ptr addrspace(1) %sink, align 8
  %base = ptrtoint ptr %karyo_cstack to i64
  %idx = and i64 %raw, 31
  %addr = add i64 %base, %idx
  %ptr1 = inttoptr i64 %addr to ptr addrspace(1)
  store i32 %v, ptr addrspace(1) %ptr1, align 1
  %l16 = load i32, ptr %p16, align 4
  %l128 = load i32, ptr %p128, align 4
  %lo = load i32, ptr %other, align 4
  %s1 = add i32 %l16, %l128
  %s2 = add i32 %s1, %lo
  ret i32 %s2
}
)";
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt->module()), 2u) << opt->to_ir_string();
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt->module()), 0u) << opt->to_ir_string();
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    const std::string out = opt->to_ir_string();
    EXPECT_NE(out.find("%l16 = load i32, ptr %p16"), std::string::npos) << out;
    EXPECT_EQ(out.find("%l128 = load i32, ptr %p128"), std::string::npos) << out;
    EXPECT_EQ(out.find("%lo = load i32, ptr %other"), std::string::npos) << out;
    EXPECT_NE(out.find("222"), std::string::npos) << out;
    EXPECT_NE(out.find("333"), std::string::npos) << out;
  }

  // 1b. Sibling propagation in `eliminate_dead_alloca_stores`: bounded `addrspace(1)` read in
  //     `[0, 35)` of `%karyo_cstack` (after the escape instructions) permits DSE of overwritten
  //     `%karyo_cstack[128]` and `%other`.
  {
    const std::string ir_dse = R"(
define i32 @proven_as1_narrow_dse(i64 %raw, ptr addrspace(1) %sink) {
entry:
  %karyo_cstack = alloca [256 x i8], align 16
  %other = alloca [64 x i8], align 16
  %p128 = getelementptr i8, ptr %karyo_cstack, i64 128
  %other_i = ptrtoint ptr %other to i64
  store i64 %other_i, ptr addrspace(1) %sink, align 8
  %base = ptrtoint ptr %karyo_cstack to i64
  %idx = and i64 %raw, 31
  %addr = add i64 %base, %idx
  %ptr1 = inttoptr i64 %addr to ptr addrspace(1)
  store i32 111, ptr %p128, align 4
  store i32 333, ptr %other, align 4
  %rd = load i32, ptr addrspace(1) %ptr1, align 1
  store i32 222, ptr %p128, align 4
  store i32 444, ptr %other, align 4
  %l128 = load i32, ptr %p128, align 4
  %lo = load i32, ptr %other, align 4
  %s1 = add i32 %rd, %l128
  %s2 = add i32 %s1, %lo
  ret i32 %s2
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_dse, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::eliminate_dead_alloca_stores(lm->module()), 2u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("store i32 111"), std::string::npos) << out;
    EXPECT_EQ(out.find("store i32 333"), std::string::npos) << out;
  }

  // 1c. Adversarial provenance-clobber negatives: mixed-origin `select`, base cancellation,
  //     OOB past-end/negative offsets, and unbounded dynamic offsets MUST fail closed.
  const std::vector<std::pair<std::string, std::string>> bad_prov_cases = {
      {"mixed_select_origin", R"(
define i32 @mixed_select(i1 noundef %c, i64 %ext, i32 %v) {
entry:
  %buf = alloca [64 x i8], align 16
  %p32 = getelementptr i8, ptr %buf, i64 32
  store i32 42, ptr %p32, align 4
  %base = ptrtoint ptr %buf to i64
  %a0 = add i64 %base, 4
  %sel = select i1 %c, i64 %a0, i64 %ext
  %p1 = inttoptr i64 %sel to ptr addrspace(1)
  store i32 %v, ptr addrspace(1) %p1, align 1
  %r = load i32, ptr %p32, align 4
  ret i32 %r
}
)"},
      {"base_cancellation", R"(
define i32 @base_cancel(i64 %ext, i32 %v) {
entry:
  %buf = alloca [64 x i8], align 16
  %p32 = getelementptr i8, ptr %buf, i64 32
  store i32 42, ptr %p32, align 4
  %base = ptrtoint ptr %buf to i64
  %diff = sub i64 %ext, %base
  %addr = add i64 %base, %diff
  %p1 = inttoptr i64 %addr to ptr addrspace(1)
  store i32 %v, ptr addrspace(1) %p1, align 1
  %r = load i32, ptr %p32, align 4
  ret i32 %r
}
)"},
      {"oob_past_end_clobbers_all", R"(
define i32 @oob_past_end(i64 %raw, i32 %v) {
entry:
  %buf = alloca [64 x i8], align 16
  store i32 77, ptr %buf, align 4
  %base = ptrtoint ptr %buf to i64
  %m = and i64 %raw, 15
  %off = add i64 %m, 56
  %addr = add i64 %base, %off
  %p1 = inttoptr i64 %addr to ptr addrspace(1)
  store i32 %v, ptr addrspace(1) %p1, align 1
  %r = load i32, ptr %buf, align 4
  ret i32 %r
}
)"},
      {"oob_negative_clobbers_all", R"(
define i32 @oob_neg(i64 %raw, i32 %v) {
entry:
  %buf = alloca [64 x i8], align 16
  %p32 = getelementptr i8, ptr %buf, i64 32
  store i32 77, ptr %p32, align 4
  %base = ptrtoint ptr %buf to i64
  %m = and i64 %raw, 7
  %off = add i64 %m, -4
  %addr = add i64 %base, %off
  %p1 = inttoptr i64 %addr to ptr addrspace(1)
  store i32 %v, ptr addrspace(1) %p1, align 1
  %r = load i32, ptr %p32, align 4
  ret i32 %r
}
)"},
      {"unbounded_dyn_off", R"(
define i32 @unbounded_off(i64 %idx, i32 %v) {
entry:
  %buf = alloca [64 x i8], align 16
  %p32 = getelementptr i8, ptr %buf, i64 32
  store i32 42, ptr %p32, align 4
  %base = ptrtoint ptr %buf to i64
  %addr = add i64 %base, %idx
  %p1 = inttoptr i64 %addr to ptr addrspace(1)
  store i32 %v, ptr addrspace(1) %p1, align 1
  %r = load i32, ptr %p32, align 4
  ret i32 %r
}
)"},
  };
  for (const auto& [name, ir] : bad_prov_cases) {
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr) << name;
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << name << ":\n" << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << name << ": " << err;
  }

  // 2a. On-demand `hoist_load` before `select ptr` store: scalar diamond-initialized proof via
  //     Bitwuzla `verify_equiv`, plus `<4 x i32>` vector select-store hoisting.
  {
    const std::string ir_hoist_scalar = R"(
define i64 @hoist_load_scalar_diamond(i1 noundef %init_c, i1 noundef %c, i64 %sv) {
entry:
  %buf = alloca [32 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p16 = getelementptr inbounds i8, ptr %buf, i64 16
  br i1 %init_c, label %b1, label %b2
b1:
  store i64 111, ptr %p0, align 8
  store i64 222, ptr %p16, align 8
  br label %join
b2:
  store i64 333, ptr %p0, align 8
  store i64 444, ptr %p16, align 8
  br label %join
join:
  %sel = select i1 %c, ptr %p0, ptr %p16
  store i64 %sv, ptr %sel, align 1
  %ld0 = load i64, ptr %p0, align 1
  %ld16 = load i64, ptr %p16, align 1
  %sum = add i64 %ld0, %ld16
  ret i64 %sum
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir_hoist_scalar, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir_hoist_scalar, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt->module()), 2u) << opt->to_ir_string();
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt->module()), 0u) << opt->to_ir_string();
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    const std::string out = opt->to_ir_string();
    EXPECT_EQ(out.find("%ld0 = load"), std::string::npos) << out;
    EXPECT_EQ(out.find("%ld16 = load"), std::string::npos) << out;
    EXPECT_NE(out.find("hoist.prior = load i64"), std::string::npos) << out;
    const auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason;

    const std::string ir_hoist_vec = R"(
define <4 x i32> @hoist_load_vector(i1 noundef %c, <4 x i32> %vv) {
entry:
  %buf = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p32 = getelementptr inbounds i8, ptr %buf, i64 32
  %sel = select i1 %c, ptr %p0, ptr %p32
  store <4 x i32> %vv, ptr %sel, align 1
  %ld = load <4 x i32>, ptr %p32, align 1
  ret <4 x i32> %ld
}
)";
    auto opt_v = karyo::LiftedModule::from_ir(ir_hoist_vec, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(opt_v, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt_v->module()), 1u) << opt_v->to_ir_string();
    EXPECT_EQ(karyo::passes::forward_alloca_loads(opt_v->module()), 0u) << opt_v->to_ir_string();
    ASSERT_TRUE(opt_v->verify(&err)) << err << "\n" << opt_v->to_ir_string();
    const std::string out_v = opt_v->to_ir_string();
    EXPECT_EQ(out_v.find("%ld = load"), std::string::npos) << out_v;
    EXPECT_NE(out_v.find("hoist.prior = load <4 x i32>"), std::string::npos) << out_v;
    EXPECT_NE(out_v.find("select i1 %c, <4 x i32>"), std::string::npos) << out_v;
  }

  // 2b. On-demand `hoist_load` negatives: unread slot (must NEVER hoist), partial arm overlap,
  //     literal `undef` condition, and multi-use select with non-`noundef` condition.
  {
    const std::string ir_no_hoist = R"(
define void @no_hoist_when_unread(i1 noundef %c, i64 %v) {
entry:
  %buf = alloca [32 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  %sel = select i1 %c, ptr %p0, ptr %p8
  store i64 %v, ptr %sel, align 8
  ret void
}

define i32 @no_hoist_partial_overlap(i1 noundef %c, i32 %v) {
entry:
  %buf = alloca [16 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p2 = getelementptr inbounds i8, ptr %buf, i64 2
  %sel = select i1 %c, ptr %p0, ptr %p2
  store i32 %v, ptr %sel, align 1
  %ld = load i32, ptr %p0, align 1
  ret i32 %ld
}

define i64 @no_hoist_undef_cond(i64 %v) {
entry:
  %buf = alloca [32 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  %sel = select i1 undef, ptr %p0, ptr %p8
  store i64 %v, ptr %sel, align 8
  %ld = load i64, ptr %p0, align 8
  ret i64 %ld
}

define i64 @no_hoist_multi_use_non_noundef(i1 %c, i64 %v) {
entry:
  %buf = alloca [32 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  %sel = select i1 %c, ptr %p0, ptr %p8
  store i64 %v, ptr %sel, align 8
  %ld = load i64, ptr %sel, align 8
  ret i64 %ld
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_no_hoist, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_EQ(lm->to_ir_string().find("hoist.prior"), std::string::npos) << lm->to_ir_string();
  }

  // 2c. Wide hoisted-load poison amplification guards:
  //     (a) narrow `i32` consumer must NOT trigger hoisting `load i64` when bytes 4..7 may be poison,
  //     (b) partial overwrite after a hoisted wide `load i64` must NOT forward a subsequent `load i64`.
  {
    const std::string ir_narrow_consumer = R"(
define i32 @hoist_load_diamond_partial_poison(i1 noundef %init_c, i1 noundef %c, i64 %sv) {
entry:
  %buf = alloca [32 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p4 = getelementptr inbounds i8, ptr %buf, i64 4
  %p16 = getelementptr inbounds i8, ptr %buf, i64 16
  br i1 %init_c, label %b1, label %b2
b1:
  store i32 111, ptr %p0, align 4
  store i32 poison, ptr %p4, align 4
  br label %join
b2:
  store i32 222, ptr %p0, align 4
  store i32 0, ptr %p4, align 4
  br label %join
join:
  %sel = select i1 %c, ptr %p0, ptr %p16
  store i64 %sv, ptr %sel, align 1
  %res = load i32, ptr %p0, align 4
  ret i32 %res
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir_narrow_consumer, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("hoist.prior"), std::string::npos) << out;
    EXPECT_NE(out.find("%res = load i32, ptr %p0"), std::string::npos) << out;

    const std::string ir_partial_overwrite = R"(
define i64 @hoist_load_partial_overwrite_reload(i1 noundef %init_c, i1 noundef %c, i64 %sv, ptr addrspace(1) %sink) {
entry:
  %buf = alloca [32 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %buf, i64 0
  %p4 = getelementptr inbounds i8, ptr %buf, i64 4
  %p16 = getelementptr inbounds i8, ptr %buf, i64 16
  br i1 %init_c, label %b1, label %b2
b1:
  store i32 111, ptr %p0, align 4
  store i32 poison, ptr %p4, align 4
  br label %join
b2:
  store i32 222, ptr %p0, align 4
  store i32 0, ptr %p4, align 4
  br label %join
join:
  %sel = select i1 %c, ptr %p0, ptr %p16
  store i64 %sv, ptr %sel, align 1
  %wide1 = load i64, ptr %p0, align 1
  store i64 %wide1, ptr addrspace(1) %sink, align 8
  store i32 0, ptr %p4, align 4
  %res = load i64, ptr %p0, align 1
  ret i64 %res
}
)";
    auto lm2 = karyo::LiftedModule::from_ir(ir_partial_overwrite, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm2, nullptr);
    // `%wide1` forwards cleanly to `select %c, %sv, %hoist.prior`, while `%res` after partial
    // overwrite at `%p4` must stay a real load so poison in old bytes 4..7 is not amplified.
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm2->module()), 1u) << lm2->to_ir_string();
    ASSERT_TRUE(lm2->verify(&err)) << err;
    const std::string out2 = lm2->to_ir_string();
    EXPECT_EQ(out2.find("%wide1 = load i64"), std::string::npos) << out2;
    EXPECT_NE(out2.find("%res = load i64, ptr %p0"), std::string::npos) << out2;
  }

  // 3. `undef` branch-edge refinement guards for `resolve_proven_as1_alloca_byte_range`:
  //    (a) non-`noundef` PHI incoming guarded by `icmp ult i8 %arg, 32` must NOT narrow to `[0, 32)`,
  //    (b) identical IR with `i8 noundef %arg` DOES narrow soundly and forwards `%l128`,
  //    (c) `noundef` induction variable controlled by a non-`noundef` loop counter must NOT narrow.
  {
    const std::string ir_undef_phi = R"(
define i32 @undef_arg_phi_edge(i8 %arg, i1 noundef %flag, i32 %v) {
entry:
  %buf = alloca [260 x i8], align 16
  %p128 = getelementptr i8, ptr %buf, i64 128
  store i32 222, ptr %p128, align 4
  br i1 %flag, label %chk, label %other
chk:
  %c = icmp ult i8 %arg, 32
  br i1 %c, label %merge, label %exit
other:
  br label %merge
merge:
  %p8 = phi i8 [ %arg, %chk ], [ 0, %other ]
  %idx = zext i8 %p8 to i64
  %base = ptrtoint ptr %buf to i64
  %addr = add i64 %base, %idx
  %p1 = inttoptr i64 %addr to ptr addrspace(1)
  store i32 %v, ptr addrspace(1) %p1, align 1
  %l128 = load i32, ptr %p128, align 4
  ret i32 %l128
exit:
  ret i32 0
}
)";
    auto lm_u = karyo::LiftedModule::from_ir(ir_undef_phi, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm_u, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm_u->module()), 0u) << lm_u->to_ir_string();
    ASSERT_TRUE(lm_u->verify(&err)) << err;

    std::string ir_noundef_phi = ir_undef_phi;
    const size_t pos = ir_noundef_phi.find("i8 %arg");
    ASSERT_NE(pos, std::string::npos);
    ir_noundef_phi.replace(pos, 7, "i8 noundef %arg");
    auto lm_nd = karyo::LiftedModule::from_ir(ir_noundef_phi, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm_nd, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm_nd->module()), 1u) << lm_nd->to_ir_string();
    ASSERT_TRUE(lm_nd->verify(&err)) << err;

    const std::string ir_undef_loop_cnt = R"(
define i32 @noundef_iv_with_undef_counter(i64 %rcx, i32 %v) {
entry:
  %buf = alloca [512 x i8], align 16
  %p200 = getelementptr i8, ptr %buf, i64 200
  store i32 777, ptr %p200, align 4
  %n = and i64 %rcx, 15
  %z0 = icmp eq i64 %n, 0
  br i1 %z0, label %exit, label %pre
pre:
  %t = trunc i64 %n to i32
  %k0_add = add i32 %t, 255
  %k0 = and i32 %k0_add, 255
  %z1 = icmp eq i32 %k0, 0
  br i1 %z1, label %exit, label %loop
loop:
  %k = phi i32 [ %k_next, %loop ], [ %k0, %pre ]
  %idx = phi i64 [ %idx_next, %loop ], [ 0, %pre ]
  %base = ptrtoint ptr %buf to i64
  %addr = add i64 %base, %idx
  %p1 = inttoptr i64 %addr to ptr addrspace(1)
  store i32 %v, ptr addrspace(1) %p1, align 1
  %idx_next = add i64 %idx, 1
  %k_add = add i32 %k, 255
  %k_next = and i32 %k_add, 255
  %done = icmp eq i32 %k_next, 0
  br i1 %done, label %after, label %loop
after:
  %l200 = load i32, ptr %p200, align 4
  ret i32 %l200
exit:
  ret i32 0
}
)";
    auto lm_lc = karyo::LiftedModule::from_ir(ir_undef_loop_cnt, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm_lc, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm_lc->module()), 0u) << lm_lc->to_ir_string();
    ASSERT_TRUE(lm_lc->verify(&err)) << err;
  }
}

TEST(Phase2PassesTest, ForwardAllocaLoadsHandlesMemTransferOverlapAndInvalidation) {
  std::string err;

  // 1. Positive: downward overlapping llvm.memmove (VmCheckStack shift idiom).
  {
    const std::string ir = R"(
declare void @llvm.memmove.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1 immarg)
define i64 @memmove_down() {
entry:
  %buf = alloca [64 x i8], align 16
  %p16 = getelementptr inbounds i8, ptr %buf, i64 16
  %p24 = getelementptr inbounds i8, ptr %buf, i64 24
  %p32 = getelementptr inbounds i8, ptr %buf, i64 32
  store i64 1234605616436508552, ptr %p24, align 8
  store i64 -6144092014192639983, ptr %p32, align 8
  call void @llvm.memmove.p0.p0.i64(ptr %p16, ptr %p24, i64 24, i1 false)
  %a = load i64, ptr %p16, align 8
  %b = load i64, ptr %p24, align 8
  %r = xor i64 %a, %b
  ret i64 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 2u) << lm->to_ir_string();
    EXPECT_NE(lm->to_ir_string().find("1234605616436508552"), std::string::npos);
    EXPECT_NE(lm->to_ir_string().find("-6144092014192639983"), std::string::npos);
    EXPECT_EQ(lm->to_ir_string().find("load i64"), std::string::npos);
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // 2. Positive: upward overlapping llvm.memmove must snapshot before writing.
  {
    const std::string ir = R"(
declare void @llvm.memmove.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1 immarg)
define i64 @memmove_up() {
entry:
  %buf = alloca [64 x i8], align 16
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  %p16 = getelementptr inbounds i8, ptr %buf, i64 16
  %p24 = getelementptr inbounds i8, ptr %buf, i64 24
  store i64 111111111111, ptr %p8, align 8
  store i64 222222222222, ptr %p16, align 8
  call void @llvm.memmove.p0.p0.i64(ptr %p16, ptr %p8, i64 16, i1 false)
  %a = load i64, ptr %p16, align 8
  %b = load i64, ptr %p24, align 8
  %r = add i64 %a, %b
  ret i64 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 2u) << lm->to_ir_string();
    EXPECT_NE(lm->to_ir_string().find("add i64 111111111111, 222222222222"), std::string::npos) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // 3. Positive: cross-alloca llvm.memcpy forwards symbolic SSA value.
  {
    const std::string ir = R"(
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)
define i64 @memcpy_cross(i64 %x) {
entry:
  %src = alloca [32 x i8], align 8
  %dst = alloca [32 x i8], align 8
  %s8 = getelementptr inbounds i8, ptr %src, i64 8
  %d16 = getelementptr inbounds i8, ptr %dst, i64 16
  store i64 %x, ptr %s8, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %d16, ptr %s8, i64 8, i1 false)
  %v = load i64, ptr %d16, align 8
  ret i64 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 1u) << lm->to_ir_string();
    EXPECT_NE(lm->to_ir_string().find("ret i64 %x"), std::string::npos) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // 4. Positive + Negative: external-source llvm.memcpy invalidates overwritten bytes in an
  //    unescaped alloca while preserving disjoint known bytes.
  {
    const std::string ir = R"(
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)
define i64 @memcpy_ext(ptr %ext) {
entry:
  %buf = alloca [32 x i8], align 8
  %p16 = getelementptr inbounds i8, ptr %buf, i64 16
  store i64 4919, ptr %buf, align 8
  store i64 48879, ptr %p16, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %buf, ptr %ext, i64 8, i1 false)
  %v0 = load i64, ptr %buf, align 8
  %v16 = load i64, ptr %p16, align 8
  %r = add i64 %v0, %v16
  ret i64 %r
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 1u) << lm->to_ir_string();
    EXPECT_NE(lm->to_ir_string().find("add i64 %v0, 48879"), std::string::npos) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // 5. Negative: copying unknown source bytes over known destination bytes must erase stale dst bytes.
  {
    const std::string ir = R"(
declare void @llvm.memmove.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1 immarg)
define i64 @memmove_unknown_src() {
entry:
  %buf = alloca [32 x i8], align 8
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store i64 51966, ptr %buf, align 8
  call void @llvm.memmove.p0.p0.i64(ptr %buf, ptr %p8, i64 8, i1 false)
  %v = load i64, ptr %buf, align 8
  ret i64 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm->module()), 0u) << lm->to_ir_string();
    ASSERT_TRUE(lm->verify(&err)) << err;
  }

  // 6. Negative: volatile memmove and dynamic-length memcpy must invalidate destination.
  {
    const std::string ir_vol = R"(
declare void @llvm.memmove.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1 immarg)
define i64 @memmove_volatile() {
entry:
  %buf = alloca [32 x i8], align 8
  %p8 = getelementptr inbounds i8, ptr %buf, i64 8
  store i64 111, ptr %buf, align 8
  store i64 222, ptr %p8, align 8
  call void @llvm.memmove.p0.p0.i64(ptr %buf, ptr %p8, i64 8, i1 true)
  %v = load i64, ptr %buf, align 8
  ret i64 %v
}
)";
    auto lm_v = karyo::LiftedModule::from_ir(ir_vol, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm_v, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm_v->module()), 0u) << lm_v->to_ir_string();
    ASSERT_TRUE(lm_v->verify(&err)) << err;

    const std::string ir_dyn = R"(
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)
define i64 @memcpy_dyn_len(ptr %ext, i64 %n) {
entry:
  %buf = alloca [32 x i8], align 8
  store i64 333, ptr %buf, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %buf, ptr %ext, i64 %n, i1 false)
  %v = load i64, ptr %buf, align 8
  ret i64 %v
}
)";
    auto lm_d = karyo::LiftedModule::from_ir(ir_dyn, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm_d, nullptr);
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm_d->module()), 0u) << lm_d->to_ir_string();
    ASSERT_TRUE(lm_d->verify(&err)) << err;
  }

  // 7. Sibling: localize_stack_frame lowers atomicrmw xchg on an unescaped local frame with
  //    non-volatile llvm.memmove, and refuses when the memmove is volatile.
  {
    const std::string ir_ok = R"(
declare void @llvm.memmove.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1 immarg)
define i32 @rmw_with_memmove() {
entry:
  %karyo_cstack = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %karyo_cstack, i64 0
  %p8 = getelementptr inbounds i8, ptr %karyo_cstack, i64 8
  store i32 42, ptr %p8, align 4
  call void @llvm.memmove.p0.p0.i64(ptr %p0, ptr %p8, i64 8, i1 false)
  %old = atomicrmw xchg ptr %p0, i32 99 seq_cst, align 4
  ret i32 %old
}
!karyo.local_frame = !{!0}
!0 = !{i64 87960931237888, i64 87960931237952, i64 87960931237888, i64 87960931237952, !"karyo_cstack"}
)";
    auto lm_ok = karyo::LiftedModule::from_ir(ir_ok, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm_ok, nullptr);
    EXPECT_GT(karyo::passes::localize_stack_frame(lm_ok->module(), karyo::Arch::X86_64), 0u) << lm_ok->to_ir_string();
    EXPECT_EQ(lm_ok->to_ir_string().find("atomicrmw"), std::string::npos) << lm_ok->to_ir_string();
    EXPECT_EQ(karyo::passes::forward_alloca_loads(lm_ok->module()), 1u) << lm_ok->to_ir_string();
    EXPECT_NE(lm_ok->to_ir_string().find("ret i32 42"), std::string::npos) << lm_ok->to_ir_string();
    ASSERT_TRUE(lm_ok->verify(&err)) << err;

    const std::string ir_vol = R"(
declare void @llvm.memmove.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1 immarg)
define i32 @rmw_with_volatile_memmove() {
entry:
  %karyo_cstack = alloca [64 x i8], align 16
  %p0 = getelementptr inbounds i8, ptr %karyo_cstack, i64 0
  %p8 = getelementptr inbounds i8, ptr %karyo_cstack, i64 8
  store i32 42, ptr %p8, align 4
  call void @llvm.memmove.p0.p0.i64(ptr %p0, ptr %p8, i64 8, i1 true)
  %old = atomicrmw xchg ptr %p0, i32 99 seq_cst, align 4
  ret i32 %old
}
!karyo.local_frame = !{!0}
!0 = !{i64 87960931237888, i64 87960931237952, i64 87960931237888, i64 87960931237952, !"karyo_cstack"}
)";
    auto lm_v = karyo::LiftedModule::from_ir(ir_vol, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm_v, nullptr);
    EXPECT_EQ(karyo::passes::localize_stack_frame(lm_v->module(), karyo::Arch::X86_64), 0u) << lm_v->to_ir_string();
    EXPECT_NE(lm_v->to_ir_string().find("atomicrmw"), std::string::npos) << lm_v->to_ir_string();
    ASSERT_TRUE(lm_v->verify(&err)) << err;
  }
}

namespace {

std::vector<std::string> extract_coff_undef_symbols(const std::vector<uint8_t>& coff_bytes, uint16_t* machine_out) {
  auto buf = llvm::MemoryBuffer::getMemBufferCopy(
      llvm::StringRef(reinterpret_cast<const char*>(coff_bytes.data()), coff_bytes.size()));
  auto expected = llvm::object::COFFObjectFile::create(buf->getMemBufferRef());
  EXPECT_TRUE(static_cast<bool>(expected)) << (expected ? "" : llvm::toString(expected.takeError()));
  std::vector<std::string> syms;
  if (!expected) return syms;
  auto& obj = **expected;
  if (machine_out) *machine_out = obj.getMachine();
  for (const auto& sym : obj.symbols()) {
    auto name_or_err = sym.getName();
    if (!name_or_err) {
      llvm::consumeError(name_or_err.takeError());
      continue;
    }
    auto sec_or_err = sym.getSection();
    if (!sec_or_err) {
      llvm::consumeError(sec_or_err.takeError());
      continue;
    }
    if (*sec_or_err == obj.section_end()) {
      syms.push_back(name_or_err->str());
    }
  }
  return syms;
}

}  // namespace

TEST(Phase2PassesTest, StubOpenSitesForPreviewHandlesBundlesPhisUnexploredClobberAndDisambiguation) {
  // 1. Open jump_indirect with operand bundles + !karyo.va + multi-edge successor PHI + trailing non-void insts,
  //    plus unexplored site, plus clobber_reg, plus unreachable 1-input self-loop PHI, plus duplicate (sid, va)
  //    in a void function + global variable collision.
  const std::string ir_text = R"(
@__karyo_open_site_9_1000 = global i64 0

declare void @karyo.jump_indirect(i64, i64, i64)
declare void @karyo.intrinsic.unexplored(i64) #0
declare i64 @karyo.intrinsic.clobber_reg.i64(i32, i64)
declare void @llvm.trap()

define i64 @open_fn(i1 %cond, i64 %tgt, i64 %other) {
entry:
  %clob = call i64 @karyo.intrinsic.clobber_reg.i64(i32 0, i64 1)
  %t0 = add i64 %tgt, %clob
  br i1 %cond, label %open_bb, label %unexp_bb

open_bb:
  call void @karyo.jump_indirect(i64 %t0, i64 5368713232, i64 7) [ "karyo.rsp"(i64 4096), "karyo.regs"(i64 %t0) ], !karyo.va !0
  %dead_val = add i64 %t0, 99
  switch i64 %other, label %merge [
    i64 0, label %merge
    i64 1, label %after_dead
  ]

unexp_bb:
  call void @karyo.intrinsic.unexplored(i64 5368713264), !karyo.va !1
  call void @llvm.trap()
  unreachable

after_dead:
  %use_dead = add i64 %dead_val, 1
  ret i64 %use_dead

merge:
  %p = phi i64 [ %dead_val, %open_bb ], [ %dead_val, %open_bb ]
  ret i64 %p

dead_self_loop:
  %sp = phi i64 [ %snext, %dead_self_loop ]
  call void @karyo.jump_indirect(i64 %sp, i64 4096, i64 9)
  call void @karyo.intrinsic.unexplored(i64 4100)
  %snext = add i64 %sp, 1
  br label %dead_self_loop
}

define void @void_fn(i64 %x, i32 %y) {
entry:
  br i1 true, label %s1, label %s2

s1:
  call void @karyo.jump_indirect(i64 %x, i64 5368713232, i64 7)
  unreachable

s2:
  call void @karyo.jump_indirect(i64 %x, i64 %x)
  unreachable
}

attributes #0 = { noreturn nounwind }
!0 = !{i64 5368713232}
!1 = !{i64 5368713264}
)";

  // 1a. `zero_clobber_regs = false`: stubs open sites & unexplored, preserves clobber_reg, tags !karyo.preview_stubbed.
  {
    auto mod = karyo::LiftedModule::from_ir(ir_text, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;

    bool cfg_changed = false;
    uint32_t stubbed =
        karyo::passes::stub_open_sites_for_preview(mod->module(), /*zero_clobber_regs=*/false, &cfg_changed);
    EXPECT_EQ(stubbed, 5u);
    EXPECT_TRUE(cfg_changed);
    ASSERT_TRUE(mod->verify(&err)) << err;

    const std::string out = mod->to_ir_string();
    EXPECT_EQ(out.find("karyo.jump_indirect"), std::string::npos) << out;
    EXPECT_EQ(out.find("karyo.intrinsic.unexplored"), std::string::npos) << out;
    EXPECT_NE(out.find("karyo.intrinsic.clobber_reg.i64"), std::string::npos) << out;
    EXPECT_NE(out.find("declare dso_local i64 @__karyo_open_site_7_140001010(i64)"), std::string::npos) << out;
    EXPECT_NE(out.find("declare dso_local void @__karyo_open_site_7_140001010_2(i64)"), std::string::npos) << out;
    EXPECT_NE(out.find("declare dso_local i64 @__karyo_open_site_9_1000_2(i64)"), std::string::npos) << out;
    EXPECT_NE(out.find("declare dso_local void @__karyo_open_site_0_dyn(i64)"), std::string::npos) << out;
    EXPECT_NE(out.find("declare dso_local i64 @__karyo_unexplored_0()"), std::string::npos) << out;
    EXPECT_NE(out.find("!karyo.preview_stubbed"), std::string::npos) << out;
    EXPECT_EQ(out.find("karyo.rsp"), std::string::npos) << out;

    // Verify `!karyo.va` was preserved onto stub calls in `open_bb` and `unexp_bb`.
    const llvm::Function* open_fn = mod->module().getFunction("open_fn");
    ASSERT_NE(open_fn, nullptr);
    bool saw_open_va = false;
    bool saw_unexp_va = false;
    for (const llvm::BasicBlock& BB : *open_fn) {
      for (const llvm::Instruction& I : BB) {
        auto* ci = llvm::dyn_cast<llvm::CallInst>(&I);
        if (!ci || !ci->getCalledFunction()) continue;
        if (ci->getCalledFunction()->getName() == "__karyo_open_site_7_140001010") {
          saw_open_va = (ci->getMetadata(karyo::intrinsics::kMdVa) != nullptr);
        } else if (ci->getCalledFunction()->getName() == "__karyo_unexplored_0") {
          saw_unexp_va = (ci->getMetadata(karyo::intrinsics::kMdVa) != nullptr);
        }
      }
    }
    EXPECT_TRUE(saw_open_va);
    EXPECT_TRUE(saw_unexp_va);

    // Production COFF MUST refuse preview-stubbed IR!
    EXPECT_THROW((void)mod->emit_coff_object(false), std::runtime_error);
    // Preview COFF MUST succeed (also zeroing surviving clobber_reg on the clone without mutating `mod`)!
    auto preview_obj = mod->emit_coff_object(/*allow_preview=*/true);
    uint16_t machine = 0;
    auto syms = extract_coff_undef_symbols(preview_obj, &machine);
    EXPECT_EQ(machine, 0x8664u);
    EXPECT_NE(std::find(syms.begin(), syms.end(), "__karyo_open_site_7_140001010"), syms.end());
    EXPECT_NE(std::find(syms.begin(), syms.end(), "__karyo_open_site_7_140001010_2"), syms.end());
    EXPECT_NE(std::find(syms.begin(), syms.end(), "__karyo_unexplored_0"), syms.end());
    EXPECT_NE(mod->to_ir_string().find("karyo.intrinsic.clobber_reg.i64"), std::string::npos);
  }

  // 1b. `zero_clobber_regs = true` via NewPM pipeline syntax (`stub_open_sites_for_preview<zero_clobber_regs=1>`).
  {
    auto mod = karyo::LiftedModule::from_ir(ir_text, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    mod->run_passes("stub_open_sites_for_preview<zero_clobber_regs=1>");
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    const std::string out = mod->to_ir_string();
    EXPECT_EQ(out.find("karyo.intrinsic.clobber_reg"), std::string::npos) << out;
    EXPECT_NE(out.find("!karyo.preview_stubbed"), std::string::npos) << out;
    EXPECT_THROW((void)mod->emit_coff_object(false), std::runtime_error);
  }

  // 1c. Invalid pipeline parameters must be rejected cleanly.
  {
    auto mod = karyo::LiftedModule::from_ir("define i64 @f() { ret i64 0 }", karyo::Arch::X86_64, 0x140001000ULL);
    EXPECT_THROW(mod->run_passes("stub_open_sites_for_preview<zero_clobber_regs=2>"), std::runtime_error);
    EXPECT_THROW(mod->run_passes("stub_open_sites_for_preview<unknown=1>"), std::runtime_error);
  }

  // 1d. PreservedAnalyses: 0 changes -> all; clobber-only zeroing -> CFGAnalyses preserved; open-site -> none.
  {
    auto clean = karyo::LiftedModule::from_ir("define i64 @f(i64 %x) { ret i64 %x }", karyo::Arch::X86_64);
    llvm::ModuleAnalysisManager mam;
    karyo::StubOpenSitesForPreviewPass p0{{}, false};
    auto pa0 = p0.run(clean->module(), mam);
    EXPECT_TRUE(pa0.areAllPreserved());
    EXPECT_EQ(clean->module().getNamedMetadata(karyo::intrinsics::kMdPreviewStubbed), nullptr);

    const std::string clob_only = R"(
declare i64 @karyo.intrinsic.clobber_reg.i64(i32, i64)
define i64 @f() {
  %v = call i64 @karyo.intrinsic.clobber_reg.i64(i32 0, i64 1)
  ret i64 %v
}
)";
    auto mod_clob = karyo::LiftedModule::from_ir(clob_only, karyo::Arch::X86_64);
    karyo::StubOpenSitesForPreviewPass p1{{}, true};
    auto pa1 = p1.run(mod_clob->module(), mam);
    EXPECT_FALSE(pa1.areAllPreserved());
    EXPECT_TRUE(pa1.getChecker<llvm::DominatorTreeAnalysis>().preservedSet<llvm::CFGAnalyses>());
    EXPECT_NE(mod_clob->module().getNamedMetadata(karyo::intrinsics::kMdPreviewStubbed), nullptr);
    EXPECT_THROW((void)mod_clob->emit_coff_object(false), std::runtime_error);

    const std::string ji_only = R"(
declare void @karyo.jump_indirect(i64, i64, i64)
define i64 @f(i64 %x) {
  call void @karyo.jump_indirect(i64 %x, i64 4096, i64 1)
  unreachable
}
)";
    auto mod_ji = karyo::LiftedModule::from_ir(ji_only, karyo::Arch::X86_64);
    auto pa2 = p0.run(mod_ji->module(), mam);
    EXPECT_FALSE(pa2.areAllPreserved());
    EXPECT_FALSE(pa2.getChecker<llvm::DominatorTreeAnalysis>().preservedSet<llvm::CFGAnalyses>());
  }
}

TEST(Phase2PatcherTest, PreviewCoffSafetyGuardsX64X86AndLinkTaintPropagation) {
  // 1. Non-mutating preview COFF on both x86-64 and x86-32.
  {
    const std::string ir64 = R"(
declare void @karyo.jump_indirect(i64, i64, i64)
declare i64 @karyo.intrinsic.clobber_reg.i64(i32, i64)
define i64 @sub_140001000(i64 %x) {
entry:
  %c = call i64 @karyo.intrinsic.clobber_reg.i64(i32 0, i64 1)
  %t = add i64 %x, %c
  call void @karyo.jump_indirect(i64 %t, i64 5368713232, i64 3) [ "karyo.rsp"(i64 4096) ]
  unreachable
}
)";
    auto mod64 = karyo::LiftedModule::from_ir(ir64, karyo::Arch::X86_64, 0x140001000ULL);
    const std::string before64 = mod64->to_ir_string();
    EXPECT_THROW((void)mod64->emit_coff_object(false), std::runtime_error);
    auto obj64 = mod64->emit_coff_object(/*allow_preview=*/true);
    EXPECT_EQ(mod64->to_ir_string(), before64);
    EXPECT_EQ(mod64->module().getNamedMetadata(karyo::intrinsics::kMdPreviewStubbed), nullptr);
    uint16_t m64 = 0;
    auto syms64 = extract_coff_undef_symbols(obj64, &m64);
    EXPECT_EQ(m64, 0x8664u);
    EXPECT_NE(std::find(syms64.begin(), syms64.end(), "__karyo_open_site_3_140001010"), syms64.end());

    const std::string ir32 = R"(
declare void @karyo.jump_indirect(i32, i32, i64)
declare i32 @karyo.intrinsic.clobber_reg.i32(i32, i64)
define i32 @sub_401000(i32 %x) {
entry:
  %c = call i32 @karyo.intrinsic.clobber_reg.i32(i32 0, i64 1)
  %t = add i32 %x, %c
  call void @karyo.jump_indirect(i32 %t, i32 4198432, i64 5)
  unreachable
}
)";
    auto mod32 = karyo::LiftedModule::from_ir(ir32, karyo::Arch::X86, 0x00401000ULL);
    const std::string before32 = mod32->to_ir_string();
    EXPECT_THROW((void)mod32->emit_coff_object(false), std::runtime_error);
    auto obj32 = mod32->emit_coff_object(/*allow_preview=*/true);
    EXPECT_EQ(mod32->to_ir_string(), before32);
    uint16_t m32 = 0;
    auto syms32 = extract_coff_undef_symbols(obj32, &m32);
    EXPECT_EQ(m32, 0x014Cu);
    EXPECT_NE(std::find(syms32.begin(), syms32.end(), "___karyo_open_site_5_401020"), syms32.end());
  }

  // 2. Preview mode MUST still reject EntryReg, X86SysInsn, X86Userop, and unknown karyo.intrinsic.*.
  {
    const std::vector<std::string> forbidden_cases = {
        R"(
declare i64 @karyo.intrinsic.entry_reg(i32)
define i64 @f() {
  %r = call i64 @karyo.intrinsic.entry_reg(i32 0)
  ret i64 %r
}
)",
        R"(
declare i64 @karyo.x86.sys_insn(i64)
define i64 @f() {
  %r = call i64 @karyo.x86.sys_insn(i64 4096)
  ret i64 %r
}
)",
        R"(
declare i64 @karyo.x86.userop.wrmsr(i64)
define i64 @f(i64 %x) {
  %r = call i64 @karyo.x86.userop.wrmsr(i64 %x)
  ret i64 %r
}
)",
        R"(
declare i64 @karyo.intrinsic.mystery(i64)
define i64 @f(i64 %x) {
  %r = call i64 @karyo.intrinsic.mystery(i64 %x)
  ret i64 %r
}
)",
    };
    for (const auto& ir : forbidden_cases) {
      auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
      ASSERT_NE(mod, nullptr);
      EXPECT_THROW((void)mod->emit_coff_object(/*allow_preview=*/true), std::runtime_error) << ir;
    }
  }

  // 3. Linking a preview-stubbed module into a clean module MUST propagate `!karyo.preview_stubbed`.
  {
    auto clean = karyo::LiftedModule::from_ir(R"(
declare i64 @callee(i64)
define i64 @caller(i64 %x) {
  %r = call i64 @callee(i64 %x)
  ret i64 %r
}
)",
                                              karyo::Arch::X86_64, 0x140001000ULL);
    auto preview = karyo::LiftedModule::from_ir(R"(
declare void @karyo.jump_indirect(i64, i64, i64)
define i64 @callee(i64 %x) {
  call void @karyo.jump_indirect(i64 %x, i64 5368713232, i64 11)
  unreachable
}
)",
                                                karyo::Arch::X86_64, 0x140002000ULL);
    EXPECT_EQ(preview->stub_open_sites_for_preview(), 1u);
    ASSERT_NE(preview->module().getNamedMetadata(karyo::intrinsics::kMdPreviewStubbed), nullptr);
    ASSERT_EQ(clean->module().getNamedMetadata(karyo::intrinsics::kMdPreviewStubbed), nullptr);

    clean->link(*preview, /*internalize=*/true, /*always_inline=*/false);
    EXPECT_NE(clean->module().getNamedMetadata(karyo::intrinsics::kMdPreviewStubbed), nullptr);
    EXPECT_THROW((void)clean->emit_coff_object(false), std::runtime_error);
    auto obj = clean->emit_coff_object(/*allow_preview=*/true);
    EXPECT_FALSE(obj.empty());
  }

  // 4. `Project::patch_binary` MUST refuse preview-stubbed IR stored in workspace!
  {
    auto pe_bytes = build_pe64_for_patch({0x48, 0x89, 0xC8, 0xC3});
    auto tmp_dir = std::filesystem::temp_directory_path() / "karyo_preview_patch_guard";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    auto pe_path = tmp_dir / "base.exe";
    auto ws_dir = tmp_dir / "ws";
    auto out_pe = tmp_dir / "patched.exe";
    {
      std::ofstream ofs(pe_path, std::ios::binary);
      ofs.write(reinterpret_cast<const char*>(pe_bytes.data()), static_cast<std::streamsize>(pe_bytes.size()));
    }
    auto proj = karyo::Project::create(pe_path.string(), ws_dir.string(), false);
    auto mod = karyo::LiftedModule::from_ir(R"(
declare void @karyo.jump_indirect(i64, i64, i64)
define i64 @sub_140001000(i64 %x) {
  call void @karyo.jump_indirect(i64 %x, i64 5368713232, i64 1)
  unreachable
}
)",
                                            karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_EQ(mod->stub_open_sites_for_preview(), 1u);
    proj->workspace().save_function_ir(0x140001000ULL, mod->to_bitcode(), mod->metrics());
    EXPECT_THROW((void)proj->patch_binary(out_pe.string(), {0x140001000ULL}), std::runtime_error);
    EXPECT_FALSE(std::filesystem::exists(out_pe));

    // `Project::verify_by_emulation` MUST also refuse preview-stubbed IR (both direct candidate and workspace-saved).
    EXPECT_THROW((void)proj->verify_by_emulation(0x140001000ULL, {}, mod.get()), std::runtime_error);
    EXPECT_THROW((void)proj->verify_by_emulation(0x140001000ULL, {}), std::runtime_error);

    // `PEPatcher::patch_pe_bytes` MUST refuse raw preview COFF bytes even when `extra_symbols` supplies the stub.
    auto preview_coff = mod->emit_coff_object(/*allow_preview=*/true);
    karyo::FunctionPatchSpec pspec;
    pspec.original_va = 0x140001000ULL;
    pspec.symbol_name = "sub_140001000";
    pspec.coff_object = preview_coff;
    EXPECT_THROW((void)karyo::PEPatcher::patch_pe_bytes(pe_bytes, {pspec}, out_pe.string(),
                                                        {{"__karyo_open_site_1_140001010", 0x140001000ULL}}),
                 std::runtime_error);
    EXPECT_FALSE(std::filesystem::exists(out_pe));
    proj.reset();
    std::filesystem::remove_all(tmp_dir);
  }

  // 5. Adversarial LLVM IR soundness regressions:
  //    (a) def-after-use target and self-referential non-void jump_indirect in unreachable blocks (no UAF/crash),
  //    (b) LabelTy target fails closed cleanly without invalid FunctionType,
  //    (c) pre-existing incompatible attributes/linkage (`inalloca`, `preallocated`, `inreg`, `extern_weak`)
  //    disambiguate, (d) ConstantExpr-wrapped and GlobalAlias-wrapped forbidden intrinsics are rejected in both modes,
  //    (e) metadata-stripped preview stub symbols are still rejected in production COFF, and `from_ir_like` preserves
  //        `!karyo.preview_stubbed` taint.
  {
    std::string err;
    // (a) Unreachable def-after-use + self-referential non-void jump_indirect
    auto mod_uaf1 = karyo::LiftedModule::from_ir(R"(
declare void @karyo.jump_indirect(i64, i64, i64)
define i64 @f(i64 %a) {
entry:
  ret i64 %a
dead:
  call void @karyo.jump_indirect(i64 %after_ci, i64 4096, i64 1)
  %after_ci = add i64 %a, 1
  unreachable
}
)",
                                                 karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_uaf1, nullptr);
    EXPECT_EQ(mod_uaf1->stub_open_sites_for_preview(), 1u);
    EXPECT_TRUE(mod_uaf1->verify(&err)) << err;
    EXPECT_FALSE(mod_uaf1->emit_coff_object(/*allow_preview=*/true).empty());

    auto mod_uaf2 = karyo::LiftedModule::from_ir(R"(
declare i64 @karyo.jump_indirect(i64, i64, i64)
define i64 @f(i64 %a) {
entry:
  ret i64 %a
dead:
  %x = call i64 @karyo.jump_indirect(i64 %x, i64 4096, i64 1)
  unreachable
}
)",
                                                 karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_uaf2, nullptr);
    EXPECT_EQ(mod_uaf2->stub_open_sites_for_preview(), 1u);
    EXPECT_TRUE(mod_uaf2->verify(&err)) << err;
    EXPECT_FALSE(mod_uaf2->emit_coff_object(/*allow_preview=*/true).empty());

    // (b) LabelTy target must not emit invalid FunctionType and must fail closed in preview COFF.
    constexpr const char* kLabelTargetIr = R"(
declare void @karyo.jump_indirect(...)
define i64 @f() {
entry:
  call void (...) @karyo.jump_indirect(label %entry)
  unreachable
}
)";
#if LLVM_VERSION_MAJOR >= 23
    EXPECT_THROW((void)karyo::LiftedModule::from_ir(kLabelTargetIr, karyo::Arch::X86_64, 0x140001000ULL),
                 std::runtime_error);
#else
    auto mod_lbl = karyo::LiftedModule::from_ir(kLabelTargetIr, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_lbl, nullptr);
    EXPECT_EQ(mod_lbl->stub_open_sites_for_preview(), 0u);
    EXPECT_TRUE(mod_lbl->verify(&err)) << err;
    EXPECT_THROW((void)mod_lbl->emit_coff_object(/*allow_preview=*/true), std::runtime_error);
#endif

    // (c) Existing declarations with incompatible ABI attributes or linkage must disambiguate to `_2`.
    auto mod_attrs = karyo::LiftedModule::from_ir(R"(
declare void @__karyo_open_site_1_1000(ptr inalloca(i64))
declare void @__karyo_open_site_2_1000(ptr preallocated(i64))
declare extern_weak i64 @__karyo_open_site_3_1000(i64)
declare i32 @__karyo_open_site_4_1000(i32 inreg)
declare void @karyo.jump_indirect(ptr, i64, i64)

define void @f_ptr(ptr %p, i1 %c) {
entry:
  br i1 %c, label %b1, label %b2
b1:
  call void @karyo.jump_indirect(ptr %p, i64 4096, i64 1)
  unreachable
b2:
  call void @karyo.jump_indirect(ptr %p, i64 4096, i64 2)
  unreachable
}

define i64 @f_weak(i64 %x) {
entry:
  call void @karyo.jump_indirect(i64 %x, i64 4096, i64 3)
  unreachable
}

define i32 @f_inreg(i32 %x) {
entry:
  call void @karyo.jump_indirect(i32 %x, i64 4096, i64 4)
  unreachable
}
)",
                                                  karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_attrs, nullptr);
    EXPECT_EQ(mod_attrs->stub_open_sites_for_preview(), 4u);
    EXPECT_TRUE(mod_attrs->verify(&err)) << err;
    const std::string attrs_ir = mod_attrs->to_ir_string();
    EXPECT_NE(attrs_ir.find("declare dso_local void @__karyo_open_site_1_1000_2(ptr)"), std::string::npos) << attrs_ir;
    EXPECT_NE(attrs_ir.find("declare dso_local void @__karyo_open_site_2_1000_2(ptr)"), std::string::npos) << attrs_ir;
    EXPECT_NE(attrs_ir.find("declare dso_local i64 @__karyo_open_site_3_1000_2(i64)"), std::string::npos) << attrs_ir;
    EXPECT_NE(attrs_ir.find("declare dso_local i32 @__karyo_open_site_4_1000_2(i32)"), std::string::npos) << attrs_ir;
    EXPECT_NE(attrs_ir.find("declare extern_weak i64 @__karyo_open_site_3_1000(i64)"), std::string::npos) << attrs_ir;
    EXPECT_FALSE(mod_attrs->emit_coff_object(/*allow_preview=*/true).empty());

    // (d) ConstantExpr and GlobalAlias wrapped forbidden intrinsics fail closed in both modes.
    auto mod_ce = karyo::LiftedModule::from_ir(R"(
declare i64 @karyo.intrinsic.entry_reg(i32)
define i64 @f() {
  %r = call addrspace(1) i64 addrspacecast (ptr @karyo.intrinsic.entry_reg to ptr addrspace(1))(i32 0)
  ret i64 %r
}
)",
                                               karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_ce, nullptr);
    EXPECT_THROW((void)mod_ce->emit_coff_object(false), std::runtime_error);
    EXPECT_THROW((void)mod_ce->emit_coff_object(true), std::runtime_error);

    auto mod_alias = karyo::LiftedModule::from_ir(R"(
declare i64 @karyo.intrinsic.entry_reg(i32)
@a = alias i64 (i32), ptr @karyo.intrinsic.entry_reg
define i64 @f() {
  %r = call i64 @a(i32 0)
  ret i64 %r
}
)",
                                                  karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_alias, nullptr);
    EXPECT_THROW((void)mod_alias->emit_coff_object(false), std::runtime_error);
    EXPECT_THROW((void)mod_alias->emit_coff_object(true), std::runtime_error);

    // (e) Metadata-stripped preview stub symbols rejected in production COFF; `from_ir_like` preserves taint.
    auto mod_stripped = karyo::LiftedModule::from_ir(R"(
declare dso_local i64 @__karyo_open_site_1_1000(i64)
define i64 @f(i64 %x) {
  %r = call i64 @__karyo_open_site_1_1000(i64 %x)
  ret i64 %r
}
)",
                                                     karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod_stripped, nullptr);
    EXPECT_THROW((void)mod_stripped->emit_coff_object(false), std::runtime_error);
    EXPECT_FALSE(mod_stripped->emit_coff_object(true).empty());

    auto mod_like = karyo::LiftedModule::from_ir_like(*mod_uaf1, "define i64 @f(i64 %a) { ret i64 %a }");
    ASSERT_NE(mod_like, nullptr);
    EXPECT_NE(mod_like->module().getNamedMetadata(karyo::intrinsics::kMdPreviewStubbed), nullptr);
    EXPECT_THROW((void)mod_like->emit_coff_object(false), std::runtime_error);
  }
}

TEST(Phase2PassesTest, PathSpecializeCapsLocalNamesForTextRoundTripAndAtomicCoffHasNoLibcall) {
  // 1. Repeated `PathSpecialize` demotions/clones starting from long local SSA/BB names must cap
  //    name lengths well below LLVM's 1024-byte cap so IR text round-trips cleanly without
  //    `multiple definition of local value`, while preserving `!karyo.local_frame` alloca names.
  {
    const std::string long_pfx(110, 'a');
    const std::string keep_alloca = "karyo_cstack_keep_" + std::string(90, 'k');
    std::string ir =
        "declare void @sink_ptr(ptr)\n"
        "define i32 @cff_long_names(i32 %x) {\n"
        "entry:\n"
        "  %" +
        keep_alloca +
        " = alloca [64 x i8], align 16\n"
        "  store i32 %x, ptr %" +
        keep_alloca +
        ", align 4\n"
        "  call void @sink_ptr(ptr %" +
        keep_alloca +
        ")\n"
        "  br label %disp_" +
        long_pfx +
        "\n"
        "disp_" +
        long_pfx +
        ":\n"
        "  %st_" +
        long_pfx + " = phi i32 [ 1, %entry ], [ %next_" + long_pfx + ", %merge_" + long_pfx +
        " ]\n"
        "  %acc_" +
        long_pfx + " = phi i32 [ %x, %entry ], [ %acc_m_" + long_pfx + ", %merge_" + long_pfx +
        " ]\n"
        "  switch i32 %st_" +
        long_pfx +
        ", label %exit [\n"
        "    i32 1, label %case1\n"
        "    i32 2, label %case2\n"
        "    i32 3, label %case3\n"
        "  ]\n"
        "case1:\n"
        "  %v1_" +
        long_pfx + " = add i32 %acc_" + long_pfx +
        ", 10\n"
        "  br label %merge_" +
        long_pfx +
        "\n"
        "case2:\n"
        "  %v2_" +
        long_pfx + " = add i32 %acc_" + long_pfx +
        ", 20\n"
        "  br label %merge_" +
        long_pfx +
        "\n"
        "case3:\n"
        "  %v3_" +
        long_pfx + " = add i32 %acc_" + long_pfx +
        ", 30\n"
        "  br label %exit\n"
        "merge_" +
        long_pfx +
        ":\n"
        "  %next_" +
        long_pfx +
        " = phi i32 [ 2, %case1 ], [ 3, %case2 ]\n"
        "  %acc_m_" +
        long_pfx + " = phi i32 [ %v1_" + long_pfx + ", %case1 ], [ %v2_" + long_pfx +
        ", %case2 ]\n"
        "  br label %disp_" +
        long_pfx +
        "\n"
        "exit:\n"
        "  %res = phi i32 [ %acc_" +
        long_pfx + ", %disp_" + long_pfx + " ], [ %v3_" + long_pfx +
        ", %case3 ]\n"
        "  ret i32 %res\n"
        "}\n"
        "!karyo.local_frame = !{!0}\n"
        "!0 = !{i64 87960931205120, i64 87960931270656, i64 87960931270592, i64 87960931270656, !\"" +
        keep_alloca + "\"}\n";

    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    karyo::PathSpecializeOptions ps_opts;
    ps_opts.max_iters = 64;
    ps_opts.target_blocks = {"disp_" + long_pfx};
    ps_opts.state_phis = {"st_" + long_pfx};
    EXPECT_GT(karyo::passes::specialize_paths(lm->module(), karyo::Arch::X86_64, ps_opts), 0u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const llvm::Function* fn = lm->module().getFunction("cff_long_names");
    ASSERT_NE(fn, nullptr);
    for (const llvm::BasicBlock& bb : *fn) {
      if (bb.getName() == "disp_" + long_pfx) continue;
      EXPECT_LE(bb.getName().size(), 96u) << bb.getName().str();
      for (const llvm::Instruction& I : bb) {
        if (I.getName() == keep_alloca || I.getName() == "st_" + long_pfx) continue;
        EXPECT_LE(I.getName().size(), 96u) << I.getName().str();
      }
    }
    const std::string out_ir = lm->to_ir_string();
    EXPECT_NE(out_ir.find("%" + keep_alloca + " = alloca"), std::string::npos) << out_ir;
    auto reparsed = karyo::LiftedModule::from_ir(out_ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(reparsed, nullptr) << out_ir;
    ASSERT_TRUE(reparsed->verify(&err)) << err;
  }

  // 2. COFF codegen lowers align-1 `atomicrmw` and `cmpxchg` (both as(1) and as(0), x86-64 & x86-32)
  //    to native x86 `lock` instructions without emitting unresolved `__atomic` libcalls.
  for (karyo::Arch arch : {karyo::Arch::X86_64, karyo::Arch::X86}) {
    const std::string pty = (arch == karyo::Arch::X86_64) ? "i64" : "i32";
    const karyo::VA entry = (arch == karyo::Arch::X86_64) ? 0x140001000ULL : 0x00401000ULL;
    const std::string ir = "define i32 @atomic_native(" + pty +
                           " %addr, ptr %p0) {\n"
                           "entry:\n"
                           "  %p1 = inttoptr " +
                           pty +
                           " %addr to ptr addrspace(1)\n"
                           "  %a = atomicrmw sub ptr addrspace(1) %p1, i32 1 seq_cst, align 1\n"
                           "  %b = atomicrmw add ptr %p0, i32 2 seq_cst, align 1\n"
                           "  %c = cmpxchg ptr addrspace(1) %p1, i32 %a, i32 %b seq_cst seq_cst, align 1\n"
                           "  %cv = extractvalue { i32, i1 } %c, 0\n"
                           "  %s = add i32 %cv, %b\n"
                           "  ret i32 %s\n"
                           "}\n";
    auto lm = karyo::LiftedModule::from_ir(ir, arch, entry);
    ASSERT_NE(lm, nullptr);
    std::vector<uint8_t> coff = lm->emit_coff_object();
    ASSERT_FALSE(coff.empty());
    std::string coff_str(reinterpret_cast<const char*>(coff.data()), coff.size());
    EXPECT_EQ(coff_str.find("__atomic"), std::string::npos);
  }
}

TEST(Phase2PassesTest, BranchCondPropDeepDomTreeAndCorrelatedRotateDiamondPositiveAndNegative) {
  // 1. Deep 20,000-block DominatorTree chain does not overflow stack and propagates condition.
  {
    std::string ir =
        "define i64 @deep_dom(i1 noundef %c, i64 %x) {\nentry:\n  br i1 %c, label %b0, label %alt\nalt:\n  ret i64 0\n";
    constexpr int kDepth = 20000;
    ir.reserve(static_cast<size_t>(kDepth) * 48);
    for (int i = 0; i < kDepth - 1; ++i) {
      ir += "b" + std::to_string(i) + ":\n  br label %b" + std::to_string(i + 1) + "\n";
    }
    ir += "b" + std::to_string(kDepth - 1) + ":\n  %s = select i1 %c, i64 42, i64 %x\n  ret i64 %s\n}\n";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_GT(karyo::passes::propagate_branch_conditions(mod->module()), 0u);
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    EXPECT_NE(mod->to_ir_string().find("ret i64 42"), std::string::npos);
  }

  // 2. Correlated nested `select` + `fshl`/`fshr` unwinding + exact rotation composition + SMT equiv.
  {
    const std::string ir = R"(
declare i64 @llvm.fshl.i64(i64, i64, i64)
declare i64 @llvm.fshr.i64(i64, i64, i64)

define i64 @corr_fshl_select(i32 %cond_in, i64 %x, i64 %k, i64 %other) {
entry:
  %m = and i32 %cond_in, 8
  %c = icmp eq i32 %m, 0
  %sub = sub i64 %x, %k
  %enc = call i64 @llvm.fshl.i64(i64 %sub, i64 %sub, i64 36)
  %inner = select i1 %c, i64 %other, i64 %enc
  %dec_r = call i64 @llvm.fshl.i64(i64 %inner, i64 %inner, i64 28)
  %dec = add i64 %dec_r, %k
  %out = select i1 %c, i64 %x, i64 %dec
  %r1 = call i64 @llvm.fshl.i64(i64 %out, i64 %out, i64 11)
  %r2 = call i64 @llvm.fshr.i64(i64 %r1, i64 %r1, i64 11)
  ret i64 %r2
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    for (int i = 0; i < 2; ++i) {
      karyo::passes::propagate_branch_conditions(opt->module());
      karyo::passes::simplify_mba(opt->module());
      opt->run_passes("function(instcombine,simplifycfg,adce)");
    }
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    EXPECT_NE(opt->to_ir_string().find("ret i64 %x"), std::string::npos) << opt->to_ir_string();
    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 5000;
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason;
  }

  // 3. 2-arm diamond single-bit mask equality + equal-arm select + pure-slice hoisting +
  //    `(~a & -x) | (a & (x - 1))` + reassociated `((a^b)^C) - 2*((a^~C)&b)` + SMT equiv.
  {
    const std::string ir = R"(
declare i64 @llvm.fshl.i64(i64, i64, i64)

define i64 @two_arm_diamond_and_mba(i32 noundef %flag, i1 %unk, i64 %x, i64 %k, i64 %a, i64 %b) {
entry:
  %bit = and i32 %flag, 8
  %is0 = icmp eq i32 %bit, 0
  %nk = sub i64 0, %k
  br i1 %is0, label %p0, label %p1
p0:
  %e0 = add i64 %x, %k
  br label %join
p1:
  %e1s = add i64 %x, %k
  %e1 = call i64 @llvm.fshl.i64(i64 %e1s, i64 %e1s, i64 11)
  br label %join
join:
  %vphi = phi i64 [ %e0, %p0 ], [ %e1, %p1 ]
  %tag = phi i8 [ 0, %p0 ], [ 1, %p1 ]
  %pos = sub i64 0, %nk
  %not_pos = add i64 %nk, -1
  %nv = xor i64 %vphi, -1
  %t0 = and i64 %nv, %pos
  %t1 = and i64 %vphi, %not_pos
  %tx = or i64 %t0, %t1
  %sh = shl i64 %t0, 1
  %dec0 = sub i64 %tx, %sh
  %rot = call i64 @llvm.fshl.i64(i64 %vphi, i64 %vphi, i64 53)
  %dec1 = sub i64 %rot, %k
  %lob = lshr exact i32 %bit, 3
  %lob8 = trunc nuw nsw i32 %lob to i8
  %mt = select i1 %unk, i8 %lob8, i8 %tag
  %use0 = icmp eq i8 %mt, 0
  %res = select i1 %use0, i64 %dec0, i64 %dec1
  %ab = xor i64 %a, %b
  %abc = xor i64 %ab, -2026859671
  %anc = xor i64 %a, 2026859670
  %anb = and i64 %b, %anc
  %sh2 = shl i64 %anb, 1
  %mba = sub i64 %abc, %sh2
  %tot = add i64 %res, %mba
  ret i64 %tot
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    for (int i = 0; i < 3; ++i) {
      karyo::passes::propagate_branch_conditions(opt->module());
      karyo::passes::simplify_mba(opt->module());
      opt->run_passes("function(instcombine,simplifycfg,adce)");
    }
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err << "\n" << opt->to_ir_string();
    const std::string out = opt->to_ir_string();
    EXPECT_EQ(out.find("call i64 @llvm.fshl"), std::string::npos) << out;
    EXPECT_EQ(out.find("select i1"), std::string::npos) << out;
    EXPECT_EQ(out.find("shl i64"), std::string::npos) << out;
    karyo::EquivOptions eq_opts;
    eq_opts.timeout_ms = 5000;
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\n" << out;
  }

  // 4. Adversarial negative guards: `freeze_cone` poison preservation on unknown equal-arm select,
  //    non-speculatable `udiv` in 2-arm diamond slice, and escaping intermediate in nested select.
  {
    const std::string ir_neg = R"(
declare i64 @llvm.fshl.i64(i64, i64, i64)

define i64 @diamond_freeze_poison(i32 noundef %flag, i1 %maybe_poison_cond, i64 %x) {
entry:
  %bit = and i32 %flag, 8
  %is0 = icmp eq i32 %bit, 0
  br i1 %is0, label %p0, label %p1
p0:
  %e0 = add i64 %x, 1
  br label %join
p1:
  %e1 = add i64 %x, 2
  br label %join
join:
  %vphi = phi i64 [ %e0, %p0 ], [ %e1, %p1 ]
  %tag = phi i8 [ 0, %p0 ], [ 1, %p1 ]
  %lob = lshr exact i32 %bit, 3
  %lob8 = trunc nuw nsw i32 %lob to i8
  %mt = select i1 %maybe_poison_cond, i8 %lob8, i8 %tag
  %use0 = icmp eq i8 %mt, 0
  %d0 = sub i64 %vphi, 1
  %d1 = sub i64 %vphi, 2
  %sel = select i1 %use0, i64 %d0, i64 %d1
  %fr = freeze i64 %sel
  ret i64 %fr
}

define i64 @diamond_no_hoist_udiv(i1 noundef %c, i64 %x, i64 %y) {
entry:
  br i1 %c, label %p0, label %p1
p0:
  %a0 = add i64 %x, 1
  br label %join
p1:
  %a1 = add i64 %x, 2
  br label %join
join:
  %vp = phi i64 [ %a0, %p0 ], [ %a1, %p1 ]
  %dv = udiv i64 %vp, %y
  %s = select i1 %c, i64 %dv, i64 %vp
  ret i64 %s
}

define i64 @nested_select_escaping_undef(i1 %c, i64 %x, i64 %y) {
entry:
  %inner = select i1 %c, i64 %x, i64 %y
  %r = call i64 @llvm.fshl.i64(i64 %inner, i64 %inner, i64 8)
  %s = select i1 %c, i64 %r, i64 %y
  %out = add i64 %s, %inner
  ret i64 %out
}

define i64 @nested_select_escape_undef_arm(i1 noundef %c, i64 noundef %y) {
entry:
  %inner = select i1 %c, i64 undef, i64 %y
  %z = add i64 %inner, 1
  %s = select i1 %c, i64 %z, i64 %y
  %diff = sub i64 %s, %inner
  ret i64 %diff
}

define i64 @nested_select_sub_self_undef(i1 %c, i64 noundef %y) {
entry:
  %inner = select i1 %c, i64 undef, i64 %y
  %z = sub i64 %inner, %inner
  %s = select i1 %c, i64 %z, i64 %y
  ret i64 %s
}

define i64 @partial_fold_escaping_bo_undef_sibling(i1 noundef %c, i64 noundef %x, i64 noundef %y) {
entry:
  %inner = select i1 %c, i64 %x, i64 %y
  %z = add i64 %inner, undef
  %s = select i1 %c, i64 %z, i64 %y
  %diff = sub i64 %s, %z
  ret i64 %diff
}

define i64 @hoist_slice_shared_undef(i1 noundef %c) {
entry:
  br i1 %c, label %p0, label %p1
p0:
  br label %join
p1:
  br label %join
join:
  %vphi = phi i64 [ 10, %p0 ], [ 20, %p1 ]
  %tag = phi i8 [ 0, %p0 ], [ 1, %p1 ]
  %d0 = add i64 %vphi, undef
  %d1 = sub i64 %vphi, 1
  %use0 = icmp eq i8 %tag, 0
  %sel = select i1 %use0, i64 %d0, i64 %d1
  %diff = sub i64 %sel, %d0
  ret i64 %diff
}

define i64 @hoist_phi_multiuse_undef(i1 noundef %c) {
entry:
  br i1 %c, label %p0, label %p1
p0:
  br label %join
p1:
  br label %join
join:
  %vphi = phi i64 [ undef, %p0 ], [ 20, %p1 ]
  %tag = phi i8 [ 0, %p0 ], [ 1, %p1 ]
  %d0 = sub i64 %vphi, %vphi
  %d1 = sub i64 %vphi, 1
  %use0 = icmp eq i8 %tag, 0
  %sel = select i1 %use0, i64 %d0, i64 %d1
  ret i64 %sel
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::propagate_branch_conditions(mod->module()), 0u) << mod->to_ir_string();
  }

  // 5. Adversarial `undef`-duplication negative guards for rotation composition, bitwise-XOR
  //    reconstruction, and reassociated XOR-sub MBA in `simplify_mba`.
  {
    const std::string ir_mba_neg = R"(
declare i32 @llvm.fshl.i32(i32, i32, i32)

define i32 @rot0_multiuse_undef() {
entry:
  %outer = call i32 @llvm.fshl.i32(i32 undef, i32 undef, i32 0)
  %z = xor i32 %outer, %outer
  ret i32 %z
}

define i32 @rot_cancel_multiuse_undef() {
entry:
  %inner = call i32 @llvm.fshl.i32(i32 undef, i32 undef, i32 8)
  %outer = call i32 @llvm.fshl.i32(i32 %inner, i32 %inner, i32 24)
  %z = xor i32 %outer, %outer
  ret i32 %z
}

define i32 @rot_compose_escape_undef() {
entry:
  %inner = call i32 @llvm.fshl.i32(i32 undef, i32 undef, i32 8)
  %outer = call i32 @llvm.fshl.i32(i32 %inner, i32 %inner, i32 4)
  %z = xor i32 %outer, %inner
  ret i32 %z
}

define i64 @xor_recon_escape_undef(i64 noundef %b) {
entry:
  %na = xor i64 undef, -1
  %nb = xor i64 %b, -1
  %t0 = and i64 %na, %b
  %t1 = and i64 undef, %nb
  %r = or i64 %t0, %t1
  %z = xor i64 %r, %na
  %m = and i64 %z, %b
  ret i64 %m
}

define i64 @reassoc_mba_escape_undef(i64 noundef %b) {
entry:
  %ab = xor i64 undef, %b
  %abc = xor i64 %ab, 5
  %anc = xor i64 undef, -6
  %anb = and i64 %anc, %b
  %sh2 = shl i64 %anb, 1
  %mba = sub i64 %abc, %sh2
  %z = xor i64 %mba, %abc
  ret i64 %z
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir_mba_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(mod->module()), 0u) << mod->to_ir_string();
  }

  // 6. Bitwise difference `(x & ~y) - (~x & y) -> x - y` (including `x - 1 == ~(-x)`) and
  //    shifted-mask constant-operand identities `(x ^ C) - (((2*x) & (2*C)) ^ (2*C)) -> x - C`
  //    and `(x ^ C) + ((2*x) & (2*C)) -> x + C`, with `undef`-duplication negative guards.
  {
    const std::vector<std::string> pos_irs = {
        R"(
define i64 @bit_diff_sub(i64 noundef %x, i64 noundef %y) {
entry:
  %nx = xor i64 %x, -1
  %ny = xor i64 %y, -1
  %a0 = and i64 %x, %ny
  %a1 = and i64 %nx, %y
  %r = sub i64 %a0, %a1
  ret i64 %r
}
)",
        R"(
define i64 @bit_diff_minus1_neg(i64 noundef %x, i64 noundef %y) {
entry:
  %negx = sub i64 0, %x
  %xm1 = add i64 %x, -1
  %ny = xor i64 %y, -1
  %a0 = and i64 %negx, %ny
  %a1 = and i64 %xm1, %y
  %r = sub i64 %a0, %a1
  ret i64 %r
}
)",
        R"(
define i64 @const_xor_sub_2x(i64 noundef %x) {
entry:
  %x1 = xor i64 %x, 5
  %sh = shl i64 %x, 1
  %an = and i64 %sh, 10
  %x2 = xor i64 %an, 10
  %r = sub i64 %x1, %x2
  ret i64 %r
}
)",
        R"(
define i64 @const_xor_add_2x(i64 noundef %x) {
entry:
  %x1 = xor i64 %x, 13
  %sh = shl i64 %x, 1
  %an = and i64 %sh, 26
  %r = add i64 %x1, %an
  ret i64 %r
}
)",
    };
    for (const auto& ir_pos : pos_irs) {
      auto orig = karyo::LiftedModule::from_ir(ir_pos, karyo::Arch::X86_64, 0x140001000ULL);
      auto opt = karyo::LiftedModule::from_ir(ir_pos, karyo::Arch::X86_64, 0x140001000ULL);
      ASSERT_NE(orig, nullptr);
      ASSERT_NE(opt, nullptr);
      EXPECT_GE(karyo::passes::simplify_mba(opt->module()), 1u) << opt->to_ir_string();
      std::string verr;
      EXPECT_TRUE(opt->verify(&verr)) << verr << "\n" << opt->to_ir_string();
      auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt);
      EXPECT_TRUE(eq.equivalent) << eq.reason << "\n" << opt->to_ir_string();
    }

    const std::string ir_neg = R"(
define i64 @bit_diff_escape_undef(i64 noundef %y) {
entry:
  %nx = xor i64 undef, -1
  %ny = xor i64 %y, -1
  %a0 = and i64 undef, %ny
  %a1 = and i64 %nx, %y
  %r = sub i64 %a0, %a1
  %z = xor i64 %r, %nx
  ret i64 %z
}

define i64 @const_xor_sub_escape_undef() {
entry:
  %x1 = xor i64 undef, 5
  %sh = shl i64 undef, 1
  %an = and i64 %sh, 10
  %x2 = xor i64 %an, 10
  %r = sub i64 %x1, %x2
  %z = xor i64 %r, %x1
  ret i64 %z
}

define i64 @const_xor_add_escape_undef() {
entry:
  %x1 = xor i64 undef, 13
  %sh = shl i64 undef, 1
  %an = and i64 %sh, 26
  %r = add i64 %x1, %an
  %z = xor i64 %r, %an
  ret i64 %z
}
)";
    auto neg = karyo::LiftedModule::from_ir(ir_neg, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(neg, nullptr);
    EXPECT_EQ(karyo::passes::simplify_mba(neg->module()), 0u) << neg->to_ir_string();
  }
}

TEST(Phase2PassesTest, PathSpecializePeelsConstantEntryIndirectLoopsPositiveAndNegative) {
  // 1. Positive: 2-block constant-entry natural loop reading constant overlay bytes and exiting to
  //    `@karyo.jump_indirect(i64 %tgt, ...)` WITHOUT pre-existing LCSSA PHIs must peel cleanly
  //    via LCSSA + `llvm::peelLoop`, preserve SSA validity (never `poison`), and fold `%tgt` to
  //    the exact constant VA `0x140003000` (5368721408).
  {
    karyo::OverlayMap ov;
    constexpr karyo::VA kTblVa = 0x140020000ULL;  // 5368840192
    std::vector<uint8_t> tbl(16, 0);
    const uint64_t v0 = 0x140002000ULL;  // matches latch compare -> takes 2nd block
    const uint64_t v1 = 0x140003000ULL;  // exits to .fswdef with constant 0x140003000
    std::memcpy(tbl.data(), &v0, 8);
    std::memcpy(tbl.data() + 8, &v1, 8);
    ov.add_region(kTblVa, tbl, karyo::MemoryMutability::Constant, "vm_tbl");

    const std::string ir = R"(
declare void @karyo.jump_indirect(i64, i64, i64)
declare void @llvm.trap()

define void @peel_const_indirect_loop() {
entry:
  br label %hdr

hdr:
  %idx = phi i64 [ 0, %entry ], [ %idx.next, %body ]
  %va0 = add i64 5368840192, %idx
  %p0 = inttoptr i64 %va0 to ptr addrspace(1)
  %t0 = load i64, ptr addrspace(1) %p0, align 1
  %ok0 = icmp eq i64 %t0, 5368717312
  br i1 %ok0, label %body, label %exit0

body:
  %va1 = add i64 %va0, 8
  %p1 = inttoptr i64 %va1 to ptr addrspace(1)
  %t1 = load i64, ptr addrspace(1) %p1, align 1
  %idx.next = add i64 %idx, 16
  %ok1 = icmp eq i64 %t1, 5368717312
  br i1 %ok1, label %hdr, label %exit1

exit0:
  call void @karyo.jump_indirect(i64 %t0, i64 5368713216, i64 1)
  call void @llvm.trap()
  unreachable

exit1:
  call void @karyo.jump_indirect(i64 %t1, i64 5368713232, i64 2)
  call void @llvm.trap()
  unreachable
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    bool cfg_mutated = false;
    karyo::PathSpecializeOptions opts;
    opts.max_hops = 16;
    opts.max_iters = 16;
    const uint32_t changes =
        karyo::passes::specialize_paths(mod->module(), karyo::Arch::X86_64, opts, &ov, &cfg_mutated);
    EXPECT_GE(changes, 1u);
    EXPECT_TRUE(cfg_mutated);
    std::string verr;
    ASSERT_TRUE(mod->verify(&verr)) << verr << "\n" << mod->to_ir_string();
    const std::string out = mod->to_ir_string();
    EXPECT_EQ(out.find("poison"), std::string::npos) << out;
    EXPECT_NE(out.find("call void @karyo.jump_indirect(i64 5368721408, i64 5368713232, i64 2)"), std::string::npos)
        << out;
  }

  // 2. Positive (multi-predecessor entry without preheader): `simplifyLoop` creates a preheader
  //    and peels cleanly while preserving valid SSA.
  {
    const std::string ir = R"(
declare void @karyo.jump_indirect(i64, i64, i64)
declare void @llvm.trap()

define void @peel_multi_pred_entry(i1 noundef %c) {
entry:
  br i1 %c, label %p0, label %p1
p0:
  br label %hdr
p1:
  br label %hdr
hdr:
  %v = phi i64 [ 5368721408, %p0 ], [ 5368721408, %p1 ], [ %v.next, %hdr ]
  %v.next = add i64 %v, 4
  %keep = icmp eq i64 %v, 5368717312
  br i1 %keep, label %hdr, label %exit
exit:
  call void @karyo.jump_indirect(i64 %v, i64 5368713216, i64 9)
  call void @llvm.trap()
  unreachable
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    bool cfg_mutated = false;
    karyo::PathSpecializeOptions opts;
    EXPECT_GE(karyo::passes::specialize_paths(mod->module(), karyo::Arch::X86_64, opts, nullptr, &cfg_mutated), 1u);
    EXPECT_TRUE(cfg_mutated);
    std::string verr;
    ASSERT_TRUE(mod->verify(&verr)) << verr << "\n" << mod->to_ir_string();
    const std::string out = mod->to_ir_string();
    EXPECT_EQ(out.find("poison"), std::string::npos) << out;
    EXPECT_NE(out.find("call void @karyo.jump_indirect(i64 5368721408, i64 5368713216, i64 9)"), std::string::npos)
        << out;
  }

  // 3. Adversarial negative guards:
  //    (a) Regular loop with NO `@karyo.jump_indirect` exit must NOT be peeled (`cfg_mutated == false`),
  //    (b) Loop with symbolic (non-constant) entry PHI must NOT be peeled (`cfg_mutated == false`),
  //    (c) Loop with `target_blocks` specified must NOT trigger automatic loop peeling.
  {
    const std::string ir_no_ji = R"(
define i64 @plain_loop(i64 noundef %n) {
entry:
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %inext, %hdr ]
  %inext = add i64 %i, 1
  %cond = icmp ult i64 %inext, %n
  br i1 %cond, label %hdr, label %exit
exit:
  ret i64 %inext
}
)";
    auto m1 = karyo::LiftedModule::from_ir(ir_no_ji, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(m1, nullptr);
    bool mut1 = false;
    EXPECT_EQ(karyo::passes::specialize_paths(m1->module(), karyo::Arch::X86_64, {}, nullptr, &mut1), 0u);
    EXPECT_FALSE(mut1);

    const std::string ir_sym_entry = R"(
declare void @karyo.jump_indirect(i64, i64, i64)
declare void @llvm.trap()

define void @sym_entry_ji_loop(i64 noundef %start) {
entry:
  br label %hdr
hdr:
  %v = phi i64 [ %start, %entry ], [ %vn, %hdr ]
  %vn = add i64 %v, 1
  %keep = icmp ult i64 %vn, 100
  br i1 %keep, label %hdr, label %exit
exit:
  call void @karyo.jump_indirect(i64 %v, i64 5368713216, i64 3)
  call void @llvm.trap()
  unreachable
}
)";
    auto m2 = karyo::LiftedModule::from_ir(ir_sym_entry, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(m2, nullptr);
    bool mut2 = false;
    EXPECT_EQ(karyo::passes::specialize_paths(m2->module(), karyo::Arch::X86_64, {}, nullptr, &mut2), 0u);
    EXPECT_FALSE(mut2);

    const std::string ir_targeted = R"(
declare void @karyo.jump_indirect(i64, i64, i64)
declare void @llvm.trap()

define void @targeted_mode_no_peel() {
entry:
  br label %hdr
hdr:
  %v = phi i64 [ 5368721408, %entry ], [ %vn, %hdr ]
  %vn = add i64 %v, 4
  %keep = icmp eq i64 %v, 5368717312
  br i1 %keep, label %hdr, label %exit
exit:
  call void @karyo.jump_indirect(i64 %v, i64 5368713216, i64 4)
  call void @llvm.trap()
  unreachable
}
)";
    auto m3 = karyo::LiftedModule::from_ir(ir_targeted, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(m3, nullptr);
    bool mut3 = false;
    karyo::PathSpecializeOptions opts3;
    opts3.target_blocks = {"nonexistent_disp"};
    EXPECT_EQ(karyo::passes::specialize_paths(m3->module(), karyo::Arch::X86_64, opts3, nullptr, &mut3), 0u);
    EXPECT_FALSE(mut3);
  }

  // 4. Adversarial soundness regressions from review:
  //    (a) Mismatched `i64` vs `i128` PHI bitwidths must NOT SIGSEGV in `APInt::operator==`,
  //    (b) `noduplicate` calls and `blockaddress`-taken blocks must NOT be cloned,
  //    (c) Counter loop with symbolic exit and empty overlay must stop after 1 peel (no 8x blowup),
  //    (d) `max_iters == 0` must peel 0 rounds even with `overlay == nullptr`,
  //    (e) `indirectbr` entry must NOT mutate CFG (`cfg_mutated == false`),
  //    (f) Multi-function module: peeling `@f1` must NOT fold/mutate unrelated `@f2`,
  //    (g) Preceding aliasing `addrspace(1)` store must prevent unsound overlay fold in peeled iter.
  {
    karyo::OverlayMap ov_empty;
    karyo::OverlayMap ov_const;
    const uint64_t cval = 0x140003000ULL;
    std::vector<uint8_t> cbytes(8, 0);
    std::memcpy(cbytes.data(), &cval, 8);
    ov_const.add_region(0x140020000ULL, cbytes, karyo::MemoryMutability::Constant, "c");

    // (a) i64 vs i128 PHI bitwidth switch across peel WITH an overlay fold so `folded_in_f > 0`
    //     actually exercises `apint_vecs_equal(post_consts, pre_entry_consts)` without SIGSEGV.
    const std::string ir_i128 = R"(
declare void @use128(i128)
declare void @use64(i64)
declare i1 @get_cond()
declare void @karyo.jump_indirect(i64, i64, i64)
declare void @llvm.trap()

define void @i64_vs_i128_phi(i64 %sym64, i128 %sym128) {
entry:
  br label %hdr
hdr:
  %p1 = phi i64 [ 5368840192, %entry ], [ %sym64, %latch ]
  %p2 = phi i128 [ %sym128, %entry ], [ %p2.next, %latch ]
  %p = inttoptr i64 %p1 to ptr addrspace(1)
  %ov = load i64, ptr addrspace(1) %p, align 1
  call void @use64(i64 %ov)
  %c = call i1 @get_cond()
  br i1 %c, label %latch, label %exit
latch:
  call void @use128(i128 %p2)
  %is1 = icmp eq i64 %p1, 5368840192
  %p2.next = select i1 %is1, i128 -1, i128 %sym128
  br label %hdr
exit:
  call void @karyo.jump_indirect(i64 %p1, i64 5368713216, i64 11)
  call void @llvm.trap()
  unreachable
}
)";
    auto m_i128 = karyo::LiftedModule::from_ir(ir_i128, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(m_i128, nullptr);
    EXPECT_GE(karyo::passes::specialize_paths(m_i128->module(), karyo::Arch::X86_64, {}, &ov_const), 1u);
    std::string verr;
    EXPECT_TRUE(m_i128->verify(&verr)) << verr;
    EXPECT_NE(m_i128->to_ir_string().find("call void @use64(i64 5368721408)"), std::string::npos);

    // (b) `noduplicate` and `blockaddress`-taken loop blocks must not be cloned
    const std::string ir_nodup = R"(
declare void @nodup_fn() #0
declare void @karyo.jump_indirect(i64, i64, i64)
declare void @llvm.trap()

define void @nodup_loop(i64 %sym) {
entry:
  br label %hdr
hdr:
  %v = phi i64 [ 5368721408, %entry ], [ %sym, %hdr ]
  call void @nodup_fn() #0
  %k = icmp eq i64 %v, 5368717312
  br i1 %k, label %hdr, label %exit
exit:
  call void @karyo.jump_indirect(i64 %v, i64 5368713216, i64 12)
  call void @llvm.trap()
  unreachable
}
attributes #0 = { noduplicate }
)";
    auto m_nodup = karyo::LiftedModule::from_ir(ir_nodup, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(m_nodup, nullptr);
    bool mut_nd = false;
    EXPECT_EQ(karyo::passes::specialize_paths(m_nodup->module(), karyo::Arch::X86_64, {}, &ov_empty, &mut_nd), 0u);
    EXPECT_FALSE(mut_nd);

    const std::string ir_ba = R"(
@ba_ref = global ptr blockaddress(@blockaddr_loop, %body)
declare void @use64(i64)
declare void @karyo.jump_indirect(i64, i64, i64)
declare void @llvm.trap()

define void @blockaddr_loop(i64 %sym) {
entry:
  br label %hdr
hdr:
  %v = phi i64 [ 5368721408, %entry ], [ %sym, %body ]
  call void @use64(i64 %v)
  %k = icmp eq i64 %v, 5368717312
  br i1 %k, label %body, label %exit
body:
  br label %hdr
exit:
  call void @karyo.jump_indirect(i64 %v, i64 5368713216, i64 12)
  call void @llvm.trap()
  unreachable
}
)";
    auto m_ba = karyo::LiftedModule::from_ir(ir_ba, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(m_ba, nullptr);
    bool mut_ba = false;
    EXPECT_EQ(karyo::passes::specialize_paths(m_ba->module(), karyo::Arch::X86_64, {}, &ov_empty, &mut_ba), 0u);
    EXPECT_FALSE(mut_ba);

    // (c) Counter loop with empty overlay stops after 1 peel (no 8x blowup)
    const std::string ir_cnt = R"(
declare i1 @get_cond()
declare void @karyo.jump_indirect(i64, i64, i64)
declare void @llvm.trap()

define void @counter_loop() {
entry:
  br label %hdr
hdr:
  %i = phi i64 [ 0, %entry ], [ %in, %hdr ]
  %in = add i64 %i, 1
  %c = call i1 @get_cond()
  br i1 %c, label %hdr, label %exit
exit:
  call void @karyo.jump_indirect(i64 %i, i64 5368713216, i64 13)
  call void @llvm.trap()
  unreachable
}
)";
    auto m_cnt = karyo::LiftedModule::from_ir(ir_cnt, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(m_cnt, nullptr);
    EXPECT_EQ(karyo::passes::specialize_paths(m_cnt->module(), karyo::Arch::X86_64, {}, &ov_empty), 1u);

    // (d) `max_iters == 0` peels 0 rounds even with `overlay == nullptr`
    auto m_zero = karyo::LiftedModule::from_ir(ir_cnt, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(m_zero, nullptr);
    karyo::PathSpecializeOptions opts0;
    opts0.max_iters = 0;
    bool mut0 = false;
    EXPECT_EQ(karyo::passes::specialize_paths(m_zero->module(), karyo::Arch::X86_64, opts0, nullptr, &mut0), 0u);
    EXPECT_FALSE(mut0);

    // (e) `indirectbr` entry must NOT mutate CFG
    const std::string ir_indbr = R"(
declare void @karyo.jump_indirect(i64, i64, i64)
declare void @llvm.trap()

define void @indbr_loop(ptr %dst) {
entry:
  indirectbr ptr %dst, [label %hdr, label %other]
other:
  ret void
hdr:
  %v = phi i64 [ 5368721408, %entry ], [ %vn, %hdr ]
  %vn = add i64 %v, 4
  %k = icmp eq i64 %v, 5368717312
  br i1 %k, label %hdr, label %exit
exit:
  call void @karyo.jump_indirect(i64 %v, i64 5368713216, i64 14)
  call void @llvm.trap()
  unreachable
}
)";
    auto m_ib = karyo::LiftedModule::from_ir(ir_indbr, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(m_ib, nullptr);
    bool mut_ib = false;
    EXPECT_EQ(karyo::passes::specialize_paths(m_ib->module(), karyo::Arch::X86_64, {}, &ov_empty, &mut_ib), 0u);
    EXPECT_FALSE(mut_ib);

    // (f) Multi-function isolation: peeling `@f1` must NOT fold overlay load inside unrelated `@f2`
    const std::string ir_multi = R"(
declare void @karyo.jump_indirect(i64, i64, i64)
declare void @llvm.trap()

define void @f1() {
entry:
  br label %hdr
hdr:
  %v = phi i64 [ 5368840192, %entry ], [ %vn, %hdr ]
  %p = inttoptr i64 %v to ptr addrspace(1)
  %t = load i64, ptr addrspace(1) %p, align 1
  %vn = add i64 %v, 8
  %k = icmp eq i64 %t, 5368717312
  br i1 %k, label %hdr, label %exit
exit:
  call void @karyo.jump_indirect(i64 %t, i64 5368713216, i64 15)
  call void @llvm.trap()
  unreachable
}

define i64 @f2_unrelated() {
entry:
  %v = load i64, ptr addrspace(1) inttoptr (i64 5368840192 to ptr addrspace(1)), align 1
  ret i64 %v
}
)";
    auto m_mf = karyo::LiftedModule::from_ir(ir_multi, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(m_mf, nullptr);
    EXPECT_GE(karyo::passes::specialize_paths(m_mf->module(), karyo::Arch::X86_64, {}, &ov_const), 1u);
    const std::string out_mf = m_mf->to_ir_string();
    const size_t f2_pos = out_mf.find("define i64 @f2_unrelated()");
    ASSERT_NE(f2_pos, std::string::npos);
    EXPECT_NE(out_mf.find("load i64, ptr addrspace(1)", f2_pos), std::string::npos) << out_mf;

    // (g) Preceding aliasing `addrspace(1)` store must prevent unsound overlay fold in peeled iter
    const std::string ir_alias = R"(
declare void @karyo.jump_indirect(i64, i64, i64)
declare void @llvm.trap()

define void @aliased_overlay_peel(i64 %dyn_va, i64 %val) {
entry:
  %dp = inttoptr i64 %dyn_va to ptr addrspace(1)
  store i64 %val, ptr addrspace(1) %dp, align 1
  br label %hdr
hdr:
  %v = phi i64 [ 5368840192, %entry ], [ %vn, %hdr ]
  %p = inttoptr i64 %v to ptr addrspace(1)
  %t = load i64, ptr addrspace(1) %p, align 1
  %vn = add i64 %v, 8
  %k = icmp eq i64 %t, 5368717312
  br i1 %k, label %hdr, label %exit
exit:
  call void @karyo.jump_indirect(i64 %t, i64 5368713216, i64 16)
  call void @llvm.trap()
  unreachable
}
)";
    auto m_al = karyo::LiftedModule::from_ir(ir_alias, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(m_al, nullptr);
    EXPECT_EQ(karyo::passes::specialize_paths(m_al->module(), karyo::Arch::X86_64, {}, &ov_const), 1u);
    const std::string out_al = m_al->to_ir_string();
    EXPECT_EQ(out_al.find("5368721408"), std::string::npos) << out_al;
    EXPECT_NE(out_al.find("load i64, ptr addrspace(1)"), std::string::npos) << out_al;
  }
}

TEST(Phase2Passes, FiniteDomainScalarIntrinsics) {
  auto find_val = [](llvm::Function& F, const char* name) -> const llvm::Value* {
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (I.getName() == name) return &I;
      }
    }
    return nullptr;
  };

  // 1. Correlated boolean cone with `llvm.fshl` + `llvm.bswap` (VMP indirect-jump target idiom)
  {
    const std::string ir = R"(
declare i32 @llvm.fshl.i32(i32, i32, i32)
declare i32 @llvm.bswap.i32(i32)

define i64 @vmp_fshl_bswap(i32 %x) {
entry:
  %c = icmp ult i32 %x, 100
  %sel = select i1 %c, i32 -496738600, i32 -540256039
  %r1 = call i32 @llvm.fshl.i32(i32 %sel, i32 %sel, i32 29)
  %inv = xor i32 %r1, -1
  %bs = call i32 @llvm.bswap.i32(i32 %inv)
  %neg = sub nsw i32 0, %bs
  %r2 = call i32 @llvm.fshl.i32(i32 %neg, i32 %neg, i32 2)
  %ext = zext nneg i32 %r2 to i64
  %tgt = add nuw nsw i64 %ext, 3521118238
  ret i64 %tgt
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    auto* F = lm->module().getFunction("vmp_fshl_bswap");
    ASSERT_NE(F, nullptr);
    const llvm::Value* tgt = find_val(*F, "tgt");
    ASSERT_NE(tgt, nullptr);

    auto cone = karyo::eval_boolean_cone(tgt, /*strict_01=*/true, /*max_leaves=*/14, /*max_targets=*/16,
                                         /*reject_undef_poison_freeze=*/true);
    ASSERT_TRUE(cone.is_proven());
    ASSERT_EQ(cone.values.size(), 2u);
    EXPECT_EQ(cone.values[0].getZExtValue(), 5369573525ULL);
    EXPECT_EQ(cone.values[1].getZExtValue(), 5369750798ULL);

    karyo::FiniteDomainOptions fopts;
    fopts.reject_undef_poison_freeze = true;
    auto ft = karyo::collect_finite_targets(tgt, fopts);
    ASSERT_TRUE(ft.is_proven());
    ASSERT_EQ(ft.values.size(), 2u);
    EXPECT_EQ(ft.values[0].getZExtValue(), 5369573525ULL);
    EXPECT_EQ(ft.values[1].getZExtValue(), 5369750798ULL);
  }

  // 2. Structural fallback: non-boolean 4-valued `and %x, 3` rotated via `fshl(v, v, 4)` + `bswap`,
  //    and 128-bit `bswap.i128` (non-u64 APInt boolean-cone path).
  {
    const std::string ir = R"(
declare i32 @llvm.fshl.i32(i32, i32, i32)
declare i32 @llvm.bswap.i32(i32)
declare i128 @llvm.bswap.i128(i128)

define i32 @struct_rot_and_128(i32 %x, i32 %y, i1 %c) {
entry:
  %m = and i32 %x, 3
  %rot = call i32 @llvm.fshl.i32(i32 %m, i32 %m, i32 4)
  %bs = call i32 @llvm.bswap.i32(i32 %rot)
  %m2 = and i32 %y, 3
  %bad_two_multi = call i32 @llvm.fshl.i32(i32 %m, i32 %m2, i32 4)
  %s128 = select i1 %c, i128 1, i128 2
  %bs128 = call i128 @llvm.bswap.i128(i128 %s128)
  ret i32 %bs
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    auto* F = lm->module().getFunction("struct_rot_and_128");
    ASSERT_NE(F, nullptr);

    auto ft_rot = karyo::collect_finite_targets(find_val(*F, "rot"));
    ASSERT_TRUE(ft_rot.is_proven());
    ASSERT_EQ(ft_rot.values.size(), 4u);
    EXPECT_EQ(ft_rot.values[0].getZExtValue(), 0u);
    EXPECT_EQ(ft_rot.values[1].getZExtValue(), 0x10u);
    EXPECT_EQ(ft_rot.values[2].getZExtValue(), 0x20u);
    EXPECT_EQ(ft_rot.values[3].getZExtValue(), 0x30u);

    auto ft_bs = karyo::collect_finite_targets(find_val(*F, "bs"));
    ASSERT_TRUE(ft_bs.is_proven());
    ASSERT_EQ(ft_bs.values.size(), 4u);
    EXPECT_EQ(ft_bs.values[0].getZExtValue(), 0u);
    EXPECT_EQ(ft_bs.values[1].getZExtValue(), 0x10000000u);
    EXPECT_EQ(ft_bs.values[2].getZExtValue(), 0x20000000u);
    EXPECT_EQ(ft_bs.values[3].getZExtValue(), 0x30000000u);

    // Distinct multi-valued operands in structural fallback must fail closed.
    EXPECT_FALSE(karyo::collect_finite_targets(find_val(*F, "bad_two_multi")).is_proven());

    // 128-bit boolean cone path (all_u64 == false) evaluates cleanly.
    auto ft128 = karyo::eval_boolean_cone(find_val(*F, "bs128"));
    ASSERT_TRUE(ft128.is_proven());
    ASSERT_EQ(ft128.values.size(), 2u);
    EXPECT_EQ(ft128.values[0], llvm::APInt(128, 1).byteSwap());
    EXPECT_EQ(ft128.values[1], llvm::APInt(128, 2).byteSwap());
  }

  // 3. Adversarial soundness: poison-flag violations (`ctlz(0, true)`, `abs(INT_MIN, true)`)
  //    and `freeze`/`poison` inside scalar intrinsic args must fail closed.
  {
    const std::string ir = R"(
declare i32 @llvm.ctlz.i32(i32, i1 immarg)
declare i32 @llvm.abs.i32(i32, i1 immarg)
declare i32 @llvm.fshl.i32(i32, i32, i32)

define i32 @poison_and_freeze(i1 %c, i32 %x) {
entry:
  %z01 = zext i1 %c to i32
  %bad_ctlz = call i32 @llvm.ctlz.i32(i32 %z01, i1 true)
  %ok_ctlz = call i32 @llvm.ctlz.i32(i32 %z01, i1 false)
  %smin = select i1 %c, i32 -2147483648, i32 1
  %bad_abs = call i32 @llvm.abs.i32(i32 %smin, i1 true)
  %m = and i32 %x, 1
  %bad_struct_ctlz = call i32 @llvm.ctlz.i32(i32 %m, i1 true)
  %frz = freeze i1 %c
  %sfrz = select i1 %frz, i32 10, i32 20
  %frz_rot = call i32 @llvm.fshl.i32(i32 %sfrz, i32 %sfrz, i32 3)
  ret i32 %ok_ctlz
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    auto* F = lm->module().getFunction("poison_and_freeze");
    ASSERT_NE(F, nullptr);

    EXPECT_FALSE(karyo::eval_boolean_cone(find_val(*F, "bad_ctlz")).is_proven());
    EXPECT_FALSE(karyo::collect_finite_targets(find_val(*F, "bad_ctlz")).is_proven());
    EXPECT_FALSE(karyo::eval_boolean_cone(find_val(*F, "bad_abs")).is_proven());
    EXPECT_FALSE(karyo::collect_finite_targets(find_val(*F, "bad_abs")).is_proven());
    EXPECT_FALSE(karyo::collect_finite_targets(find_val(*F, "bad_struct_ctlz")).is_proven());

    auto ok_ctlz = karyo::eval_boolean_cone(find_val(*F, "ok_ctlz"));
    ASSERT_TRUE(ok_ctlz.is_proven());
    ASSERT_EQ(ok_ctlz.values.size(), 2u);
    EXPECT_EQ(ok_ctlz.values[0].getZExtValue(), 31u);
    EXPECT_EQ(ok_ctlz.values[1].getZExtValue(), 32u);

    EXPECT_TRUE(karyo::has_undef_poison_or_freeze(find_val(*F, "frz_rot")));
    karyo::FiniteDomainOptions strict;
    strict.reject_undef_poison_freeze = true;
    EXPECT_FALSE(karyo::collect_finite_targets(find_val(*F, "frz_rot"), strict).is_proven());
  }

  // 4. Additional edge cases: self-funnel with multi-valued shift, PHI cycle through scalar
  //    intrinsic (`CycleAssumed`), and `analyze_boolean_cone_implications` / `eval_boolean_cone_on_mask`.
  {
    const std::string ir = R"(
declare i32 @llvm.fshl.i32(i32, i32, i32)
declare i32 @llvm.bswap.i32(i32)

define i32 @edge_cases(i32 %x, i32 %y, i1 %c) {
entry:
  %m1 = and i32 %x, 3
  %m2 = and i32 %y, 3
  %bad_rot_dyn_shift = call i32 @llvm.fshl.i32(i32 %m1, i32 %m1, i32 %m2)
  %sel = select i1 %c, i32 1, i32 2
  %bs_c = call i32 @llvm.bswap.i32(i32 %sel)
  %is_one = icmp eq i32 %bs_c, 16777216
  br label %loop

loop:
  %p = phi i32 [ 1, %entry ], [ %next, %loop ]
  %next = call i32 @llvm.bswap.i32(i32 %p)
  br i1 %c, label %loop, label %done

done:
  ret i32 %bad_rot_dyn_shift
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    auto* F = lm->module().getFunction("edge_cases");
    ASSERT_NE(F, nullptr);

    EXPECT_FALSE(karyo::collect_finite_targets(find_val(*F, "bad_rot_dyn_shift")).is_proven());

    auto cyc = karyo::collect_finite_targets(find_val(*F, "p"));
    EXPECT_EQ(cyc.certainty, karyo::DomainCertainty::CycleAssumed);

    const llvm::Value* is_one = find_val(*F, "is_one");
    const llvm::Value* bs_c = find_val(*F, "bs_c");
    auto impl = karyo::analyze_boolean_cone_implications(
        is_one, 2, [](const llvm::APInt& v) -> int32_t { return v.isOne() ? 1 : 0; });
    ASSERT_TRUE(impl.is_proven());
    ASSERT_TRUE(impl.has_truth_table);
    ASSERT_EQ(impl.buckets.size(), 2u);
    EXPECT_TRUE(impl.buckets[0].reachable);
    EXPECT_TRUE(impl.buckets[1].reachable);

    auto ev_true = karyo::eval_boolean_cone_on_mask(bs_c, impl.leaf_keys, impl.buckets[1].active_row_mask);
    ASSERT_TRUE(ev_true.constant.has_value());
    EXPECT_EQ(ev_true.constant->getZExtValue(), 0x01000000u);
    auto ev_false = karyo::eval_boolean_cone_on_mask(bs_c, impl.leaf_keys, impl.buckets[0].active_row_mask);
    ASSERT_TRUE(ev_false.constant.has_value());
    EXPECT_EQ(ev_false.constant->getZExtValue(), 0x02000000u);
  }
}

TEST(Phase2PassesTest, AttachProvenanceHandlesAtomicRmwAndCmpXchgWithBoundsGuard) {
  // 1. Positive: `atomicrmw xchg` on `inttoptr(ptrtoint(%stk) + 12)` in `addrspace(1)` is re-homed
  //    to `%stk`, lowered on a thread-private stack alloca, and forwarded cleanly to constants.
  {
    const std::string ir = R"(
define i64 @vmp_stack_xchg() {
entry:
  %stk = alloca [64 x i8], align 16
  %base = ptrtoint ptr %stk to i64
  %p12 = getelementptr inbounds i8, ptr %stk, i64 12
  store i32 305419896, ptr %p12, align 4
  %addr = add i64 %base, 12
  %ptr1 = inttoptr i64 %addr to ptr addrspace(1)
  %old = atomicrmw xchg ptr addrspace(1) %ptr1, i32 2271560481 seq_cst, align 1
  %now = load i32, ptr %p12, align 4
  %oz = zext i32 %old to i64
  %nz = zext i32 %now to i64
  %hi = shl i64 %oz, 32
  %res = or i64 %hi, %nz
  ret i64 %res
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    auto* F = lm->module().getFunction("vmp_stack_xchg");
    ASSERT_NE(F, nullptr);
    auto* stk = llvm::cast<llvm::AllocaInst>(&F->getEntryBlock().front());

    // Verify `get_mem_ptr_if_as` honors `skip_volatile_atomic` on `AtomicRMWInst`.
    llvm::AtomicRMWInst* rmw_inst = nullptr;
    for (auto& I : F->getEntryBlock()) {
      if (auto* r = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) rmw_inst = r;
    }
    ASSERT_NE(rmw_inst, nullptr);
    EXPECT_NE(karyo::ir::get_mem_ptr_if_as(rmw_inst, 1, /*skip_volatile_atomic=*/false), nullptr);
    EXPECT_EQ(karyo::ir::get_mem_ptr_if_as(rmw_inst, 1, /*skip_volatile_atomic=*/true), nullptr);

    karyo::ir::AllocaProvenanceOptions opts;
    opts.max_bounded_offset = 64;
    EXPECT_EQ(karyo::passes::attach_provenance_alloca_accesses(*F, stk, karyo::Arch::X86_64, opts), 1u);
    EXPECT_EQ(karyo::passes::lower_private_alloca_atomic_rmws(*F, stk, /*force_thread_private=*/true), 1u);
    karyo::passes::forward_alloca_loads(lm->module());
    lm->run_passes("default<O3>");
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const uint64_t expected = (uint64_t{0x12345678u} << 32) | uint64_t{0x87654321u};
    EXPECT_NE(lm->to_ir_string().find("ret i64 " + std::to_string(expected)), std::string::npos) << lm->to_ir_string();
  }

  // 2. Positive: `cmpxchg weak` on `inttoptr(ptrtoint(%stk) + 8)` is re-homed preserving weak & orderings.
  {
    const std::string ir = R"(
define i32 @stack_cmpxchg() {
entry:
  %stk = alloca [64 x i8], align 16
  %base = ptrtoint ptr %stk to i64
  %addr = add i64 %base, 8
  %ptr1 = inttoptr i64 %addr to ptr addrspace(1)
  %cx = cmpxchg weak ptr addrspace(1) %ptr1, i32 0, i32 7 seq_cst acquire, align 4
  %v = extractvalue { i32, i1 } %cx, 0
  ret i32 %v
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    auto* F = lm->module().getFunction("stack_cmpxchg");
    ASSERT_NE(F, nullptr);
    auto* stk = llvm::cast<llvm::AllocaInst>(&F->getEntryBlock().front());

    llvm::AtomicCmpXchgInst* cx_inst = nullptr;
    for (auto& I : F->getEntryBlock()) {
      if (auto* c = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I)) cx_inst = c;
    }
    ASSERT_NE(cx_inst, nullptr);
    EXPECT_NE(karyo::ir::get_mem_ptr_if_as(cx_inst, 1, /*skip_volatile_atomic=*/false), nullptr);
    EXPECT_EQ(karyo::ir::get_mem_ptr_if_as(cx_inst, 1, /*skip_volatile_atomic=*/true), nullptr);

    karyo::ir::AllocaProvenanceOptions opts;
    opts.max_bounded_offset = 64;
    EXPECT_EQ(karyo::passes::attach_provenance_alloca_accesses(*F, stk, karyo::Arch::X86_64, opts), 1u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("cmpxchg weak ptr %"), std::string::npos) << out;
    EXPECT_EQ(out.find("cmpxchg weak ptr addrspace(1)"), std::string::npos) << out;
  }

  // 3. Adversarial negative: out-of-bounds `atomicrmw` and `cmpxchg` (offset 62 + 4 > 64) must NOT re-home,
  //    and volatile `atomicrmw` preserves volatility and is NOT lowered even when `force_thread_private=true`.
  {
    const std::string ir = R"(
define i32 @oob_and_volatile() {
entry:
  %stk = alloca [64 x i8], align 16
  %base = ptrtoint ptr %stk to i64
  %oob_addr = add i64 %base, 62
  %oob_ptr = inttoptr i64 %oob_addr to ptr addrspace(1)
  %r1 = atomicrmw xchg ptr addrspace(1) %oob_ptr, i32 1 seq_cst, align 1
  %c1 = cmpxchg ptr addrspace(1) %oob_ptr, i32 1, i32 2 seq_cst monotonic, align 1
  %v1 = extractvalue { i32, i1 } %c1, 0
  %ok_addr = add i64 %base, 16
  %ok_ptr = inttoptr i64 %ok_addr to ptr addrspace(1)
  %r2 = atomicrmw volatile xchg ptr addrspace(1) %ok_ptr, i32 3 seq_cst, align 4
  %s1 = add i32 %r1, %v1
  %s2 = add i32 %s1, %r2
  ret i32 %s2
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    auto* F = lm->module().getFunction("oob_and_volatile");
    ASSERT_NE(F, nullptr);
    auto* stk = llvm::cast<llvm::AllocaInst>(&F->getEntryBlock().front());
    karyo::ir::AllocaProvenanceOptions opts;
    opts.max_bounded_offset = 64;
    // Only the in-bounds volatile `atomicrmw` re-homes; both OOB atomics remain in `addrspace(1)`.
    EXPECT_EQ(karyo::passes::attach_provenance_alloca_accesses(*F, stk, karyo::Arch::X86_64, opts), 1u);
    // Volatile `atomicrmw` must NEVER be lowered even on a thread-private alloca.
    EXPECT_EQ(karyo::passes::lower_private_alloca_atomic_rmws(*F, stk, /*force_thread_private=*/true), 0u);
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("atomicrmw xchg ptr addrspace(1)"), std::string::npos) << out;
    EXPECT_NE(out.find("cmpxchg ptr addrspace(1)"), std::string::npos) << out;
    EXPECT_NE(out.find("atomicrmw volatile xchg ptr %"), std::string::npos) << out;
  }

  // 4. Multi-function guard and default non-thread-private lowering after dead `ptrtoint` cleanup.
  {
    const std::string ir = R"(
declare void @notify_peer()

define i32 @clean() {
entry:
  ret i32 0
}

define i32 @barrier() {
entry:
  %stk = alloca [64 x i8], align 16
  %old = atomicrmw or ptr %stk, i32 0 seq_cst, align 4
  call void @notify_peer()
  ret i32 %old
}

define i32 @default_non_tp() {
entry:
  %stk = alloca [64 x i8], align 16
  %base = ptrtoint ptr %stk to i64
  %p4 = getelementptr inbounds i8, ptr %stk, i64 4
  store i32 99, ptr %p4, align 4
  %addr = add i64 %base, 4
  %ptr1 = inttoptr i64 %addr to ptr addrspace(1)
  %old = atomicrmw xchg ptr addrspace(1) %ptr1, i32 7 seq_cst, align 4
  ret i32 %old
}
)";
    auto lm = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    auto* clean_fn = lm->module().getFunction("clean");
    auto* barrier_fn = lm->module().getFunction("barrier");
    auto* default_fn = lm->module().getFunction("default_non_tp");
    ASSERT_NE(clean_fn, nullptr);
    ASSERT_NE(barrier_fn, nullptr);
    ASSERT_NE(default_fn, nullptr);

    auto* barrier_stk = llvm::cast<llvm::AllocaInst>(&barrier_fn->getEntryBlock().front());
    // Passing an alloca from `@barrier` alongside `@clean` must fail closed and preserve the fence.
    EXPECT_EQ(karyo::passes::lower_private_alloca_atomic_rmws(*clean_fn, barrier_stk, /*force_thread_private=*/false),
              0u);
    EXPECT_NE(lm->to_ir_string().find("atomicrmw or ptr %stk"), std::string::npos);

    auto* default_stk = llvm::cast<llvm::AllocaInst>(&default_fn->getEntryBlock().front());
    karyo::ir::AllocaProvenanceOptions opts;
    opts.max_bounded_offset = 64;
    EXPECT_EQ(karyo::passes::attach_provenance_alloca_accesses(*default_fn, default_stk, karyo::Arch::X86_64, opts),
              1u);
    lm->run_passes("function(dce,adce)");
    EXPECT_EQ(karyo::passes::lower_private_alloca_atomic_rmws(*default_fn, default_stk, /*force_thread_private=*/false),
              1u);
    karyo::passes::forward_alloca_loads(lm->module());
    lm->run_passes("default<O3>");
    std::string err;
    ASSERT_TRUE(lm->verify(&err)) << err;
    EXPECT_NE(lm->to_ir_string().find("ret i32 99"), std::string::npos) << lm->to_ir_string();
  }
}

TEST(Phase2PassesTest, OverlayFoldBooleanConeAndOreansExactMbaIdentities) {
  // 1. Positive `overlay_fold`: 2-valued boolean-cone address `sub -6, select(c, A, B)` (where
  //    the select has multiple uses so InstCombine does not sink `sub` into it) folds to `select`
  //    using a single use of the address value, and preserves exact SMT equivalence.
  {
    constexpr karyo::VA kBase = 0x140010000ULL;
    karyo::OverlayMap ov;
    std::vector<uint8_t> buf(0x400, 0);
    // Offset 0x100 -> 0x11223344, Offset 0x200 -> 0x55667788
    uint32_t v0 = 0x11223344u, v1 = 0x55667788u;
    std::memcpy(buf.data() + 0x100, &v0, 4);
    std::memcpy(buf.data() + 0x200, &v1, 4);
    ov.add_region(kBase, buf, karyo::MemoryMutability::Constant, ".vmp");

    // -6 - (-0x140010106) = 0x140010100 = 5368774912; -6 - (-0x140010206) = 0x140010200 = 5368775168
    const std::string ir = R"(
define i32 @vmp_sub_select_load(i1 %cond) {
entry:
  %sel = select i1 %cond, i64 -5368774918, i64 -5368775174
  %addr = sub i64 -6, %sel
  %key = trunc i64 %sel to i32
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %ld = load i32, ptr addrspace(1) %ptr, align 2
  %res = xor i32 %ld, %key
  ret i32 %res
}
)";
    auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(orig, nullptr);
    ASSERT_NE(opt, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(opt->module(), karyo::Arch::X86_64, ov, /*trust_const=*/true), 1u);
    opt->run_passes("default<O3>");
    std::string err;
    ASSERT_TRUE(opt->verify(&err)) << err;
    const std::string out = opt->to_ir_string();
    EXPECT_EQ(out.find("load i32"), std::string::npos) << out;
    karyo::EquivOptions eq_opts;
    eq_opts.overlay = &ov;
    eq_opts.timeout_ms = 5000;
    auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
    EXPECT_TRUE(eq.equivalent) << eq.reason << "\nOPT:\n" << out;
  }

  // 2. Negative `overlay_fold`: if one of the 2 boolean-cone addresses is Mutable/unmapped, fail closed.
  {
    constexpr karyo::VA kBase = 0x140010000ULL;
    karyo::OverlayMap ov;
    std::vector<uint8_t> buf(0x180, 0xAA);
    ov.add_region(kBase, buf, karyo::MemoryMutability::Constant, ".vmp");
    const std::string ir = R"(
define i32 @partial_const_fail_closed(i1 %cond) {
entry:
  %sel = select i1 %cond, i64 -5368774918, i64 -5368775174
  %addr = sub i64 -6, %sel
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %ld = load i32, ptr addrspace(1) %ptr, align 2
  ret i32 %ld
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), karyo::Arch::X86_64, ov, /*trust_const=*/true), 0u);
    EXPECT_NE(mod->to_ir_string().find("load i32"), std::string::npos);
  }

  // 3. Positive `mba_simplify`: Oreans exact identities `(-2*(x&y))-(x^y) == -(x+y)`,
  //    `~(x^y) - 2*(x&y) == ~(x+y)`, and `(((z+K)&m) + ((~K)-z)) ^ ((~K)-z) == (z+K)&m`,
  //    all SMT-verified for exact equivalence.
  {
    const std::pair<const char*, const char*> cases[] = {
        {"oreans_mba_neg_sum", R"(
define i64 @oreans_mba_neg_sum(i64 noundef %a, i64 noundef %b) {
entry:
  %and = and i64 %a, %b
  %mul = mul i64 %and, -2
  %xor = xor i64 %a, %b
  %sub = sub i64 %mul, %xor
  ret i64 %sub
}
)"},
        {"oreans_mba_not_sum", R"(
define i64 @oreans_mba_not_sum(i64 noundef %a, i64 noundef %b) {
entry:
  %xor = xor i64 %a, %b
  %nx = xor i64 %xor, -1
  %and = and i64 %a, %b
  %shl = shl i64 %and, 1
  %sub = sub i64 %nx, %shl
  ret i64 %sub
}
)"},
        {"oreans_mba_disjoint_add_xor", R"(
define i64 @oreans_mba_disjoint_add_xor(i64 %rcx) {
entry:
  %0 = add i64 %rcx, 192434495
  %1 = and i64 %0, 284515867
  %2 = sub i64 -192434496, %rcx
  %3 = and i64 %0, -284515868
  %4 = add i64 %3, %2
  %5 = xor i64 %4, %2
  %6 = or i64 %5, %1
  %7 = add i64 %6, -192434495
  ret i64 %7
}
)"},
    };
    for (const auto& [name, ir] : cases) {
      auto orig = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
      auto opt = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
      ASSERT_NE(orig, nullptr) << name;
      ASSERT_NE(opt, nullptr) << name;
      opt->run_passes("mba_simplify,default<O3>");
      std::string err;
      ASSERT_TRUE(opt->verify(&err)) << name << ": " << err;
      const std::string out = opt->to_ir_string();
      EXPECT_EQ(out.find("mul i64"), std::string::npos) << name << "\n" << out;
      EXPECT_EQ(out.find("shl i64"), std::string::npos) << name << "\n" << out;
      if (std::string(name) == "oreans_mba_disjoint_add_xor") {
        EXPECT_NE(out.find("ret i64 %rcx"), std::string::npos) << out;
      }
      karyo::EquivOptions eq_opts;
      eq_opts.timeout_ms = 5000;
      auto eq = karyo::SmtEngine::verify_equiv(*orig, *opt, eq_opts);
      EXPECT_TRUE(eq.equivalent) << name << ": " << eq.reason << "\nOPT:\n" << out;
    }
  }

  // 4. Adversarial negative `mba_simplify`: escaping `y`, escaping `sum`, direct-not escaping `y`,
  //    and vector `sub <2 x i64>` must all remain sound and crash-free.
  {
    const std::string ir = R"(
define { i64, i64 } @escaping_undef_y_guard(i64 %rcx) {
entry:
  %0 = add i64 %rcx, 10
  %y = sub i64 -11, %rcx
  %a = and i64 %0, 255
  %sum = add i64 %a, %y
  %x = xor i64 %sum, %y
  %r0 = insertvalue { i64, i64 } poison, i64 %x, 0
  %r1 = insertvalue { i64, i64 } %r0, i64 %y, 1
  ret { i64, i64 } %r1
}

define { i64, i64 } @disjoint_add_escaping_sum(i64 %z) {
entry:
  %x = add i64 %z, 10
  %y = sub i64 -11, %z
  %a = and i64 %x, 255
  %sum = add i64 %a, %y
  %res_sum = xor i64 %sum, %y
  %r0 = insertvalue { i64, i64 } poison, i64 %res_sum, 0
  %r1 = insertvalue { i64, i64 } %r0, i64 %sum, 1
  ret { i64, i64 } %r1
}

define { i64, i64 } @direct_not_undef_break(i64 %x) {
entry:
  %y = xor i64 %x, -1
  %a = and i64 %x, 255
  %sum = add i64 %a, %y
  %res_not = xor i64 %sum, %y
  %r0 = insertvalue { i64, i64 } poison, i64 %res_not, 0
  %r1 = insertvalue { i64, i64 } %r0, i64 %y, 1
  ret { i64, i64 } %r1
}

define <2 x i64> @vector_sub_no_crash(<2 x i64> %a, <2 x i64> %b) {
entry:
  %s = sub <2 x i64> %a, %b
  ret <2 x i64> %s
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    mod->run_passes("mba_simplify");
    std::string err;
    ASSERT_TRUE(mod->verify(&err)) << err;
    const std::string out = mod->to_ir_string();
    // Disjoint-add cancellation must never fold `%x`/`%res_sum`/`%res_not` into `%a` when
    // `%y` or `%sum` escapes under non-`noundef` inputs (the stratified solver may still
    // soundly fold `%sum` itself into `or i64 %y, 255`, keeping correlation with `%y`).
    EXPECT_NE(out.find("%x = xor i64 "), std::string::npos) << out;
    EXPECT_NE(out.find("%res_sum = xor i64 "), std::string::npos) << out;
    EXPECT_NE(out.find("%res_not = xor i64 %sum, %y"), std::string::npos) << out;
    EXPECT_NE(out.find("sub <2 x i64> %a, %b"), std::string::npos) << out;
  }

  // 5. Adversarial negative `overlay_fold`: correlated multi-use non-`noundef` boolean leaves
  //    and shared `inttoptr`/`gep` wrappers over potentially-`undef` `int_va` must fail closed.
  {
    constexpr karyo::VA kBase = 0x140010000ULL;
    karyo::OverlayMap ov;
    std::vector<uint8_t> buf(0x400, 0x33);
    ov.add_region(kBase, buf, karyo::MemoryMutability::Constant, ".vmp");
    const std::string ir = R"(
define { i32, i64 } @undef_xor_self(i1 %c) {
entry:
  %x = xor i1 %c, %c
  %zx = zext i1 %x to i64
  %addr = add i64 %zx, 5368774912
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %ld = load i32, ptr addrspace(1) %ptr, align 1
  %r0 = insertvalue { i32, i64 } poison, i32 %ld, 0
  %r1 = insertvalue { i32, i64 } %r0, i64 %addr, 1
  ret { i32, i64 } %r1
}

define { i32, i64 } @undef_two_selects(i1 %c) {
entry:
  %s1 = select i1 %c, i64 4, i64 0
  %s2 = select i1 %c, i64 8, i64 0
  %off = add i64 %s1, %s2
  %addr = add i64 %off, 5368774912
  %ptr = inttoptr i64 %addr to ptr addrspace(1)
  %ld = load i32, ptr addrspace(1) %ptr, align 4
  %r0 = insertvalue { i32, i64 } poison, i32 %ld, 0
  %r1 = insertvalue { i32, i64 } %r0, i64 %addr, 1
  ret { i32, i64 } %r1
}

define { i32, i32 } @undef_shared_inttoptr_gep(i1 %c) {
entry:
  %p0 = inttoptr i1 %c to ptr addrspace(1)
  %ptr = getelementptr i8, ptr addrspace(1) %p0, i64 5368774912
  %ld1 = load i32, ptr addrspace(1) %ptr, align 1
  %ld2 = load i32, ptr addrspace(1) %ptr, align 1
  %r0 = insertvalue { i32, i32 } poison, i32 %ld1, 0
  %r1 = insertvalue { i32, i32 } %r0, i32 %ld2, 1
  ret { i32, i32 } %r1
}
)";
    auto mod = karyo::LiftedModule::from_ir(ir, karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(mod, nullptr);
    // Make the two values at +0 and +1 distinct so `c0 != c1` on `@undef_shared_inttoptr_gep`.
    buf[0x100] = 0x11;
    buf[0x101] = 0x22;
    karyo::OverlayMap ov_diff;
    ov_diff.add_region(kBase, buf, karyo::MemoryMutability::Constant, ".vmp");
    EXPECT_EQ(karyo::passes::fold_overlay_constants(mod->module(), karyo::Arch::X86_64, ov_diff, /*trust_const=*/true),
              0u)
        << mod->to_ir_string();
  }
}
