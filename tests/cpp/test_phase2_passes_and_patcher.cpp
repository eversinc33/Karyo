#include <gtest/gtest.h>
#include <Zydis/Zydis.h>
#include <karyo/disasm.hpp>
#include <karyo/finite_domain.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/pe_patcher.hpp>

#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>

#include <cstring>
#include <filesystem>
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
    EXPECT_EQ(mod->fold_overlay_constants(ov), 1u) << mod->to_ir_string();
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
    EXPECT_EQ(mod->fold_overlay_constants(ov), 0u) << mod->to_ir_string();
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
    EXPECT_EQ(mod->fold_overlay_constants(ov), 0u) << mod->to_ir_string();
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
    EXPECT_EQ(mod->fold_overlay_constants(ov), 0u) << mod->to_ir_string();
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
    EXPECT_EQ(mod->fold_overlay_constants(ov), 1u) << mod->to_ir_string();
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
    EXPECT_EQ(mod->fold_overlay_constants(ov), 0u) << mod->to_ir_string();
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
    EXPECT_GE(mod->specialize_paths({}, &ov), 1u) << mod->to_ir_string();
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
    EXPECT_EQ(mod->specialize_paths({}, &ov), 0u) << mod->to_ir_string();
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
    EXPECT_EQ(mod->specialize_paths({}, &ov), 0u) << mod->to_ir_string();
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
    EXPECT_EQ(mod->cleanup_split_phis(), 0u) << mod->to_ir_string();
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
    EXPECT_GE(mod->cleanup_split_phis(), 1u) << mod->to_ir_string();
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
    EXPECT_GE(mod->cleanup_split_phis(), 1u) << mod->to_ir_string();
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
  uint32_t promoted = mod->promote_stack();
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

  uint32_t promoted = mod->promote_memory_arena(kArenaBase, 0x1000, "test_arena", /*zero_init=*/false);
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
