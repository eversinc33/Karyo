#include <gtest/gtest.h>
#include <Zydis/Zydis.h>
#include <karyo/disasm.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/pe_patcher.hpp>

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
      0x51,
      0x52,
      0x48, 0x83, 0xEC, 0x10,
      0x4C, 0x89, 0x44, 0x24, 0x08,
      0x48, 0x8B, 0x44, 0x24, 0x18,
      0x48, 0x03, 0x44, 0x24, 0x10,
      0x48, 0x03, 0x44, 0x24, 0x08,
      0x48, 0x83, 0xC4, 0x20,
      0xC3,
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
      0x48, 0x89, 0xC8,
      0xB0, 0x99,
      0x66, 0xB8, 0x34, 0x12,
      0x0F, 0xB6, 0xC0,
      0xC3,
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
      0x41, 0xBB, 0x11, 0x11, 0x00, 0x00,              // mov r11d, 0x1111
      // 0x06: dispatcher
      0x41, 0x81, 0xFB, 0x11, 0x11, 0x00, 0x00,        // cmp r11d, 0x1111
      0x74, 0x19,                                      // je 0x28 (case_check)
      0x41, 0x81, 0xFB, 0x22, 0x22, 0x00, 0x00,        // cmp r11d, 0x2222
      0x74, 0x26,                                      // je 0x3E (case_zero)
      0x41, 0x81, 0xFB, 0x33, 0x33, 0x00, 0x00,        // cmp r11d, 0x3333
      0x74, 0x29,                                      // je 0x4A (case_nonzero)
      0xEB, 0x33,                                      // jmp 0x56 (case_exit)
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
  emit({0x48, 0x85, 0xD2});                          // test rdx, rdx
  emit({0x41, 0xBB, 0x33, 0x33, 0x00, 0x00});        // mov r11d, 0x3333
  emit({0x41, 0xBA, 0x22, 0x22, 0x00, 0x00});        // mov r10d, 0x2222
  emit({0x45, 0x0F, 0x44, 0xDA});                    // cmovz r11d, r10d
  size_t jmp_back1 = fn_bytes.size() + 1;
  emit({0xEB, 0x00});

  size_t off_case_zero = fn_bytes.size();
  emit({0x48, 0x8D, 0x41, 0x0A});                    // lea rax, [rcx + 10]
  emit({0x41, 0xBB, 0x44, 0x44, 0x00, 0x00});        // mov r11d, 0x4444
  size_t jmp_back2 = fn_bytes.size() + 1;
  emit({0xEB, 0x00});

  size_t off_case_nonzero = fn_bytes.size();
  emit({0x48, 0x8D, 0x04, 0x11});                    // lea rax, [rcx + rdx]
  emit({0x41, 0xBB, 0x44, 0x44, 0x00, 0x00});        // mov r11d, 0x4444
  size_t jmp_back3 = fn_bytes.size() + 1;
  emit({0xEB, 0x00});

  size_t off_case_exit = fn_bytes.size();
  emit({0xC3});                                      // ret

  fn_bytes[je1_patch] = static_cast<uint8_t>(static_cast<int8_t>(off_case_check - (je1_patch + 1)));
  fn_bytes[je2_patch] = static_cast<uint8_t>(static_cast<int8_t>(off_case_zero - (je2_patch + 1)));
  fn_bytes[je3_patch] =
      static_cast<uint8_t>(static_cast<int8_t>(off_case_nonzero - (je3_patch + 1)));
  fn_bytes[jmp_exit_patch] =
      static_cast<uint8_t>(static_cast<int8_t>(off_case_exit - (jmp_exit_patch + 1)));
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
      0x48, 0x83, 0xC1, 0x05,
      0xE8, 0x37, 0x00, 0x00, 0x00,
      0x48, 0x83, 0xC0, 0x01,
      0xC3,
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
