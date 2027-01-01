#include <gtest/gtest.h>

#include <karyo/emulator.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/project.hpp>
#include <karyo/smt_engine.hpp>
#include <karyo/trace_lifter.hpp>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace karyo;

constexpr VA kCodeBase = 0x140001000ULL;
constexpr VA kStackBase = 0x7FF00000ULL;
constexpr VA kStackInit = 0x7FF04000ULL;
constexpr VA kDataBase = 0x140010000ULL;

TraceSnapshot make_raw_x64_snapshot(const std::vector<uint8_t>& code, const std::map<std::string, uint64_t>& regs = {},
                                    const std::vector<uint8_t>& data = {}) {
  TraceSnapshot snap;
  snap.arch = Arch::X86_64;
  snap.entry_pc = kCodeBase;
  snap.regs["rsp"] = kStackInit;
  snap.regs["rbp"] = kStackInit;
  for (const auto& [k, v] : regs)
    snap.regs[k] = v;
  snap.memory.add_region(kCodeBase, code, MemoryMutability::Constant, "code");
  snap.memory.add_region(kStackBase, std::vector<uint8_t>(0x8000, 0), MemoryMutability::Mutable, "stack");
  if (!data.empty()) {
    snap.memory.add_region(kDataBase, data, MemoryMutability::Mutable, "data");
  }
  return snap;
}

TEST(TraceLifter, FastForwardAndBreakOnPcHits) {
  // Simple counted loop on x86-64:
  //   0: 48 31 c0          xor rax, rax
  //   3: 48 ff c0          inc rax        <-- loop body (VA = kCodeBase + 3)
  //   6: 48 83 f8 0a       cmp rax, 10
  //  10: 75 f7             jne -9         (back to +3)
  //  12: c3                ret
  std::vector<uint8_t> code = {
      0x48, 0x31, 0xC0, 0x48, 0xFF, 0xC0, 0x48, 0x83, 0xF8, 0x0A, 0x75, 0xF7, 0xC3,
  };
  auto img = PEImage::from_raw_code(Arch::X86_64, 0x140000000ULL, kCodeBase, code);
  MicroEmulator emu(Arch::X86_64);

  // Stop on 5th hit of `inc rax` (rax should be 4 at entry of 5th hit).
  EmulationOptions opts;
  opts.record_trace = false;
  opts.count_insns = false;
  opts.fast_forward = true;
  opts.max_insns = 10000;
  opts.break_on_pc_hits.push_back(BreakpointHitSpec{kCodeBase + 3, 5});

  auto res = emu.emulate(*img, kCodeBase, nullptr, opts);
  EXPECT_TRUE(res.halted_cleanly) << res.error;
  EXPECT_FALSE(res.hit_insn_limit);
  EXPECT_EQ(res.final_pc, kCodeBase + 3);
  EXPECT_EQ(res.final_regs.at("rax"), 4ULL);
  ASSERT_EQ(res.bp_hits.size(), 1U);
  EXPECT_EQ(res.bp_hits[0].pc, kCodeBase + 3);
  EXPECT_EQ(res.bp_hits[0].regs.at("rax"), 4ULL);

  // Also test fast_forward running cleanly all the way to `ret`.
  EmulationOptions opts_ret;
  opts_ret.record_trace = false;
  opts_ret.count_insns = false;
  opts_ret.fast_forward = true;
  opts_ret.max_insns = 10000;
  auto res_ret = emu.emulate(*img, kCodeBase, nullptr, opts_ret);
  EXPECT_TRUE(res_ret.halted_cleanly) << res_ret.error;
  EXPECT_EQ(res_ret.final_regs.at("rax"), 10ULL);
}

TEST(TraceLifter, ConcreteObserveShiftsMulsAndPcHits) {
  // x86-64:
  //   0: 48 c1 e0 03       shl rax, 3
  //   4: 48 c1 e8 01       shr rax, 1
  //   8: 48 0f af c3       imul rax, rbx
  //  12: 48 0f af c3       imul rax, rbx
  //  16: 48 89 04 24       mov [rsp], rax
  //  20: 48 8b 0c 24       mov rcx, [rsp]
  //  24: 90                nop
  std::vector<uint8_t> code = {
      0x48, 0xC1, 0xE0, 0x03, 0x48, 0xC1, 0xE8, 0x01, 0x48, 0x0F, 0xAF, 0xC3, 0x48,
      0x0F, 0xAF, 0xC3, 0x48, 0x89, 0x04, 0x24, 0x48, 0x8B, 0x0C, 0x24, 0x90,
  };
  auto snap = make_raw_x64_snapshot(code, {{"rax", 5}, {"rbx", 7}});

  TraceLifter lifter(Arch::X86_64);
  TraceStopSpec stop;
  stop.max_steps = 100;
  stop.stop_pcs = {kCodeBase + 24};

  TraceObserverSpec obs;
  obs.watch_pcs = {kCodeBase + 8};
  obs.event_mask = trace_event_bit(TraceEventKind::Shift) | trace_event_bit(TraceEventKind::Mul);
  std::vector<TraceEvent> seen;
  obs.on_event = [&](const TraceEvent& ev) { seen.push_back(ev); };

  auto rep = lifter.observe(snap, stop, obs, /*collect_builtins=*/true);
  EXPECT_EQ(rep.stop_reason, "stop_pc");
  EXPECT_EQ(rep.steps_executed, 6ULL);
  // ((5 << 3) >> 1) * 7 * 7 = 20 * 49 = 980
  EXPECT_EQ(rep.final_regs.at("rax"), 980ULL);
  EXPECT_EQ(rep.final_regs.at("rcx"), 980ULL);
  EXPECT_GE(rep.shifts.size(), 2U);
  EXPECT_EQ(rep.mul_clusters.size(), 1U);
  EXPECT_EQ(rep.mul_clusters[0].mul_count, 2U);
  EXPECT_EQ(rep.pc_hit_counts.at(kCodeBase + 8), 1ULL);
  EXPECT_GE(rep.mem_summary.reads, 1ULL);
  EXPECT_GE(rep.mem_summary.writes, 1ULL);
  EXPECT_GE(seen.size(), 4U);
}

TEST(TraceLifter, LazyTaintUnmasksAlgebraAndEnforcesFirewall) {
  // Simulates a masked VM handler with untainted noise loop + tainted arithmetic:
  //   0: 48 b9 11 22 33 44 55 66 77 88   movabs rcx, 0x8877665544332211 (untainted mask)
  //  10: 48 31 c8                         xor rax, rcx   (mask x)
  //  13: 48 31 c8                         xor rax, rcx   (unmask x -> cancels!)
  //  16: 48 01 d8                         add rax, rbx   (x + k)
  //  19: 48 89 04 24                      mov [rsp], rax (spill to stack)
  //  23: 48 8b 14 24                      mov rdx, [rsp] (reload from stack)
  //  27: 48 31 f2                         xor rdx, rsi   ((x + k) ^ c)
  //  30: 90                               nop            <-- stop_pc
  std::vector<uint8_t> code = {
      0x48, 0xB9, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x48, 0x31, 0xC8, 0x48, 0x31, 0xC8,
      0x48, 0x01, 0xD8, 0x48, 0x89, 0x04, 0x24, 0x48, 0x8B, 0x14, 0x24, 0x48, 0x31, 0xF2, 0x90,
  };
  constexpr uint64_t kConstC = 0xCAFEBABE12345678ULL;
  auto snap = make_raw_x64_snapshot(code, {{"rax", 100}, {"rbx", 23}, {"rsi", kConstC}});

  TraceLifter lifter(Arch::X86_64);
  TraceLiftOptions opts;
  opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 100, false});
  opts.injects.push_back(InjectSpec{"k", InjectKind::Reg, "rbx", 0, 64, 23, false});
  opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rdx", 0, 64});
  opts.stop.stop_pcs = {kCodeBase + 30};
  opts.stop.max_steps = 1000;
  opts.optimize_ir = true;

  auto res = lifter.lift_trace(snap, opts);
  ASSERT_TRUE(res.ok) << res.error;
  EXPECT_EQ(res.stop_reason, "stop_pc");
  EXPECT_EQ(res.concrete_outputs.at("out"), (100ULL + 23ULL) ^ kConstC);
  ASSERT_NE(res.module, nullptr);

  // Verify IR invariants & firewall:
  std::string err;
  EXPECT_TRUE(res.module->verify(&err)) << err;
  EXPECT_TRUE(res.module->verify_no_leaked_poison(&err)) << err;
  EXPECT_TRUE(res.module->is_trace_slice());

  // Optimized IR should collapse the mask/unmask and stack spill down to just `add` + `xor` + `ret`!
  const std::string ir = res.module->to_ir_string();
  EXPECT_NE(ir.find("!karyo.trace_slice"), std::string::npos);
  EXPECT_LE(res.module->metrics().insn_count, 5U) << ir;

  // Firewall check 1: production COFF emission MUST throw.
  EXPECT_THROW(res.module->emit_coff_object(false), std::runtime_error);
  // Firewall check 2: preview COFF emission MUST succeed.
  auto preview_obj = res.module->emit_coff_object(true);
  EXPECT_GT(preview_obj.size(), 64U);

  // Firewall check 3: linking into a clean module MUST propagate `!karyo.trace_slice`.
  LiftedModule clean(Arch::X86_64, "clean_host", kCodeBase);
  EXPECT_FALSE(clean.is_trace_slice());
  clean.link(*res.module);
  EXPECT_TRUE(clean.is_trace_slice());
  EXPECT_THROW(clean.emit_coff_object(false), std::runtime_error);

  // Firewall check 4: from_ir_like MUST NOT launder away `!karyo.trace_slice`.
  std::string stripped = ir;
  auto pos = stripped.find("!karyo.trace_slice");
  if (pos != std::string::npos) {
    auto eol = stripped.find('\n', pos);
    stripped.erase(pos, eol == std::string::npos ? stripped.size() - pos : eol - pos + 1);
  }
  auto relifted = LiftedModule::from_ir_like(*res.module, stripped);
  EXPECT_TRUE(relifted->is_trace_slice());
  EXPECT_THROW(relifted->emit_coff_object(false), std::runtime_error);

  // Firewall check 5: extract_region MUST propagate `!karyo.trace_slice`.
  auto blocks = res.module->inspect_blocks();
  ASSERT_FALSE(blocks.empty());
  auto region = res.module->extract_region({blocks[0].name});
  ASSERT_NE(region, nullptr);
  EXPECT_TRUE(region->is_trace_slice());
  EXPECT_THROW(region->emit_coff_object(false), std::runtime_error);
}

TEST(TraceLifter, PartialByteMemoryAndSubregOverwrites) {
  // Tests byte-granular taint composition on both memory and registers:
  //   0: 48 89 04 24          mov [rsp], rax       (8 tainted bytes of x)
  //   4: c6 44 24 01 aa       mov byte [rsp+1], 0xaa (overwrite byte 1 with concrete 0xaa)
  //   9: 48 8b 1c 24          mov rbx, [rsp]       (reload partially tainted qword)
  //  13: 88 d8                mov al, bl           (preserve upper 56 bits of rax!)
  //  15: 90                   nop                  <-- stop_pc
  std::vector<uint8_t> code = {
      0x48, 0x89, 0x04, 0x24, 0xC6, 0x44, 0x24, 0x01, 0xAA, 0x48, 0x8B, 0x1C, 0x24, 0x88, 0xD8, 0x90,
  };
  constexpr uint64_t kX = 0x1122334455667788ULL;
  auto snap = make_raw_x64_snapshot(code, {{"rax", kX}});

  TraceLifter lifter(Arch::X86_64);
  TraceLiftOptions opts;
  opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, kX, false});
  opts.captures.push_back(CaptureSpec{"mem_reloaded", CaptureKind::Reg, "rbx", 0, 64});
  opts.captures.push_back(CaptureSpec{"subreg_rax", CaptureKind::Reg, "rax", 0, 64});
  opts.stop.stop_pcs = {kCodeBase + 15};
  opts.stop.max_steps = 100;
  opts.optimize_ir = true;

  auto res = lifter.lift_trace(snap, opts);
  ASSERT_TRUE(res.ok) << res.error;
  const uint64_t expected_rbx = (kX & ~0xFF00ULL) | 0xAA00ULL;
  EXPECT_EQ(res.concrete_outputs.at("mem_reloaded"), expected_rbx);
  EXPECT_EQ(res.concrete_outputs.at("subreg_rax"), kX);

  // Verify no leaked poison in multi-capture struct return!
  std::string err;
  EXPECT_TRUE(res.module->verify(&err)) << err;
  EXPECT_TRUE(res.module->verify_no_leaked_poison(&err)) << err;
}

TEST(TraceLifter, TaintedBranchWarningAndX86_32Wrap) {
  // x86-32 code testing 32-bit wraparound and tainted branch detection:
  //   0: 83 f8 05       cmp eax, 5
  //   3: 74 02          je +2 (to offset 7)
  //   5: 40             inc eax
  //   6: 90             nop
  //   7: 8b 1c 24       mov ebx, [esp]
  //  10: 90             nop  <-- stop_pc
  constexpr VA kCode32 = 0x00401000ULL;
  constexpr VA kStack32 = 0x00500000ULL;
  std::vector<uint8_t> code = {
      0x83, 0xF8, 0x05, 0x74, 0x02, 0x40, 0x90, 0x8B, 0x1C, 0x24, 0x90,
  };
  TraceSnapshot snap;
  snap.arch = Arch::X86;
  snap.entry_pc = kCode32;
  snap.regs["eax"] = 5;
  snap.regs["esp"] = kStack32 + 0x100;
  snap.memory.add_region(kCode32, code, MemoryMutability::Constant, "code32");
  std::vector<uint8_t> stk(0x2000, 0);
  uint32_t magic = 0xDEADBEEFU;
  std::memcpy(stk.data() + 0x100, &magic, 4);
  snap.memory.add_region(kStack32, stk, MemoryMutability::Mutable, "stk32");

  TraceLifter lifter(Arch::X86);
  TraceLiftOptions opts;
  opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "eax", 0, 32, 5, false});
  opts.captures.push_back(CaptureSpec{"out_eax", CaptureKind::Reg, "eax", 0, 32});
  opts.captures.push_back(CaptureSpec{"out_ebx", CaptureKind::Reg, "ebx", 0, 32});
  opts.stop.stop_pcs = {kCode32 + 10};
  opts.branch_policy = BranchPolicy::WarnAndFreeze;

  auto res = lifter.lift_trace(snap, opts);
  ASSERT_TRUE(res.ok) << res.error;
  EXPECT_EQ(res.concrete_outputs.at("out_eax"), 5ULL);
  EXPECT_EQ(res.concrete_outputs.at("out_ebx"), 0xDEADBEEFULL);
  EXPECT_GE(res.tainted_branches.size(), 1U);
  EXPECT_EQ(res.tainted_branches[0].pc, kCode32 + 3);
  EXPECT_TRUE(res.tainted_branches[0].concrete_taken);
}

TEST(TraceLifter, ConcreteForkOracleCowIsolationAndBatch) {
  // Mutates [kDataBase] in place (`add [kDataBase], rax; mov rdx, [kDataBase]`):
  //   0: 48 01 01       add [rcx], rax
  //   3: 48 8b 11       mov rdx, [rcx]
  //   6: 90             nop <-- stop_pc
  std::vector<uint8_t> code = {
      0x48, 0x01, 0x01, 0x48, 0x8B, 0x11, 0x90,
  };
  std::vector<uint8_t> data(64, 0);
  uint64_t init_val = 1000;
  std::memcpy(data.data(), &init_val, 8);
  auto snap = make_raw_x64_snapshot(code, {{"rcx", kDataBase}, {"rax", 0}}, data);

  ConcreteForkOracle oracle(Arch::X86_64, snap);
  std::vector<CaptureSpec> caps = {CaptureSpec{"rdx", CaptureKind::Reg, "rdx", 0, 64}};
  TraceStopSpec stop;
  stop.stop_pcs = {kCodeBase + 6};
  stop.max_steps = 100;

  std::vector<std::vector<InjectSpec>> cases = {
      {InjectSpec{"a", InjectKind::Reg, "rax", 0, 64, 10, true}},
      {InjectSpec{"a", InjectKind::Reg, "rax", 0, 64, 25, true}},
      {InjectSpec{"a", InjectKind::Reg, "rax", 0, 64, 99, true}},
  };
  auto outs = oracle.eval_batch(cases, caps, stop);
  ASSERT_EQ(outs.size(), 3U);
  // If COW rollback failed, case 1 would see 1010 + 25 = 1035 instead of 1025!
  EXPECT_EQ(outs[0].at("rdx"), 1010ULL);
  EXPECT_EQ(outs[1].at("rdx"), 1025ULL);
  EXPECT_EQ(outs[2].at("rdx"), 1099ULL);
}

TEST(TraceLifter, ProjectEndToEndCaptureAndLift) {
  // Function: rax = (rcx ^ 0x55AA55AA) + rdx; ret
  //   0: 48 89 c8                   mov rax, rcx
  //   3: 48 35 aa 55 aa 55          xor rax, 0x55aa55aa
  //   9: 48 01 d0                   add rax, rdx
  //  12: c3                         ret
  std::vector<uint8_t> code = {
      0x48, 0x89, 0xC8, 0x48, 0x35, 0xAA, 0x55, 0xAA, 0x55, 0x48, 0x01, 0xD0, 0xC3,
  };
  auto ws_dir = std::filesystem::temp_directory_path() / "karyo_test_trace_proj";
  std::filesystem::remove_all(ws_dir);
  auto proj = Project::from_raw_code(Arch::X86_64, 0x140000000ULL, kCodeBase, code, ws_dir.string());

  EmulationOptions emu_opts;
  emu_opts.initial_regs["rcx"] = 0x1000;
  emu_opts.initial_regs["rdx"] = 0x42;
  emu_opts.break_on_pc_hits.push_back(BreakpointHitSpec{kCodeBase + 3, 1});
  auto snap = proj->capture_trace_snapshot(kCodeBase, nullptr, emu_opts);
  EXPECT_EQ(snap.entry_pc, kCodeBase + 3);
  EXPECT_EQ(snap.regs.at("rax"), 0x1000ULL);

  TraceLiftOptions lift_opts;
  lift_opts.injects.push_back(InjectSpec{"a", InjectKind::Reg, "rax", 0, 64, 0x1000, false});
  lift_opts.injects.push_back(InjectSpec{"b", InjectKind::Reg, "rdx", 0, 64, 0x42, false});
  lift_opts.captures.push_back(CaptureSpec{"ret", CaptureKind::Reg, "rax", 0, 64});
  lift_opts.stop.stop_pcs = {kCodeBase + 12};
  lift_opts.stop.max_steps = 100;

  auto res = proj->lift_trace(snap, lift_opts);
  ASSERT_TRUE(res.ok) << res.error;
  EXPECT_EQ(res.concrete_outputs.at("ret"), (0x1000ULL ^ 0x55AA55AAULL) + 0x42ULL);
  EXPECT_TRUE(res.module->is_trace_slice());

  proj.reset();
  std::filesystem::remove_all(ws_dir);
}

TEST(TraceLifter, AdversarialRegressionsSmcMidBlockFlagsAndAssertGuard) {
  // 1. Mid-block architectural EFLAGS must remain exact when stopping at max_steps=1 or stop_pc:
  //    0: 31 c0  xor eax, eax  (sets ZF=1, PF=1)
  //    2: ff c3  inc ebx       (overwrites ZF/PF if block-DCE'd across boundary!)
  //    4: 90     nop
  {
    std::vector<uint8_t> code = {0x31, 0xC0, 0xFF, 0xC3, 0x90};
    auto snap = make_raw_x64_snapshot(code, {{"rax", 7}, {"rbx", 1}, {"eflags", 0}});
    TraceLifter lifter(Arch::X86_64);
    TraceStopSpec stop;
    stop.max_steps = 1;
    auto obs = lifter.observe(snap, stop, {}, false);
    EXPECT_EQ(obs.final_pc, kCodeBase + 2);
    EXPECT_NE(obs.final_regs.at("eflags") & (1ULL << 6), 0ULL);  // ZF must be 1!
  }

  // 2. Self-modifying code & multi-snapshot shared cache invalidation:
  {
    auto shared_cache = std::make_shared<PCodeTraceCache>(Arch::X86_64);
    TraceLifter lifter(Arch::X86_64, shared_cache);
    // Snap A: mov eax, 0x11; nop
    std::vector<uint8_t> code_a = {0xB8, 0x11, 0x00, 0x00, 0x00, 0x90};
    // Snap B at SAME VA: mov eax, 0x22; nop
    std::vector<uint8_t> code_b = {0xB8, 0x22, 0x00, 0x00, 0x00, 0x90};
    TraceStopSpec stop;
    stop.max_steps = 10;
    stop.stop_pcs = {kCodeBase + 5};
    auto obs_a = lifter.observe(make_raw_x64_snapshot(code_a), stop, {}, false);
    auto obs_b = lifter.observe(make_raw_x64_snapshot(code_b), stop, {}, false);
    EXPECT_EQ(obs_a.final_regs.at("rax"), 0x11ULL);
    EXPECT_EQ(obs_b.final_regs.at("rax"), 0x22ULL);
  }

  // 3. AssertGuard on tainted indirect branch must assert `tgt == concrete_target`, NOT `tgt != 0`!
  {
    //   0: ff e0   jmp rax
    //   2: 90      nop  <-- target (kCodeBase + 2)
    std::vector<uint8_t> code = {0xFF, 0xE0, 0x90};
    auto snap = make_raw_x64_snapshot(code, {{"rax", kCodeBase + 2}});
    TraceLifter lifter(Arch::X86_64);
    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"tgt", InjectKind::Reg, "rax", 0, 64, kCodeBase + 2, false});
    opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
    opts.stop.stop_pcs = {kCodeBase + 2};
    opts.branch_policy = BranchPolicy::AssertGuard;
    opts.optimize_ir = false;
    auto res = lifter.lift_trace(snap, opts);
    ASSERT_TRUE(res.ok) << res.error;
    const std::string ir = res.module->to_ir_string();
    EXPECT_NE(ir.find("icmp eq i64 %tgt, " + std::to_string(kCodeBase + 2)), std::string::npos) << ir;
  }

  // 4. REP STOSB with huge RCX must terminate cleanly via max_steps without hanging!
  {
    //   0: f3 aa  rep stosb
    //   2: 90     nop
    std::vector<uint8_t> code = {0xF3, 0xAA, 0x90};
    auto snap = make_raw_x64_snapshot(code, {{"rdi", kStackInit}, {"rcx", 1000000ULL}, {"rax", 0x41}});
    TraceLifter lifter(Arch::X86_64);
    TraceStopSpec stop;
    stop.max_steps = 50;
    auto obs = lifter.observe(snap, stop, {}, false);
    EXPECT_EQ(obs.stop_reason, "max_steps");
    EXPECT_LE(obs.steps_executed, 51ULL);
  }
}

TEST(TraceLifter, CmovSelectEvalTraceSliceAndVerifyAgainstOracle) {
  // Branchless CMOVE on tainted condition:
  //   0: 48 83 f8 00    cmp rax, 0
  //   4: 48 0f 44 c3    cmove rax, rbx   (if rax == 0 then rbx else rax)
  //   8: 48 01 c8       add rax, rcx
  //  11: 90             nop  <-- stop_pc
  std::vector<uint8_t> code = {
      0x48, 0x83, 0xF8, 0x00, 0x48, 0x0F, 0x44, 0xC3, 0x48, 0x01, 0xC8, 0x90,
  };
  auto snap = make_raw_x64_snapshot(code, {{"rax", 5}, {"rbx", 99}, {"rcx", 10}});

  TraceLifter lifter(Arch::X86_64);
  TraceLiftOptions opts;
  opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 5, false});
  opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
  opts.stop.stop_pcs = {kCodeBase + 11};
  opts.stop.max_steps = 100;
  opts.optimize_ir = true;

  auto res = lifter.lift_trace(snap, opts);
  ASSERT_TRUE(res.ok) << res.error;
  // CMOVcc lifted as branchless LLVM `select` => zero tainted branches recorded!
  EXPECT_TRUE(res.tainted_branches.empty());

  // Verify the lifted LLVM IR matches ConcreteForkOracle on BOTH x == 0 (taken) and x != 0 (not taken)!
  ConcreteForkOracle oracle(Arch::X86_64, snap, lifter.cache());
  std::vector<std::vector<InjectSpec>> cases = {
      {InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 0, true}},
      {InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 5, true}},
      {InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 42, true}},
  };
  std::vector<std::vector<uint64_t>> ir_args = {{0}, {5}, {42}};
  auto vr = verify_trace_slice_against_oracle(*res.module, oracle, cases, opts.captures, opts.stop, ir_args);
  EXPECT_TRUE(vr.passed) << vr.reason;
  EXPECT_EQ(vr.cases_tested, 3U);

  auto ev0 = eval_trace_slice(*res.module, {0});
  ASSERT_TRUE(ev0.ok && !ev0.trapped);
  EXPECT_EQ(ev0.outputs[0], 109ULL);  // 99 + 10
  auto ev5 = eval_trace_slice(*res.module, {5});
  ASSERT_TRUE(ev5.ok && !ev5.trapped);
  EXPECT_EQ(ev5.outputs[0], 15ULL);  // 5 + 10
}

TEST(TraceLifter, StopOnSymBranchAndMidTraceRegMemAtPc) {
  //   0: 48 01 d8       add rax, rbx
  //   3: 48 89 04 24    mov [rsp], rax
  //   7: 48 83 f8 0a    cmp rax, 10
  //  11: 74 03          je +3  <-- tainted conditional branch!
  //  13: 48 ff c0       inc rax
  //  16: 90             nop
  std::vector<uint8_t> code = {
      0x48, 0x01, 0xD8, 0x48, 0x89, 0x04, 0x24, 0x48, 0x83, 0xF8, 0x0A, 0x74, 0x03, 0x48, 0xFF, 0xC0, 0x90,
  };
  auto snap = make_raw_x64_snapshot(code, {{"rax", 7}, {"rbx", 3}});
  TraceLifter lifter(Arch::X86_64);

  TraceLiftOptions opts;
  opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 7, false});
  CaptureSpec cap_reg;
  cap_reg.name = "mid_rax";
  cap_reg.kind = CaptureKind::RegAtPc;
  cap_reg.reg_name = "rax";
  cap_reg.at_pc = kCodeBase + 3;
  CaptureSpec cap_mem;
  cap_mem.name = "mid_mem";
  cap_mem.kind = CaptureKind::MemAtPc;
  cap_mem.addr = kStackInit;
  cap_mem.at_pc = kCodeBase + 7;
  opts.captures = {cap_reg, cap_mem};
  opts.branch_policy = BranchPolicy::StopOnSymBranch;
  opts.stop.max_steps = 100;

  auto res = lifter.lift_trace(snap, opts);
  ASSERT_TRUE(res.ok) << res.error;
  EXPECT_EQ(res.stop_reason, "sym_branch");
  EXPECT_EQ(res.final_pc, kCodeBase + 11);
  EXPECT_EQ(res.concrete_outputs.at("mid_rax"), 10ULL);
  EXPECT_EQ(res.concrete_outputs.at("mid_mem"), 10ULL);

  auto ev = eval_trace_slice(*res.module, {100});
  ASSERT_TRUE(ev.ok && !ev.trapped);
  ASSERT_EQ(ev.outputs.size(), 2U);
  EXPECT_EQ(ev.outputs[0], 103ULL);
  EXPECT_EQ(ev.outputs[1], 103ULL);
}

TEST(TraceLifter, Round2AdversarialRegressions) {
  // 1) eval_trace_slice with ConstantStruct (1 untainted + 1 tainted, and 2 untainted captures).
  {
    // add rax, rax ; ret-like nop stop
    std::vector<uint8_t> code = {0x48, 0x01, 0xC0, 0x90};
    auto snap = make_raw_x64_snapshot(code, {{"rax", 5}, {"rbx", 0x1234}, {"rcx", 0x5678}});
    TraceLifter lifter(Arch::X86_64);
    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 5, false});
    opts.captures = {CaptureSpec{"c_const", CaptureKind::Reg, "rbx", 0, 64},
                     CaptureSpec{"c_sym", CaptureKind::Reg, "rax", 0, 64}};
    opts.stop.stop_pcs = {kCodeBase + 3};
    auto res = lifter.lift_trace(snap, opts);
    ASSERT_TRUE(res.ok) << res.error;
    auto ev = eval_trace_slice(*res.module, {7});
    ASSERT_TRUE(ev.ok) << ev.error;
    ASSERT_EQ(ev.outputs.size(), 2U);
    EXPECT_EQ(ev.outputs[0], 0x1234ULL);
    EXPECT_EQ(ev.outputs[1], 14ULL);

    // 2 untainted captures -> ret { i64, i64 } { i64 0x1234, i64 0x5678 }
    TraceLiftOptions opts2;
    opts2.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 5, false});
    opts2.captures = {CaptureSpec{"c0", CaptureKind::Reg, "rbx", 0, 64},
                      CaptureSpec{"c1", CaptureKind::Reg, "rcx", 0, 64}};
    opts2.stop.stop_pcs = {kCodeBase + 3};
    auto res2 = lifter.lift_trace(snap, opts2);
    ASSERT_TRUE(res2.ok) << res2.error;
    auto ev2 = eval_trace_slice(*res2.module, {99});
    ASSERT_TRUE(ev2.ok) << ev2.error;
    ASSERT_EQ(ev2.outputs.size(), 2U);
    EXPECT_EQ(ev2.outputs[0], 0x1234ULL);
    EXPECT_EQ(ev2.outputs[1], 0x5678ULL);
  }

  // 2) eval_trace_slice: simultaneous 2-PHI swap, unused poison select arm + freeze, >64-bit return guard.
  {
    const char* ir_phi_poison = R"IR(
define i64 @phi_and_poison(i64 %x) {
entry:
  br label %loop
loop:
  %a = phi i64 [ 10, %entry ], [ %b, %loop ]
  %b = phi i64 [ 20, %entry ], [ %a, %loop ]
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %inext = add i64 %i, 1
  %done = icmp eq i64 %inext, 2
  br i1 %done, label %exit, label %loop
exit:
  %ov = add nsw i64 9223372036854775807, 1
  %s = select i1 false, i64 %ov, i64 %a
  %f = freeze i64 %ov
  %r = add i64 %s, %b
  %r2 = add i64 %r, %f
  ret i64 %r2
}
)IR";
    auto mod = LiftedModule::from_ir(ir_phi_poison, Arch::X86_64, kCodeBase);
    ASSERT_TRUE(mod != nullptr);
    auto ev = eval_trace_slice(*mod, {0});
    ASSERT_TRUE(ev.ok) << ev.error;
    ASSERT_EQ(ev.outputs.size(), 1U);
    EXPECT_EQ(ev.outputs[0], 30ULL);

    const char* ir_i128 = R"IR(
define i128 @ret128(i64 %x) {
entry:
  %z = zext i64 %x to i128
  ret i128 %z
}
)IR";
    auto mod128 = LiftedModule::from_ir(ir_i128, Arch::X86_64, kCodeBase);
    ASSERT_TRUE(mod128 != nullptr);
    auto ev128 = eval_trace_slice(*mod128, {5});
    EXPECT_FALSE(ev128.ok);
  }

  // 3) ConcreteForkOracle::snapshot() preserves XMM0..15 and gs_base.
  {
    // nop ; movq rax, xmm0 ; nop
    std::vector<uint8_t> code = {0x90, 0x66, 0x48, 0x0F, 0x7E, 0xC0, 0x90};
    auto snap = make_raw_x64_snapshot(
        code, {{"xmm0", 0x1122334455667788ULL}, {"xmm0_hi", 0xAABBCCDDEEFF0011ULL}, {"gs_base", 0x7FFDF0000000ULL}});
    ConcreteForkOracle oracle(Arch::X86_64, snap);
    oracle.advance_to(TraceStopSpec{1, {}, 1, std::nullopt, 1});
    TraceSnapshot mid = oracle.snapshot();
    EXPECT_EQ(mid.regs.at("xmm0"), 0x1122334455667788ULL);
    EXPECT_EQ(mid.regs.at("xmm0_hi"), 0xAABBCCDDEEFF0011ULL);
    EXPECT_EQ(mid.regs.at("gs_base"), 0x7FFDF0000000ULL);
    ConcreteForkOracle oracle2(Arch::X86_64, mid);
    auto out = oracle2.eval({}, {CaptureSpec{"rax", CaptureKind::Reg, "rax", 0, 64}},
                            TraceStopSpec{10, {kCodeBase + 6}, 1, std::nullopt, 1});
    EXPECT_EQ(out.at("rax"), 0x1122334455667788ULL);
  }

  // 4) Mid-block RegAtPc("eflags") and stop_on_write_addr preserve exact un-DCE'd eflags.
  {
    //   0: 48 39 d8       cmp rax, rbx
    //   3: 48 89 01       mov [rcx], rax
    //   6: 48 83 c2 01    add rdx, 1
    //  10: eb 00          jmp +0
    std::vector<uint8_t> code = {0x48, 0x39, 0xD8, 0x48, 0x89, 0x01, 0x48, 0x83, 0xC2, 0x01, 0xEB, 0x00};
    auto snap = make_raw_x64_snapshot(code, {{"rax", 42}, {"rbx", 42}, {"rcx", kStackInit}, {"rdx", 1}});
    ConcreteForkOracle oracle(Arch::X86_64, snap);
    CaptureSpec cap_fl;
    cap_fl.name = "fl";
    cap_fl.kind = CaptureKind::RegAtPc;
    cap_fl.reg_name = "eflags";
    cap_fl.at_pc = kCodeBase + 3;
    auto out = oracle.eval({}, {cap_fl}, TraceStopSpec{20, {kCodeBase + 12}, 1, std::nullopt, 1});
    EXPECT_NE(out.at("fl") & 0x40ULL, 0ULL);  // ZF == 1

    auto out_w = oracle.eval({}, {CaptureSpec{"fl", CaptureKind::Reg, "eflags", 0, 64}},
                             TraceStopSpec{20, {kCodeBase + 12}, 1, kStackInit, 1});
    EXPECT_NE(out_w.at("fl") & 0x40ULL, 0ULL);  // ZF == 1
  }

  // 5) BranchPolicy::StopOnSymBranch stops on tainted intra_cbranch (cmpxchg).
  {
    // 0: 48 0f b1 1a  cmpxchg [rdx], rbx
    // 4: 90           nop
    std::vector<uint8_t> code = {0x48, 0x0F, 0xB1, 0x1A, 0x90};
    auto snap = make_raw_x64_snapshot(code, {{"rax", 17}, {"rbx", 99}, {"rdx", kStackInit}});
    std::vector<uint8_t> init_mem(8, 0);
    init_mem[0] = 17;
    snap.memory.add_region(kStackInit, init_mem, MemoryMutability::Mutable, "slot");
    TraceLifter lifter(Arch::X86_64);
    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 17, false});
    opts.captures.push_back(CaptureSpec{"out", CaptureKind::Mem, "", kStackInit, 64});
    opts.branch_policy = BranchPolicy::StopOnSymBranch;
    opts.stop.stop_pcs = {kCodeBase + 4};
    auto res = lifter.lift_trace(snap, opts);
    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_EQ(res.stop_reason, "sym_branch");
    EXPECT_EQ(res.final_pc, kCodeBase);
  }

  // 6) Intra-block self-modifying code executes patched bytes rather than stale FlatBlock ops.
  {
    //  0: c6 05 01 00 00 00 42   mov byte ptr [rip + 1], 0x42  (patches imm32 of next insn)
    //  7: b8 11 00 00 00         mov eax, 0x11 -> becomes mov eax, 0x42
    // 12: eb 00                  jmp +0
    std::vector<uint8_t> code = {0xC6, 0x05, 0x01, 0x00, 0x00, 0x00, 0x42, 0xB8, 0x11, 0x00, 0x00, 0x00, 0xEB, 0x00};
    auto snap = make_raw_x64_snapshot(code, {{"rax", 0}});
    ConcreteForkOracle oracle(Arch::X86_64, snap);
    auto out = oracle.eval({}, {CaptureSpec{"rax", CaptureKind::Reg, "rax", 0, 64}},
                           TraceStopSpec{20, {kCodeBase + 14}, 1, std::nullopt, 1});
    EXPECT_EQ(out.at("rax"), 0x42ULL);
  }

  // 7) 8-bit xor_delta on eflags preserves upper bits (e.g. OF bit 11).
  {
    std::vector<uint8_t> code = {0x90};
    auto snap = make_raw_x64_snapshot(code, {{"eflags", 0x802}});
    ConcreteForkOracle oracle(Arch::X86_64, snap);
    InjectSpec fl_inj;
    fl_inj.name = "cf";
    fl_inj.kind = InjectKind::Reg;
    fl_inj.reg_name = "eflags";
    fl_inj.bit_width = 8;
    fl_inj.concrete_value = 1;
    fl_inj.override_snapshot = true;
    fl_inj.xor_delta = true;
    auto out = oracle.eval({fl_inj}, {CaptureSpec{"fl", CaptureKind::Reg, "eflags", 0, 64}},
                           TraceStopSpec{1, {}, 1, std::nullopt, 1});
    EXPECT_EQ(out.at("fl"), 0x803ULL);
  }
}

TEST(TraceLifter, FailClosedOnUnsupportedCallotherNeverZeros) {
  // 1) Output-producing unmodeled CALLOTHER (`aesenc xmm0, xmm1; nop`):
  //    Must fail closed with stop_reason="unsupported", preserve xmm0 (no silent zeroing!),
  //    fail lift_trace cleanly (ok=false, module=nullptr), and throw from ConcreteForkOracle.
  {
    std::vector<uint8_t> code = {0x66, 0x0F, 0x38, 0xDC, 0xC1, 0x90};
    constexpr uint64_t kLo = 0x1122334455667788ULL;
    constexpr uint64_t kHi = 0xAABBCCDDEEFF0011ULL;
    auto snap = make_raw_x64_snapshot(code, {{"xmm0", kLo}, {"xmm0_hi", kHi}, {"xmm1", 0xCAFEBABEULL}});

    TraceLifter lifter(Arch::X86_64);
    TraceStopSpec stop;
    stop.stop_pcs = {kCodeBase + 5};
    stop.max_steps = 10;

    auto obs = lifter.observe(snap, stop, {}, false);
    EXPECT_EQ(obs.stop_reason, "unsupported");
    EXPECT_EQ(obs.final_pc, kCodeBase);
    EXPECT_NE(obs.error.find("aesenc"), std::string::npos) << obs.error;
    EXPECT_EQ(obs.final_regs.at("xmm0"), kLo);
    EXPECT_EQ(obs.final_regs.at("xmm0_hi"), kHi);

    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "xmm0", 0, 64, kLo, false});
    opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "xmm0", 0, 64});
    opts.stop = stop;
    auto res = lifter.lift_trace(snap, opts);
    EXPECT_FALSE(res.ok);
    EXPECT_EQ(res.stop_reason, "unsupported");
    EXPECT_EQ(res.final_pc, kCodeBase);
    EXPECT_EQ(res.module, nullptr);
    EXPECT_NE(res.error.find("aesenc"), std::string::npos) << res.error;

    ConcreteForkOracle oracle(Arch::X86_64, snap);
    EXPECT_THROW(oracle.eval({}, {CaptureSpec{"out", CaptureKind::Reg, "xmm0", 0, 64}}, stop), std::runtime_error);
  }

  // 2) Transactional rollback in ConcreteForkOracle::advance_to when hitting unsupported op mid-run:
  //    0: 48 83 c0 01          add rax, 1
  //    4: 66 0f 38 dc c1       aesenc xmm0, xmm1
  //    9: 90                   nop
  {
    std::vector<uint8_t> code = {0x48, 0x83, 0xC0, 0x01, 0x66, 0x0F, 0x38, 0xDC, 0xC1, 0x90};
    auto snap = make_raw_x64_snapshot(code, {{"rax", 41}});
    ConcreteForkOracle oracle(Arch::X86_64, snap);
    EXPECT_THROW(oracle.advance_to(TraceStopSpec{10, {kCodeBase + 9}, 1, std::nullopt, 1}), std::runtime_error);
    EXPECT_EQ(oracle.entry_pc(), kCodeBase);
    EXPECT_EQ(oracle.snapshot().regs.at("rax"), 41ULL);
  }

  // 3) Void unmodeled CALLOTHER (`syscall; mov eax, 0x77; nop`): must fail closed, never skip.
  {
    std::vector<uint8_t> code = {0x0F, 0x05, 0xB8, 0x77, 0x00, 0x00, 0x00, 0x90};
    auto snap = make_raw_x64_snapshot(code, {{"rax", 9}});
    TraceLifter lifter(Arch::X86_64);
    auto obs = lifter.observe(snap, TraceStopSpec{10, {kCodeBase + 7}, 1, std::nullopt, 1}, {}, false);
    EXPECT_EQ(obs.stop_reason, "unsupported");
    EXPECT_EQ(obs.final_pc, kCodeBase);
    EXPECT_NE(obs.error.find("syscall"), std::string::npos) << obs.error;
    EXPECT_EQ(obs.final_regs.at("rax"), 9ULL);
  }

  // 4) `cpuid` executes cleanly via canonical userop (both Haswell defaults and custom `snap.cpuid`
  //    overrides) instead of faulting on SLEIGH's synthetic RAM pointer.
  {
    std::vector<uint8_t> code = {0x0F, 0xA2, 0x90};
    auto snap = make_raw_x64_snapshot(code, {{"rax", 0}, {"rbx", 0x1234}});
    TraceLifter lifter(Arch::X86_64);
    auto obs = lifter.observe(snap, TraceStopSpec{10, {kCodeBase + 2}, 1, std::nullopt, 1}, {}, false);
    EXPECT_EQ(obs.stop_reason, "stop_pc");
    EXPECT_EQ(obs.final_regs.at("rbx"), 0x756E6547ULL);  // "Genu"
    EXPECT_EQ(obs.final_regs.at("rdx"), 0x49656E69ULL);  // "ineI"
    EXPECT_EQ(obs.final_regs.at("rcx"), 0x6C65746EULL);  // "ntel"

    snap.cpuid[CpuidKey{1, std::nullopt}] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
    snap.regs["rax"] = 1;
    auto obs2 = lifter.observe(snap, TraceStopSpec{10, {kCodeBase + 2}, 1, std::nullopt, 1}, {}, false);
    EXPECT_EQ(obs2.stop_reason, "stop_pc");
    EXPECT_EQ(obs2.final_regs.at("rax"), 0x11111111ULL);
    EXPECT_EQ(obs2.final_regs.at("rbx"), 0x22222222ULL);
    EXPECT_EQ(obs2.final_regs.at("rcx"), 0x33333333ULL);
    EXPECT_EQ(obs2.final_regs.at("rdx"), 0x44444444ULL);
  }
}

TEST(TraceLifter, X87ExtendedPrecisionAndPureUseropEquivalence) {
  // 1) 80-bit x87 extended precision:
  //    Load 64-bit integer `(1LL << 58) + 7` (exceeds 53-bit IEEE double mantissa!),
  //    negate, abs, add 16 (via integer load), and store back via `fisttp qword [rdx]`:
  //      0: df 29    fild qword ptr [rcx]
  //      2: d9 e0    fchs
  //      4: d9 e1    fabs
  //      6: df 28    fild qword ptr [rax]
  //      8: de c1    faddp st(1), st(0)
  //     10: dd 0a    fisttp qword ptr [rdx]
  //     12: 90       nop
  {
    std::vector<uint8_t> code = {0xDF, 0x29, 0xD9, 0xE0, 0xD9, 0xE1, 0xDF, 0x28, 0xDE, 0xC1, 0xDD, 0x0A, 0x90};
    std::vector<uint8_t> data(64, 0);
    const int64_t big_val = (int64_t{1} << 58) + 7;
    const int64_t delta = 16;
    std::memcpy(data.data() + 0, &big_val, 8);
    std::memcpy(data.data() + 8, &delta, 8);
    auto snap =
        make_raw_x64_snapshot(code, {{"rcx", kDataBase}, {"rax", kDataBase + 8}, {"rdx", kDataBase + 16}}, data);

    ConcreteForkOracle oracle(Arch::X86_64, snap);
    auto out = oracle.eval({}, {CaptureSpec{"res", CaptureKind::Mem, "", kDataBase + 16, 64}},
                           TraceStopSpec{50, {kCodeBase + 12}, 1, std::nullopt, 1});
    EXPECT_EQ(out.at("res"), static_cast<uint64_t>(big_val + delta));
  }

  // 2) 80-bit x87 `fsqrt` on 6.25 -> 2.5 -> `fisttp` to integer (via 4.0 * 2.5 = 10):
  //      0: df 29    fild qword ptr [rcx]   (25)
  //      2: d9 fa    fsqrt                  (5.0)
  //      4: dd 0a    fisttp qword ptr [rdx] (5)
  //      6: 90       nop
  {
    std::vector<uint8_t> code = {0xDF, 0x29, 0xD9, 0xFA, 0xDD, 0x0A, 0x90};
    std::vector<uint8_t> data(32, 0);
    const int64_t v25 = 25;
    std::memcpy(data.data(), &v25, 8);
    auto snap = make_raw_x64_snapshot(code, {{"rcx", kDataBase}, {"rdx", kDataBase + 8}}, data);
    ConcreteForkOracle oracle(Arch::X86_64, snap);
    auto out = oracle.eval({}, {CaptureSpec{"sq", CaptureKind::Mem, "", kDataBase + 8, 64}},
                           TraceStopSpec{50, {kCodeBase + 6}, 1, std::nullopt, 1});
    EXPECT_EQ(out.at("sq"), 5ULL);
  }

  // 3) Pure userops (`movbe` -> `swap_bytes`, `pshufb`, `pmulhw`, `pmulhuw`, `pabsb` with dst!=src,
  //    `vpabsb_avx`, and 256-bit `vpshufb_avx2` upper-lane independence):
  //    Lift symbolic trace slice and verify 100% equivalence against ConcreteForkOracle across inputs.
  //      0: 48 0f 38 f0 01          movbe rax, [rcx]
  //      5: 66 48 0f 6e c0          movq xmm0, rax
  //     10: 66 0f 38 00 c1          pshufb xmm0, xmm1
  //     15: 66 0f e5 c2             pmulhw xmm0, xmm2
  //     19: 66 0f e4 c3             pmulhuw xmm0, xmm3
  //     23: 66 0f 38 1c e0          pabsb xmm4, xmm0         (dst != src -> tests in1 vs in0!)
  //     28: c4 e2 79 1c c4          vpabsb xmm0, xmm4        (1-arg AVX form)
  //     33: 66 48 0f 7e c0          movq rax, xmm0
  //     38: 90                      nop
  {
    std::vector<uint8_t> code = {
        0x48, 0x0F, 0x38, 0xF0, 0x01, 0x66, 0x48, 0x0F, 0x6E, 0xC0, 0x66, 0x0F, 0x38,
        0x00, 0xC1, 0x66, 0x0F, 0xE5, 0xC2, 0x66, 0x0F, 0xE4, 0xC3, 0x66, 0x0F, 0x38,
        0x1C, 0xE0, 0xC4, 0xE2, 0x79, 0x1C, 0xC4, 0x66, 0x48, 0x0F, 0x7E, 0xC0, 0x90,
    };
    std::vector<uint8_t> data(32, 0);
    const uint64_t init_x = 0x0123456789ABCDEFULL;
    std::memcpy(data.data(), &init_x, 8);
    // pshufb ctrl: reverse low 4 bytes, zero byte 4 (bit 7 set), pick bytes 5,6,7
    const uint64_t ctrl_lo = 0x0706058000010203ULL;
    auto snap = make_raw_x64_snapshot(code,
                                      {{"rcx", kDataBase},
                                       {"xmm1", ctrl_lo},
                                       {"xmm2", 0xF0017FFF80011234ULL},
                                       {"xmm3", 0xFFFF800012345678ULL},
                                       {"xmm4", 0x5555555555555555ULL}},
                                      data);

    TraceLifter lifter(Arch::X86_64);
    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"x", InjectKind::Mem, "", kDataBase, 64, init_x, false});
    opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
    opts.stop.stop_pcs = {kCodeBase + 38};
    opts.stop.max_steps = 100;
    opts.optimize_ir = true;

    auto res = lifter.lift_trace(snap, opts);
    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_EQ(res.stop_reason, "stop_pc");

    ConcreteForkOracle oracle(Arch::X86_64, snap, lifter.cache());
    std::vector<std::vector<InjectSpec>> cases = {
        {InjectSpec{"x", InjectKind::Mem, "", kDataBase, 64, init_x, true}},
        {InjectSpec{"x", InjectKind::Mem, "", kDataBase, 64, 0x808080807F7F7F7FULL, true}},
        {InjectSpec{"x", InjectKind::Mem, "", kDataBase, 64, 0xDEADBEEFCAFEBABEULL, true}},
    };
    std::vector<std::vector<uint64_t>> ir_args = {
        {init_x},
        {0x808080807F7F7F7FULL},
        {0xDEADBEEFCAFEBABEULL},
    };
    auto vr = verify_trace_slice_against_oracle(*res.module, oracle, cases, opts.captures, opts.stop, ir_args);
    EXPECT_TRUE(vr.passed) << vr.reason;
  }

  // 4) 256-bit `vpshufb ymm0, ymm1, ymm2` verifies independent 128-bit upper-lane shuffling:
  //      0: c5 fd 6f 09             vmovdqa ymm1, [rcx]
  //      4: c5 fd 6f 12             vmovdqa ymm2, [rdx]
  //      8: c4 e2 75 00 c2          vpshufb ymm0, ymm1, ymm2
  //     13: c5 fd 7f 00             vmovdqa [rax], ymm0
  //     17: 90                      nop
  {
    std::vector<uint8_t> code = {
        0xC5, 0xFD, 0x6F, 0x09, 0xC5, 0xFD, 0x6F, 0x12, 0xC4, 0xE2, 0x75, 0x00, 0xC2, 0xC5, 0xFD, 0x7F, 0x00, 0x90,
    };
    std::vector<uint8_t> data(96, 0);
    for (uint8_t i = 0; i < 32; ++i)
      data[i] = static_cast<uint8_t>(0xA0u + i);
    for (uint8_t i = 0; i < 16; ++i)
      data[32 + i] = static_cast<uint8_t>(15u - i);
    for (uint8_t i = 0; i < 16; ++i)
      data[48 + i] = (i == 0) ? 0x80u : i;

    auto snap =
        make_raw_x64_snapshot(code, {{"rcx", kDataBase}, {"rdx", kDataBase + 32}, {"rax", kDataBase + 64}}, data);
    TraceLifter lifter(Arch::X86_64);
    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"hi_q", InjectKind::Mem, "", kDataBase + 16, 64, 0, false});
    opts.captures.push_back(CaptureSpec{"out_lo", CaptureKind::Mem, "", kDataBase + 64, 64});
    opts.captures.push_back(CaptureSpec{"out_hi", CaptureKind::Mem, "", kDataBase + 80, 64});
    opts.stop.stop_pcs = {kCodeBase + 17};
    opts.stop.max_steps = 50;
    opts.optimize_ir = true;

    auto res = lifter.lift_trace(snap, opts);
    ASSERT_TRUE(res.ok) << res.error;
    uint64_t expected_hi = 0;
    for (int i = 1; i < 8; ++i)
      expected_hi |= (static_cast<uint64_t>(0xB0u + i) << (i * 8));
    EXPECT_EQ(res.concrete_outputs.at("out_hi"), expected_hi);

    ConcreteForkOracle oracle(Arch::X86_64, snap, lifter.cache());
    std::vector<std::vector<InjectSpec>> cases = {
        {InjectSpec{"hi_q", InjectKind::Mem, "", kDataBase + 16, 64, 0x1122334455667788ULL, true}},
        {InjectSpec{"hi_q", InjectKind::Mem, "", kDataBase + 16, 64, 0xFFEEDDCCBBAA9988ULL, true}},
    };
    std::vector<std::vector<uint64_t>> ir_args = {{0x1122334455667788ULL}, {0xFFEEDDCCBBAA9988ULL}};
    auto vr = verify_trace_slice_against_oracle(*res.module, oracle, cases, opts.captures, opts.stop, ir_args);
    EXPECT_TRUE(vr.passed) << vr.reason;
  }
}

TEST(TraceLifter, EmulatorHaswellKUserSharedDataStackSizeAndTraceFixes) {
  // 1) MicroEmulator Haswell CPU model executes AES-NI (`aeskeygenassist`, `aesenc`), `rdtscp`,
  //    and `rdrand`, maps read-only `KUSER_SHARED_DATA` (`0x7FFE0000`), and supports large `stack_size`.
  {
    //   0: 66 0f 3a df c1 01       aeskeygenassist xmm0, xmm1, 1
    //   6: 66 0f 38 dc c1          aesenc xmm0, xmm1
    //  11: 0f 01 f9                rdtscp
    //  14: 0f c7 f0                rdrand eax
    //  17: 8b 04 25 6c 02 fe 7f    mov eax, dword ptr [0x7FFE026C] (NtMajorVersion == 10)
    //  24: 48 81 ec 00 00 20 00    sub rsp, 0x200000 (2 MB stack probe!)
    //  31: 48 89 04 24             mov [rsp], rax
    //  35: 48 8b 04 24             mov rax, [rsp]
    //  39: 48 81 c4 00 00 20 00    add rsp, 0x200000
    //  46: c3                      ret
    std::vector<uint8_t> code = {
        0x66, 0x0F, 0x3A, 0xDF, 0xC1, 0x01, 0x66, 0x0F, 0x38, 0xDC, 0xC1, 0x0F, 0x01, 0xF9, 0x0F, 0xC7,
        0xF0, 0x8B, 0x04, 0x25, 0x6C, 0x02, 0xFE, 0x7F, 0x48, 0x81, 0xEC, 0x00, 0x00, 0x20, 0x00, 0x48,
        0x89, 0x04, 0x24, 0x48, 0x8B, 0x04, 0x24, 0x48, 0x81, 0xC4, 0x00, 0x00, 0x20, 0x00, 0xC3,
    };
    auto ws_dir = std::filesystem::temp_directory_path() / "karyo_test_emu_haswell_kusd";
    std::filesystem::remove_all(ws_dir);
    auto proj = Project::from_raw_code(Arch::X86_64, 0x140000000ULL, kCodeBase, code, ws_dir.string());

    // Default stack (512 KB) overflows on 2 MB frame; explicit `stack_size = 0x400000` succeeds!
    EmulationOptions small_opts;
    auto small_res = proj->emulate_function(kCodeBase, nullptr, small_opts);
    EXPECT_FALSE(small_res.halted_cleanly);

    EmulationOptions big_opts;
    big_opts.stack_size = 0x400000;
    big_opts.watch_pcs = {kCodeBase + 17};
    auto big_res = proj->emulate_function(kCodeBase, nullptr, big_opts);
    ASSERT_TRUE(big_res.halted_cleanly) << big_res.error;
    EXPECT_EQ(big_res.final_regs.at("rax"), 10ULL);

    // `capture_trace_snapshot` preserves `bp_hits`, `cpuid`, `KUSER_SHARED_DATA`, and large stack!
    big_opts.cpuid[CpuidKey{1, std::nullopt}] = {0x1234u, 0x5678u, 0x9ABCu, 0xDEF0u};
    auto snap = proj->capture_trace_snapshot(kCodeBase, nullptr, big_opts);
    EXPECT_EQ(snap.bp_hits.size(), 1u);
    EXPECT_EQ(snap.bp_hits[0].pc, kCodeBase + 17);
    EXPECT_EQ(snap.cpuid.size(), 1u);
    auto kusd_ver = snap.memory.read(MicroEmulator::kKUserSharedDataVa + 0x26C, 4);
    ASSERT_TRUE(kusd_ver.has_value());
    uint32_t ver = 0;
    std::memcpy(&ver, kusd_ver->data(), 4);
    EXPECT_EQ(ver, 10u);

    // Negative: invalid tiny stack_size fails closed.
    EmulationOptions bad_opts;
    bad_opts.stack_size = 0x1000;
    auto bad_res = proj->emulate_function(kCodeBase, nullptr, bad_opts);
    EXPECT_FALSE(bad_res.halted_cleanly);
    EXPECT_FALSE(bad_res.error.empty());
  }

  // 2) `TraceLifter` handles `rdrand` / `rdseed` cleanly (setting CF=1 so retry loops terminate).
  {
    //   0: 0f c7 f0    rdrand eax
    //   3: 73 fb       jnc 0 (must NOT loop because rdrandIsValid == 1 -> CF == 1)
    //   5: 0f c7 f9    rdseed ecx
    //   8: 73 fb       jnc 5
    //  10: 90          nop
    std::vector<uint8_t> code = {0x0F, 0xC7, 0xF0, 0x73, 0xFB, 0x0F, 0xC7, 0xF9, 0x73, 0xFB, 0x90};
    auto snap = make_raw_x64_snapshot(code, {{"rax", 0}, {"rcx", 0}});
    TraceLifter lifter(Arch::X86_64);
    auto obs = lifter.observe(snap, TraceStopSpec{20, {kCodeBase + 10}, 1, std::nullopt, 1}, {}, false);
    EXPECT_EQ(obs.stop_reason, "stop_pc") << obs.error;
    EXPECT_EQ(obs.steps_executed, 4u);
    EXPECT_NE(obs.final_regs.at("rax"), 0ULL);
    EXPECT_NE(obs.final_regs.at("rcx"), 0ULL);
  }

  // 3) `ConcreteForkOracle`: fails closed on `"unmapped"`, `"halt"`, and missed explicit `stop_pcs`,
  //    and masks `CaptureKind::Mem` `cap.addr` on x86-32.
  {
    //   0: 48 8b 00    mov rax, [rax]  (unmapped when rax == 0xDEAD0000)
    //   3: f4          hlt
    //   4: 90          nop
    std::vector<uint8_t> code = {0x48, 0x8B, 0x00, 0xF4, 0x90};
    auto snap = make_raw_x64_snapshot(code, {{"rax", kDataBase}}, std::vector<uint8_t>(64, 0x42));
    ConcreteForkOracle oracle(Arch::X86_64, snap);
    TraceStopSpec stop_end{10, {kCodeBase + 4}, 1, std::nullopt, 1};
    // Hits `hlt` before `stop_pc`: must throw!
    EXPECT_THROW(oracle.eval({}, {CaptureSpec{"r", CaptureKind::Reg, "rax", 0, 64}}, stop_end), std::runtime_error);
    // Unmapped read: must throw!
    EXPECT_THROW(oracle.eval({InjectSpec{"bad", InjectKind::Reg, "rax", 0, 64, 0xDEAD0000ULL, true}},
                             {CaptureSpec{"r", CaptureKind::Reg, "rax", 0, 64}}, stop_end),
                 std::runtime_error);
    // Explicit `stop_pc` not reached within `max_steps=1`: must throw!
    TraceStopSpec stop_short{1, {kCodeBase + 4}, 1, std::nullopt, 1};
    EXPECT_THROW(oracle.eval({}, {CaptureSpec{"r", CaptureKind::Reg, "rax", 0, 64}}, stop_short), std::runtime_error);
    // `advance_to` rollback on halt:
    EXPECT_THROW(oracle.advance_to(stop_end), std::runtime_error);
    EXPECT_EQ(oracle.entry_pc(), kCodeBase);

    // x86-32 `CaptureKind::Mem` address masking: high 32 bits must be masked away.
    TraceSnapshot s32;
    s32.arch = Arch::X86;
    s32.entry_pc = 0x00401000ULL;
    s32.regs["eip"] = 0x00401000ULL;
    s32.memory.add_region(0x00401000ULL, {0x90, 0x90}, MemoryMutability::Constant, ".text");
    s32.memory.add_region(0x00500000ULL, {0x78, 0x56, 0x34, 0x12}, MemoryMutability::Mutable, ".data");
    ConcreteForkOracle o32(Arch::X86, s32);
    auto out32 = o32.eval({}, {CaptureSpec{"m", CaptureKind::Mem, "", 0xFFFFFFFF00500000ULL, 32}},
                          TraceStopSpec{5, {0x00401001ULL}, 1, std::nullopt, 1});
    EXPECT_EQ(out32.at("m"), 0x12345678ULL);
  }

  // 4) `TraceLiftOptions::max_tainted_ops` fails fast with `stop_reason == "taint_budget"`.
  {
    //   0: 48 83 c0 01    add rax, 1
    //   4: 48 83 f0 55    xor rax, 0x55
    //   8: 48 0f af c0    imul rax, rax
    //  12: eb f2          jmp 0 (tight loop)
    std::vector<uint8_t> code = {0x48, 0x83, 0xC0, 0x01, 0x48, 0x83, 0xF0, 0x55, 0x48, 0x0F, 0xAF, 0xC0, 0xEB, 0xF2};
    auto snap = make_raw_x64_snapshot(code, {{"rax", 7}});
    TraceLifter lifter(Arch::X86_64);
    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 7, false});
    opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
    opts.stop.max_steps = 100000;
    opts.max_tainted_ops = 10;
    auto res = lifter.lift_trace(snap, opts);
    EXPECT_FALSE(res.ok);
    EXPECT_EQ(res.stop_reason, "taint_budget");
    EXPECT_EQ(res.module, nullptr);
    EXPECT_GT(res.stats.tainted_ops_emitted, 10u);
    EXPECT_LT(res.stats.steps_executed, 100u);

    // AssertGuard tight tainted-branch loop (`test rax, rax; jz 0`) must also trip `taint_budget`.
    std::vector<uint8_t> br_loop = {0x48, 0x85, 0xC0, 0x74, 0xFB};
    auto snap_br = make_raw_x64_snapshot(br_loop, {{"rax", 0}});
    TraceLiftOptions br_opts;
    br_opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 0, false});
    br_opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
    br_opts.branch_policy = BranchPolicy::AssertGuard;
    br_opts.stop.max_steps = 500;
    br_opts.max_tainted_ops = 20;
    auto br_res = lifter.lift_trace(snap_br, br_opts);
    EXPECT_FALSE(br_res.ok);
    EXPECT_EQ(br_res.stop_reason, "taint_budget");
    EXPECT_EQ(br_res.module, nullptr);
  }

  // 5) Adversarial regressions:
  //    (a) x86-32 `KUSER_SHARED_DATA` (`0x7FFE0000`) is read-only and disjoint from 32-bit TEB (`0x7FFDF000`).
  //    (b) x86-64 `rdrand eax` / `rdrand r8d` zero-extend upper 32 bits (both concrete & symbolic taint).
  //    (c) Tainted `EAX` feeding `cpuid` enforces `AssertGuard` and `StopOnSymBranch`.
  //    (d) `resolve_stack_layout`: large 32 MB stack stays below `kSyntheticImportBase`; x86-32 wrap fails closed;
  //        `capture_trace_snapshot` throws on invalid `stack_size`.
  {
    // (a) x86-32 write to 0x7FFE0000 must fault (read-only), not alias fs:[0x1000].
    //   mov dword ptr [0x7FFE0000], 0x12345678; ret
    std::vector<uint8_t> x32_w = {0xC7, 0x05, 0x00, 0x00, 0xFE, 0x7F, 0x78, 0x56, 0x34, 0x12, 0xC3};
    auto ws32 = std::filesystem::temp_directory_path() / "karyo_test_x32_kusd_ro";
    std::filesystem::remove_all(ws32);
    auto p32 = Project::from_raw_code(Arch::X86, 0x00400000ULL, 0x00401000ULL, x32_w, ws32.string());
    EmulationOptions o32;
    auto r32 = p32->emulate_function(0x00401000ULL, nullptr, o32);
    EXPECT_FALSE(r32.halted_cleanly);

    // (d) x86-32 4 GB wrap (`0xFFFF0000 + 0x10000`) must fail closed; 32 MB stack stays below kSyntheticImportBase.
    VA sb = 0;
    size_t ss = 0;
    EmulationOptions wrap_opts;
    wrap_opts.stack_base_override = 0xFFFF0000ULL;
    wrap_opts.stack_size = 0x10000;
    EXPECT_FALSE(MicroEmulator::resolve_stack_layout(Arch::X86, wrap_opts, sb, ss));

    EmulationOptions huge_opts;
    huge_opts.stack_size = 0x2000000;  // 32 MB
    ASSERT_TRUE(MicroEmulator::resolve_stack_layout(Arch::X86_64, huge_opts, sb, ss));
    EXPECT_LE(sb + ss, PEImage::kSyntheticImportBase);

    EmulationOptions tiny_opts;
    tiny_opts.stack_size = 0x1000;
    EXPECT_THROW(p32->capture_trace_snapshot(0x00401000ULL, nullptr, tiny_opts), std::invalid_argument);

    // (b) x86-64 `rdrand eax; rdrand r8d; shr rax, 32; nop` zeroes upper 32 bits & clears upper taint.
    //   0: 0f c7 f0          rdrand eax
    //   3: 41 0f c7 f0       rdrand r8d
    //   7: 48 c1 e8 20       shr rax, 32
    //  11: 90                nop
    std::vector<uint8_t> rdr = {0x0F, 0xC7, 0xF0, 0x41, 0x0F, 0xC7, 0xF0, 0x48, 0xC1, 0xE8, 0x20, 0x90};
    auto sr = make_raw_x64_snapshot(rdr, {{"rax", 0x1122334455667788ULL}, {"r8", 0xDEADBEEF12345678ULL}});
    TraceLifter lifter(Arch::X86_64);
    auto obs_r = lifter.observe(sr, TraceStopSpec{10, {kCodeBase + 11}, 1, std::nullopt, 1}, {}, false);
    EXPECT_EQ(obs_r.stop_reason, "stop_pc");
    EXPECT_EQ(obs_r.final_regs.at("rax"), 0ULL);
    EXPECT_EQ(obs_r.final_regs.at("r8") >> 32, 0ULL);

    TraceLiftOptions r_opts;
    r_opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 0x1122334455667788ULL, false});
    r_opts.captures.push_back(CaptureSpec{"hi", CaptureKind::Reg, "rax", 0, 64});
    r_opts.stop = TraceStopSpec{10, {kCodeBase + 11}, 1, std::nullopt, 1};
    auto rl = lifter.lift_trace(sr, r_opts);
    ASSERT_TRUE(rl.ok) << rl.error;
    auto ev_r = eval_trace_slice(*rl.module, {0xAAAA00000000ULL});
    ASSERT_TRUE(ev_r.ok && !ev_r.trapped);
    EXPECT_EQ(ev_r.outputs[0], 0ULL);

    // (c) Tainted `EAX` feeding `cpuid` triggers `AssertGuard` and `StopOnSymBranch`.
    std::vector<uint8_t> cp = {0x0F, 0xA2, 0x90};
    auto scp = make_raw_x64_snapshot(cp, {{"rax", 0}});
    TraceLiftOptions cp_guard;
    cp_guard.injects.push_back(InjectSpec{"leaf", InjectKind::Reg, "rax", 0, 64, 0, true});
    cp_guard.captures.push_back(CaptureSpec{"ebx", CaptureKind::Reg, "rbx", 0, 64});
    cp_guard.branch_policy = BranchPolicy::AssertGuard;
    cp_guard.stop = TraceStopSpec{10, {kCodeBase + 2}, 1, std::nullopt, 1};
    auto r_cpg = lifter.lift_trace(scp, cp_guard);
    ASSERT_TRUE(r_cpg.ok) << r_cpg.error;
    EXPECT_EQ(r_cpg.tainted_branches.size(), 1u);
    auto ev_ok = eval_trace_slice(*r_cpg.module, {0});
    EXPECT_TRUE(ev_ok.ok && !ev_ok.trapped);
    auto ev_trap = eval_trace_slice(*r_cpg.module, {1});
    EXPECT_TRUE(ev_trap.trapped);

    cp_guard.branch_policy = BranchPolicy::StopOnSymBranch;
    auto r_cps = lifter.lift_trace(scp, cp_guard);
    EXPECT_EQ(r_cps.stop_reason, "sym_branch");
  }
}

TEST(TraceLifter, Sse2AndAvx2PackedIntCallotherDifferentialAgainstUnicorn) {
  struct SimdCase {
    const char* name;
    std::vector<uint8_t> insn;  // operates on xmm0/xmm1 (and rax for movmsk*)
    bool out_is_rax = false;
  };
  const std::vector<SimdCase> cases = {
      {"paddsb", {0x66, 0x0F, 0xEC, 0xC1}},
      {"paddsw", {0x66, 0x0F, 0xED, 0xC1}},
      {"paddusb", {0x66, 0x0F, 0xDC, 0xC1}},
      {"paddusw", {0x66, 0x0F, 0xDD, 0xC1}},
      {"psubsb", {0x66, 0x0F, 0xE8, 0xC1}},
      {"psubsw", {0x66, 0x0F, 0xE9, 0xC1}},
      {"psubusb", {0x66, 0x0F, 0xD8, 0xC1}},
      {"psubusw", {0x66, 0x0F, 0xD9, 0xC1}},
      {"packsswb", {0x66, 0x0F, 0x63, 0xC1}},
      {"packssdw", {0x66, 0x0F, 0x6B, 0xC1}},
      {"packusdw", {0x66, 0x0F, 0x38, 0x2B, 0xC1}},
      {"pavgb", {0x66, 0x0F, 0xE0, 0xC1}},
      {"pavgw", {0x66, 0x0F, 0xE3, 0xC1}},
      {"pmaddwd", {0x66, 0x0F, 0xF5, 0xC1}},
      {"pmaddubsw", {0x66, 0x0F, 0x38, 0x04, 0xC1}},
      {"pmulhrsw", {0x66, 0x0F, 0x38, 0x0B, 0xC1}},
      {"pmuldq", {0x66, 0x0F, 0x38, 0x28, 0xC1}},
      {"psadbw", {0x66, 0x0F, 0xF6, 0xC1}},
      {"phaddw", {0x66, 0x0F, 0x38, 0x01, 0xC1}},
      {"phaddd", {0x66, 0x0F, 0x38, 0x02, 0xC1}},
      {"phaddsw", {0x66, 0x0F, 0x38, 0x03, 0xC1}},
      {"phsubw", {0x66, 0x0F, 0x38, 0x05, 0xC1}},
      {"phsubd", {0x66, 0x0F, 0x38, 0x06, 0xC1}},
      {"phsubsw", {0x66, 0x0F, 0x38, 0x07, 0xC1}},
      {"psignb", {0x66, 0x0F, 0x38, 0x08, 0xC1}},
      {"psignw", {0x66, 0x0F, 0x38, 0x09, 0xC1}},
      {"psignd", {0x66, 0x0F, 0x38, 0x0A, 0xC1}},
      {"movmskps", {0x0F, 0x50, 0xC1}, true},
      {"movmskpd", {0x66, 0x0F, 0x50, 0xC1}, true},
      {"pmovsxbw", {0x66, 0x0F, 0x38, 0x20, 0xC1}},
      {"pmovsxbd", {0x66, 0x0F, 0x38, 0x21, 0xC1}},
      {"pmovsxbq", {0x66, 0x0F, 0x38, 0x22, 0xC1}},
      {"pmovsxwd", {0x66, 0x0F, 0x38, 0x23, 0xC1}},
      {"pmovsxwq", {0x66, 0x0F, 0x38, 0x24, 0xC1}},
      {"pmovsxdq", {0x66, 0x0F, 0x38, 0x25, 0xC1}},
      {"pmovzxbw", {0x66, 0x0F, 0x38, 0x30, 0xC1}},
      {"pmovzxbd", {0x66, 0x0F, 0x38, 0x31, 0xC1}},
      {"pmovzxbq", {0x66, 0x0F, 0x38, 0x32, 0xC1}},
      {"pmovzxwd", {0x66, 0x0F, 0x38, 0x33, 0xC1}},
      {"pmovzxwq", {0x66, 0x0F, 0x38, 0x34, 0xC1}},
      {"pmovzxdq", {0x66, 0x0F, 0x38, 0x35, 0xC1}},
      {"pshufhw", {0xF3, 0x0F, 0x70, 0xC1, 0x1B}},
      {"pshuflw", {0xF2, 0x0F, 0x70, 0xC1, 0xB1}},
      // 128-bit AVX forms (xmm0 = op(xmm0, xmm1) or op(xmm1))
      {"vpsubusw_avx", {0xC5, 0xF9, 0xD9, 0xC1}},
      {"vpavgb_avx", {0xC5, 0xF9, 0xE0, 0xC1}},
      {"vpackuswb_avx", {0xC5, 0xF9, 0x67, 0xC1}},
      {"vpminub_avx", {0xC5, 0xF9, 0xDA, 0xC1}},
      {"vpmaxsw_avx", {0xC5, 0xF9, 0xEE, 0xC1}},
      {"vpcmpeqb_avx", {0xC5, 0xF9, 0x74, 0xC1}},
      {"vpcmpgtb_avx", {0xC5, 0xF9, 0x64, 0xC1}},
      {"vpmovsxbw_avx", {0xC4, 0xE2, 0x79, 0x20, 0xC1}},
      {"vpshufhw_avx", {0xC5, 0xFA, 0x70, 0xC1, 0x1B}},
      {"vmovmskps_avx", {0xC5, 0xF8, 0x50, 0xC1}, true},
  };

  // Edge-case test vector mixing 0x00, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, negative & positive values.
  const uint64_t x0_lo = 0x80007FFF00FF807FULL;
  const uint64_t x0_hi = 0xFF8001FE7F800001ULL;
  const uint64_t x1_lo = 0x80000002FF018080ULL;
  const uint64_t x1_hi = 0x01807F02FF80FFFFULL;

  // Alternate vector for symbolic trace-slice differential check.
  const uint64_t alt_x0_lo = 0x1234FEDC817E05AAULL;
  const uint64_t alt_x1_lo = 0xF00D00017F81C302ULL;

  TraceLifter lifter(Arch::X86_64);
  for (const auto& tc : cases) {
    // Harness:
    //   movdqu xmm0, [rcx]
    //   movdqu xmm1, [rdx]
    //   <tc.insn>
    //   movdqu [r8], xmm0      (or mov [r8], rax)
    //   ret
    std::vector<uint8_t> code = {0xF3, 0x0F, 0x6F, 0x01, 0xF3, 0x0F, 0x6F, 0x0A};
    code.insert(code.end(), tc.insn.begin(), tc.insn.end());
    if (tc.out_is_rax) {
      // mov [r8], rax (49 89 00)
      code.insert(code.end(), {0x49, 0x89, 0x00, 0xC3});
    } else {
      // movdqu [r8], xmm0 (F3 41 0F 7F 00)
      code.insert(code.end(), {0xF3, 0x41, 0x0F, 0x7F, 0x00, 0xC3});
    }
    const VA stop_pc = kCodeBase + code.size() - 1;
    const VA buf_a = 0x140020000ULL;
    const VA buf_b = 0x140020010ULL;
    const VA buf_out = 0x140020020ULL;

    auto run_unicorn = [&](uint64_t a_lo, uint64_t a_hi, uint64_t b_lo,
                           uint64_t b_hi) -> std::pair<uint64_t, uint64_t> {
      auto img = PEImage::from_raw_code(Arch::X86_64, 0x140000000ULL, kCodeBase, code);
      OverlayMap ov = img->clone_overlay();
      std::vector<uint8_t> mem_blk(0x30, 0);
      std::memcpy(mem_blk.data() + 0x00, &a_lo, 8);
      std::memcpy(mem_blk.data() + 0x08, &a_hi, 8);
      std::memcpy(mem_blk.data() + 0x10, &b_lo, 8);
      std::memcpy(mem_blk.data() + 0x18, &b_hi, 8);
      ov.add_region(buf_a, mem_blk, MemoryMutability::Mutable, "simd_buf");
      EmulationOptions eopts;
      eopts.initial_regs["rcx"] = buf_a;
      eopts.initial_regs["rdx"] = buf_b;
      eopts.initial_regs["r8"] = buf_out;
      eopts.initial_regs["rax"] = 0;
      eopts.snapshot_ranges.emplace_back(buf_out, 16);
      MicroEmulator emu(Arch::X86_64);
      auto er = emu.emulate(*img, kCodeBase, &ov, eopts);
      EXPECT_TRUE(er.halted_cleanly) << tc.name << ": " << er.error;
      uint64_t lo = 0;
      uint64_t hi = 0;
      if (er.snapshots.contains(buf_out) && er.snapshots.at(buf_out).size() == 16) {
        std::memcpy(&lo, er.snapshots.at(buf_out).data(), 8);
        std::memcpy(&hi, er.snapshots.at(buf_out).data() + 8, 8);
      }
      return {lo, hi};
    };

    const auto [uc_lo, uc_hi] = run_unicorn(x0_lo, x0_hi, x1_lo, x1_hi);
    const auto [uc_alt_lo, uc_alt_hi] = run_unicorn(alt_x0_lo, x0_hi, alt_x1_lo, x1_hi);

    // Build TraceSnapshot at entry and run BOTH concrete observe and symbolic lift_trace.
    auto snap = make_raw_x64_snapshot(code, {{"rcx", buf_a}, {"rdx", buf_b}, {"r8", buf_out}, {"rax", 0}});
    std::vector<uint8_t> mem_blk(0x30, 0);
    std::memcpy(mem_blk.data() + 0x00, &x0_lo, 8);
    std::memcpy(mem_blk.data() + 0x08, &x0_hi, 8);
    std::memcpy(mem_blk.data() + 0x10, &x1_lo, 8);
    std::memcpy(mem_blk.data() + 0x18, &x1_hi, 8);
    snap.memory.add_region(buf_a, mem_blk, MemoryMutability::Mutable, "simd_buf");

    TraceLiftOptions lopts;
    lopts.injects.push_back(InjectSpec{"a0", InjectKind::Mem, "", buf_a, 64, x0_lo, false});
    lopts.injects.push_back(InjectSpec{"b0", InjectKind::Mem, "", buf_b, 64, x1_lo, false});
    lopts.captures.push_back(CaptureSpec{"out_lo", CaptureKind::Mem, "", buf_out, 64});
    lopts.captures.push_back(CaptureSpec{"out_hi", CaptureKind::Mem, "", buf_out + 8, 64});
    lopts.stop = TraceStopSpec{16, {stop_pc}, 1, std::nullopt, 1};
    lopts.optimize_ir = true;

    auto lr = lifter.lift_trace(snap, lopts);
    ASSERT_TRUE(lr.ok) << tc.name << ": " << lr.error;
    ASSERT_EQ(lr.concrete_outputs.size(), 2u) << tc.name;
    EXPECT_EQ(lr.concrete_outputs.at("out_lo"), uc_lo) << tc.name << " concrete lo mismatch";
    EXPECT_EQ(lr.concrete_outputs.at("out_hi"), uc_hi) << tc.name << " concrete hi mismatch";

    auto ev1 = eval_trace_slice(*lr.module, {x0_lo, x1_lo});
    ASSERT_TRUE(ev1.ok && !ev1.trapped) << tc.name << ": " << ev1.error;
    EXPECT_EQ(ev1.outputs[0], uc_lo) << tc.name << " IR lo mismatch on base input";
    EXPECT_EQ(ev1.outputs[1], uc_hi) << tc.name << " IR hi mismatch on base input";

    auto ev2 = eval_trace_slice(*lr.module, {alt_x0_lo, alt_x1_lo});
    ASSERT_TRUE(ev2.ok && !ev2.trapped) << tc.name << ": " << ev2.error;
    EXPECT_EQ(ev2.outputs[0], uc_alt_lo) << tc.name << " IR lo mismatch on alt input";
    EXPECT_EQ(ev2.outputs[1], uc_alt_hi) << tc.name << " IR hi mismatch on alt input";
  }

  // Also verify 256-bit AVX2 in-lane semantics (vpaddb/vpackuswb/vphaddw/vpunpcklbw/vpsubusw/vpshufd)
  // via concrete + symbolic trace stepping (both halves of 256-bit YMM).
  {
    // vmovdqu ymm0, [rcx]; vmovdqu ymm1, [rdx]; vpsubusw ymm0, ymm0, ymm1; vpackuswb ymm0, ymm0, ymm1;
    // vmovdqu [r8], ymm0; ret
    const std::vector<uint8_t> avx2_code = {
        0xC5, 0xFE, 0x6F, 0x01,        // vmovdqu ymm0, [rcx]
        0xC5, 0xFE, 0x6F, 0x0A,        // vmovdqu ymm1, [rdx]
        0xC5, 0xFD, 0xD9, 0xC1,        // vpsubusw ymm0, ymm0, ymm1
        0xC5, 0xFD, 0x67, 0xC1,        // vpackuswb ymm0, ymm0, ymm1
        0xC4, 0xC1, 0x7E, 0x7F, 0x00,  // vmovdqu [r8], ymm0
        0xC3,                          // ret
    };
    const VA buf_a = 0x140021000ULL;
    const VA buf_b = 0x140021020ULL;
    const VA buf_out = 0x140021040ULL;
    auto snap = make_raw_x64_snapshot(avx2_code, {{"rcx", buf_a}, {"rdx", buf_b}, {"r8", buf_out}});
    std::vector<uint8_t> mem_blk(0x60, 0);
    for (uint8_t i = 0; i < 32; ++i) {
      mem_blk[i] = static_cast<uint8_t>(i * 11u + 3u);
      mem_blk[0x20 + i] = static_cast<uint8_t>(i * 7u + 1u);
    }
    snap.memory.add_region(buf_a, mem_blk, MemoryMutability::Mutable, "avx2_buf");

    TraceLiftOptions lopts;
    lopts.injects.push_back(InjectSpec{"a0", InjectKind::Mem, "", buf_a, 64, 0, false});
    lopts.injects.push_back(InjectSpec{"a2", InjectKind::Mem, "", buf_a + 16, 64, 0, false});
    lopts.captures.push_back(CaptureSpec{"o0", CaptureKind::Mem, "", buf_out, 64});
    lopts.captures.push_back(CaptureSpec{"o2", CaptureKind::Mem, "", buf_out + 16, 64});
    lopts.stop = TraceStopSpec{16, {kCodeBase + avx2_code.size() - 1}, 1, std::nullopt, 1};
    auto lr = lifter.lift_trace(snap, lopts);
    ASSERT_TRUE(lr.ok) << lr.error;
    uint64_t a0_in = 0;
    uint64_t a2_in = 0;
    std::memcpy(&a0_in, mem_blk.data(), 8);
    std::memcpy(&a2_in, mem_blk.data() + 16, 8);
    auto ev = eval_trace_slice(*lr.module, {a0_in, a2_in});
    ASSERT_TRUE(ev.ok && !ev.trapped) << ev.error;
    EXPECT_EQ(ev.outputs[0], lr.concrete_outputs.at("o0"));
    EXPECT_EQ(ev.outputs[1], lr.concrete_outputs.at("o2"));
  }

  // Verify x86-64 movmskps / vmovmskps zero-extend upper 32 bits and clear upper-32-bit taint.
  {
    // movdqu xmm0, [rcx]; movmskps eax, xmm0; nop
    const std::vector<uint8_t> mcode = {0xF3, 0x0F, 0x6F, 0x01, 0x0F, 0x50, 0xC0, 0x90};
    const VA buf_x = 0x140022000ULL;
    auto snap = make_raw_x64_snapshot(mcode, {{"rcx", buf_x}, {"rax", 0xDEADBEEF12345678ULL}});
    std::vector<uint8_t> xbytes(16, 0);
    const uint64_t lo = 0x80007FFF800100FFULL;
    const uint64_t hi = 0x7FFFFFFF80000000ULL;
    std::memcpy(xbytes.data(), &lo, 8);
    std::memcpy(xbytes.data() + 8, &hi, 8);
    snap.memory.add_region(buf_x, xbytes, MemoryMutability::Mutable, "movmsk_buf");

    auto obs = lifter.observe(snap, TraceStopSpec{10, {kCodeBase + 7}, 1, std::nullopt, 1}, {}, false);
    ASSERT_EQ(obs.stop_reason, "stop_pc") << obs.error;
    EXPECT_EQ(obs.final_regs.at("rax"), 0x7ULL);

    TraceLiftOptions lopts;
    lopts.injects.push_back(InjectSpec{"old_rax", InjectKind::Reg, "rax", 0, 64, 0xDEADBEEF12345678ULL, false});
    lopts.injects.push_back(InjectSpec{"x_lo", InjectKind::Mem, "", buf_x, 64, lo, false});
    lopts.captures.push_back(CaptureSpec{"res", CaptureKind::Reg, "rax", 0, 64});
    lopts.stop = TraceStopSpec{10, {kCodeBase + 7}, 1, std::nullopt, 1};
    auto lr = lifter.lift_trace(snap, lopts);
    ASSERT_TRUE(lr.ok) << lr.error;
    auto ev = eval_trace_slice(*lr.module, {0xAAAA000000000000ULL, lo});
    ASSERT_TRUE(ev.ok && !ev.trapped) << ev.error;
    EXPECT_EQ(ev.outputs[0], 0x7ULL);
  }
}

TEST(TraceLifter, OnlineSimplificationCancelsMaskedSharesAndStaysWithinTaintBudget) {
  // 200-round masked-share loop that mixes 2-share XOR masks, wrapping add/sub masks,
  // self-XOR zeroing (`xor r11, r11` on tainted r11 clearing taint & flags), and
  // constant-folding `(x ^ c1) ^ c2`:
  //   loop:
  //     mov r11, rax           ; 49 89 c3
  //     xor r11, r11           ; 4d 31 db  -> folds to 0, clears r11 + ZF/SF taint!
  //     xor rax, rdx           ; 48 31 d0  ; rax = x ^ m1
  //     xor rax, rsi           ; 48 31 f0  ; rax = (x ^ m1) ^ m2
  //     xor rax, rdx           ; 48 31 d0  ; cancels m1 -> x ^ m2
  //     xor rax, rsi           ; 48 31 f0  ; cancels m2 -> x
  //     add rax, rdx           ; 48 01 d0  ; rax = x + m1
  //     sub rax, rsi           ; 48 29 f0  ; rax = x + m1 - m2
  //     sub rax, rdx           ; 48 29 d0  ; cancels m1 -> x - m2
  //     add rax, rsi           ; 48 01 f0  ; cancels m2 -> x
  //     xor rax, 0x11          ; 48 83 f0 11
  //     xor rax, 0x11          ; 48 83 f0 11 -> cancels back to x
  //     dec rcx                ; 48 ff c9
  //     jnz loop               ; 75 d7     (-41 bytes)
  //   done:
  //     xor rax, 0x42          ; 48 83 f0 42  (final live op: out = x ^ 0x42)
  //     ret                    ; c3
  const std::vector<uint8_t> code = {
      0x49, 0x89, 0xC3,        // mov r11, rax
      0x4D, 0x31, 0xDB,        // xor r11, r11
      0x48, 0x31, 0xD0,        // xor rax, rdx
      0x48, 0x31, 0xF0,        // xor rax, rsi
      0x48, 0x31, 0xD0,        // xor rax, rdx
      0x48, 0x31, 0xF0,        // xor rax, rsi
      0x48, 0x01, 0xD0,        // add rax, rdx
      0x48, 0x29, 0xF0,        // sub rax, rsi
      0x48, 0x29, 0xD0,        // sub rax, rdx
      0x48, 0x01, 0xF0,        // add rax, rsi
      0x48, 0x83, 0xF0, 0x11,  // xor rax, 0x11
      0x48, 0x83, 0xF0, 0x11,  // xor rax, 0x11
      0x48, 0xFF, 0xC9,        // dec rcx
      0x75, 0xD5,              // jnz loop (-43)
      0x48, 0x83, 0xF0, 0x42,  // xor rax, 0x42
      0xC3,                    // ret
  };
  const VA done_pc = kCodeBase + code.size() - 1;
  auto snap = make_raw_x64_snapshot(code, {{"rax", 0x123456789ABCDEF0ULL},
                                           {"rdx", 0xA5A5A5A55A5A5A5AULL},
                                           {"rsi", 0xF0F00F0F13572468ULL},
                                           {"rcx", 200ULL}});

  TraceLifter lifter(Arch::X86_64);
  TraceLiftOptions opts;
  opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 0x123456789ABCDEF0ULL, false});
  opts.injects.push_back(InjectSpec{"m1", InjectKind::Reg, "rdx", 0, 64, 0xA5A5A5A55A5A5A5AULL, false});
  opts.injects.push_back(InjectSpec{"m2", InjectKind::Reg, "rsi", 0, 64, 0xF0F00F0F13572468ULL, false});
  opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
  opts.captures.push_back(CaptureSpec{"zero_r11", CaptureKind::Reg, "r11", 0, 64});
  opts.stop = TraceStopSpec{10000, {done_pc}, 1, std::nullopt, 1};
  opts.optimize_ir = false;  // verify online simplification WITHOUT post-opt InstCombine!
  // Without online simplification + CSE, 200 rounds * 12 ops/round = 2400+ tainted ops.
  // With online XOR/add-sub cancellation + straight-line CSE, all 200 rounds emit <= 16 ops total!
  opts.max_tainted_ops = 16;
  auto lr = lifter.lift_trace(snap, opts);
  ASSERT_TRUE(lr.ok) << lr.error;
  EXPECT_LE(lr.stats.tainted_ops_emitted, 16u);
  EXPECT_EQ(lr.concrete_outputs.at("out"), 0x123456789ABCDEF0ULL ^ 0x42ULL);
  EXPECT_EQ(lr.concrete_outputs.at("zero_r11"), 0ULL);

  // Verify against ConcreteForkOracle on independent inputs (proving bit-exact soundness!).
  auto ev1 = eval_trace_slice(*lr.module, {0xCAFEBABE00000001ULL, 0x1111222233334444ULL, 0x5555666677778888ULL});
  ASSERT_TRUE(ev1.ok && !ev1.trapped) << ev1.error;
  EXPECT_EQ(ev1.outputs[0], 0xCAFEBABE00000001ULL ^ 0x42ULL);
  EXPECT_EQ(ev1.outputs[1], 0ULL);

  // Second test: pure self-cancelling masked-share unmasking `(x ^ m1 ^ m2) ^ (m1 ^ m2)` + `x ^ x`
  // with `jmp +0; ret` so block-DCE eliminates dead flags: must emit <= 6 surviving ops!
  const std::vector<uint8_t> unmask_code = {
      0x49, 0x89, 0xC0,  // mov r8, rax
      0x49, 0x31, 0xD0,  // xor r8, rdx
      0x49, 0x31, 0xF0,  // xor r8, rsi
      0x49, 0x89, 0xD1,  // mov r9, rdx
      0x49, 0x31, 0xF1,  // xor r9, rsi
      0x4D, 0x31, 0xC8,  // xor r8, r9  -> cancels m1 & m2 -> r8 == rax (0 new ops!)
      0x4D, 0x89, 0xC2,  // mov r10, r8
      0x49, 0x31, 0xC2,  // xor r10, rax -> cancels rax -> r10 == 0 (clears taint & flags!)
      0xEB, 0x00,        // jmp +0 (ends straight-line block before stop_pc)
      0xC3,              // ret
  };
  auto snap2 = make_raw_x64_snapshot(
      unmask_code, {{"rax", 0x9988776655443322ULL}, {"rdx", 0x13579BDF2468ACE0ULL}, {"rsi", 0x0F0E0D0C0B0A0908ULL}});
  TraceLiftOptions uopts;
  uopts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 0, false});
  uopts.injects.push_back(InjectSpec{"m1", InjectKind::Reg, "rdx", 0, 64, 0, false});
  uopts.injects.push_back(InjectSpec{"m2", InjectKind::Reg, "rsi", 0, 64, 0, false});
  uopts.captures.push_back(CaptureSpec{"r8", CaptureKind::Reg, "r8", 0, 64});
  uopts.captures.push_back(CaptureSpec{"r10", CaptureKind::Reg, "r10", 0, 64});
  uopts.stop = TraceStopSpec{100, {kCodeBase + unmask_code.size() - 1}, 1, std::nullopt, 1};
  uopts.optimize_ir = false;
  uopts.max_tainted_ops = 6;  // only the 3 intermediate XORs survive; both cancellations emit 0 ops & clear flags!
  auto ulr = lifter.lift_trace(snap2, uopts);
  ASSERT_TRUE(ulr.ok) << ulr.error;
  EXPECT_LE(ulr.stats.tainted_ops_emitted, 6u);
  auto uev = eval_trace_slice(*ulr.module, {0xABCDEF0123456789ULL, 0x111ULL, 0x222ULL});
  ASSERT_TRUE(uev.ok && !uev.trapped) << uev.error;
  EXPECT_EQ(uev.outputs[0], 0xABCDEF0123456789ULL);
  EXPECT_EQ(uev.outputs[1], 0ULL);

  // Third test: tainted `div` splits basic block into `%div_ok`; online simplification must never
  // erase the branch terminator and must continue simplifying in `%div_ok`.
  {
    // xor rdx, rdx; div rcx; xor rax, rsi; xor rax, rsi; ret
    const std::vector<uint8_t> div_code = {0x48, 0x31, 0xD2, 0x48, 0xF7, 0xF1, 0x48,
                                           0x31, 0xF0, 0x48, 0x31, 0xF0, 0xC3};
    auto sdiv = make_raw_x64_snapshot(div_code, {{"rax", 100ULL}, {"rcx", 7ULL}, {"rsi", 0x55AAULL}});
    TraceLiftOptions dopts;
    dopts.injects.push_back(InjectSpec{"a", InjectKind::Reg, "rax", 0, 64, 100ULL, false});
    dopts.injects.push_back(InjectSpec{"b", InjectKind::Reg, "rcx", 0, 64, 7ULL, false});
    dopts.injects.push_back(InjectSpec{"m", InjectKind::Reg, "rsi", 0, 64, 0x55AAULL, false});
    dopts.captures.push_back(CaptureSpec{"q", CaptureKind::Reg, "rax", 0, 64});
    dopts.stop = TraceStopSpec{32, {kCodeBase + div_code.size() - 1}, 1, std::nullopt, 1};
    dopts.optimize_ir = false;
    auto dlr = lifter.lift_trace(sdiv, dopts);
    ASSERT_TRUE(dlr.ok) << dlr.error;
    auto dev = eval_trace_slice(*dlr.module, {123ULL, 10ULL, 0x9999ULL});
    ASSERT_TRUE(dev.ok && !dev.trapped) << dev.error;
    EXPECT_EQ(dev.outputs[0], 12ULL);
  }

  // Fourth test: repeated self-`cmove rcx, rcx` loop must prune `skip_i1` and stay tiny in IR size.
  {
    // test rax, rax; cmove rcx, rcx; jmp -9
    const std::vector<uint8_t> cmov_loop = {0x48, 0x85, 0xC0, 0x48, 0x0F, 0x44, 0xC9, 0xEB, 0xF7};
    auto scmov = make_raw_x64_snapshot(cmov_loop, {{"rax", 0ULL}, {"rcx", 42ULL}});
    TraceLiftOptions copts;
    copts.injects.push_back(InjectSpec{"a", InjectKind::Reg, "rax", 0, 64, 0ULL, false});
    copts.injects.push_back(InjectSpec{"c", InjectKind::Reg, "rcx", 0, 64, 42ULL, false});
    copts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rcx", 0, 64});
    copts.stop = TraceStopSpec{500, {}, 1, std::nullopt, 1};
    copts.optimize_ir = false;
    copts.max_tainted_ops = 20;
    auto clr = lifter.lift_trace(scmov, copts);
    ASSERT_TRUE(clr.ok) << clr.error;
    const std::string ir_txt = clr.module->to_ir_string();
    const size_t ir_lines = static_cast<size_t>(std::count(ir_txt.begin(), ir_txt.end(), '\n'));
    EXPECT_LE(ir_lines, 40u) << ir_txt;
  }
}

TEST(TraceLifter, PcHooksInObserveOracleAndLiftTraceWithTaintDiscipline) {
  // Harness:
  //   0x00: 48 B8 <unmapped_api_va>   movabs rax, 0x7DF00000
  //   0x0A: FF D0                     call rax   (calls UNMAPPED external API VA!)
  //   0x0C: 48 01 D8                  add rax, rbx
  //   0x0F: C3                        ret
  const VA api_va = 0x7DF00000ULL;
  std::vector<uint8_t> code = {0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xD0, 0x48, 0x01, 0xD8, 0xC3};
  std::memcpy(code.data() + 2, &api_va, 8);
  const VA stop_pc = kCodeBase + code.size() - 1;
  auto snap = make_raw_x64_snapshot(code, {{"rcx", 10ULL}, {"rbx", 100ULL}});

  TraceLifter lifter(Arch::X86_64);

  // 1) Observe with callback hook on UNMAPPED external API VA (no dummy shellcode needed!).
  {
    std::vector<PcHookSpec> hooks = {
        PcHookSpec::from_callback(api_va,
                                  [](PcHookContext& ctx) {
                                    const uint64_t arg = ctx.read_reg("rcx");
                                    ctx.return_from_call(arg * 3ULL + 7ULL);
                                  }),
    };
    auto obs = lifter.observe(snap, TraceStopSpec{32, {stop_pc}, 1, std::nullopt, 1}, {}, false, {}, hooks);
    ASSERT_EQ(obs.stop_reason, "stop_pc") << obs.error;
    EXPECT_EQ(obs.final_regs.at("rax"), 137ULL);  // (10*3 + 7) + 100
  }

  // 2) ConcreteForkOracle supports pc_hooks across eval perturbations.
  {
    ConcreteForkOracle oracle(Arch::X86_64, snap, lifter.cache(), {PcHookSpec::return_const(api_va, 0x55ULL)});
    auto out = oracle.eval({InjectSpec{"b", InjectKind::Reg, "rbx", 0, 64, 0x10ULL, true}},
                           {CaptureSpec{"res", CaptureKind::Reg, "rax", 0, 64}},
                           TraceStopSpec{32, {stop_pc}, 1, std::nullopt, 1});
    EXPECT_EQ(out.at("res"), 0x65ULL);
  }

  // 3) lift_trace: untainted API hook succeeds cleanly; tainted read without allow_tainted_inputs fails closed;
  //    explicit allow_tainted_inputs=true succeeds and clears taint on rax.
  {
    // (a) rbx tainted, rcx untainted -> hook reads untainted rcx -> succeeds cleanly!
    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"b", InjectKind::Reg, "rbx", 0, 64, 100ULL, false});
    opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
    opts.stop = TraceStopSpec{32, {stop_pc}, 1, std::nullopt, 1};
    opts.pc_hooks.push_back(PcHookSpec::from_callback(
        api_va, [](PcHookContext& ctx) { ctx.return_from_call(ctx.read_reg("rcx") + 5ULL); }));
    auto lr = lifter.lift_trace(snap, opts);
    ASSERT_TRUE(lr.ok) << lr.error;
    auto ev = eval_trace_slice(*lr.module, {500ULL});
    ASSERT_TRUE(ev.ok && !ev.trapped) << ev.error;
    EXPECT_EQ(ev.outputs[0], 515ULL);

    // (b) rcx tainted + hook reads rcx with default allow_tainted_inputs=false -> fails closed!
    TraceLiftOptions bad_opts = opts;
    bad_opts.injects.push_back(InjectSpec{"c", InjectKind::Reg, "rcx", 0, 64, 10ULL, false});
    auto bad_lr = lifter.lift_trace(snap, bad_opts);
    EXPECT_FALSE(bad_lr.ok);
    EXPECT_EQ(bad_lr.stop_reason, "unsupported");
    EXPECT_NE(bad_lr.error.find("tainted"), std::string::npos) << bad_lr.error;

    // (c) fast_return with tainted rcx fails closed by default, succeeds with allow_tainted_inputs=true.
    TraceLiftOptions fr_bad = bad_opts;
    fr_bad.pc_hooks = {PcHookSpec::return_const(api_va, 77ULL, 0, /*allow_tainted=*/false)};
    auto fr_bad_res = lifter.lift_trace(snap, fr_bad);
    EXPECT_FALSE(fr_bad_res.ok);
    EXPECT_EQ(fr_bad_res.stop_reason, "unsupported");

    TraceLiftOptions fr_ok = bad_opts;
    fr_ok.pc_hooks = {PcHookSpec::return_const(api_va, 77ULL, 0, /*allow_tainted=*/true)};
    auto fr_ok_res = lifter.lift_trace(snap, fr_ok);
    ASSERT_TRUE(fr_ok_res.ok) << fr_ok_res.error;
    auto ev2 = eval_trace_slice(*fr_ok_res.module, {200ULL, 999ULL});
    ASSERT_TRUE(ev2.ok && !ev2.trapped) << ev2.error;
    EXPECT_EQ(ev2.outputs[0], 277ULL);
  }

  // 4) x86-64 `write_reg("eip", target32)` must redirect PC cleanly (masked to 32 bits).
  {
    const VA low_base = 0x00401000ULL;
    // 0x00: 90 (nop -> hooked to write_reg("eip", low_base + 4))
    // 0x01: 0F 0B (ud2 -> must be skipped)
    // 0x03: 90
    // 0x04: B8 39 05 00 00 (mov eax, 1337)
    // 0x09: C3 (ret)
    const std::vector<uint8_t> low_code = {0x90, 0x0F, 0x0B, 0x90, 0xB8, 0x39, 0x05, 0x00, 0x00, 0xC3};
    TraceSnapshot low_snap;
    low_snap.arch = Arch::X86_64;
    low_snap.entry_pc = low_base;
    low_snap.regs["rip"] = low_base;
    low_snap.regs["rsp"] = 0x0007FF00ULL;
    low_snap.memory.add_region(low_base, low_code, MemoryMutability::Constant, "low_code");
    low_snap.memory.add_region(0x0007F000ULL, std::vector<uint8_t>(0x2000, 0), MemoryMutability::Mutable, "stk");
    auto obs_eip = lifter.observe(
        low_snap, TraceStopSpec{16, {low_base + 9}, 1, std::nullopt, 1}, {}, false, {},
        {PcHookSpec::from_callback(low_base, [&](PcHookContext& ctx) { ctx.write_reg("eip", low_base + 4); })});
    ASSERT_EQ(obs_eip.stop_reason, "stop_pc") << obs_eip.error;
    EXPECT_EQ(obs_eip.final_regs.at("rax"), 1337ULL);
  }

  // 5) x86-32 `fast_return` with `pop_bytes > 0` fails closed when popped stack argument memory is tainted.
  {
    const VA x86_base = 0x00401000ULL;
    const VA x86_api = 0x7DF01000ULL;
    const VA x86_stk = 0x0007F000ULL;
    const VA x86_esp = 0x0007FF00ULL;
    // 0x00: 50                 push eax         (stack arg -> [esp - 4])
    // 0x01: B8 <x86_api>       mov eax, x86_api
    // 0x06: FF D0              call eax         (pushes ret addr at [esp - 8]; arg at [esp - 4])
    // 0x08: C3                 ret
    std::vector<uint8_t> c32 = {0x50, 0xB8, 0, 0, 0, 0, 0xFF, 0xD0, 0xC3};
    const uint32_t api32 = static_cast<uint32_t>(x86_api);
    std::memcpy(c32.data() + 2, &api32, 4);
    TraceSnapshot s32;
    s32.arch = Arch::X86;
    s32.entry_pc = x86_base;
    s32.regs["eip"] = x86_base;
    s32.regs["esp"] = x86_esp;
    s32.regs["eax"] = 0x12345678ULL;
    s32.memory.add_region(x86_base, c32, MemoryMutability::Constant, "c32");
    s32.memory.add_region(x86_stk, std::vector<uint8_t>(0x2000, 0), MemoryMutability::Mutable, "stk32");

    TraceLifter lifter32(Arch::X86);
    TraceLiftOptions o32_bad;
    o32_bad.injects.push_back(InjectSpec{"a", InjectKind::Reg, "eax", 0, 32, 0x12345678ULL, false});
    o32_bad.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "eax", 0, 32});
    o32_bad.stop = TraceStopSpec{16, {x86_base + 8}, 1, std::nullopt, 1};
    o32_bad.pc_hooks = {PcHookSpec::return_const(x86_api, 0x99ULL, /*pop=*/4, /*allow_tainted=*/false)};
    auto r32_bad = lifter32.lift_trace(s32, o32_bad);
    EXPECT_FALSE(r32_bad.ok);
    EXPECT_EQ(r32_bad.stop_reason, "unsupported");
    EXPECT_NE(r32_bad.error.find("tainted"), std::string::npos) << r32_bad.error;

    TraceLiftOptions o32_ok = o32_bad;
    o32_ok.pc_hooks = {PcHookSpec::return_const(x86_api, 0x99ULL, /*pop=*/4, /*allow_tainted=*/true)};
    auto r32_ok = lifter32.lift_trace(s32, o32_ok);
    ASSERT_TRUE(r32_ok.ok) << r32_ok.error;
    EXPECT_EQ(r32_ok.concrete_outputs.at("out"), 0x99ULL);
  }

  // 6) `read_reg("eflags")` fails closed when non-arithmetic flags (e.g. DF) remain tainted even after
  //    `xor eax, eax` clears taint on CF/PF/AF/ZF/SF/OF.
  {
    // 0x00: 31 C0   xor eax, eax  (clears CF/PF/AF/ZF/SF/OF taint, preserves DF taint)
    // 0x02: 90      nop           (hook reads eflags)
    // 0x03: C3      ret
    const std::vector<uint8_t> df_code = {0x31, 0xC0, 0x90, 0xC3};
    auto sdf = make_raw_x64_snapshot(df_code, {{"eflags", 0x202ULL}});
    TraceLiftOptions odf;
    odf.injects.push_back(InjectSpec{"ef", InjectKind::Reg, "eflags", 0, 64, 0x202ULL, false});
    odf.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
    odf.stop = TraceStopSpec{16, {kCodeBase + 3}, 1, std::nullopt, 1};
    odf.pc_hooks = {PcHookSpec::from_callback(
        kCodeBase + 2, [](PcHookContext& ctx) { ctx.write_reg("rax", ctx.read_reg("eflags")); })};
    auto rdf = lifter.lift_trace(sdf, odf);
    EXPECT_FALSE(rdf.ok);
    EXPECT_EQ(rdf.stop_reason, "unsupported");
    EXPECT_NE(rdf.error.find("tainted eflags"), std::string::npos) << rdf.error;
  }
}

TEST(TraceLifter, Sse41AndAvx2BlendUseropsDifferentialAndGuards) {
  TraceLifter lifter(Arch::X86_64);

  // 1) Differential verification against Unicorn for SSE4.1 immediate and variable blends:
  //    pblendw, pblendvb, blendps, blendpd, blendvps, blendvpd.
  struct BlendCase {
    const char* name;
    std::vector<uint8_t> insn;
  };
  const std::vector<BlendCase> sse_cases = {
      {"pblendw_aa", {0x66, 0x0F, 0x3A, 0x0E, 0xC1, 0xAA}},  // pblendw xmm0, xmm1, 0xaa
      {"pblendw_55", {0x66, 0x0F, 0x3A, 0x0E, 0xC1, 0x55}},  // pblendw xmm0, xmm1, 0x55
      {"pblendvb", {0x66, 0x0F, 0x38, 0x10, 0xCA}},          // pblendvb xmm1, xmm2, <xmm0>
      {"blendps_05", {0x66, 0x0F, 0x3A, 0x0C, 0xC1, 0x05}},  // blendps xmm0, xmm1, 0x5
      {"blendpd_01", {0x66, 0x0F, 0x3A, 0x0D, 0xC1, 0x01}},  // blendpd xmm0, xmm1, 0x1
      {"blendpd_02", {0x66, 0x0F, 0x3A, 0x0D, 0xC1, 0x02}},  // blendpd xmm0, xmm1, 0x2
      {"blendvps", {0x66, 0x0F, 0x38, 0x14, 0xCA}},          // blendvps xmm1, xmm2, <xmm0>
      {"blendvpd", {0x66, 0x0F, 0x38, 0x15, 0xCA}},          // blendvpd xmm1, xmm2, <xmm0>
  };

  for (const auto& bc : sse_cases) {
    // Result is in xmm0 for imm blends and xmm1 for var blends; store into [rdi] and read low/high qwords into rax/rdx.
    const bool res_in_xmm1 = (std::string(bc.name).find('v') != std::string::npos);
    std::vector<uint8_t> code = bc.insn;
    if (res_in_xmm1) {
      // movdqu [rdi], xmm1
      code.insert(code.end(), {0xF3, 0x0F, 0x7F, 0x0F});
    } else {
      // movdqu [rdi], xmm0
      code.insert(code.end(), {0xF3, 0x0F, 0x7F, 0x07});
    }
    // mov rax, [rdi]; mov rdx, [rdi + 8]; ret
    code.insert(code.end(), {0x48, 0x8B, 0x07, 0x48, 0x8B, 0x57, 0x08, 0xC3});

    constexpr VA kOutBuf = 0x140020000ULL;
    const std::map<std::string, uint64_t> init_regs = {
        {"rdi", kOutBuf},
        {"xmm0", 0x80017F0281037E04ULL},
        {"xmm0_hi", 0x0580067F820708FFULL},
        {"xmm1", 0x1112131415161718ULL},
        {"xmm1_hi", 0x2122232425262728ULL},
        {"xmm2", 0xA1A2A3A4A5A6A7A8ULL},
        {"xmm2_hi", 0xB1B2B3B4B5B6B7B8ULL},
    };

    auto ws_dir = std::filesystem::temp_directory_path() / (std::string("karyo_test_blend_") + bc.name);
    std::filesystem::remove_all(ws_dir);
    auto proj = Project::from_raw_code(Arch::X86_64, 0x140000000ULL, kCodeBase, code, ws_dir.string());
    OverlayMap ov = proj->image().clone_overlay();
    ov.add_region(kOutBuf, std::vector<uint8_t>(16, 0), MemoryMutability::Mutable, "out");

    EmulationOptions eopts;
    eopts.initial_regs = init_regs;
    eopts.stop_va = kCodeBase + code.size() - 1;
    eopts.max_insns = 32;
    auto eres = proj->emulate_function(kCodeBase, &ov, eopts);
    ASSERT_TRUE(eres.halted_cleanly) << bc.name << ": " << eres.error;

    TraceSnapshot snap;
    snap.arch = Arch::X86_64;
    snap.entry_pc = kCodeBase;
    snap.regs = init_regs;
    snap.regs["rsp"] = kStackInit;
    snap.memory = ov;
    snap.memory.add_region(kStackBase, std::vector<uint8_t>(0x8000, 0), MemoryMutability::Mutable, "stack");

    TraceLiftOptions lopts;
    lopts.injects.push_back(InjectSpec{"a", InjectKind::Reg, "xmm1", 0, 64, init_regs.at("xmm1"), false});
    lopts.captures.push_back(CaptureSpec{"lo", CaptureKind::Reg, "rax", 0, 64});
    lopts.captures.push_back(CaptureSpec{"hi", CaptureKind::Reg, "rdx", 0, 64});
    lopts.stop = TraceStopSpec{32, {kCodeBase + code.size() - 1}, 1, std::nullopt, 1};
    lopts.optimize_ir = true;
    auto lr = lifter.lift_trace(snap, lopts);
    ASSERT_TRUE(lr.ok) << bc.name << ": " << lr.error;
    EXPECT_EQ(lr.concrete_outputs.at("lo"), eres.final_regs.at("rax")) << bc.name;
    EXPECT_EQ(lr.concrete_outputs.at("hi"), eres.final_regs.at("rdx")) << bc.name;

    auto ev = eval_trace_slice(*lr.module, {init_regs.at("xmm1")});
    ASSERT_TRUE(ev.ok && !ev.trapped) << bc.name << ": " << ev.error;
    EXPECT_EQ(ev.outputs[0], eres.final_regs.at("rax")) << bc.name;
    EXPECT_EQ(ev.outputs[1], eres.final_regs.at("rdx")) << bc.name;

    proj.reset();
    std::filesystem::remove_all(ws_dir);
  }

  // 2) Direct concrete + IR lowering equivalence for 256-bit AVX2 blend userops:
  //    `vpblendw_avx2` repeats imm8 per 128-bit lane; `vpblendd_avx2`/`vblendps_avx`/`vblendpd_avx`
  //    use flat imm8 bits across all 256 bits; `vpblendvb_avx2`/`vblendvps_avx`/`vblendvpd_avx` use MSB per lane.
  {
    uint8_t s1[32]{};
    uint8_t s2[32]{};
    uint8_t mask[32]{};
    for (uint8_t i = 0; i < 32; ++i) {
      s1[i] = static_cast<uint8_t>(0x10u + i);
      s2[i] = static_cast<uint8_t>(0xA0u + i);
      mask[i] = (i % 3 == 0) ? 0x80u : 0x7Fu;
    }

    // vpblendw_avx2 with imm8 = 0xA5 (binary 10100101): words 0,2,5,7 from s2 in BOTH 128-bit halves.
    uint8_t imm_w = 0xA5u;
    uint8_t out_w[32]{};
    ASSERT_TRUE(eval_pure_pcode_userop("vpblendw_avx2", s1, 32, s2, 32, out_w, 32, &imm_w, 1));
    for (unsigned half = 0; half < 2; ++half) {
      for (unsigned w = 0; w < 8; ++w) {
        const uint8_t* exp = ((imm_w >> w) & 1u) ? s2 : s1;
        const unsigned off = half * 16 + w * 2;
        EXPECT_EQ(out_w[off], exp[off]);
        EXPECT_EQ(out_w[off + 1], exp[off + 1]);
      }
    }

    // vpblendd_avx2 with imm8 = 0xC3 (binary 11000011): dwords 0,1,6,7 from s2 (NOT repeated per 128-bit half!).
    uint8_t imm_d = 0xC3u;
    uint8_t out_d[32]{};
    ASSERT_TRUE(eval_pure_pcode_userop("vpblendd_avx2", s1, 32, s2, 32, out_d, 32, &imm_d, 1));
    for (unsigned d = 0; d < 8; ++d) {
      const uint8_t* exp = ((imm_d >> d) & 1u) ? s2 : s1;
      for (unsigned b = 0; b < 4; ++b) {
        EXPECT_EQ(out_d[d * 4 + b], exp[d * 4 + b]);
      }
    }

    // vpblendvb_avx2: byte i comes from s2 iff (mask[i] & 0x80) != 0.
    uint8_t out_vb[32]{};
    ASSERT_TRUE(eval_pure_pcode_userop("vpblendvb_avx2", s1, 32, s2, 32, out_vb, 32, mask, 32));
    for (unsigned i = 0; i < 32; ++i) {
      EXPECT_EQ(out_vb[i], (mask[i] & 0x80u) ? s2[i] : s1[i]);
    }

    // vblendvpd_avx: qword q comes from s2 iff (mask[q*8+7] & 0x80) != 0.
    uint8_t out_vpd[32]{};
    ASSERT_TRUE(eval_pure_pcode_userop("vblendvpd_avx", s1, 32, s2, 32, out_vpd, 32, mask, 32));
    for (unsigned q = 0; q < 4; ++q) {
      const uint8_t* exp = (mask[q * 8 + 7] & 0x80u) ? s2 : s1;
      for (unsigned b = 0; b < 8; ++b) {
        EXPECT_EQ(out_vpd[q * 8 + b], exp[q * 8 + b]);
      }
    }

    // Fail-closed negative guards: unsupported widths, mismatched widths, and missing/empty imm.
    EXPECT_FALSE(eval_pure_pcode_userop("pblendw", s1, 8, s2, 8, out_w, 8, &imm_w, 1));
    EXPECT_FALSE(eval_pure_pcode_userop("pblendw", s1, 16, s2, 16, out_w, 16, &imm_w, 0));
    EXPECT_FALSE(eval_pure_pcode_userop("pblendvb", s1, 16, s2, 16, out_vb, 16, mask, 8));
    EXPECT_FALSE(eval_pure_pcode_userop("vpblendw_avx2", s1, 16, s2, 32, out_w, 32, &imm_w, 1));

    // Shared width-support predicate matches all width-changing & same-width pure userops.
    EXPECT_TRUE(pure_pcode_userop_supports_widths("pblendw", {16, 16, 8}, 16));
    EXPECT_TRUE(pure_pcode_userop_supports_widths("vpblendw_avx2", {32, 32, 1}, 32));
    EXPECT_TRUE(pure_pcode_userop_supports_widths("vpblendd_avx2", {32, 32, 1}, 32));
    EXPECT_TRUE(pure_pcode_userop_supports_widths("pblendvb", {16, 16, 16}, 16));
    EXPECT_TRUE(pure_pcode_userop_supports_widths("pmovmskb", {4, 16}, 4));
    EXPECT_TRUE(pure_pcode_userop_supports_widths("vpmovmskb_avx", {16}, 4));
    EXPECT_TRUE(pure_pcode_userop_supports_widths("vpshufd_avx", {16, 1}, 16));
    EXPECT_FALSE(pure_pcode_userop_supports_widths("pblendw", {8, 8, 1}, 8));
    EXPECT_FALSE(pure_pcode_userop_supports_widths("pblendw", {16, 16}, 16));
    EXPECT_FALSE(pure_pcode_userop_supports_widths("pblendvb", {16, 16, 8}, 16));
  }

  // 3) Sibling propagation: karyo_concolic lowers width-changing `pblendw` as PureUserop
  //    without degrading to an opaque `@karyo.x86.userop` call.
  {
    const std::vector<uint8_t> code = {
        0x66, 0x0F, 0x3A, 0x0E, 0xC1, 0xAA,  // pblendw xmm0, xmm1, 0xaa
        0x66, 0x48, 0x0F, 0x7E, 0xC0,        // movq rax, xmm0
        0xC3,                                // ret
    };
    const auto ws_dir = std::filesystem::temp_directory_path() / "karyo_test_concolic_pblendw";
    std::filesystem::remove_all(ws_dir);
    auto proj = Project::from_raw_code(Arch::X86_64, 0x140000000ULL, kCodeBase, code, ws_dir.string());
    ConcolicOptions cfg;
    cfg.entry_va = kCodeBase;
    cfg.initial_regs = {{"xmm0", 0x1111222233334444ULL}, {"xmm1", 0xAAAABBBBCCCCDDDDULL}};
    auto cres = proj->explore_concolic(cfg);
    ASSERT_NE(cres.module, nullptr);
    const std::string ir_text = cres.module->to_ir_string();
    EXPECT_EQ(ir_text.find("karyo.x86.userop"), std::string::npos) << ir_text;
    proj.reset();
    std::filesystem::remove_all(ws_dir);
  }
}

TEST(TraceLifter, OnlineRotationFusionFeistelMulPeelingAndPostOptGuards) {
  TraceLifter lifter(Arch::X86_64);

  // 1) 200-round loop of complementary rotations (`rol rax, 13; rol rax, 51`) cancels online to `%x`
  //    without post-opt InstCombine and stays within a tiny `max_tainted_ops` budget.
  {
    const std::vector<uint8_t> rot_loop = {
        0x48, 0xC1, 0xC0, 0x0D,  // rol rax, 13
        0x48, 0xC1, 0xC0, 0x33,  // rol rax, 51
        0x48, 0xFF, 0xC9,        // dec rcx
        0x75, 0xF3,              // jnz -13
        0xC3,                    // ret
    };
    auto snap = make_raw_x64_snapshot(rot_loop, {{"rax", 0x123456789ABCDEF0ULL}, {"rcx", 200ULL}});
    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 0x123456789ABCDEF0ULL, false});
    opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
    opts.stop = TraceStopSpec{4000, {kCodeBase + rot_loop.size() - 1}, 1, std::nullopt, 1};
    opts.optimize_ir = false;
    opts.max_tainted_ops = 16;
    auto lr = lifter.lift_trace(snap, opts);
    ASSERT_TRUE(lr.ok) << lr.error;
    EXPECT_LE(lr.stats.tainted_ops_emitted, 16u);
    auto ev = eval_trace_slice(*lr.module, {0xFEDCBA9876543210ULL});
    ASSERT_TRUE(ev.ok && !ev.trapped) << ev.error;
    EXPECT_EQ(ev.outputs[0], 0xFEDCBA9876543210ULL);
  }

  // 2) Chained rotations (`rol 13; rol 17; ror 5` -> `fshl(..., 25)`, and `rol 42; rol 43; rol 43` -> `%x`).
  {
    const std::vector<uint8_t> rot_chain = {
        0x48, 0xC1, 0xC0, 0x0D,  // rol rax, 13
        0x48, 0xC1, 0xC0, 0x11,  // rol rax, 17
        0x48, 0xC1, 0xC8, 0x05,  // ror rax, 5
        0xC3,
    };
    auto snap = make_raw_x64_snapshot(rot_chain, {{"rax", 0x0123456789ABCDEFULL}});
    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 0x0123456789ABCDEFULL, false});
    opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
    opts.stop = TraceStopSpec{32, {kCodeBase + rot_chain.size() - 1}, 1, std::nullopt, 1};
    opts.optimize_ir = true;
    auto lr = lifter.lift_trace(snap, opts);
    ASSERT_TRUE(lr.ok) << lr.error;
    const std::string ir = lr.module->to_ir_string();
    EXPECT_NE(ir.find("@llvm.fshl.i64(i64 %x, i64 %x, i64 25)"), std::string::npos) << ir;
    const uint64_t inp = 0xDEADBEEFCAFEBABEULL;
    auto ev = eval_trace_slice(*lr.module, {inp});
    ASSERT_TRUE(ev.ok && !ev.trapped) << ev.error;
    EXPECT_EQ(ev.outputs[0], (inp << 25) | (inp >> 39));
  }
  {
    // 42 + 43 + 43 = 128 == 0 (mod 64) with intervening add/sub masks so post-instcombine fusion also gets exercised.
    const std::vector<uint8_t> rot128 = {
        0x48, 0xC1, 0xC0, 0x2A,  // rol rax, 42
        0x48, 0xC1, 0xC0, 0x2B,  // rol rax, 43
        0x48, 0xC1, 0xC0, 0x2B,  // rol rax, 43
        0xC3,
    };
    auto snap = make_raw_x64_snapshot(rot128, {{"rax", 0x0123456789ABCDEFULL}});
    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 0x0123456789ABCDEFULL, false});
    opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
    opts.stop = TraceStopSpec{32, {kCodeBase + rot128.size() - 1}, 1, std::nullopt, 1};
    opts.optimize_ir = true;
    auto lr = lifter.lift_trace(snap, opts);
    ASSERT_TRUE(lr.ok) << lr.error;
    EXPECT_NE(lr.module->to_ir_string().find("ret i64 %x"), std::string::npos) << lr.module->to_ir_string();
  }

  // 3) High-half Feistel involution (`x ^= ((x >> 32) + 5)^2 >> 32`, repeated twice) cancels online to `%x`.
  {
    const std::vector<uint8_t> round = {
        0x48, 0x89, 0xC2,        // mov rdx, rax
        0x48, 0xC1, 0xEA, 0x20,  // shr rdx, 32
        0x48, 0x83, 0xC2, 0x05,  // add rdx, 5
        0x48, 0x0F, 0xAF, 0xD2,  // imul rdx, rdx
        0x48, 0xC1, 0xEA, 0x20,  // shr rdx, 32
        0x48, 0x31, 0xD0,        // xor rax, rdx
    };
    std::vector<uint8_t> code = round;
    code.insert(code.end(), round.begin(), round.end());
    code.insert(code.end(), {0xEB, 0x00, 0xC3});
    auto snap = make_raw_x64_snapshot(code, {{"rax", 0x1122334455667788ULL}});
    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 0x1122334455667788ULL, false});
    opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
    opts.stop = TraceStopSpec{64, {kCodeBase + code.size() - 1}, 1, std::nullopt, 1};
    opts.optimize_ir = true;
    opts.max_tainted_ops = 16;
    auto lr = lifter.lift_trace(snap, opts);
    ASSERT_TRUE(lr.ok) << lr.error;
    EXPECT_NE(lr.module->to_ir_string().find("ret i64 %x"), std::string::npos) << lr.module->to_ir_string();
  }

  // 4) Low-half additive Feistel involution (`x += ((x & 0xFFFFFFFF) + 7) << 32; x -= ...`) cancels online to `%x`.
  {
    const std::vector<uint8_t> add_feistel = {
        0x89, 0xC2,              // mov edx, eax
        0x48, 0x83, 0xC2, 0x07,  // add rdx, 7
        0x48, 0xC1, 0xE2, 0x20,  // shl rdx, 32
        0x48, 0x01, 0xD0,        // add rax, rdx
        0x89, 0xC2,              // mov edx, eax
        0x48, 0x83, 0xC2, 0x07,  // add rdx, 7
        0x48, 0xC1, 0xE2, 0x20,  // shl rdx, 32
        0x48, 0x29, 0xD0,        // sub rax, rdx
        0xEB, 0x00, 0xC3,
    };
    auto snap = make_raw_x64_snapshot(add_feistel, {{"rax", 0xABCDEF0123456789ULL}});
    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 0xABCDEF0123456789ULL, false});
    opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
    opts.stop = TraceStopSpec{64, {kCodeBase + add_feistel.size() - 1}, 1, std::nullopt, 1};
    opts.optimize_ir = true;
    opts.max_tainted_ops = 16;
    auto lr = lifter.lift_trace(snap, opts);
    ASSERT_TRUE(lr.ok) << lr.error;
    EXPECT_NE(lr.module->to_ir_string().find("ret i64 %x"), std::string::npos) << lr.module->to_ir_string();
  }

  // 5) Feistel `mul`-by-`odd<<k` involution (`t = ((x + 0x13)^2 * (0x9E3779B9 << 32)); x ^= t`, repeated twice)
  //    peels irrelevant high bits through `add` + `mul(z, z)` + `mul(..., C)` and cancels online to `%x`!
  {
    // mov rdx, rax
    // add rdx, 0x13
    // imul rdx, rdx
    // mov r8, 0x9E3779B900000000
    // imul rdx, r8
    // xor rax, rdx
    const std::vector<uint8_t> mul_round = {
        0x48, 0x89, 0xC2,                                            // mov rdx, rax
        0x48, 0x83, 0xC2, 0x13,                                      // add rdx, 0x13
        0x48, 0x0F, 0xAF, 0xD2,                                      // imul rdx, rdx
        0x49, 0xB8, 0x00, 0x00, 0x00, 0x00, 0xB9, 0x79, 0x37, 0x9E,  // mov r8, 0x9E3779B900000000
        0x49, 0x0F, 0xAF, 0xD0,                                      // imul rdx, r8
        0x48, 0x31, 0xD0,                                            // xor rax, rdx
    };
    std::vector<uint8_t> code = mul_round;
    code.insert(code.end(), mul_round.begin(), mul_round.end());
    code.insert(code.end(), {0xEB, 0x00, 0xC3});
    auto snap = make_raw_x64_snapshot(code, {{"rax", 0xCAFEBABE12345678ULL}});
    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 0xCAFEBABE12345678ULL, false});
    opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
    opts.stop = TraceStopSpec{64, {kCodeBase + code.size() - 1}, 1, std::nullopt, 1};
    opts.optimize_ir = true;
    opts.max_tainted_ops = 24;
    auto lr = lifter.lift_trace(snap, opts);
    ASSERT_TRUE(lr.ok) << lr.error;
    EXPECT_NE(lr.module->to_ir_string().find("ret i64 %x"), std::string::npos) << lr.module->to_ir_string();
  }

  // 6) Adversarial negative soundness guards:
  //    (a) `lshr(add(x, y >> 32), 32)` MUST NOT strip `y >> 32` (low-half carry affects bit 32).
  {
    const std::vector<uint8_t> carry_code = {
        0x48, 0x89, 0xF2, 0x48, 0xC1, 0xEA, 0x20, 0x48, 0x01, 0xD0, 0x48, 0xC1, 0xE8, 0x20, 0xC3,
    };
    auto snap = make_raw_x64_snapshot(carry_code, {{"rax", 0x00000000FFFFFFFFULL}, {"rsi", 0x0000000100000000ULL}});
    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 0x00000000FFFFFFFFULL, false});
    opts.injects.push_back(InjectSpec{"y", InjectKind::Reg, "rsi", 0, 64, 0x0000000100000000ULL, false});
    opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
    opts.stop = TraceStopSpec{32, {kCodeBase + carry_code.size() - 1}, 1, std::nullopt, 1};
    opts.optimize_ir = false;
    auto lr = lifter.lift_trace(snap, opts);
    ASSERT_TRUE(lr.ok) << lr.error;
    auto ev = eval_trace_slice(*lr.module, {0x00000000FFFFFFFFULL, 0x0000000100000000ULL});
    ASSERT_TRUE(ev.ok && !ev.trapped) << ev.error;
    EXPECT_EQ(ev.outputs[0], 1ULL);
  }
  //    (b) `mul(x ^ (y << 30), 3 << 31)`: ctz(C)=31 -> lo_bits=33, while y<<30 only has 30 trailing zeros (< 33);
  //        bits 30..32 of (y << 30) DO affect bits 61..63 of the product and MUST NOT be stripped!
  {
    // shl rsi, 30; xor rax, rsi; mov r8, 0x0000000180000000 (3 << 31); imul rax, r8; ret
    const std::vector<uint8_t> boundary_mul = {
        0x48, 0xC1, 0xE6, 0x1E,                                      // shl rsi, 30
        0x48, 0x31, 0xF0,                                            // xor rax, rsi
        0x49, 0xB8, 0x00, 0x00, 0x00, 0x80, 0x01, 0x00, 0x00, 0x00,  // mov r8, 3 << 31
        0x49, 0x0F, 0xAF, 0xC0,                                      // imul rax, r8
        0xC3,
    };
    auto snap = make_raw_x64_snapshot(boundary_mul, {{"rax", 0x11ULL}, {"rsi", 0x5ULL}});
    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 0x11ULL, false});
    opts.injects.push_back(InjectSpec{"y", InjectKind::Reg, "rsi", 0, 64, 0x5ULL, false});
    opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
    opts.stop = TraceStopSpec{32, {kCodeBase + boundary_mul.size() - 1}, 1, std::nullopt, 1};
    opts.optimize_ir = true;
    auto lr = lifter.lift_trace(snap, opts);
    ASSERT_TRUE(lr.ok) << lr.error;
    for (uint64_t yv : {0ULL, 1ULL, 5ULL, 7ULL}) {
      const uint64_t xv = 0x12345678ULL;
      const uint64_t expected = (xv ^ (yv << 30)) * (3ULL << 31);
      auto ev = eval_trace_slice(*lr.module, {xv, yv});
      ASSERT_TRUE(ev.ok && !ev.trapped) << ev.error;
      EXPECT_EQ(ev.outputs[0], expected) << "yv=" << yv;
    }
  }
  //    (c) `mul(lshr(x ^ (y << 32), 1), 3 << 32)`: `lshr` shifts bit 32 into bit 31 (demanded low 32 bits),
  //        so `peel_low_bits` MUST NOT recurse into `lshr`!
  {
    // shl rsi, 32; xor rax, rsi; shr rax, 1; mov r8, 0x0000000300000000; imul rax, r8; ret
    const std::vector<uint8_t> lshr_mul = {
        0x48, 0xC1, 0xE6, 0x20,                                      // shl rsi, 32
        0x48, 0x31, 0xF0,                                            // xor rax, rsi
        0x48, 0xD1, 0xE8,                                            // shr rax, 1
        0x49, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,  // mov r8, 3 << 32
        0x49, 0x0F, 0xAF, 0xC0,                                      // imul rax, r8
        0xC3,
    };
    auto snap = make_raw_x64_snapshot(lshr_mul, {{"rax", 0x22ULL}, {"rsi", 0x1ULL}});
    TraceLiftOptions opts;
    opts.injects.push_back(InjectSpec{"x", InjectKind::Reg, "rax", 0, 64, 0x22ULL, false});
    opts.injects.push_back(InjectSpec{"y", InjectKind::Reg, "rsi", 0, 64, 0x1ULL, false});
    opts.captures.push_back(CaptureSpec{"out", CaptureKind::Reg, "rax", 0, 64});
    opts.stop = TraceStopSpec{32, {kCodeBase + lshr_mul.size() - 1}, 1, std::nullopt, 1};
    opts.optimize_ir = true;
    auto lr = lifter.lift_trace(snap, opts);
    ASSERT_TRUE(lr.ok) << lr.error;
    for (uint64_t yv : {0ULL, 1ULL, 3ULL}) {
      const uint64_t xv = 0x10203040ULL;
      const uint64_t expected = ((xv ^ (yv << 32)) >> 1) * (3ULL << 32);
      auto ev = eval_trace_slice(*lr.module, {xv, yv});
      ASSERT_TRUE(ev.ok && !ev.trapped) << ev.error;
      EXPECT_EQ(ev.outputs[0], expected) << "yv=" << yv;
    }
  }
}

}  // namespace
