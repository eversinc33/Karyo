#include "../../src/concolic/eval_lift.hpp"
#include "../../src/concolic/eval_walk.hpp"
#include "../../src/concolic/post_opt.hpp"

#include <gtest/gtest.h>
#include <karyo/concolic_explorer.hpp>
#include <karyo/disasm.hpp>
#include <karyo/emulator.hpp>
#include <karyo/func_summary.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/sleigh_engine.hpp>

#include <opcodes.hh>

#include <llvm/IR/Instructions.h>

#include <algorithm>
#include <cstring>
#include <set>
#include <vector>

namespace {

using namespace karyo;
using namespace karyo::concolic;

std::vector<uint8_t> build_pe64(const std::vector<uint8_t>& text_code, const std::vector<uint8_t>& rdata_bytes,
                                const std::vector<uint8_t>& data_bytes = {}) {
  std::vector<uint8_t> pe(0x1200, 0);
  auto w16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto w32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };
  auto w64 = [&](size_t off, uint64_t v) { std::memcpy(pe.data() + off, &v, 8); };

  pe[0] = 'M';
  pe[1] = 'Z';
  w32(0x3C, 0x80);

  const size_t nt = 0x80;
  pe[nt] = 'P';
  pe[nt + 1] = 'E';
  const size_t coff = nt + 4;
  w16(coff + 0, 0x8664);
  w16(coff + 2, 3);
  w16(coff + 16, 0xF0);
  w16(coff + 18, 0x0022);

  const size_t opt = coff + 20;
  w16(opt + 0, 0x020B);
  w32(opt + 16, 0x1000);
  w64(opt + 24, 0x140000000ULL);
  w32(opt + 32, 0x1000);
  w32(opt + 36, 0x200);
  w16(opt + 40, 6);
  w16(opt + 48, 6);
  w32(opt + 56, 0x4000);
  w32(opt + 60, 0x200);
  w16(opt + 68, 3);
  w32(opt + 108, 16);

  const size_t sec0 = opt + 0xF0;
  std::memcpy(pe.data() + sec0, ".text", 5);
  w32(sec0 + 8, 0x400);
  w32(sec0 + 12, 0x1000);
  w32(sec0 + 16, 0x400);
  w32(sec0 + 20, 0x200);
  w32(sec0 + 36, 0x60000020);

  const size_t sec1 = sec0 + 40;
  std::memcpy(pe.data() + sec1, ".rdata", 6);
  w32(sec1 + 8, 0x400);
  w32(sec1 + 12, 0x2000);
  w32(sec1 + 16, 0x400);
  w32(sec1 + 20, 0x600);
  w32(sec1 + 36, 0x40000040);

  const size_t sec2 = sec1 + 40;
  std::memcpy(pe.data() + sec2, ".data", 5);
  w32(sec2 + 8, 0x400);
  w32(sec2 + 12, 0x3000);
  w32(sec2 + 16, 0x400);
  w32(sec2 + 20, 0xA00);
  w32(sec2 + 36, 0xC0000040);

  if (!text_code.empty()) std::memcpy(pe.data() + 0x200, text_code.data(), std::min<size_t>(0x400, text_code.size()));
  if (!rdata_bytes.empty()) {
    std::memcpy(pe.data() + 0x600, rdata_bytes.data(), std::min<size_t>(0x400, rdata_bytes.size()));
  }
  if (!data_bytes.empty()) {
    std::memcpy(pe.data() + 0xA00, data_bytes.data(), std::min<size_t>(0x400, data_bytes.size()));
  }
  return pe;
}

std::vector<uint8_t> build_pe32(const std::vector<uint8_t>& text_code, const std::vector<uint8_t>& rdata_bytes = {}) {
  std::vector<uint8_t> pe(0x1000, 0);
  auto w16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto w32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };

  pe[0] = 'M';
  pe[1] = 'Z';
  w32(0x3C, 0x80);

  const size_t nt = 0x80;
  pe[nt] = 'P';
  pe[nt + 1] = 'E';
  const size_t coff = nt + 4;
  w16(coff + 0, 0x014C);  // IMAGE_FILE_MACHINE_I386
  w16(coff + 2, 2);
  w16(coff + 16, 0xE0);
  w16(coff + 18, 0x0102);

  const size_t opt = coff + 20;
  w16(opt + 0, 0x010B);  // PE32
  w32(opt + 16, 0x1000);
  w32(opt + 28, 0x00400000U);
  w32(opt + 32, 0x1000);
  w32(opt + 36, 0x200);
  w16(opt + 40, 6);
  w16(opt + 48, 6);
  w32(opt + 56, 0x3000);
  w32(opt + 60, 0x200);
  w16(opt + 68, 3);
  w32(opt + 92, 16);

  const size_t sec0 = opt + 0xE0;
  std::memcpy(pe.data() + sec0, ".text", 5);
  w32(sec0 + 8, 0x400);
  w32(sec0 + 12, 0x1000);
  w32(sec0 + 16, 0x400);
  w32(sec0 + 20, 0x200);
  w32(sec0 + 36, 0x60000020);

  const size_t sec1 = sec0 + 40;
  std::memcpy(pe.data() + sec1, ".rdata", 6);
  w32(sec1 + 8, 0x400);
  w32(sec1 + 12, 0x2000);
  w32(sec1 + 16, 0x400);
  w32(sec1 + 20, 0x600);
  w32(sec1 + 36, 0x40000040);

  if (!text_code.empty()) std::memcpy(pe.data() + 0x200, text_code.data(), std::min<size_t>(0x400, text_code.size()));
  if (!rdata_bytes.empty()) {
    std::memcpy(pe.data() + 0x600, rdata_bytes.data(), std::min<size_t>(0x400, rdata_bytes.size()));
  }
  return pe;
}

struct WalkHarness {
  std::shared_ptr<PEImage> img_ptr;
  const PEImage& img;
  OverlayMap ov;
  Disassembler disasm;
  SleighEngine sleigh;
  EvalWalkEnv::BlockCacheMap cache;

  explicit WalkHarness(const std::vector<uint8_t>& pe_bytes)
      : img_ptr(PEImage::load_bytes(pe_bytes)),
        img(*img_ptr),
        ov(img_ptr->clone_overlay()),
        disasm(img_ptr->arch()),
        sleigh(img_ptr->arch()) {}
};

void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
  uint8_t raw[4];
  std::memcpy(raw, &v, 4);
  buf.insert(buf.end(), raw, raw + 4);
}

void append_u64(std::vector<uint8_t>& buf, uint64_t v) {
  uint8_t raw[8];
  std::memcpy(raw, &v, 8);
  buf.insert(buf.end(), raw, raw + 8);
}

}  // namespace

TEST(EvalWalkTest, StagedDiamondCorrelatedIndirectJumpX64) {
  // 0x140001000: test ecx, ecx; jz +0x17 (0x14000101B)
  // 0x140001004 (arm0): movabs rax, 0x140001050; mov edx, 0x11; jmp +0x19 (0x140001032)
  // 0x14000101B (arm1): movabs rax, 0x140001060; mov edx, 0x22; jmp +0x02 (0x140001032)
  // 0x140001032 (join): add edx, 1; jmp rax
  // 0x140001050 (t0):   mov eax, edx; ret
  // 0x140001060 (t1):   mov eax, edx; ret
  std::vector<uint8_t> text(0x100, 0xCC);
  const VA base = 0x140001000ULL;
  const VA va_arm0 = base + 0x04;
  const VA va_arm1 = base + 0x20;
  const VA va_join = base + 0x40;
  const VA va_t0 = base + 0x60;
  const VA va_t1 = base + 0x70;

  auto put_jmp32 = [&](size_t at, VA dst) {
    text[at] = 0xE9;
    int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
    std::memcpy(text.data() + at + 1, &rel, 4);
  };
  auto put_jz32 = [&](size_t at, VA dst) {
    text[at] = 0x0F;
    text[at + 1] = 0x84;
    int32_t rel = static_cast<int32_t>(dst - (base + at + 6));
    std::memcpy(text.data() + at + 2, &rel, 4);
  };

  // Entry
  text[0x00] = 0x85;
  text[0x01] = 0xC9;  // test ecx, ecx
  put_jz32(0x02, va_arm1);
  // Fallthrough at +0x08 -> jump to arm0? Actually put arm0 at +0x08!
  const VA real_arm0 = base + 0x08;
  (void)va_arm0;
  size_t p = real_arm0 - base;
  text[p++] = 0x48;
  text[p++] = 0xB8;
  std::memcpy(text.data() + p, &va_t0, 8);
  p += 8;
  text[p++] = 0xBA;
  uint32_t imm11 = 0x11;
  std::memcpy(text.data() + p, &imm11, 4);
  p += 4;
  put_jmp32(p, va_join);

  // arm1
  p = va_arm1 - base;
  text[p++] = 0x48;
  text[p++] = 0xB8;
  std::memcpy(text.data() + p, &va_t1, 8);
  p += 8;
  text[p++] = 0xBA;
  uint32_t imm22 = 0x22;
  std::memcpy(text.data() + p, &imm22, 4);
  p += 4;
  put_jmp32(p, va_join);

  // join: add edx, 1; jmp rax
  p = va_join - base;
  text[p++] = 0x83;
  text[p++] = 0xC2;
  text[p++] = 0x01;
  text[p++] = 0xFF;
  text[p++] = 0xE0;

  // t0 & t1: mov eax, edx; ret
  for (VA tva : {va_t0, va_t1}) {
    size_t tp = tva - base;
    text[tp++] = 0x89;
    text[tp++] = 0xD0;
    text[tp++] = 0xC3;
  }

  WalkHarness h(build_pe64(text, {}));
  ConcolicOptions opts;
  opts.entry_va = base;
  opts.num_args = 1;
  EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
  EvalWalk walk(env);
  walk.run();

  // Staged min-depth worklist must evaluate `join` ONCE after both arms arrive (0 revisits).
  const WalkNode* join_node = nullptr;
  int join_count = 0;
  std::vector<uint64_t> return_consts;
  for (const auto& n : walk.nodes()) {
    if (n.dead) continue;
    if (n.key.is_block_entry() && n.addr == va_join) {
      join_node = &n;
      ++join_count;
    }
    if (n.term.kind == WalkTerminator::Kind::Return) {
      auto rv = walk.graph().constant_of(n.term.return_value);
      ASSERT_TRUE(rv.has_value()) << "Expected correlated concretization at target return";
      return_consts.push_back(*rv);
    }
  }
  ASSERT_EQ(join_count, 1);
  ASSERT_NE(join_node, nullptr);
  EXPECT_EQ(join_node->revisit_count, 0u);
  EXPECT_NE(join_node->way_phi, 0u);
  EXPECT_EQ(join_node->term.kind, WalkTerminator::Kind::Switch);
  EXPECT_TRUE(join_node->term.exhaustive_switch);
  EXPECT_EQ(join_node->term.cases.size(), 2u);

  std::sort(return_consts.begin(), return_consts.end());
  ASSERT_EQ(return_consts.size(), 2u);
  EXPECT_EQ(return_consts[0], 0x12u);
  EXPECT_EQ(return_consts[1], 0x23u);
}

TEST(EvalWalkTest, SequentialDiamondsLinearScaling) {
  // 8 sequential diamonds testing bit i of RCX and adding distinct constants to EAX.
  std::vector<uint8_t> text;
  const VA base = 0x140001000ULL;
  // xor eax, eax
  text.push_back(0x31);
  text.push_back(0xC0);

  for (int i = 0; i < 8; ++i) {
    // test ecx, (1 << i)
    text.push_back(0xF7);
    text.push_back(0xC1);
    append_u32(text, 1u << i);
    // jz +5 (skip arm0: add eax, imm8 (3B) + jmp +5 (2B))
    text.push_back(0x74);
    text.push_back(0x05);
    // arm0: add eax, (i+1); jmp +5 (join)
    text.push_back(0x83);
    text.push_back(0xC0);
    text.push_back(static_cast<uint8_t>(i + 1));
    text.push_back(0xEB);
    text.push_back(0x05);
    // arm1: add eax, (i+10); jmp +0 (join)
    text.push_back(0x83);
    text.push_back(0xC0);
    text.push_back(static_cast<uint8_t>(i + 10));
    text.push_back(0xEB);
    text.push_back(0x00);
  }
  // ret
  text.push_back(0xC3);

  WalkHarness h(build_pe64(text, {}));
  ConcolicOptions opts;
  opts.entry_va = base;
  opts.num_args = 1;
  EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
  EvalWalk walk(env);
  walk.run();

  // Linear scaling (1 + 8*3 = 25 blocks) instead of 2^8 = 256 paths, with 0 revisits
  // and at most 1 concrete widen (Diamond #0 widening concrete EAX=0+1 vs 0+10 to a MergePhi).
  EXPECT_LE(walk.nodes_emitted(), 26u);
  EXPECT_LE(walk.merge_widens(), 1u);
  for (const auto& n : walk.nodes()) {
    if (!n.dead) EXPECT_EQ(n.revisit_count, 0u);
  }
  int ret_count = 0;
  for (const auto& n : walk.nodes()) {
    if (!n.dead && n.term.kind == WalkTerminator::Kind::Return) ++ret_count;
  }
  EXPECT_EQ(ret_count, 1);
}

TEST(EvalWalkTest, LoopHeaderFixpointConvergenceX64) {
  // entry: xor eax, eax; test ecx, ecx; jz done
  // loop:  add eax, ecx; dec ecx; jnz loop
  // done:  ret
  std::vector<uint8_t> text = {
      0x31, 0xC0,  // xor eax, eax
      0x85, 0xC9,  // test ecx, ecx
      0x74, 0x06,  // jz +6 (done)
      0x01, 0xC8,  // loop: add eax, ecx
      0xFF, 0xC9,  // dec ecx
      0x75, 0xFA,  // jnz -6 (loop)
      0xC3,        // done: ret
  };
  const VA base = 0x140001000ULL;
  const VA va_loop = base + 6;

  WalkHarness h(build_pe64(text, {}));
  ConcolicOptions opts;
  opts.entry_va = base;
  opts.num_args = 1;
  EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
  EvalWalk walk(env);
  walk.run();

  EXPECT_EQ(walk.revisit_cap_hits(), 0u);
  const WalkNode* loop_hdr = nullptr;
  int ret_count = 0;
  for (const auto& n : walk.nodes()) {
    if (n.dead) continue;
    if (n.key.is_block_entry() && n.addr == va_loop) loop_hdr = &n;
    if (n.term.kind == WalkTerminator::Kind::Return) ++ret_count;
  }
  ASSERT_NE(loop_hdr, nullptr);
  EXPECT_TRUE(loop_hdr->is_loop_header);
  EXPECT_EQ(loop_hdr->way_phi, 0u);
  EXPECT_LE(loop_hdr->revisit_count, 3u);
  EXPECT_FALSE(loop_hdr->merges.empty());
  for (const auto& m : loop_hdr->merges) {
    EXPECT_TRUE(m.carried);
  }
  EXPECT_GE(ret_count, 1);
}

TEST(EvalWalkTest, ConcreteLoopUnrolling) {
  // mov ecx, 5; xor eax, eax; loop: add eax, ecx; dec ecx; jnz loop; ret
  std::vector<uint8_t> text = {
      0xB9, 0x05, 0x00, 0x00, 0x00,  // mov ecx, 5
      0x31, 0xC0,                    // xor eax, eax
      0x01, 0xC8,                    // loop: add eax, ecx
      0xFF, 0xC9,                    // dec ecx
      0x75, 0xFA,                    // jnz loop
      0xC3,                          // ret
  };
  const VA base = 0x140001000ULL;

  WalkHarness h(build_pe64(text, {}));
  ConcolicOptions opts;
  opts.entry_va = base;
  opts.num_args = 0;
  EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
  EvalWalk walk(env);
  walk.run();

  std::optional<uint64_t> ret_val;
  for (const auto& n : walk.nodes()) {
    if (!n.dead && n.term.kind == WalkTerminator::Kind::Return) {
      ret_val = walk.graph().constant_of(n.term.return_value);
    }
  }
  ASSERT_TRUE(ret_val.has_value());
  EXPECT_EQ(*ret_val, 15u);
}

TEST(EvalWalkTest, RdataJumpTableImageLoadAndForkPolicy) {
  // 0x140001000: test ecx, ecx; setz al; movzx eax, al; movabs rdx, 0x140002000; mov rax, [rdx + rax*8]; jmp rax
  // 0x140001040: mov eax, 0x11; ret
  // 0x140001060: mov eax, 0x22; ret
  std::vector<uint8_t> text(0x100, 0xCC);
  const VA base = 0x140001000ULL;
  const VA rdata_va = 0x140002000ULL;
  const VA t0 = base + 0x40;
  const VA t1 = base + 0x60;

  std::vector<uint8_t> code = {0x85, 0xC9, 0x0F, 0x94, 0xC0, 0x0F, 0xB6, 0xC0, 0x48, 0xBA};
  append_u64(code, rdata_va);
  code.insert(code.end(), {0x48, 0x8B, 0x04, 0xC2, 0xFF, 0xE0});
  std::memcpy(text.data(), code.data(), code.size());

  const uint8_t ret11[] = {0xB8, 0x11, 0x00, 0x00, 0x00, 0xC3};
  const uint8_t ret22[] = {0xB8, 0x22, 0x00, 0x00, 0x00, 0xC3};
  std::memcpy(text.data() + 0x40, ret11, sizeof(ret11));
  std::memcpy(text.data() + 0x60, ret22, sizeof(ret22));

  std::vector<uint8_t> rdata;
  append_u64(rdata, t0);
  append_u64(rdata, t1);

  WalkHarness h(build_pe64(text, rdata));

  // Mode 1: finite_domain=true resolves `.rdata` jump table via `kImageLoad` even with both fork flags off.
  {
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.fork_policy = {};
    opts.indirect.finite_domain = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    EXPECT_EQ(walk.nodes_emitted(), 3u);
    int rets = 0;
    for (const auto& n : walk.nodes()) {
      if (!n.dead && n.term.kind == WalkTerminator::Kind::Return) ++rets;
    }
    EXPECT_EQ(rets, 2);
  }

  // Mode 2: finite_domain=false + fork flags off fails closed with OpenIndirect.
  {
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.fork_policy = {};
    opts.indirect.finite_domain = false;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    EXPECT_EQ(walk.nodes_emitted(), 1u);
    EXPECT_EQ(walk.nodes()[walk.entry_node_id()].term.kind, WalkTerminator::Kind::OpenIndirect);
  }

  // Mode 3: finite_domain=false + fork_on_setcc=true forks at `setz al` and resolves both targets with 3 arch nodes.
  {
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.fork_policy.enable(ConcolicOptions::ForkTrigger::Setcc);
    opts.indirect.finite_domain = false;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    EXPECT_EQ(walk.nodes_emitted(), 3u);
    int rets = 0;
    for (const auto& n : walk.nodes()) {
      if (!n.dead && n.term.kind == WalkTerminator::Kind::Return) ++rets;
    }
    EXPECT_EQ(rets, 2);
  }
}

TEST(EvalWalkTest, LockXchgLocalStackAfterEscapeHonorsInvalidationPolicy) {
  // mov [rcx], rsp             ; 48 89 21 (escapes stack pointer to symbolic addr!)
  // mov dword ptr [rsp-8], 0x2B103F82 ; c7 44 24 f8 82 3f 10 2b
  // mov esi, 0x12345678        ; be 78 56 34 12
  // xchg [rsp-8], esi          ; 87 74 24 f8 (implicit LOCK on local stack!)
  // mov eax, esi               ; 89 f0
  // ret                        ; c3
  std::vector<uint8_t> text = {
      0x48, 0x89, 0x21, 0xC7, 0x44, 0x24, 0xF8, 0x82, 0x3F, 0x10, 0x2B, 0xBE,
      0x78, 0x56, 0x34, 0x12, 0x87, 0x74, 0x24, 0xF8, 0x89, 0xF0, 0xC3,
  };
  const VA base = 0x140001000ULL;
  WalkHarness h(build_pe64(text, {}));

  // symbolic_store_invalidates_stack = false -> concrete propagation preserved!
  {
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.memory.symbolic_store_invalidates_stack = false;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    EXPECT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    auto rv = walk.graph().constant_of(entry.term.return_value);
    ASSERT_TRUE(rv.has_value());
    EXPECT_EQ(*rv, 0x2B103F82ULL);
    for (const auto& eff : entry.effects) {
      EXPECT_NE(eff.kind, EvalEffect::Kind::AtomicRmw);
    }
  }

  // symbolic_store_invalidates_stack = true -> falls back to AtomicRmw and symbolic result.
  {
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.memory.symbolic_store_invalidates_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    EXPECT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    EXPECT_FALSE(walk.graph().constant_of(entry.term.return_value).has_value());
    bool saw_rmw = false;
    for (const auto& eff : entry.effects) {
      if (eff.kind == EvalEffect::Kind::AtomicRmw) saw_rmw = true;
    }
    EXPECT_TRUE(saw_rmw);
  }
}

TEST(EvalWalkTest, SpecialInsnsDivRemAndPureCmovSkip) {
  const VA base = 0x140001000ULL;

  // 1. CPUID concrete vs symbolic + RDTSC + MFENCE + CMOVZ pure forward skip
  {
    // mov eax, 1; mov ecx, 0; cpuid; rdtsc; mfence; test r8d, r8d; mov r9d, 7; cmovz eax, r9d; ret
    std::vector<uint8_t> text = {
        0xB8, 0x01, 0x00, 0x00, 0x00,        // mov eax, 1
        0xB9, 0x00, 0x00, 0x00, 0x00,        // mov ecx, 0
        0x0F, 0xA2,                          // cpuid
        0x0F, 0x31,                          // rdtsc
        0x0F, 0xAE, 0xF0,                    // mfence
        0x45, 0x85, 0xC0,                    // test r8d, r8d
        0x41, 0xB9, 0x07, 0x00, 0x00, 0x00,  // mov r9d, 7
        0x41, 0x0F, 0x44, 0xC1,              // cmovz eax, r9d
        0xC3,                                // ret
    };
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.concrete_cpuid[{1, 0}] = {0xAA, 0xBB, 0xCC, 0xDD};
    opts.concrete_tsc = 0x0000000200000042ULL;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    // CMOVZ folded via pure forward-skip `kSelect` without splitting CFG (1 single node!).
    EXPECT_EQ(walk.nodes_emitted(), 1u);
    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    EXPECT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    bool saw_fence = false;
    for (const auto& eff : entry.effects) {
      if (eff.kind == EvalEffect::Kind::Fence) saw_fence = true;
      EXPECT_NE(eff.kind, EvalEffect::Kind::Cpuid);
      EXPECT_NE(eff.kind, EvalEffect::Kind::Rdtsc);
    }
    EXPECT_TRUE(saw_fence);
    // `eax` after `rdtsc` was `0x42`, then `cmovz eax, 7` -> finite domain `{0x07, 0x42}`!
    auto vals = walk.facts().values(walk.expand_for_facts(entry.term.return_value), 4);
    ASSERT_TRUE(vals.has_value());
    ASSERT_EQ(vals->size(), 2u);
    EXPECT_EQ((*vals)[0], 7u);
    EXPECT_EQ((*vals)[1], 0x42u);
  }

  // 2. Constant div-by-zero traps cleanly; symbolic div emits DivRem + TrapUnless.
  {
    std::vector<uint8_t> div0 = {0x31, 0xD2, 0xB8, 0x0A, 0x00, 0x00, 0x00, 0x31, 0xC9, 0xF7, 0xF1, 0xC3};
    WalkHarness h(build_pe64(div0, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    EXPECT_EQ(walk.nodes()[walk.entry_node_id()].term.kind, WalkTerminator::Kind::Trap);
  }
  {
    // xor edx, edx; mov eax, 100; div ecx; ret
    std::vector<uint8_t> sym_div = {0x31, 0xD2, 0xB8, 0x64, 0x00, 0x00, 0x00, 0xF7, 0xF1, 0xC3};
    WalkHarness h(build_pe64(sym_div, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    EXPECT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    bool saw_div = false;
    bool saw_guard = false;
    for (const auto& eff : entry.effects) {
      if (eff.kind == EvalEffect::Kind::DivRem) saw_div = true;
      if (eff.kind == EvalEffect::Kind::TrapUnless) saw_guard = true;
    }
    EXPECT_TRUE(saw_div);
    EXPECT_TRUE(saw_guard);
  }

  // 3. INT 0x29 FastFail and UD2 Trap
  {
    std::vector<uint8_t> ff = {0xB9, 0x02, 0x00, 0x00, 0x00, 0xCD, 0x29};
    WalkHarness h(build_pe64(ff, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    EXPECT_EQ(walk.fastfails(), 1u);
    EXPECT_EQ(walk.nodes()[walk.entry_node_id()].term.kind, WalkTerminator::Kind::FastFail);
    EXPECT_EQ(walk.graph().constant_of(walk.nodes()[walk.entry_node_id()].term.fastfail_code), 2u);
  }
}

TEST(EvalWalkTest, X86Stdcall64BitRetAndUnknownSpTailFailClosed) {
  const VA base = 0x00401000ULL;
  const VA ext_va = base + 0x80;
  const VA defer_va = base + 0x90;
  const VA noreturn_va = base + 0xA0;

  // 1. x86 stdcall returning 64-bit EDX:EAX:
  // push 2; push 1; call ext_va; add eax, edx; ret
  {
    std::vector<uint8_t> text(0x100, 0xCC);
    size_t p = 0;
    text[p++] = 0x6A;
    text[p++] = 0x02;  // push 2
    text[p++] = 0x6A;
    text[p++] = 0x01;  // push 1
    text[p++] = 0xE8;
    int32_t rel = static_cast<int32_t>(ext_va - (base + p + 4));
    std::memcpy(text.data() + p, &rel, 4);
    p += 4;
    text[p++] = 0x01;
    text[p++] = 0xD0;  // add eax, edx
    text[p++] = 0xC3;  // ret

    WalkHarness h(build_pe32(text));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    CallEffect ce;
    ce.symbol_name = "ext_ret64";
    ce.arity = 2;
    ce.calling_conv = CallingConv::StdCall;
    ce.stdcall_pop_bytes = 8;
    ce.ret_kind = AbiValKind::Gpr64;
    opts.call_boundary.callee_effects[ext_va] = ce;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    EXPECT_EQ(walk.external_calls(), 1u);
    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_TRUE(entry.call.has_value());
    EXPECT_EQ(entry.call->llvm_cc, llvm::CallingConv::X86_StdCall);
    EXPECT_EQ(entry.call->stdcall_pop_bytes, 8u);
    EXPECT_EQ(entry.call->ret_kind, AbiValKind::Gpr64);
    EXPECT_NE(entry.call->result_lo, 0u);
    EXPECT_NE(entry.call->result_hi, 0u);
    EXPECT_EQ(entry.call->arguments.size(), 2u);
    EXPECT_EQ(walk.graph().constant_of(entry.call->arguments[0]), 1u);
    EXPECT_EQ(walk.graph().constant_of(entry.call->arguments[1]), 2u);
    // Continuation block should return cleanly via sentinel_va (proving ESP popped 4+8=12 back to stack_top!).
    int rets = 0;
    for (const auto& n : walk.nodes()) {
      if (!n.dead && n.term.kind == WalkTerminator::Kind::Return) ++rets;
    }
    EXPECT_EQ(rets, 1);
  }

  // 2. Tail jump to external call with symbolic ESP MUST NOT fabricate Return (must fail closed with OpenIndirect Ret).
  {
    // mov esp, ecx; jmp ext_va
    std::vector<uint8_t> text(0x100, 0xCC);
    text[0] = 0x89;
    text[1] = 0xCC;  // mov esp, ecx
    text[2] = 0xE9;
    int32_t rel = static_cast<int32_t>(ext_va - (base + 7));
    std::memcpy(text.data() + 3, &rel, 4);

    WalkHarness h(build_pe32(text));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    CallEffect ce;
    ce.symbol_name = "ext_tail";
    ce.arity = 0;
    opts.call_boundary.callee_effects[ext_va] = ce;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    int ret_terms = 0;
    int open_ret_sites = 0;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      if (n.term.kind == WalkTerminator::Kind::Return) ++ret_terms;
      if (n.term.kind == WalkTerminator::Kind::OpenIndirect && n.term.open_site &&
          n.term.open_site->xfer_kind == WalkIndirectXferKind::Ret) {
        ++open_ret_sites;
        // Post-call load from `[ESP]` must live on the post-call node (after the external call!).
        EXPECT_FALSE(n.call.has_value());
        EXPECT_FALSE(n.effects.empty());
        EXPECT_EQ(n.effects.front().kind, EvalEffect::Kind::Load);
      }
    }
    EXPECT_EQ(ret_terms, 0);
    EXPECT_EQ(open_ret_sites, 1);
  }

  // 3. Deferred VA and NoReturn VA
  {
    std::vector<uint8_t> text(0x100, 0xCC);
    // test ecx, ecx; jz +5 (noreturn); jmp defer_va; jmp noreturn_va
    text[0] = 0x85;
    text[1] = 0xC9;
    text[2] = 0x74;
    text[3] = 0x05;
    text[4] = 0xE9;
    int32_t r1 = static_cast<int32_t>(defer_va - (base + 9));
    std::memcpy(text.data() + 5, &r1, 4);
    text[9] = 0xE9;
    int32_t r2 = static_cast<int32_t>(noreturn_va - (base + 14));
    std::memcpy(text.data() + 10, &r2, 4);
    text[0x90] = 0xC3;
    text[0xA0] = 0xC3;

    WalkHarness h(build_pe32(text));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.call_boundary.defer_vas.insert(defer_va);
    opts.call_boundary.noreturn_vas.insert(noreturn_va);

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    int deferred = 0;
    int noreturns = 0;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      if (n.term.kind == WalkTerminator::Kind::OpenIndirect && n.term.open_site &&
          n.term.open_site->target_kind == "deferred") {
        ++deferred;
      }
      if (n.term.kind == WalkTerminator::Kind::NoReturnCall) ++noreturns;
    }
    EXPECT_EQ(deferred, 1);
    EXPECT_EQ(noreturns, 1);
  }
}

TEST(EvalWalkTest, ResumeIncrementalPrimitivesInjectRecoverAndPrune) {
  // 0x140001000: test edx, edx; jz +2 (0x140001006); jmp rcx; mov eax, 0x99; ret
  // 0x140001040 (t0): mov eax, 0x10; ret
  // 0x140001050 (t1): mov eax, 0x20; ret
  std::vector<uint8_t> text(0x100, 0xCC);
  const VA base = 0x140001000ULL;
  const VA t0 = base + 0x40;
  const VA t1 = base + 0x50;
  text[0] = 0x85;
  text[1] = 0xD2;  // test edx, edx
  text[2] = 0x74;
  text[3] = 0x02;  // jz +2
  text[4] = 0xFF;
  text[5] = 0xE1;  // jmp rcx
  text[6] = 0xB8;
  text[7] = 0x99;
  text[8] = 0x00;
  text[9] = 0x00;
  text[10] = 0x00;
  text[11] = 0xC3;  // ret

  const uint8_t r10[] = {0xB8, 0x10, 0x00, 0x00, 0x00, 0xC3};
  const uint8_t r20[] = {0xB8, 0x20, 0x00, 0x00, 0x00, 0xC3};
  std::memcpy(text.data() + 0x40, r10, sizeof(r10));
  std::memcpy(text.data() + 0x50, r20, sizeof(r20));

  WalkHarness h(build_pe64(text, {}));

  // Part A: inject_site_targets (open switch) -> extend -> prune_site closes default cleanly.
  {
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    uint64_t sid = 0;
    for (const auto& n : walk.nodes()) {
      if (!n.dead && n.term.kind == WalkTerminator::Kind::OpenIndirect && n.term.open_site) {
        sid = n.term.open_site->site_id;
      }
    }
    ASSERT_NE(sid, 0u);
    EXPECT_TRUE(walk.recover_site_rsp(sid, opts.stack_top, true));
    EXPECT_TRUE(walk.inject_site_targets(sid, {t0}, /*keep_open_default=*/true));
    walk.continue_run();
    ASSERT_NE(walk.find_site_node(sid), nullptr);
    EXPECT_TRUE(walk.inject_site_targets(sid, {t1}, /*keep_open_default=*/true));
    walk.continue_run();
    EXPECT_TRUE(walk.prune_site(sid));
    EXPECT_EQ(walk.find_site_node(sid), nullptr);

    int rets = 0;
    for (const auto& n : walk.nodes()) {
      if (!n.dead && n.term.kind == WalkTerminator::Kind::Return) ++rets;
    }
    EXPECT_EQ(rets, 3);
  }

  // Part B: pruning the open indirect site directly peels the dead arm from entry's CondBranch!
  {
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    uint64_t sid = 0;
    for (const auto& n : walk.nodes()) {
      if (!n.dead && n.term.kind == WalkTerminator::Kind::OpenIndirect && n.term.open_site) {
        sid = n.term.open_site->site_id;
      }
    }
    ASSERT_NE(sid, 0u);
    EXPECT_TRUE(walk.prune_site(sid));
    EXPECT_EQ(walk.find_site_node(sid), nullptr);
    EXPECT_EQ(walk.nodes()[walk.entry_node_id()].term.kind, WalkTerminator::Kind::Branch);
  }
}

TEST(EvalWalkTest, DiamondOpaqueClobberNotDroppedOnArm1) {
  // entry: mov dword ptr [rsp-8], 0x11111111; test ecx, ecx; jz arm1
  // arm0:  jmp join
  // arm1:  lea rcx, [rsp-8]; call ext_va; jmp join
  // join:  mov eax, dword ptr [rsp-8]; ret
  std::vector<uint8_t> text(0x120, 0xCC);
  const VA base = 0x140001000ULL;
  const VA va_arm1 = base + 0x20;
  const VA va_join = base + 0x40;
  const VA va_ext = base + 0x80;

  auto put_jmp32 = [&](size_t at, VA dst) {
    text[at] = 0xE9;
    int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
    std::memcpy(text.data() + at + 1, &rel, 4);
  };
  auto put_jz32 = [&](size_t at, VA dst) {
    text[at] = 0x0F;
    text[at + 1] = 0x84;
    int32_t rel = static_cast<int32_t>(dst - (base + at + 6));
    std::memcpy(text.data() + at + 2, &rel, 4);
  };

  size_t p = 0;
  const uint8_t init[] = {0xC7, 0x44, 0x24, 0xF8, 0x11, 0x11, 0x11, 0x11, 0x85, 0xC9};
  std::memcpy(text.data() + p, init, sizeof(init));
  p += sizeof(init);
  put_jz32(p, va_arm1);
  p += 6;
  // arm0 @ +0x10: jmp join
  put_jmp32(p, va_join);

  // arm1 @ +0x20: lea rcx, [rsp-8]; call va_ext; jmp join
  p = va_arm1 - base;
  text[p++] = 0x48;
  text[p++] = 0x8D;
  text[p++] = 0x4C;
  text[p++] = 0x24;
  text[p++] = 0xF8;
  text[p++] = 0xE8;
  int32_t crel = static_cast<int32_t>(va_ext - (base + p + 4));
  std::memcpy(text.data() + p, &crel, 4);
  p += 4;
  put_jmp32(p, va_join);

  // join @ +0x40: mov eax, dword ptr [rsp-8]; ret
  p = va_join - base;
  text[p++] = 0x8B;
  text[p++] = 0x44;
  text[p++] = 0x24;
  text[p++] = 0xF8;
  text[p++] = 0xC3;

  WalkHarness h(build_pe64(text, {}));
  ConcolicOptions opts;
  opts.entry_va = base;
  opts.num_args = 1;
  CallEffect ce;
  ce.symbol_name = "ext_modify_slot";
  ce.arity = 1;
  opts.call_boundary.callee_effects[va_ext] = ce;

  EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
  EvalWalk walk(env);
  walk.run();

  const WalkNode* join_node = nullptr;
  for (const auto& n : walk.nodes()) {
    if (!n.dead && n.key.is_block_entry() && n.addr == va_join) join_node = &n;
  }
  ASSERT_NE(join_node, nullptr);
  ASSERT_EQ(join_node->term.kind, WalkTerminator::Kind::Return);
  // Arm1 clobbered `[rsp-8]` to `Opaque`: `join` MUST NOT constant-fold `eax` to `0x11111111`!
  EXPECT_FALSE(walk.graph().constant_of(join_node->term.return_value).has_value());
  bool saw_load = false;
  for (const auto& eff : join_node->effects) {
    if (eff.kind == EvalEffect::Kind::Load) saw_load = true;
  }
  EXPECT_TRUE(saw_load);
}

TEST(EvalWalkTest, SplitCapGeneralistHasNoPhantomPredecessors) {
  // Concrete loop of 10 iterations with `max_concrete_loop_iters = 3, max_node_splits = 3`:
  // forces entry into split-capped generalist slot `split_id = 3`.
  std::vector<uint8_t> text = {
      0xB9, 0x0A, 0x00, 0x00, 0x00,  // mov ecx, 10
      0x31, 0xC0,                    // xor eax, eax
      0x01, 0xC8,                    // loop: add eax, ecx
      0xFF, 0xC9,                    // dec ecx
      0x75, 0xFA,                    // jnz loop
      0xC3,                          // ret
  };
  const VA base = 0x140001000ULL;
  WalkHarness h(build_pe64(text, {}));
  ConcolicOptions opts;
  opts.entry_va = base;
  opts.num_args = 0;
  opts.budgets.max_concrete_loop_iters = 3;
  opts.budgets.max_node_splits = 3;
  EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
  EvalWalk walk(env);
  walk.run();

  // Verify strict CFG/incoming consistency: every non-synthetic `inc.from_node` MUST exist in `pred.outgoing`.
  for (const auto& n : walk.nodes()) {
    if (n.dead) continue;
    for (const auto& inc : n.incoming) {
      if (inc.from_node == EvalWalk::kSyntheticEntryPred) continue;
      ASSERT_LT(inc.from_node, walk.nodes().size());
      const WalkNode& pred = walk.nodes()[inc.from_node];
      EXPECT_FALSE(pred.dead);
      EXPECT_NE(std::find(pred.outgoing.begin(), pred.outgoing.end(), n.id), pred.outgoing.end())
          << "Phantom predecessor " << inc.from_node << " in node " << n.id;
    }
  }
  for (const auto& [vid, orig] : walk.unknown_origins()) {
    (void)vid;
    EXPECT_NE(orig.node_id, UINT32_MAX);
  }
}

TEST(EvalWalkTest, RevisitCapRollbackPreservesLiveMergePhis) {
  // Topology where `join` is deterministically evaluated at depth 3 with 2 arms (`entry -> a1 -> {join, a2 -> join}`)
  // BEFORE a deeper 3rd arm (`entry -> b1 -> b2 -> b3 -> b4 -> join`, depth 5) arrives while `max_node_revisits = 0`:
  // rollback MUST restore the exact original 2-arm `MergePhi` `ValueId`s!
  std::vector<uint8_t> text(0x200, 0xCC);
  const VA base = 0x140001000ULL;
  const VA va_a1 = base + 0x20;
  const VA va_a2 = base + 0x40;
  const VA va_b1 = base + 0x60;
  const VA va_b2 = base + 0x80;
  const VA va_b3 = base + 0xA0;
  const VA va_b4 = base + 0xC0;
  const VA va_join = base + 0xE0;

  auto put_jmp32 = [&](size_t at, VA dst) {
    text[at] = 0xE9;
    int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
    std::memcpy(text.data() + at + 1, &rel, 4);
  };
  auto put_jz32 = [&](size_t at, VA dst) {
    text[at] = 0x0F;
    text[at + 1] = 0x84;
    int32_t rel = static_cast<int32_t>(dst - (base + at + 6));
    std::memcpy(text.data() + at + 2, &rel, 4);
  };

  // entry (depth 0): test ecx, ecx; jz b1; fallthrough to a1 (base + 8, depth 1)
  size_t p = 0;
  text[p++] = 0x85;
  text[p++] = 0xC9;
  put_jz32(p, va_b1);
  p += 6;

  // a1 (depth 1, at base + 8): test edx, edx; jz a2; fallthrough mov eax, 1; jmp join (depth 2 -> join depth 3)
  text[p++] = 0x85;
  text[p++] = 0xD2;
  put_jz32(p, va_a2);
  p += 6;
  text[p++] = 0xB8;
  uint32_t v1 = 1;
  std::memcpy(text.data() + p, &v1, 4);
  p += 4;
  put_jmp32(p, va_join);
  (void)va_a1;

  // a2 (depth 2): mov eax, 2; jmp join (join -> depth 3, 2 arms, evaluated before b4 runs at depth 4!)
  p = va_a2 - base;
  text[p++] = 0xB8;
  uint32_t v2 = 2;
  std::memcpy(text.data() + p, &v2, 4);
  p += 4;
  put_jmp32(p, va_join);

  // b1 (depth 1) -> b2 (depth 2) -> b3 (depth 3) -> b4 (depth 4) -> join (depth 5!)
  p = va_b1 - base;
  text[p++] = 0x90;
  put_jmp32(p, va_b2);
  p = va_b2 - base;
  text[p++] = 0x90;
  put_jmp32(p, va_b3);
  p = va_b3 - base;
  text[p++] = 0x90;
  put_jmp32(p, va_b4);
  p = va_b4 - base;
  text[p++] = 0xB8;
  uint32_t v3 = 3;
  std::memcpy(text.data() + p, &v3, 4);
  p += 4;
  put_jmp32(p, va_join);

  // join: add eax, 10; ret
  p = va_join - base;
  text[p++] = 0x83;
  text[p++] = 0xC0;
  text[p++] = 0x0A;
  text[p++] = 0xC3;

  WalkHarness h(build_pe64(text, {}));
  ConcolicOptions opts;
  opts.entry_va = base;
  opts.num_args = 2;
  opts.budgets.max_node_revisits = 0;
  EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
  EvalWalk walk(env);
  walk.run();

  EXPECT_GE(walk.revisit_cap_hits(), 1u);
  const WalkNode* join_node = nullptr;
  for (const auto& n : walk.nodes()) {
    if (!n.dead && n.key.is_block_entry() && n.addr == va_join) join_node = &n;
  }
  ASSERT_NE(join_node, nullptr);
  ASSERT_EQ(join_node->term.kind, WalkTerminator::Kind::Return);
  // Every `MergePhi` referenced in `join_node->term.return_value` MUST still exist in `join_node->merges`!
  std::unordered_set<ValueId> defined_phis;
  for (const auto& m : join_node->merges)
    defined_phis.insert(m.phi_value);
  std::vector<ValueId> wl{join_node->term.return_value};
  while (!wl.empty()) {
    ValueId cur = wl.back();
    wl.pop_back();
    const auto& nd = walk.graph().node(cur);
    if (nd.kind == ValueGraph::Kind::Unknown) {
      auto oit = walk.unknown_origins().find(cur);
      ASSERT_NE(oit, walk.unknown_origins().end());
      if (oit->second.kind == UnknownOrigin::Kind::MergePhi) {
        EXPECT_TRUE(defined_phis.contains(cur)) << "Orphaned MergePhi ValueId after rollback!";
      }
    } else if (nd.kind == ValueGraph::Kind::Op) {
      if (nd.a) wl.push_back(nd.a);
      if (nd.b) wl.push_back(nd.b);
      if (nd.opcode == ValueGraph::kSelect && nd.imm) wl.push_back(static_cast<ValueId>(nd.imm));
    }
  }
}

TEST(EvalWalkTest, StackBaseMaterializationInCmovSymbolicAddAndTwoValLoad) {
  const VA base = 0x140001000ULL;

  // Part A: `lea rax, [rsp-0x20]; add rax, rcx; ret` MUST reference `StackBase` and NEVER embed `0x500000...`!
  {
    std::vector<uint8_t> text = {
        0x48, 0x8D, 0x44, 0x24, 0xE0,  // lea rax, [rsp-0x20]
        0x48, 0x01, 0xC8,              // add rax, rcx
        0xC3,                          // ret
    };
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    ASSERT_NE(walk.stack_base_val(), 0u);
    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    bool saw_stack_base = false;
    bool saw_synthetic_va = false;
    std::vector<ValueId> wl{entry.term.return_value};
    while (!wl.empty()) {
      ValueId cur = wl.back();
      wl.pop_back();
      if (cur == walk.stack_base_val()) saw_stack_base = true;
      if (auto c = walk.graph().constant_of(cur)) {
        if (*c >= opts.stack_base && *c < env.stack_arena_end()) saw_synthetic_va = true;
      }
      const auto& nd = walk.graph().node(cur);
      if (nd.kind == ValueGraph::Kind::Op) {
        if (nd.a) wl.push_back(nd.a);
        if (nd.b) wl.push_back(nd.b);
        if (nd.opcode == ValueGraph::kSelect && nd.imm) wl.push_back(static_cast<ValueId>(nd.imm));
      }
    }
    EXPECT_TRUE(saw_stack_base);
    EXPECT_FALSE(saw_synthetic_va);
  }

  // Part B: `cmovz` between two local stack pointers followed by `fork_two_val_loads` resolves `{0xAA, 0xBB}`
  // and compares against `StackBase + rel` rather than a raw synthetic stack VA!
  {
    std::vector<uint8_t> text = {
        0xC7, 0x44, 0x24, 0xF0, 0xAA, 0x00, 0x00, 0x00,  // mov dword ptr [rsp-0x10], 0xAA
        0xC7, 0x44, 0x24, 0xE0, 0xBB, 0x00, 0x00, 0x00,  // mov dword ptr [rsp-0x20], 0xBB
        0x48, 0x8D, 0x44, 0x24, 0xF0,                    // lea rax, [rsp-0x10]
        0x48, 0x8D, 0x5C, 0x24, 0xE0,                    // lea rbx, [rsp-0x20]
        0x85, 0xC9,                                      // test ecx, ecx
        0x48, 0x0F, 0x44, 0xC3,                          // cmovz rax, rbx
        0x8B, 0x00,                                      // mov eax, dword ptr [rax]
        0xC3,                                            // ret
    };
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.fork_policy.enable(ConcolicOptions::ForkTrigger::TwoValLoad);
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::CondBranch);
    // Branch condition MUST NOT contain raw synthetic stack VA literal.
    std::vector<ValueId> wl{entry.term.cond};
    while (!wl.empty()) {
      ValueId cur = wl.back();
      wl.pop_back();
      if (auto c = walk.graph().constant_of(cur)) {
        EXPECT_FALSE(*c >= opts.stack_base && *c < env.stack_arena_end())
            << "Synthetic stack VA leaked into fork_two_val_loads condition: 0x" << std::hex << *c;
      }
      const auto& nd = walk.graph().node(cur);
      if (nd.kind == ValueGraph::Kind::Op) {
        if (nd.a) wl.push_back(nd.a);
        if (nd.b) wl.push_back(nd.b);
        if (nd.opcode == ValueGraph::kSelect && nd.imm) wl.push_back(static_cast<ValueId>(nd.imm));
      }
    }
    std::vector<uint64_t> rets;
    for (const auto& n : walk.nodes()) {
      if (!n.dead && n.term.kind == WalkTerminator::Kind::Return) {
        auto rv = walk.graph().constant_of(n.term.return_value);
        ASSERT_TRUE(rv.has_value());
        rets.push_back(*rv);
      }
    }
    std::sort(rets.begin(), rets.end());
    ASSERT_EQ(rets.size(), 2u);
    EXPECT_EQ(rets[0], 0xAAu);
    EXPECT_EQ(rets[1], 0xBBu);
  }
}

TEST(EvalWalkTest, NonBooleanCbranchAndDivZeroAnd128BitConcreteDiv) {
  const VA base = 0x140001000ULL;

  // 1. Symbolic / 0 traps immediately even when dividend is symbolic.
  {
    std::vector<uint8_t> text = {
        0x31, 0xD2,                    // xor edx, edx
        0x89, 0xC8,                    // mov eax, ecx (symbolic!)
        0x31, 0xDB,                    // xor ebx, ebx
        0xF7, 0xF3,                    // div ebx
        0xB8, 0x01, 0x00, 0x00, 0x00,  // unreachable: mov eax, 1
        0xC3,
    };
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    EXPECT_EQ(walk.nodes()[walk.entry_node_id()].term.kind, WalkTerminator::Kind::Trap);
  }

  // 2. Concrete 128-bit `div r64` folds concretely (`100 / 7 == 14`, rem `2`).
  {
    std::vector<uint8_t> text = {
        0x48, 0xC7, 0xC0, 0x64, 0x00, 0x00, 0x00,  // mov rax, 100
        0x48, 0x31, 0xD2,                          // xor rdx, rdx
        0x48, 0xC7, 0xC1, 0x07, 0x00, 0x00, 0x00,  // mov rcx, 7
        0x48, 0xF7, 0xF1,                          // div rcx
        0x48, 0x01, 0xD0,                          // add rax, rdx (14 + 2 = 16)
        0xC3,
    };
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    EXPECT_EQ(walk.graph().constant_of(entry.term.return_value), 16u);
  }

  // 3. `collect_nonzero_decided` MUST NOT pin a non-boolean 3-value expression `{0, 1, 2}` to `1`.
  {
    ValueGraph g;
    ValueFacts facts(g, [](uint64_t, unsigned) -> std::optional<uint64_t> { return std::nullopt; });
    ValueId wp = g.unknown(8);
    facts.set_values(wp, {0, 1, 2});
    std::map<ValueId, uint64_t> known;
    collect_nonzero_decided(g, facts, wp, nullptr, known);
    EXPECT_TRUE(known.empty());
  }
}

TEST(EvalWalkTest, VaRangeChecksRejectUint64MaxWrapAndTailCallPrune) {
  // 1. UINT64_MAX wrap-around checks in EvalWalkEnv
  {
    std::vector<uint8_t> text = {0xC3};
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = 0x140001000ULL;
    opts.teb_base = 0x7FF00000ULL;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EXPECT_FALSE(env.is_caller_stack_va(0xFFFFFFFFFFFFFFF8ULL, 8));
    EXPECT_FALSE(env.is_teb_va(UINT64_MAX, 1));
    EXPECT_FALSE(env.is_immutable_constant_range(UINT64_MAX - 2ULL, 4));
  }

  // 2. Speculative TailCall pruned via `prune_site` clears `call` and decrements `external_calls`.
  {
    // jmp rcx (with [rsp] == sentinel_va and speculative_indirect_tail_calls = true)
    std::vector<uint8_t> text = {0xFF, 0xE1};
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = 0x140001000ULL;
    opts.num_args = 1;
    opts.call_boundary.speculative_indirect_tail_calls = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    EXPECT_EQ(walk.external_calls(), 1u);
    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_TRUE(entry.call.has_value());
    ASSERT_TRUE(entry.call->is_tail_sentinel);
    ASSERT_TRUE(entry.term.open_site.has_value());
    const uint64_t sid = entry.term.open_site->site_id;
    EXPECT_TRUE(walk.prune_site(sid));
    EXPECT_EQ(walk.external_calls(), 0u);
    EXPECT_FALSE(walk.nodes()[walk.entry_node_id()].call.has_value());
    EXPECT_EQ(walk.find_site_node(sid), nullptr);
  }
}

TEST(EvalWalkTest, LockCmpxchgMidBlockDoesNotEmitSpuriousStore) {
  // `mov rax, r8; lock cmpxchg [rcx], rdx; ret`
  // Must emit exactly 1 `AtomicCmpXchg` effect and 0 non-atomic `Store` effects across all live nodes.
  std::vector<uint8_t> text = {
      0x4C, 0x89, 0xC0,              // mov rax, r8
      0xF0, 0x48, 0x0F, 0xB1, 0x11,  // lock cmpxchg qword ptr [rcx], rdx
      0xC3,                          // ret
  };
  WalkHarness h(build_pe64(text, {}));
  ConcolicOptions opts;
  opts.entry_va = 0x140001000ULL;
  opts.num_args = 4;
  EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
  EvalWalk walk(env);
  walk.run();

  size_t cmpxchg_count = 0;
  size_t store_count = 0;
  size_t ret_count = 0;
  for (const auto& n : walk.nodes()) {
    if (n.dead) continue;
    for (const auto& eff : n.effects) {
      if (eff.kind == EvalEffect::Kind::AtomicCmpXchg) ++cmpxchg_count;
      if (eff.kind == EvalEffect::Kind::Store) ++store_count;
    }
    if (n.term.kind == WalkTerminator::Kind::Return) ++ret_count;
  }
  EXPECT_EQ(cmpxchg_count, 1u);
  EXPECT_EQ(store_count, 0u);
  EXPECT_GE(ret_count, 1u);
}

TEST(EvalWalkTest, RevisitDroppingSuccessorRebuildsPendingJoinAndCleansOrphans) {
  // Exact reproduction of revisit dropping an edge to a pending join `J` whose RSP is tracked:
  // - `entry`: `test ecx, ecx; jz arm_A; jmp arm_B`
  // - `arm_A`: `movabs rax, va_t1; jmp X`
  // - `arm_B`: `test edx, edx; jz B_to_J; jmp B2`
  // - `X`: `jmp J` (first evaluated with RSP = stack_top, rax = va_t1 -> routes to `J(rsp=stack_top)`)
  // - `B_to_J`: `movabs rax, va_t0; jmp J` (joins `J` -> `J` pending at depth 3 with [X, B_to_J])
  // - `B2`: `sub rsp, 8; movabs rax, va_t2; jmp X` (widens `X`'s RSP -> re-queues `X` at depth 2 < depth 3!)
  // - `X` re-evaluates before `J` pops, drops edge to `J`, and routes to `J2(rsp=0)`.
  // `J` MUST rebuild with only `[B_to_J]` and NEVER emit a phantom switch case to `va_t1`!
  std::vector<uint8_t> text(0x300, 0xCC);
  const VA base = 0x140001000ULL;
  const VA va_armA = base + 0x20;
  const VA va_armB = base + 0x40;
  const VA va_X = base + 0x60;
  const VA va_BtoJ = base + 0x80;
  const VA va_B2 = base + 0xA0;
  const VA va_J = base + 0xC0;
  const VA va_t0 = base + 0x100;
  const VA va_t1 = base + 0x120;
  const VA va_t2 = base + 0x140;

  auto put_jmp32 = [&](size_t at, VA dst) {
    text[at] = 0xE9;
    int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
    std::memcpy(text.data() + at + 1, &rel, 4);
  };
  auto put_jz32 = [&](size_t at, VA dst) {
    text[at] = 0x0F;
    text[at + 1] = 0x84;
    int32_t rel = static_cast<int32_t>(dst - (base + at + 6));
    std::memcpy(text.data() + at + 2, &rel, 4);
  };
  auto put_movabs_rax = [&](size_t& p, VA imm) {
    text[p++] = 0x48;
    text[p++] = 0xB8;
    std::memcpy(text.data() + p, &imm, 8);
    p += 8;
  };

  // entry: test ecx, ecx; jz arm_A; fallthrough arm_B_inline -> test edx, edx; jz B_to_J; jmp B2
  size_t p = 0;
  text[p++] = 0x85;
  text[p++] = 0xC9;
  put_jz32(p, va_armA);
  p += 6;
  // fallthrough at base + 8 is arm_B (depth 1):
  text[p++] = 0x85;
  text[p++] = 0xD2;
  put_jz32(p, va_BtoJ);
  p += 6;
  put_jmp32(p, va_B2);
  (void)va_armB;

  // arm_A (depth 1): movabs rax, va_t1; jmp X
  p = va_armA - base;
  put_movabs_rax(p, va_t1);
  put_jmp32(p, va_X);

  // X (depth 2): jmp J
  p = va_X - base;
  put_jmp32(p, va_J);

  // B_to_J (depth 2): movabs rax, va_t0; jmp J
  p = va_BtoJ - base;
  put_movabs_rax(p, va_t0);
  put_jmp32(p, va_J);

  // B2 (depth 2): sub rsp, 8; movabs rax, va_t2; jmp X
  p = va_B2 - base;
  text[p++] = 0x48;
  text[p++] = 0x83;
  text[p++] = 0xEC;
  text[p++] = 0x08;
  put_movabs_rax(p, va_t2);
  put_jmp32(p, va_X);

  // J: jmp rax
  p = va_J - base;
  text[p++] = 0xFF;
  text[p++] = 0xE0;

  // t0: mov eax, 10; ret
  p = va_t0 - base;
  text[p++] = 0xB8;
  uint32_t r0 = 10;
  std::memcpy(text.data() + p, &r0, 4);
  p += 4;
  text[p++] = 0xC3;

  // t1: mov eax, 11; ret (MUST remain reachable only from X->J2, NEVER from J(rsp=stack_top)!)
  p = va_t1 - base;
  text[p++] = 0xB8;
  uint32_t r1 = 11;
  std::memcpy(text.data() + p, &r1, 4);
  p += 4;
  text[p++] = 0xC3;

  // t2: add rsp, 8; mov eax, 12; ret
  p = va_t2 - base;
  text[p++] = 0x48;
  text[p++] = 0x83;
  text[p++] = 0xC4;
  text[p++] = 0x08;
  text[p++] = 0xB8;
  uint32_t r2 = 12;
  std::memcpy(text.data() + p, &r2, 4);
  p += 4;
  text[p++] = 0xC3;

  WalkHarness h(build_pe64(text, {}));
  ConcolicOptions opts;
  opts.entry_va = base;
  opts.num_args = 2;
  opts.node_key.track_rsp_in_ranges = {{va_J, va_J + 1}};
  EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
  EvalWalk walk(env);
  walk.run();

  // Locate `J` with `rsp == opts.stack_top`: it MUST have only 1 incoming edge (`B_to_J`) and jump directly to `va_t0`
  // (never a phantom switch case to `va_t1`).
  const WalkNode* j_top = nullptr;
  for (const auto& n : walk.nodes()) {
    if (!n.dead && n.key.is_block_entry() && n.addr == va_J && n.key.base.rsp == opts.stack_top) {
      j_top = &n;
    }
    if (!n.dead) {
      // Every surviving node's `incoming[i].merge_values.size()` must match `n.merges.size()`.
      for (const auto& inc : n.incoming) {
        EXPECT_EQ(inc.merge_values.size(), n.merges.size());
      }
    }
  }
  ASSERT_NE(j_top, nullptr);
  EXPECT_EQ(j_top->incoming.size(), 1u);
  EXPECT_EQ(j_top->term.kind, WalkTerminator::Kind::Branch);
  ASSERT_LT(j_top->term.target, walk.nodes().size());
  EXPECT_EQ(walk.nodes()[j_top->term.target].addr, va_t0);

  // Variant B: inline `B2` directly on `arm_B`'s fallthrough (depth 2) so `X` re-evaluates and drops `J`
  // while `J` is STILL pending (unevaluated) in `ready_queue_` at depth 3.
  {
    std::vector<uint8_t> text2 = text;
    size_t q = 8;  // arm_B at base + 8: test edx, edx; jz B_to_J; sub rsp, 8; movabs rax, va_t2; jmp X
    text2[q++] = 0x85;
    text2[q++] = 0xD2;
    text2[q] = 0x0F;
    text2[q + 1] = 0x84;
    int32_t jz_rel = static_cast<int32_t>(va_BtoJ - (base + q + 6));
    std::memcpy(text2.data() + q + 2, &jz_rel, 4);
    q += 6;
    text2[q++] = 0x48;
    text2[q++] = 0x83;
    text2[q++] = 0xEC;
    text2[q++] = 0x08;
    text2[q++] = 0x48;
    text2[q++] = 0xB8;
    std::memcpy(text2.data() + q, &va_t2, 8);
    q += 8;
    text2[q] = 0xE9;
    int32_t jmp_rel = static_cast<int32_t>(va_X - (base + q + 5));
    std::memcpy(text2.data() + q + 1, &jmp_rel, 4);

    WalkHarness h2(build_pe64(text2, {}));
    EvalWalkEnv env2(h2.img, h2.disasm, h2.sleigh, h2.ov, opts, h2.cache);
    EvalWalk walk2(env2);
    walk2.run();

    const WalkNode* j_top2 = nullptr;
    for (const auto& n : walk2.nodes()) {
      if (!n.dead && n.key.is_block_entry() && n.addr == va_J && n.key.base.rsp == opts.stack_top) {
        j_top2 = &n;
      }
    }
    ASSERT_NE(j_top2, nullptr);
    EXPECT_EQ(j_top2->incoming.size(), 1u);
    EXPECT_EQ(j_top2->term.kind, WalkTerminator::Kind::Branch);
    ASSERT_LT(j_top2->term.target, walk2.nodes().size());
    EXPECT_EQ(walk2.nodes()[j_top2->term.target].addr, va_t0);
  }
}

TEST(EvalWalkTest, ArenaThreadPrivateSummaryAndFactsCache) {
  const VA base = 0x140001000ULL;

  // 1. `MemoryArenaSpec::thread_private` defaults to false (LOCK CMPXCHG fails closed as `AtomicCmpXchg`),
  //    while explicit `thread_private = true` allows private promotion without `AtomicCmpXchg`.
  {
    const VA arena_va = 0x140003000ULL;
    std::vector<uint8_t> text = {
        0x48, 0xB9, 0,    0,    0,    0, 0, 0, 0, 0,  // movabs rcx, arena_va
        0x31, 0xC0,                                   // xor eax, eax
        0xBA, 0x01, 0x00, 0x00, 0x00,                 // mov edx, 1
        0xF0, 0x0F, 0xB1, 0x11,                       // lock cmpxchg dword ptr [rcx], edx
        0xC3,                                         // ret
    };
    std::memcpy(text.data() + 2, &arena_va, 8);
    std::vector<uint8_t> data(0x100, 0);

    auto count_atomics = [&](bool thread_private) {
      WalkHarness h(build_pe64(text, {}, data));
      ConcolicOptions opts;
      opts.entry_va = base;
      MemoryArenaSpec arena;
      arena.name = "vmctx";
      arena.base_va = arena_va;
      arena.size = 0x100;
      arena.thread_private = thread_private;
      opts.memory.arenas.push_back(arena);
      EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
      EvalWalk walk(env);
      walk.run();
      size_t n = 0;
      for (const auto& nd : walk.nodes()) {
        if (nd.dead) continue;
        for (const auto& eff : nd.effects) {
          if (eff.kind == EvalEffect::Kind::AtomicCmpXchg) ++n;
        }
      }
      return n;
    };
    EXPECT_EQ(count_atomics(/*thread_private=*/false), 1u);
    EXPECT_EQ(count_atomics(/*thread_private=*/true), 0u);
  }

  // 4. `FunctionSummary` tracks `x64_max_stack_args` through direct `[rsp+off]` and tracked
  //    `mov rbp, rsp` frames, while failing closed (`std::nullopt`) on untracked GPR copies of RSP
  //    and home-space LEA.
  {
    // Direct `[rsp + 0x28]` -> reads 5th argument (`x64_max_stack_args == 1`).
    std::vector<uint8_t> text_direct = {
        0x48, 0x8B, 0x44, 0x24, 0x28,  // mov rax, [rsp + 0x28]
        0xC3,                          // ret
    };
    WalkHarness h0(build_pe64(text_direct, {}));
    const FunctionSummary s0 = summarize_function(h0.disasm, h0.ov, base);
    ASSERT_TRUE(s0.x64_max_stack_args.has_value());
    EXPECT_EQ(*s0.x64_max_stack_args, 1);

    // Tracked RBP frame (`push rbp; mov rbp, rsp; mov rax, [rbp + 0x30]; pop rbp; ret`):
    // `rbp == entry_rsp - 8`, so `[rbp + 0x30] == [entry_rsp + 0x28]` -> `x64_max_stack_args == 1`.
    std::vector<uint8_t> text_rbp = {
        0x55,                    // push rbp
        0x48, 0x89, 0xE5,        // mov rbp, rsp
        0x48, 0x8B, 0x45, 0x30,  // mov rax, [rbp + 0x30]
        0x5D,                    // pop rbp
        0xC3,                    // ret
    };
    WalkHarness h_rbp(build_pe64(text_rbp, {}));
    const FunctionSummary s_rbp = summarize_function(h_rbp.disasm, h_rbp.ov, base);
    ASSERT_TRUE(s_rbp.x64_max_stack_args.has_value());
    EXPECT_EQ(*s_rbp.x64_max_stack_args, 1);

    // `mov r11, rsp; mov rax, [r11 + 0x28]; ret` -> untracked RSP alias fails closed (`std::nullopt`).
    std::vector<uint8_t> text_copy = {
        0x49, 0x89, 0xE3,        // mov r11, rsp
        0x49, 0x8B, 0x43, 0x28,  // mov rax, [r11 + 0x28]
        0xC3,                    // ret
    };
    WalkHarness h1(build_pe64(text_copy, {}));
    const FunctionSummary s1 = summarize_function(h1.disasm, h1.ov, base);
    EXPECT_FALSE(s1.x64_max_stack_args.has_value());

    // `lea rax, [rsp + 0x08]; ret` -> takes address of home-space / stack args (`std::nullopt`).
    std::vector<uint8_t> text_lea = {
        0x48, 0x8D, 0x44, 0x24, 0x08,  // lea rax, [rsp + 0x08]
        0xC3,                          // ret
    };
    WalkHarness h2(build_pe64(text_lea, {}));
    const FunctionSummary s2 = summarize_function(h2.disasm, h2.ov, base);
    EXPECT_FALSE(s2.x64_max_stack_args.has_value());

    // Straddling 16-byte load starting below 0x28 (`movdqu xmm0, [rsp + 0x20]; ret`) reads `[0x20..0x2F]` -> 1.
    std::vector<uint8_t> text_straddle = {
        0xF3, 0x0F, 0x6F, 0x44, 0x24, 0x20,  // movdqu xmm0, [rsp + 0x20]
        0xC3,                                // ret
    };
    WalkHarness h3(build_pe64(text_straddle, {}));
    const FunctionSummary s3 = summarize_function(h3.disasm, h3.ov, base);
    ASSERT_TRUE(s3.x64_max_stack_args.has_value());
    EXPECT_EQ(*s3.x64_max_stack_args, 1);

    // Implicit `POP` reading `[entry_rsp + 0x28]` (`add rsp, 0x28; pop rax; sub rsp, 0x30; ret`) -> 1.
    std::vector<uint8_t> text_pop = {
        0x48, 0x83, 0xC4, 0x28,  // add rsp, 0x28
        0x58,                    // pop rax
        0x48, 0x83, 0xEC, 0x30,  // sub rsp, 0x30
        0xC3,                    // ret
    };
    WalkHarness h4(build_pe64(text_pop, {}));
    const FunctionSummary s4 = summarize_function(h4.disasm, h4.ov, base);
    ASSERT_TRUE(s4.x64_max_stack_args.has_value());
    EXPECT_EQ(*s4.x64_max_stack_args, 1);

    // `RBP` in `index_reg` (`push rbp; mov rbp, rsp; xor eax, eax; mov rax, [rax+rbp+0x30]; pop rbp; ret`) fails
    // closed.
    std::vector<uint8_t> text_bp_idx = {
        0x55,                          // push rbp
        0x48, 0x89, 0xE5,              // mov rbp, rsp
        0x31, 0xC0,                    // xor eax, eax
        0x48, 0x8B, 0x44, 0x28, 0x30,  // mov rax, [rax + rbp + 0x30]
        0x5D,                          // pop rbp
        0xC3,                          // ret
    };
    WalkHarness h5(build_pe64(text_bp_idx, {}));
    const FunctionSummary s5 = summarize_function(h5.disasm, h5.ov, base);
    EXPECT_FALSE(s5.x64_max_stack_args.has_value());

    // Non-zero SP at `RET` (`add rsp, 0x30; ret`) fails closed (`std::nullopt`).
    std::vector<uint8_t> text_ret_nz = {
        0x48, 0x83, 0xC4, 0x30,  // add rsp, 0x30
        0xC3,                    // ret
    };
    WalkHarness h6(build_pe64(text_ret_nz, {}));
    const FunctionSummary s6 = summarize_function(h6.disasm, h6.ov, base);
    EXPECT_FALSE(s6.x64_max_stack_args.has_value());

    // `POP [rsp + disp]` computes EA using post-increment RSP: `sub rsp, 8; pop qword ptr [rsp+0x28]; ret` -> 1.
    std::vector<uint8_t> text_pop_mem = {
        0x48, 0x83, 0xEC, 0x08,  // sub rsp, 8
        0x8F, 0x44, 0x24, 0x28,  // pop qword ptr [rsp + 0x28]
        0xC3,                    // ret
    };
    WalkHarness h7(build_pe64(text_pop_mem, {}));
    const FunctionSummary s7 = summarize_function(h7.disasm, h7.ov, base);
    ASSERT_TRUE(s7.x64_max_stack_args.has_value());
    EXPECT_EQ(*s7.x64_max_stack_args, 1);

    // Un-analyzed `CALL` inside callee (`call +5; ret`) fails closed (`std::nullopt`).
    std::vector<uint8_t> text_call = {
        0xE8, 0x01, 0x00, 0x00, 0x00,  // call next+1
        0xC3,                          // ret
        0xC3,                          // callee: ret
    };
    WalkHarness h8(build_pe64(text_call, {}));
    const FunctionSummary s8 = summarize_function(h8.disasm, h8.ov, base);
    EXPECT_FALSE(s8.x64_max_stack_args.has_value());
  }

  // 3. `ValueFacts` unconditional negative cache stays populated across `clear_caches()` even with an
  //    unrelated `custom_values_` entry present, yet still respects domains registered on cone leaves.
  {
    ValueGraph g;
    ValueFacts facts(g, [](uint64_t, unsigned) -> std::optional<uint64_t> { return std::nullopt; });
    ValueId x = g.unknown(64);
    ValueId y = g.unknown(64);
    ValueId wp = g.unknown(8);
    ValueId expr = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), x, y, 64);
    facts.set_values(wp, {1, 2});
    EXPECT_FALSE(facts.prove_constant(expr).has_value());
    facts.clear_caches();
    EXPECT_FALSE(facts.prove_constant(expr).has_value());
    // Constraining the actual cone leaves MUST bypass the cached negative entry and prove `3 + 4 == 7`.
    facts.set_values(x, {3});
    facts.set_values(y, {4});
    auto folded = facts.prove_constant(expr);
    ASSERT_TRUE(folded.has_value());
    EXPECT_EQ(*folded, 7u);
  }
}

TEST(EvalWalkTest, OrthogonalTwoValLoadsTrackedStoresAndChainedImageLoads) {
  constexpr VA base = 0x140001000ULL;
  constexpr VA rdata_va = 0x140002000ULL;

  // 1. `internal_ranges` must NOT silently force `fork_two_val_loads` on 2-valued immutable constant loads:
  //    the load stays a straight-line `kImageLoad` (zero `MidBlockFork` splits).
  {
    std::vector<uint8_t> text = {
        0x83, 0xE1, 0x01,                                            // and ecx, 1
        0x48, 0xBA, 0x00, 0x20, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00,  // mov rdx, 0x140002000
        0x0F, 0xB7, 0x04, 0x4A,                                      // movzx eax, word ptr [rdx + rcx*2]
        0xC3,                                                        // ret
    };
    std::vector<uint8_t> rdata = {0x11, 0x00, 0x22, 0x00};
    WalkHarness h(build_pe64(text, rdata));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.fork_policy = {};
    opts.indirect.finite_domain = true;
    opts.call_boundary.internal_ranges = {{base, base + 0x100}};
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    EXPECT_EQ(walk.nodes_emitted(), 1u);
    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    EXPECT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    ValueId rv = entry.term.return_value;
    while (walk.graph().node(rv).kind == ValueGraph::Kind::Op &&
           walk.graph().node(rv).opcode == static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT)) {
      rv = walk.graph().node(rv).a;
    }
    EXPECT_EQ(walk.graph().node(rv).opcode, ValueGraph::kImageLoad);
  }

  // 2. 2-valued local-stack `CPUI_STORE` (`mov [rax], rdx` where `rax in {rsp-0x10, rsp-0x20}`) forks
  //    cleanly on `addr == StackBase + rel` without leaking synthetic stack VAs or falsely marking
  //    `stack_addr_escaped`, and preserves concrete slot contents on both arms.
  {
    std::vector<uint8_t> text = {
        0xC7, 0x44, 0x24, 0xF0, 0x10, 0x00, 0x00, 0x00,  // mov dword ptr [rsp-0x10], 0x10
        0xC7, 0x44, 0x24, 0xE0, 0x20, 0x00, 0x00, 0x00,  // mov dword ptr [rsp-0x20], 0x20
        0x48, 0x8D, 0x44, 0x24, 0xF0,                    // lea rax, [rsp-0x10]
        0x48, 0x8D, 0x5C, 0x24, 0xE0,                    // lea rbx, [rsp-0x20]
        0x85, 0xC9,                                      // test ecx, ecx
        0x48, 0x0F, 0x44, 0xC3,                          // cmovz rax, rbx
        0x89, 0x10,                                      // mov dword ptr [rax], edx
        0x8B, 0x44, 0x24, 0xF0,                          // mov eax, dword ptr [rsp-0x10]
        0x03, 0x44, 0x24, 0xE0,                          // add eax, dword ptr [rsp-0x20]
        0xC3,                                            // ret
    };
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    opts.fork_policy = {};
    opts.indirect.finite_domain = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::CondBranch);
    // No synthetic stack VA leak in branch condition.
    std::vector<ValueId> wl{entry.term.cond};
    while (!wl.empty()) {
      ValueId cur = wl.back();
      wl.pop_back();
      if (auto c = walk.graph().constant_of(cur)) {
        EXPECT_FALSE(*c >= opts.stack_base && *c < env.stack_arena_end())
            << "Synthetic stack VA leaked into 2-val store fork cond: 0x" << std::hex << *c;
      }
      const auto& nd = walk.graph().node(cur);
      if (nd.kind == ValueGraph::Kind::Op) {
        if (nd.a) wl.push_back(nd.a);
        if (nd.b) wl.push_back(nd.b);
        if (nd.opcode == ValueGraph::kSelect && nd.imm) wl.push_back(static_cast<ValueId>(nd.imm));
      }
    }
    int rets = 0;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      EXPECT_FALSE(n.exit_stack_addr_escaped) << "Spurious stack_addr_escaped on forked 2-val stack store";
      if (n.term.kind == WalkTerminator::Kind::Return) {
        ++rets;
        EXPECT_NE(walk.graph().node(n.term.return_value).kind, ValueGraph::Kind::Unknown);
      }
    }
    EXPECT_EQ(rets, 2);
  }

  // 3. `ValueFacts::eval_value_set` retains exact finite domains through chained `kImageLoad` stages
  //    driven by finite `kSelect` sources while refusing to explode unbounded byte-masked `Unknown`s
  //    beyond `kMaxCases`.
  {
    ValueGraph g;
    std::array<uint8_t, 32> lut{};
    for (size_t i = 0; i < 32; ++i)
      lut[i] = static_cast<uint8_t>((i >> 4) ^ (i & 1u));
    ValueFacts facts(g, [&](uint64_t va, unsigned sz) -> std::optional<uint64_t> {
      if (sz != 1 || va < rdata_va || va >= rdata_va + lut.size()) return std::nullopt;
      return lut[static_cast<size_t>(va - rdata_va)];
    });
    ValueId carry = g.constant(0, 64);
    for (unsigned stage = 0; stage < 5; ++stage) {
      ValueId cond = g.unknown(8);
      ValueId sel = g.select(cond, g.constant(3, 64), g.constant(2, 64));
      ValueId c_sh = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_LEFT), carry, g.constant(4, 64), 64);
      ValueId idx = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_OR), c_sh, sel, 64);
      ValueId addr = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), g.constant(rdata_va, 64), idx, 64);
      ValueId ld = g.image_load(addr, 1);
      carry = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT), ld, 0, 64);
    }
    auto vals = facts.values(carry, 4);
    ASSERT_TRUE(vals.has_value());
    EXPECT_EQ(*vals, (std::vector<uint64_t>{0, 1}));

    // Unbounded multi-nibble LUT chains (`16^5 > kMaxCases`) must NOT be bootstrapped via `known_bits`
    // inside `eval_value_set`, keeping `mem_load` bounded so deep data-LUT chains stay flat `EvalEffect::Load`s.
    ValueId raw_arg = g.unknown(64);
    ValueId unb_carry = g.constant(0, 64);
    for (unsigned stage = 0; stage < 5; ++stage) {
      ValueId shifted = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_RIGHT), raw_arg, g.constant(stage * 4u, 64), 64);
      ValueId nib = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_AND), shifted, g.constant(0xFu, 64), 64);
      ValueId c_sh = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_LEFT), unb_carry, g.constant(4, 64), 64);
      ValueId idx = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_OR), c_sh, nib, 64);
      ValueId addr = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), g.constant(rdata_va, 64), idx, 64);
      ValueId ld = g.image_load(addr, 1);
      unb_carry = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT), ld, 0, 64);
    }
    EXPECT_FALSE(facts.values(unb_carry, 4).has_value());
  }

  // 4. 2-valued local-stack `CPUI_STORE` at `(insn_idx == 0, op_idx == 0)` of a target block produces
  //    synthetic mid-block arms (`is_block_entry() == false`), never inflating `nodes_emitted()`.
  {
    std::vector<uint8_t> text(0x40, 0xCC);
    const std::vector<uint8_t> head = {
        0xC7, 0x44, 0x24, 0xF0, 0x10, 0x00, 0x00, 0x00,  // mov dword ptr [rsp-0x10], 0x10
        0xC7, 0x44, 0x24, 0xE0, 0x20, 0x00, 0x00, 0x00,  // mov dword ptr [rsp-0x20], 0x20
        0x48, 0x8D, 0x44, 0x24, 0xF0,                    // lea rax, [rsp-0x10]
        0x48, 0x8D, 0x5C, 0x24, 0xE0,                    // lea rbx, [rsp-0x20]
        0x85, 0xC9,                                      // test ecx, ecx
        0x48, 0x0F, 0x44, 0xC3,                          // cmovz rax, rbx
        0xEB, 0x0E,                                      // jmp +0x0E -> 0x140001030
    };
    std::memcpy(text.data(), head.data(), head.size());
    const std::vector<uint8_t> tail = {
        0x89, 0x10,              // 0x140001030 (insn 0, op 0): mov dword ptr [rax], edx
        0x8B, 0x44, 0x24, 0xF0,  // mov eax, dword ptr [rsp-0x10]
        0x03, 0x44, 0x24, 0xE0,  // add eax, dword ptr [rsp-0x20]
        0xC3,                    // ret
    };
    std::memcpy(text.data() + 0x30, tail.data(), tail.size());

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    opts.fork_policy = {};
    opts.indirect.finite_domain = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    // Only the 2 architectural blocks (`base` and `base+0x30`) count as block entries.
    EXPECT_EQ(walk.nodes_emitted(), 2u);
    int store_mid_nodes = 0;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      if (n.entry_forced_store_va.has_value()) {
        EXPECT_FALSE(n.key.is_block_entry());
        ++store_mid_nodes;
      }
    }
    EXPECT_EQ(store_mid_nodes, 2);
  }

  // 5. 2-valued stack-derived store where one arm lands outside `karyo_cstack` (upper OOB / caller stack)
  //    MUST fail closed (no `MidBlockFork`, no synthetic stack VA leak, preserves exact semantics on OOB arm).
  {
    std::vector<uint8_t> text = {
        0xC7, 0x44, 0x24, 0xF0, 0x11, 0x11, 0x11, 0x11,  // mov dword ptr [rsp-0x10], 0x11111111
        0x83, 0xE1, 0x01,                                // and ecx, 1
        0x48, 0xC1, 0xE1, 0x06,                          // shl rcx, 6  (delta in {0, 0x40})
        0x48, 0x8D, 0x44, 0x0C, 0xF0,                    // lea rax, [rsp + rcx - 0x10] (va1 = stack_top+0x30 > end)
        0x89, 0x10,                                      // mov dword ptr [rax], edx
        0x8B, 0x44, 0x24, 0xF0,                          // mov eax, dword ptr [rsp-0x10]
        0xC3,                                            // ret
    };
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    opts.fork_policy = {};
    opts.indirect.finite_domain = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    EXPECT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    EXPECT_EQ(walk.nodes_emitted(), 1u);
    for (const auto& n : walk.nodes()) {
      EXPECT_FALSE(n.entry_forced_store_va.has_value());
    }
  }
}

TEST(EvalWalkTest, LinearChainCoalescePreservesConstOverlayAndResumeRegRecovery) {
  constexpr VA base = 0x140001000ULL;
  constexpr VA rdata_va = 0x140002000ULL;

  // 1. Linear-chain coalescing before `max_refine_blocks`:
  //    12 sequential `jmp` blocks exceed `max_refine_blocks = 4` raw, but coalesce into 1 block
  //    before checking the cap, allowing indirect-target refinement to resolve `jmp rax`.
  {
    std::vector<uint8_t> text(0x200, 0xCC);
    for (size_t i = 0; i < 12; ++i) {
      const size_t off = i * 8;
      text[off] = 0x90;      // nop
      text[off + 1] = 0xEB;  // jmp +6 -> next 8-byte slot
      text[off + 2] = 0x05;
    }
    // Block 12 at off=0x60: compute `rax = (base + 0x100) + ((rcx * (rcx + 1)) & 1)` -> always base+0x100
    // wait: LLVM simplifies `(rcx * (rcx + 1)) & 1` via `mba_simplify`, or simpler: push/pop + `sub rax, rcx; add rax,
    // rcx` via a conditional diamond whose two arms store the same target into `[rsp-8]` then `jmp [rsp-8]`.
    const std::vector<uint8_t> tail = {
        0x48, 0xB8, 0x00, 0x11, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00,  // movabs rax, 0x140001100
        0x48, 0x89, 0x44, 0x24, 0xF8,                                // mov [rsp-8], rax
        0x85, 0xC9,                                                  // test ecx, ecx
        0x74, 0x05,                                                  // jz +5 (to off+0x18)
        0x90, 0x90, 0x90, 0xEB, 0x00,                                // nop; nop; nop; jmp next
        0xFF, 0x64, 0x24, 0xF8,                                      // jmp qword ptr [rsp-8]
    };
    std::memcpy(text.data() + 0x60, tail.data(), tail.size());
    // Target at 0x140001100 (off=0x100): mov eax, 77; ret
    const std::vector<uint8_t> tgt = {0xB8, 0x4D, 0x00, 0x00, 0x00, 0xC3};
    std::memcpy(text.data() + 0x100, tgt.data(), tgt.size());

    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.indirect.finite_domain = true;
    opts.indirect.max_refine_blocks = 4;  // strictly smaller than the 12 raw linear blocks
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    EXPECT_EQ(rep.vm_exits, 1u);
    EXPECT_TRUE(rep.unresolved_sites.empty());
    EXPECT_NE(rep.module->to_ir_string().find("ret i64 77"), std::string::npos) << rep.module->to_ir_string();
  }

  // 2. `CallEffect::clobber_constant_memory` + `karyo.preserves_const_overlay` attribute:
  //    Regular external call gets `"karyo.preserves_const_overlay"`; `VirtualProtect` (auto-SMC)
  //    and explicit `clobber_constant_memory = true` do NOT.
  {
    std::vector<uint8_t> text = {
        0x48, 0x83, 0xEC, 0x28,        // sub rsp, 0x28
        0xE8, 0xF7, 0x00, 0x00, 0x00,  // call 0x140001100 (normal helper)
        0xE8, 0x02, 0x01, 0x00, 0x00,  // call 0x140001110 (VirtualProtect)
        0xE8, 0x0D, 0x01, 0x00, 0x00,  // call 0x140001120 (explicit clobber_constant_memory)
        0x48, 0x83, 0xC4, 0x28,        // add rsp, 0x28
        0xC3,                          // ret
    };
    text.resize(0x200, 0xCC);
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.call_boundary.entry_end_va = base + 0x40;
    opts.call_boundary.external_ranges = {{base + 0x100, base + 0x200}};
    CallEffect normal_eff;
    normal_eff.symbol_name = "my_memset";
    normal_eff.arity = 1;
    CallEffect vp_eff;
    vp_eff.symbol_name = "VirtualProtect";
    vp_eff.arity = 4;
    CallEffect smc_eff;
    smc_eff.symbol_name = "custom_smc";
    smc_eff.arity = 1;
    smc_eff.clobber_constant_memory = true;
    opts.call_boundary.callee_effects[base + 0x100] = normal_eff;
    opts.call_boundary.callee_effects[base + 0x110] = vp_eff;
    opts.call_boundary.callee_effects[base + 0x120] = smc_eff;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    EvalLiftResult lifted = lift_eval_walk(walk, "check_const_attr", /*attach_site_bundles=*/false);
    const llvm::Function* fn = lifted.module->module().getFunction("check_const_attr");
    ASSERT_NE(fn, nullptr);

    bool saw_normal = false;
    bool saw_vp = false;
    bool saw_smc = false;
    for (const llvm::BasicBlock& bb : *fn) {
      for (const llvm::Instruction& I : bb) {
        auto* ci = llvm::dyn_cast<llvm::CallInst>(&I);
        if (!ci || !ci->getCalledFunction()) continue;
        llvm::StringRef name = ci->getCalledFunction()->getName();
        if (name == "my_memset") {
          saw_normal = true;
          EXPECT_TRUE(ci->hasFnAttr(intrinsics::kAttrPreservesConstOverlay));
        } else if (name == "VirtualProtect") {
          saw_vp = true;
          EXPECT_FALSE(ci->hasFnAttr(intrinsics::kAttrPreservesConstOverlay));
        } else if (name == "custom_smc") {
          saw_smc = true;
          EXPECT_FALSE(ci->hasFnAttr(intrinsics::kAttrPreservesConstOverlay));
        }
      }
    }
    EXPECT_TRUE(saw_normal);
    EXPECT_TRUE(saw_vp);
    EXPECT_TRUE(saw_smc);
  }

  // 3. `"karyo.regs"` constant GPR recovery during `ConcolicSession::resume()`:
  //    After a symbolic branch causes `r11` to become a `WayPhi`/symbolic expression whose LLVM
  //    value simplifies to exact constant `rdata_va` (`0x140002000`), resuming a deferred site
  //    recovers `r11 = 0x140002000` into the resumed `WalkNode` so `mov eax, [r11]` folds cleanly.
  {
    std::vector<uint8_t> rdata(16, 0);
    const uint32_t magic = 0x13572468U;
    std::memcpy(rdata.data(), &magic, sizeof(magic));

    std::vector<uint8_t> text(0x180, 0xCC);
    // Entry at 0x140001000:
    //   test ecx, ecx; jz arm_b
    // arm_a: mov r11, 0x140002000; xor r11, rdx; xor r11, rdx; jmp merge
    // arm_b: mov r11, 0x140002000; add r11, rdx; sub r11, rdx; jmp merge
    // Wait: make `eval_walk` keep `r11` symbolic by computing `(rdx ^ r10) ^ rdx ^ r10 + 0x140002000`
    // where `r10` comes from a second symbolic register so `ValueGraph` leaves `r11` symbolic while
    // LLVM `instcombine` cancels `((a ^ b) ^ a) ^ b -> 0` and folds `r11` to `0x140002000`!
    const std::vector<uint8_t> entry_code = {
        0x4D, 0x89, 0xC3,                                            // mov r11, r8
        0x49, 0x31, 0xD3,                                            // xor r11, rdx
        0x4D, 0x31, 0xC3,                                            // xor r11, r8
        0x49, 0x31, 0xD3,                                            // xor r11, rdx  (LLVM -> 0!)
        0x49, 0xBA, 0x00, 0x20, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00,  // movabs r10, 0x140002000
        0x4D, 0x01, 0xD3,                                            // add r11, r10  (LLVM -> 0x140002000!)
        0xE9, 0xE2, 0x00, 0x00, 0x00,                                // jmp 0x140001100 (deferred!)
    };
    std::memcpy(text.data(), entry_code.data(), entry_code.size());
    // Deferred target at 0x140001100:
    //   mov eax, dword ptr [r11]; ret
    const std::vector<uint8_t> resume_code = {
        0x41, 0x8B, 0x03,  // mov eax, dword ptr [r11]
        0xC3,              // ret
    };
    std::memcpy(text.data() + 0x100, resume_code.data(), resume_code.size());

    WalkHarness h(build_pe64(text, rdata));
    h.ov.add_region(rdata_va, rdata, MemoryMutability::Constant, "rdata");

    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.call_boundary.defer_vas.insert(base + 0x100);
    opts.indirect.recover_rsp_on_resume = true;
    opts.indirect.recover_regs = true;
    opts.post_opt.level = ConcolicOptLevel::RegsOnly;

    ConcolicReport paused = explorer.explore(h.ov, opts);
    ASSERT_EQ(paused.jump_indirect_sites.size(), 1u);
    const uint64_t sid = paused.jump_indirect_sites[0].site_id;
    ASSERT_NE(paused.session, nullptr);

    // Resume into 0x140001100: `"karyo.regs"` probes `r11 = 0x140002000` into the resumed snapshot!
    ConcolicResumeOptions ropts;
    ropts.site_targets[sid] = {base + 0x100};
    opts.post_opt.level = ConcolicOptLevel::Full;
    ropts.updated_options = opts;
    ConcolicReport resumed = explorer.resume(h.ov, paused.session, ropts);
    EXPECT_EQ(resumed.vm_exits, 1u);
    EXPECT_TRUE(resumed.jump_indirect_sites.empty());
    EXPECT_NE(resumed.module->to_ir_string().find("ret i64 324478056"), std::string::npos)
        << "Expected resumed [r11] read to fold via recovered constant GPR r11:\n"
        << resumed.module->to_ir_string();
  }
}

TEST(EvalWalkTest, DeterministicSyntheticTagsPreserveExpandedTargets) {
  constexpr VA base = 0x140001000ULL;

  // 1. MidBlockFork preserves `expanded_node_targets_` across upstream loop widening.
  {
    std::vector<uint8_t> text(0x100, 0xCC);
    // 0x140001000: mov r11d, 0; jmp 0x140001010
    const std::vector<uint8_t> entry = {0x41, 0xBB, 0x00, 0x00, 0x00, 0x00, 0xEB, 0x08};
    std::memcpy(text.data(), entry.data(), entry.size());
    // 0x140001010: test edx, edx; setz al; jmp r8
    const std::vector<uint8_t> hdr = {0x85, 0xD2, 0x0F, 0x94, 0xC0, 0x41, 0xFF, 0xE0};
    std::memcpy(text.data() + 0x10, hdr.data(), hdr.size());
    // 0x140001040: mov r11d, 1; jmp 0x140001010
    const VA va_tloop = base + 0x40;
    const std::vector<uint8_t> tloop = {0x41, 0xBB, 0x01, 0x00, 0x00, 0x00, 0xE9, 0xC5, 0xFF, 0xFF, 0xFF};
    std::memcpy(text.data() + 0x40, tloop.data(), tloop.size());

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.fork_policy.enable(ConcolicOptions::ForkTrigger::Setcc);
    opts.indirect.finite_domain = false;
    opts.budgets.max_node_splits = 0;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    std::vector<uint64_t> mid_sids;
    for (const auto& n : walk.nodes()) {
      if (!n.dead && !n.key.is_block_entry() && n.term.kind == WalkTerminator::Kind::OpenIndirect && n.term.open_site) {
        mid_sids.push_back(n.term.open_site->site_id);
      }
    }
    ASSERT_EQ(mid_sids.size(), 2u);

    ASSERT_TRUE(walk.inject_site_targets(mid_sids[0], {va_tloop}, /*keep_open_default=*/true));
    walk.continue_run();

    const WalkNode* hdr_node = nullptr;
    int switch_mid_count = 0;
    int open_mid_count = 0;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      if (n.key.is_block_entry() && n.addr == base + 0x10) hdr_node = &n;
      if (!n.key.is_block_entry()) {
        if (n.term.kind == WalkTerminator::Kind::Switch) {
          ++switch_mid_count;
          ASSERT_EQ(n.term.cases.size(), 1u);
          EXPECT_EQ(n.term.cases[0].value, va_tloop);
          EXPECT_TRUE(n.term.open_site.has_value());
        } else if (n.term.kind == WalkTerminator::Kind::OpenIndirect && n.term.open_site) {
          ++open_mid_count;
        }
      }
    }
    ASSERT_NE(hdr_node, nullptr);
    EXPECT_TRUE(hdr_node->is_loop_header);
    EXPECT_EQ(switch_mid_count, 1);
    EXPECT_EQ(open_mid_count, 1);
  }

  // 2. Post-call synthetic continuation (`pop_and_continue_after_call`) preserves `expanded_node_targets_`.
  {
    std::vector<uint8_t> text(0x100, 0xCC);
    const VA va_hdr = base + 0x10;
    const VA va_tloop = base + 0x40;
    const VA va_ext = base + 0x80;
    // 0x140001000: mov r11d, 0; jmp 0x140001010
    const std::vector<uint8_t> entry = {0x41, 0xBB, 0x00, 0x00, 0x00, 0x00, 0xEB, 0x08};
    std::memcpy(text.data(), entry.data(), entry.size());
    // 0x140001010: mov rsp, r8; jmp 0x140001080
    const std::vector<uint8_t> hdr = {0x4C, 0x89, 0xC4, 0xE9, 0x68, 0x00, 0x00, 0x00};
    std::memcpy(text.data() + 0x10, hdr.data(), hdr.size());
    // 0x140001040: mov r11d, 1; jmp 0x140001010
    const std::vector<uint8_t> tloop = {0x41, 0xBB, 0x01, 0x00, 0x00, 0x00, 0xE9, 0xC5, 0xFF, 0xFF, 0xFF};
    std::memcpy(text.data() + 0x40, tloop.data(), tloop.size());

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.indirect.finite_domain = false;
    CallEffect ce;
    ce.symbol_name = "ext_tail";
    ce.arity = 0;
    opts.call_boundary.callee_effects[va_ext] = ce;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    uint64_t ret_sid = 0;
    for (const auto& n : walk.nodes()) {
      if (!n.dead && !n.key.is_block_entry() && n.term.kind == WalkTerminator::Kind::OpenIndirect && n.term.open_site &&
          n.term.open_site->xfer_kind == WalkIndirectXferKind::Ret) {
        ret_sid = n.term.open_site->site_id;
      }
    }
    ASSERT_NE(ret_sid, 0u);

    ASSERT_TRUE(walk.inject_site_targets(ret_sid, {va_tloop}, /*keep_open_default=*/true));
    walk.continue_run();

    const WalkNode* hdr_node = nullptr;
    int switch_ret_count = 0;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      if (n.key.is_block_entry() && n.addr == va_hdr) hdr_node = &n;
      if (!n.key.is_block_entry() && n.term.kind == WalkTerminator::Kind::Switch) {
        ++switch_ret_count;
        ASSERT_EQ(n.term.cases.size(), 1u);
        EXPECT_EQ(n.term.cases[0].value, va_tloop);
        ASSERT_TRUE(n.term.open_site.has_value());
        EXPECT_EQ(n.term.open_site->xfer_kind, WalkIndirectXferKind::Ret);
      }
    }
    ASSERT_NE(hdr_node, nullptr);
    EXPECT_TRUE(hdr_node->is_loop_header);
    EXPECT_EQ(switch_ret_count, 1);
  }

  // 3. Overlapping blocks sharing `setz al` produce collision-free MidBlockNodes.
  {
    std::vector<uint8_t> text(0x40, 0xCC);
    // 0x140001000: test ecx, ecx; jz +0x0D (0x140001011); jmp +0x0A (0x140001010)
    const std::vector<uint8_t> entry = {0x85, 0xC9, 0x74, 0x0D, 0xEB, 0x0A};
    std::memcpy(text.data(), entry.data(), entry.size());
    // 0x140001010: nop; test edx, edx; setz al; jmp r8
    const std::vector<uint8_t> overlap = {0x90, 0x85, 0xD2, 0x0F, 0x94, 0xC0, 0x41, 0xFF, 0xE0};
    std::memcpy(text.data() + 0x10, overlap.data(), overlap.size());

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.fork_policy.enable(ConcolicOptions::ForkTrigger::Setcc);
    opts.indirect.finite_domain = false;
    opts.budgets.max_node_splits = 0;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    int mid_open = 0;
    for (const auto& n : walk.nodes()) {
      if (!n.dead && !n.key.is_block_entry() && n.term.kind == WalkTerminator::Kind::OpenIndirect && n.term.open_site) {
        ++mid_open;
      }
    }
    EXPECT_EQ(mid_open, 4);
  }
}

TEST(EvalWalkTest, LoopHeaderEdgeDropCleanupAndUnreachableCycle) {
  constexpr VA base = 0x140001000ULL;

  // 1. A real cycle header (`has_seen_back_edge == true`) whose back-edge hits `revisit_cap`
  //    soundly preserves `is_loop_header == true` and its widened `MergePhi`s (no oscillation).
  {
    std::vector<uint8_t> text(0x60, 0xCC);
    // 0x140001000: mov eax, 1; mov edx, 1; jmp 0x140001010
    const std::vector<uint8_t> entry = {
        0xB8, 0x01, 0x00, 0x00, 0x00, 0xBA, 0x01, 0x00, 0x00, 0x00, 0xEB, 0x04,
    };
    std::memcpy(text.data(), entry.data(), entry.size());
    // 0x140001010 (L_hdr): test ecx, ecx; jz 0x140001020; jmp 0x140001030
    const std::vector<uint8_t> hdr = {0x85, 0xC9, 0x74, 0x0C, 0xEB, 0x1A};
    std::memcpy(text.data() + 0x10, hdr.data(), hdr.size());
    // 0x140001020 (L_done): ret
    text[0x20] = 0xC3;
    // 0x140001030 (L_back): add eax, 1; mov edx, 2; jmp 0x140001010
    const std::vector<uint8_t> back = {
        0x83, 0xC0, 0x01, 0xBA, 0x02, 0x00, 0x00, 0x00, 0xEB, 0xD6,
    };
    std::memcpy(text.data() + 0x30, back.data(), back.size());

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.budgets.max_node_revisits = 1;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    EXPECT_GE(walk.revisit_cap_hits(), 1u);
    const WalkNode* hdr_node = nullptr;
    for (const auto& n : walk.nodes()) {
      if (!n.dead && n.key.is_block_entry() && n.addr == base + 0x10) {
        hdr_node = &n;
      }
    }
    ASSERT_NE(hdr_node, nullptr);
    EXPECT_TRUE(hdr_node->is_loop_header);
    EXPECT_TRUE(hdr_node->has_seen_back_edge);
    EXPECT_FALSE(hdr_node->merges.empty());
  }

  // 2. Unreachable cycle (`L_hdr <-> L_back`) whose entry predecessor (`P_eax1`) is orphaned when
  //    upstream `A` widens is left intact during cleanup and reaped cleanly by `prune_unreachable_nodes`,
  //    lifting with zero dangling `MergePhi`s.
  {
    std::vector<uint8_t> text(0xA0, 0xCC);
    // 0x140001000 (entry): mov eax, 1; test ecx, ecx; jz 0x140001010; jmp 0x140001030
    //   0x00..0x04: mov eax, 1 (5)
    //   0x05..0x06: test ecx, ecx (2)
    //   0x07..0x08: jz +7 (-> 0x10)
    //   0x09..0x0a: jmp +0x25 (-> 0x30)
    const std::vector<uint8_t> entry = {
        0xB8, 0x01, 0x00, 0x00, 0x00, 0x85, 0xC9, 0x74, 0x07, 0xEB, 0x25,
    };
    std::memcpy(text.data(), entry.data(), entry.size());
    // 0x140001010..0x14000101F (B0..B3, depths 1..4): chain of 4 hops so `L_hdr <-> L_back`
    // (depths 3..4) closes before `B` (depth 5) arrives at `A`.
    const std::vector<uint8_t> hop4 = {0x90, 0xEB, 0x01, 0x90};  // nop; jmp +1 (-> +4)
    std::memcpy(text.data() + 0x10, hop4.data(), hop4.size());
    std::memcpy(text.data() + 0x14, hop4.data(), hop4.size());
    std::memcpy(text.data() + 0x18, hop4.data(), hop4.size());
    std::memcpy(text.data() + 0x1C, hop4.data(), hop4.size());
    // 0x140001020 (B, depth 5): mov eax, 2; jmp 0x140001030
    const std::vector<uint8_t> bblk = {0xB8, 0x02, 0x00, 0x00, 0x00, 0xEB, 0x09};
    std::memcpy(text.data() + 0x20, bblk.data(), bblk.size());
    // 0x140001030 (A, depth 1): jmp 0x140001040 (evaluates with eax=1 before B arrives at depth 5)
    const std::vector<uint8_t> ablk = {0xEB, 0x0E};
    std::memcpy(text.data() + 0x30, ablk.data(), ablk.size());
    // 0x140001040 (P): cmp eax, 1; je 0x140001050; ret
    const std::vector<uint8_t> pblk = {0x83, 0xF8, 0x01, 0x74, 0x0B, 0xC3};
    std::memcpy(text.data() + 0x40, pblk.data(), pblk.size());
    // 0x140001050 (L_hdr, depth 3): test edx, edx; jnz 0x140001060; ret
    const std::vector<uint8_t> lhdr = {0x85, 0xD2, 0x75, 0x0C, 0xC3};
    std::memcpy(text.data() + 0x50, lhdr.data(), lhdr.size());
    // 0x140001060 (L_back, depth 4): mov edx, 2; jmp 0x140001050
    const std::vector<uint8_t> lback = {0xBA, 0x02, 0x00, 0x00, 0x00, 0xEB, 0xE9};
    std::memcpy(text.data() + 0x60, lback.data(), lback.size());

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    // Key `P` and the cycle (`>= 0x140001040`) by concrete `RAX` while letting `A` (`0x140001030`)
    // merge `eax=1` and `eax=2`, so widening `A` orphans `P(eax=1)` and detaches `L_hdr <-> L_back`.
    opts.node_key.custom_key_fn = [base](const ConcolicStateView& view, VA next_addr, uint64_t h) -> uint64_t {
      if (next_addr >= base + 0x40) {
        if (auto rax = view.read_reg("RAX")) return h ^ (*rax + 17ULL);
      }
      return h;
    };
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    int dead_cycle_nodes = 0;
    for (const auto& n : walk.nodes()) {
      if (n.key.is_block_entry() && (n.addr == base + 0x50 || n.addr == base + 0x60) && n.dead) {
        ++dead_cycle_nodes;
      }
    }
    EXPECT_GE(dead_cycle_nodes, 2);
    EvalLiftResult lifted = lift_eval_walk(walk, "unreachable_cycle_lift", /*attach_site_bundles=*/false);
    std::string err;
    ASSERT_NE(lifted.module, nullptr);
    EXPECT_TRUE(lifted.module->verify(&err)) << err;
  }
}

TEST(EvalWalkTest, PerCaseCorrelatedGprRecoveryMultiTargetSwitch) {
  constexpr VA base = 0x140001000ULL;
  constexpr VA rdata_va = 0x140002000ULL;

  // 1. 2-way `select(cond, T0, T1)` recovers correlated GPR (`r11`, identical polarity),
  //    inverted-polarity GPR (`r12`, `cmovnz`), and affine stack-pointer wrapper (`rbx = select(...) + 8`)
  //    per target case in a single straight-line block.
  {
    std::vector<uint8_t> rdata;
    append_u32(rdata, 0x100u);
    append_u32(rdata, 0x200u);

    std::vector<uint8_t> text(0x100, 0xCC);
    const VA t0 = base + 0xA0;
    const VA t1 = base + 0xC0;
    const VA rdata_p4 = rdata_va + 4;

    // 0x140001000: branchless cmovz/cmovnz select on `(ecx & 1) == 0`:
    //   when ZF=1 (`(ecx & 1) == 0`): rax = T1, r11 = rdata+4, rbx = rsp-0x20, r12d = 0x30
    //   when ZF=0 (`(ecx & 1) != 0`): rax = T0, r11 = rdata+0, rbx = rsp-0x10, r12d = 0x40
    size_t p = 0;
    auto emit_bytes = [&](const std::vector<uint8_t>& b) {
      std::memcpy(text.data() + p, b.data(), b.size());
      p += b.size();
    };
    auto emit_movabs = [&](uint8_t rex, uint8_t op, uint64_t imm) {
      text[p++] = rex;
      text[p++] = op;
      std::memcpy(text.data() + p, &imm, 8);
      p += 8;
    };
    emit_bytes({
        0xC7, 0x44, 0x24, 0xF0, 0x11, 0x11, 0x00, 0x00,  // mov dword ptr [rsp-0x10], 0x1111
        0xC7, 0x44, 0x24, 0xE0, 0x22, 0x22, 0x00, 0x00,  // mov dword ptr [rsp-0x20], 0x2222
    });
    emit_movabs(0x48, 0xB8, t0);        // movabs rax, t0
    emit_movabs(0x48, 0xBA, t1);        // movabs rdx, t1
    emit_movabs(0x49, 0xBB, rdata_va);  // movabs r11, rdata_va
    emit_movabs(0x49, 0xBA, rdata_p4);  // movabs r10, rdata_va + 4
    emit_bytes({
        0x48, 0x8D, 0x5C, 0x24, 0xE8,        // lea rbx, [rsp-0x18]
        0x48, 0x8D, 0x74, 0x24, 0xD8,        // lea rsi, [rsp-0x28]
        0x41, 0xBC, 0x30, 0x00, 0x00, 0x00,  // mov r12d, 0x30
        0x41, 0xBD, 0x40, 0x00, 0x00, 0x00,  // mov r13d, 0x40
        0xF7, 0xC1, 0x01, 0x00, 0x00, 0x00,  // test ecx, 1
        0x48, 0x0F, 0x44, 0xC2,              // cmovz rax, rdx
        0x4D, 0x0F, 0x44, 0xDA,              // cmovz r11, r10
        0x48, 0x0F, 0x44, 0xDE,              // cmovz rbx, rsi
        0x45, 0x0F, 0x45, 0xE5,              // cmovnz r12d, r13d
        0x48, 0x83, 0xC3, 0x08,              // add rbx, 8
        0xFF, 0xE0,                          // jmp rax
    });
    ASSERT_LT(p, 0xA0u);

    // T0 & T1: mov eax, [r11]; add eax, [rbx]; add eax, r12d; ret
    const std::vector<uint8_t> target_body = {0x41, 0x8B, 0x03, 0x03, 0x03, 0x44, 0x01, 0xE0, 0xC3};
    std::memcpy(text.data() + 0xA0, target_body.data(), target_body.size());
    std::memcpy(text.data() + 0xC0, target_body.data(), target_body.size());

    WalkHarness h(build_pe64(text, rdata));
    h.ov.add_region(rdata_va, rdata, MemoryMutability::Constant, "rdata");

    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 4;
    opts.indirect.finite_domain = true;
    opts.indirect.recover_regs = true;
    opts.post_opt.level = ConcolicOptLevel::RegsOnly;

    ConcolicReport rep = explorer.explore(h.ov, opts);
    EXPECT_EQ(rep.vm_exits, 2u);
    EXPECT_TRUE(rep.unresolved_sites.empty());
    const std::string ir = rep.module->to_ir_string();
    // T0: 0x100 + 0x1111 + 0x40 = 0x1251 (4689); T1: 0x200 + 0x2222 + 0x30 = 0x2452 (9298).
    EXPECT_NE(ir.find("4689"), std::string::npos) << ir;
    EXPECT_NE(ir.find("9298"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("load "), std::string::npos) << ir;
  }

  // 2. Two arms mapping to the same target T0 with inconsistent r11 (R0 != R_diff) reject T0 recovery,
  //    while T1's unique consistent arm still recovers R1.
  {
    std::vector<uint8_t> rdata;
    append_u32(rdata, 0x11223344u);  // 287454020
    append_u32(rdata, 0x55667788u);  // 1432778632
    append_u32(rdata, 0x99AABBCBu);  // 2578103243

    std::vector<uint8_t> text(0x100, 0xCC);
    const VA t0 = base + 0xC0;
    const VA t1 = base + 0xE0;

    // 0x140001000: r10 = ((r8 ^ r9) ^ r8) ^ r9; test ecx, 1; jz 0x140001034
    const std::vector<uint8_t> entry = {
        0x4D, 0x89, 0xC2, 0x4D, 0x31, 0xCA, 0x4D, 0x31, 0xC2, 0x4D,
        0x31, 0xCA, 0xF7, 0xC1, 0x01, 0x00, 0x00, 0x00, 0x74, 0x20,
    };
    std::memcpy(text.data(), entry.data(), entry.size());

    auto write_arm = [&](size_t at, VA tgt, VA reg_val, uint8_t jmp_disp8) {
      size_t p = at;
      text[p++] = 0x48;
      text[p++] = 0xB8;
      std::memcpy(text.data() + p, &tgt, 8);
      p += 8;
      text[p++] = 0x4C;
      text[p++] = 0x01;
      text[p++] = 0xD0;
      text[p++] = 0x49;
      text[p++] = 0xBB;
      std::memcpy(text.data() + p, &reg_val, 8);
      p += 8;
      text[p++] = 0x4D;
      text[p++] = 0x01;
      text[p++] = 0xD3;
      text[p++] = 0xEB;
      text[p++] = jmp_disp8;
    };

    // 0x140001014 (arm_a): T0 with rdata_va + 0, jmp 0x1400010A0
    write_arm(0x14, t0, rdata_va + 0, 0x70);
    // 0x140001034 (arm_bc): test edx, 1; jz 0x14000105C
    const std::vector<uint8_t> arm_bc = {0xF7, 0xC2, 0x01, 0x00, 0x00, 0x00, 0x74, 0x20};
    std::memcpy(text.data() + 0x34, arm_bc.data(), arm_bc.size());
    // 0x14000103C (arm_b): T0 with rdata_va + 8, jmp 0x1400010A0
    write_arm(0x3C, t0, rdata_va + 8, 0x48);
    // 0x14000105C (arm_c): T1 with rdata_va + 4, jmp 0x1400010A0
    write_arm(0x5C, t1, rdata_va + 4, 0x28);

    // 0x1400010A0: jmp rax
    text[0xA0] = 0xFF;
    text[0xA1] = 0xE0;

    // 0x1400010C0 (T0) & 0x1400010E0 (T1): mov eax, dword ptr [r11]; ret
    const std::vector<uint8_t> read_r11 = {0x41, 0x8B, 0x03, 0xC3};
    std::memcpy(text.data() + 0xC0, read_r11.data(), read_r11.size());
    std::memcpy(text.data() + 0xE0, read_r11.data(), read_r11.size());

    WalkHarness h(build_pe64(text, rdata));
    h.ov.add_region(rdata_va, rdata, MemoryMutability::Constant, "rdata");

    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 4;
    opts.indirect.finite_domain = true;
    opts.indirect.recover_regs = true;
    opts.post_opt.level = ConcolicOptLevel::RegsOnly;

    ConcolicReport rep = explorer.explore(h.ov, opts);
    EXPECT_EQ(rep.vm_exits, 2u);
    EXPECT_TRUE(rep.unresolved_sites.empty());
    const std::string ir = rep.module->to_ir_string();
    EXPECT_NE(ir.find("1432778632"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("287454020"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("2578103243"), std::string::npos) << ir;
    EXPECT_NE(ir.find("load i32"), std::string::npos) << ir;
  }
}

TEST(EvalWalkTest, LutIndirectJumpAndPerCaseRegRecovery) {
  constexpr VA base = 0x140001000ULL;
  constexpr VA rdata_va = 0x140002000ULL;

  auto bswap32 = [](uint32_t v) -> uint32_t {
    return ((v & 0xFFu) << 24) | ((v & 0xFF00u) << 8) | ((v >> 8) & 0xFF00u) | ((v >> 24) & 0xFFu);
  };

  // 1. Multi-entry (>2) `(ecx & 3)` LUT: 2-value `overlay_fold` does not fold 4 distinct addresses,
  //    so `refine_fold_luts = false` leaves the site unresolved while `refine_fold_luts = true` resolves it.
  {
    const uint32_t k0 = 0x11223344u, k1 = 0x55667788u, k2 = 0x99AABBCCu, k3 = 0xDDEEFF00u;
    std::vector<uint8_t> rdata4;
    append_u32(rdata4, bswap32(0x1080u ^ k0));
    append_u32(rdata4, bswap32(0x10A0u ^ k1));
    append_u32(rdata4, bswap32(0x1080u ^ k2));
    append_u32(rdata4, bswap32(0x10A0u ^ k3));
    append_u32(rdata4, k0);
    append_u32(rdata4, k1);
    append_u32(rdata4, k2);
    append_u32(rdata4, k3);

    std::vector<uint8_t> text4(0x100, 0xCC);
    size_t p = 0;
    auto emit = [&](const std::vector<uint8_t>& b) {
      std::memcpy(text4.data() + p, b.data(), b.size());
      p += b.size();
    };
    auto emit_movabs = [&](uint8_t rex, uint8_t op, uint64_t imm) {
      text4[p++] = rex;
      text4[p++] = op;
      std::memcpy(text4.data() + p, &imm, 8);
      p += 8;
    };
    emit({0x89, 0xC8, 0x83, 0xE0, 0x03, 0x41, 0x89, 0xC2});  // mov eax,ecx; and eax,3; mov r10d,eax
    emit_movabs(0x48, 0xBB, rdata_va);
    emit({0x42, 0x8B, 0x04, 0x93, 0x0F, 0xC8, 0x42, 0x33, 0x44, 0x93, 0x10});
    emit_movabs(0x48, 0xBA, 0x140000000ULL);
    emit({0x48, 0x01, 0xD0, 0xFF, 0xE0});
    text4[0x80] = 0xC3;
    text4[0xA0] = 0xC3;

    WalkHarness h4(build_pe64(text4, rdata4));
    h4.ov.add_region(rdata_va, rdata4, MemoryMutability::Constant, "rdata");
    {
      ConcolicExplorer explorer(h4.img, h4.disasm, h4.sleigh);
      ConcolicOptions opts;
      opts.entry_va = base;
      opts.num_args = 1;
      opts.indirect.finite_domain = true;
      opts.indirect.image_loads_in_walk = false;
      opts.indirect.refine_fold_luts = false;
      opts.post_opt.level = ConcolicOptLevel::RegsOnly;
      ConcolicReport rep = explorer.explore(h4.ov, opts);
      EXPECT_EQ(rep.vm_exits, 0u);
      EXPECT_FALSE(rep.unresolved_sites.empty());
    }
    {
      ConcolicExplorer explorer(h4.img, h4.disasm, h4.sleigh);
      ConcolicOptions opts;
      opts.entry_va = base;
      opts.num_args = 1;
      opts.indirect.finite_domain = true;
      opts.indirect.image_loads_in_walk = false;
      opts.indirect.refine_fold_luts = true;
      opts.post_opt.level = ConcolicOptLevel::RegsOnly;
      ConcolicReport rep = explorer.explore(h4.ov, opts);
      EXPECT_EQ(rep.vm_exits, 2u);
      EXPECT_TRUE(rep.unresolved_sites.empty());
      EXPECT_TRUE(rep.jump_indirect_sites.empty());
    }
  }

  // 2. Correlated 2-way `(ecx & 1)` LUT jump target + per-case `(r11, r8)` recovery:
  //    idx=0 -> 0x140001080 (T0), idx=1 -> 0x1400010A0 (T1)
  //    r11: {rdata_va + 0x30, rdata_va + 0x34}, r8: {0x111, 0x222}
  //    [r11]: {0x1000, 0x2000} -> T0 returns 0x1111 (4369), T1 returns 0x2222 (8738).
  const uint32_t lut1_0 = 0x11223344u;
  const uint32_t lut1_1 = 0x55667788u;
  std::vector<uint8_t> rdata;
  append_u32(rdata, bswap32(0x1080u ^ lut1_0));  // +0x00: lut0[0]
  append_u32(rdata, bswap32(0x10A0u ^ lut1_1));  // +0x04: lut0[1]
  append_u32(rdata, lut1_0);                     // +0x08: lut1[0]
  append_u32(rdata, lut1_1);                     // +0x0C: lut1[1]
  append_u64(rdata, rdata_va + 0x30);            // +0x10: lut_r11[0]
  append_u64(rdata, rdata_va + 0x34);            // +0x18: lut_r11[1]
  append_u32(rdata, 0x111u);                     // +0x20: lut_r8[0]
  append_u32(rdata, 0x222u);                     // +0x24: lut_r8[1]
  append_u32(rdata, 0u);                         // +0x28: pad
  append_u32(rdata, 0u);                         // +0x2C: pad
  append_u32(rdata, 0x1000u);                    // +0x30: payload[0]
  append_u32(rdata, 0x2000u);                    // +0x34: payload[1]

  std::vector<uint8_t> text(0x100, 0xCC);
  size_t p = 0;
  auto emit = [&](const std::vector<uint8_t>& b) {
    std::memcpy(text.data() + p, b.data(), b.size());
    p += b.size();
  };
  auto emit_movabs = [&](uint8_t rex, uint8_t op, uint64_t imm) {
    text[p++] = rex;
    text[p++] = op;
    std::memcpy(text.data() + p, &imm, 8);
    p += 8;
  };
  emit({
      0x89, 0xC8,        // mov eax, ecx
      0x83, 0xE0, 0x01,  // and eax, 1
      0x41, 0x89, 0xC2,  // mov r10d, eax
  });
  emit_movabs(0x48, 0xBB, rdata_va);  // movabs rbx, rdata_va
  emit({
      0x42, 0x8B, 0x04, 0x93,        // mov eax, dword ptr [rbx + r10*4]
      0x0F, 0xC8,                    // bswap eax
      0x42, 0x33, 0x44, 0x93, 0x08,  // xor eax, dword ptr [rbx + r10*4 + 8]
  });
  emit_movabs(0x48, 0xBA, 0x140000000ULL);  // movabs rdx, 0x140000000
  emit({
      0x48, 0x01, 0xD0,              // add rax, rdx
      0x4E, 0x8B, 0x5C, 0xD3, 0x10,  // mov r11, qword ptr [rbx + r10*8 + 0x10]
      0x46, 0x8B, 0x44, 0x93, 0x20,  // mov r8d, dword ptr [rbx + r10*4 + 0x20]
      0xFF, 0xE0,                    // jmp rax
  });
  ASSERT_LT(p, 0x80u);

  const std::vector<uint8_t> target_body = {
      0x41, 0x8B, 0x03,  // mov eax, dword ptr [r11]
      0x44, 0x01, 0xC0,  // add eax, r8d
      0xC3,              // ret
  };
  std::memcpy(text.data() + 0x80, target_body.data(), target_body.size());
  std::memcpy(text.data() + 0xA0, target_body.data(), target_body.size());

  WalkHarness h(build_pe64(text, rdata));
  h.ov.add_region(rdata_va, rdata, MemoryMutability::Constant, "rdata");

  {
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.indirect.finite_domain = true;
    opts.indirect.image_loads_in_walk = false;
    opts.indirect.refine_fold_luts = true;
    opts.indirect.recover_regs = true;
    opts.post_opt.level = ConcolicOptLevel::RegsOnly;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    EXPECT_EQ(rep.vm_exits, 2u);
    EXPECT_TRUE(rep.unresolved_sites.empty());
    EXPECT_TRUE(rep.jump_indirect_sites.empty());

    const std::string ir = rep.module->to_ir_string();
    EXPECT_NE(ir.find("4369"), std::string::npos) << ir;
    EXPECT_NE(ir.find("8738"), std::string::npos) << ir;

    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const llvm::SwitchInst* sw = nullptr;
    for (const llvm::BasicBlock& bb : *fn) {
      if (const auto* s = llvm::dyn_cast<llvm::SwitchInst>(bb.getTerminator())) {
        sw = s;
        break;
      }
    }
    ASSERT_NE(sw, nullptr);
    ASSERT_EQ(sw->getNumCases(), 2u);
    for (const auto& c : sw->cases()) {
      const llvm::BasicBlock* dst = c.getCaseSuccessor();
      for (const llvm::Instruction& I : *dst) {
        EXPECT_FALSE(llvm::isa<llvm::LoadInst>(&I)) << "Unexpected load in switch arm: " << ir;
      }
    }
  }
}

TEST(EvalWalkTest, KeyAwareCycleClosingGuard) {
  constexpr VA base = 0x140001000ULL;
  constexpr VA rdata_va = 0x140002000ULL;

  // 1. Reused handler VA at a different `hash_regs_in_ranges` register value (`r11_new != r11_anc`)
  //    is NOT cycle-closing and still recovers per-case GPRs cleanly.
  {
    std::vector<uint8_t> rdata;
    append_u32(rdata, 0x11111111u);
    append_u32(rdata, 0x22222222u);

    std::vector<uint8_t> text(0x100, 0xCC);
    const VA va_handler = base + 0x20;
    const VA va_done = base + 0x80;

    auto put_jcc32 = [&](size_t at, uint8_t cc2, VA dst) {
      text[at] = 0x0F;
      text[at + 1] = cc2;
      int32_t rel = static_cast<int32_t>(dst - (base + at + 6));
      std::memcpy(text.data() + at + 2, &rel, 4);
    };

    // 0x140001000 (entry): movabs r11, rdata_va; mov r8d, 0x10; jmp 0x140001020
    size_t p = 0;
    text[p++] = 0x49;
    text[p++] = 0xBB;
    std::memcpy(text.data() + p, &rdata_va, 8);
    p += 8;
    const std::vector<uint8_t> entry_tail = {
        0x41, 0xB8, 0x10, 0x00, 0x00, 0x00,  // mov r8d, 0x10
        0xEB, 0x0E,                          // jmp +0x0E (-> 0x20)
    };
    std::memcpy(text.data() + p, entry_tail.data(), entry_tail.size());
    p += entry_tail.size();
    ASSERT_EQ(p, 0x12u);

    // 0x140001020 (handler): cmp r8d, 0x10; jne done; test ecx, 1; jz done; ...
    p = 0x20;
    const std::vector<uint8_t> cmp_r8 = {0x41, 0x83, 0xF8, 0x10};
    std::memcpy(text.data() + p, cmp_r8.data(), cmp_r8.size());
    p += cmp_r8.size();
    put_jcc32(p, 0x85, va_done);  // jne va_done
    p += 6;
    const std::vector<uint8_t> tst_ecx = {0xF7, 0xC1, 0x01, 0x00, 0x00, 0x00};
    std::memcpy(text.data() + p, tst_ecx.data(), tst_ecx.size());
    p += tst_ecx.size();
    put_jcc32(p, 0x84, va_done);  // jz va_done
    p += 6;

    // Symbolic r10 = ((rdx ^ r9) ^ rdx) ^ r9; rax = va_handler + r10; r11 = (rdata_va + 4) + r10; r8d = 0x20; jmp rax
    const std::vector<uint8_t> sym_zero = {
        0x49, 0x89, 0xD2,  // mov r10, rdx
        0x4D, 0x31, 0xCA,  // xor r10, r9
        0x49, 0x31, 0xD2,  // xor r10, rdx
        0x4D, 0x31, 0xCA,  // xor r10, r9
    };
    std::memcpy(text.data() + p, sym_zero.data(), sym_zero.size());
    p += sym_zero.size();
    text[p++] = 0x48;
    text[p++] = 0xB8;
    std::memcpy(text.data() + p, &va_handler, 8);
    p += 8;
    text[p++] = 0x4C;
    text[p++] = 0x01;
    text[p++] = 0xD0;  // add rax, r10
    const VA rdata_p4 = rdata_va + 4;
    text[p++] = 0x49;
    text[p++] = 0xBB;
    std::memcpy(text.data() + p, &rdata_p4, 8);
    p += 8;
    const std::vector<uint8_t> tail_jmp = {
        0x4D, 0x01, 0xD3,                    // add r11, r10
        0x41, 0xB8, 0x20, 0x00, 0x00, 0x00,  // mov r8d, 0x20
        0xFF, 0xE0,                          // jmp rax
    };
    std::memcpy(text.data() + p, tail_jmp.data(), tail_jmp.size());
    p += tail_jmp.size();
    ASSERT_LT(p, 0x80u);

    // 0x140001080 (done): mov eax, dword ptr [r11]; add eax, r8d; ret
    const std::vector<uint8_t> done_code = {0x41, 0x8B, 0x03, 0x44, 0x01, 0xC0, 0xC3};
    std::memcpy(text.data() + 0x80, done_code.data(), done_code.size());

    WalkHarness h(build_pe64(text, rdata));
    h.ov.add_region(rdata_va, rdata, MemoryMutability::Constant, "rdata");

    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 4;
    opts.node_key.hash_regs_in_ranges = {{rdata_va, rdata_va + 0x100}};
    opts.indirect.finite_domain = true;
    opts.indirect.recover_regs = true;
    opts.post_opt.level = ConcolicOptLevel::RegsOnly;

    ConcolicReport rep = explorer.explore(h.ov, opts);
    EXPECT_EQ(rep.vm_exits, 2u);
    EXPECT_TRUE(rep.unresolved_sites.empty());
    const std::string ir = rep.module->to_ir_string();
    EXPECT_NE(ir.find("286331169"), std::string::npos) << ir;  // 0x11111111 + 0x10
    EXPECT_NE(ir.find("572662338"), std::string::npos) << ir;  // 0x22222222 + 0x20
    EXPECT_EQ(ir.find("load "), std::string::npos) << ir;
  }

  // 2. Native loop backedge (`hash_regs_in_ranges` empty) skips concrete loop-counter GPR recovery,
  //    widening via `MergePhi` instead of unrolling the loop.
  {
    std::vector<uint8_t> text(0x100, 0xCC);
    const VA va_hdr = base + 0x20;
    const VA va_done = base + 0x60;

    auto put_jcc32 = [&](size_t at, uint8_t cc2, VA dst) {
      text[at] = 0x0F;
      text[at + 1] = cc2;
      int32_t rel = static_cast<int32_t>(dst - (base + at + 6));
      std::memcpy(text.data() + at + 2, &rel, 4);
    };

    // 0x140001000 (entry): r10 = ((rdx ^ r8) ^ rdx) ^ r8; xor r11d, r11d; jmp 0x140001020
    const std::vector<uint8_t> entry = {
        0x49, 0x89, 0xD2,  // mov r10, rdx
        0x4D, 0x31, 0xC2,  // xor r10, r8
        0x49, 0x31, 0xD2,  // xor r10, rdx
        0x4D, 0x31, 0xC2,  // xor r10, r8
        0x45, 0x31, 0xDB,  // xor r11d, r11d
        0xEB, 0x0F,        // jmp +0x0F (-> 0x20)
    };
    std::memcpy(text.data(), entry.data(), entry.size());

    // 0x140001020 (loop_hdr): test ecx, ecx; jz done; inc r11; cmp r11, 100; jge done; add r11, r10;
    //                         movabs rax, va_hdr; add rax, r10; jmp rax
    size_t p = 0x20;
    text[p++] = 0x85;
    text[p++] = 0xC9;  // test ecx, ecx
    put_jcc32(p, 0x84, va_done);
    p += 6;
    const std::vector<uint8_t> inc_cmp = {
        0x49, 0xFF, 0xC3,        // inc r11
        0x49, 0x83, 0xFB, 0x64,  // cmp r11, 100
    };
    std::memcpy(text.data() + p, inc_cmp.data(), inc_cmp.size());
    p += inc_cmp.size();
    put_jcc32(p, 0x8D, va_done);  // jge va_done
    p += 6;
    text[p++] = 0x4D;
    text[p++] = 0x01;
    text[p++] = 0xD3;  // add r11, r10
    text[p++] = 0x48;
    text[p++] = 0xB8;
    std::memcpy(text.data() + p, &va_hdr, 8);
    p += 8;
    text[p++] = 0x4C;
    text[p++] = 0x01;
    text[p++] = 0xD0;  // add rax, r10
    text[p++] = 0xFF;
    text[p++] = 0xE0;  // jmp rax
    ASSERT_LT(p, 0x60u);

    // 0x140001060 (done): mov rax, r11; ret
    const std::vector<uint8_t> done_code = {0x4C, 0x89, 0xD8, 0xC3};
    std::memcpy(text.data() + 0x60, done_code.data(), done_code.size());

    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 4;
    opts.indirect.finite_domain = true;
    opts.indirect.recover_regs = true;
    opts.post_opt.level = ConcolicOptLevel::RegsOnly;

    ConcolicReport rep = explorer.explore(h.ov, opts);
    EXPECT_GE(rep.vm_exits, 1u);
    EXPECT_TRUE(rep.unresolved_sites.empty());
    EXPECT_LE(rep.unique_nodes, 8u);
    EXPECT_GE(rep.merge_widens, 1u);
  }
}

TEST(EvalWalkTest, IndirectEvalSoundnessGuards) {
  constexpr VA base = 0x140001000ULL;

  // 1. `FreezeInst` over unfrozen-condition `SelectInst` is rejected (does NOT fabricate `{T0, T1}`),
  //    while `FreezeInst` over a frozen condition resolves cleanly.
  {
    std::vector<uint8_t> text(0x60, 0xCC);
    text[0x00] = 0xFF;
    text[0x01] = 0xE0;  // jmp rax
    const std::vector<uint8_t> t0 = {0xB8, 0x0B, 0x00, 0x00, 0x00, 0xC3};
    const std::vector<uint8_t> t1 = {0xB8, 0x16, 0x00, 0x00, 0x00, 0xC3};
    std::memcpy(text.data() + 0x20, t0.data(), t0.size());
    std::memcpy(text.data() + 0x30, t1.data(), t1.size());

    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.indirect.finite_domain = false;
    opts.post_opt.level = ConcolicOptLevel::None;

    ConcolicReport paused = explorer.explore(h.ov, opts);
    ASSERT_EQ(paused.jump_indirect_sites.size(), 1u);
    const uint64_t sid = paused.jump_indirect_sites[0].site_id;
    const std::string bname = paused.jump_indirect_sites[0].block_name;

    const std::string jind_name = std::string(intrinsics::kJumpIndirect);
    const std::string bad_ir = "declare void @" + jind_name +
                               "(i64, i64, i64)\n"
                               "define i64 @sub_140001000(i64 %rcx) {\n"
                               "entry:\n"
                               "  %cmp = icmp eq i64 %rcx, 0\n"
                               "  %sel = select i1 %cmp, i64 " +
                               std::to_string(base + 0x20) + ", i64 " + std::to_string(base + 0x30) +
                               "\n"
                               "  %fr = freeze i64 %sel\n"
                               "  call void @" +
                               jind_name + "(i64 %fr, i64 " + std::to_string(base) + ", i64 " + std::to_string(sid) +
                               "), !karyo.site !0\n"
                               "  ret i64 0\n"
                               "}\n"
                               "!0 = !{!\"" +
                               bname + "\"}\n";
    auto bad_mod = LiftedModule::from_ir(bad_ir, Arch::X86_64, base);
    ASSERT_NE(bad_mod, nullptr);

    ConcolicResumeOptions ropts_bad;
    ropts_bad.resume_module = std::shared_ptr<const LiftedModule>(std::move(bad_mod));
    ConcolicReport res_bad = explorer.resume(h.ov, paused.session, ropts_bad);
    EXPECT_EQ(res_bad.vm_exits, 0u);
    EXPECT_EQ(res_bad.jump_indirect_sites.size(), 1u);

    const std::string good_ir = "declare void @" + jind_name +
                                "(i64, i64, i64)\n"
                                "define i64 @sub_140001000(i64 %rcx) {\n"
                                "entry:\n"
                                "  %cmp = icmp eq i64 %rcx, 0\n"
                                "  %cmp_fr = freeze i1 %cmp\n"
                                "  %sel = select i1 %cmp_fr, i64 " +
                                std::to_string(base + 0x20) + ", i64 " + std::to_string(base + 0x30) +
                                "\n"
                                "  %fr = freeze i64 %sel\n"
                                "  call void @" +
                                jind_name + "(i64 %fr, i64 " + std::to_string(base) + ", i64 " + std::to_string(sid) +
                                "), !karyo.site !0\n"
                                "  ret i64 0\n"
                                "}\n"
                                "!0 = !{!\"" +
                                bname + "\"}\n";
    auto good_mod = LiftedModule::from_ir(good_ir, Arch::X86_64, base);
    ASSERT_NE(good_mod, nullptr);

    ConcolicResumeOptions ropts_good;
    ropts_good.resume_module = std::shared_ptr<const LiftedModule>(std::move(good_mod));
    ConcolicReport res_good = explorer.resume(h.ov, res_bad.session, ropts_good);
    EXPECT_EQ(res_good.vm_exits, 2u);
    EXPECT_TRUE(res_good.jump_indirect_sites.empty());
  }

  // 2. `xor(stack_ptr, const)` does NOT leak synthetic stack base as a concrete constant.
  {
    std::vector<uint8_t> text(0x80, 0xCC);
    // 0x140001000: r10 = ((rdx ^ r8) ^ rdx) ^ r8; lea r11, [rsp - 0x10]; add r11, r10;
    //              xor r11, 0x1234; jmp 0x140001050 (deferred!)
    const std::vector<uint8_t> entry = {
        0x49, 0x89, 0xD2,                          // mov r10, rdx
        0x4D, 0x31, 0xC2,                          // xor r10, r8
        0x49, 0x31, 0xD2,                          // xor r10, rdx
        0x4D, 0x31, 0xC2,                          // xor r10, r8
        0x4C, 0x8D, 0x5C, 0x24, 0xF0,              // lea r11, [rsp - 0x10]
        0x4D, 0x01, 0xD3,                          // add r11, r10
        0x49, 0x81, 0xF3, 0x34, 0x12, 0x00, 0x00,  // xor r11, 0x1234
        0xEB, 0x33,                                // jmp +0x33 (-> 0x50)
    };
    std::memcpy(text.data(), entry.data(), entry.size());
    // 0x140001050: mov rax, r11; ret
    const std::vector<uint8_t> deferred_body = {0x4C, 0x89, 0xD8, 0xC3};
    std::memcpy(text.data() + 0x50, deferred_body.data(), deferred_body.size());

    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.call_boundary.defer_vas.insert(base + 0x50);
    opts.indirect.recover_regs = true;
    opts.post_opt.level = ConcolicOptLevel::RegsOnly;

    ConcolicReport paused = explorer.explore(h.ov, opts);
    ASSERT_EQ(paused.jump_indirect_sites.size(), 1u);
    const uint64_t sid = paused.jump_indirect_sites[0].site_id;

    ConcolicResumeOptions ropts;
    ropts.site_targets[sid] = {base + 0x50};
    opts.post_opt.level = ConcolicOptLevel::Full;
    ropts.updated_options = opts;
    ConcolicReport resumed = explorer.resume(h.ov, paused.session, ropts);
    EXPECT_EQ(resumed.vm_exits, 1u);
    const uint64_t leaked_top = (opts.stack_top - 0x10ULL) ^ 0x1234ULL;
    const uint64_t leaked_base = (opts.stack_base - 0x10ULL) ^ 0x1234ULL;
    const std::string ir = resumed.module->to_ir_string();
    EXPECT_EQ(ir.find("ret i64 " + std::to_string(leaked_top)), std::string::npos) << ir;
    EXPECT_EQ(ir.find("ret i64 " + std::to_string(leaked_base)), std::string::npos) << ir;
    EXPECT_NE(ir.find("ptrtoint"), std::string::npos) << ir;
  }

  // 3. `lshr exact` poison flag and nested-PHI poison must fail closed in `decompose_target_expr`.
  {
    std::vector<uint8_t> text(0x60, 0xCC);
    text[0] = 0xFF;
    text[1] = 0xE0;  // jmp rax
    const std::vector<uint8_t> ret1 = {0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3};
    const std::vector<uint8_t> ret2 = {0xB8, 0x02, 0x00, 0x00, 0x00, 0xC3};
    std::memcpy(text.data() + 0x20, ret1.data(), ret1.size());
    std::memcpy(text.data() + 0x30, ret2.data(), ret2.size());

    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.indirect.finite_domain = false;
    opts.post_opt.level = ConcolicOptLevel::RegsOnly;

    ConcolicReport paused = explorer.explore(h.ov, opts);
    ASSERT_EQ(paused.jump_indirect_sites.size(), 1u);
    const uint64_t sid = paused.jump_indirect_sites[0].site_id;
    const std::string bname = paused.jump_indirect_sites[0].block_name;
    const std::string jind_name(intrinsics::kJumpIndirect);

    // 3a. `lshr exact i32 %x, 31` can produce poison and must NOT be treated as a 0/1 atom.
    const std::string lshr_exact_ir = "declare void @" + jind_name +
                                      "(i64, i64, i64)\n"
                                      "define i64 @sub_140001000(i64 %rcx) {\n"
                                      "entry:\n"
                                      "  %t = trunc i64 %rcx to i32\n"
                                      "  %sh = lshr exact i32 %t, 31\n"
                                      "  %m = mul i32 %sh, 16\n"
                                      "  %z = zext i32 %m to i64\n"
                                      "  %tgt = add i64 %z, " +
                                      std::to_string(base + 0x20) +
                                      "\n"
                                      "  call void @" +
                                      jind_name + "(i64 %tgt, i64 " + std::to_string(base) + ", i64 " +
                                      std::to_string(sid) +
                                      "), !karyo.site !0\n"
                                      "  ret i64 0\n"
                                      "}\n"
                                      "!0 = !{!\"" +
                                      bname + "\"}\n";
    auto exact_mod = LiftedModule::from_ir(lshr_exact_ir, Arch::X86_64, base);
    ASSERT_NE(exact_mod, nullptr);
    ConcolicResumeOptions ropts_exact;
    ropts_exact.resume_module = std::shared_ptr<const LiftedModule>(std::move(exact_mod));
    ConcolicReport res_exact = explorer.resume(h.ov, paused.session, ropts_exact);
    EXPECT_EQ(res_exact.vm_exits, 0u);
    EXPECT_EQ(res_exact.jump_indirect_sites.size(), 1u);

    // 3b. Nested poison behind a PHI feeding a select condition must fail closed.
    const std::string phi_poison_ir = "declare void @" + jind_name +
                                      "(i64, i64, i64)\n"
                                      "define i64 @sub_140001000(i64 %rcx) {\n"
                                      "entry:\n"
                                      "  %c0 = icmp eq i64 %rcx, 0\n"
                                      "  br i1 %c0, label %a, label %b\n"
                                      "a:\n"
                                      "  %p = add i32 poison, 1\n"
                                      "  br label %m\n"
                                      "b:\n"
                                      "  br label %m\n"
                                      "m:\n"
                                      "  %phi = phi i32 [ %p, %a ], [ 0, %b ]\n"
                                      "  %cmp = icmp eq i32 %phi, 0\n"
                                      "  %tgt = select i1 %cmp, i64 " +
                                      std::to_string(base + 0x20) + ", i64 " + std::to_string(base + 0x30) +
                                      "\n"
                                      "  call void @" +
                                      jind_name + "(i64 %tgt, i64 " + std::to_string(base) + ", i64 " +
                                      std::to_string(sid) +
                                      "), !karyo.site !0\n"
                                      "  ret i64 0\n"
                                      "}\n"
                                      "!0 = !{!\"" +
                                      bname + "\"}\n";
    auto phi_mod = LiftedModule::from_ir(phi_poison_ir, Arch::X86_64, base);
    ASSERT_NE(phi_mod, nullptr);
    ConcolicResumeOptions ropts_phi;
    ropts_phi.resume_module = std::shared_ptr<const LiftedModule>(std::move(phi_mod));
    ConcolicReport res_phi = explorer.resume(h.ov, res_exact.session, ropts_phi);
    EXPECT_EQ(res_phi.vm_exits, 0u);
    EXPECT_EQ(res_phi.jump_indirect_sites.size(), 1u);
  }
}

TEST(EvalWalkTest, IndirectTailCallSiteEffectsAndStackArityBound) {
  const VA base = 0x140001000ULL;

  auto find_non_intrinsic_calls = [](const llvm::Function& fn) {
    std::vector<const llvm::CallInst*> out;
    for (const llvm::BasicBlock& bb : fn) {
      for (const llvm::Instruction& inst : bb) {
        if (const auto* ci = llvm::dyn_cast<llvm::CallInst>(&inst)) {
          const llvm::Function* callee = ci->getCalledFunction();
          if (callee && callee->getName().starts_with("karyo.")) continue;
          if (callee && callee->getName().starts_with("llvm.")) continue;
          out.push_back(ci);
        }
      }
    }
    return out;
  };

  // Shared stub: mov rax, r8; jmp rax (jmp at base + 3)
  const std::vector<uint8_t> jmp_r8 = {0x4C, 0x89, 0xC0, 0xFF, 0xE0};
  const VA jmp_va = base + 3;

  // a. Indirect tail-call with site_effects[jmp_va] = CallEffect("", 2) and speculative_indirect_tail_calls = false
  {
    WalkHarness h(build_pe64(jmp_r8, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.call_boundary.speculative_indirect_tail_calls = false;
    opts.call_boundary.site_effects[jmp_va] = CallEffect{"", 2};
    opts.post_opt.level = ConcolicOptLevel::Full;

    ConcolicReport rep = explorer.explore(h.ov, opts);
    EXPECT_EQ(rep.vm_exits, 1u);
    EXPECT_TRUE(rep.unresolved_sites.empty());
    EXPECT_TRUE(rep.jump_indirect_sites.empty());
    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->getCalledFunction(), nullptr) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->arg_size(), 2u) << rep.module->to_ir_string();
    EXPECT_TRUE(calls[0]->getType()->isIntegerTy(64));
  }

  // b. Indirect tail-call with site_effects[jmp_va] = CallEffect("ext_cb", 2) and speculative_indirect_tail_calls =
  // false
  {
    WalkHarness h(build_pe64(jmp_r8, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.call_boundary.speculative_indirect_tail_calls = false;
    opts.call_boundary.site_effects[jmp_va] = CallEffect{"ext_cb", 2};
    opts.post_opt.level = ConcolicOptLevel::Full;

    ConcolicReport rep = explorer.explore(h.ov, opts);
    EXPECT_EQ(rep.vm_exits, 1u);
    EXPECT_TRUE(rep.unresolved_sites.empty());
    EXPECT_TRUE(rep.jump_indirect_sites.empty());
    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
    ASSERT_NE(calls[0]->getCalledFunction(), nullptr) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->getCalledFunction()->getName(), "ext_cb");
    EXPECT_EQ(calls[0]->arg_size(), 2u) << rep.module->to_ir_string();
    EXPECT_TRUE(calls[0]->getType()->isIntegerTy(64));
  }

  // c. Speculative indirect tail-call with NO site_effects and pre-written stack slots above entry_sp + 0x28:
  //    x86-64 stack-arg inference must be bounded by max(0, num_args - 4) == 0 (at most 4 register args).
  {
    std::vector<uint8_t> text;
    // Write 11 qwords to [rsp + 0x28 .. rsp + 0x78] so unbounded infer_stack_arity would report 15 args.
    for (int i = 0; i < 11; ++i) {
      const uint8_t disp = static_cast<uint8_t>(0x28 + i * 8);
      text.insert(text.end(), {0x48, 0xC7, 0x44, 0x24, disp, 0x42, 0x00, 0x00, 0x00});
    }
    // mov rax, [rcx]; jmp rax
    text.insert(text.end(), {0x48, 0x8B, 0x01, 0xFF, 0xE0});

    WalkHarness h(build_pe64(text, {}));
    const VA stack_va = 0x140003100ULL;
    const VA sentinel_va = 0x500000FFFFULL;
    std::vector<uint8_t> ret_slot(8, 0);
    std::memcpy(ret_slot.data(), &sentinel_va, 8);
    h.ov.add_region(stack_va, ret_slot, MemoryMutability::Constant, "sentinel");

    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    opts.fresh_stack = false;
    opts.sentinel_va = sentinel_va;
    opts.initial_regs["RSP"] = stack_va;
    opts.call_boundary.speculative_indirect_tail_calls = true;
    opts.post_opt.level = ConcolicOptLevel::None;

    ConcolicReport rep = explorer.explore(h.ov, opts);
    EXPECT_EQ(rep.vm_exits, 1u);
    ASSERT_EQ(rep.jump_indirect_sites.size(), 1u);
    EXPECT_EQ(rep.jump_indirect_sites[0].xfer_kind, "tail_call");
    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->getCalledFunction(), nullptr) << rep.module->to_ir_string();
    EXPECT_LE(calls[0]->arg_size(), 4u) << rep.module->to_ir_string();
  }

  // d. Negative: indirect jmp without site_effects and speculative_indirect_tail_calls = false stays open.
  {
    WalkHarness h(build_pe64(jmp_r8, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.call_boundary.speculative_indirect_tail_calls = false;
    opts.post_opt.level = ConcolicOptLevel::Full;

    ConcolicReport rep = explorer.explore(h.ov, opts);
    EXPECT_EQ(rep.vm_exits, 0u);
    ASSERT_EQ(rep.jump_indirect_sites.size(), 1u);
    EXPECT_EQ(rep.jump_indirect_sites[0].xfer_kind, "jmp");
    EXPECT_NE(rep.module->to_ir_string().find(intrinsics::kJumpIndirect), std::string::npos)
        << rep.module->to_ir_string();
  }
}

TEST(EvalWalkTest, SpeculativeIndirectCallHonorsCustomEffectAndBlockSiteEffect) {
  // x86-32 `ret`-emulated virtual `thiscall`:
  //   0x00: push ebp           (55)
  //   0x01: mov ebp, esp       (89 E5)
  //   0x03: mov eax, [ecx]     (8B 01)
  //   0x05: push 1             (6A 01)
  //   0x07: push ret_va        (68 xx xx xx xx)
  //   0x0C: push [eax+8]       (FF 70 08)
  //   0x0F: ret                (C3)  -- non-call indirect transfer; [esp] == ret_va
  //   0x10 (ret_va):
  //         add eax, 7         (83 C0 07)
  //         pop ebp            (5D)  -- relies on exact stdcall_pop_bytes == 4!
  //         ret                (C3)
  constexpr VA base = 0x00401000ULL;
  constexpr VA ret_insn_va = base + 0x0F;
  constexpr VA ret_va = base + 0x10;
  std::vector<uint8_t> text(0x40, 0xCC);
  const std::vector<uint8_t> code = {
      0x55,
      0x89,
      0xE5,
      0x8B,
      0x01,
      0x6A,
      0x01,
      0x68,
      static_cast<uint8_t>(ret_va & 0xFF),
      static_cast<uint8_t>((ret_va >> 8) & 0xFF),
      static_cast<uint8_t>((ret_va >> 16) & 0xFF),
      static_cast<uint8_t>((ret_va >> 24) & 0xFF),
      0xFF,
      0x70,
      0x08,
      0xC3,
      0x83,
      0xC0,
      0x07,
      0x5D,
      0xC3,
  };
  std::memcpy(text.data(), code.data(), code.size());

  auto make_thiscall_eff = [](std::string sym) {
    CallEffect eff;
    eff.symbol_name = std::move(sym);
    eff.arity = 2;
    eff.stdcall_pop_bytes = 4;
    eff.calling_conv = CallingConv::ThisCall;
    return eff;
  };

  // a. Promoted `!is_call` via `speculative_indirect_tail_calls` invokes `custom_call_effect_fn(view, 0)`
  //    and lowers with the returned `thiscall` ABI + exact 4-byte stack pop.
  {
    WalkHarness h(build_pe32(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.func_name = "spec_ind_custom_thiscall";
    opts.symbolic_regs = {"ECX"};
    opts.call_boundary.speculative_indirect_tail_calls = true;
    opts.post_opt.level = ConcolicOptLevel::Minimal;
    int cb_hits = 0;
    VA cb_pc = 0;
    opts.call_boundary.custom_call_effect_fn = [&](const ConcolicStateView& view, VA tgt) -> std::optional<CallEffect> {
      if (tgt == 0) {
        ++cb_hits;
        cb_pc = view.pc();
        return make_thiscall_eff("");
      }
      return std::nullopt;
    };

    ConcolicReport rep = explorer.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    std::string verr;
    EXPECT_TRUE(rep.module->verify(&verr)) << verr;
    EXPECT_EQ(cb_hits, 1);
    EXPECT_EQ(cb_pc, ret_insn_va);
    EXPECT_EQ(rep.vm_exits, 1u) << rep.module->to_ir_string();
    EXPECT_TRUE(rep.jump_indirect_sites.empty()) << rep.module->to_ir_string();
    const llvm::Function* fn = rep.module->module().getFunction(opts.func_name);
    ASSERT_NE(fn, nullptr);
    const llvm::CallInst* ind_ci = nullptr;
    for (const llvm::BasicBlock& bb : *fn) {
      for (const llvm::Instruction& inst : bb) {
        if (const auto* ci = llvm::dyn_cast<llvm::CallInst>(&inst)) {
          if (ci->getCalledFunction() == nullptr && !ci->isInlineAsm()) ind_ci = ci;
        }
      }
    }
    ASSERT_NE(ind_ci, nullptr) << rep.module->to_ir_string();
    EXPECT_EQ(ind_ci->getCallingConv(), llvm::CallingConv::X86_ThisCall) << rep.module->to_ir_string();
    EXPECT_EQ(ind_ci->arg_size(), 2u) << rep.module->to_ir_string();
  }

  // b. `site_effects` keyed by block start VA promotes `!is_call` even when `speculative_indirect_tail_calls` is
  //    false and honors the specified `thiscall` ABI.
  {
    WalkHarness h(build_pe32(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.func_name = "block_site_eff_thiscall";
    opts.symbolic_regs = {"ECX"};
    opts.call_boundary.speculative_indirect_tail_calls = false;
    opts.call_boundary.site_effects[base] = make_thiscall_eff("");
    opts.post_opt.level = ConcolicOptLevel::Minimal;

    ConcolicReport rep = explorer.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    std::string verr;
    EXPECT_TRUE(rep.module->verify(&verr)) << verr;
    EXPECT_EQ(rep.vm_exits, 1u) << rep.module->to_ir_string();
    EXPECT_TRUE(rep.jump_indirect_sites.empty()) << rep.module->to_ir_string();
    const llvm::Function* fn = rep.module->module().getFunction(opts.func_name);
    ASSERT_NE(fn, nullptr);
    const llvm::CallInst* ind_ci = nullptr;
    for (const llvm::BasicBlock& bb : *fn) {
      for (const llvm::Instruction& inst : bb) {
        if (const auto* ci = llvm::dyn_cast<llvm::CallInst>(&inst)) {
          if (ci->getCalledFunction() == nullptr && !ci->isInlineAsm()) ind_ci = ci;
        }
      }
    }
    ASSERT_NE(ind_ci, nullptr) << rep.module->to_ir_string();
    EXPECT_EQ(ind_ci->getCallingConv(), llvm::CallingConv::X86_ThisCall) << rep.module->to_ir_string();
    EXPECT_EQ(ind_ci->arg_size(), 2u) << rep.module->to_ir_string();
  }

  // c. Promoted `!is_call` with named `CallEffect` from `custom_call_effect_fn` lowers as direct external call.
  {
    WalkHarness h(build_pe32(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.func_name = "spec_ind_custom_named";
    opts.symbolic_regs = {"ECX"};
    opts.call_boundary.speculative_indirect_tail_calls = true;
    opts.post_opt.level = ConcolicOptLevel::Minimal;
    opts.call_boundary.custom_call_effect_fn = [&](const ConcolicStateView&, VA tgt) -> std::optional<CallEffect> {
      return (tgt == 0) ? std::optional<CallEffect>(make_thiscall_eff("vdestructor")) : std::nullopt;
    };

    ConcolicReport rep = explorer.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    std::string verr;
    EXPECT_TRUE(rep.module->verify(&verr)) << verr;
    EXPECT_EQ(rep.vm_exits, 1u) << rep.module->to_ir_string();
    EXPECT_TRUE(rep.jump_indirect_sites.empty()) << rep.module->to_ir_string();
    const llvm::Function* fn = rep.module->module().getFunction(opts.func_name);
    ASSERT_NE(fn, nullptr);
    const llvm::CallInst* ext_ci = nullptr;
    for (const llvm::BasicBlock& bb : *fn) {
      for (const llvm::Instruction& inst : bb) {
        if (const auto* ci = llvm::dyn_cast<llvm::CallInst>(&inst)) {
          if (ci->getCalledFunction() && ci->getCalledFunction()->getName() == "vdestructor") ext_ci = ci;
        }
      }
    }
    ASSERT_NE(ext_ci, nullptr) << rep.module->to_ir_string();
    EXPECT_EQ(ext_ci->getCallingConv(), llvm::CallingConv::X86_ThisCall) << rep.module->to_ir_string();
    EXPECT_EQ(ext_ci->arg_size(), 2u) << rep.module->to_ir_string();
  }

  // d. Negative guard: with `speculative_indirect_tail_calls = false` and no `site_effects`,
  //    `custom_call_effect_fn` is NOT invoked for non-call `ret` and the site remains `OpenIndirect`.
  {
    WalkHarness h(build_pe32(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.func_name = "spec_ind_disabled_guard";
    opts.symbolic_regs = {"ECX"};
    opts.call_boundary.speculative_indirect_tail_calls = false;
    opts.post_opt.level = ConcolicOptLevel::Minimal;
    int cb_hits = 0;
    opts.call_boundary.custom_call_effect_fn = [&](const ConcolicStateView&, VA tgt) -> std::optional<CallEffect> {
      if (tgt == 0) ++cb_hits;
      return std::nullopt;
    };

    ConcolicReport rep = explorer.explore(h.ov, opts);
    EXPECT_EQ(cb_hits, 0);
    EXPECT_EQ(rep.vm_exits, 0u);
    ASSERT_EQ(rep.jump_indirect_sites.size(), 1u);
  }
}

TEST(EvalWalkTest, X86ExplicitCdeclInferredArityHonorsZeroVolatileClobberPolicy) {
  // x86-32: call callee; lahf; add eax, edx; ret
  // Explicit `cdecl` (`arity = -1`) has a fixed volatile set (`EAX/ECX/EDX` + flags), so
  // `volatile_clobber_policy = Zero` must zero dead volatiles instead of emitting `clobber_reg`,
  // whereas `CallingConv::Auto` (`arity = -1`) must remain fail-closed opaque.
  constexpr VA base = 0x00401000ULL;
  constexpr VA callee_va = base + 0x20;
  std::vector<uint8_t> text(0x40, 0xCC);
  const int32_t rel = static_cast<int32_t>(callee_va - (base + 5));
  const std::vector<uint8_t> code = {
      0xE8,
      static_cast<uint8_t>(rel & 0xFF),
      static_cast<uint8_t>((rel >> 8) & 0xFF),
      static_cast<uint8_t>((rel >> 16) & 0xFF),
      static_cast<uint8_t>((rel >> 24) & 0xFF),
      0x9F,  // lahf (reads status flags clobbered by callee)
      0x01,
      0xD0,  // add eax, edx (reads volatile EDX clobbered by callee)
      0xC3,  // ret
  };
  std::memcpy(text.data(), code.data(), code.size());
  text[0x20] = 0xC3;

  auto run_case = [&](CallingConv cc) {
    WalkHarness h(build_pe32(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.func_name = "x86_cdecl_zero_vol";
    opts.call_boundary.entry_end_va = base + 0x10;
    opts.call_boundary.volatile_clobber_policy = VolatileClobberPolicy::Zero;
    CallEffect eff;
    eff.symbol_name = "ext_cdecl_fn";
    eff.arity = -1;
    eff.calling_conv = cc;
    opts.call_boundary.callee_effects[callee_va] = eff;
    opts.post_opt.level = ConcolicOptLevel::Minimal;
    return explorer.explore(h.ov, opts);
  };

  ConcolicReport rep_cdecl = run_case(CallingConv::Cdecl);
  ASSERT_NE(rep_cdecl.module, nullptr);
  std::string verr;
  EXPECT_TRUE(rep_cdecl.module->verify(&verr)) << verr;
  EXPECT_EQ(rep_cdecl.module->to_ir_string().find("karyo.intrinsic.clobber_reg"), std::string::npos)
      << rep_cdecl.module->to_ir_string();

  ConcolicReport rep_auto = run_case(CallingConv::Auto);
  ASSERT_NE(rep_auto.module, nullptr);
  EXPECT_TRUE(rep_auto.module->verify(&verr)) << verr;
  EXPECT_NE(rep_auto.module->to_ir_string().find("karyo.intrinsic.clobber_reg"), std::string::npos)
      << rep_auto.module->to_ir_string();
}

TEST(EvalWalkTest, X86X64OnlyAbiSigFailsClosedAndPreservesCoffDecoration) {
  auto sig = lookup_win32_api("NtOpenJobObjectToken");
  ASSERT_TRUE(sig.has_value());
  ASSERT_TRUE(sig->is_x64_only);

  // 1. Direct `apply_win32_api_sig` on Arch::X86 must not clobber calling_conv or stdcall_pop_bytes.
  {
    CallEffect eff;
    eff.arity = -1;
    eff.calling_conv = CallingConv::Auto;
    eff.stdcall_pop_bytes = 12;
    apply_win32_api_sig(*sig, Arch::X86, eff);
    EXPECT_EQ(eff.arity, -1);
    EXPECT_EQ(eff.calling_conv, CallingConv::Auto);
    EXPECT_EQ(eff.stdcall_pop_bytes, 12u);
  }

  // 2. `populate_iat_effect_base` on Arch::X86 falls through to COFF `@N` decoration for x64-only entries.
  {
    IATImportBinding undec;
    undec.name = "NtOpenJobObjectToken";
    CallEffect eff_undec;
    populate_iat_effect_base(undec, Arch::X86, eff_undec);
    EXPECT_EQ(eff_undec.arity, -1);
    EXPECT_EQ(eff_undec.calling_conv, CallingConv::Auto);
    EXPECT_EQ(eff_undec.stdcall_pop_bytes, 0u);

    IATImportBinding dec;
    dec.name = "NtOpenJobObjectToken@12";
    dec.stdcall_bytes = 12;
    CallEffect eff_dec;
    populate_iat_effect_base(dec, Arch::X86, eff_dec);
    EXPECT_EQ(eff_dec.calling_conv, CallingConv::StdCall);
    EXPECT_EQ(eff_dec.stdcall_pop_bytes, 12u);
  }

  // 3. `apply_default_win32_abi_to_explicit_effect` on Arch::X86 preserves COFF `@12` instead of
  //    clobbering to cdecl with pop_bytes = 0, while Arch::X86_64 still receives the x64 arity.
  {
    CallEffect eff32;
    eff32.symbol_name = "__karyo_iat_NtOpenJobObjectToken@12";
    apply_default_win32_abi_to_explicit_effect(Arch::X86, eff32);
    EXPECT_EQ(eff32.calling_conv, CallingConv::StdCall);
    EXPECT_EQ(eff32.stdcall_pop_bytes, 12u);

    CallEffect eff64;
    eff64.arity = -1;
    eff64.symbol_name = "__karyo_iat_NtOpenJobObjectToken";
    apply_default_win32_abi_to_explicit_effect(Arch::X86_64, eff64);
    EXPECT_EQ(eff64.arity, 3);
  }
}

TEST(EvalWalkTest, OpenIndirectSwitchPreservesHasRecoveredState) {
  constexpr VA base = 0x140001000ULL;
  constexpr VA va_hdr = base + 0x10;
  constexpr VA va_tloop = base + 0x40;
  constexpr VA va_texit = base + 0x60;

  std::vector<uint8_t> text(0x100, 0xCC);
  // 0x140001000: mov r11d, 0; jmp 0x140001010
  const std::vector<uint8_t> entry = {0x41, 0xBB, 0x00, 0x00, 0x00, 0x00, 0xEB, 0x08};
  std::memcpy(text.data(), entry.data(), entry.size());
  // 0x140001010: jmp r8
  const std::vector<uint8_t> hdr = {0x41, 0xFF, 0xE0};
  std::memcpy(text.data() + 0x10, hdr.data(), hdr.size());
  // 0x140001040: mov r11d, 1; jmp 0x140001010 (widens r11 at hdr into a loop header)
  const std::vector<uint8_t> tloop = {0x41, 0xBB, 0x01, 0x00, 0x00, 0x00, 0xE9, 0xC5, 0xFF, 0xFF, 0xFF};
  std::memcpy(text.data() + 0x40, tloop.data(), tloop.size());
  // 0x140001060: mov eax, 42; ret
  const std::vector<uint8_t> texit = {0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3};
  std::memcpy(text.data() + 0x60, texit.data(), texit.size());

  WalkHarness h(build_pe64(text, {}));
  ConcolicOptions opts;
  opts.entry_va = base;
  opts.num_args = 3;
  opts.indirect.finite_domain = false;
  opts.budgets.max_node_splits = 0;

  EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
  EvalWalk walk(env);
  walk.run();

  auto find_hdr = [&]() -> const WalkNode* {
    for (const auto& n : walk.nodes()) {
      if (!n.dead && n.key.is_block_entry() && n.addr == va_hdr) return &n;
    }
    return nullptr;
  };

  const WalkNode* hdr_node = find_hdr();
  ASSERT_NE(hdr_node, nullptr);
  ASSERT_EQ(hdr_node->term.kind, WalkTerminator::Kind::OpenIndirect);
  ASSERT_TRUE(hdr_node->term.open_site.has_value());
  const uint64_t sid = hdr_node->term.open_site->site_id;

  ASSERT_TRUE(walk.recover_site_rsp(sid, 0x140002000ULL, /*is_stack_ptr=*/true));

  // Step 1: OpenIndirect -> open Switch must preserve `has_recovered_state = true`.
  ASSERT_TRUE(walk.inject_site_targets(sid, {va_texit}, /*keep_open_default=*/true));
  hdr_node = find_hdr();
  ASSERT_NE(hdr_node, nullptr);
  ASSERT_EQ(hdr_node->term.kind, WalkTerminator::Kind::Switch);
  ASSERT_TRUE(hdr_node->term.open_site.has_value());
  EXPECT_TRUE(hdr_node->term.open_site->has_recovered_state);

  // Step 2: Extending the open Switch with a back-edge target triggers a loop-header rebuild that
  // preserves both injected targets with an open default, while dropping stale pre-loop recovered state.
  ASSERT_TRUE(walk.inject_site_targets(sid, {va_tloop}, /*keep_open_default=*/true));
  walk.continue_run();

  hdr_node = find_hdr();
  ASSERT_NE(hdr_node, nullptr);
  EXPECT_TRUE(hdr_node->is_loop_header);
  ASSERT_EQ(hdr_node->term.kind, WalkTerminator::Kind::Switch);
  ASSERT_EQ(hdr_node->term.cases.size(), 2u);
  std::set<VA> case_vas;
  for (const auto& sc : hdr_node->term.cases) {
    case_vas.insert(sc.value);
  }
  EXPECT_TRUE(case_vas.contains(va_texit));
  EXPECT_TRUE(case_vas.contains(va_tloop));
  ASSERT_TRUE(hdr_node->term.open_site.has_value());
  EXPECT_FALSE(hdr_node->term.open_site->has_recovered_state);
  const auto sp_after = hdr_node->term.open_site->state_snapshot.read_known_reg(env.layout().sp_off(), 8);
  EXPECT_NE(sp_after, std::optional<uint64_t>(0x140002000ULL));
}

TEST(EvalWalkTest, SymbolicStackStoreConditionalPreservesUnrelatedSlots) {
  constexpr VA base = 0x140001000ULL;

  // 1. Nested `sub` + alignment `and -16` with 32-value symbolic offset (exceeds `ValueFacts::values(..., 16)`):
  //    mov dword ptr [rsp-0x140], 0x11223344
  //    mov eax, ecx; and eax, 0x1F; shl rax, 3
  //    lea r8, [rsp-0x18]; sub r8, rax; and r8, -16
  //    mov dword ptr [r8], 0x55
  //    mov eax, dword ptr [rsp-0x140]
  //    ret
  {
    const std::vector<uint8_t> text = {
        0xC7, 0x84, 0x24, 0xC0, 0xFE, 0xFF, 0xFF, 0x44, 0x33, 0x22, 0x11, 0x89, 0xC8, 0x83, 0xE0, 0x1F,
        0x48, 0xC1, 0xE0, 0x03, 0x4C, 0x8D, 0x44, 0x24, 0xE8, 0x49, 0x29, 0xC0, 0x49, 0x83, 0xE0, 0xF0,
        0x41, 0xC7, 0x00, 0x55, 0x00, 0x00, 0x00, 0x8B, 0x84, 0x24, 0xC0, 0xFE, 0xFF, 0xFF, 0xC3,
    };
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    opts.memory.symbolic_store_invalidates_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    auto rv = walk.graph().constant_of(entry.term.return_value);
    ASSERT_TRUE(rv.has_value());
    EXPECT_EQ(*rv, 0x11223344ULL);
  }

  // 2. `cmov` (`kSelect`) choosing between `[rsp-0x10 - (rdx & 0x1F)]` and `[rsp-0x80]` (33 values total),
  //    preserving the unrelated saved slot at `[rsp-0x40]` between the two disjoint ranges.
  {
    const std::vector<uint8_t> text = {
        0xC7, 0x44, 0x24, 0xC0, 0xBE, 0xBA, 0xFE, 0xCA, 0x89, 0xD0, 0x83, 0xE0, 0x1F, 0x4C, 0x8D,
        0x44, 0x24, 0xF0, 0x49, 0x29, 0xC0, 0x4C, 0x8D, 0x4C, 0x24, 0x80, 0x85, 0xC9, 0x4D, 0x0F,
        0x44, 0xC1, 0x41, 0xC7, 0x00, 0x77, 0x00, 0x00, 0x00, 0x8B, 0x44, 0x24, 0xC0, 0xC3,
    };
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    opts.memory.symbolic_store_invalidates_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    EXPECT_EQ(walk.nodes_emitted(), 1u);
    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    auto rv = walk.graph().constant_of(entry.term.return_value);
    ASSERT_TRUE(rv.has_value());
    EXPECT_EQ(*rv, 0xCAFEBABEULL);
  }

  // 3. Direct `sub rsp, 8; sub rsp, (rcx & 0x1F) << 3` followed by `mov dword ptr [rsp], 0x99`,
  //    preserving both the return address at `[orig_rsp]` and unrelated slot `[orig_rsp-0x140]`.
  {
    const std::vector<uint8_t> text = {
        0xC7, 0x84, 0x24, 0xC0, 0xFE, 0xFF, 0xFF, 0xE0, 0xAC, 0x68, 0x24, 0x4C, 0x8D, 0x8C, 0x24, 0xC0, 0xFE, 0xFF,
        0xFF, 0x48, 0x83, 0xEC, 0x08, 0x89, 0xC8, 0x83, 0xE0, 0x1F, 0x48, 0xC1, 0xE0, 0x03, 0x48, 0x29, 0xC4, 0xC7,
        0x04, 0x24, 0x99, 0x00, 0x00, 0x00, 0x48, 0x01, 0xC4, 0x48, 0x83, 0xC4, 0x08, 0x41, 0x8B, 0x01, 0xC3,
    };
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    opts.memory.symbolic_store_invalidates_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    auto rv = walk.graph().constant_of(entry.term.return_value);
    ASSERT_TRUE(rv.has_value());
    EXPECT_EQ(*rv, 0x2468ACE0ULL);
  }

  // 4. Soundness under runtime Align(16) stack base: `and r8, -64` MUST invalidate `[rsp - 0x48]`
  //    (possible alias when runtime `base % 64 == 16`) while still preserving distant `[rsp - 0x140]`.
  {
    // mov dword ptr [rsp-0x48], 0x11223344
    // mov dword ptr [rsp-0x140], 0x55667788
    // mov eax, ecx; and eax, 0x1F
    // lea r8, [rsp-0x08]; sub r8, rax; and r8, -64
    // mov dword ptr [r8], 0x55
    // mov eax, dword ptr [rsp-0x48]  (must NOT fold to 0x11223344!)
    // mov edx, dword ptr [rsp-0x140] (must stay concrete 0x55667788!)
    // ret
    const std::vector<uint8_t> text = {
        0xC7, 0x44, 0x24, 0xB8, 0x44, 0x33, 0x22, 0x11, 0xC7, 0x84, 0x24, 0xC0, 0xFE, 0xFF,
        0xFF, 0x88, 0x77, 0x66, 0x55, 0x89, 0xC8, 0x83, 0xE0, 0x1F, 0x4C, 0x8D, 0x44, 0x24,
        0xF8, 0x49, 0x29, 0xC0, 0x49, 0x83, 0xE0, 0xC0, 0x41, 0xC7, 0x00, 0x55, 0x00, 0x00,
        0x00, 0x8B, 0x44, 0x24, 0xB8, 0x8B, 0x94, 0x24, 0xC0, 0xFE, 0xFF, 0xFF, 0xC3,
    };
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    opts.memory.symbolic_store_invalidates_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    // `[rsp - 0x48]` must be invalidated (NOT stale-folded to 0x11223344).
    EXPECT_FALSE(walk.graph().constant_of(entry.term.return_value).has_value());
    // Distant `[rsp - 0x140]` loaded into EDX must still fold to 0x55667788.
    bool saw_load_far = false;
    for (const auto& eff : entry.effects) {
      if (eff.kind == EvalEffect::Kind::Load && eff.size == 4) {
        if (auto va = walk.graph().constant_of(eff.addr); va && *va == opts.stack_top - 0x140) {
          saw_load_far = true;
        }
      }
    }
    EXPECT_FALSE(saw_load_far);
  }

  // 5. Soundness under runtime Align(16) stack base: symbolic `or r8, 0x10` on `[rsp - 0x28] - (rcx & 0x1F)`
  //    MUST invalidate `[rsp - 0x18]` (when runtime bit 4 of `r8` is 0) while preserving distant `[rsp - 0x140]`.
  {
    // mov dword ptr [rsp-0x18], 0xAABBCCDD
    // mov dword ptr [rsp-0x140], 0x13579BDF
    // mov eax, ecx; and eax, 0x1F
    // lea r8, [rsp-0x28]; sub r8, rax; or r8, 0x10; mov dword ptr [r8], 0x55
    // mov eax, dword ptr [rsp-0x18]  (must NOT fold to 0xAABBCCDD!)
    // mov edx, dword ptr [rsp-0x140] (must stay concrete!)
    // ret
    const std::vector<uint8_t> text = {
        0xC7, 0x44, 0x24, 0xE8, 0xDD, 0xCC, 0xBB, 0xAA, 0xC7, 0x84, 0x24, 0xC0, 0xFE, 0xFF,
        0xFF, 0xDF, 0x9B, 0x57, 0x13, 0x89, 0xC8, 0x83, 0xE0, 0x1F, 0x4C, 0x8D, 0x44, 0x24,
        0xD8, 0x49, 0x29, 0xC0, 0x49, 0x83, 0xC8, 0x10, 0x41, 0xC7, 0x00, 0x55, 0x00, 0x00,
        0x00, 0x8B, 0x44, 0x24, 0xE8, 0x8B, 0x94, 0x24, 0xC0, 0xFE, 0xFF, 0xFF, 0xC3,
    };
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    opts.memory.symbolic_store_invalidates_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    EXPECT_FALSE(walk.graph().constant_of(entry.term.return_value).has_value());
    bool saw_load_far = false;
    for (const auto& eff : entry.effects) {
      if (eff.kind == EvalEffect::Kind::Load && eff.size == 4) {
        if (auto va = walk.graph().constant_of(eff.addr); va && *va == opts.stack_top - 0x140) {
          saw_load_far = true;
        }
      }
    }
    EXPECT_FALSE(saw_load_far);
  }

  // 6. Branchless `imul` mux (`ext + bool * ((rsp - 0x10) - ext)`) and `-bool` bitmask mux
  //    (`ext + (((rsp - 0x10) - ext) & (-bool))`) must pass `stack_base_ops_align16_safe` so
  //    `facts.values` narrows the store to `{ext, rsp - 0x10}` and preserves unrelated `[rsp - 0xB0]`.
  {
    // mov dword ptr [rsp-0xB0], 0x31415926
    // mov eax, ecx; and eax, 1               ; rax in {0, 1}
    // lea r8, [rsp-0x10]                     ; stack_base + off
    // mov r9, 0x140020000                    ; external target
    // sub r8, r9                             ; (stack_base + off) - ext
    // imul r8, rax                           ; bool * ((stack_base + off) - ext)
    // add r8, r9                             ; bool ? (rsp - 0x10) : 0x140020000
    // mov dword ptr [r8], 0x55
    // mov eax, dword ptr [rsp-0xB0]          ; must fold to 0x31415926!
    // ret
    const std::vector<uint8_t> text = {
        0xC7, 0x84, 0x24, 0x50, 0xFF, 0xFF, 0xFF, 0x26, 0x59, 0x41, 0x31,  // mov dword [rsp-0xB0], 0x31415926
        0x89, 0xC8,                                                        // mov eax, ecx
        0x83, 0xE0, 0x01,                                                  // and eax, 1
        0x4C, 0x8D, 0x44, 0x24, 0xF0,                                      // lea r8, [rsp-0x10]
        0x49, 0xB9, 0x00, 0x00, 0x02, 0x40, 0x01, 0x00, 0x00, 0x00,        // movabs r9, 0x140020000
        0x4D, 0x29, 0xC8,                                                  // sub r8, r9
        0x4C, 0x0F, 0xAF, 0xC0,                                            // imul r8, rax
        0x4D, 0x01, 0xC8,                                                  // add r8, r9
        0x41, 0xC7, 0x00, 0x55, 0x00, 0x00, 0x00,                          // mov dword [r8], 0x55
        0x8B, 0x84, 0x24, 0x50, 0xFF, 0xFF, 0xFF,                          // mov eax, [rsp-0xB0]
        0xC3,                                                              // ret
    };
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    opts.memory.symbolic_store_invalidates_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    auto rv = walk.graph().constant_of(entry.term.return_value);
    ASSERT_TRUE(rv.has_value());
    EXPECT_EQ(*rv, 0x31415926ULL);
  }

  {
    // Same pattern with `-bool` bitmask mux (`neg rax; and r8, rax`) instead of `imul`.
    const std::vector<uint8_t> text = {
        0xC7, 0x84, 0x24, 0x50, 0xFF, 0xFF, 0xFF, 0x78, 0x56, 0x34, 0x12,  // mov dword [rsp-0xB0], 0x12345678
        0x89, 0xC8,                                                        // mov eax, ecx
        0x83, 0xE0, 0x01,                                                  // and eax, 1
        0x48, 0xF7, 0xD8,                                                  // neg rax -> {0, -1}
        0x4C, 0x8D, 0x44, 0x24, 0xF0,                                      // lea r8, [rsp-0x10]
        0x49, 0xB9, 0x00, 0x00, 0x02, 0x40, 0x01, 0x00, 0x00, 0x00,        // movabs r9, 0x140020000
        0x4D, 0x29, 0xC8,                                                  // sub r8, r9
        0x49, 0x21, 0xC0,                                                  // and r8, rax
        0x4D, 0x01, 0xC8,                                                  // add r8, r9
        0x41, 0xC7, 0x00, 0x55, 0x00, 0x00, 0x00,                          // mov dword [r8], 0x55
        0x8B, 0x84, 0x24, 0x50, 0xFF, 0xFF, 0xFF,                          // mov eax, [rsp-0xB0]
        0xC3,                                                              // ret
    };
    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    opts.memory.symbolic_store_invalidates_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    auto rv = walk.graph().constant_of(entry.term.return_value);
    ASSERT_TRUE(rv.has_value());
    EXPECT_EQ(*rv, 0x12345678ULL);
  }
}

TEST(EvalWalkTest, HashCallStackSeparatesSharedHelperCallsUnderSymbolicRsp) {
  constexpr VA base = 0x140001000ULL;
  constexpr VA va_helper = base + 0x60;

  std::vector<uint8_t> text(0x100, 0xCC);
  size_t p = 0;
  // Make RSP symbolic: rsp -= (rcx & 0x1F) << 3
  const uint8_t sym_rsp[] = {
      0x89, 0xC8,              // mov eax, ecx
      0x83, 0xE0, 0x1F,        // and eax, 0x1F
      0x48, 0xC1, 0xE0, 0x03,  // shl rax, 3
      0x48, 0x29, 0xC4,        // sub rsp, rax
      0x85, 0xD2,              // test edx, edx
      0x74, 0x0B,              // jz +0x0B (site2)
  };
  std::memcpy(text.data() + p, sym_rsp, sizeof(sym_rsp));
  p += sizeof(sym_rsp);

  // site1: call helper; mov eax, 1; ret (11 bytes)
  const size_t call1_at = p;
  text[p++] = 0xE8;
  const int32_t rel1 = static_cast<int32_t>(va_helper - (base + call1_at + 5));
  std::memcpy(text.data() + p, &rel1, 4);
  p += 4;
  const VA ret_site_1 = base + p;
  const uint8_t after1[] = {0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3};
  std::memcpy(text.data() + p, after1, sizeof(after1));
  p += sizeof(after1);

  // site2: call helper; mov eax, 2; ret
  const size_t call2_at = p;
  text[p++] = 0xE8;
  const int32_t rel2 = static_cast<int32_t>(va_helper - (base + call2_at + 5));
  std::memcpy(text.data() + p, &rel2, 4);
  p += 4;
  const VA ret_site_2 = base + p;
  const uint8_t after2[] = {0xB8, 0x02, 0x00, 0x00, 0x00, 0xC3};
  std::memcpy(text.data() + p, after2, sizeof(after2));
  p += sizeof(after2);

  // helper: mov eax, 0x42; ret
  const uint8_t helper[] = {0xB8, 0x42, 0x00, 0x00, 0x00, 0xC3};
  std::memcpy(text.data() + 0x60, helper, sizeof(helper));

  WalkHarness h(build_pe64(text, {}));
  ConcolicOptions opts;
  opts.entry_va = base;
  opts.num_args = 2;
  opts.node_key.hash_call_stack = true;
  EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
  EvalWalk walk(env);
  walk.run();

  std::vector<std::vector<VA>> helper_stacks;
  for (const auto& n : walk.nodes()) {
    if (n.dead) continue;
    if (n.key.is_block_entry() && n.addr == va_helper) {
      helper_stacks.push_back(n.key.base.call_stack);
    }
  }
  std::sort(helper_stacks.begin(), helper_stacks.end());
  ASSERT_EQ(helper_stacks.size(), 2u);
  const std::vector<VA> exp1 = {ret_site_1};
  const std::vector<VA> exp2 = {ret_site_2};
  EXPECT_EQ(helper_stacks[0], exp1);
  EXPECT_EQ(helper_stacks[1], exp2);
}

TEST(EvalWalkTest, LoopHeaderRebuildPreservesInjectedTargetsSelfAndMultiBlock) {
  // Subtest A: self-loop (`hdr -> hdr | exit`) with `recover_site_rsp` + `inject_site_targets`
  // closes cleanly in 1 rebuild, retains the back-edge in `hdr.incoming`, and stabilizes.
  {
    constexpr VA base = 0x140001000ULL;
    constexpr VA va_hdr = base + 0x10;
    constexpr VA va_exit = base + 0x40;

    std::vector<uint8_t> text(0x80, 0xCC);
    // entry: mov r11d, 0; jmp va_hdr
    const std::vector<uint8_t> entry = {0x41, 0xBB, 0x00, 0x00, 0x00, 0x00, 0xEB, 0x08};
    std::memcpy(text.data(), entry.data(), entry.size());
    // hdr: add r11d, 1; jmp r8
    const std::vector<uint8_t> hdr = {0x41, 0x83, 0xC3, 0x01, 0x41, 0xFF, 0xE0};
    std::memcpy(text.data() + 0x10, hdr.data(), hdr.size());
    // exit: mov eax, 42; ret
    const std::vector<uint8_t> texit = {0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3};
    std::memcpy(text.data() + 0x40, texit.data(), texit.size());

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.indirect.finite_domain = false;
    opts.budgets.max_node_splits = 0;
    opts.budgets.max_concrete_loop_iters = 0;
    opts.node_key.hash_call_stack = false;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    auto find_hdr = [&]() -> const WalkNode* {
      for (const auto& n : walk.nodes()) {
        if (!n.dead && n.key.is_block_entry() && n.addr == va_hdr) return &n;
      }
      return nullptr;
    };

    const WalkNode* hdr_node = find_hdr();
    ASSERT_NE(hdr_node, nullptr);
    ASSERT_EQ(hdr_node->term.kind, WalkTerminator::Kind::OpenIndirect);
    ASSERT_TRUE(hdr_node->term.open_site.has_value());
    const uint64_t sid = hdr_node->term.open_site->site_id;

    ASSERT_TRUE(walk.recover_site_rsp(sid, opts.stack_top - 8, /*is_stack_ptr=*/true));
    ASSERT_TRUE(walk.inject_site_targets(sid, {va_hdr, va_exit}, /*keep_open_default=*/true));
    walk.continue_run();

    hdr_node = find_hdr();
    ASSERT_NE(hdr_node, nullptr);
    EXPECT_TRUE(hdr_node->is_loop_header);
    EXPECT_EQ(hdr_node->revisit_count, 1u);
    ASSERT_EQ(hdr_node->term.kind, WalkTerminator::Kind::Switch);
    ASSERT_EQ(hdr_node->term.cases.size(), 2u);
    std::set<VA> case_vas;
    for (const auto& sc : hdr_node->term.cases) {
      case_vas.insert(sc.value);
    }
    EXPECT_TRUE(case_vas.contains(va_hdr));
    EXPECT_TRUE(case_vas.contains(va_exit));
    ASSERT_TRUE(hdr_node->term.open_site.has_value());
    EXPECT_FALSE(hdr_node->term.open_site->has_recovered_state);

    ASSERT_EQ(hdr_node->incoming.size(), 2u);
    bool has_back_edge = false;
    for (const auto& inc : hdr_node->incoming) {
      if (inc.is_back_edge) has_back_edge = true;
    }
    EXPECT_TRUE(has_back_edge);

    const uint32_t emitted_before = walk.nodes_emitted();
    walk.continue_run();
    EXPECT_EQ(walk.nodes_emitted(), emitted_before);
  }

  // Subtest B: multi-block cycle (`H -> B -> C -> H`) where widening `RSP` at `H` shifts `C`'s
  // `WalkNodeKey` (`track_rsp_in_ranges` on `C`), replaying `C`'s injected back-edge target via
  // `rebuild_torn_down_targets_` and converging cleanly.
  {
    constexpr VA base = 0x140001000ULL;
    constexpr VA va_H = base + 0x10;
    constexpr VA va_B = base + 0x20;
    constexpr VA va_C = base + 0x30;
    constexpr VA va_exit = base + 0x50;

    std::vector<uint8_t> text(0x80, 0xCC);
    // entry: mov r11d, 0; jmp va_H
    const std::vector<uint8_t> entry = {0x41, 0xBB, 0x00, 0x00, 0x00, 0x00, 0xEB, 0x08};
    std::memcpy(text.data(), entry.data(), entry.size());
    // H: add r11d, 1; jmp va_B
    const std::vector<uint8_t> blk_H = {0x41, 0x83, 0xC3, 0x01, 0xEB, 0x0A};
    std::memcpy(text.data() + 0x10, blk_H.data(), blk_H.size());
    // B: nop; jmp va_C
    const std::vector<uint8_t> blk_B = {0x90, 0xEB, 0x0D};
    std::memcpy(text.data() + 0x20, blk_B.data(), blk_B.size());
    // C: jmp r8
    const std::vector<uint8_t> blk_C = {0x41, 0xFF, 0xE0};
    std::memcpy(text.data() + 0x30, blk_C.data(), blk_C.size());
    // exit: mov eax, 7; ret
    const std::vector<uint8_t> blk_exit = {0xB8, 0x07, 0x00, 0x00, 0x00, 0xC3};
    std::memcpy(text.data() + 0x50, blk_exit.data(), blk_exit.size());

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.indirect.finite_domain = false;
    opts.budgets.max_node_splits = 0;
    opts.budgets.max_concrete_loop_iters = 0;
    opts.node_key.hash_call_stack = false;
    opts.node_key.track_rsp_in_ranges = {{va_C, va_C + 1}};

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    auto find_block = [&](VA va) -> const WalkNode* {
      for (const auto& n : walk.nodes()) {
        if (!n.dead && n.key.is_block_entry() && n.addr == va) return &n;
      }
      return nullptr;
    };

    const WalkNode* c_before = find_block(va_C);
    ASSERT_NE(c_before, nullptr);
    EXPECT_EQ(c_before->key.base.rsp, opts.stack_top);
    ASSERT_EQ(c_before->term.kind, WalkTerminator::Kind::OpenIndirect);
    ASSERT_TRUE(c_before->term.open_site.has_value());
    const uint64_t sid = c_before->term.open_site->site_id;

    ASSERT_TRUE(walk.recover_site_rsp(sid, opts.stack_top - 8, /*is_stack_ptr=*/true));
    ASSERT_TRUE(walk.inject_site_targets(sid, {va_H, va_exit}, /*keep_open_default=*/true));
    walk.continue_run();

    const WalkNode* h_after = find_block(va_H);
    ASSERT_NE(h_after, nullptr);
    EXPECT_TRUE(h_after->is_loop_header);
    ASSERT_EQ(h_after->incoming.size(), 2u);
    bool h_has_back = false;
    for (const auto& inc : h_after->incoming) {
      if (inc.is_back_edge) h_has_back = true;
    }
    EXPECT_TRUE(h_has_back);

    const WalkNode* c_after = find_block(va_C);
    ASSERT_NE(c_after, nullptr);
    EXPECT_EQ(c_after->key.base.rsp, 0u);  // Key shifted after `H` widened `RSP`.
    ASSERT_EQ(c_after->term.kind, WalkTerminator::Kind::Switch);
    ASSERT_EQ(c_after->term.cases.size(), 2u);
    std::set<VA> case_vas;
    for (const auto& sc : c_after->term.cases) {
      case_vas.insert(sc.value);
    }
    EXPECT_TRUE(case_vas.contains(va_H));
    EXPECT_TRUE(case_vas.contains(va_exit));
    ASSERT_TRUE(c_after->term.open_site.has_value());
    EXPECT_FALSE(c_after->term.open_site->has_recovered_state);

    const uint32_t emitted_before = walk.nodes_emitted();
    walk.continue_run();
    EXPECT_EQ(walk.nodes_emitted(), emitted_before);
  }
}

TEST(EvalWalkTest, RecoverSiteMemSeedsUnknownStackSlotsOnly) {
  constexpr VA base = 0x140001000ULL;
  // mov dword ptr [rsp - 0x10], 0x11223344; jmp r8
  const std::vector<uint8_t> text = {
      0xC7, 0x44, 0x24, 0xF0, 0x44, 0x33, 0x22, 0x11, 0x41, 0xFF, 0xE0,
  };

  WalkHarness h(build_pe64(text, {}));
  ConcolicOptions opts;
  opts.entry_va = base;
  opts.num_args = 3;
  opts.fresh_stack = true;
  opts.indirect.finite_domain = false;

  EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
  EvalWalk walk(env);
  walk.run();

  const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
  ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::OpenIndirect);
  ASSERT_TRUE(entry.term.open_site.has_value());
  const uint64_t sid = entry.term.open_site->site_id;
  EXPECT_FALSE(entry.term.open_site->has_recovered_state);

  // Reject non-stack VAs, empty payloads, and VA overflow.
  EXPECT_FALSE(walk.recover_site_mem(sid, 0x140002000ULL, {0xAA, 0xBB}));
  EXPECT_FALSE(walk.recover_site_mem(sid, opts.stack_top - 0x20, {}));
  EXPECT_FALSE(walk.recover_site_mem(sid, UINT64_MAX, {0x01, 0x02}));
  EXPECT_FALSE(entry.term.open_site->has_recovered_state);

  // Writing strictly over already-concrete local stack bytes must be a no-op returning false.
  EXPECT_FALSE(walk.recover_site_mem(sid, opts.stack_top - 0x10, {0xFF, 0xEE, 0xDD, 0xCC}));
  EXPECT_EQ(entry.term.open_site->state_snapshot.read_known_mem(opts.stack_top - 0x10, 4), 0x11223344ULL);
  EXPECT_FALSE(entry.term.open_site->has_recovered_state);

  // Partial overlap: fills only unknown bytes (`-0x12`, `-0x11`) while preserving concrete `-0x10..-0x0D`.
  EXPECT_TRUE(walk.recover_site_mem(sid, opts.stack_top - 0x12, {0xAA, 0xBB, 0x99, 0x88}));
  EXPECT_TRUE(entry.term.open_site->has_recovered_state);
  EXPECT_EQ(entry.term.open_site->state_snapshot.read_known_mem(opts.stack_top - 0x12, 1), 0xAAULL);
  EXPECT_EQ(entry.term.open_site->state_snapshot.read_known_mem(opts.stack_top - 0x11, 1), 0xBBULL);
  EXPECT_EQ(entry.term.open_site->state_snapshot.read_known_mem(opts.stack_top - 0x10, 4), 0x11223344ULL);

  // Unknown 8-byte stack slot seeds all 8 bytes.
  EXPECT_TRUE(walk.recover_site_mem(sid, opts.stack_top - 0x20, {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08}));
  EXPECT_EQ(entry.term.open_site->state_snapshot.read_known_mem(opts.stack_top - 0x20, 8), 0x0807060504030201ULL);

  // Full 8-byte overwrite of a tracked `mem_stack_ptr` clears provenance without setting `sym_stack_ptr_spilled`.
  WalkNode* mut_entry = walk.find_site_node(sid);
  ASSERT_NE(mut_entry, nullptr);
  const VA full_slot = opts.stack_top - 0x30;
  const VA partial_slot = opts.stack_top - 0x40;
  mut_entry->term.open_site->meta_snapshot.mem_stack_ptr[full_slot] = 8;
  mut_entry->term.open_site->meta_snapshot.mem_stack_ptr[partial_slot] = 8;
  mut_entry->term.open_site->meta_snapshot.sym_stack_ptr_spilled = false;

  EXPECT_TRUE(walk.recover_site_mem(sid, full_slot, {1, 2, 3, 4, 5, 6, 7, 8}));
  EXPECT_FALSE(mut_entry->term.open_site->meta_snapshot.mem_stack_ptr.contains(full_slot));
  EXPECT_FALSE(mut_entry->term.open_site->meta_snapshot.sym_stack_ptr_spilled);

  // Partial 4-byte overwrite of an 8-byte `mem_stack_ptr` must set `sym_stack_ptr_spilled = true`.
  EXPECT_TRUE(walk.recover_site_mem(sid, partial_slot, {0x78, 0x56, 0x34, 0x12}));
  EXPECT_FALSE(mut_entry->term.open_site->meta_snapshot.mem_stack_ptr.contains(partial_slot));
  EXPECT_TRUE(mut_entry->term.open_site->meta_snapshot.sym_stack_ptr_spilled);
}

TEST(EvalWalkTest, CustomKeyFnReceivesFromVa) {
  constexpr VA base = 0x140001000ULL;
  constexpr VA va_arm0 = base + 0x08;
  constexpr VA va_arm1 = base + 0x20;
  constexpr VA va_join = base + 0x40;

  std::vector<uint8_t> text(0x60, 0xCC);
  // entry (+0x00): test ecx, ecx; jz va_arm1
  const std::vector<uint8_t> entry = {0x85, 0xC9, 0x0F, 0x84, 0x18, 0x00, 0x00, 0x00};
  std::memcpy(text.data(), entry.data(), entry.size());
  // arm0 (+0x08): jmp va_join
  const std::vector<uint8_t> arm0 = {0xE9, 0x33, 0x00, 0x00, 0x00};
  std::memcpy(text.data() + 0x08, arm0.data(), arm0.size());
  // arm1 (+0x20): nop; jmp va_join
  const std::vector<uint8_t> arm1 = {0x90, 0xE9, 0x1A, 0x00, 0x00, 0x00};
  std::memcpy(text.data() + 0x20, arm1.data(), arm1.size());
  // join (+0x40): mov eax, 1; ret
  const std::vector<uint8_t> join = {0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3};
  std::memcpy(text.data() + 0x40, join.data(), join.size());

  WalkHarness h(build_pe64(text, {}));
  std::set<std::pair<VA, VA>> seen_edges;
  ConcolicOptions opts;
  opts.entry_va = base;
  opts.num_args = 1;
  opts.node_key.custom_key_fn = [&](const ConcolicStateView& view, VA next_addr, uint64_t h_in) -> uint64_t {
    EXPECT_EQ(view.pc(), next_addr);
    seen_edges.emplace(view.from_va(), next_addr);
    return h_in;
  };

  EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
  EvalWalk walk(env);
  walk.run();

  EXPECT_TRUE(seen_edges.contains({0ULL, base}));
  EXPECT_TRUE(seen_edges.contains({base, va_arm0}));
  EXPECT_TRUE(seen_edges.contains({base, va_arm1}));
  EXPECT_TRUE(seen_edges.contains({va_arm0, va_join}));
  EXPECT_TRUE(seen_edges.contains({va_arm1, va_join}));
}

TEST(EvalWalkTest, SharedLoopBodyReentryAcrossExternalCallPreservesEarlierLoopAndCall) {
  // Subtest A: Re-entry from a post-loop external call into a shared `split_id == 1`
  // indirect-transfer loop-body node (`va_B_s1`) must split to `split_id == 2` rather than
  // merging into `va_B_s1`, severing Loop #1's backedge, and deleting the intervening external call.
  {
    constexpr VA base = 0x140001000ULL;
    constexpr VA va_pre = base + 0x20;
    constexpr VA va_H = base + 0x40;
    constexpr VA va_A = base + 0x50;
    constexpr VA va_B = base + 0x60;
    constexpr VA va_ext = base + 0x80;
    constexpr VA va_done = base + 0xB0;
    constexpr VA va_api = base + 0x100;

    std::vector<uint8_t> text(0x140, 0xCC);
    auto put_movabs = [&](size_t at, uint8_t rex, uint8_t op, VA imm) -> size_t {
      text[at] = rex;
      text[at + 1] = op;
      std::memcpy(text.data() + at + 2, &imm, 8);
      return at + 10;
    };
    auto put_jmp32 = [&](size_t at, VA dst) -> size_t {
      text[at] = 0xE9;
      int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
      std::memcpy(text.data() + at + 1, &rel, 4);
      return at + 5;
    };
    auto put_call32 = [&](size_t at, VA dst) -> size_t {
      text[at] = 0xE8;
      int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
      std::memcpy(text.data() + at + 1, &rel, 4);
      return at + 5;
    };

    // entry (+0x00): mov r10d, 1; movabs r14, va_pre; jmp va_B
    // Populates `va_B(split_id=0)` so Loop #1's body occupies `va_B(split_id=1)`.
    {
      size_t p = 0x00;
      const uint8_t mov_r10_1[] = {0x41, 0xBA, 0x01, 0x00, 0x00, 0x00};
      std::memcpy(text.data() + p, mov_r10_1, sizeof(mov_r10_1));
      p += sizeof(mov_r10_1);
      p = put_movabs(p, 0x49, 0xBE, va_pre);
      put_jmp32(p, va_B);
    }

    // pre (+0x20): mov r10d, 0; movabs r14, va_H; jmp va_H
    {
      size_t p = 0x20;
      const uint8_t mov_r10_0[] = {0x41, 0xBA, 0x00, 0x00, 0x00, 0x00};
      std::memcpy(text.data() + p, mov_r10_0, sizeof(mov_r10_0));
      p += sizeof(mov_r10_0);
      p = put_movabs(p, 0x49, 0xBE, va_H);
      put_jmp32(p, va_H);
    }

    // H (+0x40, Loop #1 header): test r10d, r10d; jnz va_ext; jmp va_A
    // On iter 0 (`r10d == 0`), only `va_A` is live; once `va_B_s1 -> va_H` widens `r10d`, `va_ext` becomes live.
    {
      size_t p = 0x40;
      const uint8_t test_r10[] = {0x45, 0x85, 0xD2};
      std::memcpy(text.data() + p, test_r10, sizeof(test_r10));
      p += sizeof(test_r10);
      text[p] = 0x0F;
      text[p + 1] = 0x85;
      int32_t rel_ext = static_cast<int32_t>(va_ext - (base + p + 6));
      std::memcpy(text.data() + p + 2, &rel_ext, 4);
      p += 6;
      put_jmp32(p, va_A);
    }

    // A (+0x50): add r10d, ecx; jmp va_B (plain direct-jump block; symbolizes `r10d` via arg0 `ecx`)
    {
      size_t p = 0x50;
      const uint8_t add_r10_ecx[] = {0x41, 0x01, 0xCA};
      std::memcpy(text.data() + p, add_r10_ecx, sizeof(add_r10_ecx));
      p += sizeof(add_r10_ecx);
      put_jmp32(p, va_B);
    }

    // B (+0x60, shared indirect-xfer loop body):
    //   mov eax, r10d; xor eax, r10d; add rax, r14; jmp rax
    // Records `r10d` in `cf_deps.regs` while resolving to `r14` whenever `r14` is concrete.
    {
      const uint8_t blk_B[] = {
          0x44, 0x89, 0xD0,  // mov eax, r10d
          0x44, 0x31, 0xD0,  // xor eax, r10d
          0x4C, 0x01, 0xF0,  // add rax, r14
          0xFF, 0xE0,        // jmp rax
      };
      std::memcpy(text.data() + 0x60, blk_B, sizeof(blk_B));
    }

    // ext (+0x80): call va_api; mov r10d, 0; movabs r14, va_done; jmp r8
    {
      size_t p = 0x80;
      p = put_call32(p, va_api);
      const uint8_t mov_r10_0[] = {0x41, 0xBA, 0x00, 0x00, 0x00, 0x00};
      std::memcpy(text.data() + p, mov_r10_0, sizeof(mov_r10_0));
      p += sizeof(mov_r10_0);
      p = put_movabs(p, 0x49, 0xBE, va_done);
      text[p] = 0x41;
      text[p + 1] = 0xFF;
      text[p + 2] = 0xE0;  // jmp r8 (open site)
    }

    // done (+0xB0): mov eax, 0x77; ret
    {
      const uint8_t done[] = {0xB8, 0x77, 0x00, 0x00, 0x00, 0xC3};
      std::memcpy(text.data() + 0xB0, done, sizeof(done));
    }

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.indirect.finite_domain = false;
    opts.budgets.max_node_splits = 8;
    opts.budgets.max_concrete_loop_iters = 0;
    opts.node_key.hash_call_stack = false;
    CallEffect ce;
    ce.symbol_name = "RtlWriteRegistryValue";
    ce.arity = 0;
    opts.call_boundary.callee_effects[va_api] = ce;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    // Before resume: Loop #1 is closed with `va_B_s1` -> `va_H`, `RtlWriteRegistryValue` is live,
    // and the post-call open indirect site is waiting for its target.
    uint64_t post_call_sid = 0;
    bool saw_b_s1_before = false;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      if (n.key.is_block_entry() && n.addr == va_B && n.key.base.split_id == 1) saw_b_s1_before = true;
      if (n.term.kind == WalkTerminator::Kind::OpenIndirect && n.term.open_site) {
        post_call_sid = n.term.open_site->site_id;
      }
    }
    ASSERT_TRUE(saw_b_s1_before);
    ASSERT_NE(post_call_sid, 0u);

    // Resume by routing the post-call site back into the shared loop body `va_A` -> `va_B`.
    ASSERT_TRUE(walk.inject_site_targets(post_call_sid, {va_A}, /*keep_open_default=*/false));
    walk.continue_run();

    const WalkNode* hdr_node = nullptr;
    const WalkNode* ext_call_node = nullptr;
    const WalkNode* done_node = nullptr;
    std::set<uint32_t> live_b_splits;
    std::set<uint32_t> live_a_splits;
    int open_sites_after = 0;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      if (n.key.is_block_entry() && n.addr == va_H) hdr_node = &n;
      if (n.call && n.call->symbol == "RtlWriteRegistryValue") ext_call_node = &n;
      if (n.key.is_block_entry() && n.addr == va_done) done_node = &n;
      if (n.key.is_block_entry() && n.addr == va_B) live_b_splits.insert(n.key.base.split_id);
      if (n.key.is_block_entry() && n.addr == va_A) live_a_splits.insert(n.key.base.split_id);
      if (n.term.kind == WalkTerminator::Kind::OpenIndirect) ++open_sites_after;
    }

    ASSERT_NE(hdr_node, nullptr);
    EXPECT_TRUE(hdr_node->is_loop_header);
    bool hdr_has_back_edge = false;
    for (const auto& inc : hdr_node->incoming) {
      if (inc.is_back_edge) hdr_has_back_edge = true;
    }
    EXPECT_TRUE(hdr_has_back_edge);
    ASSERT_NE(ext_call_node, nullptr) << "Intervening RtlWriteRegistryValue call was deleted";
    ASSERT_NE(done_node, nullptr) << "Downstream continuation after shared loop re-entry was lost";
    EXPECT_EQ(done_node->term.kind, WalkTerminator::Kind::Return);
    EXPECT_EQ(open_sites_after, 0);
    EXPECT_GE(live_a_splits.size(), 2u);
    EXPECT_GE(live_b_splits.size(), 3u);
  }

  // Subtest B: Even when the re-entered loop body (`va_A`) is a plain direct-jump block with
  // NO indirect transfer and NO differing code-pointer GPRs (target stored on the local stack),
  // `is_post_loop_external_reentry` must split `va_A` so Loop #1 and its external call survive.
  {
    constexpr VA base = 0x140001000ULL;
    constexpr VA va_H = base + 0x20;
    constexpr VA va_A = base + 0x40;
    constexpr VA va_B = base + 0x60;
    constexpr VA va_ext = base + 0x80;
    constexpr VA va_done = base + 0xC0;
    constexpr VA va_api = base + 0x100;

    std::vector<uint8_t> text(0x140, 0xCC);
    auto put_jmp32 = [&](size_t at, VA dst) -> size_t {
      text[at] = 0xE9;
      int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
      std::memcpy(text.data() + at + 1, &rel, 4);
      return at + 5;
    };
    auto put_call32 = [&](size_t at, VA dst) -> size_t {
      text[at] = 0xE8;
      int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
      std::memcpy(text.data() + at + 1, &rel, 4);
      return at + 5;
    };

    // entry (+0x00): mov r10d, 0; movabs rax, va_H; mov [rsp - 0x20], rax; xor eax, eax; jmp va_H
    {
      size_t p = 0x00;
      const uint8_t mov_r10_0[] = {0x41, 0xBA, 0x00, 0x00, 0x00, 0x00};
      std::memcpy(text.data() + p, mov_r10_0, sizeof(mov_r10_0));
      p += sizeof(mov_r10_0);
      text[p] = 0x48;
      text[p + 1] = 0xB8;
      std::memcpy(text.data() + p + 2, &va_H, 8);
      p += 10;
      const uint8_t store_and_clear[] = {0x48, 0x89, 0x44, 0x24, 0xE0, 0x31, 0xC0};
      std::memcpy(text.data() + p, store_and_clear, sizeof(store_and_clear));
      p += sizeof(store_and_clear);
      put_jmp32(p, va_H);
    }

    // H (+0x20): test r10d, r10d; jnz va_ext; jmp va_A
    {
      size_t p = 0x20;
      const uint8_t test_r10[] = {0x45, 0x85, 0xD2};
      std::memcpy(text.data() + p, test_r10, sizeof(test_r10));
      p += sizeof(test_r10);
      text[p] = 0x0F;
      text[p + 1] = 0x85;
      int32_t rel_ext = static_cast<int32_t>(va_ext - (base + p + 6));
      std::memcpy(text.data() + p + 2, &rel_ext, 4);
      p += 6;
      put_jmp32(p, va_A);
    }

    // A (+0x40, plain direct-jump interior block): add r10d, ecx; jmp va_B
    {
      size_t p = 0x40;
      const uint8_t add_r10_ecx[] = {0x41, 0x01, 0xCA};
      std::memcpy(text.data() + p, add_r10_ecx, sizeof(add_r10_ecx));
      p += sizeof(add_r10_ecx);
      put_jmp32(p, va_B);
    }

    // B (+0x60): jmp qword ptr [rsp - 0x20]
    {
      const uint8_t jmp_stk[] = {0xFF, 0x64, 0x24, 0xE0};
      std::memcpy(text.data() + 0x60, jmp_stk, sizeof(jmp_stk));
    }

    // ext (+0x80): call va_api; movabs rax, va_done; mov [rsp - 0x20], rax; xor eax, eax; jmp r8
    {
      size_t p = 0x80;
      p = put_call32(p, va_api);
      text[p] = 0x48;
      text[p + 1] = 0xB8;
      std::memcpy(text.data() + p + 2, &va_done, 8);
      p += 10;
      const uint8_t store_and_jmp[] = {0x48, 0x89, 0x44, 0x24, 0xE0, 0x31, 0xC0, 0x41, 0xFF, 0xE0};
      std::memcpy(text.data() + p, store_and_jmp, sizeof(store_and_jmp));
    }

    // done (+0xC0): mov eax, 0x99; ret
    {
      const uint8_t done[] = {0xB8, 0x99, 0x00, 0x00, 0x00, 0xC3};
      std::memcpy(text.data() + 0xC0, done, sizeof(done));
    }

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.fresh_stack = true;
    opts.indirect.finite_domain = false;
    opts.budgets.max_node_splits = 8;
    opts.budgets.max_concrete_loop_iters = 0;
    opts.node_key.hash_call_stack = false;
    CallEffect ce;
    ce.symbol_name = "RtlWriteRegistryValue";
    ce.arity = 0;
    opts.call_boundary.callee_effects[va_api] = ce;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    uint64_t post_call_sid = 0;
    for (const auto& n : walk.nodes()) {
      if (!n.dead && n.term.kind == WalkTerminator::Kind::OpenIndirect && n.term.open_site) {
        post_call_sid = n.term.open_site->site_id;
      }
    }
    ASSERT_NE(post_call_sid, 0u);

    ASSERT_TRUE(walk.inject_site_targets(post_call_sid, {va_A}, /*keep_open_default=*/false));
    walk.continue_run();

    const WalkNode* hdr_node = nullptr;
    const WalkNode* ext_call_node = nullptr;
    const WalkNode* done_node = nullptr;
    std::set<uint32_t> live_a_splits;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      if (n.key.is_block_entry() && n.addr == va_H) hdr_node = &n;
      if (n.call && n.call->symbol == "RtlWriteRegistryValue") ext_call_node = &n;
      if (n.key.is_block_entry() && n.addr == va_done) done_node = &n;
      if (n.key.is_block_entry() && n.addr == va_A) live_a_splits.insert(n.key.base.split_id);
    }

    ASSERT_NE(hdr_node, nullptr);
    EXPECT_TRUE(hdr_node->is_loop_header);
    ASSERT_NE(ext_call_node, nullptr);
    ASSERT_NE(done_node, nullptr);
    EXPECT_EQ(done_node->term.kind, WalkTerminator::Kind::Return);
    EXPECT_EQ(live_a_splits.size(), 2u);
  }

  // Subtest C: Even without an intervening external call and with `finite_domain = true`, a shorter
  // exit arm (`from_depth < cand.topo_depth`) re-entering an indirect-transfer interior loop node
  // (`va_B`) with a different code-pointer register must split `va_B` rather than merging into it.
  {
    constexpr VA base = 0x140001000ULL;
    constexpr VA va_H = base + 0x20;
    constexpr VA va_P1 = base + 0x40;
    constexpr VA va_P2 = base + 0x50;
    constexpr VA va_P3 = base + 0x60;
    constexpr VA va_B = base + 0x70;
    constexpr VA va_ext = base + 0x80;
    constexpr VA va_done = base + 0xA0;

    std::vector<uint8_t> text(0xC0, 0xCC);
    auto put_movabs = [&](size_t at, uint8_t rex, uint8_t op, VA imm) -> size_t {
      text[at] = rex;
      text[at + 1] = op;
      std::memcpy(text.data() + at + 2, &imm, 8);
      return at + 10;
    };
    auto put_jmp32 = [&](size_t at, VA dst) -> size_t {
      text[at] = 0xE9;
      int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
      std::memcpy(text.data() + at + 1, &rel, 4);
      return at + 5;
    };

    // entry (+0x00): mov r10d, 0; movabs r14, va_H; jmp va_H
    {
      size_t p = 0x00;
      const uint8_t mov_r10_0[] = {0x41, 0xBA, 0x00, 0x00, 0x00, 0x00};
      std::memcpy(text.data() + p, mov_r10_0, sizeof(mov_r10_0));
      p += sizeof(mov_r10_0);
      p = put_movabs(p, 0x49, 0xBE, va_H);
      put_jmp32(p, va_H);
    }
    // H (+0x20): test r10d, r10d; jnz va_ext; jmp va_P1
    {
      size_t p = 0x20;
      const uint8_t test_r10[] = {0x45, 0x85, 0xD2};
      std::memcpy(text.data() + p, test_r10, sizeof(test_r10));
      p += sizeof(test_r10);
      text[p] = 0x0F;
      text[p + 1] = 0x85;
      int32_t rel_ext = static_cast<int32_t>(va_ext - (base + p + 6));
      std::memcpy(text.data() + p + 2, &rel_ext, 4);
      p += 6;
      put_jmp32(p, va_P1);
    }
    // P1 (+0x40) -> P2 (+0x50) -> P3 (+0x60) -> B (+0x70): ensures `va_B.topo_depth > va_ext.topo_depth`.
    {
      const uint8_t add_r10_ecx[] = {0x41, 0x01, 0xCA};
      std::memcpy(text.data() + 0x40, add_r10_ecx, sizeof(add_r10_ecx));
      put_jmp32(0x40 + sizeof(add_r10_ecx), va_P2);
      text[0x50] = 0x90;
      put_jmp32(0x51, va_P3);
      text[0x60] = 0x90;
      put_jmp32(0x61, va_B);
    }
    // B (+0x70): jmp r14
    {
      const uint8_t jmp_r14[] = {0x41, 0xFF, 0xE6};
      std::memcpy(text.data() + 0x70, jmp_r14, sizeof(jmp_r14));
    }
    // ext (+0x80): movabs r14, va_done; jmp va_B
    {
      size_t p = put_movabs(0x80, 0x49, 0xBE, va_done);
      put_jmp32(p, va_B);
    }
    // done (+0xA0): mov eax, 0x55; ret
    {
      const uint8_t done[] = {0xB8, 0x55, 0x00, 0x00, 0x00, 0xC3};
      std::memcpy(text.data() + 0xA0, done, sizeof(done));
    }

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.indirect.finite_domain = true;
    opts.indirect.max_rounds = 4;
    opts.budgets.max_node_splits = 8;
    opts.budgets.max_concrete_loop_iters = 0;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode* hdr_node = nullptr;
    const WalkNode* done_node = nullptr;
    std::set<uint32_t> live_b_splits;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      if (n.key.is_block_entry() && n.addr == va_H) hdr_node = &n;
      if (n.key.is_block_entry() && n.addr == va_done) done_node = &n;
      if (n.key.is_block_entry() && n.addr == va_B) live_b_splits.insert(n.key.base.split_id);
    }
    ASSERT_NE(hdr_node, nullptr);
    EXPECT_TRUE(hdr_node->is_loop_header);
    ASSERT_NE(done_node, nullptr);
    EXPECT_EQ(done_node->term.kind, WalkTerminator::Kind::Return);
    EXPECT_EQ(live_b_splits.size(), 2u);
  }
}

TEST(EvalWalkTest, AgreesOnDepsSplitGtZeroAndOwnLoopHeaderReattach) {
  // Subtest A: With `vpc_expr` enabled, an already-evaluated `split_id == 1` dispatcher block with
  // symbolic `cf_deps` and widened/different `code_ptr_regs` must NOT merge a fresh concrete entry.
  {
    constexpr VA base = 0x140001000ULL;
    constexpr VA va_disp = base + 0x30;
    constexpr VA va_mid = base + 0x50;
    constexpr VA va_arm_a = base + 0x70;
    constexpr VA va_arm_b = base + 0x90;
    constexpr VA va_done1 = base + 0xB0;
    constexpr VA va_done2 = base + 0xC0;

    std::vector<uint8_t> text(0x100, 0xCC);
    auto put_movabs = [&](size_t at, uint8_t rex, uint8_t op, VA imm) -> size_t {
      text[at] = rex;
      text[at + 1] = op;
      std::memcpy(text.data() + at + 2, &imm, 8);
      return at + 10;
    };
    auto put_jmp32 = [&](size_t at, VA dst) -> size_t {
      text[at] = 0xE9;
      int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
      std::memcpy(text.data() + at + 1, &rel, 4);
      return at + 5;
    };

    // entry (+0x00): test ecx, ecx; jz va_arm_a; mov r10d, 1; movabs r14, va_mid; jmp va_disp
    {
      size_t p = 0x00;
      text[p++] = 0x85;
      text[p++] = 0xC9;
      text[p++] = 0x0F;
      text[p++] = 0x84;
      int32_t rel_a = static_cast<int32_t>(va_arm_a - (base + p + 4));
      std::memcpy(text.data() + p, &rel_a, 4);
      p += 4;
      const uint8_t mov_r10[] = {0x41, 0xBA, 0x01, 0x00, 0x00, 0x00};
      std::memcpy(text.data() + p, mov_r10, sizeof(mov_r10));
      p += sizeof(mov_r10);
      p = put_movabs(p, 0x49, 0xBE, va_mid);
      put_jmp32(p, va_disp);
    }

    // disp (+0x30, in dispatcher_ranges): mov eax, r10d; xor eax, r10d; add rax, r14; jmp rax
    {
      const uint8_t disp[] = {
          0x44, 0x89, 0xD0, 0x44, 0x31, 0xD0, 0x4C, 0x01, 0xF0, 0xFF, 0xE0,
      };
      std::memcpy(text.data() + 0x30, disp, sizeof(disp));
    }

    // mid (+0x50): mov r10d, edx; movabs r14, va_done1; jmp va_disp
    // Enters `va_disp(s1)` with symbolic `r10d` (`edx` = arg1) and `r14 = va_done1`.
    {
      size_t p = 0x50;
      const uint8_t mov_r10_edx[] = {0x41, 0x89, 0xD2};
      std::memcpy(text.data() + p, mov_r10_edx, sizeof(mov_r10_edx));
      p += sizeof(mov_r10_edx);
      p = put_movabs(p, 0x49, 0xBE, va_done1);
      put_jmp32(p, va_disp);
    }

    // arm_a (+0x70): nop; jmp va_arm_b (depth > mid so `va_disp(s1)` is evaluated first)
    {
      text[0x70] = 0x90;
      put_jmp32(0x71, va_arm_b);
    }

    // arm_b (+0x90): mov r10d, 7; movabs r14, va_done2; jmp va_disp
    // Concrete `r10d = 7` and `r14 = va_done2` must split to `va_disp(s2)`, NOT merge into `va_disp(s1)`.
    {
      size_t p = 0x90;
      const uint8_t mov_r10_7[] = {0x41, 0xBA, 0x07, 0x00, 0x00, 0x00};
      std::memcpy(text.data() + p, mov_r10_7, sizeof(mov_r10_7));
      p += sizeof(mov_r10_7);
      p = put_movabs(p, 0x49, 0xBE, va_done2);
      put_jmp32(p, va_disp);
    }

    // done1 (+0xB0): mov eax, 11; ret
    {
      const uint8_t d1[] = {0xB8, 0x0B, 0x00, 0x00, 0x00, 0xC3};
      std::memcpy(text.data() + 0xB0, d1, sizeof(d1));
    }
    // done2 (+0xC0): mov eax, 22; ret
    {
      const uint8_t d2[] = {0xB8, 0x16, 0x00, 0x00, 0x00, 0xC3};
      std::memcpy(text.data() + 0xC0, d2, sizeof(d2));
    }

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    opts.node_key.vpc_expr = StateExpr::make_reg("RBX");
    opts.node_key.dispatcher_ranges = {{va_disp, va_disp + 1}};
    opts.indirect.finite_domain = false;
    opts.budgets.max_node_splits = 8;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    std::set<uint32_t> disp_splits;
    bool saw_done1 = false;
    bool saw_done2 = false;
    int open_sites = 0;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      if (n.key.is_block_entry() && n.addr == va_disp) disp_splits.insert(n.key.base.split_id);
      if (n.key.is_block_entry() && n.addr == va_done1) saw_done1 = true;
      if (n.key.is_block_entry() && n.addr == va_done2) saw_done2 = true;
      if (n.term.kind == WalkTerminator::Kind::OpenIndirect) ++open_sites;
    }
    EXPECT_EQ(disp_splits.size(), 3u);
    EXPECT_TRUE(saw_done1);
    EXPECT_TRUE(saw_done2);
    EXPECT_EQ(open_sites, 0);
  }

  // Subtest B: With `max_node_splits = 8`, both (1) a re-evaluating Switch `case_transfer_node`
  // back-edge (via `deferred_dropped_succs_`) and (2) a newly discovered second loop arm setting
  // a concrete non-code-pointer register (`r10d = 1`) against the header's symbolic `r10d` must
  // converge into their own loop header `va_H(s0)` rather than splitting `va_H` to `split_id = 1`.
  {
    constexpr VA base = 0x140001000ULL;
    constexpr VA va_H = base + 0x20;
    constexpr VA va_body1 = base + 0x40;
    constexpr VA va_body2 = base + 0x60;
    constexpr VA va_exit = base + 0x80;

    std::vector<uint8_t> text(0xA0, 0xCC);
    auto put_jmp32 = [&](size_t at, VA dst) -> size_t {
      text[at] = 0xE9;
      int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
      std::memcpy(text.data() + at + 1, &rel, 4);
      return at + 5;
    };

    // entry (+0x00): xor eax, eax; mov r10d, ecx; movabs r14, va_body1; jmp va_H
    // `r10d` starts symbolic (`ecx` = arg0), `rax` is 0, and `r14` holds the loop-invariant body VA.
    {
      size_t p = 0x00;
      const uint8_t init[] = {0x31, 0xC0, 0x41, 0x89, 0xCA};
      std::memcpy(text.data() + p, init, sizeof(init));
      p += sizeof(init);
      text[p] = 0x49;
      text[p + 1] = 0xBE;
      std::memcpy(text.data() + p + 2, &va_body1, 8);
      p += 10;
      put_jmp32(p, va_H);
    }

    // H (+0x20, indirect xfer): mov eax, r10d; xor eax, r10d; add rax, r14; jmp rax
    {
      const uint8_t hdr[] = {0x44, 0x89, 0xD0, 0x44, 0x31, 0xD0, 0x4C, 0x01, 0xF0, 0xFF, 0xE0};
      std::memcpy(text.data() + 0x20, hdr, sizeof(hdr));
    }

    // body1 (+0x40): xor eax, eax; add edx, 1; jmp r8 (open site -> Switch via `case_transfer_node`)
    {
      const uint8_t b1[] = {0x31, 0xC0, 0x83, 0xC2, 0x01, 0x41, 0xFF, 0xE0};
      std::memcpy(text.data() + 0x40, b1, sizeof(b1));
    }

    // body2 (+0x60): xor eax, eax; mov r10d, 1; add edx, 2; jmp va_H
    // Concrete `r10d = 1` vs `va_H(s0)`'s symbolic `r10d` causes `agrees_on_full_concrete_state == false`,
    // directly exercising `is_compatible_loop_header_backedge` under `max_node_splits = 8`.
    {
      const uint8_t b2[] = {0x31, 0xC0, 0x41, 0xBA, 0x01, 0x00, 0x00, 0x00, 0x83, 0xC2, 0x02};
      std::memcpy(text.data() + 0x60, b2, sizeof(b2));
      put_jmp32(0x60 + sizeof(b2), va_H);
    }

    // exit (+0x80): mov eax, edx; ret
    {
      const uint8_t ex[] = {0x89, 0xD0, 0xC3};
      std::memcpy(text.data() + 0x80, ex, sizeof(ex));
    }

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.indirect.finite_domain = true;
    opts.indirect.max_rounds = 4;
    opts.budgets.max_node_splits = 8;
    opts.budgets.max_concrete_loop_iters = 0;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    auto find_body1_sid = [&]() -> uint64_t {
      for (const auto& n : walk.nodes()) {
        if (!n.dead && n.key.is_block_entry() && n.addr == va_body1 && n.term.open_site) {
          return n.term.open_site->site_id;
        }
      }
      return 0;
    };

    // Round 1: close `va_H(s0)` via `va_body1`'s Switch `case_transfer_node` (`{va_H, va_exit}`).
    const uint64_t sid1 = find_body1_sid();
    ASSERT_NE(sid1, 0u);
    ASSERT_TRUE(walk.inject_site_targets(sid1, {va_H, va_exit}, /*keep_open_default=*/true));
    walk.continue_run();

    // Round 2: unlock `va_body2` (`mov r10d, 1; jmp va_H`), which arrives at `va_H(s0)` with
    // concrete `r10d = 1` against `va_H(s0)`'s symbolic `r10d` AND forces `va_body1`'s Switch
    // `case_transfer_node` to re-attach via `deferred_dropped_succs_`.
    const uint64_t sid2 = find_body1_sid();
    ASSERT_NE(sid2, 0u);
    ASSERT_TRUE(walk.inject_site_targets(sid2, {va_body2}, /*keep_open_default=*/true));
    walk.continue_run();

    const WalkNode* hdr_node = nullptr;
    int live_hdrs = 0;
    bool saw_body2 = false;
    bool saw_exit = false;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      if (n.key.is_block_entry() && n.addr == va_H) {
        ++live_hdrs;
        hdr_node = &n;
      }
      if (n.key.is_block_entry() && n.addr == va_body2) saw_body2 = true;
      if (n.key.is_block_entry() && n.addr == va_exit) saw_exit = true;
    }
    ASSERT_NE(hdr_node, nullptr);
    EXPECT_EQ(live_hdrs, 1);
    EXPECT_EQ(hdr_node->key.base.split_id, 0u);
    EXPECT_TRUE(hdr_node->is_loop_header);
    EXPECT_TRUE(saw_body2);
    EXPECT_TRUE(saw_exit);
    int back_edges = 0;
    for (const auto& inc : hdr_node->incoming) {
      if (inc.is_back_edge) ++back_edges;
    }
    EXPECT_GE(back_edges, 2);
  }

  // Subtest C: In-loop external call (`QueryPerformanceCounter`) + Switch `case_transfer_node`
  // back-edge setting concrete `ebx = 1` (and second arm setting `ebx = 2`) against widened
  // `va_H(s0)` under `max_node_splits = 8`: `is_post_call_divergent_reentry` must exempt
  // synthetic-child `deferred_dropped_succs_` so `C_new` re-attaches cleanly to `va_H(s0)`.
  {
    constexpr VA base = 0x140001000ULL;
    constexpr VA va_H = base + 0x20;
    constexpr VA va_call = base + 0x40;
    constexpr VA va_body1 = base + 0x60;
    constexpr VA va_body2 = base + 0x80;
    constexpr VA va_exit = base + 0xA0;
    constexpr VA va_api = base + 0x100;

    std::vector<uint8_t> text(0x140, 0xCC);
    auto put_jmp32 = [&](size_t at, VA dst) -> size_t {
      text[at] = 0xE9;
      int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
      std::memcpy(text.data() + at + 1, &rel, 4);
      return at + 5;
    };
    auto put_call32 = [&](size_t at, VA dst) -> size_t {
      text[at] = 0xE8;
      int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
      std::memcpy(text.data() + at + 1, &rel, 4);
      return at + 5;
    };

    // entry (+0x00): xor eax, eax; mov ebx, ecx; mov ebp, 0x1000; mov r15, r8; movabs r14, va_call; jmp va_H
    // Uses callee-saved `ebx`, `rbp`, `r14`, `r15` so `QueryPerformanceCounter` preserves them.
    {
      size_t p = 0x00;
      const uint8_t init[] = {0x31, 0xC0, 0x89, 0xCB, 0xBD, 0x00, 0x10, 0x00, 0x00, 0x4D, 0x89, 0xC7};
      std::memcpy(text.data() + p, init, sizeof(init));
      p += sizeof(init);
      text[p] = 0x49;
      text[p + 1] = 0xBE;
      std::memcpy(text.data() + p + 2, &va_call, 8);
      p += 10;
      put_jmp32(p, va_H);
    }

    // va_H (+0x20, indirect xfer): mov eax, ebx; xor eax, ebx; add rax, r14; jmp rax
    {
      const uint8_t hdr[] = {0x89, 0xD8, 0x31, 0xD8, 0x4C, 0x01, 0xF0, 0xFF, 0xE0};
      std::memcpy(text.data() + 0x20, hdr, sizeof(hdr));
    }

    // va_call (+0x40): call va_api; jmp va_body1
    {
      size_t p = put_call32(0x40, va_api);
      put_jmp32(p, va_body1);
    }

    // va_body1 (+0x60): xor eax, eax; mov ebx, 1; jmp r15 (Switch via `case_transfer_node`)
    {
      const uint8_t b1[] = {0x31, 0xC0, 0xBB, 0x01, 0x00, 0x00, 0x00, 0x41, 0xFF, 0xE7};
      std::memcpy(text.data() + 0x60, b1, sizeof(b1));
    }

    // va_body2 (+0x80): xor eax, eax; mov ebx, 2; jmp va_H
    {
      const uint8_t b2[] = {0x31, 0xC0, 0xBB, 0x02, 0x00, 0x00, 0x00};
      std::memcpy(text.data() + 0x80, b2, sizeof(b2));
      put_jmp32(0x80 + sizeof(b2), va_H);
    }

    // va_exit (+0xA0): mov eax, ebx; ret
    {
      const uint8_t ex[] = {0x89, 0xD8, 0xC3};
      std::memcpy(text.data() + 0xA0, ex, sizeof(ex));
    }

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.node_key.vpc_expr = StateExpr::make_reg("RBP");
    opts.indirect.finite_domain = true;
    opts.indirect.max_rounds = 4;
    opts.budgets.max_node_splits = 8;
    opts.budgets.max_concrete_loop_iters = 0;
    CallEffect ce;
    ce.symbol_name = "QueryPerformanceCounter";
    ce.arity = 0;
    opts.call_boundary.callee_effects[va_api] = ce;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    auto find_body1_sid = [&]() -> uint64_t {
      for (const auto& n : walk.nodes()) {
        if (!n.dead && n.key.is_block_entry() && n.addr == va_body1 && n.term.open_site) {
          return n.term.open_site->site_id;
        }
      }
      return 0;
    };

    // Round 1: close `va_H(s0)` via `va_body1`'s `case_transfer_node` (`ebx = 1` vs symbolic `ebx`).
    const uint64_t sid1 = find_body1_sid();
    ASSERT_NE(sid1, 0u);
    ASSERT_TRUE(walk.inject_site_targets(sid1, {va_H, va_exit}, /*keep_open_default=*/true));
    walk.continue_run();

    // Round 2: unlock `va_body2` (`mov ebx, 2; jmp va_H`), forcing `va_body1` to tear down `C_old`
    // (`va_H(s0)` -> `deferred_dropped_succs_`) and re-attach `C_new` across `QueryPerformanceCounter`.
    const uint64_t sid2 = find_body1_sid();
    ASSERT_NE(sid2, 0u);
    ASSERT_TRUE(walk.inject_site_targets(sid2, {va_body2}, /*keep_open_default=*/true));
    walk.continue_run();

    const WalkNode* hdr_node = nullptr;
    int live_hdrs = 0;
    int qpc_calls = 0;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      if (n.key.is_block_entry() && n.addr == va_H) {
        ++live_hdrs;
        hdr_node = &n;
      }
      if (n.call && n.call->symbol == "QueryPerformanceCounter") ++qpc_calls;
    }
    ASSERT_NE(hdr_node, nullptr);
    EXPECT_EQ(live_hdrs, 1);
    EXPECT_EQ(hdr_node->key.base.split_id, 0u);
    EXPECT_TRUE(hdr_node->is_loop_header);
    EXPECT_EQ(qpc_calls, 1);
    int back_edges = 0;
    for (const auto& inc : hdr_node->incoming) {
      if (inc.is_back_edge) ++back_edges;
    }
    EXPECT_GE(back_edges, 2);
  }
}

TEST(EvalWalkTest, GenuineLoopWithExternalCallAndInnerDiamondClosesCleanly) {
  // Genuine loop calling an external API inside its body, followed by a conditional diamond
  // (`if (eax) { state ^= 1; }`) that merges at interior block `va_merge` before looping back to `va_H`:
  // must close cleanly with zero spurious splits and zero body duplication.
  constexpr VA base = 0x140001000ULL;
  constexpr VA va_H = base + 0x10;
  constexpr VA va_call = base + 0x30;
  constexpr VA va_then = base + 0x50;
  constexpr VA va_merge = base + 0x60;
  constexpr VA va_exit = base + 0x80;
  constexpr VA va_api = base + 0x100;

  std::vector<uint8_t> text(0x140, 0xCC);
  auto put_jmp32 = [&](size_t at, VA dst) -> size_t {
    text[at] = 0xE9;
    int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
    std::memcpy(text.data() + at + 1, &rel, 4);
    return at + 5;
  };
  auto put_call32 = [&](size_t at, VA dst) -> size_t {
    text[at] = 0xE8;
    int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
    std::memcpy(text.data() + at + 1, &rel, 4);
    return at + 5;
  };

  // entry (+0x00): xor r11d, r11d; jmp va_H
  {
    const uint8_t entry[] = {0x45, 0x31, 0xDB};
    std::memcpy(text.data(), entry, sizeof(entry));
    put_jmp32(sizeof(entry), va_H);
  }

  // H (+0x10): cmp r11d, ecx; jae va_exit; jmp va_call
  {
    size_t p = 0x10;
    const uint8_t cmp_r11_ecx[] = {0x41, 0x39, 0xCB};
    std::memcpy(text.data() + p, cmp_r11_ecx, sizeof(cmp_r11_ecx));
    p += sizeof(cmp_r11_ecx);
    text[p] = 0x0F;
    text[p + 1] = 0x83;
    int32_t rel_ex = static_cast<int32_t>(va_exit - (base + p + 6));
    std::memcpy(text.data() + p + 2, &rel_ex, 4);
    p += 6;
    put_jmp32(p, va_call);
  }

  // call (+0x30): call va_api; test eax, eax; jz va_merge; jmp va_then
  {
    size_t p = 0x30;
    p = put_call32(p, va_api);
    text[p++] = 0x85;
    text[p++] = 0xC0;
    text[p++] = 0x0F;
    text[p++] = 0x84;
    int32_t rel_m = static_cast<int32_t>(va_merge - (base + p + 4));
    std::memcpy(text.data() + p, &rel_m, 4);
    p += 4;
    put_jmp32(p, va_then);
  }

  // then (+0x50): xor edx, 1; jmp va_merge
  {
    const uint8_t th[] = {0x83, 0xF2, 0x01};
    std::memcpy(text.data() + 0x50, th, sizeof(th));
    put_jmp32(0x50 + sizeof(th), va_merge);
  }

  // merge (+0x60): add r11d, 1; jmp va_H
  {
    const uint8_t mg[] = {0x41, 0x83, 0xC3, 0x01};
    std::memcpy(text.data() + 0x60, mg, sizeof(mg));
    put_jmp32(0x60 + sizeof(mg), va_H);
  }

  // exit (+0x80): mov eax, edx; ret
  {
    const uint8_t ex[] = {0x89, 0xD0, 0xC3};
    std::memcpy(text.data() + 0x80, ex, sizeof(ex));
  }

  WalkHarness h(build_pe64(text, {}));
  ConcolicOptions opts;
  opts.entry_va = base;
  opts.num_args = 2;
  opts.budgets.max_node_splits = 8;
  opts.budgets.max_concrete_loop_iters = 0;
  CallEffect ce;
  ce.symbol_name = "QueryPerformanceCounter";
  ce.arity = 0;
  opts.call_boundary.callee_effects[va_api] = ce;

  EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
  EvalWalk walk(env);
  walk.run();

  const WalkNode* hdr_node = nullptr;
  int merge_count = 0;
  int call_count = 0;
  for (const auto& n : walk.nodes()) {
    if (n.dead) continue;
    if (n.key.is_block_entry() && n.addr == va_H) hdr_node = &n;
    if (n.key.is_block_entry() && n.addr == va_merge) ++merge_count;
    if (n.call && n.call->symbol == "QueryPerformanceCounter") ++call_count;
  }

  ASSERT_NE(hdr_node, nullptr);
  EXPECT_TRUE(hdr_node->is_loop_header);
  EXPECT_EQ(merge_count, 1);
  EXPECT_EQ(call_count, 1);
  EXPECT_EQ(walk.split_cap_hits(), 0u);
  EXPECT_EQ(walk.revisit_cap_hits(), 0u);
}

TEST(EvalWalkTest, SharedLoopHeaderAndPrefixReentryAcrossExternalCall) {
  // Subtest A: Post-call re-entry directly into Loop #1's plain conditional-branch HEADER `va_H`
  // with a new stack-stored exit target (`[rsp-0x20] = va_done` vs `va_ext`) must split `va_H`
  // to `split_id = 1` instead of merging into `va_H(s0)`, widening `[rsp-0x20]`, and deleting
  // `RtlWriteRegistryValue`.
  {
    constexpr VA base = 0x140001000ULL;
    constexpr VA va_H = base + 0x20;
    constexpr VA va_A = base + 0x40;
    constexpr VA va_exit_disp = base + 0x60;
    constexpr VA va_ext = base + 0x80;
    constexpr VA va_done = base + 0xC0;
    constexpr VA va_api = base + 0x100;

    std::vector<uint8_t> text(0x140, 0xCC);
    auto put_jmp32 = [&](size_t at, VA dst) -> size_t {
      text[at] = 0xE9;
      int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
      std::memcpy(text.data() + at + 1, &rel, 4);
      return at + 5;
    };
    auto put_call32 = [&](size_t at, VA dst) -> size_t {
      text[at] = 0xE8;
      int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
      std::memcpy(text.data() + at + 1, &rel, 4);
      return at + 5;
    };

    // entry (+0x00): mov r10d, 0; movabs rax, va_ext; mov [rsp-0x20], rax; xor eax, eax; jmp va_H
    {
      size_t p = 0x00;
      const uint8_t mov_r10_0[] = {0x41, 0xBA, 0x00, 0x00, 0x00, 0x00};
      std::memcpy(text.data() + p, mov_r10_0, sizeof(mov_r10_0));
      p += sizeof(mov_r10_0);
      text[p] = 0x48;
      text[p + 1] = 0xB8;
      std::memcpy(text.data() + p + 2, &va_ext, 8);
      p += 10;
      const uint8_t st[] = {0x48, 0x89, 0x44, 0x24, 0xE0, 0x31, 0xC0};
      std::memcpy(text.data() + p, st, sizeof(st));
      p += sizeof(st);
      put_jmp32(p, va_H);
    }

    // va_H (+0x20, plain conditional branch): test r10d, r10d; jnz va_exit_disp; jmp va_A
    {
      size_t p = 0x20;
      const uint8_t test_r10[] = {0x45, 0x85, 0xD2};
      std::memcpy(text.data() + p, test_r10, sizeof(test_r10));
      p += sizeof(test_r10);
      text[p] = 0x0F;
      text[p + 1] = 0x85;
      int32_t rel_ed = static_cast<int32_t>(va_exit_disp - (base + p + 6));
      std::memcpy(text.data() + p + 2, &rel_ed, 4);
      p += 6;
      put_jmp32(p, va_A);
    }

    // va_A (+0x40): add r10d, ecx; jmp va_H
    {
      const uint8_t body[] = {0x41, 0x01, 0xCA};
      std::memcpy(text.data() + 0x40, body, sizeof(body));
      put_jmp32(0x40 + sizeof(body), va_H);
    }

    // va_exit_disp (+0x60): jmp qword ptr [rsp - 0x20]
    {
      const uint8_t jstk[] = {0xFF, 0x64, 0x24, 0xE0};
      std::memcpy(text.data() + 0x60, jstk, sizeof(jstk));
    }

    // va_ext (+0x80): call va_api; mov r10d, 0; movabs rax, va_done; mov [rsp-0x20], rax; xor eax, eax; jmp va_H
    {
      size_t p = 0x80;
      p = put_call32(p, va_api);
      const uint8_t mov_r10_0[] = {0x41, 0xBA, 0x00, 0x00, 0x00, 0x00};
      std::memcpy(text.data() + p, mov_r10_0, sizeof(mov_r10_0));
      p += sizeof(mov_r10_0);
      text[p] = 0x48;
      text[p + 1] = 0xB8;
      std::memcpy(text.data() + p + 2, &va_done, 8);
      p += 10;
      const uint8_t st[] = {0x48, 0x89, 0x44, 0x24, 0xE0, 0x31, 0xC0};
      std::memcpy(text.data() + p, st, sizeof(st));
      p += sizeof(st);
      put_jmp32(p, va_H);
    }

    // va_done (+0xC0): mov eax, 0x99; ret
    {
      const uint8_t done[] = {0xB8, 0x99, 0x00, 0x00, 0x00, 0xC3};
      std::memcpy(text.data() + 0xC0, done, sizeof(done));
    }

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.fresh_stack = true;
    opts.indirect.finite_domain = false;
    opts.budgets.max_node_splits = 8;
    opts.budgets.max_concrete_loop_iters = 0;
    opts.node_key.hash_call_stack = false;
    CallEffect ce;
    ce.symbol_name = "RtlWriteRegistryValue";
    ce.arity = 0;
    opts.call_boundary.callee_effects[va_api] = ce;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    std::set<uint32_t> hdr_splits;
    const WalkNode* ext_call = nullptr;
    const WalkNode* done_node = nullptr;
    int open_sites = 0;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      if (n.key.is_block_entry() && n.addr == va_H) {
        hdr_splits.insert(n.key.base.split_id);
        EXPECT_TRUE(n.is_loop_header);
      }
      if (n.call && n.call->symbol == "RtlWriteRegistryValue") ext_call = &n;
      if (n.key.is_block_entry() && n.addr == va_done) done_node = &n;
      if (n.term.kind == WalkTerminator::Kind::OpenIndirect) ++open_sites;
    }

    EXPECT_EQ(hdr_splits.size(), 2u);
    ASSERT_NE(ext_call, nullptr) << "RtlWriteRegistryValue deleted on header re-entry";
    ASSERT_NE(done_node, nullptr);
    EXPECT_EQ(done_node->term.kind, WalkTerminator::Kind::Return);
    EXPECT_EQ(open_sites, 0);
  }

  // Subtest B: Post-call re-entry into a NON-CYCLIC shared prefix `va_A(s0)` preceding an
  // indirect return (`va_B: jmp [rsp-0x20]`) must split `va_A` instead of wrapping the external
  // call in a spurious cycle and deleting it.
  {
    constexpr VA base = 0x140001000ULL;
    constexpr VA va_A = base + 0x20;
    constexpr VA va_B = base + 0x40;
    constexpr VA va_ext = base + 0x60;
    constexpr VA va_done = base + 0xA0;
    constexpr VA va_api = base + 0x100;

    std::vector<uint8_t> text(0x140, 0xCC);
    auto put_jmp32 = [&](size_t at, VA dst) -> size_t {
      text[at] = 0xE9;
      int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
      std::memcpy(text.data() + at + 1, &rel, 4);
      return at + 5;
    };
    auto put_call32 = [&](size_t at, VA dst) -> size_t {
      text[at] = 0xE8;
      int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
      std::memcpy(text.data() + at + 1, &rel, 4);
      return at + 5;
    };

    // entry (+0x00): movabs rax, va_ext; mov [rsp-0x20], rax; xor eax, eax; jmp va_A
    {
      size_t p = 0x00;
      text[p] = 0x48;
      text[p + 1] = 0xB8;
      std::memcpy(text.data() + p + 2, &va_ext, 8);
      p += 10;
      const uint8_t st[] = {0x48, 0x89, 0x44, 0x24, 0xE0, 0x31, 0xC0};
      std::memcpy(text.data() + p, st, sizeof(st));
      p += sizeof(st);
      put_jmp32(p, va_A);
    }

    // va_A (+0x20, plain non-cyclic prefix): add ebx, 1; jmp va_B
    {
      const uint8_t a[] = {0x83, 0xC3, 0x01};
      std::memcpy(text.data() + 0x20, a, sizeof(a));
      put_jmp32(0x20 + sizeof(a), va_B);
    }

    // va_B (+0x40): jmp qword ptr [rsp - 0x20]
    {
      const uint8_t b[] = {0xFF, 0x64, 0x24, 0xE0};
      std::memcpy(text.data() + 0x40, b, sizeof(b));
    }

    // va_ext (+0x60): call va_api; movabs rax, va_done; mov [rsp-0x20], rax; xor eax, eax; jmp va_A
    {
      size_t p = 0x60;
      p = put_call32(p, va_api);
      text[p] = 0x48;
      text[p + 1] = 0xB8;
      std::memcpy(text.data() + p + 2, &va_done, 8);
      p += 10;
      const uint8_t st[] = {0x48, 0x89, 0x44, 0x24, 0xE0, 0x31, 0xC0};
      std::memcpy(text.data() + p, st, sizeof(st));
      p += sizeof(st);
      put_jmp32(p, va_A);
    }

    // va_done (+0xA0): mov eax, ebx; ret
    {
      const uint8_t done[] = {0x89, 0xD8, 0xC3};
      std::memcpy(text.data() + 0xA0, done, sizeof(done));
    }

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.fresh_stack = true;
    opts.indirect.finite_domain = false;
    opts.budgets.max_node_splits = 8;
    opts.budgets.max_concrete_loop_iters = 0;
    opts.node_key.hash_call_stack = false;
    CallEffect ce;
    ce.symbol_name = "RtlWriteRegistryValue";
    ce.arity = 0;
    opts.call_boundary.callee_effects[va_api] = ce;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    std::set<uint32_t> a_splits;
    const WalkNode* ext_call = nullptr;
    const WalkNode* done_node = nullptr;
    int open_sites = 0;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      if (n.key.is_block_entry() && n.addr == va_A) a_splits.insert(n.key.base.split_id);
      if (n.call && n.call->symbol == "RtlWriteRegistryValue") ext_call = &n;
      if (n.key.is_block_entry() && n.addr == va_done) done_node = &n;
      if (n.term.kind == WalkTerminator::Kind::OpenIndirect) ++open_sites;
    }

    EXPECT_EQ(a_splits.size(), 2u);
    ASSERT_NE(ext_call, nullptr) << "RtlWriteRegistryValue deleted on prefix re-entry";
    ASSERT_NE(done_node, nullptr);
    EXPECT_EQ(done_node->term.kind, WalkTerminator::Kind::Return);
    EXPECT_EQ(open_sites, 0);
  }
}

TEST(EvalWalkTest, GuardedSequentialExternalCallsInLoopDoNotDuplicateBody) {
  // Genuine loop with 3 sequential external calls guarded by `if (i != 0)` (skipped on iter 0 so
  // `H -> M1 -> M2 -> M3 -> H` closes first, then iter 1 unlocks `C1`, `C2`, `C3`):
  // must merge all 3 guarded calls back into `M1`, `M2`, `M3` with ZERO splitting (not 2^3 copies).
  constexpr VA base = 0x140001000ULL;
  constexpr VA va_H = base + 0x10;
  constexpr VA va_C1 = base + 0x30;
  constexpr VA va_M1 = base + 0x40;
  constexpr VA va_C2 = base + 0x60;
  constexpr VA va_M2 = base + 0x70;
  constexpr VA va_C3 = base + 0x90;
  constexpr VA va_M3 = base + 0xA0;
  constexpr VA va_exit = base + 0xC0;
  constexpr VA va_api1 = base + 0x100;
  constexpr VA va_api2 = base + 0x110;
  constexpr VA va_api3 = base + 0x120;

  std::vector<uint8_t> text(0x160, 0xCC);
  auto put_jmp32 = [&](size_t at, VA dst) -> size_t {
    text[at] = 0xE9;
    int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
    std::memcpy(text.data() + at + 1, &rel, 4);
    return at + 5;
  };
  auto put_call32 = [&](size_t at, VA dst) -> size_t {
    text[at] = 0xE8;
    int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
    std::memcpy(text.data() + at + 1, &rel, 4);
    return at + 5;
  };

  // entry (+0x00): mov esi, ecx; xor ebx, ebx; jmp va_H (esi=n, ebx=i=0, both callee-saved!)
  {
    const uint8_t entry[] = {0x89, 0xCE, 0x31, 0xDB};
    std::memcpy(text.data(), entry, sizeof(entry));
    put_jmp32(sizeof(entry), va_H);
  }

  // H (+0x10): cmp ebx, esi; jae va_exit; test ebx, ebx; jz va_M1; jmp va_C1
  {
    size_t p = 0x10;
    text[p++] = 0x39;
    text[p++] = 0xF3;  // cmp ebx, esi
    text[p++] = 0x0F;
    text[p++] = 0x83;
    int32_t rel_ex = static_cast<int32_t>(va_exit - (base + p + 4));
    std::memcpy(text.data() + p, &rel_ex, 4);
    p += 4;
    text[p++] = 0x85;
    text[p++] = 0xDB;  // test ebx, ebx
    text[p++] = 0x0F;
    text[p++] = 0x84;
    int32_t rel_m1 = static_cast<int32_t>(va_M1 - (base + p + 4));
    std::memcpy(text.data() + p, &rel_m1, 4);
    p += 4;
    put_jmp32(p, va_C1);
  }

  // C1 (+0x30): call va_api1; jmp va_M1
  {
    size_t p = put_call32(0x30, va_api1);
    put_jmp32(p, va_M1);
  }

  // M1 (+0x40): test ebx, ebx; jz va_M2; jmp va_C2
  {
    size_t p = 0x40;
    text[p++] = 0x85;
    text[p++] = 0xDB;
    text[p++] = 0x0F;
    text[p++] = 0x84;
    int32_t rel_m2 = static_cast<int32_t>(va_M2 - (base + p + 4));
    std::memcpy(text.data() + p, &rel_m2, 4);
    p += 4;
    put_jmp32(p, va_C2);
  }

  // C2 (+0x60): call va_api2; jmp va_M2
  {
    size_t p = put_call32(0x60, va_api2);
    put_jmp32(p, va_M2);
  }

  // M2 (+0x70): test ebx, ebx; jz va_M3; jmp va_C3
  {
    size_t p = 0x70;
    text[p++] = 0x85;
    text[p++] = 0xDB;
    text[p++] = 0x0F;
    text[p++] = 0x84;
    int32_t rel_m3 = static_cast<int32_t>(va_M3 - (base + p + 4));
    std::memcpy(text.data() + p, &rel_m3, 4);
    p += 4;
    put_jmp32(p, va_C3);
  }

  // C3 (+0x90): call va_api3; jmp va_M3
  {
    size_t p = put_call32(0x90, va_api3);
    put_jmp32(p, va_M3);
  }

  // M3 (+0xA0): add ebx, 1; jmp va_H
  {
    const uint8_t m3[] = {0x83, 0xC3, 0x01};
    std::memcpy(text.data() + 0xA0, m3, sizeof(m3));
    put_jmp32(0xA0 + sizeof(m3), va_H);
  }

  // exit (+0xC0): mov eax, ebx; ret
  {
    const uint8_t ex[] = {0x89, 0xD8, 0xC3};
    std::memcpy(text.data() + 0xC0, ex, sizeof(ex));
  }

  WalkHarness h(build_pe64(text, {}));
  ConcolicOptions opts;
  opts.entry_va = base;
  opts.num_args = 1;
  opts.budgets.max_node_splits = 8;
  opts.budgets.max_concrete_loop_iters = 0;
  for (auto [va, name] : std::vector<std::pair<VA, const char*>>{
           {va_api1, "GuardApi1"}, {va_api2, "GuardApi2"}, {va_api3, "GuardApi3"}}) {
    CallEffect ce;
    ce.symbol_name = name;
    ce.arity = 0;
    opts.call_boundary.callee_effects[va] = ce;
  }

  EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
  EvalWalk walk(env);
  walk.run();

  const WalkNode* hdr_node = nullptr;
  int m1_cnt = 0, m2_cnt = 0, m3_cnt = 0;
  int api1_cnt = 0, api2_cnt = 0, api3_cnt = 0;
  for (const auto& n : walk.nodes()) {
    if (n.dead) continue;
    if (n.key.is_block_entry() && n.addr == va_H) hdr_node = &n;
    if (n.key.is_block_entry() && n.addr == va_M1) ++m1_cnt;
    if (n.key.is_block_entry() && n.addr == va_M2) ++m2_cnt;
    if (n.key.is_block_entry() && n.addr == va_M3) ++m3_cnt;
    if (n.call) {
      if (n.call->symbol == "GuardApi1") ++api1_cnt;
      if (n.call->symbol == "GuardApi2") ++api2_cnt;
      if (n.call->symbol == "GuardApi3") ++api3_cnt;
    }
  }

  ASSERT_NE(hdr_node, nullptr);
  EXPECT_TRUE(hdr_node->is_loop_header);
  EXPECT_EQ(m1_cnt, 1);
  EXPECT_EQ(m2_cnt, 1);
  EXPECT_EQ(m3_cnt, 1);
  EXPECT_EQ(api1_cnt, 1);
  EXPECT_EQ(api2_cnt, 1);
  EXPECT_EQ(api3_cnt, 1);
  EXPECT_EQ(walk.split_cap_hits(), 0u);
  EXPECT_EQ(walk.revisit_cap_hits(), 0u);
}

TEST(EvalWalkTest, ConcolicOptLevelMinimal) {
  constexpr VA base = 0x140001000ULL;
  constexpr VA data_va = 0x140003000ULL;

  // Function exercising arena read, dynamic local-stack access, observable external store,
  // MBA expression `(rcx ^ rdx) + 2*(rcx & rdx)` in `rax`, and open indirect transfer `jmp r8`.
  const std::vector<uint8_t> text = {
      0x49, 0xBA, 0x08, 0x30, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00,  // movabs r10, 0x140003008 (vmctx+8)
      0x4D, 0x8B, 0x12,                                            // mov r10, [r10]
      0x4C, 0x89, 0x54, 0x24, 0xE8,                                // mov [rsp - 0x18], r10
      0x49, 0x89, 0xCB,                                            // mov r11, rcx
      0x49, 0x83, 0xE3, 0x08,                                      // and r11, 8
      0x4E, 0x8B, 0x5C, 0x1C, 0xE8,                                // mov r11, [rsp + r11 - 0x18]
      0x49, 0xBA, 0x00, 0x32, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00,  // movabs r10, 0x140003200
      0x4D, 0x89, 0x1A,                                            // mov [r10], r11
      0x48, 0x89, 0xC8,                                            // mov rax, rcx
      0x48, 0x31, 0xD0,                                            // xor rax, rdx
      0x49, 0x89, 0xCA,                                            // mov r10, rcx
      0x49, 0x21, 0xD2,                                            // and r10, rdx
      0x49, 0xD1, 0xE2,                                            // shl r10, 1
      0x4C, 0x01, 0xD0,                                            // add rax, r10
      0x41, 0xFF, 0xE0,                                            // jmp r8
  };

  WalkHarness h(build_pe64(text, {}));
  ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);

  auto make_base_opts = [&]() {
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.func_name = "minimal_opt_test";
    opts.num_args = 3;
    opts.memory.writable_image_unknown = true;
    opts.memory.arenas.push_back(MemoryArenaSpec{"vmctx", data_va, 0x100});
    opts.post_opt.level = ConcolicOptLevel::Minimal;
    return opts;
  };

  // A: `Minimal` with `keep_site_bundles = true` and a custom pipeline omitting `mba_simplify`:
  //    - Promotes `%vmctx` arena and localizes stack accesses
  //    - Preserves `!karyo.local_frame` and `"karyo.ret"` / `"karyo.rsp"` bundles
  //    - Skips Round-1/Round-2 `mba_simplify` so `xor i64` remains intact
  //    - Produces LLVM-verified IR
  {
    ConcolicOptions opts = make_base_opts();
    opts.post_opt.keep_site_bundles = true;
    opts.post_opt.pipeline = "cleanup_split_phis,function(early-cse,adce,simplifycfg)";

    ConcolicReport rep = explorer.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    std::string verr;
    EXPECT_TRUE(rep.module->verify(&verr)) << verr;
    EXPECT_NE(rep.module->module().getNamedMetadata(intrinsics::kMdLocalFrame), nullptr);

    const std::string ir = rep.module->to_ir_string();
    EXPECT_NE(ir.find("%vmctx"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("i64 5368721416"), std::string::npos) << "Arena address 0x140003008 was not promoted:\n" << ir;
    EXPECT_NE(ir.find("\"karyo.ret\""), std::string::npos) << ir;
    EXPECT_NE(ir.find("\"karyo.rsp\""), std::string::npos) << ir;
    EXPECT_NE(ir.find("xor i64"), std::string::npos) << "Minimal unexpectedly ran mba_simplify:\n" << ir;
  }

  // B: `Minimal` with custom `pipeline` including `mba_simplify` simplifies the MBA expression
  //    while keeping site bundles and `!karyo.local_frame`.
  {
    ConcolicOptions opts = make_base_opts();
    opts.post_opt.keep_site_bundles = true;
    opts.post_opt.pipeline =
        "cleanup_split_phis,mba_simplify,function(early-cse,instcombine<max-iterations=4>,adce,simplifycfg)";

    ConcolicReport rep = explorer.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    std::string verr;
    EXPECT_TRUE(rep.module->verify(&verr)) << verr;
    EXPECT_NE(rep.module->module().getNamedMetadata(intrinsics::kMdLocalFrame), nullptr);

    const std::string ir = rep.module->to_ir_string();
    EXPECT_NE(ir.find("\"karyo.ret\""), std::string::npos) << ir;
    EXPECT_EQ(ir.find("xor i64"), std::string::npos) << "Custom pipeline mba_simplify did not fold MBA:\n" << ir;
    EXPECT_NE(ir.find("add i64"), std::string::npos) << ir;
  }

  // C: `Minimal` with default pipeline and `keep_site_bundles = false` strips site bundles
  //    and produces LLVM-verified IR.
  {
    ConcolicOptions opts = make_base_opts();
    opts.post_opt.keep_site_bundles = false;

    ConcolicReport rep = explorer.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    std::string verr;
    EXPECT_TRUE(rep.module->verify(&verr)) << verr;
    EXPECT_NE(rep.module->module().getNamedMetadata(intrinsics::kMdLocalFrame), nullptr);

    const std::string ir = rep.module->to_ir_string();
    EXPECT_EQ(ir.find("\"karyo.ret\""), std::string::npos) << ir;
    EXPECT_EQ(ir.find("\"karyo.rsp\""), std::string::npos) << ir;
  }
}

TEST(EvalWalkTest, DirtyBlocksTracksExploreResumeAndNoOp) {
  constexpr VA base = 0x140001000ULL;
  constexpr VA va_left = base + 0x20;
  constexpr VA va_right = base + 0x40;
  constexpr VA va_downstream = base + 0x80;
  constexpr VA va_ext_left = base + 0x100;
  constexpr VA va_ext_right = base + 0x120;

  std::vector<uint8_t> text(0x180, 0xCC);
  auto put_rel32 = [&](size_t off, VA dst) {
    int32_t rel = static_cast<int32_t>(dst - (base + off + 4));
    std::memcpy(text.data() + off, &rel, 4);
  };

  // Entry (+0x00): test ecx, ecx; jz va_right; jmp va_left
  {
    size_t p = 0;
    text[p++] = 0x85;
    text[p++] = 0xC9;  // test ecx, ecx
    text[p++] = 0x0F;
    text[p++] = 0x84;  // jz rel32
    put_rel32(p, va_right);
    p += 4;
    text[p++] = 0xE9;  // jmp rel32
    put_rel32(p, va_left);
  }
  // va_left (+0x20): sub rsp, 0x28; call va_ext_left; add rsp, 0x28; ret
  {
    size_t p = va_left - base;
    const uint8_t pro[] = {0x48, 0x83, 0xEC, 0x28};
    std::memcpy(text.data() + p, pro, sizeof(pro));
    p += sizeof(pro);
    text[p++] = 0xE8;
    put_rel32(p, va_ext_left);
    p += 4;
    const uint8_t epi[] = {0x48, 0x83, 0xC4, 0x28, 0xC3};
    std::memcpy(text.data() + p, epi, sizeof(epi));
  }
  // va_right (+0x40): movabs r10, 0x140003200; mov dword ptr [r10], 1; jmp rdx
  // Includes an observable store so `bb_140001040` is non-empty and survives `simplifycfg`
  // as the absorber of `va_downstream` after `resume()`, keeping `entry` untouched.
  {
    size_t p = va_right - base;
    const uint8_t right_code[] = {
        0x49, 0xBA, 0x00, 0x32, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00,  // movabs r10, 0x140003200
        0x41, 0xC7, 0x02, 0x01, 0x00, 0x00, 0x00,                    // mov dword ptr [r10], 1
        0xFF, 0xE2,                                                  // jmp rdx
    };
    std::memcpy(text.data() + p, right_code, sizeof(right_code));
  }
  // va_downstream (+0x80): sub rsp, 0x28; call va_ext_right; add rsp, 0x28; ret
  {
    size_t p = va_downstream - base;
    const uint8_t pro[] = {0x48, 0x83, 0xEC, 0x28};
    std::memcpy(text.data() + p, pro, sizeof(pro));
    p += sizeof(pro);
    text[p++] = 0xE8;
    put_rel32(p, va_ext_right);
    p += 4;
    const uint8_t epi[] = {0x48, 0x83, 0xC4, 0x28, 0xC3};
    std::memcpy(text.data() + p, epi, sizeof(epi));
  }

  WalkHarness h(build_pe64(text, {}));
  ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);

  ConcolicOptions opts;
  opts.entry_va = base;
  opts.func_name = "dirty_blocks_fn";
  opts.num_args = 2;
  opts.post_opt.level = ConcolicOptLevel::Minimal;
  CallEffect eff_left;
  eff_left.symbol_name = "ext_left";
  eff_left.arity = 1;
  CallEffect eff_right;
  eff_right.symbol_name = "ext_right";
  eff_right.arity = 1;
  opts.call_boundary.callee_effects[va_ext_left] = eff_left;
  opts.call_boundary.callee_effects[va_ext_right] = eff_right;

  auto collect_bb_names = [](const LiftedModule& lm, const std::string& fn_name) {
    std::set<std::string> names;
    const llvm::Function* fn = lm.module().getFunction(fn_name);
    if (!fn) return names;
    for (const llvm::BasicBlock& bb : *fn) {
      if (!bb.getName().empty()) names.insert(bb.getName().str());
    }
    return names;
  };

  // 1. Initial `explore()` marks all surviving blocks in `dirty_blocks`.
  ConcolicReport rep0 = explorer.explore(h.ov, opts);
  ASSERT_NE(rep0.module, nullptr);
  ASSERT_EQ(rep0.jump_indirect_sites.size(), 1u);
  const uint64_t sid = rep0.jump_indirect_sites[0].site_id;
  const std::set<std::string> bbs0 = collect_bb_names(*rep0.module, opts.func_name);
  ASSERT_FALSE(bbs0.empty());
  EXPECT_TRUE(bbs0.contains("bb_140001020"));
  EXPECT_FALSE(rep0.dirty_blocks.empty());
  EXPECT_TRUE(std::is_sorted(rep0.dirty_blocks.begin(), rep0.dirty_blocks.end()));
  EXPECT_EQ(std::set<std::string>(rep0.dirty_blocks.begin(), rep0.dirty_blocks.end()), bbs0);

  // 2. Pure no-op `resume()` returns an empty `dirty_blocks` list.
  ConcolicReport rep1 = explorer.resume(h.ov, rep0.session, ConcolicResumeOptions{});
  ASSERT_NE(rep1.module, nullptr);
  EXPECT_TRUE(rep1.dirty_blocks.empty());

  // 3. Expanding the downstream right branch marks the right branch (or its surviving post-simplifycfg
  //    absorber) in `dirty_blocks`, without marking the unrelated settled left branch or `entry`.
  ConcolicResumeOptions ropts;
  ropts.site_targets[sid] = {va_downstream};
  ConcolicReport rep2 = explorer.resume(h.ov, rep1.session, ropts);
  ASSERT_NE(rep2.module, nullptr);
  EXPECT_EQ(rep2.vm_exits, 2u);
  EXPECT_TRUE(rep2.jump_indirect_sites.empty());
  const std::set<std::string> bbs2 = collect_bb_names(*rep2.module, opts.func_name);
  ASSERT_TRUE(bbs2.contains("bb_140001020"));
  ASSERT_FALSE(rep2.dirty_blocks.empty());
  EXPECT_TRUE(std::is_sorted(rep2.dirty_blocks.begin(), rep2.dirty_blocks.end()));
  std::set<std::string> dirty2(rep2.dirty_blocks.begin(), rep2.dirty_blocks.end());
  EXPECT_EQ(dirty2.size(), rep2.dirty_blocks.size());
  for (const std::string& bn : dirty2) {
    EXPECT_TRUE(bbs2.contains(bn)) << "Dirty block missing from output module: " << bn;
  }
  EXPECT_TRUE(dirty2.contains("bb_140001040") || dirty2.contains("bb_140001080"));
  EXPECT_FALSE(dirty2.contains("bb_140001020")) << "Unrelated settled left branch should not be dirty";
  EXPECT_FALSE(dirty2.contains("entry")) << "Unrelated entry block should not be dirty";

  // 4. Straight-line multi-block function collapsed into a single `entry` block by `simplifycfg`
  //    still records `"entry"` in `dirty_blocks`.
  {
    const std::vector<uint8_t> straight = {
        0x90,                          // nop
        0xEB, 0x00,                    // jmp +0 (second WalkNode)
        0xB8, 0x05, 0x00, 0x00, 0x00,  // mov eax, 5
        0xC3,                          // ret
    };
    WalkHarness h2(build_pe64(straight, {}));
    ConcolicExplorer exp2(h2.img, h2.disasm, h2.sleigh);
    ConcolicOptions sopts;
    sopts.entry_va = base;
    sopts.func_name = "single_entry_fn";
    sopts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport srep = exp2.explore(h2.ov, sopts);
    ASSERT_NE(srep.module, nullptr);
    const llvm::Function* sfn = srep.module->module().getFunction(sopts.func_name);
    ASSERT_NE(sfn, nullptr);
    EXPECT_EQ(sfn->size(), 1u);
    EXPECT_EQ(srep.dirty_blocks, std::vector<std::string>{"entry"});
  }
}

TEST(EvalWalkTest, ResumeWithoutResumeModuleLazilyReliftsAfterZeroCopyReport) {
  constexpr VA base = 0x140001000ULL;
  constexpr VA va_site = base + 0x40;
  constexpr VA va_target = base + 0x100;

  std::vector<uint8_t> text(0x140, 0xCC);
  auto put_rel32 = [&](size_t off, VA dst) {
    int32_t rel = static_cast<int32_t>(dst - (base + off + 4));
    std::memcpy(text.data() + off, &rel, 4);
  };

  // Entry (+0x00): compute `r11 = (rcx + rcx) - (rcx << 1)` (stays symbolic in ValueGraph,
  // folds to 0 in LLVM `instcombine`), add to `rsp` so `EvalWalk` loses concrete `RSP`,
  // then jump across a block boundary to `va_site` so `first_rsp_lost_va` is recorded.
  {
    const std::vector<uint8_t> entry_code = {
        0x49, 0x89, 0xCB,  // mov r11, rcx
        0x49, 0x01, 0xCB,  // add r11, rcx
        0x49, 0x89, 0xCA,  // mov r10, rcx
        0x49, 0xD1, 0xE2,  // shl r10, 1
        0x4D, 0x29, 0xD3,  // sub r11, r10
        0x4C, 0x01, 0xDC,  // add rsp, r11
    };
    std::memcpy(text.data(), entry_code.data(), entry_code.size());
    size_t p = entry_code.size();
    text[p++] = 0xE9;  // jmp va_site
    put_rel32(p, va_site);
  }

  // Site (+0x40): jmp r8 (open indirect jump site reached with symbolic `RSP`)
  {
    const std::vector<uint8_t> site_code = {0x41, 0xFF, 0xE0};
    std::memcpy(text.data() + (va_site - base), site_code.data(), site_code.size());
  }

  // Target (+0x100): mov eax, 0x1234; ret (pops sentinel from `[RSP]` only if RSP was recovered!)
  {
    const std::vector<uint8_t> tgt_code = {
        0xB8, 0x34, 0x12, 0x00, 0x00,  // mov eax, 0x1234
        0xC3,                          // ret
    };
    std::memcpy(text.data() + (va_target - base), tgt_code.data(), tgt_code.size());
  }

  WalkHarness h(build_pe64(text, {}));
  ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);

  ConcolicOptions opts;
  opts.entry_va = base;
  opts.func_name = "lazy_relift_rsp_fn";
  opts.num_args = 3;
  opts.node_key.track_rsp_always = true;
  opts.indirect.recover_rsp_on_resume = true;
  opts.post_opt.level = ConcolicOptLevel::Minimal;

  // Initial explore moves `last_raw_lift_->module` out into `rep0.module` (zero-copy handoff)
  // while `EvalWalk` genuinely loses concrete `RSP` before reaching `va_site`.
  ConcolicReport rep0 = explorer.explore(h.ov, opts);
  ASSERT_NE(rep0.module, nullptr);
  ASSERT_EQ(rep0.jump_indirect_sites.size(), 1u);
  EXPECT_EQ(rep0.vm_exits, 0u);
  EXPECT_NE(rep0.first_rsp_lost_va, 0u) << "RSP was not lost during explore(); test would pass vacuously";
  EXPECT_EQ(rep0.jump_indirect_sites[0].rsp, 0u);
  const uint64_t sid = rep0.jump_indirect_sites[0].site_id;

  // Resume with `resume_module == nullptr`: must lazily re-lift raw module and recover `RSP`.
  ConcolicResumeOptions ropts;
  ropts.resume_module = nullptr;
  ropts.site_targets[sid] = {va_target};
  ConcolicReport rep1 = explorer.resume(h.ov, rep0.session, ropts);
  ASSERT_NE(rep1.module, nullptr);
  std::string verr;
  EXPECT_TRUE(rep1.module->verify(&verr)) << verr;
  EXPECT_EQ(rep1.vm_exits, 1u);
  EXPECT_TRUE(rep1.jump_indirect_sites.empty());
  EXPECT_NE(rep1.module->to_ir_string().find("ret i64 4660"), std::string::npos) << rep1.module->to_ir_string();
}

TEST(EvalWalkTest, IndirectCallUnderWidenedSymbolicRspPreservesContinuationAndLoop) {
  constexpr VA base = 0x140001000ULL;
  constexpr VA va_hdr = base + 0x20;
  constexpr VA va_call_body = base + 0x40;
  constexpr VA va_site2 = base + 0x60;
  constexpr VA va_backedge = base + 0x80;
  constexpr VA va_cont = base + 0xA0;
  constexpr VA va_marker = base + 0x100;

  std::vector<uint8_t> text(0x140, 0xCC);
  auto put_jmp32 = [&](size_t at, VA dst) -> size_t {
    text[at] = 0xE9;
    int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
    std::memcpy(text.data() + at + 1, &rel, 4);
    return at + 5;
  };
  auto put_call32 = [&](size_t at, VA dst) -> size_t {
    text[at] = 0xE8;
    int32_t rel = static_cast<int32_t>(dst - (base + at + 5));
    std::memcpy(text.data() + at + 1, &rel, 4);
    return at + 5;
  };

  // Entry (+0x00): push rbp; mov rbp, rsp; sub rsp, 0x30; mov r12, rdx; mov r13, r8; mov [rsp+8], rcx; jmp va_hdr
  {
    const std::vector<uint8_t> entry = {
        0x55,                          // push rbp
        0x48, 0x89, 0xE5,              // mov rbp, rsp
        0x48, 0x83, 0xEC, 0x30,        // sub rsp, 0x30
        0x49, 0x89, 0xD4,              // mov r12, rdx (callee-saved)
        0x4D, 0x89, 0xC5,              // mov r13, r8  (callee-saved)
        0x48, 0x89, 0x4C, 0x24, 0x08,  // mov [rsp+8], rcx (symbolic callee ptr)
    };
    std::memcpy(text.data(), entry.data(), entry.size());
    put_jmp32(entry.size(), va_hdr);
  }

  // va_hdr (+0x20): jmp r12 (site 1 in loop header)
  {
    const uint8_t hdr[] = {0x41, 0xFF, 0xE4};
    std::memcpy(text.data() + 0x20, hdr, sizeof(hdr));
  }

  // va_call_body (+0x40): call qword ptr [rsp+8]; jmp va_site2
  {
    const uint8_t call_mem[] = {0xFF, 0x54, 0x24, 0x08};
    std::memcpy(text.data() + 0x40, call_mem, sizeof(call_mem));
    put_jmp32(0x40 + sizeof(call_mem), va_site2);
  }

  // va_site2 (+0x60): jmp r13 (site 2 after indirect call)
  {
    const uint8_t s2[] = {0x41, 0xFF, 0xE5};
    std::memcpy(text.data() + 0x60, s2, sizeof(s2));
  }

  // va_backedge (+0x80): sub rsp, 0x10; jmp va_hdr (shifts RSP -> widens va_hdr's RSP to symbolic)
  {
    const uint8_t back[] = {0x48, 0x83, 0xEC, 0x10};
    std::memcpy(text.data() + 0x80, back, sizeof(back));
    put_jmp32(0x80 + sizeof(back), va_hdr);
  }

  // va_cont (+0xA0): call va_marker; mov rsp, rbp; pop rbp; ret
  {
    size_t p = put_call32(0xA0, va_marker);
    const uint8_t epil[] = {0x48, 0x89, 0xEC, 0x5D, 0xC3};
    std::memcpy(text.data() + p, epil, sizeof(epil));
  }

  // va_marker (+0x100): ret
  text[0x100] = 0xC3;

  WalkHarness h(build_pe64(text, {}));
  ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);

  ConcolicOptions opts;
  opts.entry_va = base;
  opts.func_name = "widened_rsp_ind_call_loop";
  opts.num_args = 3;
  opts.node_key.track_rsp_always = false;
  opts.budgets.max_node_splits = 0;
  opts.indirect.finite_domain = false;
  opts.post_opt.level = ConcolicOptLevel::Minimal;
  CallEffect marker_eff;
  marker_eff.symbol_name = "ext_continuation";
  marker_eff.arity = 0;
  opts.call_boundary.callee_effects[va_marker] = marker_eff;

  // Initial explore: stops at site 1 (`va_hdr`) with concrete RSP.
  ConcolicReport rep0 = explorer.explore(h.ov, opts);
  ASSERT_NE(rep0.module, nullptr);
  ASSERT_EQ(rep0.jump_indirect_sites.size(), 1u);
  EXPECT_EQ(rep0.jump_indirect_sites[0].block_va, va_hdr);
  const uint64_t sid1 = rep0.jump_indirect_sites[0].site_id;

  // Round 1: inject `va_call_body` -> `call [rsp+8]` enters `apply_indirect_call` with concrete RSP
  // and reaches `va_site2` (site 2).
  ConcolicResumeOptions r1;
  r1.site_targets[sid1] = {va_call_body};
  ConcolicReport rep1 = explorer.resume(h.ov, rep0.session, r1);
  ASSERT_NE(rep1.module, nullptr);
  ASSERT_EQ(rep1.jump_indirect_sites.size(), 1u);
  EXPECT_EQ(rep1.jump_indirect_sites[0].block_va, va_site2);
  const uint64_t sid2 = rep1.jump_indirect_sites[0].site_id;

  // Round 2: inject `{va_backedge, va_cont}` into `va_site2`. Closing the backedge widens `RSP`
  // at `va_hdr` and re-evaluates `va_call_body` (`call [rsp+8]`) under symbolic `RSP`. It must
  // still lower as an indirect call (never emitting a deadlocking `xfer_kind == "call"` open site)
  // and preserve the `va_cont` / `@ext_continuation` continuation.
  ConcolicResumeOptions r2;
  r2.site_targets[sid2] = {va_backedge, va_cont};
  ConcolicReport rep2 = explorer.resume(h.ov, rep1.session, r2);
  ASSERT_NE(rep2.module, nullptr);
  std::string verr;
  EXPECT_TRUE(rep2.module->verify(&verr)) << verr;
  EXPECT_GT(rep2.merge_widens, 0u) << "Loop header did not widen on backedge; test would pass vacuously";
  for (const auto& s : rep2.jump_indirect_sites) {
    EXPECT_NE(s.xfer_kind, "call") << "Unexpected open call site at 0x" << std::hex << s.insn_va;
  }
  EXPECT_EQ(rep2.vm_exits, 1u);
  const std::string ir_txt = rep2.module->to_ir_string();
  EXPECT_NE(ir_txt.find("@ext_continuation"), std::string::npos) << ir_txt;

  const llvm::Function* fn = rep2.module->module().getFunction(opts.func_name);
  ASSERT_NE(fn, nullptr);
  bool has_indirect_call = false;
  bool indirect_call_has_symbolic_sp = false;
  for (const llvm::BasicBlock& bb : *fn) {
    for (const llvm::Instruction& inst : bb) {
      if (const auto* ci = llvm::dyn_cast<llvm::CallInst>(&inst)) {
        if (ci->getCalledFunction() == nullptr && !ci->isInlineAsm()) {
          has_indirect_call = true;
          // `!karyo.call_sp` is only attached when `sp_at_call != 0` (concrete SP).
          if (ci->getMetadata(intrinsics::kMdCallSp) == nullptr) {
            indirect_call_has_symbolic_sp = true;
          }
        }
      }
    }
  }
  EXPECT_TRUE(has_indirect_call) << ir_txt;
  EXPECT_TRUE(indirect_call_has_symbolic_sp) << "Indirect call did not execute under symbolic RSP:\n" << ir_txt;
}

TEST(EvalWalkTest, IndirectCallUnderSymbolicRspX64X86AndNonCallFailClosed) {
  // Subtest A (x86-64): dynamic `sub rsp, rcx; call rdx; add eax, 7; mov rsp, rbp; pop rbp; ret`
  // with symbolic `RSP` and no `site_effects` emits an indirect call and continues to `call_next_va`.
  {
    constexpr VA base = 0x140001000ULL;
    std::vector<uint8_t> text(0x80, 0xCC);
    const std::vector<uint8_t> code = {
        0x55,                    // push rbp
        0x48, 0x89, 0xE5,        // mov rbp, rsp
        0x48, 0x83, 0xE1, 0x18,  // and rcx, 0x18
        0x48, 0x29, 0xCC,        // sub rsp, rcx (symbolic RSP)
        0xFF, 0xD2,              // call rdx
        0x83, 0xC0, 0x07,        // add eax, 7
        0x48, 0x89, 0xEC,        // mov rsp, rbp
        0x5D,                    // pop rbp
        0xC3,                    // ret
    };
    std::memcpy(text.data(), code.data(), code.size());

    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.func_name = "x64_sym_rsp_ind_call";
    opts.num_args = 2;
    opts.post_opt.level = ConcolicOptLevel::Minimal;

    ConcolicReport rep = explorer.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    std::string verr;
    EXPECT_TRUE(rep.module->verify(&verr)) << verr;
    EXPECT_TRUE(rep.jump_indirect_sites.empty());
    EXPECT_EQ(rep.vm_exits, 1u);
    const std::string ir_txt = rep.module->to_ir_string();
    EXPECT_NE(ir_txt.find("add i64"), std::string::npos) << ir_txt;
    EXPECT_NE(ir_txt.find(", 7"), std::string::npos) << ir_txt;
    const llvm::Function* fn = rep.module->module().getFunction(opts.func_name);
    ASSERT_NE(fn, nullptr);
    bool has_indirect_call = false;
    bool indirect_call_has_symbolic_sp = false;
    for (const llvm::BasicBlock& bb : *fn) {
      for (const llvm::Instruction& inst : bb) {
        if (const auto* ci = llvm::dyn_cast<llvm::CallInst>(&inst)) {
          if (ci->getCalledFunction() == nullptr && !ci->isInlineAsm()) {
            has_indirect_call = true;
            if (ci->getMetadata(intrinsics::kMdCallSp) == nullptr) {
              indirect_call_has_symbolic_sp = true;
            }
          }
        }
      }
    }
    EXPECT_TRUE(has_indirect_call) << ir_txt;
    EXPECT_TRUE(indirect_call_has_symbolic_sp) << ir_txt;
  }

  // Subtest B (x86-32): symbolic `ESP` + empty-symbol `site_effects` (`stdcall`, arity 2) must
  // enter `apply_indirect_call`, load both stack args, advance `ESP` by `4 + 8`, and continue.
  {
    constexpr VA base = 0x00401000ULL;
    std::vector<uint8_t> text(0x80, 0xCC);
    const std::vector<uint8_t> code = {
        0x55,              // push ebp
        0x89, 0xE5,        // mov ebp, esp
        0x83, 0xE1, 0x0C,  // and ecx, 0x0c
        0x29, 0xCC,        // sub esp, ecx (symbolic ESP)
        0x6A, 0x22,        // push 0x22
        0x6A, 0x11,        // push 0x11
        0xFF, 0xD0,        // call eax (@ base + 12)
        0x83, 0xC0, 0x05,  // add eax, 5
        0x89, 0xEC,        // mov esp, ebp
        0x5D,              // pop ebp
        0xC3,              // ret
    };
    std::memcpy(text.data(), code.data(), code.size());
    const VA call_va = base + 12;

    WalkHarness h(build_pe32(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.func_name = "x86_sym_esp_ind_call_site_eff";
    opts.symbolic_regs = {"EAX", "ECX"};
    opts.post_opt.level = ConcolicOptLevel::Minimal;
    CallEffect se;
    se.arity = 2;
    se.calling_conv = CallingConv::StdCall;
    opts.call_boundary.site_effects[call_va] = se;

    ConcolicReport rep = explorer.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    std::string verr;
    EXPECT_TRUE(rep.module->verify(&verr)) << verr;
    EXPECT_TRUE(rep.jump_indirect_sites.empty());
    EXPECT_EQ(rep.vm_exits, 1u);
    const llvm::Function* fn = rep.module->module().getFunction(opts.func_name);
    ASSERT_NE(fn, nullptr);
    const llvm::CallInst* ind_ci = nullptr;
    for (const llvm::BasicBlock& bb : *fn) {
      for (const llvm::Instruction& inst : bb) {
        if (const auto* ci = llvm::dyn_cast<llvm::CallInst>(&inst)) {
          if (ci->getCalledFunction() == nullptr && !ci->isInlineAsm()) ind_ci = ci;
        }
      }
    }
    ASSERT_NE(ind_ci, nullptr) << rep.module->to_ir_string();
    EXPECT_EQ(ind_ci->arg_size(), 2u);
    EXPECT_EQ(ind_ci->getCallingConv(), llvm::CallingConv::X86_StdCall);
  }

  // Subtest C (negative guard): non-call `jmp rcx` with symbolic `RSP` must still fail closed as
  // `OpenIndirect` (`xfer_kind == "jmp"`) even when `speculative_indirect_tail_calls` is enabled.
  {
    constexpr VA base = 0x140001000ULL;
    std::vector<uint8_t> text(0x40, 0xCC);
    const std::vector<uint8_t> code = {
        0x48, 0x89, 0xD4,  // mov rsp, rdx (symbolic RSP)
        0xFF, 0xE1,        // jmp rcx
    };
    std::memcpy(text.data(), code.data(), code.size());

    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.func_name = "x64_sym_rsp_jmp_fail_closed";
    opts.num_args = 2;
    opts.call_boundary.speculative_indirect_tail_calls = true;
    opts.post_opt.level = ConcolicOptLevel::None;

    ConcolicReport rep = explorer.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    ASSERT_EQ(rep.jump_indirect_sites.size(), 1u);
    EXPECT_EQ(rep.jump_indirect_sites[0].xfer_kind, "jmp");
    EXPECT_EQ(rep.vm_exits, 0u);
  }
}

TEST(EvalWalkTest, StackPtrNonAffineAndOutOfArenaMaterialization) {
  constexpr VA base = 0x140001000ULL;
  constexpr VA rdata_va = 0x140002000ULL;
  constexpr uint64_t kCookie = 0x00002B992DDFA232ULL;

  // Subtest A: MSVC /GS stack cookie `xor rax, rsp` with a concrete overlay cookie must materialize
  // `rsp` via `StackBase + rel` rather than folding against the synthetic stack VA.
  {
    std::vector<uint8_t> code = {
        0x48, 0x83, 0xEC, 0x28,  // sub rsp, 0x28
        0x48, 0xBA,              // movabs rdx, 0x140002000
    };
    append_u64(code, rdata_va);
    code.insert(code.end(), {
                                0x48, 0x8B, 0x02,              // mov rax, [rdx]
                                0x48, 0x31, 0xE0,              // xor rax, rsp
                                0x48, 0x89, 0x44, 0x24, 0x10,  // mov [rsp+0x10], rax
                                0x48, 0x8B, 0x44, 0x24, 0x10,  // mov rax, [rsp+0x10]
                                0x48, 0x83, 0xC4, 0x28,        // add rsp, 0x28
                                0xC3,                          // ret
                            });
    std::vector<uint8_t> rdata;
    append_u64(rdata, kCookie);
    WalkHarness h(build_pe64(code, rdata));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    EXPECT_FALSE(walk.graph().constant_of(entry.term.return_value).has_value());

    EvalLiftResult lifted = lift_eval_walk(walk, "gs_cookie_no_fake_fold", /*attach_site_bundles=*/false);
    std::string verr;
    EXPECT_TRUE(lifted.module->verify(&verr)) << verr;
    const std::string ir_txt = lifted.module->to_ir_string();
    EXPECT_NE(ir_txt.find("karyo_cstack"), std::string::npos) << ir_txt;
    const uint64_t fake_folded = kCookie ^ (opts.stack_top - 0x28);
    EXPECT_EQ(ir_txt.find(std::to_string(fake_folded)), std::string::npos) << ir_txt;
    EXPECT_EQ(ir_txt.find(std::to_string(opts.stack_top - 0x28)), std::string::npos) << ir_txt;
  }

  // Subtest B1: `and rsp, -32` clears bit 4 (above Align(16)) and must materialize symbolically.
  {
    const std::vector<uint8_t> code = {
        0x48, 0x89, 0xE5,        // mov rbp, rsp
        0x48, 0x83, 0xE4, 0xE0,  // and rsp, -32
        0x48, 0x89, 0xE0,        // mov rax, rsp
        0x48, 0x89, 0xEC,        // mov rsp, rbp
        0xC3,                    // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    EXPECT_FALSE(walk.graph().constant_of(entry.term.return_value).has_value());
    EvalLiftResult lifted = lift_eval_walk(walk, "and_rsp_neg32", /*attach_site_bundles=*/false);
    std::string verr;
    EXPECT_TRUE(lifted.module->verify(&verr)) << verr;
    const std::string ir_txt = lifted.module->to_ir_string();
    EXPECT_NE(ir_txt.find("karyo_cstack"), std::string::npos) << ir_txt;
    EXPECT_NE(ir_txt.find("and i64"), std::string::npos) << ir_txt;
    EXPECT_NE(ir_txt.find("-32"), std::string::npos) << ir_txt;
  }

  // Subtest B2: `and rax, -16` followed by `rsp - rax` is strictly Align(16)-invariant and folds to 8.
  {
    const std::vector<uint8_t> code = {
        0x48, 0x83, 0xEC, 0x08,  // sub rsp, 8  (rsp % 16 == 8)
        0x48, 0x89, 0xE5,        // mov rbp, rsp
        0x48, 0x89, 0xE0,        // mov rax, rsp
        0x48, 0x83, 0xE0, 0xF0,  // and rax, -16
        0x48, 0x29, 0xC5,        // sub rbp, rax
        0x48, 0x89, 0xE8,        // mov rax, rbp
        0x48, 0x83, 0xC4, 0x08,  // add rsp, 8
        0xC3,                    // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    EXPECT_EQ(walk.graph().constant_of(entry.term.return_value), 8ULL);
  }

  // Subtest C: Out-of-arena `lea rax, [rsp + 0x100000]` and `0 - rsp` must materialize symbolically.
  {
    const std::vector<uint8_t> code = {
        0x48, 0x8D, 0x84, 0x24, 0x00, 0x00, 0x10, 0x00,  // lea rax, [rsp + 0x100000]
        0xC3,                                            // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    EXPECT_FALSE(walk.graph().constant_of(entry.term.return_value).has_value());
  }
  {
    const std::vector<uint8_t> code = {
        0x48, 0x31, 0xC0,  // xor rax, rax
        0x48, 0x29, 0xE0,  // sub rax, rsp
        0xC3,              // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    EXPECT_FALSE(walk.graph().constant_of(entry.term.return_value).has_value());
  }

  // Subtest D: Intra-frame unsigned stack-ptr comparison folds concretely, whereas signed
  // comparison (`setl`) must materialize via `StackBase` (runtime alloca sign is unknown).
  {
    const std::vector<uint8_t> code_u = {
        0x48, 0x8D, 0x44, 0x24, 0xF0,  // lea rax, [rsp - 0x10]
        0x48, 0x39, 0xE0,              // cmp rax, rsp
        0x0F, 0x92, 0xC0,              // setb al (unsigned <)
        0x0F, 0xB6, 0xC0,              // movzx eax, al
        0xC3,                          // ret
    };
    WalkHarness h(build_pe64(code_u, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    EXPECT_EQ(walk.graph().constant_of(entry.term.return_value), 1ULL);
  }
  {
    const std::vector<uint8_t> code_s = {
        0x48, 0x8D, 0x44, 0x24, 0xF0,  // lea rax, [rsp - 0x10]
        0x48, 0x39, 0xE0,              // cmp rax, rsp
        0x0F, 0x9C, 0xC0,              // setl al (signed <)
        0x0F, 0xB6, 0xC0,              // movzx eax, al
        0xC3,                          // ret
    };
    WalkHarness h(build_pe64(code_s, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    EXPECT_FALSE(walk.graph().constant_of(entry.term.return_value).has_value());
  }

  // Subtest E: `mov rcx, rsp; int 0x29` (`FastFail`) must materialize `fastfail_code` via `StackBase`.
  {
    const std::vector<uint8_t> code_ff = {
        0x48, 0x89, 0xE1,  // mov rcx, rsp
        0xCD, 0x29,        // int 0x29
    };
    WalkHarness h(build_pe64(code_ff, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::FastFail);
    EXPECT_FALSE(walk.graph().constant_of(entry.term.fastfail_code).has_value());
  }
}

TEST(EvalWalkTest, PartialOverwriteAndReadOnConcreteStackPtr) {
  constexpr VA base = 0x140001000ULL;

  // Subtest A: Symbolic partial GPR overwrite `mov rax, rsp; mov al, cl; ret` must materialize
  // `rax` via `StackBase + rel` rather than stitching synthetic upper bytes.
  {
    const std::vector<uint8_t> code = {
        0x48, 0x89, 0xE0,  // mov rax, rsp
        0x88, 0xC8,        // mov al, cl
        0xC3,              // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    EXPECT_FALSE(walk.graph().constant_of(entry.term.return_value).has_value());
    EvalLiftResult lifted = lift_eval_walk(walk, "partial_gpr_sym_write", /*attach_site_bundles=*/false);
    std::string verr;
    EXPECT_TRUE(lifted.module->verify(&verr)) << verr;
    const std::string ir_txt = lifted.module->to_ir_string();
    EXPECT_NE(ir_txt.find("karyo_cstack"), std::string::npos) << ir_txt;
    EXPECT_EQ(ir_txt.find(std::to_string(opts.stack_top & ~0xFFULL)), std::string::npos) << ir_txt;
    EXPECT_EQ(ir_txt.find(std::to_string(opts.stack_top >> 8)), std::string::npos) << ir_txt;
  }

  // Subtest B: Concrete partial GPR overwrite `mov rax, rsp; mov al, 0; ret` clobbers bits [7:4]
  // (above Align(16)) and must materialize rather than folding to `stack_top & ~0xFF`.
  {
    const std::vector<uint8_t> code = {
        0x48, 0x89, 0xE0,  // mov rax, rsp
        0xB0, 0x00,        // mov al, 0
        0xC3,              // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    EXPECT_FALSE(walk.graph().constant_of(entry.term.return_value).has_value());
    EvalLiftResult lifted = lift_eval_walk(walk, "partial_gpr_const_write", /*attach_site_bundles=*/false);
    std::string verr;
    EXPECT_TRUE(lifted.module->verify(&verr)) << verr;
    const std::string ir_txt = lifted.module->to_ir_string();
    EXPECT_NE(ir_txt.find("karyo_cstack"), std::string::npos) << ir_txt;
    EXPECT_EQ(ir_txt.find(std::to_string(opts.stack_top & ~0xFFULL)), std::string::npos) << ir_txt;
  }

  // Subtest C: Partial memory overwrite on spilled concrete stack pointer materializes upper bytes.
  {
    const std::vector<uint8_t> code = {
        0x48, 0x89, 0x64, 0x24, 0xF0,  // mov [rsp-0x10], rsp
        0x88, 0x4C, 0x24, 0xF0,        // mov byte ptr [rsp-0x10], cl
        0x48, 0x8B, 0x44, 0x24, 0xF0,  // mov rax, [rsp-0x10]
        0xC3,                          // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    EXPECT_FALSE(walk.graph().constant_of(entry.term.return_value).has_value());
    EXPECT_TRUE(entry.exit_sym_stack_ptr_spilled);
    EvalLiftResult lifted = lift_eval_walk(walk, "partial_mem_stk_write", /*attach_site_bundles=*/false);
    std::string verr;
    EXPECT_TRUE(lifted.module->verify(&verr)) << verr;
    const std::string ir_txt = lifted.module->to_ir_string();
    EXPECT_NE(ir_txt.find("karyo_cstack"), std::string::npos) << ir_txt;
    EXPECT_EQ(ir_txt.find(std::to_string(opts.stack_top & ~0xFFULL)), std::string::npos) << ir_txt;
    EXPECT_EQ(ir_txt.find(std::to_string(opts.stack_top >> 8)), std::string::npos) << ir_txt;
  }

  // Subtest D: `setz al` with `fork_on_setcc = true` over a concrete stack ptr in `rax` must not
  // leak synthetic upper bytes on either fork arm.
  {
    const std::vector<uint8_t> code = {
        0x48, 0x89, 0xE0,  // mov rax, rsp
        0x85, 0xC9,        // test ecx, ecx
        0x0F, 0x94, 0xC0,  // setz al
        0xC3,              // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.fresh_stack = true;
    opts.fork_policy.enable(ConcolicOptions::ForkTrigger::Setcc);
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    int ret_nodes = 0;
    for (const auto& n : walk.nodes()) {
      if (n.dead || n.term.kind != WalkTerminator::Kind::Return) continue;
      ++ret_nodes;
      EXPECT_FALSE(walk.graph().constant_of(n.term.return_value).has_value());
    }
    EXPECT_EQ(ret_nodes, 2);
    EvalLiftResult lifted = lift_eval_walk(walk, "setcc_partial_stk_ptr", /*attach_site_bundles=*/false);
    std::string verr;
    EXPECT_TRUE(lifted.module->verify(&verr)) << verr;
    const std::string ir_txt = lifted.module->to_ir_string();
    EXPECT_NE(ir_txt.find("karyo_cstack"), std::string::npos) << ir_txt;
    EXPECT_EQ(ir_txt.find(std::to_string(opts.stack_top & ~0xFFULL)), std::string::npos) << ir_txt;
  }

  // Subtest E: Partial sub-register read `mov eax, esp; ret` must materialize low 32 bits symbolically.
  {
    const std::vector<uint8_t> code = {
        0x89, 0xE0,  // mov eax, esp
        0xC3,        // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
    ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
    EXPECT_FALSE(walk.graph().constant_of(entry.term.return_value).has_value());
  }

  // Subtest F: Concrete stack pointer straddling a Constant/Mutable boundary partially clobbered
  // by `VirtualProtect` (`clobber_constant_memory = true`) must materialize surviving upper bytes.
  {
    constexpr VA straddle_va = 0x140002FFCULL;
    constexpr VA data_va = 0x140003000ULL;
    std::vector<uint8_t> text = {
        0x48, 0x83, 0xEC, 0x28,  // +0x00: sub rsp, 0x28
        0x48, 0xBA,              // +0x04: movabs rdx, 0x140002FFC
    };
    append_u64(text, straddle_va);
    text.insert(text.end(), {
                                0x48, 0x89, 0x22,              // +0x0E: mov [rdx], rsp
                                0xE8, 0xEA, 0x00, 0x00, 0x00,  // +0x11: call 0x140001100 (VirtualProtect)
                                0x48, 0xBA,                    // +0x16: movabs rdx, 0x140003000
                            });
    append_u64(text, data_va);
    text.insert(text.end(), {
                                0x8B, 0x02,              // mov eax, dword ptr [rdx]
                                0x48, 0x83, 0xC4, 0x28,  // add rsp, 0x28
                                0xC3,                    // ret
                            });
    text.resize(0x200, 0xCC);
    WalkHarness h(build_pe64(text, {}, std::vector<uint8_t>(0x40, 0)));
    h.ov.add_region(0x140002FF0ULL, std::vector<uint8_t>(0x10, 0), MemoryMutability::Constant, "adj_const");
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    opts.fresh_stack = true;
    opts.call_boundary.entry_end_va = base + 0x40;
    opts.call_boundary.external_ranges = {{base + 0x100, base + 0x200}};
    CallEffect vp;
    vp.symbol_name = "VirtualProtect";
    vp.arity = 4;
    vp.clobber_writable_image = false;
    opts.call_boundary.callee_effects[base + 0x100] = vp;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    int ret_nodes = 0;
    for (const auto& n : walk.nodes()) {
      if (n.dead || n.term.kind != WalkTerminator::Kind::Return) continue;
      ++ret_nodes;
      EXPECT_FALSE(walk.graph().constant_of(n.term.return_value).has_value());
    }
    EXPECT_EQ(ret_nodes, 1);
  }
}

TEST(EvalWalkTest, TwoValStackStoreAlign32DoesNotSubstituteStackBase) {
  constexpr VA base = 0x140001000ULL;
  // Store 0x11223344 at [rsp - 0x48]; compute rdx = ((rsp - 0x28) - ((ecx & 1) << 5)) & -32;
  // store 0x99 to [rdx]; reload [rsp - 0x48].
  // Because `and rdx, -32` depends on bit 4 of `%karyo_cstack`, `expand_addr_for_two_val` must NOT
  // substitute synthetic `stack_base` or emit a 2-val MidBlockFork, and `[rsp - 0x48]` (hit when
  // `%karyo_cstack % 32 == 16`) must be invalidated rather than folded to 0x11223344.
  const std::vector<uint8_t> code = {
      0xC7, 0x44, 0x24, 0xB8, 0x44, 0x33, 0x22, 0x11,  // mov dword ptr [rsp-0x48], 0x11223344
      0x89, 0xC8,                                      // mov eax, ecx
      0x83, 0xE0, 0x01,                                // and eax, 1
      0xC1, 0xE0, 0x05,                                // shl eax, 5
      0x48, 0x8D, 0x54, 0x24, 0xD8,                    // lea rdx, [rsp-0x28]
      0x48, 0x29, 0xC2,                                // sub rdx, rax
      0x48, 0x83, 0xE2, 0xE0,                          // and rdx, -32
      0xC7, 0x02, 0x99, 0x00, 0x00, 0x00,              // mov dword ptr [rdx], 0x99
      0x8B, 0x44, 0x24, 0xB8,                          // mov eax, dword ptr [rsp-0x48]
      0xC3,                                            // ret
  };
  WalkHarness h(build_pe64(code, {}));
  ConcolicOptions opts;
  opts.entry_va = base;
  opts.num_args = 1;
  opts.fresh_stack = true;
  opts.indirect.finite_domain = true;
  opts.memory.symbolic_store_invalidates_stack = true;
  EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
  EvalWalk walk(env);
  walk.run();

  EXPECT_EQ(walk.nodes_emitted(), 1u);
  const WalkNode& entry = walk.nodes()[walk.entry_node_id()];
  ASSERT_EQ(entry.term.kind, WalkTerminator::Kind::Return);
  EXPECT_FALSE(walk.graph().constant_of(entry.term.return_value).has_value());
}

TEST(EvalWalkTest, ClobberWritableImageInvalidatesUntouchedDataUnderDefaultOptions) {
  constexpr VA base = 0x140001000ULL;
  constexpr VA data_va = 0x140003000ULL;
  constexpr uint64_t kDataVal = 0xCAFEBABE12345678ULL;
  std::vector<uint8_t> data;
  append_u64(data, kDataVal);

  // Subtest A: External call with `clobber_writable_image = true` invalidates untouched `.data`
  // even when default `symbolic_store_invalidates_writable == false`.
  {
    std::vector<uint8_t> text = {
        0x48, 0x83, 0xEC, 0x28,        // sub rsp, 0x28
        0xE8, 0xF7, 0x00, 0x00, 0x00,  // call 0x140001100
        0x48, 0xBA,                    // movabs rdx, 0x140003000
    };
    append_u64(text, data_va);
    text.insert(text.end(), {
                                0x48, 0x8B, 0x02,        // mov rax, [rdx]
                                0x48, 0x83, 0xC4, 0x28,  // add rsp, 0x28
                                0xC3,                    // ret
                            });
    text.resize(0x200, 0xCC);
    WalkHarness h(build_pe64(text, {}, data));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    opts.memory.writable_image_unknown = false;
    opts.memory.symbolic_store_invalidates_writable = false;
    opts.call_boundary.entry_end_va = base + 0x40;
    opts.call_boundary.external_ranges = {{base + 0x100, base + 0x200}};
    CallEffect ce;
    ce.symbol_name = "mutates_globals";
    ce.arity = 0;
    ce.clobber_writable_image = true;
    opts.call_boundary.callee_effects[base + 0x100] = ce;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    int ret_nodes = 0;
    bool saw_data_load = false;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      for (const auto& eff : n.effects) {
        if (eff.kind == EvalEffect::Kind::Load && walk.graph().constant_of(eff.addr) == data_va) {
          saw_data_load = true;
        }
      }
      if (n.term.kind == WalkTerminator::Kind::Return) {
        ++ret_nodes;
        EXPECT_FALSE(walk.graph().constant_of(n.term.return_value).has_value());
      }
    }
    EXPECT_EQ(ret_nodes, 1);
    EXPECT_TRUE(saw_data_load);
  }

  // Subtest B: `syscall` (`SysInsn`) invalidates untouched `.data` under default options.
  {
    std::vector<uint8_t> code = {
        0x0F, 0x05,  // syscall
        0x48, 0xBA,  // movabs rdx, 0x140003000
    };
    append_u64(code, data_va);
    code.insert(code.end(), {0x48, 0x8B, 0x02, 0xC3});  // mov rax, [rdx]; ret
    WalkHarness h(build_pe64(code, {}, data));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    opts.memory.writable_image_unknown = false;
    opts.memory.symbolic_store_invalidates_writable = false;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    int ret_nodes = 0;
    bool saw_sys = false;
    bool saw_load_after_sys = false;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      for (const auto& eff : n.effects) {
        if (eff.kind == EvalEffect::Kind::SysInsn ||
            (eff.kind == EvalEffect::Kind::OpaqueUserop && eff.userop_name == "syscall")) {
          saw_sys = true;
        }
        if (eff.kind == EvalEffect::Kind::Load && walk.graph().constant_of(eff.addr) == data_va) {
          saw_load_after_sys = true;
        }
      }
      if (n.term.kind == WalkTerminator::Kind::Return) {
        ++ret_nodes;
        EXPECT_FALSE(walk.graph().constant_of(n.term.return_value).has_value());
      }
    }
    EXPECT_EQ(ret_nodes, 1);
    EXPECT_TRUE(saw_sys);
    EXPECT_TRUE(saw_load_after_sys);
  }
}

TEST(EvalWalkTest, ClobberConstantMemoryInvalidatesRdataLoadsAndLuts) {
  constexpr VA base = 0x140001000ULL;
  constexpr VA rdata_va = 0x140002000ULL;
  constexpr VA rdata_lut_va = 0x140002020ULL;
  constexpr uint64_t kRdataVal = 0x1122334455667788ULL;

  std::vector<uint8_t> rdata(0x40, 0);
  std::memcpy(rdata.data(), &kRdataVal, 8);
  for (uint8_t i = 0; i < 16; ++i) {
    rdata[0x20 + i] = static_cast<uint8_t>(0xA0 + i);
  }

  // Subtest A: `WriteProcessMemory` invalidates subsequent concrete `.rdata` loads.
  {
    std::vector<uint8_t> text = {
        0x48, 0x83, 0xEC, 0x28,        // sub rsp, 0x28
        0xE8, 0xF7, 0x00, 0x00, 0x00,  // call 0x140001100
        0x48, 0xBA,                    // movabs rdx, 0x140002000
    };
    append_u64(text, rdata_va);
    text.insert(text.end(), {0x48, 0x8B, 0x02, 0x48, 0x83, 0xC4, 0x28, 0xC3});
    text.resize(0x200, 0xCC);
    WalkHarness h(build_pe64(text, rdata));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    opts.call_boundary.entry_end_va = base + 0x40;
    opts.call_boundary.external_ranges = {{base + 0x100, base + 0x200}};
    CallEffect ce;
    ce.symbol_name = "WriteProcessMemory";
    ce.arity = 5;
    opts.call_boundary.callee_effects[base + 0x100] = ce;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    int ret_nodes = 0;
    bool saw_rdata_load = false;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      for (const auto& eff : n.effects) {
        if (eff.kind == EvalEffect::Kind::Load && walk.graph().constant_of(eff.addr) == rdata_va) {
          saw_rdata_load = true;
        }
      }
      if (n.term.kind == WalkTerminator::Kind::Return) {
        ++ret_nodes;
        EXPECT_FALSE(walk.graph().constant_of(n.term.return_value).has_value());
      }
    }
    EXPECT_EQ(ret_nodes, 1);
    EXPECT_TRUE(saw_rdata_load);
  }

  // Subtest B: Explicit `clobber_constant_memory = true` disables `kImageLoad` on post-call
  // symbolic `.rdata` LUT loads, whereas `clobber_constant_memory = false` keeps `kImageLoad`.
  {
    std::vector<uint8_t> text = {
        0x48, 0x83, 0xEC, 0x28,        // sub rsp, 0x28
        0x49, 0x89, 0xCC,              // mov r12, rcx
        0x49, 0x83, 0xE4, 0x0F,        // and r12, 0x0F
        0xE8, 0xF0, 0x00, 0x00, 0x00,  // call 0x140001100
        0x48, 0xBA,                    // movabs rdx, 0x140002020
    };
    append_u64(text, rdata_lut_va);
    text.insert(text.end(), {
                                0x42, 0x0F, 0xB6, 0x04, 0x22,  // movzx eax, byte ptr [rdx + r12]
                                0x48, 0x83, 0xC4, 0x28,        // add rsp, 0x28
                                0xC3,                          // ret
                            });
    text.resize(0x200, 0xCC);
    WalkHarness h(build_pe64(text, rdata));

    // Clobbering call: must emit ordered `EvalEffect::Load` (no `kImageLoad`).
    {
      ConcolicOptions opts;
      opts.entry_va = base;
      opts.num_args = 1;
      opts.indirect.finite_domain = true;
      opts.indirect.image_loads_in_walk = true;
      opts.call_boundary.entry_end_va = base + 0x40;
      opts.call_boundary.external_ranges = {{base + 0x100, base + 0x200}};
      CallEffect ce;
      ce.symbol_name = "custom_smc";
      ce.arity = 1;
      ce.clobber_constant_memory = true;
      opts.call_boundary.callee_effects[base + 0x100] = ce;

      EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
      EvalWalk walk(env);
      walk.run();

      bool saw_lut_load = false;
      for (const auto& n : walk.nodes()) {
        if (n.dead) continue;
        for (const auto& eff : n.effects) {
          if (eff.kind == EvalEffect::Kind::Load && eff.size == 1) saw_lut_load = true;
        }
        if (n.term.kind == WalkTerminator::Kind::Return) {
          EXPECT_FALSE(walk.facts().values(walk.expand_for_facts(n.term.return_value), 16).has_value());
        }
      }
      EXPECT_TRUE(saw_lut_load);
    }

    // Non-clobbering call: keeps `kImageLoad` and finite domain `{0xA0..0xAF}`.
    {
      ConcolicOptions opts;
      opts.entry_va = base;
      opts.num_args = 1;
      opts.indirect.finite_domain = true;
      opts.indirect.image_loads_in_walk = true;
      opts.call_boundary.entry_end_va = base + 0x40;
      opts.call_boundary.external_ranges = {{base + 0x100, base + 0x200}};
      CallEffect ce;
      ce.symbol_name = "safe_helper";
      ce.arity = 1;
      ce.clobber_constant_memory = false;
      opts.call_boundary.callee_effects[base + 0x100] = ce;

      EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
      EvalWalk walk(env);
      walk.run();

      bool saw_lut_load = false;
      bool saw_lut_domain = false;
      for (const auto& n : walk.nodes()) {
        if (n.dead) continue;
        for (const auto& eff : n.effects) {
          if (eff.kind == EvalEffect::Kind::Load && eff.size == 1) saw_lut_load = true;
        }
        if (n.term.kind == WalkTerminator::Kind::Return) {
          auto vals = walk.facts().values(walk.expand_for_facts(n.term.return_value), 16);
          ASSERT_TRUE(vals.has_value());
          EXPECT_EQ(vals->size(), 16u);
          saw_lut_domain = true;
        }
      }
      EXPECT_FALSE(saw_lut_load);
      EXPECT_TRUE(saw_lut_domain);
    }
  }

  // Subtest C: Diamond join propagates `constant_memory_invalidated` when only one arm calls
  // `VirtualProtect`, so post-join `.rdata` load must not fold.
  {
    std::vector<uint8_t> text = {
        0x48, 0x83, 0xEC, 0x28,              // +0x00: sub rsp, 0x28
        0x85, 0xC9,                          // +0x04: test ecx, ecx
        0x0F, 0x84, 0x05, 0x00, 0x00, 0x00,  // +0x06: jz +0x05 (va_join @ +0x11)
        0xE8, 0xEF, 0x00, 0x00, 0x00,        // +0x0C: call 0x140001100
        0x48, 0xBA,                          // +0x11: movabs rdx, 0x140002000
    };
    append_u64(text, rdata_va);
    text.insert(text.end(), {0x48, 0x8B, 0x02, 0x48, 0x83, 0xC4, 0x28, 0xC3});
    text.resize(0x200, 0xCC);
    WalkHarness h(build_pe64(text, rdata));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.call_boundary.entry_end_va = base + 0x40;
    opts.call_boundary.external_ranges = {{base + 0x100, base + 0x200}};
    CallEffect vp;
    vp.symbol_name = "VirtualProtect";
    vp.arity = 4;
    opts.call_boundary.callee_effects[base + 0x100] = vp;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    const VA va_join = base + 0x11;
    const WalkNode* join_node = nullptr;
    for (const auto& n : walk.nodes()) {
      if (!n.dead && n.key.is_block_entry() && n.addr == va_join) join_node = &n;
    }
    ASSERT_NE(join_node, nullptr);
    EXPECT_TRUE(join_node->entry_meta.constant_memory_invalidated);
    ASSERT_EQ(join_node->term.kind, WalkTerminator::Kind::Return);
    EXPECT_FALSE(walk.graph().constant_of(join_node->term.return_value).has_value());
    bool saw_rdata_load = false;
    for (const auto& eff : join_node->effects) {
      if (eff.kind == EvalEffect::Kind::Load && walk.graph().constant_of(eff.addr) == rdata_va) {
        saw_rdata_load = true;
      }
    }
    EXPECT_TRUE(saw_rdata_load);
  }

  // Subtest D: `syscall` (`SysInsn`) invalidates subsequent concrete `.rdata` loads.
  {
    std::vector<uint8_t> code = {
        0x0F, 0x05,  // syscall
        0x48, 0xBA,  // movabs rdx, 0x140002000
    };
    append_u64(code, rdata_va);
    code.insert(code.end(), {0x48, 0x8B, 0x02, 0xC3});
    WalkHarness h(build_pe64(code, rdata));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();

    int ret_nodes = 0;
    bool saw_sys = false;
    bool saw_load_after_sys = false;
    for (const auto& n : walk.nodes()) {
      if (n.dead) continue;
      for (const auto& eff : n.effects) {
        if (eff.kind == EvalEffect::Kind::SysInsn ||
            (eff.kind == EvalEffect::Kind::OpaqueUserop && eff.userop_name == "syscall")) {
          saw_sys = true;
        }
        if (eff.kind == EvalEffect::Kind::Load && walk.graph().constant_of(eff.addr) == rdata_va) {
          saw_load_after_sys = true;
        }
      }
      if (n.term.kind == WalkTerminator::Kind::Return) {
        ++ret_nodes;
        EXPECT_FALSE(walk.graph().constant_of(n.term.return_value).has_value());
      }
    }
    EXPECT_EQ(ret_nodes, 1);
    EXPECT_TRUE(saw_sys);
    EXPECT_TRUE(saw_load_after_sys);
  }
}

TEST(EvalWalkTest, CallerStackBaseIsolationAndTwoValFork) {
  constexpr VA base = 0x140001000ULL;

  // Subtest A: Caller-stack address arithmetic (`[rsp+0x28] + rcx`) must anchor to
  // `llvm.addressofreturnaddress()` (`karyo_caller_stack_base`), never OOB `%karyo_cstack`.
  {
    const std::vector<uint8_t> code = {
        0x48, 0x8D, 0x44, 0x24, 0x28,  // lea rax, [rsp+0x28]
        0x48, 0x01, 0xC8,              // add rax, rcx
        0xC3,                          // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    auto lifted = lift_eval_walk(walk, "caller_stack_ptr_arith");
    ASSERT_NE(lifted.module, nullptr);
    std::string err;
    ASSERT_TRUE(lifted.module->verify(&err)) << err << "\n" << lifted.module->to_ir_string();
    const std::string ir = lifted.module->to_ir_string();
    EXPECT_NE(ir.find("llvm.addressofreturnaddress"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("karyo_cstack_base"), std::string::npos) << ir;
  }

  // Subtest B: Caller-stack pointer (`[rsp+0x28]`) must NOT fold low-4-bit alignment masks
  // because `addressofreturnaddress()` is not 16-byte aligned.
  {
    const std::vector<uint8_t> code = {
        0x48, 0x8D, 0x44, 0x24, 0x28,  // lea rax, [rsp+0x28]
        0x48, 0x83, 0xE0, 0x0F,        // and rax, 0x0F
        0xC3,                          // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    bool saw_ret = false;
    for (const WalkNode& n : walk.nodes()) {
      if (n.term.kind == WalkTerminator::Kind::Return) {
        saw_ret = true;
        EXPECT_FALSE(walk.graph().constant_of(n.term.return_value).has_value());
      }
    }
    EXPECT_TRUE(saw_ret);
    auto lifted = lift_eval_walk(walk, "caller_stack_align_nofold");
    ASSERT_NE(lifted.module, nullptr);
    std::string err;
    ASSERT_TRUE(lifted.module->verify(&err)) << err << "\n" << lifted.module->to_ir_string();
    EXPECT_NE(lifted.module->to_ir_string().find("llvm.addressofreturnaddress"), std::string::npos);
  }

  // Subtest C: Two-value load fork between two caller-stack slots (`[rsp+0x28]` vs `[rsp+0x30]`)
  // must emit its branch condition against `karyo_caller_stack_base`, never a raw synthetic stack VA.
  {
    const std::vector<uint8_t> code = {
        0x48, 0xC7, 0x44, 0x24, 0x28, 0x11, 0x11, 0x00, 0x00,  // mov qword ptr [rsp+0x28], 0x1111
        0x48, 0xC7, 0x44, 0x24, 0x30, 0x22, 0x22, 0x00, 0x00,  // mov qword ptr [rsp+0x30], 0x2222
        0x4C, 0x8D, 0x44, 0x24, 0x28,                          // lea r8, [rsp+0x28]
        0x4C, 0x8D, 0x4C, 0x24, 0x30,                          // lea r9, [rsp+0x30]
        0x48, 0x85, 0xC9,                                      // test rcx, rcx
        0x4D, 0x0F, 0x45, 0xC1,                                // cmovne r8, r9
        0x49, 0x8B, 0x00,                                      // mov rax, [r8]
        0xC3,                                                  // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.fresh_stack = true;
    opts.fork_policy.enable(ConcolicOptions::ForkTrigger::TwoValLoad);
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    auto lifted = lift_eval_walk(walk, "caller_stack_two_val_fork");
    ASSERT_NE(lifted.module, nullptr);
    std::string err;
    ASSERT_TRUE(lifted.module->verify(&err)) << err << "\n" << lifted.module->to_ir_string();
    const std::string ir = lifted.module->to_ir_string();
    const std::string synth_arg5 = std::to_string(opts.stack_top + 0x28ULL);
    const std::string synth_arg6 = std::to_string(opts.stack_top + 0x30ULL);
    EXPECT_EQ(ir.find(synth_arg5), std::string::npos) << ir;
    EXPECT_EQ(ir.find(synth_arg6), std::string::npos) << ir;
    EXPECT_NE(ir.find("4369"), std::string::npos) << ir;  // 0x1111
    EXPECT_NE(ir.find("8738"), std::string::npos) << ir;  // 0x2222
    EXPECT_NE(ir.find("llvm.addressofreturnaddress"), std::string::npos) << ir;
  }

  // Subtest D: Cross-base sum `local + caller` (`(&local) + (&arg5) - (stack_top + 0x28)`)
  // selected against another local slot must NOT substitute both bases in `expand_addr_with_align16_sb`
  // (must neither fork a bogus 2-value store nor narrow stack invalidation to `[rsp-8]`).
  {
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.fresh_stack = true;
    opts.indirect.finite_domain = true;
    opts.indirect.max_rounds = 4;
    const uint64_t sub_const = opts.stack_top + 0x28ULL;
    std::vector<uint8_t> code = {
        0x48, 0xC7, 0x44, 0x24, 0xE0, 0xAA, 0x00, 0x00, 0x00,  // mov qword ptr [rsp-0x20], 0xAA
        0x48, 0x8D, 0x44, 0x24, 0xF8,                          // lea rax, [rsp-8]
        0x48, 0x8D, 0x54, 0x24, 0x28,                          // lea rdx, [rsp+0x28]
        0x48, 0x01, 0xD0,                                      // add rax, rdx
        0x49, 0xBA,                                            // movabs r10, stack_top + 0x28
    };
    append_u64(code, sub_const);
    code.insert(code.end(), {
                                0x4C, 0x29, 0xD0,                    // sub rax, r10
                                0x48, 0x8D, 0x5C, 0x24, 0xF0,        // lea rbx, [rsp-0x10]
                                0x48, 0x85, 0xC9,                    // test rcx, rcx
                                0x48, 0x0F, 0x45, 0xC3,              // cmovne rax, rbx
                                0xC7, 0x00, 0x63, 0x00, 0x00, 0x00,  // mov dword ptr [rax], 99
                                0x48, 0x8B, 0x44, 0x24, 0xE0,        // mov rax, [rsp-0x20]
                                0xC3,                                // ret
                            });
    WalkHarness h(build_pe64(code, {}));
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    int ret_nodes = 0;
    for (const WalkNode& n : walk.nodes()) {
      if (n.dead) continue;
      // Must NOT split into a bogus two-value store fork (single straight-line node).
      EXPECT_NE(n.term.kind, WalkTerminator::Kind::CondBranch);
      if (n.term.kind == WalkTerminator::Kind::Return) {
        ++ret_nodes;
        // `[rsp-0x20]` must be conservatively invalidated (NOT folded to stale 0xAA).
        EXPECT_FALSE(walk.graph().constant_of(n.term.return_value).has_value());
      }
    }
    EXPECT_EQ(ret_nodes, 1);
  }
}

TEST(EvalWalkTest, OpaqueInsnReturnSlotGuards) {
  constexpr VA base = 0x140001000ULL;

  // Subtest A: `stmxcsr [rsp]` (`writes_mem == true`) can overwrite `[stack_top]`, so `ret`
  // must NOT silently reuse the entry `sentinel_va`.
  {
    const std::vector<uint8_t> code = {
        0x0F, 0xAE, 0x1C, 0x24,  // stmxcsr [rsp]
        0xC3,                    // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    bool saw_ret = false;
    bool saw_open = false;
    for (const WalkNode& n : walk.nodes()) {
      if (n.term.kind == WalkTerminator::Kind::Return) saw_ret = true;
      if (n.term.kind == WalkTerminator::Kind::OpenIndirect) saw_open = true;
    }
    EXPECT_FALSE(saw_ret);
    EXPECT_TRUE(saw_open);
  }

  // Subtest B: `mov rsi, rsp; syscall; ret` passes a stack pointer in a non-SP register, so
  // `[stack_top]` must NOT be exempted from invalidation.
  {
    const std::vector<uint8_t> code = {
        0x48, 0x89, 0xE6,  // mov rsi, rsp
        0x0F, 0x05,        // syscall
        0xC3,              // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    bool saw_ret = false;
    bool saw_open = false;
    for (const WalkNode& n : walk.nodes()) {
      if (n.term.kind == WalkTerminator::Kind::Return) saw_ret = true;
      if (n.term.kind == WalkTerminator::Kind::OpenIndirect) saw_open = true;
    }
    EXPECT_FALSE(saw_ret);
    EXPECT_TRUE(saw_open);
  }

  // Subtest C: If `[stack_top]` holds a concrete stack pointer when an opaque instruction runs,
  // clearing `mem_stack_ptr` must also invalidate `[stack_top]` rather than leaking raw synthetic VA bytes.
  {
    const std::vector<uint8_t> code = {
        0x48, 0x8D, 0x44, 0x24, 0xF8,  // lea rax, [rsp-8]
        0x48, 0x89, 0x04, 0x24,        // mov [rsp], rax
        0x0F, 0x05,                    // syscall
        0x48, 0x8B, 0x04, 0x24,        // mov rax, [rsp]
        0xC3,                          // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    auto lifted = lift_eval_walk(walk, "opaque_ret_slot_no_va_leak");
    ASSERT_NE(lifted.module, nullptr);
    const std::string ir = lifted.module->to_ir_string();
    EXPECT_EQ(ir.find(std::to_string(opts.stack_top - 8ULL)), std::string::npos) << ir;
  }
}

TEST(EvalWalkTest, MultiLeafStackAddrProofAndOutOfFrameCanonicalCollapse) {
  constexpr VA base = 0x140001000ULL;

  // Subtest A: Multi-leaf correlated obfuscated stack address where both arms equal `[rsp - 0x10]`
  // (`addr = ((rsp + zext(rcx == 0) * K) + (rcx == 0 ? (-K - 0x10) : -0x10))`), used for a store
  // followed by a concrete reload of `[rsp - 0x10]`. `resolve_mem_va` must prove `addr == rsp - 0x10`
  // via multi-leaf Bitwuzla proof so `[rsp - 0x10]` forwards `0x1337` cleanly.
  {
    // K = 0x1122334455667788; -K - 0x10 = 0xEEDDCCBBAA998868; -0x10 = 0xFFFFFFFFFFFFFFF0
    const std::vector<uint8_t> code = {
        0x31, 0xC0,                                                  // xor eax, eax
        0x48, 0x85, 0xC9,                                            // test rcx, rcx
        0x0F, 0x94, 0xC0,                                            // sete al
        0x48, 0xBA, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11,  // mov rdx, K
        0x48, 0x0F, 0xAF, 0xD0,                                      // imul rdx, rax
        0x48, 0x01, 0xE2,                                            // add rdx, rsp
        0x49, 0xB8, 0xF0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,  // mov r8, -0x10
        0x49, 0xB9, 0x68, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE,  // mov r9, -K - 0x10
        0x48, 0x85, 0xC0,                                            // test rax, rax
        0x4D, 0x0F, 0x45, 0xC1,                                      // cmovne r8, r9
        0x4C, 0x01, 0xC2,                                            // add rdx, r8
        0x48, 0xC7, 0x02, 0x37, 0x13, 0x00, 0x00,                    // mov qword ptr [rdx], 0x1337
        0x48, 0x8B, 0x44, 0x24, 0xF0,                                // mov rax, [rsp - 0x10]
        0xC3,                                                        // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    int ret_nodes = 0;
    for (const WalkNode& n : walk.nodes()) {
      if (n.term.kind == WalkTerminator::Kind::Return) {
        ++ret_nodes;
        EXPECT_EQ(walk.graph().constant_of(n.term.return_value), std::optional<uint64_t>{0x1337ULL});
      }
    }
    EXPECT_EQ(ret_nodes, 1);
  }

  // Subtest B: Out-of-frame bit-split stack pointer (`((rsp >> 42) << 42) | (rsp & 0x3FFFFFFFFFF) - K`),
  // later re-added with `K - 0x10`: `try_prove_align16_stack_or_const` collapses the out-of-frame
  // intermediate to canonical `stack_base_val - K` without storing any synthetic out-of-frame VA,
  // and recovers `[rsp - 0x10]` cleanly.
  {
    // K = 0x2233445566778899; K - 0x10 = 0x2233445566778889; low42 = 0x000003FFFFFFFFFF
    const std::vector<uint8_t> code = {
        0x48, 0x89, 0xE0,                                            // mov rax, rsp
        0x48, 0xC1, 0xE8, 0x2A,                                      // shr rax, 42
        0x48, 0xC1, 0xE0, 0x2A,                                      // shl rax, 42
        0x48, 0xBA, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x03, 0x00, 0x00,  // mov rdx, 0x3FFFFFFFFFF
        0x48, 0x21, 0xE2,                                            // and rdx, rsp
        0x48, 0x09, 0xD0,                                            // or rax, rdx
        0x48, 0xB9, 0x99, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22,  // mov rcx, K
        0x48, 0x29, 0xC8,                                            // sub rax, rcx
        0x48, 0xB9, 0x89, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22,  // mov rcx, K - 0x10
        0x48, 0x01, 0xC8,                                            // add rax, rcx
        0x48, 0xC7, 0x00, 0x42, 0x24, 0x00, 0x00,                    // mov qword ptr [rax], 0x2442
        0x48, 0x8B, 0x44, 0x24, 0xF0,                                // mov rax, [rsp - 0x10]
        0xC3,                                                        // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.fresh_stack = true;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    int ret_nodes = 0;
    for (const WalkNode& n : walk.nodes()) {
      if (n.term.kind == WalkTerminator::Kind::Return) {
        ++ret_nodes;
        EXPECT_EQ(walk.graph().constant_of(n.term.return_value), std::optional<uint64_t>{0x2442ULL});
      }
    }
    EXPECT_EQ(ret_nodes, 1);
  }
}

TEST(EvalWalkTest, IndirectCallArityInferenceAndClobberTrim) {
  constexpr VA base = 0x140001000ULL;
  constexpr VA base32 = 0x00401000ULL;

  auto find_non_intrinsic_calls = [](const llvm::Function& fn) {
    std::vector<const llvm::CallInst*> out;
    for (const llvm::BasicBlock& bb : fn) {
      for (const llvm::Instruction& inst : bb) {
        if (const auto* ci = llvm::dyn_cast<llvm::CallInst>(&inst)) {
          if (const llvm::Function* callee = ci->getCalledFunction()) {
            if (callee->isIntrinsic() || intrinsics::classify(callee->getName()) != intrinsics::Kind::None) continue;
          }
          out.push_back(ci);
        }
      }
    }
    return out;
  };

  auto count_live_clobber_reg_calls = [](const llvm::Module& mod) {
    size_t count = 0;
    for (const llvm::Function& f : mod) {
      if (!f.getName().starts_with(intrinsics::kClobberRegPrefix)) continue;
      for (const llvm::User* u : f.users()) {
        if (llvm::isa<llvm::CallBase>(u)) ++count;
      }
    }
    return count;
  };

  // Subtest A: Back-to-back indirect Win64 calls after stack-pointer clobber (`Opaque`) + `emit_coff_object()`.
  // Call #1 passes `lea rdx, [rsp+0x20]` (`sp_at_call + 0x28`), clobbering `[sp_at_call+0x28 .. stack_top)`
  // to `Opaque` and clobbering `rcx, rdx, r8, r9` with `CallClobberReg`.
  // Call #2 sets `rcx = rax; edx = 1; call rbx` with ZERO `site_effects`: must get arity 2 (not 32, not 4),
  // leave zero live `@karyo.intrinsic.clobber_reg` calls, and compile cleanly via `emit_coff_object()`.
  for (uint32_t caller_num_args : {2u, 4u}) {
    const std::vector<uint8_t> code = {
        0x53,                                      // push rbx
        0x48, 0x81, 0xEC, 0x00, 0x01, 0x00, 0x00,  // sub rsp, 0x100
        0x48, 0x8B, 0x59, 0x08,                    // mov rbx, [rcx+8]
        0x48, 0x8B, 0x01,                          // mov rax, [rcx]
        0x48, 0x8D, 0x54, 0x24, 0x20,              // lea rdx, [rsp+0x20]
        0xFF, 0xD0,                                // call rax
        0x48, 0x89, 0xC1,                          // mov rcx, rax
        0xBA, 0x01, 0x00, 0x00, 0x00,              // mov edx, 1
        0xFF, 0xD3,                                // call rbx
        0x48, 0x81, 0xC4, 0x00, 0x01, 0x00, 0x00,  // add rsp, 0x100
        0x5B,                                      // pop rbx
        0xC3,                                      // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = caller_num_args;
    opts.post_opt.level = ConcolicOptLevel::Full;

    ConcolicReport rep = explorer.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    std::string verr;
    EXPECT_TRUE(rep.module->verify(&verr)) << verr << "\n" << rep.module->to_ir_string();
    EXPECT_EQ(rep.vm_exits, 1u);
    EXPECT_EQ(count_live_clobber_reg_calls(rep.module->module()), 0u) << rep.module->to_ir_string();

    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 2u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->arg_size(), caller_num_args) << rep.module->to_ir_string();
    EXPECT_EQ(calls[1]->arg_size(), 2u) << rep.module->to_ir_string();

    std::vector<uint8_t> coff;
    EXPECT_NO_THROW(coff = rep.module->emit_coff_object()) << rep.module->to_ir_string();
    EXPECT_FALSE(coff.empty());
  }

  // Subtest B: High-arity caller (`num_args = 6`) making non-tail indirect calls must NOT inherit `min_arity = 6`.
  {
    const std::vector<uint8_t> code = {
        0x53,                    // push rbx
        0x48, 0x83, 0xEC, 0x40,  // sub rsp, 0x40
        0x48, 0x8B, 0x59, 0x08,  // mov rbx, [rcx+8]
        0x48, 0x8B, 0x01,        // mov rax, [rcx]
        0xFF, 0xD0,              // call rax (Call #1: arity 4, NOT 6)
        0x48, 0x89, 0xC1,        // mov rcx, rax
        0xFF, 0xD3,              // call rbx (Call #2: 1-arg indirect call -> arity 1, NOT 6)
        0x48, 0x83, 0xC4, 0x40,  // add rsp, 0x40
        0x5B,                    // pop rbx
        0xC3,                    // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 6;
    opts.post_opt.level = ConcolicOptLevel::Full;

    ConcolicReport rep = explorer.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 2u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->arg_size(), 4u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[1]->arg_size(), 1u) << rep.module->to_ir_string();
    EXPECT_EQ(count_live_clobber_reg_calls(rep.module->module()), 0u);
    EXPECT_NO_THROW(static_cast<void>(rep.module->emit_coff_object()));
  }

  // Subtest C: Caller with `num_args = 1`:
  //   (1) 1-arg indirect `call rax` trims trailing untouched `EntryReg`s `rdx, r8, r9` -> arity 1 + COFF compiles.
  //   (2) Explicit copy of another `EntryReg` (`mov rdx, rbx`) must NOT trim `rdx` -> arity 2.
  //   (3) Non-trailing gap (`mov r8d, 5`, leaving `rdx` untouched) stops at `r8` -> arity 3.
  {
    const std::vector<uint8_t> code1 = {
        0x48, 0x83, 0xEC, 0x28,        // sub rsp, 0x28
        0x48, 0x8B, 0x01,              // mov rax, [rcx]
        0xB9, 0x11, 0x00, 0x00, 0x00,  // mov ecx, 0x11
        0xFF, 0xD0,                    // call rax
        0x48, 0x83, 0xC4, 0x28,        // add rsp, 0x28
        0xC3,                          // ret
    };
    WalkHarness h(build_pe64(code1, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->arg_size(), 1u) << rep.module->to_ir_string();
    EXPECT_NO_THROW(static_cast<void>(rep.module->emit_coff_object())) << rep.module->to_ir_string();
  }
  {
    const std::vector<uint8_t> code_copy_entry = {
        0x48, 0x83, 0xEC, 0x28,  // sub rsp, 0x28
        0x48, 0x8B, 0x01,        // mov rax, [rcx]
        0x48, 0x89, 0xDA,        // mov rdx, rbx (EntryReg from RBX, NOT untouched RDX!)
        0xFF, 0xD0,              // call rax
        0x48, 0x83, 0xC4, 0x28,  // add rsp, 0x28
        0xC3,                    // ret
    };
    WalkHarness h(build_pe64(code_copy_entry, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->arg_size(), 2u) << rep.module->to_ir_string();
  }
  {
    const std::vector<uint8_t> code_gap = {
        0x48, 0x83, 0xEC, 0x28,              // sub rsp, 0x28
        0x48, 0x8B, 0x01,                    // mov rax, [rcx]
        0x41, 0xB8, 0x05, 0x00, 0x00, 0x00,  // mov r8d, 5 (gap in RDX!)
        0xFF, 0xD0,                          // call rax
        0x48, 0x83, 0xC4, 0x28,              // add rsp, 0x28
        0xC3,                                // ret
    };
    WalkHarness h(build_pe64(code_gap, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->arg_size(), 3u) << rep.module->to_ir_string();
  }

  // Subtest D: Genuine caller-written 5th stack arg (`[rsp+0x20]` == `[sp_at_call+0x28]`) still infers arity 5.
  {
    const std::vector<uint8_t> code = {
        0x48, 0x83, 0xEC, 0x38,                                // sub rsp, 0x38
        0x48, 0x8B, 0x01,                                      // mov rax, [rcx]
        0x48, 0xC7, 0x44, 0x24, 0x20, 0x55, 0x00, 0x00, 0x00,  // mov qword ptr [rsp+0x20], 0x55
        0xFF, 0xD0,                                            // call rax
        0x48, 0x83, 0xC4, 0x38,                                // add rsp, 0x38
        0xC3,                                                  // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 4;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->arg_size(), 5u) << rep.module->to_ir_string();
    auto* arg4 = llvm::dyn_cast<llvm::ConstantInt>(calls[0]->getArgOperand(4));
    ASSERT_NE(arg4, nullptr);
    EXPECT_EQ(arg4->getZExtValue(), 0x55ULL);
  }

  // Subtest E: `max_inferred_call_arity` caps inferred arity (`4` and `2`), NEVER clamping explicit `site_effects`
  // or x86 `stdcall_pop_bytes`.
  {
    // Caller initializes locals at `[rsp+0x20..+0x50)` before indirect `call rax`.
    std::vector<uint8_t> code = {
        0x48, 0x83, 0xEC, 0x68,  // sub rsp, 0x68
        0x48, 0x8B, 0x01,        // mov rax, [rcx]
    };
    for (int i = 0; i < 6; ++i) {
      const uint8_t disp = static_cast<uint8_t>(0x20 + i * 8);
      code.insert(code.end(), {0x48, 0xC7, 0x44, 0x24, disp, static_cast<uint8_t>(0x10 + i), 0x00, 0x00, 0x00});
    }
    const VA call_va = base + code.size();
    code.insert(code.end(), {
                                0xFF, 0xD0,              // call rax
                                0x48, 0x83, 0xC4, 0x68,  // add rsp, 0x68
                                0xC3,                    // ret
                            });

    auto run_with = [&](uint32_t max_inf, std::optional<CallEffect> seff) -> unsigned {
      WalkHarness h(build_pe64(code, {}));
      ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
      ConcolicOptions opts;
      opts.entry_va = base;
      opts.num_args = 4;
      opts.call_boundary.max_inferred_call_arity = max_inf;
      if (seff) opts.call_boundary.site_effects[call_va] = *seff;
      opts.post_opt.level = ConcolicOptLevel::Full;
      ConcolicReport rep = explorer.explore(h.ov, opts);
      const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
      EXPECT_NE(fn, nullptr);
      const auto calls = find_non_intrinsic_calls(*fn);
      EXPECT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
      return calls.empty() ? 0u : calls[0]->arg_size();
    };

    EXPECT_EQ(run_with(0u, std::nullopt), 10u);
    EXPECT_EQ(run_with(4u, std::nullopt), 4u);
    EXPECT_EQ(run_with(2u, std::nullopt), 2u);
    CallEffect explicit6;
    explicit6.symbol_name = "";
    explicit6.arity = 6;
    EXPECT_EQ(run_with(4u, explicit6), 6u);
  }
  {
    // Standard Win64 minimal-shadow prologue (`push rbx; sub rsp, 0x20; call rax`) places saved `rbx`
    // right at `[rsp+0x20]` (`[sp_at_call+0x28]`). Setting `max_inferred_call_arity = 4` prevents
    // pulling the saved callee-saved register as a 5th stack argument so `emit_coff_object()` succeeds.
    const std::vector<uint8_t> code_min_frame = {
        0x53,                    // push rbx
        0x48, 0x83, 0xEC, 0x20,  // sub rsp, 0x20
        0x48, 0x8B, 0x01,        // mov rax, [rcx]
        0xFF, 0xD0,              // call rax
        0x48, 0x83, 0xC4, 0x20,  // add rsp, 0x20
        0x5B,                    // pop rbx
        0xC3,                    // ret
    };
    WalkHarness h(build_pe64(code_min_frame, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    opts.call_boundary.max_inferred_call_arity = 4;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->arg_size(), 2u) << rep.module->to_ir_string();
    EXPECT_NO_THROW(static_cast<void>(rep.module->emit_coff_object())) << rep.module->to_ir_string();
  }
  {
    // x86-32: 6 pushed args + `call eax` with `site_effects` `arity = -1, stdcall_pop_bytes = 24`
    // and `max_inferred_call_arity = 4` must NOT clamp `stdcall_pop_bytes`.
    std::vector<uint8_t> code32 = {
        0x8B, 0x01,  // mov eax, [ecx]
    };
    for (uint8_t i = 0; i < 6; ++i) {
      code32.push_back(0x6A);
      code32.push_back(static_cast<uint8_t>(i + 1));  // push imm8
    }
    const VA call_va32 = base32 + code32.size();
    code32.insert(code32.end(), {
                                    0xFF, 0xD0,  // call eax
                                    0xC3,        // ret
                                });
    WalkHarness h(build_pe32(code32));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base32;
    opts.num_args = 1;
    opts.call_boundary.max_inferred_call_arity = 4;
    CallEffect eff32;
    eff32.symbol_name = "";
    eff32.arity = -1;
    eff32.stdcall_pop_bytes = 24;
    opts.call_boundary.site_effects[call_va32] = eff32;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    EXPECT_EQ(rep.vm_exits, 1u);
    const llvm::Function* fn = rep.module->module().getFunction("sub_401000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->arg_size(), 6u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->getCallingConv(), llvm::CallingConv::X86_StdCall);
  }

  // Subtest F: Named `site_effects` with `arity = -1` auto-populates `win32_abi_db` ABI (arity, x86 stdcall_pop,
  // noreturn) while preserving user-explicit fields (`preserved_regs`, `clobber_ranges`).
  {
    const std::vector<uint8_t> code64 = {
        0x48, 0x83, 0xEC, 0x38,  // sub rsp, 0x38
        0x48, 0x8B, 0x01,        // mov rax, [rcx]
        0xFF, 0xD0,              // call rax (at base + 7)
        0x48, 0x83, 0xC4, 0x38,  // add rsp, 0x38
        0xC3,                    // ret
    };
    const VA call_va = base + 7;

    // 1. VirtualAlloc -> arity 4
    {
      WalkHarness h(build_pe64(code64, {}));
      ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
      ConcolicOptions opts;
      opts.entry_va = base;
      opts.num_args = 4;
      CallEffect eff;
      eff.symbol_name = "VirtualAlloc";
      eff.arity = -1;
      opts.call_boundary.site_effects[call_va] = eff;
      opts.post_opt.level = ConcolicOptLevel::Full;
      ConcolicReport rep = explorer.explore(h.ov, opts);
      const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
      ASSERT_NE(fn, nullptr);
      const auto calls = find_non_intrinsic_calls(*fn);
      ASSERT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
      ASSERT_NE(calls[0]->getCalledFunction(), nullptr);
      EXPECT_EQ(calls[0]->getCalledFunction()->getName(), "VirtualAlloc");
      EXPECT_EQ(calls[0]->arg_size(), 4u);
    }

    // 2. NtAllocateVirtualMemory -> arity 6 (even with max_inferred_call_arity = 4)
    {
      WalkHarness h(build_pe64(code64, {}));
      ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
      ConcolicOptions opts;
      opts.entry_va = base;
      opts.num_args = 4;
      opts.call_boundary.max_inferred_call_arity = 4;
      CallEffect eff;
      eff.symbol_name = "NtAllocateVirtualMemory";
      eff.arity = -1;
      opts.call_boundary.site_effects[call_va] = eff;
      opts.post_opt.level = ConcolicOptLevel::Full;
      ConcolicReport rep = explorer.explore(h.ov, opts);
      const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
      ASSERT_NE(fn, nullptr);
      const auto calls = find_non_intrinsic_calls(*fn);
      ASSERT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
      ASSERT_NE(calls[0]->getCalledFunction(), nullptr);
      EXPECT_EQ(calls[0]->getCalledFunction()->getName(), "NtAllocateVirtualMemory");
      EXPECT_EQ(calls[0]->arg_size(), 6u);
    }

    // 3. ExitProcess with `arity = -1` -> arity 1 + noreturn
    {
      WalkHarness h(build_pe64(code64, {}));
      ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
      ConcolicOptions opts;
      opts.entry_va = base;
      opts.num_args = 1;
      CallEffect eff;
      eff.symbol_name = "ExitProcess";
      eff.arity = -1;
      opts.call_boundary.site_effects[call_va] = eff;
      opts.post_opt.level = ConcolicOptLevel::Full;
      ConcolicReport rep = explorer.explore(h.ov, opts);
      EXPECT_EQ(rep.vm_exits, 0u);
      const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
      ASSERT_NE(fn, nullptr);
      const auto calls = find_non_intrinsic_calls(*fn);
      ASSERT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
      ASSERT_NE(calls[0]->getCalledFunction(), nullptr);
      EXPECT_EQ(calls[0]->getCalledFunction()->getName(), "ExitProcess");
      EXPECT_EQ(calls[0]->arg_size(), 1u);
      EXPECT_TRUE(calls[0]->doesNotReturn());
    }

    // 4. x86-32 VirtualAlloc with `arity = -1` -> arity 4, x86_stdcallcc, stdcall_pop = 16
    {
      const std::vector<uint8_t> code32 = {
          0x8B, 0x01,  // mov eax, [ecx]
          0x6A, 0x40,  // push 0x40
          0x6A, 0x30,  // push 0x30
          0x6A, 0x20,  // push 0x20
          0x6A, 0x10,  // push 0x10
          0xFF, 0xD0,  // call eax (at base32 + 10)
          0xC3,        // ret
      };
      WalkHarness h(build_pe32(code32));
      ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
      ConcolicOptions opts;
      opts.entry_va = base32;
      opts.num_args = 1;
      CallEffect eff;
      eff.symbol_name = "VirtualAlloc";
      eff.arity = -1;
      opts.call_boundary.site_effects[base32 + 10] = eff;
      opts.post_opt.level = ConcolicOptLevel::Full;
      ConcolicReport rep = explorer.explore(h.ov, opts);
      EXPECT_EQ(rep.vm_exits, 1u);
      const llvm::Function* fn = rep.module->module().getFunction("sub_401000");
      ASSERT_NE(fn, nullptr);
      const auto calls = find_non_intrinsic_calls(*fn);
      ASSERT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
      ASSERT_NE(calls[0]->getCalledFunction(), nullptr);
      EXPECT_EQ(calls[0]->getCalledFunction()->getName(), "VirtualAlloc");
      EXPECT_EQ(calls[0]->arg_size(), 4u);
      EXPECT_EQ(calls[0]->getCallingConv(), llvm::CallingConv::X86_StdCall);
    }

    // 5. Preserves user-explicit `preserved_regs` and `clobber_ranges` while filling `win32_abi_db` arity.
    {
      // mov rax, 0x140003000; mov qword ptr [rax], 0x42; mov r8d, 0x77; mov rax, [rcx]; call rax;
      // mov rdx, 0x140003000; mov rdx, [rdx]; lea rax, [r8 + rdx]; ret
      std::vector<uint8_t> code_pres = {
          0x48, 0x83, 0xEC, 0x28,  // sub rsp, 0x28
          0x48, 0xB8,              // movabs rax, 0x140003000
      };
      append_u64(code_pres, 0x140003000ULL);
      code_pres.insert(code_pres.end(), {
                                            0x48, 0xC7, 0x00, 0x42, 0x00, 0x00, 0x00,  // mov qword ptr [rax], 0x42
                                            0x41, 0xB8, 0x77, 0x00, 0x00, 0x00,        // mov r8d, 0x77
                                            0x48, 0x8B, 0x01,                          // mov rax, [rcx]
                                        });
      const VA call_pres_va = base + code_pres.size();
      code_pres.insert(code_pres.end(), {
                                            0xFF, 0xD0,  // call rax
                                            0x48, 0xBA,  // movabs rdx, 0x140003000
                                        });
      append_u64(code_pres, 0x140003000ULL);
      code_pres.insert(code_pres.end(), {
                                            0x48, 0x8B, 0x12,        // mov rdx, [rdx]
                                            0x4A, 0x8D, 0x04, 0x02,  // lea rax, [rdx + r8]
                                            0x48, 0x83, 0xC4, 0x28,  // add rsp, 0x28
                                            0xC3,                    // ret
                                        });
      WalkHarness h(build_pe64(code_pres, {}));
      ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
      ConcolicOptions opts;
      opts.entry_va = base;
      opts.num_args = 4;
      CallEffect eff;
      eff.symbol_name = "VirtualAlloc";
      eff.arity = -1;
      eff.preserved_regs = {"R8"};
      eff.clobber_ranges = {{0x140003000ULL, 8ULL}};
      opts.call_boundary.site_effects[call_pres_va] = eff;
      opts.post_opt.level = ConcolicOptLevel::Full;
      ConcolicReport rep = explorer.explore(h.ov, opts);
      const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
      ASSERT_NE(fn, nullptr);
      const auto calls = find_non_intrinsic_calls(*fn);
      ASSERT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
      EXPECT_EQ(calls[0]->arg_size(), 4u);
      EXPECT_EQ(count_live_clobber_reg_calls(rep.module->module()), 0u) << rep.module->to_ir_string();
      const std::string ir = rep.module->to_ir_string();
      // `r8` stayed 0x77 (119), while `[0x140003000]` was clobbered so `0x77 + 0x42 = 185` must NOT fold.
      EXPECT_NE(ir.find("add i64"), std::string::npos) << ir;
      EXPECT_NE(ir.find("119"), std::string::npos) << ir;
      EXPECT_EQ(ir.find("ret i64 185"), std::string::npos) << ir;
    }

    // 6. x86-32 `VerSetConditionMask` (3 params, 16-byte stack pop due to 64-bit arg) with `arity = -1`
    //    and explicit `calling_conv = StdCall` gets exact 16-byte pop / 4 dwords (not 12-byte pop).
    {
      const std::vector<uint8_t> code32 = {
          0x8B, 0x01,  // mov eax, [ecx]
          0x6A, 0x04,  // push 4
          0x6A, 0x03,  // push 3
          0x6A, 0x02,  // push 2
          0x6A, 0x01,  // push 1
          0xFF, 0xD0,  // call eax (at base32 + 10)
          0xC3,        // ret
      };
      WalkHarness h(build_pe32(code32));
      ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
      ConcolicOptions opts;
      opts.entry_va = base32;
      opts.num_args = 1;
      CallEffect eff;
      eff.symbol_name = "VerSetConditionMask";
      eff.arity = -1;
      eff.calling_conv = CallingConv::StdCall;
      opts.call_boundary.site_effects[base32 + 10] = eff;
      opts.post_opt.level = ConcolicOptLevel::Full;
      ConcolicReport rep = explorer.explore(h.ov, opts);
      EXPECT_EQ(rep.vm_exits, 1u);
      const llvm::Function* fn = rep.module->module().getFunction("sub_401000");
      ASSERT_NE(fn, nullptr);
      const auto calls = find_non_intrinsic_calls(*fn);
      ASSERT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
      EXPECT_EQ(calls[0]->arg_size(), 4u) << rep.module->to_ir_string();
      EXPECT_EQ(calls[0]->getCallingConv(), llvm::CallingConv::X86_StdCall);
    }
  }

  // Subtest G: Adversarial soundness checks — clobbered registers genuinely read, partially overwritten,
  // or explicitly copied into another argument register MUST keep `@karyo.intrinsic.clobber_reg` alive
  // and be rejected by `emit_coff_object()`.
  {
    // 1. Direct read of clobbered `r8`: `call rax; add rax, r8; ret`
    const std::vector<uint8_t> code_read = {
        0x48, 0x83, 0xEC, 0x28,  // sub rsp, 0x28
        0x48, 0x8B, 0x01,        // mov rax, [rcx]
        0xFF, 0xD0,              // call rax
        0x4C, 0x01, 0xC0,        // add rax, r8
        0x48, 0x83, 0xC4, 0x28,  // add rsp, 0x28
        0xC3,                    // ret
    };
    WalkHarness h(build_pe64(code_read, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 4;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    EXPECT_GT(count_live_clobber_reg_calls(rep.module->module()), 0u) << rep.module->to_ir_string();
    EXPECT_THROW(static_cast<void>(rep.module->emit_coff_object()), std::runtime_error);
  }
  {
    // 2. Partial byte write to clobbered `r8` (`mov r8b, 1`) before Call #2 -> must NOT trim `r8` (arity 3)
    const std::vector<uint8_t> code_partial = {
        0x53,                          // push rbx
        0x48, 0x83, 0xEC, 0x40,        // sub rsp, 0x40
        0x48, 0x8B, 0x59, 0x08,        // mov rbx, [rcx+8]
        0x48, 0x8B, 0x01,              // mov rax, [rcx]
        0xFF, 0xD0,                    // call rax
        0x48, 0x89, 0xC1,              // mov rcx, rax
        0xBA, 0x01, 0x00, 0x00, 0x00,  // mov edx, 1
        0x41, 0xB0, 0x01,              // mov r8b, 1
        0xFF, 0xD3,                    // call rbx
        0x48, 0x83, 0xC4, 0x40,        // add rsp, 0x40
        0x5B,                          // pop rbx
        0xC3,                          // ret
    };
    WalkHarness h(build_pe64(code_partial, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 4;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 2u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[1]->arg_size(), 3u) << rep.module->to_ir_string();
    EXPECT_GT(count_live_clobber_reg_calls(rep.module->module()), 0u) << rep.module->to_ir_string();
    EXPECT_THROW(static_cast<void>(rep.module->emit_coff_object()), std::runtime_error);
  }
  {
    // 3. Explicit copy of clobbered `r8` into `r9` (`mov r9, r8`) before Call #2 -> must NOT trim `r9` (arity 4)
    const std::vector<uint8_t> code_copy_clob = {
        0x53,                          // push rbx
        0x48, 0x83, 0xEC, 0x40,        // sub rsp, 0x40
        0x48, 0x8B, 0x59, 0x08,        // mov rbx, [rcx+8]
        0x48, 0x8B, 0x01,              // mov rax, [rcx]
        0xFF, 0xD0,                    // call rax
        0x48, 0x89, 0xC1,              // mov rcx, rax
        0xBA, 0x01, 0x00, 0x00, 0x00,  // mov edx, 1
        0x4D, 0x89, 0xC1,              // mov r9, r8
        0xFF, 0xD3,                    // call rbx
        0x48, 0x83, 0xC4, 0x40,        // add rsp, 0x40
        0x5B,                          // pop rbx
        0xC3,                          // ret
    };
    WalkHarness h(build_pe64(code_copy_clob, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 4;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 2u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[1]->arg_size(), 4u) << rep.module->to_ir_string();
    EXPECT_GT(count_live_clobber_reg_calls(rep.module->module()), 0u) << rep.module->to_ir_string();
    EXPECT_THROW(static_cast<void>(rep.module->emit_coff_object()), std::runtime_error);
  }
  {
    // 4. Mixed-origin partial write (`EntryReg(R8)` low 16 bits + `CallClobberReg(R8)` high 48 bits)
    //    must NOT be trimmed.
    const std::vector<uint8_t> code_mixed_entry = {
        0x53,                                // push rbx
        0x48, 0x83, 0xEC, 0x40,              // sub rsp, 0x40
        0x48, 0x8B, 0x59, 0x08,              // mov rbx, [rcx+8]
        0x48, 0x8B, 0x01,                    // mov rax, [rcx]
        0x66, 0x44, 0x89, 0x44, 0x24, 0x30,  // mov word ptr [rsp+0x30], r8w
        0xFF, 0xD0,                          // call rax
        0x48, 0x89, 0xC1,                    // mov rcx, rax
        0xBA, 0x01, 0x00, 0x00, 0x00,        // mov edx, 1
        0x66, 0x44, 0x8B, 0x44, 0x24, 0x30,  // mov r8w, word ptr [rsp+0x30]
        0xFF, 0xD3,                          // call rbx
        0x48, 0x83, 0xC4, 0x40,              // add rsp, 0x40
        0x5B,                                // pop rbx
        0xC3,                                // ret
    };
    WalkHarness h(build_pe64(code_mixed_entry, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 2;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 2u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[1]->arg_size(), 3u) << rep.module->to_ir_string();
    EXPECT_GT(count_live_clobber_reg_calls(rep.module->module()), 0u) << rep.module->to_ir_string();
    EXPECT_THROW(static_cast<void>(rep.module->emit_coff_object()), std::runtime_error);
  }
  {
    // 5. Mixed-origin partial write from two distinct calls (`CallClobberReg(site 1)` low 16 bits +
    //    `CallClobberReg(site 2)` high 48 bits) must NOT be trimmed.
    const std::vector<uint8_t> code_mixed_clob = {
        0x53,                                // push rbx
        0x41, 0x54,                          // push r12
        0x48, 0x83, 0xEC, 0x48,              // sub rsp, 0x48
        0x4C, 0x8B, 0x61, 0x10,              // mov r12, [rcx+0x10]
        0x48, 0x8B, 0x59, 0x08,              // mov rbx, [rcx+8]
        0x48, 0x8B, 0x01,                    // mov rax, [rcx]
        0xFF, 0xD0,                          // call rax (clobber site 1)
        0x66, 0x44, 0x89, 0x44, 0x24, 0x30,  // mov word ptr [rsp+0x30], r8w
        0xFF, 0xD3,                          // call rbx (clobber site 2)
        0x48, 0x89, 0xC1,                    // mov rcx, rax
        0xBA, 0x01, 0x00, 0x00, 0x00,        // mov edx, 1
        0x66, 0x44, 0x8B, 0x44, 0x24, 0x30,  // mov r8w, word ptr [rsp+0x30]
        0x41, 0xFF, 0xD4,                    // call r12
        0x48, 0x83, 0xC4, 0x48,              // add rsp, 0x48
        0x41, 0x5C,                          // pop r12
        0x5B,                                // pop rbx
        0xC3,                                // ret
    };
    WalkHarness h(build_pe64(code_mixed_clob, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 4;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 3u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[2]->arg_size(), 3u) << rep.module->to_ir_string();
    EXPECT_GT(count_live_clobber_reg_calls(rep.module->module()), 0u) << rep.module->to_ir_string();
    EXPECT_THROW(static_cast<void>(rep.module->emit_coff_object()), std::runtime_error);
  }

  // Subtest H: Multi-site inferred-arity direct external calls and post-opt constant indirect-call
  // symbolization must neither drop arguments nor leak `CallClobberReg`, promoting multi-arity Win64
  // declarations to variadic cleanly so LLVM O3 and `emit_coff_object()` remain sound.
  {
    // 1. Site 1 trimmed to 1 arg, Site 2 passes 4 args (with stack out-param in `r8`): Site 2 must
    //    NOT drop `rdx/r8/r9`, must clobber `[rsp+0x30]`, and must compile via `emit_coff_object()`.
    std::vector<uint8_t> text(0x180, 0xCC);
    std::vector<uint8_t> body = {
        0x48, 0x83, 0xEC, 0x48,  // sub rsp, 0x48
        0x31, 0xC9,              // xor ecx, ecx
    };
    auto emit_call_1100 = [&](std::vector<uint8_t>& b) {
      b.push_back(0xE8);
      const int32_t rel = static_cast<int32_t>(0x100 - static_cast<int64_t>(b.size() + 4));
      append_u32(b, static_cast<uint32_t>(rel));
    };
    emit_call_1100(body);
    body.insert(body.end(), {
                                0x48, 0xC7, 0x44, 0x24, 0x30, 0x77, 0x00, 0x00, 0x00,  // mov qword ptr [rsp+0x30], 0x77
                                0xB9, 0x01, 0x00, 0x00, 0x00,                          // mov ecx, 1
                                0xBA, 0x22, 0x00, 0x00, 0x00,                          // mov edx, 0x22
                                0x4C, 0x8D, 0x44, 0x24, 0x30,                          // lea r8, [rsp+0x30]
                                0x41, 0xB9, 0x44, 0x00, 0x00, 0x00,                    // mov r9d, 0x44
                            });
    emit_call_1100(body);
    body.insert(body.end(), {
                                0x48, 0x8B, 0x44, 0x24, 0x30,  // mov rax, [rsp+0x30]
                                0x48, 0x83, 0xC4, 0x48,        // add rsp, 0x48
                                0xC3,                          // ret
                            });
    std::memcpy(text.data(), body.data(), body.size());
    text[0x100] = 0x31;
    text[0x101] = 0xC0;
    text[0x102] = 0xC3;

    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.call_boundary.internal_ranges = {{base, base + 0x80}};
    opts.call_boundary.external_ranges = {{base + 0x100, base + 0x120}};
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    std::string verr;
    EXPECT_TRUE(rep.module->verify(&verr)) << verr << "\n" << rep.module->to_ir_string();
    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 2u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->arg_size(), 1u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[1]->arg_size(), 4u) << rep.module->to_ir_string();
    ASSERT_NE(calls[0]->getCalledFunction(), nullptr);
    EXPECT_TRUE(calls[0]->getCalledFunction()->isVarArg());
    EXPECT_EQ(rep.module->to_ir_string().find("ret i64 119"), std::string::npos) << rep.module->to_ir_string();
    EXPECT_EQ(count_live_clobber_reg_calls(rep.module->module()), 0u);
    EXPECT_NO_THROW(static_cast<void>(rep.module->emit_coff_object())) << rep.module->to_ir_string();
  }
  {
    // 2. Back-to-back direct calls to the same 2-arg external helper with `num_args = 4`:
    //    Site 1 keeps arity 4 (`EntryArg`s), Site 2 trims `r8/r9` (`CallClobberReg`) to arity 2,
    //    leaving zero live `@karyo.intrinsic.clobber_reg` calls and compiling via `emit_coff_object()`.
    std::vector<uint8_t> text(0x180, 0xCC);
    std::vector<uint8_t> body = {
        0x48, 0x83, 0xEC, 0x28,        // sub rsp, 0x28
        0xBA, 0x01, 0x00, 0x00, 0x00,  // mov edx, 1
    };
    auto emit_call_1100 = [&](std::vector<uint8_t>& b) {
      b.push_back(0xE8);
      const int32_t rel = static_cast<int32_t>(0x100 - static_cast<int64_t>(b.size() + 4));
      append_u32(b, static_cast<uint32_t>(rel));
    };
    emit_call_1100(body);
    body.insert(body.end(), {
                                0x48, 0x89, 0xC1,              // mov rcx, rax
                                0xBA, 0x02, 0x00, 0x00, 0x00,  // mov edx, 2
                            });
    emit_call_1100(body);
    body.insert(body.end(), {
                                0x48, 0x83, 0xC4, 0x28,  // add rsp, 0x28
                                0xC3,                    // ret
                            });
    std::memcpy(text.data(), body.data(), body.size());
    text[0x100] = 0x31;
    text[0x101] = 0xC0;
    text[0x102] = 0xC3;

    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 4;
    opts.call_boundary.internal_ranges = {{base, base + 0x80}};
    opts.call_boundary.external_ranges = {{base + 0x100, base + 0x120}};
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    std::string verr;
    EXPECT_TRUE(rep.module->verify(&verr)) << verr << "\n" << rep.module->to_ir_string();
    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 2u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->arg_size(), 4u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[1]->arg_size(), 2u) << rep.module->to_ir_string();
    EXPECT_EQ(count_live_clobber_reg_calls(rep.module->module()), 0u) << rep.module->to_ir_string();
    EXPECT_NO_THROW(static_cast<void>(rep.module->emit_coff_object())) << rep.module->to_ir_string();
  }
  {
    // 3. Two MBA-obfuscated indirect calls (Site 1 trimmed to 1 arg, Site 2 with 4 args) both folding
    //    to the same unknown-arity external VA in `post_opt`: must promote declaration to variadic
    //    instead of truncating Site 2's 4 arguments down to 1!
    std::vector<uint8_t> text(0x180, 0xCC);
    std::vector<uint8_t> body = {
        0x53,                    // push rbx
        0x48, 0x83, 0xEC, 0x40,  // sub rsp, 0x40
        // Compute MBA zero `((rcx ^ r10) + 2*(rcx & r10)) - (rcx + r10)` + 0x140001100
        0x4C, 0x8D, 0x51, 0x07,  // lea r10, [rcx+7]
        0x4C, 0x89, 0xD0,        // mov rax, r10
        0x48, 0x31, 0xC8,        // xor rax, rcx
        0x4D, 0x89, 0xD3,        // mov r11, r10
        0x49, 0x21, 0xCB,        // and r11, rcx
        0x4A, 0x8D, 0x04, 0x58,  // lea rax, [rax + r11*2]
        0x48, 0x29, 0xC8,        // sub rax, rcx
        0x4C, 0x29, 0xD0,        // sub rax, r10
        0x49, 0xBB,              // movabs r11, 0x140001100
    };
    append_u64(body, base + 0x100);
    body.insert(body.end(), {
                                0x4C, 0x01, 0xD8,                    // add rax, r11
                                0x48, 0x89, 0xC3,                    // mov rbx, rax
                                0xFF, 0xD0,                          // call rax (Site 1: trimmed to 1 arg!)
                                0x48, 0x89, 0xC1,                    // mov rcx, rax
                                0xBA, 0x22, 0x00, 0x00, 0x00,        // mov edx, 0x22
                                0x41, 0xB8, 0x33, 0x00, 0x00, 0x00,  // mov r8d, 0x33
                                0x41, 0xB9, 0x44, 0x00, 0x00, 0x00,  // mov r9d, 0x44
                                0xFF, 0xD3,                          // call rbx (Site 2: 4 args!)
                                0x48, 0x83, 0xC4, 0x40,              // add rsp, 0x40
                                0x5B,                                // pop rbx
                                0xC3,                                // ret
                            });
    std::memcpy(text.data(), body.data(), body.size());
    text[0x100] = 0x31;
    text[0x101] = 0xC0;
    text[0x102] = 0xC3;

    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.call_boundary.internal_ranges = {{base, base + 0x80}};
    opts.call_boundary.external_ranges = {{base + 0x100, base + 0x120}};
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    std::string verr;
    EXPECT_TRUE(rep.module->verify(&verr)) << verr << "\n" << rep.module->to_ir_string();
    const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 2u) << rep.module->to_ir_string();
    ASSERT_NE(calls[0]->getCalledFunction(), nullptr) << rep.module->to_ir_string();
    ASSERT_NE(calls[1]->getCalledFunction(), nullptr) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->getCalledFunction()->getName(), "__karyo_va_140001100");
    EXPECT_EQ(calls[1]->getCalledFunction()->getName(), "__karyo_va_140001100");
    EXPECT_TRUE(calls[0]->getCalledFunction()->isVarArg());
    EXPECT_EQ(calls[0]->arg_size(), 1u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[1]->arg_size(), 4u) << rep.module->to_ir_string();
    EXPECT_NO_THROW(static_cast<void>(rep.module->emit_coff_object())) << rep.module->to_ir_string();
  }
  {
    // 4. Speculative Win64 indirect tail-call in a `num_args = 6` caller with `max_inferred_call_arity`:
    //    `0` -> 6 args (forwards caller's 6 args), `4` -> capped at 4, `2` -> capped at 2.
    const std::vector<uint8_t> jmp_ind = {0x48, 0x8B, 0x01, 0xFF, 0xE0};  // mov rax, [rcx]; jmp rax
    auto run_tail = [&](uint32_t max_inf) -> unsigned {
      WalkHarness h(build_pe64(jmp_ind, {}));
      ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
      ConcolicOptions opts;
      opts.entry_va = base;
      opts.num_args = 6;
      opts.call_boundary.speculative_indirect_tail_calls = true;
      opts.call_boundary.max_inferred_call_arity = max_inf;
      opts.post_opt.level = ConcolicOptLevel::None;
      ConcolicReport rep = explorer.explore(h.ov, opts);
      const llvm::Function* fn = rep.module->module().getFunction("sub_140001000");
      EXPECT_NE(fn, nullptr);
      const auto calls = find_non_intrinsic_calls(*fn);
      EXPECT_EQ(calls.size(), 1u) << rep.module->to_ir_string();
      return calls.empty() ? 0u : calls[0]->arg_size();
    };
    EXPECT_EQ(run_tail(0u), 6u);
    EXPECT_EQ(run_tail(4u), 4u);
    EXPECT_EQ(run_tail(2u), 2u);
  }
  {
    // 5. x86-32 unknown-arity `cdecl` (`arity = -1, calling_conv = Cdecl`): Site 1 (direct, 2 args)
    //    followed by Site 2 (MBA-folded indirect, 4 args) must promote `@my_cdecl` to variadic
    //    instead of truncating Site 2's 4 arguments down to 2!
    std::vector<uint8_t> text32(0x180, 0xCC);
    const VA ext32_va = base32 + 0x100;
    std::vector<uint8_t> body32 = {
        // Site 1: push 2; push 1; call 0x401100; add esp, 8
        0x6A, 0x02,  // push 2
        0x6A, 0x01,  // push 1
        0xE8,        // call rel32 -> 0x401100
    };
    append_u32(body32, static_cast<uint32_t>(0x100 - static_cast<int64_t>(body32.size() + 4)));
    body32.insert(body32.end(), {
                                    0x83, 0xC4, 0x08,  // add esp, 8
                                    // Compute MBA zero `((ecx ^ edx) + 2*(ecx & edx)) - (ecx + edx)` + 0x401100
                                    // using `ecx = arg0` (via `eax`) and `edx = eax + 7` so it stays symbolic in walk
                                    // and folds to `0x401100` in `post_opt`.
                                    0x8D, 0x50, 0x07,  // lea edx, [eax+7]
                                    0x89, 0xC1,        // mov ecx, eax
                                    0x31, 0xD1,        // xor ecx, edx
                                    0x89, 0xC3,        // mov ebx, eax
                                    0x21, 0xD3,        // and ebx, edx
                                    0x8D, 0x0C, 0x59,  // lea ecx, [ecx + ebx*2]
                                    0x29, 0xC1,        // sub ecx, eax
                                    0x29, 0xD1,        // sub ecx, edx
                                    0x81, 0xC1,        // add ecx, 0x401100
                                });
    append_u32(body32, static_cast<uint32_t>(ext32_va));
    body32.insert(body32.end(), {
                                    0x6A, 0x44,        // push 0x44
                                    0x6A, 0x33,        // push 0x33
                                    0x6A, 0x22,        // push 0x22
                                    0x6A, 0x11,        // push 0x11
                                    0xFF, 0xD1,        // call ecx (Site 2: 4 args!)
                                    0x83, 0xC4, 0x10,  // add esp, 16
                                    0xC3,              // ret
                                });
    std::memcpy(text32.data(), body32.data(), body32.size());
    text32[0x100] = 0x31;
    text32[0x101] = 0xC0;
    text32[0x102] = 0xC3;

    WalkHarness h(build_pe32(text32));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base32;
    opts.num_args = 0;
    opts.call_boundary.internal_ranges = {{base32, base32 + 0x80}};
    opts.call_boundary.external_ranges = {{ext32_va, ext32_va + 0x20}};
    CallEffect cdecl_eff;
    cdecl_eff.symbol_name = "my_cdecl";
    cdecl_eff.arity = -1;
    cdecl_eff.calling_conv = CallingConv::Cdecl;
    opts.call_boundary.callee_effects[ext32_va] = cdecl_eff;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    std::string verr;
    EXPECT_TRUE(rep.module->verify(&verr)) << verr << "\n" << rep.module->to_ir_string();
    const llvm::Function* fn = rep.module->module().getFunction("sub_401000");
    ASSERT_NE(fn, nullptr);
    const auto calls = find_non_intrinsic_calls(*fn);
    ASSERT_EQ(calls.size(), 2u) << rep.module->to_ir_string();
    ASSERT_NE(calls[0]->getCalledFunction(), nullptr) << rep.module->to_ir_string();
    ASSERT_NE(calls[1]->getCalledFunction(), nullptr) << rep.module->to_ir_string();
    EXPECT_EQ(calls[0]->getCalledFunction()->getName(), "my_cdecl");
    EXPECT_EQ(calls[1]->getCalledFunction()->getName(), "my_cdecl");
    EXPECT_TRUE(calls[0]->getCalledFunction()->isVarArg());
    EXPECT_EQ(calls[0]->arg_size(), 2u) << rep.module->to_ir_string();
    EXPECT_EQ(calls[1]->arg_size(), 4u) << rep.module->to_ir_string();
  }
}

TEST(EvalWalkTest, CallRetPushElisionAndAdversarialSoundnessX64AndX86) {
  const VA base64 = 0x140001000ULL;
  const VA base32 = 0x00401000ULL;

  // 1. x64 multi-call escaped stack (no dynamic loads):
  //    deeper call escapes &deep_buf; shallower call runs at sp_at_call > &deep_buf.
  //    Both call_next_va push stores must be marked `is_call_ret_push` and elided,
  //    and the unobservable entry sentinel store must be omitted.
  {
    std::vector<uint8_t> text(0x200, 0xCC);
    const VA ext1_va = base64 + 0x100;
    const VA ext2_va = base64 + 0x120;
    std::vector<uint8_t> body = {
        0x48, 0x83, 0xEC, 0x60,        // sub rsp, 0x60
        0x48, 0x8D, 0x4C, 0x24, 0x20,  // lea rcx, [rsp + 0x20] (&deep_buf)
        0xE8,                          // call ext1
    };
    const size_t call1_rel_pos = body.size();
    append_u32(body, static_cast<uint32_t>(ext1_va - (base64 + call1_rel_pos + 4)));
    const VA call1_next_va = base64 + body.size();
    body.insert(body.end(), {
                                0x48, 0x83, 0xC4, 0x40,        // add rsp, 0x40
                                0xB9, 0x07, 0x00, 0x00, 0x00,  // mov ecx, 7
                                0xE8,                          // call ext2 (sp_at_call > &deep_buf)
                            });
    const size_t call2_rel_pos = body.size();
    append_u32(body, static_cast<uint32_t>(ext2_va - (base64 + call2_rel_pos + 4)));
    const VA call2_next_va = base64 + body.size();
    body.insert(body.end(), {
                                0x48, 0x83, 0xC4, 0x20,  // add rsp, 0x20
                                0xC3,                    // ret
                            });
    std::memcpy(text.data(), body.data(), body.size());
    text[0x100] = 0x31;
    text[0x101] = 0xC0;
    text[0x102] = 0xC3;
    text[0x120] = 0x31;
    text[0x121] = 0xC0;
    text[0x122] = 0xC3;

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base64;
    opts.num_args = 0;
    opts.call_boundary.internal_ranges = {{base64, base64 + 0x80}};
    CallEffect ce1;
    ce1.symbol_name = "ext_deep";
    ce1.arity = 1;
    CallEffect ce2;
    ce2.symbol_name = "ext_shallow";
    ce2.arity = 1;
    opts.call_boundary.callee_effects[ext1_va] = ce1;
    opts.call_boundary.callee_effects[ext2_va] = ce2;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    int marked = 0;
    for (const WalkNode& n : walk.nodes()) {
      if (n.dead) continue;
      for (const EvalEffect& eff : n.effects) {
        if (eff.is_call_ret_push) ++marked;
      }
    }
    EXPECT_EQ(marked, 2);

    auto strip_md = [](const std::string& ir) {
      const size_t pos = ir.find("\n!");
      return (pos == std::string::npos) ? ir : ir.substr(0, pos);
    };

    EvalLiftResult raw = lift_eval_walk(walk, "elide_nodin", /*attach_site_bundles=*/false);
    const std::string raw_body = strip_md(raw.module->to_ir_string());
    EXPECT_EQ(raw_body.find(std::to_string(call1_next_va)), std::string::npos) << raw_body;
    EXPECT_EQ(raw_body.find(std::to_string(call2_next_va)), std::string::npos) << raw_body;
    EXPECT_EQ(raw_body.find(std::to_string(opts.sentinel_va)), std::string::npos) << raw_body;
    EXPECT_TRUE(raw.call_ret_push_stores.empty());

    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    std::string verr;
    ASSERT_TRUE(rep.module->verify(&verr)) << verr;
    const std::string opt_body = strip_md(rep.module->to_ir_string());
    EXPECT_EQ(opt_body.find(std::to_string(call1_next_va)), std::string::npos) << opt_body;
    EXPECT_EQ(opt_body.find(std::to_string(call2_next_va)), std::string::npos) << opt_body;
    EXPECT_EQ(opt_body.find(std::to_string(opts.sentinel_va)), std::string::npos) << opt_body;
  }

  // 2. x64 multi-call escaped stack WITH a bounded stack-buffer dynamic load:
  //    `eval_lift` keeps `call_ret_push_stores` conservatively because `has_dyn_stack_read_` is true,
  //    then `partition_and_compact_stack_arena()` proves the dynamic load `[rsp+0x20 .. rsp+0x27]`
  //    is disjoint from the call return-address pushes and prunes them cleanly.
  {
    std::vector<uint8_t> text(0x200, 0xCC);
    const VA ext1_va = base64 + 0x100;
    const VA ext2_va = base64 + 0x120;
    std::vector<uint8_t> body = {
        0x48, 0x83, 0xEC, 0x60,        // sub rsp, 0x60
        0x48, 0x89, 0xCB,              // mov rbx, rcx (save arg0)
        0x48, 0x8D, 0x4C, 0x24, 0x20,  // lea rcx, [rsp + 0x20]
        0xE8,                          // call ext1
    };
    append_u32(body, static_cast<uint32_t>(ext1_va - (base64 + body.size() + 4)));
    const VA call1_next_va = base64 + body.size();
    body.insert(body.end(), {
                                0x83, 0xE3, 0x07,              // and ebx, 7
                                0x0F, 0xB6, 0x44, 0x1C, 0x20,  // movzx eax, byte ptr [rsp + rbx + 0x20]
                                0x48, 0x83, 0xC4, 0x40,        // add rsp, 0x40
                                0x89, 0xC1,                    // mov ecx, eax
                                0xE8,                          // call ext2 (sp_at_call = top - 0x28 > deep_buf!)
                            });
    append_u32(body, static_cast<uint32_t>(ext2_va - (base64 + body.size() + 4)));
    const VA call2_next_va = base64 + body.size();
    body.insert(body.end(), {
                                0x48, 0x83, 0xC4, 0x20,  // add rsp, 0x20
                                0xC3,                    // ret
                            });
    std::memcpy(text.data(), body.data(), body.size());
    text[0x100] = 0x31;
    text[0x101] = 0xC0;
    text[0x102] = 0xC3;
    text[0x120] = 0x31;
    text[0x121] = 0xC0;
    text[0x122] = 0xC3;

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base64;
    opts.num_args = 1;
    opts.call_boundary.internal_ranges = {{base64, base64 + 0x80}};
    CallEffect ce1;
    ce1.symbol_name = "ext_deep";
    ce1.arity = 1;
    CallEffect ce2;
    ce2.symbol_name = "ext_shallow";
    ce2.arity = 1;
    opts.call_boundary.callee_effects[ext1_va] = ce1;
    opts.call_boundary.callee_effects[ext2_va] = ce2;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    EvalLiftResult raw = lift_eval_walk(walk, "elide_dyn_check", /*attach_site_bundles=*/false);
    EXPECT_EQ(raw.call_ret_push_stores.size(), 2u);

    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    std::string verr;
    ASSERT_TRUE(rep.module->verify(&verr)) << verr;
    const std::string opt_ir = rep.module->to_ir_string();
    const size_t md_pos = opt_ir.find("\n!");
    const std::string opt_body = (md_pos == std::string::npos) ? opt_ir : opt_ir.substr(0, md_pos);
    EXPECT_EQ(opt_body.find(std::to_string(call1_next_va)), std::string::npos) << opt_body;
    EXPECT_EQ(opt_body.find(std::to_string(call2_next_va)), std::string::npos) << opt_body;
  }

  // 3. Adversarial (a): `lea rcx, [rsp - 8]; call ext_read_ptr` -> callee may read `[sp_at_call]`,
  //    so `is_call_ret_push` MUST remain false and the store MUST be kept!
  {
    std::vector<uint8_t> text(0x200, 0xCC);
    const VA ext_va = base64 + 0x100;
    std::vector<uint8_t> body = {
        0x48, 0x83, 0xEC, 0x20,        // sub rsp, 0x20
        0x48, 0x8D, 0x4C, 0x24, 0xF8,  // lea rcx, [rsp - 8] (== sp_at_call!)
        0xE8,                          // call ext_read_ptr
    };
    append_u32(body, static_cast<uint32_t>(ext_va - (base64 + body.size() + 4)));
    const VA call_next_va = base64 + body.size();
    body.insert(body.end(), {0x48, 0x83, 0xC4, 0x20, 0xC3});
    std::memcpy(text.data(), body.data(), body.size());
    text[0x100] = 0x48;
    text[0x101] = 0x8B;
    text[0x102] = 0x01;  // mov rax, [rcx]
    text[0x103] = 0xC3;

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base64;
    opts.num_args = 0;
    opts.call_boundary.internal_ranges = {{base64, base64 + 0x80}};
    CallEffect ce;
    ce.symbol_name = "ext_read_ptr";
    ce.arity = 1;
    opts.call_boundary.callee_effects[ext_va] = ce;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    for (const WalkNode& n : walk.nodes()) {
      if (n.dead) continue;
      for (const EvalEffect& eff : n.effects) {
        EXPECT_FALSE(eff.is_call_ret_push);
      }
    }
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    std::string verr;
    ASSERT_TRUE(rep.module->verify(&verr)) << verr;
    EXPECT_NE(rep.module->to_ir_string().find(std::to_string(call_next_va)), std::string::npos)
        << rep.module->to_ir_string();
  }

  // 4. Adversarial (b): concrete post-call read `call ext; mov rax, [rsp - 8]; ret` folds to `call_next_va`.
  {
    std::vector<uint8_t> text(0x200, 0xCC);
    const VA ext_va = base64 + 0x100;
    std::vector<uint8_t> body = {
        0x48, 0x83, 0xEC, 0x20,  // sub rsp, 0x20
        0xE8,                    // call ext
    };
    append_u32(body, static_cast<uint32_t>(ext_va - (base64 + body.size() + 4)));
    const VA call_next_va = base64 + body.size();
    body.insert(body.end(), {
                                0x48, 0x8B, 0x44, 0x24, 0xF8,  // mov rax, [rsp - 8]
                                0x48, 0x83, 0xC4, 0x20,        // add rsp, 0x20
                                0xC3,                          // ret
                            });
    std::memcpy(text.data(), body.data(), body.size());
    text[0x100] = 0x31;
    text[0x101] = 0xC0;
    text[0x102] = 0xC3;

    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base64;
    opts.num_args = 0;
    opts.call_boundary.internal_ranges = {{base64, base64 + 0x80}};
    CallEffect ce;
    ce.symbol_name = "ext_noop";
    ce.arity = 0;
    opts.call_boundary.callee_effects[ext_va] = ce;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    std::string verr;
    ASSERT_TRUE(rep.module->verify(&verr)) << verr;
    EXPECT_NE(rep.module->to_ir_string().find("ret i64 " + std::to_string(call_next_va)), std::string::npos)
        << rep.module->to_ir_string();
  }

  // 5. Adversarial (c): dynamic stack read `call ext; mov rax, [rsp + rcx]` where rcx can be -8 -> store KEPT!
  {
    std::vector<uint8_t> text(0x200, 0xCC);
    const VA ext_va = base64 + 0x100;
    std::vector<uint8_t> body = {
        0x48, 0x83, 0xEC, 0x20,  // sub rsp, 0x20
        0x48, 0x89, 0xCB,        // mov rbx, rcx
        0xE8,                    // call ext
    };
    append_u32(body, static_cast<uint32_t>(ext_va - (base64 + body.size() + 4)));
    const VA call_next_va = base64 + body.size();
    body.insert(body.end(), {
                                0x83, 0xE3, 0x08,        // and ebx, 8 (0 or 8)
                                0x48, 0x83, 0xEB, 0x08,  // sub rbx, 8 (-8 or 0)
                                0x48, 0x8B, 0x04, 0x1C,  // mov rax, [rsp + rbx]
                                0x48, 0x83, 0xC4, 0x20,  // add rsp, 0x20
                                0xC3,                    // ret
                            });
    std::memcpy(text.data(), body.data(), body.size());
    text[0x100] = 0x31;
    text[0x101] = 0xC0;
    text[0x102] = 0xC3;

    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base64;
    opts.num_args = 1;
    opts.call_boundary.internal_ranges = {{base64, base64 + 0x80}};
    CallEffect ce;
    ce.symbol_name = "ext_noop";
    ce.arity = 0;
    opts.call_boundary.callee_effects[ext_va] = ce;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    std::string verr;
    ASSERT_TRUE(rep.module->verify(&verr)) << verr;
    EXPECT_NE(rep.module->to_ir_string().find(std::to_string(call_next_va)), std::string::npos)
        << rep.module->to_ir_string();
  }

  // 6. Adversarial (d) tail `jmp ext` (`is_call == false`) and (e) internal PIC thunk `call $+5; pop eax; ret` (x86).
  {
    // Tail `jmp ext`: push 0x11223344; jmp ext (x86)
    std::vector<uint8_t> text(0x200, 0xCC);
    const VA ext_va = base32 + 0x100;
    std::vector<uint8_t> body = {
        0x68, 0x44, 0x33, 0x22, 0x11,  // push 0x11223344
        0xE9,                          // jmp ext
    };
    append_u32(body, static_cast<uint32_t>(ext_va - (base32 + body.size() + 4)));
    std::memcpy(text.data(), body.data(), body.size());
    text[0x100] = 0xC3;

    WalkHarness h(build_pe32(text));
    ConcolicOptions opts;
    opts.entry_va = base32;
    opts.num_args = 0;
    opts.call_boundary.internal_ranges = {{base32, base32 + 0x80}};
    CallEffect ce;
    ce.symbol_name = "ext_tail";
    ce.arity = 0;
    opts.call_boundary.callee_effects[ext_va] = ce;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    for (const WalkNode& n : walk.nodes()) {
      if (n.dead) continue;
      for (const EvalEffect& eff : n.effects) {
        EXPECT_FALSE(eff.is_call_ret_push);
      }
    }
  }
  {
    // Internal PIC thunk `call $+5; pop eax; ret` (x86)
    std::vector<uint8_t> text = {0xE8, 0x00, 0x00, 0x00, 0x00, 0x58, 0xC3};
    WalkHarness h(build_pe32(text));
    ConcolicOptions opts;
    opts.entry_va = base32;
    opts.num_args = 0;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    for (const WalkNode& n : walk.nodes()) {
      if (n.dead) continue;
      for (const EvalEffect& eff : n.effects) {
        EXPECT_FALSE(eff.is_call_ret_push);
      }
    }
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    std::string verr;
    ASSERT_TRUE(rep.module->verify(&verr)) << verr;
    EXPECT_NE(rep.module->to_ir_string().find("ret i32 " + std::to_string(base32 + 5)), std::string::npos)
        << rep.module->to_ir_string();
  }

  // 7. Entry sentinel store is KEPT when entry `rsp` (`stack_top`) itself escapes!
  {
    // mov rcx, rsp; sub rsp, 0x20; call ext; add rsp, 0x20; ret
    std::vector<uint8_t> text(0x200, 0xCC);
    const VA ext_va = base64 + 0x100;
    std::vector<uint8_t> body = {
        0x48, 0x89, 0xE1,        // mov rcx, rsp (== stack_top!)
        0x48, 0x83, 0xEC, 0x20,  // sub rsp, 0x20
        0xE8,                    // call ext
    };
    append_u32(body, static_cast<uint32_t>(ext_va - (base64 + body.size() + 4)));
    body.insert(body.end(), {0x48, 0x83, 0xC4, 0x20, 0xC3});
    std::memcpy(text.data(), body.data(), body.size());
    text[0x100] = 0x31;
    text[0x101] = 0xC0;
    text[0x102] = 0xC3;

    WalkHarness h(build_pe64(text, {}));
    ConcolicOptions opts;
    opts.entry_va = base64;
    opts.num_args = 0;
    opts.call_boundary.internal_ranges = {{base64, base64 + 0x80}};
    CallEffect ce;
    ce.symbol_name = "ext_inspect_top";
    ce.arity = 1;
    opts.call_boundary.callee_effects[ext_va] = ce;

    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    EvalLiftResult raw = lift_eval_walk(walk, "keep_sentinel_top_esc", /*attach_site_bundles=*/false);
    EXPECT_NE(raw.module->to_ir_string().find(std::to_string(opts.sentinel_va)), std::string::npos)
        << raw.module->to_ir_string();
  }

  // 8. Adversarial (Bug 2): subsequent call observes `[sp_at_call1]` via `sub rsp, 0x10; lea rcx, [rsp+8]; call ext2`.
  //    `call1_next_va` MUST be preserved under `ConcolicOptLevel::Full` both without and with an unrelated dynamic
  //    load.
  for (bool with_dyn_load : {false, true}) {
    std::vector<uint8_t> text(0x200, 0xCC);
    const VA ext1_va = base64 + 0x100;
    const VA ext2_va = base64 + 0x120;
    std::vector<uint8_t> body = {
        0x48, 0x83, 0xEC, 0x40,  // sub rsp, 0x40
        0x48, 0x89, 0xCB,        // mov rbx, rcx
        0xE8,                    // call ext1 (pushes call1_next_va at top - 0x48)
    };
    append_u32(body, static_cast<uint32_t>(ext1_va - (base64 + body.size() + 4)));
    const VA call1_next_va = base64 + body.size();
    if (with_dyn_load) {
      body.insert(body.end(), {
                                  0x83, 0xE3, 0x07,              // and ebx, 7
                                  0x0F, 0xB6, 0x54, 0x1C, 0x20,  // movzx edx, byte ptr [rsp + rbx + 0x20]
                              });
    }
    body.insert(body.end(), {
                                0x48, 0x83, 0xEC, 0x10,        // sub rsp, 0x10 (rsp = top - 0x50)
                                0x48, 0x8D, 0x4C, 0x24, 0x08,  // lea rcx, [rsp + 8] (== top - 0x48 == sp_at_call1!)
                                0xE8,                          // call ext2(rcx, edx)
                            });
    append_u32(body, static_cast<uint32_t>(ext2_va - (base64 + body.size() + 4)));
    body.insert(body.end(), {0x48, 0x83, 0xC4, 0x50, 0xC3});
    std::memcpy(text.data(), body.data(), body.size());
    text[0x100] = 0x31;
    text[0x101] = 0xC0;
    text[0x102] = 0xC3;
    text[0x120] = 0x48;
    text[0x121] = 0x8B;
    text[0x122] = 0x01;  // mov rax, [rcx]
    text[0x123] = 0xC3;

    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base64;
    opts.num_args = 1;
    opts.call_boundary.internal_ranges = {{base64, base64 + 0x80}};
    CallEffect ce1;
    ce1.symbol_name = "ext1_noop";
    ce1.arity = 0;
    CallEffect ce2;
    ce2.symbol_name = "ext2_read_ret";
    ce2.arity = with_dyn_load ? 2 : 1;
    opts.call_boundary.callee_effects[ext1_va] = ce1;
    opts.call_boundary.callee_effects[ext2_va] = ce2;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    std::string verr;
    ASSERT_TRUE(rep.module->verify(&verr)) << verr;
    const std::string ir = rep.module->to_ir_string();
    const size_t md_pos = ir.find("\n!");
    const std::string ir_body = (md_pos == std::string::npos) ? ir : ir.substr(0, md_pos);
    EXPECT_NE(ir_body.find(std::to_string(call1_next_va)), std::string::npos)
        << "with_dyn_load=" << with_dyn_load << "\n"
        << ir_body;
  }

  // 9. Adversarial (Bug 1a): escaping `stack_top` (`lea rdx, [rsp]`) alongside a lower buffer under Full post_opt
  //    must preserve the entry sentinel store at `stack_top` (must NOT partition it into `priv` and erase it!).
  {
    std::vector<uint8_t> text(0x200, 0xCC);
    const VA ext_va = base64 + 0x100;
    std::vector<uint8_t> body = {
        0x48, 0x8D, 0x14, 0x24,              // lea rdx, [rsp] (== stack_top!)
        0x48, 0x83, 0xEC, 0x20,              // sub rsp, 0x20
        0x48, 0x8D, 0x4C, 0x24, 0x10,        // lea rcx, [rsp + 0x10]
        0xC7, 0x01, 0x2A, 0x00, 0x00, 0x00,  // mov dword ptr [rcx], 42
        0xE8,                                // call ext(rcx, rdx)
    };
    append_u32(body, static_cast<uint32_t>(ext_va - (base64 + body.size() + 4)));
    body.insert(body.end(), {0x48, 0x83, 0xC4, 0x20, 0xC3});
    std::memcpy(text.data(), body.data(), body.size());
    text[0x100] = 0x48;
    text[0x101] = 0x8B;
    text[0x102] = 0x02;  // mov rax, [rdx]
    text[0x103] = 0xC3;

    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base64;
    opts.num_args = 0;
    opts.call_boundary.internal_ranges = {{base64, base64 + 0x80}};
    CallEffect ce;
    ce.symbol_name = "ext_read_top";
    ce.arity = 2;
    opts.call_boundary.callee_effects[ext_va] = ce;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    std::string verr;
    ASSERT_TRUE(rep.module->verify(&verr)) << verr;
    const std::string ir = rep.module->to_ir_string();
    const size_t md_pos = ir.find("\n!");
    const std::string ir_body = (md_pos == std::string::npos) ? ir : ir.substr(0, md_pos);
    EXPECT_NE(ir_body.find(std::to_string(opts.sentinel_va)), std::string::npos) << ir_body;
  }

  // 10. Adversarial (Bug 1b): `push rbx; mov rcx, rsp; sub rsp, 0x20; call ext(rcx)` under Full post_opt
  //     must preserve the `@karyo.entry_reg` spill store at `stack_top - 8` (must NOT trim it as dead!).
  {
    std::vector<uint8_t> text(0x200, 0xCC);
    const VA ext_va = base64 + 0x100;
    std::vector<uint8_t> body = {
        0x53,                    // push rbx (spills entry RBX at stack_top - 8)
        0x48, 0x89, 0xE1,        // mov rcx, rsp (== stack_top - 8!)
        0x48, 0x83, 0xEC, 0x20,  // sub rsp, 0x20
        0xE8,                    // call ext(rcx)
    };
    append_u32(body, static_cast<uint32_t>(ext_va - (base64 + body.size() + 4)));
    body.insert(body.end(), {0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3});
    std::memcpy(text.data(), body.data(), body.size());
    text[0x100] = 0x48;
    text[0x101] = 0x8B;
    text[0x102] = 0x01;  // mov rax, [rcx]
    text[0x103] = 0xC3;

    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base64;
    opts.num_args = 0;
    opts.call_boundary.internal_ranges = {{base64, base64 + 0x80}};
    CallEffect ce;
    ce.symbol_name = "ext_read_rbx_spill";
    ce.arity = 1;
    opts.call_boundary.callee_effects[ext_va] = ce;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    std::string verr;
    ASSERT_TRUE(rep.module->verify(&verr)) << verr;
    const std::string ir = rep.module->to_ir_string();
    EXPECT_NE(ir.find("karyo.intrinsic.entry_reg"), std::string::npos) << ir;
    EXPECT_NE(ir.find("store i64"), std::string::npos) << ir;
  }

  // 11. Adversarial: intra-block spill + `lock xchg` (`AtomicRmw`) reloading `&buf`, then reading
  //     `[rbx - 0x28] == sp_at_call1` -> `any_stack_escaped_or_spilled_` must catch the intra-block spill so
  //     `has_dyn_stack_read_` stays true and `call1_next_va` is preserved under `ConcolicOptLevel::Full`!
  {
    std::vector<uint8_t> text(0x200, 0xCC);
    const VA ext_va = base64 + 0x100;
    std::vector<uint8_t> body = {
        0x53,                    // push rbx
        0x48, 0x83, 0xEC, 0x40,  // sub rsp, 0x40
        0xE8,                    // call ext1 (pushes call1_next_va at stack_top - 0x50)
    };
    append_u32(body, static_cast<uint32_t>(ext_va - (base64 + body.size() + 4)));
    const VA call1_next_va = base64 + body.size();
    body.insert(body.end(), {
                                0x48, 0x8D, 0x44, 0x24, 0x20,        // lea rax, [rsp + 0x20]
                                0x48, 0x89, 0x44, 0x24, 0x10,        // mov [rsp + 0x10], rax (intra-block spill!)
                                0xF0, 0x48, 0x87, 0x5C, 0x24, 0x10,  // lock xchg [rsp + 0x10], rbx
                                0x8B, 0x43, 0xD8,                    // mov eax, dword ptr [rbx - 0x28]
                                0x48, 0x83, 0xC4, 0x40,              // add rsp, 0x40
                                0x5B,                                // pop rbx
                                0xC3,                                // ret
                            });
    std::memcpy(text.data(), body.data(), body.size());
    text[0x100] = 0x31;
    text[0x101] = 0xC0;
    text[0x102] = 0xC3;

    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer explorer(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base64;
    opts.num_args = 0;
    opts.call_boundary.internal_ranges = {{base64, base64 + 0x80}};
    CallEffect ce;
    ce.symbol_name = "ext_noop";
    ce.arity = 0;
    opts.call_boundary.callee_effects[ext_va] = ce;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = explorer.explore(h.ov, opts);
    std::string verr;
    ASSERT_TRUE(rep.module->verify(&verr)) << verr;
    const std::string ir = rep.module->to_ir_string();
    const size_t md_pos = ir.find("\n!");
    const std::string ir_body = (md_pos == std::string::npos) ? ir : ir.substr(0, md_pos);
    const bool has_ret_va = (ir_body.find(std::to_string(call1_next_va)) != std::string::npos) ||
                            (ir_body.find(std::to_string(call1_next_va & 0xFFFFFFFFULL)) != std::string::npos);
    EXPECT_TRUE(has_ret_va) << ir_body;
  }
}

TEST(EvalWalkTest, StackCompactionPostOptUpgradesAndAdversarialSoundness) {
  auto run_opt = [](Arch arch, const std::string& ir_text, VA stack_base, VA stack_top, uint64_t stk_size) {
    auto lm = LiftedModule::from_ir(ir_text, arch, 0x140001000ULL);
    EXPECT_NE(lm, nullptr);
    OverlayMap ov;
    ConcolicOptions opts;
    opts.entry_va = 0x140001000ULL;
    opts.fresh_stack = true;
    opts.stack_base = stack_base;
    opts.stack_top = stack_top;
    opts.post_opt.level = ConcolicOptLevel::Full;
    std::vector<MemoryArenaSpec> arenas;
    arenas.push_back(MemoryArenaSpec{"karyo_cstack", stack_base, stk_size, true});
    std::unordered_map<VA, IATImportBinding> empty_iat;
    std::unordered_map<std::string, VA> empty_syms;
    PostOptContext pctx{*lm, "test_fn", arch, ov, opts, arenas, 0, empty_iat, empty_iat, {}, empty_syms, {}};
    ConcolicPostOptimizer opt(std::move(pctx));
    opt.run_full();
    std::string verr;
    EXPECT_TRUE(lm->verify(&verr)) << verr << "\n" << lm->to_ir_string();
    return lm->to_ir_string();
  };

  const VA sb64 = 0x500000000000ULL;
  const VA st64 = sb64 + 0x10000ULL;
  const uint64_t sz64 = 0x10008ULL;  // 65544

  // 1. SelectInst + lifetime.start/end + memcpy + direct ptr call arg + 2-index [N x i8] GEP + null check -> compacts!
  {
    const std::string ir = R"(
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)
declare i64 @ext_ptr_use(ptr, ptr, i1)

define i64 @test_fn(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  call void @llvm.lifetime.start.p0(i64 65544, ptr %karyo_cstack)
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_cstack, i8 0, i64 65544, i1 false)
  %buf_a = getelementptr inbounds i8, ptr %karyo_cstack, i64 65472
  %buf_b = getelementptr inbounds i8, ptr %karyo_cstack, i64 65504
  store i64 %rcx, ptr %buf_a, align 1
  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %buf_b, ptr align 1 %buf_a, i64 8, i1 false)
  %cond = icmp ne i64 %rdx, 0
  %sel = select i1 %cond, ptr %buf_a, ptr %buf_b
  %is_null = icmp eq ptr %sel, null
  %idx = and i64 %r8, 7
  %off_idx = add i64 %idx, 65472
  %dyn = getelementptr inbounds [65544 x i8], ptr %karyo_cstack, i64 0, i64 %off_idx
  store i8 99, ptr %dyn, align 1
  %r = call i64 @ext_ptr_use(ptr %sel, ptr %sel, i1 %is_null)
  call void @llvm.lifetime.end.p0(i64 65544, ptr %karyo_cstack)
  ret i64 %r
}
)";
    const std::string out = run_opt(Arch::X86_64, ir, sb64, st64, sz64);
    EXPECT_NE(out.find("karyo_cstack_frame"), std::string::npos) << out;
    EXPECT_EQ(out.find("65544"), std::string::npos) << out;
  }

  // 2. Adversarial: SelectInst with one non-stk_alloca arm (`null`) -> fails closed!
  {
    const std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare i64 @ext_ptr(ptr)

define i64 @test_fn(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_cstack, i8 0, i64 65544, i1 false)
  %buf = getelementptr inbounds i8, ptr %karyo_cstack, i64 65504
  %cond = icmp ne i64 %rcx, 0
  %sel = select i1 %cond, ptr %buf, ptr null
  %r = call i64 @ext_ptr(ptr %sel)
  ret i64 %r
}
)";
    const std::string out = run_opt(Arch::X86_64, ir, sb64, st64, sz64);
    EXPECT_EQ(out.find("karyo_cstack_frame"), std::string::npos) << out;
    EXPECT_NE(out.find("65544"), std::string::npos) << out;
  }

  // 3. SelfStore reload WITHOUT intervening call -> compacts cleanly!
  {
    const std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare i64 @ext_use(i64)

define i64 @test_fn(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_cstack, i8 0, i64 65544, i1 false)
  %buf = getelementptr inbounds i8, ptr %karyo_cstack, i64 65472
  %slot = getelementptr inbounds i8, ptr %karyo_cstack, i64 65520
  %buf_i = ptrtoint ptr %buf to i64
  %cond = icmp ne i64 %rcx, 0
  br i1 %cond, label %b1, label %b2
b1:
  store i64 %buf_i, ptr %slot, align 8
  br label %join
b2:
  store i64 %rdx, ptr %slot, align 8
  br label %join
join:
  %reloaded = load i64, ptr %slot, align 8
  %r = call i64 @ext_use(i64 %reloaded)
  ret i64 %r
}
)";
    const std::string out = run_opt(Arch::X86_64, ir, sb64, st64, sz64);
    EXPECT_NE(out.find("karyo_cstack_frame"), std::string::npos) << out;
    EXPECT_EQ(out.find("65544"), std::string::npos) << out;
  }

  // 4. Adversarial: SelfStore reload WITH intervening memory-writing call inside `[esc_lo, esc_hi)` -> fails closed!
  {
    const std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare i64 @ext_mut(i64)
declare i64 @ext_use(i64)

define i64 @test_fn(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_cstack, i8 0, i64 65544, i1 false)
  %buf = getelementptr inbounds i8, ptr %karyo_cstack, i64 65472
  %slot = getelementptr inbounds i8, ptr %karyo_cstack, i64 65520
  %buf_i = ptrtoint ptr %buf to i64
  store i64 %buf_i, ptr %slot, align 8
  %m = call i64 @ext_mut(i64 %buf_i)
  %reloaded = load i64, ptr %slot, align 8
  %r = call i64 @ext_use(i64 %reloaded)
  %res = add i64 %m, %r
  ret i64 %res
}
)";
    const std::string out = run_opt(Arch::X86_64, ir, sb64, st64, sz64);
    EXPECT_EQ(out.find("karyo_cstack_frame"), std::string::npos) << out;
    EXPECT_NE(out.find("65544"), std::string::npos) << out;
  }

  // 5. Adversarial: SelfStore reload WITH partial 1-byte overwrite of spilled pointer -> fails closed!
  {
    const std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare i64 @ext_use(i64)

define i64 @test_fn(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_cstack, i8 0, i64 65544, i1 false)
  %buf = getelementptr inbounds i8, ptr %karyo_cstack, i64 65472
  %slot = getelementptr inbounds i8, ptr %karyo_cstack, i64 65520
  %buf_i = ptrtoint ptr %buf to i64
  store i64 %buf_i, ptr %slot, align 8
  %byte = trunc i64 %rcx to i8
  store i8 %byte, ptr %slot, align 1
  %reloaded = load i64, ptr %slot, align 8
  %r = call i64 @ext_use(i64 %reloaded)
  ret i64 %r
}
)";
    const std::string out = run_opt(Arch::X86_64, ir, sb64, st64, sz64);
    EXPECT_EQ(out.find("karyo_cstack_frame"), std::string::npos) << out;
    EXPECT_NE(out.find("65544"), std::string::npos) << out;
  }

  // 6. Adversarial: `memcpy` copying a `SelfStore` spilled pointer out to another buffer -> fails closed!
  //    Use a 64-byte `memcpy` so Round-1 `instcombine` preserves the `MemCpyInst` into compaction.
  {
    const std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)

define i64 @test_fn(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_cstack, i8 0, i64 65544, i1 false)
  %buf = getelementptr inbounds i8, ptr %karyo_cstack, i64 65472
  %slot = getelementptr inbounds i8, ptr %karyo_cstack, i64 65480
  %buf_i = ptrtoint ptr %buf to i64
  store i64 %buf_i, ptr %slot, align 8
  %dst = inttoptr i64 %rcx to ptr
  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %dst, ptr align 1 %buf, i64 64, i1 false)
  ret i64 0
}
)";
    const std::string out = run_opt(Arch::X86_64, ir, sb64, st64, sz64);
    EXPECT_EQ(out.find("karyo_cstack_frame"), std::string::npos) << out;
    EXPECT_NE(out.find("65544"), std::string::npos) << out;
  }

  // 7. `priv_accesses` with ONLY dead stores allocates NO `%karyo_cstack_priv` and NO `priv` memset!
  {
    const std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare i64 @ext_use(i64)

define i64 @test_fn(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_cstack, i8 0, i64 65544, i1 false)
  %dead_priv = getelementptr inbounds i8, ptr %karyo_cstack, i64 64000
  store i64 %rcx, ptr %dead_priv, align 8
  %buf = getelementptr inbounds i8, ptr %karyo_cstack, i64 65504
  %buf_i = ptrtoint ptr %buf to i64
  %r = call i64 @ext_use(i64 %buf_i)
  ret i64 %r
}
)";
    const std::string out = run_opt(Arch::X86_64, ir, sb64, st64, sz64);
    EXPECT_NE(out.find("karyo_cstack_frame"), std::string::npos) << out;
    EXPECT_EQ(out.find("karyo_cstack_priv"), std::string::npos) << out;
    EXPECT_EQ(out.find("65544"), std::string::npos) << out;
  }

  // 8. x86-32 `and %p, -16` + `zext i32 -> i64` + `trunc i64 -> i32` compacts cleanly!
  {
    const VA sb32 = 0xFF000000ULL;
    const VA st32 = sb32 + 0x10000ULL;
    const uint64_t sz32 = 0x10004ULL;  // 65540
    const std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare i32 @ext32(i32)

define i32 @test_fn(i32 %ecx, i32 %edx) {
entry:
  %karyo_cstack = alloca [65540 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_cstack, i8 0, i64 65540, i1 false)
  %p = ptrtoint ptr %karyo_cstack to i32
  %p1 = add i32 %p, 65532
  %p2 = and i32 %p1, -16
  %p3 = add i32 %p2, -32
  %z = zext i32 %p3 to i64
  %z2 = add i64 %z, 8
  %t = trunc i64 %z2 to i32
  %r = call i32 @ext32(i32 %t)
  ret i32 %r
}
)";
    const std::string out = run_opt(Arch::X86, ir, sb32, st32, sz32);
    EXPECT_NE(out.find("karyo_cstack_frame"), std::string::npos) << out;
    EXPECT_EQ(out.find("65540"), std::string::npos) << out;
  }

  // 9. Volatile store in `priv_accesses` is NEVER erased!
  {
    const std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare i64 @ext_use(i64)

define i64 @test_fn(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_cstack, i8 0, i64 65544, i1 false)
  %vol_slot = getelementptr inbounds i8, ptr %karyo_cstack, i64 64000
  store volatile i64 %rcx, ptr %vol_slot, align 8
  %buf = getelementptr inbounds i8, ptr %karyo_cstack, i64 65504
  %buf_i = ptrtoint ptr %buf to i64
  %r = call i64 @ext_use(i64 %buf_i)
  ret i64 %r
}
)";
    const std::string out = run_opt(Arch::X86_64, ir, sb64, st64, sz64);
    EXPECT_NE(out.find("store volatile i64"), std::string::npos) << out;
  }

  // 10. Adversarial (Bug 3a): non-dominating `SelfStore` in `b1` with `call @ext_mut` in `entry` reaching
  //     `load %slot` in `join` via two distinct `readonly` arms (`b2`, `b3`) so GVN cannot PRE the load ->
  //     `!dt.dominates(si, ld)` must fail closed even though `si` cannot reach `ext_mut`!
  {
    const std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare i64 @ext_mut(i64)
declare i64 @ext_ro(i64) memory(read)

define i64 @test_fn(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_cstack, i8 0, i64 65544, i1 false)
  %buf = getelementptr inbounds i8, ptr %karyo_cstack, i64 65472
  %slot = getelementptr inbounds i8, ptr %karyo_cstack, i64 65520
  %buf_i = ptrtoint ptr %buf to i64
  %slot_i = ptrtoint ptr %slot to i64
  %m = call i64 @ext_mut(i64 %slot_i)
  switch i64 %rcx, label %b3 [
    i64 0, label %b1
    i64 1, label %b2
  ]
b1:
  store i64 %buf_i, ptr %slot, align 8
  br label %join
b2:
  %k2 = call i64 @ext_ro(i64 %rdx)
  br label %join
b3:
  %k3 = call i64 @ext_ro(i64 %r8)
  br label %join
join:
  %p = phi i64 [ 0, %b1 ], [ %k2, %b2 ], [ %k3, %b3 ]
  %reloaded = load i64, ptr %slot, align 8
  %r = call i64 @ext_ro(i64 %reloaded)
  %s1 = add i64 %m, %p
  %res = add i64 %s1, %r
  ret i64 %res
}
)";
    const std::string out = run_opt(Arch::X86_64, ir, sb64, st64, sz64);
    EXPECT_EQ(out.find("karyo_cstack_frame"), std::string::npos) << out;
    EXPECT_NE(out.find("65544"), std::string::npos) << out;
  }

  // 11. Adversarial (Bug 3b): `SelfStore` followed by untracked `store i64` through an aliased global pointer
  //     before `load %slot` must fail closed!
  {
    const std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare i64 @ext_use(i64)

define i64 @test_fn(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_cstack, i8 0, i64 65544, i1 false)
  %buf = getelementptr inbounds i8, ptr %karyo_cstack, i64 65472
  %slot = getelementptr inbounds i8, ptr %karyo_cstack, i64 65520
  %buf_i = ptrtoint ptr %buf to i64
  %slot_i = ptrtoint ptr %slot to i64
  %g = inttoptr i64 5368713216 to ptr addrspace(1)
  store i64 %slot_i, ptr addrspace(1) %g, align 8
  store i64 %buf_i, ptr %slot, align 8
  %p_int = load i64, ptr addrspace(1) %g, align 8
  %p = inttoptr i64 %p_int to ptr addrspace(1)
  store i64 %rdx, ptr addrspace(1) %p, align 8
  %reloaded = load i64, ptr %slot, align 8
  %r = call i64 @ext_use(i64 %reloaded)
  ret i64 %r
}
)";
    const std::string out = run_opt(Arch::X86_64, ir, sb64, st64, sz64);
    EXPECT_EQ(out.find("karyo_cstack_frame"), std::string::npos) << out;
    EXPECT_NE(out.find("65544"), std::string::npos) << out;
  }

  // 12. Adversarial (Bug 4): volatile `SelfStore` into a `priv` slot must fail closed (never emit OOB ptrtoint!).
  {
    const std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare i64 @ext_use(i64)

define i64 @test_fn(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_cstack, i8 0, i64 65544, i1 false)
  %low_slot = getelementptr inbounds i8, ptr %karyo_cstack, i64 16
  %low_i = ptrtoint ptr %low_slot to i64
  %priv_slot = getelementptr inbounds i8, ptr %karyo_cstack, i64 64000
  store volatile i64 %low_i, ptr %priv_slot, align 8
  %buf = getelementptr inbounds i8, ptr %karyo_cstack, i64 65504
  %buf_i = ptrtoint ptr %buf to i64
  %r = call i64 @ext_use(i64 %buf_i)
  ret i64 %r
}
)";
    const std::string out = run_opt(Arch::X86_64, ir, sb64, st64, sz64);
    EXPECT_EQ(out.find("karyo_cstack_frame"), std::string::npos) << out;
    EXPECT_NE(out.find("65544"), std::string::npos) << out;
  }

  // 13. Adversarial (Bug 5): over-aligned `alloca [65544 x i8], align 32` preserves `align 32` on
  // `%karyo_cstack_frame`!
  {
    const std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare i64 @ext_use(i64)

define i64 @test_fn(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 32
  call void @llvm.memset.p0.i64(ptr align 32 %karyo_cstack, i8 0, i64 65544, i1 false)
  %buf = getelementptr inbounds i8, ptr %karyo_cstack, i64 65488
  %buf_i = ptrtoint ptr %buf to i64
  %r = call i64 @ext_use(i64 %buf_i)
  %aligned_slot = getelementptr inbounds i8, ptr %karyo_cstack, i64 65504
  %v = load i64, ptr %aligned_slot, align 32
  %res = add i64 %r, %v
  ret i64 %res
}
)";
    const std::string out = run_opt(Arch::X86_64, ir, sb64, st64, sz64);
    EXPECT_NE(out.find("%karyo_cstack_frame = alloca"), std::string::npos) << out;
    EXPECT_NE(out.find("align 32"), std::string::npos) << out;
    EXPECT_EQ(out.find("65544"), std::string::npos) << out;
  }

  // 14. Custom user stack arena (`%user_stack`) is never compacted by `partition_and_compact_stack_arena()`.
  {
    const std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare i64 @ext_use(i64)

define i64 @test_fn(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
entry:
  %user_stack = alloca [65544 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %user_stack, i8 0, i64 65544, i1 false)
  %buf = getelementptr inbounds i8, ptr %user_stack, i64 65504
  %buf_i = ptrtoint ptr %buf to i64
  %r = call i64 @ext_use(i64 %buf_i)
  ret i64 %r
}
)";
    auto lm = LiftedModule::from_ir(ir, Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    OverlayMap ov;
    ConcolicOptions opts;
    opts.entry_va = 0x140001000ULL;
    opts.fresh_stack = true;
    opts.stack_base = sb64;
    opts.stack_top = st64;
    opts.post_opt.level = ConcolicOptLevel::Full;
    std::vector<MemoryArenaSpec> arenas;
    arenas.push_back(MemoryArenaSpec{"user_stack", sb64, sz64, true});
    std::unordered_map<VA, IATImportBinding> empty_iat;
    std::unordered_map<std::string, VA> empty_syms;
    PostOptContext pctx{*lm, "test_fn", Arch::X86_64, ov, opts, arenas, 0, empty_iat, empty_iat, {}, empty_syms, {}};
    ConcolicPostOptimizer opt(std::move(pctx));
    opt.run_full();
    std::string verr;
    ASSERT_TRUE(lm->verify(&verr)) << verr;
    const std::string out = lm->to_ir_string();
    EXPECT_EQ(out.find("karyo_cstack_frame"), std::string::npos) << out;
    EXPECT_NE(out.find("65544"), std::string::npos) << out;
  }

  // 15. Adversarial: `call_ret_push_stores` store preceded by an escape sink (`@ext_id`) and followed by an
  //     untracked `LoadInst` from `%p` must NOT be erased by `partition_and_compact_stack_arena()`!
  {
    const std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare ptr @ext_id(ptr)

define i64 @test_fn(i64 %rcx, i64 %rdx, i64 %r8, i64 %r9) {
entry:
  %karyo_cstack = alloca [65544 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_cstack, i8 0, i64 65544, i1 false)
  %ret_slot = getelementptr inbounds i8, ptr %karyo_cstack, i64 65464
  %p = call ptr @ext_id(ptr %ret_slot)
  store i64 5368713240, ptr %ret_slot, align 1
  %v = load i64, ptr %p, align 8
  ret i64 %v
}
)";
    auto lm = LiftedModule::from_ir(ir, Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(lm, nullptr);
    std::vector<llvm::WeakVH> ret_pushes;
    llvm::Function* fn = lm->module().getFunction("test_fn");
    ASSERT_NE(fn, nullptr);
    for (llvm::BasicBlock& bb : *fn) {
      for (llvm::Instruction& inst : bb) {
        if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
          ret_pushes.push_back(si);
        }
      }
    }
    ASSERT_EQ(ret_pushes.size(), 1u);
    OverlayMap ov;
    ConcolicOptions opts;
    opts.entry_va = 0x140001000ULL;
    opts.fresh_stack = true;
    opts.stack_base = sb64;
    opts.stack_top = st64;
    opts.post_opt.level = ConcolicOptLevel::Full;
    std::vector<MemoryArenaSpec> arenas;
    arenas.push_back(MemoryArenaSpec{"karyo_cstack", sb64, sz64, true});
    std::unordered_map<VA, IATImportBinding> empty_iat;
    std::unordered_map<std::string, VA> empty_syms;
    PostOptContext pctx{*lm, "test_fn", Arch::X86_64, ov, opts,       arenas,
                        0,   empty_iat, empty_iat,    {}, empty_syms, std::move(ret_pushes)};
    ConcolicPostOptimizer opt(std::move(pctx));
    opt.run_full();
    std::string verr;
    ASSERT_TRUE(lm->verify(&verr)) << verr;
    const std::string out = lm->to_ir_string();
    EXPECT_NE(out.find("5368713240"), std::string::npos) << out;
  }

  // 16. Adversarial: `any_pti_adjusted` strips poison-generating flags (`zext nneg`, `add nuw`, `trunc nuw`)!
  {
    const VA sb32 = 0xFF000000ULL;
    const VA st32 = sb32 + 0x10000ULL;
    const uint64_t sz32 = 0x10004ULL;
    const std::string ir = R"(
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare i32 @ext32(i32)

define i32 @test_fn(i32 %ecx, i32 %edx) {
entry:
  %karyo_cstack = alloca [65540 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %karyo_cstack, i8 0, i64 65540, i1 false)
  %p = ptrtoint ptr %karyo_cstack to i32
  %z = zext nneg i32 %p to i64
  %z2 = add nuw i64 %z, 65504
  %t = trunc nuw i64 %z2 to i32
  %r = call i32 @ext32(i32 %t)
  ret i32 %r
}
)";
    const std::string out = run_opt(Arch::X86, ir, sb32, st32, sz32);
    EXPECT_NE(out.find("karyo_cstack_frame"), std::string::npos) << out;
    EXPECT_EQ(out.find("65540"), std::string::npos) << out;
    EXPECT_EQ(out.find("trunc nuw"), std::string::npos) << out;
    EXPECT_EQ(out.find("zext nneg"), std::string::npos) << out;
  }
}

TEST(EvalWalkTest, Win64EntryParamTrimmingWhenNumArgsLessThanFour) {
  const VA base = 0x140001000ULL;

  // (a) `num_args = 0`: `mov eax, 42; ret` -> 0-arg signature `()`, valid COFF emission.
  {
    const std::vector<uint8_t> text = {0xB8, 42, 0, 0, 0, 0xC3};
    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.func_name = "fn_zero_args";
    opts.num_args = 0;
    auto rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    std::string err;
    ASSERT_TRUE(rep.module->verify(&err)) << err;
    auto* fn = rep.module->module().getFunction("fn_zero_args");
    ASSERT_NE(fn, nullptr);
    EXPECT_EQ(fn->arg_size(), 0u) << rep.module->to_ir_string();
    auto coff = rep.module->emit_coff_object();
    EXPECT_FALSE(coff.empty());
  }

  // (b) `num_args = 1` with live read of non-arg `r8`: emits 1-arg `(i64 %rcx)` and reads `r8` via `entry_reg`.
  {
    const std::vector<uint8_t> text_r8 = {
        0x4A, 0x8D, 0x04, 0x01,  // lea rax, [rcx + r8]
        0xC3,                    // ret
    };
    WalkHarness h(build_pe64(text_r8, {}));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.func_name = "fn_one_arg_with_r8";
    opts.num_args = 1;
    opts.symbolic_non_arg_regs = true;
    auto rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    std::string err;
    ASSERT_TRUE(rep.module->verify(&err)) << err;
    auto* fn = rep.module->module().getFunction("fn_one_arg_with_r8");
    ASSERT_NE(fn, nullptr);
    ASSERT_EQ(fn->arg_size(), 1u) << rep.module->to_ir_string();
    EXPECT_EQ(fn->getArg(0)->getName(), "rcx");
    const std::string ir = rep.module->to_ir_string();
    EXPECT_NE(ir.find(karyo::intrinsics::kEntryReg), std::string::npos) << ir;
  }

  // (c) `num_args = 2`: `lea rax, [rcx + rdx]; ret` -> `(i64 %rcx, i64 %rdx)` and valid COFF emission.
  {
    const std::vector<uint8_t> text = {0x48, 0x8D, 0x04, 0x11, 0xC3};  // lea rax, [rcx + rdx]; ret
    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.func_name = "fn_two_args";
    opts.num_args = 2;
    auto rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    std::string err;
    ASSERT_TRUE(rep.module->verify(&err)) << err;
    auto* fn = rep.module->module().getFunction("fn_two_args");
    ASSERT_NE(fn, nullptr);
    ASSERT_EQ(fn->arg_size(), 2u) << rep.module->to_ir_string();
    EXPECT_EQ(fn->getArg(0)->getName(), "rcx");
    EXPECT_EQ(fn->getArg(1)->getName(), "rdx");
    auto coff = rep.module->emit_coff_object();
    EXPECT_FALSE(coff.empty());
  }

  // (d) `num_args = 3`, `4`, `6`, and non-empty `symbolic_regs` with `num_args = 1`.
  {
    const std::vector<uint8_t> text = {0x48, 0x89, 0xC8, 0xC3};  // mov rax, rcx; ret
    WalkHarness h(build_pe64(text, {}));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);

    for (auto [nargs, expect_params] : std::vector<std::pair<uint32_t, unsigned>>{{3, 3}, {4, 4}, {6, 4}}) {
      ConcolicOptions opts;
      opts.entry_va = base;
      opts.func_name = "fn_n_" + std::to_string(nargs);
      opts.num_args = nargs;
      auto rep = ex.explore(h.ov, opts);
      ASSERT_NE(rep.module, nullptr);
      auto* fn = rep.module->module().getFunction(opts.func_name);
      ASSERT_NE(fn, nullptr);
      EXPECT_EQ(fn->arg_size(), expect_params) << "num_args=" << nargs;
    }

    ConcolicOptions sym_opts;
    sym_opts.entry_va = base;
    sym_opts.func_name = "fn_sym_regs";
    sym_opts.num_args = 1;
    sym_opts.symbolic_regs = {"r8"};
    auto rep = ex.explore(h.ov, sym_opts);
    ASSERT_NE(rep.module, nullptr);
    auto* fn = rep.module->module().getFunction("fn_sym_regs");
    ASSERT_NE(fn, nullptr);
    EXPECT_EQ(fn->arg_size(), 4u) << rep.module->to_ir_string();
  }
}

TEST(EvalWalkTest, CallEffectPreservedFlagsAndVoidRetReg) {
  const VA base = 0x140001000ULL;
  const VA base32 = 0x00401000ULL;

  // (a) Win64 direct call with default `ret_kind` and `preserved_regs = {"RAX", "RFLAGS"}`:
  //     preserves `RAX = 0x1234` and `ZF = 1` across the call (zero `clobber_reg` calls).
  {
    std::vector<uint8_t> code = {
        0xB8, 0x34, 0x12, 0x00, 0x00,  // mov eax, 0x1234
        0x39, 0xC9,                    // cmp ecx, ecx (ZF=1, CF=0)
        0xE8, 0x14, 0x00, 0x00, 0x00,  // call base + 0x20 (next = base + 0x0C)
        0x75, 0x01,                    // jnz +1 (bad)
        0xC3,                          // ret (returns preserved 0x1234)
        0xB8, 0xEF, 0xBE, 0xAD, 0xDE,  // bad: mov eax, 0xDEADBEEF
        0xC3,                          // ret
    };
    code.resize(0x20, 0x90);
    code.push_back(0xC3);  // helper stub at base + 0x20

    WalkHarness h(build_pe64(code, {}));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.post_opt.level = ConcolicOptLevel::Full;
    CallEffect eff;
    eff.symbol_name = "print_hello";
    eff.arity = 0;
    eff.preserved_regs = {"RAX", "RFLAGS"};
    opts.call_boundary.callee_effects[base + 0x20] = eff;

    ConcolicReport rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    const std::string ir = rep.module->to_ir_string();
    EXPECT_NE(ir.find("@print_hello()"), std::string::npos) << ir;
    EXPECT_NE(ir.find("ret i64 4660"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("3735928559"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("@karyo.intrinsic.clobber_reg"), std::string::npos) << ir;

    // Adversarial negative: explicit `ret_kind = Gpr` MUST still overwrite `RAX` even when `"RAX"` is listed.
    opts.call_boundary.callee_effects[base + 0x20].ret_kind = AbiValKind::Gpr;
    ConcolicReport rep_clob = ex.explore(h.ov, opts);
    ASSERT_NE(rep_clob.module, nullptr);
    const std::string ir_clob = rep_clob.module->to_ir_string();
    EXPECT_NE(ir_clob.find("@print_hello()"), std::string::npos) << ir_clob;
    EXPECT_EQ(ir_clob.find("ret i64 4660"), std::string::npos) << ir_clob;
  }

  // (b) Selective flag preservation: `preserved_regs = {"RAX", "ZF"}` preserves `ZF` while still clobbering `CF`.
  {
    std::vector<uint8_t> code = {
        0xB8, 0x05, 0x00, 0x00, 0x00,  // mov eax, 5
        0x39, 0xC9,                    // cmp ecx, ecx (ZF=1, CF=0)
        0xE8, 0x14, 0x00, 0x00, 0x00,  // call base + 0x20
        0x75, 0x05,                    // jnz bad
        0x48, 0x11, 0xC0,              // adc rax, rax (depends on CF!)
        0xC3,                          // ret
        0x31, 0xC0,                    // bad: xor eax, eax
        0xC3,                          // ret
    };
    code.resize(0x20, 0x90);
    code.push_back(0xC3);

    WalkHarness h(build_pe64(code, {}));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.post_opt.level = ConcolicOptLevel::Full;
    CallEffect eff;
    eff.symbol_name = "keep_zf_only";
    eff.arity = 0;
    eff.preserved_regs = {"RAX", "ZF"};
    opts.call_boundary.callee_effects[base + 0x20] = eff;

    ConcolicReport rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    const std::string ir = rep.module->to_ir_string();
    // `ZF` stayed 1 so `bad` (`ret i64 0`) was pruned, while `CF` was clobbered so `adc rax, rax` must NOT fold to 10.
    EXPECT_EQ(ir.find("ret i64 0"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("ret i64 10"), std::string::npos) << ir;
    EXPECT_NE(ir.find("@karyo.intrinsic.clobber_reg"), std::string::npos) << ir;
  }

  // (c) Direct tail call returning to `sentinel_va` with default `ret_kind` and `preserved_regs = {"RAX"}`
  //     must return the preserved pre-call `RAX` value cleanly (never invalid ValueId 0).
  {
    std::vector<uint8_t> code = {
        0xB8, 0xAA, 0x55, 0x00, 0x00,  // mov eax, 0x55AA
        0xE9, 0x16, 0x00, 0x00, 0x00,  // jmp base + 0x20 (tail call)
    };
    code.resize(0x20, 0x90);
    code.push_back(0xC3);

    WalkHarness h(build_pe64(code, {}));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.post_opt.level = ConcolicOptLevel::Full;
    CallEffect eff;
    eff.symbol_name = "void_tail_helper";
    eff.arity = 0;
    eff.preserved_regs = {"RAX", "RFLAGS"};
    opts.call_boundary.callee_effects[base + 0x20] = eff;

    ConcolicReport rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    std::string err;
    ASSERT_TRUE(rep.module->verify(&err)) << err;
    const std::string ir = rep.module->to_ir_string();
    EXPECT_NE(ir.find("@void_tail_helper()"), std::string::npos) << ir;
    EXPECT_NE(ir.find("ret i64 21930"), std::string::npos) << ir;
  }

  // (d) Indirect call (`site_effects`) with default `ret_kind` and `preserved_regs = {"RAX", "RFLAGS"}`.
  {
    const std::vector<uint8_t> code = {
        0xB8, 0x77, 0x00, 0x00, 0x00,  // mov eax, 0x77
        0x39, 0xC9,                    // cmp ecx, ecx (ZF=1)
        0xFF, 0xD1,                    // call rcx (at base + 7)
        0x75, 0x01,                    // jnz +1
        0xC3,                          // ret (0x77 = 119)
        0x31, 0xC0,                    // xor eax, eax
        0xC3,                          // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.post_opt.level = ConcolicOptLevel::Full;
    CallEffect eff;
    eff.arity = 0;
    eff.preserved_regs = {"RAX", "RFLAGS"};
    opts.call_boundary.site_effects[base + 7] = eff;

    ConcolicReport rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    const std::string ir = rep.module->to_ir_string();
    EXPECT_NE(ir.find("ret i64 119"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("ret i64 0"), std::string::npos) << ir;
  }

  // (e) x86-32: default `ret_kind` with `preserved_regs = {"EAX", "EFLAGS"}` preserves `EAX` and flags;
  //     explicit `ret_kind = Gpr` still overwrites `EAX`.
  {
    std::vector<uint8_t> code32 = {
        0xB8, 0x42, 0x00, 0x00, 0x00,  // mov eax, 0x42
        0x39, 0xC0,                    // cmp eax, eax (ZF=1)
        0xE8, 0x14, 0x00, 0x00, 0x00,  // call base32 + 0x20
        0x75, 0x01,                    // jnz +1
        0xC3,                          // ret (0x42 = 66)
        0x31, 0xC0,                    // xor eax, eax
        0xC3,                          // ret
    };
    code32.resize(0x20, 0x90);
    code32.push_back(0xC3);

    WalkHarness h(build_pe32(code32));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base32;
    opts.num_args = 0;
    opts.post_opt.level = ConcolicOptLevel::Full;
    CallEffect eff;
    eff.symbol_name = "void_x86_helper";
    eff.arity = 0;
    eff.preserved_regs = {"EAX", "EFLAGS"};
    opts.call_boundary.callee_effects[base32 + 0x20] = eff;

    ConcolicReport rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    const std::string ir = rep.module->to_ir_string();
    EXPECT_NE(ir.find("ret i32 66"), std::string::npos) << ir;

    opts.call_boundary.callee_effects[base32 + 0x20].ret_kind = AbiValKind::Gpr;
    ConcolicReport rep_clob = ex.explore(h.ov, opts);
    ASSERT_NE(rep_clob.module, nullptr);
    EXPECT_EQ(rep_clob.module->to_ir_string().find("ret i32 66"), std::string::npos) << rep_clob.module->to_ir_string();
  }

  // (f) Adversarial x86-32: call site 1 caches `helper_i64` with `ret_kind = Gpr64` (`EDX:EAX`),
  //     and call site 2 calls the same symbol with default `ret_kind` and `preserved_regs = {"EAX"}`.
  //     Because `plan.ret_kind == Gpr64` and `ret_explicit` are inherited from `existing_sig`, `EAX`
  //     MUST NOT stay stale while `EDX` is overwritten (no split `EDX:EAX` return).
  {
    std::vector<uint8_t> code32 = {
        0xE8, 0x1B, 0x00, 0x00, 0x00,  // call base32 + 0x20 (site 1: caches Gpr64)
        0xB8, 0x34, 0x12, 0x00, 0x00,  // mov eax, 0x1234
        0xE8, 0x11, 0x00, 0x00, 0x00,  // call base32 + 0x20 (site 2: default ret_kind, preserved_regs={"EAX"})
        0xC3,                          // ret (must NOT fold to 0x1234!)
    };
    code32.resize(0x20, 0x90);
    code32.push_back(0xC3);

    WalkHarness h(build_pe32(code32));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base32;
    opts.num_args = 0;
    opts.post_opt.level = ConcolicOptLevel::Full;
    CallEffect eff1;
    eff1.symbol_name = "helper_i64";
    eff1.arity = 0;
    eff1.ret_kind = AbiValKind::Gpr64;
    CallEffect eff2;
    eff2.symbol_name = "helper_i64";
    eff2.arity = 0;
    eff2.preserved_regs = {"EAX"};
    opts.call_boundary.site_effects[base32 + 0] = eff1;
    opts.call_boundary.site_effects[base32 + 10] = eff2;

    ConcolicReport rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    const std::string ir = rep.module->to_ir_string();
    EXPECT_EQ(ir.find("ret i32 4660"), std::string::npos) << ir;
  }
}

TEST(EvalWalkTest, StackOutParamSyncWindowAndWin32ExactClobberWidths) {
  const VA base = 0x140001000ULL;

  // (a) `WriteFile(h, &buf, 4, &written, NULL)` under DEFAULT `stack_out_param_sync_bytes = 0` (256B fail-closed):
  //     `&written` at `[rsp+0x40]`, saved VM context `0x11223344` only **4 bytes higher** at `[rsp+0x44]`,
  //     and read-only `&buf` at `[rsp+0x30]`:
  //     - `WriteFile` arg 3 clobbers ONLY `[rsp+0x40, rsp+0x44)` (4 bytes), so `[rsp+0x44]` survives as `0x11223344`!
  //     - `WriteFile` arg 1 (`lpBuffer`) is read-only (0 write bytes), so `[rsp+0x30]` survives as `0x22`!
  //     - Adversarial check: reading `[rsp+0x40]` after `WriteFile` MUST NOT fold stale pre-call `0x77`!
  {
    auto build_writefile_case = [&](bool read_written_slot) {
      std::vector<uint8_t> code;
      // sub rsp, 0x68
      code.insert(code.end(), {0x48, 0x83, 0xEC, 0x68});
      // mov dword ptr [rsp+0x30], 0x22 (read-only lpBuffer)
      code.insert(code.end(), {0xC7, 0x44, 0x24, 0x30, 0x22, 0x00, 0x00, 0x00});
      // mov dword ptr [rsp+0x40], 0x77 (lpNumberOfBytesWritten out-param)
      code.insert(code.end(), {0xC7, 0x44, 0x24, 0x40, 0x77, 0x00, 0x00, 0x00});
      // mov dword ptr [rsp+0x44], 0x11223344 (immediately adjacent 4 bytes past &written!)
      code.insert(code.end(), {0xC7, 0x44, 0x24, 0x44, 0x44, 0x33, 0x22, 0x11});
      // lea rdx, [rsp+0x30]; mov r8d, 4; lea r9, [rsp+0x40]; mov qword ptr [rsp+0x20], 0
      code.insert(code.end(), {0x48, 0x8D, 0x54, 0x24, 0x30});
      code.insert(code.end(), {0x41, 0xB8, 0x04, 0x00, 0x00, 0x00});
      code.insert(code.end(), {0x4C, 0x8D, 0x4C, 0x24, 0x40});
      code.insert(code.end(), {0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00});
      // call base + 0x80
      const uint32_t call_next_off = static_cast<uint32_t>(code.size() + 5);
      const int32_t rel = static_cast<int32_t>(0x80u - call_next_off);
      code.push_back(0xE8);
      for (int i = 0; i < 4; ++i)
        code.push_back(static_cast<uint8_t>((rel >> (8 * i)) & 0xFF));
      if (read_written_slot) {
        code.insert(code.end(), {0x8B, 0x44, 0x24, 0x40});  // mov eax, [rsp+0x40]
      } else {
        code.insert(code.end(), {0x8B, 0x44, 0x24, 0x44});  // mov eax, [rsp+0x44]
        code.insert(code.end(), {0x03, 0x44, 0x24, 0x30});  // add eax, [rsp+0x30]
      }
      code.insert(code.end(), {0x48, 0x83, 0xC4, 0x68, 0xC3});  // add rsp, 0x68; ret
      code.resize(0x80, 0x90);
      code.push_back(0xC3);
      return code;
    };

    auto run_wf = [&](bool read_written_slot) {
      WalkHarness h(build_pe64(build_writefile_case(read_written_slot), {}));
      ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
      ConcolicOptions opts;
      opts.entry_va = base;
      opts.num_args = 1;
      opts.post_opt.level = ConcolicOptLevel::Full;
      CallEffect wf;
      wf.symbol_name = "__karyo_iat_WriteFile";
      wf.arity = 5;
      opts.call_boundary.callee_effects[base + 0x80] = wf;
      return ex.explore(h.ov, opts).module->to_ir_string();
    };

    // 0x11223344 + 0x22 = 0x11223366 = 287454054 (proves exact 4B write + 0B read-only lpBuffer under 256B default).
    const std::string ir_adj = run_wf(/*read_written_slot=*/false);
    EXPECT_NE(ir_adj.find("ret i64 287454054"), std::string::npos) << ir_adj;
    // Reading `[rsp+0x40]` MUST NOT fold stale pre-call 0x77 (119).
    const std::string ir_out = run_wf(/*read_written_slot=*/true);
    EXPECT_EQ(ir_out.find("ret i64 119"), std::string::npos) << ir_out;
  }

  // (b) Adversarial default-window soundness: `ReadFile(h, &buf, 128, &nread, NULL)` under DEFAULT
  //     `stack_out_param_sync_bytes = 0` (256B fail-closed):
  //     arg 1 (`&buf` at `[rsp+0x28]`) is a variable-size output buffer (`std::nullopt`), so reading
  //     `[rsp+0x68]` (64 bytes into `&buf`) MUST NOT fold to stale pre-call `0x55`!
  {
    std::vector<uint8_t> code;
    code.insert(code.end(), {0x48, 0x81, 0xEC, 0xC8, 0x00, 0x00, 0x00});              // sub rsp, 0xC8
    code.insert(code.end(), {0xC7, 0x44, 0x24, 0x68, 0x55, 0x00, 0x00, 0x00});        // [rsp+0x68] = 0x55
    code.insert(code.end(), {0x48, 0x8D, 0x54, 0x24, 0x28});                          // lea rdx, [rsp+0x28]
    code.insert(code.end(), {0x41, 0xB8, 0x80, 0x00, 0x00, 0x00});                    // mov r8d, 128
    code.insert(code.end(), {0x4C, 0x8D, 0x8C, 0x24, 0xB0, 0x00, 0x00, 0x00});        // lea r9, [rsp+0xB0]
    code.insert(code.end(), {0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00});  // [rsp+0x20] = 0
    const uint32_t call_next_off = static_cast<uint32_t>(code.size() + 5);
    const int32_t rel = static_cast<int32_t>(0x80u - call_next_off);
    code.push_back(0xE8);
    for (int i = 0; i < 4; ++i)
      code.push_back(static_cast<uint8_t>((rel >> (8 * i)) & 0xFF));
    code.insert(code.end(), {0x8B, 0x44, 0x24, 0x68});                          // mov eax, [rsp+0x68]
    code.insert(code.end(), {0x48, 0x81, 0xC4, 0xC8, 0x00, 0x00, 0x00, 0xC3});  // add rsp, 0xC8; ret
    code.resize(0x80, 0x90);
    code.push_back(0xC3);

    WalkHarness h(build_pe64(code, {}));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.post_opt.level = ConcolicOptLevel::Full;
    CallEffect rf;
    rf.symbol_name = "__karyo_iat_ReadFile";
    rf.arity = 5;
    opts.call_boundary.callee_effects[base + 0x80] = rf;

    const std::string ir = ex.explore(h.ov, opts).module->to_ir_string();
    EXPECT_EQ(ir.find("ret i64 85"), std::string::npos) << ir;
  }

  // (c) Custom unknown external helper with `stack_out_param_sync_bytes = 8`:
  //     passing `[rsp+0x20]` clobbers `[rsp+0x20, rsp+0x28)` (8 bytes) while preserving `[rsp+0x28]`!
  //     Adversarial checks:
  //     - Reading `[rsp+0x20]` after the call MUST NOT fold to stale `0x11111111`.
  //     - Setting `stack_out_param_sync_bytes = 0` falls back to conservative 256B, clobbering `[rsp+0x28]` too!
  {
    auto build_case = [&](bool read_at_28) {
      std::vector<uint8_t> code;
      code.insert(code.end(), {0x48, 0x83, 0xEC, 0x48});                                // sub rsp, 0x48
      code.insert(code.end(), {0x48, 0xC7, 0x44, 0x24, 0x20, 0x11, 0x11, 0x11, 0x11});  // [rsp+0x20] = 0x11111111
      code.insert(code.end(), {0x48, 0xC7, 0x44, 0x24, 0x28, 0x22, 0x22, 0x22, 0x22});  // [rsp+0x28] = 0x22222222
      code.insert(code.end(), {0x48, 0x8D, 0x4C, 0x24, 0x20});                          // lea rcx, [rsp+0x20]
      const uint32_t call_next_off = static_cast<uint32_t>(code.size() + 5);
      const int32_t rel = static_cast<int32_t>(0x60u - call_next_off);
      code.push_back(0xE8);
      for (int i = 0; i < 4; ++i)
        code.push_back(static_cast<uint8_t>((rel >> (8 * i)) & 0xFF));
      if (read_at_28) {
        code.insert(code.end(), {0x48, 0x8B, 0x44, 0x24, 0x28});  // mov rax, [rsp+0x28]
      } else {
        code.insert(code.end(), {0x48, 0x8B, 0x44, 0x24, 0x20});  // mov rax, [rsp+0x20]
      }
      code.insert(code.end(), {0x48, 0x83, 0xC4, 0x48, 0xC3});  // add rsp, 0x48; ret
      code.resize(0x60, 0x90);
      code.push_back(0xC3);
      return code;
    };

    auto run_case = [&](bool read_at_28, uint64_t sync_bytes) {
      WalkHarness h(build_pe64(build_case(read_at_28), {}));
      ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
      ConcolicOptions opts;
      opts.entry_va = base;
      opts.num_args = 0;
      opts.post_opt.level = ConcolicOptLevel::Full;
      opts.call_boundary.stack_out_param_sync_bytes = sync_bytes;
      CallEffect eff;
      eff.symbol_name = "custom_out8_helper";
      eff.arity = 1;
      opts.call_boundary.callee_effects[base + 0x60] = eff;
      return ex.explore(h.ov, opts).module->to_ir_string();
    };

    // With sync_bytes = 8: [rsp+0x28] survives (0x22222222 = 572662306), [rsp+0x20] is clobbered.
    const std::string ir_keep28 = run_case(/*read_at_28=*/true, 8);
    EXPECT_NE(ir_keep28.find("ret i64 572662306"), std::string::npos) << ir_keep28;
    const std::string ir_clob20 = run_case(/*read_at_28=*/false, 8);
    EXPECT_EQ(ir_clob20.find("ret i64 286331153"), std::string::npos) << ir_clob20;

    // With sync_bytes = 0 (default conservative 256B): [rsp+0x28] is also clobbered!
    const std::string ir_clob28_zero = run_case(/*read_at_28=*/true, 0);
    EXPECT_EQ(ir_clob28_zero.find("ret i64 572662306"), std::string::npos) << ir_clob28_zero;
  }
}

TEST(EvalWalkTest, CustomCallFnIgnoredOnStraightLineFallthroughAndLocalizeFreshStackFalseArg) {
  const VA base = 0x140001000ULL;

  // 1. Straight-line block-split fallthrough (>64 insns) MUST NOT invoke `custom_call_effect_fn`,
  //    while an actual `call` instruction at the end DOES invoke it.
  {
    std::vector<uint8_t> code;
    code.insert(code.end(), {0x48, 0x89, 0xC8});  // mov rax, rcx
    // 80 straight-line `add rax, 1` instructions (4 bytes each = 320 bytes; forces mid-block split!).
    for (int i = 0; i < 80; ++i) {
      code.insert(code.end(), {0x48, 0x83, 0xC0, 0x01});
    }
    // call base + 0x180
    const uint32_t call_next_off = static_cast<uint32_t>(code.size() + 5);
    const int32_t rel = static_cast<int32_t>(0x180u - call_next_off);
    code.push_back(0xE8);
    for (int i = 0; i < 4; ++i)
      code.push_back(static_cast<uint8_t>((rel >> (8 * i)) & 0xFF));
    code.push_back(0xC3);  // ret
    code.resize(0x180, 0x90);
    code.push_back(0xC3);

    WalkHarness h(build_pe64(code, {}));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.post_opt.level = ConcolicOptLevel::Full;
    std::vector<VA> callback_targets;
    opts.call_boundary.custom_call_effect_fn = [&](const ConcolicStateView&, VA tgt) -> std::optional<CallEffect> {
      callback_targets.push_back(tgt);
      CallEffect ce;
      ce.symbol_name = "real_ext_call";
      ce.arity = 0;
      ce.preserved_regs = {"RAX", "RFLAGS"};
      return ce;
    };

    ConcolicReport rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    const std::string ir = rep.module->to_ir_string();
    ASSERT_EQ(callback_targets.size(), 1u) << ir;
    EXPECT_EQ(callback_targets[0], base + 0x180);
    EXPECT_NE(ir.find("@real_ext_call()"), std::string::npos) << ir;
    EXPECT_NE(ir.find("add i64 %rcx, 80"), std::string::npos) << ir;
  }

  // 2. Under `fresh_stack = false` with a concrete stack arena `[0x5000000FF000, 0x500000100000)`,
  //    passing an unaccessed stack out-param (`lea r9, [rsp+0x30]` = `0x5000000FFFF0`) to `WriteFile`
  //    must be localized by `localize_stack_frame` into a real `alloca` pointer (never left as literal `i64`).
  {
    std::vector<uint8_t> code;
    code.insert(code.end(), {0x48, 0x83, 0xEC, 0x48});        // sub rsp, 0x48 (rsp = 0x5000000FFF78)
    code.insert(code.end(), {0x4C, 0x8D, 0x4C, 0x24, 0x30});  // lea r9, [rsp+0x30] (= 0x5000000FFFA8)
    const uint32_t call_next_off = static_cast<uint32_t>(code.size() + 5);
    const int32_t rel = static_cast<int32_t>(0x40u - call_next_off);
    code.push_back(0xE8);
    for (int i = 0; i < 4; ++i)
      code.push_back(static_cast<uint8_t>((rel >> (8 * i)) & 0xFF));
    code.insert(code.end(), {0x48, 0x83, 0xC4, 0x48, 0xC3});  // add rsp, 0x48; ret
    code.resize(0x40, 0x90);
    code.push_back(0xC3);

    WalkHarness h(build_pe64(code, {}));
    const VA stk_base = 0x5000000FF000ULL;
    const VA stk_top = 0x500000100000ULL;
    const VA init_rsp = 0x5000000FFFC0ULL;
    const VA sentinel = 0x000000500000FFFFULL;
    std::vector<uint8_t> ret_bytes(8, 0);
    std::memcpy(ret_bytes.data(), &sentinel, 8);
    h.ov.add_region(init_rsp, ret_bytes, MemoryMutability::Constant, "ret");

    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.fresh_stack = false;
    opts.stack_base = stk_base;
    opts.stack_top = stk_top;
    opts.sentinel_va = sentinel;
    opts.initial_regs["RSP"] = init_rsp;
    opts.post_opt.level = ConcolicOptLevel::Full;
    CallEffect wf;
    wf.symbol_name = "__karyo_iat_WriteFile";
    wf.arity = 5;
    opts.call_boundary.callee_effects[base + 0x40] = wf;

    ConcolicReport rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    std::string err;
    ASSERT_TRUE(rep.module->verify(&err)) << err;
    const std::string ir = rep.module->to_ir_string();
    // 0x5000000FFFA8 = 87960931270568 must NOT survive as a raw integer literal in the WriteFile call!
    EXPECT_EQ(ir.find("87960931270568"), std::string::npos) << ir;
    EXPECT_NE(ir.find("@__karyo_iat_WriteFile("), std::string::npos) << ir;
    EXPECT_NE(ir.find("alloca"), std::string::npos) << ir;
  }

  // 3. Conditional branch not-taken fallthroughs (`jcc` fallthrough arm, constant-folded always-false
  //    `jcc`, and `je $+2` where `true_va == false_va == insn_next_va`) MUST NOT invoke `custom_call_effect_fn`.
  {
    // (a) Symbolic `jcc` not-taken fallthrough: `test rcx, rcx; je +4; add rcx, 1; mov rax, rcx; ret`
    std::vector<uint8_t> code_sym = {
        0x48, 0x85, 0xC9,        // test rcx, rcx
        0x74, 0x04,              // je +4 (skips `add rcx, 1`)
        0x48, 0x83, 0xC1, 0x01,  // add rcx, 1 (fallthrough at base+5)
        0x48, 0x89, 0xC8,        // mov rax, rcx
        0xC3,                    // ret
    };
    WalkHarness h(build_pe64(code_sym, {}));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.post_opt.level = ConcolicOptLevel::Full;
    std::vector<VA> cb_targets;
    opts.call_boundary.custom_call_effect_fn = [&](const ConcolicStateView&, VA tgt) -> std::optional<CallEffect> {
      cb_targets.push_back(tgt);
      CallEffect ce;
      ce.symbol_name = "unexpected_fallthrough_call";
      ce.arity = 0;
      return ce;
    };
    ConcolicReport rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    // Taken `je +4` target (`base + 9`) IS a real branch target and may invoke the callback,
    // whereas the not-taken straight-line fallthrough (`base + 5`, `add rcx, 1`) MUST NOT.
    EXPECT_EQ(std::count(cb_targets.begin(), cb_targets.end(), base + 5), 0) << rep.module->to_ir_string();
    EXPECT_GE(std::count(cb_targets.begin(), cb_targets.end(), base + 9), 1) << rep.module->to_ir_string();
    EXPECT_NE(rep.module->to_ir_string().find("add i64 %rcx, 1"), std::string::npos) << rep.module->to_ir_string();

    // (b) Constant-folded always-false `jcc` + `je $+2` fallthrough:
    //     `xor eax, eax; test eax, eax; jne +4; je +0; mov rax, rcx; add rax, 7; ret`
    std::vector<uint8_t> code_const = {
        0x31, 0xC0,              // xor eax, eax
        0x85, 0xC0,              // test eax, eax
        0x75, 0x09,              // jne +9 (never taken; fallthrough at base+6)
        0x74, 0x00,              // je +0 (true_va == false_va == insn_next_va)
        0x48, 0x89, 0xC8,        // mov rax, rcx
        0x48, 0x83, 0xC0, 0x07,  // add rax, 7
        0xC3,                    // ret
    };
    WalkHarness h2(build_pe64(code_const, {}));
    ConcolicExplorer ex2(h2.img, h2.disasm, h2.sleigh);
    cb_targets.clear();
    ConcolicReport rep2 = ex2.explore(h2.ov, opts);
    ASSERT_NE(rep2.module, nullptr);
    EXPECT_TRUE(cb_targets.empty()) << rep2.module->to_ir_string();
    EXPECT_NE(rep2.module->to_ir_string().find("add i64 %rcx, 7"), std::string::npos) << rep2.module->to_ir_string();
  }

  // 4. Under `fresh_stack = false` with a subset stack `MemoryArenaSpec` inside `[stack_base, stack_top)`,
  //    a stack store and an escaped concrete `WriteFile` out-param MUST reuse the SINGLE arena alloca
  //    (never split into two non-aliasing allocas).
  {
    std::vector<uint8_t> code;
    code.insert(code.end(), {0x48, 0x83, 0xEC, 0x48});                          // sub rsp, 0x48 (rsp = 0x5000000FFF78)
    code.insert(code.end(), {0xC7, 0x44, 0x24, 0x30, 0x78, 0x56, 0x34, 0x12});  // mov dword [rsp+0x30], 0x12345678
    code.insert(code.end(), {0x4C, 0x8D, 0x4C, 0x24, 0x30});                    // lea r9, [rsp+0x30] (= 0x5000000FFFA8)
    const uint32_t call_next_off = static_cast<uint32_t>(code.size() + 5);
    const int32_t rel = static_cast<int32_t>(0x40u - call_next_off);
    code.push_back(0xE8);
    for (int i = 0; i < 4; ++i)
      code.push_back(static_cast<uint8_t>((rel >> (8 * i)) & 0xFF));
    code.insert(code.end(), {0x8B, 0x44, 0x24, 0x30});        // mov eax, dword [rsp+0x30]
    code.insert(code.end(), {0x48, 0x83, 0xC4, 0x48, 0xC3});  // add rsp, 0x48; ret
    code.resize(0x40, 0x90);
    code.push_back(0xC3);

    WalkHarness h(build_pe64(code, {}));
    const VA stk_base = 0x500000000000ULL;
    const VA stk_top = 0x500000100000ULL;
    const VA init_rsp = 0x5000000FFFC0ULL;
    const VA sentinel = 0x000000500000FFFFULL;
    std::vector<uint8_t> ret_bytes(8, 0);
    std::memcpy(ret_bytes.data(), &sentinel, 8);
    h.ov.add_region(init_rsp, ret_bytes, MemoryMutability::Constant, "ret");

    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 3;
    opts.fresh_stack = false;
    opts.stack_base = stk_base;
    opts.stack_top = stk_top;
    opts.sentinel_va = sentinel;
    opts.initial_regs["RSP"] = init_rsp;
    opts.memory.arenas.push_back(MemoryArenaSpec{"stk", 0x5000000FF000ULL, 0x1000ULL});
    opts.post_opt.level = ConcolicOptLevel::Full;
    CallEffect wf;
    wf.symbol_name = "__karyo_iat_WriteFile";
    wf.arity = 5;
    opts.call_boundary.callee_effects[base + 0x40] = wf;

    ConcolicReport rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    std::string err;
    ASSERT_TRUE(rep.module->verify(&err)) << err;
    const std::string ir = rep.module->to_ir_string();
    EXPECT_EQ(ir.find("87960931270568"), std::string::npos) << ir;
    // Exactly one static alloca in the entry block (no split `%karyo_local_frame` alongside `%stk`).
    size_t alloca_count = 0;
    for (llvm::Function& F : rep.module->module()) {
      if (F.isDeclaration()) continue;
      for (llvm::Instruction& I : F.getEntryBlock()) {
        if (llvm::isa<llvm::AllocaInst>(&I)) ++alloca_count;
      }
    }
    EXPECT_EQ(alloca_count, 1u) << ir;
    EXPECT_EQ(ir.find("karyo_local_frame"), std::string::npos) << ir;
  }
}

TEST(EvalWalkTest, Sse2AndMmxPackedShiftNormalizationMatchesUnicorn) {
  const VA base = 0x140001000ULL;
  const VA rdata_va = 0x140002000ULL;

  auto run_xmm_shift_check = [&](const std::string& label, const std::vector<uint8_t>& op_bytes, uint64_t cnt_lo,
                                 uint64_t cnt_hi, bool use_mem_rdata, bool is_self_alias = false) {
    std::vector<uint8_t> code;
    auto push_u64 = [&](uint64_t v) {
      for (int i = 0; i < 8; ++i)
        code.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
    };
    // xmm0 = {lo = 0x8077665544332211 (or cnt_lo for self-alias), hi = 0x8007060504030201}
    code.insert(code.end(), {0x48, 0xB8});
    push_u64(0x8007060504030201ULL);
    code.insert(code.end(), {0x66, 0x48, 0x0F, 0x6E, 0xC0});  // movq xmm0, rax
    code.insert(code.end(), {0x66, 0x0F, 0x73, 0xF8, 0x08});  // pslldq xmm0, 8
    code.insert(code.end(), {0x48, 0xB8});
    push_u64(is_self_alias ? cnt_lo : 0x8077665544332211ULL);
    code.insert(code.end(), {0x66, 0x48, 0x0F, 0x6E, 0xD0});  // movq xmm2, rax
    code.insert(code.end(), {0x66, 0x0F, 0xEB, 0xC2});        // por xmm0, xmm2
    if (!is_self_alias && !use_mem_rdata) {
      // xmm1 = {lo = cnt_lo, hi = cnt_hi}
      code.insert(code.end(), {0x48, 0xB8});
      push_u64(cnt_hi);
      code.insert(code.end(), {0x66, 0x48, 0x0F, 0x6E, 0xC8});  // movq xmm1, rax
      code.insert(code.end(), {0x66, 0x0F, 0x73, 0xF9, 0x08});  // pslldq xmm1, 8
      code.insert(code.end(), {0x48, 0xB8});
      push_u64(cnt_lo);
      code.insert(code.end(), {0x66, 0x48, 0x0F, 0x6E, 0xD0});  // movq xmm2, rax
      code.insert(code.end(), {0x66, 0x0F, 0xEB, 0xCA});        // por xmm1, xmm2
    } else if (use_mem_rdata) {
      code.insert(code.end(), {0x48, 0xB9});
      push_u64(rdata_va);
    }
    code.insert(code.end(), op_bytes.begin(), op_bytes.end());
    // Return lo ^ rol(hi, 13) in RAX so every bit of both lanes is verified.
    code.insert(code.end(), {0x66, 0x48, 0x0F, 0x7E, 0xC0});  // movq rax, xmm0
    code.insert(code.end(), {0x66, 0x0F, 0x70, 0xC8, 0x4E});  // pshufd xmm1, xmm0, 0x4e
    code.insert(code.end(), {0x66, 0x48, 0x0F, 0x7E, 0xCA});  // movq rdx, xmm1
    code.insert(code.end(), {0x48, 0xC1, 0xC2, 0x0D});        // rol rdx, 13
    code.insert(code.end(), {0x48, 0x31, 0xD0});              // xor rax, rdx
    code.push_back(0xC3);

    std::vector<uint8_t> rdata(16, 0);
    std::memcpy(rdata.data(), &cnt_lo, 8);
    std::memcpy(rdata.data() + 8, &cnt_hi, 8);

    WalkHarness h(build_pe64(code, rdata));
    MicroEmulator emu(Arch::X86_64);
    EmulationOptions eopts;
    eopts.max_insns = 200;
    auto eres = emu.emulate(h.img, base, &h.ov, eopts);
    ASSERT_TRUE(eres.halted_cleanly) << label << ": " << eres.error;
    const uint64_t expected_rax = eres.final_regs.at("rax");

    // 1. Concolic explorer (exercises BlockEvaluator + ValueGraph + LLVM codegen).
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions copts;
    copts.entry_va = base;
    copts.num_args = 0;
    copts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = ex.explore(h.ov, copts);
    ASSERT_NE(rep.module, nullptr) << label;
    std::string err;
    ASSERT_TRUE(rep.module->verify(&err)) << label << ": " << err;
    const std::string expected_ret = "ret i64 " + std::to_string(static_cast<int64_t>(expected_rax));
    EXPECT_NE(rep.module->to_ir_string().find(expected_ret), std::string::npos)
        << label << "\nexpected: " << expected_ret << "\n"
        << rep.module->to_ir_string();

    // 2. Static lifter (exercises LLVMLifter directly on normalized P-Code).
    CFG cfg = h.disasm.build_cfg(h.ov, base);
    std::map<VA, PCodeBlock> pblocks;
    for (const auto& [bva, bb] : cfg.blocks) {
      pblocks.emplace(bva, h.sleigh.lift_block(h.ov, bb));
    }
    LLVMLifter lifter(Arch::X86_64);
    LiftOptions lopts;
    auto static_lm = lifter.lift_pcode_cfg(cfg, pblocks, h.ov, "static_shift_fn", lopts);
    ASSERT_NE(static_lm, nullptr) << label;
    static_lm->run_passes("overlay_fold<trust_const=1>,default<O2>", &h.ov);
    EXPECT_NE(static_lm->to_ir_string().find(expected_ret), std::string::npos)
        << label << " (static)\nexpected: " << expected_ret << "\n"
        << static_lm->to_ir_string();
  };

  // PSLLQ xmm0, xmm1 / [rcx] / self-alias
  run_xmm_shift_check("psllq_reg_8", {0x66, 0x0F, 0xF3, 0xC1}, 8, 0, false);
  run_xmm_shift_check("psllq_reg_hi_nz", {0x66, 0x0F, 0xF3, 0xC1}, 8, 0x1234, false);
  run_xmm_shift_check("psllq_reg_65", {0x66, 0x0F, 0xF3, 0xC1}, 65, 0, false);
  run_xmm_shift_check("psllq_reg_hi32", {0x66, 0x0F, 0xF3, 0xC1}, 0x100000008ULL, 0, false);
  run_xmm_shift_check("psllq_mem_8", {0x66, 0x0F, 0xF3, 0x01}, 8, 0x5678, true);
  run_xmm_shift_check("psllq_self_4", {0x66, 0x0F, 0xF3, 0xC0}, 4, 0, false, /*is_self_alias=*/true);

  // PSLLD xmm0, xmm1 / [rcx] / self-alias
  run_xmm_shift_check("pslld_reg_8", {0x66, 0x0F, 0xF2, 0xC1}, 8, 0, false);
  run_xmm_shift_check("pslld_reg_hi_nz", {0x66, 0x0F, 0xF2, 0xC1}, 8, 0x1234, false);
  run_xmm_shift_check("pslld_reg_hi32", {0x66, 0x0F, 0xF2, 0xC1}, 0x100000008ULL, 0, false);
  run_xmm_shift_check("pslld_mem_8", {0x66, 0x0F, 0xF2, 0x01}, 8, 0x5678, true);
  run_xmm_shift_check("pslld_self_4", {0x66, 0x0F, 0xF2, 0xC0}, 4, 0, false, /*is_self_alias=*/true);

  // PSRAD xmm0, xmm1 / [rcx] / self-alias (must ignore upper 64 bits of count!)
  run_xmm_shift_check("psrad_reg_hi_nz", {0x66, 0x0F, 0xE2, 0xC1}, 8, 0x1234, false);
  run_xmm_shift_check("psrad_reg_33", {0x66, 0x0F, 0xE2, 0xC1}, 33, 0, false);
  run_xmm_shift_check("psrad_mem_hi_nz", {0x66, 0x0F, 0xE2, 0x01}, 8, 0x1234, true);
  run_xmm_shift_check("psrad_self_4", {0x66, 0x0F, 0xE2, 0xC0}, 4, 0, false, /*is_self_alias=*/true);

  // MMX PSLLD mm0, mm1 (both 32-bit lanes shifted by 64-bit mm1, not lane-by-lane).
  {
    std::vector<uint8_t> code = {
        0x48, 0xB8, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x80,  // movabs rax, 0x8077665544332211
        0x48, 0x0F, 0x6E, 0xC0,                                      // movq mm0, rax
        0x48, 0xC7, 0xC0, 0x08, 0x00, 0x00, 0x00,                    // mov rax, 8
        0x48, 0x0F, 0x6E, 0xC8,                                      // movq mm1, rax
        0x0F, 0xF2, 0xC1,                                            // pslld mm0, mm1
        0x48, 0x0F, 0x7E, 0xC0,                                      // movq rax, mm0
        0x0F, 0x77,                                                  // emms
        0xC3,
    };
    WalkHarness h(build_pe64(code, {}));
    MicroEmulator emu(Arch::X86_64);
    auto eres = emu.emulate(h.img, base, &h.ov, EmulationOptions{});
    ASSERT_TRUE(eres.halted_cleanly) << eres.error;
    const uint64_t expected_rax = eres.final_regs.at("rax");
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions copts;
    copts.entry_va = base;
    copts.num_args = 0;
    copts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = ex.explore(h.ov, copts);
    ASSERT_NE(rep.module, nullptr);
    const std::string expected_ret = "ret i64 " + std::to_string(static_cast<int64_t>(expected_rax));
    EXPECT_NE(rep.module->to_ir_string().find(expected_ret), std::string::npos) << rep.module->to_ir_string();
  }
}

TEST(EvalWalkTest, ConcolicAtomicRmwPreservesProvenAlignAndEmitsNativeCoffLock) {
  const VA base = 0x140001000ULL;
  const VA aligned_va = 0x140003010ULL;
  const VA unaligned_va = 0x140003011ULL;

  auto run_lock_sub = [&](VA target_va, uint64_t expected_ir_align) {
    std::vector<uint8_t> code;
    code.insert(code.end(), {0x48, 0xB8});  // movabs rax, target_va
    for (int i = 0; i < 8; ++i)
      code.push_back(static_cast<uint8_t>((target_va >> (8 * i)) & 0xFF));
    code.insert(code.end(), {0xF0, 0x83, 0x28, 0x01});  // lock sub dword ptr [rax], 1
    code.push_back(0xC3);

    WalkHarness h(build_pe64(code, {}));
    std::vector<uint8_t> page(0x1000, 0);
    h.ov.add_region(0x140003000ULL, page, MemoryMutability::Mutable, ".rtdat");
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    std::string err;
    ASSERT_TRUE(rep.module->verify(&err)) << err;
    const std::string ir = rep.module->to_ir_string();
    const std::string align_tok = "align " + std::to_string(expected_ir_align);
    EXPECT_NE(ir.find("atomicrmw sub"), std::string::npos) << ir;
    EXPECT_NE(ir.find(align_tok), std::string::npos) << ir;

    // Native COFF codegen MUST NEVER emit unresolved `__atomic` libcalls for 2/4/8-byte atomics.
    std::vector<uint8_t> coff = rep.module->emit_coff_object();
    ASSERT_FALSE(coff.empty());
    std::string coff_str(reinterpret_cast<const char*>(coff.data()), coff.size());
    EXPECT_EQ(coff_str.find("__atomic"), std::string::npos);
  };

  run_lock_sub(aligned_va, 4);
  run_lock_sub(unaligned_va, 1);

  // Caller-stack (`@llvm.addressofreturnaddress() + 0x30`) resides in `addrspace(0)` and is not
  // guaranteed 8-byte aligned on x86-32 (or 16-byte aligned on Win64) — `proven_atomic_align` MUST
  // keep `align 1` instead of inheriting alignment from synthetic `kDefaultStackTop + 0x30`.
  {
    std::vector<uint8_t> code = {
        0xF0, 0x48, 0x83, 0x44, 0x24, 0x30, 0x01,  // lock add qword ptr [rsp+0x30], 1
        0xC3,                                      // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 0;
    opts.post_opt.level = ConcolicOptLevel::None;
    ConcolicReport rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    const std::string ir = rep.module->to_ir_string();
    EXPECT_NE(ir.find("addressofreturnaddress"), std::string::npos) << ir;
    EXPECT_NE(ir.find("atomicrmw add"), std::string::npos) << ir;
    EXPECT_NE(ir.find("align 1"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("align 8"), std::string::npos) << ir;
  }
}

TEST(EvalWalkTest, FreshStackCarryCmpNuwAndFiniteDomainMaxRoundsZeroAndSccPostCall) {
  constexpr VA base = 0x140001000ULL;

  // 1. Positive `fresh_stack`: in-bounds `sub rsp, 8; jb`, `add rsp, 8; jc`, and `cmp rsp, 0; je`
  //    must fold deterministically without exploring impossible wrap/null arms.
  {
    const std::vector<uint8_t> code = {
        0x48, 0x83, 0xEC, 0x10,        // 00: sub rsp, 0x10
        0x48, 0x83, 0xEC, 0x08,        // 04: sub rsp, 8
        0x72, 0x1A,                    // 08: jb +0x1a -> 0x24
        0x48, 0x83, 0xC4, 0x08,        // 0a: add rsp, 8
        0x72, 0x14,                    // 0e: jc +0x14 -> 0x24
        0x48, 0x83, 0xFC, 0x00,        // 10: cmp rsp, 0
        0x74, 0x0E,                    // 14: je +0x0e -> 0x24
        0x48, 0x83, 0xC4, 0x10,        // 16: add rsp, 0x10
        0xB8, 0x2A, 0x00, 0x00, 0x00,  // 1a: mov eax, 42
        0xC3,                          // 1f: ret
        0x90, 0x90, 0x90, 0x90,        // 20: nop x4
        0x48, 0x83, 0xC4, 0x10,        // 24: add rsp, 0x10
        0xB8, 0x63, 0x00, 0x00, 0x00,  // 28: mov eax, 99
        0xC3,                          // 2d: ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.fresh_stack = true;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    const std::string ir = rep.module->to_ir_string();
    EXPECT_NE(ir.find("ret i64 42"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("99"), std::string::npos) << ir;
  }

  // 2. Adversarial negative `fresh_stack`: out-of-frame `sub rax, 0x20000; jb` and
  //    `add rax, 0x20000; jc` exceed the local stack window and must NOT fold to constant CF=0.
  for (uint8_t alu_op : {uint8_t{0x2D}, uint8_t{0x05}}) {  // sub vs add
    const std::vector<uint8_t> code = {
        0x48, 0x89,   0xE0,                    // mov rax, rsp
        0x48, alu_op, 0x00, 0x00, 0x02, 0x00,  // sub/add rax, 0x20000
        0x72, 0x06,                            // jb/jc +6
        0xB8, 0x01,   0x00, 0x00, 0x00,        // mov eax, 1
        0xC3,                                  // ret
        0xB8, 0x02,   0x00, 0x00, 0x00,        // mov eax, 2
        0xC3,                                  // ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.fresh_stack = true;
    opts.stack_base = 0x5000000F8000ULL;
    opts.stack_top = 0x500000100000ULL;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    int ret_nodes = 0;
    for (const WalkNode& n : walk.nodes()) {
      if (!n.dead && n.term.kind == WalkTerminator::Kind::Return) ++ret_nodes;
    }
    EXPECT_EQ(ret_nodes, 2) << "op=" << std::hex << int(alu_op);
  }

  // 2b. Adversarial negative x86-32: `stack_top` near `0xFFFFFFFE` must NOT fold `CPUI_INT_CARRY`
  //     to `1` via 32-bit synthetic wrap when `stk_va + c_other >= 2^32`.
  {
    constexpr VA base32 = 0x00401000ULL;
    const std::vector<uint8_t> code32 = {
        0x83, 0xEC, 0x02,              // sub esp, 2 (stk_va = 0xFFFFFFFC, stk_end = 0x100000002)
        0x89, 0xE0,                    // mov eax, esp
        0x83, 0xC0, 0x04,              // add eax, 4 (c_other < stk_end - stk_va, but wraps 2^32)
        0x72, 0x06,                    // jc +6
        0xB8, 0x01, 0x00, 0x00, 0x00,  // mov eax, 1
        0xC3,                          // ret
        0xB8, 0x02, 0x00, 0x00, 0x00,  // mov eax, 2
        0xC3,                          // ret
    };
    WalkHarness h(build_pe32(code32, {}));
    ConcolicOptions opts;
    opts.entry_va = base32;
    opts.fresh_stack = true;
    opts.stack_base = 0xFFFF0000ULL;
    opts.stack_top = 0xFFFFFFFEULL;
    EvalWalkEnv env(h.img, h.disasm, h.sleigh, h.ov, opts, h.cache);
    EvalWalk walk(env);
    walk.run();
    int cond_branches = 0;
    for (const WalkNode& n : walk.nodes()) {
      if (!n.dead && n.term.kind == WalkTerminator::Kind::CondBranch) ++cond_branches;
    }
    EXPECT_EQ(cond_branches, 1);
  }

  // 3. Positive `add nuw` on lifted local stack offsets: LLVM O3 folds `icmp ult` across a
  //    symbolic PHI of two in-bounds stack pointers vs a lower in-bounds stack pointer.
  {
    const std::vector<uint8_t> code = {
        0x48, 0x85, 0xC9,              // 00: test rcx, rcx
        0x74, 0x07,                    // 03: jz +7 -> 0x0c
        0x48, 0x8D, 0x44, 0x24, 0xE0,  // 05: lea rax, [rsp-0x20]
        0xEB, 0x05,                    // 0a: jmp +5 -> 0x11
        0x48, 0x8D, 0x44, 0x24, 0xF0,  // 0c: lea rax, [rsp-0x10]
        0x48, 0x8D, 0x54, 0x24, 0xD0,  // 11: lea rdx, [rsp-0x30]
        0x48, 0x39, 0xD0,              // 16: cmp rax, rdx
        0x72, 0x06,                    // 19: jb +6 -> 0x21
        0xB8, 0x07, 0x00, 0x00, 0x00,  // 1b: mov eax, 7
        0xC3,                          // 20: ret
        0xB8, 0x09, 0x00, 0x00, 0x00,  // 21: mov eax, 9
        0xC3,                          // 26: ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.fresh_stack = true;
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    const std::string ir = rep.module->to_ir_string();
    EXPECT_NE(ir.find("ret i64 7"), std::string::npos) << ir;
    EXPECT_EQ(ir.find("ret i64 9"), std::string::npos) << ir;
  }

  // 4. `finite_domain=true, max_rounds=0` must NOT force unconditional handler splitting on
  //    indirect-transfer blocks (unlike `finite_domain=false`).
  {
    const std::vector<uint8_t> code = {
        0x48, 0x85, 0xC9,              // 00: test rcx, rcx
        0x74, 0x07,                    // 03: jz +7 -> 0x0c
        0xBA, 0x01, 0x00, 0x00, 0x00,  // 05: mov edx, 1
        0xEB, 0x07,                    // 0a: jmp +7 -> 0x13
        0xBA, 0x02, 0x00, 0x00, 0x00,  // 0c: mov edx, 2
        0xEB, 0x00,                    // 11: jmp +0 -> 0x13 (shared target BB)
        0x48, 0x01, 0xD0,              // 13: add rax, rdx  (depends on rdx)
        0x41, 0xFF, 0xE0,              // 16: jmp r8        (indirect transfer)
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);

    ConcolicOptions opts_fd;
    opts_fd.entry_va = base;
    opts_fd.num_args = 3;
    opts_fd.indirect.finite_domain = true;
    opts_fd.indirect.max_rounds = 0;
    opts_fd.budgets.max_node_splits = 8;
    opts_fd.post_opt.level = ConcolicOptLevel::None;
    ConcolicReport rep_fd = ex.explore(h.ov, opts_fd);
    EXPECT_EQ(rep_fd.jump_indirect_sites.size(), 1u);

    ConcolicOptions opts_no_fd = opts_fd;
    opts_no_fd.indirect.finite_domain = false;
    ConcolicReport rep_no_fd = ex.explore(h.ov, opts_no_fd);
    EXPECT_EQ(rep_no_fd.jump_indirect_sites.size(), 2u);
  }

  // 5. In-loop external call with cached ancestor BFS: a symbolic loop calling an external API
  //    converges cleanly with zero open sites and preserves the external call inside the loop.
  {
    constexpr VA ext_va = 0x140009000ULL;
    const std::vector<uint8_t> code = {
        0x53,                    // 00: push rbx
        0x48, 0x83, 0xEC, 0x20,  // 01: sub rsp, 0x20
        0x48, 0x89, 0xCB,        // 05: mov rbx, rcx
        0x48, 0x85, 0xDB,        // 08: test rbx, rbx
        0x74, 0x13,              // 0b: jz +0x13 -> 0x20
        // loop (0x0d):
        0x48, 0xB8, 0x00, 0x90, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00,  // 0d: movabs rax, ext_va
        0xFF, 0xD0,                                                  // 17: call rax
        0x48, 0xFF, 0xCB,                                            // 19: dec rbx
        0x75, 0xEF,                                                  // 1c: jnz -0x11 -> 0x0d
        0x90, 0x90,                                                  // 1e: nop x2
        // done (0x20):
        0x48, 0x83, 0xC4, 0x20,  // 20: add rsp, 0x20
        0x5B,                    // 24: pop rbx
        0xC3,                    // 25: ret
    };
    WalkHarness h(build_pe64(code, {}));
    ConcolicExplorer ex(h.img, h.disasm, h.sleigh);
    ConcolicOptions opts;
    opts.entry_va = base;
    opts.num_args = 1;
    opts.budgets.max_node_splits = 16;
    opts.call_boundary.callee_effects[ext_va] = CallEffect{"ext_tick", 0};
    opts.post_opt.level = ConcolicOptLevel::Full;
    ConcolicReport rep = ex.explore(h.ov, opts);
    ASSERT_NE(rep.module, nullptr);
    EXPECT_TRUE(rep.jump_indirect_sites.empty());
    EXPECT_GE(rep.vm_exits, 1u);
    const std::string ir = rep.module->to_ir_string();
    EXPECT_NE(ir.find("call i64 @ext_tick()"), std::string::npos) << ir;
  }
}
