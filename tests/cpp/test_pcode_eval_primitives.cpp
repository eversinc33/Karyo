#include <gtest/gtest.h>

#include <karyo/eval_state.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/value_facts.hpp>
#include <karyo/value_graph.hpp>

#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>

#include <opcodes.hh>

#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <unordered_map>
#include <vector>

namespace {

uint64_t mask_w(uint64_t v, unsigned bits) {
  return (bits >= 64) ? v : (v & ((uint64_t{1} << bits) - 1u));
}

/// Lowers a pure P-Code op on constant LLVM inputs via `lower_pure_pcode_op` and extracts the
/// constant result (or returns `std::nullopt` if a trap block was emitted).
std::optional<uint64_t> lower_const_pcode_op(uint32_t opcode, uint64_t a, unsigned a_bits, uint64_t b, unsigned b_bits,
                                             unsigned out_bits, uint64_t aux_bytes = 0) {
  llvm::LLVMContext ctx;
  llvm::Module mod("agree_test", ctx);
  auto* fn_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), false);
  auto* fn = llvm::Function::Create(fn_ty, llvm::Function::ExternalLinkage, "f", mod);
  auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> B(bb);

  llvm::SmallVector<llvm::Value*, 2> ins;
  ins.push_back(llvm::ConstantInt::get(llvm::Type::getIntNTy(ctx, a_bits), mask_w(a, a_bits)));
  if (b_bits > 0) {
    ins.push_back(llvm::ConstantInt::get(llvm::Type::getIntNTy(ctx, b_bits), mask_w(b, b_bits)));
  }

  llvm::SmallVector<llvm::BasicBlock*, 4> created_bbs;
  llvm::Value* v = karyo::lower_pure_pcode_op(B, mod, opcode, ins, out_bits / 8u, aux_bytes, &created_bbs);
  if (!v) return std::nullopt;
  // If `lower_pure_pcode_op` emitted a trap (unreachable) on a faulting constant division, report nullopt.
  if (!created_bbs.empty()) {
    for (const auto& I : *bb) {
      if (llvm::isa<llvm::UnreachableInst>(&I)) return std::nullopt;
    }
  }
  auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v);
  if (!ci) {
    // Handle `extractvalue {iN, i1} (call @llvm.{u,s}{add,sub}.with.overflow(...)), 1` and `ctpop`/`ctlz`
    // which IRBuilder does not constant-fold directly without InstSimplify/ConstantFold.
    if (auto* zext = llvm::dyn_cast<llvm::ZExtInst>(v)) v = zext->getOperand(0);
    if (auto* trunc = llvm::dyn_cast<llvm::TruncInst>(v)) v = trunc->getOperand(0);
    if (auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(v)) {
      if (auto* call = llvm::dyn_cast<llvm::CallInst>(ev->getAggregateOperand())) {
        auto* ca = llvm::cast<llvm::ConstantInt>(call->getArgOperand(0));
        auto* cb = llvm::cast<llvm::ConstantInt>(call->getArgOperand(1));
        bool ov = false;
        const auto iid = call->getIntrinsicID();
        if (iid == llvm::Intrinsic::uadd_with_overflow) {
          (void)ca->getValue().uadd_ov(cb->getValue(), ov);
        } else if (iid == llvm::Intrinsic::sadd_with_overflow) {
          (void)ca->getValue().sadd_ov(cb->getValue(), ov);
        } else if (iid == llvm::Intrinsic::ssub_with_overflow) {
          (void)ca->getValue().ssub_ov(cb->getValue(), ov);
        } else {
          return std::nullopt;
        }
        return ov ? 1u : 0u;
      }
    }
    if (auto* call = llvm::dyn_cast<llvm::CallInst>(v)) {
      auto* ca = llvm::cast<llvm::ConstantInt>(call->getArgOperand(0));
      if (call->getIntrinsicID() == llvm::Intrinsic::ctpop) {
        return mask_w(ca->getValue().popcount(), out_bits);
      }
      if (call->getIntrinsicID() == llvm::Intrinsic::ctlz) {
        return mask_w(ca->getValue().countLeadingZeros(), out_bits);
      }
    }
    return std::nullopt;
  }
  return ci->getZExtValue();
}

}  // namespace

TEST(PCodeEvalPrimitivesTest, EvalPurePCodeOpMatchesLowerPurePCodeOpExhaustively) {
  const std::array<uint64_t, 16> kVals = {
      0ULL,
      1ULL,
      2ULL,
      7ULL,
      8ULL,
      15ULL,
      16ULL,
      31ULL,
      32ULL,
      63ULL,
      64ULL,
      0x7FULL,
      0x80ULL,
      0xFFULL,
      0x7FFFFFFFFFFFFFFFULL,
      0xFFFFFFFFFFFFFFFFULL,
  };
  const std::array<unsigned, 4> kWidths = {8u, 16u, 32u, 64u};

  const std::array<ghidra::OpCode, 18> kBinOps = {
      ghidra::CPUI_INT_ADD,       ghidra::CPUI_INT_SUB,   ghidra::CPUI_INT_MULT,     ghidra::CPUI_INT_DIV,
      ghidra::CPUI_INT_REM,       ghidra::CPUI_INT_SDIV,  ghidra::CPUI_INT_SREM,     ghidra::CPUI_INT_AND,
      ghidra::CPUI_INT_OR,        ghidra::CPUI_INT_XOR,   ghidra::CPUI_INT_LEFT,     ghidra::CPUI_INT_RIGHT,
      ghidra::CPUI_INT_SRIGHT,    ghidra::CPUI_INT_EQUAL, ghidra::CPUI_INT_NOTEQUAL, ghidra::CPUI_INT_LESS,
      ghidra::CPUI_INT_LESSEQUAL, ghidra::CPUI_INT_SLESS,
  };
  const std::array<ghidra::OpCode, 7> kFlagBinOps = {
      ghidra::CPUI_INT_SLESSEQUAL, ghidra::CPUI_INT_CARRY, ghidra::CPUI_INT_SCARRY, ghidra::CPUI_INT_SBORROW,
      ghidra::CPUI_BOOL_AND,       ghidra::CPUI_BOOL_OR,   ghidra::CPUI_BOOL_XOR,
  };

  for (unsigned w : kWidths) {
    // Include width-specific signed min (`INT_MIN`) to hit `INT_MIN / -1` overflow guard.
    std::vector<uint64_t> vals(kVals.begin(), kVals.end());
    vals.push_back(uint64_t{1} << (w - 1));
    vals.push_back((uint64_t{1} << (w - 1)) - 1);

    for (ghidra::OpCode opc : kBinOps) {
      const bool is_cmp =
          (opc == ghidra::CPUI_INT_EQUAL || opc == ghidra::CPUI_INT_NOTEQUAL || opc == ghidra::CPUI_INT_LESS ||
           opc == ghidra::CPUI_INT_LESSEQUAL || opc == ghidra::CPUI_INT_SLESS);
      const unsigned out_w = is_cmp ? 8u : w;
      for (uint64_t a : vals) {
        for (uint64_t b : vals) {
          auto ev = karyo::eval_pure_pcode_op(static_cast<uint32_t>(opc), a, w, b, w, out_w);
          auto lo = lower_const_pcode_op(static_cast<uint32_t>(opc), a, w, b, w, out_w);
          ASSERT_EQ(ev, lo) << "opc=" << static_cast<int>(opc) << " w=" << w << " a=" << a << " b=" << b;
        }
      }
    }

    for (ghidra::OpCode opc : kFlagBinOps) {
      for (uint64_t a : vals) {
        for (uint64_t b : vals) {
          auto ev = karyo::eval_pure_pcode_op(static_cast<uint32_t>(opc), a, w, b, w, 8u);
          auto lo = lower_const_pcode_op(static_cast<uint32_t>(opc), a, w, b, w, 8u);
          ASSERT_EQ(ev, lo) << "flag opc=" << static_cast<int>(opc) << " w=" << w << " a=" << a << " b=" << b;
        }
      }
    }

    // Unary ops across width changes (`ZEXT`, `SEXT`, `2COMP`, `NEGATE`, `BOOL_NEGATE`, `POPCOUNT`, `LZCOUNT`).
    for (uint64_t a : vals) {
      for (ghidra::OpCode opc :
           {ghidra::CPUI_INT_2COMP, ghidra::CPUI_INT_NEGATE, ghidra::CPUI_POPCOUNT, ghidra::CPUI_LZCOUNT}) {
        auto ev = karyo::eval_pure_pcode_op(static_cast<uint32_t>(opc), a, w, 0, 0, w);
        auto lo = lower_const_pcode_op(static_cast<uint32_t>(opc), a, w, 0, 0, w);
        ASSERT_EQ(ev, lo) << "unop=" << static_cast<int>(opc) << " w=" << w << " a=" << a;
      }
      {
        auto ev = karyo::eval_pure_pcode_op(static_cast<uint32_t>(ghidra::CPUI_BOOL_NEGATE), a, w, 0, 0, 8u);
        auto lo = lower_const_pcode_op(static_cast<uint32_t>(ghidra::CPUI_BOOL_NEGATE), a, w, 0, 0, 8u);
        ASSERT_EQ(ev, lo);
      }
      for (unsigned out_w : kWidths) {
        for (ghidra::OpCode opc : {ghidra::CPUI_INT_ZEXT, ghidra::CPUI_INT_SEXT}) {
          auto ev = karyo::eval_pure_pcode_op(static_cast<uint32_t>(opc), a, w, 0, 0, out_w);
          auto lo = lower_const_pcode_op(static_cast<uint32_t>(opc), a, w, 0, 0, out_w);
          ASSERT_EQ(ev, lo) << "cast=" << static_cast<int>(opc) << " w=" << w << "->" << out_w << " a=" << a;
        }
        // `CPUI_SUBPIECE` including out-of-range `aux_bytes * 8 >= w` -> must return 0 matching `lower_pure_pcode_op`.
        for (uint64_t aux = 0; aux <= 10; ++aux) {
          auto ev = karyo::eval_pure_pcode_op(static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), a, w, 0, 0, out_w, aux);
          auto lo = lower_const_pcode_op(static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), a, w, 0, 0, out_w, aux);
          ASSERT_EQ(ev, lo) << "subpiece w=" << w << "->" << out_w << " aux=" << aux << " a=" << a;
        }
      }
    }
  }

  // `CPUI_PIECE` agreement across mixed widths.
  for (uint64_t hi : {0ULL, 0x1234ULL, 0xFFFFFFFFULL}) {
    for (uint64_t lo : {0ULL, 0x5678ULL, 0xFFFFFFFFULL}) {
      auto ev = karyo::eval_pure_pcode_op(static_cast<uint32_t>(ghidra::CPUI_PIECE), hi, 32, lo, 32, 64, 4);
      auto lowered = lower_const_pcode_op(static_cast<uint32_t>(ghidra::CPUI_PIECE), hi, 32, lo, 32, 64, 4);
      ASSERT_EQ(ev, lowered);
      EXPECT_EQ(*ev, (hi << 32) | (lo & 0xFFFFFFFFULL));
    }
  }

  // Shift with wider shift-count operand (`b_bits = 32`, `out_bits = 8`, `b = 256` must NOT truncate `b` to `0`).
  EXPECT_EQ(karyo::eval_pure_pcode_op(static_cast<uint32_t>(ghidra::CPUI_INT_LEFT), 0xAB, 8, 256, 32, 8), 0u);
  EXPECT_EQ(karyo::eval_pure_pcode_op(static_cast<uint32_t>(ghidra::CPUI_INT_RIGHT), 0xAB, 8, 256, 32, 8), 0u);
  EXPECT_EQ(karyo::eval_pure_pcode_op(static_cast<uint32_t>(ghidra::CPUI_INT_SRIGHT), 0x80, 8, 256, 32, 8), 0xFFu);

  // Mixed operand/output widths (`a_bits != b_bits != out_bits`), 1-bit `SDIV`/`SREM`, and huge `aux_bytes`.
  EXPECT_EQ(karyo::eval_pure_pcode_op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), 0x1234, 16, 0x10, 8, 32),
            lower_const_pcode_op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), 0x1234, 16, 0x10, 8, 32));
  EXPECT_EQ(karyo::eval_pure_pcode_op(static_cast<uint32_t>(ghidra::CPUI_INT_LESS), 0x10, 8, 0x110, 16, 8),
            lower_const_pcode_op(static_cast<uint32_t>(ghidra::CPUI_INT_LESS), 0x10, 8, 0x110, 16, 8));
  EXPECT_FALSE(karyo::eval_pure_pcode_op(static_cast<uint32_t>(ghidra::CPUI_INT_SDIV), 1, 1, 1, 1, 1).has_value());
  EXPECT_FALSE(karyo::eval_pure_pcode_op(static_cast<uint32_t>(ghidra::CPUI_INT_SREM), 1, 1, 1, 1, 1).has_value());
  EXPECT_EQ(
      karyo::eval_pure_pcode_op(static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), 0xDEADBEEFULL, 64, 0, 0, 32, UINT64_MAX),
      lower_const_pcode_op(static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), 0xDEADBEEFULL, 64, 0, 0, 32, UINT64_MAX));
  EXPECT_EQ(karyo::eval_pure_pcode_op(static_cast<uint32_t>(ghidra::CPUI_PIECE), 0x11, 32, 0x22, 32, 64, UINT64_MAX),
            lower_const_pcode_op(static_cast<uint32_t>(ghidra::CPUI_PIECE), 0x11, 32, 0x22, 32, 64, UINT64_MAX));

  // Faulting divisions and float opcodes return `std::nullopt`.
  EXPECT_FALSE(karyo::eval_pure_pcode_op(static_cast<uint32_t>(ghidra::CPUI_INT_DIV), 10, 32, 0, 32, 32).has_value());
  EXPECT_FALSE(
      karyo::eval_pure_pcode_op(static_cast<uint32_t>(ghidra::CPUI_INT_SDIV), 0x80, 8, 0xFF, 8, 8).has_value());
  EXPECT_FALSE(karyo::eval_pure_pcode_op(static_cast<uint32_t>(ghidra::CPUI_FLOAT_ADD), 0, 32, 0, 32, 32).has_value());

  // `is_pure_pcode_userop` recognizes pure scalar/SIMD userops and rejects opaque userops.
  EXPECT_TRUE(karyo::is_pure_pcode_userop("pmulld"));
  EXPECT_TRUE(karyo::is_pure_pcode_userop("vpmullw_avx2"));
  EXPECT_TRUE(karyo::is_pure_pcode_userop("swap_bytes"));
  EXPECT_TRUE(karyo::is_pure_pcode_userop("pshufb"));
  EXPECT_TRUE(karyo::is_pure_pcode_userop("pmulhw"));
  EXPECT_TRUE(karyo::is_pure_pcode_userop("pmulhuw"));
  EXPECT_TRUE(karyo::is_pure_pcode_userop("pabsb"));
  EXPECT_TRUE(karyo::is_pure_pcode_userop("vpabsd_avx2"));
  EXPECT_EQ(karyo::pure_pcode_userop_arity("swap_bytes"), 1U);
  EXPECT_EQ(karyo::pure_pcode_userop_arity("vpabsb_avx"), 1U);
  EXPECT_EQ(karyo::pure_pcode_userop_arity("pabsb"), 2U);
  EXPECT_EQ(karyo::pure_pcode_userop_arity("pshufb"), 2U);
  EXPECT_FALSE(karyo::is_pure_pcode_userop("LOCK"));
  EXPECT_FALSE(karyo::is_pure_pcode_userop("rdtsc"));
  EXPECT_FALSE(karyo::is_pure_pcode_userop("aesenc"));

  // `eval_pure_pcode_userop` concrete correctness + fail-closed rejection on unknown userop / bad width.
  {
    const uint8_t in4[4] = {0x11, 0x22, 0x33, 0x44};
    uint8_t out4[4]{};
    ASSERT_TRUE(karyo::eval_pure_pcode_userop("swap_bytes", in4, 4, nullptr, 0, out4, 4));
    EXPECT_EQ(out4[0], 0x44);
    EXPECT_EQ(out4[1], 0x33);
    EXPECT_EQ(out4[2], 0x22);
    EXPECT_EQ(out4[3], 0x11);
    EXPECT_FALSE(karyo::eval_pure_pcode_userop("aesenc", in4, 4, in4, 4, out4, 4));
    EXPECT_FALSE(karyo::eval_pure_pcode_userop("pshufb", in4, 4, in4, 4, out4, 4));
  }

  // `eval_pure_pcode_float_op` covers 32-bit, 64-bit, and 80-bit x87 extended floats and rejects unsupported widths.
  {
    uint8_t i64_buf[8]{};
    const int64_t exact64 = (int64_t{1} << 58) + 7;
    std::memcpy(i64_buf, &exact64, 8);
    uint8_t f80_a[10]{};
    uint8_t f80_b[10]{};
    ASSERT_TRUE(karyo::eval_pure_pcode_float_op(static_cast<uint32_t>(ghidra::CPUI_FLOAT_INT2FLOAT), i64_buf, 8,
                                                nullptr, 0, f80_a, 10));
    uint8_t roundtrip[8]{};
    ASSERT_TRUE(karyo::eval_pure_pcode_float_op(static_cast<uint32_t>(ghidra::CPUI_FLOAT_TRUNC), f80_a, 10, nullptr, 0,
                                                roundtrip, 8));
    int64_t got64 = 0;
    std::memcpy(&got64, roundtrip, 8);
    EXPECT_EQ(got64, exact64);

    // 80-bit NaN / Inf truncation must return INT64_MIN (matching lower_pure_pcode_op).
    uint8_t f80_zero[10]{};
    ASSERT_TRUE(karyo::eval_pure_pcode_float_op(static_cast<uint32_t>(ghidra::CPUI_FLOAT_DIV), f80_zero, 10, f80_zero,
                                                10, f80_b, 10));
    uint8_t is_nan[1]{};
    ASSERT_TRUE(karyo::eval_pure_pcode_float_op(static_cast<uint32_t>(ghidra::CPUI_FLOAT_NAN), f80_b, 10, nullptr, 0,
                                                is_nan, 1));
    EXPECT_EQ(is_nan[0], 1u);
    ASSERT_TRUE(karyo::eval_pure_pcode_float_op(static_cast<uint32_t>(ghidra::CPUI_FLOAT_TRUNC), f80_b, 10, nullptr, 0,
                                                roundtrip, 8));
    std::memcpy(&got64, roundtrip, 8);
    EXPECT_EQ(got64, INT64_MIN);

    // 80-bit extreme exponents outside IEEE double range (`2^4000`, `2^-4000`) via CPUI_FLOAT_SQRT.
    auto make_f80_pow2 = [](int exp_unbiased, uint8_t dst[10]) {
      std::memset(dst, 0, 10);
      dst[7] = 0x80u;  // explicit integer bit (significand = 1.0)
      const uint16_t biased = static_cast<uint16_t>(exp_unbiased + 16383);
      dst[8] = static_cast<uint8_t>(biased & 0xFFu);
      dst[9] = static_cast<uint8_t>((biased >> 8) & 0x7Fu);
    };
    uint8_t f80_hi[10]{}, f80_hi_sq[10]{}, f80_hi_exp[10]{};
    make_f80_pow2(4000, f80_hi);
    make_f80_pow2(2000, f80_hi_exp);
    ASSERT_TRUE(karyo::eval_pure_pcode_float_op(static_cast<uint32_t>(ghidra::CPUI_FLOAT_SQRT), f80_hi, 10, nullptr, 0,
                                                f80_hi_sq, 10));
    EXPECT_EQ(std::memcmp(f80_hi_sq, f80_hi_exp, 10), 0);

    uint8_t f80_lo[10]{}, f80_lo_sq[10]{}, f80_lo_exp[10]{};
    make_f80_pow2(-4000, f80_lo);
    make_f80_pow2(-2000, f80_lo_exp);
    ASSERT_TRUE(karyo::eval_pure_pcode_float_op(static_cast<uint32_t>(ghidra::CPUI_FLOAT_SQRT), f80_lo, 10, nullptr, 0,
                                                f80_lo_sq, 10));
    EXPECT_EQ(std::memcmp(f80_lo_sq, f80_lo_exp, 10), 0);

    // Unsupported 2-byte fp16 width must return false (fail closed).
    uint8_t fp16_in[2]{};
    uint8_t fp16_out[2]{};
    EXPECT_FALSE(karyo::eval_pure_pcode_float_op(static_cast<uint32_t>(ghidra::CPUI_FLOAT_ADD), fp16_in, 2, fp16_in, 2,
                                                 fp16_out, 2));
  }
}

TEST(PCodeEvalPrimitivesTest, ValueGraphCanonicalizationWideAndEmit) {
  karyo::ValueGraph g;
  const auto x = g.unknown(64);
  const auto y = g.unknown(64);
  const auto c8 = g.constant(8, 64);
  const auto c16 = g.constant(16, 64);

  // Stack pointer offset chains collapse completely: `((x - 8) - 8) + 16 == x`.
  const auto s1 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), x, c8, 64);
  const auto s2 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), s1, c8, 64);
  const auto back = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), s2, c16, 64);
  EXPECT_EQ(back, x);

  // Triple-XOR swap cancels identically: `a ^= b; b ^= a; a ^= b` -> `(b, a)`.
  auto a = x;
  auto b = y;
  a = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), a, b, 64);
  b = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), b, a, 64);
  a = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), a, b, 64);
  EXPECT_EQ(a, y);
  EXPECT_EQ(b, x);

  // `(x + y) - (x + c8) == y - 8`.
  const auto xy = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), x, y, 64);
  const auto xc = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), x, c8, 64);
  const auto diff = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), xy, xc, 64);
  const auto expect = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), y, c8, 64);
  EXPECT_EQ(diff, expect);

  // NaN-safety: `CPUI_FLOAT_EQUAL(x, x)` must NOT fold to constant 1.
  const auto feq = g.op(static_cast<uint32_t>(ghidra::CPUI_FLOAT_EQUAL), x, x, 8);
  EXPECT_FALSE(g.constant_of(feq).has_value());

  // 128-bit `Wide` constants round-trip through `extract_constant_bytes` and `SUBPIECE`.
  const karyo::ValueGraph::Wide w128{0x0123456789ABCDEFULL, 0xFEDCBA9876543210ULL};
  const auto wc = g.wide_constant(w128, 128);
  uint8_t raw[16] = {};
  ASSERT_TRUE(g.extract_constant_bytes(wc, raw, 16));
  uint64_t lo = 0, hi = 0;
  std::memcpy(&lo, raw, 8);
  std::memcpy(&hi, raw + 8, 8);
  EXPECT_EQ(lo, w128.lo);
  EXPECT_EQ(hi, w128.hi);
  const auto hi64 = g.op(static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), wc, 0, 64, 8);
  EXPECT_EQ(g.constant_of(hi64), w128.hi);
  const auto mid32 = g.op(static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), wc, 0, 32, 6);
  EXPECT_EQ(g.constant_of(mid32), 0xCDEFFEDCULL);

  // Deep 2000-node DAG evaluates iteratively without stack overflow.
  auto cur = x;
  for (int i = 0; i < 2000; ++i) {
    const auto sh = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_LEFT), cur, g.constant(1, 8), 64);
    cur = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), sh, g.constant(1, 64), 64);
  }
  auto ev = g.evaluate(cur, [&](karyo::ValueId id) -> uint64_t { return (id == x) ? 5ULL : 0ULL; });
  ASSERT_TRUE(ev.has_value());
  EXPECT_EQ(*ev, ~uint64_t{0});

  // `SUBPIECE(PIECE)` soundness when `PIECE` truncates its result width (must NOT resurrect truncated bits).
  {
    karyo::ValueGraph g_sp;
    const auto hi32 = g_sp.unknown(32);
    const auto lo32 = g_sp.unknown(32);
    // 1. Hi-branch truncation: `PIECE(hi32, lo32, out_bits=40, aux=4)` then `SUBPIECE(p, aux=4, out_bits=32)`.
    const auto p40 = g_sp.op(static_cast<uint32_t>(ghidra::CPUI_PIECE), hi32, lo32, 40, 4);
    const auto s_hi = g_sp.op(static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), p40, 0, 32, 4);
    auto ev_hi = g_sp.evaluate(
        s_hi, [&](karyo::ValueId id) -> uint64_t { return (id == hi32) ? 0x12345678ULL : 0xAABBCCDDULL; });
    ASSERT_TRUE(ev_hi.has_value());
    EXPECT_EQ(*ev_hi, 0x00000078ULL);

    // 2. Lo-branch truncation: `PIECE(0, lo32, out_bits=16, aux=4)` then `SUBPIECE(p, aux=0, out_bits=32)`.
    const auto p16 = g_sp.op(static_cast<uint32_t>(ghidra::CPUI_PIECE), g_sp.constant(0, 32), lo32, 16, 4);
    const auto s_lo = g_sp.op(static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), p16, 0, 32, 0);
    auto ev_lo =
        g_sp.evaluate(s_lo, [&](karyo::ValueId id) -> uint64_t { return (id == lo32) ? 0x12345678ULL : 0ULL; });
    ASSERT_TRUE(ev_lo.has_value());
    EXPECT_EQ(*ev_lo, 0x00005678ULL);

    // 3. Out-of-range `SUBPIECE` into wide 128-bit result returns wide zero (never leaks `hi32`).
    const auto p32 = g_sp.op(static_cast<uint32_t>(ghidra::CPUI_PIECE), hi32, g_sp.constant(0, 32), 32, 4);
    const auto s_wide = g_sp.op(static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), p32, 0, 128, 4);
    auto wzero = g_sp.wide_constant_of(s_wide);
    ASSERT_TRUE(wzero.has_value());
    EXPECT_EQ(*wzero, (karyo::ValueGraph::Wide{0, 0}));
  }

  // Constant-reassociation reallocation stress test (regression for vector-reallocation UAF under ASan).
  {
    karyo::ValueGraph g_reassoc;
    const auto u = g_reassoc.unknown(64);
    karyo::ValueId acc = u;
    for (uint64_t i = 1; i <= 256; ++i) {
      const auto a1 = g_reassoc.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), acc, g_reassoc.constant(i, 64), 64);
      const auto m1 = g_reassoc.op(static_cast<uint32_t>(ghidra::CPUI_INT_MULT), a1, g_reassoc.constant(3, 64), 64);
      const auto x1 = g_reassoc.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), m1, g_reassoc.constant(i * 7, 64), 64);
      const auto o1 = g_reassoc.op(static_cast<uint32_t>(ghidra::CPUI_INT_OR), x1, g_reassoc.constant(1, 64), 64);
      acc = g_reassoc.op(static_cast<uint32_t>(ghidra::CPUI_INT_AND), o1, g_reassoc.constant(0xFFFFULL, 64), 64);
    }
    EXPECT_TRUE(g_reassoc.evaluate(acc, [](karyo::ValueId) { return 42ULL; }).has_value());
  }

  // `emit_value` handles both x86-64 (`i64` ptr) and x86-32 (`i32` ptr) guarded `kSelect` (with `kImageLoad`
  // and `CPUI_INT_DIV`), branchless pure `kSelect`, and non-byte-multiple wide constants.
  for (karyo::Arch arch : {karyo::Arch::X86_64, karyo::Arch::X86}) {
    const unsigned ptr_bits = karyo::arch_ptr_size(arch) * 8;
    karyo::ValueGraph g2;
    const auto p_in = g2.unknown(ptr_bits);
    const auto cond = g2.unknown(8);
    const auto denom = g2.unknown(32);
    const auto ld = g2.image_load(p_in, 4);
    const auto div_v = g2.op(static_cast<uint32_t>(ghidra::CPUI_INT_DIV), g2.constant(100, 32), denom, 32);
    // Shared non-constant subexpression used across sibling guarded arms and outer parent (tests `scoped_inserts`
    // dominance unwinding), plus nested guarded select containing a statically faulting `10 / 0` (`div_dead_cont`).
    const auto shared_expr = g2.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), denom, g2.constant(5, 32), 32);
    const auto div_zero =
        g2.op(static_cast<uint32_t>(ghidra::CPUI_INT_DIV), g2.constant(10, 32), g2.constant(0, 32), 32);
    const auto nested_sel =
        g2.select(cond, g2.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), ld, shared_expr, 32), div_zero);
    const auto guarded_sel =
        g2.select(cond, nested_sel, g2.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), div_v, shared_expr, 32));
    const auto pure_sel = g2.select(cond, g2.constant(7, 32), g2.constant(9, 32));
    const auto sum =
        g2.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD),
              g2.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), guarded_sel, pure_sel, 32), shared_expr, 32);
    const auto odd_wide = g2.wide_constant({1, 0x1234}, 65);

    auto lm = std::make_unique<karyo::LiftedModule>(arch, "emit_test", 0x1000);
    llvm::LLVMContext& ctx = lm->context();
    auto* iptr = llvm::Type::getIntNTy(ctx, ptr_bits);
    auto* i8 = llvm::Type::getInt8Ty(ctx);
    auto* i32 = llvm::Type::getInt32Ty(ctx);
    auto* fn = llvm::Function::Create(llvm::FunctionType::get(i32, {iptr, i8, i32}, false),
                                      llvm::Function::ExternalLinkage, "emit_test", lm->module());
    auto* bb = llvm::BasicBlock::Create(ctx, "entry", fn);
    llvm::IRBuilder<> B(bb);
    std::unordered_map<karyo::ValueId, llvm::Value*> emitted;
    llvm::SmallVector<llvm::BasicBlock*, 8> created_bbs;
    auto lookup = [&](karyo::ValueId uid) -> llvm::Value* {
      if (uid == p_in) return fn->getArg(0);
      if (uid == cond) return fn->getArg(1);
      if (uid == denom) return fn->getArg(2);
      return nullptr;
    };
    llvm::Value* rv = karyo::emit_value(g2, sum, B, lm->module(), emitted, lookup, nullptr, &created_bbs);
    llvm::Value* wv = karyo::emit_value(g2, odd_wide, B, lm->module(), emitted, lookup, nullptr, &created_bbs);
    ASSERT_NE(wv, nullptr);
    EXPECT_EQ(wv->getType()->getIntegerBitWidth(), 65u);
    B.CreateRet(rv);
    std::string err;
    EXPECT_TRUE(lm->verify(&err)) << err << "\n" << lm->to_ir_string();
    const std::string ir = lm->to_ir_string();
    EXPECT_NE(ir.find(arch == karyo::Arch::X86 ? "inttoptr i32" : "inttoptr i64"), std::string::npos) << ir;
    // Guarded select created diamond CFG blocks (`sel_then`, `sel_else`, `sel_merge`) and did NOT emit
    // speculative loads/divs in `entry`; pure select used branchless `select`.
    EXPECT_GE(created_bbs.size(), 3u);
    EXPECT_NE(ir.find("sel_then"), std::string::npos) << ir;
    EXPECT_NE(ir.find("sel_merge"), std::string::npos) << ir;
    EXPECT_NE(ir.find("select i1"), std::string::npos) << ir;
  }
}

TEST(PCodeEvalPrimitivesTest, EvalStateCowOpaqueCrossPageAndRunLimitedMerge) {
  karyo::ValueGraph g;
  karyo::EvalState s0(128);

  // CoW register snapshot isolation + partial byte overwrite (`AL`/`AH`).
  s0.write_reg(g, 0, 8, g.constant(0x1122334455667788ULL, 64));
  karyo::EvalState s1 = s0;
  s1.write_reg(g, 1, 1, g.constant(0xAA, 8));  // AH = 0xAA
  EXPECT_EQ(s0.read_known_reg(0, 8), 0x1122334455667788ULL);
  EXPECT_EQ(s1.read_known_reg(0, 8), 0x112233445566AA88ULL);

  // Cross-page (256-byte boundary) symbolic + concrete memory reassembly.
  const uint64_t cross_va = 0x1000FEULL;  // spans pages 0x100000 and 0x100100
  const auto sym64 = g.unknown(64);
  s1.write_mem(g, cross_va, 8, sym64);
  EXPECT_EQ(s1.read_mem(g, cross_va, 8), sym64);
  EXPECT_TRUE(s1.has_written_mem(cross_va + 7, 1));
  EXPECT_FALSE(s1.has_written_mem(cross_va + 8, 8));
  EXPECT_TRUE(s1.has_defined_mem(cross_va, 8));
  EXPECT_TRUE(s1.has_defined_mem(cross_va + 7, 1));
  EXPECT_FALSE(s1.has_defined_mem(cross_va + 8, 8));
  EXPECT_FALSE(s1.has_defined_mem(cross_va, 0));
  EXPECT_FALSE(s1.has_defined_mem(UINT64_MAX - 1ULL, 4));

  // Partial overwrite of low 2 bytes of symbolic slot reassembles via `PIECE(SUBPIECE(sym64, 2), const16)`.
  s1.write_mem(g, cross_va, 2, g.constant(0xBEEF, 16));
  auto mixed = s1.read_mem(g, cross_va, 8);
  ASSERT_TRUE(mixed.has_value());
  auto ev = g.evaluate(*mixed, [&](karyo::ValueId id) { return (id == sym64) ? 0x123456789ABCDEF0ULL : 0ULL; });
  ASSERT_TRUE(ev.has_value());
  EXPECT_EQ(*ev, 0x123456789ABCBEEFULL);

  // `EvalCell::Opaque` prevents stale image resurrection and respects unaligned boundaries + `UINT64_MAX`.
  s1.write_mem(g, 0x200010ULL, 8, g.constant(0xCAFEBABEULL, 64));
  s1.mark_mem_opaque(0x200014ULL, 0x200210ULL, /*mark_unset=*/true);
  EXPECT_EQ(s1.mem_cell(0x200013ULL).kind, karyo::EvalCell::Known);
  EXPECT_EQ(s1.mem_cell(0x200014ULL).kind, karyo::EvalCell::Opaque);
  EXPECT_EQ(s1.mem_cell(0x200100ULL).kind, karyo::EvalCell::Opaque);  // aligned interior page uses shared opaque page
  EXPECT_EQ(s1.mem_cell(0x20020FULL).kind, karyo::EvalCell::Opaque);
  EXPECT_EQ(s1.mem_cell(0x200210ULL).kind, karyo::EvalCell::Unset);
  EXPECT_TRUE(s1.has_written_mem(0x200014ULL, 8));
  EXPECT_FALSE(s1.has_defined_mem(0x200014ULL, 8));
  EXPECT_TRUE(s1.has_written_mem(0x200100ULL, 8));
  EXPECT_FALSE(s1.has_defined_mem(0x200100ULL, 8));
  EXPECT_TRUE(s1.has_defined_mem(0x200010ULL, 8));  // low 4 bytes Known, high 4 bytes Opaque
  EXPECT_FALSE(s1.read_mem(g, 0x200010ULL, 8).has_value());
  EXPECT_EQ(s1.read_known_mem(0x200010ULL, 4), 0xCAFEBABEULL);

  // Last-page exclusive `hi == UINT64_MAX` must not touch byte `UINT64_MAX`.
  s1.mark_mem_opaque(UINT64_MAX - 255ULL, UINT64_MAX, /*mark_unset=*/true);
  EXPECT_EQ(s1.mem_cell(UINT64_MAX - 1ULL).kind, karyo::EvalCell::Opaque);
  EXPECT_EQ(s1.mem_cell(UINT64_MAX).kind, karyo::EvalCell::Unset);

  // Wrap-around guards: out-of-range writes near `UINT64_MAX` / `UINT32_MAX` must NOT wrap to address/reg 0.
  s1.write_mem(g, 0ULL, 4, g.constant(0x11223344ULL, 32));
  s1.write_mem(g, UINT64_MAX - 1ULL, 4, g.constant(0xDEADBEEFULL, 32));
  EXPECT_EQ(s1.read_known_mem(0ULL, 4), 0x11223344ULL);
  const auto rax_before = s1.read_known_reg(0, 8);
  s1.write_reg(g, UINT32_MAX - 1u, 4, g.constant(0xDEADBEEFULL, 32));
  EXPECT_EQ(s1.read_known_reg(0, 8), rax_before);

  // `merge` with `RunLimitFn` prevents adjacent 4-byte x86-32 registers from merging into one 8-byte run,
  // returning `0` from `MergeFn` widens differing memory bytes cleanly to `Opaque`, and a second identical
  // `merge` returns `false` (idempotence / fixpoint termination) with `Opaque` preserved as lattice TOP.
  karyo::EvalState ma(128);
  karyo::EvalState mb(128);
  ma.write_reg(g, 0, 4, g.constant(0x11223344ULL, 32));
  ma.write_reg(g, 4, 4, g.constant(0x22334455ULL, 32));
  mb.write_reg(g, 0, 4, g.constant(0x55667788ULL, 32));
  mb.write_reg(g, 4, 4, g.constant(0x66778899ULL, 32));
  // Cross-page register difference spanning 64-byte register page boundary (bytes 62..66).
  ma.write_reg(g, 62, 4, g.constant(0x10203040ULL, 32));
  mb.write_reg(g, 62, 4, g.constant(0xA0B0C0D0ULL, 32));
  ma.write_mem(g, 0x300000ULL, 4, g.constant(0x11223344ULL, 32));
  mb.write_mem(g, 0x300000ULL, 4, g.constant(0x55667788ULL, 32));
  // Cross-page memory difference spanning 256-byte page boundary (`0x4000FE..0x400106`).
  ma.write_mem(g, 0x4000FEULL, 8, g.constant(0x0102030405060708ULL, 64));
  mb.write_mem(g, 0x4000FEULL, 8, g.constant(0x1112131415161718ULL, 64));

  std::vector<std::tuple<bool, uint64_t, uint32_t>> merged_runs;
  bool changed = ma.merge(
      g, mb,
      [&](bool memory, uint64_t at, uint32_t sz) -> karyo::ValueId {
        merged_runs.emplace_back(memory, at, sz);
        return (memory && at == 0x300000ULL) ? 0u : g.unknown(sz * 8u);
      },
      [](bool memory, uint64_t at, uint32_t max_len) -> uint32_t {
        if (!memory && at < 8) {
          const uint32_t rem = 4u - static_cast<uint32_t>(at % 4u);
          return std::min(max_len, rem);
        }
        return max_len;
      });
  EXPECT_TRUE(changed);
  ASSERT_EQ(merged_runs.size(), 5u);
  EXPECT_EQ(merged_runs[0], std::make_tuple(false, uint64_t{0}, 4u));
  EXPECT_EQ(merged_runs[1], std::make_tuple(false, uint64_t{4}, 4u));
  EXPECT_EQ(merged_runs[2], std::make_tuple(false, uint64_t{62}, 4u));
  EXPECT_EQ(merged_runs[3], std::make_tuple(true, uint64_t{0x300000ULL}, 4u));
  EXPECT_EQ(merged_runs[4], std::make_tuple(true, uint64_t{0x4000FEULL}, 8u));
  // Memory run widened to `Opaque` (never `Unset`!).
  for (uint64_t off = 0; off < 4; ++off) {
    EXPECT_EQ(ma.mem_cell(0x300000ULL + off).kind, karyo::EvalCell::Opaque);
  }
  // Second merge with `mb` when `MergeFn` returns `0` (or the same value) must be a no-op (`changed == false`)
  // and must NOT re-invoke `differing` on already-`Opaque` cells!
  bool opaque_resubmitted = false;
  bool changed_again = ma.merge(g, mb, [&](bool memory, uint64_t at, uint32_t) -> karyo::ValueId {
    if (memory && at == 0x300000ULL) opaque_resubmitted = true;
    return 0u;
  });
  EXPECT_FALSE(opaque_resubmitted);
  EXPECT_TRUE(changed_again);  // non-opaque runs widened to `Opaque`
  EXPECT_FALSE(ma.merge(g, mb, [&](bool, uint64_t, uint32_t) -> karyo::ValueId { return 0u; }));

  // Lattice TOP symmetry: `Known ⊔ Opaque == Opaque`, while adjacent differing non-Opaque byte still calls `differing`.
  karyo::EvalState la(16);
  karyo::EvalState lb(16);
  la.write_mem(g, 0x500000ULL, 2, g.constant(0x0201ULL, 16));
  lb.write_mem(g, 0x500000ULL, 2, g.constant(0x0901ULL, 16));
  lb.mark_mem_opaque(0x500000ULL, 0x500001ULL);
  std::vector<std::tuple<bool, uint64_t, uint32_t>> sym_runs;
  EXPECT_TRUE(la.merge(g, lb, [&](bool memory, uint64_t at, uint32_t sz) -> karyo::ValueId {
    sym_runs.emplace_back(memory, at, sz);
    return g.unknown(sz * 8u);
  }));
  EXPECT_EQ(la.mem_cell(0x500000ULL).kind, karyo::EvalCell::Opaque);
  EXPECT_EQ(la.mem_cell(0x500000ULL), karyo::EvalCell::written_opaque());
  ASSERT_EQ(sym_runs.size(), 1u);
  EXPECT_EQ(sym_runs[0], std::make_tuple(true, uint64_t{0x500001ULL}, 1u));
}

TEST(PCodeEvalPrimitivesTest, EvalStateCallerWrittenOpaqueLatticeAndMerge) {
  karyo::ValueGraph g;

  // `EvalCell` tag invariants: `bulk_opaque` vs `written_opaque`.
  const auto bulk = karyo::EvalCell::bulk_opaque();
  const auto written = karyo::EvalCell::written_opaque();
  EXPECT_EQ(bulk.kind, karyo::EvalCell::Opaque);
  EXPECT_EQ(bulk.byte, 0u);
  EXPECT_FALSE(bulk.is_caller_written());
  EXPECT_EQ(written.kind, karyo::EvalCell::Opaque);
  EXPECT_EQ(written.byte, 1u);
  EXPECT_TRUE(written.is_caller_written());
  EXPECT_NE(bulk, written);
  EXPECT_FALSE(karyo::EvalCell{}.is_caller_written());
  EXPECT_TRUE((karyo::EvalCell{0, 0, 0x42, karyo::EvalCell::Known}).is_caller_written());
  EXPECT_TRUE((karyo::EvalCell{1, 0, 0, karyo::EvalCell::Part}).is_caller_written());

  // `has_defined_mem` distinguishes `bulk_opaque` (false) from `written_opaque` (true),
  // and `mark_mem_opaque(..., caller_written=true)` never aliases the shared bulk-opaque page.
  karyo::EvalState s(64);
  s.mark_mem_opaque(0x600000ULL, 0x600008ULL, /*mark_unset=*/true, nullptr, /*caller_written=*/false);
  EXPECT_TRUE(s.has_written_mem(0x600000ULL, 8));
  EXPECT_FALSE(s.has_defined_mem(0x600000ULL, 8));
  EXPECT_EQ(s.mem_cell(0x600000ULL), bulk);

  s.mark_mem_opaque(0x600010ULL, 0x600018ULL, /*mark_unset=*/true, nullptr, /*caller_written=*/true);
  EXPECT_TRUE(s.has_written_mem(0x600010ULL, 8));
  EXPECT_TRUE(s.has_defined_mem(0x600010ULL, 8));
  EXPECT_EQ(s.mem_cell(0x600010ULL), written);

  // Full aligned 256-byte span with `caller_written=true` must populate `written_opaque`, not `opaque_mem_page()`.
  s.mark_mem_opaque(0x600100ULL, 0x600200ULL, /*mark_unset=*/true, nullptr, /*caller_written=*/true);
  EXPECT_EQ(s.mem_cell(0x600100ULL), written);
  EXPECT_EQ(s.mem_cell(0x6001FFULL), written);
  EXPECT_TRUE(s.has_defined_mem(0x600100ULL, 8));

  // `mark_mem_opaque(..., mark_unset=false, caller_written=false)` downgrades `WrittenOpaque -> BulkOpaque`
  // while leaving `Unset` cells untouched, and logs only changed cells.
  std::vector<karyo::EvalChange> log;
  s.mark_mem_opaque(0x600000ULL, 0x600020ULL, /*mark_unset=*/false, &log, /*caller_written=*/false);
  EXPECT_EQ(log.size(), 8u);  // only [0x600010..0x600018) downgraded; [0x600000..0x600008) was already bulk_opaque
  EXPECT_EQ(s.mem_cell(0x600008ULL).kind, karyo::EvalCell::Unset);
  EXPECT_EQ(s.mem_cell(0x600010ULL), bulk);
  EXPECT_FALSE(s.has_defined_mem(0x600010ULL, 8));

  // `mark_mem_opaque(..., mark_unset=false, caller_written=true)` upgrades populated `BulkOpaque -> WrittenOpaque`
  // while leaving `Unset` cells untouched.
  s.mark_mem_opaque(0x600000ULL, 0x600010ULL, /*mark_unset=*/false, nullptr, /*caller_written=*/true);
  EXPECT_EQ(s.mem_cell(0x600000ULL), written);
  EXPECT_TRUE(s.has_defined_mem(0x600000ULL, 8));
  EXPECT_EQ(s.mem_cell(0x600008ULL).kind, karyo::EvalCell::Unset);

  // `mark_mem_opaque_if` downgrades matching `WrittenOpaque` cells to `BulkOpaque` and preserves non-matching ones.
  log.clear();
  s.mark_mem_opaque_if([](uint64_t va) { return va >= 0x600100ULL && va < 0x600108ULL; }, &log);
  EXPECT_EQ(log.size(), 8u);
  EXPECT_EQ(s.mem_cell(0x600100ULL), bulk);
  EXPECT_FALSE(s.has_defined_mem(0x600100ULL, 8));
  EXPECT_EQ(s.mem_cell(0x600108ULL), written);
  EXPECT_TRUE(s.has_defined_mem(0x600108ULL, 8));

  // `EvalState::merge` on shared `opaque_mem_page()` vs populated page:
  //   `BulkOpaque ⊔ Unset == BulkOpaque`
  //   `BulkOpaque ⊔ (Known | Part | WrittenOpaque) == WrittenOpaque`
  //   Commutative (`ab == ba`) and idempotent.
  auto zero_merge = [](bool, uint64_t, uint32_t) -> karyo::ValueId { return 0u; };
  karyo::EvalState p_bulk(64);
  p_bulk.mark_mem_opaque(0x700000ULL, 0x700100ULL, /*mark_unset=*/true, nullptr, /*caller_written=*/false);

  karyo::EvalState p_pop(64);
  const auto sym64 = g.unknown(64);
  p_pop.write_mem(g, 0x700010ULL, 8, g.constant(0x1122334455667788ULL, 64));
  p_pop.write_mem(g, 0x700020ULL, 8, sym64);
  p_pop.mark_mem_opaque(0x700030ULL, 0x700038ULL, /*mark_unset=*/true, nullptr, /*caller_written=*/true);

  karyo::EvalState ab = p_bulk;
  EXPECT_TRUE(ab.merge(g, p_pop, zero_merge));
  EXPECT_EQ(ab.mem_cell(0x700000ULL), bulk);
  EXPECT_FALSE(ab.has_defined_mem(0x700000ULL, 8));
  EXPECT_EQ(ab.mem_cell(0x700010ULL), written);
  EXPECT_TRUE(ab.has_defined_mem(0x700010ULL, 8));
  EXPECT_EQ(ab.mem_cell(0x700020ULL), written);
  EXPECT_TRUE(ab.has_defined_mem(0x700020ULL, 8));
  EXPECT_EQ(ab.mem_cell(0x700030ULL), written);
  EXPECT_TRUE(ab.has_defined_mem(0x700030ULL, 8));
  EXPECT_FALSE(ab.merge(g, p_pop, zero_merge));
  EXPECT_FALSE(ab.merge(g, p_bulk, zero_merge));

  karyo::EvalState ba = p_pop;
  EXPECT_TRUE(ba.merge(g, p_bulk, zero_merge));
  EXPECT_EQ(ab, ba);
  EXPECT_FALSE(ba.merge(g, p_bulk, zero_merge));
  EXPECT_FALSE(ba.merge(g, p_pop, zero_merge));

  // `Unset ⊔ opaque_mem_page() == opaque_mem_page()`, commutative and idempotent.
  karyo::EvalState empty_st(64);
  karyo::EvalState u_merged = empty_st;
  EXPECT_TRUE(u_merged.merge(g, p_bulk, zero_merge));
  EXPECT_EQ(u_merged, p_bulk);
  EXPECT_FALSE(u_merged.has_defined_mem(0x700000ULL, 8));
  EXPECT_FALSE(u_merged.merge(g, p_bulk, zero_merge));
  karyo::EvalState bulk_with_empty = p_bulk;
  EXPECT_FALSE(bulk_with_empty.merge(g, empty_st, zero_merge));
  EXPECT_EQ(bulk_with_empty, u_merged);

  // `flush_run` returning `0` on `Known ⊔ Unset` widens to `WrittenOpaque` (caller-written preserved).
  karyo::EvalState kw(64);
  kw.write_mem(g, 0x710000ULL, 8, g.constant(0xCAFEBABEULL, 64));
  karyo::EvalState ku(64);
  EXPECT_TRUE(ku.merge(g, kw, zero_merge));
  EXPECT_EQ(ku.mem_cell(0x710000ULL), written);
  EXPECT_TRUE(ku.has_defined_mem(0x710000ULL, 8));
  EXPECT_FALSE(ku.merge(g, kw, zero_merge));
}

TEST(PCodeEvalPrimitivesTest, ValueFactsCorrelationConstraintsProjectionAndWithKnown) {
  karyo::ValueGraph g;

  // Constant jump table at 0x140010000: `{0x11, 0x22, 0x33}`.
  std::map<uint64_t, uint64_t> table = {
      {0x140010000ULL, 0x11ULL},
      {0x140010008ULL, 0x22ULL},
      {0x140010010ULL, 0x33ULL},
  };
  karyo::ValueFacts facts(g, [&](uint64_t va, unsigned bytes) -> std::optional<uint64_t> {
    if (bytes != 8) return std::nullopt;
    auto it = table.find(va);
    return (it != table.end()) ? std::optional<uint64_t>(it->second) : std::nullopt;
  });

  // Correlated multi-slot join via 3-way discriminator `way in {0, 1, 2}` and opaque 8-bit `s`:
  //   slot_a = s
  //   slot_b = (way == 0) ? (-s) : ((way == 1) ? (8 - s) : (16 - s))
  //   sum = slot_a + slot_b  -> ALWAYS in {0, 8, 16}, independent of `s`!
  const auto way = g.unknown(8);
  facts.set_values(way, {0, 1, 2});
  const auto s8 = g.unknown(8);
  const auto s64 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT), s8, 0, 64);
  const auto neg_s = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_2COMP), s64, 0, 64);
  const auto s_8 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), g.constant(8, 64), s64, 64);
  const auto s_16 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), g.constant(16, 64), s64, 64);

  const auto is_w0 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_EQUAL), way, g.constant(0, 8), 8);
  const auto is_w1 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_EQUAL), way, g.constant(1, 8), 8);
  const auto slot_b = g.select(is_w0, neg_s, g.select(is_w1, s_8, s_16));
  const auto off = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), s64, slot_b, 64);

  auto offs = facts.values(off, 8);
  ASSERT_TRUE(offs.has_value());
  EXPECT_EQ(*offs, (std::vector<uint64_t>{0, 8, 16}));

  // Load through constant table: `target = *(0x140010000 + off)` -> `{0x11, 0x22, 0x33}`.
  const auto addr = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), g.constant(0x140010000ULL, 64), off, 64);
  const auto target = g.image_load(addr, 8);
  auto targets = facts.values(target, 8);
  ASSERT_TRUE(targets.has_value());
  EXPECT_EQ(*targets, (std::vector<uint64_t>{0x11ULL, 0x22ULL, 0x33ULL}));

  // `decided_by(target, 0x22)` uniquely pins `way == 1` (and does NOT falsely pin `s8`!).
  auto forced = facts.decided_by(target, 0x22ULL);
  ASSERT_EQ(forced.size(), 1u);
  EXPECT_EQ(forced[0], std::make_pair(way, uint64_t{1}));

  // Path constraint `way != 0` restricts `target` to `{0x22, 0x33}`, and adding `target == 0x33`
  // lets `with_known` fold `way` -> `2` and `target` -> `0x33`!
  karyo::ValueFacts::Constraints path;
  path.push_back(facts.constraint_that(way, 0, /*differs=*/true));
  auto t_nz = facts.values(target, 8, &path);
  ASSERT_TRUE(t_nz.has_value());
  EXPECT_EQ(*t_nz, (std::vector<uint64_t>{0x22ULL, 0x33ULL}));

  path.push_back(facts.constraint_that(target, 0x33ULL, /*differs=*/false));
  std::unordered_map<karyo::ValueId, karyo::ValueId> memo;
  EXPECT_EQ(g.constant_of(facts.with_known(way, {}, memo, &path)), 2u);
  EXPECT_EQ(g.constant_of(facts.with_known(target, {}, memo, &path)), 0x33ULL);

  // Existential projection: constraint on `(way, flag)` restricts `way`-only query cleanly.
  const auto wide_x = g.unknown(64);
  const auto flt_cmp = g.op(static_cast<uint32_t>(ghidra::CPUI_FLOAT_LESS), wide_x, g.constant(0, 64), 8);
  // `flt_cmp` acts as a `{0, 1}` boolean flag source even though `wide_x` is 64-bit!
  auto fvals = facts.values(flt_cmp, 4);
  ASSERT_TRUE(fvals.has_value());
  EXPECT_EQ(*fvals, (std::vector<uint64_t>{0, 1}));

  const auto both = g.op(static_cast<uint32_t>(ghidra::CPUI_BOOL_AND), is_w1, flt_cmp, 8);
  karyo::ValueFacts::Constraints proj_path;
  proj_path.push_back(facts.constraint_that(both, 1, /*differs=*/false));
  auto way_proj = facts.values(way, 4, &proj_path);
  ASSERT_TRUE(way_proj.has_value());
  EXPECT_EQ(*way_proj, (std::vector<uint64_t>{1}));

  // `constraints_that` conjunction decomposition when combined product exceeds `kMaxCases` (256 * 256 > 4096):
  // - `BOOL_AND(x == 1, y == 2) == 1` decomposes into `{x == 1, y == 2}`.
  // - `BOOL_AND(x == 1, y == 2) == 2` preserves unsatisfiable contradiction (never weakens!).
  // - `INT_OR(u8, v8) == 0` decomposes into `{u8 == 0, v8 == 0}`.
  {
    const auto u8 = g.unknown(8);
    const auto v8 = g.unknown(8);
    const auto u_eq_1 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_EQUAL), u8, g.constant(1, 8), 8);
    const auto v_eq_2 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_EQUAL), v8, g.constant(2, 8), 8);
    const auto big_and = g.op(static_cast<uint32_t>(ghidra::CPUI_BOOL_AND), u_eq_1, v_eq_2, 8);
    auto conj_path = facts.constraints_that(big_and, 1, /*differs=*/false);
    ASSERT_EQ(conj_path.size(), 2u);
    EXPECT_EQ(facts.values(u8, 8, &conj_path), (std::optional<std::vector<uint64_t>>{{1}}));
    EXPECT_EQ(facts.values(v8, 8, &conj_path), (std::optional<std::vector<uint64_t>>{{2}}));

    // Unsatisfiable `(a && b) == 2` must stay contradictory (yield empty set for both `u8` and constants!).
    auto contra_path = facts.constraints_that(big_and, 2, /*differs=*/false);
    const std::optional<std::vector<uint64_t>> kEmptyVals{std::vector<uint64_t>{}};
    EXPECT_EQ(facts.values(u8, 8, &contra_path), kEmptyVals);
    EXPECT_EQ(facts.values(g.constant(42, 64), 8, &contra_path), kEmptyVals);

    const auto big_or = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_OR), u8, v8, 8);
    auto or_zero_path = facts.constraints_that(big_or, 0, /*differs=*/false);
    ASSERT_EQ(or_zero_path.size(), 2u);
    EXPECT_EQ(facts.values(u8, 8, &or_zero_path), (std::optional<std::vector<uint64_t>>{{0}}));
    EXPECT_EQ(facts.values(v8, 8, &or_zero_path), (std::optional<std::vector<uint64_t>>{{0}}));
  }

  // `set_values` masks elements to bitwidth and rejects empty domains; malformed `Constraint` is safely ignored.
  {
    const auto narrow = g.unknown(8);
    EXPECT_THROW(facts.set_values(narrow, {}), std::invalid_argument);
    facts.set_values(narrow, {0, 0x100, 0x201});
    EXPECT_EQ(facts.source_values(narrow), (std::vector<uint64_t>{0, 1}));
    auto eq0 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_EQUAL), narrow, g.constant(0, 8), 8);
    auto pinned = facts.decided_by(eq0, 1);
    ASSERT_EQ(pinned.size(), 1u);
    EXPECT_EQ(pinned[0], std::make_pair(narrow, uint64_t{0}));

    auto bad = std::make_shared<karyo::ValueFacts::Constraint>();
    bad->sources = {narrow};
    bad->sizes = {0};  // malformed zero size
    bad->allowed = {true};
    karyo::ValueFacts::Constraints bad_path{bad};
    EXPECT_EQ(facts.values(narrow, 4, &bad_path), (std::optional<std::vector<uint64_t>>{{0, 1}}));
  }

  // `with_known` vector-reallocation stress test (regression for UAF under ASan) + iterative deep `sources`.
  {
    karyo::ValueGraph g_wk;
    karyo::ValueFacts f_wk(g_wk, nullptr);
    const auto a = g_wk.unknown(64);
    const auto b = g_wk.unknown(64);
    // Build a chain of adds that will force `g_wk.nodes_` reallocation during `with_known`.
    karyo::ValueId expr = g_wk.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), a, b, 64);
    for (int i = 0; i < 64; ++i) {
      const auto u = g_wk.unknown(64);
      expr = g_wk.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), expr, u, 64);
    }
    std::map<karyo::ValueId, uint64_t> known_map{{a, 12345ULL}};
    for (karyo::ValueId id = 2; id < g_wk.size(); ++id) {
      if (g_wk.node(id).kind == karyo::ValueGraph::Kind::Unknown) {
        known_map.emplace(id, id * 17ULL);
      }
    }
    std::unordered_map<karyo::ValueId, karyo::ValueId> wk_memo;
    const karyo::ValueId folded = f_wk.with_known(expr, known_map, wk_memo);
    EXPECT_TRUE(g_wk.constant_of(folded).has_value());

    // Deep 2000-node DAG in `sources` runs iteratively without stack overflow.
    const auto root8 = g_wk.unknown(8);
    karyo::ValueId deep = root8;
    for (int i = 0; i < 2000; ++i) {
      deep = g_wk.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), deep, g_wk.constant(1, 8), 8);
    }
    const auto* srcs = f_wk.sources(deep);
    ASSERT_NE(srcs, nullptr);
    EXPECT_EQ(*srcs, (std::vector<karyo::ValueId>{root8}));
  }
}

TEST(PCodeEvalPrimitives, ValueFactsBfsCutsetOverDeepDag) {
  karyo::ValueGraph g;
  karyo::ValueFacts facts(g, nullptr);

  // Build >300-node arithmetic+bitwise sub-DAG `X` so DFS exceeds `kMaxNodes=256`.
  const auto a = g.unknown(64);
  const auto b = g.unknown(64);
  const auto c = g.unknown(64);
  karyo::ValueId x = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), a, b, 64);
  for (int i = 0; i < 320; ++i) {
    const auto k = g.constant(static_cast<uint64_t>(i * 7 + 3), 64);
    if ((i & 1) == 0) {
      x = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), x, k, 64);
      x = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), x, c, 64);
    } else {
      x = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), x, a, 64);
    }
  }

  // SMT BFS cutset positive: `(((~X) - (~(2*X))) - X) + 0x140001234 == 0x140001234` for all X.
  const auto not_x = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_NEGATE), x, 0, 64);
  const auto two_x = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_MULT), x, g.constant(2, 64), 64);
  const auto not_two_x = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_NEGATE), two_x, 0, 64);
  const auto diff1 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), not_x, not_two_x, 64);
  const auto diff2 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), diff1, x, 64);
  const auto mba_const = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), diff2, g.constant(0x140001234ULL, 64), 64);
  EXPECT_EQ(facts.prove_constant(mba_const, nullptr, /*allow_smt=*/true), std::optional<uint64_t>{0x140001234ULL});

  // Truth-table BFS cutset positive (>300-node pure bitwise DAGs `bx`, `by`; `allow_smt=false`):
  // `((bx | by) ^ (bx & by)) ^ (bx ^ by) == 0` (cannot be proven by KnownBits alone).
  karyo::ValueId bx = a;
  karyo::ValueId by = b;
  for (int i = 0; i < 160; ++i) {
    const auto k = g.constant(static_cast<uint64_t>(0xA5A50000ULL + i), 64);
    bx = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), bx, k, 64);
    bx = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_OR), bx, c, 64);
    by = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_AND), by, k, 64);
    by = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), by, a, 64);
  }
  const auto bx_or_by = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_OR), bx, by, 64);
  const auto bx_and_by = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_AND), bx, by, 64);
  const auto bx_xor_by = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), bx, by, 64);
  const auto tt_zero = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR),
                            g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), bx_or_by, bx_and_by, 64), bx_xor_by, 64);
  EXPECT_EQ(facts.prove_constant(tt_zero, nullptr, /*allow_smt=*/false), std::optional<uint64_t>{0ULL});

  // Negative & cache-completeness check:
  // 1. Cut cone depending on unconstrained leaf `w`: `((X + w) - X) * (w - 1)` is non-const before
  //    `set_values(w, {0, 1})`, and MUST prove `0` after `set_values(w, {0, 1})` even though `X`
  //    stays unconstrained (regression against order-dependent `uncond_const_cache_` blocking).
  const auto w = g.unknown(64);
  const auto x_plus_w = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), x, w, 64);
  const auto cancel_w = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), x_plus_w, x, 64);
  const auto w_minus_1 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), w, g.constant(1, 64), 64);
  const auto domain_cut_zero = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_MULT), cancel_w, w_minus_1, 64);
  EXPECT_EQ(facts.prove_constant(domain_cut_zero, nullptr, /*allow_smt=*/true), std::nullopt);
  facts.set_values(w, {0, 1});
  EXPECT_EQ(facts.prove_constant(domain_cut_zero, nullptr, /*allow_smt=*/true), std::optional<uint64_t>{0ULL});

  // 2. Non-constant cut cone returns `nullopt` and proves constant once all leaves are pinned.
  const auto d = g.unknown(64);
  const auto nc = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), x, d, 64);
  EXPECT_EQ(facts.prove_constant(nc, nullptr, /*allow_smt=*/true), std::nullopt);
  facts.set_values(a, {1});
  facts.set_values(b, {2});
  facts.set_values(c, {3});
  facts.set_values(d, {4});
  EXPECT_TRUE(facts.prove_constant(nc, nullptr, /*allow_smt=*/true).has_value());

  // 3. Progressive shallow (64-node) BFS cutset: shallow 38-op constant MBA over two deep (>300-node)
  //    opaque sub-DAGs `%sx`, `%sy` proves `0x14001a028` rapidly without dragging deep upstream MBA into SMT.
  auto make_deep_mba = [&](karyo::ValueId seed, karyo::ValueId salt) {
    karyo::ValueId cur = seed;
    for (int i = 0; i < 120; ++i) {
      const auto k = g.constant(static_cast<uint64_t>(0x9E3779B97F4A7C15ULL * (i + 1)), 64);
      const auto ncur = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_NEGATE), cur, 0, 64);
      const auto nk = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_NEGATE), k, 0, 64);
      const auto t1 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_AND), ncur, k, 64);
      const auto t2 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_AND), cur, nk, 64);
      cur = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD),
                 g.op(static_cast<uint32_t>(ghidra::CPUI_INT_OR), t1, t2, 64), salt, 64);
    }
    return cur;
  };
  const auto sx = make_deep_mba(g.unknown(64), g.unknown(64));
  const auto sy = make_deep_mba(g.unknown(64), g.unknown(64));
  const auto t17 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), g.constant(uint64_t(-8333237LL), 64), sx, 64);
  const auto t18 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), sy, g.constant(~uint64_t{0}, 64), 64);
  const auto t19 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), t17, t18, 64);
  const auto t20 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), sy, sy, 64);
  const auto t21 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), t20, g.constant(~uint64_t{0}, 64), 64);
  const auto t22 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), t19, t21, 64);
  const auto t23 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), t22, sy, 64);
  const auto t24 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), sx, g.constant(~uint64_t{0}, 64), 64);
  const auto t25 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), t23, t24, 64);
  const auto t26 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), t25, g.constant(~uint64_t{0}, 64), 64);
  const auto t27 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), t26, g.constant(8333276ULL, 64), 64);
  const auto t28 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_OR), t26, g.constant(8333276ULL, 64), 64);
  const auto t29 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), t27, t28, 64);
  const auto t30 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), t26, g.constant(~uint64_t{0}, 64), 64);
  const auto t31 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_AND), t30, g.constant(uint64_t(-8333277LL), 64), 64);
  const auto t32 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), t29, t31, 64);
  const auto t33 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_AND), t32, g.constant(65535ULL, 64), 64);
  const auto t34 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), t33, t33, 64);
  const auto t35 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), t32, t34, 64);
  const auto t36 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), t35, g.constant(65535ULL, 64), 64);
  const auto t37 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_OR), t32, g.constant(65535ULL, 64), 64);
  const auto t38 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), t37, g.constant(~uint64_t{0}, 64), 64);
  const auto t39 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_AND), t36, t38, 64);
  const auto t40 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), t36, g.constant(~uint64_t{0}, 64), 64);
  const auto t41 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_AND), t37, t40, 64);
  const auto t42 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_OR), t39, t41, 64);
  const auto t47 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_AND), t42, g.constant(5368815616ULL, 64), 64);
  const auto t48 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), t42, g.constant(~uint64_t{0}, 64), 64);
  const auto t49 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_AND), t48, g.constant(uint64_t(-5368815617LL), 64), 64);
  const auto t50 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), t49, g.constant(~uint64_t{0}, 64), 64);
  const auto t51 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_AND), t47, t50, 64);
  const auto t52 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_OR), t47, t50, 64);
  const auto t53 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), t51, t52, 64);
  const auto t54 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), t53, g.constant(1036908783ULL, 64), 64);
  const auto t55 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), t54, g.constant(~uint64_t{0}, 64), 64);
  const auto t56 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), t55, g.constant(2073817567ULL, 64), 64);
  const auto t57 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), g.constant(0ULL, 64), t56, 64);
  const auto t78 = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), t57, g.constant(1036908783ULL, 64), 64);
  EXPECT_EQ(facts.prove_constant(t78, nullptr, /*allow_smt=*/true), std::optional<uint64_t>{0x14001a028ULL});

  // 4. Negative >= 16-node non-constant MBA over deep sub-DAGs must return `nullopt` without crashing.
  const auto nc_mba = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), t78, sx, 64);
  EXPECT_EQ(facts.prove_constant(nc_mba, nullptr, /*allow_smt=*/true), std::nullopt);
}
