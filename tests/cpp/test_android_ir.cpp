#include <gtest/gtest.h>

#include <karyo/android_ir.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace {
using karyo::android::analyze_projection;
using karyo::android::emit_object;

constexpr char kArm[] = "armv7-linux-androideabi";
constexpr char kThumb[] = "thumbv7-linux-androideabi";
constexpr char kA64[] = "aarch64-linux-android";
constexpr char kAdd32[] = R"(
define i32 @sum(i32 %a, i32 %b) {
  %r = add i32 %a, %b
  ret i32 %r
})";
constexpr char kAdd64[] = R"(
define i64 @sum(i64 %a, i64 %b) {
  %r = add i64 %a, %b
  ret i64 %r
})";

std::string module_ir(const std::string& triple, const std::string& definitions) {
  return "target triple = \"" + triple + "\"\n" + definitions;
}

TEST(AndroidProjectionTest, AcceptsRegisterWidthForEachTriple) {
  for (const auto* triple : {kArm, kThumb, kA64}) {
    SCOPED_TRACE(triple);
    const auto report = analyze_projection(module_ir(triple, std::string(triple) == kA64 ? kAdd64 : kAdd32));
    EXPECT_EQ(report.triple, triple);
    EXPECT_EQ(report.before.block_count, 1u);
    EXPECT_EQ(report.before.insn_count, 2u);
    const auto reread = analyze_projection(report.llvm_ir);
    EXPECT_EQ(reread.triple, triple);
    EXPECT_EQ(reread.before.block_count, report.after.block_count);
    EXPECT_EQ(reread.before.insn_count, report.after.insn_count);
  }
}

TEST(AndroidProjectionTest, AcceptsExtendedRegisterArgumentLists) {
  const auto arm = analyze_projection(module_ir(kArm, R"(
define i32 @sum3(i32 %a, i32 %b, i32 %c) {
  %r = add i32 %a, %c
  ret i32 %r
})"));
  EXPECT_EQ(arm.before.block_count, 1u);
  const auto a64 = analyze_projection(module_ir(kA64, R"(
define i64 @sum8(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f, i64 %g, i64 %h) {
  %r = add i64 %a, %h
  ret i64 %r
})"));
  EXPECT_EQ(a64.before.block_count, 1u);
}

TEST(AndroidProjectionTest, EmitsElfObjectForArmAndAArch64) {
  const auto a64 = emit_object(module_ir(kA64, kAdd64));
  ASSERT_GE(a64.size(), 20u);
  EXPECT_EQ(a64[0], 0x7fu);
  EXPECT_EQ(a64[1], 'E');
  EXPECT_EQ(a64[4], 2u);
  EXPECT_EQ(a64[18], 0xb7u);
  EXPECT_EQ(a64[19], 0u);
  const auto arm = emit_object(module_ir(kArm, kAdd32));
  ASSERT_GE(arm.size(), 20u);
  EXPECT_EQ(arm[0], 0x7fu);
  EXPECT_EQ(arm[4], 1u);
  EXPECT_EQ(arm[18], 0x28u);
  EXPECT_EQ(arm[19], 0u);
  const auto thumb = emit_object(module_ir(kThumb, kAdd32));
  ASSERT_GE(thumb.size(), 20u);
  EXPECT_EQ(thumb[4], 1u);
  EXPECT_EQ(thumb[18], 0x28u);
}

TEST(AndroidProjectionTest, PreservesInputCfgAndVaAcrossSimplification) {
  const auto report = analyze_projection(module_ir(kA64, R"(
define i64 @choose(i64 %a, i64 %b) {
entry:
  %dead = xor i64 %a, %b
  br i1 true, label %left, label %right, !karyo.va !0
left:
  ret i64 %a, !karyo.va !1
right:
  ret i64 %b, !karyo.va !2
}
!0 = !{i64 4294967296}
!1 = !{i64 4294967300}
!2 = !{i64 4294967304}
)"));
  EXPECT_EQ(report.before.block_count, 3u);
  EXPECT_EQ(report.before.insn_count, 4u);
  ASSERT_EQ(report.blocks.size(), 3u);
  const auto& entry = report.blocks.front();
  EXPECT_EQ(entry.va, 0x100000000ULL);
  EXPECT_TRUE(entry.preds.empty());
  EXPECT_EQ(entry.succs.size(), 2u);
  for (unsigned i : {1u, 2u}) {
    const auto& exit = report.blocks[i];
    EXPECT_EQ(exit.va, 0x100000000ULL + 4 * i);
    EXPECT_EQ(std::count(entry.succs.begin(), entry.succs.end(), exit.name), 1);
    ASSERT_EQ(exit.preds.size(), 1u);
    EXPECT_EQ(exit.preds.front(), entry.name);
    EXPECT_TRUE(exit.succs.empty());
  }
  EXPECT_GT(report.after.block_count, 0u);
  EXPECT_LT(report.after.block_count, report.before.block_count);
  EXPECT_GT(report.after.insn_count, 0u);
  EXPECT_LT(report.after.insn_count, report.before.insn_count);
}

TEST(AndroidProjectionTest, KeepsMultiTargetCleanupInScalarBranchSubset) {
  const auto input = module_ir(kA64, R"(
define i64 @dispatch(i64 %a, i64 %b) {
entry:
  %zero = icmp eq i64 %a, 0
  br i1 %zero, label %left, label %classify
left:
  br label %join
classify:
  %one = icmp eq i64 %a, 1
  br i1 %one, label %middle, label %right
middle:
  br label %join
right:
  br label %join
join:
  %is_one = phi i1 [false, %left], [true, %middle], [false, %right]
  %value = phi i64 [2, %left], [10, %middle], [20, %right]
  br i1 %zero, label %adjust, label %nonzero
adjust:
  %adjusted = add i64 %value, %b
  br label %sum
nonzero:
  br i1 %is_one, label %sum, label %difference
sum:
  %base = phi i64 [%value, %nonzero], [%adjusted, %adjust]
  %s = add i64 %base, %b
  ret i64 %s
difference:
  %d = sub i64 %value, %b
  ret i64 %d
})");
  const auto report = analyze_projection(input);
  EXPECT_EQ(report.before.block_count, 10u);
  EXPECT_EQ(report.llvm_ir.find("switch "), std::string::npos);
  EXPECT_NO_THROW(analyze_projection(report.llvm_ir));
  const auto obj = emit_object(input);
  ASSERT_GE(obj.size(), 20u);
  EXPECT_EQ(obj[0], 0x7fu);
  EXPECT_EQ(obj[18], 0xb7u);
}

TEST(AndroidProjectionTest, RejectsCallerSuppliedSwitches) {
  const auto input = module_ir(kA64, R"(
define i64 @dispatch(i64 %a, i64 %b) {
entry:
  switch i64 %a, label %other [i64 0, label %zero]
zero:
  ret i64 %b
other:
  ret i64 %a
})");
  EXPECT_THROW(analyze_projection(input), std::invalid_argument);
  EXPECT_THROW(emit_object(input), std::invalid_argument);
}

TEST(AndroidProjectionTest, RejectsWrongTripleOrSignature) {
  EXPECT_THROW(analyze_projection(module_ir("x86_64-linux-android", kAdd64)), std::invalid_argument);
  EXPECT_THROW(analyze_projection(module_ir(kArm, kAdd64)), std::invalid_argument);
  EXPECT_THROW(analyze_projection(module_ir(kThumb, kAdd64)), std::invalid_argument);
  EXPECT_THROW(analyze_projection(module_ir(kA64, kAdd32)), std::invalid_argument);
  for (const auto* fn : {"define i32 @f(i32 %a) { ret i32 %a }", "define i32 @f(i32 %a, i32 %b, ...) { ret i32 %a }",
                         "define i32 @f(i64 %a, i32 %b) { ret i32 %b }", "define i32 @f(i32 %a, i64 %b) { ret i32 %a }",
                         "define i64 @f(i32 %a, i32 %b) { ret i64 0 }"}) {
    SCOPED_TRACE(fn);
    EXPECT_THROW(analyze_projection(module_ir(kArm, fn)), std::invalid_argument);
  }
  EXPECT_THROW(
      analyze_projection(module_ir(kArm, "define i32 @f(i32 %a, i32 %b, i32 %c, i32 %d, i32 %e) { ret i32 %a }")),
      std::invalid_argument);
  EXPECT_THROW(analyze_projection(
                   module_ir(kA64,
                             "define i64 @f(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f, i64 %g, i64 %h, i64 %i) "
                             "{ ret i64 %a }")),
               std::invalid_argument);
}

TEST(AndroidProjectionTest, RejectsInvalidModules) {
  EXPECT_THROW(analyze_projection(module_ir(kArm, "define i32 @broken(")), std::invalid_argument);
  EXPECT_THROW(analyze_projection(module_ir(kArm, "")), std::invalid_argument);
  EXPECT_THROW(
      analyze_projection(module_ir(kArm, std::string(kAdd32) + "\ndefine i32 @other(i32 %a, i32 %b) { ret i32 %a }")),
      std::invalid_argument);
  // Parses, but the PHI omits one incoming edge.
  const auto bad_phi = module_ir(kArm, R"(
  define i32 @f(i32 %a, i32 %b) {
  entry:
    %c = icmp eq i32 %a, %b
    br i1 %c, label %join, label %other
  other:
    br label %join
  join:
    %v = phi i32 [ %a, %entry ]
    ret i32 %v
  })");
  EXPECT_THROW(analyze_projection(bad_phi), std::invalid_argument);
}

TEST(AndroidProjectionTest, RejectsCyclesAndUnreachableBlocks) {
  const auto loop = module_ir(kArm, R"(
  define i32 @f(i32 %a, i32 %b) {
    br label %loop
  loop:
    %c = icmp eq i32 %a, %b
    br i1 %c, label %loop, label %done
  done:
    ret i32 %a
  })");
  EXPECT_THROW(analyze_projection(loop), std::invalid_argument);
  EXPECT_THROW(analyze_projection(module_ir(kArm, "define i32 @f(i32 %a, i32 %b) { ret i32 %a extra: ret i32 %b }")),
               std::invalid_argument);
}

TEST(AndroidProjectionTest, RejectsMemoryAndUndefinedValues) {
  for (const auto* body : {"%slot = alloca i32\n ret i32 %a", "ret i32 undef", "ret i32 poison"}) {
    SCOPED_TRACE(body);
    const auto ir = module_ir(kArm, std::string("define i32 @f(i32 %a, i32 %b) {\n") + body + "\n}");
    EXPECT_THROW(analyze_projection(ir), std::invalid_argument);
  }
}
}  // namespace
