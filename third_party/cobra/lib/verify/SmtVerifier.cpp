#include "cobra/verify/SmtVerifier.h"
#include "cobra/core/Expr.h"
#include <bitwuzla/cpp/bitwuzla.h>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cobra {

namespace {

using bitwuzla::Kind;
using bitwuzla::Term;

Term BuildTerm(bitwuzla::TermManager &tm, const Expr &expr, const std::vector<Term> &vars, const bitwuzla::Sort &sort) {
  auto child = [&](size_t i) { return BuildTerm(tm, *expr.children[i], vars, sort); };
  auto constant = [&](uint64_t v) {
    const uint64_t bw = sort.bv_size();
    return tm.mk_bv_value_uint64(sort, bw < 64 ? v & ((uint64_t{1} << bw) - 1) : v);
  };
  switch (expr.kind) {
    case Expr::Kind::kConstant:
      return constant(expr.constant_val);
    case Expr::Kind::kVariable:
      return vars[expr.var_index];
    case Expr::Kind::kAdd:
      return tm.mk_term(Kind::BV_ADD, {child(0), child(1)});
    case Expr::Kind::kMul:
      return tm.mk_term(Kind::BV_MUL, {child(0), child(1)});
    case Expr::Kind::kAnd:
      return tm.mk_term(Kind::BV_AND, {child(0), child(1)});
    case Expr::Kind::kOr:
      return tm.mk_term(Kind::BV_OR, {child(0), child(1)});
    case Expr::Kind::kXor:
      return tm.mk_term(Kind::BV_XOR, {child(0), child(1)});
    case Expr::Kind::kNot:
      return tm.mk_term(Kind::BV_NOT, {child(0)});
    case Expr::Kind::kNeg:
      return tm.mk_term(Kind::BV_NEG, {child(0)});
    case Expr::Kind::kShr:
      if (expr.constant_val >= sort.bv_size()) {
        return constant(0);
      }
      return tm.mk_term(Kind::BV_SHR, {child(0), constant(expr.constant_val)});
  }
  return Term();  // unreachable
}

// Build the expression from CoB coefficients: sum over all subsets S of
// variables of coeffs[S] * AND(vars in S). Index i encodes subset S as a
// bitmask, so popcount(i)==0 is the constant, popcount(i)==1 is a single
// variable, and popcount(i)>=2 is an AND-product of multiple variables.
Term BuildOriginalFromCoeffs(bitwuzla::TermManager &tm, const std::vector<uint64_t> &coeffs,
                             const std::vector<Term> &vars, uint32_t num_vars, const bitwuzla::Sort &sort) {
  const uint64_t bw = sort.bv_size();
  auto constant = [&](uint64_t v) { return tm.mk_bv_value_uint64(sort, bw < 64 ? v & ((uint64_t{1} << bw) - 1) : v); };
  Term result = constant(coeffs[0]);

  const size_t kLen = 1ULL << num_vars;
  for (size_t i = 1; i < kLen; ++i) {
    if (coeffs[i] == 0) {
      continue;
    }

    // Build AND-product of all variables whose bits are set in i
    Term product;
    for (uint32_t v = 0; v < num_vars; ++v) {
      if ((i & (1ULL << v)) == 0u) {
        continue;
      }
      product = product.is_null() ? vars[v] : tm.mk_term(Kind::BV_AND, {product, vars[v]});
    }

    Term term = tm.mk_term(Kind::BV_MUL, {constant(coeffs[i]), product});
    result = tm.mk_term(Kind::BV_ADD, {result, term});
  }
  return result;
}

class Deadline : public bitwuzla::Terminator {
 public:
  explicit Deadline(uint32_t timeout_ms)
      : enabled_(timeout_ms != 0), end_(std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms)) {}
  bool terminate() override { return enabled_ && std::chrono::steady_clock::now() >= end_; }

 private:
  bool enabled_;
  std::chrono::steady_clock::time_point end_;
};

// Checks lhs != rhs (unsat => equivalent).
SmtVerifyResult CheckEqual(bitwuzla::TermManager &tm, const Term &lhs, const Term &rhs, const std::vector<Term> &vars,
                           const std::vector<std::string> &var_names, uint32_t timeout_ms) {
  SmtVerifyResult result;
  try {
    bitwuzla::Options options;
    options.set(bitwuzla::Option::PRODUCE_MODELS, true);
    Deadline deadline(timeout_ms);
    bitwuzla::Bitwuzla solver(tm, options);
    solver.configure_terminator(&deadline);
    solver.assert_formula(tm.mk_term(Kind::DISTINCT, {lhs, rhs}));

    const bitwuzla::Result status = solver.check_sat();
    if (status == bitwuzla::Result::UNSAT) {
      result.equivalent = true;
    } else if (status == bitwuzla::Result::SAT) {
      result.equivalent = false;
      for (size_t v = 0; v < vars.size(); ++v) {
        result.counterexample += var_names[v] + " = #x" + solver.get_value(vars[v]).value<std::string>(16) + "\n";
      }
    } else {
      result.equivalent = false;
      result.timed_out = true;
      result.counterexample = "Bitwuzla returned unknown (possible timeout)";
    }
  } catch (const bitwuzla::Exception &e) {
    result.equivalent = false;
    result.counterexample = std::string("Bitwuzla exception: ") + e.msg();
  }
  return result;
}

std::vector<Term> MakeVars(bitwuzla::TermManager &tm, const std::vector<std::string> &var_names, size_t count,
                           const bitwuzla::Sort &sort) {
  std::vector<Term> vars;
  vars.reserve(count);
  for (size_t v = 0; v < count; ++v) {
    vars.push_back(tm.mk_const(sort, var_names[v]));
  }
  return vars;
}

}  // namespace

SmtVerifyResult SmtVerify(const std::vector<uint64_t> &cob_coeffs, const Expr &simplified,
                          const std::vector<std::string> &var_names, uint32_t num_vars, uint32_t bitwidth,
                          uint32_t timeout_ms) {
  try {
    bitwuzla::TermManager tm;
    const bitwuzla::Sort sort = tm.mk_bv_sort(bitwidth);
    const std::vector<Term> vars = MakeVars(tm, var_names, num_vars, sort);
    Term original = BuildOriginalFromCoeffs(tm, cob_coeffs, vars, num_vars, sort);
    Term simpl = BuildTerm(tm, simplified, vars, sort);
    return CheckEqual(tm, original, simpl, vars, var_names, timeout_ms);
  } catch (const bitwuzla::Exception &e) {
    SmtVerifyResult result;
    result.equivalent = false;
    result.counterexample = std::string("Bitwuzla exception: ") + e.msg();
    return result;
  }
}

SmtVerifyResult SmtVerifyExprs(const Expr &original, const Expr &simplified, const std::vector<std::string> &var_names,
                               uint32_t bitwidth, uint32_t timeout_ms) {
  try {
    bitwuzla::TermManager tm;
    const bitwuzla::Sort sort = tm.mk_bv_sort(bitwidth);
    const std::vector<Term> vars = MakeVars(tm, var_names, var_names.size(), sort);
    Term lhs = BuildTerm(tm, original, vars, sort);
    Term rhs = BuildTerm(tm, simplified, vars, sort);
    return CheckEqual(tm, lhs, rhs, vars, var_names, timeout_ms);
  } catch (const bitwuzla::Exception &e) {
    SmtVerifyResult result;
    result.equivalent = false;
    result.counterexample = std::string("Bitwuzla exception: ") + e.msg();
    return result;
  }
}

}  // namespace cobra
