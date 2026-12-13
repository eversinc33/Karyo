#pragma once

#include <bitwuzla/cpp/bitwuzla.h>

#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace karyo::smt {

using Exception = bitwuzla::Exception;
using Kind = bitwuzla::Kind;
using Result = bitwuzla::Result;

class Context;

/// A Bitwuzla term together with the context that built it. `==` and `!=` build equality
/// terms; use `same` to ask whether two expressions are the identical term.
class Expr {
 public:
  Expr() = default;
  Expr(Context& ctx, bitwuzla::Term term) : ctx_(&ctx), term_(std::move(term)) {}

  Context& ctx() const { return *ctx_; }
  const bitwuzla::Term& term() const { return term_; }

  unsigned bw() const { return static_cast<unsigned>(term_.sort().bv_size()); }
  bool is_true() const { return term_.is_true(); }
  bool is_false() const { return term_.is_false(); }
  bool has_operands() const { return term_.num_children() > 0; }

  /// The value of a bitvector constant that fits in 64 bits.
  std::optional<uint64_t> as_u64() const;

  Expr extract(unsigned hi, unsigned lo) const;

  /// Rewrites the term without solving. Results are cached per context.
  Expr simplify() const;

 private:
  Context* ctx_ = nullptr;
  bitwuzla::Term term_;
};

/// Whether a `Solver` instance needs Bitwuzla model generation enabled.
enum class ModelMode : uint8_t {
  Enabled,
  Disabled,
};

/// Owns the term manager. Symbols are identified by name and sort, so asking twice for the
/// same name and sort returns the same symbol.
class Context {
 public:
  Context() : rewriter_(tm_, options_unsat_) { options_model_.set(bitwuzla::Option::PRODUCE_MODELS, true); }
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  bitwuzla::TermManager& tm() { return tm_; }
  const bitwuzla::Options& options(ModelMode models = ModelMode::Enabled) const {
    return (models == ModelMode::Enabled) ? options_model_ : options_unsat_;
  }

  Expr bool_val(bool b) { return {*this, b ? tm_.mk_true() : tm_.mk_false()}; }

  /// A `bw`-bit constant holding the low `bw` bits of `v`.
  Expr bv_val(uint64_t v, unsigned bw) {
    if (bw < 64) v &= (uint64_t{1} << bw) - 1;
    return {*this, tm_.mk_bv_value_uint64(tm_.mk_bv_sort(bw), v)};
  }

  Expr bv_const(const std::string& name, unsigned bw) { return symbol(name, tm_.mk_bv_sort(bw)); }

  /// A symbolic array from `index_bits`-bit addresses to bytes.
  Expr byte_array_const(const std::string& name, unsigned index_bits) {
    return symbol(name, tm_.mk_array_sort(tm_.mk_bv_sort(index_bits), tm_.mk_bv_sort(8)));
  }

  /// Applies the uninterpreted function `name` to bitvector arguments. `name` must encode the
  /// argument and result widths.
  Expr apply(const std::string& name, const std::vector<Expr>& args, unsigned result_bw) {
    std::vector<bitwuzla::Sort> domain;
    std::vector<bitwuzla::Term> terms(1);
    domain.reserve(args.size());
    terms.reserve(args.size() + 1);
    for (const Expr& a : args) {
      domain.push_back(a.term().sort());
      terms.push_back(a.term());
    }
    if (args.empty()) return symbol(name, tm_.mk_bv_sort(result_bw));
    terms[0] = symbol(name, tm_.mk_fun_sort(domain, tm_.mk_bv_sort(result_bw))).term();
    return {*this, tm_.mk_term(Kind::APPLY, terms)};
  }

  /// A fresh array equal to `body` at every address, where `body` is written in terms of the
  /// bound address `index`. The returned constraint defines the array and must be asserted.
  std::pair<Expr, Expr> define_byte_array(const std::string& name, const Expr& index, const Expr& body) {
    Expr arr{*this, tm_.mk_const(tm_.mk_array_sort(index.term().sort(), tm_.mk_bv_sort(8)), name)};
    bitwuzla::Term at = tm_.mk_term(Kind::ARRAY_SELECT, {arr.term(), index.term()});
    bitwuzla::Term def = tm_.mk_term(Kind::FORALL, {index.term(), tm_.mk_term(Kind::EQUAL, {at, body.term()})});
    return {arr, Expr{*this, def}};
  }

  /// A variable to be bound by `define_byte_array`.
  Expr bound_bv(const std::string& name, unsigned bw) { return {*this, tm_.mk_var(tm_.mk_bv_sort(bw), name)}; }

  Expr mk(Kind kind, std::initializer_list<bitwuzla::Term> args, std::initializer_list<uint64_t> indices = {}) {
    return {*this, tm_.mk_term(kind, args, indices)};
  }

  Expr simplify(const Expr& e) { return {*this, rewriter_.simplify(e.term())}; }

 private:
  Expr symbol(const std::string& name, const bitwuzla::Sort& sort) {
    std::string key = name;
    key += '\x01';
    key += std::to_string(sort.id());
    auto [it, inserted] = symbols_.try_emplace(std::move(key));
    if (inserted) it->second = tm_.mk_const(sort, name);
    return {*this, it->second};
  }

  bitwuzla::TermManager tm_;
  bitwuzla::Options options_unsat_;
  bitwuzla::Options options_model_;
  bitwuzla::Bitwuzla rewriter_;
  std::unordered_map<std::string, bitwuzla::Term> symbols_;
};

inline std::optional<uint64_t> Expr::as_u64() const {
  if (!term_.is_value() || !term_.sort().is_bv()) return std::nullopt;
  const std::string bits = term_.value<std::string>(2);
  uint64_t v = 0;
  for (size_t i = 0; i < bits.size(); ++i) {
    if (i + 64 < bits.size()) {
      if (bits[i] != '0') return std::nullopt;
      continue;
    }
    v = (v << 1) | static_cast<uint64_t>(bits[i] - '0');
  }
  return v;
}

inline Expr Expr::extract(unsigned hi, unsigned lo) const {
  return ctx_->mk(Kind::BV_EXTRACT, {term_}, {hi, lo});
}
inline Expr Expr::simplify() const {
  return ctx_->simplify(*this);
}

inline Expr binary(Kind kind, const Expr& a, const Expr& b) {
  return a.ctx().mk(kind, {a.term(), b.term()});
}

inline Expr operator+(const Expr& a, const Expr& b) {
  return binary(Kind::BV_ADD, a, b);
}
inline Expr operator-(const Expr& a, const Expr& b) {
  return binary(Kind::BV_SUB, a, b);
}
inline Expr operator*(const Expr& a, const Expr& b) {
  return binary(Kind::BV_MUL, a, b);
}
inline Expr operator&(const Expr& a, const Expr& b) {
  return binary(Kind::BV_AND, a, b);
}
inline Expr operator|(const Expr& a, const Expr& b) {
  return binary(Kind::BV_OR, a, b);
}
inline Expr operator^(const Expr& a, const Expr& b) {
  return binary(Kind::BV_XOR, a, b);
}
inline Expr operator==(const Expr& a, const Expr& b) {
  return binary(Kind::EQUAL, a, b);
}
inline Expr operator!=(const Expr& a, const Expr& b) {
  return binary(Kind::DISTINCT, a, b);
}
inline Expr operator&&(const Expr& a, const Expr& b) {
  return binary(Kind::AND, a, b);
}
inline Expr operator||(const Expr& a, const Expr& b) {
  return binary(Kind::OR, a, b);
}
inline Expr operator!(const Expr& a) {
  return a.ctx().mk(Kind::NOT, {a.term()});
}

inline Expr udiv(const Expr& a, const Expr& b) {
  return binary(Kind::BV_UDIV, a, b);
}
inline Expr sdiv(const Expr& a, const Expr& b) {
  return binary(Kind::BV_SDIV, a, b);
}
inline Expr urem(const Expr& a, const Expr& b) {
  return binary(Kind::BV_UREM, a, b);
}
inline Expr srem(const Expr& a, const Expr& b) {
  return binary(Kind::BV_SREM, a, b);
}
inline Expr shl(const Expr& a, const Expr& b) {
  return binary(Kind::BV_SHL, a, b);
}
inline Expr lshr(const Expr& a, const Expr& b) {
  return binary(Kind::BV_SHR, a, b);
}
inline Expr ashr(const Expr& a, const Expr& b) {
  return binary(Kind::BV_ASHR, a, b);
}
inline Expr ult(const Expr& a, const Expr& b) {
  return binary(Kind::BV_ULT, a, b);
}
inline Expr ule(const Expr& a, const Expr& b) {
  return binary(Kind::BV_ULE, a, b);
}
inline Expr ugt(const Expr& a, const Expr& b) {
  return binary(Kind::BV_UGT, a, b);
}
inline Expr uge(const Expr& a, const Expr& b) {
  return binary(Kind::BV_UGE, a, b);
}
inline Expr slt(const Expr& a, const Expr& b) {
  return binary(Kind::BV_SLT, a, b);
}
inline Expr sle(const Expr& a, const Expr& b) {
  return binary(Kind::BV_SLE, a, b);
}
inline Expr sgt(const Expr& a, const Expr& b) {
  return binary(Kind::BV_SGT, a, b);
}
inline Expr sge(const Expr& a, const Expr& b) {
  return binary(Kind::BV_SGE, a, b);
}

/// True when the exact result of the operation does not fit the operand width.
inline Expr uadd_overflows(const Expr& a, const Expr& b) {
  return binary(Kind::BV_UADD_OVERFLOW, a, b);
}
inline Expr sadd_overflows(const Expr& a, const Expr& b) {
  return binary(Kind::BV_SADD_OVERFLOW, a, b);
}
inline Expr usub_overflows(const Expr& a, const Expr& b) {
  return binary(Kind::BV_USUB_OVERFLOW, a, b);
}
inline Expr ssub_overflows(const Expr& a, const Expr& b) {
  return binary(Kind::BV_SSUB_OVERFLOW, a, b);
}
inline Expr umul_overflows(const Expr& a, const Expr& b) {
  return binary(Kind::BV_UMUL_OVERFLOW, a, b);
}
inline Expr smul_overflows(const Expr& a, const Expr& b) {
  return binary(Kind::BV_SMUL_OVERFLOW, a, b);
}

/// `hi` becomes the upper bits of the result.
inline Expr concat(const Expr& hi, const Expr& lo) {
  return binary(Kind::BV_CONCAT, hi, lo);
}
inline Expr zext(const Expr& a, unsigned extra_bits) {
  return a.ctx().mk(Kind::BV_ZERO_EXTEND, {a.term()}, {extra_bits});
}
inline Expr sext(const Expr& a, unsigned extra_bits) {
  return a.ctx().mk(Kind::BV_SIGN_EXTEND, {a.term()}, {extra_bits});
}
inline Expr ite(const Expr& c, const Expr& t, const Expr& f) {
  return c.ctx().mk(Kind::ITE, {c.term(), t.term(), f.term()});
}
inline Expr select(const Expr& arr, const Expr& index) {
  return binary(Kind::ARRAY_SELECT, arr, index);
}
inline Expr store(const Expr& arr, const Expr& index, const Expr& value) {
  return arr.ctx().mk(Kind::ARRAY_STORE, {arr.term(), index.term(), value.term()});
}

inline bool same(const Expr& a, const Expr& b) {
  return a.term() == b.term();
}

/// `e` with each key of `map` replaced by its value.
inline Expr substitute(const Expr& e, const std::unordered_map<bitwuzla::Term, bitwuzla::Term>& map) {
  return {e.ctx(), e.ctx().tm().substitute_term(e.term(), map)};
}

/// One Bitwuzla instance. A timeout bounds each `check` call; a check that runs out of time
/// returns `Result::UNKNOWN`.
class Solver : private bitwuzla::Terminator {
 public:
  explicit Solver(Context& ctx, uint32_t timeout_ms = 0, ModelMode models = ModelMode::Enabled)
      : ctx_(ctx),
        bitwuzla_(ctx.tm(), ctx.options(models)),
        timeout_ms_(timeout_ms),
        deadline_(std::chrono::steady_clock::time_point::max()) {
    bitwuzla_.configure_terminator(this);
  }
  Solver(const Solver&) = delete;
  Solver& operator=(const Solver&) = delete;

  void set_timeout(uint32_t timeout_ms) { timeout_ms_ = timeout_ms; }
  void add(const Expr& e) { bitwuzla_.assert_formula(e.term()); }
  void push() { bitwuzla_.push(1); }
  void pop() { bitwuzla_.pop(1); }

  Result check() {
    struct CheckGuard {
      bool& flag;
      ~CheckGuard() { flag = false; }
    };
    deadline_ = (timeout_ms_ != 0) ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms_))
                                   : std::chrono::steady_clock::time_point::max();
    in_check_ = true;
    CheckGuard guard{in_check_};
    return bitwuzla_.check_sat();
  }

  /// The value of `e` in the model of the last `check` that returned `Result::SAT`.
  Expr value(const Expr& e) { return {ctx_, bitwuzla_.get_value(e.term())}; }

 private:
  bool terminate() override { return in_check_ && timeout_ms_ != 0 && std::chrono::steady_clock::now() >= deadline_; }

  Context& ctx_;
  bitwuzla::Bitwuzla bitwuzla_;
  uint32_t timeout_ms_;
  std::chrono::steady_clock::time_point deadline_;
  bool in_check_ = false;
};

}  // namespace karyo::smt
