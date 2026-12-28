#include "smt_internal.hpp"

#include <karyo/finite_domain.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>
#include <karyo/smt_engine.hpp>
#include <karyo/smt_ir_eval.hpp>

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <karyo/smt.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace karyo {

using namespace smt_detail;

namespace {

/// One output that must agree: under `guard`, `a` (first function) against `b` (second).
struct Difference {
  smt::Expr guard;
  smt::Expr a;
  smt::Expr b;
  smt::Expr query() const { return guard && (a != b); }
};

}  // namespace

EquivResult SmtEngine::verify_equiv(const LiftedModule& mod_a, const LiftedModule& mod_b, const EquivOptions& opts) {
  EquivResult result;
  if (mod_a.arch() != mod_b.arch()) {
    result.status = EquivStatus::Unknown;
    result.reason = "Architecture mismatch between modules";
    return result;
  }

  std::string entry_err;
  auto [fa, fb] = select_entry_pair(mod_a.module(), mod_b.module(), &entry_err);
  if (!fa || !fb) {
    result.status = EquivStatus::Unknown;
    result.reason = entry_err.empty() ? "Missing function definition in module" : std::move(entry_err);
    return result;
  }

  const Arch arch = mod_a.arch();
  const uint32_t ptr_bits = arch_ptr_size(arch) * 8;
  const bool raw_a = is_raw_state_func(*fa, arch);
  const bool raw_b = is_raw_state_func(*fb, arch);
  if (raw_a != raw_b) {
    result.status = EquivStatus::Unknown;
    result.reason = "Function ABI mode mismatch between modules";
    return result;
  }
  if (fa->isVarArg() != fb->isVarArg()) {
    result.status = EquivStatus::Unknown;
    result.reason = "Variadic signature mismatch between functions";
    return result;
  }
  if (fa->getCallingConv() != fb->getCallingConv()) {
    result.status = EquivStatus::Unknown;
    result.reason = "Calling convention mismatch between functions";
    return result;
  }
  if (fa->arg_size() != fb->arg_size()) {
    result.status = EquivStatus::Unknown;
    result.reason = "Argument count mismatch between functions";
    return result;
  }
  for (unsigned i = 0; i < fa->arg_size(); ++i) {
    if (!llvm_types_compatible(fa->getArg(i)->getType(), fb->getArg(i)->getType())) {
      result.status = EquivStatus::Unknown;
      result.reason = "Argument type/width mismatch between functions";
      return result;
    }
  }
  if (!llvm_types_compatible(fa->getReturnType(), fb->getReturnType())) {
    result.status = EquivStatus::Unknown;
    result.reason = "Return types differ between functions";
    return result;
  }

  const bool raw_abi = raw_a;
  const auto rnames = state_reg_names(arch);
  std::unordered_set<std::string> reg_set(rnames.begin(), rnames.end());
  const uint32_t xmm_cnt = X86SimdLayout::max_vec_regs(arch);
  for (uint32_t xi = 0; xi < xmm_cnt; ++xi) {
    reg_set.insert("xmm" + std::to_string(xi));
  }
  std::vector<std::string> arg_keys;
  if (!raw_abi) {
    arg_keys.reserve(fa->arg_size());
    std::unordered_set<std::string> used_keys;
    for (unsigned i = 0; i < fa->arg_size(); ++i) {
      std::string na = fa->getArg(i)->getName().str();
      std::string nb = fb->getArg(i)->getName().str();
      std::string chosen;
      if (reg_set.contains(na) && (nb == na || !reg_set.contains(nb)) && !used_keys.contains(na)) {
        chosen = na;
      } else if (reg_set.contains(nb) && !reg_set.contains(na) && !used_keys.contains(nb)) {
        chosen = nb;
      } else {
        chosen = "arg_" + std::to_string(i);
      }
      used_keys.insert(chosen);
      arg_keys.push_back(std::move(chosen));
    }
  }

  // Stage 1: Fast Concrete Fuzz-Then-Prove
  if (opts.fuzz_rounds > 0) {
    static constexpr std::array<uint64_t, 12> kEdgeVals = {
        0ULL,
        1ULL,
        2ULL,
        0xFFFFFFFFULL,          // KARYO-ALLOW: fuzz boundary bitpattern
        0x7FFFFFFFULL,          // KARYO-ALLOW: fuzz boundary bitpattern
        0x80000000ULL,          // KARYO-ALLOW: fuzz boundary bitpattern
        0xFFFFFFFFFFFFFFFFULL,  // KARYO-ALLOW: fuzz boundary bitpattern
        0x7FFFFFFFFFFFFFFFULL,  // KARYO-ALLOW: fuzz boundary bitpattern
        0x8000000000000000ULL,  // KARYO-ALLOW: fuzz boundary bitpattern
        0x5555555555555555ULL,  // KARYO-ALLOW: fuzz boundary bitpattern
        0xAAAAAAAAAAAAAAAAULL,  // KARYO-ALLOW: fuzz boundary bitpattern
        42ULL,
    };
    std::mt19937_64 rng(0xC0FFEE123456789ULL);  // KARYO-ALLOW: deterministic fuzz RNG seed
    bool all_concrete_ran = true;
    uint32_t completed_rounds = 0;

    for (uint32_t r = 0; r < opts.fuzz_rounds; ++r) {
      std::map<std::string, uint64_t> vec;
      if (raw_abi) {
        for (size_t i = 0; i < rnames.size(); ++i) {
          uint64_t v = (r < kEdgeVals.size()) ? kEdgeVals[(r + i) % kEdgeVals.size()] : rng();
          if (arch == Arch::X86) v &= 0xFFFFFFFFULL;
          vec[rnames[i]] = v;
        }
        // Specifically exercise rdx == 0 and rcx == rdx on early rounds
        if (r == 1 && vec.contains("rdx")) {  // KARYO-ALLOW: named fuzz register key
          vec["rdx"] = 0;
        }
        if (r == 2 && vec.contains("rcx") && vec.contains("rdx")) {  // KARYO-ALLOW: named fuzz register keys
          vec["rdx"] = vec["rcx"];
        }
      } else {
        for (size_t i = 0; i < arg_keys.size(); ++i) {
          uint64_t v = (r < kEdgeVals.size()) ? kEdgeVals[(r + i) % kEdgeVals.size()] : rng();
          const llvm::Type* aty = fa->getArg(static_cast<unsigned>(i))->getType();
          if (auto bw = smt_fixed_type_bits(aty, ptr_bits); bw && *bw < 64) {
            v &= ((1ULL << *bw) - 1ULL);
          }
          vec[arg_keys[i]] = v;
        }
        if (r == 1 && arg_keys.size() >= 2) vec[arg_keys[1]] = 0;
        if (r == 2 && arg_keys.size() >= 2) {
          uint64_t v0 = vec[arg_keys[0]];
          const llvm::Type* aty1 = fa->getArg(1)->getType();
          if (auto bw1 = smt_fixed_type_bits(aty1, ptr_bits); bw1 && *bw1 < 64) {
            v0 &= ((1ULL << *bw1) - 1ULL);
          }
          vec[arg_keys[1]] = v0;
        }
      }

      const uint64_t ret_addr_va = smt_detail::kDefaultConcreteRetAddr + static_cast<uint64_t>(r % 256) * 0x1000ULL;
      auto ra = eval_concrete_function(*fa, arch, vec, opts.overlay, raw_abi ? nullptr : &arg_keys, 2048, ret_addr_va);
      auto rb = eval_concrete_function(*fb, arch, vec, opts.overlay, raw_abi ? nullptr : &arg_keys, 2048, ret_addr_va);
      if (!ra.ok || !rb.ok) {
        all_concrete_ran = false;
        break;
      }

      bool mismatch = (ra.trapped != rb.trapped);
      if (!mismatch && !ra.trapped) {
        mismatch = (ra.ret_val != rb.ret_val) || (ra.state_out != rb.state_out);
        if (!mismatch && ra.target_writes != rb.target_writes) {
          bool inconclusive = false;
          auto check_addr = [&](uint64_t addr) {
            std::optional<uint8_t> ba;
            if (auto it = ra.target_writes.find(addr); it != ra.target_writes.end()) {
              ba = it->second;
            } else if (opts.overlay) {
              ba = opts.overlay->read_byte(addr);
            }
            std::optional<uint8_t> bb;
            if (auto it = rb.target_writes.find(addr); it != rb.target_writes.end()) {
              bb = it->second;
            } else if (opts.overlay) {
              bb = opts.overlay->read_byte(addr);
            }
            if (!ba || !bb) {
              inconclusive = true;
            } else if (*ba != *bb) {
              mismatch = true;
            }
          };
          for (const auto& [addr, _] : ra.target_writes) {
            check_addr(addr);
            if (mismatch || inconclusive) break;
          }
          if (!mismatch && !inconclusive) {
            for (const auto& [addr, _] : rb.target_writes) {
              if (ra.target_writes.contains(addr)) continue;
              check_addr(addr);
              if (mismatch || inconclusive) break;
            }
          }
          if (inconclusive && !mismatch) {
            all_concrete_ran = false;
            break;
          }
        }
      }
      if (mismatch) {
        result.status = EquivStatus::CounterexampleFound;
        result.equivalent = false;
        result.fuzz_passed = false;
        result.counterexample = std::move(vec);
        result.reason = "Concrete fuzzing found output mismatch";
        return result;
      }
      ++completed_rounds;
    }
    result.fuzz_passed = all_concrete_ran && (completed_rounds > 0);
  }

  // Stage 2: Exact Bitwuzla Bitvector & Array Equivalence Proof
  try {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max<uint32_t>(1u, opts.timeout_ms));
    smt::Context ctx;
    SmtTranslator translator(ctx, arch, opts.overlay);

    SymFunctionResult sa = translator.translate(*fa, opts.max_loop_iters, raw_abi ? nullptr : &arg_keys, deadline);
    if (sa.timed_out) {
      result.status = EquivStatus::Unknown;
      result.equivalent = false;
      result.reason = "Bitwuzla translation timed out";
      return result;
    }
    SymFunctionResult sb = translator.translate(*fb, opts.max_loop_iters, raw_abi ? nullptr : &arg_keys, deadline);
    if (sb.timed_out) {
      result.status = EquivStatus::Unknown;
      result.equivalent = false;
      result.reason = "Bitwuzla translation timed out";
      return result;
    }

    if (!sa.sound || !sb.sound) {
      result.status = EquivStatus::Unknown;
      result.equivalent = false;
      std::string why = !sa.sound ? sa.unsound_reason : sb.unsound_reason;
      result.reason = why.empty() ? "Symbolic translation was unsound; cannot prove equivalence" : std::move(why);
      return result;
    }

    auto run_non_incremental = [&](const smt::Expr& query, smt::ModelMode models,
                                   std::optional<smt::Solver>& out_solver) -> smt::Result {
      uint32_t rem_ms = remaining_budget_ms(deadline);
      if (rem_ms == 0) return smt::Result::UNKNOWN;
      out_solver.emplace(ctx, rem_ms, models);
      translator.add_init_constraints(*out_solver);
      out_solver->add(query);
      return out_solver->check();
    };

    if (!sa.truncated.is_false() || !sb.truncated.is_false()) {
      std::optional<smt::Solver> trunc_solver;
      auto tres = run_non_incremental(sa.truncated || sb.truncated, smt::ModelMode::Disabled, trunc_solver);
      if (tres != smt::Result::UNSAT) {
        result.status = EquivStatus::Unknown;
        result.equivalent = false;
        result.reason = (remaining_budget_ms(deadline) == 0)
                            ? "Bitwuzla solver returned unknown / timed out"
                            : "Loop unrolling bound exceeded; cannot prove equivalence";
        return result;
      }
    }

    if (!sa.ub_triggered.is_false() || !sb.ub_triggered.is_false()) {
      std::optional<smt::Solver> ub_solver;
      auto ub_res = run_non_incremental(sa.ub_triggered || sb.ub_triggered, smt::ModelMode::Disabled, ub_solver);
      if (ub_res != smt::Result::UNSAT) {
        result.status = EquivStatus::Unknown;
        result.equivalent = false;
        result.reason = (remaining_budget_ms(deadline) == 0)
                            ? "Bitwuzla solver returned unknown / timed out"
                            : "Undefined behavior (division/remainder/shift/undef/unreachable) is reachable; cannot "
                              "prove equivalence";
        return result;
      }
    }

    if (!sa.indirect_jumps.empty() || !sb.indirect_jumps.empty()) {
      smt::Expr any_ind = ctx.bool_val(false);
      for (const auto& site : sa.indirect_jumps) {
        any_ind = any_ind || site.reach;
      }
      for (const auto& site : sb.indirect_jumps) {
        any_ind = any_ind || site.reach;
      }
      any_ind = any_ind.simplify();
      if (!any_ind.is_false()) {
        std::optional<smt::Solver> ind_solver;
        auto ind_res = run_non_incremental(any_ind, smt::ModelMode::Disabled, ind_solver);
        if (ind_res != smt::Result::UNSAT) {
          result.status = EquivStatus::Unknown;
          result.equivalent = false;
          result.reason = (remaining_budget_ms(deadline) == 0)
                              ? "Bitwuzla solver returned unknown / timed out"
                              : "Unresolved indirect jump is reachable; cannot prove equivalence";
          return result;
        }
      }
    }

    smt::Expr ret_a = sa.ret_expr;
    smt::Expr ret_b = sb.ret_expr;
    unsigned bwa = ret_a.bw();
    unsigned bwb = ret_b.bw();
    if (bwa < bwb) ret_a = smt::zext(ret_a, bwb - bwa);
    if (bwb < bwa) ret_b = smt::zext(ret_b, bwa - bwb);

    // One non-incremental solver per output, so each query gets full Bitwuzla preprocessing
    // and only touches the cone that feeds that output.
    const smt::Expr always = ctx.bool_val(true);
    std::vector<Difference> differences{
        {always, sa.trapped, sb.trapped}, {always, sa.returned, sb.returned}, {sa.returned, ret_a, ret_b}};
    if (raw_abi) {
      for (const auto& [slot_idx, expr_a] : sa.state_out) {
        if (sb.state_out.contains(slot_idx)) {
          const smt::Expr& expr_b = sb.state_out.at(slot_idx);
          if (!smt::same(expr_a, expr_b)) differences.push_back({sa.returned, expr_a, expr_b});
        }
      }
    }
    if (!smt::same(sa.ram_mem, sb.ram_mem)) {
      differences.push_back({sa.returned, sa.ram_mem, sb.ram_mem});
    }
    if ((sa.has_as0_ptr_arg || sb.has_as0_ptr_arg) && !smt::same(sa.local_mem, sb.local_mem)) {
      smt::Expr probe = ctx.bv_const("__as0_probe", ptr_bits);
      smt::Expr probe_in_caller = ctx.bool_val(true);
      if (sa.frame_size > 0) {
        probe_in_caller = probe_in_caller && (smt::ult(probe, sa.frame_base) ||
                                              smt::uge(probe, sa.frame_base + ctx.bv_val(sa.frame_size, ptr_bits)));
      }
      if (sb.frame_size > 0) {
        probe_in_caller = probe_in_caller && (smt::ult(probe, sb.frame_base) ||
                                              smt::uge(probe, sb.frame_base + ctx.bv_val(sb.frame_size, ptr_bits)));
      }
      if (raw_abi) {
        const uint64_t state_sz = static_cast<uint64_t>(rnames.size()) * arch_ptr_size(arch);
        probe_in_caller =
            probe_in_caller && (smt::ult(probe, ctx.bv_val(smt_detail::kSymStateBase, ptr_bits)) ||
                                smt::uge(probe, ctx.bv_val(smt_detail::kSymStateBase + state_sz, ptr_bits)));
      }
      differences.push_back(
          {sa.returned && probe_in_caller, smt::select(sa.local_mem, probe), smt::select(sb.local_mem, probe)});
    }

    result.status = EquivStatus::Proven;
    result.equivalent = true;
    result.reason = "Proven bit-exact equivalent across all inputs by Bitwuzla";
    for (const Difference& d : differences) {
      if (smt::same(d.a, d.b)) continue;
      smt::Expr q = d.query().simplify();
      if (q.is_false()) continue;
      std::optional<smt::Solver> diff_solver;
      const smt::Result answer = run_non_incremental(q, smt::ModelMode::Enabled, diff_solver);
      if (answer == smt::Result::UNSAT) continue;
      result.equivalent = false;
      if (answer == smt::Result::SAT) {
        result.status = EquivStatus::CounterexampleFound;
        const auto& sym_inputs = raw_abi ? translator.input_regs() : translator.input_args();
        for (const auto& [nm, sym_v] : sym_inputs) {
          if (sym_v.bw() == 128) {
            if (const std::optional<uint64_t> lo = diff_solver->value(sym_v.extract(63, 0)).as_u64()) {
              result.counterexample[nm] = *lo;
            }
            if (const std::optional<uint64_t> hi = diff_solver->value(sym_v.extract(127, 64)).as_u64()) {
              result.counterexample[nm + "_hi"] = *hi;
            }
          } else if (const std::optional<uint64_t> cval = diff_solver->value(sym_v).as_u64()) {
            result.counterexample[nm] = *cval;
          }
        }
        result.reason = "Bitwuzla found concrete counterexample";
      } else {
        result.status = EquivStatus::Unknown;
        result.reason = "Bitwuzla solver returned unknown / timed out";
      }
      break;
    }
  } catch (const smt::Exception& e) {
    result.status = EquivStatus::Unknown;
    result.equivalent = false;
    result.reason = std::string("Bitwuzla exception: ") + e.msg();
  }

  return result;
}

}  // namespace karyo
