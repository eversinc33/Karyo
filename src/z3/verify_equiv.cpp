#include "z3_internal.hpp"

#include <karyo/finite_domain.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>
#include <karyo/z3_engine.hpp>
#include <karyo/z3_ir_eval.hpp>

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
#include <z3++.h>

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

using namespace z3_detail;

EquivResult Z3Engine::verify_equiv(const LiftedModule& mod_a, const LiftedModule& mod_b, const EquivOptions& opts) {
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
          if (auto bw = z3_fixed_type_bits(aty, ptr_bits); bw && *bw < 64) {
            v &= ((1ULL << *bw) - 1ULL);
          }
          vec[arg_keys[i]] = v;
        }
        if (r == 1 && arg_keys.size() >= 2) vec[arg_keys[1]] = 0;
        if (r == 2 && arg_keys.size() >= 2) {
          uint64_t v0 = vec[arg_keys[0]];
          const llvm::Type* aty1 = fa->getArg(1)->getType();
          if (auto bw1 = z3_fixed_type_bits(aty1, ptr_bits); bw1 && *bw1 < 64) {
            v0 &= ((1ULL << *bw1) - 1ULL);
          }
          vec[arg_keys[1]] = v0;
        }
      }

      const uint64_t ret_addr_va = z3_detail::kDefaultConcreteRetAddr + static_cast<uint64_t>(r % 256) * 0x1000ULL;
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

  // Stage 2: Exact Z3 Bitvector & Array Equivalence Proof
  try {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max<uint32_t>(1u, opts.timeout_ms));
    z3::context ctx;
    Z3Translator translator(ctx, arch, opts.overlay);

    SymFunctionResult sa = translator.translate(*fa, opts.max_loop_iters, raw_abi ? nullptr : &arg_keys, deadline);
    if (sa.timed_out) {
      result.status = EquivStatus::Unknown;
      result.equivalent = false;
      result.reason = "Z3 translation timed out";
      return result;
    }
    SymFunctionResult sb = translator.translate(*fb, opts.max_loop_iters, raw_abi ? nullptr : &arg_keys, deadline);
    if (sb.timed_out) {
      result.status = EquivStatus::Unknown;
      result.equivalent = false;
      result.reason = "Z3 translation timed out";
      return result;
    }

    if (!sa.sound || !sb.sound) {
      result.status = EquivStatus::Unknown;
      result.equivalent = false;
      std::string why = !sa.sound ? sa.unsound_reason : sb.unsound_reason;
      result.reason = why.empty() ? "Symbolic translation was unsound; cannot prove equivalence" : std::move(why);
      return result;
    }

    uint32_t rem_ms = remaining_budget_ms(deadline);
    if (rem_ms == 0) {
      result.status = EquivStatus::Unknown;
      result.equivalent = false;
      result.reason = "Z3 solver returned unknown / timed out";
      return result;
    }
    z3::solver solver = make_equiv_solver(ctx, rem_ms);
    translator.add_init_constraints(solver);

    auto refresh_solver_timeout = [&]() -> bool {
      uint32_t r = remaining_budget_ms(deadline);
      if (r == 0) return false;
      z3::params p(ctx);
      p.set("timeout", r);
      solver.set(p);
      return true;
    };

    if (!sa.truncated.is_false() || !sb.truncated.is_false()) {
      if (!refresh_solver_timeout()) {
        result.status = EquivStatus::Unknown;
        result.equivalent = false;
        result.reason = "Z3 solver returned unknown / timed out";
        return result;
      }
      solver.push();
      solver.add(sa.truncated || sb.truncated);
      auto tres = solver.check();
      solver.pop();
      if (tres != z3::unsat) {
        result.status = EquivStatus::Unknown;
        result.equivalent = false;
        result.reason = "Loop unrolling bound exceeded; cannot prove equivalence";
        return result;
      }
    }

    if (!sa.ub_triggered.is_false() || !sb.ub_triggered.is_false()) {
      if (!refresh_solver_timeout()) {
        result.status = EquivStatus::Unknown;
        result.equivalent = false;
        result.reason = "Z3 solver returned unknown / timed out";
        return result;
      }
      solver.push();
      solver.add(sa.ub_triggered || sb.ub_triggered);
      auto ub_res = solver.check();
      solver.pop();
      if (ub_res != z3::unsat) {
        result.status = EquivStatus::Unknown;
        result.equivalent = false;
        result.reason =
            "Undefined behavior (division/remainder/shift/unreachable) is reachable; cannot prove equivalence";
        return result;
      }
    }

    z3::expr ret_a = sa.ret_expr;
    z3::expr ret_b = sb.ret_expr;
    unsigned bwa = ret_a.get_sort().bv_size();
    unsigned bwb = ret_b.get_sort().bv_size();
    if (bwa < bwb) ret_a = z3::zext(ret_a, bwb - bwa);
    if (bwb < bwa) ret_b = z3::zext(ret_b, bwa - bwb);

    z3::expr diff_body = (ret_a != ret_b);
    if (!z3::eq(sa.ram_mem, sb.ram_mem)) {
      diff_body = diff_body || (sa.ram_mem != sb.ram_mem);
    }
    if ((sa.has_as0_ptr_arg || sb.has_as0_ptr_arg) && !z3::eq(sa.local_mem, sb.local_mem)) {
      z3::expr probe = ctx.bv_const("__as0_probe", ptr_bits);
      z3::expr probe_in_caller = ctx.bool_val(true);
      if (sa.frame_size > 0) {
        probe_in_caller = probe_in_caller && (z3::ult(probe, sa.frame_base) ||
                                              z3::uge(probe, sa.frame_base + ctx.bv_val(sa.frame_size, ptr_bits)));
      }
      if (sb.frame_size > 0) {
        probe_in_caller = probe_in_caller && (z3::ult(probe, sb.frame_base) ||
                                              z3::uge(probe, sb.frame_base + ctx.bv_val(sb.frame_size, ptr_bits)));
      }
      if (raw_abi) {
        const uint64_t state_sz = static_cast<uint64_t>(rnames.size()) * arch_ptr_size(arch);
        probe_in_caller =
            probe_in_caller && (z3::ult(probe, ctx.bv_val(z3_detail::kSymStateBase, ptr_bits)) ||
                                z3::uge(probe, ctx.bv_val(z3_detail::kSymStateBase + state_sz, ptr_bits)));
      }
      diff_body =
          diff_body || (probe_in_caller && (z3::select(sa.local_mem, probe) != z3::select(sb.local_mem, probe)));
    }
    z3::expr diff_cond = (sa.trapped != sb.trapped) || (sa.returned != sb.returned) || (sa.returned && diff_body);
    if (raw_abi) {
      for (const auto& [slot_idx, expr_a] : sa.state_out) {
        if (sb.state_out.contains(slot_idx)) {
          const z3::expr& expr_b = sb.state_out.at(slot_idx);
          if (!z3::eq(expr_a, expr_b)) {
            diff_cond = diff_cond || (sa.returned && (expr_a != expr_b));
          }
        }
      }
    }

    solver.add(diff_cond);

    if (!refresh_solver_timeout()) {
      result.status = EquivStatus::Unknown;
      result.equivalent = false;
      result.reason = "Z3 solver returned unknown / timed out";
      return result;
    }

    switch (solver.check()) {
      case z3::unsat:
        result.status = EquivStatus::Proven;
        result.equivalent = true;
        result.reason = "Proven bit-exact equivalent across all inputs by Z3";
        break;
      case z3::sat: {
        result.status = EquivStatus::CounterexampleFound;
        result.equivalent = false;
        z3::model mdl = solver.get_model();
        const auto& sym_inputs = raw_abi ? translator.input_regs() : translator.input_args();
        for (const auto& [nm, sym_v] : sym_inputs) {
          z3::expr mv = mdl.eval(sym_v, /*model_completion=*/true);
          uint64_t cval = 0;
          if (mv.is_numeral_u64(cval)) {
            result.counterexample[nm] = cval;
          }
        }
        result.reason = "Z3 found concrete counterexample";
        break;
      }
      default:
        result.status = EquivStatus::Unknown;
        result.equivalent = false;
        result.reason = "Z3 solver returned unknown / timed out";
        break;
    }
  } catch (const z3::exception& e) {
    result.status = EquivStatus::Unknown;
    result.equivalent = false;
    result.reason = std::string("Z3 exception: ") + e.msg();
  }

  return result;
}

}  // namespace karyo
