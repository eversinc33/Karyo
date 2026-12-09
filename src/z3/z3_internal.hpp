#pragma once

#include <karyo/ir_semantics.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/z3_engine.hpp>

#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <z3++.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace llvm {
class CallInst;
class DataLayout;
class GEPOperator;
class LoadInst;
class PHINode;
}  // namespace llvm

namespace karyo::z3_detail {

inline constexpr uint64_t kSymStateBase = 0x10000000ULL;   // KARYO-ALLOW: synthetic Z3 symbolic state buffer base
inline constexpr uint64_t kSymAllocaBase = 0x20000000ULL;  // KARYO-ALLOW: synthetic Z3 symbolic local alloca base
inline constexpr uint64_t kDefaultConcreteRetAddr = 0x0012FF00ULL;  // KARYO-ALLOW: default concrete return-address slot

const llvm::Function* find_primary_entry_func(const llvm::Module& mod);
const llvm::Function* find_main_func(const llvm::Module& mod);
std::pair<const llvm::Function*, const llvm::Function*> select_entry_pair(const llvm::Module& mod_a,
                                                                          const llvm::Module& mod_b,
                                                                          std::string* err_reason);
bool is_raw_state_func(const llvm::Function& F, Arch arch);
bool llvm_types_compatible(const llvm::Type* ta, const llvm::Type* tb);
std::vector<std::string> state_reg_names(Arch arch);

inline std::string resolve_unique_arg_key(const llvm::Argument* arg, unsigned i,
                                          const std::vector<std::string>* arg_keys,
                                          std::unordered_set<std::string>& used_keys) {
  std::string key;
  if (arg_keys && i < arg_keys->size()) {
    key = (*arg_keys)[i];
  } else {
    std::string cand = arg ? arg->getName().str() : std::string();
    if (!cand.empty() && !used_keys.contains(cand)) {
      key = std::move(cand);
    } else {
      std::string base = "arg_" + std::to_string(i);
      key = base;
      unsigned sfx = 0;
      while (used_keys.contains(key)) {
        key = base + "_" + std::to_string(sfx++);
      }
    }
  }
  used_keys.insert(key);
  return key;
}

inline bool is_overflow_intrinsic(llvm::Intrinsic::ID id) {
  switch (id) {
    case llvm::Intrinsic::uadd_with_overflow:
    case llvm::Intrinsic::sadd_with_overflow:
    case llvm::Intrinsic::usub_with_overflow:
    case llvm::Intrinsic::ssub_with_overflow:
    case llvm::Intrinsic::umul_with_overflow:
    case llvm::Intrinsic::smul_with_overflow:
      return true;
    default:
      return false;
  }
}

inline uint32_t remaining_budget_ms(std::chrono::steady_clock::time_point deadline) {
  const auto now = std::chrono::steady_clock::now();
  if (now >= deadline) return 0;
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
  return static_cast<uint32_t>(std::max<int64_t>(1, ms));
}

struct ConcreteRunResult {
  bool ok = false;
  bool trapped = false;
  uint64_t ret_val = 0;
  std::map<uint64_t, uint64_t> state_out;
  std::unordered_map<uint64_t, uint8_t> target_writes;
};

ConcreteRunResult eval_concrete_function(const llvm::Function& F, Arch arch,
                                         const std::map<std::string, uint64_t>& inputs, const OverlayMap* overlay,
                                         const std::vector<std::string>* arg_keys = nullptr, uint32_t max_steps = 2048,
                                         uint64_t ret_addr_va = kDefaultConcreteRetAddr);

struct SymFunctionResult {
  z3::expr ret_expr;
  z3::expr local_mem;
  z3::expr ram_mem;
  z3::expr frame_base;
  uint64_t frame_size = 0;
  bool has_as0_ptr_arg = false;
  z3::expr returned;
  z3::expr trapped;
  z3::expr truncated;
  z3::expr ub_triggered;
  bool sound = true;
  bool timed_out = false;
  std::string unsound_reason;
  std::map<size_t, z3::expr> state_out;
  // Per `@karyo.jump_indirect`: (call, insn_va, block_name, reachability_bool, target_bv)
  struct IndirectJumpSite {
    const llvm::CallInst* call = nullptr;
    VA insn_va = 0;
    std::string block_name;
    z3::expr reach;
    z3::expr target;
  };
  std::vector<IndirectJumpSite> indirect_jumps;

  explicit SymFunctionResult(z3::context& c)
      : ret_expr(c),
        local_mem(c),
        ram_mem(c),
        frame_base(c),
        returned(c.bool_val(false)),
        trapped(c.bool_val(false)),
        truncated(c.bool_val(false)),
        ub_triggered(c.bool_val(false)) {}
};

class Z3Translator {
 public:
  Z3Translator(z3::context& ctx, Arch arch, const OverlayMap* overlay)
      : ctx_(ctx),
        arch_(arch),
        ptr_bits_(arch_ptr_size(arch) * 8),
        ptr_bytes_(arch_ptr_size(arch)),
        overlay_(overlay),
        initial_ram_(ctx.constant("ram0", ctx.array_sort(ctx.bv_sort(ptr_bits_), ctx.bv_sort(8)))),
        initial_caller_as0_(ctx.constant("caller_as0", ctx.array_sort(ctx.bv_sort(ptr_bits_), ctx.bv_sort(8)))),
        ret_addr_ptr_(ctx.bv_const("ret_addr_ptr", ptr_bits_)) {
    // Create shared symbolic inputs for standard ABI and raw_state_abi
    for (const auto& rn : state_reg_names(arch)) {
      input_regs_.emplace(rn, ctx_.bv_const(rn.c_str(), ptr_bits_));
    }
  }

  const std::map<std::string, z3::expr>& input_regs() const { return input_regs_; }
  const std::map<std::string, z3::expr>& input_args() const { return input_args_; }

  void add_init_constraints(z3::solver& solver) const {
    for (const auto& [va, byte] : seeded_ram_bytes_) {
      solver.add(z3::select(initial_ram_, ctx_.bv_val(va, ptr_bits_)) == ctx_.bv_val(byte, 8));
    }
    for (const auto& c : init_constraints_) {
      solver.add(c);
    }
  }

  SymFunctionResult translate(const llvm::Function& F, uint32_t max_loop_iters = 4,
                              const std::vector<std::string>* arg_keys = nullptr,
                              std::optional<std::chrono::steady_clock::time_point> deadline = std::nullopt);

 private:
  void seed_const_overlay_range(VA va, size_t n);

  z3::context& ctx_;
  Arch arch_;
  uint32_t ptr_bits_;
  uint32_t ptr_bytes_;
  const OverlayMap* overlay_;
  z3::expr initial_ram_;
  z3::expr initial_caller_as0_;
  z3::expr ret_addr_ptr_;
  bool ret_addr_constrained_ = false;
  std::vector<z3::expr> init_constraints_;
  std::map<VA, uint8_t> seeded_ram_bytes_;
  std::map<std::string, z3::expr> input_regs_;
  std::map<std::string, z3::expr> input_args_;
  uint64_t next_undef_id_ = 0;
  uint64_t next_translation_id_ = 0;
};

/// Evaluates a scalar `GEPOperator` (`GetElementPtrInst` or `ConstantExpr` GEP) into a
/// `ptr_bits`-wide Z3 bitvector. Returns `std::nullopt` (and populates `err_out`) on vector
/// GEPs or invalid/unsupported aggregate indices.
std::optional<z3::expr> z3_eval_gep(const llvm::GEPOperator* gep, const llvm::DataLayout& dl, z3::context& ctx,
                                    uint32_t ptr_bits, const std::function<z3::expr(const llvm::Value*)>& eval_op,
                                    std::string* err_out = nullptr);

struct ConeSliceResult {
  z3::expr value;
  z3::expr reach;
  z3::expr ub;
  bool saw_poison = false;
  bool timed_out = false;

  explicit ConeSliceResult(z3::context& c) : value(c.bv_val(0, 1)), reach(c.bool_val(true)), ub(c.bool_val(false)) {}
};

/// Shared sound backwards Cone-of-Influence (CoI) builder used by both `find_opaque_predicates`
/// and `enumerate_indirect_targets`. Slices backwards from a target SSA value at `site_bb`
/// without unrolling unrelated loops, collecting proven-UB-free dominating `BranchInst`/`SwitchInst`
/// edge guards and inductively closed PHI constant-set invariants.
class ConeOfInfluenceBuilder {
 public:
  ConeOfInfluenceBuilder(z3::context& ctx, const llvm::Function& F, Arch arch, const llvm::DominatorTree& DT,
                         const ir::TargetWriteSummary& target_writes, const OverlayMap* overlay,
                         uint32_t max_loop_iters = 4);

  ConeSliceResult slice_value_at(const llvm::BasicBlock& site_bb, const llvm::Value* target_val,
                                 bool resolve_guarded_const_loads = false, uint32_t max_load_addrs = 32,
                                 std::optional<std::chrono::steady_clock::time_point> deadline = std::nullopt);

 private:
  z3::expr get_leaf_bv(const llvm::Value* v, unsigned bw);
  unsigned cone_type_bw(const llvm::Type* ty);
  bool deadline_expired() const;
  z3::expr eval_cone(const llvm::Value* v, int depth);
  std::optional<z3::expr> try_resolve_guarded_const_load(const llvm::LoadInst* li, unsigned v_bw, int depth);
  z3::expr collect_dominating_guards(const llvm::BasicBlock& site_bb);

  z3::context& ctx_;
  const llvm::Function& F_;
  Arch arch_;
  uint32_t ptr_bits_;
  const llvm::DominatorTree& DT_;
  const ir::TargetWriteSummary& target_writes_;
  const OverlayMap* overlay_;
  uint32_t max_loop_iters_;

  std::unordered_map<const llvm::Value*, z3::expr> sym_leaves_;
  uint32_t next_sym_id_ = 0;

  std::unordered_map<const llvm::Value*, z3::expr> cone_memo_;
  std::vector<z3::expr> phi_invariants_;
  std::unordered_set<const llvm::PHINode*> constrained_phis_;
  z3::expr active_reach_;
  z3::expr cone_ub_;
  bool track_ub_ = false;
  bool saw_poison_ = false;
  bool timed_out_ = false;
  bool cone_sub_undef_ = false;
  bool resolve_guarded_const_loads_ = false;
  uint32_t max_load_addrs_ = 32;
  uint32_t load_resolve_depth_ = 0;
  int cur_depth_ = 0;
  std::optional<std::chrono::steady_clock::time_point> deadline_;
};

z3::solver make_equiv_solver(z3::context& ctx, uint32_t timeout_ms);

}  // namespace karyo::z3_detail
