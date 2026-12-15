#pragma once

#include <karyo/ir_semantics.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/smt_engine.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <karyo/smt.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <thread>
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

namespace karyo::smt_detail {

inline constexpr uint64_t kSymStateBase = 0x10000000ULL;   // KARYO-ALLOW: synthetic Bitwuzla symbolic state buffer base
inline constexpr uint64_t kSymAllocaBase = 0x20000000ULL;  // KARYO-ALLOW: synthetic Bitwuzla symbolic local alloca base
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

/// Concrete assignment mapping Bitwuzla symbolic constant IDs (`Term::id()`) to concrete values.
struct ConcreteTermEnv {
  std::unordered_map<uint64_t, llvm::APInt> bv_vals;
  std::unordered_map<uint64_t, bool> bool_vals;
};

/// Result value produced by concrete evaluation of a Bitwuzla Bool or BV term.
struct ConcreteTermVal {
  bool is_bool = false;
  bool bool_val = false;
  llvm::APInt bv_val = llvm::APInt::getZero(1);

  static ConcreteTermVal make_bool(bool b) {
    ConcreteTermVal v;
    v.is_bool = true;
    v.bool_val = b;
    return v;
  }

  static ConcreteTermVal make_bv(llvm::APInt ap) {
    ConcreteTermVal v;
    v.is_bool = false;
    v.bv_val = std::move(ap);
    return v;
  }
};

/// Per-environment memo table caching concrete evaluation results by `bitwuzla::Term::id()`.
struct ConcreteTermMemo {
  std::unordered_map<uint64_t, std::optional<ConcreteTermVal>> entries;
};

/// Collects all symbolic leaf constants (`t.is_const()`) reachable from `roots`.
/// Returns false if any term has an unsupported sort/kind or BV width > 128,
/// or if visited node count exceeds `max_nodes`.
bool collect_concrete_term_leaves(const std::vector<bitwuzla::Term>& roots, std::vector<bitwuzla::Term>& out_leaves,
                                  size_t max_nodes = 4096);

/// Generates `num_samples` deterministic concrete environments for `leaves` (including boundary
/// values 0, 1, -1, INT_MIN, INT_MAX plus SplitMix64 pseudo-random patterns).
std::vector<ConcreteTermEnv> make_concrete_term_samples(const std::vector<bitwuzla::Term>& leaves,
                                                        size_t num_samples = 24);

/// Evaluates a Bitwuzla BV or Bool `Term` under `env`, failing closed (`std::nullopt`) on
/// unsupported sorts/kinds, missing leaves, BV width > 128, or division/remainder by 0 / INT_MIN/-1.
/// When `memo` is non-null, results are cached by `Term::id()` for reuse across terms alive under `env`.
/// When `readonly_memo` is non-null, precomputed subterm values are consulted without mutating it.
std::optional<ConcreteTermVal> eval_concrete_term(const bitwuzla::Term& root, const ConcreteTermEnv& env,
                                                  ConcreteTermMemo* memo = nullptr,
                                                  const ConcreteTermMemo* readonly_memo = nullptr);

/// Evaluates a Bitwuzla Bool `Term` under `env`, returning `std::nullopt` if evaluation fails or
/// produces a non-Bool value.
std::optional<bool> eval_concrete_bool(const bitwuzla::Term& root, const ConcreteTermEnv& env,
                                       ConcreteTermMemo* memo = nullptr,
                                       const ConcreteTermMemo* readonly_memo = nullptr);

/// Materializes LLVM's lazy read-only caches (`DominatorTree` DFS numbers, `BasicBlock` instruction
/// ordering, and `DataLayout` struct layouts) on the main thread before concurrent read-only access.
void prepare_function_for_parallel_read(const llvm::Function& F, llvm::DominatorTree& DT);

/// Executes `worker` across up to 4 threads (including the calling thread) when `num_items >= 4`,
/// materializing read-only LLVM caches on the main thread first and joining all workers on exit.
template <typename WorkerFn>
void run_parallel_smt_workers(size_t num_items, const llvm::Function& F, llvm::DominatorTree& DT, WorkerFn&& worker) {
  const unsigned hw_threads = std::thread::hardware_concurrency();
  const size_t num_workers =
      (num_items >= 4 && hw_threads > 1) ? std::min<size_t>(num_items, std::min<unsigned>(4u, hw_threads)) : 1u;
  if (num_workers <= 1) {
    worker();
    return;
  }
  prepare_function_for_parallel_read(F, DT);
  struct ThreadJoinGuard {
    std::vector<std::thread>& threads;
    ~ThreadJoinGuard() {
      for (std::thread& th : threads) {
        if (th.joinable()) th.join();
      }
    }
  };
  std::vector<std::thread> threads;
  threads.reserve(num_workers - 1);
  ThreadJoinGuard join_guard{threads};
  for (size_t t = 1; t < num_workers; ++t) {
    threads.emplace_back(worker);
  }
  worker();
}

struct SymFunctionResult {
  smt::Expr ret_expr;
  smt::Expr local_mem;
  smt::Expr ram_mem;
  smt::Expr frame_base;
  uint64_t frame_size = 0;
  bool has_as0_ptr_arg = false;
  smt::Expr returned;
  smt::Expr trapped;
  smt::Expr truncated;
  smt::Expr ub_triggered;
  bool sound = true;
  bool timed_out = false;
  std::string unsound_reason;
  std::map<size_t, smt::Expr> state_out;
  // Per `@karyo.jump_indirect`: (call, insn_va, block_name, reachability_bool, target_bv)
  struct IndirectJumpSite {
    const llvm::CallInst* call = nullptr;
    VA insn_va = 0;
    std::string block_name;
    smt::Expr reach;
    smt::Expr target;
  };
  std::vector<IndirectJumpSite> indirect_jumps;

  explicit SymFunctionResult(smt::Context& c)
      : returned(c.bool_val(false)),
        trapped(c.bool_val(false)),
        truncated(c.bool_val(false)),
        ub_triggered(c.bool_val(false)) {}
};

class SmtTranslator {
 public:
  SmtTranslator(smt::Context& ctx, Arch arch, const OverlayMap* overlay)
      : ctx_(ctx),
        arch_(arch),
        ptr_bits_(arch_ptr_size(arch) * 8),
        ptr_bytes_(arch_ptr_size(arch)),
        overlay_(overlay),
        initial_ram_(ctx.byte_array_const("ram0", ptr_bits_)),
        initial_caller_as0_(ctx.byte_array_const("caller_as0", ptr_bits_)),
        ret_addr_ptr_(ctx.bv_const("ret_addr_ptr", ptr_bits_)) {
    // Create shared symbolic inputs for standard ABI and raw_state_abi
    for (const auto& rn : state_reg_names(arch)) {
      input_regs_.emplace(rn, ctx_.bv_const(rn, ptr_bits_));
    }
  }

  const std::map<std::string, smt::Expr>& input_regs() const { return input_regs_; }
  const std::map<std::string, smt::Expr>& input_args() const { return input_args_; }

  void add_init_constraints(smt::Solver& solver) const {
    for (const auto& [va, byte] : seeded_ram_bytes_) {
      solver.add(smt::select(initial_ram_, ctx_.bv_val(va, ptr_bits_)) == ctx_.bv_val(byte, 8));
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

  smt::Context& ctx_;
  Arch arch_;
  uint32_t ptr_bits_;
  uint32_t ptr_bytes_;
  const OverlayMap* overlay_;
  smt::Expr initial_ram_;
  smt::Expr initial_caller_as0_;
  smt::Expr ret_addr_ptr_;
  bool ret_addr_constrained_ = false;
  std::vector<smt::Expr> init_constraints_;
  std::map<VA, uint8_t> seeded_ram_bytes_;
  std::map<std::string, smt::Expr> input_regs_;
  std::map<std::string, smt::Expr> input_args_;
  uint64_t next_undef_id_ = 0;
  uint64_t next_translation_id_ = 0;
};

/// Evaluates a scalar `GEPOperator` (`GetElementPtrInst` or `ConstantExpr` GEP) into a
/// `ptr_bits`-wide Bitwuzla bitvector. Returns `std::nullopt` (and populates `err_out`) on vector
/// GEPs or invalid/unsupported aggregate indices.
std::optional<smt::Expr> smt_eval_gep(const llvm::GEPOperator* gep, const llvm::DataLayout& dl, smt::Context& ctx,
                                      uint32_t ptr_bits, const std::function<smt::Expr(const llvm::Value*)>& eval_op,
                                      std::string* err_out = nullptr);

struct ConeSliceResult {
  smt::Expr value;
  smt::Expr reach;
  smt::Expr ub;
  bool saw_poison = false;
  bool timed_out = false;
  bool hit_depth_limit = false;

  explicit ConeSliceResult(smt::Context& c) : value(c.bv_val(0, 1)), reach(c.bool_val(true)), ub(c.bool_val(false)) {}
};

struct AcyclicMergeRegion {
  const llvm::BasicBlock* idom_bb = nullptr;
  llvm::SmallVector<const llvm::BasicBlock*, 16> topo;
  llvm::SmallVector<std::pair<const llvm::BasicBlock*, const llvm::Value*>, 8> inc_edges;
  bool has_side_exit = false;
};

/// Collects a bounded (`<= 16` blocks, `<= 8` reachable incoming edges) acyclic `BranchInst`-only
/// single-entry DAG from `phi`'s immediate dominator to `phi`'s block, rejecting cycles through
/// `phi`'s block, backedges to `idom`, and internal loops.
std::optional<AcyclicMergeRegion> collect_acyclic_merge_region(const llvm::PHINode& phi, const llvm::DominatorTree& DT);

/// Returns true iff `phi` is CFG-acyclic (no incoming block is reachable from `phi`'s block within
/// 256 blocks), has `1..8` unique incoming values, and has no def-use cycle reaching `phi`.
bool is_cfg_acyclic_phi(const llvm::PHINode& phi, llvm::SmallVectorImpl<const llvm::Value*>* out_uniq_inc = nullptr);

/// Shared sound backwards Cone-of-Influence (CoI) builder used by `find_opaque_predicates`,
/// `find_branch_comparisons`, and `enumerate_indirect_targets`. Slices backwards from a target SSA
/// value at `site_bb` without unrolling unrelated loops, collecting proven-UB-free dominating
/// `BranchInst`/`SwitchInst` edge guards, exact path-conditioned acyclic merge-PHI expressions,
/// and inductively closed PHI constant-set invariants.
class ConeOfInfluenceBuilder {
 public:
  ConeOfInfluenceBuilder(smt::Context& ctx, const llvm::Function& F, Arch arch, const llvm::DominatorTree& DT,
                         const ir::TargetWriteSummary& target_writes, const OverlayMap* overlay,
                         uint32_t max_loop_iters = 4);

  ConeSliceResult slice_value_at(const llvm::BasicBlock& site_bb, const llvm::Value* target_val,
                                 bool resolve_guarded_const_loads = false, uint32_t max_load_addrs = 32,
                                 std::optional<std::chrono::steady_clock::time_point> deadline = std::nullopt);

  /// Returns the already-validated SMT term from the most recent `slice_value_at` call for `v`
  /// (or a `ConstantInt` bitvector). Never expands unvalidated subtrees or returns `undef`/poison.
  std::optional<smt::Expr> eval_in_slice(const llvm::Value* v);

 private:
  smt::Expr get_leaf_bv(const llvm::Value* v, unsigned bw);
  unsigned cone_type_bw(const llvm::Type* ty);
  bool deadline_expired() const;
  smt::Expr eval_cone(const llvm::Value* v, int depth);
  std::optional<smt::Expr> try_eval_acyclic_merge_phi(const llvm::PHINode* phi, unsigned v_bw, int depth,
                                                      bool& out_any_opaque);
  std::optional<smt::Expr> try_resolve_guarded_const_load(const llvm::LoadInst* li, unsigned v_bw, int depth);
  smt::Expr collect_dominating_guards(const llvm::BasicBlock& site_bb);

  smt::Context& ctx_;
  const llvm::Function& F_;
  Arch arch_;
  uint32_t ptr_bits_;
  const llvm::DominatorTree& DT_;
  const ir::TargetWriteSummary& target_writes_;
  const OverlayMap* overlay_;
  uint32_t max_loop_iters_;
  const llvm::BasicBlock* site_bb_ = nullptr;

  std::unordered_map<const llvm::Value*, smt::Expr> sym_leaves_;
  uint32_t next_sym_id_ = 0;

  struct ConeMemoEntry {
    smt::Expr value;
    smt::Expr ub;
    bool has_opaque_leaf = false;
  };
  std::unordered_map<const llvm::Value*, ConeMemoEntry> cone_memo_;
  std::vector<smt::Expr> phi_invariants_;
  std::unordered_set<const llvm::PHINode*> constrained_phis_;
  std::unordered_set<const llvm::PHINode*> in_progress_phis_;
  smt::Expr active_reach_;
  smt::Expr cone_ub_;
  bool track_ub_ = false;
  bool saw_poison_ = false;
  bool timed_out_ = false;
  bool hit_depth_limit_ = false;
  bool cone_sub_undef_ = false;
  bool cone_has_opaque_leaf_ = false;
  bool resolve_guarded_const_loads_ = false;
  uint32_t max_load_addrs_ = 32;
  uint32_t load_resolve_depth_ = 0;
  int cur_depth_ = 0;
  std::optional<std::chrono::steady_clock::time_point> deadline_;
};

}  // namespace karyo::smt_detail
