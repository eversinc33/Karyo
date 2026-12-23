#pragma once

#include <karyo/finite_domain.hpp>
#include <karyo/ir_semantics.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace llvm {
class DataLayout;
class DominatorTree;
class Function;
class Instruction;
class LLVMContext;
class Value;
}  // namespace llvm

namespace karyo::passes::bcp_detail {

// Cone/domain/undef helpers defined in branch_cond_prop_cones.cpp.
bool is_bool01_val(llvm::Value* x, const llvm::DataLayout& dl);

llvm::DenseSet<const llvm::Value*> collect_strict_poison_deps(const llvm::Value* root);

bool can_replace_inst_with_undef_risk(const llvm::Instruction* orig, bool repl_guaranteed_not_undef,
                                      const llvm::DominatorTree& DT);

bool cone_has_nonconst_select(const std::vector<const llvm::Instruction*>& internal_insts);

bool is_cone_undef_exclusive(const llvm::Value* root, const llvm::Instruction* ctx_inst,
                             const std::vector<std::pair<const llvm::Value*, uint32_t>>& leaf_nodes,
                             const std::vector<const llvm::Value*>& leaf_keys,
                             const std::vector<const llvm::Instruction*>& internal_insts, const llvm::DominatorTree& DT,
                             const std::vector<std::pair<const llvm::Value*, uint32_t>>* pred_leaf_nodes = nullptr,
                             const llvm::Instruction* exclusive_root_user = nullptr);

// Sub-pass entry points defined in branch_cond_prop_cones.cpp.
uint32_t lower_select_tree_switches(llvm::Function& F, llvm::LLVMContext& ctx, const llvm::DominatorTree& DT);
uint32_t fold_narrow_domain_icmps(llvm::Function& F, llvm::LLVMContext& ctx, const llvm::DominatorTree& DT);
uint32_t simplify_boolean_cone_branches(llvm::Function& F, llvm::LLVMContext& ctx, const llvm::DominatorTree& DT,
                                        const llvm::DataLayout& dl);
uint32_t sink_pure_to_single_pred_succ(llvm::Function& F, const llvm::DominatorTree& DT);

// Equality/env/undef helpers defined in branch_cond_prop.cpp.
llvm::Value* try_simplify_under_env(llvm::Value* root, const llvm::DenseMap<llvm::Value*, llvm::APInt>& env,
                                    bool allow_poison = true);

llvm::Value* unwind_non_int_select_under_env(llvm::Value* op, const llvm::Instruction* ctx_inst,
                                             const llvm::DenseMap<llvm::Value*, llvm::APInt>& env,
                                             const llvm::DominatorTree& DT, bool allow_poison);

void extract_implied_equalities(llvm::Value* cond, bool want_true, const llvm::DataLayout& dl,
                                const std::function<void(llvm::Value*, const llvm::APInt&)>& bind_fn,
                                bool allow_compound);

bool is_term_cone_undef_safe(const llvm::Value* root, const llvm::Instruction* term,
                             const BooleanConeImplications& imps, const llvm::DominatorTree& DT);

bool is_undef_sound_for_cone(llvm::Value* target, llvm::Instruction* user_inst, unsigned user_op_idx,
                             const llvm::DenseMap<llvm::Value*, llvm::APInt>& eq_env, const llvm::DominatorTree& DT,
                             const llvm::DenseSet<const llvm::Value*>* known_noundef = nullptr,
                             ir::CfgReachabilityCache* cfg_reach = nullptr);

// Sub-pass entry points defined in branch_cond_prop_cfg.cpp.
uint32_t lower_dead_sink_stores(llvm::Function& F, const llvm::DataLayout& dl, llvm::DominatorTree& DT,
                                bool& out_cfg_changed);
uint32_t specialize_phi_loop_exits(llvm::Function& F, const llvm::DominatorTree& DT, const llvm::DataLayout& dl);
uint32_t thread_correlated_diamonds(llvm::Function& F, llvm::LLVMContext& ctx, llvm::DominatorTree& DT);
uint32_t thread_preheader_branches(llvm::Function& F, llvm::LLVMContext& ctx, llvm::DominatorTree& DT);

}  // namespace karyo::passes::bcp_detail
