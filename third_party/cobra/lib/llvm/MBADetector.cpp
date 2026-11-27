#include "MBADetector.h"
#include "cobra/core/BitWidth.h"
#include "cobra/core/Expr.h"
#include "cobra/core/Simplifier.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Support/Casting.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <queue>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace cobra {

    namespace {

        bool IsMbaArithBitwiseOpcode(unsigned opcode, bool allow_lshr) {
            switch (opcode) {
                case llvm::Instruction::Add:
                case llvm::Instruction::Sub:
                case llvm::Instruction::Mul:
                case llvm::Instruction::And:
                case llvm::Instruction::Or:
                case llvm::Instruction::Xor:
                case llvm::Instruction::Shl:
                    return true;
                case llvm::Instruction::LShr:
                    return allow_lshr;
                default:
                    return false;
            }
        }

        bool IsTransparentExtForWidth(const llvm::Instruction *inst, uint32_t target_bw) {
            if (inst->getOpcode() != llvm::Instruction::ZExt
                && inst->getOpcode() != llvm::Instruction::SExt)
            {
                return false;
            }
            auto *src_ty = inst->getOperand(0)->getType();
            return src_ty->isIntegerTy() && src_ty->getIntegerBitWidth() >= target_bw;
        }

        // BFS from `start_val` following MBA operands at modular bitwidth `target_bw`.
        // Tracks per-node `(Value*, allow_lshr)`: once traversal crosses a `TruncInst` from a
        // wider integer (> target_bw), `allow_lshr` becomes false for that subtree because
        // right-shifts bring bits >= target_bw down into bits < target_bw.
        void CollectTree(
            llvm::Value *start_val, uint32_t target_bw, bool root_allow_lshr,
            llvm::SmallVector< llvm::Instruction *, 16 > &tree_insts,
            std::vector< llvm::Value * > &leaves,
            llvm::DenseMap< llvm::Value *, llvm::Value * > &phi_redirects,
            bool try_phi_transparency = true
        ) {
            llvm::DenseSet< llvm::Value * > visited;
            std::queue< std::pair< llvm::Value *, bool > > work;
            work.emplace(start_val, root_allow_lshr);

            auto add_leaf = [&](llvm::Value *lv) {
                if (!llvm::isa< llvm::ConstantInt >(lv)) {
                    if (std::find(leaves.begin(), leaves.end(), lv) == leaves.end()) {
                        leaves.push_back(lv);
                    }
                }
            };

            while (!work.empty()) {
                auto [v, cur_allow_lshr] = work.front();
                work.pop();
                if (!visited.insert(v).second) { continue; }

                auto *inst = llvm::dyn_cast< llvm::Instruction >(v);
                if (inst != nullptr && IsTransparentExtForWidth(inst, target_bw)) {
                    tree_insts.push_back(inst);
                    work.emplace(inst->getOperand(0), cur_allow_lshr);
                    continue;
                }
                if (inst != nullptr && inst->getOpcode() == llvm::Instruction::Trunc) {
                    auto *src_ty = inst->getOperand(0)->getType();
                    auto *dst_ty = inst->getType();
                    if (src_ty->isIntegerTy() && dst_ty->isIntegerTy()
                        && dst_ty->getIntegerBitWidth() >= target_bw
                        && src_ty->getIntegerBitWidth() <= 64)
                    {
                        tree_insts.push_back(inst);
                        work.emplace(inst->getOperand(0), /*allow_lshr=*/false);
                        continue;
                    }
                }

                if ((inst != nullptr)
                    && IsMbaArithBitwiseOpcode(inst->getOpcode(), cur_allow_lshr))
                {
                    if ((inst->getOpcode() == llvm::Instruction::LShr
                         || inst->getOpcode() == llvm::Instruction::Shl)
                        && !llvm::isa< llvm::ConstantInt >(inst->getOperand(1)))
                    {
                        add_leaf(v);
                        continue;
                    }

                    tree_insts.push_back(inst);
                    for (auto &op : inst->operands()) { work.emplace(op.get(), cur_allow_lshr); }
                } else if (auto *phi = llvm::dyn_cast< llvm::PHINode >(v)) {
                    // Loop header PHIs (any incoming block dominated by or inside a backedge
                    // where an incoming value isn't a pure diamond MBA) are validated by VerifyPhiArms;
                    // reject immediately if any incoming value is a ConstantInt while another isn't
                    // (standard loop induction pattern `phi [0, %entry], [%next, %loop]`).
                    bool all_mba    = phi->getNumIncomingValues() >= 2;
                    bool any_const  = false;
                    bool any_nconst = false;
                    for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
                        auto *inc = phi->getIncomingValue(i);
                        if (llvm::isa< llvm::ConstantInt >(inc)) {
                            any_const = true;
                            continue;
                        }
                        any_nconst     = true;
                        auto *inc_inst = llvm::dyn_cast< llvm::Instruction >(inc);
                        if ((inc_inst == nullptr)
                            || (!IsMbaArithBitwiseOpcode(inc_inst->getOpcode(), cur_allow_lshr)
                                && !IsTransparentExtForWidth(inc_inst, target_bw)))
                        {
                            all_mba = false;
                            break;
                        }
                    }
                    if (any_const && any_nconst) { all_mba = false; }

                    if (all_mba && try_phi_transparency) {
                        auto *chosen       = phi->getIncomingValue(0);
                        phi_redirects[phi] = chosen;
                        work.emplace(chosen, cur_allow_lshr);
                    } else {
                        add_leaf(v);
                    }
                } else {
                    add_leaf(v);
                }
            }
        }

        uint64_t EvaluateTree(
            llvm::Value *start_val,
            const llvm::DenseMap< llvm::Value *, uint64_t > &assignments, uint32_t bitwidth,
            const llvm::DenseMap< llvm::Value *, llvm::Value * > &phi_redirects
        ) {
            llvm::DenseMap< llvm::Value *, uint64_t > cache;
            uint64_t mask = Bitmask(bitwidth);

            std::function< uint64_t(llvm::Value *) > eval = [&](llvm::Value *v) -> uint64_t {
                auto it = cache.find(v);
                if (it != cache.end()) { return it->second; }

                auto ait = assignments.find(v);
                if (ait != assignments.end()) {
                    const uint64_t val = ait->second & mask;
                    cache[v]           = val;
                    return val;
                }

                if (auto *ci = llvm::dyn_cast< llvm::ConstantInt >(v)) {
                    const uint64_t val = ci->getZExtValue() & mask;
                    cache[v]           = val;
                    return val;
                }

                auto pit = phi_redirects.find(v);
                if (pit != phi_redirects.end()) {
                    const uint64_t val = eval(pit->second);
                    cache[v]           = val;
                    return val;
                }

                auto *inst = llvm::cast< llvm::Instruction >(v);

                if (inst->getOpcode() == llvm::Instruction::Trunc
                    || inst->getOpcode() == llvm::Instruction::ZExt
                    || inst->getOpcode() == llvm::Instruction::SExt)
                {
                    const uint64_t operand = eval(inst->getOperand(0));
                    cache[v]               = operand & mask;
                    return cache[v];
                }

                const uint64_t lhs = eval(inst->getOperand(0));
                const uint64_t rhs = eval(inst->getOperand(1));
                uint64_t result    = 0;

                switch (inst->getOpcode()) {
                    case llvm::Instruction::Add:
                        result = ModAdd(lhs, rhs, bitwidth);
                        break;
                    case llvm::Instruction::Sub:
                        result = ModSub(lhs, rhs, bitwidth);
                        break;
                    case llvm::Instruction::Mul:
                        result = ModMul(lhs, rhs, bitwidth);
                        break;
                    case llvm::Instruction::And:
                        result = (lhs & rhs) & mask;
                        break;
                    case llvm::Instruction::Or:
                        result = (lhs | rhs) & mask;
                        break;
                    case llvm::Instruction::Xor:
                        result = (lhs ^ rhs) & mask;
                        break;
                    case llvm::Instruction::LShr:
                        result = (rhs >= bitwidth) ? 0ULL : ((lhs >> rhs) & mask);
                        break;
                    case llvm::Instruction::Shl:
                        result = (rhs >= bitwidth) ? 0ULL : ((lhs << rhs) & mask);
                        break;
                    default:
                        result = 0;
                        break;
                }

                cache[v] = result;
                return result;
            };

            return eval(start_val);
        }

        std::unique_ptr< Expr > BuildExprFromIR(
            llvm::Value *v, const std::vector< llvm::Value * > &leaves,
            const llvm::DenseSet< llvm::Value * > &tree_set, uint32_t bitwidth, uint64_t mask,
            const llvm::DenseMap< llvm::Value *, llvm::Value * > &phi_redirects
        ) {
            auto pit = phi_redirects.find(v);
            if (pit != phi_redirects.end()) {
                return BuildExprFromIR(
                    pit->second, leaves, tree_set, bitwidth, mask, phi_redirects
                );
            }

            if (auto *ci = llvm::dyn_cast< llvm::ConstantInt >(v)) {
                return Expr::Constant(ci->getZExtValue() & mask);
            }

            auto leaf_it = std::find(leaves.begin(), leaves.end(), v);
            if (leaf_it != leaves.end()) {
                auto idx = static_cast< uint32_t >(leaf_it - leaves.begin());
                return Expr::Variable(idx);
            }

            auto *inst = llvm::dyn_cast< llvm::Instruction >(v);
            if (inst == nullptr || !tree_set.contains(inst)) { return nullptr; }

            if (inst->getOpcode() == llvm::Instruction::Trunc
                || inst->getOpcode() == llvm::Instruction::ZExt
                || inst->getOpcode() == llvm::Instruction::SExt)
            {
                return BuildExprFromIR(
                    inst->getOperand(0), leaves, tree_set, bitwidth, mask, phi_redirects
                );
            }

            if (inst->getOpcode() == llvm::Instruction::LShr) {
                auto *shift_amt = llvm::dyn_cast< llvm::ConstantInt >(inst->getOperand(1));
                if (shift_amt == nullptr) { return nullptr; }
                uint64_t sh = shift_amt->getZExtValue();
                if (sh >= bitwidth) { return Expr::Constant(0); }
                auto child = BuildExprFromIR(
                    inst->getOperand(0), leaves, tree_set, bitwidth, mask, phi_redirects
                );
                if (child == nullptr) { return nullptr; }
                return Expr::LogicalShr(std::move(child), sh);
            }

            if (inst->getOpcode() == llvm::Instruction::Shl) {
                auto *shift_amt = llvm::dyn_cast< llvm::ConstantInt >(inst->getOperand(1));
                if (shift_amt == nullptr) { return nullptr; }
                uint64_t sh = shift_amt->getZExtValue();
                if (sh >= bitwidth) { return Expr::Constant(0); }
                auto child = BuildExprFromIR(
                    inst->getOperand(0), leaves, tree_set, bitwidth, mask, phi_redirects
                );
                if (child == nullptr) { return nullptr; }
                uint64_t mul_val = (1ULL << sh) & mask;
                return Expr::Mul(std::move(child), Expr::Constant(mul_val));
            }

            auto lhs = BuildExprFromIR(
                inst->getOperand(0), leaves, tree_set, bitwidth, mask, phi_redirects
            );
            auto rhs = BuildExprFromIR(
                inst->getOperand(1), leaves, tree_set, bitwidth, mask, phi_redirects
            );
            if (lhs == nullptr || rhs == nullptr) { return nullptr; }

            switch (inst->getOpcode()) {
                case llvm::Instruction::Add:
                    return Expr::Add(std::move(lhs), std::move(rhs));
                case llvm::Instruction::Sub:
                    return Expr::Add(std::move(lhs), Expr::Negate(std::move(rhs)));
                case llvm::Instruction::Mul:
                    return Expr::Mul(std::move(lhs), std::move(rhs));
                case llvm::Instruction::And:
                    return Expr::BitwiseAnd(std::move(lhs), std::move(rhs));
                case llvm::Instruction::Or:
                    return Expr::BitwiseOr(std::move(lhs), std::move(rhs));
                case llvm::Instruction::Xor: {
                    if (auto *ci = llvm::dyn_cast< llvm::ConstantInt >(inst->getOperand(1))) {
                        if ((ci->getZExtValue() & mask) == mask) {
                            return Expr::BitwiseNot(std::move(lhs));
                        }
                    }
                    if (auto *ci = llvm::dyn_cast< llvm::ConstantInt >(inst->getOperand(0))) {
                        if ((ci->getZExtValue() & mask) == mask) {
                            return Expr::BitwiseNot(std::move(rhs));
                        }
                    }
                    return Expr::BitwiseXor(std::move(lhs), std::move(rhs));
                }
                default:
                    return nullptr;
            }
        }

        bool ArmDepsInLeafSet(
            llvm::Value *arm_root, uint32_t target_bw, bool allow_lshr,
            const llvm::DenseSet< llvm::Value * > &leaf_set,
            const llvm::DenseMap< llvm::Value *, llvm::Value * > &phi_redirects
        ) {
            llvm::DenseSet< llvm::Value * > visited;
            std::queue< std::pair< llvm::Value *, bool > > work;
            work.emplace(arm_root, allow_lshr);

            while (!work.empty()) {
                auto [v, cur_allow_lshr] = work.front();
                work.pop();
                if (!visited.insert(v).second) { continue; }

                if (llvm::isa< llvm::ConstantInt >(v)) { continue; }
                if (leaf_set.contains(v)) { continue; }
                // Reject cyclic loop PHIs referencing any redirected PHI
                if (phi_redirects.contains(v)) { return false; }

                auto *inst = llvm::dyn_cast< llvm::Instruction >(v);
                if (inst == nullptr) { return false; }
                if (IsTransparentExtForWidth(inst, target_bw)) {
                    work.emplace(inst->getOperand(0), cur_allow_lshr);
                    continue;
                }
                if (inst->getOpcode() == llvm::Instruction::Trunc) {
                    auto *src_ty = inst->getOperand(0)->getType();
                    auto *dst_ty = inst->getType();
                    if (src_ty->isIntegerTy() && dst_ty->isIntegerTy()
                        && dst_ty->getIntegerBitWidth() >= target_bw
                        && src_ty->getIntegerBitWidth() <= 64)
                    {
                        work.emplace(inst->getOperand(0), false);
                        continue;
                    }
                    return false;
                }
                if (!IsMbaArithBitwiseOpcode(inst->getOpcode(), cur_allow_lshr)) { return false; }

                if ((inst->getOpcode() == llvm::Instruction::LShr
                     || inst->getOpcode() == llvm::Instruction::Shl)
                    && !llvm::isa< llvm::ConstantInt >(inst->getOperand(1)))
                {
                    if (!leaf_set.contains(inst)) { return false; }
                    continue;
                }

                for (auto &op : inst->operands()) { work.emplace(op.get(), cur_allow_lshr); }
            }
            return true;
        }

        bool VerifyPhiArms(
            const llvm::DenseMap< llvm::Value *, llvm::Value * > &phi_redirects,
            const std::vector< llvm::Value * > &leaves, uint32_t bitwidth, bool allow_lshr
        ) {
            if (phi_redirects.empty()) { return true; }

            const uint64_t mask           = Bitmask(bitwidth);
            constexpr uint32_t kNumProbes = 8;

            llvm::DenseSet< llvm::Value * > leaf_set;
            for (auto *lv : leaves) { leaf_set.insert(lv); }

            std::mt19937_64 rng(0xC0B7A);

            for (const auto &[phi_val, chosen] : phi_redirects) {
                auto *phi = llvm::cast< llvm::PHINode >(phi_val);
                if (!ArmDepsInLeafSet(chosen, bitwidth, allow_lshr, leaf_set, phi_redirects)) {
                    return false;
                }

                for (uint32_t probe = 0; probe < kNumProbes; ++probe) {
                    llvm::DenseMap< llvm::Value *, uint64_t > assignments;
                    for (auto *leaf : leaves) { assignments[leaf] = rng() & mask; }

                    uint64_t chosen_val = EvaluateTree(chosen, assignments, bitwidth, phi_redirects);

                    for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
                        auto *inc = phi->getIncomingValue(i);
                        if (inc == chosen) { continue; }

                        if (!ArmDepsInLeafSet(inc, bitwidth, allow_lshr, leaf_set, phi_redirects)) {
                            return false;
                        }

                        uint64_t inc_val = EvaluateTree(inc, assignments, bitwidth, phi_redirects);
                        if (inc_val != chosen_val) { return false; }
                    }
                }
            }
            return true;
        }

    } // namespace

    std::vector< MBACandidate >
    DetectMbaCandidates(llvm::Function &f, uint32_t min_ast_size, uint32_t /*max_vars*/) {
        std::vector< MBACandidate > candidates;
        llvm::DenseSet< llvm::Instruction * > already_in_tree;

        for (auto *bb : post_order(&f)) {
            for (auto &inst : llvm::reverse(*bb)) {
                const bool is_trunc_root = (inst.getOpcode() == llvm::Instruction::Trunc);
                if (!is_trunc_root && !IsMbaArithBitwiseOpcode(inst.getOpcode(), /*allow_lshr=*/true)) {
                    continue;
                }
                if (already_in_tree.contains(&inst) != 0u) { continue; }

                if (!inst.getType()->isIntegerTy()) { continue; }
                const uint32_t bw = inst.getType()->getIntegerBitWidth();
                if (bw == 0 || bw > 64) { continue; }
                if (is_trunc_root) {
                    auto *src_ty = inst.getOperand(0)->getType();
                    if (!src_ty->isIntegerTy() || src_ty->getIntegerBitWidth() > 64) { continue; }
                }

                const bool allow_lshr   = !is_trunc_root;
                llvm::Value *start_expr = is_trunc_root ? inst.getOperand(0) : &inst;

                llvm::SmallVector< llvm::Instruction *, 16 > tree_insts;
                std::vector< llvm::Value * > leaves;
                llvm::DenseMap< llvm::Value *, llvm::Value * > phi_redirects;
                CollectTree(start_expr, bw, allow_lshr, tree_insts, leaves, phi_redirects);
                if (is_trunc_root) { tree_insts.push_back(&inst); }

                if (!phi_redirects.empty() && !VerifyPhiArms(phi_redirects, leaves, bw, allow_lshr)) {
                    tree_insts.clear();
                    leaves.clear();
                    phi_redirects.clear();
                    CollectTree(
                        start_expr, bw, allow_lshr, tree_insts, leaves, phi_redirects,
                        /*try_phi_transparency=*/false
                    );
                    if (is_trunc_root) { tree_insts.push_back(&inst); }
                }

                if (tree_insts.size() < min_ast_size) { continue; }
                constexpr uint32_t kPreElimCap = 16;
                if (leaves.empty() || leaves.size() > kPreElimCap) { continue; }

                const llvm::DenseSet< llvm::Value * > tree_set(
                    tree_insts.begin(), tree_insts.end()
                );

                const uint64_t mask = Bitmask(bw);
                auto expr = BuildExprFromIR(&inst, leaves, tree_set, bw, mask, phi_redirects);
                if (expr == nullptr) { continue; }

                for (auto *ti : tree_insts) { already_in_tree.insert(ti); }

                const auto num_vars  = static_cast< uint32_t >(leaves.size());
                const size_t sig_len = 1ULL << num_vars;
                std::vector< uint64_t > sig(sig_len);

                for (size_t i = 0; i < sig_len; ++i) {
                    llvm::DenseMap< llvm::Value *, uint64_t > assignments;
                    for (uint32_t v = 0; v < num_vars; ++v) {
                        assignments[leaves[v]] = (i >> v) & 1;
                    }
                    sig[i] = EvaluateTree(&inst, assignments, bw, phi_redirects);
                }

                std::vector< std::string > var_names;
                for (uint32_t v = 0; v < num_vars; ++v) {
                    var_names.push_back("v" + std::to_string(v));
                }

                Evaluator evaluator = [root_inst = &inst, leaf_vals = leaves, bitwidth = bw,
                                       redirects = phi_redirects](
                                          const std::vector< uint64_t > &vals
                                      ) -> uint64_t {
                    llvm::DenseMap< llvm::Value *, uint64_t > assignments;
                    for (size_t i = 0; i < leaf_vals.size(); ++i) {
                        assignments[leaf_vals[i]] = vals[i];
                    }
                    return EvaluateTree(root_inst, assignments, bitwidth, redirects);
                };

                candidates.push_back(
                    MBACandidate{ .root        = &inst,
                                  .leaf_values = std::move(leaves),
                                  .var_names   = std::move(var_names),
                                  .sig         = std::move(sig),
                                  .bitwidth    = bw,
                                  .expr        = std::move(expr),
                                  .evaluator   = std::move(evaluator) }
                );
            }
        }

        return candidates;
    }

} // namespace cobra
