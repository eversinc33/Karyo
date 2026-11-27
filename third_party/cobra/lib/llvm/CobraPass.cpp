#include "cobra/llvm/CobraPass.h"
#include "IRReconstructor.h"
#include "MBADetector.h"
#include "cobra/core/Classifier.h"
#include "cobra/core/Expr.h"
#include "cobra/core/ExprCost.h"
#include "cobra/core/ExprUtils.h"
#include "cobra/core/SignatureChecker.h"
#include "cobra/core/Simplifier.h"
#ifdef COBRA_HAS_Z3
    #include "cobra/verify/Z3Verifier.h"
#endif

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/Analysis.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/Compiler.h"
#if LLVM_VERSION_MAJOR >= 22
    #include "llvm/Plugins/PassPlugin.h"
#else
    #include "llvm/Passes/PassPlugin.h"
#endif

#include <cstdint>
#include <string>
#include <vector>

namespace cobra {

    uint32_t RunCobraOnFunction(
        llvm::Function &f, uint32_t max_vars, uint32_t min_ast_size, bool verify_z3
    ) {
        uint32_t simplified_count = 0;

        auto candidates = DetectMbaCandidates(f, min_ast_size, max_vars);

        for (auto &cand : candidates) {
            if (cand.expr == nullptr) { continue; }

            auto folded_orig = FoldConstantBitwise(CloneExpr(*cand.expr), cand.bitwidth);

            Options opts{ .bitwidth   = cand.bitwidth,
                          .max_vars   = max_vars,
                          .spot_check = true,
                          .evaluator  = cand.evaluator };

            auto result = Simplify(cand.sig, cand.var_names, folded_orig.get(), opts);
            if (!result.has_value()) { continue; }
            if (result.value().kind != SimplifyOutcome::Kind::kSimplified) { continue; }

            auto original_cost   = ComputeCost(*cand.expr);
            auto simplified_cost = ComputeCost(*result.value().expr);
            if (!IsBetter(simplified_cost.cost, original_cost.cost)) { continue; }

            // Build variable index map for aux var elimination.
            std::vector< uint32_t > var_map;
            const auto &real_vars = result.value().real_vars;
            if (real_vars.size() < cand.var_names.size()) {
                var_map = BuildVarSupport(cand.var_names, real_vars);
            }

            // Full-width random probe check (guards {0,1}-only CoB reconstructions)
            auto fw = FullWidthCheck(
                *cand.expr, static_cast< uint32_t >(cand.var_names.size()),
                *result.value().expr, var_map, cand.bitwidth
            );
            if (!fw.passed) { continue; }

#ifdef COBRA_HAS_Z3
            if (verify_z3) {
                auto z3_simpl = CloneExpr(*result.value().expr);
                if (!var_map.empty()) { RemapVarIndices(*z3_simpl, var_map); }
                auto z3r = Z3VerifyExprs(*cand.expr, *z3_simpl, cand.var_names, cand.bitwidth, 800);
                if (!z3r.equivalent) {
                    if (!z3r.timed_out) { continue; }
                    // Extended 256-probe boundary + random check when Z3 bit-blasting times out on wide bvmul
                    const uint64_t mask = (cand.bitwidth >= 64)
                                              ? UINT64_MAX
                                              : ((1ULL << cand.bitwidth) - 1ULL);
                    const uint64_t corners[] = {
                        0ULL, 1ULL, 2ULL, mask, mask >> 1, (mask >> 1) + 1ULL,
                        0x5555555555555555ULL & mask, 0xAAAAAAAAAAAAAAAAULL & mask
                    };
                    const auto nv = static_cast< uint32_t >(cand.var_names.size());
                    uint64_t seed = 0x9E3779B97F4A7C15ULL;
                    bool ext_ok   = true;
                    for (uint32_t t = 0; t < 256; ++t) {
                        std::vector< uint64_t > iv(nv);
                        for (uint32_t v = 0; v < nv; ++v) {
                            if (t < 64) {
                                iv[v] = corners[(t + v * 3) & 7];
                            } else {
                                seed ^= seed >> 12;
                                seed ^= seed << 25;
                                seed ^= seed >> 27;
                                iv[v] = (seed * 0x2545F4914F6CDD1DULL) & mask;
                            }
                        }
                        if (EvalExpr(*cand.expr, iv, cand.bitwidth)
                            != EvalExpr(*z3_simpl, iv, cand.bitwidth))
                        {
                            ext_ok = false;
                            break;
                        }
                    }
                    if (!ext_ok) { continue; }
                }
            }
#else
            (void)verify_z3;
#endif

            llvm::IRBuilder<> builder(cand.root);
            auto *new_val = ReconstructIr(*result.value().expr, cand, builder, var_map);
            if (new_val == nullptr) { continue; }

            cand.root->replaceAllUsesWith(new_val);
            ++simplified_count;
        }

        if (simplified_count > 0) {
            bool erased = true;
            while (erased) {
                erased = false;
                for (auto &bb : f) {
                    llvm::SmallVector< llvm::Instruction *, 16 > dead;
                    for (auto &inst : bb) {
                        if (inst.use_empty() && !inst.isTerminator() && !inst.mayHaveSideEffects()) {
                            dead.push_back(&inst);
                        }
                    }
                    for (auto *inst : dead) {
                        inst->eraseFromParent();
                        erased = true;
                    }
                }
            }
        }

        return simplified_count;
    }

    llvm::PreservedAnalyses
    CobraPass::run(llvm::Function &f, llvm::FunctionAnalysisManager & /*AM*/) {
        uint32_t n = RunCobraOnFunction(f, max_vars_, min_ast_size_, verify_z3_);
        return (n > 0) ? llvm::PreservedAnalyses::none() : llvm::PreservedAnalyses::all();
    }

} // namespace cobra
