#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>
#if __has_include(<llvm/Plugins/PassPlugin.h>)
#include <llvm/Plugins/PassPlugin.h>
#else
#include <llvm/Passes/PassPlugin.h>
#endif

#include <cstdint>
#include <string>

namespace {

// Custom FunctionAnalysis verifying plugin analysis callbacks run before `registerFunctionAnalyses`.
struct KaryoTestXorCountAnalysis : llvm::AnalysisInfoMixin<KaryoTestXorCountAnalysis> {
  static llvm::AnalysisKey Key;
  struct Result {
    uint32_t count = 0;
  };

  Result run(llvm::Function& F, llvm::FunctionAnalysisManager&) {
    uint32_t count = 0;
    for (llvm::BasicBlock& BB : F) {
      for (llvm::Instruction& I : BB) {
        if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I); bo && bo->getOpcode() == llvm::Instruction::Xor) {
          ++count;
        }
      }
    }
    return Result{count};
  }
};

llvm::AnalysisKey KaryoTestXorCountAnalysis::Key;

// FunctionPass replacing `xor i64 %x, 4919` (`0x1337`) with `add i64 %x, 1`.
struct KaryoTestRewriteXorPass : llvm::PassInfoMixin<KaryoTestRewriteXorPass> {
  llvm::PreservedAnalyses run(llvm::Function& F, llvm::FunctionAnalysisManager& FAM) {
    const uint32_t xors = FAM.getResult<KaryoTestXorCountAnalysis>(F).count;
    if (xors == 0) return llvm::PreservedAnalyses::all();
    bool changed = false;
    for (llvm::BasicBlock& BB : F) {
      for (auto it = BB.begin(), end = BB.end(); it != end;) {
        llvm::Instruction& I = *it++;
        auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I);
        if (!bo || bo->getOpcode() != llvm::Instruction::Xor || !bo->getType()->isIntegerTy(64)) continue;
        auto* rhs = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
        if (!rhs || rhs->getZExtValue() != 0x1337ULL) continue;
        auto* add = llvm::BinaryOperator::CreateAdd(bo->getOperand(0), llvm::ConstantInt::get(bo->getType(), 1), "",
                                                    bo->getIterator());
        bo->replaceAllUsesWith(add);
        bo->eraseFromParent();
        changed = true;
      }
    }
    if (!changed) return llvm::PreservedAnalyses::all();
    llvm::PreservedAnalyses pa;
    pa.preserveSet<llvm::CFGAnalyses>();
    return pa;
  }
};

// Parameterized ModulePass stamping a string function attribute `"karyo.plugin_tag" = "<val>"`.
struct KaryoTestTagModulePass : llvm::PassInfoMixin<KaryoTestTagModulePass> {
  uint64_t val = 1;

  llvm::PreservedAnalyses run(llvm::Module& M, llvm::ModuleAnalysisManager&) {
    bool changed = false;
    const std::string tag = std::to_string(val);
    for (llvm::Function& F : M) {
      if (F.isDeclaration()) continue;
      F.addFnAttr("karyo.plugin_tag", tag);
      changed = true;
    }
    return changed ? llvm::PreservedAnalyses::none() : llvm::PreservedAnalyses::all();
  }
};

}  // namespace

extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "KaryoTestPassPlugin", "v1.0", [](llvm::PassBuilder& PB) {
            PB.registerAnalysisRegistrationCallback([](llvm::FunctionAnalysisManager& FAM) {
              FAM.registerPass([] { return KaryoTestXorCountAnalysis(); });
            });
            PB.registerPipelineParsingCallback([](llvm::StringRef Name, llvm::FunctionPassManager& FPM,
                                                  llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) {
              if (Name == "karyo-test-rewrite-xor") {
                FPM.addPass(KaryoTestRewriteXorPass());
                return true;
              }
              return false;
            });
            PB.registerPipelineParsingCallback([](llvm::StringRef Name, llvm::ModulePassManager& MPM,
                                                  llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) {
              if (Name == "karyo-test-tag-module") {
                MPM.addPass(KaryoTestTagModulePass{});
                return true;
              }
              if (Name.starts_with("karyo-test-tag-module<val=") && Name.ends_with(">")) {
                uint64_t v = 0;
                llvm::StringRef num = Name.slice(26, Name.size() - 1);
                if (!num.getAsInteger(10, v)) {
                  MPM.addPass(KaryoTestTagModulePass{{}, v});
                  return true;
                }
              }
              return false;
            });
          }};
}
