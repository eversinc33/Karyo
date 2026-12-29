#include <karyo/android_ir.hpp>
#include <karyo/llvm_passes.hpp>

#include "ir_inspection.hpp"

#include <llvm/ADT/SCCIterator.h>
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/CodeGen.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Target/TargetOptions.h>
#include <llvm/Transforms/Scalar/DCE.h>
#include <llvm/Transforms/Scalar/SCCP.h>
#include <llvm/Transforms/Scalar/SimplifyCFG.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/LowerSwitch.h>

#include <mutex>
#include <optional>
#include <stdexcept>

namespace karyo::android {
namespace {

bool pure_scalar(const llvm::Instruction& inst) {
  if (llvm::isa<llvm::BranchInst, llvm::ReturnInst>(inst)) return true;
  if (!inst.getType()->isIntegerTy()) return false;
  if (const auto* call = llvm::dyn_cast<llvm::IntrinsicInst>(&inst)) {
    using namespace llvm::Intrinsic;
    const auto id = call->getIntrinsicID();
    return !call->hasOperandBundles() &&
           (id == smin || id == smax || id == umin || id == umax || id == fshl || id == fshr || id == bswap ||
            id == bitreverse || id == ctpop || id == ctlz || id == cttz || id == llvm::Intrinsic::abs);
  }
  return (inst.isBinaryOp() && !inst.isIntDivRem()) ||
         llvm::isa<llvm::PHINode, llvm::SelectInst, llvm::ICmpInst, llvm::ZExtInst, llvm::SExtInst, llvm::TruncInst>(
             inst);
}

const llvm::Function& validate(const llvm::Module& mod) {
  std::string error;
  llvm::raw_string_ostream diagnostics(error);
  if (llvm::verifyModule(mod, &diagnostics)) throw std::invalid_argument("Invalid Android IR: " + diagnostics.str());
  const auto& triple = mod.getTargetTriple();
  unsigned bits = 0;
  if (triple == "aarch64-linux-android") {
    bits = 64;
  } else if (triple == "armv7-linux-androideabi" || triple == "thumbv7-linux-androideabi") {
    bits = 32;
  } else {
    throw std::invalid_argument("Expected an Android ARM projection triple");
  }
  if (!mod.global_empty() || !mod.alias_empty() || !mod.ifunc_empty() || !mod.getModuleInlineAsm().empty()) {
    throw std::invalid_argument("Unexpected global state in Android projection");
  }
  const unsigned max_args = bits == 64 ? 8u : 4u;
  const llvm::Function* fn = nullptr;
  for (const auto& function : mod) {
    if (function.isDeclaration() && function.isIntrinsic()) continue;
    if (fn || function.isDeclaration() || function.isVarArg() || function.arg_size() < 2 ||
        function.arg_size() > max_args || !function.getReturnType()->isIntegerTy(bits)) {
      throw std::invalid_argument("Expected a single Android integer projection with 2..4 or 2..8 register arguments");
    }
    for (const auto& arg : function.args()) {
      if (!arg.getType()->isIntegerTy(bits)) {
        throw std::invalid_argument("Expected Android integer projection arguments of the target width");
      }
    }
    fn = &function;
  }
  if (!fn || fn->size() > 1024 || fn->getInstructionCount() > 100000) {
    throw std::invalid_argument("Missing or oversized Android projection");
  }
  size_t reachable = 0;
  for (auto it = llvm::scc_begin(fn); !it.isAtEnd(); ++it) {
    if (it.hasCycle()) throw std::invalid_argument("Android projection must be acyclic");
    reachable += it->size();
  }
  if (reachable != fn->size()) throw std::invalid_argument("Unreachable Android projection block");
  for (const auto& block : *fn) {
    for (const auto& inst : block) {
      if (!pure_scalar(inst)) {
        throw std::invalid_argument("Unsupported Android projection instruction: " + std::string(inst.getOpcodeName()));
      }
      for (const auto& operand : inst.operands()) {
        const auto* v = operand.get();
        if (llvm::isa<llvm::BasicBlock>(v) || (llvm::isa<llvm::IntrinsicInst>(inst) && llvm::isa<llvm::Function>(v))) {
          continue;
        }
        if (!v->getType()->isIntegerTy() || v->getType()->getIntegerBitWidth() > 256 ||
            !llvm::isa<llvm::ConstantInt, llvm::Argument, llvm::Instruction>(v)) {
          throw std::invalid_argument("Expected defined integer operands in Android projection");
        }
      }
    }
  }
  return *fn;
}

void simplify(llvm::Module& mod) {
  // Only use target-independent transforms. No PE data layout, x86 flags or host code generation.
  passes::propagate_branch_conditions(mod);
  passes::simplify_mba(mod);
  llvm::LoopAnalysisManager loops;
  llvm::FunctionAnalysisManager functions;
  llvm::CGSCCAnalysisManager components;
  llvm::ModuleAnalysisManager modules;
  llvm::PassBuilder builder;
  builder.registerModuleAnalyses(modules);
  builder.registerCGSCCAnalyses(components);
  builder.registerFunctionAnalyses(functions);
  builder.registerLoopAnalyses(loops);
  builder.crossRegisterProxies(loops, functions, components, modules);
  llvm::FunctionPassManager pipeline;
  pipeline.addPass(llvm::SCCPPass());
  pipeline.addPass(llvm::SimplifyCFGPass());
  // CFG cleanup can form switches. Keep the validated output in the scalar branch subset.
  pipeline.addPass(llvm::LowerSwitchPass());
  pipeline.addPass(llvm::DCEPass());
  for (auto& fn : mod) {
    if (!fn.isDeclaration()) pipeline.run(fn, functions);
  }
}

void init_android_targets_once() {
  static std::once_flag flag;
  std::call_once(flag, []() {
    LLVMInitializeAArch64TargetInfo();
    LLVMInitializeAArch64Target();
    LLVMInitializeAArch64TargetMC();
    LLVMInitializeAArch64AsmPrinter();
    LLVMInitializeARMTargetInfo();
    LLVMInitializeARMTarget();
    LLVMInitializeARMTargetMC();
    LLVMInitializeARMAsmPrinter();
  });
}

std::unique_ptr<llvm::Module> parse_and_validate(const std::string& llvm_ir, llvm::LLVMContext& context) {
  if (llvm_ir.size() > 16 * 1024 * 1024 || llvm_ir.find('\0') != std::string::npos) {
    throw std::invalid_argument("Invalid Android projection text or size");
  }
  llvm::SMDiagnostic diagnostic;
  auto mod = llvm::parseAssemblyString(llvm_ir, diagnostic, context);
  if (!mod) throw std::invalid_argument("Cannot parse Android IR: " + diagnostic.getMessage().str());
  validate(*mod);
  return mod;
}

}  // namespace

ProjectionReport analyze_projection(const std::string& llvm_ir) {
  llvm::LLVMContext context;
  auto mod = parse_and_validate(llvm_ir, context);
  const auto& fn = validate(*mod);
  ProjectionReport report;
  report.triple = mod->getTargetTriple();
  report.before = ir::module_metrics(*mod);
  report.blocks = ir::inspect_function(fn);
  report.dispatcher_candidates = passes::find_dispatchers(*mod);
  simplify(*mod);
  validate(*mod);
  report.after = ir::module_metrics(*mod);
  llvm::raw_string_ostream output(report.llvm_ir);
  mod->print(output, nullptr);
  return report;
}

std::vector<uint8_t> emit_object(const std::string& llvm_ir) {
  llvm::LLVMContext context;
  auto mod = parse_and_validate(llvm_ir, context);
  simplify(*mod);
  validate(*mod);
  init_android_targets_once();
  const std::string triple = mod->getTargetTriple();
  std::string error;
  const llvm::Target* target = llvm::TargetRegistry::lookupTarget(triple, error);
  if (!target) throw std::runtime_error("LLVM TargetRegistry lookup failed for " + triple + ": " + error);
  llvm::TargetOptions options;
  auto reloc = std::optional<llvm::Reloc::Model>(llvm::Reloc::PIC_);
  auto machine =
      std::unique_ptr<llvm::TargetMachine>(target->createTargetMachine(triple, "generic", "", options, reloc));
  if (!machine) throw std::runtime_error("Failed to create LLVM TargetMachine for " + triple);
  auto cloned = llvm::CloneModule(*mod);
  cloned->setDataLayout(machine->createDataLayout());
  cloned->setTargetTriple(triple);
  llvm::SmallVector<char, 0> buffer;
  llvm::raw_svector_ostream destination(buffer);
  llvm::legacy::PassManager passes;
  if (machine->addPassesToEmitFile(passes, destination, nullptr, llvm::CodeGenFileType::ObjectFile)) {
    throw std::runtime_error("LLVM TargetMachine cannot emit ELF ObjectFile for " + triple);
  }
  passes.run(*cloned);
  return std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(buffer.data()),
                              reinterpret_cast<const uint8_t*>(buffer.data() + buffer.size()));
}

}  // namespace karyo::android
