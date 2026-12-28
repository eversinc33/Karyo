#pragma once

#include <karyo/llvm_lifter.hpp>

namespace llvm {
class Function;
}

namespace karyo::ir {

IRMetrics module_metrics(const llvm::Module& module);
std::vector<IRBasicBlockInfo> inspect_function(const llvm::Function& function);

}  // namespace karyo::ir
