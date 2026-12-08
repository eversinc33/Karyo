#pragma once

#include <karyo/types.hpp>

#include <string>

namespace karyo::lifter_detail {

void init_llvm_x86_once();
std::string windows_triple(Arch arch);
std::string windows_datalayout(Arch arch);

}  // namespace karyo::lifter_detail
