#pragma once

#include <karyo/types.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace karyo {

struct DemangledCoffSymbol {
  std::string base_name;
  std::optional<uint32_t> stack_bytes;
  std::optional<uint32_t> vectorcall_arg_bytes;
  bool is_fastcall = false;
  bool is_vectorcall = false;
  bool had_imp_prefix = false;
};

/// Demangles a COFF symbol name according to Windows x86/x86-64 PE/COFF conventions.
DemangledCoffSymbol demangle_coff_symbol(std::string_view raw, Arch arch);

/// Parses a Karyo VA-encoded symbol (`__karyo_va_<hex>` or `sub_<hex>` with >= 4 hex digits).
std::optional<VA> parse_karyo_va_symbol(std::string_view raw, Arch arch);

/// Parses a Karyo IAT-encoded symbol (`__karyo_iat_<name>`), returning the target API name.
std::optional<std::string> parse_karyo_iat_symbol(std::string_view raw, Arch arch);

}  // namespace karyo
