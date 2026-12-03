#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace karyo {

struct Win32ApiSig {
  uint8_t num_args = 0;
  bool is_stdcall = true;
  bool is_noreturn = false;

  uint32_t x86_stdcall_pop_bytes() const { return is_stdcall ? static_cast<uint32_t>(num_args) * 4u : 0u; }
};

/// Looks up a Win32 API signature by name (tolerates optional `__imp_`, leading `_`, and `@N` decoration).
std::optional<Win32ApiSig> lookup_win32_api(std::string_view raw_name);

}  // namespace karyo
