#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace karyo {

struct Win32ApiSig {
  uint8_t num_args = 0;
  bool is_stdcall = true;
  bool is_noreturn = false;
  uint16_t stack_bytes = 0;  // Explicit stack pop override (e.g. 64-bit by-value params on x86); 0 => num_args * 4

  uint32_t x86_stdcall_pop_bytes() const {
    if (!is_stdcall) return 0u;
    return (stack_bytes > 0) ? static_cast<uint32_t>(stack_bytes) : static_cast<uint32_t>(num_args) * 4u;
  }
};

/// Looks up a Win32 API signature by name (tolerates optional `__imp_`, leading `_`, and `@N` decoration).
std::optional<Win32ApiSig> lookup_win32_api(std::string_view raw_name);

/// Returns standard 32-bit Win32 callee stack-cleanup byte count for known `__stdcall`/`__fastcall`
/// decorations or Windows API names, or 0 for `cdecl` / unknown exports.
uint32_t win32_stdcall_pop_bytes(std::string_view api_name);

}  // namespace karyo
