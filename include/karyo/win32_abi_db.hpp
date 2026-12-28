#pragma once

#include <karyo/abi_spec.hpp>
#include <karyo/types.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace karyo {

struct Win32ApiTypedAbi {
  std::vector<AbiValKind> param_kinds;
  AbiValKind ret_kind = AbiValKind::Gpr;
};

struct Win32ApiSig {
  static constexpr uint8_t kUnknownArity = 0xFF;

  uint8_t num_args = 0;      // Exact parameter count, or `kUnknownArity` for variadic / stack-pop-only exports
  bool is_stdcall = true;    // True for x86 callee-cleanup `__stdcall`
  bool is_fastcall = false;  // True for x86 `__fastcall` (`ECX`/`EDX` + callee pops remaining stack bytes)
  bool is_noreturn = false;  // True for non-returning APIs (`ExitProcess`, `KeBugCheckEx`, `abort`, ...)
  bool is_variadic = false;  // True for variadic `cdecl` APIs (`DbgPrint`, `wsprintfA`, `printf`, ...)
  bool is_x64_only = false;  // True when parsed solely from x64 headers (x86 calling convention/stack bytes unknown)
  uint16_t stack_bytes = 0;  // Exact x86 callee-cleanup pop bytes (0 => `num_args * 4` for `is_stdcall`, 0 otherwise)

  bool has_known_arity() const { return !is_variadic && num_args != kUnknownArity; }

  uint32_t x86_stdcall_pop_bytes() const {
    if (is_x64_only) return 0u;
    if (is_fastcall) return static_cast<uint32_t>(stack_bytes);
    if (!is_stdcall) return 0u;
    if (stack_bytes > 0) return static_cast<uint32_t>(stack_bytes);
    return (num_args != kUnknownArity) ? static_cast<uint32_t>(num_args) * 4u : 0u;
  }
};

/// Looks up a Win32/WDK/NTDLL/CRT API signature by name via binary search over the generated
/// read-only table (tolerates optional `__imp_`, leading `_`/`@`, and `@N` decoration).
std::optional<Win32ApiSig> lookup_win32_api(std::string_view raw_name);

/// Returns typed parameter and return ABI kinds for Win32/CRT APIs with non-GPR register
/// signatures (e.g., x64 CRT math functions taking/returning `f32`/`f64` in `XMM0..3`).
/// Returns `std::nullopt` on `Arch::X86` for `cdecl` math functions (which use stack/x87)
/// or when all arguments and returns use standard GPR slots.
std::optional<Win32ApiTypedAbi> lookup_win32_api_typed_abi(Arch arch, std::string_view raw_name);

/// Returns exact known byte write extent for pointer argument `arg_idx` of a Win32/WDK/NTDLL API:
/// - `0`: argument is a scalar/handle or strictly read-only input buffer (never written by callee).
/// - `N > 0`: fixed-size output scalar/struct pointer of `N` bytes (e.g., `LPDWORD` = 4, `OVERLAPPED` = 32/20).
/// - `std::nullopt`: variable-size output buffer or unknown API (fail closed to caller policy).
std::optional<uint64_t> win32_api_arg_write_bytes(Arch arch, std::string_view raw_name, uint32_t arg_idx);

/// For variable-size output buffer arguments whose byte capacity is passed in another parameter
/// (e.g., `ReadFile(h, lpBuffer, nNumberOfBytesToRead, ...)` -> arg 1 gets length from arg 2),
/// returns the 0-based index of that byte-length argument, or `std::nullopt` if none applies.
std::optional<uint32_t> win32_api_arg_write_len_arg(std::string_view raw_name, uint32_t ptr_arg_idx);

/// Returns standard 32-bit Win32 callee stack-cleanup byte count for known `__stdcall`/`__fastcall`
/// decorations or Windows API names, or 0 for `cdecl` / unknown exports.
uint32_t win32_stdcall_pop_bytes(std::string_view api_name);

/// Number of entries compiled into the generated read-only Win32/WDK/NTDLL/CRT ABI table.
size_t win32_abi_db_size();

/// Classification of how much ABI information `win32_abi_db` (or x86 COFF `@N` decoration)
/// provides for an imported Windows API on a given target architecture.
enum class Win32ApiAbiStatus : uint8_t {
  Known = 0,           // Exact arity/variadic, or exact x86 callee-cleanup convention + stack bytes on x86
  X86CleanupOnly = 1,  // In win32_abi_db with x86 stdcall/fastcall cleanup bytes, but x64 arity is unknown
  ArityUnknown = 2,    // In win32_abi_db (e.g. cdecl), but exact parameter count is unknown
  NotFound = 3,        // Not in win32_abi_db (and no x86 @N decoration)
};

/// Single-source-of-truth classifier for whether an import's ABI is sufficiently known on `arch`.
Win32ApiAbiStatus classify_win32_api_abi(Arch arch, std::string_view raw_name);

/// Formats an actionable user diagnostic explaining that an imported API's ABI is missing or
/// incomplete in `win32_abi_db` and how to set it manually via `CallBoundarySpec` / `iat_callee_effects`.
std::string format_unknown_api_diagnostic(Arch arch, std::string_view dll, std::string_view name, VA synth_va,
                                          VA iat_va, Win32ApiAbiStatus status = Win32ApiAbiStatus::NotFound);

}  // namespace karyo
