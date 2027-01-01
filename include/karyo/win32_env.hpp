#pragma once

#include <karyo/types.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace karyo {

constexpr uint32_t make_ntstatus(uint16_t hi, uint16_t lo) {
  return (static_cast<uint32_t>(hi) << 16) | static_cast<uint32_t>(lo);
}

namespace ntstatus {
inline constexpr uint32_t kGuardPageViolation = make_ntstatus(0x8000, 0x0001);
inline constexpr uint32_t kBreakpoint = make_ntstatus(0x8000, 0x0003);
inline constexpr uint32_t kSingleStep = make_ntstatus(0x8000, 0x0004);
inline constexpr uint32_t kAccessViolation = make_ntstatus(0xC000, 0x0005);
inline constexpr uint32_t kIllegalInstruction = make_ntstatus(0xC000, 0x001D);
inline constexpr uint32_t kArrayBoundsExceeded = make_ntstatus(0xC000, 0x008C);
inline constexpr uint32_t kIntegerDivideByZero = make_ntstatus(0xC000, 0x0094);
inline constexpr uint32_t kIntegerOverflow = make_ntstatus(0xC000, 0x0095);
inline constexpr uint32_t kStackBufferOverrun = make_ntstatus(0xC000, 0x0409);
}  // namespace ntstatus

/// Opt-in Windows user-mode Mini-OS configuration for `MicroEmulator` and `TtdSession`.
/// Enables dynamic virtual memory / heap allocation, `PEB.Ldr` + synthetic `kernel32`/`ntdll`
/// exports, `GetProcAddress`, TLS/FLS, LastError, anti-debug stubs, virtual stdio/files,
/// CRT memory/string/alloc shims, and SEH/VEH/guard-page exception dispatch.
struct Win32EnvConfig {
  std::string command_line = "target.exe";
  std::string module_name = "target.exe";
  std::vector<uint8_t> stdin_bytes;
  std::map<std::string, std::string> env_vars;
  /// Virtual read-only / writable files keyed by path (matched case-insensitively with normalized slashes).
  std::map<std::string, std::vector<uint8_t>> virtual_files;
  bool enable_seh_veh = true;
  uint32_t max_exceptions = 64;
  bool record_api_calls = true;
  size_t max_api_calls = 16384;
  uint64_t tick_base = 100000;
  uint32_t process_id = 0x1004;
  uint32_t thread_id = 0x1008;
  bool allow_dynamic_virtual_alloc = true;
  size_t max_dynamic_alloc_bytes = size_t{64} << 20;
};

struct Win32CallEvent {
  uint64_t step = 0;
  VA call_site_va = 0;
  VA api_va = 0;
  std::string dll;
  std::string name;
  std::vector<uint64_t> args;
  uint64_t ret_val = 0;
  bool handled = true;
};

struct Win32ExceptionEvent {
  uint64_t step = 0;
  uint32_t code = 0;
  VA exception_address = 0;
  VA fault_address = 0;
  /// 0 = read, 1 = write, 8 = execute (matches Windows ExceptionInformation[0]).
  uint32_t access_type = 0;
  VA handler_va = 0;
  bool handled = false;
  /// One of: "veh", "seh", "uef", "unhandled", "fastfail".
  std::string kind;
};

struct Win32DynamicRegion {
  VA va = 0;
  size_t size = 0;
  MemPerm perm = MemPerm::Read | MemPerm::Write;
  bool is_guard = false;
};

}  // namespace karyo
