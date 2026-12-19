#include <karyo/coff_symbols.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/win32_abi_db.hpp>

#include <algorithm>
#include <iterator>
#include <sstream>
#include <string>

namespace karyo {

namespace {

#include "win32_abi_db_table.inc"
static_assert(sizeof(kWin32ApiNames) == kWin32ApiNamesSize + 1);

std::optional<Win32ApiSig> lookup_exact(std::string_view key) {
  if (key.empty()) return std::nullopt;
  const auto* begin = std::begin(kWin32ApiEntries);
  const auto* end = std::end(kWin32ApiEntries);
  const auto* it = std::lower_bound(begin, end, key, [](const PackedWin32ApiEntry& entry, std::string_view k) {
    return std::string_view(&kWin32ApiNames[entry.name_off]) < k;
  });
  if (it == end || std::string_view(&kWin32ApiNames[it->name_off]) != key) {
    return std::nullopt;
  }
  Win32ApiSig sig;
  sig.num_args = it->num_args;
  sig.is_stdcall = (it->flags & kWin32FlagStdcall) != 0;
  sig.is_fastcall = (it->flags & kWin32FlagFastcall) != 0;
  sig.is_noreturn = (it->flags & kWin32FlagNoreturn) != 0;
  sig.is_variadic = (it->flags & kWin32FlagVariadic) != 0;
  sig.is_x64_only = (it->flags & kWin32FlagX64Only) != 0;
  sig.stack_bytes = it->stack_bytes;
  return sig;
}

}  // namespace

std::optional<Win32ApiSig> lookup_win32_api(std::string_view raw_name) {
  // Check exact name modulo `__imp_`, leading `@`, and `@N` stack suffix first so leading-underscore
  // CRT/EH APIs such as `_exit` and `_CxxThrowException` match before falling back to demangling `_`.
  std::string_view trimmed = raw_name;
  static constexpr std::string_view kImpPrefix("__imp_");
  if (trimmed.starts_with(kImpPrefix)) {
    trimmed.remove_prefix(kImpPrefix.size());
  }
  if (!trimmed.empty() && trimmed.front() == '@') {
    trimmed.remove_prefix(1);
  }
  if (size_t at = trimmed.rfind('@'); at != std::string_view::npos && at > 0 && at + 1 < trimmed.size()) {
    bool digits = true;
    for (char c : trimmed.substr(at + 1)) {
      if (c < '0' || c > '9') {
        digits = false;
        break;
      }
    }
    if (digits) trimmed = trimmed.substr(0, at);
  }
  if (auto sig = lookup_exact(trimmed)) {
    return sig;
  }

  const std::string norm = demangle_coff_symbol(raw_name, Arch::X86).base_name;
  if (norm != trimmed) {
    if (auto sig = lookup_exact(norm)) {
      return sig;
    }
  }
  return std::nullopt;
}

uint32_t win32_stdcall_pop_bytes(std::string_view raw_name) {
  const DemangledCoffSymbol dem = demangle_coff_symbol(raw_name, Arch::X86);
  if (dem.stack_bytes) {
    if (dem.is_fastcall) {
      return (*dem.stack_bytes > 8u) ? (*dem.stack_bytes - 8u) : 0u;
    }
    return *dem.stack_bytes;
  }
  if (auto sig = lookup_win32_api(raw_name)) {
    return sig->x86_stdcall_pop_bytes();
  }
  return 0;
}

size_t win32_abi_db_size() {
  return std::size(kWin32ApiEntries);
}

Win32ApiAbiStatus classify_win32_api_abi(Arch arch, std::string_view raw_name) {
  if (auto sig = lookup_win32_api(raw_name)) {
    if (arch == Arch::X86 && sig->is_x64_only) {
      // x64-only header entries do not carry authoritative x86 calling convention or stack pop bytes;
      // fall through to COFF `@N` decoration or NotFound so x86 callers fail closed.
    } else {
      if (sig->has_known_arity() || sig->is_variadic) {
        return Win32ApiAbiStatus::Known;
      }
      if (sig->is_stdcall || sig->is_fastcall) {
        return (arch == Arch::X86) ? Win32ApiAbiStatus::Known : Win32ApiAbiStatus::X86CleanupOnly;
      }
      return Win32ApiAbiStatus::ArityUnknown;
    }
  }
  if (arch == Arch::X86) {
    const DemangledCoffSymbol dem = demangle_coff_symbol(raw_name, Arch::X86);
    if (dem.stack_bytes.has_value()) {
      return Win32ApiAbiStatus::Known;
    }
  }
  return Win32ApiAbiStatus::NotFound;
}

std::string format_unknown_api_diagnostic(Arch arch, std::string_view dll, std::string_view name, VA synth_va,
                                          VA iat_va, Win32ApiAbiStatus status) {
  std::ostringstream ss;
  ss << "Unknown API ABI for '";
  if (!dll.empty()) ss << dll << '!';
  ss << name << "' (synth_va=0x" << std::hex << synth_va << ", iat_va=0x" << iat_va << std::dec << "): ";
  if (status == Win32ApiAbiStatus::X86CleanupOnly) {
    ss << "exact parameter count is not in win32_abi_db (only x86 stack cleanup bytes are known); "
          "falling back to heuristic arity inference. ";
  } else if (status == Win32ApiAbiStatus::ArityUnknown) {
    ss << "exact parameter count is not in win32_abi_db; falling back to heuristic arity inference. ";
  } else if (arch == Arch::X86) {
    ss << "not in win32_abi_db; falling back to heuristic arity and 0-byte stack cleanup (cdecl). "
          "If this export is stdcall/fastcall, set stdcall_pop_bytes and calling_conv explicitly. ";
  } else {
    ss << "not in win32_abi_db; falling back to heuristic arity inference. ";
  }
  ss << "Override via CallBoundarySpec(callee_effects={0x" << std::hex << synth_va << ": CallEffect(symbol_name='"
     << intrinsics::kSymIatPrefix.data() << name << "', arity=<N>";
  if (arch == Arch::X86 && status == Win32ApiAbiStatus::NotFound) {
    ss << ", stdcall_pop_bytes=<4*N>, calling_conv='stdcall'|'fastcall'|'cdecl', is_noreturn=False)}) "
          "(or update its CallEffect entry in proj.iat_callee_effects() with stdcall_pop_bytes and calling_conv).";
  } else {
    ss << ", is_noreturn=False)}) or proj.iat_callee_effects(arities={'" << name << "': <N>}).";
  }
  return ss.str();
}

}  // namespace karyo
