#include <karyo/coff_symbols.hpp>
#include <karyo/win32_abi_db.hpp>

#include <string>
#include <unordered_map>

namespace karyo {

namespace {

const std::unordered_map<std::string_view, Win32ApiSig>& api_table() {
  static const std::unordered_map<std::string_view, Win32ApiSig> kTable = {
      // Kernel32 / Process & Memory
      {"ExitProcess", {1, true, true}},
      {"ExitThread", {1, true, true}},
      {"FatalExit", {1, true, true}},
      {"TerminateProcess", {2, true, false}},
      {"GetCurrentProcess", {0, true, false}},
      {"GetCurrentProcessId", {0, true, false}},
      {"GetCurrentThread", {0, true, false}},
      {"GetCurrentThreadId", {0, true, false}},
      {"GetLastError", {0, true, false}},
      {"SetLastError", {1, true, false}},
      {"GetTickCount", {0, true, false}},
      {"GetTickCount64", {0, true, false}},
      {"VerSetConditionMask", {3, true, false, 16}},
      {"Sleep", {1, true, false}},
      {"QueryPerformanceCounter", {1, true, false}},
      {"QueryPerformanceFrequency", {1, true, false}},
      {"VirtualAlloc", {4, true, false}},
      {"VirtualAllocEx", {5, true, false}},
      {"VirtualFree", {3, true, false}},
      {"VirtualFreeEx", {4, true, false}},
      {"VirtualProtect", {4, true, false}},
      {"VirtualProtectEx", {5, true, false}},
      {"VirtualQuery", {3, true, false}},
      {"HeapAlloc", {3, true, false}},
      {"HeapReAlloc", {4, true, false}},
      {"HeapFree", {3, true, false}},
      {"GetProcessHeap", {0, true, false}},
      {"LocalAlloc", {2, true, false}},
      {"LocalFree", {1, true, false}},
      {"GlobalAlloc", {2, true, false}},
      {"GlobalFree", {1, true, false}},
      {"LoadLibraryA", {1, true, false}},
      {"LoadLibraryW", {1, true, false}},
      {"LoadLibraryExA", {3, true, false}},
      {"LoadLibraryExW", {3, true, false}},
      {"GetModuleHandleA", {1, true, false}},
      {"GetModuleHandleW", {1, true, false}},
      {"GetProcAddress", {2, true, false}},
      {"FreeLibrary", {1, true, false}},
      {"GetModuleFileNameA", {3, true, false}},
      {"GetModuleFileNameW", {3, true, false}},
      {"CloseHandle", {1, true, false}},
      {"CreateFileA", {7, true, false}},
      {"CreateFileW", {7, true, false}},
      {"ReadFile", {5, true, false}},
      {"WriteFile", {5, true, false}},
      {"GetFileSize", {2, true, false}},
      {"SetFilePointer", {4, true, false}},
      {"SetFilePointerEx", {4, true, false, 20}},
      {"SetFileValidData", {2, true, false, 12}},
      {"DeleteFileA", {1, true, false}},
      {"DeleteFileW", {1, true, false}},
      {"CreateThread", {6, true, false}},
      {"WaitForSingleObject", {2, true, false}},
      {"WaitForMultipleObjects", {4, true, false}},
      {"CreateMutexA", {3, true, false}},
      {"CreateMutexW", {3, true, false}},
      {"CreateEventA", {4, true, false}},
      {"CreateEventW", {4, true, false}},
      {"InitializeCriticalSection", {1, true, false}},
      {"EnterCriticalSection", {1, true, false}},
      {"LeaveCriticalSection", {1, true, false}},
      {"DeleteCriticalSection", {1, true, false}},
      {"IsDebuggerPresent", {0, true, false}},
      {"CheckRemoteDebuggerPresent", {2, true, false}},
      {"OutputDebugStringA", {1, true, false}},
      {"OutputDebugStringW", {1, true, false}},
      {"RaiseException", {4, true, true}},
      {"UnhandledExceptionFilter", {1, true, false}},
      {"SetUnhandledExceptionFilter", {1, true, false}},
      {"lstrlenA", {1, true, false}},
      {"lstrlenW", {1, true, false}},
      {"lstrcmpA", {2, true, false}},
      {"lstrcmpW", {2, true, false}},
      {"lstrcpyA", {2, true, false}},
      {"lstrcpyW", {2, true, false}},
      {"MultiByteToWideChar", {6, true, false}},
      {"WideCharToMultiByte", {8, true, false}},
      // User32
      {"MessageBoxA", {4, true, false}},
      {"MessageBoxW", {4, true, false}},
      {"GetDesktopWindow", {0, true, false}},
      {"GetForegroundWindow", {0, true, false}},
      {"FindWindowA", {2, true, false}},
      {"FindWindowW", {2, true, false}},
      {"ShowWindow", {2, true, false}},
      // Advapi32
      {"RegOpenKeyExA", {5, true, false}},
      {"RegOpenKeyExW", {5, true, false}},
      {"RegQueryValueExA", {6, true, false}},
      {"RegQueryValueExW", {6, true, false}},
      {"RegSetValueExA", {6, true, false}},
      {"RegSetValueExW", {6, true, false}},
      {"RegCloseKey", {1, true, false}},
      {"CryptAcquireContextA", {5, true, false}},
      {"CryptAcquireContextW", {5, true, false}},
      {"CryptGenRandom", {3, true, false}},
      {"CryptReleaseContext", {2, true, false}},
      // Ntdll
      {"NtAllocateVirtualMemory", {6, true, false}},
      {"NtProtectVirtualMemory", {5, true, false}},
      {"NtFreeVirtualMemory", {4, true, false}},
      {"NtQueryInformationProcess", {5, true, false}},
      {"NtClose", {1, true, false}},
      {"RtlZeroMemory", {2, true, false}},
      {"RtlMoveMemory", {3, true, false}},
      {"RtlCopyMemory", {3, true, false}},
      // CRT (cdecl)
      {"malloc", {1, false, false}},
      {"calloc", {2, false, false}},
      {"realloc", {2, false, false}},
      {"free", {1, false, false}},
      {"memcpy", {3, false, false}},
      {"memmove", {3, false, false}},
      {"memset", {3, false, false}},
      {"memcmp", {3, false, false}},
      {"strlen", {1, false, false}},
      {"strcmp", {2, false, false}},
      {"wcslen", {1, false, false}},
      {"wcscmp", {2, false, false}},
      {"abort", {0, false, true}},
      {"exit", {1, false, true}},
      {"_exit", {1, false, true}},
      {"_Exit", {1, false, true}},
      {"_CxxThrowException", {2, true, true}},
      {"_invalid_parameter_noinfo_noreturn", {0, false, true}},
  };
  return kTable;
}

}  // namespace

std::optional<Win32ApiSig> lookup_win32_api(std::string_view raw_name) {
  const auto& tbl = api_table();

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
  if (auto it = tbl.find(trimmed); it != tbl.end()) {
    return it->second;
  }

  const std::string norm = demangle_coff_symbol(raw_name, Arch::X86).base_name;
  if (auto it = tbl.find(norm); it != tbl.end()) {
    return it->second;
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

}  // namespace karyo
