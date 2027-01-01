#include "win32_env.hpp"

#include <karyo/win32_abi_db.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace karyo::emu_detail {

namespace win32_detail {

std::vector<uint8_t> utf8_to_utf16le_z(std::string_view s) {
  std::vector<uint8_t> out;
  out.reserve((s.size() + 1) * 2);
  for (unsigned char c : s) {
    out.push_back(c);
    out.push_back(0);
  }
  out.push_back(0);
  out.push_back(0);
  return out;
}

std::string strip_api_decoration(std::string_view raw) {
  if (raw.starts_with("__imp_")) raw.remove_prefix(6);
  if (size_t at = raw.rfind('@');
      at != std::string_view::npos && at + 1 < raw.size() &&
      std::all_of(raw.begin() + at + 1, raw.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
    raw = raw.substr(0, at);
    if (!raw.empty() && (raw.front() == '_' || raw.front() == '@')) raw.remove_prefix(1);
  }
  return std::string(raw);
}

std::string extract_basename(std::string_view path) {
  size_t pos = path.find_last_of("\\/");
  return (pos == std::string_view::npos) ? std::string(path) : std::string(path.substr(pos + 1));
}

std::string build_full_module_path(std::string_view mod_name) {
  if (mod_name.empty()) return "C:\\target.exe";
  if (mod_name.find(':') != std::string_view::npos || mod_name.starts_with("\\")) return std::string(mod_name);
  return "C:\\" + std::string(mod_name);
}

uint64_t pointer_cookie(Arch arch) {
  const uint32_t lo = make_u32(0xA5C3, 0x6E18);
  return (arch == Arch::X86) ? lo : ((static_cast<uint64_t>(make_u32(0x5A3C, 0x91E7)) << 32) | lo);
}

}  // namespace win32_detail

using namespace win32_detail;

namespace {

bool is_known_noreturn_name(std::string_view name) {
  return name == "ExitProcess" || name == "TerminateProcess" || name == "RtlExitUserProcess" ||
         name == "NtTerminateProcess" || name == "ZwTerminateProcess" || name == "NtTerminateThread" ||
         name == "ZwTerminateThread" || name == "exit" || name == "_exit" || name == "abort";
}

const std::vector<std::string>& kernel32_default_exports() {
  static const std::vector<std::string> kExports = {
      "AcquireSRWLockExclusive",
      "AcquireSRWLockShared",
      "AddVectoredExceptionHandler",
      "CheckRemoteDebuggerPresent",
      "CloseHandle",
      "CreateEventA",
      "CreateEventW",
      "CreateFileA",
      "CreateFileW",
      "DecodePointer",
      "DeleteCriticalSection",
      "EncodePointer",
      "EnterCriticalSection",
      "ExitProcess",
      "FlsAlloc",
      "FlsFree",
      "FlsGetValue",
      "FlsSetValue",
      "FlushInstructionCache",
      "FreeLibrary",
      "GetCommandLineA",
      "GetCommandLineW",
      "GetCurrentProcess",
      "GetCurrentProcessId",
      "GetCurrentThread",
      "GetCurrentThreadId",
      "GetEnvironmentVariableA",
      "GetEnvironmentVariableW",
      "GetFileSize",
      "GetFileSizeEx",
      "GetLastError",
      "GetModuleFileNameA",
      "GetModuleFileNameW",
      "GetModuleHandleA",
      "GetModuleHandleW",
      "GetProcAddress",
      "GetProcessHeap",
      "GetStdHandle",
      "GetThreadContext",
      "GetTickCount",
      "GetTickCount64",
      "GlobalAlloc",
      "GlobalFree",
      "HeapAlloc",
      "HeapCreate",
      "HeapDestroy",
      "HeapFree",
      "HeapReAlloc",
      "HeapSize",
      "InitializeCriticalSection",
      "InitializeCriticalSectionAndSpinCount",
      "InitializeCriticalSectionEx",
      "IsDebuggerPresent",
      "IsProcessorFeaturePresent",
      "LeaveCriticalSection",
      "LoadLibraryA",
      "LoadLibraryExA",
      "LoadLibraryExW",
      "LoadLibraryW",
      "LocalAlloc",
      "LocalFree",
      "QueryPerformanceCounter",
      "QueryPerformanceFrequency",
      "ReadFile",
      "ReleaseSRWLockExclusive",
      "ReleaseSRWLockShared",
      "RemoveVectoredExceptionHandler",
      "ResetEvent",
      "RtlUnwind",
      "SetEvent",
      "SetFilePointer",
      "SetLastError",
      "SetThreadContext",
      "SetUnhandledExceptionFilter",
      "Sleep",
      "TerminateProcess",
      "TlsAlloc",
      "TlsFree",
      "TlsGetValue",
      "TlsSetValue",
      "TryEnterCriticalSection",
      "VirtualAlloc",
      "VirtualAllocEx",
      "VirtualFree",
      "VirtualProtect",
      "VirtualQuery",
      "WaitForSingleObject",
      "WriteFile",
  };
  return kExports;
}

const std::vector<std::string>& ntdll_default_exports() {
  static const std::vector<std::string> kExports = {
      "LdrGetDllHandle",
      "LdrGetProcedureAddress",
      "NtAllocateVirtualMemory",
      "NtClose",
      "NtContinue",
      "NtCreateEvent",
      "NtDelayExecution",
      "NtFlushInstructionCache",
      "NtFreeVirtualMemory",
      "NtGetContextThread",
      "NtProtectVirtualMemory",
      "NtQueryInformationProcess",
      "NtQueryInformationThread",
      "NtQueryObject",
      "NtQueryPerformanceCounter",
      "NtQuerySystemInformation",
      "NtQuerySystemTime",
      "NtQueryVirtualMemory",
      "NtReadVirtualMemory",
      "NtResetEvent",
      "NtSetContextThread",
      "NtSetEvent",
      "NtSetInformationProcess",
      "NtSetInformationThread",
      "NtTerminateProcess",
      "NtTerminateThread",
      "NtWaitForSingleObject",
      "NtWriteVirtualMemory",
      "NtYieldExecution",
      "RtlAddVectoredExceptionHandler",
      "RtlAllocateHeap",
      "RtlCompareMemory",
      "RtlCopyMemory",
      "RtlDecodePointer",
      "RtlEncodePointer",
      "RtlEnterCriticalSection",
      "RtlExitUserProcess",
      "RtlFillMemory",
      "RtlFreeHeap",
      "RtlGetVersion",
      "RtlInitializeCriticalSection",
      "RtlLeaveCriticalSection",
      "RtlMoveMemory",
      "RtlNtStatusToDosError",
      "RtlReAllocateHeap",
      "RtlRemoveVectoredExceptionHandler",
      "RtlUnwind",
      "RtlZeroMemory",
      "ZwAllocateVirtualMemory",
      "ZwClose",
      "ZwContinue",
      "ZwDelayExecution",
      "ZwFlushInstructionCache",
      "ZwFreeVirtualMemory",
      "ZwGetContextThread",
      "ZwProtectVirtualMemory",
      "ZwQueryInformationProcess",
      "ZwQueryInformationThread",
      "ZwQueryObject",
      "ZwQuerySystemInformation",
      "ZwQueryVirtualMemory",
      "ZwReadVirtualMemory",
      "ZwSetContextThread",
      "ZwSetInformationProcess",
      "ZwSetInformationThread",
      "ZwTerminateProcess",
      "ZwTerminateThread",
      "ZwWriteVirtualMemory",
  };
  return kExports;
}

const std::vector<std::string>& ucrtbase_default_exports() {
  static const std::vector<std::string> kExports = {
      "_exit",   "abort",  "calloc", "exit",   "fgets",   "fread",   "free",    "fwrite",
      "getchar", "malloc", "memcmp", "memcpy", "memmove", "memset",  "putchar", "puts",
      "realloc", "strcmp", "strcpy", "strlen", "strncmp", "strncpy", "wcslen",
  };
  return kExports;
}

void coalesce_ranges(std::vector<std::pair<VA, VA>>& ranges) {
  std::sort(ranges.begin(), ranges.end());
  size_t w = 0;
  for (size_t i = 0; i < ranges.size(); ++i) {
    if (w > 0 && ranges[i].first <= ranges[w - 1].second) {
      ranges[w - 1].second = std::max(ranges[w - 1].second, ranges[i].second);
    } else {
      ranges[w++] = ranges[i];
    }
  }
  ranges.resize(w);
}

}  // namespace

Win32EnvRuntime::Win32EnvRuntime(Arch arch, GuestMemMutator& mem, const std::vector<RegMapEntry>& rtable,
                                 const PEImage& image, const UnicornMachineLayout& layout, const Win32EnvConfig& cfg)
    : arch_(arch), mem_(mem), rtable_(rtable), image_(image), cfg_(cfg) {
  init_occupied_ranges(layout);
  tls_allocated_.assign(64, false);
  tls_values_.assign(64, 0);
  handles_[kStdInHandle] = {VirtualHandle::Kind::Stdin, "", 0, false};
  handles_[kStdOutHandle] = {VirtualHandle::Kind::Stdout, "", 0, false};
  handles_[kStdErrHandle] = {VirtualHandle::Kind::Stderr, "", 0, false};
  for (const auto& [path, bytes] : cfg_.virtual_files)
    vfiles_[normalize_key(path)] = bytes;
  if (cfg_.enable_seh_veh) {
    seh_ = std::make_unique<SehDispatcher>(arch_, mem_, rtable_, image_, cfg_);
    seh_->set_win32_env(this);
  }
}

Win32EnvRuntime::~Win32EnvRuntime() {
  if (mem_.uc())
    for (uc_hook h : stub_hooks_)
      if (h != 0) uc_hook_del(mem_.uc(), h);
  stub_hooks_.clear();
  seh_.reset();
}

void Win32EnvRuntime::set_step_provider(std::function<uint64_t()> fn) {
  step_fn_ = std::move(fn);
  if (seh_) seh_->set_step_provider(step_fn_);
}

void Win32EnvRuntime::set_seh_event_hook(SehDispatcher::EventHook fn) {
  if (seh_) seh_->set_event_hook(std::move(fn));
}

std::string Win32EnvRuntime::normalize_key(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  bool prev_slash = false;
  for (unsigned char c : s) {
    if (c == '\\' || c == '/') {
      if (!prev_slash) out.push_back('/');
      prev_slash = true;
    } else {
      out.push_back(static_cast<char>(std::tolower(c)));
      prev_slash = false;
    }
  }
  return out;
}

uint32_t Win32EnvRuntime::win_prot_to_uc_prot(uint32_t win_prot, bool& out_is_guard) {
  out_is_guard = (win_prot & kPageGuard) != 0;
  switch (win_prot & 0xFFu) {
    case kPageNoAccess:
      return KARYO_UC_PROT_NONE;
    case kPageReadOnly:
      return KARYO_UC_PROT_READ;
    case kPageReadWrite:
    case kPageWriteCopy:
      return KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE;
    case kPageExecute:
      return KARYO_UC_PROT_EXEC;
    case kPageExecuteRead:
      return KARYO_UC_PROT_READ | KARYO_UC_PROT_EXEC;
    case kPageExecuteReadWrite:
    case kPageExecuteWriteCopy:
      return KARYO_UC_PROT_ALL;
    default:
      return KARYO_UC_PROT_NONE;
  }
}

uint32_t Win32EnvRuntime::uc_prot_to_win_prot(uint32_t uc_prot, bool is_guard) {
  const bool r = (uc_prot & KARYO_UC_PROT_READ) != 0;
  const bool w = (uc_prot & KARYO_UC_PROT_WRITE) != 0;
  const bool x = (uc_prot & KARYO_UC_PROT_EXEC) != 0;
  uint32_t base = (x && w)   ? kPageExecuteReadWrite
                  : (x && r) ? kPageExecuteRead
                  : x        ? kPageExecute
                  : w        ? kPageReadWrite
                  : r        ? kPageReadOnly
                             : kPageNoAccess;
  return is_guard ? (base | kPageGuard) : base;
}

void Win32EnvRuntime::init_occupied_ranges(const UnicornMachineLayout& layout) {
  occupied_.clear();
  auto add = [&](VA lo, VA hi) {
    if (hi <= lo) return;
    const VA p_lo = lo & kPageMask;
    const VA p_hi = (hi > std::numeric_limits<VA>::max() - 0xFFFULL) ? std::numeric_limits<VA>::max()
                                                                     : ((hi + 0xFFFULL) & kPageMask);
    if (p_hi > p_lo) occupied_.emplace_back(p_lo, p_hi);
  };
  add(0, kAllocGran);
  for (const auto& [lo, hi] : layout.mapped_intervals)
    add(lo, hi);
  if (layout.stack_size > 0) add(layout.stack_base, layout.stack_base + layout.stack_size);
  add(layout.ret_sentinel, layout.ret_sentinel + kPageSize);
  add(MicroEmulator::kKUserSharedDataVa, MicroEmulator::kKUserSharedDataVa + MicroEmulator::kKUserSharedDataSize);
  if (arch_ == Arch::X86_64) {
    add(MicroEmulator::kTebBase64, MicroEmulator::kTebBase64 + MicroEmulator::kTebPebSize);
    add(MicroEmulator::kPebBase64, MicroEmulator::kPebBase64 + MicroEmulator::kTebPebSize);
  } else {
    add(MicroEmulator::kTebBase32, MicroEmulator::kTebBase32 + MicroEmulator::kTebPebSize32);
    add(MicroEmulator::kPebBase32, MicroEmulator::kPebBase32 + MicroEmulator::kTebPebSize32);
    add(kGdtBase32, kGdtBase32 + kPageSize);
  }
  add(PEImage::kSyntheticImportBase,
      PEImage::kSyntheticImportBase +
          std::max<size_t>(kAllocGran, image_.imports().size() * PEImage::kSyntheticImportStride + kPageSize));
  if (image_.image_end() > image_.image_base()) add(image_.image_base(), image_.image_end());
  coalesce_ranges(occupied_);
  next_va_cursor_ = VA{0x1000} << 16;
}

std::optional<VA> Win32EnvRuntime::find_free_aligned(size_t size) {
  if (size == 0 || size > std::numeric_limits<size_t>::max() - 0xFFFULL) return std::nullopt;
  const uint64_t aligned_sz = (static_cast<uint64_t>(size) + 0xFFFULL) & kPageMask;
  const VA limit = (arch_ == Arch::X86) ? kX86UserLimitVa : kX64UserLimitVa;
  VA cand = std::max<VA>(next_va_cursor_, kAllocGran);
  if (cand > limit - kAllocGran) return std::nullopt;
  cand = (cand + (kAllocGran - 1)) & kAllocGranMask;
  for (const auto& [lo, hi] : occupied_) {
    if (cand >= limit || aligned_sz > limit - cand) return std::nullopt;
    if (hi <= cand) continue;
    if (lo >= cand + aligned_sz) break;
    if (hi >= limit || hi > limit - kAllocGran) return std::nullopt;
    cand = (hi + (kAllocGran - 1)) & kAllocGranMask;
  }
  if (cand >= limit || aligned_sz > limit - cand) return std::nullopt;
  const VA end_va = cand + aligned_sz;
  next_va_cursor_ = (end_va <= limit - kAllocGran) ? ((end_va + (kAllocGran - 1)) & kAllocGranMask) : limit;
  occupied_.emplace_back(cand, end_va);
  coalesce_ranges(occupied_);
  return cand;
}

std::optional<VA> Win32EnvRuntime::alloc_virtual_region(size_t size, uint32_t uc_prot, bool is_guard,
                                                        uint32_t guard_base_prot) {
  if (!cfg_.allow_dynamic_virtual_alloc || size == 0 || size > std::numeric_limits<size_t>::max() - 0xFFFULL)
    return std::nullopt;
  const size_t aligned = (size + 0xFFFULL) & ~size_t{0xFFF};
  if (aligned > cfg_.max_dynamic_alloc_bytes || total_dyn_bytes_ > cfg_.max_dynamic_alloc_bytes - aligned)
    return std::nullopt;
  auto va_opt = find_free_aligned(aligned);
  if (!va_opt) return std::nullopt;
  const uint32_t map_prot = is_guard ? KARYO_UC_PROT_NONE : uc_prot, base_prot = is_guard ? guard_base_prot : uc_prot;
  if (mem_.map(*va_opt, aligned, map_prot) != KARYO_UC_ERR_OK) return std::nullopt;
  if (is_guard && seh_) seh_->set_guard_pages(*va_opt, aligned, base_prot, true);
  total_dyn_bytes_ += aligned;
  dyn_regions_.push_back({*va_opt, aligned, map_prot, base_prot, is_guard, true});
  return *va_opt;
}

bool Win32EnvRuntime::free_virtual_region(VA base) {
  const VA masked = mask_va(arch_, base);
  for (auto& e : dyn_regions_) {
    if (e.active && e.base == masked) {
      if (e.is_guard && seh_) seh_->set_guard_pages(e.base, e.size, e.base_uc_prot, false);
      if (mem_.unmap(e.base, e.size) != KARYO_UC_ERR_OK) return false;
      e.active = false;
      return true;
    }
  }
  return false;
}

bool Win32EnvRuntime::protect_virtual_region(VA va, size_t size, uint32_t win_prot, uint32_t* out_old_win_prot) {
  if (size == 0 || (win_prot & 0xFFu) == 0) return false;
  const VA masked = mask_va(arch_, va);
  if (size > std::numeric_limits<VA>::max() - masked) return false;
  const VA end_raw = masked + size;
  if ((end_raw & 0xFFFULL) != 0 && end_raw > std::numeric_limits<VA>::max() - 0xFFFULL) return false;
  const VA p_start = masked & kPageMask, p_end = (end_raw + 0xFFFULL) & kPageMask;
  if (p_end <= p_start || (arch_ == Arch::X86 && p_end > (VA{1} << 32))) return false;
  const size_t aligned_sz = static_cast<size_t>(p_end - p_start);

  bool is_guard = false;
  const uint32_t base_uc = win_prot_to_uc_prot(win_prot, is_guard);
  const uint32_t eff_uc = is_guard ? KARYO_UC_PROT_NONE : base_uc;
  bool found_old = false;
  uint32_t old_win_prot = kPageReadWrite;
  for (const auto& e : dyn_regions_) {
    if (e.active && p_start >= e.base && p_start < e.base + e.size) {
      old_win_prot = uc_prot_to_win_prot(e.base_uc_prot, e.is_guard);
      found_old = true;
      break;
    }
  }
  if (!found_old) {
    karyo_uc_mem_region* regions = nullptr;
    uint32_t count = 0;
    if (uc_mem_regions(mem_.uc(), &regions, &count) != KARYO_UC_ERR_OK) return false;
    for (uint32_t i = 0; i < count; ++i) {
      if (regions[i].begin <= p_start && p_start <= regions[i].end) {
        old_win_prot = uc_prot_to_win_prot(regions[i].perms, false);
        found_old = true;
        break;
      }
    }
    if (regions) uc_free(regions);
  }
  if (!found_old || mem_.protect(p_start, aligned_sz, eff_uc) != KARYO_UC_ERR_OK) return false;
  if (seh_) seh_->set_guard_pages(p_start, aligned_sz, base_uc, is_guard);
  // Split overlapping active dynamic regions cleanly so partial-range VirtualProtect preserves
  // untouched prefix/suffix metadata and updates only `[p_start, p_end)`.
  std::vector<DynRegionEntry> updated;
  updated.reserve(dyn_regions_.size() + 2);
  for (const auto& e : dyn_regions_) {
    if (!e.active || e.base + e.size <= p_start || e.base >= p_end) {
      updated.push_back(e);
      continue;
    }
    const VA e_end = e.base + e.size;
    if (e.base < p_start) {
      updated.push_back({e.base, static_cast<size_t>(p_start - e.base), e.uc_prot, e.base_uc_prot, e.is_guard, true});
    }
    const VA mid_lo = std::max(e.base, p_start);
    const VA mid_hi = std::min(e_end, p_end);
    updated.push_back({mid_lo, static_cast<size_t>(mid_hi - mid_lo), eff_uc, base_uc, is_guard, true});
    if (e_end > p_end) {
      updated.push_back({p_end, static_cast<size_t>(e_end - p_end), e.uc_prot, e.base_uc_prot, e.is_guard, true});
    }
  }
  dyn_regions_ = std::move(updated);
  if (out_old_win_prot) *out_old_win_prot = old_win_prot;
  return true;
}

void Win32EnvRuntime::on_guard_page_consumed(VA page_va, uint32_t restored_uc_prot) {
  const VA p_start = mask_va(arch_, page_va) & kPageMask;
  const VA p_end = p_start + kPageSize;
  std::vector<DynRegionEntry> updated;
  updated.reserve(dyn_regions_.size() + 2);
  for (const auto& e : dyn_regions_) {
    if (!e.active || !e.is_guard || e.base + e.size <= p_start || e.base >= p_end) {
      updated.push_back(e);
      continue;
    }
    const VA e_end = e.base + e.size;
    if (e.base < p_start) {
      updated.push_back({e.base, static_cast<size_t>(p_start - e.base), e.uc_prot, e.base_uc_prot, e.is_guard, true});
    }
    const VA mid_lo = std::max(e.base, p_start);
    const VA mid_hi = std::min(e_end, p_end);
    updated.push_back({mid_lo, static_cast<size_t>(mid_hi - mid_lo), restored_uc_prot, restored_uc_prot, false, true});
    if (e_end > p_end) {
      updated.push_back({p_end, static_cast<size_t>(e_end - p_end), e.uc_prot, e.base_uc_prot, e.is_guard, true});
    }
  }
  dyn_regions_ = std::move(updated);
}

std::vector<std::pair<VA, size_t>> Win32EnvRuntime::all_mapped_ranges() const {
  std::vector<std::pair<VA, size_t>> out;
  for (const auto& e : dyn_regions_) {
    if (e.active && !e.is_guard && (e.uc_prot & KARYO_UC_PROT_READ) != 0) out.emplace_back(e.base, e.size);
  }
  for (const auto& r : infra_mapped_ranges_) {
    if (r.second > 0) out.push_back(r);
  }
  return out;
}

std::vector<Win32DynamicRegion> Win32EnvRuntime::dynamic_regions() const {
  std::vector<Win32DynamicRegion> out;
  for (const auto& e : dyn_regions_)
    if (e.active) out.push_back({e.base, e.size, uc_prot_to_mem_perm(e.base_uc_prot), e.is_guard});
  return out;
}

bool Win32EnvRuntime::install_stub_hook(VA stub_va, std::string& out_err) {
  uc_hook hh = 0;
  if (uc_err e = uc_hook_add(mem_.uc(), &hh, KARYO_UC_HOOK_CODE,
                             reinterpret_cast<void*>(&Win32EnvRuntime::stub_hook_cb), this, stub_va, stub_va);
      e != KARYO_UC_ERR_OK) {
    out_err = std::string("uc_hook_add(win32 stub) failed: ") + uc_strerror(e);
    return false;
  }
  stub_hooks_.push_back(hh);
  return true;
}

bool Win32EnvRuntime::emit_synthetic_dll(const std::string& dll_name, const std::vector<std::string>& exports,
                                         VA& out_base, std::string& out_err) {
  std::vector<std::string> sorted = exports;
  std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

  const uint32_t text_rva = 0x1000u;
  const size_t text_size =
      (std::max<size_t>(1, sorted.size()) * PEImage::kSyntheticImportStride + 0xFFFULL) & ~size_t{0xFFF};
  const uint32_t exp_rva = text_rva + static_cast<uint32_t>(text_size);
  const uint32_t num_exp = static_cast<uint32_t>(sorted.size());
  const size_t eat_off = 40, ent_off = eat_off + size_t{num_exp} * 4, eot_off = ent_off + size_t{num_exp} * 4;
  const size_t dll_name_off = (eot_off + size_t{num_exp} * 2 + 3) & ~size_t{3};

  std::vector<uint8_t> rdata(dll_name_off, 0);
  rdata.insert(rdata.end(), dll_name.begin(), dll_name.end());
  rdata.push_back(0);
  std::vector<uint32_t> name_rvas;
  name_rvas.reserve(num_exp);
  for (const auto& name : sorted) {
    name_rvas.push_back(exp_rva + static_cast<uint32_t>(rdata.size()));
    rdata.insert(rdata.end(), name.begin(), name.end());
    rdata.push_back(0);
  }
  const uint32_t exp_dir_sz = static_cast<uint32_t>(rdata.size());
  const size_t rdata_size = (std::max<size_t>(1, rdata.size()) + 0xFFFULL) & ~size_t{0xFFF};
  rdata.resize(rdata_size, 0);

  put_u32(rdata, 0x0C, exp_rva + static_cast<uint32_t>(dll_name_off));
  put_u32(rdata, 0x10, 1u);
  put_u32(rdata, 0x14, num_exp);
  put_u32(rdata, 0x18, num_exp);
  put_u32(rdata, 0x1C, exp_rva + static_cast<uint32_t>(eat_off));
  put_u32(rdata, 0x20, exp_rva + static_cast<uint32_t>(ent_off));
  put_u32(rdata, 0x24, exp_rva + static_cast<uint32_t>(eot_off));
  for (uint32_t i = 0; i < num_exp; ++i) {
    put_u32(rdata, eat_off + size_t{i} * 4, text_rva + static_cast<uint32_t>(i * PEImage::kSyntheticImportStride));
    put_u32(rdata, ent_off + size_t{i} * 4, name_rvas[i]);
    put_u16(rdata, eot_off + size_t{i} * 2, static_cast<uint16_t>(i));
  }

  const size_t total_size = size_t{exp_rva} + rdata_size;
  auto base_opt = find_free_aligned(total_size);
  if (!base_opt || mem_.map(*base_opt, total_size, KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE) != KARYO_UC_ERR_OK) {
    out_err = "Failed to map synthetic " + dll_name;
    return false;
  }
  out_base = *base_opt;

  const bool is64 = (arch_ == Arch::X86_64);
  std::vector<uint8_t> hdr(kPageSize, 0);
  hdr[0] = 'M';
  hdr[1] = 'Z';
  put_u32(hdr, 0x3C, 0x80u);
  hdr[0x80] = 'P';
  hdr[0x81] = 'E';
  put_u16(hdr, 0x84, is64 ? 0x8664u : 0x014Cu);
  put_u16(hdr, 0x86, 2u);
  put_u16(hdr, 0x94, is64 ? 0xF0u : 0xE0u);
  put_u16(hdr, 0x96, is64 ? 0x2022u : 0x2102u);

  const size_t opt = 0x98, dd = opt + (is64 ? 0x70 : 0x60), sec0 = opt + (is64 ? 0xF0 : 0xE0), sec1 = sec0 + 40;
  put_u16(hdr, opt, is64 ? 0x020Bu : 0x010Bu);
  put_u32(hdr, opt + 0x10, text_rva);
  put_u32(hdr, opt + 0x14, text_rva);
  if (is64) {
    put_u64(hdr, opt + 0x18, out_base);
  } else {
    put_u32(hdr, opt + 0x18, exp_rva);
    put_u32(hdr, opt + 0x1C, static_cast<uint32_t>(out_base));
  }
  put_u32(hdr, opt + 0x20, 0x1000u);
  put_u32(hdr, opt + 0x24, 0x200u);
  put_u16(hdr, opt + 0x28, 6u);
  put_u16(hdr, opt + 0x30, 6u);
  put_u32(hdr, opt + 0x38, static_cast<uint32_t>(total_size));
  put_u32(hdr, opt + 0x3C, 0x400u);
  put_u16(hdr, opt + 0x44, 3u);
  put_u32(hdr, dd - 4, 16u);
  put_u32(hdr, dd, exp_rva);
  put_u32(hdr, dd + 4, exp_dir_sz);

  auto write_sec = [&](size_t off, const char* name, uint32_t rva, size_t sz, uint32_t ch) {
    std::memcpy(hdr.data() + off, name, std::strlen(name));
    put_u32(hdr, off + 0x08, static_cast<uint32_t>(sz));
    put_u32(hdr, off + 0x0C, rva);
    put_u32(hdr, off + 0x10, static_cast<uint32_t>(sz));
    put_u32(hdr, off + 0x14, rva);
    put_u32(hdr, off + 0x24, ch);
  };
  write_sec(sec0, ".text", text_rva, text_size, make_u32(0x6000, 0x0020));
  write_sec(sec1, ".rdata", exp_rva, rdata_size, make_u32(0x4000, 0x0040));

  std::vector<uint8_t> text(text_size, 0x90);
  const std::string norm_dll = normalize_key(dll_name);
  for (uint32_t i = 0; i < num_exp; ++i) {
    const size_t off = size_t{i} * PEImage::kSyntheticImportStride;
    text[off] = 0x90;
    text[off + 1] = 0xC3;
    const VA stub_va = out_base + text_rva + off;
    auto sig = lookup_win32_api(sorted[i]);
    stubs_[stub_va] = {dll_name, sorted[i], (sig && sig->is_noreturn) || is_known_noreturn_name(sorted[i]),
                       win32_stdcall_pop_bytes(sorted[i])};
    proc_name_to_stub_[norm_dll + "!" + normalize_key(sorted[i])] = stub_va;
  }

  if (mem_.write(out_base, hdr.data(), hdr.size()) != KARYO_UC_ERR_OK ||
      mem_.write(out_base + text_rva, text.data(), text.size()) != KARYO_UC_ERR_OK ||
      mem_.write(out_base + exp_rva, rdata.data(), rdata.size()) != KARYO_UC_ERR_OK ||
      mem_.protect(out_base, kPageSize, KARYO_UC_PROT_READ) != KARYO_UC_ERR_OK ||
      mem_.protect(out_base + text_rva, text_size, KARYO_UC_PROT_READ | KARYO_UC_PROT_EXEC) != KARYO_UC_ERR_OK ||
      mem_.protect(out_base + exp_rva, rdata_size, KARYO_UC_PROT_READ) != KARYO_UC_ERR_OK) {
    out_err = "Failed to initialize synthetic " + dll_name;
    return false;
  }
  auto add_ranged_hook = [&](VA lo, VA hi, const char* tag) -> bool {
    uc_hook hh = 0;
    if (uc_err e = uc_hook_add(mem_.uc(), &hh, KARYO_UC_HOOK_CODE,
                               reinterpret_cast<void*>(&Win32EnvRuntime::stub_hook_cb), this, lo, hi);
        e != KARYO_UC_ERR_OK) {
      out_err = std::string("uc_hook_add(") + tag + ") failed: " + uc_strerror(e);
      return false;
    }
    stub_hooks_.push_back(hh);
    return true;
  };
  if (num_exp > 0) {
    const VA stub_lo = out_base + text_rva;
    const size_t stub_span = size_t{num_exp} * PEImage::kSyntheticImportStride;
    if (!add_ranged_hook(stub_lo, stub_lo + stub_span - 1, dll_name.c_str())) return false;
    synthetic_dll_stub_ranges_.emplace_back(stub_lo, stub_span);
  }
  infra_mapped_ranges_.emplace_back(out_base, total_size);
  return true;
}

bool Win32EnvRuntime::setup_peb_ldr_and_synthetic_dlls(std::string& out_err) {
  if (!emit_synthetic_dll("ntdll.dll", ntdll_default_exports(), ntdll_base_, out_err) ||
      !emit_synthetic_dll("kernel32.dll", kernel32_default_exports(), kernel32_base_, out_err) ||
      !emit_synthetic_dll("ucrtbase.dll", ucrtbase_default_exports(), ucrtbase_base_, out_err))
    return false;

  auto ldr_opt = find_free_aligned(0x2000);
  if (!ldr_opt || mem_.map(*ldr_opt, 0x2000, KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE) != KARYO_UC_ERR_OK) {
    out_err = "Failed to map PEB.Ldr metadata page";
    return false;
  }
  const VA ldr_va = *ldr_opt;
  std::vector<uint8_t> buf(0x2000, 0);
  const bool is64 = (arch_ == Arch::X86_64);
  auto img_sz = [&](VA base) {
    uint32_t sz = 0x10000;
    mem_.read(base + 0x98 + 0x38, &sz, 4);
    return sz;
  };
  const std::string tgt_base =
      extract_basename(cfg_.module_name).empty() ? "target.exe" : extract_basename(cfg_.module_name);
  const uint32_t tgt_sz = (image_.image_end() > image_.image_base())
                              ? static_cast<uint32_t>(image_.image_end() - image_.image_base())
                              : 0x10000u;

  struct ModDesc {
    VA base;
    VA entry;
    uint32_t size;
    std::string full;
    std::string base_name;
  };
  std::array<ModDesc, 4> mods = {{
      {image_.image_base(), image_.entry_point(), tgt_sz, build_full_module_path(cfg_.module_name), tgt_base},
      {ntdll_base_, ntdll_base_ + 0x1000, img_sz(ntdll_base_), "C:\\Windows\\System32\\ntdll.dll", "ntdll.dll"},
      {kernel32_base_, kernel32_base_ + 0x1000, img_sz(kernel32_base_), "C:\\Windows\\System32\\kernel32.dll",
       "kernel32.dll"},
      {ucrtbase_base_, ucrtbase_base_ + 0x1000, img_sz(ucrtbase_base_), "C:\\Windows\\System32\\ucrtbase.dll",
       "ucrtbase.dll"},
  }};
  put_u32(buf, 0x00, is64 ? 0x58u : 0x30u);
  buf[0x04] = 1;
  const size_t stride = is64 ? 0x100 : 0x80, entries_off = 0x100, ptr_sz = arch_ptr_size(arch_);
  size_t str_cur = 0x600;
  auto write_ustr = [&](size_t e_off, size_t u_off, const std::string& s) {
    const size_t avail = (str_cur < 0x1000) ? (0x1000 - str_cur) : 0;
    const std::string_view clip = std::string_view(s).substr(0, std::min(s.size(), avail >= 2 ? (avail / 2) - 1 : 0));
    auto w = utf8_to_utf16le_z(clip);
    const VA va = ldr_va + str_cur;
    if (str_cur + w.size() <= 0x1000) {
      std::memcpy(buf.data() + str_cur, w.data(), w.size());
      str_cur = (str_cur + w.size() + 3) & ~size_t{3};
    }
    const uint16_t len = static_cast<uint16_t>(clip.size() * 2);
    put_u16(buf, e_off + u_off, len);
    put_u16(buf, e_off + u_off + 2, static_cast<uint16_t>(len + 2));
    put_ptr(buf, e_off + u_off + (is64 ? 8 : 4), arch_, va);
  };
  for (size_t i = 0; i < mods.size(); ++i) {
    const size_t e = entries_off + i * stride;
    put_ptr(buf, e + (is64 ? 0x30 : 0x18), arch_, mods[i].base);
    put_ptr(buf, e + (is64 ? 0x38 : 0x1C), arch_, mods[i].entry);
    put_u32(buf, e + (is64 ? 0x40 : 0x20), mods[i].size);
    write_ustr(e, is64 ? 0x48 : 0x24, mods[i].full);
    write_ustr(e, is64 ? 0x58 : 0x2C, mods[i].base_name);
  }
  auto wire_list = [&](size_t head_off, size_t link_off) {
    const VA head_va = ldr_va + head_off;
    put_ptr(buf, head_off, arch_, ldr_va + entries_off + link_off);
    put_ptr(buf, head_off + ptr_sz, arch_, ldr_va + entries_off + (mods.size() - 1) * stride + link_off);
    for (size_t i = 0; i < mods.size(); ++i) {
      const size_t cur = entries_off + i * stride + link_off;
      put_ptr(buf, cur, arch_, (i + 1 < mods.size()) ? (ldr_va + entries_off + (i + 1) * stride + link_off) : head_va);
      put_ptr(buf, cur + ptr_sz, arch_, (i > 0) ? (ldr_va + entries_off + (i - 1) * stride + link_off) : head_va);
    }
  };
  if (is64) {
    wire_list(0x10, 0x00);
    wire_list(0x20, 0x10);
    wire_list(0x30, 0x20);
  } else {
    wire_list(0x0C, 0x00);
    wire_list(0x14, 0x08);
    wire_list(0x1C, 0x10);
  }

  ldr_va_ = ldr_va;
  infra_mapped_ranges_.emplace_back(ldr_va, buf.size());
  size_t cmd_off = 0x1000;
  cmdline_a_va_ = ldr_va + cmd_off;
  const size_t cmd_len = std::min<size_t>(cfg_.command_line.size(), 0x500);
  std::memcpy(buf.data() + cmd_off, cfg_.command_line.data(), cmd_len);
  buf[cmd_off + cmd_len] = 0;
  cmd_off = (cmd_off + cmd_len + 4) & ~size_t{3};
  cmdline_w_va_ = ldr_va + cmd_off;
  auto cmd_w = utf8_to_utf16le_z(std::string_view(cfg_.command_line).substr(0, cmd_len));
  const size_t avail_w = (buf.size() > cmd_off) ? (buf.size() - cmd_off) : 0;
  const size_t copy_w = std::min(cmd_w.size(), avail_w);
  std::memcpy(buf.data() + cmd_off, cmd_w.data(), copy_w);
  if (avail_w >= 2) {
    buf[cmd_off + std::min(copy_w, avail_w - 2)] = 0;
    buf[cmd_off + std::min(copy_w, avail_w - 2) + 1] = 0;
  }
  if (mem_.write(ldr_va, buf.data(), buf.size()) != KARYO_UC_ERR_OK) {
    out_err = "Failed to write PEB.Ldr";
    return false;
  }

  const VA teb = is64 ? MicroEmulator::kTebBase64 : MicroEmulator::kTebBase32;
  const VA peb = is64 ? MicroEmulator::kPebBase64 : MicroEmulator::kPebBase32;
  auto write_field = [&](VA addr, VA val, size_t sz) {
    if (sz == 8) {
      uint64_t v64 = val;
      mem_.write(addr, &v64, 8);
    } else if (sz == 4) {
      uint32_t v32 = static_cast<uint32_t>(val);
      mem_.write(addr, &v32, 4);
    } else {
      uint8_t v8 = static_cast<uint8_t>(val);
      mem_.write(addr, &v8, 1);
    }
  };
  uint8_t probe = 0;
  if (mem_.read(peb, &probe, 1) == KARYO_UC_ERR_OK) {
    write_field(peb + 0x02, 0, 1);
    write_field(peb + (is64 ? 0x18 : 0x0C), ldr_va, ptr_sz);
    write_field(peb + (is64 ? 0x30 : 0x18), default_heap_handle_, ptr_sz);
    write_field(peb + (is64 ? 0xBC : 0x68), 0, 4);
  }
  if (mem_.read(teb, &probe, 1) == KARYO_UC_ERR_OK) {
    write_field(teb + (is64 ? 0x40 : 0x20), cfg_.process_id, ptr_sz);
    write_field(teb + (is64 ? 0x48 : 0x24), cfg_.thread_id, ptr_sz);
    write_field(teb + (is64 ? 0x68 : 0x34), 0, 4);
  }
  return true;
}

bool Win32EnvRuntime::initialize(std::string& out_err) {
  auto fail_msg = [&](const std::string& m) {
    out_err = m;
    return false;
  };
  auto pool_opt = find_free_aligned(kDynStubPoolBytes);
  if (!pool_opt ||
      mem_.map(*pool_opt, kDynStubPoolBytes, KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE) != KARYO_UC_ERR_OK) {
    return fail_msg("Failed to map dynamic Win32 stub pool");
  }
  dyn_stub_base_ = *pool_opt;
  dyn_stub_capacity_ = kDynStubPoolBytes;
  dyn_stub_used_ = 0;
  infra_mapped_ranges_.emplace_back(dyn_stub_base_, dyn_stub_capacity_);
  std::vector<uint8_t> pool(dyn_stub_capacity_, 0x90);
  for (size_t off = 0; off + 1 < pool.size(); off += PEImage::kSyntheticImportStride)
    pool[off + 1] = 0xC3;
  if (mem_.write(dyn_stub_base_, pool.data(), pool.size()) != KARYO_UC_ERR_OK ||
      mem_.protect(dyn_stub_base_, dyn_stub_capacity_, KARYO_UC_PROT_READ | KARYO_UC_PROT_EXEC) != KARYO_UC_ERR_OK) {
    return fail_msg("Failed to initialize dynamic Win32 stub pool");
  }
  auto add_ranged_hook = [&](VA lo, VA hi, const char* tag) -> bool {
    uc_hook hh = 0;
    if (uc_err e = uc_hook_add(mem_.uc(), &hh, KARYO_UC_HOOK_CODE,
                               reinterpret_cast<void*>(&Win32EnvRuntime::stub_hook_cb), this, lo, hi);
        e != KARYO_UC_ERR_OK) {
      return fail_msg(std::string("uc_hook_add(") + tag + ") failed: " + uc_strerror(e));
    }
    stub_hooks_.push_back(hh);
    return true;
  };
  if (!add_ranged_hook(dyn_stub_base_, dyn_stub_base_ + dyn_stub_capacity_ - 1, "dyn stub pool")) return false;
  if (!setup_peb_ldr_and_synthetic_dlls(out_err)) return false;

  if (!image_.imports().empty()) {
    const size_t n_imp = image_.imports().size(), imp_bytes = n_imp * PEImage::kSyntheticImportStride;
    const size_t imp_map = (imp_bytes + 0xFFFULL) & ~size_t{0xFFF};
    uint8_t probe = 0;
    if (mem_.read(PEImage::kSyntheticImportBase, &probe, 1) != KARYO_UC_ERR_OK &&
        mem_.map(PEImage::kSyntheticImportBase, imp_map, KARYO_UC_PROT_READ | KARYO_UC_PROT_EXEC) != KARYO_UC_ERR_OK) {
      return fail_msg("Failed to map synthetic IAT stub region");
    }
    std::vector<uint8_t> code(imp_bytes, 0x90);
    for (size_t i = 0; i < n_imp; ++i) {
      const size_t off = i * PEImage::kSyntheticImportStride;
      code[off + 1] = 0xC3;
      const auto& imp = image_.imports()[i];
      auto sig = lookup_win32_api(imp.name);
      const std::string clean = strip_api_decoration(imp.name);
      stubs_[PEImage::kSyntheticImportBase + off] = {imp.dll, imp.name,
                                                     (sig && sig->is_noreturn) || is_known_noreturn_name(clean),
                                                     win32_stdcall_pop_bytes(imp.name)};
    }
    if (mem_.write(PEImage::kSyntheticImportBase, code.data(), code.size()) != KARYO_UC_ERR_OK) {
      return fail_msg("Failed to write synthetic IAT stub code");
    }
    if (!add_ranged_hook(PEImage::kSyntheticImportBase, PEImage::kSyntheticImportBase + imp_bytes - 1, "IAT stubs")) {
      return false;
    }
  }

  if (cfg_.enable_seh_veh) {
    if (!seh_) seh_ = std::make_unique<SehDispatcher>(arch_, mem_, rtable_, image_, cfg_);
    seh_->set_win32_env(this);
    if (step_fn_) seh_->set_step_provider(step_fn_);
    auto alloc_internal = [this](size_t sz, uint32_t prot) -> std::optional<VA> {
      const size_t aligned = (std::max<size_t>(1, sz) + 0xFFFULL) & ~size_t{0xFFF};
      auto va_opt = find_free_aligned(aligned);
      if (!va_opt || mem_.map(*va_opt, aligned, prot) != KARYO_UC_ERR_OK) return std::nullopt;
      infra_mapped_ranges_.emplace_back(*va_opt, aligned);
      return *va_opt;
    };
    if (!seh_->initialize(alloc_internal, out_err) || !seh_->install_hooks(out_err)) return false;
  }
  return true;
}

Win32ForkState Win32EnvRuntime::capture_fork_state() const {
  Win32ForkState st;
  st.next_va_cursor = next_va_cursor_;
  st.total_dyn_bytes = total_dyn_bytes_;
  st.dyn_regions.reserve(dyn_regions_.size());
  for (const auto& e : dyn_regions_) {
    st.dyn_regions.push_back({e.base, e.size, e.uc_prot, e.base_uc_prot, e.is_guard, e.active});
  }
  st.default_heap_handle = default_heap_handle_;
  st.next_heap_handle = next_heap_handle_;
  st.heap_bump_cursor = heap_bump_cursor_;
  st.heap_bump_end = heap_bump_end_;
  st.heap_blocks.reserve(heap_blocks_.size());
  for (const auto& b : heap_blocks_)
    st.heap_blocks.push_back({b.va, b.size, b.heap_handle, b.in_use});
  st.kernel32_base = kernel32_base_;
  st.ntdll_base = ntdll_base_;
  st.ucrtbase_base = ucrtbase_base_;
  st.ldr_va = ldr_va_;
  st.dyn_stub_base = dyn_stub_base_;
  st.dyn_stub_capacity = dyn_stub_capacity_;
  st.dyn_stub_used = dyn_stub_used_;
  st.cmdline_a_va = cmdline_a_va_;
  st.cmdline_w_va = cmdline_w_va_;
  st.synthetic_dll_stub_ranges = synthetic_dll_stub_ranges_;
  st.infra_mapped_ranges = infra_mapped_ranges_;
  st.stubs.reserve(stubs_.size());
  for (const auto& [va, s] : stubs_) {
    st.stubs.push_back({va, s.dll, s.name, s.is_noreturn, s.x86_pop_bytes});
  }
  st.proc_name_to_stub = proc_name_to_stub_;
  st.last_error = last_error_;
  st.tls_allocated = tls_allocated_;
  st.tls_values = tls_values_;
  for (const auto& [h, vh] : handles_) {
    st.handles[h] = {static_cast<uint8_t>(vh.kind), vh.path_key, vh.cursor, vh.closed};
  }
  st.next_file_handle = next_file_handle_;
  st.stdin_cursor = stdin_cursor_;
  st.tick_base = cfg_.tick_base;
  st.vfiles = vfiles_;
  if (seh_) st.seh_state = seh_->capture_fork_state();
  return st;
}

bool Win32EnvRuntime::initialize_from_fork_state(const Win32ForkState& state, std::string& out_err) {
  next_va_cursor_ = std::max(next_va_cursor_, state.next_va_cursor);
  total_dyn_bytes_ = state.total_dyn_bytes;
  dyn_regions_.clear();
  for (const auto& e : state.dyn_regions) {
    dyn_regions_.push_back({e.base, e.size, e.uc_prot, e.base_uc_prot, e.is_guard, e.active});
    if (e.active && e.size > 0) occupied_.emplace_back(e.base, e.base + e.size);
  }
  default_heap_handle_ = state.default_heap_handle;
  next_heap_handle_ = state.next_heap_handle;
  heap_bump_cursor_ = state.heap_bump_cursor;
  heap_bump_end_ = state.heap_bump_end;
  heap_blocks_.clear();
  for (const auto& b : state.heap_blocks)
    heap_blocks_.push_back({b.va, b.size, b.heap_handle, b.in_use});
  kernel32_base_ = state.kernel32_base;
  ntdll_base_ = state.ntdll_base;
  ucrtbase_base_ = state.ucrtbase_base;
  ldr_va_ = state.ldr_va;
  dyn_stub_base_ = state.dyn_stub_base;
  dyn_stub_capacity_ = state.dyn_stub_capacity;
  dyn_stub_used_ = state.dyn_stub_used;
  cmdline_a_va_ = state.cmdline_a_va;
  cmdline_w_va_ = state.cmdline_w_va;
  synthetic_dll_stub_ranges_ = state.synthetic_dll_stub_ranges;
  infra_mapped_ranges_ = state.infra_mapped_ranges;
  for (const auto& r : infra_mapped_ranges_) {
    if (r.second > 0) occupied_.emplace_back(r.first, r.first + r.second);
  }
  coalesce_ranges(occupied_);

  stubs_.clear();
  for (const auto& se : state.stubs) {
    stubs_[se.stub_va] = {se.dll, se.name, se.is_noreturn, se.x86_pop_bytes};
  }
  proc_name_to_stub_ = state.proc_name_to_stub;
  last_error_ = state.last_error;
  tls_allocated_ = state.tls_allocated;
  tls_values_ = state.tls_values;
  if (!state.handles.empty()) {
    handles_.clear();
    for (const auto& [h, vh] : state.handles) {
      handles_[h] = {static_cast<VirtualHandle::Kind>(vh.kind), vh.path_key, vh.cursor, vh.closed};
    }
  }
  next_file_handle_ = state.next_file_handle;
  stdin_cursor_ = state.stdin_cursor;
  if (state.tick_base != 0) cfg_.tick_base = state.tick_base;
  vfiles_ = state.vfiles;

  auto add_ranged_hook = [&](VA lo, VA hi, const char* tag) -> bool {
    uc_hook hh = 0;
    if (uc_err e = uc_hook_add(mem_.uc(), &hh, KARYO_UC_HOOK_CODE,
                               reinterpret_cast<void*>(&Win32EnvRuntime::stub_hook_cb), this, lo, hi);
        e != KARYO_UC_ERR_OK) {
      out_err = std::string("uc_hook_add(") + tag + ") failed: " + uc_strerror(e);
      return false;
    }
    stub_hooks_.push_back(hh);
    return true;
  };
  if (dyn_stub_base_ != 0 && dyn_stub_capacity_ > 0 &&
      !add_ranged_hook(dyn_stub_base_, dyn_stub_base_ + dyn_stub_capacity_ - 1, "fork dyn stub pool")) {
    return false;
  }
  for (const auto& [lo, span] : synthetic_dll_stub_ranges_) {
    if (span > 0 && !add_ranged_hook(lo, lo + span - 1, "fork synthetic dll")) return false;
  }
  if (!image_.imports().empty()) {
    const size_t imp_bytes = image_.imports().size() * PEImage::kSyntheticImportStride;
    if (!add_ranged_hook(PEImage::kSyntheticImportBase, PEImage::kSyntheticImportBase + imp_bytes - 1,
                         "fork IAT stubs")) {
      return false;
    }
  }
  if (cfg_.enable_seh_veh && state.seh_state.has_value()) {
    if (!seh_) seh_ = std::make_unique<SehDispatcher>(arch_, mem_, rtable_, image_, cfg_);
    seh_->set_win32_env(this);
    if (step_fn_) seh_->set_step_provider(step_fn_);
    if (!seh_->initialize_from_fork_state(*state.seh_state, out_err) || !seh_->install_hooks(out_err)) return false;
  }
  return true;
}

VA Win32EnvRuntime::resolve_or_create_stub(const std::string& dll, const std::string& proc_name) {
  const std::string clean = strip_api_decoration(proc_name);
  const std::string key = normalize_key(dll) + "!" + normalize_key(clean);
  if (auto it = proc_name_to_stub_.find(key); it != proc_name_to_stub_.end()) return it->second;
  if (dyn_stub_used_ + PEImage::kSyntheticImportStride > dyn_stub_capacity_) return 0;

  const VA stub_va = dyn_stub_base_ + dyn_stub_used_;
  dyn_stub_used_ += PEImage::kSyntheticImportStride;
  auto sig = lookup_win32_api(clean);
  stubs_[stub_va] = {dll, clean, (sig && sig->is_noreturn) || is_known_noreturn_name(clean),
                     win32_stdcall_pop_bytes(clean)};
  proc_name_to_stub_[key] = stub_va;
  return stub_va;
}

void Win32EnvRuntime::stub_hook_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* self = static_cast<Win32EnvRuntime*>(user_data);
  if (!self) return;
  if (self->should_skip_stub_fn_ && self->should_skip_stub_fn_()) return;
  const VA pc = mask_va(self->arch_, address);
  auto it = self->stubs_.find(pc);
  if (it == self->stubs_.end()) return;

  bool redirected = false, stopped = false, noreturn = false;
  VA next_pc = 0;
  std::string err;
  if (self->api_event_hook_) {
    const std::string label = it->second.dll.empty() ? it->second.name : (it->second.dll + "!" + it->second.name);
    self->api_event_hook_(pc, label, [&](bool& r, VA& npc, bool& stp, bool& nr) {
      self->try_handle_api_stub(pc, r, npc, stp, nr, err);
      redirected = r;
      next_pc = npc;
      stopped = stp;
      noreturn = nr;
    });
  } else {
    self->try_handle_api_stub(pc, redirected, next_pc, stopped, noreturn, err);
  }
  if (redirected || stopped || !err.empty()) {
    self->api_redirected_ = redirected;
    self->api_next_pc_ = next_pc;
    self->api_stopped_ = stopped || !err.empty();
    self->api_noreturn_ = noreturn;
    self->api_error_ = std::move(err);
    uc_emu_stop(uc);
  }
}

bool Win32EnvRuntime::consume_api_redirect(VA& out_next_pc, bool& out_stopped, bool& out_noreturn,
                                           std::string& out_err) {
  if (!api_redirected_ && !api_stopped_ && api_error_.empty()) return false;
  out_next_pc = api_next_pc_;
  out_stopped = api_stopped_;
  out_noreturn = api_noreturn_;
  out_err = std::move(api_error_);
  api_redirected_ = api_stopped_ = api_noreturn_ = false;
  api_next_pc_ = 0;
  api_error_.clear();
  return true;
}

uint64_t Win32EnvRuntime::read_arg(uint32_t idx) const {
  if (arch_ == Arch::X86_64) {
    if (idx == 0) return read_reg_by_name(mem_.uc(), arch_, rtable_, "rcx");
    if (idx == 1) return read_reg_by_name(mem_.uc(), arch_, rtable_, "rdx");
    if (idx == 2) return read_reg_by_name(mem_.uc(), arch_, rtable_, "r8");
    if (idx == 3) return read_reg_by_name(mem_.uc(), arch_, rtable_, "r9");
    uint64_t v = 0;
    const VA sp = read_reg_by_name(mem_.uc(), arch_, rtable_, "rsp");
    return (mem_.read(sp + 0x28 + VA{idx - 4} * 8, &v, 8) == KARYO_UC_ERR_OK) ? v : 0;
  }
  uint32_t v = 0;
  const VA sp = read_reg_by_name(mem_.uc(), arch_, rtable_, "esp");
  return (mem_.read(mask_va(arch_, sp + 4 + VA{idx} * 4), &v, 4) == KARYO_UC_ERR_OK) ? v : 0;
}

std::string Win32EnvRuntime::read_cstr(VA va, size_t max_len) const {
  const VA addr = mask_va(arch_, va);
  if (addr == 0) return {};
  std::string out;
  for (size_t i = 0; i < max_len; ++i) {
    uint8_t ch = 0;
    if (mem_.read(mask_va(arch_, addr + i), &ch, 1) != KARYO_UC_ERR_OK || ch == 0) break;
    out.push_back(static_cast<char>(ch));
  }
  return out;
}

std::string Win32EnvRuntime::read_wstr_utf8(VA va, size_t max_chars) const {
  const VA addr = mask_va(arch_, va);
  if (addr == 0) return {};
  std::string out;
  for (size_t i = 0; i < max_chars; ++i) {
    uint16_t ch = 0;
    if (mem_.read(mask_va(arch_, addr + i * 2), &ch, 2) != KARYO_UC_ERR_OK || ch == 0) break;
    out.push_back(ch < 0x80 ? static_cast<char>(ch) : '?');
  }
  return out;
}

void Win32EnvRuntime::write_last_error(uint32_t err) {
  last_error_ = err;
  const VA va = (arch_ == Arch::X86_64) ? (MicroEmulator::kTebBase64 + 0x68ULL) : (MicroEmulator::kTebBase32 + 0x34ULL);
  uint32_t probe = 0;
  if (mem_.read(va, &probe, 4) == KARYO_UC_ERR_OK) mem_.write(va, &err, 4);
}

uint32_t Win32EnvRuntime::read_last_error() const {
  const VA va = (arch_ == Arch::X86_64) ? (MicroEmulator::kTebBase64 + 0x68ULL) : (MicroEmulator::kTebBase32 + 0x34ULL);
  uint32_t v = last_error_;
  return (mem_.read(va, &v, 4) == KARYO_UC_ERR_OK) ? v : last_error_;
}

VA Win32EnvRuntime::heap_alloc(uint64_t heap_handle, size_t size, bool /*zero_init*/) {
  if (size > std::numeric_limits<size_t>::max() - 15ULL) return 0;
  const size_t aligned = std::max<size_t>(16, (size + 15ULL) & ~size_t{15});
  if (heap_bump_cursor_ == 0 || aligned > static_cast<size_t>(heap_bump_end_ - heap_bump_cursor_)) {
    const size_t min_pages = (aligned + 0xFFFULL) & ~size_t{0xFFF};
    size_t chunk_sz = std::max<size_t>(min_pages, kAllocGran);
    if (cfg_.max_dynamic_alloc_bytes > total_dyn_bytes_) {
      const size_t avail = cfg_.max_dynamic_alloc_bytes - total_dyn_bytes_;
      if (chunk_sz > avail && min_pages <= avail) chunk_sz = min_pages;
    }
    auto chunk_opt = alloc_virtual_region(chunk_sz, KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE);
    if (!chunk_opt) return 0;
    heap_bump_cursor_ = *chunk_opt;
    heap_bump_end_ = *chunk_opt + chunk_sz;
  }
  const VA va = heap_bump_cursor_;
  heap_bump_cursor_ += aligned;
  heap_blocks_.push_back({va, size, heap_handle, true});
  return va;
}

VA Win32EnvRuntime::heap_realloc(uint64_t heap_handle, VA ptr, size_t new_size, bool zero_init) {
  const VA masked = mask_va(arch_, ptr);
  if (masked == 0) return heap_alloc(heap_handle, new_size, zero_init);
  size_t old_idx = std::numeric_limits<size_t>::max(), old_size = 0;
  for (size_t i = 0; i < heap_blocks_.size(); ++i) {
    if (heap_blocks_[i].in_use && heap_blocks_[i].va == masked) {
      old_idx = i;
      old_size = heap_blocks_[i].size;
      break;
    }
  }
  if (old_idx == std::numeric_limits<size_t>::max()) return 0;
  const VA new_va = heap_alloc(heap_handle, new_size, zero_init);
  if (new_va == 0) return 0;
  if (const size_t copy_sz = std::min(old_size, new_size); copy_sz > 0) {
    std::vector<uint8_t> tmp(copy_sz);
    if (mem_.read(masked, tmp.data(), copy_sz) == KARYO_UC_ERR_OK) mem_.write(new_va, tmp.data(), copy_sz);
  }
  heap_blocks_[old_idx].in_use = false;
  return new_va;
}

bool Win32EnvRuntime::heap_free(uint64_t /*heap_handle*/, VA ptr) {
  const VA masked = mask_va(arch_, ptr);
  if (masked == 0) return true;
  for (auto& b : heap_blocks_) {
    if (b.in_use && b.va == masked) {
      b.in_use = false;
      return true;
    }
  }
  return false;
}

std::optional<size_t> Win32EnvRuntime::heap_size(VA ptr) const {
  const VA masked = mask_va(arch_, ptr);
  for (const auto& b : heap_blocks_) {
    if (b.in_use && b.va == masked) return b.size;
  }
  return std::nullopt;
}

std::optional<VA> Win32EnvRuntime::lookup_module_handle(const std::string& name) const {
  if (name.empty()) return image_.image_base();
  auto strip_ext = [](std::string s) {
    if (s.ends_with(".dll") || s.ends_with(".exe")) s.resize(s.size() - 4);
    return s;
  };
  const std::string base = normalize_key(extract_basename(name)),
                    tgt = normalize_key(extract_basename(cfg_.module_name));
  const std::string stem = strip_ext(base);
  if (base == tgt || (!tgt.empty() && stem == strip_ext(tgt))) return image_.image_base();
  if (stem == "kernel32" || stem == "kernelbase") return kernel32_base_;
  if (stem == "ntdll") return ntdll_base_;
  if (stem == "ucrtbase" || stem == "msvcrt" || stem.starts_with("api-ms-win-crt-") || stem.starts_with("vcruntime")) {
    return ucrtbase_base_;
  }
  if (auto it = proc_name_to_stub_.find("mod:" + stem); it != proc_name_to_stub_.end()) return it->second;
  return std::nullopt;
}

bool Win32EnvRuntime::try_handle_api_stub(VA pc, bool& out_redirected, VA& out_next_pc, bool& out_stopped,
                                          bool& out_noreturn, std::string& out_err) {
  const VA masked_pc = mask_va(arch_, pc);
  auto it = stubs_.find(masked_pc);
  if (it == stubs_.end()) return false;

  const StubTarget st = it->second;
  const bool is64 = (arch_ == Arch::X86_64);
  const size_t ptr_sz = arch_ptr_size(arch_);
  const std::string sp_reg = is64 ? "rsp" : "esp", ret_reg = is64 ? "rax" : "eax", ip_reg = is64 ? "rip" : "eip";
  const VA sp_before = read_reg_by_name(mem_.uc(), arch_, rtable_, sp_reg);

  VA ret_addr = 0;
  if (mem_.read(sp_before, &ret_addr, ptr_sz) != KARYO_UC_ERR_OK) {
    out_err = "Failed to read return address from stack at Win32 API stub " + st.name;
    out_stopped = true;
    return true;
  }
  ret_addr = mask_va(arch_, ret_addr);

  uint64_t ret_val = 0;
  bool is_noreturn = st.is_noreturn;
  uint32_t pop_bytes = is64 ? 0u : st.x86_pop_bytes;
  std::vector<uint64_t> args;
  std::optional<VA> context_pc;
  const bool handled = dispatch_known_api(st, ret_val, is_noreturn, pop_bytes, args, context_pc);

  if (cfg_.record_api_calls && api_calls_.size() < cfg_.max_api_calls) {
    api_calls_.push_back({step_fn_ ? step_fn_() : 0, ret_addr, masked_pc, st.dll, st.name, args, ret_val, handled});
  }
  if (is_noreturn) {
    out_redirected = false;
    out_stopped = true;
    out_noreturn = true;
    out_next_pc = masked_pc;
    return true;
  }
  if (context_pc.has_value()) {
    out_next_pc = *context_pc;
    out_redirected = true;
    out_stopped = false;
    out_noreturn = false;
    return true;
  }

  const std::string clean_api = strip_api_decoration(st.name);
  VA target_pc = (!is64 && clean_api == "RtlUnwind" && args.size() >= 2 && mask_va(arch_, args[1]) != 0)
                     ? mask_va(arch_, args[1])
                     : ret_addr;

  const uint64_t masked_ret = is64 ? ret_val : static_cast<uint32_t>(ret_val);
  write_reg_by_name(mem_.uc(), arch_, rtable_, ret_reg, masked_ret);
  mem_.note_reg_write(ret_reg, masked_ret);
  if (!is64 && clean_api == "GetTickCount64") {
    const uint32_t hi = static_cast<uint32_t>(ret_val >> 32);
    write_reg_by_name(mem_.uc(), arch_, rtable_, "edx", hi);
    mem_.note_reg_write("edx", hi);
  }

  const VA sp_after = read_reg_by_name(mem_.uc(), arch_, rtable_, sp_reg);
  if (sp_after == sp_before) {
    const VA new_sp = mask_va(arch_, sp_before + ptr_sz + (is64 ? 0u : pop_bytes));
    write_reg_by_name(mem_.uc(), arch_, rtable_, sp_reg, new_sp);
    mem_.note_reg_write(sp_reg, new_sp);
  }
  write_pc(mem_.uc(), arch_, target_pc);
  mem_.note_reg_write(ip_reg, target_pc);

  out_next_pc = target_pc;
  out_redirected = true;
  out_stopped = false;
  out_noreturn = false;
  return true;
}

}  // namespace karyo::emu_detail
