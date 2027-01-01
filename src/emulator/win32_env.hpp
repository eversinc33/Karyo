#pragma once

#include "seh_dispatch.hpp"
#include "uc_internal.hpp"

#include <karyo/win32_env.hpp>

#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace karyo::emu_detail {

/// Snapshot of `Win32EnvRuntime` internal tables at a chosen TTD step so `fork_at()`
/// can reattach hooks at identical synthetic DLL/stub/trampoline VAs without losing pre-fork state.
struct Win32ForkState {
  struct StubEntry {
    VA stub_va = 0;
    std::string dll;
    std::string name;
    bool is_noreturn = false;
    uint32_t x86_pop_bytes = 0;
  };
  struct DynRegionSnap {
    VA base = 0;
    size_t size = 0;
    uint32_t uc_prot = KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE;
    uint32_t base_uc_prot = KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE;
    bool is_guard = false;
    bool active = true;
  };
  struct HeapBlockSnap {
    VA va = 0;
    size_t size = 0;
    uint64_t heap_handle = 0;
    bool in_use = true;
  };
  struct VirtualHandleSnap {
    uint8_t kind = 3;
    std::string path_key;
    size_t cursor = 0;
    bool closed = false;
  };

  VA next_va_cursor = 0;
  size_t total_dyn_bytes = 0;
  std::vector<DynRegionSnap> dyn_regions;
  uint64_t default_heap_handle = 0x10000;
  uint64_t next_heap_handle = 0x20000;
  VA heap_bump_cursor = 0;
  VA heap_bump_end = 0;
  std::vector<HeapBlockSnap> heap_blocks;
  VA kernel32_base = 0;
  VA ntdll_base = 0;
  VA ucrtbase_base = 0;
  VA ldr_va = 0;
  VA dyn_stub_base = 0;
  size_t dyn_stub_capacity = 0;
  size_t dyn_stub_used = 0;
  VA cmdline_a_va = 0;
  VA cmdline_w_va = 0;
  std::vector<std::pair<VA, size_t>> synthetic_dll_stub_ranges;
  std::vector<std::pair<VA, size_t>> infra_mapped_ranges;
  std::vector<StubEntry> stubs;
  std::unordered_map<std::string, VA> proc_name_to_stub;
  uint32_t last_error = 0;
  std::vector<bool> tls_allocated;
  std::vector<uint64_t> tls_values;
  std::unordered_map<uint64_t, VirtualHandleSnap> handles;
  uint64_t next_file_handle = 0x100;
  size_t stdin_cursor = 0;
  uint64_t tick_base = 0;
  std::map<std::string, std::vector<uint8_t>> vfiles;
  std::optional<SehDispatcher::SehForkState> seh_state;
};

/// Opt-in Windows user-mode Mini-OS runtime attached to a Unicorn engine.
/// Owns monotonic virtual memory & heap allocation, `PEB.Ldr` + synthetic `kernel32`/`ntdll`
/// EAT, dynamic `GetProcAddress` stub pool, TLS/FLS, LastError, virtual stdio/files,
/// CRT memory/string/alloc shims, and coordinates with `SehDispatcher`.
class Win32EnvRuntime {
 public:
  Win32EnvRuntime(Arch arch, GuestMemMutator& mem, const std::vector<RegMapEntry>& rtable, const PEImage& image,
                  const UnicornMachineLayout& layout, const Win32EnvConfig& cfg);
  ~Win32EnvRuntime();

  /// Allocates conflict-free synthetic regions (`PEB.Ldr`, synthetic `kernel32`/`ntdll` EATs,
  /// dynamic stub pool, command line/env strings, default heap, SEH trampoline) and installs hooks.
  bool initialize(std::string& out_err);

  /// Reattaches to an already-mapped parent `Win32EnvRuntime` state on `TtdSession::fork_at`.
  bool initialize_from_fork_state(const Win32ForkState& state, std::string& out_err);
  Win32ForkState capture_fork_state() const;

  /// Returns all active Win32-owned mapped ranges (dynamic regions + PEB.Ldr + synthetic DLLs +
  /// stub pool + SEH trampoline) for snapshot capture.
  std::vector<std::pair<VA, size_t>> all_mapped_ranges() const;

  /// Updates `dyn_regions_` when `SehDispatcher` consumes a one-shot `PAGE_GUARD` page.
  void on_guard_page_consumed(VA page_va, uint32_t restored_uc_prot);

  void set_step_provider(std::function<uint64_t()> fn);
  void set_seh_event_hook(SehDispatcher::EventHook fn);
  void set_skip_stub_predicate(std::function<bool()> fn) { should_skip_stub_fn_ = std::move(fn); }

  /// Optional callback invoked around every shimmed Win32 API call so TTD can capture
  /// exact side effects into `ReplayEventLog`.
  using ApiEventHook = std::function<void(VA api_va, const std::string& label,
                                          const std::function<void(bool& out_redirected, VA& out_next_pc,
                                                                   bool& out_stopped, bool& out_noreturn)>& exec_fn)>;
  void set_api_event_hook(ApiEventHook fn) { api_event_hook_ = std::move(fn); }

  /// Allocates a conflict-free page-aligned region monotonically in guest virtual memory.
  std::optional<VA> alloc_virtual_region(size_t size, uint32_t uc_prot, bool is_guard = false,
                                         uint32_t guard_base_prot = KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE);
  bool free_virtual_region(VA base);
  bool protect_virtual_region(VA va, size_t size, uint32_t win_prot, uint32_t* out_old_win_prot = nullptr);

  /// Returns true if `pc` is a registered Win32 API shim stub, executing it and updating
  /// redirect/stop flags.
  bool try_handle_api_stub(VA pc, bool& out_redirected, VA& out_next_pc, bool& out_stopped, bool& out_noreturn,
                           std::string& out_err);

  /// Resolves or dynamically creates a hooked stub VA for `(dll, proc_name)`.
  VA resolve_or_create_stub(const std::string& dll, const std::string& proc_name);

  SehDispatcher* seh() { return seh_.get(); }
  const SehDispatcher* seh() const { return seh_.get(); }

  const std::vector<Win32CallEvent>& api_calls() const { return api_calls_; }
  std::vector<Win32ExceptionEvent> exceptions() const {
    return seh_ ? seh_->exceptions() : std::vector<Win32ExceptionEvent>{};
  }
  std::vector<Win32DynamicRegion> dynamic_regions() const;
  const std::vector<uint8_t>& stdout_bytes() const { return stdout_bytes_; }
  const std::vector<uint8_t>& stderr_bytes() const { return stderr_bytes_; }
  std::optional<uint32_t> exit_code() const { return exit_code_; }
  bool has_pending_api_redirect() const { return api_redirected_ || api_stopped_; }
  bool consume_api_redirect(VA& out_next_pc, bool& out_stopped, bool& out_noreturn, std::string& out_err);

  static uint32_t win_prot_to_uc_prot(uint32_t win_prot, bool& out_is_guard);
  static uint32_t uc_prot_to_win_prot(uint32_t uc_prot, bool is_guard);

 private:
  struct StubTarget {
    std::string dll;
    std::string name;
    bool is_noreturn = false;
    uint32_t x86_pop_bytes = 0;
  };

  struct DynRegionEntry {
    VA base = 0;
    size_t size = 0;
    uint32_t uc_prot = KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE;
    uint32_t base_uc_prot = KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE;
    bool is_guard = false;
    bool active = true;
  };

  struct HeapBlock {
    VA va = 0;
    size_t size = 0;
    uint64_t heap_handle = 0;
    bool in_use = true;
  };

  struct VirtualHandle {
    enum class Kind : uint8_t { Stdin = 0, Stdout = 1, Stderr = 2, File = 3 };
    Kind kind = Kind::File;
    std::string path_key;
    size_t cursor = 0;
    bool closed = false;
  };

  static void stub_hook_cb(uc_engine* uc, uint64_t address, uint32_t size, void* user_data);

  void init_occupied_ranges(const UnicornMachineLayout& layout);
  std::optional<VA> find_free_aligned(size_t size);
  bool setup_peb_ldr_and_synthetic_dlls(std::string& out_err);
  bool emit_synthetic_dll(const std::string& dll_name, const std::vector<std::string>& exports, VA& out_base,
                          std::string& out_err);
  bool install_stub_hook(VA stub_va, std::string& out_err);

  // Argument & guest string helpers (Win64 fastcall vs x86 stack args).
  uint64_t read_arg(uint32_t idx) const;
  std::string read_cstr(VA va, size_t max_len = 4096) const;
  std::string read_wstr_utf8(VA va, size_t max_chars = 4096) const;
  void write_last_error(uint32_t err);
  uint32_t read_last_error() const;
  VA heap_alloc(uint64_t heap_handle, size_t size, bool zero_init);
  VA heap_realloc(uint64_t heap_handle, VA ptr, size_t new_size, bool zero_init);
  bool heap_free(uint64_t heap_handle, VA ptr);
  std::optional<size_t> heap_size(VA ptr) const;

  bool dispatch_known_api(const StubTarget& st, uint64_t& out_ret, bool& out_noreturn, uint32_t& out_pop_override,
                          std::vector<uint64_t>& out_args, std::optional<VA>& out_context_pc);
  std::optional<VA> lookup_module_handle(const std::string& name) const;
  static std::string normalize_key(std::string_view s);

  Arch arch_ = Arch::X86_64;
  GuestMemMutator& mem_;
  const std::vector<RegMapEntry>& rtable_;
  const PEImage& image_;
  Win32EnvConfig cfg_;
  std::function<uint64_t()> step_fn_;
  std::function<bool()> should_skip_stub_fn_;
  ApiEventHook api_event_hook_;

  std::vector<std::pair<VA, VA>> occupied_;
  VA next_va_cursor_ = 0;
  size_t total_dyn_bytes_ = 0;
  std::vector<DynRegionEntry> dyn_regions_;

  // Heap state.
  uint64_t default_heap_handle_ = 0x10000;
  uint64_t next_heap_handle_ = 0x20000;
  VA heap_bump_cursor_ = 0;
  VA heap_bump_end_ = 0;
  std::vector<HeapBlock> heap_blocks_;

  // Synthetic DLL bases, PEB.Ldr, dynamic GetProcAddress stub pool, command line/env strings.
  VA kernel32_base_ = 0;
  VA ntdll_base_ = 0;
  VA ucrtbase_base_ = 0;
  VA ldr_va_ = 0;
  VA dyn_stub_base_ = 0;
  size_t dyn_stub_capacity_ = 0;
  size_t dyn_stub_used_ = 0;
  VA cmdline_a_va_ = 0;
  VA cmdline_w_va_ = 0;
  std::vector<std::pair<VA, size_t>> synthetic_dll_stub_ranges_;
  std::vector<std::pair<VA, size_t>> infra_mapped_ranges_;
  std::unordered_map<VA, StubTarget> stubs_;
  std::unordered_map<std::string, VA> proc_name_to_stub_;
  std::vector<uc_hook> stub_hooks_;

  // TLS/FLS, LastError, virtual handles, and console/file state.
  uint32_t last_error_ = 0;
  std::vector<bool> tls_allocated_;
  std::vector<uint64_t> tls_values_;
  std::unordered_map<uint64_t, VirtualHandle> handles_;
  uint64_t next_file_handle_ = 0x100;
  size_t stdin_cursor_ = 0;
  std::vector<uint8_t> stdout_bytes_;
  std::vector<uint8_t> stderr_bytes_;
  std::map<std::string, std::vector<uint8_t>> vfiles_;
  std::optional<uint32_t> exit_code_;

  std::vector<Win32CallEvent> api_calls_;
  std::unique_ptr<SehDispatcher> seh_;

  // Pending stub redirect latched inside `stub_hook_cb` for the outer `uc_emu_start` loop.
  bool api_redirected_ = false;
  bool api_stopped_ = false;
  bool api_noreturn_ = false;
  VA api_next_pc_ = 0;
  std::string api_error_;
};

namespace win32_detail {

inline constexpr uint64_t kPageSize = 0x1000ULL;
inline constexpr uint64_t kPageMask = ~0xFFFULL;
inline constexpr uint64_t kAllocGran = 0x10000ULL;
inline constexpr uint64_t kAllocGranMask = ~0xFFFFULL;
inline constexpr size_t kDynStubPoolBytes = size_t{256} << 10;
inline constexpr size_t kMaxGuestCopyBytes = size_t{16} << 20;
inline constexpr size_t kMaxTlsSlots = 1088;

inline constexpr uint64_t kStdInHandle = 0x10ULL;
inline constexpr uint64_t kStdOutHandle = 0x14ULL;
inline constexpr uint64_t kStdErrHandle = 0x18ULL;

inline constexpr uint32_t kErrFileNotFound = 2;
inline constexpr uint32_t kErrAccessDenied = 5;
inline constexpr uint32_t kErrInvalidHandle = 6;
inline constexpr uint32_t kErrNotEnoughMem = 8;
inline constexpr uint32_t kErrFileExists = 80;
inline constexpr uint32_t kErrInvalidParam = 87;
inline constexpr uint32_t kErrModNotFound = 126;
inline constexpr uint32_t kErrProcNotFound = 127;
inline constexpr uint32_t kErrEnvNotFound = 203;

inline constexpr uint32_t kPageNoAccess = 0x01;
inline constexpr uint32_t kPageReadOnly = 0x02;
inline constexpr uint32_t kPageReadWrite = 0x04;
inline constexpr uint32_t kPageWriteCopy = 0x08;
inline constexpr uint32_t kPageExecute = 0x10;
inline constexpr uint32_t kPageExecuteRead = 0x20;
inline constexpr uint32_t kPageExecuteReadWrite = 0x40;
inline constexpr uint32_t kPageExecuteWriteCopy = 0x80;
inline constexpr uint32_t kPageGuard = 0x100;

inline constexpr uint32_t kMemCommit = 0x1000;
inline constexpr uint32_t kMemDecommit = 0x4000;
inline constexpr uint32_t kMemRelease = 0x8000;
inline constexpr uint32_t kMemFree = 0x10000;
inline constexpr uint32_t kMemPrivate = 0x20000;
inline constexpr uint32_t kMemImage = uint32_t{1} << 24;

inline void put_u16(std::vector<uint8_t>& b, size_t off, uint16_t v) {
  std::memcpy(b.data() + off, &v, 2);
}
inline void put_u32(std::vector<uint8_t>& b, size_t off, uint32_t v) {
  std::memcpy(b.data() + off, &v, 4);
}
inline void put_u64(std::vector<uint8_t>& b, size_t off, uint64_t v) {
  std::memcpy(b.data() + off, &v, 8);
}
inline void put_ptr(std::vector<uint8_t>& b, size_t off, Arch a, VA v) {
  if (a == Arch::X86_64) put_u64(b, off, v);
  else put_u32(b, off, static_cast<uint32_t>(v));
}

std::vector<uint8_t> utf8_to_utf16le_z(std::string_view s);
std::string strip_api_decoration(std::string_view raw);
std::string extract_basename(std::string_view path);
std::string build_full_module_path(std::string_view mod_name);
uint64_t pointer_cookie(Arch arch);

}  // namespace win32_detail

}  // namespace karyo::emu_detail
