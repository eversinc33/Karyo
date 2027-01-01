#pragma once

#include "uc_internal.hpp"

#include <karyo/win32_env.hpp>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace karyo::emu_detail {

class Win32EnvRuntime;

/// Windows SEH/VEH, PAGE_GUARD, Dr0..Dr3 hardware breakpoint, and TF single-step dispatcher.
class SehDispatcher {
 public:
  struct DispatchOutcome {
    bool dispatched = false;  // True if control redirected to an exception handler or resumed from trampoline.
    bool fatal = false;       // True if unhandled / fastfail / exception loop cap exceeded.
    bool is_fastfail = false;
    VA next_pc = 0;
    std::string error;
  };

  SehDispatcher(Arch arch, GuestMemMutator& mem, const std::vector<RegMapEntry>& rtable, const PEImage& image,
                const Win32EnvConfig& cfg);
  ~SehDispatcher();

  struct VehEntry {
    uint64_t handle = 0;
    VA handler_va = 0;
  };

  struct ActiveFrame {
    uint32_t code = 0;
    VA exception_address = 0;
    VA fault_address = 0;
    uint32_t access_type = 0;
    VA frame_sp = 0;
    VA exc_record_va = 0;
    VA context_va = 0;
    VA exc_ptrs_va = 0;
    enum class Stage : uint8_t { Veh = 0, Seh = 1, Uef = 2 };
    Stage stage = Stage::Veh;
    size_t veh_index = 0;
    VA seh_node_va = 0;
    VA current_handler_va = 0;
  };

  struct SehForkState {
    VA trampoline_va = 0;
    uint64_t next_veh_handle = 1;
    std::vector<VehEntry> veh_handlers;
    VA unhandled_filter_va = 0;
    std::vector<ActiveFrame> active_frames;
    std::unordered_map<uint64_t, uint32_t> guard_pages;
    std::array<VA, 4> dr_addrs{};
    uint64_t dr6 = 0;
    uint64_t dr7 = 0;
    uint32_t total_exceptions = 0;
  };

  /// Allocates and maps the synthetic exception-return trampoline page using `alloc_page_fn`.
  bool initialize(const std::function<std::optional<VA>(size_t, uint32_t)>& alloc_page_fn, std::string& out_err);

  /// Reattaches to an already-mapped trampoline and restores VEH/UEF/guard/debug-reg state on fork.
  bool initialize_from_fork_state(const SehForkState& state, std::string& out_err);
  SehForkState capture_fork_state() const;

  /// Installs Unicorn `UC_HOOK_INTR`, `UC_HOOK_INSN_INVALID`, and memory fault hooks plus trampoline hook.
  /// Must be called after `initialize()`.
  bool install_hooks(std::string& out_err);

  void set_step_provider(std::function<uint64_t()> fn) { step_fn_ = std::move(fn); }
  void set_win32_env(Win32EnvRuntime* env) { win32_env_ = env; }

  /// Callback invoked immediately before dispatching an exception or completing a trampoline return,
  /// allowing TTD to capture the exact pre-event step and record a `ReplayEvent`.
  using EventHook = std::function<void(VA event_pc, VA next_pc, bool is_exception, bool is_trampoline,
                                       const std::string& label, const std::function<void()>& apply_fn)>;
  void set_event_hook(EventHook fn) { event_hook_ = std::move(fn); }

  // VEH / UEF / RtlUnwind management called by `Win32EnvRuntime` API shims.
  uint64_t add_vectored_handler(bool first, VA handler_va);
  bool remove_vectored_handler(uint64_t handle);
  VA set_unhandled_exception_filter(VA handler_va);
  void rtl_unwind_x86(VA target_frame, VA target_ip, VA exception_record_va, uint32_t return_value);

  /// Guard-page registry synced with `VirtualAlloc` / `VirtualProtect`.
  void set_guard_pages(VA page_start, size_t size, uint32_t base_uc_prot, bool is_guard);
  bool consume_guard_page(VA fault_va, uint32_t& restored_prot);

  /// Software hardware-breakpoint & TF single-step control (updated from handler-modified CONTEXT).
  void sync_debug_regs_from_context();
  /// Applies a Windows CONTEXT record (used by `NtContinue`/`ZwContinue`) and outputs the resumed PC.
  bool apply_context_record(VA context_va, VA& out_next_pc);
  bool has_pending_dispatch() const { return pending_.dispatched || pending_.fatal; }
  DispatchOutcome take_pending();
  void clear_fault_latch() { fault_latched_ = false; }

  VA trampoline_va() const { return trampoline_va_; }
  const std::vector<Win32ExceptionEvent>& exceptions() const { return exceptions_; }

  // Unicorn hook entry points (invoked via static C trampolines).
  void on_intr(uint32_t intno);
  bool on_insn_invalid();
  bool on_mem_fault(int mem_type, uint64_t address, int size);
  void on_trampoline_hit();
  void on_hw_bp_hit(VA pc);

 private:
  void dispatch_exception(uint32_t code, VA exc_addr, VA fault_addr, uint32_t access_type);
  bool invoke_next_handler(ActiveFrame& frame);
  bool build_exception_frame_x64(ActiveFrame& frame, std::string& out_err);
  bool build_exception_frame_x86(ActiveFrame& frame, std::string& out_err);
  void reload_context_x64(VA context_va);
  void reload_context_x86(VA context_va);
  void prune_stale_frames(VA current_sp);
  void refresh_hw_bp_hooks();
  std::string format_unhandled_error(uint32_t code, VA exc_addr, VA fault_addr) const;

  Arch arch_ = Arch::X86_64;
  GuestMemMutator& mem_;
  const std::vector<RegMapEntry>& rtable_;
  const PEImage& image_;
  Win32EnvConfig cfg_;
  Win32EnvRuntime* win32_env_ = nullptr;
  std::function<uint64_t()> step_fn_;
  EventHook event_hook_;

  VA trampoline_va_ = 0;
  uint64_t next_veh_handle_ = 1;
  std::vector<VehEntry> veh_handlers_;
  VA unhandled_filter_va_ = 0;
  std::vector<ActiveFrame> active_frames_;
  std::unordered_map<uint64_t, uint32_t> guard_pages_;  // page_key -> restored base uc_prot
  std::vector<Win32ExceptionEvent> exceptions_;

  // Software DR0..DR3 / DR6 / DR7 tracking (TF single-step uses Unicorn's native EXCP01_DB -> on_intr(1)).
  std::array<VA, 4> dr_addrs_{};
  uint64_t dr6_ = 0;
  uint64_t dr7_ = 0;
  std::array<uc_hook, 4> dr_hooks_{};

  std::vector<uc_hook> installed_hooks_;
  bool fault_latched_ = false;
  uint32_t total_exceptions_ = 0;
  std::optional<std::pair<VA, uint32_t>> pending_guard_restore_;
  DispatchOutcome pending_;
};

}  // namespace karyo::emu_detail
