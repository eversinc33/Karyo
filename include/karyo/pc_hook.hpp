#pragma once

#include <karyo/types.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace karyo {

/// Mutable execution context passed to PC/call hook callbacks in both `MicroEmulator` and `TraceLifter`.
class PcHookContext {
 public:
  virtual ~PcHookContext() = default;

  virtual Arch arch() const = 0;
  virtual VA pc() const = 0;
  /// 1-indexed hit count for this hook invocation.
  virtual uint64_t hit_count() const = 0;
  /// 0-indexed instruction step at which this hook fired.
  virtual uint64_t step() const { return 0; }

  virtual uint64_t read_reg(std::string_view name) const = 0;
  virtual void write_reg(std::string_view name, uint64_t value) = 0;
  virtual std::vector<uint8_t> read_mem(VA va, size_t size) const = 0;
  virtual void write_mem(VA va, const uint8_t* data, size_t size) = 0;

  /// Redirects control flow to `next_pc` without executing the hooked instruction at `pc()`.
  virtual void set_pc(VA next_pc) = 0;
  /// Requests clean early termination at `pc()` without executing the hooked instruction.
  virtual void stop() = 0;

  /// Convenience helper for call/API stubs: pops the return address from `[rsp]`/`[esp]`,
  /// advances SP by `ptr_size + pop_bytes`, optionally writes `ret_val` into `rax`/`eax`,
  /// and redirects PC to the popped return address (skipping the hooked function).
  void return_from_call(std::optional<uint64_t> ret_val = std::nullopt, uint32_t pop_bytes = 0) {
    const uint32_t ptr_sz = (arch() == Arch::X86_64) ? 8u : 4u;
    const char* sp_name = (arch() == Arch::X86_64) ? "rsp" : "esp";
    const char* ret_name = (arch() == Arch::X86_64) ? "rax" : "eax";
    const uint64_t sp = read_reg(sp_name);
    const std::vector<uint8_t> ret_bytes = read_mem(sp, ptr_sz);
    if (ret_bytes.size() != ptr_sz) {
      throw std::runtime_error("PcHookContext::return_from_call: failed to read return address from stack");
    }
    uint64_t ret_addr = 0;
    std::memcpy(&ret_addr, ret_bytes.data(), ptr_sz);
    uint64_t new_sp = sp + ptr_sz + pop_bytes;
    if (arch() == Arch::X86) {
      new_sp &= 0xFFFFFFFFULL;
      ret_addr &= 0xFFFFFFFFULL;
    }
    write_reg(sp_name, new_sp);
    if (ret_val.has_value()) {
      write_reg(ret_name, (arch() == Arch::X86) ? (*ret_val & 0xFFFFFFFFULL) : *ret_val);
    }
    set_pc(ret_addr);
  }
};

using PcHookCallback = std::function<void(PcHookContext&)>;

/// Declarative or callback PC/call hook shared across `MicroEmulator` and `TraceLifter`.
struct PcHookSpec {
  VA pc = 0;
  /// Optional C++/Python callback invoked when execution reaches `pc`.
  PcHookCallback callback;
  /// Optional host-language callback ownership handle (for GC traversal / clearing in bindings).
  std::shared_ptr<void> callback_owner;
  /// Zero-GIL C++ fast-path: when `callback` is empty and `fast_return` is true, pops the return
  /// address, advances SP by `ptr_size + pop_bytes`, optionally writes `ret_value` to `rax`/`eax`,
  /// and redirects PC to the return address.
  bool fast_return = false;
  std::optional<uint64_t> ret_value;
  uint32_t pop_bytes = 0;
  /// In `lift_trace`: when false (default), reading tainted registers/memory inside a hook (or
  /// invoking `fast_return` with tainted ABI argument registers) fails closed with
  /// `stop_reason = "unsupported"` instead of silently dropping taint. Set true to explicitly
  /// allow concretizing/stubbing tainted inputs (hook writes clear taint on overwritten targets).
  bool allow_tainted_inputs = false;

  static PcHookSpec from_callback(VA target_pc, PcHookCallback cb, bool allow_tainted = false) {
    PcHookSpec s;
    s.pc = target_pc;
    s.callback = std::move(cb);
    s.allow_tainted_inputs = allow_tainted;
    return s;
  }

  static PcHookSpec return_const(VA target_pc, std::optional<uint64_t> ret_val = std::nullopt, uint32_t pop = 0,
                                 bool allow_tainted = false) {
    PcHookSpec s;
    s.pc = target_pc;
    s.fast_return = true;
    s.ret_value = ret_val;
    s.pop_bytes = pop;
    s.allow_tainted_inputs = allow_tainted;
    return s;
  }
};

}  // namespace karyo
