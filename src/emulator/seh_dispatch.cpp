#include "seh_dispatch.hpp"
#include "win32_env.hpp"

#include <array>
#include <iomanip>
#include <sstream>

namespace karyo::emu_detail {

namespace {

constexpr size_t kPageSize = 0x1000;
constexpr uint64_t kPageMask = ~0xFFFULL;

constexpr size_t kExcRecord64Size = 0x98;
constexpr size_t kContext64Size = 0x4D0;
constexpr size_t kExcPtrs64Size = 0x10;
constexpr uint32_t kContextFlags64 = make_u32(0x0010, 0x001F);

constexpr size_t kExcRecord32Size = 0x50;
constexpr size_t kContext32Size = 0x2CC;
constexpr size_t kExcPtrs32Size = 0x08;
constexpr uint32_t kContextFlags32 = make_u32(0x0001, 0x003F);

constexpr uint32_t kExceptionContinueSearch = 0;
constexpr uint32_t kExceptionContinueExecution = 0xFFFFFFFFU;
constexpr uint32_t kSehContinueExecution = 0;
constexpr uint32_t kSehContinueSearch = 1;
constexpr uint32_t kSehEndOfChain = 0xFFFFFFFFU;
constexpr size_t kMaxSehChainDepth = 64;

constexpr uint64_t kEflagsTfMask = 0x100ULL;
constexpr uint64_t kEflagsRfMask = 0x10000ULL;
constexpr uint64_t kDr6BsMask = 1ULL << 14;

constexpr std::array<const char*, 16> kX64CtxGprs = {
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
};
constexpr std::array<const char*, 6> kX86CtxGprs = {"edi", "esi", "ebx", "edx", "ecx", "eax"};

template <typename T>
void write_le(uint8_t* dst, T v) {
  for (size_t i = 0; i < sizeof(T); ++i)
    dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFU);
}

template <typename T>
T read_le(const uint8_t* src) {
  T v = 0;
  for (size_t i = 0; i < sizeof(T); ++i)
    v |= static_cast<T>(src[i]) << (i * 8);
  return v;
}

template <typename T>
bool read_guest(const GuestMemMutator& mem, VA va, T& out) {
  std::array<uint8_t, sizeof(T)> buf{};
  if (mem.read(mask_va(mem.arch(), va), buf.data(), buf.size()) != KARYO_UC_ERR_OK) return false;
  out = read_le<T>(buf.data());
  return true;
}

template <typename T>
uc_err write_guest(GuestMemMutator& mem, VA va, T v) {
  std::array<uint8_t, sizeof(T)> buf{};
  write_le<T>(buf.data(), v);
  return mem.write(mask_va(mem.arch(), va), buf.data(), buf.size());
}

uint64_t read_eflags(uc_engine* uc, Arch arch, const std::vector<RegMapEntry>& rtable) {
  uint64_t efl = 0;
  if (uc && uc_reg_read(uc, KARYO_UC_REG_EFLAGS, &efl) == KARYO_UC_ERR_OK) {
    return (arch == Arch::X86) ? (efl & 0xFFFFFFFFULL) : efl;
  }
  return read_reg_by_name(uc, arch, rtable, "eflags");
}

uint32_t read_uc_u32(uc_engine* uc, int reg_id, uint32_t mask = 0xFFFFFFFFU) {
  uint64_t v = 0;
  return (uc && uc_reg_read(uc, reg_id, &v) == KARYO_UC_ERR_OK) ? (static_cast<uint32_t>(v) & mask) : 0;
}

void write_reg_tracked(GuestMemMutator& mem, Arch arch, const std::vector<RegMapEntry>& rtable, std::string_view name,
                       uint64_t value) {
  if (!write_reg_by_name(mem.uc(), arch, rtable, name, value)) {
    if (name == "rip" || name == "eip") {
      write_pc(mem.uc(), arch, value);
    } else if (name == "eflags" || name == "rflags") {
      uint64_t efl = value;
      uc_reg_write(mem.uc(), KARYO_UC_REG_EFLAGS, &efl);
    }
  }
  mem.note_reg_write(name, value);
}

void write_xmm_tracked(GuestMemMutator& mem, Arch arch, const std::vector<RegMapEntry>& rtable, int idx, uint64_t lo,
                       uint64_t hi) {
  const std::string lo_name = "xmm" + std::to_string(idx);
  const std::string hi_name = lo_name + "_hi";
  if (!write_reg_by_name(mem.uc(), arch, rtable, lo_name, lo) ||
      !write_reg_by_name(mem.uc(), arch, rtable, hi_name, hi)) {
    uint64_t xmm[2] = {lo, hi};
    uc_reg_write(mem.uc(), KARYO_UC_REG_XMM0 + idx, xmm);
  }
  mem.note_reg_write(lo_name, lo);
  mem.note_reg_write(hi_name, hi);
}

VA teb_base_x86(uc_engine* uc) {
  uint64_t fs_base = 0;
  if (uc && uc_reg_read(uc, KARYO_UC_REG_FS_BASE, &fs_base) == KARYO_UC_ERR_OK && fs_base != 0) {
    return fs_base & 0xFFFFFFFFULL;
  }
  return MicroEmulator::kTebBase32;
}

bool has_mem_fault_params(uint32_t code) {
  return code == ntstatus::kAccessViolation || code == ntstatus::kGuardPageViolation;
}

const char* ntstatus_name(uint32_t code) {
  if (code == ntstatus::kAccessViolation) return "STATUS_ACCESS_VIOLATION";
  if (code == ntstatus::kGuardPageViolation) return "STATUS_GUARD_PAGE_VIOLATION";
  if (code == ntstatus::kBreakpoint) return "STATUS_BREAKPOINT";
  if (code == ntstatus::kSingleStep) return "STATUS_SINGLE_STEP";
  if (code == ntstatus::kIllegalInstruction) return "STATUS_ILLEGAL_INSTRUCTION";
  if (code == ntstatus::kIntegerDivideByZero) return "STATUS_INTEGER_DIVIDE_BY_ZERO";
  if (code == ntstatus::kIntegerOverflow) return "STATUS_INTEGER_OVERFLOW";
  if (code == ntstatus::kArrayBoundsExceeded) return "STATUS_ARRAY_BOUNDS_EXCEEDED";
  if (code == ntstatus::kStackBufferOverrun) return "STATUS_STACK_BUFFER_OVERRUN";
  return "STATUS_UNKNOWN";
}

std::string format_hex(uint64_t v) {
  std::ostringstream oss;
  oss << "0x" << std::hex << v;
  return oss.str();
}

void intr_hook_cb(uc_engine*, uint32_t intno, void* ud) {
  static_cast<SehDispatcher*>(ud)->on_intr(intno);
}
bool insn_invalid_hook_cb(uc_engine*, void* ud) {
  return static_cast<SehDispatcher*>(ud)->on_insn_invalid();
}
bool mem_fault_hook_cb(uc_engine*, int t, uint64_t a, int sz, int64_t, void* ud) {
  return static_cast<SehDispatcher*>(ud)->on_mem_fault(t, a, sz);
}
void trampoline_hook_cb(uc_engine*, uint64_t, uint32_t, void* ud) {
  static_cast<SehDispatcher*>(ud)->on_trampoline_hit();
}
void hw_bp_hook_cb(uc_engine*, uint64_t a, uint32_t, void* ud) {
  static_cast<SehDispatcher*>(ud)->on_hw_bp_hit(static_cast<VA>(a));
}

bool advance_handler_chain(Arch arch, const GuestMemMutator& mem, uint8_t& stage, size_t& veh_index, VA& seh_node_va,
                           const std::function<VA(size_t)>& veh_at, size_t veh_count, VA uef_va, VA& out_handler,
                           std::string& out_kind) {
  out_handler = 0;
  if (stage == 0) {
    while (veh_index < veh_count) {
      if (const VA h = veh_at(veh_index++); h != 0) {
        out_handler = h;
        out_kind = "veh";
        return true;
      }
    }
    if (arch == Arch::X86) {
      stage = 1;
      veh_index = 0;
      uint32_t head = 0;
      seh_node_va =
          (read_guest<uint32_t>(mem, teb_base_x86(mem.uc()), head) && head != 0 && head != kSehEndOfChain) ? head : 0;
    } else {
      stage = 2;
    }
  }
  if (stage == 1) {
    while (seh_node_va != 0 && seh_node_va != kSehEndOfChain && veh_index < kMaxSehChainDepth) {
      uint32_t h32 = 0;
      if (!read_guest<uint32_t>(mem, seh_node_va + 4, h32)) break;
      ++veh_index;
      if (h32 != 0 && h32 != kSehEndOfChain) {
        out_handler = h32;
        out_kind = "seh";
        return true;
      }
      uint32_t next_node = 0;
      if (!read_guest<uint32_t>(mem, seh_node_va, next_node) || next_node == 0 || next_node == kSehEndOfChain ||
          next_node == seh_node_va) {
        break;
      }
      seh_node_va = next_node;
    }
    stage = 2;
    seh_node_va = 0;
  }
  if (stage == 2 && uef_va != 0) {
    out_handler = uef_va;
    out_kind = "uef";
    return true;
  }
  return false;
}

bool setup_handler_call_frame(Arch arch, GuestMemMutator& mem, const std::vector<RegMapEntry>& rtable, VA trampoline_va,
                              bool is_seh, VA exc_ptrs_va, VA exc_record_va, VA context_va, VA seh_node_va,
                              VA handler_va, std::string& out_err) {
  const uint64_t live_eflags = read_eflags(mem.uc(), arch, rtable);
  if ((live_eflags & kEflagsTfMask) != 0) {
    write_reg_tracked(mem, arch, rtable, "eflags", live_eflags & ~kEflagsTfMask);
  }
  if (arch == Arch::X86_64) {
    const VA shadow_base = exc_ptrs_va - 0x20;
    const std::array<uint8_t, 0x20> zeros{};
    uc_err err = mem.write(shadow_base, zeros.data(), zeros.size());
    const VA new_rsp = shadow_base - 8;
    if (err == KARYO_UC_ERR_OK) err = write_guest<uint64_t>(mem, new_rsp, trampoline_va);
    if (err != KARYO_UC_ERR_OK) {
      out_err = std::string("SehDispatcher: failed to build x64 handler call frame: ") + uc_strerror(err);
      return false;
    }
    write_reg_tracked(mem, Arch::X86_64, rtable, "rsp", new_rsp);
    write_reg_tracked(mem, Arch::X86_64, rtable, "rcx", exc_ptrs_va);
    write_reg_tracked(mem, Arch::X86_64, rtable, "rip", handler_va);
    return true;
  }
  if (is_seh) {
    const VA disp_ctx_va = (exc_ptrs_va - 0x10) & ~0xFULL;
    const std::array<uint8_t, 0x10> zeros{};
    uc_err err = mem.write(disp_ctx_va, zeros.data(), zeros.size());
    const std::array<uint32_t, 5> words = {
        static_cast<uint32_t>(trampoline_va), static_cast<uint32_t>(exc_record_va), static_cast<uint32_t>(seh_node_va),
        static_cast<uint32_t>(context_va),    static_cast<uint32_t>(disp_ctx_va),
    };
    const VA new_esp = disp_ctx_va - 20;
    for (size_t i = 0; i < words.size() && err == KARYO_UC_ERR_OK; ++i) {
      err = write_guest<uint32_t>(mem, new_esp + static_cast<VA>(i * 4), words[i]);
    }
    if (err != KARYO_UC_ERR_OK) {
      out_err = std::string("SehDispatcher: failed to build x86 SEH call frame: ") + uc_strerror(err);
      return false;
    }
    write_reg_tracked(mem, Arch::X86, rtable, "esp", new_esp);
    write_reg_tracked(mem, Arch::X86, rtable, "eip", handler_va);
    return true;
  }
  const VA new_esp = exc_ptrs_va - 8;
  uc_err err = write_guest<uint32_t>(mem, new_esp, static_cast<uint32_t>(trampoline_va));
  if (err == KARYO_UC_ERR_OK) err = write_guest<uint32_t>(mem, new_esp + 4, static_cast<uint32_t>(exc_ptrs_va));
  if (err != KARYO_UC_ERR_OK) {
    out_err = std::string("SehDispatcher: failed to build x86 VEH/UEF call frame: ") + uc_strerror(err);
    return false;
  }
  write_reg_tracked(mem, Arch::X86, rtable, "esp", new_esp);
  write_reg_tracked(mem, Arch::X86, rtable, "eip", handler_va);
  return true;
}

}  // namespace

SehDispatcher::SehDispatcher(Arch arch, GuestMemMutator& mem, const std::vector<RegMapEntry>& rtable,
                             const PEImage& image, const Win32EnvConfig& cfg)
    : arch_(arch), mem_(mem), rtable_(rtable), image_(image), cfg_(cfg) {}

SehDispatcher::~SehDispatcher() {
  if (!mem_.uc()) return;
  for (uc_hook& h : dr_hooks_) {
    if (h != 0) uc_hook_del(mem_.uc(), h);
  }
  for (uc_hook h : installed_hooks_) {
    if (h != 0) uc_hook_del(mem_.uc(), h);
  }
}

bool SehDispatcher::initialize_from_fork_state(const SehForkState& state, std::string& out_err) {
  trampoline_va_ = mask_va(arch_, state.trampoline_va);
  if (trampoline_va_ == 0) {
    out_err = "SehDispatcher::initialize_from_fork_state: missing trampoline VA";
    return false;
  }
  next_veh_handle_ = state.next_veh_handle;
  veh_handlers_ = state.veh_handlers;
  unhandled_filter_va_ = state.unhandled_filter_va;
  active_frames_ = state.active_frames;
  guard_pages_ = state.guard_pages;
  dr_addrs_ = state.dr_addrs;
  dr6_ = state.dr6;
  dr7_ = state.dr7;
  total_exceptions_ = state.total_exceptions;
  refresh_hw_bp_hooks();
  return true;
}

SehDispatcher::SehForkState SehDispatcher::capture_fork_state() const {
  return SehForkState{trampoline_va_, next_veh_handle_, veh_handlers_, unhandled_filter_va_,
                      active_frames_, guard_pages_,     dr_addrs_,     dr6_,
                      dr7_,           total_exceptions_};
}

bool SehDispatcher::initialize(const std::function<std::optional<VA>(size_t, uint32_t)>& alloc_page_fn,
                               std::string& out_err) {
  if (!alloc_page_fn) {
    out_err = "SehDispatcher::initialize: null allocator callback";
    return false;
  }
  auto page_va = alloc_page_fn(kPageSize, KARYO_UC_PROT_READ | KARYO_UC_PROT_EXEC);
  if (!page_va || *page_va == 0) {
    out_err = "SehDispatcher::initialize: failed to allocate trampoline page";
    return false;
  }
  trampoline_va_ = mask_va(arch_, *page_va);
  const std::array<uint8_t, 2> stub = {0x90, 0xC3};
  uc_err err = mem_.write(trampoline_va_, stub.data(), stub.size());
  if (err != KARYO_UC_ERR_OK) {
    out_err = std::string("SehDispatcher::initialize: failed to write trampoline stub: ") + uc_strerror(err);
    return false;
  }
  return true;
}

bool SehDispatcher::install_hooks(std::string& out_err) {
  if (!cfg_.enable_seh_veh) return true;
  if (!mem_.uc() || trampoline_va_ == 0) {
    out_err = "SehDispatcher::install_hooks: engine or trampoline not initialized";
    return false;
  }
  auto add_hook = [&](int type, void* cb, uint64_t begin, uint64_t end, const char* label) -> bool {
    uc_hook hh = 0;
    uc_err err = uc_hook_add(mem_.uc(), &hh, type, cb, this, begin, end);
    if (err != KARYO_UC_ERR_OK) {
      out_err = std::string("SehDispatcher::install_hooks: ") + label + " failed: " + uc_strerror(err);
      return false;
    }
    installed_hooks_.push_back(hh);
    return true;
  };
  const int mem_fault_mask = KARYO_UC_HOOK_MEM_READ_UNMAPPED | KARYO_UC_HOOK_MEM_WRITE_UNMAPPED |
                             KARYO_UC_HOOK_MEM_FETCH_UNMAPPED | KARYO_UC_HOOK_MEM_READ_PROT |
                             KARYO_UC_HOOK_MEM_WRITE_PROT | KARYO_UC_HOOK_MEM_FETCH_PROT;
  return add_hook(KARYO_UC_HOOK_INTR, reinterpret_cast<void*>(&intr_hook_cb), 1, 0, "intr") &&
         add_hook(KARYO_UC_HOOK_INSN_INVALID, reinterpret_cast<void*>(&insn_invalid_hook_cb), 1, 0, "insn_invalid") &&
         add_hook(mem_fault_mask, reinterpret_cast<void*>(&mem_fault_hook_cb), 1, 0, "mem_fault") &&
         add_hook(KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&trampoline_hook_cb), trampoline_va_, trampoline_va_,
                  "trampoline");
}

uint64_t SehDispatcher::add_vectored_handler(bool first, VA handler_va) {
  const VA masked = mask_va(arch_, handler_va);
  if (masked == 0) return 0;
  const uint64_t handle = next_veh_handle_++;
  if (first) {
    veh_handlers_.insert(veh_handlers_.begin(), VehEntry{handle, masked});
    for (auto& frame : active_frames_) {
      if (frame.stage == ActiveFrame::Stage::Veh) ++frame.veh_index;
    }
  } else {
    veh_handlers_.push_back(VehEntry{handle, masked});
  }
  return handle;
}

bool SehDispatcher::remove_vectored_handler(uint64_t handle) {
  for (size_t i = 0; i < veh_handlers_.size(); ++i) {
    if (veh_handlers_[i].handle == handle) {
      veh_handlers_.erase(veh_handlers_.begin() + static_cast<std::ptrdiff_t>(i));
      for (auto& frame : active_frames_) {
        if (frame.stage == ActiveFrame::Stage::Veh && i < frame.veh_index) --frame.veh_index;
      }
      return true;
    }
  }
  return false;
}

VA SehDispatcher::set_unhandled_exception_filter(VA handler_va) {
  const VA prev = unhandled_filter_va_;
  unhandled_filter_va_ = mask_va(arch_, handler_va);
  return prev;
}

void SehDispatcher::rtl_unwind_x86(VA target_frame, VA target_ip, VA exception_record_va, uint32_t return_value) {
  (void)target_ip;
  (void)exception_record_va;
  (void)return_value;
  if (arch_ != Arch::X86) return;
  const VA teb_va = teb_base_x86(mem_.uc());
  uint32_t cur = 0;
  if (!read_guest<uint32_t>(mem_, teb_va, cur)) return;
  const uint32_t target32 = static_cast<uint32_t>(target_frame);
  for (size_t steps = 0; steps < kMaxSehChainDepth; ++steps) {
    if (cur == 0 || cur == kSehEndOfChain || cur == target32) break;
    uint32_t next = 0;
    if (!read_guest<uint32_t>(mem_, cur, next) || next == cur) break;
    cur = next;
  }
  write_guest<uint32_t>(mem_, teb_va, cur);
}

void SehDispatcher::set_guard_pages(VA page_start, size_t size, uint32_t base_uc_prot, bool is_guard) {
  if (size == 0) return;
  const VA start_va = mask_va(arch_, page_start);
  const VA aligned = start_va & kPageMask;
  const size_t num_pages = static_cast<size_t>(((start_va - aligned) + size + kPageSize - 1) / kPageSize);
  for (size_t i = 0; i < num_pages; ++i) {
    const VA page_va = mask_va(arch_, aligned + static_cast<VA>(i) * kPageSize);
    if (is_guard) {
      guard_pages_[page_va] = base_uc_prot;
    } else {
      guard_pages_.erase(page_va);
    }
  }
}

bool SehDispatcher::consume_guard_page(VA fault_va, uint32_t& restored_prot) {
  const VA page_va = mask_va(arch_, fault_va) & kPageMask;
  auto it = guard_pages_.find(page_va);
  if (it == guard_pages_.end()) return false;
  restored_prot = it->second;
  guard_pages_.erase(it);
  if (win32_env_) win32_env_->on_guard_page_consumed(page_va, restored_prot);
  return true;
}

void SehDispatcher::sync_debug_regs_from_context() {
  refresh_hw_bp_hooks();
}

bool SehDispatcher::apply_context_record(VA context_va, VA& out_next_pc) {
  const VA va = mask_va(arch_, context_va);
  if (va == 0) return false;
  if (arch_ == Arch::X86_64) {
    uint64_t next_rip = 0;
    if (!read_guest<uint64_t>(mem_, va + 0xF8, next_rip)) return false;
    reload_context_x64(va);
    sync_debug_regs_from_context();
    prune_stale_frames(mask_va(arch_, read_reg_by_name(mem_.uc(), arch_, rtable_, "rsp")));
    out_next_pc = mask_va(arch_, next_rip);
    return true;
  }
  uint32_t next_eip = 0;
  if (!read_guest<uint32_t>(mem_, va + 0xB8, next_eip)) return false;
  reload_context_x86(va);
  sync_debug_regs_from_context();
  prune_stale_frames(mask_va(arch_, read_reg_by_name(mem_.uc(), arch_, rtable_, "esp")));
  out_next_pc = mask_va(arch_, next_eip);
  return true;
}

SehDispatcher::DispatchOutcome SehDispatcher::take_pending() {
  if (pending_guard_restore_.has_value()) {
    const auto [page_va, restored_prot] = *pending_guard_restore_;
    pending_guard_restore_.reset();
    if (mem_.uc()) uc_mem_protect(mem_.uc(), mask_va(arch_, page_va), kPageSize, restored_prot);
  }
  DispatchOutcome out = std::move(pending_);
  pending_ = DispatchOutcome{};
  return out;
}

void SehDispatcher::on_intr(uint32_t intno) {
  if (fault_latched_) return;
  fault_latched_ = true;
  const VA raw_pc = mask_va(arch_, read_pc(mem_.uc(), arch_));
  const uint64_t step = step_fn_ ? step_fn_() : 0;
  switch (intno) {
    case 0:
      dispatch_exception(ntstatus::kIntegerDivideByZero, raw_pc, 0, 0);
      return;
    case 1: {
      const uint64_t efl = read_eflags(mem_.uc(), arch_, rtable_);
      if ((efl & kEflagsTfMask) != 0) {
        dr6_ |= kDr6BsMask;
        write_reg_tracked(mem_, arch_, rtable_, "eflags", efl & ~kEflagsTfMask);
      }
      dispatch_exception(ntstatus::kSingleStep, raw_pc, 0, 0);
      return;
    }
    case 3:
      dispatch_exception(ntstatus::kBreakpoint, (raw_pc > 0) ? mask_va(arch_, raw_pc - 1) : 0, 0, 0);
      return;
    case 4:
      dispatch_exception(ntstatus::kIntegerOverflow, raw_pc, 0, 0);
      return;
    case 5:
      dispatch_exception(ntstatus::kArrayBoundsExceeded, raw_pc, 0, 0);
      return;
    case 0x29: {
      const VA ff_pc = (raw_pc >= 2) ? mask_va(arch_, raw_pc - 2) : raw_pc;
      exceptions_.push_back(
          Win32ExceptionEvent{step, ntstatus::kStackBufferOverrun, ff_pc, 0, 0, 0, false, "fastfail"});
      pending_ = DispatchOutcome{false, true, true, 0, "Fastfail (int 0x29)"};
      uc_emu_stop(mem_.uc());
      return;
    }
    default:
      exceptions_.push_back(Win32ExceptionEvent{step, 0, raw_pc, 0, 0, 0, false, "unhandled"});
      pending_ = DispatchOutcome{false, true, false, 0,
                                 "Unhandled interrupt " + format_hex(intno) + " at " + format_hex(raw_pc)};
      uc_emu_stop(mem_.uc());
      return;
  }
}

bool SehDispatcher::on_insn_invalid() {
  if (fault_latched_) return false;
  fault_latched_ = true;
  dispatch_exception(ntstatus::kIllegalInstruction, mask_va(arch_, read_pc(mem_.uc(), arch_)), 0, 0);
  return false;
}

bool SehDispatcher::on_mem_fault(int mem_type, uint64_t address, int size) {
  (void)size;
  if (fault_latched_) return false;
  fault_latched_ = true;
  uint32_t access_type = 0;
  if (mem_type == KARYO_UC_MEM_WRITE_UNMAPPED || mem_type == KARYO_UC_MEM_WRITE_PROT) {
    access_type = 1;
  } else if (mem_type == KARYO_UC_MEM_FETCH_UNMAPPED || mem_type == KARYO_UC_MEM_FETCH_PROT) {
    access_type = 8;
  }
  const VA exc_addr = mask_va(arch_, read_pc(mem_.uc(), arch_));
  const VA fault_addr = mask_va(arch_, address);
  const bool is_guard = guard_pages_.find(fault_addr & kPageMask) != guard_pages_.end();
  dispatch_exception(is_guard ? ntstatus::kGuardPageViolation : ntstatus::kAccessViolation, exc_addr, fault_addr,
                     access_type);
  return false;
}

void SehDispatcher::on_hw_bp_hit(VA pc) {
  if (fault_latched_) return;
  const VA hit_pc = mask_va(arch_, pc);
  const uint64_t eflags = read_eflags(mem_.uc(), arch_, rtable_);
  if ((eflags & kEflagsRfMask) != 0) {
    write_reg_tracked(mem_, arch_, rtable_, "eflags", eflags & ~kEflagsRfMask);
    return;
  }
  uint64_t matched = 0;
  for (size_t i = 0; i < 4; ++i) {
    const bool en = (dr7_ & (3ULL << (2 * i))) != 0;
    const uint64_t rw = (dr7_ >> (16 + 4 * i)) & 3ULL;
    if (en && rw == 0 && mask_va(arch_, dr_addrs_[i]) == hit_pc) matched |= (1ULL << i);
  }
  if (matched == 0) return;
  fault_latched_ = true;
  dr6_ |= matched;
  dispatch_exception(ntstatus::kSingleStep, hit_pc, 0, 0);
}

void SehDispatcher::on_trampoline_hit() {
  if (pending_.dispatched || pending_.fatal) return;
  const VA current_sp =
      mask_va(arch_, read_reg_by_name(mem_.uc(), arch_, rtable_, arch_ == Arch::X86_64 ? "rsp" : "esp"));
  prune_stale_frames(current_sp);
  if (active_frames_.empty()) {
    pending_ =
        DispatchOutcome{false, true, false, 0, "SehDispatcher: trampoline reached with no active exception frame"};
    uc_emu_stop(mem_.uc());
    return;
  }

  ActiveFrame& frame = active_frames_.back();
  const uint32_t ret =
      static_cast<uint32_t>(read_reg_by_name(mem_.uc(), arch_, rtable_, arch_ == Arch::X86_64 ? "rax" : "eax"));
  const uint64_t step = step_fn_ ? step_fn_() : 0;

  auto fail_unhandled = [&]() {
    const ActiveFrame copy = frame;
    active_frames_.pop_back();
    exceptions_.push_back(Win32ExceptionEvent{step, copy.code, copy.exception_address, copy.fault_address,
                                              copy.access_type, 0, false, "unhandled"});
    pending_ = DispatchOutcome{false, true, false, 0,
                               format_unhandled_error(copy.code, copy.exception_address, copy.fault_address)};
    uc_emu_stop(mem_.uc());
  };

  auto resume_from_context = [&](const std::string& label) {
    const VA context_va = frame.context_va;
    VA next_pc = 0;
    if (arch_ == Arch::X86_64) {
      read_guest<uint64_t>(mem_, context_va + 0xF8, next_pc);
    } else {
      uint32_t eip32 = 0;
      read_guest<uint32_t>(mem_, context_va + 0xB8, eip32);
      next_pc = eip32;
    }
    next_pc = mask_va(arch_, next_pc);
    auto apply_fn = [&]() {
      if (arch_ == Arch::X86_64) {
        reload_context_x64(context_va);
      } else {
        reload_context_x86(context_va);
      }
      sync_debug_regs_from_context();
      if (!active_frames_.empty()) active_frames_.pop_back();
    };
    if (event_hook_) {
      event_hook_(trampoline_va_, next_pc, false, true, label, apply_fn);
    } else {
      apply_fn();
    }
    pending_ = DispatchOutcome{true, false, false, next_pc, ""};
    uc_emu_stop(mem_.uc());
  };

  if (frame.stage == ActiveFrame::Stage::Veh || frame.stage == ActiveFrame::Stage::Uef) {
    if (ret == kExceptionContinueExecution) {
      resume_from_context(frame.stage == ActiveFrame::Stage::Veh ? "veh_continue" : "uef_continue");
      return;
    }
    if (ret == kExceptionContinueSearch && frame.stage == ActiveFrame::Stage::Veh && invoke_next_handler(frame)) {
      uc_emu_stop(mem_.uc());
      return;
    }
    fail_unhandled();
    return;
  }

  if (ret == kSehContinueExecution) {
    resume_from_context("seh_continue");
    return;
  }
  if (ret == kSehContinueSearch) {
    uint32_t next_node = 0;
    if (!read_guest<uint32_t>(mem_, frame.seh_node_va, next_node) || next_node == 0 || next_node == kSehEndOfChain ||
        next_node == frame.seh_node_va || frame.veh_index >= kMaxSehChainDepth) {
      frame.stage = ActiveFrame::Stage::Uef;
      frame.seh_node_va = 0;
    } else {
      frame.seh_node_va = next_node;
    }
    if (invoke_next_handler(frame)) {
      uc_emu_stop(mem_.uc());
      return;
    }
  }
  fail_unhandled();
}

void SehDispatcher::dispatch_exception(uint32_t code, VA exc_addr, VA fault_addr, uint32_t access_type) {
  const uint64_t step = step_fn_ ? step_fn_() : 0;

  uint32_t guard_restored_prot = 0;
  const bool has_guard = (code == ntstatus::kGuardPageViolation) && consume_guard_page(fault_addr, guard_restored_prot);
  const VA guard_page_va = mask_va(arch_, fault_addr) & kPageMask;

  ++total_exceptions_;
  if (cfg_.max_exceptions > 0 && total_exceptions_ > cfg_.max_exceptions) {
    if (has_guard) pending_guard_restore_ = std::make_pair(guard_page_va, guard_restored_prot);
    exceptions_.push_back(Win32ExceptionEvent{step, code, exc_addr, fault_addr, access_type, 0, false, "unhandled"});
    pending_ = DispatchOutcome{
        false, true, false, 0,
        "Maximum exception limit (" + std::to_string(cfg_.max_exceptions) + ") exceeded at " + format_hex(exc_addr)};
    uc_emu_stop(mem_.uc());
    return;
  }

  prune_stale_frames(
      mask_va(arch_, read_reg_by_name(mem_.uc(), arch_, rtable_, arch_ == Arch::X86_64 ? "rsp" : "esp")));

  ActiveFrame frame{};
  frame.code = code;
  frame.exception_address = mask_va(arch_, exc_addr);
  frame.fault_address = mask_va(arch_, fault_addr);
  frame.access_type = access_type;

  VA handler_va = 0;
  std::string kind;
  uint8_t stage_u8 = static_cast<uint8_t>(frame.stage);
  const bool found = advance_handler_chain(
      arch_, mem_, stage_u8, frame.veh_index, frame.seh_node_va,
      [this](size_t i) { return veh_handlers_[i].handler_va; }, veh_handlers_.size(), unhandled_filter_va_, handler_va,
      kind);
  frame.stage = static_cast<ActiveFrame::Stage>(stage_u8);

  if (!found) {
    if (has_guard) pending_guard_restore_ = std::make_pair(guard_page_va, guard_restored_prot);
    if (code == ntstatus::kSingleStep) {
      const uint64_t eflags = read_eflags(mem_.uc(), arch_, rtable_);
      if ((eflags & kEflagsTfMask) != 0) write_reg_tracked(mem_, arch_, rtable_, "eflags", eflags & ~kEflagsTfMask);
    }
    exceptions_.push_back(Win32ExceptionEvent{step, code, exc_addr, fault_addr, access_type, 0, false, "unhandled"});
    pending_ = DispatchOutcome{false, true, false, 0, format_unhandled_error(code, exc_addr, fault_addr)};
    uc_emu_stop(mem_.uc());
    return;
  }

  frame.current_handler_va = handler_va;
  bool setup_ok = true;
  std::string setup_err;
  auto apply_fn = [&]() {
    // Defer the actual `uc_mem_protect` until `take_pending()` after `uc_emu_start` returns so
    // trailing bytes of a cross-page faulting store cannot commit to the guarded page mid-fault.
    if (has_guard) {
      pending_guard_restore_ = std::make_pair(guard_page_va, guard_restored_prot);
      mem_.note_deferred_protect(guard_page_va, kPageSize, guard_restored_prot);
    }
    if (code == ntstatus::kSingleStep) {
      const uint64_t eflags = read_eflags(mem_.uc(), arch_, rtable_);
      if ((eflags & kEflagsTfMask) != 0) write_reg_tracked(mem_, arch_, rtable_, "eflags", eflags & ~kEflagsTfMask);
    }
    setup_ok = (arch_ == Arch::X86_64) ? build_exception_frame_x64(frame, setup_err)
                                       : build_exception_frame_x86(frame, setup_err);
    if (!setup_ok) return;
    setup_ok = setup_handler_call_frame(arch_, mem_, rtable_, trampoline_va_, frame.stage == ActiveFrame::Stage::Seh,
                                        frame.exc_ptrs_va, frame.exc_record_va, frame.context_va, frame.seh_node_va,
                                        handler_va, setup_err);
    if (setup_ok) active_frames_.push_back(frame);
  };
  if (event_hook_) {
    event_hook_(frame.exception_address, handler_va, true, false, "exc_" + kind, apply_fn);
  } else {
    apply_fn();
  }

  if (!setup_ok) {
    exceptions_.push_back(Win32ExceptionEvent{step, code, exc_addr, fault_addr, access_type, 0, false, "unhandled"});
    pending_ = DispatchOutcome{false, true, false, 0, setup_err};
    uc_emu_stop(mem_.uc());
    return;
  }

  exceptions_.push_back(Win32ExceptionEvent{step, code, frame.exception_address, frame.fault_address, access_type,
                                            handler_va, true, kind});
  pending_ = DispatchOutcome{true, false, false, handler_va, ""};
  uc_emu_stop(mem_.uc());
}

bool SehDispatcher::invoke_next_handler(ActiveFrame& frame) {
  VA handler_va = 0;
  std::string kind;
  uint8_t stage_u8 = static_cast<uint8_t>(frame.stage);
  const bool found = advance_handler_chain(
      arch_, mem_, stage_u8, frame.veh_index, frame.seh_node_va,
      [this](size_t i) { return veh_handlers_[i].handler_va; }, veh_handlers_.size(), unhandled_filter_va_, handler_va,
      kind);
  frame.stage = static_cast<ActiveFrame::Stage>(stage_u8);
  if (!found) return false;

  frame.current_handler_va = handler_va;
  bool setup_ok = true;
  std::string setup_err;
  auto apply_fn = [&]() {
    setup_ok = setup_handler_call_frame(arch_, mem_, rtable_, trampoline_va_, frame.stage == ActiveFrame::Stage::Seh,
                                        frame.exc_ptrs_va, frame.exc_record_va, frame.context_va, frame.seh_node_va,
                                        handler_va, setup_err);
  };
  if (event_hook_) {
    event_hook_(trampoline_va_, handler_va, false, true, "exc_search_" + kind, apply_fn);
  } else {
    apply_fn();
  }

  const uint64_t step = step_fn_ ? step_fn_() : 0;
  if (!setup_ok) {
    exceptions_.push_back(Win32ExceptionEvent{step, frame.code, frame.exception_address, frame.fault_address,
                                              frame.access_type, 0, false, "unhandled"});
    pending_ = DispatchOutcome{false, true, false, 0, setup_err};
    return true;
  }
  exceptions_.push_back(Win32ExceptionEvent{step, frame.code, frame.exception_address, frame.fault_address,
                                            frame.access_type, handler_va, true, kind});
  pending_ = DispatchOutcome{true, false, false, handler_va, ""};
  return true;
}

bool SehDispatcher::build_exception_frame_x64(ActiveFrame& frame, std::string& out_err) {
  const VA orig_rsp = read_reg_by_name(mem_.uc(), Arch::X86_64, rtable_, "rsp");
  if (orig_rsp < 0x800) {
    out_err = "SehDispatcher: insufficient stack space for x64 exception frame";
    return false;
  }
  VA cursor = (orig_rsp - 0x80 - kContext64Size) & ~0xFULL;
  frame.context_va = cursor;
  cursor = (cursor - kExcRecord64Size) & ~0xFULL;
  frame.exc_record_va = cursor;
  cursor = (cursor - kExcPtrs64Size) & ~0xFULL;
  frame.exc_ptrs_va = cursor;
  frame.frame_sp = frame.context_va;

  std::array<uint8_t, kExcRecord64Size> exc_rec{};
  write_le<uint32_t>(exc_rec.data() + 0x00, frame.code);
  write_le<uint64_t>(exc_rec.data() + 0x10, frame.exception_address);
  if (has_mem_fault_params(frame.code)) {
    write_le<uint32_t>(exc_rec.data() + 0x18, 2);
    write_le<uint64_t>(exc_rec.data() + 0x20, frame.access_type);
    write_le<uint64_t>(exc_rec.data() + 0x28, frame.fault_address);
  }

  std::array<uint8_t, kContext64Size> ctx{};
  write_le<uint32_t>(ctx.data() + 0x30, kContextFlags64);
  write_le<uint32_t>(ctx.data() + 0x34, read_uc_u32(mem_.uc(), KARYO_UC_REG_MXCSR));
  const std::array<int, 6> seg_ids = {KARYO_UC_REG_CS, KARYO_UC_REG_DS, KARYO_UC_REG_ES,
                                      KARYO_UC_REG_FS, KARYO_UC_REG_GS, KARYO_UC_REG_SS};
  for (size_t i = 0; i < seg_ids.size(); ++i) {
    write_le<uint16_t>(ctx.data() + 0x38 + i * 2, static_cast<uint16_t>(read_uc_u32(mem_.uc(), seg_ids[i], 0xFFFFU)));
  }
  write_le<uint32_t>(ctx.data() + 0x44, static_cast<uint32_t>(read_eflags(mem_.uc(), Arch::X86_64, rtable_)));
  for (size_t i = 0; i < 4; ++i)
    write_le<uint64_t>(ctx.data() + 0x48 + i * 8, dr_addrs_[i]);
  write_le<uint64_t>(ctx.data() + 0x68, dr6_);
  write_le<uint64_t>(ctx.data() + 0x70, dr7_);
  for (size_t i = 0; i < kX64CtxGprs.size(); ++i) {
    write_le<uint64_t>(ctx.data() + 0x78 + i * 8,
                       (i == 4) ? orig_rsp : read_reg_by_name(mem_.uc(), Arch::X86_64, rtable_, kX64CtxGprs[i]));
  }
  write_le<uint64_t>(ctx.data() + 0xF8, frame.exception_address);
  for (int i = 0; i < 16; ++i) {
    uint64_t xmm[2] = {0, 0};
    uc_reg_read(mem_.uc(), KARYO_UC_REG_XMM0 + i, xmm);
    write_le<uint64_t>(ctx.data() + 0x1A0 + static_cast<size_t>(i) * 0x10, xmm[0]);
    write_le<uint64_t>(ctx.data() + 0x1A0 + static_cast<size_t>(i) * 0x10 + 8, xmm[1]);
  }

  std::array<uint8_t, kExcPtrs64Size> exc_ptrs{};
  write_le<uint64_t>(exc_ptrs.data() + 0x00, frame.exc_record_va);
  write_le<uint64_t>(exc_ptrs.data() + 0x08, frame.context_va);

  uc_err err = mem_.write(frame.context_va, ctx.data(), ctx.size());
  if (err == KARYO_UC_ERR_OK) err = mem_.write(frame.exc_record_va, exc_rec.data(), exc_rec.size());
  if (err == KARYO_UC_ERR_OK) err = mem_.write(frame.exc_ptrs_va, exc_ptrs.data(), exc_ptrs.size());
  if (err != KARYO_UC_ERR_OK) {
    out_err = std::string("SehDispatcher: failed to write x64 exception frame: ") + uc_strerror(err);
    return false;
  }
  return true;
}

bool SehDispatcher::build_exception_frame_x86(ActiveFrame& frame, std::string& out_err) {
  const VA orig_esp = mask_va(Arch::X86, read_reg_by_name(mem_.uc(), Arch::X86, rtable_, "esp"));
  if (orig_esp < 0x500) {
    out_err = "SehDispatcher: insufficient stack space for x86 exception frame";
    return false;
  }
  VA cursor = (mask_va(Arch::X86, orig_esp - 0x40) - kContext32Size) & ~0xFULL;
  frame.context_va = cursor;
  cursor = (cursor - kExcRecord32Size) & ~0xFULL;
  frame.exc_record_va = cursor;
  cursor = (cursor - kExcPtrs32Size) & ~0xFULL;
  frame.exc_ptrs_va = cursor;
  frame.frame_sp = frame.context_va;

  std::array<uint8_t, kExcRecord32Size> exc_rec{};
  write_le<uint32_t>(exc_rec.data() + 0x00, frame.code);
  write_le<uint32_t>(exc_rec.data() + 0x0C, static_cast<uint32_t>(frame.exception_address));
  if (has_mem_fault_params(frame.code)) {
    write_le<uint32_t>(exc_rec.data() + 0x10, 2);
    write_le<uint32_t>(exc_rec.data() + 0x14, frame.access_type);
    write_le<uint32_t>(exc_rec.data() + 0x18, static_cast<uint32_t>(frame.fault_address));
  }

  std::array<uint8_t, kContext32Size> ctx{};
  write_le<uint32_t>(ctx.data() + 0x00, kContextFlags32);
  for (size_t i = 0; i < 4; ++i)
    write_le<uint32_t>(ctx.data() + 0x04 + i * 4, static_cast<uint32_t>(dr_addrs_[i]));
  write_le<uint32_t>(ctx.data() + 0x14, static_cast<uint32_t>(dr6_));
  write_le<uint32_t>(ctx.data() + 0x18, static_cast<uint32_t>(dr7_));
  const std::array<int, 4> seg_ids = {KARYO_UC_REG_GS, KARYO_UC_REG_FS, KARYO_UC_REG_ES, KARYO_UC_REG_DS};
  for (size_t i = 0; i < seg_ids.size(); ++i) {
    write_le<uint32_t>(ctx.data() + 0x8C + i * 4, read_uc_u32(mem_.uc(), seg_ids[i], 0xFFFFU));
  }
  for (size_t i = 0; i < kX86CtxGprs.size(); ++i) {
    write_le<uint32_t>(ctx.data() + 0x9C + i * 4,
                       static_cast<uint32_t>(read_reg_by_name(mem_.uc(), Arch::X86, rtable_, kX86CtxGprs[i])));
  }
  write_le<uint32_t>(ctx.data() + 0xB4, static_cast<uint32_t>(read_reg_by_name(mem_.uc(), Arch::X86, rtable_, "ebp")));
  write_le<uint32_t>(ctx.data() + 0xB8, static_cast<uint32_t>(frame.exception_address));
  write_le<uint32_t>(ctx.data() + 0xBC, read_uc_u32(mem_.uc(), KARYO_UC_REG_CS, 0xFFFFU));
  write_le<uint32_t>(ctx.data() + 0xC0, static_cast<uint32_t>(read_eflags(mem_.uc(), Arch::X86, rtable_)));
  write_le<uint32_t>(ctx.data() + 0xC4, static_cast<uint32_t>(orig_esp));
  write_le<uint32_t>(ctx.data() + 0xC8, read_uc_u32(mem_.uc(), KARYO_UC_REG_SS, 0xFFFFU));
  write_le<uint32_t>(ctx.data() + 0xE4, read_uc_u32(mem_.uc(), KARYO_UC_REG_MXCSR));
  for (int i = 0; i < 8; ++i) {
    uint64_t xmm[2] = {0, 0};
    uc_reg_read(mem_.uc(), KARYO_UC_REG_XMM0 + i, xmm);
    write_le<uint64_t>(ctx.data() + 0x16C + static_cast<size_t>(i) * 0x10, xmm[0]);
    write_le<uint64_t>(ctx.data() + 0x16C + static_cast<size_t>(i) * 0x10 + 8, xmm[1]);
  }

  std::array<uint8_t, kExcPtrs32Size> exc_ptrs{};
  write_le<uint32_t>(exc_ptrs.data() + 0x00, static_cast<uint32_t>(frame.exc_record_va));
  write_le<uint32_t>(exc_ptrs.data() + 0x04, static_cast<uint32_t>(frame.context_va));

  uc_err err = mem_.write(frame.context_va, ctx.data(), ctx.size());
  if (err == KARYO_UC_ERR_OK) err = mem_.write(frame.exc_record_va, exc_rec.data(), exc_rec.size());
  if (err == KARYO_UC_ERR_OK) err = mem_.write(frame.exc_ptrs_va, exc_ptrs.data(), exc_ptrs.size());
  if (err != KARYO_UC_ERR_OK) {
    out_err = std::string("SehDispatcher: failed to write x86 exception frame: ") + uc_strerror(err);
    return false;
  }
  return true;
}

void SehDispatcher::reload_context_x64(VA context_va) {
  std::array<uint8_t, kContext64Size> ctx{};
  if (mem_.read(context_va, ctx.data(), ctx.size()) != KARYO_UC_ERR_OK) return;
  const uint32_t new_mxcsr = read_le<uint32_t>(ctx.data() + 0x34);
  if (new_mxcsr != read_uc_u32(mem_.uc(), KARYO_UC_REG_MXCSR)) {
    uc_reg_write(mem_.uc(), KARYO_UC_REG_MXCSR, &new_mxcsr);
    mem_.note_reg_write("mxcsr", new_mxcsr);
  }
  write_reg_tracked(mem_, Arch::X86_64, rtable_, "eflags", read_le<uint32_t>(ctx.data() + 0x44));
  for (size_t i = 0; i < 4; ++i)
    dr_addrs_[i] = read_le<uint64_t>(ctx.data() + 0x48 + i * 8);
  dr6_ = read_le<uint64_t>(ctx.data() + 0x68);
  dr7_ = read_le<uint64_t>(ctx.data() + 0x70);
  for (size_t i = 0; i < kX64CtxGprs.size(); ++i) {
    write_reg_tracked(mem_, Arch::X86_64, rtable_, kX64CtxGprs[i], read_le<uint64_t>(ctx.data() + 0x78 + i * 8));
  }
  write_reg_tracked(mem_, Arch::X86_64, rtable_, "rip", read_le<uint64_t>(ctx.data() + 0xF8));
  for (int i = 0; i < 16; ++i) {
    const size_t off = 0x1A0 + static_cast<size_t>(i) * 0x10;
    write_xmm_tracked(mem_, Arch::X86_64, rtable_, i, read_le<uint64_t>(ctx.data() + off),
                      read_le<uint64_t>(ctx.data() + off + 8));
  }
}

void SehDispatcher::reload_context_x86(VA context_va) {
  std::array<uint8_t, kContext32Size> ctx{};
  if (mem_.read(mask_va(Arch::X86, context_va), ctx.data(), ctx.size()) != KARYO_UC_ERR_OK) return;
  for (size_t i = 0; i < 4; ++i)
    dr_addrs_[i] = read_le<uint32_t>(ctx.data() + 0x04 + i * 4);
  dr6_ = read_le<uint32_t>(ctx.data() + 0x14);
  dr7_ = read_le<uint32_t>(ctx.data() + 0x18);
  for (size_t i = 0; i < kX86CtxGprs.size(); ++i) {
    write_reg_tracked(mem_, Arch::X86, rtable_, kX86CtxGprs[i], read_le<uint32_t>(ctx.data() + 0x9C + i * 4));
  }
  write_reg_tracked(mem_, Arch::X86, rtable_, "ebp", read_le<uint32_t>(ctx.data() + 0xB4));
  write_reg_tracked(mem_, Arch::X86, rtable_, "eip", read_le<uint32_t>(ctx.data() + 0xB8));
  write_reg_tracked(mem_, Arch::X86, rtable_, "eflags", read_le<uint32_t>(ctx.data() + 0xC0));
  write_reg_tracked(mem_, Arch::X86, rtable_, "esp", read_le<uint32_t>(ctx.data() + 0xC4));
  for (int i = 0; i < 8; ++i) {
    const size_t off = 0x16C + static_cast<size_t>(i) * 0x10;
    write_xmm_tracked(mem_, Arch::X86, rtable_, i, read_le<uint64_t>(ctx.data() + off),
                      read_le<uint64_t>(ctx.data() + off + 8));
  }
}

void SehDispatcher::prune_stale_frames(VA current_sp) {
  while (!active_frames_.empty() && current_sp > active_frames_.back().frame_sp) {
    active_frames_.pop_back();
  }
}

void SehDispatcher::refresh_hw_bp_hooks() {
  if (!mem_.uc()) return;
  for (uc_hook& h : dr_hooks_) {
    if (h != 0) {
      uc_hook_del(mem_.uc(), h);
      h = 0;
    }
  }
  for (size_t i = 0; i < 4; ++i) {
    const bool en = (dr7_ & (3ULL << (2 * i))) != 0;
    const uint64_t rw = (dr7_ >> (16 + 4 * i)) & 3ULL;
    const VA bp_va = mask_va(arch_, dr_addrs_[i]);
    if (!en || rw != 0 || bp_va == 0) continue;
    bool dup = false;
    for (size_t j = 0; j < i; ++j) {
      if ((dr7_ & (3ULL << (2 * j))) != 0 && ((dr7_ >> (16 + 4 * j)) & 3ULL) == 0 &&
          mask_va(arch_, dr_addrs_[j]) == bp_va) {
        dup = true;
        break;
      }
    }
    if (dup) continue;
    uc_hook hh = 0;
    if (uc_hook_add(mem_.uc(), &hh, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&hw_bp_hook_cb), this, bp_va, bp_va) ==
        KARYO_UC_ERR_OK) {
      dr_hooks_[i] = hh;
    }
  }
}

std::string SehDispatcher::format_unhandled_error(uint32_t code, VA exc_addr, VA fault_addr) const {
  std::ostringstream oss;
  oss << "Unhandled exception " << ntstatus_name(code) << " (0x" << std::hex << std::uppercase << std::setw(8)
      << std::setfill('0') << code << std::nouppercase << ") at " << format_hex(exc_addr);
  if (has_mem_fault_params(code)) oss << " (fault_addr=" << format_hex(fault_addr) << ")";
  if (arch_ == Arch::X86_64) {
    for (const auto& pe : image_.pdata_entries()) {
      if (pe.unwind_va != 0 && exc_addr >= pe.start_va && exc_addr < pe.end_va) {
        oss << " [x64 .pdata unwind_va=" << format_hex(pe.unwind_va)
            << "; x64 table-based SEH unwind is not modeled, only VEH/UEF]";
        break;
      }
    }
  }
  return oss.str();
}

}  // namespace karyo::emu_detail
