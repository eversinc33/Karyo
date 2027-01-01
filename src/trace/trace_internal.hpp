#pragma once

#include <karyo/pcode_lowering.hpp>
#include <karyo/pcode_normalize.hpp>
#include <karyo/sleigh_engine.hpp>
#include <karyo/trace_lifter.hpp>
#include <karyo/x86_reg_layout.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace llvm {
class Function;
class IRBuilderBase;
class LLVMContext;
class Module;
class Value;
}  // namespace llvm

namespace karyo::trace_detail {

inline VA mask_va(VA va, Arch arch) {
  return (arch == Arch::X86) ? (va & 0xFFFFFFFFULL) : va;
}

inline uint64_t mask_bits(uint64_t v, unsigned bits) {
  if (bits == 0) return 0;
  if (bits >= 64) return v;
  return v & ((1ULL << bits) - 1ULL);
}

inline uint64_t load_le_u64(const uint8_t* p, uint8_t size) {
  uint64_t v = 0;
  const uint8_t n = (size > 8) ? 8 : size;
  std::memcpy(&v, p, n);
  return v;
}

inline void store_le_u64(uint8_t* p, uint8_t size, uint64_t v) {
  const uint8_t n = (size > 8) ? 8 : size;
  std::memcpy(p, &v, n);
}

struct FlatVarnode {
  VarnodeSpace space = VarnodeSpace::Const;
  uint8_t size = 0;
  uint16_t unique_off = 0;  // compact byte offset when space == VarnodeSpace::Unique
  uint64_t offset = 0;      // constant value, register byte offset, or RAM address
};

struct FlatOp {
  uint32_t opcode = 0;
  uint8_t num_inputs = 0;
  uint8_t has_output = 0;
  uint16_t userop_idx = 0;  // SLEIGH userop index for CPUI_CALLOTHER
  FlatVarnode out{};
  FlatVarnode in[3]{};
  uint64_t aux_bytes = 0;  // low_byte_offset for SUBPIECE, lo_size_bytes for PIECE
};

struct FlatInsn {
  VA va = 0;
  uint32_t length = 0;
  uint32_t op_begin = 0;
  uint32_t op_end = 0;
  uint16_t uniq_bytes = 0;
  bool has_intra_branch = false;
  bool ends_block = false;
};

struct FlatBlock {
  VA start_va = 0;
  std::vector<uint8_t> code_bytes;
  std::vector<FlatInsn> insns;
  std::vector<FlatOp> ops;
  bool has_early_store = false;
};

/// 4KB copy-on-write paged working memory with O(|dirty|) rollback and 2-entry TLB.
class PagedMemory {
 public:
  static constexpr uint64_t kPageShift = 12;
  static constexpr size_t kPageSize = 4096;
  static constexpr uint64_t kPageMask = kPageSize - 1;

  PagedMemory() = default;

  void init_from_overlay(const OverlayMap& ov, Arch arch);
  void reset_dirty();
  /// Commits all current dirty COW pages into `base_pages_` as the new rollback checkpoint.
  void commit_dirty_to_base();
  /// Exports committed `base_pages_` into an `OverlayMap` (coalescing contiguous pages).
  OverlayMap to_overlay() const;

  Arch arch() const { return arch_; }

  bool read_bytes(VA va, uint8_t* dst, size_t n) const;
  bool write_bytes(VA va, const uint8_t* src, size_t n);

  bool read_u64(VA va, uint8_t size, uint64_t& out) const {
    va = mask_va(va, arch_);
    const uint64_t off = va & kPageMask;
    if (size <= 8 && off + size <= kPageSize) {
      const uint64_t key = va >> kPageShift;
      if (key == rd_tlb_key_ && rd_tlb_ptr_ != nullptr) {
        out = load_le_u64(rd_tlb_ptr_ + off, size);
        return true;
      }
      auto it = active_pages_.find(key);
      if (it == active_pages_.end()) return false;
      rd_tlb_key_ = key;
      rd_tlb_ptr_ = it->second;
      out = load_le_u64(rd_tlb_ptr_ + off, size);
      return true;
    }
    uint8_t buf[8]{};
    if (!read_bytes(va, buf, size)) return false;
    out = load_le_u64(buf, size);
    return true;
  }

  bool write_u64(VA va, uint8_t size, uint64_t val) {
    va = mask_va(va, arch_);
    const uint64_t off = va & kPageMask;
    if (size <= 8 && off + size <= kPageSize) {
      const uint64_t key = va >> kPageShift;
      if (key == wr_tlb_key_ && wr_tlb_ptr_ != nullptr) {
        store_le_u64(wr_tlb_ptr_ + off, size, val);
        return true;
      }
      uint8_t* page = ensure_writable_page(key);
      if (!page) return false;
      wr_tlb_key_ = key;
      wr_tlb_ptr_ = page;
      store_le_u64(page + off, size, val);
      return true;
    }
    uint8_t buf[8]{};
    store_le_u64(buf, size, val);
    return write_bytes(va, buf, size);
  }

  size_t dirty_page_count() const { return dirty_keys_.size(); }

 private:
  uint8_t* ensure_writable_page(uint64_t page_key);

  Arch arch_ = Arch::X86_64;
  std::unordered_map<uint64_t, std::array<uint8_t, kPageSize>> base_pages_;
  std::unordered_map<uint64_t, std::array<uint8_t, kPageSize>> dirty_pages_;
  std::unordered_map<uint64_t, uint8_t*> active_pages_;
  std::vector<uint64_t> dirty_keys_;

  mutable uint64_t rd_tlb_key_ = UINT64_MAX;
  mutable const uint8_t* rd_tlb_ptr_ = nullptr;
  uint64_t wr_tlb_key_ = UINT64_MAX;
  uint8_t* wr_tlb_ptr_ = nullptr;
};

/// Flat byte-addressable SLEIGH register file with sparse overflow for high offsets.
struct RegFile {
  static constexpr size_t kFlatBytes = 0x3000;
  std::array<uint8_t, kFlatBytes> bytes{};
  std::unordered_map<uint64_t, uint8_t> overflow;

  void clear() {
    bytes.fill(0);
    overflow.clear();
  }

  void read_bytes(uint64_t off, uint8_t* dst, size_t n) const {
    if (off + n <= kFlatBytes) {
      std::memcpy(dst, bytes.data() + off, n);
      return;
    }
    for (size_t i = 0; i < n; ++i) {
      const uint64_t a = off + i;
      if (a < kFlatBytes) {
        dst[i] = bytes[a];
      } else {
        auto it = overflow.find(a);
        dst[i] = (it != overflow.end()) ? it->second : 0;
      }
    }
  }

  void write_bytes(uint64_t off, const uint8_t* src, size_t n) {
    if (off + n <= kFlatBytes) {
      std::memcpy(bytes.data() + off, src, n);
      return;
    }
    for (size_t i = 0; i < n; ++i) {
      const uint64_t a = off + i;
      if (a < kFlatBytes) {
        bytes[a] = src[i];
      } else {
        overflow[a] = src[i];
      }
    }
  }

  uint64_t read_u64(uint64_t off, uint8_t size) const {
    const uint8_t n = (size > 8) ? 8 : size;
    if (off + n <= kFlatBytes) {
      return load_le_u64(bytes.data() + off, n);
    }
    uint8_t buf[8]{};
    read_bytes(off, buf, n);
    return load_le_u64(buf, n);
  }

  void write_u64(uint64_t off, uint8_t size, uint64_t val) {
    const uint8_t n = (size > 8) ? 8 : size;
    if (off + n <= kFlatBytes) {
      store_le_u64(bytes.data() + off, n, val);
      return;
    }
    uint8_t buf[8]{};
    store_le_u64(buf, n, val);
    write_bytes(off, buf, n);
  }

  uint64_t pack_eflags() const;
  void unpack_eflags(uint64_t eflags);
  void load_from_snapshot(const TraceSnapshot& snap, PCodeTraceCache::Impl& cache);
  void export_canonical_regs(PCodeTraceCache::Impl& cache, std::map<std::string, uint64_t>& out) const;
};

struct ResolvedRegSlot {
  uint64_t offset = 0;
  uint32_t size = 0;
  bool is_eflags = false;
  bool is_ip = false;
};

/// Observer state owned by observers.cpp and invoked by stepper.cpp only when enabled.
struct ObserverState {
  bool collect_builtins = false;
  uint32_t event_mask = 0;
  std::unordered_set<VA> watch_pc_set;
  std::function<void(const TraceEvent&)> on_event;
  TraceObservationReport report;

  // Mul-cluster tracking (merges multiplies within kMulClusterGap steps).
  static constexpr uint64_t kMulClusterGap = 64;
  bool mul_cluster_open = false;
  MulCluster cur_mul_cluster{};

  void init(Arch arch, const TraceObserverSpec& spec, bool builtins);
  void on_step(uint64_t step, VA pc);
  void on_shift(uint64_t step, VA pc, uint8_t amount, bool is_right, bool is_signed, uint64_t src, uint8_t width_bytes,
                bool tainted);
  void on_mul(uint64_t step, VA pc, uint64_t lhs, uint64_t res, uint8_t width_bytes, bool tainted);
  void on_mem_access(uint64_t step, VA pc, VA addr, uint64_t val, uint8_t width_bytes, bool is_write, bool tainted);
  void on_branch(uint64_t step, VA pc, VA target, bool taken, bool indirect, bool tainted);
  void finalize(uint64_t steps, uint64_t unique_pcs, VA final_pc, const std::string& stop_reason,
                const std::map<std::string, uint64_t>& final_regs, const std::string& error = "");
};

/// Byte-granular lazy-taint symbolic engine owned by taint_lift.cpp.
struct TaintedByte {
  llvm::Value* val = nullptr;  // integer LLVM value of width (width_bytes * 8)
  uint8_t byte_off = 0;        // which byte of `val` this byte represents
  uint8_t width_bytes = 0;     // total byte width of `val`
};

class TaintState {
 public:
  TaintState(Arch arch, llvm::LLVMContext& ctx, llvm::Module& mod, llvm::Function* fn, BranchPolicy branch_policy,
             MemoryTaintPolicy mem_policy, uint64_t max_tainted_ops = 0);
  ~TaintState();

  llvm::IRBuilder<>& builder();

  void clear_unique(uint16_t max_bytes);

  void set_reg_taint(uint64_t off, uint32_t size, llvm::Value* val);
  void clear_reg_taint(uint64_t off, uint32_t size);
  bool is_reg_tainted(uint64_t off, uint32_t size) const;
  llvm::Value* read_reg_val(uint64_t off, uint32_t size, const uint8_t* concrete_bytes);

  void set_unique_taint(uint16_t off, uint32_t size, llvm::Value* val);
  void clear_unique_taint(uint16_t off, uint32_t size);
  bool is_unique_tainted(uint16_t off, uint32_t size) const;
  llvm::Value* read_unique_val(uint16_t off, uint32_t size, const uint8_t* concrete_bytes);

  void set_mem_taint(VA addr, uint32_t size, llvm::Value* val);
  void clear_mem_taint(VA addr, uint32_t size);
  bool is_mem_tainted(VA addr, uint32_t size) const;
  llvm::Value* read_mem_val(VA addr, uint32_t size, const uint8_t* concrete_bytes);

  bool is_varnode_tainted(const FlatVarnode& vn) const;
  llvm::Value* read_varnode_val(const FlatVarnode& vn, const uint8_t* concrete_bytes);
  void write_varnode_val(const FlatVarnode& vn, llvm::Value* val);

  bool handle_pure_op(const FlatOp& op, const uint8_t* in0_conc, const uint8_t* in1_conc, const uint8_t* out_conc);
  bool handle_callother(const FlatOp& op, std::string_view userop_name, const uint8_t* in0_conc,
                        const uint8_t* in1_conc, const uint8_t* in2_conc, const uint8_t* out_conc);
  struct EmitMark {
    llvm::BasicBlock* bb = nullptr;
    llvm::Instruction* tail = nullptr;
  };
  EmitMark current_emit_mark() const;
  /// Emits a branchless `select` for CMOVcc, applies online simplification from `mark`, writes `dst`,
  /// and counts the op toward `tainted_ops_emitted` only when a non-constant instruction survives.
  void emit_cmov_select(const FlatVarnode& dst, llvm::Value* cond_i1, llvm::Value* old_sym, llvm::Value* new_sym,
                        EmitMark mark);

  void set_eflags_taint(llvm::Value* val);
  llvm::Value* read_eflags_val(const RegFile& regs, uint32_t bit_width);

  void record_tainted_branch(uint64_t step, VA pc, bool concrete_taken, llvm::Value* cond_val, const char* reason,
                             VA concrete_target = 0);
  void record_tainted_mem_addr(uint64_t step, VA pc, VA concrete_addr, llvm::Value* addr_val, bool is_write);

  BranchPolicy branch_policy() const { return branch_policy_; }

  llvm::Value* read_capture(const CaptureSpec& cap, const RegFile& regs, const PagedMemory& mem,
                            PCodeTraceCache::Impl& cache);

  static bool is_x64_gpr32_reg_vn(const FlatVarnode& vn) {
    return vn.space == VarnodeSpace::Register && vn.size == 4 &&
           (vn.offset <= 0x38ULL || (vn.offset >= 0x80ULL && vn.offset <= 0xB8ULL)) && ((vn.offset & 7ULL) == 0);
  }

  uint64_t tainted_ops_emitted() const { return tainted_ops_emitted_; }
  uint64_t max_tainted_ops() const { return max_tainted_ops_; }
  void note_tainted_op(uint64_t n = 1) { tainted_ops_emitted_ += n; }
  bool exceeded_taint_budget() const { return max_tainted_ops_ > 0 && tainted_ops_emitted_ > max_tainted_ops_; }
  uint64_t tainted_mem_addrs() const { return tainted_mem_addrs_; }
  const std::vector<TaintedBranchSite>& tainted_branches() const { return tainted_branches_; }
  const std::vector<llvm::Value*>& guard_conditions() const { return guard_conditions_; }

 private:
  struct BuilderHolder;
  llvm::Value* assemble_bytes(const TaintedByte* slots, const uint8_t* concrete_bytes, uint32_t size);
  /// Simplifies instructions emitted strictly after `mark` using LLVM `InstructionSimplify`,
  /// constant-rotation fusion, bounded `KnownBits` bit-slice/Feistel peeling, bounded XOR / wrapping
  /// add-sub linear cancellation, and straight-line CSE, erasing dead newly emitted non-terminator
  /// instructions without invalidating pre-existing `TaintState` values.
  llvm::Value* simplify_online(llvm::Value* val, EmitMark mark, bool& emitted_new);

  Arch arch_;
  llvm::LLVMContext& ctx_;
  llvm::Module& mod_;
  llvm::Function* fn_ = nullptr;
  BranchPolicy branch_policy_;
  MemoryTaintPolicy mem_policy_;
  std::unique_ptr<BuilderHolder> builder_;

  std::array<uint8_t, RegFile::kFlatBytes> reg_mask_{};
  std::unordered_map<uint64_t, TaintedByte> reg_bytes_;

  bool uniq_any_tainted_ = false;
  std::vector<uint8_t> uniq_mask_;
  std::unordered_map<uint32_t, TaintedByte> uniq_bytes_;

  std::unordered_map<VA, TaintedByte> mem_bytes_;

  struct CseKey {
    uint32_t opcode = 0;
    uint32_t pred = 0;
    const llvm::Type* ty = nullptr;
    const llvm::Value* op0 = nullptr;
    const llvm::Value* op1 = nullptr;
    const llvm::Value* op2 = nullptr;
    bool operator==(const CseKey& o) const {
      return opcode == o.opcode && pred == o.pred && ty == o.ty && op0 == o.op0 && op1 == o.op1 && op2 == o.op2;
    }
  };
  struct CseKeyHash {
    size_t operator()(const CseKey& k) const {
      static constexpr size_t kHashMix = 2654435761u;
      size_t h = std::hash<uint32_t>{}(k.opcode) ^ (std::hash<uint32_t>{}(k.pred) << 1);
      h ^= std::hash<const void*>{}(k.ty) + kHashMix + (h << 6) + (h >> 2);
      h ^= std::hash<const void*>{}(k.op0) + kHashMix + (h << 6) + (h >> 2);
      h ^= std::hash<const void*>{}(k.op1) + kHashMix + (h << 6) + (h >> 2);
      h ^= std::hash<const void*>{}(k.op2) + kHashMix + (h << 6) + (h >> 2);
      return h;
    }
  };
  std::unordered_map<CseKey, llvm::Value*, CseKeyHash> cse_map_;

  uint64_t tainted_ops_emitted_ = 0;
  uint64_t max_tainted_ops_ = 0;
  uint64_t tainted_mem_addrs_ = 0;
  std::vector<TaintedBranchSite> tainted_branches_;
  std::vector<llvm::Value*> guard_conditions_;
};

/// Runtime hook descriptor for delayed injections and mid-trace PC captures during stepping.
struct StepperHooks {
  struct PendingInject {
    const InjectSpec* spec = nullptr;
    llvm::Value* sym_arg = nullptr;  // nullptr in concrete-only mode
    bool apply_concrete_always = false;
    uint64_t pc_hits = 0;
    bool fired = false;
  };
  struct PendingCapture {
    const CaptureSpec* spec = nullptr;
    uint64_t pc_hits = 0;
    bool captured = false;
    uint64_t val = 0;
    llvm::Value* sym = nullptr;
  };
  struct ActivePcHook {
    const PcHookSpec* spec = nullptr;
    uint64_t hits = 0;
  };

  std::vector<PendingInject> injects;
  std::vector<PendingCapture> captures;
  std::vector<ActivePcHook> pc_hooks;
  uint32_t inject_hits = 0;
  std::string inject_error;
};

/// Applies a single `InjectSpec` onto `(regs, mem)` (and optional `taint`) right now.
/// Returns the number of slots updated (0 if validation or memory write failed).
uint32_t apply_inject_now(Arch arch, const InjectSpec& inj, llvm::Value* sym_arg, bool apply_concrete_always,
                          RegFile& regs, PagedMemory& mem, PCodeTraceCache::Impl& cache, TaintState* taint,
                          std::string* err_out = nullptr);

struct StepperResult {
  std::string stop_reason;
  std::string error;
  VA final_pc = 0;
  TraceLiftStats stats;
};

/// Shared concrete / lazy-taint P-Code trace stepper (implemented in stepper.cpp).
StepperResult run_trace_stepper(Arch arch, PCodeTraceCache::Impl& cache, PagedMemory& mem, RegFile& regs, VA start_pc,
                                const TraceStopSpec& stop, ObserverState* observer, TaintState* taint,
                                StepperHooks* hooks = nullptr, const CpuidMap* cpuid = nullptr);

/// Fuses chained constant-distance `@llvm.fshl`/`@llvm.fshr` rotations across all defined functions in `mod`.
unsigned fuse_chained_rotations(llvm::Module& mod);

}  // namespace karyo::trace_detail

namespace karyo {

struct PCodeTraceCache::Impl {
  explicit Impl(Arch arch);

  Arch arch;
  SleighEngine sleigh;
  std::mutex mu;
  std::unordered_map<VA, std::shared_ptr<const trace_detail::FlatBlock>> blocks;
  std::unordered_map<VA, std::shared_ptr<const trace_detail::FlatBlock>> single_blocks;
  std::unordered_map<uint32_t, std::string> userop_names;
  std::unordered_map<std::string, trace_detail::ResolvedRegSlot> reg_slot_cache;
  uint64_t ip_reg_offset = 0;
  uint32_t ip_reg_size = 8;
  size_t total_insns = 0;

  /// Returns a cached `FlatBlock` starting at `pc` validated against live bytes in `mem`, lifting +
  /// normalizing + DCE'ing on miss or SMC mismatch. When `single_insn` is true, lifts exactly one
  /// instruction with flags preserved at exit for exact mid-block stopping.
  std::shared_ptr<const trace_detail::FlatBlock> get_or_lift_block(VA pc, const trace_detail::PagedMemory& mem,
                                                                   uint64_t& cold_lifts, double& lift_ms,
                                                                   bool single_insn = false);

  std::optional<trace_detail::ResolvedRegSlot> resolve_reg(std::string_view name);
  const std::string& userop_name(uint16_t idx);
  void clear();
};

}  // namespace karyo
