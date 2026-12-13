#pragma once

#include "state.hpp"

#include <karyo/concolic_explorer.hpp>
#include <karyo/func_summary.hpp>
#include <karyo/iat_binding.hpp>
#include <karyo/smt_engine.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/ValueHandle.h>

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace karyo::concolic {

/// Live stateful concolic exploration session owning the raw lifted LLVM module, worklist,
/// abstract entry states, and open indirect sites.
class ExplorerSession {
 public:
  using BlockCacheMap = std::unordered_map<VA, std::shared_ptr<const CachedBlock>>;

  ExplorerSession(const PEImage& image, Disassembler& disasm, SleighEngine& sleigh, OverlayMap overlay,
                  ConcolicOptions opts, BlockCacheMap& shared_block_cache);

  VA entry_va() const { return opts_.entry_va; }

  void rebind_host(SleighEngine& main_sleigh, BlockCacheMap& main_cache) {
    sleigh_ = &main_sleigh;
    block_cache_ = &main_cache;
  }

  ConcolicReport run(std::shared_ptr<ConcolicSession> self_sess = nullptr);
  ConcolicReport resume(const OverlayMap& overlay, const ConcolicResumeOptions& resume_opts,
                        std::shared_ptr<ConcolicSession> self_sess);

 private:
  struct ExecStep {
    size_t insn_idx = 0;
    size_t op_idx = 0;
    VA cur_insn_va = 0;
    VA cur_insn_next_va = 0;
    uint32_t intra_forks_in_insn = 0;
    uint32_t intra_back_edges = 0;
    llvm::BasicBlock* dst_bb = nullptr;
    ConcolicState st;
    KnownSet block_stack_taint;
    struct UniqueSlice {
      uint64_t offset = 0;
      uint32_t size = 0;
      SymVal val;
    };
    std::vector<UniqueSlice> uniques;
    llvm::DenseMap<uint32_t, std::pair<uint32_t, llvm::Value*>> reg_ssa_cache;
    llvm::DenseMap<VA, std::pair<uint32_t, llvm::Value*>> mem_ssa_cache;
    bool atomic_active = false;
    llvm::Value* atomic_old_val = nullptr;
    llvm::Value* atomic_new_val = nullptr;
  };

  enum class TargetKind {
    SentinelExit,
    NoopHelper,
    ExternalCall,
    Deferred,
    InternalCode,
    IndirectCall,
  };

  enum class IndirectXferKind : uint8_t {
    Jmp = 0,
    Call = 1,
    Ret = 2,
    TailCall = 3,
  };

  static const char* xfer_kind_str(IndirectXferKind k) {
    switch (k) {
      case IndirectXferKind::Jmp:
        return "jmp";
      case IndirectXferKind::Call:
        return "call";
      case IndirectXferKind::Ret:
        return "ret";
      case IndirectXferKind::TailCall:
        return "tail_call";
    }
    return "jmp";
  }

  struct RetSiteMeta {
    std::optional<uint64_t> rsp_at_ret;
    std::optional<int64_t> stack_top_delta;
  };

  struct LiveRetSiteRecord {
    NodeKey from_nk;
    llvm::WeakVH bb;
    std::string site_bname;
    VA ret_va = 0;
    std::optional<uint64_t> rsp_at_ret;
    std::optional<int64_t> stack_top_delta;
    std::string outcome;
    std::optional<VA> target_va;
    std::string target_expr_preview;
  };

  struct JumpIndirectSite {
    uint64_t site_id = 0;
    llvm::CallInst* call = nullptr;
    llvm::Value* target_expr = nullptr;
    llvm::BasicBlock* bb = nullptr;
    NodeKey from_nk;
    VA insn_va = 0;
    ConcolicState st;
    IndirectXferKind xfer_kind = IndirectXferKind::Jmp;
    bool is_call_xfer() const { return xfer_kind == IndirectXferKind::Call; }
    bool is_tail_call() const { return xfer_kind == IndirectXferKind::TailCall; }
    bool is_ret_xfer() const { return xfer_kind == IndirectXferKind::Ret; }
    VA call_next_va = 0;
    std::optional<RetSiteMeta> ret_meta;
    std::string target_kind = "symbolic";
    std::optional<std::pair<VA, VA>> two_vals;
    llvm::SwitchInst* parent_sw = nullptr;
    std::string base_bb_name{};
    std::unordered_set<VA> forced_cases{};
  };

  // --- Driver, worklist & report building (explorer.cpp) ---
  void drain_worklist_only();
  void prune_unreachable_nodes();
  void prune_dead_sites_and_peel(const std::unordered_set<uint64_t>& dead_sids,
                                 const std::unordered_map<uint64_t, std::vector<VA>>& skip_targets,
                                 const std::unordered_map<std::string, std::vector<VA>>& skip_names);
  ConcolicReport build_report(std::shared_ptr<ConcolicSession> self_sess);

  // --- Indirect-target resolution & incremental resumption (indirect.cpp) ---
  struct PendingCycleSwitch {
    std::string def_bname;
    llvm::WeakVH def_bb;
    std::vector<llvm::WeakVH> case_bbs;
    std::vector<llvm::WeakVH> ancestors;
    bool was_existing_sw = false;
  };
  void recover_constant_rsp_for_sites(const std::unordered_set<std::string>& candidate_sites);
  bool expand_target_sets(const std::vector<IndirectTargetSet>& tsets,
                          std::vector<PendingCycleSwitch>* pending_cycles = nullptr, bool allow_deferred = false);
  void finalize_pending_cycle_switches(const std::vector<PendingCycleSwitch>& pending_cycles);
  std::vector<IndirectTargetSet> resolve_indirect_sites_finite_domain();
  void drain_worklist_and_resolve_indirect(bool allow_resolution);

  // --- Initialization, state queries, block cache & worklist enqueue (explorer.cpp) ---
  void init_registers();
  void init_iat_and_bounds();
  uint32_t resolve_reg_compact_off(uint64_t sleigh_off, uint32_t size);
  ConcolicState build_initial_state(llvm::IRBuilder<>& eb);
  std::optional<uint64_t> read_reg_u64(const ConcolicState& st, const std::string& nm) const;
  bool is_writable_unknown(const ConcolicState& st) const;
  void invalidate_writable_image(ConcolicState& st) const;
  bool is_local_stack_va(VA va) const { return opts_.fresh_stack && va >= opts_.stack_base && va < stack_arena_end_; }
  bool may_alias_local_stack(llvm::Value* addr_ir, const ConcolicState& st) const;
  bool may_alias_local_stack(llvm::Value* addr_ir, const ExecStep& s) const;
  void invalidate_non_arena_mem_ov(ConcolicState& st, bool invalidate_stack = false) const;
  std::optional<uint8_t> read_concrete_byte(VA bva, const ConcolicState& st) const;
  bool read_concrete_mem(VA va, uint32_t size, const ConcolicState& st, llvm::APInt& out) const;
  void read_partial_concrete_mem(VA va, uint32_t size, const ConcolicState& st, uint16_t& out_mask,
                                 std::array<uint8_t, 16>& out_bytes) const;
  VA eval_vpc(const ConcolicState& st) const;
  uint64_t track_rsp_for(VA next_addr, const ConcolicState& st) const;
  bool agrees_on_code_ptr_regs(const ConcolicState& prev, const ConcolicState& st) const;
  bool agrees_on_full_concrete_state(const ConcolicState& prev, const ConcolicState& st) const;
  static bool states_equal(const ConcolicState& a, const ConcolicState& b);
  NodeKey make_node_key(const ConcolicState& st, VA next_addr, VA cur_vpc, uint64_t rsp_key, uint32_t split_id) const;
  llvm::BasicBlock* create_node_bb(const NodeKey& nk);
  const CachedBlock& get_or_lift_block(VA start_va);
  int find_arena_index(VA va, uint32_t sz) const;
  llvm::AllocaInst* live_arena_alloca(size_t idx) const;
  llvm::Value* get_stack_base_int();
  llvm::Value* emit_stack_va_ir(VA stack_va, unsigned bits, llvm::IRBuilder<>& ir);
  llvm::Value* emit_clobber_reg_value(uint32_t reg_off, uint32_t sz, uint64_t clobber_site_id, llvm::IRBuilder<>& ir);
  static std::string format_expr_preview(const llvm::Value* v);
  void emit_unexplored_terminator(VA target_addr, llvm::IRBuilder<>& ir);
  void emit_trap_terminator(llvm::IRBuilder<>& ir);
  void erase_from_inst_to_block_end(llvm::BasicBlock* bb, llvm::Instruction* first);
  void record_live_ret_site(const NodeKey& from_nk, llvm::BasicBlock* bb, std::string site_bname, VA ret_va,
                            const RetSiteMeta& meta, std::string outcome, std::optional<VA> target_va,
                            std::string expr_preview = "");
  void erase_ret_sites_for_site_bname(const std::string& bname);
  std::string emit_open_jump_indirect_site(llvm::BasicBlock* bb, llvm::Value* target_val, VA site_pc,
                                           IndirectXferKind xfer_kind, const NodeKey& from_nk, const ConcolicState& st,
                                           const std::string& target_kind, std::optional<std::pair<VA, VA>> two_vals,
                                           VA call_next_va, const std::optional<RetSiteMeta>& ret_meta,
                                           llvm::SwitchInst* parent_sw, std::string base_bb_name,
                                           std::unordered_set<VA> forced_cases, llvm::IRBuilder<>& ir);
  void emit_unexplored_cap_leaf(const NodeKey& from_nk, VA next_addr, VA next_vpc, const char* reason,
                                llvm::IRBuilder<>& ir);
  void enqueue_target(const NodeKey& from_nk, VA next_addr, const ConcolicState& st, llvm::IRBuilder<>& ir);

  // --- Call boundaries, ABI/IAT handling & stack sync (call_boundary.cpp) ---
  void invalidate_mem_cache(ExecStep& s, VA va, uint32_t sz);
  void invalidate_reg_cache(ExecStep& s, uint32_t off, uint32_t sz);
  llvm::Value* load_reg_arg(const ExecStep& s, const char* rname, llvm::IRBuilder<>& ir);
  llvm::Value* load_stack_arg(const ExecStep& s, VA sp_at_call, uint64_t slot_off, std::vector<VA>& ptr_args,
                              bool* escaped_stack_arg, llvm::IRBuilder<>& ir);
  void clobber_volatile_regs(ExecStep& s, const std::vector<std::string>& preserved_regs, llvm::IRBuilder<>& ir);
  void apply_call_effect_clobbers(ExecStep& s, const CallEffect& ce, llvm::IRBuilder<>& ir);
  llvm::Value* record_call_return_regs(ExecStep& s, llvm::Value* res, llvm::IRBuilder<>& ir);
  void emit_arena_clobber_stores(int aidx, VA lo, VA hi, llvm::IRBuilder<>& ir);
  void clobber_pointer_memory(ConcolicState& st, const std::vector<VA>& args, llvm::IRBuilder<>& ir,
                              bool skip_stack_clobber_range = false);
  bool is_security_check_cookie(VA target) const;
  const IATImportBinding* resolve_iat_load_target(const llvm::Value* v) const;
  void populate_iat_call_effect(const IATImportBinding& binding, CallEffect& out_eff) const;
  void record_auto_bound_symbol(const CallEffect& eff, VA target);
  TargetKind classify_target(const ConcolicState& st, bool has_target, VA target, bool is_call_or_jmp_out,
                             CallEffect& out_eff, VA site_pc = 0, bool record_auto_bound = true,
                             bool bypass_defer = false);
  bool is_auto_inline_leaf(VA target);
  void pop_and_continue_after_call(ExecStep& s, const NodeKey& nk, llvm::Value* call_res, uint32_t extra_pop,
                                   llvm::IRBuilder<>& ir, bool is_call = false);
  int infer_stack_arity(const ConcolicState& st, VA sp_at_call, int min_arity) const;
  struct MarshaledCallArgs {
    std::vector<llvm::Value*> ir_args;
    std::vector<VA> ptr_args;
    bool escaped_stack_arg = false;
  };
  ResolvedCallPlan build_external_call_plan(const CallEffect& eff, llvm::Function* existing, const ConcolicState& st,
                                            VA sp_at_call) const;
  ResolvedCallPlan build_indirect_call_plan(int arity, const CallEffect* eff_override, const ConcolicState& st,
                                            VA sp_at_call) const;
  MarshaledCallArgs marshal_call_args(ExecStep& s, const ResolvedCallPlan& plan, VA sp_at_call, llvm::IRBuilder<>& ir);
  void emit_external_call(ExecStep& s, const CallEffect& eff, const NodeKey& nk, llvm::IRBuilder<>& ir,
                          bool is_call = false);
  void emit_indirect_call(ExecStep& s, llvm::Value* target_val, int arity, const NodeKey& nk, llvm::IRBuilder<>& ir,
                          bool is_tail_sentinel = false, const CallEffect* eff_override = nullptr, bool is_call = true,
                          const std::optional<RetSiteMeta>& ret_meta = std::nullopt);
  llvm::SwitchInst* create_open_indirect_switch_from_cases(
      llvm::BasicBlock* parent_bb, llvm::Value* target_val, VA site_pc, IndirectXferKind xfer_kind,
      const NodeKey& from_nk, const ConcolicState& st, const std::vector<std::pair<VA, llvm::BasicBlock*>>& cases,
      const std::string& target_kind = "symbolic", std::optional<std::pair<uint64_t, uint64_t>> two_vals = std::nullopt,
      VA call_next_va = 0, const std::optional<RetSiteMeta>& ret_meta = std::nullopt);
  void emit_open_indirect_switch(ExecStep& s, const SymVal& target_sv, IndirectXferKind xfer_kind, const NodeKey& nk,
                                 const std::vector<VA>& targets, llvm::IRBuilder<>& ir,
                                 const std::optional<RetSiteMeta>& ret_meta = std::nullopt);
  void handle_control_transfer(ExecStep& s, const SymVal& target_sv, IndirectXferKind xfer_kind, const NodeKey& nk,
                               llvm::IRBuilder<>& ir, const std::optional<RetSiteMeta>& ret_meta = std::nullopt,
                               bool bypass_defer = false);

  // --- P-Code symbolic block stepping (step.cpp) ---
  friend class NodeStepper;
  void emit_node(const NodeKey& nk);

  // --- Session state ---
  const PEImage& image_;
  Disassembler& disasm_;
  SleighEngine* sleigh_ = nullptr;
  OverlayMap overlay_;
  ConcolicOptions opts_;
  std::string fname_;
  std::unique_ptr<LiftedModule> raw_lm_;
  Arch arch_;
  uint32_t ptr_bytes_;
  uint32_t ptr_bits_;

  uint32_t reg_buf_size_ = 0;
  uint32_t dynamic_reg_cursor_ = 0;
  std::vector<CompactReg> compact_regs_;
  std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> reg_by_name_;
  std::vector<CompactReg> dyn_regs_;
  std::unordered_set<uint32_t> gpr64_compact_offs_;
  std::unordered_set<uint64_t> flag_sleigh_offsets_;
  std::string sp_reg_name_;
  std::string ret_reg_name_;

  std::unordered_map<VA, IATImportBinding> synth_imports_;
  std::unordered_map<VA, IATImportBinding> iat_imports_;
  VA image_lo_ = 0;
  VA image_hi_ = 0;
  std::vector<std::pair<VA, VA>> exec_ranges_;

  llvm::LLVMContext* ctx_ = nullptr;
  llvm::Module* mod_ = nullptr;
  llvm::Function* out_fn_ = nullptr;
  llvm::BasicBlock* entry_bb_ = nullptr;
  llvm::AllocaInst* out_regs_ = nullptr;

  std::vector<MemoryArenaSpec> arenas_;
  std::vector<llvm::WeakVH> arena_allocas_;
  llvm::WeakVH stack_base_int_;
  int stack_alloca_idx_ = -1;
  VA stack_arena_end_ = 0;

  BlockCacheMap* block_cache_ = nullptr;
  std::map<NodeKey, llvm::BasicBlock*> node_bb_;
  std::map<NodeKey, std::vector<llvm::BasicBlock*>> node_fork_bbs_;
  std::map<NodeKey, ConcreteDeps> node_cf_deps_;
  std::map<NodeKey, ConcolicState> node_entry_state_;
  std::map<NodeKey, std::map<NodeKey, ConcolicState>> incoming_edges_;
  std::map<NodeKey, std::set<NodeKey>> outgoing_edges_;
  const std::set<NodeKey>* reemit_prev_outgoing_ = nullptr;
  std::map<NodeKey, uint32_t> node_revisits_;
  std::deque<NodeKey> worklist_;
  std::set<NodeKey> in_queue_;
  std::unordered_set<VA> seen_vpcs_;
  std::vector<ConcolicUnresolvedSite> max_nodes_unresolved_;

  uint64_t next_site_id_ = 1;
  uint64_t next_clobber_site_id_ = 1;
  std::map<std::pair<VA, uint32_t>, uint64_t> twoval_site_origins_;
  uint64_t next_twoval_origin_id_ = 1;
  std::unordered_map<uint64_t, std::string> site_id_to_bname_;
  std::unordered_map<std::string, JumpIndirectSite> indirect_sites_;
  std::vector<LiveRetSiteRecord> live_ret_sites_;
  std::map<NodeKey, std::vector<VA>> expanded_node_targets_;
  std::unordered_set<std::string> opt_resolved_sentinel_sites_;
  std::unordered_set<std::string> opt_partial_sentinel_sites_;
  std::vector<ConcolicUnresolvedSite> opt_unresolved_sites_;
  std::unordered_map<VA, FunctionSummary> summary_cache_;
  std::unordered_map<VA, bool> leaf_inline_cache_;
  std::unordered_map<std::string, VA> auto_bound_syms_;
  ConcolicReport rep_;
};

}  // namespace karyo::concolic
