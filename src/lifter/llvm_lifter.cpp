#include "lifter_internal.hpp"

#include <karyo/abi_spec.hpp>
#include <karyo/iat_binding.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_compat.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>

#include "opcodes.hh"

#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>

#include <algorithm>
#include <functional>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace karyo {

namespace {

constexpr unsigned kLocalAS = 0;  // Promotable registers, stack allocas, VM context

struct CanonicalReg {
  std::string name;
  uint64_t offset;
  uint32_t size;
  llvm::AllocaInst* alloca = nullptr;
};

CanonicalReg* find_reg(const std::unordered_map<std::string, CanonicalReg*>& reg_by_name, std::string_view name) {
  auto it = reg_by_name.find(std::string(name));
  return (it != reg_by_name.end()) ? it->second : nullptr;
}

bool varnode_bytes_overlap(const PCodeVarnode& a, const PCodeVarnode& b) {
  if (a.space != b.space || a.size == 0 || b.size == 0) return false;
  const uint64_t a_end = a.offset + a.size;
  const uint64_t b_end = b.offset + b.size;
  return a.offset < b_end && b.offset < a_end;
}

bool varnode_bytes_exact(const PCodeVarnode& a, const PCodeVarnode& b) {
  return a.space == b.space && a.offset == b.offset && a.size == b.size;
}

std::optional<VA> resolve_const_pcode_addr(const PCodeInsn& pi, int max_op, const PCodeVarnode& vn, uint32_t ptr_bits,
                                           unsigned depth = 0) {
  if (depth > 12) return std::nullopt;
  const VA ptr_mask = (ptr_bits == 32) ? static_cast<VA>(~uint32_t{0}) : ~VA{0};
  if (vn.space == VarnodeSpace::Const) {
    return vn.offset & ptr_mask;
  }
  if (vn.space != VarnodeSpace::Unique && vn.space != VarnodeSpace::Register) {
    return std::nullopt;
  }
  for (int j = max_op; j >= 0; --j) {
    const PCodeOp& op = pi.ops[static_cast<size_t>(j)];
    if (!op.output || !varnode_bytes_overlap(*op.output, vn)) continue;
    if (!varnode_bytes_exact(*op.output, vn)) return std::nullopt;

    const auto opc = static_cast<ghidra::OpCode>(op.opcode);
    if (opc == ghidra::CPUI_COPY && !op.inputs.empty()) {
      return resolve_const_pcode_addr(pi, j - 1, op.inputs[0], ptr_bits, depth + 1);
    }
    if (opc == ghidra::CPUI_INT_ZEXT && !op.inputs.empty()) {
      auto inner = resolve_const_pcode_addr(pi, j - 1, op.inputs[0], ptr_bits, depth + 1);
      if (!inner) return std::nullopt;
      const unsigned in_bits = op.inputs[0].size * 8;
      if (in_bits > 0 && in_bits < 64) {
        return (*inner & ((uint64_t{1} << in_bits) - 1ULL)) & ptr_mask;
      }
      return *inner & ptr_mask;
    }
    if ((opc == ghidra::CPUI_INT_ADD || opc == ghidra::CPUI_PTRSUB || opc == ghidra::CPUI_INT_SUB) &&
        op.inputs.size() >= 2) {
      auto lhs = resolve_const_pcode_addr(pi, j - 1, op.inputs[0], ptr_bits, depth + 1);
      auto rhs = resolve_const_pcode_addr(pi, j - 1, op.inputs[1], ptr_bits, depth + 1);
      if (!lhs || !rhs) return std::nullopt;
      const VA combined = (opc == ghidra::CPUI_INT_SUB) ? (*lhs - *rhs) : (*lhs + *rhs);
      return combined & ptr_mask;
    }
    return std::nullopt;
  }
  return std::nullopt;
}

bool is_pcode_sp_derived_addr(const PCodeBlock& pblock, size_t insn_idx, int max_op, const PCodeVarnode& start_vn,
                              const PCodeVarnode* sp_vn) {
  if (!sp_vn) return false;
  if (start_vn.space != VarnodeSpace::Unique && start_vn.space != VarnodeSpace::Register) return false;

  PCodeVarnode vn = start_vn;
  unsigned steps = 0;
  for (int bi = static_cast<int>(insn_idx); bi >= 0; --bi) {
    if (bi < static_cast<int>(insn_idx) && vn.space == VarnodeSpace::Unique) return false;
    const auto& pi = pblock.insns[static_cast<size_t>(bi)];
    const int start_poj = (static_cast<size_t>(bi) == insn_idx) ? max_op : static_cast<int>(pi.ops.size()) - 1;
    for (int poj = start_poj; poj >= 0; --poj) {
      const PCodeOp& op = pi.ops[static_cast<size_t>(poj)];
      const auto opc = static_cast<ghidra::OpCode>(op.opcode);
      if (opc == ghidra::CPUI_CALL || opc == ghidra::CPUI_CALLIND || opc == ghidra::CPUI_CALLOTHER) {
        return false;
      }
      if (!op.output || !varnode_bytes_overlap(*op.output, vn)) continue;
      if (!varnode_bytes_exact(*op.output, vn)) return false;
      if (++steps > 64) return false;

      if (opc == ghidra::CPUI_COPY && !op.inputs.empty()) {
        vn = op.inputs[0];
        if (vn.space != VarnodeSpace::Unique && vn.space != VarnodeSpace::Register) return false;
        continue;
      }
      if ((opc == ghidra::CPUI_INT_ADD || opc == ghidra::CPUI_INT_SUB || opc == ghidra::CPUI_PTRSUB) &&
          op.inputs.size() >= 2) {
        if (op.inputs[1].space == VarnodeSpace::Const) {
          vn = op.inputs[0];
          if (vn.space != VarnodeSpace::Unique && vn.space != VarnodeSpace::Register) return false;
          continue;
        }
        if (opc != ghidra::CPUI_INT_SUB && op.inputs[0].space == VarnodeSpace::Const) {
          vn = op.inputs[1];
          if (vn.space != VarnodeSpace::Unique && vn.space != VarnodeSpace::Register) return false;
          continue;
        }
      }
      if (opc == ghidra::CPUI_PTRADD && op.inputs.size() >= 3 && op.inputs[1].space == VarnodeSpace::Const &&
          op.inputs[2].space == VarnodeSpace::Const) {
        vn = op.inputs[0];
        if (vn.space != VarnodeSpace::Unique && vn.space != VarnodeSpace::Register) return false;
        continue;
      }
      return false;
    }
  }
  return varnode_bytes_exact(vn, *sp_vn);
}

std::optional<VA> trace_pcode_iat_load_va(const PCodeBlock& pblock, const BasicBlock& bb, size_t insn_idx,
                                          size_t op_idx, const PCodeVarnode& start_vn, const PCodeVarnode* sp_vn,
                                          uint32_t ptr_bits) {
  const VA ptr_mask = (ptr_bits == 32) ? static_cast<VA>(~uint32_t{0}) : ~VA{0};
  const uint32_t ptr_bytes = ptr_bits / 8;

  auto has_unsafe_special_insn = [&](size_t idx) -> bool {
    if (idx >= bb.instructions.size()) return false;
    const SpecialInsnKind sk = classify_special_insn(bb.instructions[idx]);
    return sk == SpecialInsnKind::Cpuid || sk == SpecialInsnKind::Rdtsc || sk == SpecialInsnKind::Rdtscp ||
           sk == SpecialInsnKind::Trap || sk == SpecialInsnKind::FastFail;
  };
  auto is_control_or_callother = [](ghidra::OpCode opc) -> bool {
    switch (opc) {
      case ghidra::CPUI_BRANCH:
      case ghidra::CPUI_CBRANCH:
      case ghidra::CPUI_BRANCHIND:
      case ghidra::CPUI_CALL:
      case ghidra::CPUI_CALLIND:
      case ghidra::CPUI_CALLOTHER:
      case ghidra::CPUI_RETURN:
        return true;
      default:
        return false;
    }
  };

  std::optional<VA> load_va;
  size_t load_bi = 0;
  int load_poj = -1;

  if (start_vn.space == VarnodeSpace::Ram) {
    load_va = start_vn.offset & ptr_mask;
    load_bi = insn_idx;
    load_poj = static_cast<int>(op_idx);
  } else {
    PCodeVarnode cur_vn = start_vn;
    for (int bi = static_cast<int>(insn_idx); bi >= 0 && !load_va; --bi) {
      if (has_unsafe_special_insn(static_cast<size_t>(bi))) {
        return std::nullopt;
      }
      if (bi < static_cast<int>(insn_idx) && cur_vn.space == VarnodeSpace::Unique) {
        return std::nullopt;
      }
      const auto& prev_pi = pblock.insns[static_cast<size_t>(bi)];
      const int max_op = (static_cast<size_t>(bi) == insn_idx) ? static_cast<int>(op_idx) - 1
                                                               : static_cast<int>(prev_pi.ops.size()) - 1;
      for (int poj = max_op; poj >= 0; --poj) {
        const auto& pop = prev_pi.ops[static_cast<size_t>(poj)];
        const auto opc = static_cast<ghidra::OpCode>(pop.opcode);
        if (is_control_or_callother(opc)) {
          return std::nullopt;
        }
        if (!pop.output || !varnode_bytes_overlap(*pop.output, cur_vn)) continue;
        if (!varnode_bytes_exact(*pop.output, cur_vn)) {
          return std::nullopt;
        }
        if (opc == ghidra::CPUI_COPY && !pop.inputs.empty()) {
          cur_vn = pop.inputs[0];
          if (cur_vn.space == VarnodeSpace::Ram) {
            load_va = cur_vn.offset & ptr_mask;
            load_bi = static_cast<size_t>(bi);
            load_poj = poj;
            break;
          }
          if (cur_vn.space == VarnodeSpace::Const) {
            return std::nullopt;
          }
          continue;
        }
        if (opc == ghidra::CPUI_LOAD && pop.inputs.size() >= 2) {
          load_va = resolve_const_pcode_addr(prev_pi, poj - 1, pop.inputs[1], ptr_bits);
          if (!load_va) return std::nullopt;
          load_bi = static_cast<size_t>(bi);
          load_poj = poj;
          break;
        }
        return std::nullopt;
      }
    }
  }
  if (!load_va) return std::nullopt;

  auto ranges_overlap_va = [&](VA a_start, uint32_t a_size, VA b_start, uint32_t b_size) -> bool {
    if (a_size == 0 || b_size == 0) return false;
    const uint64_t a_lo = a_start & ptr_mask;
    const uint64_t b_lo = b_start & ptr_mask;
    uint64_t a_hi = 0;
    uint64_t b_hi = 0;
    if (__builtin_add_overflow(a_lo, uint64_t{a_size}, &a_hi) ||
        __builtin_add_overflow(b_lo, uint64_t{b_size}, &b_hi)) {
      return true;
    }
    if (ptr_bits == 32 && ((a_hi > (uint64_t{1} << 32)) || (b_hi > (uint64_t{1} << 32)))) {
      return true;
    }
    return a_lo < b_hi && b_lo < a_hi;
  };

  for (size_t bi = 0; bi <= load_bi; ++bi) {
    if (has_unsafe_special_insn(bi)) return std::nullopt;
    const auto& prev_pi = pblock.insns[bi];
    const size_t limit_op = (bi == load_bi) ? static_cast<size_t>(load_poj) : prev_pi.ops.size();
    for (size_t poj = 0; poj < limit_op; ++poj) {
      const PCodeOp& pop = prev_pi.ops[poj];
      const auto opc = static_cast<ghidra::OpCode>(pop.opcode);
      if (opc == ghidra::CPUI_CALL || opc == ghidra::CPUI_CALLIND || opc == ghidra::CPUI_CALLOTHER) {
        return std::nullopt;
      }
      if (pop.output && pop.output->space == VarnodeSpace::Ram) {
        if (ranges_overlap_va(pop.output->offset, pop.output->size, *load_va, ptr_bytes)) {
          return std::nullopt;
        }
      }
      if (opc == ghidra::CPUI_STORE && pop.inputs.size() >= 3) {
        const int max_prev = static_cast<int>(poj) - 1;
        if (auto store_va = resolve_const_pcode_addr(prev_pi, max_prev, pop.inputs[1], ptr_bits)) {
          if (ranges_overlap_va(*store_va, pop.inputs[2].size, *load_va, ptr_bytes)) {
            return std::nullopt;
          }
        } else if (!is_pcode_sp_derived_addr(pblock, bi, max_prev, pop.inputs[1], sp_vn)) {
          return std::nullopt;
        }
      }
    }
  }
  return load_va;
}

}  // namespace

LLVMLifter::LLVMLifter(Arch arch, const std::string& spec_dir) : arch_(arch), sleigh_(arch, spec_dir) {}

std::unique_ptr<LiftedModule> LLVMLifter::lift_cfg(const CFG& cfg, const OverlayMap& mem, const std::string& func_name,
                                                   const LiftOptions& opts) {
  std::map<VA, PCodeBlock> pcode_blocks;
  for (const auto& [bb_va, bb] : cfg.blocks) {
    pcode_blocks.emplace(bb_va, sleigh_.lift_block(mem, bb));
  }
  return lift_pcode_cfg(cfg, pcode_blocks, mem, func_name, opts);
}

std::unique_ptr<LiftedModule> LLVMLifter::lift_pcode_cfg(const CFG& cfg, const std::map<VA, PCodeBlock>& pcode_blocks,
                                                         const OverlayMap& mem, const std::string& func_name,
                                                         const LiftOptions& opts) {
  std::string fname = func_name;
  if (fname.empty()) {
    std::ostringstream oss;
    oss << "sub_" << std::hex << cfg.entry_va;
    fname = oss.str();
  }

  auto lm = std::make_unique<LiftedModule>(arch_, fname, cfg.entry_va);
  if (opts.image_end > opts.image_base) {
    lm->set_image_bounds(opts.image_base, opts.image_end);
  }
  llvm::LLVMContext& ctx = lm->context();
  llvm::Module& mod = lm->module();
  llvm::IRBuilder<> builder(ctx);

  const uint32_t ptr_bits = arch_ptr_size(arch_) * 8;
  auto* iptr_ty = llvm::Type::getIntNTy(ctx, ptr_bits);
  auto* i64_ty = llvm::Type::getInt64Ty(ctx);
  auto* i8_ty = llvm::Type::getInt8Ty(ctx);
  auto* void_ty = llvm::Type::getVoidTy(ctx);
  auto* target_ptr_ty = llvm::PointerType::get(ctx, kTargetAS);

  // Build function signature (Windows x64 / x86 ABI, custom FuncAbiSpec, or Raw State ABI)
  if (opts.raw_state_abi && opts.abi.is_custom()) {
    throw std::invalid_argument("LiftOptions: raw_state_abi cannot be combined with custom FuncAbiSpec");
  }
  if (opts.raw_state_stack_param && !opts.raw_state_abi) {
    throw std::invalid_argument("LiftOptions: raw_state_stack_param requires raw_state_abi=true");
  }
  std::optional<ResolvedAbiLayout> custom_abi;
  llvm::FunctionType* fty = nullptr;
  if (opts.raw_state_abi) {
    auto* local_ptr_ty = llvm::PointerType::get(ctx, kLocalAS);
    if (opts.raw_state_stack_param) {
      fty = llvm::FunctionType::get(iptr_ty, {local_ptr_ty, local_ptr_ty}, false);
    } else {
      fty = llvm::FunctionType::get(iptr_ty, {local_ptr_ty}, false);
    }
  } else if (opts.abi.is_custom()) {
    custom_abi =
        resolve_abi_layout(arch_, opts.abi.calling_conv, opts.abi.params, opts.abi.ret.value_or(AbiValKind::Gpr));
    fty = build_abi_function_type(*custom_abi, ctx);
  } else if (arch_ == Arch::X86_64) {
    // Win64 fastcall: rcx, rdx, r8, r9 -> rax
    fty = llvm::FunctionType::get(i64_ty, {i64_ty, i64_ty, i64_ty, i64_ty}, false);
  } else {
    // x86 cdecl/fastcall common registers
    fty = llvm::FunctionType::get(iptr_ty, {iptr_ty, iptr_ty}, false);
  }

  llvm::Function* fn = llvm::Function::Create(fty, llvm::Function::ExternalLinkage, fname, mod);
  fn->addFnAttr(intrinsics::kAttrEntryFunc);
  if (!opts.raw_state_abi) {
    if (custom_abi) {
      apply_abi_attrs_to_function(*fn, *custom_abi);
      for (const AbiParamSlot& p : custom_abi->params) {
        if (p.in_reg) {
          std::string nm = p.reg_name;
          for (char& c : nm) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
          }
          fn->getArg(p.param_index)->setName(nm);
        } else {
          fn->getArg(p.param_index)->setName("arg_stk_" + std::to_string(p.param_index));
        }
      }
    } else if (arch_ == Arch::X86_64) {
      fn->getArg(0)->setName("rcx");
      fn->getArg(1)->setName("rdx");
      fn->getArg(2)->setName("r8");
      fn->getArg(3)->setName("r9");
    } else {
      fn->setCallingConv(llvm::CallingConv::X86_FastCall);
      fn->addParamAttr(0, llvm::Attribute::InReg);
      fn->addParamAttr(1, llvm::Attribute::InReg);
      fn->getArg(0)->setName("ecx");
      fn->getArg(1)->setName("edx");
    }
  } else {
    fn->addFnAttr(intrinsics::kAttrRawStateAbi);
    fn->getArg(0)->setName("state");
    if (opts.raw_state_stack_param) {
      fn->addParamAttr(0, llvm::Attribute::NoAlias);
      fn->getArg(1)->setName("karyo_stack");
    }
  }

  // Gather canonical x86 / x86-64 architectural registers from SLEIGH
  std::vector<CanonicalReg> canonical_regs;
  auto add_canonical = [&](const std::string& nm) {
    if (auto vn = sleigh_.register_varnode(nm)) {
      canonical_regs.push_back(CanonicalReg{nm, vn->offset, vn->size, nullptr});
    }
  };

  auto add_vector_regs = [&](int count, const std::map<VA, PCodeBlock>& pblocks) {
    struct VecSlot {
      std::optional<PCodeVarnode> xmm;
      std::optional<PCodeVarnode> ymm;
      std::optional<PCodeVarnode> zmm;
      uint64_t base_off = 0;
      uint32_t max_possible = 0;
      uint32_t max_used = 0;
    };
    std::vector<VecSlot> slots(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
      auto& s = slots[static_cast<size_t>(i)];
      s.xmm = sleigh_.register_varnode("XMM" + std::to_string(i));
      s.ymm = sleigh_.register_varnode("YMM" + std::to_string(i));
      s.zmm = sleigh_.register_varnode("ZMM" + std::to_string(i));
      if (s.zmm) {
        s.base_off = s.zmm->offset;
        s.max_possible = s.zmm->size;
      } else if (s.ymm) {
        s.base_off = s.ymm->offset;
        s.max_possible = s.ymm->size;
      } else if (s.xmm) {
        s.base_off = s.xmm->offset;
        s.max_possible = s.xmm->size;
      }
    }
    auto observe_vec_vn = [&](const PCodeVarnode& vn) {
      if (vn.space != VarnodeSpace::Register || vn.size == 0) return;
      for (auto& s : slots) {
        if (s.max_possible == 0) continue;
        if (vn.offset >= s.base_off && vn.offset < s.base_off + s.max_possible) {
          const uint64_t rel_end = (vn.offset - s.base_off) + vn.size;
          const uint32_t clamped = static_cast<uint32_t>(std::min<uint64_t>(rel_end, s.max_possible));
          if (clamped > s.max_used) s.max_used = clamped;
          break;
        }
      }
    };
    for (const auto& [_, pb] : pblocks) {
      for (const auto& pi : pb.insns) {
        for (const auto& op : pi.ops) {
          if (op.output) observe_vec_vn(*op.output);
          for (const auto& inp : op.inputs)
            observe_vec_vn(inp);
        }
      }
    }
    for (int i = 0; i < count; ++i) {
      const auto& s = slots[static_cast<size_t>(i)];
      if (s.max_used > 32 && s.zmm) {
        add_canonical("ZMM" + std::to_string(i));
      } else if (s.max_used > 16 && s.ymm) {
        add_canonical("YMM" + std::to_string(i));
      } else if (s.xmm) {
        add_canonical("XMM" + std::to_string(i));
      } else if (s.ymm) {
        add_canonical("YMM" + std::to_string(i));
      } else if (s.zmm) {
        add_canonical("ZMM" + std::to_string(i));
      }
    }
  };

  for (const char* r : state_gpr_order(arch_)) {
    add_canonical(r);
  }
  add_canonical(ip_reg_name(arch_));
  for (uint32_t i = 0; i < X86SimdLayout::kX87RegCount; ++i) {
    add_canonical("ST" + std::to_string(i));
  }

  std::unordered_set<uint64_t> flag_offsets;
  for (const char* fl : kX86LiftedFlags) {
    if (auto vn = sleigh_.register_varnode(fl)) {
      canonical_regs.push_back(CanonicalReg{fl, vn->offset, vn->size, nullptr});
      if (is_x86_core_status_flag(fl)) {
        flag_offsets.insert(vn->offset);
      }
    }
  }

  const std::optional<PCodeVarnode> gs_off_vn = sleigh_.register_varnode("GS_OFFSET");
  const std::optional<PCodeVarnode> fs_off_vn = sleigh_.register_varnode("FS_OFFSET");
  auto seg_as_for_reg = [&](uint64_t off, uint32_t sz) -> unsigned {
    if (gs_off_vn && off == gs_off_vn->offset && sz == gs_off_vn->size) return kX64GsAS;
    if (fs_off_vn && off == fs_off_vn->offset && sz == fs_off_vn->size) return kX86FsAS;
    return 0;
  };

  // Materialize P-Code blocks up front so overlapping non-canonical Register slots merge cleanly.
  std::map<VA, PCodeBlock> mat_pblocks;
  for (const auto& [bb_va, bb] : cfg.blocks) {
    auto pbit = pcode_blocks.find(bb_va);
    PCodeBlock pb = (pbit != pcode_blocks.end()) ? pbit->second : sleigh_.lift_block(mem, bb);
    if (opts.eliminate_dead_flags) {
      eliminate_dead_pcode_ops(pb, flag_offsets, /*flags_live_at_exit=*/!bb.is_return_block);
    }
    mat_pblocks.emplace(bb_va, std::move(pb));
  }

  // Size each architectural vector register slot to the widest sub-register actually accessed
  // in `mat_pblocks` (XMM=16B, YMM=32B, ZMM=64B). Always using ZMM (i512) forces every SSE
  // instruction into 512-bit read-modify-writes that keep dead upper-lane call clobbers live.
  add_vector_regs(static_cast<int>(X86SimdLayout::max_vec_regs(arch_)), mat_pblocks);

  auto find_parent_reg = [&](uint64_t offset, uint32_t size) -> CanonicalReg* {
    for (auto& cr : canonical_regs) {
      if (offset >= cr.offset && (offset + size) <= (cr.offset + cr.size)) {
        return &cr;
      }
    }
    return nullptr;
  };

  {
    std::vector<VarnodeByteSlot> extra_raw;
    auto collect_extra = [&](const PCodeVarnode& vn) {
      if (vn.space != VarnodeSpace::Register || vn.size == 0) return;
      if (seg_as_for_reg(vn.offset, vn.size) != 0) return;
      if (find_parent_reg(vn.offset, vn.size) != nullptr) return;
      extra_raw.push_back({vn.offset, vn.size, vn.reg_name});
    };
    for (const auto& [_, pb] : mat_pblocks) {
      for (const auto& pi : pb.insns) {
        for (const auto& op : pi.ops) {
          if (op.output) collect_extra(*op.output);
          for (const auto& inp : op.inputs)
            collect_extra(inp);
        }
      }
    }
    for (const auto& slot : merge_varnode_byte_intervals(std::move(extra_raw))) {
      std::string nm = slot.hint.empty() ? ("reg_" + std::to_string(slot.offset)) : slot.hint;
      canonical_regs.push_back(CanonicalReg{std::move(nm), slot.offset, slot.size, nullptr});
    }
  }

  // Entry block: create clean local allocas for all architectural and merged register slots
  auto* entry_bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  builder.SetInsertPoint(entry_bb);

  for (auto& cr : canonical_regs) {
    auto* rty = llvm::Type::getIntNTy(ctx, cr.size * 8);
    cr.alloca = builder.CreateAlloca(rty, nullptr, cr.name);
    builder.CreateStore(llvm::ConstantInt::get(rty, 0), cr.alloca);
  }

  // Local stack frame buffer (64 KB) for RSP/ESP unless `raw_state_stack_param` supplies
  // caller-owned `ptr %karyo_stack` directly (preventing uninitialized-alloca folding on VM handlers).
  llvm::ArrayType* stack_arr_ty = nullptr;
  llvm::AllocaInst* stack_alloca = nullptr;
  llvm::Value* stack_top_int = nullptr;
  if (opts.raw_state_abi && opts.raw_state_stack_param) {
    stack_top_int = builder.CreatePtrToInt(fn->getArg(1), iptr_ty);
  } else {
    stack_arr_ty = llvm::ArrayType::get(i8_ty, kLiftedStackBufSize);
    stack_alloca = builder.CreateAlloca(stack_arr_ty, nullptr, intrinsics::kStackAllocaPrefix);
    auto* stack_top_ptr = builder.CreateInBoundsGEP(
        stack_arr_ty, stack_alloca,
        {llvm::ConstantInt::get(iptr_ty, 0), llvm::ConstantInt::get(iptr_ty, kLiftedEntryStackOff)});
    stack_top_int = builder.CreatePtrToInt(stack_top_ptr, iptr_ty);
  }

  // Map register name -> CanonicalReg*
  std::unordered_map<std::string, CanonicalReg*> reg_by_name;
  for (auto& cr : canonical_regs)
    reg_by_name[cr.name] = &cr;

  // Ordered GPR table for raw_state_abi marshaling (matches PEPatcher ABI shim layout)
  const auto gpr_order = karyo::state_gpr_order(arch_);

  // Seed ABI arguments & RSP/ESP
  if (auto* sp_cr = find_reg(reg_by_name, sp_reg_name(arch_))) {
    builder.CreateStore(stack_top_int, sp_cr->alloca);
  }
  if (!opts.raw_state_abi) {
    if (custom_abi) {
      for (const AbiParamSlot& p : custom_abi->params) {
        llvm::Value* raw_int = bitcast_abi_val_to_int(builder, fn->getArg(p.param_index), arch_, p.kind);
        if (p.in_reg) {
          CanonicalReg* cr = find_reg(reg_by_name, p.reg_name);
          if (!cr) {
            if (auto vn = sleigh_.register_varnode(p.reg_name)) {
              cr = find_parent_reg(vn->offset, vn->size);
            }
          }
          if (cr) {
            auto* dst_ty = llvm::Type::getIntNTy(ctx, cr->size * 8u);
            llvm::Value* coerced =
                (raw_int->getType() == dst_ty) ? raw_int : builder.CreateZExtOrTrunc(raw_int, dst_ty);
            builder.CreateStore(coerced, cr->alloca);
          }
        } else {
          const uint64_t slot_off = static_cast<uint64_t>(kLiftedEntryStackOff) + p.stack_offset;
          if (slot_off + p.byte_size <= kLiftedStackBufSize) {
            auto* slot_ptr = builder.CreateInBoundsGEP(
                stack_arr_ty, stack_alloca,
                {llvm::ConstantInt::get(iptr_ty, 0), llvm::ConstantInt::get(iptr_ty, slot_off)});
            builder.CreateAlignedStore(raw_int, slot_ptr, llvm::Align(1));
          }
        }
      }
    } else if (arch_ == Arch::X86_64) {
      constexpr std::array<std::string_view, 4> kWin64Args = {"RCX", "RDX", "R8", "R9"};
      for (size_t i = 0; i < kWin64Args.size(); ++i) {
        if (auto* cr = find_reg(reg_by_name, kWin64Args[i])) {
          builder.CreateStore(fn->getArg(static_cast<unsigned>(i)), cr->alloca);
        }
      }
    } else {
      constexpr std::array<std::string_view, 2> kWin32Args = {"ECX", "EDX"};
      for (size_t i = 0; i < kWin32Args.size(); ++i) {
        if (auto* cr = find_reg(reg_by_name, kWin32Args[i])) {
          builder.CreateStore(fn->getArg(static_cast<unsigned>(i)), cr->alloca);
        }
      }
    }
  } else {
    llvm::Value* state_ptr = fn->getArg(0);
    for (size_t idx = 0; idx < gpr_order.size(); ++idx) {
      const char* rname = gpr_order[idx];
      if (std::string_view(rname) == sp_reg_name(arch_)) continue;
      if (auto* cr = find_reg(reg_by_name, rname)) {
        llvm::Value* slot = builder.CreateInBoundsGEP(iptr_ty, state_ptr, llvm::ConstantInt::get(iptr_ty, idx));
        llvm::LoadInst* val = builder.CreateLoad(iptr_ty, slot);
        // Architectural entry GPRs in `raw_state_abi` are always initialized concrete values.
        val->setMetadata(llvm::LLVMContext::MD_noundef, llvm::MDNode::get(ctx, {}));
        builder.CreateStore(val, cr->alloca);
      }
    }
  }

  // Pre-create LLVM BasicBlocks for all CFG basic blocks
  std::map<VA, llvm::BasicBlock*> va_to_bb;
  for (const auto& [va, _] : cfg.blocks) {
    std::ostringstream oss;
    oss << "bb_" << std::hex << va;
    va_to_bb[va] = llvm::BasicBlock::Create(ctx, oss.str(), fn);
  }

  // Exit block returning ABI return register(s) (and marshaling live-outs in raw_state_abi mode)
  auto* exit_bb = llvm::BasicBlock::Create(ctx, "exit", fn);
  {
    llvm::IRBuilder<> exb(exit_bb);
    if (opts.raw_state_abi) {
      llvm::Value* state_ptr = fn->getArg(0);
      for (size_t idx = 0; idx < gpr_order.size(); ++idx) {
        const char* rname = gpr_order[idx];
        if (std::string_view(rname) == sp_reg_name(arch_)) continue;
        if (auto* cr = find_reg(reg_by_name, rname)) {
          llvm::Value* val = exb.CreateLoad(iptr_ty, cr->alloca);
          llvm::Value* slot = exb.CreateInBoundsGEP(iptr_ty, state_ptr, llvm::ConstantInt::get(iptr_ty, idx));
          exb.CreateStore(val, slot);
        }
      }
    }
    const AbiValKind ret_kind = custom_abi ? custom_abi->ret.kind : AbiValKind::Gpr;
    if (ret_kind == AbiValKind::Void) {
      exb.CreateRetVoid();
    } else if (ret_kind == AbiValKind::Gpr64) {
      llvm::Value* lo = llvm::ConstantInt::get(iptr_ty, 0);
      llvm::Value* hi = llvm::ConstantInt::get(iptr_ty, 0);
      if (auto* cr = find_reg(reg_by_name, "EAX")) lo = exb.CreateLoad(iptr_ty, cr->alloca);
      if (auto* cr = find_reg(reg_by_name, "EDX")) hi = exb.CreateLoad(iptr_ty, cr->alloca);
      llvm::Value* lo64 = exb.CreateZExt(lo, i64_ty);
      llvm::Value* hi64 = exb.CreateShl(exb.CreateZExt(hi, i64_ty), exb.getInt64(32));
      exb.CreateRet(exb.CreateOr(lo64, hi64, "ret_val"));
    } else if (is_xmm_abi_kind(ret_kind)) {
      CanonicalReg* cr = find_reg(reg_by_name, "XMM0");
      if (!cr) {
        if (auto vn = sleigh_.register_varnode("XMM0")) {
          cr = find_parent_reg(vn->offset, vn->size);
        }
      }
      llvm::Value* raw = llvm::ConstantInt::get(llvm::Type::getIntNTy(ctx, abi_val_kind_bits(arch_, ret_kind)), 0);
      if (cr) {
        raw = exb.CreateLoad(llvm::Type::getIntNTy(ctx, cr->size * 8u), cr->alloca);
      }
      exb.CreateRet(bitcast_int_to_abi_val(exb, raw, arch_, ret_kind));
    } else {
      llvm::Value* ret_val = llvm::ConstantInt::get(iptr_ty, 0);
      if (auto* ret_cr = find_reg(reg_by_name, ret_reg_name(arch_))) {
        ret_val = exb.CreateLoad(iptr_ty, ret_cr->alloca, "ret_val");
      }
      exb.CreateRet(ret_val);
    }
  }

  const unsigned karyo_va_kind = ctx.getMDKindID(intrinsics::kMdVa);
  auto make_va_md = [&](VA va) -> llvm::MDNode* {
    return llvm::MDNode::get(ctx, {llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, va))});
  };
  auto emit_unexplored_term = [&](llvm::IRBuilder<>& b, VA target_va, llvm::MDNode* va_md) {
    auto* call =
        b.CreateCall(intrinsics::get_or_insert_unexplored(mod, ptr_bits), {llvm::ConstantInt::get(iptr_ty, target_va)});
    call->setDoesNotReturn();
    auto* unreach = b.CreateUnreachable();
    if (va_md) {
      call->setMetadata(karyo_va_kind, va_md);
      unreach->setMetadata(karyo_va_kind, va_md);
    }
  };
  auto create_unexplored_bb = [&](VA target_va, llvm::MDNode* va_md) -> llvm::BasicBlock* {
    auto* ubb = llvm::BasicBlock::Create(ctx, "unexplored", fn);
    llvm::IRBuilder<> ub(ubb);
    emit_unexplored_term(ub, target_va, va_md);
    return ubb;
  };

  // Branch from entry to CFG entry block (or fail closed if entry VA is absent)
  if (va_to_bb.contains(cfg.entry_va)) {
    builder.CreateBr(va_to_bb[cfg.entry_va]);
  } else {
    emit_unexplored_term(builder, cfg.entry_va, nullptr);
  }

  // Helpers for minimal Karyo intrinsics
  auto get_call_helper = [&](const std::string& sym) -> llvm::FunctionCallee {
    auto* cty = llvm::FunctionType::get(iptr_ty, {iptr_ty, iptr_ty, iptr_ty, iptr_ty}, false);
    return mod.getOrInsertFunction(sym, cty);
  };
  auto get_indirect_call_helper = [&]() -> llvm::FunctionCallee {
    return intrinsics::get_or_insert_call_indirect(mod, ptr_bits);
  };
  auto get_indirect_jmp_helper = [&]() -> llvm::FunctionCallee {
    return intrinsics::get_or_insert_jump_indirect(mod, ptr_bits);
  };
  uint64_t next_ind_site_id = 0;

  auto tag_untagged_block = [&](llvm::BasicBlock* b, llvm::MDNode* md) {
    if (!b || !md) return;
    for (auto& I : *b) {
      if (!I.getMetadata(karyo_va_kind)) {
        I.setMetadata(karyo_va_kind, md);
      }
    }
  };

  uint64_t next_clobber_site = 1;
  auto clobber_volatile_after_call = [&]() {
    const uint64_t site_id = next_clobber_site++;
    const char* ret_r = ret_reg_name(arch_);
    auto clobber_reg_range = [&](CanonicalReg* cr, uint32_t start_byte, uint32_t byte_len) {
      uint32_t cur = start_byte;
      const uint32_t end = std::min(cr->size, start_byte + byte_len);
      while (cur < end) {
        uint32_t chunk = next_clobber_chunk_size(end - cur);
        auto clob_fn = intrinsics::get_or_insert_clobber_reg(mod, chunk * 8);
        llvm::Value* v = builder.CreateCall(
            clob_fn, {llvm::ConstantInt::get(builder.getInt32Ty(), static_cast<uint32_t>(cr->offset + cur)),
                      llvm::ConstantInt::get(i64_ty, site_id)});
        llvm::Value* ptr = (cur == 0)
                               ? static_cast<llvm::Value*>(cr->alloca)
                               : builder.CreateInBoundsGEP(builder.getInt8Ty(), cr->alloca, builder.getInt64(cur));
        builder.CreateAlignedStore(v, ptr, llvm::Align(1));
        cur += chunk;
      }
    };
    auto clobber_reg = [&](const char* rname) {
      if (auto* cr = find_reg(reg_by_name, rname)) {
        clobber_reg_range(cr, 0, cr->size);
      }
    };
    for (const char* vr : volatile_gprs(arch_)) {
      if (std::string_view(vr) == ret_r) continue;
      clobber_reg(vr);
    }
    for (const char* fl : kX86CoreStatusFlags) {
      clobber_reg(fl);
    }
    const uint32_t vol_vecs = X86SimdLayout::volatile_vec_count(arch_);
    const uint32_t max_vecs = X86SimdLayout::max_vec_regs(arch_);
    for (uint32_t i = 0; i < max_vecs; ++i) {
      CanonicalReg* cr = nullptr;
      std::string num = std::to_string(i);
      for (const char* pfx : {"ZMM", "YMM", "XMM"}) {
        if (auto* found = find_reg(reg_by_name, pfx + num)) {
          cr = found;
          break;
        }
      }
      if (!cr) continue;
      if (i < vol_vecs || i >= 16) {
        clobber_reg_range(cr, 0, cr->size);
      } else if (cr->size > X86SimdLayout::kXmmWidthBytes) {
        clobber_reg_range(cr, X86SimdLayout::kXmmWidthBytes, cr->size - X86SimdLayout::kXmmWidthBytes);
      }
    }
    for (const char* st_reg : kX87StackRegs) {
      clobber_reg(st_reg);
    }
  };

  // Lift each CFG basic block
  for (const auto& [bb_va, bb] : cfg.blocks) {
    const PCodeBlock& pblock = mat_pblocks.at(bb_va);

    llvm::BasicBlock* cur_bb = va_to_bb[bb_va];
    builder.SetInsertPoint(cur_bb);

    // Unified merged Unique temporary storage scoped per block
    struct UniqueSlot {
      uint64_t offset = 0;
      uint32_t size = 0;
      llvm::AllocaInst* alloca = nullptr;
    };
    std::vector<UniqueSlot> unique_slots;
    {
      std::vector<VarnodeByteSlot> u_raw;
      auto collect_u = [&](const PCodeVarnode& vn) {
        if (vn.space == VarnodeSpace::Unique && vn.size > 0) u_raw.push_back({vn.offset, vn.size, {}});
      };
      for (const auto& pi : pblock.insns) {
        for (const auto& op : pi.ops) {
          if (op.output) collect_u(*op.output);
          for (const auto& inp : op.inputs)
            collect_u(inp);
        }
      }
      llvm::IRBuilder<> eb(entry_bb, entry_bb->begin());
      for (const auto& s : merge_varnode_byte_intervals(std::move(u_raw))) {
        auto* ty = llvm::Type::getIntNTy(ctx, s.size * 8);
        auto* a = eb.CreateAlloca(ty, nullptr, "u");
        eb.CreateStore(llvm::ConstantInt::get(ty, 0), a);
        unique_slots.push_back({s.offset, s.size, a});
      }
    }
    auto find_unique_slot = [&](uint64_t off, uint32_t sz) -> const UniqueSlot* {
      for (const auto& us : unique_slots) {
        if (off >= us.offset && (off + sz) <= (us.offset + us.size)) return &us;
      }
      return nullptr;
    };

    auto coerce_int = [&](llvm::Value* v, unsigned bits) -> llvm::Value* {
      auto* target_ty = llvm::Type::getIntNTy(ctx, bits);
      if (v->getType() == target_ty) return v;
      if (v->getType()->isIntegerTy()) {
        unsigned src_bits = v->getType()->getIntegerBitWidth();
        if (src_bits < bits) return builder.CreateZExt(v, target_ty);
        if (src_bits > bits) return builder.CreateTrunc(v, target_ty);
      }
      return builder.CreateBitCast(v, target_ty);
    };

    auto read_slot_slice = [&](uint64_t slot_off, uint32_t slot_sz, llvm::AllocaInst* alloca, uint64_t vn_off,
                               uint32_t vn_sz) -> llvm::Value* {
      auto* pty = llvm::Type::getIntNTy(ctx, slot_sz * 8);
      llvm::Value* pval = builder.CreateLoad(pty, alloca);
      uint64_t byte_off = vn_off - slot_off;
      if (byte_off > 0) {
        pval = builder.CreateLShr(pval, llvm::ConstantInt::get(pty, byte_off * 8));
      }
      return coerce_int(pval, vn_sz * 8);
    };

    auto write_slot_slice = [&](uint64_t slot_off, uint32_t slot_sz, llvm::AllocaInst* alloca, bool is_gpr64,
                                uint64_t vn_off, uint32_t vn_sz, llvm::Value* val) {
      const uint32_t byte_off = static_cast<uint32_t>(vn_off - slot_off);
      const SubRegWritePlan plan = plan_subreg_write(arch_, is_gpr64, slot_sz, byte_off, vn_sz);
      if (plan.policy == SubRegWritePolicy::FullReplace) {
        builder.CreateStore(val, alloca);
      } else if (plan.policy == SubRegWritePolicy::ZeroExtendFull) {
        auto* pty = llvm::Type::getIntNTy(ctx, slot_sz * 8);
        builder.CreateStore(builder.CreateZExt(val, pty), alloca);
      } else {
        auto* pty = llvm::Type::getIntNTy(ctx, slot_sz * 8);
        llvm::APInt mask = subreg_write_bit_mask(slot_sz * 8, plan.bit_shift, plan.bit_width);
        llvm::Value* old_v = builder.CreateLoad(pty, alloca);
        llvm::Value* cleared = builder.CreateAnd(old_v, llvm::ConstantInt::get(pty, ~mask));
        llvm::Value* ext = builder.CreateZExt(val, pty);
        if (plan.bit_shift > 0) {
          ext = builder.CreateShl(ext, llvm::ConstantInt::get(pty, plan.bit_shift));
        }
        builder.CreateStore(builder.CreateOr(cleared, ext), alloca);
      }
    };

    struct SegVal {
      llvm::Value* val = nullptr;
      unsigned seg_as = 0;
      llvm::Value* seg_off = nullptr;
    };
    struct UniqueSegTag {
      uint64_t offset = 0;
      uint32_t size = 0;
      unsigned seg_as = 0;
      llvm::Value* seg_off = nullptr;
      bool from_entry_dom = false;
      size_t def_op_idx = 0;
    };
    std::vector<UniqueSegTag> unique_segs;
    bool cur_in_entry_dom = true;
    size_t cur_op_idx = 0;

    auto read_varnode = [&](const PCodeVarnode& vn) -> SegVal {
      unsigned bits = vn.size * 8;
      auto* ty = llvm::Type::getIntNTy(ctx, bits);
      switch (vn.space) {
        case VarnodeSpace::Const:
          return {llvm::ConstantInt::get(ty, vn.offset, false), 0, nullptr};
        case VarnodeSpace::Unique: {
          llvm::Value* v = llvm::ConstantInt::get(ty, 0);
          if (const auto* us = find_unique_slot(vn.offset, vn.size)) {
            v = read_slot_slice(us->offset, us->size, us->alloca, vn.offset, vn.size);
          }
          for (const auto& ts : unique_segs) {
            if (ts.offset == vn.offset && ts.size == vn.size) {
              return {v, ts.seg_as, ts.seg_off};
            }
          }
          return {v, 0, nullptr};
        }
        case VarnodeSpace::Register: {
          if (unsigned sas = seg_as_for_reg(vn.offset, vn.size); sas != 0) {
            return {llvm::ConstantInt::get(ty, 0), sas, llvm::ConstantInt::get(iptr_ty, 0)};
          }
          if (auto* parent = find_parent_reg(vn.offset, vn.size)) {
            return {read_slot_slice(parent->offset, parent->size, parent->alloca, vn.offset, vn.size), 0, nullptr};
          }
          return {llvm::ConstantInt::get(ty, 0), 0, nullptr};
        }
        case VarnodeSpace::Ram: {
          auto* ptr = builder.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, vn.offset), target_ptr_ty);
          return {builder.CreateLoad(ty, ptr), 0, nullptr};
        }
        default:
          return {llvm::ConstantInt::get(ty, 0), 0, nullptr};
      }
    };

    auto write_varnode_sv = [&](const PCodeVarnode& vn, const SegVal& raw_sv) {
      unsigned bits = vn.size * 8;
      llvm::Value* val = coerce_int(raw_sv.val, bits);
      switch (vn.space) {
        case VarnodeSpace::Unique: {
          if (const auto* us = find_unique_slot(vn.offset, vn.size)) {
            write_slot_slice(us->offset, us->size, us->alloca, false, vn.offset, vn.size, val);
          }
          unique_segs.erase(std::remove_if(unique_segs.begin(), unique_segs.end(),
                                           [&](const UniqueSegTag& t) {
                                             return t.offset < vn.offset + vn.size && t.offset + t.size > vn.offset;
                                           }),
                            unique_segs.end());
          if (raw_sv.seg_as != 0) {
            unique_segs.push_back({vn.offset, vn.size, raw_sv.seg_as, raw_sv.seg_off, cur_in_entry_dom, cur_op_idx});
          }
          break;
        }
        case VarnodeSpace::Register: {
          if (auto* parent = find_parent_reg(vn.offset, vn.size)) {
            const bool parent_is_gpr = (arch_ == Arch::X86_64) && is_x64_gpr_offset(parent->offset);
            write_slot_slice(parent->offset, parent->size, parent->alloca, parent_is_gpr, vn.offset, vn.size, val);
          }
          break;
        }
        case VarnodeSpace::Ram: {
          auto* ptr = builder.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, vn.offset), target_ptr_ty);
          builder.CreateStore(val, ptr);
          break;
        }
        default:
          break;
      }
    };
    auto write_varnode = [&](const PCodeVarnode& vn, llvm::Value* val) {
      write_varnode_sv(vn, SegVal{val, 0, nullptr});
    };

    // Emit P-Code instructions for this basic block
    for (size_t i_idx = 0; i_idx < pblock.insns.size(); ++i_idx) {
      const auto& pinsn = pblock.insns[i_idx];
      if (llvm_compat::get_terminator_or_null(builder.GetInsertBlock()) != nullptr) break;

      llvm::MDNode* insn_va_md = make_va_md(pinsn.va);
      llvm::BasicBlock* start_bb = builder.GetInsertBlock();
      std::map<size_t, llvm::BasicBlock*> intra_bbs;
      llvm::SmallVector<llvm::BasicBlock*, 4> created_bbs;
      llvm::BasicBlock* next_insn_bb = nullptr;
      struct InsnVaTagger {
        llvm::BasicBlock* start_bb;
        llvm::IRBuilder<>& builder;
        std::map<size_t, llvm::BasicBlock*>& intra_bbs;
        llvm::SmallVector<llvm::BasicBlock*, 4>& created_bbs;
        llvm::BasicBlock*& next_insn_bb;
        llvm::MDNode* md;
        std::function<void(llvm::BasicBlock*, llvm::MDNode*)> tag_fn;
        ~InsnVaTagger() {
          tag_fn(start_bb, md);
          tag_fn(builder.GetInsertBlock(), md);
          for (auto& [_, ibb] : intra_bbs) {
            tag_fn(ibb, md);
          }
          for (llvm::BasicBlock* cbb : created_bbs) {
            tag_fn(cbb, md);
          }
          tag_fn(next_insn_bb, md);
        }
      } va_tagger{start_bb, builder, intra_bbs, created_bbs, next_insn_bb, insn_va_md, tag_untagged_block};

      unique_segs.clear();

      if (i_idx < bb.instructions.size()) {
        const SpecialInsnKind skind = classify_special_insn(bb.instructions[i_idx]);
        if (skind == SpecialInsnKind::ShadowStackNoop) {
          continue;
        }
        if (skind == SpecialInsnKind::Mfence) {
          builder.CreateFence(llvm::AtomicOrdering::SequentiallyConsistent);
          continue;
        }
        if (skind == SpecialInsnKind::Lfence) {
          builder.CreateFence(llvm::AtomicOrdering::Acquire);
          continue;
        }
        if (skind == SpecialInsnKind::Sfence) {
          builder.CreateFence(llvm::AtomicOrdering::Release);
          continue;
        }
        if (skind == SpecialInsnKind::Trap) {
          emit_trap_intrinsic(builder, mod);
          break;
        }
        if (skind == SpecialInsnKind::FastFail) {
          const char* code_reg = (arch_ == Arch::X86_64) ? "RCX" : "ECX";
          llvm::Value* code_v = llvm::ConstantInt::get(iptr_ty, 0);
          if (auto* code_cr = find_reg(reg_by_name, code_reg)) {
            code_v = builder.CreateLoad(iptr_ty, code_cr->alloca);
          }
          emit_fastfail_intrinsic(builder, mod, arch_, code_v);
          break;
        }
        auto load32_reg = [&](const char* r64, const char* r32) -> llvm::Value* {
          const char* rn = (arch_ == Arch::X86_64) ? r64 : r32;
          auto* cr = find_reg(reg_by_name, rn);
          if (!cr) return builder.getInt32(0);
          return coerce_int(builder.CreateLoad(llvm::Type::getIntNTy(ctx, cr->size * 8), cr->alloca), 32);
        };
        auto store_res32 = [&](const char* r64, const char* r32, llvm::Value* v32) {
          const char* rn = (arch_ == Arch::X86_64) ? r64 : r32;
          auto* cr = find_reg(reg_by_name, rn);
          if (!cr) return;
          llvm::Value* ext = (arch_ == Arch::X86_64) ? builder.CreateZExt(v32, i64_ty) : v32;
          builder.CreateStore(ext, cr->alloca);
        };
        if (skind == SpecialInsnKind::Cpuid) {
          llvm::Value* res = emit_x86_cpuid_intrinsic(builder, mod, load32_reg("RAX", "EAX"), load32_reg("RCX", "ECX"));
          store_res32("RAX", "EAX", builder.CreateExtractValue(res, 0));
          store_res32("RBX", "EBX", builder.CreateExtractValue(res, 1));
          store_res32("RCX", "ECX", builder.CreateExtractValue(res, 2));
          store_res32("RDX", "EDX", builder.CreateExtractValue(res, 3));
          continue;
        }
        if (skind == SpecialInsnKind::Rdtsc) {
          llvm::Value* tsc = emit_x86_rdtsc_intrinsic(builder, mod);
          store_res32("RAX", "EAX", builder.CreateTrunc(tsc, builder.getInt32Ty()));
          store_res32("RDX", "EDX", builder.CreateTrunc(builder.CreateLShr(tsc, 32), builder.getInt32Ty()));
          continue;
        }
        if (skind == SpecialInsnKind::Rdtscp) {
          llvm::Value* res = emit_x86_rdtscp_intrinsic(builder, mod);
          store_res32("RAX", "EAX", builder.CreateExtractValue(res, 0));
          store_res32("RDX", "EDX", builder.CreateExtractValue(res, 1));
          store_res32("RCX", "ECX", builder.CreateExtractValue(res, 2));
          continue;
        }
      }

      // Pre-scan for intra-instruction relative P-Code branch targets (CMOVcc, CMPXCHG, REP, etc.)
      // and self-loop back-edges (`BRANCH ram(pinsn.va)` for mid-block `REP*`).
      bool has_self_loop = false;
      bool has_backward_intra_branch = false;
      size_t min_back_target = pinsn.ops.size();
      size_t max_back_src = 0;
      for (size_t op_i = 0; op_i < pinsn.ops.size(); ++op_i) {
        const auto& op = pinsn.ops[op_i];
        auto opc = static_cast<ghidra::OpCode>(op.opcode);
        if ((opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH) && !op.inputs.empty()) {
          if (op.inputs[0].space == VarnodeSpace::Const) {
            int64_t rel = sext_pcode_rel(op.inputs[0]);
            int64_t target_idx = static_cast<int64_t>(op_i) + rel;
            if (target_idx >= 0 && target_idx <= static_cast<int64_t>(pinsn.ops.size())) {
              size_t tidx = static_cast<size_t>(target_idx);
              if (!intra_bbs.contains(tidx)) {
                intra_bbs[tidx] = llvm::BasicBlock::Create(ctx, "intra", fn);
              }
              if (tidx <= op_i) {
                has_backward_intra_branch = true;
                min_back_target = std::min(min_back_target, tidx);
                max_back_src = std::max(max_back_src, op_i);
              }
            }
          } else if (op.inputs[0].offset == pinsn.va) {
            has_self_loop = true;
          }
        }
      }

      auto is_unique_written_after = [&](size_t after_op_idx, uint64_t off, uint32_t sz) -> bool {
        for (size_t k = after_op_idx + 1; k < pinsn.ops.size(); ++k) {
          if (pinsn.ops[k].output && pinsn.ops[k].output->space == VarnodeSpace::Unique &&
              pinsn.ops[k].output->size > 0) {
            const uint64_t w_off = pinsn.ops[k].output->offset;
            const uint32_t w_sz = pinsn.ops[k].output->size;
            if (w_off < off + sz && off < w_off + w_sz) return true;
          }
        }
        return false;
      };

      std::unordered_map<llvm::BasicBlock*, std::vector<std::vector<UniqueSegTag>>> intra_incoming_segs;
      auto record_edge_segs = [&](llvm::BasicBlock* target_bb) {
        if (target_bb) {
          intra_incoming_segs[target_bb].push_back(unique_segs);
        }
      };
      auto enter_intra_bb = [&](llvm::BasicBlock* target_bb, bool in_back_loop_region = false) {
        builder.SetInsertPoint(target_bb);
        auto it = intra_incoming_segs.find(target_bb);
        if (it == intra_incoming_segs.end() || it->second.empty()) {
          unique_segs.clear();
          return;
        }
        const auto& preds = it->second;
        std::vector<UniqueSegTag> merged;
        for (const auto& cand : preds[0]) {
          bool all_match = true;
          for (size_t pi = 1; pi < preds.size(); ++pi) {
            const bool found = std::any_of(preds[pi].begin(), preds[pi].end(), [&](const UniqueSegTag& other) {
              return other.offset == cand.offset && other.size == cand.size && other.seg_as == cand.seg_as &&
                     other.seg_off == cand.seg_off;
            });
            if (!found) {
              all_match = false;
              break;
            }
          }
          if (all_match && in_back_loop_region) {
            // Backward branches may enter a loop region from arbitrary predecessors not yet emitted
            // (including irreducible multi-entry loops), so only tags defined unconditionally in the
            // instruction's entry block before any branch and never overwritten later may survive.
            if (!cand.from_entry_dom || is_unique_written_after(cand.def_op_idx, cand.offset, cand.size)) {
              all_match = false;
            }
          }
          if (all_match) {
            merged.push_back(cand);
          }
        }
        unique_segs = std::move(merged);
      };

      cur_in_entry_dom = !has_self_loop;
      cur_op_idx = 0;

      llvm::BasicBlock* insn_start_bb = nullptr;
      if (has_self_loop) {
        insn_start_bb = llvm::BasicBlock::Create(ctx, "insn_loop", fn);
        if (llvm_compat::get_terminator_or_null(builder.GetInsertBlock()) == nullptr) {
          builder.CreateBr(insn_start_bb);
        }
        unique_segs.clear();
        builder.SetInsertPoint(insn_start_bb);
      }

      VA insn_next_va = pinsn.va + pinsn.length;
      auto get_next_insn_bb = [&]() -> llvm::BasicBlock* {
        if (!next_insn_bb) {
          next_insn_bb = llvm::BasicBlock::Create(ctx, "inst_next", fn);
        }
        return next_insn_bb;
      };

      const LockedAtomicPlan atomic_plan = analyze_locked_atomic(pinsn, sleigh_);
      llvm::Value* atomic_old_val = nullptr;
      llvm::Value* atomic_new_val = nullptr;

      for (size_t op_i = 0; op_i < pinsn.ops.size(); ++op_i) {
        cur_op_idx = op_i;
        if (auto it = intra_bbs.find(op_i); it != intra_bbs.end()) {
          cur_in_entry_dom = false;
          if (llvm_compat::get_terminator_or_null(builder.GetInsertBlock()) == nullptr) {
            record_edge_segs(it->second);
            builder.CreateBr(it->second);
          }
          const bool in_back_loop = has_backward_intra_branch && op_i >= min_back_target && op_i <= max_back_src;
          enter_intra_bb(it->second, in_back_loop);
        }

        if (llvm_compat::get_terminator_or_null(builder.GetInsertBlock()) != nullptr) continue;

        const auto& op = pinsn.ops[op_i];
        auto opc = static_cast<ghidra::OpCode>(op.opcode);

        switch (opc) {
          case ghidra::CPUI_COPY:
            write_varnode_sv(*op.output, read_varnode(op.inputs[0]));
            break;

          case ghidra::CPUI_LOAD: {
            if (atomic_plan.kind == LockedAtomicKind::Rmw) {
              if (atomic_plan.has_post_store_load(op_i) && atomic_new_val != nullptr) {
                write_varnode(*op.output, atomic_new_val);
                break;
              }
              if (atomic_plan.has_pre_store_load(op_i) && atomic_old_val != nullptr) {
                write_varnode(*op.output, atomic_old_val);
                break;
              }
            }
            // inputs[0] = space id const, inputs[1] = address
            SegVal addr_sv = read_varnode(op.inputs[1]);
            llvm::Value* ptr = (addr_sv.seg_as != 0)
                                   ? builder.CreateIntToPtr(coerce_int(addr_sv.seg_off, ptr_bits),
                                                            llvm::PointerType::get(ctx, addr_sv.seg_as))
                                   : builder.CreateIntToPtr(coerce_int(addr_sv.val, ptr_bits), target_ptr_ty);
            if (atomic_plan.kind == LockedAtomicKind::Rmw && op_i == atomic_plan.first_load_idx) {
              llvm::Value* rhs_v = coerce_int(read_varnode(atomic_plan.rmw_rhs).val, atomic_plan.width_bytes * 8);
              atomic_old_val =
                  builder.CreateAtomicRMW(atomic_plan.rmw_op, ptr, rhs_v, llvm::Align(atomic_plan.width_bytes),
                                          llvm::AtomicOrdering::SequentiallyConsistent);
              atomic_new_val = compute_atomic_rmw_new_val(builder, atomic_plan.rmw_op, atomic_old_val, rhs_v);
              write_varnode(*op.output, atomic_old_val);
              break;
            }
            if (atomic_plan.kind == LockedAtomicKind::CmpXchg && op_i == atomic_plan.first_load_idx) {
              const unsigned abits = atomic_plan.width_bytes * 8;
              llvm::Value* exp_v = coerce_int(read_varnode(atomic_plan.cmp_expected).val, abits);
              llvm::Value* des_v = coerce_int(read_varnode(atomic_plan.cmp_desired).val, abits);
              llvm::AtomicCmpXchgInst* cx = builder.CreateAtomicCmpXchg(
                  ptr, exp_v, des_v, llvm::Align(atomic_plan.width_bytes), llvm::AtomicOrdering::SequentiallyConsistent,
                  llvm::AtomicOrdering::SequentiallyConsistent);
              atomic_old_val = builder.CreateExtractValue(cx, 0);
              write_varnode(*op.output, atomic_old_val);
              break;
            }
            auto* ty = llvm::Type::getIntNTy(ctx, op.output->size * 8);
            write_varnode(*op.output, builder.CreateAlignedLoad(ty, ptr, llvm::Align(1)));
            break;
          }

          case ghidra::CPUI_STORE: {
            if (atomic_plan.kind != LockedAtomicKind::None && op_i == atomic_plan.store_idx) {
              break;
            }
            // inputs[0] = space id const, inputs[1] = address, inputs[2] = value
            SegVal addr_sv = read_varnode(op.inputs[1]);
            llvm::Value* ptr = (addr_sv.seg_as != 0)
                                   ? builder.CreateIntToPtr(coerce_int(addr_sv.seg_off, ptr_bits),
                                                            llvm::PointerType::get(ctx, addr_sv.seg_as))
                                   : builder.CreateIntToPtr(coerce_int(addr_sv.val, ptr_bits), target_ptr_ty);
            llvm::Value* val = read_varnode(op.inputs[2]).val;
            builder.CreateAlignedStore(val, ptr, llvm::Align(1));
            break;
          }

          case ghidra::CPUI_BRANCH: {
            cur_in_entry_dom = false;
            if (op.inputs[0].space == VarnodeSpace::Const) {
              int64_t tidx = static_cast<int64_t>(op_i) + sext_pcode_rel(op.inputs[0]);
              auto it = intra_bbs.find(static_cast<size_t>(tidx));
              if (it != intra_bbs.end()) {
                record_edge_segs(it->second);
                builder.CreateBr(it->second);
              } else {
                emit_unexplored_term(builder, pinsn.va, insn_va_md);
              }
            } else {
              VA target = op.inputs[0].offset;
              if (target == pinsn.va && insn_start_bb != nullptr) {
                builder.CreateBr(insn_start_bb);
              } else if (target == insn_next_va) {
                builder.CreateBr(get_next_insn_bb());
              } else if (va_to_bb.contains(target)) {
                builder.CreateBr(va_to_bb[target]);
              } else {
                emit_unexplored_term(builder, target, insn_va_md);
              }
            }
            break;
          }

          case ghidra::CPUI_CBRANCH: {
            cur_in_entry_dom = false;
            llvm::Value* cond_raw = read_varnode(op.inputs[1]).val;
            llvm::Value* cond = builder.CreateICmpNE(cond_raw, llvm::ConstantInt::get(cond_raw->getType(), 0));
            if (op.inputs[0].space == VarnodeSpace::Const) {
              int64_t tidx = static_cast<int64_t>(op_i) + sext_pcode_rel(op.inputs[0]);
              auto it = intra_bbs.find(static_cast<size_t>(tidx));
              if (it != intra_bbs.end()) {
                record_edge_segs(it->second);
              }
              llvm::BasicBlock* true_bb =
                  (it != intra_bbs.end()) ? it->second : create_unexplored_bb(pinsn.va, insn_va_md);
              llvm::BasicBlock* fall_bb = llvm::BasicBlock::Create(ctx, "intra_cont", fn);
              record_edge_segs(fall_bb);
              builder.CreateCondBr(cond, true_bb, fall_bb);
              enter_intra_bb(fall_bb);
            } else {
              VA target = op.inputs[0].offset;
              if (target == pinsn.va && insn_start_bb != nullptr) {
                if (i_idx + 1 == pblock.insns.size() && op_i + 1 == pinsn.ops.size()) {
                  llvm::BasicBlock* false_bb = va_to_bb.contains(insn_next_va)
                                                   ? va_to_bb[insn_next_va]
                                                   : create_unexplored_bb(insn_next_va, insn_va_md);
                  builder.CreateCondBr(cond, insn_start_bb, false_bb);
                } else {
                  llvm::BasicBlock* fall_bb = llvm::BasicBlock::Create(ctx, "rep_cont", fn);
                  record_edge_segs(fall_bb);
                  builder.CreateCondBr(cond, insn_start_bb, fall_bb);
                  enter_intra_bb(fall_bb);
                }
              } else if (target == insn_next_va) {
                // Intra-block conditional skip to `inst_next` (e.g. CMOVcc, string prefixes — even at end of BB)
                llvm::BasicBlock* fall_bb = llvm::BasicBlock::Create(ctx, "cmov_body", fn);
                record_edge_segs(fall_bb);
                builder.CreateCondBr(cond, get_next_insn_bb(), fall_bb);
                enter_intra_bb(fall_bb);
              } else {
                llvm::BasicBlock* true_bb =
                    va_to_bb.contains(target) ? va_to_bb[target] : create_unexplored_bb(target, insn_va_md);
                llvm::BasicBlock* false_bb = va_to_bb.contains(insn_next_va)
                                                 ? va_to_bb[insn_next_va]
                                                 : create_unexplored_bb(insn_next_va, insn_va_md);
                builder.CreateCondBr(cond, true_bb, false_bb);
              }
            }
            break;
          }

          case ghidra::CPUI_BRANCHIND: {
            llvm::Value* target = coerce_int(read_varnode(op.inputs[0]).val, ptr_bits);
            if (!bb.has_indirect_branch && !bb.successors.empty()) {
              llvm::BasicBlock* default_bb = nullptr;
              if (opts.emit_indirect_fallback_intrinsic) {
                default_bb = llvm::BasicBlock::Create(ctx, "ind_fallback", fn);
                llvm::IRBuilder<> fb(default_bb);
                fb.CreateCall(get_indirect_jmp_helper(), {target, llvm::ConstantInt::get(iptr_ty, pinsn.va),
                                                          llvm::ConstantInt::get(i64_ty, next_ind_site_id++)});
                fb.CreateBr(exit_bb);
              } else {
                default_bb = llvm::BasicBlock::Create(ctx, "switch_default", fn);
                llvm::IRBuilder<> db(default_bb);
                emit_trap_intrinsic(db, mod);
              }
              auto* sw = builder.CreateSwitch(target, default_bb, static_cast<unsigned>(bb.successors.size()));
              for (VA succ_va : bb.successors) {
                if (va_to_bb.contains(succ_va)) {
                  sw->addCase(llvm::ConstantInt::get(iptr_ty, succ_va), va_to_bb[succ_va]);
                }
              }
            } else {
              builder.CreateCall(get_indirect_jmp_helper(), {target, llvm::ConstantInt::get(iptr_ty, pinsn.va),
                                                             llvm::ConstantInt::get(i64_ty, next_ind_site_id++)});
              builder.CreateBr(exit_bb);
            }
            break;
          }

          case ghidra::CPUI_CALL: {
            VA target = op.inputs[0].offset;
            const bool is_explicit_noop =
                std::find(opts.noop_vas.begin(), opts.noop_vas.end(), target) != opts.noop_vas.end();
            bool is_stack_probe = false;
            if (opts.model_stack_probes) {
              const InstructionInfo* next_insn_ptr = nullptr;
              if (i_idx + 1 < bb.instructions.size()) {
                next_insn_ptr = &bb.instructions[i_idx + 1];
              } else if (auto nb_it = cfg.blocks.find(insn_next_va);
                         nb_it != cfg.blocks.end() && !nb_it->second.instructions.empty()) {
                next_insn_ptr = &nb_it->second.instructions.front();
              }
              const bool next_is_sub_sp_ret =
                  next_insn_ptr != nullptr && next_insn_ptr->mnemonic == "sub" && next_insn_ptr->operands.size() >= 2 &&
                  next_insn_ptr->operands[0].type == "reg" && next_insn_ptr->operands[1].type == "reg" &&
                  detail::ascii_iequals(next_insn_ptr->operands[0].reg, sp_reg_name(arch_)) &&
                  detail::ascii_iequals(next_insn_ptr->operands[1].reg, ret_reg_name(arch_));
              bool has_probe_size_setup = false;
              size_t prev = std::min(i_idx, bb.instructions.size());
              while (prev-- > 0) {
                const auto& pi = bb.instructions[prev];
                if (pi.is_call || pi.is_branch) break;
                if ((pi.mnemonic == "mov" || pi.mnemonic == "movabs") && pi.operands.size() >= 2 &&
                    pi.operands[0].type == "reg" && pi.operands[1].type == "imm" &&
                    canonical_gpr(pi.operands[0].reg, arch_) == ret_reg_name(arch_)) {
                  has_probe_size_setup = (pi.operands[1].imm >= 0x1000ULL);
                  break;
                }
                bool writes_ret = false;
                for (const auto& opnd : pi.operands) {
                  if (opnd.type == "reg" && (opnd.access == "write" || opnd.access == "readwrite") &&
                      canonical_gpr(opnd.reg, arch_) == ret_reg_name(arch_)) {
                    writes_ret = true;
                    break;
                  }
                }
                if (writes_ret) break;
              }
              is_stack_probe = next_is_sub_sp_ret && has_probe_size_setup;
            }
            if (!is_explicit_noop && !is_stack_probe) {
              std::ostringstream sym;
              sym << intrinsics::kSymVaPrefix.data() << std::hex << target;
              auto load_arg = [&](const char* rname) -> llvm::Value* {
                if (auto* cr = find_reg(reg_by_name, rname)) {
                  return coerce_int(builder.CreateLoad(llvm::Type::getIntNTy(ctx, cr->size * 8), cr->alloca), ptr_bits);
                }
                return llvm::ConstantInt::get(iptr_ty, 0);
              };
              llvm::Value* a0 = load_arg(arch_ == Arch::X86_64 ? "RCX" : "ECX");
              llvm::Value* a1 = load_arg(arch_ == Arch::X86_64 ? "RDX" : "EDX");
              llvm::Value* a2 = load_arg(arch_ == Arch::X86_64 ? "R8" : "EAX");
              llvm::Value* a3 = load_arg(arch_ == Arch::X86_64 ? "R9" : "EBX");
              llvm::Value* rv = builder.CreateCall(get_call_helper(sym.str()), {a0, a1, a2, a3});
              if (auto* ret_cr = find_reg(reg_by_name, ret_reg_name(arch_))) {
                builder.CreateStore(rv, ret_cr->alloca);
              }
              clobber_volatile_after_call();
            }
            // SLEIGH's x86 `CALL` pushed the return address onto RSP/ESP before `CPUI_CALL`;
            // simulate the callee's `RET` popping the return address so RSP/ESP stays balanced!
            if (auto* sp_cr = find_reg(reg_by_name, sp_reg_name(arch_))) {
              llvm::Value* sp_v = builder.CreateLoad(iptr_ty, sp_cr->alloca);
              builder.CreateStore(builder.CreateAdd(sp_v, llvm::ConstantInt::get(iptr_ty, ptr_bits / 8)),
                                  sp_cr->alloca);
            }
            break;
          }

          case ghidra::CPUI_CALLIND: {
            llvm::Value* target = coerce_int(read_varnode(op.inputs[0]).val, ptr_bits);
            auto load_arg = [&](const char* rname) -> llvm::Value* {
              if (auto* cr = find_reg(reg_by_name, rname)) {
                return coerce_int(builder.CreateLoad(llvm::Type::getIntNTy(ctx, cr->size * 8), cr->alloca), ptr_bits);
              }
              return llvm::ConstantInt::get(iptr_ty, 0);
            };
            llvm::Value* rv =
                builder.CreateCall(get_indirect_call_helper(), {target, load_arg(arch_ == Arch::X86_64 ? "RCX" : "ECX"),
                                                                load_arg(arch_ == Arch::X86_64 ? "RDX" : "EDX"),
                                                                load_arg(arch_ == Arch::X86_64 ? "R8" : "EAX"),
                                                                load_arg(arch_ == Arch::X86_64 ? "R9" : "EBX")});
            if (auto* ret_cr = find_reg(reg_by_name, ret_reg_name(arch_))) {
              builder.CreateStore(rv, ret_cr->alloca);
            }
            clobber_volatile_after_call();
            // Pop return address pushed by SLEIGH's `CALLIND` (+ any known 32-bit Win32 stdcall args)
            uint32_t pop_bytes = ptr_bits / 8;
            if (arch_ == Arch::X86 && !opts.iat_imports.empty()) {
              std::optional<PCodeVarnode> sp_vn;
              if (const auto* sp_cr = find_reg(reg_by_name, sp_reg_name(arch_))) {
                sp_vn = PCodeVarnode{VarnodeSpace::Register, sp_cr->offset, sp_cr->size, sp_cr->name};
              }
              if (auto iat_va = trace_pcode_iat_load_va(pblock, bb, i_idx, op_i, op.inputs[0],
                                                        sp_vn ? &*sp_vn : nullptr, ptr_bits)) {
                if (auto it = opts.iat_imports.find(*iat_va); it != opts.iat_imports.end()) {
                  pop_bytes += it->second.stdcall_bytes;
                }
              }
            }
            if (auto* sp_cr = find_reg(reg_by_name, sp_reg_name(arch_))) {
              llvm::Value* sp_v = builder.CreateLoad(iptr_ty, sp_cr->alloca);
              builder.CreateStore(builder.CreateAdd(sp_v, llvm::ConstantInt::get(iptr_ty, pop_bytes)), sp_cr->alloca);
            }
            break;
          }

          case ghidra::CPUI_RETURN:
            builder.CreateBr(exit_bb);
            break;

          case ghidra::CPUI_CALLOTHER: {
            uint32_t u_idx = !op.inputs.empty() ? static_cast<uint32_t>(op.inputs[0].offset) : 0;
            std::string u_op = sleigh_.userop_name(u_idx);
            if (is_benign_pcode_userop(u_op)) {
              break;
            }
            if (try_lower_pcode_fence_userop(builder, u_op)) {
              break;
            }
            if ((u_op == "LOCK" || u_op == "UNLOCK") && atomic_plan.kind != LockedAtomicKind::None) {
              break;
            }
            if (is_fastfail_pcode_userop(u_op, op)) {
              const char* code_reg = (arch_ == Arch::X86_64) ? "RCX" : "ECX";
              llvm::Value* code_v = llvm::ConstantInt::get(iptr_ty, 0);
              if (auto* code_cr = find_reg(reg_by_name, code_reg)) {
                code_v = builder.CreateLoad(iptr_ty, code_cr->alloca);
              }
              emit_fastfail_intrinsic(builder, mod, arch_, code_v);
              break;
            }
            std::vector<llvm::Value*> args;
            std::vector<llvm::Type*> arg_tys;
            for (size_t k = 1; k < op.inputs.size(); ++k) {
              llvm::Value* v = read_varnode(op.inputs[k]).val;
              args.push_back(v);
              arg_tys.push_back(v->getType());
            }
            if (op.output.has_value()) {
              if (llvm::Value* lowered = try_lower_pure_pcode_userop(builder, u_op, args, op.output->size)) {
                write_varnode(*op.output, lowered);
                break;
              }
            }
            llvm::Type* rty = op.output.has_value() ? llvm::Type::getIntNTy(ctx, op.output->size * 8) : void_ty;
            auto callee = intrinsics::get_or_insert_x86_userop(mod, u_op, rty, arg_tys);
            llvm::Value* call_res = builder.CreateCall(callee, args);
            if (op.output.has_value()) {
              write_varnode(*op.output, call_res);
            }
            break;
          }

          default: {
            if (op.output.has_value() && !op.inputs.empty()) {
              llvm::SmallVector<SegVal, 4> pure_svs;
              llvm::SmallVector<llvm::Value*, 4> pure_ins;
              uint64_t aux_bytes = 0;
              if (opc == ghidra::CPUI_SUBPIECE && op.inputs.size() >= 2) {
                pure_svs.push_back(read_varnode(op.inputs[0]));
                pure_ins.push_back(pure_svs.back().val);
                aux_bytes = op.inputs[1].offset;
              } else {
                for (const auto& inp : op.inputs) {
                  pure_svs.push_back(read_varnode(inp));
                  pure_ins.push_back(pure_svs.back().val);
                }
                if (opc == ghidra::CPUI_PIECE && op.inputs.size() >= 2) {
                  aux_bytes = op.inputs[1].size;
                }
              }
              llvm::BasicBlock* before_bb = builder.GetInsertBlock();
              const size_t prev_created_sz = created_bbs.size();
              if (llvm::Value* lowered = lower_pure_pcode_op(builder, mod, op.opcode, pure_ins, op.output->size,
                                                             aux_bytes, &created_bbs)) {
                if (created_bbs.size() > prev_created_sz && builder.GetInsertBlock() != before_bb &&
                    llvm::pred_empty(builder.GetInsertBlock())) {
                  llvm::BasicBlock* dead_cont = builder.GetInsertBlock();
                  created_bbs.erase(std::remove(created_bbs.begin(), created_bbs.end(), dead_cont), created_bbs.end());
                  dead_cont->eraseFromParent();
                  builder.SetInsertPoint(before_bb);
                  break;
                }
                unsigned out_seg_as = 0;
                llvm::Value* out_seg_off = nullptr;
                const unsigned out_bits = (op.output && op.output->size > 0) ? (op.output->size * 8) : ptr_bits;
                if (opc == ghidra::CPUI_INT_ADD && pure_svs.size() >= 2) {
                  if (pure_svs[0].seg_as != 0 && pure_svs[1].seg_as == 0) {
                    out_seg_as = pure_svs[0].seg_as;
                    llvm::Value* off = builder.CreateAdd(coerce_int(pure_svs[0].seg_off, out_bits),
                                                         coerce_int(pure_svs[1].val, out_bits));
                    out_seg_off = coerce_int(off, ptr_bits);
                  } else if (pure_svs[1].seg_as != 0 && pure_svs[0].seg_as == 0) {
                    out_seg_as = pure_svs[1].seg_as;
                    llvm::Value* off = builder.CreateAdd(coerce_int(pure_svs[1].seg_off, out_bits),
                                                         coerce_int(pure_svs[0].val, out_bits));
                    out_seg_off = coerce_int(off, ptr_bits);
                  }
                } else if (opc == ghidra::CPUI_INT_SUB && pure_svs.size() >= 2 && pure_svs[0].seg_as != 0 &&
                           pure_svs[1].seg_as == 0) {
                  out_seg_as = pure_svs[0].seg_as;
                  llvm::Value* off = builder.CreateSub(coerce_int(pure_svs[0].seg_off, out_bits),
                                                       coerce_int(pure_svs[1].val, out_bits));
                  out_seg_off = coerce_int(off, ptr_bits);
                } else if (opc == ghidra::CPUI_PTRADD && pure_svs.size() >= 3 && pure_svs[0].seg_as != 0 &&
                           pure_svs[1].seg_as == 0) {
                  out_seg_as = pure_svs[0].seg_as;
                  llvm::Value* idx = coerce_int(pure_svs[1].val, out_bits);
                  llvm::Value* elem_sz = coerce_int(pure_svs[2].val, out_bits);
                  llvm::Value* off =
                      builder.CreateAdd(coerce_int(pure_svs[0].seg_off, out_bits), builder.CreateMul(idx, elem_sz));
                  out_seg_off = coerce_int(off, ptr_bits);
                } else if (opc == ghidra::CPUI_PTRSUB && pure_svs.size() >= 2 && pure_svs[0].seg_as != 0 &&
                           pure_svs[1].seg_as == 0) {
                  out_seg_as = pure_svs[0].seg_as;
                  llvm::Value* off = builder.CreateAdd(coerce_int(pure_svs[0].seg_off, out_bits),
                                                       coerce_int(pure_svs[1].val, out_bits));
                  out_seg_off = coerce_int(off, ptr_bits);
                } else if (opc == ghidra::CPUI_INT_ZEXT && pure_svs[0].seg_as != 0) {
                  out_seg_as = pure_svs[0].seg_as;
                  out_seg_off = coerce_int(coerce_int(pure_svs[0].seg_off, op.inputs[0].size * 8), ptr_bits);
                } else if (opc == ghidra::CPUI_INT_SEXT && pure_svs[0].seg_as != 0) {
                  out_seg_as = pure_svs[0].seg_as;
                  out_seg_off =
                      builder.CreateSExtOrTrunc(coerce_int(pure_svs[0].seg_off, op.inputs[0].size * 8), iptr_ty);
                } else if (opc == ghidra::CPUI_SUBPIECE && pure_svs[0].seg_as != 0 && aux_bytes == 0) {
                  out_seg_as = pure_svs[0].seg_as;
                  out_seg_off = coerce_int(coerce_int(pure_svs[0].seg_off, op.output->size * 8), ptr_bits);
                }
                write_varnode_sv(*op.output, SegVal{lowered, out_seg_as, out_seg_off});
                break;
              }
            }
            std::ostringstream oss;
            oss << "Unsupported P-Code opcode " << SleighEngine::opcode_name(op.opcode) << " (" << op.opcode
                << ") at VA 0x" << std::hex << pinsn.va;
            throw std::runtime_error(oss.str());
          }
        }
      }

      // If an intra-instruction jump targeted end-of-instruction (pinsn.ops.size())
      if (auto it = intra_bbs.find(pinsn.ops.size()); it != intra_bbs.end()) {
        if (llvm_compat::get_terminator_or_null(builder.GetInsertBlock()) == nullptr) {
          builder.CreateBr(it->second);
        }
        unique_segs.clear();
        builder.SetInsertPoint(it->second);
      }

      // Join any intra-block `inst_next` skip (e.g. CMOVcc) before continuing to instruction i_idx+1
      if (next_insn_bb != nullptr) {
        if (llvm_compat::get_terminator_or_null(builder.GetInsertBlock()) == nullptr) {
          builder.CreateBr(next_insn_bb);
        }
        unique_segs.clear();
        builder.SetInsertPoint(next_insn_bb);
      }
      if (llvm_compat::get_terminator_or_null(builder.GetInsertBlock()) != nullptr) break;
    }

    // Ensure basic block has a valid LLVM terminator (failing closed on truncated/missing successors)
    if (llvm_compat::get_terminator_or_null(builder.GetInsertBlock()) == nullptr) {
      llvm::Instruction* term = nullptr;
      VA fall_va = pblock.insns.empty() ? bb_va : (pblock.insns.back().va + pblock.insns.back().length);
      VA term_va = pblock.insns.empty() ? bb_va : pblock.insns.back().va;
      llvm::MDNode* term_va_md = make_va_md(term_va);
      if (!pblock.insns.empty() && va_to_bb.contains(fall_va)) {
        term = builder.CreateBr(va_to_bb[fall_va]);
      } else if (!bb.successors.empty() && va_to_bb.contains(bb.successors[0])) {
        term = builder.CreateBr(va_to_bb[bb.successors[0]]);
      } else {
        emit_unexplored_term(builder, fall_va, term_va_md);
      }
      if (term) {
        term->setMetadata(karyo_va_kind, term_va_md);
      }
    }
  }

  if (llvm::pred_empty(exit_bb)) {
    exit_bb->eraseFromParent();
  }

  std::string verify_err;
  if (!lm->verify(&verify_err)) {
    throw std::runtime_error("LLVM IR verification failed after lifting " + fname + ":\n" + verify_err);
  }
  std::string poison_err;
  if (!lm->verify_no_leaked_poison(&poison_err)) {
    throw std::runtime_error("Post-lift PoisonValue invariant failed after lifting " + fname + ":\n" + poison_err);
  }

  // Apply post-lifting cleanup passes and resolve IAT indirect calls (`call [iat]` or synthetic VA).
  auto rewrite_iat_calls = [&]() {
    if (opts.synth_imports.empty() && opts.iat_imports.empty()) return;
    const llvm::DataLayout& dl = mod.getDataLayout();
    const uint32_t ptr_bytes = arch_ptr_size(arch_);
    struct PlannedIatRewrite {
      llvm::CallInst* ci = nullptr;
      std::string sym_name;
      llvm::LoadInst* iat_load = nullptr;
    };
    std::vector<PlannedIatRewrite> to_rewrite;
    for (auto& F : mod) {
      if (F.isDeclaration()) continue;
      const ir::TargetWriteSummary target_writes = ir::TargetWriteSummary::collect(F, arch_);
      for (auto& BB : F) {
        for (auto& I : BB) {
          auto* ci = llvm::dyn_cast<llvm::CallInst>(&I);
          if (!ci || !ci->getCalledFunction()) continue;
          if (ci->getCalledFunction()->getName() != intrinsics::kCallIndirect || ci->arg_size() < 5) {
            continue;
          }
          ResolvedIATTarget res =
              resolve_iat_load_target(ci->getArgOperand(0), dl, arch_, opts.iat_imports, opts.synth_imports);
          if (!res.binding) continue;
          if (res.load_inst && target_writes.may_alias(res.load_inst, res.binding->iat_va, ptr_bytes)) {
            continue;
          }
          to_rewrite.push_back(PlannedIatRewrite{ci, intrinsics::kSymIatPrefix.str() + res.binding->name,
                                                 const_cast<llvm::LoadInst*>(res.load_inst)});
        }
      }
    }
    for (auto& rw : to_rewrite) {
      llvm::IRBuilder<> B(rw.ci);
      auto callee = get_call_helper(rw.sym_name);
      llvm::Value* new_call = B.CreateCall(
          callee, {rw.ci->getArgOperand(1), rw.ci->getArgOperand(2), rw.ci->getArgOperand(3), rw.ci->getArgOperand(4)});
      rw.ci->replaceAllUsesWith(new_call);
      rw.ci->eraseFromParent();
      if (rw.iat_load && rw.iat_load->use_empty()) {
        auto* ptr_op = llvm::dyn_cast<llvm::Instruction>(rw.iat_load->getPointerOperand());
        rw.iat_load->eraseFromParent();
        if (ptr_op && ptr_op->use_empty()) {
          ptr_op->eraseFromParent();
        }
      }
    }
  };

  // Collect proven relocatable image-address VAs from decoded instructions (x64 RIP-relative LEA
  // and PE `.reloc`-covered immediates), constant `.reloc`-backed pointer loads, and constant
  // `add`/`sub` offsets derived from them before optimization folds them into bare integers.
  const VA eff_reloc_base =
      (opts.image_end > opts.image_base) ? opts.image_base : (opts.reloc_image ? opts.reloc_image->image_base() : 0);
  const VA eff_reloc_end =
      (opts.image_end > opts.image_base) ? opts.image_end : (opts.reloc_image ? opts.reloc_image->image_end() : 0);
  std::vector<VA> proven_relocs;
  for (const auto& [_, bb] : cfg.blocks) {
    for (const auto& ins : bb.instructions) {
      collect_insn_reloc_vas(ins, opts.reloc_image, eff_reloc_base, eff_reloc_end, proven_relocs);
    }
  }
  auto harvest_reloc_loads_and_offsets = [&]() {
    if (eff_reloc_end <= eff_reloc_base) return;
    std::unordered_set<VA> rset(proven_relocs.begin(), proven_relocs.end());
    const uint32_t pbytes = arch_ptr_size(arch_);
    const unsigned pbits = pbytes * 8u;
    const VA ptr_mask = (pbits == 32) ? 0xFFFFFFFFULL : ~VA{0};
    // Propagate `(const_va, is_reloc)` across SSA chains (`LoadInst` from `.reloc` slots +
    // chained `Add`/`Sub`) so multi-step offsets (`lea; add 4; add 8`) and `.reloc` loads +
    // offsets (`mov rax, [rip+g_ptr]; add rax, 4`) are harvested before instcombine folds them.
    llvm::DenseMap<const llvm::Value*, std::pair<VA, bool>> tracked;
    auto eval_op = [&](const llvm::Value* v) -> std::optional<std::pair<VA, bool>> {
      if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v); ci && ci->getBitWidth() == pbits) {
        const VA val = ci->getZExtValue();
        return std::make_pair(val, rset.contains(val));
      }
      if (auto it = tracked.find(v); it != tracked.end()) {
        return it->second;
      }
      return std::nullopt;
    };
    bool changed = true;
    for (int iter = 0; changed && iter < 12; ++iter) {
      changed = false;
      for (const llvm::BasicBlock& BB : *fn) {
        for (const llvm::Instruction& I : BB) {
          if (const auto* li = llvm::dyn_cast<llvm::LoadInst>(&I);
              li && li->getPointerAddressSpace() == kTargetAS && li->getType()->isIntegerTy(pbits) &&
              opts.reloc_image && !opts.reloc_image->base_relocations().empty()) {
            if (const llvm::Value* iv = ir::unwrap_inttoptr_operand(li->getPointerOperand())) {
              if (auto addr_info = eval_op(iv)) {
                if (auto target = opts.reloc_image->read_relocated_va_at(addr_info->first, pbytes)) {
                  if (rset.insert(*target).second) {
                    proven_relocs.push_back(*target);
                    changed = true;
                  }
                  if (tracked.try_emplace(li, std::make_pair(*target, true)).second) {
                    changed = true;
                  }
                }
              }
            }
          } else if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I);
                     bo && bo->getType()->isIntegerTy(pbits) &&
                     (bo->getOpcode() == llvm::Instruction::Add || bo->getOpcode() == llvm::Instruction::Sub)) {
            auto o0 = eval_op(bo->getOperand(0));
            auto o1 = eval_op(bo->getOperand(1));
            if (!o0 || !o1) continue;
            const VA res =
                ((bo->getOpcode() == llvm::Instruction::Add) ? (o0->first + o1->first) : (o0->first - o1->first)) &
                ptr_mask;
            const bool is_reloc = (o0->second != o1->second) &&
                                  (bo->getOpcode() == llvm::Instruction::Add || o0->second) && res >= eff_reloc_base &&
                                  res < eff_reloc_end;
            if (is_reloc && rset.insert(res).second) {
              proven_relocs.push_back(res);
              changed = true;
            }
            if (tracked.try_emplace(bo, std::make_pair(res, is_reloc)).second) {
              changed = true;
            }
          }
        }
      }
    }
    if (!proven_relocs.empty()) {
      lm->add_reloc_vas(proven_relocs);
    }
  };
  harvest_reloc_loads_and_offsets();

  if (opts.promote_registers && !opts.opt_pipeline.empty()) {
    lm->run_passes("mem2reg", &mem);
    harvest_reloc_loads_and_offsets();
    lm->run_passes(
        "partial_reg_cleanup,instcombine<max-iterations=8;no-verify-fixpoint>,stack_promote,sroa,"
        "instcombine<max-iterations=8;no-verify-fixpoint>",
        &mem);
    harvest_reloc_loads_and_offsets();
    if (opts.fold_overlay_constants) {
      lm->run_passes("overlay_fold", &mem);
      harvest_reloc_loads_and_offsets();
    }
    rewrite_iat_calls();
    lm->run_passes(opts.opt_pipeline, &mem);
    rewrite_iat_calls();
  } else {
    if (opts.fold_overlay_constants) {
      passes::fold_overlay_constants(lm->module(), arch_, mem);
      harvest_reloc_loads_and_offsets();
    }
    rewrite_iat_calls();
  }

  return lm;
}

}  // namespace karyo
