#include <karyo/intrinsics.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/x86_semantics.hpp>

#include <llvm/IR/Constants.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/Support/MathExtras.h>

#include <opcodes.hh>

#include <algorithm>

namespace karyo {

SpecialInsnKind classify_special_insn(const InstructionInfo& di) {
  if (di.mnemonic == "int3" || di.mnemonic == "ud2" || di.mnemonic == "hlt") {
    return SpecialInsnKind::Trap;
  }
  if (di.mnemonic == "int" && di.operands.size() == 1 && di.operands[0].type == "imm" && di.operands[0].imm == 0x29) {
    return SpecialInsnKind::FastFail;
  }
  if (di.mnemonic == "cpuid") return SpecialInsnKind::Cpuid;
  if (di.mnemonic == "rdtsc") return SpecialInsnKind::Rdtsc;
  if (di.mnemonic == "rdtscp") return SpecialInsnKind::Rdtscp;
  if (di.mnemonic == "endbr64" || di.mnemonic == "endbr32" || di.mnemonic == "incsspq" || di.mnemonic == "incsspd" ||
      di.mnemonic == "rdsspq" || di.mnemonic == "rdsspd") {
    return SpecialInsnKind::ShadowStackNoop;
  }
  return SpecialInsnKind::None;
}

bool is_benign_pcode_userop(llvm::StringRef userop_name) {
  return userop_name == "LOCK" || userop_name == "UNLOCK" || userop_name == "MFENCE" || userop_name == "SFENCE" ||
         userop_name == "LFENCE" || userop_name == "PAUSE";
}

bool is_fastfail_pcode_userop(llvm::StringRef userop_name, const PCodeOp& op) {
  return userop_name == "swi" && op.inputs.size() >= 2 && op.inputs[1].space == VarnodeSpace::Const &&
         op.inputs[1].offset == 0x29;
}

llvm::Value* emit_x86_cpuid_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod, llvm::Value* eax_in,
                                      llvm::Value* ecx_in) {
  llvm::LLVMContext& ctx = builder.getContext();
  llvm::Type* i32_ty = builder.getInt32Ty();
  auto* ret_ty = llvm::StructType::get(ctx, {i32_ty, i32_ty, i32_ty, i32_ty});
  auto* fn_ty = llvm::FunctionType::get(ret_ty, {i32_ty, i32_ty}, false);
  auto cpuid_fn = mod.getOrInsertFunction(intrinsics::kX86Cpuid, fn_ty);
  return builder.CreateCall(cpuid_fn, {coerce_pcode_int(builder, eax_in, 32), coerce_pcode_int(builder, ecx_in, 32)});
}

llvm::Value* emit_x86_rdtsc_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod) {
  auto* fn_ty = llvm::FunctionType::get(builder.getInt64Ty(), {}, false);
  auto tsc_fn = mod.getOrInsertFunction(intrinsics::kX86Rdtsc, fn_ty);
  return builder.CreateCall(tsc_fn, {});
}

llvm::Value* emit_x86_rdtscp_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod) {
  llvm::LLVMContext& ctx = builder.getContext();
  llvm::Type* i32_ty = builder.getInt32Ty();
  auto* ret_ty = llvm::StructType::get(ctx, {i32_ty, i32_ty, i32_ty});
  auto* fn_ty = llvm::FunctionType::get(ret_ty, {}, false);
  auto tscp_fn = mod.getOrInsertFunction(intrinsics::kX86Rdtscp, fn_ty);
  return builder.CreateCall(tscp_fn, {});
}

llvm::Value* emit_x86_sys_insn_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod, Arch arch, VA insn_va) {
  llvm::Type* iptr_ty = llvm::Type::getIntNTy(builder.getContext(), arch_ptr_size(arch) * 8);
  auto* fn_ty = llvm::FunctionType::get(iptr_ty, {iptr_ty}, false);
  auto sys_fn = mod.getOrInsertFunction(intrinsics::kX86SysInsn, fn_ty);
  return builder.CreateCall(sys_fn, {llvm::ConstantInt::get(iptr_ty, insn_va)});
}

void emit_fastfail_intrinsic(llvm::IRBuilder<>& builder, llvm::Module& mod, Arch arch, llvm::Value* code_val) {
  const uint32_t ptr_bits = arch_ptr_size(arch) * 8;
  llvm::Value* cv = coerce_pcode_int(builder, code_val, ptr_bits);
  auto ff_fn = intrinsics::get_or_insert_fastfail(mod, ptr_bits);
  auto* ff_call = builder.CreateCall(ff_fn, {cv});
  ff_call->setDoesNotReturn();
  builder.CreateUnreachable();
}

llvm::Value* emit_caller_stack_slot_ptr(llvm::IRBuilder<>& builder, llvm::Module& mod, Arch arch,
                                        uint64_t rel_from_entry_sp, llvm::Value* cached_aora_base) {
  llvm::LLVMContext& ctx = builder.getContext();
  llvm::Type* ptr0_ty = llvm::PointerType::get(ctx, 0);
  llvm::Type* iptr_ty = llvm::Type::getIntNTy(ctx, arch_ptr_size(arch) * 8);
  llvm::Value* base_p = cached_aora_base;
  if (!base_p) {
    llvm::Function* fn_aora = llvm::Intrinsic::getDeclaration(&mod, llvm::Intrinsic::addressofreturnaddress, {ptr0_ty});
    base_p = builder.CreateCall(fn_aora, {});
  }
  llvm::Value* base_i = builder.CreatePtrToInt(base_p, iptr_ty);
  llvm::Value* arg_i = builder.CreateAdd(base_i, llvm::ConstantInt::get(iptr_ty, rel_from_entry_sp));
  return builder.CreateIntToPtr(arg_i, ptr0_ty);
}

std::vector<VarnodeByteSlot> merge_varnode_byte_intervals(std::vector<VarnodeByteSlot> raw) {
  raw.erase(std::remove_if(raw.begin(), raw.end(), [](const VarnodeByteSlot& s) { return s.size == 0; }), raw.end());
  if (raw.empty()) return {};
  std::sort(raw.begin(), raw.end(), [](const VarnodeByteSlot& a, const VarnodeByteSlot& b) {
    if (a.offset != b.offset) return a.offset < b.offset;
    return a.size > b.size;
  });
  std::vector<VarnodeByteSlot> out;
  out.push_back(std::move(raw[0]));
  for (size_t i = 1; i < raw.size(); ++i) {
    VarnodeByteSlot& cur = out.back();
    const uint64_t cur_end = cur.offset + cur.size;
    const uint64_t nxt_end = raw[i].offset + raw[i].size;
    if (raw[i].offset < cur_end) {
      cur.size = static_cast<uint32_t>(std::max(cur_end, nxt_end) - cur.offset);
      if (cur.hint.empty()) cur.hint = std::move(raw[i].hint);
    } else {
      out.push_back(std::move(raw[i]));
    }
  }
  return out;
}

int64_t sext_pcode_rel(const PCodeVarnode& vn) {
  if (vn.size > 0 && vn.size < 8) {
    return llvm::SignExtend64(vn.offset, vn.size * 8);
  }
  return static_cast<int64_t>(vn.offset);
}

llvm::Value* coerce_pcode_int(llvm::IRBuilder<>& builder, llvm::Value* val, unsigned target_bits) {
  unsigned cur = val->getType()->getIntegerBitWidth();
  if (cur == target_bits) return val;
  auto* dst = llvm::Type::getIntNTy(builder.getContext(), target_bits);
  return (cur < target_bits) ? builder.CreateZExt(val, dst) : builder.CreateTrunc(val, dst);
}

namespace {

llvm::Type* ieee_fp_type(llvm::LLVMContext& ctx, uint32_t sz_bytes) {
  if (sz_bytes == 4) return llvm::Type::getFloatTy(ctx);
  if (sz_bytes == 8) return llvm::Type::getDoubleTy(ctx);
  if (sz_bytes == 10) return llvm::Type::getX86_FP80Ty(ctx);
  return nullptr;
}

llvm::Value* int_bits_to_fp(llvm::IRBuilder<>& builder, llvm::Value* v, uint32_t sz_bytes) {
  llvm::Type* fty = ieee_fp_type(builder.getContext(), sz_bytes);
  if (!fty) return nullptr;
  return builder.CreateBitCast(coerce_pcode_int(builder, v, sz_bytes * 8), fty);
}

llvm::BasicBlock* create_div_trap_block(llvm::Module& mod, llvm::Function* fn, llvm::BasicBlock* insert_before,
                                        llvm::SmallVectorImpl<llvm::BasicBlock*>* created_bbs) {
  auto* trap_bb = llvm::BasicBlock::Create(mod.getContext(), "div_trap", fn, insert_before);
  llvm::IRBuilder<> tb(trap_bb);
  llvm::Function* trap_fn = llvm::Intrinsic::getDeclaration(&mod, llvm::Intrinsic::trap);
  tb.CreateCall(trap_fn);
  tb.CreateUnreachable();
  if (created_bbs) created_bbs->push_back(trap_bb);
  return trap_bb;
}

llvm::Value* emit_guarded_div_rem(llvm::IRBuilder<>& builder, llvm::Module& mod, llvm::Type* out_ty,
                                  llvm::Value* defined, bool is_signed, bool is_rem, llvm::Value* a, llvm::Value* b,
                                  llvm::SmallVectorImpl<llvm::BasicBlock*>* created_bbs) {
  llvm::BasicBlock* cur_bb = builder.GetInsertBlock();
  llvm::Function* fn = cur_bb->getParent();
  auto* cdef = llvm::dyn_cast<llvm::ConstantInt>(defined);
  if (cdef && cdef->isZero()) {
    llvm::Function* trap_fn = llvm::Intrinsic::getDeclaration(&mod, llvm::Intrinsic::trap);
    builder.CreateCall(trap_fn);
    builder.CreateUnreachable();
    auto* dead_cont = llvm::BasicBlock::Create(mod.getContext(), "div_dead_cont", fn, cur_bb->getNextNode());
    if (created_bbs) created_bbs->push_back(dead_cont);
    builder.SetInsertPoint(dead_cont);
    return llvm::ConstantInt::get(out_ty, 0);
  }
  auto* ok_bb = llvm::BasicBlock::Create(mod.getContext(), "div_ok", fn, cur_bb->getNextNode());
  if (created_bbs) created_bbs->push_back(ok_bb);
  auto* trap_bb = create_div_trap_block(mod, fn, ok_bb->getNextNode(), created_bbs);
  builder.CreateCondBr(defined, ok_bb, trap_bb);
  builder.SetInsertPoint(ok_bb);
  if (is_signed) {
    return is_rem ? builder.CreateSRem(a, b) : builder.CreateSDiv(a, b);
  }
  return is_rem ? builder.CreateURem(a, b) : builder.CreateUDiv(a, b);
}

}  // namespace

llvm::Value* lower_pure_pcode_op(llvm::IRBuilder<>& builder, llvm::Module& mod, uint32_t opcode,
                                 llvm::ArrayRef<llvm::Value*> inputs, uint32_t out_bytes, uint64_t aux_bytes,
                                 llvm::SmallVectorImpl<llvm::BasicBlock*>* created_bbs) {
  if (out_bytes == 0 || inputs.empty()) return nullptr;
  llvm::LLVMContext& ctx = builder.getContext();
  const unsigned out_bits = out_bytes * 8;
  auto* out_ty = llvm::Type::getIntNTy(ctx, out_bits);
  const auto opc = static_cast<ghidra::OpCode>(opcode);

  auto bin_operands = [&]() -> std::pair<llvm::Value*, llvm::Value*> {
    llvm::Value* a = coerce_pcode_int(builder, inputs[0], out_bits);
    llvm::Value* b = coerce_pcode_int(builder, inputs[1], out_bits);
    return {a, b};
  };

  auto cmp_int = [&](llvm::CmpInst::Predicate pred) -> llvm::Value* {
    if (inputs.size() < 2) return nullptr;
    llvm::Value* a = inputs[0];
    llvm::Value* b = coerce_pcode_int(builder, inputs[1], a->getType()->getIntegerBitWidth());
    return builder.CreateZExt(builder.CreateICmp(pred, a, b), out_ty);
  };

  switch (opc) {
    case ghidra::CPUI_INT_ADD:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        return builder.CreateAdd(a, b);
      }
    case ghidra::CPUI_INT_SUB:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        return builder.CreateSub(a, b);
      }
    case ghidra::CPUI_INT_MULT:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        return builder.CreateMul(a, b);
      }
    case ghidra::CPUI_INT_DIV:
    case ghidra::CPUI_INT_REM:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        const bool is_rem = (opc == ghidra::CPUI_INT_REM);
        if (auto* cb = llvm::dyn_cast<llvm::ConstantInt>(b)) {
          if (is_udiv_defined(cb->getValue())) {
            return is_rem ? builder.CreateURem(a, b) : builder.CreateUDiv(a, b);
          }
          return emit_guarded_div_rem(builder, mod, out_ty, builder.getFalse(), /*is_signed=*/false, is_rem, a, b,
                                      created_bbs);
        }
        llvm::Value* defined = emit_udiv_defined(builder, b);
        return emit_guarded_div_rem(builder, mod, out_ty, defined, /*is_signed=*/false, is_rem, a, b, created_bbs);
      }
    case ghidra::CPUI_INT_SDIV:
    case ghidra::CPUI_INT_SREM:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        const bool is_rem = (opc == ghidra::CPUI_INT_SREM);
        if (auto* cb = llvm::dyn_cast<llvm::ConstantInt>(b)) {
          if (cb->getValue().isZero()) {
            return emit_guarded_div_rem(builder, mod, out_ty, builder.getFalse(), /*is_signed=*/true, is_rem, a, b,
                                        created_bbs);
          }
          if (!cb->getValue().isAllOnes()) {
            return is_rem ? builder.CreateSRem(a, b) : builder.CreateSDiv(a, b);
          }
          if (auto* ca = llvm::dyn_cast<llvm::ConstantInt>(a)) {
            if (!is_sdiv_defined(ca->getValue(), cb->getValue())) {
              return emit_guarded_div_rem(builder, mod, out_ty, builder.getFalse(), /*is_signed=*/true, is_rem, a, b,
                                          created_bbs);
            }
            return is_rem ? builder.CreateSRem(a, b) : builder.CreateSDiv(a, b);
          }
        }
        llvm::Value* defined = emit_sdiv_defined(builder, a, b);
        return emit_guarded_div_rem(builder, mod, out_ty, defined, /*is_signed=*/true, is_rem, a, b, created_bbs);
      }
    case ghidra::CPUI_INT_AND:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        return builder.CreateAnd(a, b);
      }
    case ghidra::CPUI_INT_OR:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        return builder.CreateOr(a, b);
      }
    case ghidra::CPUI_INT_XOR:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        return builder.CreateXor(a, b);
      }

    case ghidra::CPUI_INT_LEFT:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        return emit_pcode_shl(builder, a, b);
      }
    case ghidra::CPUI_INT_RIGHT:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        return emit_pcode_lshr(builder, a, b);
      }
    case ghidra::CPUI_INT_SRIGHT:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        return emit_pcode_ashr(builder, a, b);
      }

    case ghidra::CPUI_INT_2COMP:
      return builder.CreateNeg(coerce_pcode_int(builder, inputs[0], out_bits));
    case ghidra::CPUI_INT_NEGATE:
      return builder.CreateNot(coerce_pcode_int(builder, inputs[0], out_bits));
    case ghidra::CPUI_INT_ZEXT:
      return builder.CreateZExtOrTrunc(inputs[0], out_ty);
    case ghidra::CPUI_INT_SEXT:
      return builder.CreateSExtOrTrunc(inputs[0], out_ty);

    case ghidra::CPUI_INT_EQUAL:
      return cmp_int(llvm::CmpInst::ICMP_EQ);
    case ghidra::CPUI_INT_NOTEQUAL:
      return cmp_int(llvm::CmpInst::ICMP_NE);
    case ghidra::CPUI_INT_LESS:
      return cmp_int(llvm::CmpInst::ICMP_ULT);
    case ghidra::CPUI_INT_LESSEQUAL:
      return cmp_int(llvm::CmpInst::ICMP_ULE);
    case ghidra::CPUI_INT_SLESS:
      return cmp_int(llvm::CmpInst::ICMP_SLT);
    case ghidra::CPUI_INT_SLESSEQUAL:
      return cmp_int(llvm::CmpInst::ICMP_SLE);

    case ghidra::CPUI_INT_CARRY:
    case ghidra::CPUI_INT_SCARRY:
    case ghidra::CPUI_INT_SBORROW: {
      if (inputs.size() < 2) return nullptr;
      llvm::Value* a = inputs[0];
      unsigned bw = a->getType()->getIntegerBitWidth();
      llvm::Value* b = coerce_pcode_int(builder, inputs[1], bw);
      llvm::Intrinsic::ID iid = (opc == ghidra::CPUI_INT_CARRY)
                                    ? llvm::Intrinsic::uadd_with_overflow
                                    : (opc == ghidra::CPUI_INT_SCARRY ? llvm::Intrinsic::sadd_with_overflow
                                                                      : llvm::Intrinsic::ssub_with_overflow);
      auto* ov = builder.CreateBinaryIntrinsic(iid, a, b);
      return builder.CreateZExt(builder.CreateExtractValue(ov, 1), out_ty);
    }

    case ghidra::CPUI_BOOL_NEGATE: {
      llvm::Value* a = inputs[0];
      llvm::Value* z = builder.CreateICmpEQ(a, llvm::ConstantInt::get(a->getType(), 0));
      return builder.CreateZExt(z, out_ty);
    }
    case ghidra::CPUI_BOOL_AND:
    case ghidra::CPUI_BOOL_OR:
    case ghidra::CPUI_BOOL_XOR: {
      if (inputs.size() < 2) return nullptr;
      llvm::Value* a = builder.CreateICmpNE(inputs[0], llvm::ConstantInt::get(inputs[0]->getType(), 0));
      llvm::Value* b = builder.CreateICmpNE(inputs[1], llvm::ConstantInt::get(inputs[1]->getType(), 0));
      llvm::Value* res = (opc == ghidra::CPUI_BOOL_AND)
                             ? builder.CreateAnd(a, b)
                             : (opc == ghidra::CPUI_BOOL_OR ? builder.CreateOr(a, b) : builder.CreateXor(a, b));
      return builder.CreateZExt(res, out_ty);
    }

    case ghidra::CPUI_SUBPIECE: {
      llvm::Value* v = inputs[0];
      if (aux_bytes > 0) {
        unsigned in_bits = v->getType()->getIntegerBitWidth();
        if (aux_bytes * 8 >= in_bits) {
          return llvm::ConstantInt::get(out_ty, 0);
        }
        v = builder.CreateLShr(v, llvm::ConstantInt::get(v->getType(), aux_bytes * 8));
      }
      return coerce_pcode_int(builder, v, out_bits);
    }

    case ghidra::CPUI_PIECE: {
      if (inputs.size() < 2) return nullptr;
      return emit_pcode_piece(builder, inputs[0], inputs[1], out_bits, static_cast<unsigned>(aux_bytes * 8));
    }

    case ghidra::CPUI_POPCOUNT: {
      llvm::Value* pc = builder.CreateUnaryIntrinsic(llvm::Intrinsic::ctpop, inputs[0]);
      return coerce_pcode_int(builder, pc, out_bits);
    }

    case ghidra::CPUI_LZCOUNT: {
      llvm::Function* ctlz = llvm::Intrinsic::getDeclaration(&mod, llvm::Intrinsic::ctlz, {inputs[0]->getType()});
      llvm::Value* lz = builder.CreateCall(ctlz, {inputs[0], llvm::ConstantInt::getFalse(ctx)});
      return coerce_pcode_int(builder, lz, out_bits);
    }

    case ghidra::CPUI_FLOAT_INT2FLOAT: {
      llvm::Type* fty = ieee_fp_type(ctx, out_bytes);
      if (!fty) return nullptr;
      return builder.CreateBitCast(builder.CreateSIToFP(inputs[0], fty), out_ty);
    }
    case ghidra::CPUI_FLOAT_FLOAT2FLOAT: {
      uint32_t in_bytes = inputs[0]->getType()->getIntegerBitWidth() / 8;
      llvm::Value* sf = int_bits_to_fp(builder, inputs[0], in_bytes);
      llvm::Type* dst_fty = ieee_fp_type(ctx, out_bytes);
      if (!sf || !dst_fty) return nullptr;
      llvm::Value* df = (out_bytes > in_bytes)   ? builder.CreateFPExt(sf, dst_fty)
                        : (out_bytes < in_bytes) ? builder.CreateFPTrunc(sf, dst_fty)
                                                 : sf;
      return builder.CreateBitCast(df, out_ty);
    }
    case ghidra::CPUI_FLOAT_TRUNC: {
      uint32_t in_bytes = inputs[0]->getType()->getIntegerBitWidth() / 8;
      llvm::Value* sf = int_bits_to_fp(builder, inputs[0], in_bytes);
      if (!sf) return nullptr;
      return builder.CreateFPToSI(sf, out_ty);
    }
    case ghidra::CPUI_FLOAT_CEIL:
    case ghidra::CPUI_FLOAT_FLOOR:
    case ghidra::CPUI_FLOAT_ROUND: {
      llvm::Type* fty = ieee_fp_type(ctx, out_bytes);
      llvm::Value* fv = int_bits_to_fp(builder, inputs[0], out_bytes);
      if (!fty || !fv) return nullptr;
      if (opc == ghidra::CPUI_FLOAT_ROUND && out_bytes == 10) {
        auto* asm_ty = llvm::FunctionType::get(fty, {fty}, false);
        auto* frndint_asm = llvm::InlineAsm::get(asm_ty, "frndint", "={st},0", /*hasSideEffects=*/false);
        return builder.CreateBitCast(builder.CreateCall(frndint_asm, {fv}), out_ty);
      }
      llvm::Intrinsic::ID iid = llvm::Intrinsic::nearbyint;
      if (opc == ghidra::CPUI_FLOAT_CEIL) iid = llvm::Intrinsic::ceil;
      else if (opc == ghidra::CPUI_FLOAT_FLOOR) iid = llvm::Intrinsic::floor;
      llvm::Function* fn = llvm::Intrinsic::getDeclaration(&mod, iid, {fty});
      return builder.CreateBitCast(builder.CreateCall(fn, {fv}), out_ty);
    }
    case ghidra::CPUI_FLOAT_NEG:
    case ghidra::CPUI_FLOAT_ABS:
    case ghidra::CPUI_FLOAT_SQRT: {
      llvm::Type* fty = ieee_fp_type(ctx, out_bytes);
      llvm::Value* fv = int_bits_to_fp(builder, inputs[0], out_bytes);
      if (!fty || !fv) return nullptr;
      llvm::Value* r = nullptr;
      if (opc == ghidra::CPUI_FLOAT_NEG) {
        r = builder.CreateFNeg(fv);
      } else {
        llvm::Intrinsic::ID iid = (opc == ghidra::CPUI_FLOAT_ABS) ? llvm::Intrinsic::fabs : llvm::Intrinsic::sqrt;
        llvm::Function* fn = llvm::Intrinsic::getDeclaration(&mod, iid, {fty});
        r = builder.CreateCall(fn, {fv});
      }
      return builder.CreateBitCast(r, out_ty);
    }
    case ghidra::CPUI_FLOAT_ADD:
    case ghidra::CPUI_FLOAT_SUB:
    case ghidra::CPUI_FLOAT_MULT:
    case ghidra::CPUI_FLOAT_DIV: {
      if (inputs.size() < 2) return nullptr;
      llvm::Value* a = int_bits_to_fp(builder, inputs[0], out_bytes);
      llvm::Value* b = int_bits_to_fp(builder, inputs[1], out_bytes);
      if (!a || !b) return nullptr;
      llvm::Value* r = nullptr;
      if (opc == ghidra::CPUI_FLOAT_ADD) r = builder.CreateFAdd(a, b);
      else if (opc == ghidra::CPUI_FLOAT_SUB) r = builder.CreateFSub(a, b);
      else if (opc == ghidra::CPUI_FLOAT_MULT) r = builder.CreateFMul(a, b);
      else r = builder.CreateFDiv(a, b);
      return builder.CreateBitCast(r, out_ty);
    }
    case ghidra::CPUI_FLOAT_EQUAL:
    case ghidra::CPUI_FLOAT_NOTEQUAL:
    case ghidra::CPUI_FLOAT_LESS:
    case ghidra::CPUI_FLOAT_LESSEQUAL:
    case ghidra::CPUI_FLOAT_NAN: {
      uint32_t in_bytes = inputs[0]->getType()->getIntegerBitWidth() / 8;
      llvm::Value* a = int_bits_to_fp(builder, inputs[0], in_bytes);
      llvm::Value* b = (opc == ghidra::CPUI_FLOAT_NAN)
                           ? a
                           : (inputs.size() >= 2 ? int_bits_to_fp(builder, inputs[1], in_bytes) : nullptr);
      if (!a || !b) return nullptr;
      llvm::CmpInst::Predicate pred = llvm::CmpInst::FCMP_OEQ;
      if (opc == ghidra::CPUI_FLOAT_NOTEQUAL) pred = llvm::CmpInst::FCMP_UNE;
      else if (opc == ghidra::CPUI_FLOAT_LESS) pred = llvm::CmpInst::FCMP_OLT;
      else if (opc == ghidra::CPUI_FLOAT_LESSEQUAL) pred = llvm::CmpInst::FCMP_OLE;
      else if (opc == ghidra::CPUI_FLOAT_NAN) pred = llvm::CmpInst::FCMP_UNO;
      return builder.CreateZExt(builder.CreateFCmp(pred, a, b), out_ty);
    }

    default:
      return nullptr;
  }
}

void eliminate_dead_pcode_ops(std::vector<PCodeInsn*>& insns, const std::unordered_set<uint64_t>& flag_offsets,
                              bool flags_live_at_exit) {
  if (insns.empty()) return;

  // Detect instructions containing intra-instruction control flow (e.g. SHL r, cl; BSF/BSR; CMOVcc; REP*).
  // A linear backward scan cannot soundly kill flags or temporaries across conditional/looping
  // intra-instruction paths.
  std::vector<bool> insn_has_intra_cf(insns.size(), false);
  for (size_t i = 0; i < insns.size(); ++i) {
    const PCodeInsn* insn = insns[i];
    if (!insn) continue;
    for (const auto& op : insn->ops) {
      auto opc = static_cast<ghidra::OpCode>(op.opcode);
      if (opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH) {
        if (!op.inputs.empty() && (op.inputs[0].space == VarnodeSpace::Const || op.inputs[0].offset == insn->va ||
                                   op.inputs[0].offset == insn->va + insn->length)) {
          insn_has_intra_cf[i] = true;
          break;
        }
      }
    }
  }

  struct FlatOp {
    size_t insn_idx;
    size_t op_idx;
    PCodeOp* op;
  };
  std::vector<FlatOp> flat;
  for (size_t i = 0; i < insns.size(); ++i) {
    if (!insns[i]) continue;
    for (size_t j = 0; j < insns[i]->ops.size(); ++j) {
      flat.push_back({i, j, &insns[i]->ops[j]});
    }
  }
  if (flat.empty()) return;

  std::vector<bool> keep(flat.size(), true);

  std::unordered_set<uint64_t> live_flags;
  if (flags_live_at_exit) {
    live_flags = flag_offsets;
  }
  std::unordered_set<uint64_t> live_unique_bytes;

  auto is_pure_op = [](uint32_t opc) {
    switch (static_cast<ghidra::OpCode>(opc)) {
      case ghidra::CPUI_LOAD:
      case ghidra::CPUI_STORE:
      case ghidra::CPUI_BRANCH:
      case ghidra::CPUI_CBRANCH:
      case ghidra::CPUI_BRANCHIND:
      case ghidra::CPUI_INT_DIV:
      case ghidra::CPUI_INT_SDIV:
      case ghidra::CPUI_INT_REM:
      case ghidra::CPUI_INT_SREM:
      case ghidra::CPUI_CALL:
      case ghidra::CPUI_CALLIND:
      case ghidra::CPUI_CALLOTHER:
      case ghidra::CPUI_RETURN:
        return false;
      default:
        return true;
    }
  };

  size_t prev_insn_idx = insns.size();
  for (int idx = static_cast<int>(flat.size()) - 1; idx >= 0; --idx) {
    const size_t cur_insn = flat[idx].insn_idx;
    if (cur_insn != prev_insn_idx) {
      // SLEIGH Unique temporaries are instruction-local.
      live_unique_bytes.clear();
      prev_insn_idx = cur_insn;
    }

    const PCodeOp& op = *flat[idx].op;
    const auto opc = static_cast<ghidra::OpCode>(op.opcode);

    if (opc == ghidra::CPUI_CALL || opc == ghidra::CPUI_CALLIND || opc == ghidra::CPUI_CALLOTHER) {
      // Conservatively assume callees and userops may read incoming flags.
      live_flags.insert(flag_offsets.begin(), flag_offsets.end());
    }

    bool dead = false;
    if (!insn_has_intra_cf[cur_insn] && is_pure_op(op.opcode) && op.output.has_value()) {
      const auto& out = *op.output;
      if (out.space == VarnodeSpace::Register && flag_offsets.contains(out.offset)) {
        if (!live_flags.contains(out.offset)) {
          dead = true;
        } else {
          live_flags.erase(out.offset);
        }
      } else if (out.space == VarnodeSpace::Unique) {
        bool any_live = false;
        for (uint32_t b = 0; b < out.size; ++b) {
          if (live_unique_bytes.contains(out.offset + b)) {
            any_live = true;
            break;
          }
        }
        if (!any_live) {
          dead = true;
        } else {
          for (uint32_t b = 0; b < out.size; ++b) {
            live_unique_bytes.erase(out.offset + b);
          }
        }
      }
    }

    if (dead) {
      keep[idx] = false;
      continue;
    }

    for (const auto& in : op.inputs) {
      if (in.space == VarnodeSpace::Register && flag_offsets.contains(in.offset)) {
        live_flags.insert(in.offset);
      } else if (in.space == VarnodeSpace::Unique) {
        for (uint32_t b = 0; b < in.size; ++b) {
          live_unique_bytes.insert(in.offset + b);
        }
      }
    }
  }

  std::vector<std::vector<PCodeOp>> filtered(insns.size());
  std::vector<std::vector<size_t>> old_to_new(insns.size());
  for (size_t i = 0; i < insns.size(); ++i) {
    if (!insns[i]) continue;
    filtered[i].reserve(insns[i]->ops.size());
    old_to_new[i].assign(insns[i]->ops.size() + 1, 0);
  }
  for (size_t k = 0; k < flat.size(); ++k) {
    const size_t i = flat[k].insn_idx;
    const size_t j = flat[k].op_idx;
    old_to_new[i][j] = filtered[i].size();
    if (keep[k]) {
      filtered[i].push_back(std::move(*flat[k].op));
    }
  }
  for (size_t i = 0; i < insns.size(); ++i) {
    if (!insns[i]) continue;
    old_to_new[i][insns[i]->ops.size()] = filtered[i].size();
  }

  // Remap relative intra-instruction Const branch deltas to the compacted op indices.
  for (size_t k = 0; k < flat.size(); ++k) {
    if (!keep[k]) continue;
    const size_t i = flat[k].insn_idx;
    const size_t old_j = flat[k].op_idx;
    const size_t new_j = old_to_new[i][old_j];
    PCodeOp& op = filtered[i][new_j];
    auto opc = static_cast<ghidra::OpCode>(op.opcode);
    if ((opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH) && !op.inputs.empty() &&
        op.inputs[0].space == VarnodeSpace::Const) {
      int64_t rel = sext_pcode_rel(op.inputs[0]);
      int64_t old_target = static_cast<int64_t>(old_j) + rel;
      if (old_target >= 0 && old_target <= static_cast<int64_t>(insns[i]->ops.size())) {
        int64_t new_target = static_cast<int64_t>(old_to_new[i][static_cast<size_t>(old_target)]);
        op.inputs[0].offset = static_cast<uint64_t>(new_target - static_cast<int64_t>(new_j));
        op.inputs[0].size = 8;
      }
    }
  }

  for (size_t i = 0; i < insns.size(); ++i) {
    if (!insns[i]) continue;
    insns[i]->ops = std::move(filtered[i]);
  }
}

void eliminate_dead_pcode_ops(PCodeBlock& block, const std::unordered_set<uint64_t>& flag_offsets,
                              bool flags_live_at_exit) {
  std::vector<PCodeInsn*> ptrs;
  ptrs.reserve(block.insns.size());
  for (auto& insn : block.insns) {
    ptrs.push_back(&insn);
  }
  eliminate_dead_pcode_ops(ptrs, flag_offsets, flags_live_at_exit);
}

}  // namespace karyo
