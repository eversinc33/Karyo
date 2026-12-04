#include <karyo/pcode_lowering.hpp>
#include <karyo/x86_semantics.hpp>

#include <llvm/IR/Constants.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/Support/MathExtras.h>

#include <opcodes.hh>

namespace karyo {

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

llvm::Value* emit_div_fault(llvm::IRBuilder<>& builder, llvm::Module& mod, llvm::Type* out_ty, llvm::Value* a,
                            llvm::Value* b) {
  unsigned bits = out_ty->getIntegerBitWidth();
  std::string fn_name = "karyo.intrinsic.div_fault.i" + std::to_string(bits);
  auto* fn_ty = llvm::FunctionType::get(out_ty, {out_ty, out_ty}, false);
  auto fn_cal = mod.getOrInsertFunction(fn_name, fn_ty);
  if (auto* fdecl = llvm::dyn_cast<llvm::Function>(fn_cal.getCallee())) {
    fdecl->setDoesNotAccessMemory();
    fdecl->setDoesNotThrow();
    fdecl->setWillReturn();
  }
  return builder.CreateCall(fn_cal, {a, b});
}

}  // namespace

llvm::Value* lower_pure_pcode_op(llvm::IRBuilder<>& builder, llvm::Module& mod, uint32_t opcode,
                                 llvm::ArrayRef<llvm::Value*> inputs, uint32_t out_bytes, uint64_t aux_bytes) {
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
        if (auto* cb = llvm::dyn_cast<llvm::ConstantInt>(b)) {
          if (!is_udiv_defined(cb->getValue())) {
            return emit_div_fault(builder, mod, out_ty, a, b);
          }
          return (opc == ghidra::CPUI_INT_DIV) ? builder.CreateUDiv(a, b) : builder.CreateURem(a, b);
        }
        llvm::Value* defined = emit_udiv_defined(builder, b);
        llvm::Value* safe_b = builder.CreateSelect(defined, b, llvm::ConstantInt::get(out_ty, 1));
        llvm::Value* res =
            (opc == ghidra::CPUI_INT_DIV) ? builder.CreateUDiv(a, safe_b) : builder.CreateURem(a, safe_b);
        llvm::Value* fault = emit_div_fault(builder, mod, out_ty, a, b);
        return builder.CreateSelect(defined, res, fault);
      }
    case ghidra::CPUI_INT_SDIV:
    case ghidra::CPUI_INT_SREM:
      if (inputs.size() < 2) return nullptr;
      {
        auto [a, b] = bin_operands();
        if (auto* cb = llvm::dyn_cast<llvm::ConstantInt>(b)) {
          if (cb->getValue().isZero()) return emit_div_fault(builder, mod, out_ty, a, b);
          if (!cb->getValue().isAllOnes()) {
            return (opc == ghidra::CPUI_INT_SDIV) ? builder.CreateSDiv(a, b) : builder.CreateSRem(a, b);
          }
          if (auto* ca = llvm::dyn_cast<llvm::ConstantInt>(a)) {
            if (!is_sdiv_defined(ca->getValue(), cb->getValue())) {
              return emit_div_fault(builder, mod, out_ty, a, b);
            }
            return (opc == ghidra::CPUI_INT_SDIV) ? builder.CreateSDiv(a, b) : builder.CreateSRem(a, b);
          }
        }
        llvm::Value* defined = emit_sdiv_defined(builder, a, b);
        llvm::Value* safe_b = builder.CreateSelect(defined, b, llvm::ConstantInt::get(out_ty, 1));
        llvm::Value* res =
            (opc == ghidra::CPUI_INT_SDIV) ? builder.CreateSDiv(a, safe_b) : builder.CreateSRem(a, safe_b);
        llvm::Value* fault = emit_div_fault(builder, mod, out_ty, a, b);
        return builder.CreateSelect(defined, res, fault);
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

}  // namespace karyo
