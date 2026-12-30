#include "trace_internal.hpp"

#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/pcode_lowering.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/InstructionSimplify.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <llvm/IR/Value.h>

#include <opcodes.hh>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <vector>

namespace karyo::trace_detail {

namespace {

bool is_supported_io_bit_width(uint32_t bit_width) {
  return bit_width == 8 || bit_width == 16 || bit_width == 32 || bit_width == 64;
}

llvm::ConstantInt* make_const_from_bytes(llvm::LLVMContext& ctx, const uint8_t* bytes, uint32_t size) {
  const unsigned bits = size * 8u;
  auto* ty = llvm::Type::getIntNTy(ctx, bits);
  if (bytes == nullptr) {
    return llvm::ConstantInt::get(ty, 0);
  }
  if (size <= 8) {
    uint64_t v = 0;
    std::memcpy(&v, bytes, size);
    return llvm::ConstantInt::get(ty, v);
  }
  const unsigned num_words = (size + 7u) / 8u;
  llvm::SmallVector<uint64_t, 8> words(num_words, 0);
  std::memcpy(words.data(), bytes, size);
  llvm::APInt ap(bits, words);
  return llvm::ConstantInt::get(ctx, ap);
}

llvm::Value* materialize_operand(TaintState& taint, llvm::LLVMContext& ctx, const FlatVarnode& vn,
                                 const uint8_t* conc_bytes) {
  if (vn.size == 0) return nullptr;
  if (vn.space == VarnodeSpace::Const) {
    const unsigned bits = static_cast<unsigned>(vn.size) * 8u;
    if (vn.size <= 8) {
      return llvm::ConstantInt::get(llvm::Type::getIntNTy(ctx, bits), vn.offset);
    }
    if (conc_bytes != nullptr) {
      return make_const_from_bytes(ctx, conc_bytes, vn.size);
    }
    return llvm::ConstantInt::get(ctx, llvm::APInt(bits, vn.offset));
  }
  if (llvm::Value* sym = taint.read_varnode_val(vn, conc_bytes)) {
    return sym;
  }
  return make_const_from_bytes(ctx, conc_bytes, vn.size);
}

uint64_t read_concrete_capture(const CaptureSpec& cap, Arch arch, const RegFile& regs, const PagedMemory& mem,
                               PCodeTraceCache::Impl& cache) {
  const uint32_t bytes = cap.bit_width / 8u;
  if (cap.kind == CaptureKind::Reg) {
    auto slot = cache.resolve_reg(cap.reg_name);
    if (!slot.has_value()) return 0;
    if (slot->is_eflags) {
      return mask_bits(regs.pack_eflags(), cap.bit_width);
    }
    const uint32_t read_sz = std::min<uint32_t>(bytes, slot->size);
    return mask_bits(regs.read_u64(slot->offset, static_cast<uint8_t>(read_sz)), cap.bit_width);
  }
  uint64_t v = 0;
  if (!mem.read_u64(mask_va(cap.addr, arch), static_cast<uint8_t>(bytes), v)) {
    return 0;
  }
  return mask_bits(v, cap.bit_width);
}

}  // namespace

struct TaintState::BuilderHolder {
  llvm::IRBuilder<> ir;
  explicit BuilderHolder(llvm::LLVMContext& ctx) : ir(ctx) {}
};

TaintState::TaintState(Arch arch, llvm::LLVMContext& ctx, llvm::Module& mod, llvm::Function* fn,
                       BranchPolicy branch_policy, MemoryTaintPolicy mem_policy, uint64_t max_tainted_ops)
    : arch_(arch),
      ctx_(ctx),
      mod_(mod),
      fn_(fn),
      branch_policy_(branch_policy),
      mem_policy_(mem_policy),
      builder_(std::make_unique<BuilderHolder>(ctx)),
      max_tainted_ops_(max_tainted_ops) {
  if (fn_ != nullptr && !fn_->empty()) {
    builder_->ir.SetInsertPoint(&fn_->getEntryBlock());
  }
}

TaintState::~TaintState() = default;

llvm::IRBuilder<>& TaintState::builder() {
  return builder_->ir;
}

void TaintState::clear_unique(uint16_t max_bytes) {
  if (!uniq_any_tainted_) return;
  if (!uniq_mask_.empty()) {
    const size_t n = std::min<size_t>(uniq_mask_.size(), max_bytes);
    if (n > 0) {
      std::memset(uniq_mask_.data(), 0, n);
    }
    if (uniq_mask_.size() > n) {
      std::memset(uniq_mask_.data() + n, 0, uniq_mask_.size() - n);
    }
  }
  uniq_bytes_.clear();
  uniq_any_tainted_ = false;
}

void TaintState::set_reg_taint(uint64_t off, uint32_t size, llvm::Value* val) {
  if (size == 0) return;
  if (val == nullptr || size > 255 || !val->getType()->isIntegerTy() || llvm::isa<llvm::ConstantInt>(val)) {
    clear_reg_taint(off, size);
    return;
  }
  llvm::Value* coerced = coerce_pcode_int(builder(), val, size * 8u);
  const uint8_t wb = static_cast<uint8_t>(size);
  for (uint32_t i = 0; i < size; ++i) {
    const uint64_t a = off + i;
    if (a < RegFile::kFlatBytes) {
      reg_mask_[a] = 1;
    }
    reg_bytes_[a] = TaintedByte{coerced, static_cast<uint8_t>(i), wb};
  }
}

void TaintState::clear_reg_taint(uint64_t off, uint32_t size) {
  for (uint32_t i = 0; i < size; ++i) {
    const uint64_t a = off + i;
    if (a < RegFile::kFlatBytes) {
      if (reg_mask_[a] != 0) {
        reg_mask_[a] = 0;
        reg_bytes_.erase(a);
      }
    } else if (!reg_bytes_.empty()) {
      reg_bytes_.erase(a);
    }
  }
}

bool TaintState::is_reg_tainted(uint64_t off, uint32_t size) const {
  if (size == 0) return false;
  if (off + size <= RegFile::kFlatBytes) {
    for (uint32_t i = 0; i < size; ++i) {
      if (reg_mask_[off + i] != 0) return true;
    }
    return false;
  }
  for (uint32_t i = 0; i < size; ++i) {
    const uint64_t a = off + i;
    if (a < RegFile::kFlatBytes) {
      if (reg_mask_[a] != 0) return true;
    } else if (reg_bytes_.find(a) != reg_bytes_.end()) {
      return true;
    }
  }
  return false;
}

llvm::Value* TaintState::read_reg_val(uint64_t off, uint32_t size, const uint8_t* concrete_bytes) {
  if (size == 0 || !is_reg_tainted(off, size)) return nullptr;
  llvm::SmallVector<TaintedByte, 16> slots(size);
  for (uint32_t i = 0; i < size; ++i) {
    const uint64_t a = off + i;
    if (a < RegFile::kFlatBytes && reg_mask_[a] == 0) {
      slots[i] = TaintedByte{};
    } else {
      auto it = reg_bytes_.find(a);
      slots[i] = (it != reg_bytes_.end()) ? it->second : TaintedByte{};
    }
  }
  return assemble_bytes(slots.data(), concrete_bytes, size);
}

void TaintState::set_unique_taint(uint16_t off, uint32_t size, llvm::Value* val) {
  if (size == 0) return;
  if (val == nullptr || size > 255 || !val->getType()->isIntegerTy() || llvm::isa<llvm::ConstantInt>(val)) {
    clear_unique_taint(off, size);
    return;
  }
  llvm::Value* coerced = coerce_pcode_int(builder(), val, size * 8u);
  const size_t end = static_cast<size_t>(off) + size;
  if (uniq_mask_.size() < end) {
    uniq_mask_.resize(end, 0);
  }
  const uint8_t wb = static_cast<uint8_t>(size);
  for (uint32_t i = 0; i < size; ++i) {
    const uint32_t a = static_cast<uint32_t>(off) + i;
    uniq_mask_[a] = 1;
    uniq_bytes_[a] = TaintedByte{coerced, static_cast<uint8_t>(i), wb};
  }
  uniq_any_tainted_ = true;
}

void TaintState::clear_unique_taint(uint16_t off, uint32_t size) {
  if (!uniq_any_tainted_ || size == 0) return;
  const size_t end = static_cast<size_t>(off) + size;
  const size_t lim = std::min(end, uniq_mask_.size());
  for (size_t a = off; a < lim; ++a) {
    if (uniq_mask_[a] != 0) {
      uniq_mask_[a] = 0;
      uniq_bytes_.erase(static_cast<uint32_t>(a));
    }
  }
  if (uniq_bytes_.empty()) {
    uniq_any_tainted_ = false;
  }
}

bool TaintState::is_unique_tainted(uint16_t off, uint32_t size) const {
  if (!uniq_any_tainted_ || size == 0) return false;
  const size_t end = static_cast<size_t>(off) + size;
  const size_t lim = std::min(end, uniq_mask_.size());
  for (size_t a = off; a < lim; ++a) {
    if (uniq_mask_[a] != 0) return true;
  }
  return false;
}

llvm::Value* TaintState::read_unique_val(uint16_t off, uint32_t size, const uint8_t* concrete_bytes) {
  if (size == 0 || !is_unique_tainted(off, size)) return nullptr;
  llvm::SmallVector<TaintedByte, 16> slots(size);
  for (uint32_t i = 0; i < size; ++i) {
    const uint32_t a = static_cast<uint32_t>(off) + i;
    if (a < uniq_mask_.size() && uniq_mask_[a] != 0) {
      auto it = uniq_bytes_.find(a);
      slots[i] = (it != uniq_bytes_.end()) ? it->second : TaintedByte{};
    } else {
      slots[i] = TaintedByte{};
    }
  }
  return assemble_bytes(slots.data(), concrete_bytes, size);
}

void TaintState::set_mem_taint(VA addr, uint32_t size, llvm::Value* val) {
  if (size == 0) return;
  if (val == nullptr || size > 255 || !val->getType()->isIntegerTy() || llvm::isa<llvm::ConstantInt>(val)) {
    clear_mem_taint(addr, size);
    return;
  }
  llvm::Value* coerced = coerce_pcode_int(builder(), val, size * 8u);
  const uint8_t wb = static_cast<uint8_t>(size);
  for (uint32_t i = 0; i < size; ++i) {
    const VA byte_va = mask_va(addr + i, arch_);
    mem_bytes_[byte_va] = TaintedByte{coerced, static_cast<uint8_t>(i), wb};
  }
}

void TaintState::clear_mem_taint(VA addr, uint32_t size) {
  if (mem_bytes_.empty() || size == 0) return;
  for (uint32_t i = 0; i < size; ++i) {
    mem_bytes_.erase(mask_va(addr + i, arch_));
  }
}

bool TaintState::is_mem_tainted(VA addr, uint32_t size) const {
  if (mem_bytes_.empty() || size == 0) return false;
  for (uint32_t i = 0; i < size; ++i) {
    if (mem_bytes_.find(mask_va(addr + i, arch_)) != mem_bytes_.end()) {
      return true;
    }
  }
  return false;
}

llvm::Value* TaintState::read_mem_val(VA addr, uint32_t size, const uint8_t* concrete_bytes) {
  if (size == 0 || mem_bytes_.empty()) return nullptr;
  llvm::SmallVector<TaintedByte, 16> slots(size);
  bool any_tainted = false;
  for (uint32_t i = 0; i < size; ++i) {
    auto it = mem_bytes_.find(mask_va(addr + i, arch_));
    if (it != mem_bytes_.end()) {
      slots[i] = it->second;
      any_tainted = true;
    } else {
      slots[i] = TaintedByte{};
    }
  }
  if (!any_tainted) return nullptr;
  return assemble_bytes(slots.data(), concrete_bytes, size);
}

bool TaintState::is_varnode_tainted(const FlatVarnode& vn) const {
  switch (vn.space) {
    case VarnodeSpace::Register:
      return is_reg_tainted(vn.offset, vn.size);
    case VarnodeSpace::Unique:
      return is_unique_tainted(vn.unique_off, vn.size);
    case VarnodeSpace::Ram:
      return is_mem_tainted(vn.offset, vn.size);
    case VarnodeSpace::Const:
    case VarnodeSpace::Other:
    default:
      return false;
  }
}

llvm::Value* TaintState::read_varnode_val(const FlatVarnode& vn, const uint8_t* concrete_bytes) {
  switch (vn.space) {
    case VarnodeSpace::Register:
      return read_reg_val(vn.offset, vn.size, concrete_bytes);
    case VarnodeSpace::Unique:
      return read_unique_val(vn.unique_off, vn.size, concrete_bytes);
    case VarnodeSpace::Ram:
      return read_mem_val(vn.offset, vn.size, concrete_bytes);
    case VarnodeSpace::Const:
    case VarnodeSpace::Other:
    default:
      return nullptr;
  }
}

void TaintState::write_varnode_val(const FlatVarnode& vn, llvm::Value* val) {
  switch (vn.space) {
    case VarnodeSpace::Register:
      set_reg_taint(vn.offset, vn.size, val);
      break;
    case VarnodeSpace::Unique:
      set_unique_taint(vn.unique_off, vn.size, val);
      break;
    case VarnodeSpace::Ram:
      set_mem_taint(vn.offset, vn.size, val);
      break;
    case VarnodeSpace::Const:
    case VarnodeSpace::Other:
    default:
      break;
  }
}

llvm::Value* TaintState::assemble_bytes(const TaintedByte* slots, const uint8_t* concrete_bytes, uint32_t size) {
  if (size == 0) return nullptr;

  // Whole-value shortcut: every byte maps 1:1 to the same LLVM value with zero IR emitted.
  if (slots[0].val != nullptr && slots[0].byte_off == 0 && slots[0].width_bytes == size) {
    bool whole_match = true;
    for (uint32_t i = 1; i < size; ++i) {
      if (slots[i].val != slots[0].val || slots[i].byte_off != i || slots[i].width_bytes != size) {
        whole_match = false;
        break;
      }
    }
    if (whole_match && slots[0].val->getType()->isIntegerTy(size * 8u)) {
      return slots[0].val;
    }
  }

  llvm::IRBuilder<>& b = builder();
  const unsigned dst_bits = size * 8u;
  auto* dst_ty = llvm::Type::getIntNTy(ctx_, dst_bits);

  llvm::SmallVector<uint8_t, 64> conc_buf(size, 0);
  bool has_nonzero_conc = false;
  llvm::Value* acc = nullptr;

  uint32_t i = 0;
  while (i < size) {
    if (slots[i].val == nullptr) {
      if (concrete_bytes != nullptr && concrete_bytes[i] != 0) {
        conc_buf[i] = concrete_bytes[i];
        has_nonzero_conc = true;
      }
      ++i;
      continue;
    }

    // Merge contiguous bytes originating from the same LLVM value at adjacent byte offsets.
    llvm::Value* src = slots[i].val;
    const uint32_t src_byte_off = slots[i].byte_off;
    uint32_t run_len = 1;
    while (i + run_len < size && slots[i + run_len].val == src &&
           slots[i + run_len].byte_off == src_byte_off + run_len) {
      ++run_len;
    }

    const unsigned src_bits = src->getType()->getIntegerBitWidth();
    const unsigned shift_bits = src_byte_off * 8u;
    if (shift_bits < src_bits) {
      llvm::Value* shifted =
          (shift_bits == 0) ? src : b.CreateLShr(src, llvm::ConstantInt::get(src->getType(), shift_bits));
      llvm::Value* piece = coerce_pcode_int(b, shifted, run_len * 8u);
      llvm::Value* wide = coerce_pcode_int(b, piece, dst_bits);
      llvm::Value* placed = (i == 0) ? wide : b.CreateShl(wide, llvm::ConstantInt::get(dst_ty, i * 8u));
      acc = (acc == nullptr) ? placed : b.CreateOr(acc, placed);
    }

    i += run_len;
  }

  if (has_nonzero_conc) {
    llvm::ConstantInt* conc_val = make_const_from_bytes(ctx_, conc_buf.data(), size);
    acc = (acc == nullptr) ? static_cast<llvm::Value*>(conc_val) : b.CreateOr(acc, conc_val);
  }

  if (acc == nullptr) {
    return llvm::ConstantInt::get(dst_ty, 0);
  }
  return acc;
}

namespace {

constexpr unsigned kMaxOnlineLinearTerms = 32;

/// Bounded online XOR-linear normalizer: flattens up to `kMaxOnlineLinearTerms` XOR leaves,
/// folds constants, and pairwise cancels identical `Value*` leaves (`(x ^ m1 ^ m2) ^ m1 -> x ^ m2`,
/// `(x ^ m) ^ (x ^ m) -> 0`). Only rebuilds when cancellation or constant merging strictly shrinks the chain.
llvm::Value* simplify_xor_linear_online(llvm::BinaryOperator* root, llvm::IRBuilder<>& b) {
  auto* ity = llvm::dyn_cast<llvm::IntegerType>(root->getType());
  if (!ity) return nullptr;
  const unsigned bw = ity->getBitWidth();

  llvm::SmallVector<llvm::Value*, 32> stack;
  llvm::SmallVector<llvm::Value*, 32> terms;
  llvm::APInt const_acc(bw, 0);
  unsigned const_leaves = 0;
  unsigned total_leaves = 0;
  bool cancelled_any = false;

  stack.push_back(root->getOperand(1));
  stack.push_back(root->getOperand(0));
  while (!stack.empty()) {
    llvm::Value* cur = stack.pop_back_val();
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur);
        bo && bo->getOpcode() == llvm::Instruction::Xor && bo->getType() == ity &&
        total_leaves + stack.size() + 2 <= kMaxOnlineLinearTerms) {
      stack.push_back(bo->getOperand(1));
      stack.push_back(bo->getOperand(0));
      continue;
    }
    ++total_leaves;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cur)) {
      const_acc ^= ci->getValue();
      ++const_leaves;
      continue;
    }
    auto it = std::find(terms.begin(), terms.end(), cur);
    if (it != terms.end()) {
      terms.erase(it);
      cancelled_any = true;
    } else {
      terms.push_back(cur);
    }
  }

  const bool const_folded = (const_leaves >= 2) || (const_leaves == 1 && const_acc.isZero());
  if (!cancelled_any && !const_folded) return nullptr;

  if (terms.empty()) {
    return llvm::ConstantInt::get(ity, const_acc);
  }
  llvm::Value* acc = terms[0];
  for (size_t i = 1; i < terms.size(); ++i) {
    acc = b.CreateXor(acc, terms[i]);
  }
  if (!const_acc.isZero()) {
    acc = b.CreateXor(acc, llvm::ConstantInt::get(ity, const_acc));
  }
  return acc;
}

/// Bounded online wrapping add/sub linear normalizer: flattens up to `kMaxOnlineLinearTerms`
/// wrapping `add`/`sub` leaves (no `nsw`/`nuw`), folds constants, and cancels opposite-signed
/// identical `Value*` leaves (`(x + m1 - m2) - m1 -> x - m2`, `(x + c1) + c2 -> x + (c1 + c2)`).
llvm::Value* simplify_add_sub_linear_online(llvm::BinaryOperator* root, llvm::IRBuilder<>& b) {
  auto* ity = llvm::dyn_cast<llvm::IntegerType>(root->getType());
  if (!ity || root->hasNoSignedWrap() || root->hasNoUnsignedWrap()) return nullptr;
  const unsigned bw = ity->getBitWidth();

  struct WorkItem {
    llvm::Value* v;
    int64_t sign;
  };
  llvm::SmallVector<WorkItem, 32> stack;
  llvm::SmallVector<std::pair<llvm::Value*, int64_t>, 32> terms;
  llvm::APInt const_acc(bw, 0);
  unsigned const_leaves = 0;
  unsigned raw_non_const = 0;
  unsigned total_leaves = 0;

  if (root->getOpcode() == llvm::Instruction::Add) {
    stack.push_back({root->getOperand(1), 1});
    stack.push_back({root->getOperand(0), 1});
  } else {
    stack.push_back({root->getOperand(1), -1});
    stack.push_back({root->getOperand(0), 1});
  }

  while (!stack.empty()) {
    const WorkItem cur = stack.pop_back_val();
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur.v);
        bo && (bo->getOpcode() == llvm::Instruction::Add || bo->getOpcode() == llvm::Instruction::Sub) &&
        bo->getType() == ity && !bo->hasNoSignedWrap() && !bo->hasNoUnsignedWrap() &&
        total_leaves + stack.size() + 2 <= kMaxOnlineLinearTerms) {
      const int64_t rhs_sign = (bo->getOpcode() == llvm::Instruction::Add) ? cur.sign : -cur.sign;
      stack.push_back({bo->getOperand(1), rhs_sign});
      stack.push_back({bo->getOperand(0), cur.sign});
      continue;
    }
    ++total_leaves;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cur.v)) {
      if (cur.sign > 0) {
        const_acc += ci->getValue();
      } else {
        const_acc -= ci->getValue();
      }
      ++const_leaves;
      continue;
    }
    ++raw_non_const;
    bool found = false;
    for (auto& [tv, coeff] : terms) {
      if (tv == cur.v) {
        coeff += cur.sign;
        found = true;
        break;
      }
    }
    if (!found) {
      terms.push_back({cur.v, cur.sign});
    }
  }

  uint64_t final_abs_sum = 0;
  llvm::SmallVector<std::pair<llvm::Value*, int64_t>, 32> live_terms;
  for (const auto& [tv, coeff] : terms) {
    if (coeff != 0) {
      final_abs_sum += static_cast<uint64_t>(coeff > 0 ? coeff : -coeff);
      live_terms.push_back({tv, coeff});
    }
  }

  const bool cancelled_any = (final_abs_sum < raw_non_const);
  const bool const_folded = (const_leaves >= 2);
  if (!cancelled_any && !const_folded) return nullptr;

  if (live_terms.empty()) {
    return llvm::ConstantInt::get(ity, const_acc);
  }

  llvm::Value* acc = nullptr;
  for (const auto& [tv, coeff] : live_terms) {
    if (coeff > 0) {
      for (int64_t k = 0; k < coeff; ++k) {
        acc = (acc == nullptr) ? tv : b.CreateAdd(acc, tv);
      }
    }
  }
  if (!const_acc.isZero()) {
    llvm::Value* cv = llvm::ConstantInt::get(b.getContext(), const_acc);
    acc = (acc == nullptr) ? cv : b.CreateAdd(acc, cv);
  }
  for (const auto& [tv, coeff] : live_terms) {
    if (coeff < 0) {
      for (int64_t k = 0; k < -coeff; ++k) {
        acc = (acc == nullptr) ? b.CreateSub(llvm::ConstantInt::get(ity, 0), tv) : b.CreateSub(acc, tv);
      }
    }
  }
  return acc ? acc : llvm::ConstantInt::get(ity, 0);
}

}  // namespace

TaintState::EmitMark TaintState::current_emit_mark() const {
  if (fn_ == nullptr || fn_->empty()) return {};
  llvm::BasicBlock* cur_bb = builder_->ir.GetInsertBlock();
  if (cur_bb == nullptr) cur_bb = &fn_->getEntryBlock();
  return EmitMark{cur_bb, cur_bb->empty() ? nullptr : &cur_bb->back()};
}

llvm::Value* TaintState::simplify_online(llvm::Value* val, EmitMark mark, bool& emitted_new) {
  emitted_new = false;
  if (val == nullptr || fn_ == nullptr || fn_->empty()) return val;
  llvm::IRBuilder<>& b = builder();
  llvm::BasicBlock* cur_bb = b.GetInsertBlock();
  if (cur_bb == nullptr) cur_bb = &fn_->getEntryBlock();

  const bool switched_bb = (cur_bb != mark.bb);
  llvm::SmallVector<llvm::Instruction*, 16> created;
  auto it = (switched_bb || mark.tail == nullptr) ? cur_bb->begin() : std::next(mark.tail->getIterator());
  for (; it != cur_bb->end(); ++it) {
    created.push_back(&*it);
  }
  if (created.empty()) {
    emitted_new = switched_bb && !llvm::isa<llvm::ConstantInt>(val);
    return val;
  }

  const llvm::SimplifyQuery sq(mod_.getDataLayout());

  auto make_cse_key = [](const llvm::Instruction* inst, CseKey& out) -> bool {
    if (inst->isTerminator() || inst->mayHaveSideEffects() || inst->mayReadOrWriteMemory()) return false;
    const unsigned opc = inst->getOpcode();
    if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
      if (opc == llvm::Instruction::UDiv || opc == llvm::Instruction::SDiv || opc == llvm::Instruction::URem ||
          opc == llvm::Instruction::SRem) {
        return false;
      }
      if (bo->hasNoSignedWrap() || bo->hasNoUnsignedWrap() || bo->isExact()) return false;
      const llvm::Value* a = bo->getOperand(0);
      const llvm::Value* c = bo->getOperand(1);
      if (bo->isCommutative() && a > c) std::swap(a, c);
      out = CseKey{opc, 0, bo->getType(), a, c, nullptr};
      return true;
    }
    if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(inst)) {
      out = CseKey{opc, 0, ci->getType(), ci->getOperand(0), nullptr, nullptr};
      return true;
    }
    if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(inst)) {
      auto pred = ic->getPredicate();
      const llvm::Value* a = ic->getOperand(0);
      const llvm::Value* c = ic->getOperand(1);
      if (ic->isCommutative() && a > c) std::swap(a, c);
      out = CseKey{opc, static_cast<uint32_t>(pred), ic->getType(), a, c, nullptr};
      return true;
    }
    if (const auto* si = llvm::dyn_cast<llvm::SelectInst>(inst)) {
      out = CseKey{opc, 0, si->getType(), si->getCondition(), si->getTrueValue(), si->getFalseValue()};
      return true;
    }
    if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(inst)) {
      const auto id = ii->getIntrinsicID();
      if ((id == llvm::Intrinsic::ctpop || id == llvm::Intrinsic::bswap || id == llvm::Intrinsic::bitreverse) &&
          ii->arg_size() == 1) {
        out = CseKey{opc, static_cast<uint32_t>(id), ii->getType(), ii->getArgOperand(0), nullptr, nullptr};
        return true;
      }
    }
    return false;
  };

  for (llvm::Instruction* inst : created) {
    if (inst->isTerminator()) continue;
    llvm::Value* simp = llvm::simplifyInstruction(inst, sq);
    if (simp == nullptr) {
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
        if (bo->getOpcode() == llvm::Instruction::Xor) {
          b.SetInsertPoint(inst);
          simp = simplify_xor_linear_online(bo, b);
          b.SetInsertPoint(cur_bb);
        } else if (bo->getOpcode() == llvm::Instruction::Add || bo->getOpcode() == llvm::Instruction::Sub) {
          b.SetInsertPoint(inst);
          simp = simplify_add_sub_linear_online(bo, b);
          b.SetInsertPoint(cur_bb);
        }
      }
    }
    if (simp == nullptr) {
      CseKey key;
      if (make_cse_key(inst, key)) {
        if (auto it = cse_map_.find(key); it != cse_map_.end()) {
          simp = it->second;
        }
      }
    }
    if (simp != nullptr && simp != inst) {
      inst->replaceAllUsesWith(simp);
      if (val == inst) {
        val = simp;
      }
    }
  }

  // Also deduplicate any replacement instructions inserted by linear normalizers against `cse_map_`,
  // and erase all dead newly created non-terminator instructions strictly after `mark`.
  llvm::SmallVector<llvm::Instruction*, 16> tail_insts;
  auto erase_it = (switched_bb || mark.tail == nullptr) ? cur_bb->begin() : std::next(mark.tail->getIterator());
  for (; erase_it != cur_bb->end(); ++erase_it) {
    tail_insts.push_back(&*erase_it);
  }
  for (llvm::Instruction* inst : tail_insts) {
    if (inst->isTerminator() || (inst->use_empty() && inst != val)) continue;
    CseKey key;
    if (make_cse_key(inst, key)) {
      if (auto it = cse_map_.find(key); it != cse_map_.end() && it->second != inst) {
        inst->replaceAllUsesWith(it->second);
        if (val == inst) {
          val = it->second;
        }
      }
    }
  }
  for (auto rit = tail_insts.rbegin(); rit != tail_insts.rend(); ++rit) {
    llvm::Instruction* inst = *rit;
    if (inst != val && inst->use_empty() && !inst->isTerminator() && !inst->mayHaveSideEffects()) {
      inst->eraseFromParent();
    }
  }

  // Register surviving newly emitted pure instructions in `cse_map_` (never holding erased pointers).
  static constexpr size_t kMaxCseEntries = 65536;
  if (cse_map_.size() < kMaxCseEntries) {
    auto reg_it = (switched_bb || mark.tail == nullptr) ? cur_bb->begin() : std::next(mark.tail->getIterator());
    for (; reg_it != cur_bb->end() && cse_map_.size() < kMaxCseEntries; ++reg_it) {
      CseKey key;
      if (make_cse_key(&*reg_it, key)) {
        cse_map_.try_emplace(key, &*reg_it);
      }
    }
  }

  llvm::Instruction* new_tail = cur_bb->empty() ? nullptr : &cur_bb->back();
  emitted_new = (!llvm::isa<llvm::ConstantInt>(val)) && (switched_bb || new_tail != mark.tail);
  return val;
}

void TaintState::emit_cmov_select(const FlatVarnode& dst, llvm::Value* cond_i1, llvm::Value* old_sym,
                                  llvm::Value* new_sym, EmitMark mark) {
  llvm::Value* sel = builder().CreateSelect(cond_i1, old_sym, new_sym);
  bool emitted_new = false;
  sel = simplify_online(sel, mark, emitted_new);
  if (llvm::isa<llvm::ConstantInt>(sel)) {
    write_varnode_val(dst, nullptr);
    return;
  }
  if (emitted_new) {
    ++tainted_ops_emitted_;
  }
  write_varnode_val(dst, sel);
}

bool TaintState::handle_pure_op(const FlatOp& op, const uint8_t* in0_conc, const uint8_t* in1_conc,
                                const uint8_t* /*out_conc*/) {
  if (!op.has_output || op.out.size == 0) return true;

  const uint8_t n_in = std::min<uint8_t>(op.num_inputs, 3);
  bool any_tainted = false;
  for (uint8_t k = 0; k < n_in; ++k) {
    if (is_varnode_tainted(op.in[k])) {
      any_tainted = true;
      break;
    }
  }
  if (!any_tainted) {
    write_varnode_val(op.out, nullptr);
    return true;
  }

  const auto opc = static_cast<ghidra::OpCode>(op.opcode);
  if (opc == ghidra::CPUI_COPY) {
    if (n_in < 1) {
      write_varnode_val(op.out, nullptr);
      return false;
    }
    const EmitMark mark = current_emit_mark();
    llvm::Value* v = read_varnode_val(op.in[0], in0_conc);
    bool emitted_new = false;
    v = simplify_online(v, mark, emitted_new);
    write_varnode_val(op.out, v);
    return true;
  }

  const EmitMark mark = current_emit_mark();
  const uint8_t arg_count = (opc == ghidra::CPUI_SUBPIECE) ? std::min<uint8_t>(n_in, 1) : std::min<uint8_t>(n_in, 2);
  llvm::SmallVector<llvm::Value*, 2> args;
  args.reserve(arg_count);
  for (uint8_t k = 0; k < arg_count; ++k) {
    const uint8_t* conc = (k == 0) ? in0_conc : in1_conc;
    llvm::Value* v = materialize_operand(*this, ctx_, op.in[k], conc);
    if (v == nullptr) {
      write_varnode_val(op.out, nullptr);
      return false;
    }
    args.push_back(v);
  }

  uint64_t aux = op.aux_bytes;
  if (opc == ghidra::CPUI_SUBPIECE && aux == 0 && n_in >= 2 && op.in[1].space == VarnodeSpace::Const) {
    aux = op.in[1].offset;
  } else if (opc == ghidra::CPUI_PIECE && aux == 0 && n_in >= 2) {
    aux = op.in[1].size;
  }

  llvm::Value* res = karyo::lower_pure_pcode_op(builder(), mod_, op.opcode, args, op.out.size, aux);
  if (res == nullptr) {
    write_varnode_val(op.out, nullptr);
    return false;
  }

  bool emitted_new = false;
  res = simplify_online(res, mark, emitted_new);
  if (llvm::isa<llvm::ConstantInt>(res)) {
    write_varnode_val(op.out, nullptr);
    return true;
  }

  if (emitted_new) {
    ++tainted_ops_emitted_;
  }
  write_varnode_val(op.out, res);
  return true;
}

bool TaintState::handle_callother(const FlatOp& op, std::string_view userop_name, const uint8_t* in0_conc,
                                  const uint8_t* in1_conc, const uint8_t* in2_conc, const uint8_t* /*out_conc*/) {
  if (!op.has_output || op.out.size == 0) return true;
  auto clear_upper_gpr32 = [&]() {
    if (arch_ == Arch::X86_64 && is_x64_gpr32_reg_vn(op.out)) {
      clear_reg_taint(op.out.offset + 4, 4);
    }
  };

  const uint8_t n_in = std::min<uint8_t>(op.num_inputs, 3);
  bool any_tainted = false;
  for (uint8_t k = 0; k < n_in; ++k) {
    if (is_varnode_tainted(op.in[k])) {
      any_tainted = true;
      break;
    }
  }
  if (!any_tainted) {
    write_varnode_val(op.out, nullptr);
    clear_upper_gpr32();
    return true;
  }

  const llvm::StringRef uname(userop_name.data(), userop_name.size());
  if (uname == "rdtsc" || uname == "rdtscp" || uname == "RDTSC" || uname == "RDTSCP" || uname == "cpuid" ||
      uname == "CPUID" || uname == "rdrand" || uname == "rdrandIsValid" || uname == "rdseed" ||
      uname == "rdseedIsValid") {
    write_varnode_val(op.out, nullptr);
    clear_upper_gpr32();
    return true;
  }
  const unsigned arity = karyo::pure_pcode_userop_arity(uname);
  if (arity == 0 || n_in != arity) {
    write_varnode_val(op.out, nullptr);
    return false;
  }

  const EmitMark mark = current_emit_mark();
  llvm::SmallVector<llvm::Value*, 3> args;
  args.reserve(arity);
  for (unsigned k = 0; k < arity; ++k) {
    const uint8_t* conc = (k == 0) ? in0_conc : ((k == 1) ? in1_conc : in2_conc);
    llvm::Value* v = materialize_operand(*this, ctx_, op.in[k], conc);
    if (v == nullptr) {
      write_varnode_val(op.out, nullptr);
      return false;
    }
    args.push_back(v);
  }

  llvm::Value* res = karyo::try_lower_pure_pcode_userop(builder(), uname, args, op.out.size);
  if (res == nullptr) {
    write_varnode_val(op.out, nullptr);
    return false;
  }

  bool emitted_new = false;
  res = simplify_online(res, mark, emitted_new);
  if (llvm::isa<llvm::ConstantInt>(res)) {
    write_varnode_val(op.out, nullptr);
    clear_upper_gpr32();
    return true;
  }

  if (emitted_new) {
    ++tainted_ops_emitted_;
  }
  write_varnode_val(op.out, res);
  clear_upper_gpr32();
  return true;
}

void TaintState::set_eflags_taint(llvm::Value* val) {
  static constexpr std::pair<uint64_t, unsigned> kFlagBits[] = {
      {X86FlagOffsets::kCF, 0}, {X86FlagOffsets::kPF, 2},  {X86FlagOffsets::kAF, 4},
      {X86FlagOffsets::kZF, 6}, {X86FlagOffsets::kSF, 7},  {X86FlagOffsets::kTF, 8},
      {X86FlagOffsets::kIF, 9}, {X86FlagOffsets::kDF, 10}, {X86FlagOffsets::kOF, 11},
  };
  if (val == nullptr) {
    for (const auto& [off, _] : kFlagBits)
      clear_reg_taint(off, 1);
    return;
  }
  llvm::Value* wide = coerce_pcode_int(builder(), val, 64);
  auto* i8_ty = llvm::Type::getInt8Ty(ctx_);
  llvm::Value* one = llvm::ConstantInt::get(i8_ty, 1);
  for (const auto& [off, bit] : kFlagBits) {
    llvm::Value* shifted = (bit == 0) ? wide : builder().CreateLShr(wide, bit);
    llvm::Value* b = builder().CreateAnd(builder().CreateTrunc(shifted, i8_ty), one);
    set_reg_taint(off, 1, b);
  }
}

llvm::Value* TaintState::read_eflags_val(const RegFile& regs, uint32_t bit_width) {
  static constexpr std::pair<uint64_t, unsigned> kFlagBits[] = {
      {X86FlagOffsets::kCF, 0}, {X86FlagOffsets::kPF, 2},  {X86FlagOffsets::kAF, 4},
      {X86FlagOffsets::kZF, 6}, {X86FlagOffsets::kSF, 7},  {X86FlagOffsets::kTF, 8},
      {X86FlagOffsets::kIF, 9}, {X86FlagOffsets::kDF, 10}, {X86FlagOffsets::kOF, 11},
  };
  bool any_tainted = false;
  for (const auto& [off, _] : kFlagBits) {
    if (is_reg_tainted(off, 1)) {
      any_tainted = true;
      break;
    }
  }
  auto* ret_ty = llvm::Type::getIntNTy(ctx_, bit_width);
  if (!any_tainted) {
    return llvm::ConstantInt::get(ret_ty, mask_bits(regs.pack_eflags(), bit_width));
  }
  llvm::Value* acc = llvm::ConstantInt::get(ret_ty, mask_bits(0x2ULL, bit_width));
  for (const auto& [off, bit] : kFlagBits) {
    if (bit >= bit_width) continue;
    uint8_t conc = static_cast<uint8_t>(regs.read_u64(off, 1) & 1ULL);
    llvm::Value* fv = read_reg_val(off, 1, &conc);
    llvm::Value* bit_v =
        fv ? builder().CreateAnd(coerce_pcode_int(builder(), fv, bit_width), llvm::ConstantInt::get(ret_ty, 1ULL))
           : llvm::ConstantInt::get(ret_ty, conc);
    llvm::Value* placed = (bit == 0) ? bit_v : builder().CreateShl(bit_v, bit);
    acc = builder().CreateOr(acc, placed);
  }
  return acc;
}

void TaintState::record_tainted_branch(uint64_t step, VA pc, bool concrete_taken, llvm::Value* cond_val,
                                       const char* reason, VA concrete_target) {
  const std::string rstr = reason ? std::string(reason) : std::string();
  tainted_branches_.push_back(TaintedBranchSite{step, pc, concrete_taken, rstr});
  if (branch_policy_ == BranchPolicy::AssertGuard && cond_val != nullptr && cond_val->getType()->isIntegerTy()) {
    llvm::Value* guard = nullptr;
    if (rstr == "indirect_branch" || rstr == "cpuid_input") {
      llvm::Value* expected = llvm::ConstantInt::get(cond_val->getType(), concrete_target);
      guard = builder().CreateICmpEQ(cond_val, expected);
    } else if (cond_val->getType()->isIntegerTy(1)) {
      guard = concrete_taken ? cond_val : builder().CreateNot(cond_val);
    } else {
      llvm::Value* zero = llvm::ConstantInt::get(cond_val->getType(), 0);
      guard = concrete_taken ? builder().CreateICmpNE(cond_val, zero) : builder().CreateICmpEQ(cond_val, zero);
    }
    ++tainted_ops_emitted_;
    guard_conditions_.push_back(guard);
  }
}

void TaintState::record_tainted_mem_addr(uint64_t step, VA pc, VA concrete_addr, llvm::Value* addr_val,
                                         bool /*is_write*/) {
  ++tainted_mem_addrs_;
  if (mem_policy_ == MemoryTaintPolicy::ConcreteAddrOnly) {
    tainted_branches_.push_back(TaintedBranchSite{step, pc, true, "tainted_mem_addr"});
  }
  if (branch_policy_ == BranchPolicy::AssertGuard && addr_val != nullptr && addr_val->getType()->isIntegerTy()) {
    llvm::Value* expected = llvm::ConstantInt::get(addr_val->getType(), concrete_addr);
    guard_conditions_.push_back(builder().CreateICmpEQ(addr_val, expected));
  }
}

llvm::Value* TaintState::read_capture(const CaptureSpec& cap, const RegFile& regs, const PagedMemory& mem,
                                      PCodeTraceCache::Impl& cache) {
  const uint32_t bytes = cap.bit_width / 8u;
  auto* ret_ty = llvm::Type::getIntNTy(ctx_, cap.bit_width);
  if (bytes == 0 || bytes > 8) {
    return llvm::ConstantInt::get(ret_ty, 0);
  }

  if (cap.kind == CaptureKind::Reg) {
    auto slot = cache.resolve_reg(cap.reg_name);
    if (!slot.has_value()) {
      return llvm::ConstantInt::get(ret_ty, 0);
    }
    if (slot->is_eflags) {
      return read_eflags_val(regs, cap.bit_width);
    }
    uint8_t conc_buf[8]{};
    const uint32_t read_sz = std::min<uint32_t>(bytes, slot->size);
    regs.read_bytes(slot->offset, conc_buf, read_sz);
    if (llvm::Value* sym = read_reg_val(slot->offset, read_sz, conc_buf)) {
      return coerce_pcode_int(builder(), sym, cap.bit_width);
    }
    return llvm::ConstantInt::get(ret_ty, load_le_u64(conc_buf, static_cast<uint8_t>(bytes)));
  }

  const VA va = mask_va(cap.addr, arch_);
  uint8_t conc_buf[8]{};
  mem.read_bytes(va, conc_buf, bytes);
  if (llvm::Value* sym = read_mem_val(va, bytes, conc_buf)) {
    return coerce_pcode_int(builder(), sym, cap.bit_width);
  }
  return llvm::ConstantInt::get(ret_ty, load_le_u64(conc_buf, static_cast<uint8_t>(bytes)));
}

}  // namespace karyo::trace_detail

namespace karyo {

TraceLiftResult TraceLifter::lift_trace(const TraceSnapshot& snap, const TraceLiftOptions& opts) {
  TraceLiftResult res;

  // Validate injects and captures up front before doing any work.
  for (size_t i = 0; i < opts.injects.size(); ++i) {
    const auto& inj = opts.injects[i];
    if (inj.name.empty()) {
      res.error = "InjectSpec[" + std::to_string(i) + "] has empty name";
      return res;
    }
    if (!trace_detail::is_supported_io_bit_width(inj.bit_width)) {
      res.error = "InjectSpec '" + inj.name + "' has unsupported bit_width " + std::to_string(inj.bit_width);
      return res;
    }
    if (inj.kind == InjectKind::Reg) {
      if (inj.reg_name.empty() || !cache_->impl().resolve_reg(inj.reg_name).has_value()) {
        res.error = "InjectSpec '" + inj.name + "' references unknown register '" + inj.reg_name + "'";
        return res;
      }
    }
  }
  for (size_t i = 0; i < opts.captures.size(); ++i) {
    const auto& cap = opts.captures[i];
    if (cap.name.empty()) {
      res.error = "CaptureSpec[" + std::to_string(i) + "] has empty name";
      return res;
    }
    if (!trace_detail::is_supported_io_bit_width(cap.bit_width)) {
      res.error = "CaptureSpec '" + cap.name + "' has unsupported bit_width " + std::to_string(cap.bit_width);
      return res;
    }
    if (cap.kind == CaptureKind::Reg || cap.kind == CaptureKind::RegAtPc) {
      if (cap.reg_name.empty() || !cache_->impl().resolve_reg(cap.reg_name).has_value()) {
        res.error = "CaptureSpec '" + cap.name + "' references unknown register '" + cap.reg_name + "'";
        return res;
      }
    }
  }

  const VA start_pc = trace_detail::mask_va(snap.entry_pc, arch_);

  trace_detail::PagedMemory mem;
  mem.init_from_overlay(snap.memory, arch_);

  trace_detail::RegFile regs;
  regs.load_from_snapshot(snap, cache_->impl());

  const std::string fn_name = opts.function_name.empty() ? std::string("trace_slice") : opts.function_name;
  auto lifted = std::make_unique<LiftedModule>(arch_, fn_name, start_pc);
  llvm::LLVMContext& ctx = lifted->context();
  llvm::Module& mod = lifted->module();

  std::vector<llvm::Type*> param_tys;
  param_tys.reserve(opts.injects.size());
  for (const auto& inj : opts.injects) {
    param_tys.push_back(llvm::Type::getIntNTy(ctx, inj.bit_width));
  }

  llvm::Type* ret_ty = nullptr;
  if (opts.captures.empty()) {
    ret_ty = llvm::Type::getVoidTy(ctx);
  } else if (opts.captures.size() == 1) {
    ret_ty = llvm::Type::getIntNTy(ctx, opts.captures[0].bit_width);
  } else {
    std::vector<llvm::Type*> cap_tys;
    cap_tys.reserve(opts.captures.size());
    for (const auto& cap : opts.captures) {
      cap_tys.push_back(llvm::Type::getIntNTy(ctx, cap.bit_width));
    }
    ret_ty = llvm::StructType::get(ctx, cap_tys);
  }

  auto* fn_ty = llvm::FunctionType::get(ret_ty, param_tys, /*isVarArg=*/false);
  auto* fn = llvm::Function::Create(fn_ty, llvm::Function::ExternalLinkage, fn_name, mod);
  fn->addFnAttr(intrinsics::kAttrEntryFunc);
  for (size_t i = 0; i < opts.injects.size(); ++i) {
    fn->getArg(static_cast<unsigned>(i))->setName(opts.injects[i].name);
  }

  auto* i64_ty = llvm::Type::getInt64Ty(ctx);
  const unsigned va_md_kind = ctx.getMDKindID(intrinsics::kMdVa);
  auto* va_md = llvm::MDNode::get(ctx, {llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, start_pc))});
  fn->setMetadata(va_md_kind, va_md);

  auto* slice_nmd = mod.getOrInsertNamedMetadata(intrinsics::kMdTraceSlice);
  slice_nmd->addOperand(llvm::MDNode::get(ctx, {llvm::MDString::get(ctx, "trace_slice")}));

  auto* entry_bb = llvm::BasicBlock::Create(ctx, "entry", fn);

  trace_detail::TaintState taint(arch_, ctx, mod, fn, opts.branch_policy, opts.mem_policy, opts.max_tainted_ops);
  taint.builder().SetInsertPoint(entry_bb);

  // Seed immediate symbolic injects and register delayed injects & mid-trace captures in hooks.
  trace_detail::StepperHooks hooks;
  bool use_hooks = false;
  for (size_t i = 0; i < opts.injects.size(); ++i) {
    const auto& inj = opts.injects[i];
    llvm::Argument* arg = fn->getArg(static_cast<unsigned>(i));
    if (inj.at_pc.has_value() || inj.at_step > 0) {
      trace_detail::StepperHooks::PendingInject pi;
      pi.spec = &inj;
      pi.sym_arg = arg;
      pi.apply_concrete_always = false;
      hooks.injects.push_back(pi);
      use_hooks = true;
    } else {
      std::string ierr;
      const uint32_t h = trace_detail::apply_inject_now(arch_, inj, arg, /*apply_concrete_always=*/false, regs, mem,
                                                        cache_->impl(), &taint, &ierr);
      if (!ierr.empty()) {
        res.error = std::move(ierr);
        return res;
      }
      hooks.inject_hits += h;
    }
  }
  for (const auto& cap : opts.captures) {
    if (cap.kind == CaptureKind::RegAtPc || cap.kind == CaptureKind::MemAtPc) {
      trace_detail::StepperHooks::PendingCapture pc_cap;
      pc_cap.spec = &cap;
      hooks.captures.push_back(pc_cap);
      use_hooks = true;
    }
  }
  for (const auto& h : opts.pc_hooks) {
    hooks.pc_hooks.push_back(trace_detail::StepperHooks::ActivePcHook{&h, 0});
    use_hooks = true;
  }

  trace_detail::ObserverState obs;
  trace_detail::ObserverState* obs_ptr = nullptr;
  if (opts.collect_builtin_observers || opts.observer.event_mask != 0 || !opts.observer.watch_pcs.empty()) {
    obs.init(arch_, opts.observer, opts.collect_builtin_observers);
    obs_ptr = &obs;
  }

  const VA effective_start_pc =
      (snap.entry_pc != 0)
          ? start_pc
          : trace_detail::mask_va(
                regs.read_u64(cache_->impl().ip_reg_offset, static_cast<uint8_t>(cache_->impl().ip_reg_size)), arch_);
  trace_detail::StepperResult step_res =
      trace_detail::run_trace_stepper(arch_, cache_->impl(), mem, regs, effective_start_pc, opts.stop, obs_ptr, &taint,
                                      use_hooks ? &hooks : nullptr, &snap.cpuid);
  if (!hooks.inject_error.empty()) {
    res.error = std::move(hooks.inject_error);
    return res;
  }
  step_res.stats.inject_hits = hooks.inject_hits;

  if (step_res.stop_reason == "unsupported" || step_res.stop_reason == "taint_budget") {
    if (obs_ptr != nullptr) {
      std::map<std::string, uint64_t> final_regs;
      regs.export_canonical_regs(cache_->impl(), final_regs);
      obs.finalize(step_res.stats.steps_executed, step_res.stats.unique_pcs, step_res.final_pc, step_res.stop_reason,
                   final_regs, step_res.error);
      res.observations = std::move(obs.report);
    }
    res.ok = false;
    res.stop_reason = std::move(step_res.stop_reason);
    res.final_pc = step_res.final_pc;
    res.error = step_res.error.empty() ? "unsupported P-Code operation in trace stepper" : std::move(step_res.error);
    res.tainted_branches = taint.tainted_branches();
    res.stats = step_res.stats;
    res.stats.tainted_ops_emitted = taint.tainted_ops_emitted();
    res.stats.tainted_branches = res.tainted_branches.size();
    res.stats.tainted_mem_addrs = taint.tainted_mem_addrs();
    return res;
  }

  // Materialize concrete outputs and symbolic capture values before emitting any guard branch.
  std::vector<llvm::Value*> cap_vals;
  cap_vals.reserve(opts.captures.size());
  size_t mid_cap_idx = 0;
  for (const auto& cap : opts.captures) {
    auto* cty = llvm::Type::getIntNTy(ctx, cap.bit_width);
    if (cap.kind == CaptureKind::RegAtPc || cap.kind == CaptureKind::MemAtPc) {
      const auto& pc_cap = hooks.captures[mid_cap_idx++];
      res.concrete_outputs[cap.name] = pc_cap.val;
      llvm::Value* sv = pc_cap.sym ? coerce_pcode_int(taint.builder(), pc_cap.sym, cap.bit_width)
                                   : llvm::ConstantInt::get(cty, pc_cap.val);
      cap_vals.push_back(sv);
    } else {
      res.concrete_outputs[cap.name] = trace_detail::read_concrete_capture(cap, arch_, regs, mem, cache_->impl());
      llvm::Value* sym_v = taint.read_capture(cap, regs, mem, cache_->impl());
      cap_vals.push_back(coerce_pcode_int(taint.builder(), sym_v, cap.bit_width));
    }
  }

  // Under AssertGuard, enforce recorded tainted branch predicates before returning.
  if (opts.branch_policy == BranchPolicy::AssertGuard && !taint.guard_conditions().empty()) {
    llvm::Value* combined = taint.guard_conditions()[0];
    for (size_t i = 1; i < taint.guard_conditions().size(); ++i) {
      combined = taint.builder().CreateAnd(combined, taint.guard_conditions()[i]);
    }
    auto* guard_ok = llvm::BasicBlock::Create(ctx, "guard_ok", fn);
    auto* guard_trap = llvm::BasicBlock::Create(ctx, "guard_trap", fn);
    llvm::IRBuilder<> trap_b(guard_trap);
    karyo::emit_trap_intrinsic(trap_b, mod);
    taint.builder().CreateCondBr(combined, guard_ok, guard_trap);
    taint.builder().SetInsertPoint(guard_ok);
  }

  if (cap_vals.empty()) {
    taint.builder().CreateRetVoid();
  } else if (cap_vals.size() == 1) {
    taint.builder().CreateRet(cap_vals[0]);
  } else {
    llvm::Value* agg = llvm::PoisonValue::get(ret_ty);
    for (unsigned i = 0; i < cap_vals.size(); ++i) {
      agg = taint.builder().CreateInsertValue(agg, cap_vals[i], {i});
    }
    taint.builder().CreateRet(agg);
  }

  // Stamp entry VA metadata on untagged instructions so block VA queries always succeed.
  for (llvm::BasicBlock& bb : *fn) {
    for (llvm::Instruction& inst : bb) {
      if (!inst.getMetadata(va_md_kind)) {
        inst.setMetadata(va_md_kind, va_md);
      }
    }
  }

  std::string verify_err;
  if (!lifted->verify(&verify_err)) {
    res.ok = false;
    res.error = "Trace slice LLVM verification failed: " + verify_err;
    return res;
  }

  double opt_ms = 0.0;
  if (opts.optimize_ir) {
    const auto t0 = std::chrono::steady_clock::now();
    lifted->run_passes("instcombine<max-iterations=8;no-verify-fixpoint>,simplifycfg,dce,adce");
    const auto t1 = std::chrono::steady_clock::now();
    opt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  if (obs_ptr != nullptr) {
    std::map<std::string, uint64_t> final_regs;
    regs.export_canonical_regs(cache_->impl(), final_regs);
    obs.finalize(step_res.stats.steps_executed, step_res.stats.unique_pcs, step_res.final_pc, step_res.stop_reason,
                 final_regs, step_res.error);
    res.observations = std::move(obs.report);
  }

  res.ok = true;
  res.stop_reason = std::move(step_res.stop_reason);
  res.final_pc = step_res.final_pc;
  res.module = std::move(lifted);
  res.tainted_branches = taint.tainted_branches();
  res.stats = step_res.stats;
  res.stats.tainted_ops_emitted = taint.tainted_ops_emitted();
  res.stats.tainted_branches = res.tainted_branches.size();
  res.stats.tainted_mem_addrs = taint.tainted_mem_addrs();
  res.stats.opt_ms = opt_ms;
  return res;
}

TraceSliceEvalResult eval_trace_slice(const LiftedModule& mod, const std::vector<uint64_t>& args) {
  TraceSliceEvalResult out;
  const llvm::Module& m = mod.module();
  const llvm::Function* fn = m.getFunction(mod.func_name());
  if (!fn || fn->isDeclaration()) {
    for (const llvm::Function& cand : m) {
      if (!cand.isDeclaration()) {
        fn = &cand;
        break;
      }
    }
  }
  if (!fn || fn->isDeclaration()) {
    out.error = "eval_trace_slice: no defined function found in module";
    return out;
  }
  if (args.size() != fn->arg_size()) {
    out.error = "eval_trace_slice: expected " + std::to_string(fn->arg_size()) + " argument(s), got " +
                std::to_string(args.size());
    return out;
  }

  struct EvalScalar {
    llvm::APInt val;
    bool is_poison = false;
  };
  llvm::DenseMap<const llvm::Value*, EvalScalar> scalar_vals;
  llvm::DenseMap<const llvm::Value*, std::vector<EvalScalar>> struct_vals;

  for (unsigned i = 0; i < fn->arg_size(); ++i) {
    const llvm::Argument* a = fn->getArg(i);
    auto* ity = llvm::dyn_cast<llvm::IntegerType>(a->getType());
    if (!ity) {
      out.error = "eval_trace_slice: non-integer parameter unsupported";
      return out;
    }
    scalar_vals[a] = EvalScalar{llvm::APInt(ity->getBitWidth(), args[i]), false};
  }

  auto get_scalar = [&](const llvm::Value* v) -> std::optional<EvalScalar> {
    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      return EvalScalar{ci->getValue(), false};
    }
    if (llvm::isa<llvm::PoisonValue>(v) || llvm::isa<llvm::UndefValue>(v)) {
      if (const auto* ity = llvm::dyn_cast<llvm::IntegerType>(v->getType())) {
        return EvalScalar{llvm::APInt(ity->getBitWidth(), 0), true};
      }
      return std::nullopt;
    }
    auto it = scalar_vals.find(v);
    if (it != scalar_vals.end()) return it->second;
    return std::nullopt;
  };

  auto get_struct = [&](const llvm::Value* v) -> std::optional<std::vector<EvalScalar>> {
    if (auto sit = struct_vals.find(v); sit != struct_vals.end()) {
      return sit->second;
    }
    const auto* sty = llvm::dyn_cast<llvm::StructType>(v->getType());
    if (!sty) return std::nullopt;
    if (const auto* cs = llvm::dyn_cast<llvm::ConstantStruct>(v)) {
      std::vector<EvalScalar> elems;
      elems.reserve(sty->getNumElements());
      for (unsigned i = 0; i < sty->getNumElements(); ++i) {
        auto e = get_scalar(cs->getOperand(i));
        if (!e) return std::nullopt;
        elems.push_back(std::move(*e));
      }
      return elems;
    }
    if (llvm::isa<llvm::ConstantAggregateZero>(v)) {
      std::vector<EvalScalar> elems;
      elems.reserve(sty->getNumElements());
      for (unsigned i = 0; i < sty->getNumElements(); ++i) {
        const auto* ity = llvm::dyn_cast<llvm::IntegerType>(sty->getElementType(i));
        if (!ity) return std::nullopt;
        elems.push_back(EvalScalar{llvm::APInt(ity->getBitWidth(), 0), false});
      }
      return elems;
    }
    if (llvm::isa<llvm::PoisonValue>(v) || llvm::isa<llvm::UndefValue>(v)) {
      std::vector<EvalScalar> elems;
      elems.reserve(sty->getNumElements());
      for (unsigned i = 0; i < sty->getNumElements(); ++i) {
        const auto* ity = llvm::dyn_cast<llvm::IntegerType>(sty->getElementType(i));
        if (!ity) return std::nullopt;
        elems.push_back(EvalScalar{llvm::APInt(ity->getBitWidth(), 0), true});
      }
      return elems;
    }
    return std::nullopt;
  };

  const llvm::BasicBlock* bb = &fn->getEntryBlock();
  const llvm::BasicBlock* prev_bb = nullptr;
  for (uint32_t hop = 0; hop < 4096 && bb != nullptr; ++hop) {
    // Evaluate all PHINodes in this block simultaneously against `prev_bb` values.
    std::vector<std::pair<const llvm::Value*, EvalScalar>> phi_updates;
    for (const llvm::PHINode& phi : bb->phis()) {
      if (!prev_bb) {
        out.error = "eval_trace_slice: PHI in entry block";
        return out;
      }
      auto v = get_scalar(phi.getIncomingValueForBlock(prev_bb));
      if (!v) {
        out.error = "eval_trace_slice: unresolved PHI incoming value";
        return out;
      }
      phi_updates.emplace_back(&phi, std::move(*v));
    }
    for (auto& [k, v] : phi_updates) {
      scalar_vals[k] = std::move(v);
    }

    const llvm::BasicBlock* next_bb = nullptr;
    for (const llvm::Instruction& I : *bb) {
      if (llvm::isa<llvm::PHINode>(&I)) {
        continue;
      }
      if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
        auto a = get_scalar(bo->getOperand(0));
        auto b = get_scalar(bo->getOperand(1));
        auto* dty = llvm::dyn_cast<llvm::IntegerType>(bo->getType());
        if (!a || !b || !dty) {
          out.error = "eval_trace_slice: unresolved binary operand";
          return out;
        }
        if (a->is_poison || b->is_poison) {
          scalar_vals[&I] = EvalScalar{llvm::APInt(dty->getBitWidth(), 0), true};
          continue;
        }
        auto r = ir::eval_binary_inst(*bo, a->val, b->val, nullptr, /*max_bits=*/512);
        if (!r) {
          scalar_vals[&I] = EvalScalar{llvm::APInt(dty->getBitWidth(), 0), true};
          continue;
        }
        scalar_vals[&I] = EvalScalar{std::move(*r), false};
        continue;
      }
      if (const auto* ci = llvm::dyn_cast<llvm::CastInst>(&I)) {
        auto src = get_scalar(ci->getOperand(0));
        auto* dty = llvm::dyn_cast<llvm::IntegerType>(ci->getType());
        if (!src || !dty) {
          out.error = "eval_trace_slice: unsupported cast";
          return out;
        }
        if (src->is_poison) {
          scalar_vals[&I] = EvalScalar{llvm::APInt(dty->getBitWidth(), 0), true};
          continue;
        }
        auto r = ir::eval_cast_inst(*ci, src->val, dty->getBitWidth(), /*max_bits=*/512);
        if (!r) {
          scalar_vals[&I] = EvalScalar{llvm::APInt(dty->getBitWidth(), 0), true};
          continue;
        }
        scalar_vals[&I] = EvalScalar{std::move(*r), false};
        continue;
      }
      if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(&I)) {
        auto a = get_scalar(ic->getOperand(0));
        auto b = get_scalar(ic->getOperand(1));
        if (!a || !b) {
          out.error = "eval_trace_slice: unresolved icmp operand";
          return out;
        }
        if (a->is_poison || b->is_poison) {
          scalar_vals[&I] = EvalScalar{llvm::APInt(1, 0), true};
          continue;
        }
        scalar_vals[&I] =
            EvalScalar{llvm::APInt(1, ir::eval_icmp_op(ic->getPredicate(), a->val, b->val) ? 1u : 0u), false};
        continue;
      }
      if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I)) {
        auto c = get_scalar(sel->getCondition());
        auto tv = get_scalar(sel->getTrueValue());
        auto fv = get_scalar(sel->getFalseValue());
        auto* dty = llvm::dyn_cast<llvm::IntegerType>(sel->getType());
        if (!c || !tv || !fv || !dty) {
          out.error = "eval_trace_slice: unresolved select operand";
          return out;
        }
        if (c->is_poison) {
          scalar_vals[&I] = EvalScalar{llvm::APInt(dty->getBitWidth(), 0), true};
          continue;
        }
        scalar_vals[&I] = c->val.getBoolValue() ? *tv : *fv;
        continue;
      }
      if (const auto* fr = llvm::dyn_cast<llvm::FreezeInst>(&I)) {
        auto v = get_scalar(fr->getOperand(0));
        if (!v) {
          out.error = "eval_trace_slice: unresolved freeze operand";
          return out;
        }
        scalar_vals[&I] = v->is_poison ? EvalScalar{llvm::APInt(v->val.getBitWidth(), 0), false} : *v;
        continue;
      }
      if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(&I)) {
        if (ii->getIntrinsicID() == llvm::Intrinsic::trap) {
          out.ok = true;
          out.trapped = true;
          return out;
        }
        if (ir::is_overflow_intrinsic(ii)) {
          // Handled when ExtractValueInst reads it.
          continue;
        }
        const unsigned arity = ir::scalar_intrinsic_value_arity(ii);
        auto* dty = llvm::dyn_cast<llvm::IntegerType>(ii->getType());
        if (arity >= 1 && dty != nullptr) {
          auto a = get_scalar(ii->getArgOperand(0));
          std::optional<EvalScalar> b = (arity >= 2) ? get_scalar(ii->getArgOperand(1)) : std::nullopt;
          std::optional<EvalScalar> c = (arity >= 3) ? get_scalar(ii->getArgOperand(2)) : std::nullopt;
          if (!a || (arity >= 2 && !b) || (arity >= 3 && !c)) {
            out.error = "eval_trace_slice: unresolved intrinsic operand";
            return out;
          }
          if (a->is_poison || (arity >= 2 && b->is_poison) || (arity >= 3 && c->is_poison)) {
            scalar_vals[&I] = EvalScalar{llvm::APInt(dty->getBitWidth(), 0), true};
            continue;
          }
          auto r = ir::eval_scalar_intrinsic(*ii, a->val, b ? &b->val : nullptr, c ? &c->val : nullptr);
          if (!r) {
            scalar_vals[&I] = EvalScalar{llvm::APInt(dty->getBitWidth(), 0), true};
            continue;
          }
          scalar_vals[&I] = EvalScalar{std::move(*r), false};
          continue;
        }
        out.error = "eval_trace_slice: unsupported intrinsic call";
        return out;
      }
      if (const auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(&I)) {
        auto* dty = llvm::dyn_cast<llvm::IntegerType>(ev->getType());
        if (const auto* ov_ii = llvm::dyn_cast<llvm::IntrinsicInst>(ev->getAggregateOperand());
            ov_ii && ir::is_overflow_intrinsic(ov_ii)) {
          auto a = get_scalar(ov_ii->getArgOperand(0));
          auto b = get_scalar(ov_ii->getArgOperand(1));
          if (!a || !b || !dty) {
            out.error = "eval_trace_slice: unresolved overflow intrinsic operand";
            return out;
          }
          if (a->is_poison || b->is_poison) {
            scalar_vals[&I] = EvalScalar{llvm::APInt(dty->getBitWidth(), 0), true};
            continue;
          }
          auto r = ir::eval_overflow_extract(*ev, a->val, b->val);
          if (!r) {
            scalar_vals[&I] = EvalScalar{llvm::APInt(dty->getBitWidth(), 0), true};
            continue;
          }
          scalar_vals[&I] = EvalScalar{std::move(*r), false};
          continue;
        }
        if (auto agg = get_struct(ev->getAggregateOperand());
            agg && ev->getNumIndices() == 1 && ev->getIndices()[0] < agg->size()) {
          scalar_vals[&I] = (*agg)[ev->getIndices()[0]];
          continue;
        }
        out.error = "eval_trace_slice: unsupported extractvalue";
        return out;
      }
      if (const auto* iv = llvm::dyn_cast<llvm::InsertValueInst>(&I)) {
        auto* sty = llvm::dyn_cast<llvm::StructType>(iv->getType());
        auto elem = get_scalar(iv->getInsertedValueOperand());
        if (!sty || !elem || iv->getNumIndices() != 1 || iv->getIndices()[0] >= sty->getNumElements()) {
          out.error = "eval_trace_slice: unsupported insertvalue";
          return out;
        }
        auto base = get_struct(iv->getAggregateOperand());
        if (!base) {
          out.error = "eval_trace_slice: unsupported insertvalue aggregate";
          return out;
        }
        (*base)[iv->getIndices()[0]] = std::move(*elem);
        struct_vals[&I] = std::move(*base);
        continue;
      }
      if (const auto* br = llvm::dyn_cast<llvm::BranchInst>(&I)) {
        if (br->isUnconditional()) {
          next_bb = br->getSuccessor(0);
        } else {
          auto c = get_scalar(br->getCondition());
          if (!c) {
            out.error = "eval_trace_slice: unresolved branch condition";
            return out;
          }
          if (c->is_poison) {
            out.error = "eval_trace_slice: branch condition is poison";
            return out;
          }
          next_bb = c->val.getBoolValue() ? br->getSuccessor(0) : br->getSuccessor(1);
        }
        break;
      }
      if (const auto* ret = llvm::dyn_cast<llvm::ReturnInst>(&I)) {
        const llvm::Value* rv = ret->getReturnValue();
        if (rv == nullptr) {
          out.ok = true;
          return out;
        }
        if (llvm::isa<llvm::IntegerType>(rv->getType())) {
          auto v = get_scalar(rv);
          if (!v) {
            out.error = "eval_trace_slice: unresolved return value";
            return out;
          }
          if (v->is_poison) {
            out.error = "eval_trace_slice: return value is poison";
            return out;
          }
          if (v->val.getBitWidth() > 64) {
            out.error = "eval_trace_slice: return integer bitwidth exceeds 64 bits";
            return out;
          }
          out.outputs.push_back(v->val.getZExtValue());
          out.ok = true;
          return out;
        }
        if (auto agg = get_struct(rv)) {
          for (const auto& elem : *agg) {
            if (elem.is_poison) {
              out.error = "eval_trace_slice: return struct element is poison";
              return out;
            }
            if (elem.val.getBitWidth() > 64) {
              out.error = "eval_trace_slice: return struct element exceeds 64 bits";
              return out;
            }
            out.outputs.push_back(elem.val.getZExtValue());
          }
          out.ok = true;
          return out;
        }
        out.error = "eval_trace_slice: unsupported return type";
        return out;
      }
      if (llvm::isa<llvm::UnreachableInst>(&I)) {
        out.ok = true;
        out.trapped = true;
        return out;
      }
      out.error = std::string("eval_trace_slice: unsupported instruction '") + I.getOpcodeName() + "'";
      return out;
    }
    prev_bb = bb;
    bb = next_bb;
  }

  out.error = "eval_trace_slice: exceeded block evaluation hop limit";
  return out;
}

TraceVerifyResult verify_trace_slice_against_oracle(const LiftedModule& mod, ConcreteForkOracle& oracle,
                                                    const std::vector<std::vector<InjectSpec>>& cases,
                                                    const std::vector<CaptureSpec>& captures, const TraceStopSpec& stop,
                                                    const std::vector<std::vector<uint64_t>>& ir_args_per_case) {
  TraceVerifyResult vr;
  if (cases.size() != ir_args_per_case.size()) {
    vr.reason = "cases and ir_args_per_case length mismatch";
    return vr;
  }
  const auto oracle_outs = oracle.eval_batch(cases, captures, stop);
  vr.cases_tested = static_cast<uint32_t>(cases.size());

  for (size_t i = 0; i < cases.size(); ++i) {
    const auto ir_res = eval_trace_slice(mod, ir_args_per_case[i]);
    if (!ir_res.ok) {
      vr.passed = false;
      vr.failing_case = static_cast<uint32_t>(i);
      vr.reason = "IR eval failed: " + ir_res.error;
      vr.expected = oracle_outs[i];
      return vr;
    }
    if (ir_res.trapped) {
      vr.passed = false;
      vr.failing_case = static_cast<uint32_t>(i);
      vr.reason = "IR guard trapped on concrete case " + std::to_string(i);
      vr.expected = oracle_outs[i];
      return vr;
    }
    if (ir_res.outputs.size() != captures.size()) {
      vr.passed = false;
      vr.failing_case = static_cast<uint32_t>(i);
      vr.reason = "IR output count mismatch";
      vr.expected = oracle_outs[i];
      return vr;
    }
    std::map<std::string, uint64_t> actual;
    for (size_t c = 0; c < captures.size(); ++c) {
      actual[captures[c].name] = trace_detail::mask_bits(ir_res.outputs[c], captures[c].bit_width);
    }
    if (actual != oracle_outs[i]) {
      vr.passed = false;
      vr.failing_case = static_cast<uint32_t>(i);
      vr.reason = "output mismatch between lifted trace slice and ConcreteForkOracle on case " + std::to_string(i);
      vr.expected = oracle_outs[i];
      vr.actual = std::move(actual);
      return vr;
    }
  }
  vr.passed = true;
  return vr;
}

}  // namespace karyo
