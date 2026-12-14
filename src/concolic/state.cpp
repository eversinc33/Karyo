#include "state.hpp"

#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Type.h>

#include <algorithm>
#include <cctype>

namespace karyo {

// ============================================================================
// StateExpr, ConcolicStateView & ConcolicOptions
// ============================================================================

std::shared_ptr<StateExpr> StateExpr::make_const(uint64_t val) {
  auto e = std::make_shared<StateExpr>();
  e->kind = StateExprKind::Const;
  e->imm = val;
  return e;
}

std::shared_ptr<StateExpr> StateExpr::make_reg(std::string name) {
  auto e = std::make_shared<StateExpr>();
  e->kind = StateExprKind::Reg;
  e->reg_name = std::move(name);
  return e;
}

std::shared_ptr<StateExpr> StateExpr::make_mem(std::shared_ptr<StateExpr> addr, uint32_t byte_width) {
  auto e = std::make_shared<StateExpr>();
  e->kind = StateExprKind::Mem;
  e->lhs = std::move(addr);
  e->byte_width = byte_width;
  return e;
}

std::shared_ptr<StateExpr> StateExpr::make_bin(StateExprKind kind, std::shared_ptr<StateExpr> a,
                                               std::shared_ptr<StateExpr> b) {
  auto e = std::make_shared<StateExpr>();
  e->kind = kind;
  e->lhs = std::move(a);
  e->rhs = std::move(b);
  return e;
}

std::optional<uint64_t> ConcolicStateView::eval(const StateExpr& expr) const {
  auto mask_width = [](uint64_t v, uint32_t byte_width) -> uint64_t {
    if (byte_width > 0 && byte_width < 8) {
      return v & ((1ULL << (byte_width * 8)) - 1ULL);
    }
    return v;
  };
  const unsigned bits = (expr.byte_width > 0 && expr.byte_width < 8) ? (expr.byte_width * 8u) : 64u;
  switch (expr.kind) {
    case StateExprKind::Const:
      return mask_width(expr.imm, expr.byte_width);
    case StateExprKind::Reg: {
      auto v = read_reg(expr.reg_name);
      if (!v) return std::nullopt;
      return mask_width(*v, expr.byte_width);
    }
    case StateExprKind::Mem: {
      if (!expr.lhs) return std::nullopt;
      auto addr = eval(*expr.lhs);
      if (!addr) return std::nullopt;
      return read_mem(*addr, expr.byte_width);
    }
    default: {
      if (!expr.lhs || !expr.rhs) return std::nullopt;
      auto a = eval(*expr.lhs);
      auto b = eval(*expr.rhs);
      if (!a || !b) return std::nullopt;
      uint64_t lhs_v = mask_width(*a, expr.byte_width);
      uint64_t rhs_v = mask_width(*b, expr.byte_width);
      uint64_t res = 0;
      switch (expr.kind) {
        case StateExprKind::Add:
          res = lhs_v + rhs_v;
          break;
        case StateExprKind::Sub:
          res = lhs_v - rhs_v;
          break;
        case StateExprKind::And:
          res = lhs_v & rhs_v;
          break;
        case StateExprKind::Or:
          res = lhs_v | rhs_v;
          break;
        case StateExprKind::Xor:
          res = lhs_v ^ rhs_v;
          break;
        case StateExprKind::Shl:
          res = (rhs_v >= bits) ? 0ULL : (lhs_v << rhs_v);
          break;
        case StateExprKind::LShr:
          res = (rhs_v >= bits) ? 0ULL : (lhs_v >> rhs_v);
          break;
        default:
          return std::nullopt;
      }
      return mask_width(res, expr.byte_width);
    }
  }
}

void ConcolicOptions::normalize_for_arch(Arch arch) {
  if (arch != Arch::X86) return;
  if (stack_base == kDefaultStackBase64) stack_base = kDefaultStackBase32;
  if (stack_top == kDefaultStackTop64) stack_top = kDefaultStackTop32;
  if (sentinel_va == kDefaultSentinelVa64) sentinel_va = kDefaultSentinelVa32;
  sentinel_va &= 0xFFFFFFFFULL;
  if (teb_base == kDefaultTebBase64) teb_base = kDefaultTebBase32;
}

// ============================================================================
// Shared Concolic Helpers
// ============================================================================

namespace concolic {

std::string to_upper_ascii(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return s;
}

std::string sanitize_ident(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  return out;
}

bool in_va_ranges(VA va, const std::vector<std::pair<VA, VA>>& ranges) {
  for (const auto& [lo, hi] : ranges) {
    if (va >= lo && va < hi) return true;
  }
  return false;
}

llvm::Type* resolve_call_ret_ty(Arch arch, uint32_t ret_bits, llvm::LLVMContext& ctx, llvm::Type* iptr_ty) {
  return (arch == Arch::X86 && ret_bits == 64) ? static_cast<llvm::Type*>(llvm::Type::getInt64Ty(ctx)) : iptr_ty;
}

int x86_cc_reg_arg_count(llvm::CallingConv::ID cc) {
  if (cc == llvm::CallingConv::X86_ThisCall) return 1;
  if (cc == llvm::CallingConv::X86_FastCall) return 2;
  return 0;
}

void map_x86_calling_conv(X86CallingConv eff_cc, llvm::CallingConv::ID auto_fallback_cc, uint32_t& io_stdcall_pop,
                          llvm::CallingConv::ID& out_cc, int& out_reg_arg_count) {
  switch (eff_cc) {
    case X86CallingConv::Cdecl:
      out_cc = llvm::CallingConv::C;
      out_reg_arg_count = 0;
      io_stdcall_pop = 0;
      break;
    case X86CallingConv::StdCall:
      out_cc = llvm::CallingConv::X86_StdCall;
      out_reg_arg_count = 0;
      break;
    case X86CallingConv::ThisCall:
      out_cc = llvm::CallingConv::X86_ThisCall;
      out_reg_arg_count = 1;
      break;
    case X86CallingConv::FastCall:
      out_cc = llvm::CallingConv::X86_FastCall;
      out_reg_arg_count = 2;
      break;
    case X86CallingConv::Auto:
    default:
      out_cc = auto_fallback_cc;
      out_reg_arg_count = x86_cc_reg_arg_count(auto_fallback_cc);
      break;
  }
}

void finalize_x86_calling_conv(X86CallingConv eff_cc, int arity, bool allow_synth_pop, uint32_t& io_stdcall_pop,
                               llvm::CallingConv::ID& io_cc, int x86_reg_arg_count) {
  const int x86_stack_args = std::max(0, arity - x86_reg_arg_count);
  if (io_cc == llvm::CallingConv::X86_StdCall || io_cc == llvm::CallingConv::X86_ThisCall ||
      io_cc == llvm::CallingConv::X86_FastCall) {
    if (allow_synth_pop && io_stdcall_pop == 0 && x86_stack_args > 0) {
      io_stdcall_pop = static_cast<uint32_t>(x86_stack_args) * 4u;
    }
  } else if (eff_cc == X86CallingConv::Auto) {
    if (io_stdcall_pop > 0 && static_cast<uint32_t>(x86_stack_args) * 4u == io_stdcall_pop) {
      io_cc = llvm::CallingConv::X86_StdCall;
    }
  }
}

}  // namespace concolic
}  // namespace karyo
