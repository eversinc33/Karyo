#include "state.hpp"

#include <karyo/coff_symbols.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/win32_abi_db.hpp>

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

void populate_iat_effect_base(const IATImportBinding& binding, Arch arch, CallEffect& out_eff) {
  out_eff.symbol_name = std::string(intrinsics::kSymIatPrefix) + binding.name;
  out_eff.arity = -1;
  out_eff.stdcall_pop_bytes = binding.stdcall_bytes;
  if (arch == Arch::X86 && binding.is_fastcall && out_eff.calling_conv == CallingConv::Auto) {
    out_eff.calling_conv = CallingConv::FastCall;
  }
  if (auto sig = lookup_win32_api(binding.name); sig && !(arch == Arch::X86 && sig->is_x64_only)) {
    apply_win32_api_sig(*sig, arch, out_eff);
  } else {
    if (sig && sig->is_noreturn) {
      out_eff.is_noreturn = true;
    }
    if (arch == Arch::X86) {
      const DemangledCoffSymbol dem = demangle_coff_symbol(binding.name, Arch::X86);
      if (dem.stack_bytes) {
        if (dem.is_fastcall) {
          if (out_eff.calling_conv == CallingConv::Auto) {
            out_eff.calling_conv = CallingConv::FastCall;
          }
          if (*dem.stack_bytes == 0u) {
            out_eff.arity = 0;
          } else if (*dem.stack_bytes == 4u) {
            out_eff.arity = 1;
          }
        } else {
          if (out_eff.calling_conv == CallingConv::Auto) {
            out_eff.calling_conv = CallingConv::StdCall;
          }
          if (*dem.stack_bytes == 0u) {
            out_eff.arity = 0;
          }
        }
      }
    }
  }
  if (auto typed = lookup_win32_api_typed_abi(arch, binding.name)) {
    if (out_eff.param_kinds.empty()) {
      out_eff.param_kinds = typed->param_kinds;
      out_eff.arity = static_cast<int>(typed->param_kinds.size());
    }
    if (!out_eff.ret_kind.has_value()) {
      out_eff.ret_kind = typed->ret_kind;
    }
  }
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

bool is_x86_callee_cleanup_cc(llvm::CallingConv::ID cc) {
  return cc == llvm::CallingConv::X86_StdCall || cc == llvm::CallingConv::X86_ThisCall ||
         cc == llvm::CallingConv::X86_FastCall || cc == llvm::CallingConv::X86_VectorCall;
}

void map_x86_calling_conv(CallingConv eff_cc, llvm::CallingConv::ID auto_fallback_cc, uint32_t& io_stdcall_pop,
                          llvm::CallingConv::ID& out_cc, int& out_reg_arg_count) {
  switch (eff_cc) {
    case CallingConv::Cdecl:
      out_cc = llvm::CallingConv::C;
      out_reg_arg_count = 0;
      io_stdcall_pop = 0;
      break;
    case CallingConv::StdCall:
      out_cc = llvm::CallingConv::X86_StdCall;
      out_reg_arg_count = 0;
      break;
    case CallingConv::ThisCall:
      out_cc = llvm::CallingConv::X86_ThisCall;
      out_reg_arg_count = 1;
      break;
    case CallingConv::FastCall:
      out_cc = llvm::CallingConv::X86_FastCall;
      out_reg_arg_count = 2;
      break;
    case CallingConv::VectorCall:
      out_cc = llvm::CallingConv::X86_VectorCall;
      out_reg_arg_count = 2;
      break;
    case CallingConv::Auto:
    default:
      out_cc = auto_fallback_cc;
      out_reg_arg_count = ir::x86_cc_reg_arg_count(auto_fallback_cc);
      break;
  }
}

bool reconcile_x86_stack_pop_arity(llvm::CallingConv::ID llvm_cc, uint32_t stdcall_pop, int x86_reg_arg_count,
                                   int& io_arity) {
  if (stdcall_pop > 0 && (stdcall_pop % 4u) == 0 && stdcall_pop <= kMaxStdcallPopBytes) {
    const int expected_stack_args = static_cast<int>(stdcall_pop / 4u);
    if (io_arity < 0 || std::max(0, io_arity - x86_reg_arg_count) != expected_stack_args) {
      io_arity = expected_stack_args + x86_reg_arg_count;
    }
    return true;
  }
  if (io_arity < 0 && stdcall_pop == 0 && is_x86_callee_cleanup_cc(llvm_cc)) {
    io_arity = x86_reg_arg_count;
    return true;
  }
  return false;
}

void finalize_x86_calling_conv(CallingConv eff_cc, int arity, bool allow_synth_pop, uint32_t& io_stdcall_pop,
                               llvm::CallingConv::ID& io_cc, int x86_reg_arg_count) {
  const int x86_stack_args = std::max(0, arity - x86_reg_arg_count);
  if (is_x86_callee_cleanup_cc(io_cc)) {
    if (allow_synth_pop && io_stdcall_pop == 0 && x86_stack_args > 0) {
      io_stdcall_pop = static_cast<uint32_t>(x86_stack_args) * 4u;
    }
  } else if (eff_cc == CallingConv::Auto) {
    if (io_stdcall_pop > 0 && static_cast<uint32_t>(x86_stack_args) * 4u == io_stdcall_pop) {
      io_cc = llvm::CallingConv::X86_StdCall;
    }
  }
}

void apply_default_win32_abi_to_explicit_effect(Arch arch, CallEffect& eff) {
  if (eff.symbol_name.empty()) return;
  const bool arity_unspecified = (eff.arity < 0 && eff.param_kinds.empty());
  std::optional<std::string> parsed_iat = parse_karyo_iat_symbol(eff.symbol_name, Arch::X86_64);
  const std::string_view api_name = parsed_iat ? std::string_view(*parsed_iat) : std::string_view(eff.symbol_name);
  if (auto typed = lookup_win32_api_typed_abi(arch, api_name)) {
    if (eff.param_kinds.empty() && (eff.arity < 0 || eff.arity == static_cast<int>(typed->param_kinds.size()))) {
      eff.param_kinds = typed->param_kinds;
      eff.arity = static_cast<int>(typed->param_kinds.size());
    }
    if (!eff.ret_kind.has_value()) {
      eff.ret_kind = typed->ret_kind;
    }
  }
  if (auto sig = lookup_win32_api(api_name)) {
    if (arity_unspecified && sig->is_noreturn) {
      eff.is_noreturn = true;
    }
    if (!(arch == Arch::X86 && sig->is_x64_only)) {
      if (arity_unspecified && sig->has_known_arity()) {
        eff.arity = static_cast<int>(sig->num_args);
      }
      if (sig->is_variadic && eff.calling_conv != CallingConv::VectorCall &&
          (arch != Arch::X86 || eff.calling_conv == CallingConv::Auto || eff.calling_conv == CallingConv::Cdecl)) {
        eff.is_variadic = true;
      }
      if (arch == Arch::X86 && eff.stdcall_pop_bytes == 0) {
        if (sig->is_fastcall) {
          if (eff.calling_conv == CallingConv::Auto) {
            eff.calling_conv = CallingConv::FastCall;
            eff.stdcall_pop_bytes = sig->x86_stdcall_pop_bytes();
          } else if (arity_unspecified && eff.calling_conv == CallingConv::FastCall) {
            eff.stdcall_pop_bytes = sig->x86_stdcall_pop_bytes();
          }
        } else if (!sig->is_stdcall) {
          if (eff.calling_conv == CallingConv::Auto) {
            eff.calling_conv = CallingConv::Cdecl;
            eff.stdcall_pop_bytes = 0;
          }
        } else if (eff.calling_conv == CallingConv::Auto ||
                   (arity_unspecified && eff.calling_conv == CallingConv::StdCall)) {
          eff.stdcall_pop_bytes = sig->x86_stdcall_pop_bytes();
        }
      }
      return;
    }
  }
  if (arch == Arch::X86 && eff.stdcall_pop_bytes == 0) {
    const DemangledCoffSymbol dem = demangle_coff_symbol(api_name, Arch::X86);
    if (dem.stack_bytes) {
      if (dem.is_fastcall) {
        if (eff.calling_conv == CallingConv::Auto || (arity_unspecified && eff.calling_conv == CallingConv::FastCall)) {
          eff.calling_conv = CallingConv::FastCall;
          eff.stdcall_pop_bytes = (*dem.stack_bytes > 8u) ? (*dem.stack_bytes - 8u) : 0u;
          if (arity_unspecified && *dem.stack_bytes == 0u) eff.arity = 0;
          else if (arity_unspecified && *dem.stack_bytes == 4u) eff.arity = 1;
        }
      } else if (eff.calling_conv == CallingConv::Auto ||
                 (arity_unspecified && eff.calling_conv == CallingConv::StdCall)) {
        eff.calling_conv = CallingConv::StdCall;
        eff.stdcall_pop_bytes = *dem.stack_bytes;
        if (arity_unspecified && *dem.stack_bytes == 0u) eff.arity = 0;
      }
    }
  }
}

}  // namespace concolic
}  // namespace karyo
