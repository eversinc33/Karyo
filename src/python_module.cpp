#define PY_SSIZE_T_CLEAN
#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/unordered_set.h>
#include <nanobind/stl/vector.h>

#include <karyo/cobra_mba.hpp>
#include <karyo/concolic_explorer.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_diagnostics.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/project.hpp>
#include <karyo/smt_engine.hpp>
#include <karyo/trace_lifter.hpp>
#include <karyo/ttd.hpp>
#include <karyo/win32_abi_db.hpp>
#include <karyo/win32_env.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace {

// ---------------------------------------------------------------------------
// Small conversion & safety helpers
// ---------------------------------------------------------------------------

nb::str py_str_lossy(const std::string& s) {
  PyObject* p = PyUnicode_DecodeUTF8(s.data(), static_cast<Py_ssize_t>(s.size()), "replace");
  if (!p) throw nb::python_error();
  return nb::steal<nb::str>(p);
}

nb::bytes to_py_bytes(const std::vector<uint8_t>& v) {
  return nb::bytes(reinterpret_cast<const char*>(v.data()), v.size());
}

std::vector<uint8_t> from_py_bytes(nb::handle obj) {
  Py_buffer buf{};
  if (PyObject_GetBuffer(obj.ptr(), &buf, PyBUF_SIMPLE) != 0) throw nb::python_error();
  struct Guard {
    Py_buffer* b;
    ~Guard() { PyBuffer_Release(b); }
  } guard{&buf};
  const auto* ptr = static_cast<const uint8_t*>(buf.buf);
  return std::vector<uint8_t>(ptr, ptr + buf.len);
}

uint64_t py_to_u64_mask(nb::handle obj) {
  unsigned long long v = PyLong_AsUnsignedLongLongMask(obj.ptr());
  if (v == static_cast<unsigned long long>(-1) && PyErr_Occurred()) throw nb::python_error();
  return static_cast<uint64_t>(v);
}

bool py_to_bool(nb::handle obj) {
  int r = PyObject_IsTrue(obj.ptr());
  if (r < 0) throw nb::python_error();
  return r != 0;
}

std::string hex_str(uint64_t v) {
  std::ostringstream oss;
  oss << "0x" << std::hex << v;
  return oss.str();
}

double round_to(double v, double scale) {
  return std::round(v * scale) / scale;
}

karyo::Arch parse_arch(const std::string& a) {
  if (a == "x86" || a == "x86_32" || a == "i386") return karyo::Arch::X86;
  return karyo::Arch::X86_64;
}

karyo::CallingConv parse_calling_conv(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (s.empty() || s == "auto") return karyo::CallingConv::Auto;
  if (s == "cdecl") return karyo::CallingConv::Cdecl;
  if (s == "stdcall") return karyo::CallingConv::StdCall;
  if (s == "thiscall") return karyo::CallingConv::ThisCall;
  if (s == "fastcall") return karyo::CallingConv::FastCall;
  if (s == "vectorcall") return karyo::CallingConv::VectorCall;
  throw nb::value_error(("Unknown calling_conv: " + s).c_str());
}

std::string calling_conv_name(karyo::CallingConv cc) {
  switch (cc) {
    case karyo::CallingConv::Cdecl:
      return "cdecl";
    case karyo::CallingConv::StdCall:
      return "stdcall";
    case karyo::CallingConv::ThisCall:
      return "thiscall";
    case karyo::CallingConv::FastCall:
      return "fastcall";
    case karyo::CallingConv::VectorCall:
      return "vectorcall";
    default:
      return "auto";
  }
}

karyo::AbiValKind parse_abi_val_kind(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (s == "gpr") return karyo::AbiValKind::Gpr;
  if (s == "gpr64") return karyo::AbiValKind::Gpr64;
  if (s == "f32") return karyo::AbiValKind::F32;
  if (s == "f64") return karyo::AbiValKind::F64;
  if (s == "v128") return karyo::AbiValKind::Vec128;
  if (s == "void") return karyo::AbiValKind::Void;
  throw nb::value_error(("Unknown ABI value kind (expected 'gpr'|'gpr64'|'f32'|'f64'|'v128'|'void'): " + s).c_str());
}

std::string abi_val_kind_name(karyo::AbiValKind k) {
  switch (k) {
    case karyo::AbiValKind::Gpr:
      return "gpr";
    case karyo::AbiValKind::Gpr64:
      return "gpr64";
    case karyo::AbiValKind::F32:
      return "f32";
    case karyo::AbiValKind::F64:
      return "f64";
    case karyo::AbiValKind::Vec128:
      return "v128";
    case karyo::AbiValKind::Void:
      return "void";
  }
  return "gpr";
}

std::vector<karyo::AbiValKind> parse_abi_val_kinds_py(nb::handle obj, const char* err_msg) {
  std::vector<karyo::AbiValKind> out;
  for (nb::handle item : nb::iter(obj)) {
    std::string s;
    try {
      s = nb::cast<std::string>(item);
    } catch (const nb::cast_error&) {
      throw nb::type_error(err_msg);
    }
    out.push_back(parse_abi_val_kind(std::move(s)));
  }
  return out;
}

nb::list abi_val_kinds_to_py(const std::vector<karyo::AbiValKind>& kinds) {
  nb::list out;
  for (karyo::AbiValKind k : kinds) {
    out.append(abi_val_kind_name(k));
  }
  return out;
}

nb::dict func_abi_to_dict(const karyo::FuncAbiSpec& abi) {
  nb::dict d;
  d["calling_conv"] = calling_conv_name(abi.calling_conv);
  d["params"] = abi_val_kinds_to_py(abi.params);
  d["ret"] = abi.ret ? nb::cast(abi_val_kind_name(*abi.ret)) : nb::none();
  return d;
}

karyo::FuncAbiSpec parse_func_abi_py(nb::handle obj) {
  if (obj.is_none()) return {};
  if (nb::isinstance<karyo::FuncAbiSpec>(obj)) {
    return nb::cast<karyo::FuncAbiSpec>(obj);
  }
  if (nb::isinstance<nb::dict>(obj)) {
    auto d = nb::borrow<nb::dict>(obj);
    karyo::FuncAbiSpec abi;
    if (d.contains("calling_conv") && !d["calling_conv"].is_none()) {
      abi.calling_conv = parse_calling_conv(nb::cast<std::string>(d["calling_conv"]));
    }
    if (d.contains("params") && !d["params"].is_none()) {
      abi.params = parse_abi_val_kinds_py(d["params"], "FuncAbi.params items must be str");
    }
    if (d.contains("ret") && !d["ret"].is_none()) {
      abi.ret = parse_abi_val_kind(nb::cast<std::string>(d["ret"]));
    }
    return abi;
  }
  throw nb::type_error("Expected FuncAbi, dict, or None");
}

std::string state_expr_kind_name(karyo::StateExprKind k) {
  switch (k) {
    case karyo::StateExprKind::Const:
      return "const";
    case karyo::StateExprKind::Reg:
      return "reg";
    case karyo::StateExprKind::Mem:
      return "mem";
    case karyo::StateExprKind::Add:
      return "add";
    case karyo::StateExprKind::Sub:
      return "sub";
    case karyo::StateExprKind::And:
      return "and";
    case karyo::StateExprKind::Or:
      return "or";
    case karyo::StateExprKind::Xor:
      return "xor";
    case karyo::StateExprKind::Shl:
      return "shl";
    case karyo::StateExprKind::LShr:
      return "lshr";
  }
  return "const";
}

karyo::StateExprKind parse_state_expr_kind(const std::string& k) {
  if (k == "const") return karyo::StateExprKind::Const;
  if (k == "reg") return karyo::StateExprKind::Reg;
  if (k == "mem") return karyo::StateExprKind::Mem;
  if (k == "add") return karyo::StateExprKind::Add;
  if (k == "sub") return karyo::StateExprKind::Sub;
  if (k == "and") return karyo::StateExprKind::And;
  if (k == "or") return karyo::StateExprKind::Or;
  if (k == "xor") return karyo::StateExprKind::Xor;
  if (k == "shl") return karyo::StateExprKind::Shl;
  if (k == "lshr") return karyo::StateExprKind::LShr;
  throw nb::value_error(("Unknown StateExpr kind: " + k).c_str());
}

nb::dict state_expr_to_dict(const karyo::StateExpr& e) {
  nb::dict d;
  d["kind"] = state_expr_kind_name(e.kind);
  d["imm"] = e.imm;
  d["reg_name"] = e.reg_name;
  d["byte_width"] = e.byte_width;
  d["lhs"] = e.lhs ? nb::object(state_expr_to_dict(*e.lhs)) : nb::none();
  d["rhs"] = e.rhs ? nb::object(state_expr_to_dict(*e.rhs)) : nb::none();
  return d;
}

template <typename T>
nb::tuple vec_to_tuple(const std::vector<T>& v) {
  nb::list lst;
  for (const auto& x : v)
    lst.append(nb::cast(x));
  return nb::tuple(lst);
}

nb::tuple vec_str_lossy_to_tuple(const std::vector<std::string>& v) {
  nb::list lst;
  for (const auto& s : v)
    lst.append(py_str_lossy(s));
  return nb::tuple(lst);
}

nb::list vec_str_lossy_to_list(const std::vector<std::string>& v) {
  nb::list lst;
  for (const auto& s : v)
    lst.append(py_str_lossy(s));
  return lst;
}

template <typename T>
T cast_or_type_error(nb::handle obj, const char* what) {
  try {
    return nb::cast<T>(obj);
  } catch (const nb::cast_error&) {
    throw nb::type_error(what);
  }
}

karyo::VA py_to_va(nb::handle obj, const char* what = "Expected integer VA") {
  if (PyBool_Check(obj.ptr())) throw nb::type_error(what);
  return cast_or_type_error<karyo::VA>(obj, what);
}

uint64_t py_to_const_u64_mask(nb::handle obj, const char* what) {
  if (!obj || obj.is_none() || PyBool_Check(obj.ptr()) || !PyLong_Check(obj.ptr())) {
    throw nb::type_error(what);
  }
  return py_to_u64_mask(obj);
}

template <typename T>
std::vector<T> parse_iter_vec(nb::handle obj, const char* what) {
  std::vector<T> out;
  if (!obj || obj.is_none()) return out;
  for (nb::handle item : nb::iter(obj)) {
    out.push_back(cast_or_type_error<T>(item, what));
  }
  return out;
}

std::vector<std::pair<uint64_t, uint64_t>> parse_u64_pair_iter(nb::handle obj, const char* what) {
  std::vector<std::pair<uint64_t, uint64_t>> out;
  if (!obj || obj.is_none()) return out;
  for (nb::handle item : nb::iter(obj)) {
    out.push_back(cast_or_type_error<std::pair<uint64_t, uint64_t>>(item, what));
  }
  return out;
}

std::unordered_set<karyo::VA> parse_va_set(nb::handle obj, const char* what) {
  std::unordered_set<karyo::VA> out;
  if (!obj || obj.is_none()) return out;
  for (nb::handle item : nb::iter(obj)) {
    out.insert(py_to_va(item, what));
  }
  return out;
}

std::map<std::string, uint64_t> parse_reg_map(nb::handle obj) {
  std::map<std::string, uint64_t> out;
  if (!obj || obj.is_none()) return out;
  nb::dict d = nb::cast<nb::dict>(obj);

  std::unordered_set<std::string> explicit_lower;
  explicit_lower.reserve(d.size());
  for (auto [k, v] : d) {
    (void)v;
    std::string key = nb::cast<std::string>(k);
    std::transform(key.begin(), key.end(), key.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    explicit_lower.insert(std::move(key));
  }

  auto is_xmm_base = [](const std::string& low) -> bool {
    if (low.rfind("xmm", 0) != 0) return false;
    const size_t suffix_len = low.size() - 3;
    if (suffix_len < 1 || suffix_len > 2) return false;
    if (suffix_len == 2 && low[3] == '0') return false;
    int idx = 0;
    for (size_t i = 3; i < low.size(); ++i) {
      const char c = low[i];
      if (c < '0' || c > '9') return false;
      idx = idx * 10 + (c - '0');
    }
    return idx >= 0 && idx <= 15;
  };

  nb::int_ zero(0);
  nb::int_ shift64(64);

  for (auto [k, v] : d) {
    std::string name = nb::cast<std::string>(k);
    std::string low = name;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    if (is_xmm_base(low) && PyLong_Check(v.ptr()) && !PyBool_Check(v.ptr())) {
      int non_neg = PyObject_RichCompareBool(v.ptr(), zero.ptr(), Py_GE);
      if (non_neg < 0) throw nb::python_error();
      out[name] = py_to_u64_mask(v);
      if (non_neg == 1 && explicit_lower.count(low + "_hi") == 0) {
        PyObject* hi_raw = PyNumber_Rshift(v.ptr(), shift64.ptr());
        if (!hi_raw) throw nb::python_error();
        nb::object hi_obj = nb::steal<nb::object>(hi_raw);
        uint64_t hi = py_to_u64_mask(hi_obj);
        if (hi != 0) {
          out[low + "_hi"] = hi;
        }
      }
      continue;
    }

    out[std::move(name)] = py_to_u64_mask(v);
  }
  return out;
}

void merge_reg_map_ci(std::map<std::string, uint64_t>& dst, const std::map<std::string, uint64_t>& src) {
  auto to_lower = [](const std::string& s) {
    std::string low = s;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return low;
  };
  for (const auto& [k, v] : src) {
    const std::string k_low = to_lower(k);
    for (auto it = dst.begin(); it != dst.end();) {
      if (to_lower(it->first) == k_low && it->first != k) {
        it = dst.erase(it);
      } else {
        ++it;
      }
    }
    dst[k] = v;
  }
}

karyo::CpuidMap parse_cpuid_map(nb::handle obj, const char* name) {
  karyo::CpuidMap out;
  if (!obj || obj.is_none()) return out;
  if (!nb::isinstance<nb::dict>(obj)) {
    throw nb::type_error(
        (std::string(name) + " must be a dict mapping leaf or (leaf, subleaf) -> (eax, ebx, ecx, edx)").c_str());
  }
  for (auto [k, v] : nb::cast<nb::dict>(obj)) {
    karyo::CpuidKey key;
    if (nb::isinstance<nb::tuple>(k)) {
      nb::tuple kt = nb::cast<nb::tuple>(k);
      if (kt.size() != 2) {
        throw nb::value_error((std::string(name) + " tuple keys must be (leaf, subleaf) pairs").c_str());
      }
      if (PyBool_Check(kt[0].ptr()) || PyBool_Check(kt[1].ptr())) {
        throw nb::type_error((std::string(name) + " keys must be int or (int, int)").c_str());
      }
      key.leaf = cast_or_type_error<uint32_t>(kt[0], "cpuid leaf must be uint32");
      key.subleaf = cast_or_type_error<uint32_t>(kt[1], "cpuid subleaf must be uint32");
    } else {
      if (PyBool_Check(k.ptr())) {
        throw nb::type_error((std::string(name) + " keys must be int or (int, int)").c_str());
      }
      key.leaf = cast_or_type_error<uint32_t>(k, "cpuid leaf must be uint32");
    }
    if (PyUnicode_Check(v.ptr()) || PyBytes_Check(v.ptr()) || PyByteArray_Check(v.ptr()) ||
        !nb::isinstance<nb::sequence>(v)) {
      throw nb::type_error((std::string(name) + " values must be a 4-element uint32 sequence").c_str());
    }
    nb::sequence seq = nb::cast<nb::sequence>(v);
    if (nb::len(seq) != 4) {
      throw nb::value_error((std::string(name) + " values must be (eax, ebx, ecx, edx)").c_str());
    }
    std::array<uint32_t, 4> regs{};
    for (size_t i = 0; i < 4; ++i) {
      nb::object elem = seq[i];
      if (PyBool_Check(elem.ptr())) {
        throw nb::type_error((std::string(name) + " values must be uint32 ints, not bool").c_str());
      }
      regs[i] = cast_or_type_error<uint32_t>(elem, "cpuid values must be uint32");
    }
    out[key] = regs;
  }
  return out;
}

std::vector<uint64_t> parse_u64_mask_vec(nb::handle obj) {
  std::vector<uint64_t> out;
  if (!obj || obj.is_none()) return out;
  for (nb::handle item : nb::iter(obj)) {
    out.push_back(py_to_u64_mask(item));
  }
  return out;
}

karyo::MemPerm parse_mem_perm_string(const std::string& s) {
  if (s.find('\0') != std::string::npos) {
    throw nb::value_error("Invalid memory permission string containing NUL: expected only 'r', 'w', 'x', or '-'");
  }
  karyo::MemPerm perm = karyo::MemPerm::None;
  for (char c : s) {
    if (c == '-') continue;
    karyo::MemPerm flag = karyo::MemPerm::None;
    if (c == 'r' || c == 'R') {
      flag = karyo::MemPerm::Read;
    } else if (c == 'w' || c == 'W') {
      flag = karyo::MemPerm::Write;
    } else if (c == 'x' || c == 'X') {
      flag = karyo::MemPerm::Exec;
    } else {
      throw nb::value_error(
          ("Invalid memory permission string '" + s + "': expected only 'r', 'w', 'x', or '-'").c_str());
    }
    if (karyo::has_perm(perm, flag)) {
      throw nb::value_error(("Duplicate permission flag in memory permission string '" + s + "'").c_str());
    }
    perm = perm | flag;
  }
  return perm;
}

std::vector<karyo::MemProtectRange> parse_protect_ranges(nb::handle obj) {
  std::vector<karyo::MemProtectRange> out;
  if (!obj || obj.is_none()) return out;
  if (PyUnicode_Check(obj.ptr()) || PyBytes_Check(obj.ptr()) || PyByteArray_Check(obj.ptr())) {
    throw nb::type_error("protect_ranges must be a sequence of (va, size, perm) tuples");
  }
  for (nb::handle item : nb::iter(obj)) {
    if (PyUnicode_Check(item.ptr()) || PyBytes_Check(item.ptr()) || PyByteArray_Check(item.ptr()) ||
        !nb::isinstance<nb::sequence>(item)) {
      throw nb::type_error("protect_ranges entries must be (va, size, perm) 3-element sequences");
    }
    nb::sequence seq = nb::cast<nb::sequence>(item);
    if (nb::len(seq) != 3) {
      throw nb::value_error("protect_ranges entries must be (va, size, perm) 3-tuples");
    }
    nb::object va_obj = seq[0];
    nb::object sz_obj = seq[1];
    nb::object perm_obj = seq[2];
    if (PyBool_Check(va_obj.ptr())) {
      throw nb::type_error("protect_ranges va must be uint64 int, not bool");
    }
    if (PyBool_Check(sz_obj.ptr())) {
      throw nb::type_error("protect_ranges size must be uint64 int, not bool");
    }
    if (!PyUnicode_Check(perm_obj.ptr())) {
      throw nb::type_error("protect_ranges perm must be str");
    }
    uint64_t pr_va = cast_or_type_error<uint64_t>(va_obj, "protect_ranges va must be non-negative uint64");
    uint64_t pr_sz = cast_or_type_error<uint64_t>(sz_obj, "protect_ranges size must be non-negative uint64");
    if constexpr (sizeof(size_t) < sizeof(uint64_t)) {
      if (pr_sz > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw nb::value_error("protect_ranges size exceeds size_t maximum");
      }
    }
    std::string pr_perm = nb::cast<std::string>(perm_obj);
    out.push_back(karyo::MemProtectRange{pr_va, static_cast<size_t>(pr_sz), parse_mem_perm_string(pr_perm)});
  }
  return out;
}

std::vector<karyo::BreakpointHitSpec> parse_break_on_pc_hits(nb::handle obj) {
  std::vector<karyo::BreakpointHitSpec> out;
  if (!obj || obj.is_none()) return out;
  if (PyUnicode_Check(obj.ptr()) || PyBytes_Check(obj.ptr()) || PyByteArray_Check(obj.ptr())) {
    throw nb::type_error("break_on_pc_hits must be a sequence of BreakpointHitSpec or (pc, stop_on_hit) pairs");
  }
  for (nb::handle item : nb::iter(obj)) {
    if (nb::isinstance<karyo::BreakpointHitSpec>(item)) {
      out.push_back(nb::cast<karyo::BreakpointHitSpec>(item));
    } else if (nb::isinstance<nb::dict>(item)) {
      auto d = nb::borrow<nb::dict>(item);
      karyo::BreakpointHitSpec spec;
      if (!d.contains("pc")) throw nb::value_error("break_on_pc_hits dict entry requires 'pc'");
      spec.pc = py_to_va(d["pc"], "break_on_pc_hits pc must be int");
      if (d.contains("stop_on_hit") && !d["stop_on_hit"].is_none()) {
        if (PyBool_Check(d["stop_on_hit"].ptr())) {
          throw nb::type_error("break_on_pc_hits stop_on_hit must be int, not bool");
        }
        spec.stop_on_hit =
            cast_or_type_error<uint64_t>(d["stop_on_hit"], "break_on_pc_hits stop_on_hit must be uint64");
      }
      out.push_back(spec);
    } else if (nb::isinstance<nb::sequence>(item) && !PyUnicode_Check(item.ptr()) && !PyBytes_Check(item.ptr())) {
      nb::sequence seq = nb::cast<nb::sequence>(item);
      if (nb::len(seq) != 2) {
        throw nb::value_error("break_on_pc_hits tuple entries must be (pc, stop_on_hit)");
      }
      karyo::BreakpointHitSpec spec;
      spec.pc = py_to_va(seq[0], "break_on_pc_hits pc must be int");
      nb::object hit_obj = seq[1];
      if (PyBool_Check(hit_obj.ptr())) {
        throw nb::type_error("break_on_pc_hits stop_on_hit must be int, not bool");
      }
      spec.stop_on_hit = cast_or_type_error<uint64_t>(hit_obj, "break_on_pc_hits stop_on_hit must be uint64");
      out.push_back(spec);
    } else {
      throw nb::type_error("break_on_pc_hits entries must be BreakpointHitSpec, (pc, stop_on_hit), or dict");
    }
  }
  return out;
}

nb::dict cpuid_map_to_py_dict(const karyo::CpuidMap& cpuid) {
  nb::dict out;
  for (const auto& [k, regs] : cpuid) {
    nb::object py_key = k.subleaf.has_value() ? nb::object(nb::make_tuple(k.leaf, *k.subleaf)) : nb::cast(k.leaf);
    out[py_key] = nb::make_tuple(regs[0], regs[1], regs[2], regs[3]);
  }
  return out;
}

std::map<std::string, std::vector<uint8_t>> parse_virtual_files(nb::handle obj) {
  std::map<std::string, std::vector<uint8_t>> out;
  if (!obj || obj.is_none()) return out;
  if (!nb::isinstance<nb::dict>(obj)) {
    throw nb::type_error("virtual_files must be a dict mapping path (str) -> bytes");
  }
  for (auto [k, v] : nb::cast<nb::dict>(obj)) {
    out[cast_or_type_error<std::string>(k, "virtual_files keys must be str")] = from_py_bytes(v);
  }
  return out;
}

nb::dict virtual_files_to_py_dict(const std::map<std::string, std::vector<uint8_t>>& files) {
  nb::dict d;
  for (const auto& [k, v] : files)
    d[py_str_lossy(k)] = to_py_bytes(v);
  return d;
}

std::map<karyo::VA, std::vector<uint8_t>> parse_mem_overrides(nb::handle obj) {
  std::map<karyo::VA, std::vector<uint8_t>> out;
  if (!obj || obj.is_none()) return out;
  if (!nb::isinstance<nb::dict>(obj)) {
    throw nb::type_error("mem overrides must be a dict mapping VA (int) -> bytes");
  }
  for (auto [k, v] : nb::cast<nb::dict>(obj)) {
    out[py_to_va(k, "mem override keys must be int VA")] = from_py_bytes(v);
  }
  return out;
}

nb::dict mem_overrides_to_py_dict(const std::map<karyo::VA, std::vector<uint8_t>>& mem) {
  nb::dict d;
  for (const auto& [va, bytes] : mem)
    d[nb::cast(va)] = to_py_bytes(bytes);
  return d;
}

std::optional<karyo::Win32EnvConfig> parse_win32_env_opt(nb::handle obj) {
  if (!obj || obj.is_none()) return std::nullopt;
  if (PyBool_Check(obj.ptr())) {
    return (obj.ptr() == Py_True) ? std::optional<karyo::Win32EnvConfig>(karyo::Win32EnvConfig{}) : std::nullopt;
  }
  if (nb::isinstance<karyo::Win32EnvConfig>(obj)) {
    return nb::cast<karyo::Win32EnvConfig>(obj);
  }
  throw nb::type_error("win32_env must be Win32EnvConfig, bool, or None");
}

std::string mem_perm_to_string(karyo::MemPerm perm) {
  std::string out;
  out += karyo::has_perm(perm, karyo::MemPerm::Read) ? 'r' : '-';
  out += karyo::has_perm(perm, karyo::MemPerm::Write) ? 'w' : '-';
  out += karyo::has_perm(perm, karyo::MemPerm::Exec) ? 'x' : '-';
  return out;
}

nb::dict instruction_to_dict(const karyo::InstructionInfo& ii) {
  nb::list ops;
  for (const auto& op : ii.operands) {
    nb::dict od;
    od["type"] = op.type;
    od["size_bits"] = op.size_bits;
    od["access"] = op.access;
    od["reg"] = op.reg;
    od["segment"] = op.segment;
    od["base_reg"] = op.base_reg;
    od["index_reg"] = op.index_reg;
    od["scale"] = op.scale;
    od["disp"] = op.disp;
    od["imm"] = op.imm;
    od["signed_imm"] = op.signed_imm;
    od["is_signed"] = op.is_signed;
    ops.append(std::move(od));
  }
  nb::dict d;
  d["va"] = ii.va;
  d["length"] = ii.length;
  d["bytes"] = to_py_bytes(ii.raw_bytes);
  d["mnemonic"] = ii.mnemonic;
  d["text"] = ii.text;
  d["is_branch"] = ii.is_branch;
  d["is_conditional"] = ii.is_conditional;
  d["is_call"] = ii.is_call;
  d["is_ret"] = ii.is_ret;
  d["is_indirect"] = ii.is_indirect;
  d["direct_target"] = ii.direct_target ? nb::cast(*ii.direct_target) : nb::none();
  d["mem_target"] = ii.mem_target ? nb::cast(*ii.mem_target) : nb::none();
  d["operands"] = std::move(ops);
  return d;
}

const char* volatile_clobber_policy_name(karyo::VolatileClobberPolicy p) {
  return (p == karyo::VolatileClobberPolicy::Zero) ? "zero" : "opaque";
}

karyo::VolatileClobberPolicy parse_volatile_clobber_policy(std::string s) {
  for (char& c : s)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (s == "opaque") return karyo::VolatileClobberPolicy::Opaque;
  if (s == "zero") return karyo::VolatileClobberPolicy::Zero;
  throw nb::value_error("volatile_clobber_policy must be 'opaque' or 'zero'");
}

nb::dict call_effect_to_dict(const karyo::CallEffect& ce) {
  nb::dict d;
  d["symbol_name"] = ce.symbol_name;
  d["arity"] = ce.arity;
  d["stdcall_pop_bytes"] = ce.stdcall_pop_bytes;
  d["calling_conv"] = calling_conv_name(ce.calling_conv);
  d["param_kinds"] = abi_val_kinds_to_py(ce.param_kinds);
  d["ret_kind"] = ce.ret_kind ? nb::cast(abi_val_kind_name(*ce.ret_kind)) : nb::none();
  d["is_noreturn"] = ce.is_noreturn;
  d["is_variadic"] = ce.is_variadic;
  d["clobber_writable_image"] = ce.clobber_writable_image;
  d["clobber_constant_memory"] = ce.clobber_constant_memory;
  d["clobber_ranges"] = ce.clobber_ranges;
  d["preserved_regs"] = ce.preserved_regs;
  d["volatile_clobber_policy"] =
      ce.volatile_clobber_policy ? nb::cast(volatile_clobber_policy_name(*ce.volatile_clobber_policy)) : nb::none();
  return d;
}

karyo::CallEffect parse_call_effect_py(nb::handle obj) {
  if (nb::isinstance<karyo::CallEffect>(obj)) {
    return nb::cast<karyo::CallEffect>(obj);
  }
  if (nb::isinstance<nb::tuple>(obj)) {
    auto tup = nb::borrow<nb::tuple>(obj);
    if (tup.size() < 2) throw nb::value_error("CallEffect tuple shorthand must be (name, arity[, stdcall_pop_bytes])");
    karyo::CallEffect ce;
    ce.symbol_name = cast_or_type_error<std::string>(tup[0], "CallEffect symbol_name must be str");
    ce.arity = cast_or_type_error<int>(tup[1], "CallEffect arity must be int");
    if (tup.size() >= 3)
      ce.stdcall_pop_bytes = cast_or_type_error<uint32_t>(tup[2], "CallEffect stdcall_pop_bytes must be int");
    return ce;
  }
  if (nb::isinstance<nb::dict>(obj)) {
    auto d = nb::borrow<nb::dict>(obj);
    karyo::CallEffect ce;
    if (d.contains("symbol_name") && !d["symbol_name"].is_none())
      ce.symbol_name = cast_or_type_error<std::string>(d["symbol_name"], "CallEffect.symbol_name must be str");
    if (d.contains("arity") && !d["arity"].is_none())
      ce.arity = cast_or_type_error<int>(d["arity"], "CallEffect.arity must be int");
    if (d.contains("stdcall_pop_bytes") && !d["stdcall_pop_bytes"].is_none())
      ce.stdcall_pop_bytes =
          cast_or_type_error<uint32_t>(d["stdcall_pop_bytes"], "CallEffect.stdcall_pop_bytes must be int");
    if (d.contains("calling_conv") && !d["calling_conv"].is_none())
      ce.calling_conv =
          parse_calling_conv(cast_or_type_error<std::string>(d["calling_conv"], "CallEffect.calling_conv must be str"));
    if (d.contains("param_kinds") && !d["param_kinds"].is_none())
      ce.param_kinds = parse_abi_val_kinds_py(d["param_kinds"], "CallEffect.param_kinds items must be str");
    if (d.contains("ret_kind") && !d["ret_kind"].is_none())
      ce.ret_kind =
          parse_abi_val_kind(cast_or_type_error<std::string>(d["ret_kind"], "CallEffect.ret_kind must be str"));
    if (d.contains("is_noreturn") && !d["is_noreturn"].is_none()) ce.is_noreturn = py_to_bool(d["is_noreturn"]);
    if (d.contains("is_variadic") && !d["is_variadic"].is_none()) ce.is_variadic = py_to_bool(d["is_variadic"]);
    if (d.contains("clobber_writable_image") && !d["clobber_writable_image"].is_none())
      ce.clobber_writable_image = py_to_bool(d["clobber_writable_image"]);
    if (d.contains("clobber_constant_memory") && !d["clobber_constant_memory"].is_none())
      ce.clobber_constant_memory = py_to_bool(d["clobber_constant_memory"]);
    if (d.contains("clobber_ranges") && !d["clobber_ranges"].is_none())
      ce.clobber_ranges =
          parse_u64_pair_iter(d["clobber_ranges"], "CallEffect.clobber_ranges items must be (int, int)");
    if (d.contains("preserved_regs") && !d["preserved_regs"].is_none())
      ce.preserved_regs =
          parse_iter_vec<std::string>(d["preserved_regs"], "CallEffect.preserved_regs items must be str");
    if (d.contains("volatile_clobber_policy") && !d["volatile_clobber_policy"].is_none())
      ce.volatile_clobber_policy = parse_volatile_clobber_policy(cast_or_type_error<std::string>(
          d["volatile_clobber_policy"], "CallEffect.volatile_clobber_policy must be str"));
    return ce;
  }
  throw nb::type_error("Expected CallEffect, (symbol_name, arity[, pop]), or dict");
}

karyo::EmulationInputCase parse_input_case_py(nb::handle obj) {
  auto get_field = [&](const char* name) -> nb::object {
    if (nb::isinstance<nb::dict>(obj)) {
      auto d = nb::borrow<nb::dict>(obj);
      return d.contains(name) ? nb::borrow<nb::object>(d[name]) : nb::none();
    }
    return nb::hasattr(obj, name) ? nb::getattr(obj, name) : nb::none();
  };

  karyo::EmulationInputCase ic;
  if (nb::object a_seq = get_field("args"); !a_seq.is_none()) {
    for (nb::handle item : nb::iter(a_seq)) {
      karyo::EmulationArg ea;
      if (nb::isinstance<nb::str>(item)) {
        std::string s = nb::cast<std::string>(item);
        ea.is_buffer = true;
        ea.buffer.assign(s.begin(), s.end());
        ea.buffer.push_back(0);
      } else if (PyBytes_Check(item.ptr()) || PyByteArray_Check(item.ptr()) || PyMemoryView_Check(item.ptr())) {
        ea.is_buffer = true;
        ea.buffer = from_py_bytes(item);
      } else {
        ea.is_buffer = false;
        ea.scalar = py_to_u64_mask(item);
      }
      ic.args.push_back(std::move(ea));
    }
  }
  ic.regs = parse_reg_map(get_field("regs"));
  ic.stack_args = parse_u64_mask_vec(get_field("stack_args"));
  if (nb::object mem_obj = get_field("mem"); !mem_obj.is_none()) {
    for (auto [k, v] : nb::cast<nb::dict>(mem_obj)) {
      ic.mem[nb::cast<karyo::VA>(k)] = from_py_bytes(v);
    }
  }
  if (nb::object cm = get_field("compare_mem"); !cm.is_none()) {
    ic.compare_mem = parse_iter_vec<std::pair<karyo::VA, size_t>>(cm, "compare_mem entries must be (int, int)");
  }
  if (nb::object cr = get_field("compare_regs"); !cr.is_none()) {
    if (nb::isinstance<nb::str>(cr) || nb::isinstance<nb::bytes>(cr)) {
      throw nb::type_error("compare_regs must be a sequence of str");
    }
    ic.compare_regs = parse_iter_vec<std::string>(cr, "compare_regs entries must be strings");
  }
  return ic;
}

// ---------------------------------------------------------------------------
// Callback lifetime & expired-proxy safety (zero C++ -> Python ref cycles)
// ---------------------------------------------------------------------------

struct StateViewBox {
  const karyo::ConcolicStateView* view = nullptr;
};

struct StateViewHandle {
  std::shared_ptr<StateViewBox> box;

  const karyo::ConcolicStateView& require_live() const {
    if (!box || !box->view) {
      throw std::runtime_error("ConcolicStateProxy expired outside callback");
    }
    return *box->view;
  }
};

struct PyPcHookContextBox {
  karyo::PcHookContext* ctx = nullptr;
};

struct PyPcHookContextProxy {
  std::shared_ptr<PyPcHookContextBox> box;

  karyo::PcHookContext& live() const {
    if (!box || !box->ctx) {
      throw std::runtime_error("PcHookContext expired outside callback");
    }
    return *box->ctx;
  }
};

struct PyCallbackSlot {
  nb::object fn;
  explicit PyCallbackSlot(nb::object f) : fn(std::move(f)) {}
  ~PyCallbackSlot() { reset(); }
  void reset() {
    if (!fn.is_valid()) return;
    if (nb::is_alive()) {
      nb::gil_scoped_acquire gil;
      nb::object tmp = std::move(fn);
    } else {
      fn.release();
    }
  }
};

struct PyCallbackSlotGuard {
  std::vector<std::shared_ptr<PyCallbackSlot>> slots;
  ~PyCallbackSlotGuard() {
    for (auto& s : slots) {
      if (s) s->reset();
    }
  }
};

void attach_trace_event_callback(karyo::TraceObserverSpec& obs, nb::handle on_event_obj,
                                 std::vector<std::shared_ptr<PyCallbackSlot>>& slots) {
  if (!on_event_obj || on_event_obj.is_none()) return;
  if (!PyCallable_Check(on_event_obj.ptr())) {
    throw nb::type_error("on_event must be callable");
  }
  auto slot = std::make_shared<PyCallbackSlot>(nb::borrow<nb::object>(on_event_obj));
  slots.push_back(slot);
  obs.on_event = [slot](const karyo::TraceEvent& ev) {
    nb::gil_scoped_acquire gil;
    if (!slot->fn.is_valid()) return;
    try {
      slot->fn(ev);
    } catch (nb::python_error& e) {
      std::string msg = std::string("Python exception in trace on_event callback: ") + e.what();
      throw std::runtime_error(msg);
    }
  };
}

karyo::PcHookSpec make_py_pc_hook_spec(karyo::VA pc, nb::handle fn_obj, bool allow_tainted,
                                       std::vector<std::shared_ptr<PyCallbackSlot>>* slots = nullptr) {
  if (!fn_obj || fn_obj.is_none() || !PyCallable_Check(fn_obj.ptr())) {
    throw nb::type_error("pc_hook callback must be callable");
  }
  auto slot = std::make_shared<PyCallbackSlot>(nb::borrow<nb::object>(fn_obj));
  if (slots != nullptr) slots->push_back(slot);
  std::weak_ptr<PyCallbackSlot> weak_slot = slot;
  karyo::PcHookSpec spec;
  spec.pc = pc;
  spec.allow_tainted_inputs = allow_tainted;
  spec.callback_owner = slot;
  spec.callback = [weak_slot](karyo::PcHookContext& ctx) {
    auto live_slot = weak_slot.lock();
    if (!live_slot) return;
    nb::gil_scoped_acquire gil;
    if (!live_slot->fn.is_valid()) return;
    auto box = std::make_shared<PyPcHookContextBox>();
    box->ctx = &ctx;
    struct ClearBox {
      std::shared_ptr<PyPcHookContextBox> b;
      ~ClearBox() {
        if (b) b->ctx = nullptr;
      }
    } guard{box};
    try {
      live_slot->fn(PyPcHookContextProxy{box});
    } catch (nb::python_error& e) {
      throw std::runtime_error(std::string("Python exception in pc_hook callback: ") + e.what());
    }
  };
  return spec;
}

karyo::PcHookSpec clone_pc_hook_for_py(const karyo::PcHookSpec& src,
                                       std::vector<std::shared_ptr<PyCallbackSlot>>* slots = nullptr) {
  if (!src.callback_owner) return src;
  auto* slot = static_cast<PyCallbackSlot*>(src.callback_owner.get());
  if (slot && slot->fn.is_valid()) {
    return make_py_pc_hook_spec(src.pc, slot->fn, src.allow_tainted_inputs, slots);
  }
  karyo::PcHookSpec cleared = src;
  cleared.callback = nullptr;
  cleared.callback_owner.reset();
  return cleared;
}

std::vector<karyo::PcHookSpec> clone_pc_hooks_for_py(const std::vector<karyo::PcHookSpec>& hooks) {
  std::vector<karyo::PcHookSpec> out;
  out.reserve(hooks.size());
  for (const auto& h : hooks)
    out.push_back(clone_pc_hook_for_py(h));
  return out;
}

int visit_pc_hook_spec(const karyo::PcHookSpec& spec, visitproc visit, void* arg) {
  if (spec.callback_owner) {
    auto* slot = static_cast<PyCallbackSlot*>(spec.callback_owner.get());
    if (slot && slot->fn.is_valid()) {
      Py_VISIT(slot->fn.ptr());
    }
  }
  return 0;
}

void clear_pc_hook_spec(karyo::PcHookSpec& spec) {
  auto owner = std::move(spec.callback_owner);
  spec.callback = nullptr;
  if (owner && owner.use_count() == 1) {
    if (auto* slot = static_cast<PyCallbackSlot*>(owner.get())) slot->reset();
  }
}

int pc_hook_spec_traverse(PyObject* self, visitproc visit, void* arg) {
  Py_VISIT(Py_TYPE(self));
  if (!nb::inst_ready(self)) return 0;
  return visit_pc_hook_spec(*nb::inst_ptr<karyo::PcHookSpec>(self), visit, arg);
}

int pc_hook_spec_clear(PyObject* self) {
  if (!nb::inst_ready(self)) return 0;
  clear_pc_hook_spec(*nb::inst_ptr<karyo::PcHookSpec>(self));
  return 0;
}

template <typename T>
int pc_hook_vec_traverse(PyObject* self, visitproc visit, void* arg) {
  Py_VISIT(Py_TYPE(self));
  if (!nb::inst_ready(self)) return 0;
  for (const auto& h : nb::inst_ptr<T>(self)->pc_hooks) {
    if (int rc = visit_pc_hook_spec(h, visit, arg); rc != 0) return rc;
  }
  return 0;
}

template <typename T>
int pc_hook_vec_clear(PyObject* self) {
  if (!nb::inst_ready(self)) return 0;
  auto hooks = std::move(nb::inst_ptr<T>(self)->pc_hooks);
  for (auto& h : hooks)
    clear_pc_hook_spec(h);
  return 0;
}

int concrete_oracle_traverse(PyObject* self, visitproc visit, void* arg) {
  Py_VISIT(Py_TYPE(self));
  if (!nb::inst_ready(self)) return 0;
  for (const auto& h : nb::inst_ptr<karyo::ConcreteForkOracle>(self)->pc_hooks()) {
    if (int rc = visit_pc_hook_spec(h, visit, arg); rc != 0) return rc;
  }
  return 0;
}

int concrete_oracle_clear(PyObject* self) {
  if (!nb::inst_ready(self)) return 0;
  auto* oracle = nb::inst_ptr<karyo::ConcreteForkOracle>(self);
  std::vector<std::shared_ptr<void>> owners;
  for (const auto& h : oracle->pc_hooks()) {
    if (h.callback_owner) owners.push_back(h.callback_owner);
  }
  oracle->clear_pc_hooks();
  for (auto& o : owners) {
    auto cur = std::move(o);
    if (cur && cur.use_count() == 1) {
      if (auto* slot = static_cast<PyCallbackSlot*>(cur.get())) slot->reset();
    }
  }
  return 0;
}

PyType_Slot pc_hook_spec_gc_slots[] = {
    {Py_tp_traverse, reinterpret_cast<void*>(pc_hook_spec_traverse)},
    {Py_tp_clear, reinterpret_cast<void*>(pc_hook_spec_clear)},
    {0, nullptr},
};

PyType_Slot emu_opts_gc_slots[] = {
    {Py_tp_traverse, reinterpret_cast<void*>(pc_hook_vec_traverse<karyo::EmulationOptions>)},
    {Py_tp_clear, reinterpret_cast<void*>(pc_hook_vec_clear<karyo::EmulationOptions>)},
    {0, nullptr},
};

PyType_Slot trace_lift_opts_gc_slots[] = {
    {Py_tp_traverse, reinterpret_cast<void*>(pc_hook_vec_traverse<karyo::TraceLiftOptions>)},
    {Py_tp_clear, reinterpret_cast<void*>(pc_hook_vec_clear<karyo::TraceLiftOptions>)},
    {0, nullptr},
};

int ttd_record_opts_traverse(PyObject* self, visitproc visit, void* arg) {
  Py_VISIT(Py_TYPE(self));
  if (!nb::inst_ready(self)) return 0;
  for (const auto& h : nb::inst_ptr<karyo::TtdRecordOptions>(self)->emu.pc_hooks) {
    if (int rc = visit_pc_hook_spec(h, visit, arg); rc != 0) return rc;
  }
  return 0;
}

int ttd_record_opts_clear(PyObject* self) {
  if (!nb::inst_ready(self)) return 0;
  auto hooks = std::move(nb::inst_ptr<karyo::TtdRecordOptions>(self)->emu.pc_hooks);
  for (auto& h : hooks)
    clear_pc_hook_spec(h);
  return 0;
}

int ttd_session_traverse(PyObject* self, visitproc visit, void* arg) {
  Py_VISIT(Py_TYPE(self));
  if (!nb::inst_ready(self)) return 0;
  auto* session = nb::inst_ptr<karyo::TtdSession>(self);
  for (const auto& h : session->recorded_pc_hooks()) {
    if (int rc = visit_pc_hook_spec(h, visit, arg); rc != 0) return rc;
  }
  return 0;
}

int ttd_session_clear(PyObject* self) {
  if (!nb::inst_ready(self)) return 0;
  auto* session = nb::inst_ptr<karyo::TtdSession>(self);
  std::vector<std::shared_ptr<void>> owners;
  for (const auto& h : session->recorded_pc_hooks()) {
    if (h.callback_owner) owners.push_back(h.callback_owner);
  }
  session->clear_recorded_pc_hooks();
  for (auto& o : owners) {
    auto cur = std::move(o);
    if (cur && cur.use_count() == 1) {
      if (auto* slot = static_cast<PyCallbackSlot*>(cur.get())) slot->reset();
    }
  }
  return 0;
}

PyType_Slot ttd_session_gc_slots[] = {
    {Py_tp_traverse, reinterpret_cast<void*>(ttd_session_traverse)},
    {Py_tp_clear, reinterpret_cast<void*>(ttd_session_clear)},
    {0, nullptr},
};

PyType_Slot concrete_oracle_gc_slots[] = {
    {Py_tp_traverse, reinterpret_cast<void*>(concrete_oracle_traverse)},
    {Py_tp_clear, reinterpret_cast<void*>(concrete_oracle_clear)},
    {0, nullptr},
};

PyType_Slot ttd_fork_opts_gc_slots[] = {
    {Py_tp_traverse, reinterpret_cast<void*>(pc_hook_vec_traverse<karyo::TtdForkOptions>)},
    {Py_tp_clear, reinterpret_cast<void*>(pc_hook_vec_clear<karyo::TtdForkOptions>)},
    {0, nullptr},
};

PyType_Slot ttd_record_opts_gc_slots[] = {
    {Py_tp_traverse, reinterpret_cast<void*>(ttd_record_opts_traverse)},
    {Py_tp_clear, reinterpret_cast<void*>(ttd_record_opts_clear)},
    {0, nullptr},
};

std::vector<karyo::PcHookSpec> parse_pc_hooks(nb::handle obj,
                                              std::vector<std::shared_ptr<PyCallbackSlot>>* slots = nullptr) {
  std::vector<karyo::PcHookSpec> out;
  if (!obj || obj.is_none()) return out;
  if (nb::isinstance<nb::dict>(obj)) {
    for (auto [k, v] : nb::cast<nb::dict>(obj)) {
      if (PyBool_Check(k.ptr())) throw nb::type_error("pc_hooks keys must be int addresses");
      const karyo::VA pc = cast_or_type_error<karyo::VA>(k, "pc_hooks keys must be int addresses");
      if (nb::isinstance<karyo::PcHookSpec>(v)) {
        karyo::PcHookSpec spec = clone_pc_hook_for_py(nb::cast<const karyo::PcHookSpec&>(v), slots);
        spec.pc = pc;
        out.push_back(std::move(spec));
      } else if (PyCallable_Check(v.ptr())) {
        out.push_back(make_py_pc_hook_spec(pc, v, false, slots));
      } else {
        throw nb::type_error("pc_hooks dict values must be callable or PcHookSpec");
      }
    }
    return out;
  }
  for (nb::handle item : obj) {
    if (!nb::isinstance<karyo::PcHookSpec>(item)) {
      throw nb::type_error("pc_hooks sequence entries must be PcHookSpec");
    }
    out.push_back(clone_pc_hook_for_py(nb::cast<const karyo::PcHookSpec&>(item), slots));
  }
  return out;
}

karyo::ConcolicOptions concolic_options_from_py(nb::handle cfg, std::vector<std::shared_ptr<PyCallbackSlot>>& slots) {
  karyo::ConcolicOptions opts;
  opts.entry_va = nb::cast<karyo::VA>(cfg.attr("entry_va"));
  opts.func_name = nb::cast<std::string>(cfg.attr("func_name"));
  opts.fresh_stack = py_to_bool(cfg.attr("fresh_stack"));
  opts.stack_base = nb::cast<karyo::VA>(cfg.attr("stack_base"));
  opts.stack_top = nb::cast<karyo::VA>(cfg.attr("stack_top"));
  opts.sentinel_va = nb::cast<karyo::VA>(cfg.attr("sentinel_va"));
  opts.teb_base = nb::cast<karyo::VA>(cfg.attr("teb_base"));
  if (nb::object tsc = cfg.attr("concrete_tsc"); !tsc.is_none()) {
    if (PyBool_Check(tsc.ptr())) throw nb::type_error("concrete_tsc must be uint64");
    opts.concrete_tsc = cast_or_type_error<uint64_t>(tsc, "concrete_tsc must be uint64");
  }
  opts.concrete_cpuid = parse_cpuid_map(cfg.attr("concrete_cpuid"), "concrete_cpuid");
  opts.initial_regs = parse_reg_map(cfg.attr("initial_regs"));
  opts.symbolic_regs = parse_iter_vec<std::string>(cfg.attr("symbolic_regs"), "symbolic_regs entries must be str");
  {
    std::string pol = nb::cast<std::string>(cfg.attr("initial_reg_policy"));
    if (pol == "symbolic") {
      opts.symbolic_non_arg_regs = true;
    } else if (pol == "zero") {
      opts.symbolic_non_arg_regs = false;
    } else {
      throw nb::value_error(
          ("ConcolicConfig.initial_reg_policy must be 'symbolic' or 'zero', got '" + pol + "'").c_str());
    }
  }
  opts.num_args = nb::cast<uint32_t>(cfg.attr("num_args"));
  opts.symbolic_caller_stack_args = py_to_bool(cfg.attr("symbolic_caller_stack_args"));
  if (nb::hasattr(cfg, "abi")) {
    nb::object abi_obj = cfg.attr("abi");
    if (!abi_obj.is_none()) {
      opts.abi = parse_func_abi_py(abi_obj);
    }
  }

  // ForkPolicy
  {
    nb::object fp = cfg.attr("fork_policy");
    nb::object on_obj = fp.attr("on");
    if (nb::isinstance<nb::str>(on_obj)) {
      throw nb::value_error("ForkPolicy.on must be a sequence of trigger names, not a bare str");
    }
    for (nb::handle item : on_obj) {
      std::string trig = nb::cast<std::string>(item);
      if (trig == "setcc") {
        opts.fork_policy.enable(karyo::ConcolicOptions::ForkTrigger::Setcc);
      } else if (trig == "two_val_load") {
        opts.fork_policy.enable(karyo::ConcolicOptions::ForkTrigger::TwoValLoad);
      } else {
        throw nb::value_error(
            ("ForkPolicy.on contains unknown trigger '" + trig + "'; expected 'setcc' or 'two_val_load'").c_str());
      }
    }
    opts.fork_policy.ranges = parse_u64_pair_iter(fp.attr("ranges"), "ranges entries must be (int, int)");
  }

  // ConcolicMemorySpec
  nb::object mem = cfg.attr("memory");
  {
    std::string wi = nb::cast<std::string>(mem.attr("writable_image"));
    if (wi == "unknown") {
      opts.memory.writable_image_unknown = true;
    } else if (wi == "file") {
      opts.memory.writable_image_unknown = false;
    } else {
      throw nb::value_error(
          ("ConcolicMemorySpec.writable_image must be 'file' or 'unknown', got '" + wi + "'").c_str());
    }
  }
  opts.memory.symbolic_store_invalidates_writable = py_to_bool(mem.attr("symbolic_store_invalidates_writable"));
  opts.memory.symbolic_store_invalidates_stack = py_to_bool(mem.attr("symbolic_store_invalidates_stack"));
  opts.memory.arenas = parse_iter_vec<karyo::MemoryArenaSpec>(mem.attr("arenas"), "arenas entries must be MemoryArena");

  // ConcolicBudgetSpec
  nb::object bud = cfg.attr("budgets");
  opts.budgets.max_nodes = nb::cast<uint32_t>(bud.attr("max_nodes"));
  opts.budgets.max_nodes_per_va = nb::cast<uint32_t>(bud.attr("max_nodes_per_va"));
  opts.budgets.max_node_revisits = nb::cast<uint32_t>(bud.attr("max_node_revisits"));
  opts.budgets.max_node_splits = nb::cast<uint32_t>(bud.attr("max_node_splits"));
  opts.budgets.max_concrete_loop_iters = nb::cast<uint32_t>(bud.attr("max_concrete_loop_iters"));

  // ConcolicIndirectSpec
  nb::object ind = cfg.attr("indirect");
  opts.indirect.finite_domain = py_to_bool(ind.attr("finite_domain"));
  opts.indirect.image_loads_in_walk = py_to_bool(ind.attr("image_loads_in_walk"));
  opts.indirect.max_rounds = nb::cast<uint32_t>(ind.attr("max_rounds"));
  opts.indirect.use_smt = py_to_bool(ind.attr("use_smt"));
  opts.indirect.smt_timeout_ms = nb::cast<uint32_t>(ind.attr("smt_timeout_ms"));
  opts.indirect.smt_max_blocks = nb::cast<uint32_t>(ind.attr("smt_max_blocks"));
  opts.indirect.max_refine_blocks = nb::cast<uint32_t>(ind.attr("max_refine_blocks"));
  opts.indirect.recover_rsp_on_resume = py_to_bool(ind.attr("recover_rsp_on_resume"));
  opts.indirect.recover_regs = py_to_bool(ind.attr("recover_regs"));
  opts.indirect.refine_fold_luts = py_to_bool(ind.attr("refine_fold_luts"));

  // ConcolicPostOptSpec
  nb::object po = cfg.attr("post_opt");
  {
    std::string lv = nb::cast<std::string>(po.attr("level"));
    if (lv == "full") {
      opts.post_opt.level = karyo::ConcolicOptLevel::Full;
    } else if (lv == "minimal") {
      opts.post_opt.level = karyo::ConcolicOptLevel::Minimal;
    } else if (lv == "regs_only") {
      opts.post_opt.level = karyo::ConcolicOptLevel::RegsOnly;
    } else if (lv == "none") {
      opts.post_opt.level = karyo::ConcolicOptLevel::None;
    } else {
      throw nb::value_error(
          ("ConcolicPostOptSpec.level must be 'full', 'minimal', 'regs_only', or 'none', got '" + lv + "'").c_str());
    }
  }
  opts.post_opt.pipeline = nb::cast<std::string>(po.attr("pipeline"));
  opts.post_opt.run_cobra_mba = py_to_bool(po.attr("run_cobra_mba"));
  opts.post_opt.fold_luts_before_gvn = py_to_bool(po.attr("fold_luts_before_gvn"));
  opts.post_opt.attach_dynamic_arena_accesses = py_to_bool(po.attr("attach_dynamic_arena_accesses"));
  opts.post_opt.keep_site_bundles = py_to_bool(po.attr("keep_site_bundles"));

  // NodeKeySpec
  nb::object nk = cfg.attr("node_key");
  if (nb::object ve = nk.attr("vpc_expr"); !ve.is_none()) {
    opts.node_key.vpc_expr = cast_or_type_error<std::shared_ptr<karyo::StateExpr>>(ve, "vpc_expr must be StateExpr");
  }
  opts.node_key.track_rsp_in_ranges =
      parse_u64_pair_iter(nk.attr("track_rsp_in_ranges"), "track_rsp_in_ranges entries must be (int, int)");
  opts.node_key.track_rsp_always = py_to_bool(nk.attr("track_rsp_always"));
  opts.node_key.hash_call_stack = py_to_bool(nk.attr("hash_call_stack"));
  opts.node_key.key_exprs =
      parse_iter_vec<std::shared_ptr<karyo::StateExpr>>(nk.attr("key_exprs"), "key_exprs entries must be StateExpr");
  opts.node_key.dispatcher_ranges =
      parse_u64_pair_iter(nk.attr("dispatcher_ranges"), "dispatcher_ranges entries must be (int, int)");
  opts.node_key.dispatcher_stack_window = nb::cast<uint64_t>(nk.attr("dispatcher_stack_window"));
  opts.node_key.dispatcher_stack_value_ranges = parse_u64_pair_iter(
      nk.attr("dispatcher_stack_value_ranges"), "dispatcher_stack_value_ranges entries must be (int, int)");
  opts.node_key.hash_regs_in_ranges =
      parse_u64_pair_iter(nk.attr("hash_regs_in_ranges"), "hash_regs_in_ranges entries must be (int, int)");
  if (nb::object ck = nk.attr("custom_key_fn"); !ck.is_none()) {
    if (!PyCallable_Check(ck.ptr())) throw nb::type_error("NodeKeySpec.custom_key_fn must be callable");
    auto slot = std::make_shared<PyCallbackSlot>(std::move(ck));
    slots.push_back(slot);
    opts.node_key.custom_key_fn = [slot](const karyo::ConcolicStateView& view, karyo::VA next_va,
                                         uint64_t default_ctx) -> uint64_t {
      nb::gil_scoped_acquire gil;
      if (!slot->fn.is_valid()) return default_ctx;
      auto vbox = std::make_shared<StateViewBox>(StateViewBox{&view});
      struct InvalidateGuard {
        std::shared_ptr<StateViewBox> b;
        ~InvalidateGuard() { b->view = nullptr; }
      } guard{vbox};
      try {
        nb::object res = slot->fn(StateViewHandle{vbox}, next_va, default_ctx);
        return py_to_u64_mask(res);
      } catch (nb::python_error& e) {
        std::string msg = std::string("Python exception in NodeKeySpec.custom_key_fn: ") + e.what();
        throw std::runtime_error(msg);
      }
    };
  }

  // CallBoundarySpec
  nb::object cb = cfg.attr("call_boundary");
  opts.call_boundary.entry_end_va = py_to_va(cb.attr("entry_end_va"), "entry_end_va must be int");
  opts.call_boundary.internal_ranges =
      parse_u64_pair_iter(cb.attr("internal_ranges"), "internal_ranges entries must be (int, int)");
  opts.call_boundary.external_ranges =
      parse_u64_pair_iter(cb.attr("external_ranges"), "external_ranges entries must be (int, int)");
  opts.call_boundary.auto_inline_max_insns = nb::cast<uint32_t>(cb.attr("auto_inline_max_insns"));
  opts.call_boundary.noop_vas = parse_va_set(cb.attr("noop_vas"), "noop_vas entries must be int");
  opts.call_boundary.noreturn_vas = parse_va_set(cb.attr("noreturn_vas"), "noreturn_vas entries must be int");
  opts.call_boundary.defer_vas = parse_va_set(cb.attr("defer_vas"), "defer_vas entries must be int");
  for (auto [k, v] : nb::cast<nb::dict>(cb.attr("callee_effects"))) {
    opts.call_boundary.callee_effects[py_to_va(k, "callee_effects keys must be int")] = parse_call_effect_py(v);
  }
  for (auto [k, v] : nb::cast<nb::dict>(cb.attr("site_effects"))) {
    opts.call_boundary.site_effects[py_to_va(k, "site_effects keys must be int")] = parse_call_effect_py(v);
  }
  for (auto [k, v] : nb::cast<nb::dict>(cb.attr("force_succ"))) {
    karyo::VA kva = py_to_va(k, "force_succ keys must be int");
    std::vector<karyo::VA> tgts;
    if (PyBool_Check(v.ptr())) {
      throw nb::type_error("force_succ targets must be int or iterable of int, not bool");
    }
    if (nb::isinstance<nb::int_>(v)) {
      tgts.push_back(py_to_va(v, "force_succ target must be int"));
    } else {
      for (nb::handle item : nb::iter(v)) {
        tgts.push_back(py_to_va(item, "force_succ targets must be int"));
      }
    }
    if (!tgts.empty()) opts.call_boundary.force_succ[kva] = std::move(tgts);
  }
  opts.call_boundary.stack_out_param_sync_bytes = nb::cast<uint64_t>(cb.attr("stack_out_param_sync_bytes"));
  opts.call_boundary.auto_noop_security_cookie = py_to_bool(cb.attr("auto_noop_security_cookie"));
  opts.call_boundary.speculative_indirect_tail_calls = py_to_bool(cb.attr("speculative_indirect_tail_calls"));
  {
    nb::object mica = cb.attr("max_inferred_call_arity");
    if (PyBool_Check(mica.ptr()) || !PyLong_Check(mica.ptr())) {
      throw nb::type_error("CallBoundarySpec.max_inferred_call_arity must be an int");
    }
    int overflow = 0;
    const long long val = PyLong_AsLongLongAndOverflow(mica.ptr(), &overflow);
    if (val == -1 && PyErr_Occurred()) throw nb::python_error();
    if (overflow < 0 || (overflow == 0 && val < 0)) {
      throw nb::value_error("CallBoundarySpec.max_inferred_call_arity must be >= 0");
    }
    if (overflow > 0 || static_cast<unsigned long long>(val) > std::numeric_limits<uint32_t>::max()) {
      throw nb::value_error("CallBoundarySpec.max_inferred_call_arity exceeds uint32 range");
    }
    opts.call_boundary.max_inferred_call_arity = static_cast<uint32_t>(val);
  }
  opts.call_boundary.volatile_clobber_policy = parse_volatile_clobber_policy(cast_or_type_error<std::string>(
      cb.attr("volatile_clobber_policy"), "CallBoundarySpec.volatile_clobber_policy must be str"));
  if (nb::object cc = cb.attr("custom_call_fn"); !cc.is_none()) {
    if (!PyCallable_Check(cc.ptr())) throw nb::type_error("CallBoundarySpec.custom_call_fn must be callable");
    auto slot = std::make_shared<PyCallbackSlot>(std::move(cc));
    slots.push_back(slot);
    opts.call_boundary.custom_call_effect_fn = [slot](const karyo::ConcolicStateView& view,
                                                      karyo::VA target_va) -> std::optional<karyo::CallEffect> {
      nb::gil_scoped_acquire gil;
      if (!slot->fn.is_valid()) return std::nullopt;
      auto vbox = std::make_shared<StateViewBox>(StateViewBox{&view});
      struct InvalidateGuard {
        std::shared_ptr<StateViewBox> b;
        ~InvalidateGuard() { b->view = nullptr; }
      } guard{vbox};
      try {
        nb::object res = slot->fn(StateViewHandle{vbox}, target_va);
        if (res.is_none()) return std::nullopt;
        karyo::CallEffect ce = parse_call_effect_py(res);
        if (!ce.symbol_name.empty() || ce.calling_conv != karyo::CallingConv::Auto || ce.stdcall_pop_bytes > 0 ||
            !ce.param_kinds.empty() || ce.ret_kind.has_value() || ce.is_noreturn || ce.clobber_writable_image ||
            ce.clobber_constant_memory || !ce.clobber_ranges.empty() || !ce.preserved_regs.empty() ||
            ce.volatile_clobber_policy.has_value()) {
          return ce;
        }
        return std::nullopt;
      } catch (nb::python_error& e) {
        std::string msg = std::string("Python exception in CallBoundarySpec.custom_call_fn: ") + e.what();
        throw std::runtime_error(msg);
      }
    };
  }
  return opts;
}

// ---------------------------------------------------------------------------
// Move-only report / opaque session holders for nanobind
// ---------------------------------------------------------------------------

struct NativeSession {
  std::shared_ptr<karyo::ConcolicSession> ptr;
};

struct NativeConcolicReport {
  std::shared_ptr<karyo::LiftedModule> module;
  uint32_t nodes_emitted = 0;
  uint32_t unique_nodes = 0;
  uint32_t unique_vstates = 0;
  uint32_t external_calls = 0;
  uint32_t vm_exits = 0;
  uint32_t merge_widens = 0;
  uint32_t fastfails = 0;
  uint32_t split_cap_hits = 0;
  uint32_t revisit_cap_hits = 0;
  uint32_t max_nodes_hits = 0;
  bool vip_symbolized = false;
  karyo::VA first_vip_lost_va = 0;
  karyo::VA first_rsp_lost_va = 0;
  std::vector<karyo::ConcolicNodeInfo> places;
  std::vector<std::pair<uint32_t, uint32_t>> edges;
  std::vector<karyo::ConcolicUnresolvedSite> unresolved_sites;
  std::vector<karyo::JumpIndirectSiteInfo> jump_indirect_sites;
  std::vector<karyo::ConcolicRetSite> ret_sites;
  std::vector<karyo::UnknownApiDiagnostic> unknown_apis;
  std::unordered_map<karyo::VA, std::vector<karyo::VA>> resolved_indirect;
  karyo::ConcolicWalkProfile walk_profile;
  std::vector<std::string> dirty_blocks;
  std::optional<NativeSession> session;

  static NativeConcolicReport from(karyo::ConcolicReport&& rep) {
    NativeConcolicReport out;
    out.module = std::shared_ptr<karyo::LiftedModule>(std::move(rep.module));
    out.nodes_emitted = rep.nodes_emitted;
    out.unique_nodes = rep.unique_nodes;
    out.unique_vstates = rep.unique_vstates;
    out.external_calls = rep.external_calls;
    out.vm_exits = rep.vm_exits;
    out.merge_widens = rep.merge_widens;
    out.fastfails = rep.fastfails;
    out.split_cap_hits = rep.split_cap_hits;
    out.revisit_cap_hits = rep.revisit_cap_hits;
    out.max_nodes_hits = rep.max_nodes_hits;
    out.vip_symbolized = rep.vip_symbolized;
    out.first_vip_lost_va = rep.first_vip_lost_va;
    out.first_rsp_lost_va = rep.first_rsp_lost_va;
    out.places = std::move(rep.places);
    out.edges = std::move(rep.edges);
    out.unresolved_sites = std::move(rep.unresolved_sites);
    out.jump_indirect_sites = std::move(rep.jump_indirect_sites);
    out.ret_sites = std::move(rep.ret_sites);
    out.unknown_apis = std::move(rep.unknown_apis);
    out.resolved_indirect = std::move(rep.resolved_indirect);
    out.walk_profile = std::move(rep.walk_profile);
    out.dirty_blocks = std::move(rep.dirty_blocks);
    if (rep.session) out.session = NativeSession{std::move(rep.session)};
    return out;
  }
};

struct NativeIndirectResolveReport {
  karyo::CFG cfg;
  std::shared_ptr<karyo::LiftedModule> module;
  std::unordered_map<karyo::VA, std::vector<karyo::VA>> resolved_edges;
  std::unordered_map<karyo::VA, karyo::IndirectSiteDiagnostic> diagnostics;
  uint32_t iterations = 0;

  nb::dict diagnostics_dict() const {
    nb::dict out;
    for (const auto& [sva, d] : diagnostics) {
      nb::dict entry;
      entry["insn_va"] = d.insn_va;
      entry["status"] = d.status;
      entry["candidates"] = d.candidates;
      entry["rejected_unmapped"] = d.rejected_unmapped;
      entry["complete"] = d.complete;
      out[nb::cast(sva)] = std::move(entry);
    }
    return out;
  }
};

struct NativeTraceLiftResult {
  bool ok = false;
  std::string error;
  std::string stop_reason;
  karyo::VA final_pc = 0;
  std::shared_ptr<karyo::LiftedModule> module;
  std::map<std::string, uint64_t> concrete_outputs;
  std::vector<karyo::TaintedBranchSite> tainted_branches;
  karyo::TraceLiftStats stats;
  karyo::TraceObservationReport observations;

  static NativeTraceLiftResult from(karyo::TraceLiftResult&& res) {
    NativeTraceLiftResult out;
    out.ok = res.ok;
    out.error = std::move(res.error);
    out.stop_reason = std::move(res.stop_reason);
    out.final_pc = res.final_pc;
    out.module = std::shared_ptr<karyo::LiftedModule>(std::move(res.module));
    out.concrete_outputs = std::move(res.concrete_outputs);
    out.tainted_branches = std::move(res.tainted_branches);
    out.stats = res.stats;
    out.observations = std::move(res.observations);
    return out;
  }
};

}  // namespace

NB_MODULE(_karyo_native, m) {
  m.doc() = "Karyo C++20 native reverse engineering & deobfuscation core";

  nb::register_exception_translator([](const std::exception_ptr& p, void*) {
    try {
      std::rethrow_exception(p);
    } catch (const std::invalid_argument& e) {
      PyErr_SetString(PyExc_RuntimeError, e.what());
    }
  });

  // -------------------------------------------------------------------------
  // Value / Result / IR / Config-leaf types bound directly to C++ structs
  // -------------------------------------------------------------------------

  nb::class_<karyo::DispatcherInfo>(m, "DispatcherInfo")
      .def_prop_ro("block_name", [](const karyo::DispatcherInfo& d) { return py_str_lossy(d.block_name); })
      .def_ro("pred_count", &karyo::DispatcherInfo::pred_count)
      .def_ro("succ_count", &karyo::DispatcherInfo::succ_count)
      .def_ro("resolvable_preds", &karyo::DispatcherInfo::resolvable_preds)
      .def_ro("has_switch", &karyo::DispatcherInfo::has_switch)
      .def_prop_ro("state_phis", [](const karyo::DispatcherInfo& d) { return vec_str_lossy_to_list(d.state_phis); });

  nb::class_<karyo::TriageMetrics>(m, "TriageEntry")
      .def_ro("va", &karyo::TriageMetrics::va)
      .def_prop_ro("name", [](const karyo::TriageMetrics& r) { return py_str_lossy(r.name); })
      .def_ro("block_count", &karyo::TriageMetrics::block_count)
      .def_ro("insn_count", &karyo::TriageMetrics::insn_count)
      .def_ro("edge_count", &karyo::TriageMetrics::edge_count)
      .def_ro("cyclomatic_complexity", &karyo::TriageMetrics::cyclomatic_complexity)
      .def_ro("indirect_branch_count", &karyo::TriageMetrics::indirect_branch_count)
      .def_ro("bitwise_op_count", &karyo::TriageMetrics::bitwise_op_count)
      .def_ro("bitwise_ratio", &karyo::TriageMetrics::bitwise_ratio)
      .def_ro("obfuscation_score", &karyo::TriageMetrics::obfuscation_score)
      .def("to_dict", [](const karyo::TriageMetrics& r) {
        nb::dict d;
        d["va"] = hex_str(r.va);
        d["name"] = py_str_lossy(r.name);
        d["blocks"] = r.block_count;
        d["insns"] = r.insn_count;
        d["edges"] = r.edge_count;
        d["cyclomatic_complexity"] = r.cyclomatic_complexity;
        d["indirect_branches"] = r.indirect_branch_count;
        d["bitwise_ratio"] = round_to(r.bitwise_ratio, 1000.0);
        d["obfuscation_score"] = round_to(r.obfuscation_score, 100.0);
        return d;
      });

  nb::class_<karyo::IRMetrics>(m, "IRMetrics")
      .def(nb::init<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>(), nb::arg("block_count") = 0,
           nb::arg("insn_count") = 0, nb::arg("alloca_count") = 0, nb::arg("load_count") = 0,
           nb::arg("store_count") = 0, nb::arg("intrinsic_count") = 0, nb::arg("indirect_br_count") = 0)
      .def_ro("block_count", &karyo::IRMetrics::block_count)
      .def_ro("insn_count", &karyo::IRMetrics::insn_count)
      .def_ro("alloca_count", &karyo::IRMetrics::alloca_count)
      .def_ro("load_count", &karyo::IRMetrics::load_count)
      .def_ro("store_count", &karyo::IRMetrics::store_count)
      .def_ro("intrinsic_count", &karyo::IRMetrics::intrinsic_count)
      .def_ro("indirect_br_count", &karyo::IRMetrics::indirect_br_count)
      .def("to_dict",
           [](const karyo::IRMetrics& x) {
             nb::dict d;
             d["block_count"] = x.block_count;
             d["insn_count"] = x.insn_count;
             d["alloca_count"] = x.alloca_count;
             d["load_count"] = x.load_count;
             d["store_count"] = x.store_count;
             d["intrinsic_count"] = x.intrinsic_count;
             d["indirect_br_count"] = x.indirect_br_count;
             return d;
           })
      .def_static(
          "from_dict",
          [](const nb::dict& d) {
            return karyo::IRMetrics{
                nb::cast<uint32_t>(d["block_count"]),       nb::cast<uint32_t>(d["insn_count"]),
                nb::cast<uint32_t>(d["alloca_count"]),      nb::cast<uint32_t>(d["load_count"]),
                nb::cast<uint32_t>(d["store_count"]),       nb::cast<uint32_t>(d["intrinsic_count"]),
                nb::cast<uint32_t>(d["indirect_br_count"]),
            };
          },
          nb::arg("d"))
      .def(
          "__eq__",
          [](const karyo::IRMetrics& a, nb::handle other) -> nb::object {
            if (!nb::isinstance<karyo::IRMetrics>(other)) return nb::borrow(Py_NotImplemented);
            const auto& b = nb::cast<const karyo::IRMetrics&>(other);
            return nb::bool_(a.block_count == b.block_count && a.insn_count == b.insn_count &&
                             a.alloca_count == b.alloca_count && a.load_count == b.load_count &&
                             a.store_count == b.store_count && a.intrinsic_count == b.intrinsic_count &&
                             a.indirect_br_count == b.indirect_br_count);
          },
          nb::arg("other").none())
      .def("__hash__", [](const karyo::IRMetrics& a) {
        return nb::hash(nb::make_tuple(a.block_count, a.insn_count, a.alloca_count, a.load_count, a.store_count,
                                       a.intrinsic_count, a.indirect_br_count));
      });

  nb::class_<karyo::PassPluginInfo>(m, "PassPluginInfo")
      .def_prop_ro("path", [](const karyo::PassPluginInfo& info) { return py_str_lossy(info.path); })
      .def_prop_ro("name", [](const karyo::PassPluginInfo& info) { return py_str_lossy(info.name); })
      .def_prop_ro("version", [](const karyo::PassPluginInfo& info) { return py_str_lossy(info.version); })
      .def("to_dict",
           [](const karyo::PassPluginInfo& info) {
             nb::dict d;
             d["path"] = py_str_lossy(info.path);
             d["name"] = py_str_lossy(info.name);
             d["version"] = py_str_lossy(info.version);
             return d;
           })
      .def("__repr__", [](const karyo::PassPluginInfo& info) {
        return py_str_lossy("PassPluginInfo(name='" + info.name + "', version='" + info.version + "', path='" +
                            info.path + "')");
      });

  nb::class_<karyo::ExperimentDiff>(m, "ExperimentDiff")
      .def_ro("from_commit", &karyo::ExperimentDiff::from_commit)
      .def_ro("to_commit", &karyo::ExperimentDiff::to_commit)
      .def_ro("function_va", &karyo::ExperimentDiff::function_va)
      .def_ro("blocks_delta", &karyo::ExperimentDiff::blocks_delta)
      .def_ro("insns_delta", &karyo::ExperimentDiff::insns_delta)
      .def_ro("indirect_br_delta", &karyo::ExperimentDiff::indirect_br_delta)
      .def_ro("insns_ratio", &karyo::ExperimentDiff::insns_ratio);

  nb::class_<karyo::PatchedFunctionRecord>(m, "PatchedFunctionRecord")
      .def_ro("original_va", &karyo::PatchedFunctionRecord::original_va)
      .def_ro("injected_code_va", &karyo::PatchedFunctionRecord::injected_code_va)
      .def_ro("detour_target_va", &karyo::PatchedFunctionRecord::detour_target_va)
      .def_ro("code_size", &karyo::PatchedFunctionRecord::code_size)
      .def_ro("relocations_applied", &karyo::PatchedFunctionRecord::relocations_applied);

  static const auto va_map = [](const auto& map, bool hex) {
    nb::dict d;
    for (const auto& [k, v] : map)
      d[py_str_lossy(k)] = hex ? nb::cast(hex_str(v)) : nb::cast(v);
    return d;
  };
  nb::class_<karyo::PatchReport>(m, "PatchReport")
      .def_prop_ro("output_path", [](const karyo::PatchReport& r) { return py_str_lossy(r.output_path); })
      .def_ro("karyo_section_va", &karyo::PatchReport::karyo_section_va)
      .def_ro("karyo_section_size", &karyo::PatchReport::karyo_section_size)
      .def_ro("base_relocations_added", &karyo::PatchReport::base_relocations_added)
      .def_ro("functions", &karyo::PatchReport::functions)
      .def_prop_ro("import_iat_vas", [](const karyo::PatchReport& r) { return va_map(r.import_iat_vas, false); })
      .def_prop_ro("import_thunk_vas", [](const karyo::PatchReport& r) { return va_map(r.import_thunk_vas, false); })
      .def_ro("raw_patches_applied", &karyo::PatchReport::raw_patches_applied)
      .def_ro("import_rewrites_applied", &karyo::PatchReport::import_rewrites_applied)
      .def("to_dict", [](const karyo::PatchReport& r) {
        nb::list funcs;
        for (const auto& f : r.functions) {
          nb::dict fd;
          fd["original_va"] = hex_str(f.original_va);
          fd["injected_code_va"] = hex_str(f.injected_code_va);
          fd["detour_target_va"] = hex_str(f.detour_target_va);
          fd["code_size"] = f.code_size;
          fd["relocations_applied"] = f.relocations_applied;
          funcs.append(std::move(fd));
        }
        nb::dict d;
        d["output_path"] = py_str_lossy(r.output_path);
        d["karyo_section_va"] = hex_str(r.karyo_section_va);
        d["karyo_section_size"] = r.karyo_section_size;
        d["base_relocations_added"] = r.base_relocations_added;
        d["functions"] = std::move(funcs);
        d["import_iat_vas"] = va_map(r.import_iat_vas, true);
        d["import_thunk_vas"] = va_map(r.import_thunk_vas, true);
        d["raw_patches_applied"] = r.raw_patches_applied;
        d["import_rewrites_applied"] = r.import_rewrites_applied;
        return d;
      });
  nb::class_<karyo::PDataEntry>(m, "PDataEntry")
      .def_ro("start_va", &karyo::PDataEntry::start_va)
      .def_ro("end_va", &karyo::PDataEntry::end_va)
      .def_ro("unwind_va", &karyo::PDataEntry::unwind_va);
  auto bind_mem_event = [&]<typename T>(const char* name) {
    nb::class_<T>(m, name)
        .def_ro("step", &T::step)
        .def_ro("pc", &T::pc)
        .def_ro("addr", &T::addr)
        .def_ro("size", &T::size)
        .def_ro("value", &T::value)
        .def_ro("regs", &T::regs);
  };
  bind_mem_event.template operator()<karyo::MemWriteEvent>("MemWriteEvent");
  bind_mem_event.template operator()<karyo::MemReadEvent>("MemReadEvent");
  nb::class_<karyo::BreakpointHit>(m, "BreakpointHit")
      .def_ro("step", &karyo::BreakpointHit::step)
      .def_ro("pc", &karyo::BreakpointHit::pc)
      .def_ro("regs", &karyo::BreakpointHit::regs);

  nb::class_<karyo::BreakpointHitSpec>(m, "BreakpointHitSpec")
      .def(nb::init<karyo::VA, uint64_t>(), nb::arg("pc") = 0, nb::arg("stop_on_hit") = 1)
      .def_rw("pc", &karyo::BreakpointHitSpec::pc)
      .def_rw("stop_on_hit", &karyo::BreakpointHitSpec::stop_on_hit);

  nb::class_<PyPcHookContextProxy>(m, "PcHookContext")
      .def_prop_ro("arch", [](const PyPcHookContextProxy& p) { return std::string(karyo::arch_name(p.live().arch())); })
      .def_prop_ro("pc", [](const PyPcHookContextProxy& p) { return p.live().pc(); })
      .def_prop_ro("hit_count", [](const PyPcHookContextProxy& p) { return p.live().hit_count(); })
      .def_prop_ro("step", [](const PyPcHookContextProxy& p) { return p.live().step(); })
      .def(
          "read_reg", [](const PyPcHookContextProxy& p, const std::string& name) { return p.live().read_reg(name); },
          nb::arg("name"))
      .def(
          "write_reg",
          [](const PyPcHookContextProxy& p, const std::string& name, uint64_t val) { p.live().write_reg(name, val); },
          nb::arg("name"), nb::arg("value"))
      .def(
          "read_mem",
          [](const PyPcHookContextProxy& p, karyo::VA va, size_t size) {
            return to_py_bytes(p.live().read_mem(va, size));
          },
          nb::arg("va"), nb::arg("size"))
      .def(
          "write_mem",
          [](const PyPcHookContextProxy& p, karyo::VA va, nb::handle data_obj) {
            auto bytes = from_py_bytes(data_obj);
            p.live().write_mem(va, bytes.data(), bytes.size());
          },
          nb::arg("va"), nb::arg("data"))
      .def(
          "set_pc", [](const PyPcHookContextProxy& p, karyo::VA next_pc) { p.live().set_pc(next_pc); },
          nb::arg("next_pc"))
      .def("stop", [](const PyPcHookContextProxy& p) { p.live().stop(); })
      .def(
          "return_from_call",
          [](const PyPcHookContextProxy& p, std::optional<uint64_t> ret_val, uint32_t pop_bytes) {
            p.live().return_from_call(ret_val, pop_bytes);
          },
          nb::arg("ret_val") = std::nullopt, nb::arg("pop_bytes") = 0);

  nb::class_<karyo::PcHookSpec>(m, "PcHookSpec", nb::type_slots(pc_hook_spec_gc_slots), nb::is_weak_referenceable())
      .def(nb::init<>())
      .def_rw("pc", &karyo::PcHookSpec::pc)
      .def_rw("fast_return", &karyo::PcHookSpec::fast_return)
      .def_rw("ret_value", &karyo::PcHookSpec::ret_value)
      .def_rw("pop_bytes", &karyo::PcHookSpec::pop_bytes)
      .def_rw("allow_tainted_inputs", &karyo::PcHookSpec::allow_tainted_inputs)
      .def_static(
          "from_callback",
          [](karyo::VA pc, nb::object cb, bool allow_tainted_inputs) {
            return make_py_pc_hook_spec(pc, cb, allow_tainted_inputs);
          },
          nb::arg("pc"), nb::arg("callback"), nb::arg("allow_tainted_inputs") = false)
      .def_static(
          "return_const",
          [](karyo::VA pc, std::optional<uint64_t> ret_value, uint32_t pop_bytes, bool allow_tainted_inputs) {
            return karyo::PcHookSpec::return_const(pc, ret_value, pop_bytes, allow_tainted_inputs);
          },
          nb::arg("pc"), nb::arg("ret_value") = std::nullopt, nb::arg("pop_bytes") = 0,
          nb::arg("allow_tainted_inputs") = false);

  nb::class_<karyo::Win32EnvConfig>(m, "Win32EnvConfig")
      .def(
          "__init__",
          [](karyo::Win32EnvConfig* self, std::string command_line, std::string module_name, nb::object stdin_bytes,
             std::optional<std::map<std::string, std::string>> env_vars, nb::object virtual_files, bool enable_seh_veh,
             uint32_t max_exceptions, bool record_api_calls, size_t max_api_calls, uint64_t tick_base,
             uint32_t process_id, uint32_t thread_id, bool allow_dynamic_virtual_alloc,
             size_t max_dynamic_alloc_bytes) {
            new (self) karyo::Win32EnvConfig{};
            self->command_line = std::move(command_line);
            self->module_name = std::move(module_name);
            if (!stdin_bytes.is_none()) self->stdin_bytes = from_py_bytes(stdin_bytes);
            if (env_vars) self->env_vars = std::move(*env_vars);
            if (!virtual_files.is_none()) self->virtual_files = parse_virtual_files(virtual_files);
            self->enable_seh_veh = enable_seh_veh;
            self->max_exceptions = max_exceptions;
            self->record_api_calls = record_api_calls;
            self->max_api_calls = max_api_calls;
            self->tick_base = tick_base;
            self->process_id = process_id;
            self->thread_id = thread_id;
            self->allow_dynamic_virtual_alloc = allow_dynamic_virtual_alloc;
            self->max_dynamic_alloc_bytes = max_dynamic_alloc_bytes;
          },
          nb::arg("command_line") = "target.exe", nb::arg("module_name") = "target.exe",
          nb::arg("stdin_bytes") = nb::none(), nb::arg("env_vars") = std::nullopt,
          nb::arg("virtual_files") = nb::none(), nb::arg("enable_seh_veh") = true, nb::arg("max_exceptions") = 64,
          nb::arg("record_api_calls") = true, nb::arg("max_api_calls") = 16384, nb::arg("tick_base") = 100000,
          nb::arg("process_id") = 0x1004, nb::arg("thread_id") = 0x1008, nb::arg("allow_dynamic_virtual_alloc") = true,
          nb::arg("max_dynamic_alloc_bytes") = size_t{64} << 20)
      .def_rw("command_line", &karyo::Win32EnvConfig::command_line)
      .def_rw("module_name", &karyo::Win32EnvConfig::module_name)
      .def_prop_rw(
          "stdin_bytes", [](const karyo::Win32EnvConfig& c) { return to_py_bytes(c.stdin_bytes); },
          [](karyo::Win32EnvConfig& c, nb::handle v) {
            c.stdin_bytes = (!v || v.is_none()) ? std::vector<uint8_t>{} : from_py_bytes(v);
          })
      .def_rw("env_vars", &karyo::Win32EnvConfig::env_vars)
      .def_prop_rw(
          "virtual_files", [](const karyo::Win32EnvConfig& c) { return virtual_files_to_py_dict(c.virtual_files); },
          [](karyo::Win32EnvConfig& c, nb::handle v) { c.virtual_files = parse_virtual_files(v); })
      .def_rw("enable_seh_veh", &karyo::Win32EnvConfig::enable_seh_veh)
      .def_rw("max_exceptions", &karyo::Win32EnvConfig::max_exceptions)
      .def_rw("record_api_calls", &karyo::Win32EnvConfig::record_api_calls)
      .def_rw("max_api_calls", &karyo::Win32EnvConfig::max_api_calls)
      .def_rw("tick_base", &karyo::Win32EnvConfig::tick_base)
      .def_rw("process_id", &karyo::Win32EnvConfig::process_id)
      .def_rw("thread_id", &karyo::Win32EnvConfig::thread_id)
      .def_rw("allow_dynamic_virtual_alloc", &karyo::Win32EnvConfig::allow_dynamic_virtual_alloc)
      .def_rw("max_dynamic_alloc_bytes", &karyo::Win32EnvConfig::max_dynamic_alloc_bytes);

  nb::class_<karyo::Win32CallEvent>(m, "Win32CallEvent")
      .def_ro("step", &karyo::Win32CallEvent::step)
      .def_ro("call_site_va", &karyo::Win32CallEvent::call_site_va)
      .def_ro("api_va", &karyo::Win32CallEvent::api_va)
      .def_prop_ro("dll", [](const karyo::Win32CallEvent& e) { return py_str_lossy(e.dll); })
      .def_prop_ro("name", [](const karyo::Win32CallEvent& e) { return py_str_lossy(e.name); })
      .def_ro("args", &karyo::Win32CallEvent::args)
      .def_ro("ret_val", &karyo::Win32CallEvent::ret_val)
      .def_ro("handled", &karyo::Win32CallEvent::handled);

  nb::class_<karyo::Win32ExceptionEvent>(m, "Win32ExceptionEvent")
      .def_ro("step", &karyo::Win32ExceptionEvent::step)
      .def_ro("code", &karyo::Win32ExceptionEvent::code)
      .def_ro("exception_address", &karyo::Win32ExceptionEvent::exception_address)
      .def_ro("fault_address", &karyo::Win32ExceptionEvent::fault_address)
      .def_ro("access_type", &karyo::Win32ExceptionEvent::access_type)
      .def_ro("handler_va", &karyo::Win32ExceptionEvent::handler_va)
      .def_ro("handled", &karyo::Win32ExceptionEvent::handled)
      .def_ro("kind", &karyo::Win32ExceptionEvent::kind);

  nb::class_<karyo::Win32DynamicRegion>(m, "Win32DynamicRegion")
      .def_ro("va", &karyo::Win32DynamicRegion::va)
      .def_ro("size", &karyo::Win32DynamicRegion::size)
      .def_prop_ro("perm", [](const karyo::Win32DynamicRegion& r) { return mem_perm_to_string(r.perm); })
      .def_ro("is_guard", &karyo::Win32DynamicRegion::is_guard);

  nb::class_<karyo::EmulationOptions>(m, "EmulationOptions", nb::type_slots(emu_opts_gc_slots),
                                      nb::is_weak_referenceable())
      .def(nb::init<>())
      .def_prop_rw(
          "initial_regs", [](const karyo::EmulationOptions& o) { return o.initial_regs; },
          [](karyo::EmulationOptions& o, nb::handle v) { o.initial_regs = parse_reg_map(v); })
      .def_rw("stack_args", &karyo::EmulationOptions::stack_args)
      .def_rw("stop_va", &karyo::EmulationOptions::stop_va)
      .def_rw("max_insns", &karyo::EmulationOptions::max_insns)
      .def_rw("record_trace", &karyo::EmulationOptions::record_trace)
      .def_rw("count_insns", &karyo::EmulationOptions::count_insns)
      .def_rw("fast_forward", &karyo::EmulationOptions::fast_forward)
      .def_rw("stub_iat", &karyo::EmulationOptions::stub_iat)
      .def_rw("snapshot_ranges", &karyo::EmulationOptions::snapshot_ranges)
      .def_rw("map_teb_peb", &karyo::EmulationOptions::map_teb_peb)
      .def_rw("stack_base_override", &karyo::EmulationOptions::stack_base_override)
      .def_rw("stack_size", &karyo::EmulationOptions::stack_size)
      .def_rw("watch_write_ranges", &karyo::EmulationOptions::watch_write_ranges)
      .def_rw("max_write_events", &karyo::EmulationOptions::max_write_events)
      .def_rw("watch_read_ranges", &karyo::EmulationOptions::watch_read_ranges)
      .def_rw("max_read_events", &karyo::EmulationOptions::max_read_events)
      .def_rw("stop_after_indirect_jumps", &karyo::EmulationOptions::stop_after_indirect_jumps)
      .def_rw("break_on_pcs", &karyo::EmulationOptions::break_on_pcs)
      .def_rw("break_on_pc_hits", &karyo::EmulationOptions::break_on_pc_hits)
      .def_rw("watch_pcs", &karyo::EmulationOptions::watch_pcs)
      .def_rw("max_bp_hits", &karyo::EmulationOptions::max_bp_hits)
      .def_rw("capture_write_regs", &karyo::EmulationOptions::capture_write_regs)
      .def_rw("capture_read_regs", &karyo::EmulationOptions::capture_read_regs)
      .def_prop_rw(
          "cpuid", [](const karyo::EmulationOptions& o) { return cpuid_map_to_py_dict(o.cpuid); },
          [](karyo::EmulationOptions& o, nb::handle v) { o.cpuid = parse_cpuid_map(v, "cpuid"); })
      .def_prop_rw(
          "protect_ranges",
          [](const karyo::EmulationOptions& o) {
            nb::list out;
            for (const auto& pr : o.protect_ranges) {
              out.append(nb::make_tuple(pr.va, pr.size, mem_perm_to_string(pr.perm)));
            }
            return out;
          },
          [](karyo::EmulationOptions& o, nb::handle v) { o.protect_ranges = parse_protect_ranges(v); })
      .def_prop_rw(
          "pc_hooks", [](const karyo::EmulationOptions& o) { return clone_pc_hooks_for_py(o.pc_hooks); },
          [](karyo::EmulationOptions& o, nb::handle v) { o.pc_hooks = parse_pc_hooks(v); })
      .def_prop_rw(
          "win32_env",
          [](const karyo::EmulationOptions& o) -> std::optional<karyo::Win32EnvConfig> { return o.win32_env; },
          [](karyo::EmulationOptions& o, nb::handle v) { o.win32_env = parse_win32_env_opt(v); });

  nb::class_<karyo::EmulationResult>(m, "EmulationResult")
      .def_ro("halted_cleanly", &karyo::EmulationResult::halted_cleanly)
      .def_ro("hit_insn_limit", &karyo::EmulationResult::hit_insn_limit)
      .def_ro("halted_at_noreturn", &karyo::EmulationResult::halted_at_noreturn)
      .def_ro("insns_executed", &karyo::EmulationResult::insns_executed)
      .def_ro("final_pc", &karyo::EmulationResult::final_pc)
      .def_ro("final_regs", &karyo::EmulationResult::final_regs)
      .def_ro("executed_pcs", &karyo::EmulationResult::executed_pcs)
      .def_ro("trace_truncated", &karyo::EmulationResult::trace_truncated)
      .def_ro("observed_indirect_edges", &karyo::EmulationResult::observed_indirect_edges)
      .def_prop_ro("snapshots",
                   [](const karyo::EmulationResult& r) {
                     nb::dict d;
                     for (const auto& [va, bytes] : r.snapshots)
                       d[nb::cast(va)] = to_py_bytes(bytes);
                     return d;
                   })
      .def_ro("mem_writes", &karyo::EmulationResult::mem_writes)
      .def_ro("mem_reads", &karyo::EmulationResult::mem_reads)
      .def_ro("bp_hits", &karyo::EmulationResult::bp_hits)
      .def_ro("api_calls", &karyo::EmulationResult::api_calls)
      .def_ro("exceptions", &karyo::EmulationResult::exceptions)
      .def_ro("dynamic_regions", &karyo::EmulationResult::dynamic_regions)
      .def_prop_ro("stdout_bytes", [](const karyo::EmulationResult& r) { return to_py_bytes(r.stdout_bytes); })
      .def_prop_ro("stderr_bytes", [](const karyo::EmulationResult& r) { return to_py_bytes(r.stderr_bytes); })
      .def_ro("exit_code", &karyo::EmulationResult::exit_code)
      .def_ro("error", &karyo::EmulationResult::error)
      .def(
          "apply_snapshots",
          [](const karyo::EmulationResult& r, nb::object overlay, bool is_const, const std::string& label) {
            nb::object target = nb::hasattr(overlay, "_handle") ? overlay.attr("_handle") : overlay;
            auto& ov = nb::cast<karyo::OverlayMap&>(target);
            r.apply_snapshots_to_overlay(
                ov, is_const ? karyo::MemoryMutability::Constant : karyo::MemoryMutability::Mutable, label);
          },
          nb::arg("overlay"), nb::arg("const") = true, nb::arg("label") = "emu_snap");

  nb::class_<karyo::VectorDiffResult>(m, "VectorDiffResult")
      .def_ro("index", &karyo::VectorDiffResult::index)
      .def_ro("status", &karyo::VectorDiffResult::status)
      .def_ro("expected_ret", &karyo::VectorDiffResult::expected_ret)
      .def_ro("actual_ret", &karyo::VectorDiffResult::actual_ret)
      .def_ro("orig_halted", &karyo::VectorDiffResult::orig_halted)
      .def_ro("patched_halted", &karyo::VectorDiffResult::patched_halted)
      .def_ro("orig_insns", &karyo::VectorDiffResult::orig_insns)
      .def_ro("patched_insns", &karyo::VectorDiffResult::patched_insns)
      .def_ro("reason", &karyo::VectorDiffResult::reason)
      .def("to_dict", [](const karyo::VectorDiffResult& v) {
        nb::dict d;
        d["index"] = v.index;
        d["status"] = v.status;
        d["expected_ret"] = hex_str(v.expected_ret);
        d["actual_ret"] = hex_str(v.actual_ret);
        d["orig_halted"] = v.orig_halted;
        d["patched_halted"] = v.patched_halted;
        d["orig_insns"] = v.orig_insns;
        d["patched_insns"] = v.patched_insns;
        d["reason"] = v.reason;
        return d;
      });

  nb::class_<karyo::DifferentialTestResult>(m, "DifferentialTestResult")
      .def_ro("passed", &karyo::DifferentialTestResult::passed)
      .def_ro("vectors_tested", &karyo::DifferentialTestResult::vectors_tested)
      .def_ro("total_insns_a", &karyo::DifferentialTestResult::total_insns_a)
      .def_ro("total_insns_b", &karyo::DifferentialTestResult::total_insns_b)
      .def_ro("failing_input", &karyo::DifferentialTestResult::failing_input)
      .def_ro("expected_ret", &karyo::DifferentialTestResult::expected_ret)
      .def_ro("actual_ret", &karyo::DifferentialTestResult::actual_ret)
      .def_ro("reason", &karyo::DifferentialTestResult::reason)
      .def_prop_ro("results", [](const karyo::DifferentialTestResult& r) { return vec_to_tuple(r.results); })
      .def("to_dict", [](const karyo::DifferentialTestResult& r) {
        nb::dict fin;
        for (const auto& [k, v] : r.failing_input)
          fin[nb::str(k.c_str())] = hex_str(v);
        nb::dict d;
        d["passed"] = r.passed;
        d["vectors_tested"] = r.vectors_tested;
        d["total_insns_a"] = r.total_insns_a;
        d["total_insns_b"] = r.total_insns_b;
        d["speedup_ratio"] = round_to(
            static_cast<double>(r.total_insns_a) / static_cast<double>(std::max<uint64_t>(1, r.total_insns_b)), 100.0);
        d["failing_input"] = std::move(fin);
        d["expected_ret"] = hex_str(r.expected_ret);
        d["actual_ret"] = hex_str(r.actual_ret);
        d["reason"] = r.reason;
        return d;
      });

  nb::class_<karyo::CoBRASimplifyResult>(m, "CoBRAResult")
      .def_ro("simplified", &karyo::CoBRASimplifyResult::simplified)
      .def_ro("verified", &karyo::CoBRASimplifyResult::verified)
      .def_ro("smt_proven", &karyo::CoBRASimplifyResult::smt_proven)
      .def_ro("spot_checked", &karyo::CoBRASimplifyResult::spot_checked)
      .def_ro("input_expr", &karyo::CoBRASimplifyResult::input_expr)
      .def_ro("output_expr", &karyo::CoBRASimplifyResult::output_expr)
      .def_ro("semantic_class", &karyo::CoBRASimplifyResult::semantic_class)
      .def_ro("bitwidth", &karyo::CoBRASimplifyResult::bitwidth)
      .def_ro("variables", &karyo::CoBRASimplifyResult::variables)
      .def_ro("active_variables", &karyo::CoBRASimplifyResult::active_variables)
      .def_ro("reason", &karyo::CoBRASimplifyResult::reason)
      .def("to_dict", [](const karyo::CoBRASimplifyResult& r) {
        nb::dict d;
        d["simplified"] = r.simplified;
        d["verified"] = r.verified;
        d["smt_proven"] = r.smt_proven;
        d["spot_checked"] = r.spot_checked;
        d["input_expr"] = r.input_expr;
        d["output_expr"] = r.output_expr;
        d["semantic_class"] = r.semantic_class;
        d["bitwidth"] = r.bitwidth;
        d["variables"] = r.variables;
        d["active_variables"] = r.active_variables;
        d["reason"] = r.reason;
        return d;
      });

  nb::class_<karyo::EquivResult>(m, "EquivProof")
      .def_prop_ro("status",
                   [](const karyo::EquivResult& r) { return std::string(karyo::equiv_status_name(r.status)); })
      .def_ro("equivalent", &karyo::EquivResult::equivalent)
      .def_ro("fuzz_passed", &karyo::EquivResult::fuzz_passed)
      .def_ro("counterexample", &karyo::EquivResult::counterexample)
      .def_ro("reason", &karyo::EquivResult::reason)
      .def("to_dict", [](const karyo::EquivResult& r) {
        nb::dict ce;
        for (const auto& [k, v] : r.counterexample)
          ce[nb::str(k.c_str())] = hex_str(v);
        nb::dict d;
        d["status"] = std::string(karyo::equiv_status_name(r.status));
        d["equivalent"] = r.equivalent;
        d["fuzz_passed"] = r.fuzz_passed;
        d["counterexample"] = std::move(ce);
        d["reason"] = r.reason;
        return d;
      });

  nb::class_<karyo::ConcolicNodeInfo>(m, "ConcolicPlace")
      .def_ro("addr", &karyo::ConcolicNodeInfo::addr)
      .def_ro("vpc", &karyo::ConcolicNodeInfo::vpc)
      .def_ro("rsp", &karyo::ConcolicNodeInfo::rsp)
      .def_ro("state_hash", &karyo::ConcolicNodeInfo::state_hash)
      .def_ro("split_id", &karyo::ConcolicNodeInfo::split_id)
      .def_ro("revisit_count", &karyo::ConcolicNodeInfo::revisit_count);

  nb::class_<karyo::ConcolicUnresolvedSite>(m, "ConcolicUnresolvedSite")
      .def_ro("block_va", &karyo::ConcolicUnresolvedSite::block_va)
      .def_ro("vpc", &karyo::ConcolicUnresolvedSite::vpc)
      .def_ro("kind", &karyo::ConcolicUnresolvedSite::kind);

  nb::class_<karyo::JumpIndirectSiteInfo>(m, "JumpIndirectSiteInfo")
      .def_ro("site_id", &karyo::JumpIndirectSiteInfo::site_id)
      .def_ro("block_name", &karyo::JumpIndirectSiteInfo::block_name)
      .def_ro("insn_va", &karyo::JumpIndirectSiteInfo::insn_va)
      .def_ro("block_va", &karyo::JumpIndirectSiteInfo::block_va)
      .def_ro("vpc", &karyo::JumpIndirectSiteInfo::vpc)
      .def_ro("rsp", &karyo::JumpIndirectSiteInfo::rsp)
      .def_ro("state_hash", &karyo::JumpIndirectSiteInfo::state_hash)
      .def_ro("xfer_kind", &karyo::JumpIndirectSiteInfo::xfer_kind)
      .def_ro("target_ssa_name", &karyo::JumpIndirectSiteInfo::target_ssa_name)
      .def_ro("target_kind", &karyo::JumpIndirectSiteInfo::target_kind)
      .def_ro("two_vals", &karyo::JumpIndirectSiteInfo::two_vals)
      .def_ro("target_expr_preview", &karyo::JumpIndirectSiteInfo::target_expr_preview);

  nb::class_<karyo::ConcolicRetSite>(m, "ConcolicRetSite")
      .def_ro("ret_va", &karyo::ConcolicRetSite::ret_va)
      .def_ro("from_vpc", &karyo::ConcolicRetSite::from_vpc)
      .def_ro("rsp_at_ret", &karyo::ConcolicRetSite::rsp_at_ret)
      .def_ro("stack_top_delta", &karyo::ConcolicRetSite::stack_top_delta)
      .def_ro("outcome", &karyo::ConcolicRetSite::outcome)
      .def_ro("target_va", &karyo::ConcolicRetSite::target_va)
      .def_ro("target_expr_preview", &karyo::ConcolicRetSite::target_expr_preview);

  nb::class_<karyo::UnknownApiDiagnostic>(m, "UnknownApiDiagnostic")
      .def_ro("synth_va", &karyo::UnknownApiDiagnostic::synth_va)
      .def_ro("iat_va", &karyo::UnknownApiDiagnostic::iat_va)
      .def_ro("dll", &karyo::UnknownApiDiagnostic::dll)
      .def_ro("name", &karyo::UnknownApiDiagnostic::name)
      .def_ro("message", &karyo::UnknownApiDiagnostic::message)
      .def("__repr__", [](const karyo::UnknownApiDiagnostic& d) {
        std::ostringstream ss;
        ss << "UnknownApiDiagnostic(name=" << d.name << ", synth_va=0x" << std::hex << d.synth_va << ")";
        return ss.str();
      });

  nb::class_<karyo::Win32ApiSig>(m, "Win32ApiSig")
      .def_ro("num_args", &karyo::Win32ApiSig::num_args)
      .def_prop_ro("has_known_arity", &karyo::Win32ApiSig::has_known_arity)
      .def_ro("is_stdcall", &karyo::Win32ApiSig::is_stdcall)
      .def_ro("is_fastcall", &karyo::Win32ApiSig::is_fastcall)
      .def_ro("is_noreturn", &karyo::Win32ApiSig::is_noreturn)
      .def_ro("is_variadic", &karyo::Win32ApiSig::is_variadic)
      .def_ro("is_x64_only", &karyo::Win32ApiSig::is_x64_only)
      .def_ro("stack_bytes", &karyo::Win32ApiSig::stack_bytes)
      .def_prop_ro("x86_stdcall_pop_bytes", &karyo::Win32ApiSig::x86_stdcall_pop_bytes)
      .def("__repr__", [](const karyo::Win32ApiSig& s) {
        auto tf = [](bool b) { return b ? "True" : "False"; };
        std::ostringstream ss;
        ss << "Win32ApiSig(num_args=" << static_cast<unsigned>(s.num_args) << ", is_stdcall=" << tf(s.is_stdcall)
           << ", is_fastcall=" << tf(s.is_fastcall) << ", is_noreturn=" << tf(s.is_noreturn)
           << ", is_variadic=" << tf(s.is_variadic) << ", is_x64_only=" << tf(s.is_x64_only)
           << ", stack_bytes=" << s.stack_bytes << ")";
        return ss.str();
      });

  nb::class_<StateViewHandle>(m, "ConcolicStateProxy")
      .def_prop_ro("pc", [](const StateViewHandle& h) { return h.require_live().pc(); })
      .def_prop_ro("from_va", [](const StateViewHandle& h) { return h.require_live().from_va(); })
      .def(
          "reg", [](const StateViewHandle& h, const std::string& name) { return h.require_live().read_reg(name); },
          nb::arg("name"))
      .def(
          "mem",
          [](const StateViewHandle& h, karyo::VA va, uint32_t size) { return h.require_live().read_mem(va, size); },
          nb::arg("va"), nb::arg("size") = 8);

  nb::class_<karyo::MemoryArenaSpec>(m, "MemoryArena")
      .def(nb::init<std::string, karyo::VA, uint64_t, bool, bool>(), nb::arg("name"), nb::arg("base_va"),
           nb::arg("size"), nb::arg("thread_private") = false, nb::arg("assume_isolated") = false)
      .def_rw("name", &karyo::MemoryArenaSpec::name)
      .def_rw("base_va", &karyo::MemoryArenaSpec::base_va)
      .def_rw("size", &karyo::MemoryArenaSpec::size)
      .def_rw("thread_private", &karyo::MemoryArenaSpec::thread_private)
      .def_rw("assume_isolated", &karyo::MemoryArenaSpec::assume_isolated);

  auto make_bin = [](karyo::StateExprKind k) {
    return [k](std::shared_ptr<karyo::StateExpr> self, nb::handle other) -> std::shared_ptr<karyo::StateExpr> {
      std::shared_ptr<karyo::StateExpr> rhs = nb::isinstance<karyo::StateExpr>(other)
                                                  ? nb::cast<std::shared_ptr<karyo::StateExpr>>(other)
                                                  : karyo::StateExpr::make_const(py_to_u64_mask(other));
      return karyo::StateExpr::make_bin(k, std::move(self), std::move(rhs));
    };
  };

  nb::class_<karyo::StateExpr>(m, "StateExpr")
      .def(
          "__init__",
          [](karyo::StateExpr* self, const std::string& kind, nb::object imm, std::string reg_name, uint32_t byte_width,
             std::shared_ptr<karyo::StateExpr> lhs, std::shared_ptr<karyo::StateExpr> rhs) {
            new (self) karyo::StateExpr{parse_state_expr_kind(kind),
                                        py_to_u64_mask(imm),
                                        std::move(reg_name),
                                        byte_width,
                                        std::move(lhs),
                                        std::move(rhs)};
          },
          nb::arg("kind"), nb::arg("imm") = nb::int_(0), nb::arg("reg_name") = "", nb::arg("byte_width") = 8,
          nb::arg("lhs") = nullptr, nb::arg("rhs") = nullptr)
      .def_prop_rw(
          "kind", [](const karyo::StateExpr& e) { return state_expr_kind_name(e.kind); },
          [](karyo::StateExpr& e, const std::string& k) { e.kind = parse_state_expr_kind(k); })
      .def_rw("imm", &karyo::StateExpr::imm)
      .def_rw("reg_name", &karyo::StateExpr::reg_name)
      .def_rw("byte_width", &karyo::StateExpr::byte_width)
      .def_rw("lhs", &karyo::StateExpr::lhs)
      .def_rw("rhs", &karyo::StateExpr::rhs)
      .def_static(
          "const", [](nb::handle val) { return karyo::StateExpr::make_const(py_to_u64_mask(val)); }, nb::arg("val"))
      .def_static("reg", &karyo::StateExpr::make_reg, nb::arg("name"))
      .def_static(
          "mem",
          [](nb::handle addr, uint32_t width) {
            auto a = nb::isinstance<karyo::StateExpr>(addr) ? nb::cast<std::shared_ptr<karyo::StateExpr>>(addr)
                                                            : karyo::StateExpr::make_const(py_to_u64_mask(addr));
            return karyo::StateExpr::make_mem(std::move(a), width);
          },
          nb::arg("addr"), nb::arg("width") = 8)
      .def_static(
          "reg_mem",
          [](std::string reg_name, int64_t offset, uint32_t width) {
            auto base = karyo::StateExpr::make_reg(std::move(reg_name));
            std::shared_ptr<karyo::StateExpr> addr = base;
            if (offset > 0) {
              addr = karyo::StateExpr::make_bin(karyo::StateExprKind::Add, base,
                                                karyo::StateExpr::make_const(static_cast<uint64_t>(offset)));
            } else if (offset < 0) {
              uint64_t mag = static_cast<uint64_t>(-(offset + 1)) + 1ULL;
              addr = karyo::StateExpr::make_bin(karyo::StateExprKind::Sub, base, karyo::StateExpr::make_const(mag));
            }
            return karyo::StateExpr::make_mem(std::move(addr), width);
          },
          nb::arg("reg_name"), nb::arg("offset") = 0, nb::arg("width") = 8)
      .def("__add__", make_bin(karyo::StateExprKind::Add), nb::arg("other"))
      .def("__sub__", make_bin(karyo::StateExprKind::Sub), nb::arg("other"))
      .def("__and__", make_bin(karyo::StateExprKind::And), nb::arg("other"))
      .def("__or__", make_bin(karyo::StateExprKind::Or), nb::arg("other"))
      .def("__xor__", make_bin(karyo::StateExprKind::Xor), nb::arg("other"))
      .def("__lshift__", make_bin(karyo::StateExprKind::Shl), nb::arg("other"))
      .def("__rshift__", make_bin(karyo::StateExprKind::LShr), nb::arg("other"))
      .def("to_dict", &state_expr_to_dict);

  nb::class_<karyo::FuncAbiSpec>(m, "FuncAbi")
      .def(
          "__init__",
          [](karyo::FuncAbiSpec* self, std::string calling_conv, nb::object params, std::optional<std::string> ret) {
            std::vector<karyo::AbiValKind> pvec;
            if (!params.is_none()) {
              pvec = parse_abi_val_kinds_py(params, "FuncAbi.params items must be str");
            }
            std::optional<karyo::AbiValKind> rk;
            if (ret) rk = parse_abi_val_kind(std::move(*ret));
            new (self) karyo::FuncAbiSpec{parse_calling_conv(std::move(calling_conv)), std::move(pvec), rk};
          },
          nb::arg("calling_conv") = "auto", nb::arg("params") = nb::list(), nb::arg("ret") = std::nullopt)
      .def_prop_rw(
          "calling_conv", [](const karyo::FuncAbiSpec& a) { return calling_conv_name(a.calling_conv); },
          [](karyo::FuncAbiSpec& a, std::string s) { a.calling_conv = parse_calling_conv(std::move(s)); })
      .def_prop_rw(
          "params", [](const karyo::FuncAbiSpec& a) { return abi_val_kinds_to_py(a.params); },
          [](karyo::FuncAbiSpec& a, nb::object p) {
            a.params = p.is_none() ? std::vector<karyo::AbiValKind>{}
                                   : parse_abi_val_kinds_py(p, "FuncAbi.params items must be str");
          })
      .def_prop_rw(
          "ret",
          [](const karyo::FuncAbiSpec& a) -> std::optional<std::string> {
            return a.ret ? std::optional<std::string>(abi_val_kind_name(*a.ret)) : std::nullopt;
          },
          [](karyo::FuncAbiSpec& a, std::optional<std::string> s) {
            a.ret = s ? std::optional<karyo::AbiValKind>(parse_abi_val_kind(std::move(*s))) : std::nullopt;
          })
      .def("__eq__", [](const karyo::FuncAbiSpec& a, const karyo::FuncAbiSpec& b) { return a == b; })
      .def("to_dict", &func_abi_to_dict);

  nb::class_<karyo::CallEffect>(m, "CallEffect")
      .def(
          "__init__",
          [](karyo::CallEffect* self, std::string symbol_name, int arity, uint32_t stdcall_pop_bytes,
             std::string calling_conv, nb::object param_kinds, std::optional<std::string> ret_kind, bool is_noreturn,
             bool clobber_writable_image, std::vector<std::pair<karyo::VA, uint64_t>> clobber_ranges,
             std::vector<std::string> preserved_regs, bool is_variadic, bool clobber_constant_memory,
             std::optional<std::string> volatile_clobber_policy) {
            std::vector<karyo::AbiValKind> pvec;
            if (!param_kinds.is_none()) {
              pvec = parse_abi_val_kinds_py(param_kinds, "CallEffect.param_kinds items must be str");
            }
            std::optional<karyo::AbiValKind> rk;
            if (ret_kind) rk = parse_abi_val_kind(std::move(*ret_kind));
            std::optional<karyo::VolatileClobberPolicy> vcp;
            if (volatile_clobber_policy) vcp = parse_volatile_clobber_policy(std::move(*volatile_clobber_policy));
            new (self) karyo::CallEffect{
                std::move(symbol_name),
                arity,
                stdcall_pop_bytes,
                parse_calling_conv(std::move(calling_conv)),
                std::move(pvec),
                rk,
                is_noreturn,
                is_variadic,
                clobber_writable_image,
                clobber_constant_memory,
                std::move(clobber_ranges),
                std::move(preserved_regs),
                vcp,
            };
          },
          nb::arg("symbol_name"), nb::arg("arity") = 4, nb::arg("stdcall_pop_bytes") = 0,
          nb::arg("calling_conv") = "auto", nb::arg("param_kinds") = nb::list(), nb::arg("ret_kind") = std::nullopt,
          nb::arg("is_noreturn") = false, nb::arg("clobber_writable_image") = false,
          nb::arg("clobber_ranges") = std::vector<std::pair<karyo::VA, uint64_t>>{},
          nb::arg("preserved_regs") = std::vector<std::string>{}, nb::arg("is_variadic") = false,
          nb::arg("clobber_constant_memory") = false, nb::arg("volatile_clobber_policy") = std::nullopt)
      .def_rw("symbol_name", &karyo::CallEffect::symbol_name)
      .def_rw("arity", &karyo::CallEffect::arity)
      .def_rw("stdcall_pop_bytes", &karyo::CallEffect::stdcall_pop_bytes)
      .def_prop_rw(
          "calling_conv", [](const karyo::CallEffect& c) { return calling_conv_name(c.calling_conv); },
          [](karyo::CallEffect& c, std::string s) { c.calling_conv = parse_calling_conv(std::move(s)); })
      .def_prop_rw(
          "param_kinds", [](const karyo::CallEffect& c) { return abi_val_kinds_to_py(c.param_kinds); },
          [](karyo::CallEffect& c, nb::object p) {
            c.param_kinds = p.is_none() ? std::vector<karyo::AbiValKind>{}
                                        : parse_abi_val_kinds_py(p, "CallEffect.param_kinds items must be str");
          })
      .def_prop_rw(
          "ret_kind",
          [](const karyo::CallEffect& c) -> std::optional<std::string> {
            return c.ret_kind ? std::optional<std::string>(abi_val_kind_name(*c.ret_kind)) : std::nullopt;
          },
          [](karyo::CallEffect& c, std::optional<std::string> s) {
            c.ret_kind = s ? std::optional<karyo::AbiValKind>(parse_abi_val_kind(std::move(*s))) : std::nullopt;
          })
      .def_rw("is_noreturn", &karyo::CallEffect::is_noreturn)
      .def_rw("is_variadic", &karyo::CallEffect::is_variadic)
      .def_rw("clobber_writable_image", &karyo::CallEffect::clobber_writable_image)
      .def_rw("clobber_constant_memory", &karyo::CallEffect::clobber_constant_memory)
      .def_rw("clobber_ranges", &karyo::CallEffect::clobber_ranges)
      .def_rw("preserved_regs", &karyo::CallEffect::preserved_regs)
      .def_prop_rw(
          "volatile_clobber_policy",
          [](const karyo::CallEffect& c) -> std::optional<std::string> {
            return c.volatile_clobber_policy
                       ? std::optional<std::string>(volatile_clobber_policy_name(*c.volatile_clobber_policy))
                       : std::nullopt;
          },
          [](karyo::CallEffect& c, std::optional<std::string> s) {
            c.volatile_clobber_policy =
                s ? std::optional<karyo::VolatileClobberPolicy>(parse_volatile_clobber_policy(std::move(*s)))
                  : std::nullopt;
          })
      .def("to_dict", &call_effect_to_dict);

  nb::class_<karyo::BasicBlock>(m, "BasicBlock")
      .def_ro("start_va", &karyo::BasicBlock::start_va)
      .def_ro("end_va", &karyo::BasicBlock::end_va)
      .def_prop_ro("instructions",
                   [](const karyo::BasicBlock& bb) {
                     nb::list out;
                     for (const auto& ii : bb.instructions)
                       out.append(instruction_to_dict(ii));
                     return out;
                   })
      .def_ro("successors", &karyo::BasicBlock::successors)
      .def_ro("has_indirect_branch", &karyo::BasicBlock::has_indirect_branch)
      .def_ro("is_return_block", &karyo::BasicBlock::is_return_block);

  nb::class_<karyo::CFG>(m, "CFG")
      .def_ro("entry_va", &karyo::CFG::entry_va)
      .def_ro("blocks", &karyo::CFG::blocks)
      .def_ro("unresolved_indirect_blocks", &karyo::CFG::unresolved_indirect_blocks)
      .def_ro("truncated", &karyo::CFG::truncated)
      .def_ro("reachable_leaders", &karyo::CFG::reachable_leaders)
      .def("outline", [](const karyo::CFG& c) {
        nb::list unres;
        for (auto a : c.unresolved_indirect_blocks)
          unres.append(hex_str(a));
        nb::list blist;
        for (const auto& [_, bb] : c.blocks) {
          nb::list succs;
          for (auto s : bb.successors)
            succs.append(hex_str(s));
          nb::dict bd;
          bd["va"] = hex_str(bb.start_va);
          bd["insns"] = bb.instructions.size();
          bd["successors"] = std::move(succs);
          bd["ret"] = bb.is_return_block;
          bd["indirect"] = bb.has_indirect_branch;
          blist.append(std::move(bd));
        }
        nb::dict d;
        d["entry"] = hex_str(c.entry_va);
        d["block_count"] = c.blocks.size();
        d["reachable_leaders"] = c.reachable_leaders;
        d["truncated"] = c.truncated;
        d["unresolved_indirect"] = std::move(unres);
        d["blocks"] = std::move(blist);
        return d;
      });

  nb::class_<karyo::IRValueInfo>(m, "IRValue")
      .def_prop_ro("name", [](const karyo::IRValueInfo& v) { return py_str_lossy(v.name); })
      .def_prop_ro("type", [](const karyo::IRValueInfo& v) { return py_str_lossy(v.type); })
      .def_ro("bitwidth", &karyo::IRValueInfo::bitwidth)
      .def_ro("addrspace", &karyo::IRValueInfo::addrspace)
      .def_ro("is_const", &karyo::IRValueInfo::is_const)
      .def_prop_ro("const_int",
                   [](const karyo::IRValueInfo& v) -> nb::object {
                     if (v.const_int.has_value()) return nb::cast(*v.const_int);
                     if (v.const_int_hex.has_value()) {
                       PyObject* p = PyLong_FromString(v.const_int_hex->c_str(), nullptr, 16);
                       if (!p) throw nb::python_error();
                       return nb::steal<nb::object>(p);
                     }
                     return nb::none();
                   })
      .def_ro("is_arg", &karyo::IRValueInfo::is_arg)
      .def_ro("is_inst", &karyo::IRValueInfo::is_inst)
      .def_ro("def_bb_index", &karyo::IRValueInfo::def_bb_index)
      .def_ro("def_inst_index", &karyo::IRValueInfo::def_inst_index);

  nb::class_<karyo::IRInstructionInfo>(m, "IRInstruction")
      .def_ro("bb_index", &karyo::IRInstructionInfo::bb_index)
      .def_ro("inst_index", &karyo::IRInstructionInfo::inst_index)
      .def_prop_ro("parent", [](const karyo::IRInstructionInfo& ins) { return py_str_lossy(ins.parent); })
      .def_prop_ro("name", [](const karyo::IRInstructionInfo& ins) { return py_str_lossy(ins.name); })
      .def_ro("opcode", &karyo::IRInstructionInfo::opcode)
      .def_prop_ro("type", [](const karyo::IRInstructionInfo& ins) { return py_str_lossy(ins.type); })
      .def_ro("bitwidth", &karyo::IRInstructionInfo::bitwidth)
      .def_ro("addrspace", &karyo::IRInstructionInfo::addrspace)
      .def_ro("va", &karyo::IRInstructionInfo::va)
      .def_prop_ro("callee",
                   [](const karyo::IRInstructionInfo& ins) -> nb::object {
                     return ins.callee ? nb::object(py_str_lossy(*ins.callee)) : nb::none();
                   })
      .def_ro("predicate", &karyo::IRInstructionInfo::predicate)
      .def_prop_ro("flags", [](const karyo::IRInstructionInfo& ins) { return vec_to_tuple(ins.flags); })
      .def_ro("num_uses", &karyo::IRInstructionInfo::num_uses)
      .def_prop_ro("text", [](const karyo::IRInstructionInfo& ins) { return py_str_lossy(ins.text); })
      .def_prop_ro("operands", [](const karyo::IRInstructionInfo& ins) { return vec_to_tuple(ins.operands); })
      .def_ro("ir_version", &karyo::IRInstructionInfo::ir_version)
      .def("is_karyo_indirect_br", [](const karyo::IRInstructionInfo& ins) {
        return ins.opcode == "indirectbr" ||
               (ins.opcode == "call" && ins.callee.has_value() && *ins.callee == karyo::intrinsics::kJumpIndirect);
      });

  nb::class_<karyo::IRBasicBlockInfo>(m, "IRBasicBlock")
      .def_ro("index", &karyo::IRBasicBlockInfo::index)
      .def_prop_ro("name", [](const karyo::IRBasicBlockInfo& b) { return py_str_lossy(b.name); })
      .def_ro("va", &karyo::IRBasicBlockInfo::va)
      .def_prop_ro("preds", [](const karyo::IRBasicBlockInfo& b) { return vec_str_lossy_to_tuple(b.preds); })
      .def_prop_ro("succs", [](const karyo::IRBasicBlockInfo& b) { return vec_str_lossy_to_tuple(b.succs); })
      .def_prop_ro("insts", [](const karyo::IRBasicBlockInfo& b) { return vec_to_tuple(b.insts); })
      .def_prop_ro("terminator", [](const karyo::IRBasicBlockInfo& b) -> std::optional<karyo::IRInstructionInfo> {
        if (b.insts.empty()) return std::nullopt;
        return b.insts.back();
      });

  nb::class_<karyo::IRTransactionOp>(m, "IRTransactionOp")
      .def_static(
          "replace_const",
          [](uint32_t bb, uint32_t inst, nb::handle val, bool erase) {
            karyo::IRTransactionOp op;
            op.kind = karyo::IRTransactionOpKind::ReplaceConst;
            op.bb_index = bb;
            op.inst_index = inst;
            op.const_value = py_to_const_u64_mask(val, "replace_const requires an integer value");
            op.erase_if_unused = erase;
            return op;
          },
          nb::arg("bb_index"), nb::arg("inst_index"), nb::arg("value"), nb::arg("erase") = true)
      .def_static(
          "fold_icmp",
          [](uint32_t bb, uint32_t inst, bool val) {
            karyo::IRTransactionOp op;
            op.kind = karyo::IRTransactionOpKind::FoldICmp;
            op.bb_index = bb;
            op.inst_index = inst;
            op.bool_value = val;
            return op;
          },
          nb::arg("bb_index"), nb::arg("inst_index"), nb::arg("value"))
      .def_static(
          "replace_symbol_addr",
          [](uint32_t bb, uint32_t inst, std::string sym, bool erase) {
            karyo::IRTransactionOp op;
            op.kind = karyo::IRTransactionOpKind::ReplaceSymbolAddr;
            op.bb_index = bb;
            op.inst_index = inst;
            op.str_arg1 = std::move(sym);
            op.erase_if_unused = erase;
            return op;
          },
          nb::arg("bb_index"), nb::arg("inst_index"), nb::arg("symbol_name"), nb::arg("erase") = true)
      .def_static(
          "fold_branch",
          [](uint32_t bb, uint32_t inst, bool take_true) {
            karyo::IRTransactionOp op;
            op.kind = karyo::IRTransactionOpKind::FoldBranch;
            op.bb_index = bb;
            op.inst_index = inst;
            op.bool_value = take_true;
            return op;
          },
          nb::arg("bb_index"), nb::arg("inst_index"), nb::arg("take_true"))
      .def_static(
          "redirect_branch",
          [](uint32_t bb, uint32_t inst, std::string old_succ, std::string new_succ) {
            karyo::IRTransactionOp op;
            op.kind = karyo::IRTransactionOpKind::RedirectBranch;
            op.bb_index = bb;
            op.inst_index = inst;
            op.str_arg1 = std::move(old_succ);
            op.str_arg2 = std::move(new_succ);
            return op;
          },
          nb::arg("bb_index"), nb::arg("inst_index"), nb::arg("old_succ"), nb::arg("new_succ"))
      .def_static(
          "replace_indirect_br",
          [](uint32_t bb, uint32_t inst, const std::map<uint64_t, std::string>& cases, std::string default_block) {
            karyo::IRTransactionOp op;
            op.kind = karyo::IRTransactionOpKind::ReplaceIndirectBr;
            op.bb_index = bb;
            op.inst_index = inst;
            op.switch_cases.assign(cases.begin(), cases.end());
            op.str_arg1 = std::move(default_block);
            return op;
          },
          nb::arg("bb_index"), nb::arg("inst_index"), nb::arg("cases"), nb::arg("default_block") = "")
      .def_static(
          "prune_switch_default",
          [](uint32_t bb, uint32_t inst, std::optional<uint64_t> fallback) {
            karyo::IRTransactionOp op;
            op.kind = karyo::IRTransactionOpKind::PruneSwitchDefault;
            op.bb_index = bb;
            op.inst_index = inst;
            op.fallback_case_val = fallback;
            return op;
          },
          nb::arg("bb_index"), nb::arg("inst_index"), nb::arg("fallback_case_val") = std::nullopt)
      .def_static(
          "erase_if_dead",
          [](uint32_t bb, uint32_t inst) {
            karyo::IRTransactionOp op;
            op.kind = karyo::IRTransactionOpKind::EraseIfDead;
            op.bb_index = bb;
            op.inst_index = inst;
            return op;
          },
          nb::arg("bb_index"), nb::arg("inst_index"));

  nb::class_<karyo::ir::IndirectSiteBlocker>(m, "IndirectSiteBlocker")
      .def_ro("site_id", &karyo::ir::IndirectSiteBlocker::site_id)
      .def_prop_ro("block_name", [](const karyo::ir::IndirectSiteBlocker& b) { return py_str_lossy(b.block_name); })
      .def_ro("insn_va", &karyo::ir::IndirectSiteBlocker::insn_va)
      .def_prop_ro("xfer_kind", [](const karyo::ir::IndirectSiteBlocker& b) { return py_str_lossy(b.xfer_kind); })
      .def_prop_ro("target_ssa_name",
                   [](const karyo::ir::IndirectSiteBlocker& b) { return py_str_lossy(b.target_ssa_name); })
      .def_prop_ro("reason", [](const karyo::ir::IndirectSiteBlocker& b) { return py_str_lossy(b.reason); })
      .def_prop_ro("detail", [](const karyo::ir::IndirectSiteBlocker& b) { return py_str_lossy(b.detail); })
      .def_prop_ro("suggestion", [](const karyo::ir::IndirectSiteBlocker& b) { return py_str_lossy(b.suggestion); })
      .def_prop_ro("blocking_sources",
                   [](const karyo::ir::IndirectSiteBlocker& b) { return vec_str_lossy_to_list(b.blocking_sources); })
      .def_ro("blocking_vas", &karyo::ir::IndirectSiteBlocker::blocking_vas)
      .def_ro("candidate_targets", &karyo::ir::IndirectSiteBlocker::candidate_targets)
      .def_ro("cone_depth", &karyo::ir::IndirectSiteBlocker::cone_depth)
      .def_ro("cone_nodes", &karyo::ir::IndirectSiteBlocker::cone_nodes);

  nb::class_<karyo::ir::GlobalMemoryCluster>(m, "GlobalMemoryCluster")
      .def_ro("base_va", &karyo::ir::GlobalMemoryCluster::base_va)
      .def_ro("end_va", &karyo::ir::GlobalMemoryCluster::end_va)
      .def_ro("size_bytes", &karyo::ir::GlobalMemoryCluster::size_bytes)
      .def_prop_ro("region_name", [](const karyo::ir::GlobalMemoryCluster& c) { return py_str_lossy(c.region_name); })
      .def_prop_ro("mutability", [](const karyo::ir::GlobalMemoryCluster& c) { return py_str_lossy(c.mutability); })
      .def_prop_ro("classification",
                   [](const karyo::ir::GlobalMemoryCluster& c) { return py_str_lossy(c.classification); })
      .def_ro("load_count", &karyo::ir::GlobalMemoryCluster::load_count)
      .def_ro("store_count", &karyo::ir::GlobalMemoryCluster::store_count)
      .def_ro("atomic_count", &karyo::ir::GlobalMemoryCluster::atomic_count)
      .def_ro("distinct_offsets", &karyo::ir::GlobalMemoryCluster::distinct_offsets)
      .def_ro("has_dynamic_offset", &karyo::ir::GlobalMemoryCluster::has_dynamic_offset)
      .def_ro("escapes_to_call", &karyo::ir::GlobalMemoryCluster::escapes_to_call)
      .def_ro("written_before_read", &karyo::ir::GlobalMemoryCluster::written_before_read)
      .def_ro("restored_or_zeroed_on_exit", &karyo::ir::GlobalMemoryCluster::restored_or_zeroed_on_exit)
      .def_prop_ro("suggestion", [](const karyo::ir::GlobalMemoryCluster& c) { return py_str_lossy(c.suggestion); });

  nb::class_<karyo::ir::ResidualLoadExample>(m, "ResidualLoadExample")
      .def_prop_ro("block_name", [](const karyo::ir::ResidualLoadExample& e) { return py_str_lossy(e.block_name); })
      .def_prop_ro("ssa_name", [](const karyo::ir::ResidualLoadExample& e) { return py_str_lossy(e.ssa_name); })
      .def_ro("insn_va", &karyo::ir::ResidualLoadExample::insn_va)
      .def_ro("load_bits", &karyo::ir::ResidualLoadExample::load_bits)
      .def_ro("const_va", &karyo::ir::ResidualLoadExample::const_va)
      .def_prop_ro("detail", [](const karyo::ir::ResidualLoadExample& e) { return py_str_lossy(e.detail); });

  nb::class_<karyo::ir::ResidualLoadGroup>(m, "ResidualLoadGroup")
      .def_prop_ro("reason", [](const karyo::ir::ResidualLoadGroup& g) { return py_str_lossy(g.reason); })
      .def_ro("count", &karyo::ir::ResidualLoadGroup::count)
      .def_prop_ro("suggestion", [](const karyo::ir::ResidualLoadGroup& g) { return py_str_lossy(g.suggestion); })
      .def_prop_ro("blockers", [](const karyo::ir::ResidualLoadGroup& g) { return vec_str_lossy_to_list(g.blockers); })
      .def_ro("examples", &karyo::ir::ResidualLoadGroup::examples);

  nb::class_<karyo::ir::ResidualLoadReport>(m, "ResidualLoadReport")
      .def_ro("total_target_loads", &karyo::ir::ResidualLoadReport::total_target_loads)
      .def_ro("groups", &karyo::ir::ResidualLoadReport::groups);

  nb::class_<karyo::WalkHotVa>(m, "WalkHotVa")
      .def_ro("va", &karyo::WalkHotVa::va)
      .def_ro("node_count", &karyo::WalkHotVa::node_count)
      .def_ro("total_revisits", &karyo::WalkHotVa::total_revisits)
      .def_ro("max_splits", &karyo::WalkHotVa::max_splits)
      .def_ro("is_loop_header", &karyo::WalkHotVa::is_loop_header)
      .def_prop_ro("dominant_key_dim", [](const karyo::WalkHotVa& h) { return py_str_lossy(h.dominant_key_dim); })
      .def_ro("distinct_vpc", &karyo::WalkHotVa::distinct_vpc)
      .def_ro("out_of_image_vpc_nodes", &karyo::WalkHotVa::out_of_image_vpc_nodes)
      .def_ro("zero_vpc_nodes", &karyo::WalkHotVa::zero_vpc_nodes)
      .def_prop_ro("key_dim_counts",
                   [](const karyo::WalkHotVa& h) {
                     nb::dict d;
                     for (const auto& [k, v] : h.key_dim_counts)
                       d[py_str_lossy(k)] = v;
                     return d;
                   })
      .def_prop_ro("sample_vpcs", [](const karyo::WalkHotVa& h) { return vec_to_tuple(h.sample_vpcs); });

  nb::class_<karyo::WalkLoopHeaderInfo>(m, "WalkLoopHeaderInfo")
      .def_ro("va", &karyo::WalkLoopHeaderInfo::va)
      .def_ro("revisit_count", &karyo::WalkLoopHeaderInfo::revisit_count)
      .def_prop_ro("widened_regs",
                   [](const karyo::WalkLoopHeaderInfo& h) { return vec_str_lossy_to_list(h.widened_regs); })
      .def_ro("widened_stack_slots", &karyo::WalkLoopHeaderInfo::widened_stack_slots)
      .def_prop_ro("candidate_vips",
                   [](const karyo::WalkLoopHeaderInfo& h) { return vec_str_lossy_to_list(h.candidate_vips); });

  nb::class_<karyo::WalkExternalCallSummary>(m, "WalkExternalCallSummary")
      .def_ro("target_va", &karyo::WalkExternalCallSummary::target_va)
      .def_prop_ro("symbol_name", [](const karyo::WalkExternalCallSummary& c) { return py_str_lossy(c.symbol_name); })
      .def_ro("call_count", &karyo::WalkExternalCallSummary::call_count)
      .def_ro("abi_known", &karyo::WalkExternalCallSummary::abi_known)
      .def_ro("preserves_const_overlay", &karyo::WalkExternalCallSummary::preserves_const_overlay);

  nb::class_<karyo::ConcolicWalkProfile>(m, "ConcolicWalkProfile")
      .def_prop_ro("budget_hit", [](const karyo::ConcolicWalkProfile& p) { return py_str_lossy(p.budget_hit); })
      .def_ro("budget_hit_va", &karyo::ConcolicWalkProfile::budget_hit_va)
      .def_ro("total_live_nodes", &karyo::ConcolicWalkProfile::total_live_nodes)
      .def_ro("loop_header_count", &karyo::ConcolicWalkProfile::loop_header_count)
      .def_prop_ro("hot_vas", [](const karyo::ConcolicWalkProfile& p) { return vec_to_tuple(p.hot_vas); })
      .def_prop_ro("loop_headers", [](const karyo::ConcolicWalkProfile& p) { return vec_to_tuple(p.loop_headers); })
      .def_prop_ro("external_calls",
                   [](const karyo::ConcolicWalkProfile& p) { return vec_to_tuple(p.external_calls); });

  nb::class_<karyo::PDataCalleeInfo>(m, "PDataCalleeInfo")
      .def_ro("begin_va", &karyo::PDataCalleeInfo::begin_va)
      .def_ro("end_va", &karyo::PDataCalleeInfo::end_va)
      .def_ro("size", &karyo::PDataCalleeInfo::size)
      .def_prop_ro("name", [](const karyo::PDataCalleeInfo& c) { return py_str_lossy(c.name); })
      .def_prop_ro("section_name", [](const karyo::PDataCalleeInfo& c) { return py_str_lossy(c.section_name); })
      .def_ro("is_entry_function", &karyo::PDataCalleeInfo::is_entry_function)
      .def_ro("has_direct_call_from_range", &karyo::PDataCalleeInfo::has_direct_call_from_range);

  nb::class_<karyo::CallGraphEdge>(m, "CallGraphEdge")
      .def_ro("from_va", &karyo::CallGraphEdge::from_va)
      .def_ro("call_site_va", &karyo::CallGraphEdge::call_site_va)
      .def_ro("to_va", &karyo::CallGraphEdge::to_va)
      .def_prop_ro("kind", [](const karyo::CallGraphEdge& e) { return py_str_lossy(e.kind); })
      .def_prop_ro("target_name", [](const karyo::CallGraphEdge& e) { return py_str_lossy(e.target_name); })
      .def_prop_ro("target_section", [](const karyo::CallGraphEdge& e) { return py_str_lossy(e.target_section); });

  nb::class_<karyo::CallGraphNode>(m, "CallGraphNode")
      .def_ro("va", &karyo::CallGraphNode::va)
      .def_ro("end_va", &karyo::CallGraphNode::end_va)
      .def_prop_ro("name", [](const karyo::CallGraphNode& n) { return py_str_lossy(n.name); })
      .def_prop_ro("section_name", [](const karyo::CallGraphNode& n) { return py_str_lossy(n.section_name); })
      .def_ro("is_iat", &karyo::CallGraphNode::is_iat)
      .def_ro("is_vm_section", &karyo::CallGraphNode::is_vm_section)
      .def_ro("depth", &karyo::CallGraphNode::depth)
      .def_ro("in_degree", &karyo::CallGraphNode::in_degree)
      .def_ro("out_degree", &karyo::CallGraphNode::out_degree);

  nb::class_<karyo::StaticCallGraph>(m, "StaticCallGraph")
      .def_ro("root_va", &karyo::StaticCallGraph::root_va)
      .def_prop_ro("nodes", [](const karyo::StaticCallGraph& g) { return vec_to_tuple(g.nodes); })
      .def_prop_ro("edges", [](const karyo::StaticCallGraph& g) { return vec_to_tuple(g.edges); })
      .def_ro("bottom_up_order", &karyo::StaticCallGraph::bottom_up_order);

  nb::class_<karyo::FunctionSummary>(m, "FunctionSummary")
      .def_ro("entry_va", &karyo::FunctionSummary::entry_va)
      .def_ro("analyzed", &karyo::FunctionSummary::analyzed)
      .def_ro("complete", &karyo::FunctionSummary::complete)
      .def_ro("is_noreturn", &karyo::FunctionSummary::is_noreturn)
      .def_ro("writes_global_memory", &karyo::FunctionSummary::writes_global_memory)
      .def_ro("is_chkstk_probe", &karyo::FunctionSummary::is_chkstk_probe)
      .def_ro("stdcall_pop_bytes", &karyo::FunctionSummary::stdcall_pop_bytes)
      .def_ro("has_consistent_ret_pop", &karyo::FunctionSummary::has_consistent_ret_pop)
      .def_ro("observed_ret_pop", &karyo::FunctionSummary::observed_ret_pop)
      .def_ro("end_va", &karyo::FunctionSummary::end_va)
      .def_ro("thunk_target", &karyo::FunctionSummary::thunk_target)
      .def_ro("x64_max_stack_args", &karyo::FunctionSummary::x64_max_stack_args)
      .def_ro("regs_written", &karyo::FunctionSummary::regs_written)
      .def_ro("regs_preserved", &karyo::FunctionSummary::regs_preserved)
      .def_ro("abi_input_regs", &karyo::FunctionSummary::abi_input_regs)
      .def_ro("non_abi_input_regs", &karyo::FunctionSummary::non_abi_input_regs)
      .def_ro("inferred_calling_conv", &karyo::FunctionSummary::inferred_calling_conv)
      .def(
          "to_call_effect",
          [](const karyo::FunctionSummary& fs, const std::string& symbol_name,
             const std::string& volatile_clobber_policy, bool allow_observed_pop) -> std::optional<karyo::CallEffect> {
            if (!fs.analyzed || fs.is_chkstk_probe || !fs.non_abi_input_regs.empty()) return std::nullopt;
            const auto vpol = parse_volatile_clobber_policy(volatile_clobber_policy);
            auto make_sym = [&]() -> std::string {
              if (!symbol_name.empty()) return symbol_name;
              std::ostringstream ss;
              ss << karyo::intrinsics::kSymVaPrefix.data() << std::hex << fs.entry_va;
              return ss.str();
            };
            if (fs.inferred_calling_conv == "win64") {
              if (!fs.complete && !allow_observed_pop) return std::nullopt;
              karyo::CallEffect eff;
              eff.symbol_name = make_sym();
              eff.arity = fs.x64_max_stack_args.has_value() ? (4 + *fs.x64_max_stack_args) : -1;
              eff.calling_conv = karyo::CallingConv::Auto;
              eff.is_noreturn = fs.is_noreturn;
              eff.clobber_writable_image = fs.writes_global_memory;
              eff.volatile_clobber_policy = vpol;
              return eff;
            }
            std::optional<uint32_t> pop;
            if (fs.complete && fs.has_consistent_ret_pop) {
              pop = fs.stdcall_pop_bytes;
            } else if (allow_observed_pop && fs.observed_ret_pop.has_value()) {
              pop = *fs.observed_ret_pop;
            } else {
              return std::nullopt;
            }
            const std::string& cc_s = fs.inferred_calling_conv;
            if (cc_s.empty()) return std::nullopt;
            if (cc_s != "cdecl" && (*pop % 4) != 0) return std::nullopt;
            karyo::CallEffect eff;
            eff.symbol_name = make_sym();
            eff.stdcall_pop_bytes = *pop;
            eff.calling_conv = parse_calling_conv(cc_s);
            if (cc_s == "fastcall") {
              eff.arity = 2 + static_cast<int>(*pop / 4);
            } else if (cc_s == "thiscall") {
              eff.arity = 1 + static_cast<int>(*pop / 4);
            } else if (cc_s == "stdcall") {
              eff.arity = static_cast<int>(*pop / 4);
            } else {
              eff.arity = -1;
            }
            eff.is_noreturn = fs.is_noreturn;
            eff.clobber_writable_image = fs.writes_global_memory;
            eff.volatile_clobber_policy = vpol;
            return eff;
          },
          nb::arg("symbol_name") = "", nb::arg("volatile_clobber_policy") = "opaque",
          nb::arg("allow_observed_pop") = false);

  nb::class_<NativeSession>(m, "NativeSession");

  nb::class_<NativeConcolicReport>(m, "NativeConcolicReport")
      .def_ro("module", &NativeConcolicReport::module)
      .def_ro("nodes_emitted", &NativeConcolicReport::nodes_emitted)
      .def_ro("unique_nodes", &NativeConcolicReport::unique_nodes)
      .def_ro("unique_vstates", &NativeConcolicReport::unique_vstates)
      .def_ro("external_calls", &NativeConcolicReport::external_calls)
      .def_ro("vm_exits", &NativeConcolicReport::vm_exits)
      .def_ro("merge_widens", &NativeConcolicReport::merge_widens)
      .def_ro("fastfails", &NativeConcolicReport::fastfails)
      .def_ro("split_cap_hits", &NativeConcolicReport::split_cap_hits)
      .def_ro("revisit_cap_hits", &NativeConcolicReport::revisit_cap_hits)
      .def_ro("max_nodes_hits", &NativeConcolicReport::max_nodes_hits)
      .def_ro("vip_symbolized", &NativeConcolicReport::vip_symbolized)
      .def_ro("first_vip_lost_va", &NativeConcolicReport::first_vip_lost_va)
      .def_ro("first_rsp_lost_va", &NativeConcolicReport::first_rsp_lost_va)
      .def_prop_ro("places", [](const NativeConcolicReport& r) { return vec_to_tuple(r.places); })
      .def_prop_ro("edges", [](const NativeConcolicReport& r) { return vec_to_tuple(r.edges); })
      .def_prop_ro("unresolved_sites", [](const NativeConcolicReport& r) { return vec_to_tuple(r.unresolved_sites); })
      .def_prop_ro("jump_indirect_sites",
                   [](const NativeConcolicReport& r) { return vec_to_tuple(r.jump_indirect_sites); })
      .def_prop_ro("ret_sites", [](const NativeConcolicReport& r) { return vec_to_tuple(r.ret_sites); })
      .def_prop_ro("unknown_apis", [](const NativeConcolicReport& r) { return vec_to_tuple(r.unknown_apis); })
      .def_ro("resolved_indirect", &NativeConcolicReport::resolved_indirect)
      .def_ro("walk_profile", &NativeConcolicReport::walk_profile)
      .def_prop_ro("dirty_blocks", [](const NativeConcolicReport& r) { return vec_to_tuple(r.dirty_blocks); })
      .def_ro("session", &NativeConcolicReport::session);

  nb::class_<NativeIndirectResolveReport>(m, "NativeIndirectResolveReport")
      .def_ro("cfg", &NativeIndirectResolveReport::cfg)
      .def_ro("module", &NativeIndirectResolveReport::module)
      .def_ro("resolved_edges", &NativeIndirectResolveReport::resolved_edges)
      .def_prop_ro("diagnostics", &NativeIndirectResolveReport::diagnostics_dict)
      .def_ro("iterations", &NativeIndirectResolveReport::iterations);

  // -------------------------------------------------------------------------
  // Core Engine Classes: OverlayMap, LiftedModule, Project
  // -------------------------------------------------------------------------

  nb::class_<karyo::OverlayMap>(m, "OverlayMap")
      .def(nb::init<>())
      .def("clone", &karyo::OverlayMap::clone)
      .def(
          "add_region",
          [](karyo::OverlayMap& ov, karyo::VA va, nb::handle data, int mut, std::string label) {
            ov.add_region(va, from_py_bytes(data), static_cast<karyo::MemoryMutability>(mut), std::move(label));
          },
          nb::arg("va"), nb::arg("data"), nb::arg("mutability") = 0, nb::arg("label") = "")
      .def("mark_const", &karyo::OverlayMap::mark_const_range, nb::arg("va"), nb::arg("size"),
           nb::arg("label") = "const_mark")
      .def("mark_mutable", &karyo::OverlayMap::mark_mutable_range, nb::arg("va"), nb::arg("size"),
           nb::arg("label") = "mutable_mark")
      .def("mark_volatile", &karyo::OverlayMap::mark_volatile_range, nb::arg("va"), nb::arg("size"),
           nb::arg("label") = "volatile_mark")
      .def(
          "read",
          [](const karyo::OverlayMap& ov, karyo::VA va, size_t size) -> std::optional<nb::bytes> {
            auto b = ov.read(va, size);
            if (!b) return std::nullopt;
            return to_py_bytes(*b);
          },
          nb::arg("va"), nb::arg("size"))
      .def("read_const_uint", &karyo::OverlayMap::read_const_uint, nb::arg("va"), nb::arg("width"))
      .def("is_constant", &karyo::OverlayMap::is_constant, nb::arg("va"), nb::arg("size") = 1)
      .def(
          "find_bytes",
          [](const karyo::OverlayMap& ov, nb::handle pattern, std::optional<karyo::VA> start_va,
             std::optional<karyo::VA> end_va,
             size_t max_hits) { return ov.find_bytes(from_py_bytes(pattern), start_va, end_va, max_hits); },
          nb::arg("pattern"), nb::arg("start_va") = std::nullopt, nb::arg("end_va") = std::nullopt,
          nb::arg("max_hits") = 4096)
      .def("find_pattern", &karyo::OverlayMap::find_pattern, nb::arg("pattern"), nb::arg("start_va") = std::nullopt,
           nb::arg("end_va") = std::nullopt, nb::arg("max_hits") = 4096);

  nb::class_<karyo::LiftedModule>(m, "LiftedModule")
      .def_static(
          "from_bitcode",
          [](nb::handle data, const std::string& arch, karyo::VA entry_va) {
            return std::shared_ptr<karyo::LiftedModule>(
                karyo::LiftedModule::from_bitcode(from_py_bytes(data), parse_arch(arch), entry_va));
          },
          nb::arg("bitcode"), nb::arg("arch") = "x86_64", nb::arg("entry_va") = 0)
      .def_static(
          "from_ir",
          [](const std::string& ir_text, const std::string& arch, karyo::VA entry_va) {
            return std::shared_ptr<karyo::LiftedModule>(
                karyo::LiftedModule::from_ir(ir_text, parse_arch(arch), entry_va));
          },
          nb::arg("ir_text"), nb::arg("arch") = "x86_64", nb::arg("entry_va") = 0)
      .def_static(
          "from_ir_like",
          [](const karyo::LiftedModule& orig, const std::string& ir_text) {
            return std::shared_ptr<karyo::LiftedModule>(karyo::LiftedModule::from_ir_like(orig, ir_text));
          },
          nb::arg("orig"), nb::arg("ir_text"))
      .def("ir_string", [](const karyo::LiftedModule& mod) { return py_str_lossy(mod.to_ir_string()); })
      .def("bitcode", [](const karyo::LiftedModule& mod) { return to_py_bytes(mod.to_bitcode()); })
      .def("clone", [](const karyo::LiftedModule& m) { return std::shared_ptr<karyo::LiftedModule>(m.clone()); })
      .def("link", &karyo::LiftedModule::link, nb::arg("other"), nb::arg("internalize") = false,
           nb::arg("always_inline") = false)
      .def("image_bounds",
           [](const karyo::LiftedModule& mod) { return std::make_pair(mod.image_base(), mod.image_end()); })
      .def("external_call_targets", &karyo::LiftedModule::external_call_targets)
      .def("metrics", &karyo::LiftedModule::metrics)
      .def("extern_symbols",
           [](const karyo::LiftedModule& mod) {
             nb::dict d;
             for (const auto& [nm, va] : mod.extern_symbols())
               d[py_str_lossy(nm)] = va;
             return d;
           })
      .def("verify",
           [](const karyo::LiftedModule& mod) {
             std::string err;
             bool ok = mod.verify(&err);
             return nb::make_tuple(ok, py_str_lossy(err));
           })
      .def(
          "emit_coff",
          [](const karyo::LiftedModule& mod, bool allow_preview, const karyo::OverlayMap* embed_const_overlay) {
            return to_py_bytes(mod.emit_coff_object(allow_preview, embed_const_overlay));
          },
          nb::arg("allow_preview") = false, nb::arg("embed_const_overlay").none() = nullptr)
      .def_prop_ro("is_trace_slice", &karyo::LiftedModule::is_trace_slice)
      .def(
          "inspect_blocks",
          [](const karyo::LiftedModule& mod, std::optional<uint64_t> ir_version) {
            auto blocks = mod.inspect_blocks();
            if (ir_version.has_value()) {
              for (auto& b : blocks) {
                for (auto& ins : b.insts)
                  ins.ir_version = ir_version;
              }
            }
            return blocks;
          },
          nb::arg("ir_version") = std::nullopt)
      .def(
          "fold_load_const",
          [](karyo::LiftedModule& mod, uint32_t bb, uint32_t inst, nb::handle val) {
            return mod.fold_load_const(bb, inst,
                                       py_to_const_u64_mask(val, "fold_load_const requires an integer value"));
          },
          nb::arg("bb_index"), nb::arg("inst_index"), nb::arg("value"))
      .def("fold_table_load", &karyo::LiftedModule::fold_table_load, nb::arg("bb_index"), nb::arg("inst_index"),
           nb::arg("base_va"), nb::arg("lo"), nb::arg("hi"), nb::arg("overlay"), nb::arg("require_const") = false)
      .def(
          "replace_uses_with_const",
          [](karyo::LiftedModule& mod, uint32_t bb, uint32_t inst, nb::handle val, bool erase_if_unused) {
            return mod.replace_uses_with_const(
                bb, inst, py_to_const_u64_mask(val, "replace_uses_with_const requires an integer value"),
                erase_if_unused);
          },
          nb::arg("bb_index"), nb::arg("inst_index"), nb::arg("value"), nb::arg("erase_if_unused") = true)
      .def("erase_if_dead", &karyo::LiftedModule::erase_if_dead, nb::arg("bb_index"), nb::arg("inst_index"))
      .def(
          "replace_indirect_br",
          [](karyo::LiftedModule& mod, uint32_t bb, uint32_t inst, const std::map<uint64_t, std::string>& cases,
             const std::string& default_block) {
            std::vector<std::pair<uint64_t, std::string>> vec(cases.begin(), cases.end());
            return mod.replace_indirect_br(bb, inst, vec, default_block);
          },
          nb::arg("bb_index"), nb::arg("inst_index"), nb::arg("cases"), nb::arg("default_block") = "")
      .def("redirect_branch", &karyo::LiftedModule::redirect_branch, nb::arg("bb_index"), nb::arg("inst_index"),
           nb::arg("old_succ"), nb::arg("new_succ"))
      .def("eval_boolean_cone", &karyo::LiftedModule::eval_boolean_cone, nb::arg("bb_index"), nb::arg("inst_index"),
           nb::arg("strict_01") = true, nb::arg("max_leaves") = 14)
      .def("dominates", &karyo::LiftedModule::dominates, nb::arg("bb_a"), nb::arg("bb_b"))
      .def("fold_icmp", &karyo::LiftedModule::fold_icmp, nb::arg("bb_index"), nb::arg("inst_index"), nb::arg("value"))
      .def("apply_transaction", &karyo::LiftedModule::apply_transaction, nb::arg("ops"))
      .def("replace_symbol_addr", &karyo::LiftedModule::replace_symbol_addr, nb::arg("bb_index"), nb::arg("inst_index"),
           nb::arg("symbol_name"), nb::arg("erase_if_unused") = true)
      .def("fold_branch", &karyo::LiftedModule::fold_branch, nb::arg("bb_index"), nb::arg("inst_index"),
           nb::arg("take_true"))
      .def("prune_switch_default", &karyo::LiftedModule::prune_switch_default, nb::arg("bb_index"),
           nb::arg("inst_index"), nb::arg("fallback_case_val") = std::nullopt)
      .def("prune_covered_switches", &karyo::LiftedModule::prune_covered_switches)
      .def(
          "canonicalize_constant_calls",
          [](karyo::LiftedModule& mod, std::optional<std::vector<std::pair<karyo::VA, karyo::VA>>> ranges) {
            return mod.canonicalize_constant_calls(ranges.value_or(std::vector<std::pair<karyo::VA, karyo::VA>>{}));
          },
          nb::arg("va_ranges") = std::nullopt)
      .def("split_overlapping_allocas", &karyo::LiftedModule::split_overlapping_allocas)
      .def(
          "fold_overlay",
          [](karyo::LiftedModule& mod, const karyo::OverlayMap& ov, bool trust_const) {
            return karyo::passes::fold_overlay_constants(mod.module(), mod.arch(), ov, trust_const);
          },
          nb::arg("overlay"), nb::arg("trust_const") = false)
      .def(
          "fold_luts",
          [](karyo::LiftedModule& mod, const karyo::OverlayMap* ov, uint32_t max_combos, bool trust_const) {
            return karyo::passes::fold_luts(mod.module(), mod.arch(), ov, max_combos, nullptr, trust_const);
          },
          nb::arg("overlay").none() = nullptr, nb::arg("max_combos") = 65536, nb::arg("trust_const") = false)
      .def("promote_stack",
           [](karyo::LiftedModule& mod) { return karyo::passes::promote_stack(mod.module(), mod.arch()); })
      .def("cleanup_partial_regs",
           [](karyo::LiftedModule& mod) { return karyo::passes::cleanup_partial_regs(mod.module()); })
      .def("find_dispatchers",
           [](const karyo::LiftedModule& mod) { return karyo::passes::find_dispatchers(mod.module()); })
      .def(
          "diagnose_indirect_sites",
          [](const karyo::LiftedModule& mod, const karyo::OverlayMap* ov, uint64_t site_id) {
            return karyo::ir::diagnose_indirect_sites(mod.module(), mod.arch(), ov, site_id);
          },
          nb::arg("overlay").none() = nullptr, nb::arg("site_id") = 0)
      .def(
          "inspect_global_memory",
          [](const karyo::LiftedModule& mod, const karyo::OverlayMap* ov, uint64_t cluster_gap_bytes) {
            return karyo::ir::inspect_global_memory(mod.module(), mod.arch(), ov, cluster_gap_bytes);
          },
          nb::arg("overlay").none() = nullptr, nb::arg("cluster_gap_bytes") = 64)
      .def(
          "diagnose_residual_loads",
          [](const karyo::LiftedModule& mod, const karyo::OverlayMap* ov, size_t max_examples) {
            return karyo::ir::diagnose_residual_loads(mod.module(), mod.arch(), ov, max_examples);
          },
          nb::arg("overlay").none() = nullptr, nb::arg("max_examples") = 8)
      .def(
          "specialize_paths",
          [](karyo::LiftedModule& mod, std::optional<std::vector<std::string>> target_blocks,
             std::optional<std::vector<std::string>> state_phis, uint32_t max_hops, uint32_t max_iters,
             const karyo::OverlayMap* ov) {
            karyo::PathSpecializeOptions opts;
            if (target_blocks) opts.target_blocks = std::move(*target_blocks);
            if (state_phis) opts.state_phis = std::move(*state_phis);
            opts.max_hops = max_hops;
            opts.max_iters = max_iters;
            return karyo::passes::specialize_paths(mod.module(), mod.arch(), opts, ov);
          },
          nb::arg("target_blocks") = std::nullopt, nb::arg("state_phis") = std::nullopt, nb::arg("max_hops") = 24,
          nb::arg("max_iters") = 64, nb::arg("overlay").none() = nullptr)
      .def("simplify_mba", [](karyo::LiftedModule& mod) { return karyo::passes::simplify_mba(mod.module()); })
      .def("propagate_branch_conditions",
           [](karyo::LiftedModule& mod) { return karyo::passes::propagate_branch_conditions(mod.module()); })
      .def("propagate_finite_sets",
           [](karyo::LiftedModule& mod) { return karyo::passes::propagate_finite_sets(mod.module()); })
      .def("fold_flag_compares",
           [](karyo::LiftedModule& mod) { return karyo::passes::fold_flag_compares(mod.module()); })
      .def("localize_stack_frame",
           [](karyo::LiftedModule& mod) { return karyo::passes::localize_stack_frame(mod.module(), mod.arch()); })
      .def("compact_stack_frame", &karyo::LiftedModule::compact_stack_frame)
      .def(
          "simplify_mba_cobra",
          [](karyo::LiftedModule& mod, bool verify_smt, uint32_t max_vars, uint32_t min_ast_size,
             uint32_t total_timeout_ms, uint32_t max_exprs) {
            nb::gil_scoped_release rel;
            return karyo::passes::simplify_mba_cobra(mod.module(), verify_smt, max_vars, min_ast_size, total_timeout_ms,
                                                     max_exprs);
          },
          nb::arg("verify_smt") = true, nb::arg("max_vars") = 16, nb::arg("min_ast_size") = 3,
          nb::arg("total_timeout_ms") = 0, nb::arg("max_exprs") = 0)
      .def(
          "fold_opaque_predicates",
          [](karyo::LiftedModule& mod, const karyo::OverlayMap* ov, uint32_t timeout_ms) {
            nb::gil_scoped_release rel;
            return karyo::passes::fold_opaque_predicates(mod.module(), mod.arch(), ov, timeout_ms);
          },
          nb::arg("overlay").none() = nullptr, nb::arg("timeout_ms") = 1000)
      .def(
          "recover_branch_comparisons",
          [](karyo::LiftedModule& mod, const karyo::OverlayMap* ov, uint32_t timeout_ms) {
            nb::gil_scoped_release rel;
            return karyo::passes::recover_branch_comparisons(mod.module(), mod.arch(), ov, timeout_ms);
          },
          nb::arg("overlay").none() = nullptr, nb::arg("timeout_ms") = 1000)
      .def(
          "enumerate_indirect_targets",
          [](const karyo::LiftedModule& mod, const karyo::OverlayMap* ov, uint32_t max_targets, uint32_t timeout_ms) {
            std::vector<karyo::IndirectTargetSet> sets;
            {
              nb::gil_scoped_release rel;
              sets = karyo::SmtEngine::enumerate_indirect_targets(mod, ov, max_targets, timeout_ms);
            }
            nb::list out;
            for (const auto& s : sets) {
              nb::dict d;
              d["insn_va"] = s.insn_va;
              d["block_name"] = py_str_lossy(s.block_name);
              d["targets"] = s.targets;
              d["complete"] = s.complete;
              out.append(std::move(d));
            }
            return out;
          },
          nb::arg("overlay").none() = nullptr, nb::arg("max_targets") = 32, nb::arg("timeout_ms") = 1500)
      .def(
          "resolve_indirect_branches",
          [](karyo::LiftedModule& mod, const karyo::OverlayMap* ov, uint32_t max_targets, uint32_t timeout_ms) {
            nb::gil_scoped_release rel;
            return karyo::passes::resolve_indirect_branches(mod.module(), mod.arch(), ov, max_targets, timeout_ms);
          },
          nb::arg("overlay").none() = nullptr, nb::arg("max_targets") = 32, nb::arg("timeout_ms") = 1500)
      .def(
          "promote_memory_arena",
          [](karyo::LiftedModule& mod, karyo::VA base_va, uint32_t size, const std::string& name, bool zero_init,
             bool assume_isolated, bool thread_private, bool localize_arena_ints) {
            return karyo::passes::promote_memory_arena(mod.module(), mod.arch(), base_va, size, name, zero_init,
                                                       assume_isolated, thread_private, localize_arena_ints);
          },
          nb::arg("base_va"), nb::arg("size"), nb::arg("name") = "karyo_arena", nb::arg("zero_init") = false,
          nb::arg("assume_isolated") = false, nb::arg("thread_private") = false, nb::arg("localize_arena_ints") = false)
      .def(
          "promote_symbolic_stack_window",
          [](karyo::LiftedModule& mod, uint64_t max_window_bytes, uint32_t min_accesses, bool assume_disjoint_bases) {
            return karyo::passes::promote_symbolic_stack_window(mod.module(), mod.arch(), max_window_bytes,
                                                                min_accesses, assume_disjoint_bases);
          },
          nb::arg("max_window_bytes") = 4096, nb::arg("min_accesses") = 2, nb::arg("assume_disjoint_bases") = false)
      .def("cleanup_split_phis",
           [](karyo::LiftedModule& mod) { return karyo::passes::cleanup_split_phis(mod.module()); })
      .def("strip_dead_timing", [](karyo::LiftedModule& mod) { return karyo::passes::strip_dead_timing(mod.module()); })
      .def("strip_site_bundles",
           [](karyo::LiftedModule& mod) { return karyo::passes::strip_site_bundles(mod.module()); })
      .def(
          "set_param_range",
          [](karyo::LiftedModule& mod, uint32_t arg_index, uint64_t lo, uint64_t hi) {
            try {
              mod.set_param_range(arg_index, lo, hi);
            } catch (const std::invalid_argument& e) {
              throw nb::value_error(e.what());
            }
          },
          nb::arg("arg_index"), nb::arg("lo"), nb::arg("hi"))
      .def("stub_open_sites_for_preview", &karyo::LiftedModule::stub_open_sites_for_preview,
           nb::arg("zero_clobber_regs") = false)
      .def(
          "extract_region",
          [](const karyo::LiftedModule& mod, const std::vector<std::string>& block_names,
             const std::string& entry_block, bool capture_live_outs) {
            std::unique_ptr<karyo::LiftedModule> sliced;
            {
              nb::gil_scoped_release rel;
              sliced = mod.extract_region(block_names, entry_block, capture_live_outs);
            }
            return std::shared_ptr<karyo::LiftedModule>(std::move(sliced));
          },
          nb::arg("block_names"), nb::arg("entry_block") = "", nb::arg("capture_live_outs") = true)
      .def(
          "prove_loop_invariants",
          [](karyo::LiftedModule& mod, const std::string& pipeline, const karyo::OverlayMap* ov,
             uint32_t max_loop_blocks, uint32_t max_iters) {
            nb::gil_scoped_release rel;
            return mod.prove_loop_invariants(pipeline, ov, max_loop_blocks, max_iters);
          },
          nb::arg("pipeline") = "", nb::arg("overlay").none() = nullptr, nb::arg("max_loop_blocks") = 16,
          nb::arg("max_iters") = 8)
      .def(
          "run_passes",
          [](karyo::LiftedModule& mod, const std::string& pipe, const karyo::OverlayMap* ov) {
            nb::gil_scoped_release rel;
            return mod.run_passes(pipe, ov);
          },
          nb::arg("pipeline"), nb::arg("overlay").none() = nullptr);

  // -------------------------------------------------------------------------
  // Trace Lifter & Concrete Fork Oracle Types
  // -------------------------------------------------------------------------

  nb::enum_<karyo::TraceEventKind>(m, "TraceEventKind")
      .value("Step", karyo::TraceEventKind::Step)
      .value("PcHit", karyo::TraceEventKind::PcHit)
      .value("Shift", karyo::TraceEventKind::Shift)
      .value("Mul", karyo::TraceEventKind::Mul)
      .value("MemRead", karyo::TraceEventKind::MemRead)
      .value("MemWrite", karyo::TraceEventKind::MemWrite)
      .value("Branch", karyo::TraceEventKind::Branch)
      .value("IndirectJump", karyo::TraceEventKind::IndirectJump);

  m.def("trace_event_bit", &karyo::trace_event_bit, nb::arg("kind"));

  nb::enum_<karyo::InjectKind>(m, "InjectKind")
      .value("Reg", karyo::InjectKind::Reg)
      .value("Mem", karyo::InjectKind::Mem);

  nb::enum_<karyo::CaptureKind>(m, "CaptureKind")
      .value("Reg", karyo::CaptureKind::Reg)
      .value("Mem", karyo::CaptureKind::Mem)
      .value("RegAtPc", karyo::CaptureKind::RegAtPc)
      .value("MemAtPc", karyo::CaptureKind::MemAtPc);

  nb::enum_<karyo::BranchPolicy>(m, "BranchPolicy")
      .value("FreezeConcrete", karyo::BranchPolicy::FreezeConcrete)
      .value("AssertGuard", karyo::BranchPolicy::AssertGuard)
      .value("WarnAndFreeze", karyo::BranchPolicy::WarnAndFreeze)
      .value("StopOnSymBranch", karyo::BranchPolicy::StopOnSymBranch);

  nb::enum_<karyo::MemoryTaintPolicy>(m, "MemoryTaintPolicy")
      .value("ConcreteAddrOnly", karyo::MemoryTaintPolicy::ConcreteAddrOnly)
      .value("TrackByteRange", karyo::MemoryTaintPolicy::TrackByteRange);

  nb::class_<karyo::TraceEvent>(m, "TraceEvent")
      .def(nb::init<>())
      .def_ro("kind", &karyo::TraceEvent::kind)
      .def_ro("step", &karyo::TraceEvent::step)
      .def_ro("pc", &karyo::TraceEvent::pc)
      .def_ro("addr", &karyo::TraceEvent::addr)
      .def_ro("val", &karyo::TraceEvent::val)
      .def_ro("aux", &karyo::TraceEvent::aux)
      .def_ro("width_bytes", &karyo::TraceEvent::width_bytes)
      .def_ro("is_tainted", &karyo::TraceEvent::is_tainted)
      .def_ro("branch_taken", &karyo::TraceEvent::branch_taken);

  nb::class_<karyo::TraceObserverSpec>(m, "TraceObserverSpec")
      .def(nb::init<>())
      .def_rw("event_mask", &karyo::TraceObserverSpec::event_mask)
      .def_rw("watch_pcs", &karyo::TraceObserverSpec::watch_pcs);

  nb::class_<karyo::ShiftSample>(m, "ShiftSample")
      .def_ro("step", &karyo::ShiftSample::step)
      .def_ro("pc", &karyo::ShiftSample::pc)
      .def_ro("amount", &karyo::ShiftSample::amount)
      .def_ro("is_right", &karyo::ShiftSample::is_right)
      .def_ro("is_signed", &karyo::ShiftSample::is_signed)
      .def_ro("src", &karyo::ShiftSample::src)
      .def_ro("width_bytes", &karyo::ShiftSample::width_bytes);

  nb::class_<karyo::MulCluster>(m, "MulCluster")
      .def_ro("start_step", &karyo::MulCluster::start_step)
      .def_ro("end_step", &karyo::MulCluster::end_step)
      .def_ro("mul_count", &karyo::MulCluster::mul_count)
      .def_ro("first_pc", &karyo::MulCluster::first_pc);

  nb::class_<karyo::MemAccessSummary>(m, "MemAccessSummary")
      .def_ro("min_addr", &karyo::MemAccessSummary::min_addr)
      .def_ro("max_addr", &karyo::MemAccessSummary::max_addr)
      .def_ro("reads", &karyo::MemAccessSummary::reads)
      .def_ro("writes", &karyo::MemAccessSummary::writes);

  nb::class_<karyo::TraceObservationReport>(m, "TraceObservationReport")
      .def_ro("steps_executed", &karyo::TraceObservationReport::steps_executed)
      .def_ro("unique_pcs", &karyo::TraceObservationReport::unique_pcs)
      .def_ro("final_pc", &karyo::TraceObservationReport::final_pc)
      .def_prop_ro("stop_reason", [](const karyo::TraceObservationReport& r) { return py_str_lossy(r.stop_reason); })
      .def_prop_ro("error", [](const karyo::TraceObservationReport& r) { return py_str_lossy(r.error); })
      .def_ro("final_regs", &karyo::TraceObservationReport::final_regs)
      .def_ro("shifts", &karyo::TraceObservationReport::shifts)
      .def_ro("mul_clusters", &karyo::TraceObservationReport::mul_clusters)
      .def_ro("pc_hit_counts", &karyo::TraceObservationReport::pc_hit_counts)
      .def_ro("mem_summary", &karyo::TraceObservationReport::mem_summary)
      .def_ro("custom_events", &karyo::TraceObservationReport::custom_events);

  nb::class_<karyo::InjectSpec>(m, "InjectSpec")
      .def(nb::init<>())
      .def(
          "__init__",
          [](karyo::InjectSpec* self, std::string name, karyo::InjectKind kind, std::string reg_name, karyo::VA addr,
             uint32_t bit_width, nb::object concrete_value, bool override_snapshot) {
            uint64_t val = 0;
            bool ovr = override_snapshot;
            if (!concrete_value.is_none()) {
              val = py_to_u64_mask(concrete_value);
              ovr = true;
            }
            new (self) karyo::InjectSpec{};
            self->name = std::move(name);
            self->kind = kind;
            self->reg_name = std::move(reg_name);
            self->addr = addr;
            self->bit_width = bit_width;
            self->concrete_value = val;
            self->override_snapshot = ovr;
          },
          nb::arg("name"), nb::arg("kind") = karyo::InjectKind::Reg, nb::arg("reg_name") = "", nb::arg("addr") = 0,
          nb::arg("bit_width") = 64, nb::arg("concrete_value") = nb::none(), nb::arg("override_snapshot") = false)
      .def_rw("name", &karyo::InjectSpec::name)
      .def_rw("kind", &karyo::InjectSpec::kind)
      .def_rw("reg_name", &karyo::InjectSpec::reg_name)
      .def_rw("addr", &karyo::InjectSpec::addr)
      .def_rw("bit_width", &karyo::InjectSpec::bit_width)
      .def_rw("concrete_value", &karyo::InjectSpec::concrete_value)
      .def_rw("override_snapshot", &karyo::InjectSpec::override_snapshot)
      .def_rw("at_step", &karyo::InjectSpec::at_step)
      .def_rw("at_pc", &karyo::InjectSpec::at_pc)
      .def_rw("at_pc_hit", &karyo::InjectSpec::at_pc_hit)
      .def_rw("xor_delta", &karyo::InjectSpec::xor_delta)
      .def_static(
          "reg",
          [](std::string name, std::string reg_name, uint32_t bit_width, nb::object concrete_value) {
            karyo::InjectSpec s;
            s.name = std::move(name);
            s.kind = karyo::InjectKind::Reg;
            s.reg_name = std::move(reg_name);
            s.bit_width = bit_width;
            if (!concrete_value.is_none()) {
              s.concrete_value = py_to_u64_mask(concrete_value);
              s.override_snapshot = true;
            }
            return s;
          },
          nb::arg("name"), nb::arg("reg_name"), nb::arg("bit_width") = 64, nb::arg("concrete_value") = nb::none())
      .def_static(
          "mem",
          [](std::string name, karyo::VA addr, uint32_t bit_width, nb::object concrete_value) {
            karyo::InjectSpec s;
            s.name = std::move(name);
            s.kind = karyo::InjectKind::Mem;
            s.addr = addr;
            s.bit_width = bit_width;
            if (!concrete_value.is_none()) {
              s.concrete_value = py_to_u64_mask(concrete_value);
              s.override_snapshot = true;
            }
            return s;
          },
          nb::arg("name"), nb::arg("addr"), nb::arg("bit_width") = 64, nb::arg("concrete_value") = nb::none());

  nb::class_<karyo::CaptureSpec>(m, "CaptureSpec")
      .def(nb::init<>())
      .def(
          "__init__",
          [](karyo::CaptureSpec* self, std::string name, karyo::CaptureKind kind, std::string reg_name, karyo::VA addr,
             uint32_t bit_width) {
            new (self) karyo::CaptureSpec{};
            self->name = std::move(name);
            self->kind = kind;
            self->reg_name = std::move(reg_name);
            self->addr = addr;
            self->bit_width = bit_width;
          },
          nb::arg("name"), nb::arg("kind") = karyo::CaptureKind::Reg, nb::arg("reg_name") = "", nb::arg("addr") = 0,
          nb::arg("bit_width") = 64)
      .def_rw("name", &karyo::CaptureSpec::name)
      .def_rw("kind", &karyo::CaptureSpec::kind)
      .def_rw("reg_name", &karyo::CaptureSpec::reg_name)
      .def_rw("addr", &karyo::CaptureSpec::addr)
      .def_rw("bit_width", &karyo::CaptureSpec::bit_width)
      .def_rw("at_pc", &karyo::CaptureSpec::at_pc)
      .def_rw("at_pc_hit", &karyo::CaptureSpec::at_pc_hit)
      .def_rw("min_step", &karyo::CaptureSpec::min_step)
      .def_static(
          "reg",
          [](std::string name, std::string reg_name, uint32_t bit_width) {
            karyo::CaptureSpec c;
            c.name = std::move(name);
            c.kind = karyo::CaptureKind::Reg;
            c.reg_name = std::move(reg_name);
            c.bit_width = bit_width;
            return c;
          },
          nb::arg("name"), nb::arg("reg_name"), nb::arg("bit_width") = 64)
      .def_static(
          "mem",
          [](std::string name, karyo::VA addr, uint32_t bit_width) {
            karyo::CaptureSpec c;
            c.name = std::move(name);
            c.kind = karyo::CaptureKind::Mem;
            c.addr = addr;
            c.bit_width = bit_width;
            return c;
          },
          nb::arg("name"), nb::arg("addr"), nb::arg("bit_width") = 64);

  nb::class_<karyo::TraceStopSpec>(m, "TraceStopSpec")
      .def(
          "__init__",
          [](karyo::TraceStopSpec* self, uint64_t max_steps, std::vector<karyo::VA> stop_pcs, uint64_t stop_pc_hit,
             std::optional<karyo::VA> stop_on_write_addr, uint64_t stop_on_write_hit) {
            new (self) karyo::TraceStopSpec{max_steps, std::move(stop_pcs), stop_pc_hit, stop_on_write_addr,
                                            stop_on_write_hit};
          },
          nb::arg("max_steps") = 5000000, nb::arg("stop_pcs") = std::vector<karyo::VA>{}, nb::arg("stop_pc_hit") = 1,
          nb::arg("stop_on_write_addr") = std::nullopt, nb::arg("stop_on_write_hit") = 1)
      .def_rw("max_steps", &karyo::TraceStopSpec::max_steps)
      .def_rw("stop_pcs", &karyo::TraceStopSpec::stop_pcs)
      .def_rw("stop_pc_hit", &karyo::TraceStopSpec::stop_pc_hit)
      .def_rw("stop_on_write_addr", &karyo::TraceStopSpec::stop_on_write_addr)
      .def_rw("stop_on_write_hit", &karyo::TraceStopSpec::stop_on_write_hit);

  nb::class_<karyo::TraceLiftOptions>(m, "TraceLiftOptions", nb::type_slots(trace_lift_opts_gc_slots),
                                      nb::is_weak_referenceable())
      .def(nb::init<>())
      .def_rw("injects", &karyo::TraceLiftOptions::injects)
      .def_rw("captures", &karyo::TraceLiftOptions::captures)
      .def_rw("stop", &karyo::TraceLiftOptions::stop)
      .def_rw("branch_policy", &karyo::TraceLiftOptions::branch_policy)
      .def_rw("mem_policy", &karyo::TraceLiftOptions::mem_policy)
      .def_rw("optimize_ir", &karyo::TraceLiftOptions::optimize_ir)
      .def_rw("function_name", &karyo::TraceLiftOptions::function_name)
      .def_rw("collect_builtin_observers", &karyo::TraceLiftOptions::collect_builtin_observers)
      .def_rw("observer", &karyo::TraceLiftOptions::observer)
      .def_rw("max_tainted_ops", &karyo::TraceLiftOptions::max_tainted_ops)
      .def_prop_rw(
          "pc_hooks", [](const karyo::TraceLiftOptions& o) { return clone_pc_hooks_for_py(o.pc_hooks); },
          [](karyo::TraceLiftOptions& o, nb::handle v) { o.pc_hooks = parse_pc_hooks(v); });

  nb::class_<karyo::TaintedBranchSite>(m, "TaintedBranchSite")
      .def_ro("step", &karyo::TaintedBranchSite::step)
      .def_ro("pc", &karyo::TaintedBranchSite::pc)
      .def_ro("concrete_taken", &karyo::TaintedBranchSite::concrete_taken)
      .def_prop_ro("reason", [](const karyo::TaintedBranchSite& s) { return py_str_lossy(s.reason); });

  nb::class_<karyo::TraceLiftStats>(m, "TraceLiftStats")
      .def_ro("steps_executed", &karyo::TraceLiftStats::steps_executed)
      .def_ro("unique_pcs", &karyo::TraceLiftStats::unique_pcs)
      .def_ro("cold_lifts", &karyo::TraceLiftStats::cold_lifts)
      .def_ro("pcode_ops_executed", &karyo::TraceLiftStats::pcode_ops_executed)
      .def_ro("tainted_ops_emitted", &karyo::TraceLiftStats::tainted_ops_emitted)
      .def_ro("tainted_branches", &karyo::TraceLiftStats::tainted_branches)
      .def_ro("tainted_mem_addrs", &karyo::TraceLiftStats::tainted_mem_addrs)
      .def_ro("inject_hits", &karyo::TraceLiftStats::inject_hits)
      .def_ro("lift_ms", &karyo::TraceLiftStats::lift_ms)
      .def_ro("step_ms", &karyo::TraceLiftStats::step_ms)
      .def_ro("opt_ms", &karyo::TraceLiftStats::opt_ms);

  nb::class_<NativeTraceLiftResult>(m, "TraceLiftResult")
      .def_ro("ok", &NativeTraceLiftResult::ok)
      .def_prop_ro("error", [](const NativeTraceLiftResult& r) { return py_str_lossy(r.error); })
      .def_prop_ro("stop_reason", [](const NativeTraceLiftResult& r) { return py_str_lossy(r.stop_reason); })
      .def_ro("final_pc", &NativeTraceLiftResult::final_pc)
      .def_ro("module", &NativeTraceLiftResult::module)
      .def_ro("concrete_outputs", &NativeTraceLiftResult::concrete_outputs)
      .def_prop_ro("tainted_branches", [](const NativeTraceLiftResult& r) { return vec_to_tuple(r.tainted_branches); })
      .def_ro("stats", &NativeTraceLiftResult::stats)
      .def_ro("observations", &NativeTraceLiftResult::observations);

  nb::class_<karyo::TtdMemEvent>(m, "TtdMemEvent")
      .def_ro("step", &karyo::TtdMemEvent::step)
      .def_ro("pc", &karyo::TtdMemEvent::pc)
      .def_ro("addr", &karyo::TtdMemEvent::addr)
      .def_ro("size", &karyo::TtdMemEvent::size)
      .def_ro("old_value", &karyo::TtdMemEvent::old_value)
      .def_ro("new_value", &karyo::TtdMemEvent::new_value)
      .def_ro("is_write", &karyo::TtdMemEvent::is_write)
      .def_ro("from_host_hook", &karyo::TtdMemEvent::from_host_hook)
      .def_ro("regs", &karyo::TtdMemEvent::regs);

  nb::class_<karyo::TtdPcEvent>(m, "TtdPcEvent")
      .def_ro("step", &karyo::TtdPcEvent::step)
      .def_ro("pc", &karyo::TtdPcEvent::pc)
      .def_ro("regs", &karyo::TtdPcEvent::regs);

  nb::class_<karyo::TtdStateSnapshot>(m, "TtdStateSnapshot")
      .def_prop_ro("arch", [](const karyo::TtdStateSnapshot& s) { return std::string(karyo::arch_name(s.arch)); })
      .def_ro("step", &karyo::TtdStateSnapshot::step)
      .def_ro("entry_pc", &karyo::TtdStateSnapshot::entry_pc)
      .def_ro("regs", &karyo::TtdStateSnapshot::regs)
      .def_ro("memory", &karyo::TtdStateSnapshot::memory)
      .def_prop_ro("cpuid", [](const karyo::TtdStateSnapshot& s) { return cpuid_map_to_py_dict(s.cpuid); })
      .def_prop_ro("bp_hits", [](const karyo::TtdStateSnapshot& s) { return vec_to_tuple(s.bp_hits); });

  nb::class_<karyo::TtdReplayHookSummary>(m, "TtdReplayHookSummary")
      .def_ro("step", &karyo::TtdReplayHookSummary::step)
      .def_ro("pc", &karyo::TtdReplayHookSummary::pc)
      .def_ro("next_pc", &karyo::TtdReplayHookSummary::next_pc)
      .def_ro("step_advance", &karyo::TtdReplayHookSummary::step_advance)
      .def_ro("is_exception", &karyo::TtdReplayHookSummary::is_exception)
      .def_ro("is_redirect", &karyo::TtdReplayHookSummary::is_redirect)
      .def_ro("is_nondet_insn", &karyo::TtdReplayHookSummary::is_nondet_insn)
      .def_prop_ro("label", [](const karyo::TtdReplayHookSummary& s) { return py_str_lossy(s.label); })
      .def_ro("reg_writes", &karyo::TtdReplayHookSummary::reg_writes)
      .def_prop_ro("mem_writes", [](const karyo::TtdReplayHookSummary& s) {
        nb::list out;
        for (const auto& [va, bytes] : s.mem_writes)
          out.append(nb::make_tuple(va, to_py_bytes(bytes)));
        return out;
      });

  nb::class_<karyo::TtdForkOptions>(m, "TtdForkOptions", nb::type_slots(ttd_fork_opts_gc_slots),
                                    nb::is_weak_referenceable())
      .def(nb::init<>())
      .def_prop_rw(
          "reg_overrides", [](const karyo::TtdForkOptions& o) { return o.reg_overrides; },
          [](karyo::TtdForkOptions& o, nb::handle v) { o.reg_overrides = parse_reg_map(v); })
      .def_prop_rw(
          "mem_overrides", [](const karyo::TtdForkOptions& o) { return mem_overrides_to_py_dict(o.mem_overrides); },
          [](karyo::TtdForkOptions& o, nb::handle v) { o.mem_overrides = parse_mem_overrides(v); })
      .def_rw("stop_va", &karyo::TtdForkOptions::stop_va)
      .def_rw("max_insns", &karyo::TtdForkOptions::max_insns)
      .def_rw("checkpoint_interval", &karyo::TtdForkOptions::checkpoint_interval)
      .def_rw("replace_pc_hooks", &karyo::TtdForkOptions::replace_pc_hooks)
      .def_prop_rw(
          "pc_hooks", [](const karyo::TtdForkOptions& o) { return clone_pc_hooks_for_py(o.pc_hooks); },
          [](karyo::TtdForkOptions& o, nb::handle v) {
            o.pc_hooks = parse_pc_hooks(v);
            o.replace_pc_hooks = !v.is_none();
          })
      .def_prop_rw(
          "win32_env",
          [](const karyo::TtdForkOptions& o) -> std::optional<karyo::Win32EnvConfig> { return o.win32_env; },
          [](karyo::TtdForkOptions& o, nb::handle v) { o.win32_env = parse_win32_env_opt(v); });

  nb::class_<karyo::TtdRecordOptions>(m, "TtdRecordOptions", nb::type_slots(ttd_record_opts_gc_slots),
                                      nb::is_weak_referenceable())
      .def(nb::init<>())
      .def_rw("emu", &karyo::TtdRecordOptions::emu)
      .def_rw("checkpoint_interval", &karyo::TtdRecordOptions::checkpoint_interval)
      .def_rw("max_memory_mb", &karyo::TtdRecordOptions::max_memory_mb)
      .def_rw("concrete_tsc_base", &karyo::TtdRecordOptions::concrete_tsc_base)
      .def_rw("concrete_tsc_stride", &karyo::TtdRecordOptions::concrete_tsc_stride)
      .def_rw("rdrand_seed", &karyo::TtdRecordOptions::rdrand_seed)
      .def_rw("compress_checkpoints", &karyo::TtdRecordOptions::compress_checkpoints)
      .def_rw("index_reads", &karyo::TtdRecordOptions::index_reads);

  nb::class_<karyo::TraceSnapshot>(m, "TraceSnapshot")
      .def(nb::init<>())
      .def_prop_rw(
          "arch", [](const karyo::TraceSnapshot& s) { return std::string(karyo::arch_name(s.arch)); },
          [](karyo::TraceSnapshot& s, const std::string& a) { s.arch = parse_arch(a); })
      .def_rw("entry_pc", &karyo::TraceSnapshot::entry_pc)
      .def_prop_rw(
          "regs", [](const karyo::TraceSnapshot& s) { return s.regs; },
          [](karyo::TraceSnapshot& s, nb::handle v) { s.regs = parse_reg_map(v); })
      .def_rw("memory", &karyo::TraceSnapshot::memory)
      .def_rw("tags", &karyo::TraceSnapshot::tags)
      .def_prop_rw(
          "cpuid", [](const karyo::TraceSnapshot& s) { return cpuid_map_to_py_dict(s.cpuid); },
          [](karyo::TraceSnapshot& s, nb::handle v) { s.cpuid = parse_cpuid_map(v, "cpuid"); })
      .def_prop_ro("bp_hits", [](const karyo::TraceSnapshot& s) { return vec_to_tuple(s.bp_hits); })
      .def("clone",
           [](const karyo::TraceSnapshot& s) {
             karyo::TraceSnapshot out;
             out.arch = s.arch;
             out.entry_pc = s.entry_pc;
             out.regs = s.regs;
             out.memory = s.memory.clone();
             out.tags = s.tags;
             out.cpuid = s.cpuid;
             out.bp_hits = s.bp_hits;
             return out;
           })
      .def_static(
          "from_emulation",
          [](const karyo::Project& proj, const karyo::EmulationResult& emu, const karyo::OverlayMap* base_ov) {
            return karyo::TraceSnapshot::from_emulation(proj.image(), emu, base_ov);
          },
          nb::arg("project"), nb::arg("emu"), nb::arg("base_overlay").none() = nullptr)
      .def_static(
          "from_ttd", [](const karyo::TtdStateSnapshot& ttd_snap) { return karyo::TraceSnapshot::from_ttd(ttd_snap); },
          nb::arg("ttd_snap"));

  nb::class_<karyo::TtdSession>(m, "TtdSession", nb::type_slots(ttd_session_gc_slots), nb::is_weak_referenceable())
      .def_prop_ro("arch", [](const karyo::TtdSession& s) { return std::string(karyo::arch_name(s.arch())); })
      .def_prop_ro("entry_pc", &karyo::TtdSession::entry_pc)
      .def_prop_ro("final_pc", &karyo::TtdSession::final_pc)
      .def_prop_ro("total_steps", &karyo::TtdSession::total_steps)
      .def_prop_ro("current_step", &karyo::TtdSession::current_step)
      .def_prop_ro("checkpoint_count", &karyo::TtdSession::checkpoint_count)
      .def_prop_ro("checkpoint_bytes", &karyo::TtdSession::checkpoint_bytes)
      .def_prop_ro("halted_cleanly", &karyo::TtdSession::halted_cleanly)
      .def_prop_ro("hit_insn_limit", &karyo::TtdSession::hit_insn_limit)
      .def_prop_ro("halted_at_noreturn", &karyo::TtdSession::halted_at_noreturn)
      .def_prop_ro("stop_reason", [](const karyo::TtdSession& s) { return py_str_lossy(s.stop_reason()); })
      .def_prop_ro("error", [](const karyo::TtdSession& s) { return py_str_lossy(s.error()); })
      .def_prop_ro("exit_code", &karyo::TtdSession::exit_code)
      .def_prop_ro("stdout_bytes", [](const karyo::TtdSession& s) { return to_py_bytes(s.stdout_bytes()); })
      .def_prop_ro("stderr_bytes", [](const karyo::TtdSession& s) { return to_py_bytes(s.stderr_bytes()); })
      .def_prop_ro("api_calls", &karyo::TtdSession::api_calls)
      .def_prop_ro("exceptions", &karyo::TtdSession::exceptions)
      .def_prop_ro("bp_hits", &karyo::TtdSession::bp_hits)
      .def(
          "seek",
          [](karyo::TtdSession& s, uint64_t step) {
            nb::gil_scoped_release rel;
            return s.seek(step);
          },
          nb::arg("step"))
      .def(
          "step_forward",
          [](karyo::TtdSession& s, uint64_t n) {
            nb::gil_scoped_release rel;
            return s.step_forward(n);
          },
          nb::arg("n") = 1)
      .def(
          "step_back",
          [](karyo::TtdSession& s, uint64_t n) {
            nb::gil_scoped_release rel;
            return s.step_back(n);
          },
          nb::arg("n") = 1)
      .def("regs",
           [](karyo::TtdSession& s) {
             nb::gil_scoped_release rel;
             return s.regs();
           })
      .def(
          "regs_at",
          [](karyo::TtdSession& s, uint64_t step) {
            nb::gil_scoped_release rel;
            return s.regs_at(step);
          },
          nb::arg("step"))
      .def(
          "read_mem",
          [](karyo::TtdSession& s, karyo::VA va, size_t size, std::optional<uint64_t> step) -> nb::object {
            std::optional<std::vector<uint8_t>> data;
            {
              nb::gil_scoped_release rel;
              data = s.read_mem(va, size, step);
            }
            return data ? nb::object(to_py_bytes(*data)) : nb::none();
          },
          nb::arg("va"), nb::arg("size"), nb::arg("step") = std::nullopt)
      .def(
          "state_snapshot_at",
          [](karyo::TtdSession& s, std::optional<uint64_t> step) {
            nb::gil_scoped_release rel;
            return s.snapshot_at(step);
          },
          nb::arg("step") = std::nullopt)
      .def(
          "snapshot_at",
          [](karyo::TtdSession& s, std::optional<uint64_t> step) {
            nb::gil_scoped_release rel;
            return karyo::TraceSnapshot::from_ttd(s.snapshot_at(step));
          },
          nb::arg("step") = std::nullopt)
      .def(
          "find_bytes",
          [](karyo::TtdSession& s, nb::handle pattern_obj, std::optional<uint64_t> step,
             std::optional<karyo::VA> start_va, std::optional<karyo::VA> end_va, size_t max_hits) {
            auto pat = from_py_bytes(pattern_obj);
            nb::gil_scoped_release rel;
            return s.find_bytes(pat, step, start_va, end_va, max_hits);
          },
          nb::arg("pattern"), nb::arg("step") = std::nullopt, nb::arg("start_va") = std::nullopt,
          nb::arg("end_va") = std::nullopt, nb::arg("max_hits") = 4096)
      .def(
          "find_pattern",
          [](karyo::TtdSession& s, const std::string& pattern, std::optional<uint64_t> step,
             std::optional<karyo::VA> start_va, std::optional<karyo::VA> end_va, size_t max_hits) {
            nb::gil_scoped_release rel;
            return s.find_pattern(pattern, step, start_va, end_va, max_hits);
          },
          nb::arg("pattern"), nb::arg("step") = std::nullopt, nb::arg("start_va") = std::nullopt,
          nb::arg("end_va") = std::nullopt, nb::arg("max_hits") = 4096)
      .def(
          "write_history",
          [](karyo::TtdSession& s, karyo::VA va, size_t size, uint64_t start_step, std::optional<uint64_t> end_step,
             size_t limit, bool capture_regs) {
            nb::gil_scoped_release rel;
            return s.write_history(va, size, start_step, end_step, limit, capture_regs);
          },
          nb::arg("va"), nb::arg("size") = 1, nb::arg("start_step") = 0, nb::arg("end_step") = std::nullopt,
          nb::arg("limit") = 1024, nb::arg("capture_regs") = false)
      .def(
          "last_write",
          [](karyo::TtdSession& s, karyo::VA va, size_t size, std::optional<uint64_t> before_step, bool capture_regs) {
            nb::gil_scoped_release rel;
            return s.last_write(va, size, before_step, capture_regs);
          },
          nb::arg("va"), nb::arg("size") = 1, nb::arg("before_step") = std::nullopt, nb::arg("capture_regs") = true)
      .def(
          "next_write",
          [](karyo::TtdSession& s, karyo::VA va, size_t size, std::optional<uint64_t> after_step, bool capture_regs) {
            nb::gil_scoped_release rel;
            return s.next_write(va, size, after_step, capture_regs);
          },
          nb::arg("va"), nb::arg("size") = 1, nb::arg("after_step") = std::nullopt, nb::arg("capture_regs") = true)
      .def(
          "read_history",
          [](karyo::TtdSession& s, karyo::VA va, size_t size, uint64_t start_step, std::optional<uint64_t> end_step,
             size_t limit, bool capture_regs) {
            nb::gil_scoped_release rel;
            return s.read_history(va, size, start_step, end_step, limit, capture_regs);
          },
          nb::arg("va"), nb::arg("size") = 1, nb::arg("start_step") = 0, nb::arg("end_step") = std::nullopt,
          nb::arg("limit") = 1024, nb::arg("capture_regs") = false)
      .def(
          "last_read",
          [](karyo::TtdSession& s, karyo::VA va, size_t size, std::optional<uint64_t> before_step, bool capture_regs) {
            nb::gil_scoped_release rel;
            return s.last_read(va, size, before_step, capture_regs);
          },
          nb::arg("va"), nb::arg("size") = 1, nb::arg("before_step") = std::nullopt, nb::arg("capture_regs") = true)
      .def(
          "next_read",
          [](karyo::TtdSession& s, karyo::VA va, size_t size, std::optional<uint64_t> after_step, bool capture_regs) {
            nb::gil_scoped_release rel;
            return s.next_read(va, size, after_step, capture_regs);
          },
          nb::arg("va"), nb::arg("size") = 1, nb::arg("after_step") = std::nullopt, nb::arg("capture_regs") = true)
      .def(
          "pc_hits",
          [](karyo::TtdSession& s, karyo::VA pc, uint64_t start_step, std::optional<uint64_t> end_step, size_t limit,
             bool capture_regs) {
            nb::gil_scoped_release rel;
            return s.pc_hits(pc, start_step, end_step, limit, capture_regs);
          },
          nb::arg("pc"), nb::arg("start_step") = 0, nb::arg("end_step") = std::nullopt, nb::arg("limit") = 1024,
          nb::arg("capture_regs") = false)
      .def(
          "prev_hit",
          [](karyo::TtdSession& s, karyo::VA pc, std::optional<uint64_t> before_step, bool capture_regs) {
            nb::gil_scoped_release rel;
            return s.prev_hit(pc, before_step, capture_regs);
          },
          nb::arg("pc"), nb::arg("before_step") = std::nullopt, nb::arg("capture_regs") = true)
      .def(
          "next_hit",
          [](karyo::TtdSession& s, karyo::VA pc, std::optional<uint64_t> after_step, bool capture_regs) {
            nb::gil_scoped_release rel;
            return s.next_hit(pc, after_step, capture_regs);
          },
          nb::arg("pc"), nb::arg("after_step") = std::nullopt, nb::arg("capture_regs") = true)
      .def(
          "calls",
          [](const karyo::TtdSession& s, const std::string& api_name, uint64_t start_step,
             std::optional<uint64_t> end_step) {
            nb::gil_scoped_release rel;
            return s.calls(api_name, start_step, end_step);
          },
          nb::arg("api_name") = "", nb::arg("start_step") = 0, nb::arg("end_step") = std::nullopt)
      .def(
          "replay_events_in_range",
          [](const karyo::TtdSession& s, uint64_t start_step, uint64_t end_step) {
            nb::gil_scoped_release rel;
            return s.replay_events_in_range(start_step, end_step);
          },
          nb::arg("start_step"), nb::arg("end_step"))
      .def(
          "fork_at",
          [](karyo::TtdSession& s, std::optional<uint64_t> step, nb::object regs, nb::object mem,
             std::optional<karyo::VA> stop_va, std::optional<size_t> max_insns,
             std::optional<uint64_t> checkpoint_interval, nb::object pc_hooks, nb::object win32_env) {
            karyo::TtdForkOptions opts;
            opts.reg_overrides = parse_reg_map(regs);
            opts.mem_overrides = parse_mem_overrides(mem);
            opts.stop_va = stop_va;
            opts.max_insns = max_insns;
            opts.checkpoint_interval = checkpoint_interval;
            if (pc_hooks.is_none()) {
              opts.pc_hooks = clone_pc_hooks_for_py(s.recorded_pc_hooks());
              opts.replace_pc_hooks = true;
            } else {
              opts.pc_hooks = parse_pc_hooks(pc_hooks);
              opts.replace_pc_hooks = true;
            }
            opts.win32_env = parse_win32_env_opt(win32_env);
            nb::gil_scoped_release rel;
            return s.fork_at(step, opts);
          },
          nb::arg("step") = std::nullopt, nb::arg("regs") = nb::none(), nb::arg("mem") = nb::none(),
          nb::arg("stop_va") = std::nullopt, nb::arg("max_insns") = std::nullopt,
          nb::arg("checkpoint_interval") = std::nullopt, nb::arg("pc_hooks") = nb::none(),
          nb::arg("win32_env") = nb::none());

  nb::class_<karyo::PCodeTraceCache>(m, "PCodeTraceCache")
      .def(
          "__init__",
          [](karyo::PCodeTraceCache* self, const std::string& arch) {
            new (self) karyo::PCodeTraceCache(parse_arch(arch));
          },
          nb::arg("arch") = "x86_64")
      .def_prop_ro("arch", [](const karyo::PCodeTraceCache& c) { return std::string(karyo::arch_name(c.arch())); })
      .def("clear", &karyo::PCodeTraceCache::clear)
      .def("cached_blocks", &karyo::PCodeTraceCache::cached_blocks)
      .def("cached_insns", &karyo::PCodeTraceCache::cached_insns);

  nb::class_<karyo::ConcreteForkOracle>(m, "ConcreteForkOracle", nb::type_slots(concrete_oracle_gc_slots),
                                        nb::is_weak_referenceable())
      .def(
          "__init__",
          [](karyo::ConcreteForkOracle* self, const std::string& arch, const karyo::TraceSnapshot& snap,
             std::shared_ptr<karyo::PCodeTraceCache> cache, nb::object pc_hooks) {
            new (self) karyo::ConcreteForkOracle(parse_arch(arch), snap, std::move(cache), parse_pc_hooks(pc_hooks));
          },
          nb::arg("arch"), nb::arg("base_snapshot"), nb::arg("cache").none() = nullptr,
          nb::arg("pc_hooks") = nb::none())
      .def_prop_ro("entry_pc", &karyo::ConcreteForkOracle::entry_pc)
      .def(
          "advance_to",
          [](karyo::ConcreteForkOracle& oracle, const karyo::TraceStopSpec& stop) {
            nb::gil_scoped_release rel;
            return oracle.advance_to(stop);
          },
          nb::arg("stop"))
      .def("snapshot", &karyo::ConcreteForkOracle::snapshot)
      .def(
          "eval",
          [](karyo::ConcreteForkOracle& oracle, const std::vector<karyo::InjectSpec>& overrides,
             const std::vector<karyo::CaptureSpec>& captures, const karyo::TraceStopSpec& stop) {
            nb::gil_scoped_release rel;
            return oracle.eval(overrides, captures, stop, nullptr);
          },
          nb::arg("overrides"), nb::arg("captures"), nb::arg("stop") = karyo::TraceStopSpec{})
      .def(
          "eval_with_stats",
          [](karyo::ConcreteForkOracle& oracle, const std::vector<karyo::InjectSpec>& overrides,
             const std::vector<karyo::CaptureSpec>& captures, const karyo::TraceStopSpec& stop) {
            karyo::TraceLiftStats stats;
            std::map<std::string, uint64_t> out;
            {
              nb::gil_scoped_release rel;
              out = oracle.eval(overrides, captures, stop, &stats);
            }
            return std::make_pair(std::move(out), stats);
          },
          nb::arg("overrides"), nb::arg("captures"), nb::arg("stop") = karyo::TraceStopSpec{})
      .def(
          "eval_batch",
          [](karyo::ConcreteForkOracle& oracle, const std::vector<std::vector<karyo::InjectSpec>>& cases,
             const std::vector<karyo::CaptureSpec>& captures, const karyo::TraceStopSpec& stop) {
            nb::gil_scoped_release rel;
            return oracle.eval_batch(cases, captures, stop);
          },
          nb::arg("cases"), nb::arg("captures"), nb::arg("stop") = karyo::TraceStopSpec{})
      .def("cache", &karyo::ConcreteForkOracle::cache);

  nb::class_<karyo::TraceSliceEvalResult>(m, "TraceSliceEvalResult")
      .def_ro("ok", &karyo::TraceSliceEvalResult::ok)
      .def_ro("trapped", &karyo::TraceSliceEvalResult::trapped)
      .def_prop_ro("error", [](const karyo::TraceSliceEvalResult& r) { return py_str_lossy(r.error); })
      .def_ro("outputs", &karyo::TraceSliceEvalResult::outputs);

  nb::class_<karyo::TraceVerifyResult>(m, "TraceVerifyResult")
      .def_ro("passed", &karyo::TraceVerifyResult::passed)
      .def_ro("cases_tested", &karyo::TraceVerifyResult::cases_tested)
      .def_ro("failing_case", &karyo::TraceVerifyResult::failing_case)
      .def_prop_ro("reason", [](const karyo::TraceVerifyResult& r) { return py_str_lossy(r.reason); })
      .def_ro("expected", &karyo::TraceVerifyResult::expected)
      .def_ro("actual", &karyo::TraceVerifyResult::actual);

  m.def(
      "eval_trace_slice",
      [](const karyo::LiftedModule& mod, const std::vector<uint64_t>& args) {
        return karyo::eval_trace_slice(mod, args);
      },
      nb::arg("module"), nb::arg("args"));

  m.def(
      "verify_trace_slice_against_oracle",
      [](const karyo::LiftedModule& mod, karyo::ConcreteForkOracle& oracle,
         const std::vector<std::vector<karyo::InjectSpec>>& cases, const std::vector<karyo::CaptureSpec>& captures,
         const karyo::TraceStopSpec& stop, const std::vector<std::vector<uint64_t>>& ir_args_per_case) {
        nb::gil_scoped_release rel;
        return karyo::verify_trace_slice_against_oracle(mod, oracle, cases, captures, stop, ir_args_per_case);
      },
      nb::arg("module"), nb::arg("oracle"), nb::arg("cases"), nb::arg("captures"), nb::arg("stop"),
      nb::arg("ir_args_per_case"));

  nb::class_<karyo::TraceLifter>(m, "TraceLifter")
      .def(
          "__init__",
          [](karyo::TraceLifter* self, const std::string& arch, std::shared_ptr<karyo::PCodeTraceCache> cache) {
            new (self) karyo::TraceLifter(parse_arch(arch), std::move(cache));
          },
          nb::arg("arch"), nb::arg("shared_cache").none() = nullptr)
      .def(
          "observe",
          [](karyo::TraceLifter& lifter, const karyo::TraceSnapshot& snap, const karyo::TraceStopSpec& stop,
             const karyo::TraceObserverSpec* observer, bool collect_builtins, nb::object on_event,
             const std::vector<karyo::InjectSpec>& perturbations, nb::object pc_hooks) {
            PyCallbackSlotGuard slot_guard;
            karyo::TraceObserverSpec obs = observer ? *observer : karyo::TraceObserverSpec{};
            attach_trace_event_callback(obs, on_event, slot_guard.slots);
            auto hooks_vec = parse_pc_hooks(pc_hooks, &slot_guard.slots);
            nb::gil_scoped_release rel;
            return lifter.observe(snap, stop, obs, collect_builtins, perturbations, hooks_vec);
          },
          nb::arg("snapshot"), nb::arg("stop") = karyo::TraceStopSpec{}, nb::arg("observer").none() = nullptr,
          nb::arg("collect_builtins") = true, nb::arg("on_event") = nb::none(),
          nb::arg("perturbations") = std::vector<karyo::InjectSpec>{}, nb::arg("pc_hooks") = nb::none())
      .def(
          "lift_trace",
          [](karyo::TraceLifter& lifter, const karyo::TraceSnapshot& snap, const karyo::TraceLiftOptions& opts,
             nb::object on_event) {
            PyCallbackSlotGuard slot_guard;
            karyo::TraceLiftOptions eff_opts = opts;
            attach_trace_event_callback(eff_opts.observer, on_event, slot_guard.slots);
            karyo::TraceLiftResult res;
            {
              nb::gil_scoped_release rel;
              res = lifter.lift_trace(snap, eff_opts);
            }
            return NativeTraceLiftResult::from(std::move(res));
          },
          nb::arg("snapshot"), nb::arg("options"), nb::arg("on_event") = nb::none())
      .def("cache", &karyo::TraceLifter::cache);

  nb::class_<karyo::Project>(m, "Project")
      .def_static(
          "create",
          [](const std::string& bin_path, const std::string& ws_dir, bool discover_functions) {
            nb::gil_scoped_release rel;
            return std::shared_ptr<karyo::Project>(karyo::Project::create(bin_path, ws_dir, discover_functions));
          },
          nb::arg("binary_path"), nb::arg("workspace_dir"), nb::arg("discover_functions") = true)
      .def_static(
          "open",
          [](const std::string& ws_dir) {
            nb::gil_scoped_release rel;
            return std::shared_ptr<karyo::Project>(karyo::Project::open(ws_dir));
          },
          nb::arg("workspace_dir"))
      .def_static(
          "from_raw_code",
          [](const std::string& arch, karyo::VA image_base, karyo::VA code_va, nb::handle code_obj,
             const std::string& ws_dir) {
            auto code = from_py_bytes(code_obj);
            nb::gil_scoped_release rel;
            return std::shared_ptr<karyo::Project>(
                karyo::Project::from_raw_code(parse_arch(arch), image_base, code_va, code, ws_dir));
          },
          nb::arg("arch"), nb::arg("image_base"), nb::arg("code_va"), nb::arg("code"), nb::arg("workspace_dir"))
      .def_prop_ro("arch", [](const karyo::Project& p) { return std::string(karyo::arch_name(p.image().arch())); })
      .def_prop_ro("image_base", [](const karyo::Project& p) { return p.image().image_base(); })
      .def_prop_ro("entry_point", [](const karyo::Project& p) { return p.image().entry_point(); })
      .def_prop_ro("security_cookie_va", [](const karyo::Project& p) { return p.image().security_cookie_va(); })
      .def_prop_ro("path", [](const karyo::Project& p) { return py_str_lossy(p.image().path()); })
      .def_prop_ro("sha256", [](const karyo::Project& p) { return p.image().sha256(); })
      .def_prop_ro("workspace_dir", [](karyo::Project& p) { return py_str_lossy(p.workspace().dir()); })
      .def_prop_ro("sections",
                   [](const karyo::Project& p) {
                     nb::list out;
                     for (const auto& s : p.image().sections()) {
                       std::string perm;
                       perm += karyo::has_perm(s.perm, karyo::MemPerm::Read) ? 'r' : '-';
                       perm += karyo::has_perm(s.perm, karyo::MemPerm::Write) ? 'w' : '-';
                       perm += karyo::has_perm(s.perm, karyo::MemPerm::Exec) ? 'x' : '-';
                       nb::dict d;
                       d["name"] = py_str_lossy(s.name);
                       d["va"] = s.va;
                       d["virtual_size"] = s.virtual_size;
                       d["raw_size"] = s.raw_size;
                       d["perm"] = perm;
                       out.append(std::move(d));
                     }
                     return out;
                   })
      .def_prop_ro("imports",
                   [](const karyo::Project& p) {
                     nb::list out;
                     const auto& imps = p.image().imports();
                     for (size_t i = 0; i < imps.size(); ++i) {
                       const auto& imp = imps[i];
                       nb::dict d;
                       d["dll"] = py_str_lossy(imp.dll);
                       d["name"] = py_str_lossy(imp.name);
                       d["ordinal"] = imp.ordinal;
                       d["iat_va"] = imp.iat_va;
                       d["stub_va"] =
                           karyo::PEImage::kSyntheticImportBase + i * karyo::PEImage::kSyntheticImportStride;
                       out.append(std::move(d));
                     }
                     return out;
                   })
      .def_prop_ro("exports",
                   [](const karyo::Project& p) {
                     nb::list out;
                     for (const auto& e : p.image().exports()) {
                       nb::dict d;
                       d["name"] = py_str_lossy(e.name);
                       d["ordinal"] = e.ordinal;
                       d["va"] = e.va;
                       out.append(std::move(d));
                     }
                     return out;
                   })
      .def_prop_ro("pdata_entries", [](const karyo::Project& p) { return p.image().pdata_entries(); })
      .def_prop_ro("functions",
                   [](const karyo::Project& p) {
                     nb::list out;
                     for (const auto& f : p.functions()) {
                       nb::dict d;
                       d["va"] = f.va;
                       d["name"] = py_str_lossy(f.name);
                       d["size_hint"] = f.size_hint;
                       d["source"] = f.source;
                       out.append(std::move(d));
                     }
                     return out;
                   })
      .def(
          "add_function",
          [](karyo::Project& p, karyo::VA va, const std::string& name, uint64_t size_hint) {
            auto f = p.add_function(va, name, size_hint);
            nb::dict d;
            d["va"] = f.va;
            d["name"] = py_str_lossy(f.name);
            d["size_hint"] = f.size_hint;
            d["source"] = f.source;
            return d;
          },
          nb::arg("va"), nb::arg("name") = "", nb::arg("size_hint") = 0)
      .def("triage", &karyo::Project::triage, nb::arg("limit") = 20)
      .def("base_overlay", [](const karyo::Project& p) { return p.image().clone_overlay(); })
      .def(
          "disasm",
          [](karyo::Project& p, karyo::VA va, size_t max_insns, const karyo::OverlayMap* ov) {
            const auto& mem = ov ? *ov : p.image().base_overlay();
            auto insns = p.disasm().disassemble_range(mem, va, max_insns);
            nb::list out;
            for (const auto& ii : insns) out.append(instruction_to_dict(ii));
            return out;
          },
          nb::arg("va"), nb::arg("max_insns") = 64, nb::arg("overlay").none() = nullptr)
      .def(
          "show_disassembly",
          [](const karyo::Project& p, karyo::VA va, size_t max_insns, bool cfg_mode, bool show_bytes,
             const karyo::OverlayMap* ov) {
            return py_str_lossy(p.show_disassembly(va, max_insns, cfg_mode, show_bytes, ov));
          },
          nb::arg("va"), nb::arg("max_insns") = 64, nb::arg("cfg_mode") = false, nb::arg("show_bytes") = true,
          nb::arg("overlay").none() = nullptr)
      .def(
          "build_cfg",
          [](const karyo::Project& p, karyo::VA va, const karyo::OverlayMap* ov,
             std::optional<std::unordered_map<karyo::VA, std::vector<karyo::VA>>> extra_edges, size_t max_blocks) {
            return p.build_cfg(va, ov, extra_edges.value_or(std::unordered_map<karyo::VA, std::vector<karyo::VA>>{}),
                               max_blocks);
          },
          nb::arg("va"), nb::arg("overlay").none() = nullptr, nb::arg("extra_edges") = std::nullopt,
          nb::arg("max_blocks") = 4096)
      .def(
          "lift_function",
          [](karyo::Project& p, karyo::VA va, const karyo::OverlayMap* ov, bool elim_dead_flags, bool promote_regs,
             bool fold_overlay, bool raw_state_abi, std::string opt_pipe,
             std::optional<std::unordered_map<karyo::VA, std::vector<karyo::VA>>> extra_edges, size_t max_blocks,
             nb::object abi_obj, bool stack_param) {
            karyo::LiftOptions opts;
            opts.eliminate_dead_flags = elim_dead_flags;
            opts.promote_registers = promote_regs;
            opts.fold_overlay_constants = fold_overlay;
            opts.raw_state_abi = raw_state_abi;
            opts.raw_state_stack_param = stack_param;
            opts.opt_pipeline = std::move(opt_pipe);
            if (!abi_obj.is_none()) {
              opts.abi = parse_func_abi_py(abi_obj);
            }
            auto edges = extra_edges.value_or(std::unordered_map<karyo::VA, std::vector<karyo::VA>>{});
            nb::gil_scoped_release rel;
            return std::shared_ptr<karyo::LiftedModule>(p.lift_function(va, ov, opts, edges, max_blocks));
          },
          nb::arg("va"), nb::arg("overlay").none() = nullptr, nb::arg("eliminate_dead_flags") = true,
          nb::arg("promote_registers") = true, nb::arg("fold_overlay") = true, nb::arg("raw_state_abi") = false,
          nb::arg("opt_pipeline") = karyo::LiftOptions{}.opt_pipeline, nb::arg("extra_edges") = std::nullopt,
          nb::arg("max_blocks") = 4096, nb::arg("abi") = nb::none(), nb::arg("stack_param") = false)
      .def(
          "resolve_indirect_jumps",
          [](karyo::Project& p, karyo::VA va, const karyo::OverlayMap* ov, std::string opt_pipe, uint32_t max_iters,
             uint32_t max_targets) {
            karyo::LiftOptions lopts;
            lopts.opt_pipeline = std::move(opt_pipe);
            karyo::IndirectResolveReport rep;
            {
              nb::gil_scoped_release rel;
              rep = p.resolve_indirect_jumps(va, ov, lopts, max_iters, max_targets);
            }
            return NativeIndirectResolveReport{
                std::move(rep.cfg),
                std::shared_ptr<karyo::LiftedModule>(std::move(rep.module)),
                std::move(rep.resolved_edges),
                std::move(rep.diagnostics),
                rep.iterations,
            };
          },
          nb::arg("va"), nb::arg("overlay").none() = nullptr,
          nb::arg("opt_pipeline") = karyo::LiftOptions{}.opt_pipeline, nb::arg("max_iters") = 4,
          nb::arg("max_targets") = 32)
      .def(
          "emulate_function",
          [](const karyo::Project& p, karyo::VA va, const karyo::OverlayMap* ov, nb::object regs,
             std::optional<karyo::VA> stop_va, size_t max_insns,
             std::optional<std::vector<std::pair<karyo::VA, size_t>>> snaps, bool record_trace, nb::object stack_args,
             bool stub_iat, bool map_teb_peb, std::optional<karyo::VA> stack_base,
             std::optional<std::vector<std::pair<karyo::VA, size_t>>> watch_ranges, size_t max_write_events,
             uint32_t stop_after_indirect_jumps, std::optional<std::vector<karyo::VA>> break_pcs,
             std::optional<std::vector<karyo::VA>> watch_pcs, size_t max_bp_hits, bool capture_write_regs,
             nb::object input_case_obj, nb::object cpuid, nb::object protect_ranges,
             std::optional<std::vector<std::pair<karyo::VA, size_t>>> watch_read_ranges, size_t max_read_events,
             bool capture_read_regs, bool fast_forward, nb::object break_on_pc_hits,
             std::optional<size_t> stack_size, nb::object pc_hooks, nb::object win32_env) {
            PyCallbackSlotGuard slot_guard;
            karyo::EmulationOptions opts;
            opts.initial_regs = parse_reg_map(regs);
            opts.stop_va = stop_va;
            opts.max_insns = max_insns;
            if (snaps) opts.snapshot_ranges = std::move(*snaps);
            opts.record_trace = record_trace;
            opts.fast_forward = fast_forward;
            opts.stack_args = parse_u64_mask_vec(stack_args);
            opts.stub_iat = stub_iat;
            opts.map_teb_peb = map_teb_peb;
            opts.stack_base_override = stack_base;
            if (stack_size.has_value()) opts.stack_size = *stack_size;
            if (watch_ranges) opts.watch_write_ranges = std::move(*watch_ranges);
            opts.max_write_events = max_write_events;
            if (watch_read_ranges) opts.watch_read_ranges = std::move(*watch_read_ranges);
            opts.max_read_events = max_read_events;
            opts.stop_after_indirect_jumps = stop_after_indirect_jumps;
            if (break_pcs) opts.break_on_pcs = std::move(*break_pcs);
            opts.break_on_pc_hits = parse_break_on_pc_hits(break_on_pc_hits);
            if (watch_pcs) opts.watch_pcs = std::move(*watch_pcs);
            opts.max_bp_hits = max_bp_hits;
            opts.capture_write_regs = capture_write_regs;
            opts.capture_read_regs = capture_read_regs;
            opts.cpuid = parse_cpuid_map(cpuid, "cpuid");
            opts.protect_ranges = parse_protect_ranges(protect_ranges);
            opts.pc_hooks = parse_pc_hooks(pc_hooks, &slot_guard.slots);
            opts.win32_env = parse_win32_env_opt(win32_env);
            std::optional<karyo::EmulationInputCase> ic;
            if (!input_case_obj.is_none()) ic = parse_input_case_py(input_case_obj);
            nb::gil_scoped_release rel;
            return p.emulate_function(va, ov, opts, ic ? &(*ic) : nullptr);
          },
          nb::arg("va"), nb::arg("overlay").none() = nullptr, nb::arg("regs") = nb::none(),
          nb::arg("stop_va") = std::nullopt, nb::arg("max_insns") = 100000, nb::arg("snapshot_ranges") = std::nullopt,
          nb::arg("record_trace") = true, nb::arg("stack_args") = nb::none(), nb::arg("stub_iat") = false,
          nb::arg("map_teb_peb") = true, nb::arg("stack_base_override") = std::nullopt,
          nb::arg("watch_write_ranges") = std::nullopt, nb::arg("max_write_events") = 4096,
          nb::arg("stop_after_indirect_jumps") = 0, nb::arg("break_on_pcs") = std::nullopt,
          nb::arg("watch_pcs") = std::nullopt, nb::arg("max_bp_hits") = 256, nb::arg("capture_write_regs") = false,
          nb::arg("input_case") = nb::none(), nb::arg("cpuid") = nb::none(), nb::arg("protect_ranges") = nb::none(),
          nb::arg("watch_read_ranges") = std::nullopt, nb::arg("max_read_events") = 4096,
          nb::arg("capture_read_regs") = false, nb::arg("fast_forward") = false,
          nb::arg("break_on_pc_hits") = nb::none(), nb::arg("stack_size") = std::nullopt,
          nb::arg("pc_hooks") = nb::none(), nb::arg("win32_env") = nb::none())
      .def(
          "record_ttd",
          [](const karyo::Project& p, karyo::VA va, const karyo::OverlayMap* ov, nb::object regs,
             std::optional<karyo::VA> stop_va, size_t max_insns, nb::object stack_args, bool stub_iat,
             bool map_teb_peb, std::optional<karyo::VA> stack_base, std::optional<size_t> stack_size,
             std::optional<std::vector<karyo::VA>> break_pcs, nb::object break_on_pc_hits,
             std::optional<std::vector<karyo::VA>> watch_pcs, size_t max_bp_hits, nb::object input_case_obj,
             nb::object cpuid, nb::object protect_ranges, nb::object pc_hooks, nb::object win32_env,
             uint64_t checkpoint_interval, size_t max_memory_mb, uint64_t concrete_tsc_base,
             uint64_t concrete_tsc_stride, uint64_t rdrand_seed, bool compress_checkpoints, bool index_reads) {
            karyo::TtdRecordOptions opts;
            opts.emu.initial_regs = parse_reg_map(regs);
            opts.emu.stop_va = stop_va;
            opts.emu.max_insns = max_insns;
            opts.emu.stack_args = parse_u64_mask_vec(stack_args);
            opts.emu.stub_iat = stub_iat;
            opts.emu.map_teb_peb = map_teb_peb;
            opts.emu.stack_base_override = stack_base;
            if (stack_size.has_value()) opts.emu.stack_size = *stack_size;
            if (break_pcs) opts.emu.break_on_pcs = std::move(*break_pcs);
            opts.emu.break_on_pc_hits = parse_break_on_pc_hits(break_on_pc_hits);
            if (watch_pcs) opts.emu.watch_pcs = std::move(*watch_pcs);
            opts.emu.max_bp_hits = max_bp_hits;
            opts.emu.cpuid = parse_cpuid_map(cpuid, "cpuid");
            opts.emu.protect_ranges = parse_protect_ranges(protect_ranges);
            opts.emu.pc_hooks = parse_pc_hooks(pc_hooks);
            opts.emu.win32_env = parse_win32_env_opt(win32_env);
            opts.checkpoint_interval = checkpoint_interval;
            opts.max_memory_mb = max_memory_mb;
            opts.concrete_tsc_base = concrete_tsc_base;
            opts.concrete_tsc_stride = concrete_tsc_stride;
            opts.rdrand_seed = rdrand_seed;
            opts.compress_checkpoints = compress_checkpoints;
            opts.index_reads = index_reads;
            std::optional<karyo::EmulationInputCase> ic;
            if (!input_case_obj.is_none()) ic = parse_input_case_py(input_case_obj);
            nb::gil_scoped_release rel;
            return p.record_ttd(va, ov, opts, ic ? &(*ic) : nullptr);
          },
          nb::arg("va"), nb::arg("overlay").none() = nullptr, nb::arg("regs") = nb::none(),
          nb::arg("stop_va") = std::nullopt, nb::arg("max_insns") = 2000000, nb::arg("stack_args") = nb::none(),
          nb::arg("stub_iat") = false, nb::arg("map_teb_peb") = true, nb::arg("stack_base_override") = std::nullopt,
          nb::arg("stack_size") = std::nullopt, nb::arg("break_on_pcs") = std::nullopt,
          nb::arg("break_on_pc_hits") = nb::none(), nb::arg("watch_pcs") = std::nullopt, nb::arg("max_bp_hits") = 256,
          nb::arg("input_case") = nb::none(), nb::arg("cpuid") = nb::none(), nb::arg("protect_ranges") = nb::none(),
          nb::arg("pc_hooks") = nb::none(), nb::arg("win32_env") = nb::none(), nb::arg("checkpoint_interval") = 50000,
          nb::arg("max_memory_mb") = 512, nb::arg("concrete_tsc_base") = uint64_t{1} << 24,
          nb::arg("concrete_tsc_stride") = 100, nb::arg("rdrand_seed") = uint64_t{0x517cc1b727220a95ULL},
          nb::arg("compress_checkpoints") = true, nb::arg("index_reads") = false)
      .def(
          "capture_trace_snapshot",
          [](const karyo::Project& p, karyo::VA va, const karyo::OverlayMap* ov, nb::object regs,
             std::optional<karyo::VA> stop_va, size_t max_insns,
             std::optional<std::vector<std::pair<karyo::VA, size_t>>> snaps, nb::object stack_args, bool stub_iat,
             bool map_teb_peb, std::optional<karyo::VA> stack_base, std::optional<std::vector<karyo::VA>> break_pcs,
             nb::object break_on_pc_hits, std::optional<std::vector<karyo::VA>> watch_pcs, size_t max_bp_hits,
             nb::object input_case_obj, nb::object cpuid, nb::object protect_ranges,
             const karyo::EmulationOptions* base_options, std::optional<size_t> stack_size, nb::object pc_hooks,
             nb::object win32_env) {
            PyCallbackSlotGuard slot_guard;
            karyo::EmulationOptions opts = base_options ? *base_options : karyo::EmulationOptions{};
            if (!base_options) {
              opts.max_insns = max_insns;
              opts.stub_iat = stub_iat;
              opts.map_teb_peb = map_teb_peb;
              opts.max_bp_hits = max_bp_hits;
            }
            if (!regs.is_none()) {
              merge_reg_map_ci(opts.initial_regs, parse_reg_map(regs));
            }
            if (stop_va.has_value()) opts.stop_va = stop_va;
            if (snaps) opts.snapshot_ranges.insert(opts.snapshot_ranges.end(), snaps->begin(), snaps->end());
            if (!stack_args.is_none()) opts.stack_args = parse_u64_mask_vec(stack_args);
            if (stack_base.has_value()) opts.stack_base_override = stack_base;
            if (stack_size.has_value()) opts.stack_size = *stack_size;
            if (break_pcs) opts.break_on_pcs = std::move(*break_pcs);
            if (!break_on_pc_hits.is_none()) opts.break_on_pc_hits = parse_break_on_pc_hits(break_on_pc_hits);
            if (watch_pcs) opts.watch_pcs = std::move(*watch_pcs);
            if (!cpuid.is_none()) opts.cpuid = parse_cpuid_map(cpuid, "cpuid");
            if (!protect_ranges.is_none()) opts.protect_ranges = parse_protect_ranges(protect_ranges);
            if (!pc_hooks.is_none()) {
              auto extra = parse_pc_hooks(pc_hooks, &slot_guard.slots);
              opts.pc_hooks.insert(opts.pc_hooks.end(), std::make_move_iterator(extra.begin()),
                                   std::make_move_iterator(extra.end()));
            }
            if (!win32_env.is_none()) opts.win32_env = parse_win32_env_opt(win32_env);
            std::optional<karyo::EmulationInputCase> ic;
            if (!input_case_obj.is_none()) ic = parse_input_case_py(input_case_obj);
            nb::gil_scoped_release rel;
            return p.capture_trace_snapshot(va, ov, opts, ic ? &(*ic) : nullptr);
          },
          nb::arg("va"), nb::arg("overlay").none() = nullptr, nb::arg("regs") = nb::none(),
          nb::arg("stop_va") = std::nullopt, nb::arg("max_insns") = 100000, nb::arg("snapshot_ranges") = std::nullopt,
          nb::arg("stack_args") = nb::none(), nb::arg("stub_iat") = false, nb::arg("map_teb_peb") = true,
          nb::arg("stack_base_override") = std::nullopt, nb::arg("break_on_pcs") = std::nullopt,
          nb::arg("break_on_pc_hits") = nb::none(), nb::arg("watch_pcs") = std::nullopt, nb::arg("max_bp_hits") = 256,
          nb::arg("input_case") = nb::none(), nb::arg("cpuid") = nb::none(), nb::arg("protect_ranges") = nb::none(),
          nb::arg("options").none() = nullptr, nb::arg("stack_size") = std::nullopt, nb::arg("pc_hooks") = nb::none(),
          nb::arg("win32_env") = nb::none())
      .def(
          "trace_observe",
          [](karyo::Project& p, const karyo::TraceSnapshot& snap, const karyo::TraceStopSpec& stop,
             const karyo::TraceObserverSpec* observer, bool collect_builtins, nb::object on_event,
             const std::vector<karyo::InjectSpec>& perturbations, nb::object pc_hooks) {
            PyCallbackSlotGuard slot_guard;
            karyo::TraceObserverSpec obs = observer ? *observer : karyo::TraceObserverSpec{};
            attach_trace_event_callback(obs, on_event, slot_guard.slots);
            auto hooks_vec = parse_pc_hooks(pc_hooks, &slot_guard.slots);
            nb::gil_scoped_release rel;
            return p.trace_observe(snap, stop, obs, collect_builtins, perturbations, hooks_vec);
          },
          nb::arg("snapshot"), nb::arg("stop") = karyo::TraceStopSpec{}, nb::arg("observer").none() = nullptr,
          nb::arg("collect_builtins") = true, nb::arg("on_event") = nb::none(),
          nb::arg("perturbations") = std::vector<karyo::InjectSpec>{}, nb::arg("pc_hooks") = nb::none())
      .def(
          "lift_trace",
          [](karyo::Project& p, const karyo::TraceSnapshot& snap, const karyo::TraceLiftOptions& opts,
             nb::object on_event) {
            PyCallbackSlotGuard slot_guard;
            karyo::TraceLiftOptions eff_opts = opts;
            attach_trace_event_callback(eff_opts.observer, on_event, slot_guard.slots);
            karyo::TraceLiftResult res;
            {
              nb::gil_scoped_release rel;
              res = p.lift_trace(snap, eff_opts);
            }
            return NativeTraceLiftResult::from(std::move(res));
          },
          nb::arg("snapshot"), nb::arg("options"), nb::arg("on_event") = nb::none())
      .def(
          "create_concrete_oracle",
          [](karyo::Project& p, const karyo::TraceSnapshot& snap, nb::object pc_hooks) {
            auto hooks_vec = parse_pc_hooks(pc_hooks);
            nb::gil_scoped_release rel;
            return std::shared_ptr<karyo::ConcreteForkOracle>(p.create_concrete_oracle(snap, std::move(hooks_vec)));
          },
          nb::arg("snapshot"), nb::arg("pc_hooks") = nb::none())
      .def(
          "explore_concolic",
          [](karyo::Project& p, nb::handle cfg, const karyo::OverlayMap* ov) {
            PyCallbackSlotGuard slot_guard;
            karyo::ConcolicOptions opts = concolic_options_from_py(cfg, slot_guard.slots);
            karyo::ConcolicReport rep;
            {
              nb::gil_scoped_release rel;
              rep = p.explore_concolic(opts, ov);
            }
            return NativeConcolicReport::from(std::move(rep));
          },
          nb::arg("config"), nb::arg("overlay").none() = nullptr)
      .def(
          "resume_concolic",
          [](karyo::Project& p, const NativeSession& sess, nb::object cfg,
             std::shared_ptr<karyo::LiftedModule> resume_module, nb::object site_targets_obj,
             std::optional<std::unordered_set<uint64_t>> prune_dead_sites, const karyo::OverlayMap* ov,
             bool probe_resume_ir_state) {
            if (!sess.ptr) throw std::runtime_error("Invalid or null ConcolicSession");
            PyCallbackSlotGuard slot_guard;
            karyo::ConcolicResumeOptions ropts;
            ropts.resume_module = std::move(resume_module);
            ropts.probe_resume_ir_state = probe_resume_ir_state;
            if (!site_targets_obj.is_none()) {
              for (auto [k, v] : nb::cast<nb::dict>(site_targets_obj)) {
                std::vector<karyo::VA> tgts;
                for (nb::handle item : nb::iter(v)) {
                  tgts.push_back(py_to_va(item, "site_targets values must be iterable of int"));
                }
                if (!PyBool_Check(k.ptr()) && nb::isinstance<nb::int_>(k)) {
                  ropts.site_targets[py_to_va(k, "site_targets site_id must be int")] = std::move(tgts);
                } else if (nb::isinstance<nb::str>(k)) {
                  ropts.site_targets_by_name[nb::cast<std::string>(k)] = std::move(tgts);
                } else {
                  throw nb::type_error("site_targets keys must be int (site_id) or str (block_name)");
                }
              }
            }
            if (prune_dead_sites) ropts.prune_dead_sites = std::move(*prune_dead_sites);
            if (!cfg.is_none()) {
              karyo::ConcolicOptions opts_copy = concolic_options_from_py(cfg, slot_guard.slots);
              opts_copy.normalize_for_arch(p.image().arch());
              ropts.updated_options = std::move(opts_copy);
            }
            karyo::ConcolicReport rep;
            {
              nb::gil_scoped_release rel;
              rep = p.resume_concolic(sess.ptr, ropts, ov);
            }
            return NativeConcolicReport::from(std::move(rep));
          },
          nb::arg("session"), nb::arg("config") = nb::none(), nb::arg("resume_module").none() = nullptr,
          nb::arg("site_targets") = nb::none(), nb::arg("prune_dead_sites") = std::nullopt,
          nb::arg("overlay").none() = nullptr, nb::arg("probe_resume_ir_state") = true)
      .def(
          "iat_callee_effects",
          [](const karyo::Project& p, nb::object arities_obj, nb::object scan_thunk_ranges_obj, bool scan_thunks,
             const karyo::OverlayMap* ov) {
            std::unordered_map<std::string, int> arities;
            if (!arities_obj.is_none()) {
              for (auto [k, v] : nb::cast<nb::dict>(arities_obj)) {
                arities[cast_or_type_error<std::string>(k, "arities keys must be str")] =
                    cast_or_type_error<int>(v, "arities values must be int");
              }
            }
            auto ranges = parse_u64_pair_iter(scan_thunk_ranges_obj, "scan_thunk_ranges entries must be (int, int)");
            nb::gil_scoped_release rel;
            return p.iat_callee_effects(arities, ranges, scan_thunks, ov);
          },
          nb::arg("arities") = nb::none(), nb::arg("scan_thunk_ranges") = nb::none(), nb::arg("scan_thunks") = true,
          nb::arg("overlay").none() = nullptr)
      .def(
          "explore_concolic_batch",
          [](karyo::Project& p, nb::handle configs_seq, const karyo::OverlayMap* ov) {
            PyCallbackSlotGuard slot_guard;
            std::vector<karyo::ConcolicOptions> batch_opts;
            for (nb::handle item : nb::iter(configs_seq)) {
              batch_opts.push_back(concolic_options_from_py(item, slot_guard.slots));
            }
            std::vector<karyo::ConcolicReport> reps;
            {
              nb::gil_scoped_release rel;
              reps = p.explore_concolic_batch(batch_opts, ov);
            }
            std::vector<NativeConcolicReport> out;
            out.reserve(reps.size());
            for (auto& rep : reps) out.push_back(NativeConcolicReport::from(std::move(rep)));
            return out;
          },
          nb::arg("configs"), nb::arg("overlay").none() = nullptr)
      .def(
          "differential_test_patched",
          [](const karyo::Project& p, karyo::VA va, const std::string& patched_path, uint32_t num_vectors) {
            nb::gil_scoped_release rel;
            return p.differential_test_patched(va, patched_path, num_vectors);
          },
          nb::arg("va"), nb::arg("patched_path"), nb::arg("num_vectors") = 24)
      .def(
          "pdata_callees_in_range",
          [](const karyo::Project& p, karyo::VA entry_va, const std::vector<std::pair<karyo::VA, karyo::VA>>& ranges,
             const karyo::OverlayMap* ov) {
            nb::gil_scoped_release rel;
            return p.pdata_callees_in_range(entry_va, ranges, ov);
          },
          nb::arg("entry_va"), nb::arg("ranges"), nb::arg("overlay").none() = nullptr)
      .def(
          "external_ranges_from_pdata",
          [](const karyo::Project& p, karyo::VA entry_va, const std::vector<std::pair<karyo::VA, karyo::VA>>& ranges) {
            return p.external_ranges_from_pdata(entry_va, ranges);
          },
          nb::arg("entry_va"), nb::arg("ranges"))
      .def(
          "call_graph",
          [](const karyo::Project& p, karyo::VA root_va, uint32_t max_depth, size_t max_nodes,
             const karyo::OverlayMap* ov) {
            nb::gil_scoped_release rel;
            return p.call_graph(root_va, max_depth, max_nodes, ov);
          },
          nb::arg("root_va"), nb::arg("max_depth") = 6, nb::arg("max_nodes") = 256,
          nb::arg("overlay").none() = nullptr)
      .def(
          "summarize_function",
          [](const karyo::Project& p, karyo::VA va, size_t max_blocks, const karyo::OverlayMap* ov) {
            nb::gil_scoped_release rel;
            return p.summarize_function(va, max_blocks, ov);
          },
          nb::arg("va"), nb::arg("max_blocks") = 64, nb::arg("overlay").none() = nullptr)
      .def(
          "verify_by_emulation",
          [](karyo::Project& p, karyo::VA va, nb::object cases_obj, const karyo::LiftedModule* cand_mod,
             const std::string& patched_path, bool use_raw_shim, bool stub_iat, size_t max_insns,
             const karyo::OverlayMap* ov, nb::object cpuid) {
            std::vector<karyo::EmulationInputCase> cases;
            if (!cases_obj.is_none()) {
              for (nb::handle item : nb::iter(cases_obj)) cases.push_back(parse_input_case_py(item));
            }
            karyo::CpuidMap cpuid_map = parse_cpuid_map(cpuid, "cpuid");
            nb::gil_scoped_release rel;
            return p.verify_by_emulation(va, cases, cand_mod, patched_path, use_raw_shim, stub_iat, max_insns, ov,
                                         cpuid_map);
          },
          nb::arg("va"), nb::arg("cases") = nb::none(), nb::arg("candidate_module").none() = nullptr,
          nb::arg("patched_path") = "", nb::arg("use_raw_state_shim") = false, nb::arg("stub_iat") = true,
          nb::arg("max_insns") = 100000, nb::arg("overlay").none() = nullptr, nb::arg("cpuid") = nb::none())
      .def(
          "patch_binary",
          [](karyo::Project& p, const std::string& out_path, const std::vector<karyo::VA>& vas, bool use_raw_shim,
             std::optional<std::vector<std::pair<karyo::VA, size_t>>> wipe_ranges,
             std::optional<std::unordered_map<std::string, karyo::VA>> extra_symbols,
             std::optional<std::map<std::string, std::vector<std::string>>> add_imports, nb::object raw_patches_obj,
             std::optional<std::unordered_map<karyo::VA, std::string>> import_rewrites) {
            karyo::PatchExtras extras;
            if (add_imports) extras.add_imports = std::move(*add_imports);
            if (!raw_patches_obj.is_none()) {
              for (nb::handle item : nb::iter(raw_patches_obj)) {
                auto seq = cast_or_type_error<nb::sequence>(item, "raw_patches items must be (va, bytes) pairs");
                if (nb::len(seq) != 2) throw nb::value_error("raw_patches items must be (va, bytes) pairs");
                extras.raw_patches.emplace_back(py_to_va(seq[0], "raw_patches VA must be int"), from_py_bytes(seq[1]));
              }
            }
            if (import_rewrites) extras.import_rewrites = std::move(*import_rewrites);
            auto wipes = wipe_ranges.value_or(std::vector<std::pair<karyo::VA, size_t>>{});
            auto syms = extra_symbols.value_or(std::unordered_map<std::string, karyo::VA>{});
            nb::gil_scoped_release rel;
            return p.patch_binary(out_path, vas, use_raw_shim, wipes, syms, extras);
          },
          nb::arg("output_path"), nb::arg("function_vas"), nb::arg("use_raw_state_shim") = false,
          nb::arg("wipe_ranges") = std::nullopt, nb::arg("extra_symbols") = std::nullopt,
          nb::arg("add_imports") = std::nullopt, nb::arg("raw_patches") = nb::none(),
          nb::arg("import_rewrites") = std::nullopt)
      // Workspace & Experiments
      .def_prop_ro("current_branch", [](karyo::Project& p) { return py_str_lossy(p.workspace().current_branch()); })
      .def_prop_ro("head_commit", [](karyo::Project& p) { return py_str_lossy(p.workspace().head_commit()); })
      .def_prop_ro("branches",
                   [](karyo::Project& p) {
                     nb::list out;
                     for (const auto& b : p.workspace().list_branches()) out.append(py_str_lossy(b));
                     return out;
                   })
      .def(
          "history",
          [](karyo::Project& p, size_t limit) {
            nb::list out;
            for (const auto& c : p.workspace().history(limit)) {
              nb::dict d;
              d["id"] = py_str_lossy(c.id);
              d["parent_id"] = py_str_lossy(c.parent_id);
              d["branch"] = py_str_lossy(c.branch);
              d["message"] = py_str_lossy(c.message);
              d["timestamp"] = c.timestamp;
              d["metrics_json"] = py_str_lossy(c.metrics_json);
              out.append(std::move(d));
            }
            return out;
          },
          nb::arg("limit") = 50)
      .def("begin_experiment", [](karyo::Project& p, const std::string& name) { return p.workspace().begin_experiment(name); },
           nb::arg("name"))
      .def(
          "commit_experiment",
          [](karyo::Project& p, const std::string& msg, const std::string& metrics_json) {
            return p.workspace().commit_experiment(msg, metrics_json);
          },
          nb::arg("message") = "", nb::arg("metrics_json") = "{}")
      .def("rollback_experiment", [](karyo::Project& p) { p.workspace().rollback_experiment(); })
      .def("checkout", [](karyo::Project& p, const std::string& ref) { p.workspace().checkout(ref); }, nb::arg("ref"))
      .def(
          "save_ir",
          [](karyo::Project& p, karyo::VA va, const karyo::LiftedModule& mod) {
            p.workspace().save_function_ir(va, mod.to_bitcode(), mod.metrics());
          },
          nb::arg("va"), nb::arg("module"))
      .def(
          "load_ir",
          [](karyo::Project& p, karyo::VA va, const std::string& ref) -> std::shared_ptr<karyo::LiftedModule> {
            auto bc = p.workspace().load_function_ir(va, ref);
            if (!bc) return nullptr;
            return std::shared_ptr<karyo::LiftedModule>(karyo::LiftedModule::from_bitcode(*bc, p.image().arch(), va));
          },
          nb::arg("va"), nb::arg("ref") = "")
      .def(
          "save_overlay",
          [](karyo::Project& p, karyo::VA va, const karyo::OverlayMap& ov) { p.workspace().save_function_overlay(va, ov); },
          nb::arg("va"), nb::arg("overlay"))
      .def(
          "load_overlay",
          [](karyo::Project& p, karyo::VA va, const std::string& ref) {
            return p.workspace().load_function_overlay(va, ref);
          },
          nb::arg("va"), nb::arg("ref") = "")
      .def(
          "diff_function",
          [](karyo::Project& p, karyo::VA va, const std::string& from_ref, const std::string& to_ref) {
            return p.workspace().diff_function(va, from_ref, to_ref);
          },
          nb::arg("va"), nb::arg("from_ref") = "HEAD", nb::arg("to_ref") = "");

  // -------------------------------------------------------------------------
  // Standalone engine functions
  // -------------------------------------------------------------------------

  m.def(
      "cobra_simplify_expr",
      [](const std::string& expr, uint32_t bitwidth, bool verify_smt, uint32_t max_vars, uint32_t smt_timeout_ms) {
        nb::gil_scoped_release rel;
        return karyo::CoBRAEngine::simplify_expression(expr, bitwidth, verify_smt, max_vars, smt_timeout_ms);
      },
      nb::arg("expr"), nb::arg("bitwidth") = 64, nb::arg("verify_smt") = true, nb::arg("max_vars") = 16,
      nb::arg("smt_timeout_ms") = 1500);

  m.def(
      "smt_verify_equiv",
      [](const karyo::LiftedModule& ma, const karyo::LiftedModule& mb, const karyo::OverlayMap* ov,
         uint32_t fuzz_rounds, uint32_t timeout_ms, uint32_t max_loop_iters) {
        karyo::EquivOptions opts;
        opts.fuzz_rounds = fuzz_rounds;
        opts.timeout_ms = timeout_ms;
        opts.max_loop_iters = max_loop_iters;
        opts.overlay = ov;
        nb::gil_scoped_release rel;
        return karyo::SmtEngine::verify_equiv(ma, mb, opts);
      },
      nb::arg("mod_a"), nb::arg("mod_b"), nb::arg("overlay").none() = nullptr, nb::arg("fuzz_rounds") = 64,
      nb::arg("timeout_ms") = 5000, nb::arg("max_loop_iters") = 4);

  m.def("lookup_win32_api", [](const std::string& name) { return karyo::lookup_win32_api(name); }, nb::arg("name"));
  m.def("win32_abi_db_size", &karyo::win32_abi_db_size);
  m.def(
      "classify_win32_api_abi",
      [](const std::string& arch, const std::string& name) -> std::string {
        switch (karyo::classify_win32_api_abi(parse_arch(arch), name)) {
          case karyo::Win32ApiAbiStatus::Known:
            return "known";
          case karyo::Win32ApiAbiStatus::X86CleanupOnly:
            return "x86_cleanup_only";
          case karyo::Win32ApiAbiStatus::ArityUnknown:
            return "arity_unknown";
          case karyo::Win32ApiAbiStatus::NotFound:
            return "not_found";
        }
        return "not_found";
      },
      nb::arg("arch"), nb::arg("name"));
  m.def(
      "is_call_effect_abi_resolved",
      [](const std::string& arch, const karyo::CallEffect& eff) {
        return karyo::is_call_effect_abi_resolved(parse_arch(arch), eff);
      },
      nb::arg("arch"), nb::arg("effect"));

  m.def(
      "load_pass_plugin",
      [](const std::string& path) {
        if (path.empty() || path.find('\0') != std::string::npos) {
          throw nb::value_error("Pass plugin path must be non-empty and contain no NUL bytes");
        }
        nb::gil_scoped_release rel;
        return karyo::load_pass_plugin(path);
      },
      nb::arg("path"));
  m.def("loaded_pass_plugins", []() { return karyo::loaded_pass_plugins(); });
}
