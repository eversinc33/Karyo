#define PY_SSIZE_T_CLEAN
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <karyo/cobra_mba.hpp>
#include <karyo/concolic_explorer.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/project.hpp>
#include <karyo/z3_engine.hpp>

#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace nb = nanobind;

namespace {

struct ProjectHandle {
  std::shared_ptr<karyo::Project> ptr;
};
struct OverlayHandle {
  std::shared_ptr<karyo::OverlayMap> ptr;
};
struct ModuleHandle {
  std::shared_ptr<karyo::LiftedModule> ptr;
};
struct SessionHandle {
  std::shared_ptr<karyo::ConcolicSession> ptr;
};
struct StateViewBox {
  const karyo::ConcolicStateView* view = nullptr;
};
struct StateViewHandle {
  std::shared_ptr<StateViewBox> box;
};

template <typename T>
struct HandleTraits;
template <>
struct HandleTraits<karyo::Project> {
  using Handle = ProjectHandle;
  static constexpr const char* kName = "ProjectHandle";
};
template <>
struct HandleTraits<karyo::OverlayMap> {
  using Handle = OverlayHandle;
  static constexpr const char* kName = "OverlayHandle";
};
template <>
struct HandleTraits<karyo::LiftedModule> {
  using Handle = ModuleHandle;
  static constexpr const char* kName = "ModuleHandle";
};
template <>
struct HandleTraits<karyo::ConcolicSession> {
  using Handle = SessionHandle;
  static constexpr const char* kName = "SessionHandle";
};

constexpr const char* kProjectCap = "karyo.Project";
constexpr const char* kOverlayCap = "karyo.OverlayMap";
constexpr const char* kModuleCap = "karyo.LiftedModule";
constexpr const char* kConcolicSessionCap = "karyo.ConcolicSession";

template <typename T>
PyObject* wrap_shared(std::shared_ptr<T> ptr, const char*) {
  using H = typename HandleTraits<T>::Handle;
  return nb::cast(H{std::move(ptr)}).release().ptr();
}

template <typename T>
std::shared_ptr<T> unwrap_shared(PyObject* obj, const char*) {
  using H = typename HandleTraits<T>::Handle;
  if (!obj || obj == Py_None) {
    PyErr_Format(PyExc_TypeError, "Expected %s, got None", HandleTraits<T>::kName);
    return nullptr;
  }
  H* h = nullptr;
  if (!nb::try_cast<H*>(nb::handle(obj), h) || !h) {
    PyErr_Format(PyExc_TypeError, "Expected %s", HandleTraits<T>::kName);
    return nullptr;
  }
  if (!h->ptr) {
    PyErr_SetString(PyExc_RuntimeError, "Invalid or null native Karyo handle");
    return nullptr;
  }
  return h->ptr;
}

PyObject* py_str_lossy(const std::string& s) {
  return PyUnicode_DecodeUTF8(s.data(), static_cast<Py_ssize_t>(s.size()), "replace");
}

karyo::Arch parse_arch(const char* s) {
  std::string a(s ? s : "x86_64");
  if (a == "x86" || a == "x86_32" || a == "i386") return karyo::Arch::X86;
  return karyo::Arch::X86_64;
}

PyObject* metrics_to_dict(const karyo::IRMetrics& m) {
  return Py_BuildValue(
      "{s:k,s:k,s:k,s:k,s:k,s:k,s:k}", "block_count", static_cast<unsigned long>(m.block_count), "insn_count",
      static_cast<unsigned long>(m.insn_count), "alloca_count", static_cast<unsigned long>(m.alloca_count),
      "load_count", static_cast<unsigned long>(m.load_count), "store_count", static_cast<unsigned long>(m.store_count),
      "intrinsic_count", static_cast<unsigned long>(m.intrinsic_count), "indirect_br_count",
      static_cast<unsigned long>(m.indirect_br_count));
}

#define KARYO_PY_TRY try {
#define KARYO_PY_CATCH                             \
  }                                                \
  catch (const std::exception& e) {                \
    PyErr_SetString(PyExc_RuntimeError, e.what()); \
    return nullptr;                                \
  }

// ---- Project ----

PyObject* py_project_create(PyObject*, PyObject* args) {
  const char* bin_path = nullptr;
  const char* ws_dir = nullptr;
  int discover_functions = 1;
  if (!PyArg_ParseTuple(args, "ss|p", &bin_path, &ws_dir, &discover_functions)) return nullptr;
  KARYO_PY_TRY
  auto p = karyo::Project::create(bin_path, ws_dir, discover_functions != 0);
  return wrap_shared(std::shared_ptr<karyo::Project>(std::move(p)), kProjectCap);
  KARYO_PY_CATCH
}

PyObject* py_project_open(PyObject*, PyObject* args) {
  const char* ws_dir = nullptr;
  if (!PyArg_ParseTuple(args, "s", &ws_dir)) return nullptr;
  KARYO_PY_TRY
  auto p = karyo::Project::open(ws_dir);
  return wrap_shared(std::shared_ptr<karyo::Project>(std::move(p)), kProjectCap);
  KARYO_PY_CATCH
}

PyObject* py_project_from_raw_code(PyObject*, PyObject* args) {
  const char* arch_s = nullptr;
  unsigned long long image_base = 0;
  unsigned long long code_va = 0;
  Py_buffer buf{};
  const char* ws_dir = nullptr;
  if (!PyArg_ParseTuple(args, "sKKy*s", &arch_s, &image_base, &code_va, &buf, &ws_dir)) {
    return nullptr;
  }
  std::vector<uint8_t> code(static_cast<const uint8_t*>(buf.buf), static_cast<const uint8_t*>(buf.buf) + buf.len);
  PyBuffer_Release(&buf);
  KARYO_PY_TRY
  auto p = karyo::Project::from_raw_code(parse_arch(arch_s), image_base, code_va, code, ws_dir);
  return wrap_shared(std::shared_ptr<karyo::Project>(std::move(p)), kProjectCap);
  KARYO_PY_CATCH
}

PyObject* py_project_info(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  const auto& img = proj->image();
  PyObject* cookie_obj = img.security_cookie_va().has_value() ? PyLong_FromUnsignedLongLong(*img.security_cookie_va())
                                                              : Py_NewRef(Py_None);
  return Py_BuildValue("{s:s,s:K,s:K,s:s,s:s,s:s,s:N}", "arch", karyo::arch_name(img.arch()), "image_base",
                       static_cast<unsigned long long>(img.image_base()), "entry_point",
                       static_cast<unsigned long long>(img.entry_point()), "path", img.path().c_str(), "sha256",
                       img.sha256().c_str(), "workspace_dir", proj->workspace().dir().c_str(), "security_cookie_va",
                       cookie_obj);
  KARYO_PY_CATCH
}

PyObject* py_project_sections(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  const auto& secs = proj->image().sections();
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(secs.size()));
  for (size_t i = 0; i < secs.size(); ++i) {
    const auto& s = secs[i];
    std::string perm;
    perm += karyo::has_perm(s.perm, karyo::MemPerm::Read) ? 'r' : '-';
    perm += karyo::has_perm(s.perm, karyo::MemPerm::Write) ? 'w' : '-';
    perm += karyo::has_perm(s.perm, karyo::MemPerm::Exec) ? 'x' : '-';
    PyObject* item = Py_BuildValue("{s:N,s:K,s:K,s:K,s:s}", "name", py_str_lossy(s.name), "va",
                                   static_cast<unsigned long long>(s.va), "virtual_size",
                                   static_cast<unsigned long long>(s.virtual_size), "raw_size",
                                   static_cast<unsigned long long>(s.raw_size), "perm", perm.c_str());
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
  }
  return list;
  KARYO_PY_CATCH
}

PyObject* py_project_imports(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  const auto& imps = proj->image().imports();
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(imps.size()));
  for (size_t i = 0; i < imps.size(); ++i) {
    const auto& imp = imps[i];
    PyObject* item = Py_BuildValue("{s:N,s:N,s:H,s:K}", "dll", py_str_lossy(imp.dll), "name", py_str_lossy(imp.name),
                                   "ordinal", imp.ordinal, "iat_va", static_cast<unsigned long long>(imp.iat_va));
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
  }
  return list;
  KARYO_PY_CATCH
}

PyObject* py_project_exports(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  const auto& exps = proj->image().exports();
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(exps.size()));
  for (size_t i = 0; i < exps.size(); ++i) {
    const auto& e = exps[i];
    PyObject* item = Py_BuildValue("{s:N,s:k,s:K}", "name", py_str_lossy(e.name), "ordinal",
                                   static_cast<unsigned long>(e.ordinal), "va", static_cast<unsigned long long>(e.va));
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
  }
  return list;
  KARYO_PY_CATCH
}

PyObject* py_project_pdata_entries(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  const auto& entries = proj->image().pdata_entries();
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(entries.size()));
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& p = entries[i];
    PyObject* item = Py_BuildValue("{s:K,s:K,s:K}", "start_va", static_cast<unsigned long long>(p.start_va), "end_va",
                                   static_cast<unsigned long long>(p.end_va), "unwind_va",
                                   static_cast<unsigned long long>(p.unwind_va));
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
  }
  return list;
  KARYO_PY_CATCH
}

PyObject* py_project_functions(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  auto funcs = proj->functions();
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(funcs.size()));
  for (size_t i = 0; i < funcs.size(); ++i) {
    const auto& f = funcs[i];
    PyObject* item =
        Py_BuildValue("{s:K,s:N,s:K,s:s}", "va", static_cast<unsigned long long>(f.va), "name", py_str_lossy(f.name),
                      "size_hint", static_cast<unsigned long long>(f.size_hint), "source", f.source.c_str());
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
  }
  return list;
  KARYO_PY_CATCH
}

PyObject* py_project_add_function(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  const char* name = "";
  unsigned long long size_hint = 0;
  if (!PyArg_ParseTuple(args, "OK|sK", &cap, &va, &name, &size_hint)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  auto f = proj->add_function(va, name ? name : "", size_hint);
  return Py_BuildValue("{s:K,s:s,s:K,s:s}", "va", static_cast<unsigned long long>(f.va), "name", f.name.c_str(),
                       "size_hint", static_cast<unsigned long long>(f.size_hint), "source", f.source.c_str());
  KARYO_PY_CATCH
}

PyObject* py_project_triage(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long limit = 20;
  if (!PyArg_ParseTuple(args, "O|k", &cap, &limit)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  auto rows = proj->triage(limit);
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(rows.size()));
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    PyObject* item =
        Py_BuildValue("{s:K,s:N,s:k,s:k,s:k,s:k,s:k,s:k,s:d,s:d}", "va", static_cast<unsigned long long>(r.va), "name",
                      py_str_lossy(r.name), "block_count", static_cast<unsigned long>(r.block_count), "insn_count",
                      static_cast<unsigned long>(r.insn_count), "edge_count", static_cast<unsigned long>(r.edge_count),
                      "cyclomatic_complexity", static_cast<unsigned long>(r.cyclomatic_complexity),
                      "indirect_branch_count", static_cast<unsigned long>(r.indirect_branch_count), "bitwise_op_count",
                      static_cast<unsigned long>(r.bitwise_op_count), "bitwise_ratio", r.bitwise_ratio,
                      "obfuscation_score", r.obfuscation_score);
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
  }
  return list;
  KARYO_PY_CATCH
}

PyObject* instruction_to_dict(const karyo::InstructionInfo& ii) {
  PyObject* bbytes = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(ii.raw_bytes.data()),
                                               static_cast<Py_ssize_t>(ii.raw_bytes.size()));
  PyObject* dt_obj = ii.direct_target ? PyLong_FromUnsignedLongLong(*ii.direct_target) : Py_NewRef(Py_None);
  PyObject* mt_obj = ii.mem_target ? PyLong_FromUnsignedLongLong(*ii.mem_target) : Py_NewRef(Py_None);
  PyObject* ops_list = PyList_New(static_cast<Py_ssize_t>(ii.operands.size()));
  for (size_t i = 0; i < ii.operands.size(); ++i) {
    const auto& op = ii.operands[i];
    PyObject* op_dict =
        Py_BuildValue("{s:s,s:H,s:s,s:s,s:s,s:s,s:s,s:B,s:L,s:K,s:L,s:O}", "type", op.type.c_str(), "size_bits",
                      op.size_bits, "access", op.access.c_str(), "reg", op.reg.c_str(), "segment", op.segment.c_str(),
                      "base_reg", op.base_reg.c_str(), "index_reg", op.index_reg.c_str(), "scale", op.scale, "disp",
                      static_cast<long long>(op.disp), "imm", static_cast<unsigned long long>(op.imm), "signed_imm",
                      static_cast<long long>(op.signed_imm), "is_signed", op.is_signed ? Py_True : Py_False);
    PyList_SET_ITEM(ops_list, static_cast<Py_ssize_t>(i), op_dict);
  }
  return Py_BuildValue(
      "{s:K,s:B,s:N,s:s,s:s,s:O,s:O,s:O,s:O,s:O,s:N,s:N,s:N}", "va", static_cast<unsigned long long>(ii.va), "length",
      ii.length, "bytes", bbytes, "mnemonic", ii.mnemonic.c_str(), "text", ii.text.c_str(), "is_branch",
      ii.is_branch ? Py_True : Py_False, "is_conditional", ii.is_conditional ? Py_True : Py_False, "is_call",
      ii.is_call ? Py_True : Py_False, "is_ret", ii.is_ret ? Py_True : Py_False, "is_indirect",
      ii.is_indirect ? Py_True : Py_False, "direct_target", dt_obj, "mem_target", mt_obj, "operands", ops_list);
}

PyObject* py_project_disasm(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  unsigned long max_insns = 64;
  PyObject* ov_cap = Py_None;
  if (!PyArg_ParseTuple(args, "OK|kO", &cap, &va, &max_insns, &ov_cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_cap != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
    if (!ov) return nullptr;
  }
  KARYO_PY_TRY
  const auto& mem = ov ? *ov : proj->image().base_overlay();
  auto insns = proj->disasm().disassemble_range(mem, va, max_insns);
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(insns.size()));
  for (size_t i = 0; i < insns.size(); ++i) {
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), instruction_to_dict(insns[i]));
  }
  return list;
  KARYO_PY_CATCH
}

bool parse_extra_edges_dict(PyObject* extra_dict, std::unordered_map<karyo::VA, std::vector<karyo::VA>>& extra_edges) {
  if (!extra_dict || extra_dict == Py_None) return true;
  if (!PyDict_Check(extra_dict)) {
    PyErr_SetString(PyExc_TypeError, "extra_edges must be a dict[int, Sequence[int]]");
    return false;
  }
  PyObject *k, *v;
  Py_ssize_t pos = 0;
  while (PyDict_Next(extra_dict, &pos, &k, &v)) {
    karyo::VA from_va = PyLong_AsUnsignedLongLong(k);
    if (PyErr_Occurred()) return false;
    std::vector<karyo::VA> targets;
    PyObject* iter = PyObject_GetIter(v);
    if (!iter) return false;
    PyObject* item = nullptr;
    while ((item = PyIter_Next(iter)) != nullptr) {
      targets.push_back(PyLong_AsUnsignedLongLong(item));
      Py_DECREF(item);
    }
    Py_DECREF(iter);
    if (PyErr_Occurred()) return false;
    extra_edges[from_va] = std::move(targets);
  }
  return true;
}

PyObject* py_project_build_cfg(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  PyObject* ov_cap = Py_None;
  PyObject* extra_dict = Py_None;
  unsigned long max_blocks = 4096;
  if (!PyArg_ParseTuple(args, "OK|OOk", &cap, &va, &ov_cap, &extra_dict, &max_blocks)) {
    return nullptr;
  }
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_cap != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
    if (!ov) return nullptr;
  }
  std::unordered_map<karyo::VA, std::vector<karyo::VA>> extra_edges;
  if (!parse_extra_edges_dict(extra_dict, extra_edges)) return nullptr;
  KARYO_PY_TRY
  auto cfg = proj->build_cfg(va, ov.get(), extra_edges, max_blocks);
  PyObject* blocks_list = PyList_New(static_cast<Py_ssize_t>(cfg.blocks.size()));
  Py_ssize_t bi = 0;
  for (const auto& [bva, bb] : cfg.blocks) {
    PyObject* succs = PyList_New(static_cast<Py_ssize_t>(bb.successors.size()));
    for (size_t s = 0; s < bb.successors.size(); ++s) {
      PyList_SET_ITEM(succs, static_cast<Py_ssize_t>(s), PyLong_FromUnsignedLongLong(bb.successors[s]));
    }
    PyObject* insns = PyList_New(static_cast<Py_ssize_t>(bb.instructions.size()));
    for (size_t j = 0; j < bb.instructions.size(); ++j) {
      PyList_SET_ITEM(insns, static_cast<Py_ssize_t>(j), instruction_to_dict(bb.instructions[j]));
    }
    PyObject* bdict = Py_BuildValue(
        "{s:K,s:K,s:N,s:N,s:O,s:O}", "start_va", static_cast<unsigned long long>(bb.start_va), "end_va",
        static_cast<unsigned long long>(bb.end_va), "instructions", insns, "successors", succs, "has_indirect_branch",
        bb.has_indirect_branch ? Py_True : Py_False, "is_return_block", bb.is_return_block ? Py_True : Py_False);
    PyList_SET_ITEM(blocks_list, bi++, bdict);
  }
  PyObject* unres = PyList_New(static_cast<Py_ssize_t>(cfg.unresolved_indirect_blocks.size()));
  for (size_t u = 0; u < cfg.unresolved_indirect_blocks.size(); ++u) {
    PyList_SET_ITEM(unres, static_cast<Py_ssize_t>(u), PyLong_FromUnsignedLongLong(cfg.unresolved_indirect_blocks[u]));
  }
  return Py_BuildValue("{s:K,s:N,s:N,s:O,s:k}", "entry_va", static_cast<unsigned long long>(cfg.entry_va), "blocks",
                       blocks_list, "unresolved_indirect_blocks", unres, "truncated",
                       cfg.truncated ? Py_True : Py_False, "reachable_leaders",
                       static_cast<unsigned long>(cfg.reachable_leaders));
  KARYO_PY_CATCH
}

PyObject* py_project_base_overlay(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  auto ov = std::make_shared<karyo::OverlayMap>(proj->image().clone_overlay());
  return wrap_shared(ov, kOverlayCap);
  KARYO_PY_CATCH
}

PyObject* py_project_lift_function(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  PyObject* ov_cap = Py_None;
  int elim_dead_flags = 1;
  int promote_regs = 1;
  int fold_overlay = 1;
  int raw_state_abi = 0;
  const char* opt_pipeline = "mem2reg,instcombine,dce";
  PyObject* extra_dict = Py_None;
  unsigned long max_blocks = 4096;
  if (!PyArg_ParseTuple(args, "OK|OppppsOk", &cap, &va, &ov_cap, &elim_dead_flags, &promote_regs, &fold_overlay,
                        &raw_state_abi, &opt_pipeline, &extra_dict, &max_blocks)) {
    return nullptr;
  }
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_cap != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
    if (!ov) return nullptr;
  }
  std::unordered_map<karyo::VA, std::vector<karyo::VA>> extra_edges;
  if (!parse_extra_edges_dict(extra_dict, extra_edges)) return nullptr;
  KARYO_PY_TRY
  karyo::LiftOptions opts;
  opts.eliminate_dead_flags = elim_dead_flags != 0;
  opts.promote_registers = promote_regs != 0;
  opts.fold_overlay_constants = fold_overlay != 0;
  opts.raw_state_abi = raw_state_abi != 0;
  opts.opt_pipeline = opt_pipeline ? opt_pipeline : "";
  auto mod = proj->lift_function(va, ov.get(), opts, extra_edges, max_blocks);
  return wrap_shared(std::shared_ptr<karyo::LiftedModule>(std::move(mod)), kModuleCap);
  KARYO_PY_CATCH
}

// ---- OverlayMap ----

PyObject* py_overlay_create(PyObject*, PyObject*) {
  KARYO_PY_TRY
  return wrap_shared(std::make_shared<karyo::OverlayMap>(), kOverlayCap);
  KARYO_PY_CATCH
}

PyObject* py_overlay_clone(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto ov = unwrap_shared<karyo::OverlayMap>(cap, kOverlayCap);
  if (!ov) return nullptr;
  KARYO_PY_TRY
  return wrap_shared(std::make_shared<karyo::OverlayMap>(ov->clone()), kOverlayCap);
  KARYO_PY_CATCH
}

PyObject* py_overlay_add_region(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  Py_buffer buf{};
  int mut_int = 0;
  const char* label = "";
  if (!PyArg_ParseTuple(args, "OKy*|is", &cap, &va, &buf, &mut_int, &label)) return nullptr;
  auto ov = unwrap_shared<karyo::OverlayMap>(cap, kOverlayCap);
  std::vector<uint8_t> data(static_cast<const uint8_t*>(buf.buf), static_cast<const uint8_t*>(buf.buf) + buf.len);
  PyBuffer_Release(&buf);
  if (!ov) return nullptr;
  KARYO_PY_TRY
  ov->add_region(va, std::move(data), static_cast<karyo::MemoryMutability>(mut_int), label);
  Py_RETURN_NONE;
  KARYO_PY_CATCH
}

PyObject* py_overlay_mark_const(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  unsigned long size = 0;
  const char* label = "const_mark";
  if (!PyArg_ParseTuple(args, "OKk|s", &cap, &va, &size, &label)) return nullptr;
  auto ov = unwrap_shared<karyo::OverlayMap>(cap, kOverlayCap);
  if (!ov) return nullptr;
  KARYO_PY_TRY
  bool ok = ov->mark_const_range(va, size, label);
  return PyBool_FromLong(ok ? 1 : 0);
  KARYO_PY_CATCH
}

PyObject* py_overlay_mark_mutable(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  unsigned long size = 0;
  const char* label = "mutable_mark";
  if (!PyArg_ParseTuple(args, "OKk|s", &cap, &va, &size, &label)) return nullptr;
  auto ov = unwrap_shared<karyo::OverlayMap>(cap, kOverlayCap);
  if (!ov) return nullptr;
  KARYO_PY_TRY
  bool ok = ov->mark_mutable_range(va, size, label);
  return PyBool_FromLong(ok ? 1 : 0);
  KARYO_PY_CATCH
}

PyObject* py_overlay_mark_volatile(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  unsigned long size = 0;
  const char* label = "volatile_mark";
  if (!PyArg_ParseTuple(args, "OKk|s", &cap, &va, &size, &label)) return nullptr;
  auto ov = unwrap_shared<karyo::OverlayMap>(cap, kOverlayCap);
  if (!ov) return nullptr;
  KARYO_PY_TRY
  bool ok = ov->mark_volatile_range(va, size, label);
  return PyBool_FromLong(ok ? 1 : 0);
  KARYO_PY_CATCH
}

PyObject* py_overlay_read(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  unsigned long size = 0;
  if (!PyArg_ParseTuple(args, "OKk", &cap, &va, &size)) return nullptr;
  auto ov = unwrap_shared<karyo::OverlayMap>(cap, kOverlayCap);
  if (!ov) return nullptr;
  KARYO_PY_TRY
  auto bytes = ov->read(va, size);
  if (!bytes) Py_RETURN_NONE;
  return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(bytes->data()),
                                   static_cast<Py_ssize_t>(bytes->size()));
  KARYO_PY_CATCH
}

PyObject* py_overlay_read_const_uint(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  unsigned long width = 0;
  if (!PyArg_ParseTuple(args, "OKk", &cap, &va, &width)) return nullptr;
  auto ov = unwrap_shared<karyo::OverlayMap>(cap, kOverlayCap);
  if (!ov) return nullptr;
  KARYO_PY_TRY
  auto v = ov->read_const_uint(va, width);
  if (!v) Py_RETURN_NONE;
  return PyLong_FromUnsignedLongLong(*v);
  KARYO_PY_CATCH
}

PyObject* py_overlay_is_constant(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  unsigned long size = 1;
  if (!PyArg_ParseTuple(args, "OK|k", &cap, &va, &size)) return nullptr;
  auto ov = unwrap_shared<karyo::OverlayMap>(cap, kOverlayCap);
  if (!ov) return nullptr;
  KARYO_PY_TRY
  return PyBool_FromLong(ov->is_constant(va, size) ? 1 : 0);
  KARYO_PY_CATCH
}

// ---- LiftedModule ----

PyObject* py_module_ir_string(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  std::string s = m->to_ir_string();
  return py_str_lossy(s);
  KARYO_PY_CATCH
}

PyObject* py_module_bitcode(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  auto bc = m->to_bitcode();
  return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(bc.data()), static_cast<Py_ssize_t>(bc.size()));
  KARYO_PY_CATCH
}

PyObject* py_module_from_bitcode(PyObject*, PyObject* args) {
  Py_buffer buf{};
  const char* arch_s = "x86_64";
  unsigned long long entry_va = 0;
  if (!PyArg_ParseTuple(args, "y*|sK", &buf, &arch_s, &entry_va)) return nullptr;
  std::vector<uint8_t> bc(static_cast<const uint8_t*>(buf.buf), static_cast<const uint8_t*>(buf.buf) + buf.len);
  PyBuffer_Release(&buf);
  KARYO_PY_TRY
  auto m = karyo::LiftedModule::from_bitcode(bc, parse_arch(arch_s), entry_va);
  return wrap_shared(std::shared_ptr<karyo::LiftedModule>(std::move(m)), kModuleCap);
  KARYO_PY_CATCH
}

PyObject* py_module_from_ir(PyObject*, PyObject* args) {
  const char* ir_s = nullptr;
  Py_ssize_t ir_len = 0;
  const char* arch_s = "x86_64";
  unsigned long long entry_va = 0;
  if (!PyArg_ParseTuple(args, "s#|sK", &ir_s, &ir_len, &arch_s, &entry_va)) return nullptr;
  KARYO_PY_TRY
  auto m = karyo::LiftedModule::from_ir(std::string(ir_s, static_cast<size_t>(ir_len)), parse_arch(arch_s), entry_va);
  return wrap_shared(std::shared_ptr<karyo::LiftedModule>(std::move(m)), kModuleCap);
  KARYO_PY_CATCH
}

PyObject* py_module_from_ir_like(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  const char* ir_s = nullptr;
  Py_ssize_t ir_len = 0;
  if (!PyArg_ParseTuple(args, "Os#", &cap, &ir_s, &ir_len)) return nullptr;
  auto orig = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!orig) return nullptr;
  KARYO_PY_TRY
  auto m = karyo::LiftedModule::from_ir(std::string(ir_s, static_cast<size_t>(ir_len)), orig->arch(), orig->entry_va());
  if (m->image_end() <= m->image_base() && orig->image_end() > orig->image_base()) {
    m->set_image_bounds(orig->image_base(), orig->image_end());
  }
  return wrap_shared(std::shared_ptr<karyo::LiftedModule>(std::move(m)), kModuleCap);
  KARYO_PY_CATCH
}

PyObject* py_module_image_bounds(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  return Py_BuildValue("(KK)", static_cast<unsigned long long>(m->image_base()),
                       static_cast<unsigned long long>(m->image_end()));
}

PyObject* py_module_external_call_targets(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  auto targets = m->external_call_targets();
  PyObject* lst = PyList_New(static_cast<Py_ssize_t>(targets.size()));
  if (!lst) return nullptr;
  for (size_t i = 0; i < targets.size(); ++i) {
    PyObject* item = PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(targets[i]));
    if (!item) {
      Py_DECREF(lst);
      return nullptr;
    }
    PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i), item);
  }
  return lst;
  KARYO_PY_CATCH
}

PyObject* py_module_metrics(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  return metrics_to_dict(m->metrics());
  KARYO_PY_CATCH
}

static void dict_set_steal(PyObject* d, const char* key, PyObject* val) {
  if (!val) return;
  PyDict_SetItemString(d, key, val);
  Py_DECREF(val);
}

static void dict_set_u64(PyObject* d, const char* key, uint64_t val) {
  dict_set_steal(d, key, PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(val)));
}

static void dict_set_str(PyObject* d, const char* key, const std::string& val) {
  dict_set_steal(d, key, py_str_lossy(val));
}

static void dict_set_bool(PyObject* d, const char* key, bool val) {
  PyDict_SetItemString(d, key, val ? Py_True : Py_False);
}

PyObject* py_module_inspect_blocks(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  auto blocks = m->inspect_blocks();
  PyObject* blist = PyList_New(static_cast<Py_ssize_t>(blocks.size()));
  for (size_t bi = 0; bi < blocks.size(); ++bi) {
    const auto& b = blocks[bi];
    PyObject* bd = PyDict_New();
    dict_set_u64(bd, "index", b.index);
    dict_set_str(bd, "name", b.name);
    if (b.va.has_value()) {
      dict_set_u64(bd, "va", *b.va);
    } else {
      PyDict_SetItemString(bd, "va", Py_None);
    }
    PyObject* preds = PyList_New(static_cast<Py_ssize_t>(b.preds.size()));
    for (size_t k = 0; k < b.preds.size(); ++k) {
      PyList_SET_ITEM(preds, static_cast<Py_ssize_t>(k), PyUnicode_FromString(b.preds[k].c_str()));
    }
    dict_set_steal(bd, "preds", preds);

    PyObject* succs = PyList_New(static_cast<Py_ssize_t>(b.succs.size()));
    for (size_t k = 0; k < b.succs.size(); ++k) {
      PyList_SET_ITEM(succs, static_cast<Py_ssize_t>(k), PyUnicode_FromString(b.succs[k].c_str()));
    }
    dict_set_steal(bd, "succs", succs);

    PyObject* ilist = PyList_New(static_cast<Py_ssize_t>(b.insts.size()));
    for (size_t ii = 0; ii < b.insts.size(); ++ii) {
      const auto& ins = b.insts[ii];
      PyObject* id = PyDict_New();
      dict_set_u64(id, "bb_index", ins.bb_index);
      dict_set_u64(id, "inst_index", ins.inst_index);
      dict_set_str(id, "parent", ins.parent);
      dict_set_str(id, "name", ins.name);
      dict_set_str(id, "opcode", ins.opcode);
      dict_set_str(id, "type", ins.type);
      dict_set_u64(id, "bitwidth", ins.bitwidth);
      if (ins.addrspace.has_value()) {
        dict_set_u64(id, "addrspace", *ins.addrspace);
      } else {
        PyDict_SetItemString(id, "addrspace", Py_None);
      }
      if (ins.va.has_value()) {
        dict_set_u64(id, "va", *ins.va);
      } else {
        PyDict_SetItemString(id, "va", Py_None);
      }
      if (ins.callee.has_value()) {
        dict_set_str(id, "callee", *ins.callee);
      } else {
        PyDict_SetItemString(id, "callee", Py_None);
      }
      if (ins.predicate.has_value()) {
        dict_set_steal(id, "predicate", PyUnicode_FromString(ins.predicate->c_str()));
      } else {
        PyDict_SetItemString(id, "predicate", Py_None);
      }
      PyObject* flags = PyList_New(static_cast<Py_ssize_t>(ins.flags.size()));
      for (size_t fi = 0; fi < ins.flags.size(); ++fi) {
        PyList_SET_ITEM(flags, static_cast<Py_ssize_t>(fi), PyUnicode_FromString(ins.flags[fi].c_str()));
      }
      dict_set_steal(id, "flags", flags);
      dict_set_u64(id, "num_uses", ins.num_uses);
      dict_set_str(id, "text", ins.text);

      PyObject* olist = PyList_New(static_cast<Py_ssize_t>(ins.operands.size()));
      for (size_t oi = 0; oi < ins.operands.size(); ++oi) {
        const auto& op = ins.operands[oi];
        PyObject* od = PyDict_New();
        dict_set_str(od, "name", op.name);
        dict_set_str(od, "type", op.type);
        dict_set_u64(od, "bitwidth", op.bitwidth);
        if (op.addrspace.has_value()) {
          dict_set_u64(od, "addrspace", *op.addrspace);
        } else {
          PyDict_SetItemString(od, "addrspace", Py_None);
        }
        dict_set_bool(od, "is_const", op.is_const);
        if (op.const_int.has_value()) {
          dict_set_u64(od, "const_int", *op.const_int);
        } else if (op.const_int_hex.has_value()) {
          PyObject* pv = PyLong_FromString(op.const_int_hex->c_str(), nullptr, 16);
          if (!pv) {
            Py_DECREF(od);
            Py_DECREF(olist);
            Py_DECREF(id);
            Py_DECREF(ilist);
            Py_DECREF(bd);
            Py_DECREF(blist);
            return nullptr;
          }
          dict_set_steal(od, "const_int", pv);
        } else {
          PyDict_SetItemString(od, "const_int", Py_None);
        }
        dict_set_bool(od, "is_arg", op.is_arg);
        dict_set_bool(od, "is_inst", op.is_inst);
        if (op.def_bb_index.has_value()) {
          dict_set_u64(od, "def_bb_index", *op.def_bb_index);
        } else {
          PyDict_SetItemString(od, "def_bb_index", Py_None);
        }
        if (op.def_inst_index.has_value()) {
          dict_set_u64(od, "def_inst_index", *op.def_inst_index);
        } else {
          PyDict_SetItemString(od, "def_inst_index", Py_None);
        }
        PyList_SET_ITEM(olist, static_cast<Py_ssize_t>(oi), od);
      }
      dict_set_steal(id, "operands", olist);
      PyList_SET_ITEM(ilist, static_cast<Py_ssize_t>(ii), id);
    }
    dict_set_steal(bd, "insts", ilist);
    PyList_SET_ITEM(blist, static_cast<Py_ssize_t>(bi), bd);
  }
  return blist;
  KARYO_PY_CATCH
}

PyObject* py_module_fold_load_const(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long bb_idx = 0;
  unsigned long inst_idx = 0;
  unsigned long long value = 0;
  if (!PyArg_ParseTuple(args, "OkkK", &cap, &bb_idx, &inst_idx, &value)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  bool ok =
      m->fold_load_const(static_cast<uint32_t>(bb_idx), static_cast<uint32_t>(inst_idx), static_cast<uint64_t>(value));
  return PyBool_FromLong(ok ? 1 : 0);
  KARYO_PY_CATCH
}

PyObject* py_module_fold_table_load(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long bb_idx = 0;
  unsigned long inst_idx = 0;
  unsigned long long base_va = 0;
  unsigned long long lo = 0;
  unsigned long long hi = 0;
  PyObject* ov_cap = nullptr;
  int require_const = 0;
  if (!PyArg_ParseTuple(args, "OkkKKKO|p", &cap, &bb_idx, &inst_idx, &base_va, &lo, &hi, &ov_cap, &require_const)) {
    return nullptr;
  }
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  auto ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
  if (!m || !ov) return nullptr;
  KARYO_PY_TRY
  bool ok = m->fold_table_load(static_cast<uint32_t>(bb_idx), static_cast<uint32_t>(inst_idx),
                               static_cast<karyo::VA>(base_va), static_cast<uint64_t>(lo), static_cast<uint64_t>(hi),
                               *ov, require_const != 0);
  return PyBool_FromLong(ok ? 1 : 0);
  KARYO_PY_CATCH
}

PyObject* py_module_replace_uses_with_const(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long bb_idx = 0;
  unsigned long inst_idx = 0;
  unsigned long long value = 0;
  int erase_if_unused = 1;
  if (!PyArg_ParseTuple(args, "OkkK|p", &cap, &bb_idx, &inst_idx, &value, &erase_if_unused)) {
    return nullptr;
  }
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  bool ok = m->replace_uses_with_const(static_cast<uint32_t>(bb_idx), static_cast<uint32_t>(inst_idx),
                                       static_cast<uint64_t>(value), erase_if_unused != 0);
  return PyBool_FromLong(ok ? 1 : 0);
  KARYO_PY_CATCH
}

PyObject* py_module_erase_if_dead(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long bb_idx = 0;
  unsigned long inst_idx = 0;
  if (!PyArg_ParseTuple(args, "Okk", &cap, &bb_idx, &inst_idx)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  bool ok = m->erase_if_dead(static_cast<uint32_t>(bb_idx), static_cast<uint32_t>(inst_idx));
  return PyBool_FromLong(ok ? 1 : 0);
  KARYO_PY_CATCH
}

PyObject* py_module_replace_indirect_br(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long bb_idx = 0;
  unsigned long inst_idx = 0;
  PyObject* cases_obj = nullptr;
  const char* default_block = "";
  if (!PyArg_ParseTuple(args, "OkkO|s", &cap, &bb_idx, &inst_idx, &cases_obj, &default_block)) {
    return nullptr;
  }
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;

  std::vector<std::pair<uint64_t, std::string>> cases;
  if (PyDict_Check(cases_obj)) {
    PyObject* key = nullptr;
    PyObject* val = nullptr;
    Py_ssize_t pos = 0;
    while (PyDict_Next(cases_obj, &pos, &key, &val)) {
      unsigned long long cv = PyLong_AsUnsignedLongLong(key);
      if (PyErr_Occurred()) return nullptr;
      const char* bn = PyUnicode_AsUTF8(val);
      if (!bn) return nullptr;
      cases.emplace_back(static_cast<uint64_t>(cv), std::string(bn));
    }
  } else {
    PyObject* seq = PySequence_Fast(cases_obj, "cases must be a dict or sequence of (int, str)");
    if (!seq) return nullptr;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    for (Py_ssize_t i = 0; i < n; ++i) {
      PyObject* item = PySequence_Fast_GET_ITEM(seq, i);
      unsigned long long cv = 0;
      const char* bn = nullptr;
      if (!PyArg_ParseTuple(item, "Ks", &cv, &bn)) {
        Py_DECREF(seq);
        return nullptr;
      }
      cases.emplace_back(static_cast<uint64_t>(cv), std::string(bn));
    }
    Py_DECREF(seq);
  }

  KARYO_PY_TRY
  bool ok = m->replace_indirect_br(static_cast<uint32_t>(bb_idx), static_cast<uint32_t>(inst_idx), cases,
                                   default_block ? std::string(default_block) : "");
  return PyBool_FromLong(ok ? 1 : 0);
  KARYO_PY_CATCH
}

PyObject* py_module_redirect_branch(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long bb_idx = 0;
  unsigned long inst_idx = 0;
  const char* old_succ = nullptr;
  const char* new_succ = nullptr;
  if (!PyArg_ParseTuple(args, "Okkss", &cap, &bb_idx, &inst_idx, &old_succ, &new_succ)) {
    return nullptr;
  }
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  bool ok = m->redirect_branch(static_cast<uint32_t>(bb_idx), static_cast<uint32_t>(inst_idx), old_succ, new_succ);
  return PyBool_FromLong(ok ? 1 : 0);
  KARYO_PY_CATCH
}

PyObject* py_module_eval_boolean_cone(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long bb_idx = 0;
  unsigned long inst_idx = 0;
  int strict_01 = 1;
  unsigned long max_leaves = 14;
  if (!PyArg_ParseTuple(args, "Okk|pk", &cap, &bb_idx, &inst_idx, &strict_01, &max_leaves)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  auto res = m->eval_boolean_cone(static_cast<uint32_t>(bb_idx), static_cast<uint32_t>(inst_idx), strict_01 != 0,
                                  static_cast<uint32_t>(max_leaves));
  if (!res) Py_RETURN_NONE;
  PyObject* lst = PyList_New(static_cast<Py_ssize_t>(res->size()));
  for (size_t i = 0; i < res->size(); ++i) {
    PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i),
                    PyLong_FromUnsignedLongLong(static_cast<unsigned long long>((*res)[i])));
  }
  return lst;
  KARYO_PY_CATCH
}

PyObject* py_module_dominates(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  const char* bb_a = nullptr;
  const char* bb_b = nullptr;
  if (!PyArg_ParseTuple(args, "Oss", &cap, &bb_a, &bb_b)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  return PyBool_FromLong(m->dominates(bb_a, bb_b) ? 1 : 0);
  KARYO_PY_CATCH
}

PyObject* py_module_fold_icmp(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long bb_idx = 0;
  unsigned long inst_idx = 0;
  int value = 0;
  if (!PyArg_ParseTuple(args, "Okkp", &cap, &bb_idx, &inst_idx, &value)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  bool ok = m->fold_icmp(static_cast<uint32_t>(bb_idx), static_cast<uint32_t>(inst_idx), value != 0);
  return PyBool_FromLong(ok ? 1 : 0);
  KARYO_PY_CATCH
}

namespace {
bool parse_ir_transaction_op(PyObject* d, karyo::IRTransactionOp& op) {
  if (!d || !PyDict_Check(d)) {
    PyErr_SetString(PyExc_TypeError, "Each transaction op must be a dict");
    return false;
  }
  PyObject* kind_obj = PyDict_GetItemString(d, "kind");
  if (!kind_obj || !PyUnicode_Check(kind_obj)) {
    PyErr_SetString(PyExc_TypeError, "IRTransaction op requires string 'kind'");
    return false;
  }
  const char* kind_s = PyUnicode_AsUTF8(kind_obj);
  if (!kind_s) return false;
  std::string kind(kind_s);

  PyObject* bb_obj = PyDict_GetItemString(d, "bb_index");
  PyObject* inst_obj = PyDict_GetItemString(d, "inst_index");
  if (!bb_obj || !PyLong_Check(bb_obj) || !inst_obj || !PyLong_Check(inst_obj)) {
    PyErr_SetString(PyExc_TypeError, "IRTransaction op requires integer 'bb_index' and 'inst_index'");
    return false;
  }
  unsigned long bb_idx = PyLong_AsUnsignedLong(bb_obj);
  if (PyErr_Occurred()) return false;
  unsigned long inst_idx = PyLong_AsUnsignedLong(inst_obj);
  if (PyErr_Occurred()) return false;
  op.bb_index = static_cast<uint32_t>(bb_idx);
  op.inst_index = static_cast<uint32_t>(inst_idx);

  auto parse_req_str = [&](const char* key, std::string& out) -> bool {
    PyObject* v = PyDict_GetItemString(d, key);
    if (!v || !PyUnicode_Check(v)) {
      PyErr_Format(PyExc_TypeError, "IRTransaction op '%s' requires string '%s'", kind_s, key);
      return false;
    }
    const char* s = PyUnicode_AsUTF8(v);
    if (!s) return false;
    out = s;
    return true;
  };
  auto parse_req_bool = [&](const char* key, bool& out) -> bool {
    PyObject* v = PyDict_GetItemString(d, key);
    if (!v) {
      PyErr_Format(PyExc_ValueError, "IRTransaction op '%s' requires bool '%s'", kind_s, key);
      return false;
    }
    int b = PyObject_IsTrue(v);
    if (b < 0) return false;
    out = (b != 0);
    return true;
  };
  auto parse_opt_erase = [&]() -> bool {
    PyObject* v = PyDict_GetItemString(d, "erase");
    if (!v || v == Py_None) {
      op.erase_if_unused = true;
      return true;
    }
    int b = PyObject_IsTrue(v);
    if (b < 0) return false;
    op.erase_if_unused = (b != 0);
    return true;
  };

  if (kind == "replace_const") {
    op.kind = karyo::IRTransactionOpKind::ReplaceConst;
    PyObject* val_obj = PyDict_GetItemString(d, "value");
    if (!val_obj || !PyLong_Check(val_obj)) {
      PyErr_SetString(PyExc_TypeError, "IRTransaction op 'replace_const' requires integer 'value'");
      return false;
    }
    unsigned long long val = PyLong_AsUnsignedLongLong(val_obj);
    if (PyErr_Occurred()) return false;
    op.const_value = static_cast<uint64_t>(val);
    return parse_opt_erase();
  }
  if (kind == "fold_icmp") {
    op.kind = karyo::IRTransactionOpKind::FoldICmp;
    return parse_req_bool("value", op.bool_value);
  }
  if (kind == "replace_symbol_addr") {
    op.kind = karyo::IRTransactionOpKind::ReplaceSymbolAddr;
    return parse_req_str("symbol_name", op.str_arg1) && parse_opt_erase();
  }
  if (kind == "fold_branch") {
    op.kind = karyo::IRTransactionOpKind::FoldBranch;
    return parse_req_bool("take_true", op.bool_value);
  }
  if (kind == "redirect_branch") {
    op.kind = karyo::IRTransactionOpKind::RedirectBranch;
    return parse_req_str("old_succ", op.str_arg1) && parse_req_str("new_succ", op.str_arg2);
  }
  if (kind == "replace_indirect_br") {
    op.kind = karyo::IRTransactionOpKind::ReplaceIndirectBr;
    PyObject* cases_obj = PyDict_GetItemString(d, "cases");
    if (!cases_obj) {
      PyErr_SetString(PyExc_ValueError, "IRTransaction op 'replace_indirect_br' requires 'cases'");
      return false;
    }
    if (PyDict_Check(cases_obj)) {
      PyObject* k = nullptr;
      PyObject* v = nullptr;
      Py_ssize_t pos = 0;
      while (PyDict_Next(cases_obj, &pos, &k, &v)) {
        if (!PyLong_Check(k) || !PyUnicode_Check(v)) {
          PyErr_SetString(PyExc_TypeError, "'cases' dict entries must be int -> str");
          return false;
        }
        unsigned long long cv = PyLong_AsUnsignedLongLong(k);
        if (PyErr_Occurred()) return false;
        const char* bn = PyUnicode_AsUTF8(v);
        if (!bn) return false;
        op.switch_cases.emplace_back(static_cast<uint64_t>(cv), bn);
      }
    } else {
      PyObject* cseq = PySequence_Fast(cases_obj, "'cases' must be a dict or sequence of (int, str)");
      if (!cseq) return false;
      Py_ssize_t cn = PySequence_Fast_GET_SIZE(cseq);
      op.switch_cases.reserve(static_cast<size_t>(cn));
      for (Py_ssize_t i = 0; i < cn; ++i) {
        PyObject* pair = PySequence_Fast_GET_ITEM(cseq, i);
        PyObject* pseq = PySequence_Fast(pair, "Each case must be a (int, str) pair");
        if (!pseq) {
          Py_DECREF(cseq);
          return false;
        }
        if (PySequence_Fast_GET_SIZE(pseq) != 2) {
          Py_DECREF(pseq);
          Py_DECREF(cseq);
          PyErr_SetString(PyExc_ValueError, "Each case must be a (int, str) pair");
          return false;
        }
        PyObject* k = PySequence_Fast_GET_ITEM(pseq, 0);
        PyObject* v = PySequence_Fast_GET_ITEM(pseq, 1);
        if (!PyLong_Check(k) || !PyUnicode_Check(v)) {
          Py_DECREF(pseq);
          Py_DECREF(cseq);
          PyErr_SetString(PyExc_TypeError, "Each case must be (int, str)");
          return false;
        }
        unsigned long long cv = PyLong_AsUnsignedLongLong(k);
        if (PyErr_Occurred()) {
          Py_DECREF(pseq);
          Py_DECREF(cseq);
          return false;
        }
        const char* bn = PyUnicode_AsUTF8(v);
        if (!bn) {
          Py_DECREF(pseq);
          Py_DECREF(cseq);
          return false;
        }
        op.switch_cases.emplace_back(static_cast<uint64_t>(cv), bn);
        Py_DECREF(pseq);
      }
      Py_DECREF(cseq);
    }
    if (PyObject* db = PyDict_GetItemString(d, "default_block"); db && db != Py_None) {
      if (!PyUnicode_Check(db)) {
        PyErr_SetString(PyExc_TypeError, "'default_block' must be a string");
        return false;
      }
      const char* dbs = PyUnicode_AsUTF8(db);
      if (!dbs) return false;
      op.str_arg1 = dbs;
    }
    return true;
  }
  if (kind == "prune_switch_default") {
    op.kind = karyo::IRTransactionOpKind::PruneSwitchDefault;
    if (PyObject* fb = PyDict_GetItemString(d, "fallback_case_val"); fb && fb != Py_None) {
      if (!PyLong_Check(fb)) {
        PyErr_SetString(PyExc_TypeError, "'fallback_case_val' must be an int or None");
        return false;
      }
      unsigned long long v = PyLong_AsUnsignedLongLong(fb);
      if (PyErr_Occurred()) return false;
      op.fallback_case_val = static_cast<uint64_t>(v);
    }
    return true;
  }
  if (kind == "erase_if_dead") {
    op.kind = karyo::IRTransactionOpKind::EraseIfDead;
    return true;
  }

  PyErr_Format(PyExc_ValueError, "Unknown IRTransaction op kind: %s", kind_s);
  return false;
}
}  // namespace

PyObject* py_module_apply_transaction(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  PyObject* ops_seq = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &cap, &ops_seq)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  PyObject* seq = PySequence_Fast(ops_seq, "ops must be a sequence of transaction op dicts");
  if (!seq) return nullptr;
  Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  std::vector<karyo::IRTransactionOp> ops;
  ops.reserve(static_cast<size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    karyo::IRTransactionOp op;
    if (!parse_ir_transaction_op(PySequence_Fast_GET_ITEM(seq, i), op)) {
      Py_DECREF(seq);
      return nullptr;
    }
    ops.push_back(std::move(op));
  }
  Py_DECREF(seq);
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(m->apply_transaction(ops));
  KARYO_PY_CATCH
}

PyObject* py_module_replace_symbol_addr(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long bb_idx = 0;
  unsigned long inst_idx = 0;
  const char* symbol_name = nullptr;
  int erase = 1;
  if (!PyArg_ParseTuple(args, "Okks|p", &cap, &bb_idx, &inst_idx, &symbol_name, &erase)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  bool ok = m->replace_symbol_addr(static_cast<uint32_t>(bb_idx), static_cast<uint32_t>(inst_idx),
                                   symbol_name ? symbol_name : "", erase != 0);
  return PyBool_FromLong(ok ? 1 : 0);
  KARYO_PY_CATCH
}

PyObject* py_module_fold_branch(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long bb_idx = 0;
  unsigned long inst_idx = 0;
  int take_true = 0;
  if (!PyArg_ParseTuple(args, "Okkp", &cap, &bb_idx, &inst_idx, &take_true)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  bool ok = m->fold_branch(static_cast<uint32_t>(bb_idx), static_cast<uint32_t>(inst_idx), take_true != 0);
  return PyBool_FromLong(ok ? 1 : 0);
  KARYO_PY_CATCH
}

PyObject* py_module_prune_switch_default(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long bb_idx = 0;
  unsigned long inst_idx = 0;
  PyObject* fallback_obj = Py_None;
  if (!PyArg_ParseTuple(args, "Okk|O", &cap, &bb_idx, &inst_idx, &fallback_obj)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  std::optional<uint64_t> fallback;
  if (fallback_obj && fallback_obj != Py_None) {
    unsigned long long v = PyLong_AsUnsignedLongLong(fallback_obj);
    if (PyErr_Occurred()) return nullptr;
    fallback = static_cast<uint64_t>(v);
  }
  KARYO_PY_TRY
  bool ok = m->prune_switch_default(static_cast<uint32_t>(bb_idx), static_cast<uint32_t>(inst_idx), fallback);
  return PyBool_FromLong(ok ? 1 : 0);
  KARYO_PY_CATCH
}

PyObject* py_module_prune_covered_switches(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(m->prune_covered_switches());
  KARYO_PY_CATCH
}

PyObject* py_module_canonicalize_constant_calls(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  PyObject* ranges_obj = Py_None;
  if (!PyArg_ParseTuple(args, "O|O", &cap, &ranges_obj)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  std::vector<std::pair<karyo::VA, karyo::VA>> ranges;
  if (ranges_obj && ranges_obj != Py_None) {
    PyObject* seq = PySequence_Fast(ranges_obj, "va_ranges must be a sequence of (lo, hi) tuples");
    if (!seq) return nullptr;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    for (Py_ssize_t i = 0; i < n; ++i) {
      PyObject* item = PySequence_Fast_GET_ITEM(seq, i);
      unsigned long long lo = 0, hi = 0;
      if (!PyArg_ParseTuple(item, "KK", &lo, &hi)) {
        Py_DECREF(seq);
        return nullptr;
      }
      ranges.emplace_back(static_cast<karyo::VA>(lo), static_cast<karyo::VA>(hi));
    }
    Py_DECREF(seq);
  }
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(m->canonicalize_constant_calls(ranges));
  KARYO_PY_CATCH
}

PyObject* py_module_split_overlapping_allocas(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(m->split_overlapping_allocas());
  KARYO_PY_CATCH
}

PyObject* py_module_fold_overlay(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  PyObject* ov_cap = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &cap, &ov_cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  auto ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
  if (!m || !ov) return nullptr;
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(karyo::passes::fold_overlay_constants(m->module(), m->arch(), *ov));
  KARYO_PY_CATCH
}

PyObject* py_module_promote_stack(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(karyo::passes::promote_stack(m->module(), m->arch()));
  KARYO_PY_CATCH
}

PyObject* py_module_cleanup_partial_regs(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(karyo::passes::cleanup_partial_regs(m->module()));
  KARYO_PY_CATCH
}

PyObject* py_module_find_dispatchers(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  auto dispatchers = karyo::passes::find_dispatchers(m->module());
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(dispatchers.size()));
  for (size_t i = 0; i < dispatchers.size(); ++i) {
    const auto& d = dispatchers[i];
    PyObject* phis = PyList_New(static_cast<Py_ssize_t>(d.state_phis.size()));
    for (size_t j = 0; j < d.state_phis.size(); ++j) {
      PyList_SET_ITEM(phis, static_cast<Py_ssize_t>(j), PyUnicode_FromString(d.state_phis[j].c_str()));
    }
    PyObject* item =
        Py_BuildValue("{s:s,s:I,s:I,s:I,s:O,s:N}", "block_name", d.block_name.c_str(), "pred_count",
                      static_cast<unsigned int>(d.pred_count), "succ_count", static_cast<unsigned int>(d.succ_count),
                      "resolvable_preds", static_cast<unsigned int>(d.resolvable_preds), "has_switch",
                      d.has_switch ? Py_True : Py_False, "state_phis", phis);
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
  }
  return list;
  KARYO_PY_CATCH
}

PyObject* py_module_specialize_paths(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  PyObject* target_blocks_obj = Py_None;
  PyObject* state_phis_obj = Py_None;
  unsigned long max_hops = 24;
  unsigned long long max_iters = 64;
  PyObject* ov_cap = Py_None;
  if (!PyArg_ParseTuple(args, "O|OOkKO", &cap, &target_blocks_obj, &state_phis_obj, &max_hops, &max_iters, &ov_cap)) {
    return nullptr;
  }
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_cap != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
    if (!ov) return nullptr;
  }
  karyo::PathSpecializeOptions opts;
  opts.max_hops = static_cast<uint32_t>(max_hops);
  opts.max_iters = static_cast<uint32_t>(max_iters);
  if (target_blocks_obj && target_blocks_obj != Py_None) {
    PyObject* iter = PyObject_GetIter(target_blocks_obj);
    if (!iter) return nullptr;
    PyObject* item = nullptr;
    while ((item = PyIter_Next(iter)) != nullptr) {
      const char* s = PyUnicode_AsUTF8(item);
      if (s) opts.target_blocks.emplace_back(s);
      Py_DECREF(item);
    }
    Py_DECREF(iter);
    if (PyErr_Occurred()) return nullptr;
  }
  if (state_phis_obj && state_phis_obj != Py_None) {
    PyObject* iter = PyObject_GetIter(state_phis_obj);
    if (!iter) return nullptr;
    PyObject* item = nullptr;
    while ((item = PyIter_Next(iter)) != nullptr) {
      const char* s = PyUnicode_AsUTF8(item);
      if (s) opts.state_phis.emplace_back(s);
      Py_DECREF(item);
    }
    Py_DECREF(iter);
    if (PyErr_Occurred()) return nullptr;
  }
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(karyo::passes::specialize_paths(m->module(), m->arch(), opts, ov.get()));
  KARYO_PY_CATCH
}

PyObject* py_module_simplify_mba(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(karyo::passes::simplify_mba(m->module()));
  KARYO_PY_CATCH
}

PyObject* py_module_propagate_branch_conditions(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(karyo::passes::propagate_branch_conditions(m->module()));
  KARYO_PY_CATCH
}

PyObject* py_module_propagate_finite_sets(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(karyo::passes::propagate_finite_sets(m->module()));
  KARYO_PY_CATCH
}

PyObject* py_module_localize_stack_frame(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(karyo::passes::localize_stack_frame(m->module(), m->arch()));
  KARYO_PY_CATCH
}

PyObject* py_module_fold_opaque_predicates(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  PyObject* ov_cap = Py_None;
  unsigned long timeout_ms = 1000;
  if (!PyArg_ParseTuple(args, "O|Ok", &cap, &ov_cap, &timeout_ms)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_cap != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
    if (!ov) return nullptr;
  }
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(
      karyo::passes::fold_opaque_predicates(m->module(), m->arch(), ov.get(), static_cast<uint32_t>(timeout_ms)));
  KARYO_PY_CATCH
}

PyObject* py_module_enumerate_indirect_targets(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  PyObject* ov_cap = Py_None;
  unsigned long max_targets = 32;
  unsigned long timeout_ms = 1500;
  if (!PyArg_ParseTuple(args, "O|Okk", &cap, &ov_cap, &max_targets, &timeout_ms)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_cap != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
    if (!ov) return nullptr;
  }
  KARYO_PY_TRY
  auto sets = karyo::Z3Engine::enumerate_indirect_targets(*m, ov.get(), static_cast<uint32_t>(max_targets),
                                                          static_cast<uint32_t>(timeout_ms));
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(sets.size()));
  for (size_t i = 0; i < sets.size(); ++i) {
    const auto& s = sets[i];
    PyObject* tlist = PyList_New(static_cast<Py_ssize_t>(s.targets.size()));
    for (size_t j = 0; j < s.targets.size(); ++j) {
      PyList_SET_ITEM(tlist, static_cast<Py_ssize_t>(j), PyLong_FromUnsignedLongLong(s.targets[j]));
    }
    PyObject* item =
        Py_BuildValue("{s:K,s:s,s:N,s:O}", "insn_va", static_cast<unsigned long long>(s.insn_va), "block_name",
                      s.block_name.c_str(), "targets", tlist, "complete", s.complete ? Py_True : Py_False);
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
  }
  return list;
  KARYO_PY_CATCH
}

PyObject* py_module_resolve_indirect_branches(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  PyObject* ov_cap = Py_None;
  unsigned long max_targets = 32;
  unsigned long timeout_ms = 1500;
  if (!PyArg_ParseTuple(args, "O|Okk", &cap, &ov_cap, &max_targets, &timeout_ms)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_cap != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
    if (!ov) return nullptr;
  }
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(karyo::passes::resolve_indirect_branches(
      m->module(), m->arch(), ov.get(), static_cast<uint32_t>(max_targets), static_cast<uint32_t>(timeout_ms)));
  KARYO_PY_CATCH
}

PyObject* py_module_simplify_mba_cobra(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  int verify_z3 = 1;
  unsigned long max_vars = 16;
  unsigned long min_ast_size = 3;
  unsigned long total_timeout_ms = 0;
  unsigned long max_exprs = 0;
  if (!PyArg_ParseTuple(args, "O|pkkkk", &cap, &verify_z3, &max_vars, &min_ast_size, &total_timeout_ms, &max_exprs))
    return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(karyo::passes::simplify_mba_cobra(
      m->module(), verify_z3 != 0, static_cast<uint32_t>(max_vars), static_cast<uint32_t>(min_ast_size),
      static_cast<uint32_t>(total_timeout_ms), static_cast<uint32_t>(max_exprs)));
  KARYO_PY_CATCH
}

PyObject* py_cobra_simplify_expr(PyObject*, PyObject* args) {
  const char* expr = nullptr;
  unsigned long bitwidth = 64;
  int verify_z3 = 1;
  unsigned long max_vars = 16;
  unsigned long z3_timeout_ms = 1500;
  if (!PyArg_ParseTuple(args, "s|kpkk", &expr, &bitwidth, &verify_z3, &max_vars, &z3_timeout_ms)) return nullptr;
  KARYO_PY_TRY
  auto res =
      karyo::CoBRAEngine::simplify_expression(expr, static_cast<uint32_t>(bitwidth), verify_z3 != 0,
                                              static_cast<uint32_t>(max_vars), static_cast<uint32_t>(z3_timeout_ms));
  PyObject* vars_list = PyList_New(static_cast<Py_ssize_t>(res.variables.size()));
  for (size_t i = 0; i < res.variables.size(); ++i) {
    PyList_SET_ITEM(vars_list, static_cast<Py_ssize_t>(i), PyUnicode_FromString(res.variables[i].c_str()));
  }
  PyObject* active_list = PyList_New(static_cast<Py_ssize_t>(res.active_variables.size()));
  for (size_t i = 0; i < res.active_variables.size(); ++i) {
    PyList_SET_ITEM(active_list, static_cast<Py_ssize_t>(i), PyUnicode_FromString(res.active_variables[i].c_str()));
  }
  return Py_BuildValue("{s:O,s:O,s:O,s:O,s:s,s:s,s:s,s:k,s:N,s:N,s:s}", "simplified",
                       res.simplified ? Py_True : Py_False, "verified", res.verified ? Py_True : Py_False, "z3_proven",
                       res.z3_proven ? Py_True : Py_False, "spot_checked", res.spot_checked ? Py_True : Py_False,
                       "input_expr", res.input_expr.c_str(), "output_expr", res.output_expr.c_str(), "semantic_class",
                       res.semantic_class.c_str(), "bitwidth", static_cast<unsigned long>(res.bitwidth), "variables",
                       vars_list, "active_variables", active_list, "reason", res.reason.c_str());
  KARYO_PY_CATCH
}

namespace {
bool parse_reg_dict(PyObject* dict_obj, std::map<std::string, uint64_t>& out) {
  if (!dict_obj || dict_obj == Py_None) return true;
  if (!PyDict_Check(dict_obj)) {
    PyErr_SetString(PyExc_TypeError, "Expected dict[str, int] for registers");
    return false;
  }
  PyObject *k, *v;
  Py_ssize_t pos = 0;
  while (PyDict_Next(dict_obj, &pos, &k, &v)) {
    const char* ks = PyUnicode_AsUTF8(k);
    if (!ks) return false;
    unsigned long long val = PyLong_AsUnsignedLongLongMask(v);
    if (PyErr_Occurred()) return false;
    out[ks] = val;
  }
  return true;
}

bool parse_snap_ranges(PyObject* seq_obj, std::vector<std::pair<karyo::VA, size_t>>& out) {
  if (!seq_obj || seq_obj == Py_None) return true;
  PyObject* iter = PyObject_GetIter(seq_obj);
  if (!iter) return false;
  PyObject* item = nullptr;
  while ((item = PyIter_Next(iter)) != nullptr) {
    unsigned long long rva = 0;
    unsigned long long rsz = 0;
    if (!PyArg_ParseTuple(item, "KK", &rva, &rsz)) {
      Py_DECREF(item);
      Py_DECREF(iter);
      return false;
    }
    out.emplace_back(static_cast<karyo::VA>(rva), static_cast<size_t>(rsz));
    Py_DECREF(item);
  }
  Py_DECREF(iter);
  return !PyErr_Occurred();
}

bool parse_va_pairs(PyObject* seq_obj, std::vector<std::pair<uint64_t, uint64_t>>& out) {
  if (!seq_obj || seq_obj == Py_None) return true;
  PyObject* iter = PyObject_GetIter(seq_obj);
  if (!iter) return false;
  PyObject* item = nullptr;
  while ((item = PyIter_Next(iter)) != nullptr) {
    unsigned long long lo = 0;
    unsigned long long hi = 0;
    if (!PyArg_ParseTuple(item, "KK", &lo, &hi)) {
      Py_DECREF(item);
      Py_DECREF(iter);
      return false;
    }
    out.emplace_back(static_cast<uint64_t>(lo), static_cast<uint64_t>(hi));
    Py_DECREF(item);
  }
  Py_DECREF(iter);
  return !PyErr_Occurred();
}

struct PyCallbackSlot {
  PyObject* obj = nullptr;
  explicit PyCallbackSlot(PyObject* p) : obj(p) { Py_XINCREF(obj); }
  ~PyCallbackSlot() { reset(); }
  void reset() {
    if (!obj) return;
    PyObject* dead = obj;
    obj = nullptr;
    if (Py_IsInitialized() && !Py_IsFinalizing()) {
      PyGILState_STATE g = PyGILState_Ensure();
      Py_DECREF(dead);
      PyGILState_Release(g);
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
PyObject* reg_map_to_pydict(const std::map<std::string, uint64_t>& m) {
  PyObject* d = PyDict_New();
  for (const auto& [k, v] : m) {
    PyObject* pv = PyLong_FromUnsignedLongLong(v);
    PyDict_SetItemString(d, k.c_str(), pv);
    Py_DECREF(pv);
  }
  return d;
}

bool parse_va_seq(PyObject* seq_obj, std::vector<karyo::VA>& out) {
  if (!seq_obj || seq_obj == Py_None) return true;
  PyObject* iter = PyObject_GetIter(seq_obj);
  if (!iter) return false;
  PyObject* item = nullptr;
  while ((item = PyIter_Next(iter)) != nullptr) {
    out.push_back(PyLong_AsUnsignedLongLong(item));
    Py_DECREF(item);
  }
  Py_DECREF(iter);
  return !PyErr_Occurred();
}

bool parse_emulation_input_case(PyObject* item, karyo::EmulationInputCase& ic) {
  if (!PyDict_Check(item)) {
    PyErr_SetString(PyExc_TypeError, "Each input case must be a dict");
    return false;
  }
  if (PyObject* a_seq = PyDict_GetItemString(item, "args"); a_seq && a_seq != Py_None) {
    PyObject* a_it = PyObject_GetIter(a_seq);
    if (!a_it) return false;
    PyObject* av = nullptr;
    while ((av = PyIter_Next(a_it)) != nullptr) {
      karyo::EmulationArg ea;
      if (PyBytes_Check(av)) {
        ea.is_buffer = true;
        char* bptr = nullptr;
        Py_ssize_t blen = 0;
        PyBytes_AsStringAndSize(av, &bptr, &blen);
        ea.buffer.assign(reinterpret_cast<const uint8_t*>(bptr), reinterpret_cast<const uint8_t*>(bptr) + blen);
      } else if (PyByteArray_Check(av)) {
        ea.is_buffer = true;
        const char* bptr = PyByteArray_AsString(av);
        Py_ssize_t blen = PyByteArray_Size(av);
        ea.buffer.assign(reinterpret_cast<const uint8_t*>(bptr), reinterpret_cast<const uint8_t*>(bptr) + blen);
      } else {
        ea.is_buffer = false;
        ea.scalar = PyLong_AsUnsignedLongLongMask(av);
      }
      Py_DECREF(av);
      if (PyErr_Occurred()) {
        Py_DECREF(a_it);
        return false;
      }
      ic.args.push_back(std::move(ea));
    }
    Py_DECREF(a_it);
    if (PyErr_Occurred()) return false;
  }

  if (PyObject* r_d = PyDict_GetItemString(item, "regs")) {
    if (!parse_reg_dict(r_d, ic.regs)) return false;
  }

  if (PyObject* sa_seq = PyDict_GetItemString(item, "stack_args"); sa_seq && sa_seq != Py_None) {
    PyObject* sa_it = PyObject_GetIter(sa_seq);
    if (!sa_it) return false;
    PyObject* sv = nullptr;
    while ((sv = PyIter_Next(sa_it)) != nullptr) {
      uint64_t val = PyLong_AsUnsignedLongLongMask(sv);
      Py_DECREF(sv);
      if (PyErr_Occurred()) {
        Py_DECREF(sa_it);
        return false;
      }
      ic.stack_args.push_back(val);
    }
    Py_DECREF(sa_it);
    if (PyErr_Occurred()) return false;
  }

  if (PyObject* m_d = PyDict_GetItemString(item, "mem"); m_d && m_d != Py_None) {
    if (!PyDict_Check(m_d)) {
      PyErr_SetString(PyExc_TypeError, "InputCase.mem must be a dict");
      return false;
    }
    PyObject *mk, *mv;
    Py_ssize_t mpos = 0;
    while (PyDict_Next(m_d, &mpos, &mk, &mv)) {
      karyo::VA mva = PyLong_AsUnsignedLongLong(mk);
      if (PyErr_Occurred()) return false;
      Py_buffer mbuf{};
      if (PyObject_GetBuffer(mv, &mbuf, PyBUF_SIMPLE) != 0) return false;
      ic.mem[mva].assign(static_cast<const uint8_t*>(mbuf.buf), static_cast<const uint8_t*>(mbuf.buf) + mbuf.len);
      PyBuffer_Release(&mbuf);
    }
  }

  if (PyObject* cm_seq = PyDict_GetItemString(item, "compare_mem")) {
    if (!parse_snap_ranges(cm_seq, ic.compare_mem)) return false;
  }
  if (PyObject* cr_seq = PyDict_GetItemString(item, "compare_regs"); cr_seq && cr_seq != Py_None) {
    if (!PySequence_Check(cr_seq) || PyUnicode_Check(cr_seq) || PyBytes_Check(cr_seq)) {
      PyErr_SetString(PyExc_TypeError, "compare_regs must be a sequence of str");
      return false;
    }
    Py_ssize_t n = PySequence_Size(cr_seq);
    if (n < 0) return false;
    for (Py_ssize_t i = 0; i < n; ++i) {
      PyObject* s = PySequence_GetItem(cr_seq, i);
      const char* name = s && PyUnicode_Check(s) ? PyUnicode_AsUTF8(s) : nullptr;
      if (!name) {
        Py_XDECREF(s);
        PyErr_SetString(PyExc_TypeError, "compare_regs entries must be strings");
        return false;
      }
      ic.compare_regs.push_back(name);
      Py_DECREF(s);
    }
  }
  return true;
}
}  // namespace

PyObject* py_project_emulate_function(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  PyObject* ov_cap = Py_None;
  PyObject* regs_obj = Py_None;
  PyObject* stop_va_obj = Py_None;
  unsigned long max_insns = 100000;
  PyObject* snaps_obj = Py_None;
  int record_trace = 1;
  PyObject* stack_args_obj = Py_None;
  int stub_iat = 0;
  int map_teb_peb = 1;
  PyObject* stack_base_obj = Py_None;
  PyObject* watch_ranges_obj = Py_None;
  unsigned long max_write_events = 4096;
  unsigned long stop_after_indirect_jumps = 0;
  PyObject* break_pcs_obj = Py_None;
  PyObject* watch_pcs_obj = Py_None;
  unsigned long max_bp_hits = 256;
  int capture_write_regs = 0;
  PyObject* input_case_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OK|OOOkOpOppOOkkOOkpO", &cap, &va, &ov_cap, &regs_obj, &stop_va_obj, &max_insns,
                        &snaps_obj, &record_trace, &stack_args_obj, &stub_iat, &map_teb_peb, &stack_base_obj,
                        &watch_ranges_obj, &max_write_events, &stop_after_indirect_jumps, &break_pcs_obj,
                        &watch_pcs_obj, &max_bp_hits, &capture_write_regs, &input_case_obj)) {
    return nullptr;
  }
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_cap != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
    if (!ov) return nullptr;
  }

  karyo::EmulationOptions opts;
  opts.max_insns = max_insns;
  opts.record_trace = record_trace != 0;
  opts.stub_iat = stub_iat != 0;
  opts.map_teb_peb = map_teb_peb != 0;
  opts.max_write_events = max_write_events;
  opts.stop_after_indirect_jumps = static_cast<uint32_t>(stop_after_indirect_jumps);
  opts.max_bp_hits = max_bp_hits;
  opts.capture_write_regs = capture_write_regs != 0;
  if (stack_base_obj != Py_None) {
    opts.stack_base_override = PyLong_AsUnsignedLongLong(stack_base_obj);
    if (PyErr_Occurred()) return nullptr;
  }
  if (!parse_reg_dict(regs_obj, opts.initial_regs)) return nullptr;
  if (!parse_snap_ranges(snaps_obj, opts.snapshot_ranges)) return nullptr;
  if (!parse_snap_ranges(watch_ranges_obj, opts.watch_write_ranges)) return nullptr;
  if (!parse_va_seq(break_pcs_obj, opts.break_on_pcs)) return nullptr;
  if (!parse_va_seq(watch_pcs_obj, opts.watch_pcs)) return nullptr;
  if (stack_args_obj != Py_None) {
    PyObject* iter = PyObject_GetIter(stack_args_obj);
    if (!iter) return nullptr;
    PyObject* item = nullptr;
    while ((item = PyIter_Next(iter)) != nullptr) {
      opts.stack_args.push_back(PyLong_AsUnsignedLongLongMask(item));
      Py_DECREF(item);
    }
    Py_DECREF(iter);
    if (PyErr_Occurred()) return nullptr;
  }
  if (stop_va_obj != Py_None) {
    opts.stop_va = PyLong_AsUnsignedLongLong(stop_va_obj);
    if (PyErr_Occurred()) return nullptr;
  }
  karyo::EmulationInputCase input_case;
  const bool has_input_case = (input_case_obj != Py_None);
  if (has_input_case && !parse_emulation_input_case(input_case_obj, input_case)) {
    return nullptr;
  }

  KARYO_PY_TRY
  auto res = proj->emulate_function(va, ov.get(), opts, has_input_case ? &input_case : nullptr);

  PyObject* fregs = reg_map_to_pydict(res.final_regs);

  PyObject* pcs = PyList_New(static_cast<Py_ssize_t>(res.executed_pcs.size()));
  for (size_t i = 0; i < res.executed_pcs.size(); ++i) {
    PyList_SET_ITEM(pcs, static_cast<Py_ssize_t>(i), PyLong_FromUnsignedLongLong(res.executed_pcs[i]));
  }

  PyObject* edges = PyDict_New();
  for (const auto& [from_va, targets] : res.observed_indirect_edges) {
    PyObject* k = PyLong_FromUnsignedLongLong(from_va);
    PyObject* tl = PyList_New(static_cast<Py_ssize_t>(targets.size()));
    for (size_t i = 0; i < targets.size(); ++i) {
      PyList_SET_ITEM(tl, static_cast<Py_ssize_t>(i), PyLong_FromUnsignedLongLong(targets[i]));
    }
    PyDict_SetItem(edges, k, tl);
    Py_DECREF(k);
    Py_DECREF(tl);
  }

  PyObject* snaps = PyDict_New();
  for (const auto& [sva, sbytes] : res.snapshots) {
    PyObject* k = PyLong_FromUnsignedLongLong(sva);
    PyObject* b =
        PyBytes_FromStringAndSize(reinterpret_cast<const char*>(sbytes.data()), static_cast<Py_ssize_t>(sbytes.size()));
    PyDict_SetItem(snaps, k, b);
    Py_DECREF(k);
    Py_DECREF(b);
  }

  PyObject* mws = PyList_New(static_cast<Py_ssize_t>(res.mem_writes.size()));
  for (size_t i = 0; i < res.mem_writes.size(); ++i) {
    const auto& mw = res.mem_writes[i];
    PyObject* mw_regs = reg_map_to_pydict(mw.regs);
    PyObject* mitem = Py_BuildValue(
        "{s:K,s:K,s:K,s:k,s:K,s:N}", "step", static_cast<unsigned long long>(mw.step), "pc",
        static_cast<unsigned long long>(mw.pc), "addr", static_cast<unsigned long long>(mw.addr), "size",
        static_cast<unsigned long>(mw.size), "value", static_cast<unsigned long long>(mw.value), "regs", mw_regs);
    PyList_SET_ITEM(mws, static_cast<Py_ssize_t>(i), mitem);
  }

  PyObject* bphs = PyList_New(static_cast<Py_ssize_t>(res.bp_hits.size()));
  for (size_t i = 0; i < res.bp_hits.size(); ++i) {
    const auto& bh = res.bp_hits[i];
    PyObject* bh_regs = reg_map_to_pydict(bh.regs);
    PyObject* bitem = Py_BuildValue("{s:K,s:K,s:N}", "step", static_cast<unsigned long long>(bh.step), "pc",
                                    static_cast<unsigned long long>(bh.pc), "regs", bh_regs);
    PyList_SET_ITEM(bphs, static_cast<Py_ssize_t>(i), bitem);
  }

  return Py_BuildValue("{s:O,s:K,s:K,s:N,s:N,s:O,s:N,s:N,s:N,s:N,s:s}", "halted_cleanly",
                       res.halted_cleanly ? Py_True : Py_False, "insns_executed",
                       static_cast<unsigned long long>(res.insns_executed), "final_pc",
                       static_cast<unsigned long long>(res.final_pc), "final_regs", fregs, "executed_pcs", pcs,
                       "trace_truncated", res.trace_truncated ? Py_True : Py_False, "observed_indirect_edges", edges,
                       "snapshots", snaps, "mem_writes", mws, "bp_hits", bphs, "error", res.error.c_str());
  KARYO_PY_CATCH
}

PyObject* py_project_show_disassembly(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  unsigned long max_insns = 64;
  int cfg_mode = 0;
  int show_bytes = 1;
  PyObject* ov_cap = Py_None;
  if (!PyArg_ParseTuple(args, "OK|kppO", &cap, &va, &max_insns, &cfg_mode, &show_bytes, &ov_cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_cap != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
    if (!ov) return nullptr;
  }
  KARYO_PY_TRY
  std::string s = proj->show_disassembly(va, max_insns, cfg_mode != 0, show_bytes != 0, ov.get());
  return PyUnicode_FromStringAndSize(s.data(), static_cast<Py_ssize_t>(s.size()));
  KARYO_PY_CATCH
}

PyObject* py_overlay_find_bytes(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  Py_buffer buf{};
  PyObject* start_va_obj = Py_None;
  PyObject* end_va_obj = Py_None;
  unsigned long max_hits = 4096;
  if (!PyArg_ParseTuple(args, "Oy*|OOk", &cap, &buf, &start_va_obj, &end_va_obj, &max_hits)) return nullptr;
  auto ov = unwrap_shared<karyo::OverlayMap>(cap, kOverlayCap);
  if (!ov) {
    PyBuffer_Release(&buf);
    return nullptr;
  }
  std::vector<uint8_t> pattern(static_cast<const uint8_t*>(buf.buf), static_cast<const uint8_t*>(buf.buf) + buf.len);
  PyBuffer_Release(&buf);
  std::optional<karyo::VA> start_va;
  if (start_va_obj != Py_None) {
    start_va = PyLong_AsUnsignedLongLong(start_va_obj);
    if (PyErr_Occurred()) return nullptr;
  }
  std::optional<karyo::VA> end_va;
  if (end_va_obj != Py_None) {
    end_va = PyLong_AsUnsignedLongLong(end_va_obj);
    if (PyErr_Occurred()) return nullptr;
  }
  KARYO_PY_TRY
  auto hits = ov->find_bytes(pattern, start_va, end_va, max_hits);
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(hits.size()));
  for (size_t i = 0; i < hits.size(); ++i) {
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), PyLong_FromUnsignedLongLong(hits[i]));
  }
  return list;
  KARYO_PY_CATCH
}

PyObject* py_overlay_find_pattern(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  const char* pattern_str = nullptr;
  PyObject* start_va_obj = Py_None;
  PyObject* end_va_obj = Py_None;
  unsigned long max_hits = 4096;
  if (!PyArg_ParseTuple(args, "Os|OOk", &cap, &pattern_str, &start_va_obj, &end_va_obj, &max_hits)) {
    return nullptr;
  }
  auto ov = unwrap_shared<karyo::OverlayMap>(cap, kOverlayCap);
  if (!ov) return nullptr;
  std::optional<karyo::VA> start_va;
  if (start_va_obj != Py_None) {
    start_va = PyLong_AsUnsignedLongLong(start_va_obj);
    if (PyErr_Occurred()) return nullptr;
  }
  std::optional<karyo::VA> end_va;
  if (end_va_obj != Py_None) {
    end_va = PyLong_AsUnsignedLongLong(end_va_obj);
    if (PyErr_Occurred()) return nullptr;
  }
  KARYO_PY_TRY
  auto hits = ov->find_pattern(pattern_str ? pattern_str : "", start_va, end_va, max_hits);
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(hits.size()));
  for (size_t i = 0; i < hits.size(); ++i) {
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), PyLong_FromUnsignedLongLong(hits[i]));
  }
  return list;
  KARYO_PY_CATCH
}

PyObject* py_module_promote_memory_arena(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long base_va = 0;
  unsigned long size = 0;
  const char* name = "karyo_arena";
  int zero_init = 0;
  int assume_isolated = 0;
  if (!PyArg_ParseTuple(args, "OKk|spp", &cap, &base_va, &size, &name, &zero_init, &assume_isolated)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(
      karyo::passes::promote_memory_arena(m->module(), m->arch(), base_va, static_cast<uint32_t>(size),
                                          name ? name : "karyo_arena", zero_init != 0, assume_isolated != 0));
  KARYO_PY_CATCH
}

PyObject* py_module_cleanup_split_phis(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  return PyLong_FromUnsignedLong(karyo::passes::cleanup_split_phis(m->module()));
  KARYO_PY_CATCH
}

namespace {
std::shared_ptr<karyo::StateExpr> parse_state_expr(PyObject* d) {
  if (!d || d == Py_None) return nullptr;
  if (!PyDict_Check(d)) return nullptr;
  PyObject* kind_obj = PyDict_GetItemString(d, "kind");
  if (!kind_obj || !PyUnicode_Check(kind_obj)) return nullptr;
  std::string kind = PyUnicode_AsUTF8(kind_obj);
  auto expr = std::make_shared<karyo::StateExpr>();
  if (PyObject* w_obj = PyDict_GetItemString(d, "byte_width"); w_obj && w_obj != Py_None) {
    expr->byte_width = static_cast<uint32_t>(PyLong_AsUnsignedLong(w_obj));
  }
  if (kind == "const") {
    expr->kind = karyo::StateExprKind::Const;
    PyObject* imm_obj = PyDict_GetItemString(d, "imm");
    if (imm_obj) expr->imm = PyLong_AsUnsignedLongLong(imm_obj);
  } else if (kind == "reg") {
    expr->kind = karyo::StateExprKind::Reg;
    PyObject* r_obj = PyDict_GetItemString(d, "reg_name");
    if (r_obj && PyUnicode_Check(r_obj)) expr->reg_name = PyUnicode_AsUTF8(r_obj);
  } else if (kind == "mem") {
    expr->kind = karyo::StateExprKind::Mem;
    PyObject* lhs_obj = PyDict_GetItemString(d, "lhs");
    expr->lhs = parse_state_expr(lhs_obj);
  } else {
    if (kind == "add") expr->kind = karyo::StateExprKind::Add;
    else if (kind == "sub") expr->kind = karyo::StateExprKind::Sub;
    else if (kind == "and") expr->kind = karyo::StateExprKind::And;
    else if (kind == "or") expr->kind = karyo::StateExprKind::Or;
    else if (kind == "xor") expr->kind = karyo::StateExprKind::Xor;
    else if (kind == "shl") expr->kind = karyo::StateExprKind::Shl;
    else if (kind == "lshr") expr->kind = karyo::StateExprKind::LShr;
    else expr->kind = karyo::StateExprKind::Const;

    PyObject* lhs_obj = PyDict_GetItemString(d, "lhs");
    PyObject* rhs_obj = PyDict_GetItemString(d, "rhs");
    expr->lhs = parse_state_expr(lhs_obj);
    expr->rhs = parse_state_expr(rhs_obj);
  }
  return expr;
}

StateViewHandle* unwrap_state_view(PyObject* obj) {
  if (!obj || obj == Py_None) {
    PyErr_SetString(PyExc_TypeError, "Expected StateViewHandle");
    return nullptr;
  }
  StateViewHandle* h = nullptr;
  if (!nb::try_cast<StateViewHandle*>(nb::handle(obj), h) || !h) {
    PyErr_SetString(PyExc_TypeError, "Expected StateViewHandle");
    return nullptr;
  }
  return h;
}
}  // namespace

PyObject* py_state_view_read_reg(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  const char* reg_name = nullptr;
  if (!PyArg_ParseTuple(args, "Os", &cap, &reg_name)) return nullptr;
  auto* h = unwrap_state_view(cap);
  if (!h) return nullptr;
  if (!h->box || !h->box->view) {
    PyErr_SetString(PyExc_RuntimeError, "ConcolicStateProxy expired outside callback");
    return nullptr;
  }
  KARYO_PY_TRY
  auto val = h->box->view->read_reg(reg_name ? reg_name : "");
  if (!val) Py_RETURN_NONE;
  return PyLong_FromUnsignedLongLong(*val);
  KARYO_PY_CATCH
}

PyObject* py_state_view_read_mem(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  unsigned long size = 8;
  if (!PyArg_ParseTuple(args, "OK|k", &cap, &va, &size)) return nullptr;
  auto* h = unwrap_state_view(cap);
  if (!h) return nullptr;
  if (!h->box || !h->box->view) {
    PyErr_SetString(PyExc_RuntimeError, "ConcolicStateProxy expired outside callback");
    return nullptr;
  }
  KARYO_PY_TRY
  auto val = h->box->view->read_mem(va, static_cast<uint32_t>(size));
  if (!val) Py_RETURN_NONE;
  return PyLong_FromUnsignedLongLong(*val);
  KARYO_PY_CATCH
}

PyObject* py_state_view_pc(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto* h = unwrap_state_view(cap);
  if (!h) return nullptr;
  if (!h->box || !h->box->view) {
    PyErr_SetString(PyExc_RuntimeError, "ConcolicStateProxy expired outside callback");
    return nullptr;
  }
  KARYO_PY_TRY
  return PyLong_FromUnsignedLongLong(h->box->view->pc());
  KARYO_PY_CATCH
}

namespace {
bool parse_call_effect_dict(PyObject* d, karyo::CallEffect& ce) {
  if (!d || !PyDict_Check(d)) {
    PyErr_SetString(PyExc_TypeError, "Expected dict for CallEffect");
    return false;
  }
  if (PyObject* s = PyDict_GetItemString(d, "symbol_name"); s && PyUnicode_Check(s)) {
    const char* str = PyUnicode_AsUTF8(s);
    if (!str) return false;
    ce.symbol_name = str;
  }
  if (PyObject* a = PyDict_GetItemString(d, "arity"); a && a != Py_None) {
    ce.arity = static_cast<int>(PyLong_AsLong(a));
    if (PyErr_Occurred()) return false;
  }
  if (PyObject* p = PyDict_GetItemString(d, "stdcall_pop_bytes"); p && p != Py_None) {
    ce.stdcall_pop_bytes = static_cast<uint32_t>(PyLong_AsUnsignedLong(p));
    if (PyErr_Occurred()) return false;
  }
  if (PyObject* cc = PyDict_GetItemString(d, "calling_conv"); cc && cc != Py_None) {
    if (!PyUnicode_Check(cc)) {
      PyErr_SetString(PyExc_TypeError, "CallEffect.calling_conv must be a string");
      return false;
    }
    const char* ccs_ptr = PyUnicode_AsUTF8(cc);
    if (!ccs_ptr) return false;
    std::string ccs(ccs_ptr);
    if (ccs == "cdecl") ce.calling_conv = karyo::X86CallingConv::Cdecl;
    else if (ccs == "stdcall") ce.calling_conv = karyo::X86CallingConv::StdCall;
    else if (ccs == "thiscall") ce.calling_conv = karyo::X86CallingConv::ThisCall;
    else if (ccs == "fastcall") ce.calling_conv = karyo::X86CallingConv::FastCall;
    else if (ccs == "auto" || ccs.empty()) ce.calling_conv = karyo::X86CallingConv::Auto;
    else {
      PyErr_Format(PyExc_ValueError, "Unknown CallEffect.calling_conv: %s", ccs.c_str());
      return false;
    }
  }
  if (PyObject* rb = PyDict_GetItemString(d, "ret_bits"); rb && rb != Py_None) {
    ce.ret_bits = static_cast<uint32_t>(PyLong_AsUnsignedLong(rb));
    if (PyErr_Occurred()) return false;
  }
  if (PyObject* nr = PyDict_GetItemString(d, "is_noreturn"); nr && nr != Py_None) {
    int b = PyObject_IsTrue(nr);
    if (b < 0) return false;
    ce.is_noreturn = (b != 0);
  }
  if (PyObject* cw = PyDict_GetItemString(d, "clobber_writable_image"); cw && cw != Py_None) {
    int b = PyObject_IsTrue(cw);
    if (b < 0) return false;
    ce.clobber_writable_image = (b != 0);
  }
  if (PyObject* cr = PyDict_GetItemString(d, "clobber_ranges")) {
    if (!parse_va_pairs(cr, ce.clobber_ranges)) return false;
  }
  if (PyObject* pr = PyDict_GetItemString(d, "preserved_regs"); pr && pr != Py_None) {
    PyObject* it = PyObject_GetIter(pr);
    if (!it) return false;
    PyObject* item = nullptr;
    while ((item = PyIter_Next(it)) != nullptr) {
      if (PyUnicode_Check(item)) {
        const char* rs = PyUnicode_AsUTF8(item);
        if (rs) ce.preserved_regs.emplace_back(rs);
      }
      Py_DECREF(item);
    }
    Py_DECREF(it);
    if (PyErr_Occurred()) return false;
  }
  return !PyErr_Occurred();
}

bool parse_call_effect_map(PyObject* map_obj, std::unordered_map<karyo::VA, karyo::CallEffect>& out) {
  if (!map_obj || !PyDict_Check(map_obj)) return true;
  PyObject* k = nullptr;
  PyObject* v = nullptr;
  Py_ssize_t pos = 0;
  while (PyDict_Next(map_obj, &pos, &k, &v)) {
    if (!v || !PyDict_Check(v)) continue;
    karyo::VA sva = PyLong_AsUnsignedLongLong(k);
    if (PyErr_Occurred()) return false;
    karyo::CallEffect ce;
    if (!parse_call_effect_dict(v, ce)) return false;
    out[sva] = std::move(ce);
  }
  return true;
}

bool parse_concolic_options_dict(PyObject* cfg_dict, karyo::ConcolicOptions& opts,
                                 std::vector<std::shared_ptr<PyCallbackSlot>>* out_slots = nullptr) {
  if (!cfg_dict || !PyDict_Check(cfg_dict)) return true;
  if (PyObject* ev = PyDict_GetItemString(cfg_dict, "entry_va")) opts.entry_va = PyLong_AsUnsignedLongLong(ev);
  if (PyObject* fn = PyDict_GetItemString(cfg_dict, "func_name"); fn && PyUnicode_Check(fn))
    opts.func_name = PyUnicode_AsUTF8(fn);
  if (PyObject* fs = PyDict_GetItemString(cfg_dict, "fresh_stack")) opts.fresh_stack = PyObject_IsTrue(fs);
  if (PyObject* sb = PyDict_GetItemString(cfg_dict, "stack_base")) opts.stack_base = PyLong_AsUnsignedLongLong(sb);
  if (PyObject* st = PyDict_GetItemString(cfg_dict, "stack_top")) opts.stack_top = PyLong_AsUnsignedLongLong(st);
  if (PyObject* sv = PyDict_GetItemString(cfg_dict, "sentinel_va")) opts.sentinel_va = PyLong_AsUnsignedLongLong(sv);
  if (PyObject* tb = PyDict_GetItemString(cfg_dict, "teb_base")) opts.teb_base = PyLong_AsUnsignedLongLong(tb);
  if (PyObject* na = PyDict_GetItemString(cfg_dict, "num_args"))
    opts.num_args = static_cast<uint32_t>(PyLong_AsUnsignedLong(na));
  if (PyObject* snar = PyDict_GetItemString(cfg_dict, "symbolic_non_arg_regs"))
    opts.symbolic_non_arg_regs = PyObject_IsTrue(snar);
  if (PyObject* sc = PyDict_GetItemString(cfg_dict, "symbolic_caller_stack_args"))
    opts.symbolic_caller_stack_args = PyObject_IsTrue(sc);
  if (PyObject* fp = PyDict_GetItemString(cfg_dict, "fork_policy"); fp && PyDict_Check(fp)) {
    if (PyObject* fscc = PyDict_GetItemString(fp, "fork_on_setcc"))
      opts.fork_policy.fork_on_setcc = PyObject_IsTrue(fscc);
    if (PyObject* ftv = PyDict_GetItemString(fp, "fork_two_val_loads"))
      opts.fork_policy.fork_two_val_loads = PyObject_IsTrue(ftv);
    if (PyObject* sr = PyDict_GetItemString(fp, "setcc_ranges")) {
      if (!parse_va_pairs(sr, opts.fork_policy.setcc_ranges)) return false;
    }
  }

  if (PyObject* mem_d = PyDict_GetItemString(cfg_dict, "memory"); mem_d && PyDict_Check(mem_d)) {
    if (PyObject* wiu = PyDict_GetItemString(mem_d, "writable_image_unknown"))
      opts.memory.writable_image_unknown = PyObject_IsTrue(wiu);
    if (PyObject* ssiw = PyDict_GetItemString(mem_d, "symbolic_store_invalidates_writable"))
      opts.memory.symbolic_store_invalidates_writable = PyObject_IsTrue(ssiw);
    if (PyObject* ssis = PyDict_GetItemString(mem_d, "symbolic_store_invalidates_stack"))
      opts.memory.symbolic_store_invalidates_stack = PyObject_IsTrue(ssis);
    if (PyObject* ar = PyDict_GetItemString(mem_d, "arenas"); ar && PySequence_Check(ar)) {
      PyObject* it = PyObject_GetIter(ar);
      if (!it) return false;
      PyObject* item = nullptr;
      while ((item = PyIter_Next(it)) != nullptr) {
        if (PyDict_Check(item)) {
          karyo::MemoryArenaSpec am;
          if (PyObject* n = PyDict_GetItemString(item, "name"); n && PyUnicode_Check(n)) am.name = PyUnicode_AsUTF8(n);
          if (PyObject* b = PyDict_GetItemString(item, "base_va")) am.base_va = PyLong_AsUnsignedLongLong(b);
          if (PyObject* s = PyDict_GetItemString(item, "size")) am.size = PyLong_AsUnsignedLongLong(s);
          opts.memory.arenas.push_back(am);
        }
        Py_DECREF(item);
      }
      Py_DECREF(it);
      if (PyErr_Occurred()) return false;
    }
  }

  if (PyObject* bud_d = PyDict_GetItemString(cfg_dict, "budgets"); bud_d && PyDict_Check(bud_d)) {
    if (PyObject* mn = PyDict_GetItemString(bud_d, "max_nodes"))
      opts.budgets.max_nodes = static_cast<uint32_t>(PyLong_AsUnsignedLong(mn));
    if (PyObject* mr = PyDict_GetItemString(bud_d, "max_node_revisits"))
      opts.budgets.max_node_revisits = static_cast<uint32_t>(PyLong_AsUnsignedLong(mr));
    if (PyObject* mns = PyDict_GetItemString(bud_d, "max_node_splits"))
      opts.budgets.max_node_splits = static_cast<uint32_t>(PyLong_AsUnsignedLong(mns));
    if (PyObject* mcli = PyDict_GetItemString(bud_d, "max_concrete_loop_iters"))
      opts.budgets.max_concrete_loop_iters = static_cast<uint32_t>(PyLong_AsUnsignedLong(mcli));
  }

  if (PyObject* ind_d = PyDict_GetItemString(cfg_dict, "indirect"); ind_d && PyDict_Check(ind_d)) {
    if (PyObject* fd = PyDict_GetItemString(ind_d, "finite_domain")) opts.indirect.finite_domain = PyObject_IsTrue(fd);
    if (PyObject* mr = PyDict_GetItemString(ind_d, "max_rounds"))
      opts.indirect.max_rounds = static_cast<uint32_t>(PyLong_AsUnsignedLong(mr));
    if (PyObject* uz = PyDict_GetItemString(ind_d, "use_z3")) opts.indirect.use_z3 = PyObject_IsTrue(uz);
    if (PyObject* zt = PyDict_GetItemString(ind_d, "z3_timeout_ms"))
      opts.indirect.z3_timeout_ms = static_cast<uint32_t>(PyLong_AsUnsignedLong(zt));
    if (PyObject* zb = PyDict_GetItemString(ind_d, "z3_max_blocks"))
      opts.indirect.z3_max_blocks = static_cast<uint32_t>(PyLong_AsUnsignedLong(zb));
    if (PyObject* rr = PyDict_GetItemString(ind_d, "recover_rsp_on_resume"))
      opts.indirect.recover_rsp_on_resume = PyObject_IsTrue(rr);
  }

  if (PyObject* po_d = PyDict_GetItemString(cfg_dict, "post_opt"); po_d && PyDict_Check(po_d)) {
    if (PyObject* lv = PyDict_GetItemString(po_d, "level"); lv && lv != Py_None) {
      if (!PyUnicode_Check(lv)) {
        PyErr_SetString(PyExc_TypeError, "post_opt.level must be a string ('full', 'regs_only', or 'none')");
        return false;
      }
      const char* lvs_ptr = PyUnicode_AsUTF8(lv);
      if (!lvs_ptr) return false;
      std::string lvs(lvs_ptr);
      if (lvs == "full") opts.post_opt.level = karyo::ConcolicOptLevel::Full;
      else if (lvs == "regs_only") opts.post_opt.level = karyo::ConcolicOptLevel::RegsOnly;
      else if (lvs == "none") opts.post_opt.level = karyo::ConcolicOptLevel::None;
      else {
        PyErr_Format(PyExc_ValueError, "Unknown post_opt.level: %s", lvs.c_str());
        return false;
      }
    }
    if (PyObject* pl = PyDict_GetItemString(po_d, "pipeline"); pl && PyUnicode_Check(pl)) {
      opts.post_opt.pipeline = PyUnicode_AsUTF8(pl);
    }
    if (PyObject* cmba = PyDict_GetItemString(po_d, "run_cobra_mba"))
      opts.post_opt.run_cobra_mba = PyObject_IsTrue(cmba);
    if (PyObject* adaa = PyDict_GetItemString(po_d, "attach_dynamic_arena_accesses"))
      opts.post_opt.attach_dynamic_arena_accesses = PyObject_IsTrue(adaa);
  }

  if (PyObject* ir = PyDict_GetItemString(cfg_dict, "initial_regs"); ir && PyDict_Check(ir)) {
    if (!parse_reg_dict(ir, opts.initial_regs)) return false;
  }
  if (PyObject* sr = PyDict_GetItemString(cfg_dict, "symbolic_regs"); sr && PySequence_Check(sr)) {
    PyObject* it = PyObject_GetIter(sr);
    PyObject* item = nullptr;
    while (it && (item = PyIter_Next(it)) != nullptr) {
      if (PyUnicode_Check(item)) opts.symbolic_regs.push_back(PyUnicode_AsUTF8(item));
      Py_DECREF(item);
    }
    Py_XDECREF(it);
  }

  if (PyObject* nk = PyDict_GetItemString(cfg_dict, "node_key"); nk && PyDict_Check(nk)) {
    if (PyObject* ve = PyDict_GetItemString(nk, "vpc_expr")) opts.node_key.vpc_expr = parse_state_expr(ve);
    if (PyObject* trr = PyDict_GetItemString(nk, "track_rsp_in_ranges")) {
      if (!parse_va_pairs(trr, opts.node_key.track_rsp_in_ranges)) return false;
    }
    if (PyObject* tr = PyDict_GetItemString(nk, "track_rsp_always"))
      opts.node_key.track_rsp_always = PyObject_IsTrue(tr);
    if (PyObject* ht = PyDict_GetItemString(nk, "hash_call_stack")) opts.node_key.hash_call_stack = PyObject_IsTrue(ht);
    if (PyObject* ke = PyDict_GetItemString(nk, "key_exprs"); ke && PySequence_Check(ke)) {
      PyObject* it = PyObject_GetIter(ke);
      PyObject* item = nullptr;
      while (it && (item = PyIter_Next(it)) != nullptr) {
        if (auto e = parse_state_expr(item)) opts.node_key.key_exprs.push_back(std::move(e));
        Py_DECREF(item);
      }
      Py_XDECREF(it);
    }
    if (PyObject* dr = PyDict_GetItemString(nk, "dispatcher_ranges")) {
      if (!parse_va_pairs(dr, opts.node_key.dispatcher_ranges)) return false;
    }
    if (PyObject* dsw = PyDict_GetItemString(nk, "dispatcher_stack_window"))
      opts.node_key.dispatcher_stack_window = PyLong_AsUnsignedLongLong(dsw);
    if (PyObject* dsvr = PyDict_GetItemString(nk, "dispatcher_stack_value_ranges")) {
      if (!parse_va_pairs(dsvr, opts.node_key.dispatcher_stack_value_ranges)) return false;
    }
    if (PyObject* hrr = PyDict_GetItemString(nk, "hash_regs_in_ranges")) {
      if (!parse_va_pairs(hrr, opts.node_key.hash_regs_in_ranges)) return false;
    }

    PyObject* ck = PyDict_GetItemString(nk, "custom_key_fn");
    if (ck && ck != Py_None && PyCallable_Check(ck)) {
      auto slot = std::make_shared<PyCallbackSlot>(ck);
      if (out_slots) out_slots->push_back(slot);
      opts.node_key.custom_key_fn = [slot](const karyo::ConcolicStateView& view, karyo::VA next_va,
                                           uint64_t default_ctx) -> uint64_t {
        nb::gil_scoped_acquire gil;
        if (!slot->obj) return default_ctx;
        auto vbox = std::make_shared<StateViewBox>(StateViewBox{&view});
        struct InvalidateGuard {
          std::shared_ptr<StateViewBox> b;
          ~InvalidateGuard() { b->view = nullptr; }
        } guard{vbox};
        nb::object v_obj = nb::cast(StateViewHandle{vbox});
        PyObject* cargs = Py_BuildValue("(OKK)", v_obj.ptr(), static_cast<unsigned long long>(next_va),
                                        static_cast<unsigned long long>(default_ctx));
        PyObject* res = cargs ? PyObject_CallObject(slot->obj, cargs) : nullptr;
        vbox->view = nullptr;
        Py_XDECREF(cargs);
        if (!res) {
          PyErr_Print();
          throw std::runtime_error("Python exception in NodeKeySpec.custom_key_fn");
        }
        uint64_t ret = PyLong_AsUnsignedLongLongMask(res);
        Py_DECREF(res);
        if (PyErr_Occurred()) {
          PyErr_Print();
          throw std::runtime_error("Python exception converting NodeKeySpec.custom_key_fn return value");
        }
        return ret;
      };
    }
  }

  if (PyObject* cb = PyDict_GetItemString(cfg_dict, "call_boundary"); cb && PyDict_Check(cb)) {
    if (PyObject* eev = PyDict_GetItemString(cb, "entry_end_va"))
      opts.call_boundary.entry_end_va = PyLong_AsUnsignedLongLong(eev);
    if (PyObject* ir = PyDict_GetItemString(cb, "internal_ranges")) {
      if (!parse_va_pairs(ir, opts.call_boundary.internal_ranges)) return false;
    }
    if (PyObject* er = PyDict_GetItemString(cb, "external_ranges")) {
      if (!parse_va_pairs(er, opts.call_boundary.external_ranges)) return false;
    }
    if (PyObject* aim = PyDict_GetItemString(cb, "auto_inline_max_insns")) {
      opts.call_boundary.auto_inline_max_insns = static_cast<uint32_t>(PyLong_AsUnsignedLong(aim));
    }
    if (PyObject* nvas = PyDict_GetItemString(cb, "noop_vas"); nvas && PySequence_Check(nvas)) {
      PyObject* it = PyObject_GetIter(nvas);
      PyObject* item = nullptr;
      while (it && (item = PyIter_Next(it)) != nullptr) {
        opts.call_boundary.noop_vas.insert(PyLong_AsUnsignedLongLong(item));
        Py_DECREF(item);
      }
      Py_XDECREF(it);
    }
    if (PyObject* nrvas = PyDict_GetItemString(cb, "noreturn_vas"); nrvas && PySequence_Check(nrvas)) {
      PyObject* it = PyObject_GetIter(nrvas);
      PyObject* item = nullptr;
      while (it && (item = PyIter_Next(it)) != nullptr) {
        opts.call_boundary.noreturn_vas.insert(PyLong_AsUnsignedLongLong(item));
        Py_DECREF(item);
      }
      Py_XDECREF(it);
    }
    if (PyObject* cee = PyDict_GetItemString(cb, "callee_effects")) {
      if (!parse_call_effect_map(cee, opts.call_boundary.callee_effects)) return false;
    }
    if (PyObject* se = PyDict_GetItemString(cb, "site_effects")) {
      if (!parse_call_effect_map(se, opts.call_boundary.site_effects)) return false;
    }
    if (PyObject* fs = PyDict_GetItemString(cb, "force_succ"); fs && PyDict_Check(fs)) {
      PyObject *k, *v;
      Py_ssize_t pos = 0;
      while (PyDict_Next(fs, &pos, &k, &v)) {
        karyo::VA kva = PyLong_AsUnsignedLongLong(k);
        std::vector<karyo::VA> tgts;
        if (PyLong_Check(v)) {
          tgts.push_back(PyLong_AsUnsignedLongLong(v));
        } else if (PySequence_Check(v)) {
          Py_ssize_t n = PySequence_Size(v);
          for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* item = PySequence_GetItem(v, i);
            if (item) {
              tgts.push_back(PyLong_AsUnsignedLongLong(item));
              Py_DECREF(item);
            }
          }
        }
        if (!tgts.empty()) opts.call_boundary.force_succ[kva] = std::move(tgts);
      }
    }
    if (PyObject* sop = PyDict_GetItemString(cb, "stack_out_param_sync_bytes"))
      opts.call_boundary.stack_out_param_sync_bytes = PyLong_AsUnsignedLongLong(sop);
    if (PyObject* ansc = PyDict_GetItemString(cb, "auto_noop_security_cookie"))
      opts.call_boundary.auto_noop_security_cookie = PyObject_IsTrue(ansc);
    if (PyObject* sitc = PyDict_GetItemString(cb, "speculative_indirect_tail_calls"))
      opts.call_boundary.speculative_indirect_tail_calls = PyObject_IsTrue(sitc);

    PyObject* cc = PyDict_GetItemString(cb, "custom_call_fn");
    if (cc && cc != Py_None && PyCallable_Check(cc)) {
      auto slot = std::make_shared<PyCallbackSlot>(cc);
      if (out_slots) out_slots->push_back(slot);
      opts.call_boundary.custom_call_effect_fn = [slot](const karyo::ConcolicStateView& view,
                                                        karyo::VA target_va) -> std::optional<karyo::CallEffect> {
        nb::gil_scoped_acquire gil;
        if (!slot->obj) return std::nullopt;
        auto vbox = std::make_shared<StateViewBox>(StateViewBox{&view});
        struct InvalidateGuard {
          std::shared_ptr<StateViewBox> b;
          ~InvalidateGuard() { b->view = nullptr; }
        } guard{vbox};
        nb::object v_obj = nb::cast(StateViewHandle{vbox});
        PyObject* cargs = Py_BuildValue("(OK)", v_obj.ptr(), static_cast<unsigned long long>(target_va));
        PyObject* res = cargs ? PyObject_CallObject(slot->obj, cargs) : nullptr;
        vbox->view = nullptr;
        Py_XDECREF(cargs);
        if (!res) {
          PyErr_Print();
          throw std::runtime_error("Python exception in CallBoundarySpec.custom_call_fn");
        }
        std::optional<karyo::CallEffect> ret;
        if (res != Py_None) {
          if (PyDict_Check(res)) {
            karyo::CallEffect ce;
            if (!parse_call_effect_dict(res, ce)) {
              PyErr_Print();
              Py_DECREF(res);
              throw std::runtime_error("Python exception parsing CallBoundarySpec.custom_call_fn result");
            }
            if (!ce.symbol_name.empty() || ce.calling_conv != karyo::X86CallingConv::Auto || ce.stdcall_pop_bytes > 0 ||
                ce.ret_bits > 0 || ce.is_noreturn || ce.clobber_writable_image || !ce.clobber_ranges.empty() ||
                !ce.preserved_regs.empty()) {
              ret = std::move(ce);
            }
          } else if (PyTuple_Check(res) && PyTuple_Size(res) >= 2) {
            PyObject* s_obj = PyTuple_GetItem(res, 0);
            PyObject* a_obj = PyTuple_GetItem(res, 1);
            if (PyUnicode_Check(s_obj)) {
              karyo::CallEffect ce;
              ce.symbol_name = PyUnicode_AsUTF8(s_obj);
              ce.arity = static_cast<int>(PyLong_AsLong(a_obj));
              if (PyTuple_Size(res) >= 3) {
                ce.stdcall_pop_bytes = static_cast<uint32_t>(PyLong_AsUnsignedLong(PyTuple_GetItem(res, 2)));
              }
              ret = std::move(ce);
            }
          }
        }
        if (PyErr_Occurred()) {
          PyErr_Print();
          Py_DECREF(res);
          throw std::runtime_error("Python exception parsing CallBoundarySpec.custom_call_fn result");
        }
        Py_DECREF(res);
        return ret;
      };
    }
  }
  return !PyErr_Occurred();
}

PyObject* concolic_report_to_pydict(karyo::ConcolicReport& rep) {
  PyObject* mod_cap = wrap_shared(std::shared_ptr<karyo::LiftedModule>(std::move(rep.module)), kModuleCap);
  PyObject* places_list = PyList_New(static_cast<Py_ssize_t>(rep.places.size()));
  for (size_t i = 0; i < rep.places.size(); ++i) {
    const auto& p = rep.places[i];
    PyList_SET_ITEM(places_list, static_cast<Py_ssize_t>(i),
                    Py_BuildValue("{s:K,s:K,s:K,s:K,s:I,s:I}", "addr", static_cast<unsigned long long>(p.addr), "vpc",
                                  static_cast<unsigned long long>(p.vpc), "rsp", static_cast<unsigned long long>(p.rsp),
                                  "state_hash", static_cast<unsigned long long>(p.state_hash), "split_id",
                                  static_cast<unsigned int>(p.split_id), "revisit_count",
                                  static_cast<unsigned int>(p.revisit_count)));
  }
  PyObject* edges_list = PyList_New(static_cast<Py_ssize_t>(rep.edges.size()));
  for (size_t i = 0; i < rep.edges.size(); ++i) {
    PyList_SET_ITEM(edges_list, static_cast<Py_ssize_t>(i),
                    Py_BuildValue("(II)", static_cast<unsigned int>(rep.edges[i].first),
                                  static_cast<unsigned int>(rep.edges[i].second)));
  }
  PyObject* unres_list = PyList_New(static_cast<Py_ssize_t>(rep.unresolved_sites.size()));
  for (size_t i = 0; i < rep.unresolved_sites.size(); ++i) {
    const auto& u = rep.unresolved_sites[i];
    PyList_SET_ITEM(unres_list, static_cast<Py_ssize_t>(i),
                    Py_BuildValue("{s:K,s:K,s:s}", "block_va", static_cast<unsigned long long>(u.block_va), "vpc",
                                  static_cast<unsigned long long>(u.vpc), "kind", u.kind.c_str()));
  }
  PyObject* res_ind_dict = PyDict_New();
  for (const auto& [fva, tgts] : rep.resolved_indirect) {
    PyObject* k = PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(fva));
    PyObject* tl = PyList_New(static_cast<Py_ssize_t>(tgts.size()));
    for (size_t i = 0; i < tgts.size(); ++i) {
      PyList_SET_ITEM(tl, static_cast<Py_ssize_t>(i),
                      PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(tgts[i])));
    }
    PyDict_SetItem(res_ind_dict, k, tl);
    Py_DECREF(k);
    Py_DECREF(tl);
  }
  PyObject* jis_list = PyList_New(static_cast<Py_ssize_t>(rep.jump_indirect_sites.size()));
  for (size_t i = 0; i < rep.jump_indirect_sites.size(); ++i) {
    const auto& s = rep.jump_indirect_sites[i];
    PyObject* tv_obj = s.two_vals ? Py_BuildValue("(KK)", static_cast<unsigned long long>(s.two_vals->first),
                                                  static_cast<unsigned long long>(s.two_vals->second))
                                  : Py_NewRef(Py_None);
    PyList_SET_ITEM(
        jis_list, static_cast<Py_ssize_t>(i),
        Py_BuildValue("{s:K,s:s,s:K,s:K,s:K,s:K,s:O,s:O,s:s,s:s,s:N,s:s}", "site_id",
                      static_cast<unsigned long long>(s.site_id), "block_name", s.block_name.c_str(), "from_va",
                      static_cast<unsigned long long>(s.from_va), "vpc", static_cast<unsigned long long>(s.vpc), "rsp",
                      static_cast<unsigned long long>(s.rsp), "state_hash",
                      static_cast<unsigned long long>(s.state_hash), "is_call_xfer",
                      s.is_call_xfer ? Py_True : Py_False, "is_tail_call", s.is_tail_call ? Py_True : Py_False,
                      "target_ssa_name", s.target_ssa_name.c_str(), "target_kind", s.target_kind.c_str(), "two_vals",
                      tv_obj, "target_expr_preview", s.target_expr_preview.c_str()));
  }
  PyObject* ret_list = PyList_New(static_cast<Py_ssize_t>(rep.ret_sites.size()));
  for (size_t i = 0; i < rep.ret_sites.size(); ++i) {
    const auto& r = rep.ret_sites[i];
    PyObject* rsp_obj = r.rsp_at_ret ? PyLong_FromUnsignedLongLong(*r.rsp_at_ret) : Py_NewRef(Py_None);
    PyObject* delta_obj = r.stack_top_delta ? PyLong_FromLongLong(*r.stack_top_delta) : Py_NewRef(Py_None);
    PyObject* tgt_obj = r.target_va ? PyLong_FromUnsignedLongLong(*r.target_va) : Py_NewRef(Py_None);
    PyList_SET_ITEM(ret_list, static_cast<Py_ssize_t>(i),
                    Py_BuildValue("{s:K,s:K,s:N,s:N,s:s,s:N,s:s}", "ret_va", static_cast<unsigned long long>(r.ret_va),
                                  "from_vpc", static_cast<unsigned long long>(r.from_vpc), "rsp_at_ret", rsp_obj,
                                  "stack_top_delta", delta_obj, "outcome", r.outcome.c_str(), "target_va", tgt_obj,
                                  "target_expr_preview", r.target_expr_preview.c_str()));
  }
  PyObject* sess_obj = nullptr;
  if (rep.session) {
    sess_obj = wrap_shared(std::move(rep.session), kConcolicSessionCap);
  } else {
    Py_INCREF(Py_None);
    sess_obj = Py_None;
  }
  return Py_BuildValue(
      "{s:N,s:k,s:k,s:k,s:k,s:k,s:k,s:k,s:k,s:k,s:k,s:O,s:K,s:K,s:N,s:N,s:N,s:N,s:N,s:N,s:N}", "module", mod_cap,
      "nodes_emitted", static_cast<unsigned long>(rep.nodes_emitted), "unique_nodes",
      static_cast<unsigned long>(rep.unique_nodes), "unique_vstates", static_cast<unsigned long>(rep.unique_vstates),
      "external_calls", static_cast<unsigned long>(rep.external_calls), "vm_exits",
      static_cast<unsigned long>(rep.vm_exits), "merge_widens", static_cast<unsigned long>(rep.merge_widens),
      "fastfails", static_cast<unsigned long>(rep.fastfails), "split_cap_hits",
      static_cast<unsigned long>(rep.split_cap_hits), "revisit_cap_hits",
      static_cast<unsigned long>(rep.revisit_cap_hits), "max_nodes_hits",
      static_cast<unsigned long>(rep.max_nodes_hits), "vip_symbolized", rep.vip_symbolized ? Py_True : Py_False,
      "first_vip_lost_va", static_cast<unsigned long long>(rep.first_vip_lost_va), "first_rsp_lost_va",
      static_cast<unsigned long long>(rep.first_rsp_lost_va), "places", places_list, "edges", edges_list,
      "unresolved_sites", unres_list, "jump_indirect_sites", jis_list, "ret_sites", ret_list, "resolved_indirect",
      res_ind_dict, "session", sess_obj);
}
}  // namespace

PyObject* py_project_explore_concolic(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  PyObject* cfg_dict = nullptr;
  PyObject* ov_cap = Py_None;
  if (!PyArg_ParseTuple(args, "OO|O", &cap, &cfg_dict, &ov_cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_cap != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
    if (!ov) return nullptr;
  }

  PyCallbackSlotGuard slot_guard;
  karyo::ConcolicOptions opts;
  if (!parse_concolic_options_dict(cfg_dict, opts, &slot_guard.slots)) return nullptr;

  KARYO_PY_TRY
  auto rep = proj->explore_concolic(opts, ov.get());
  return concolic_report_to_pydict(rep);
  KARYO_PY_CATCH
}

PyObject* py_project_resume_concolic(PyObject*, PyObject* args) {
  PyObject* proj_cap = nullptr;
  PyObject* sess_cap = nullptr;
  PyObject* resume_dict = nullptr;
  PyObject* ov_cap = Py_None;
  if (!PyArg_ParseTuple(args, "OOOO", &proj_cap, &sess_cap, &resume_dict, &ov_cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(proj_cap, kProjectCap);
  if (!proj) return nullptr;
  auto sess = unwrap_shared<karyo::ConcolicSession>(sess_cap, kConcolicSessionCap);
  if (!sess) return nullptr;
  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_cap != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
    if (!ov) return nullptr;
  }

  PyCallbackSlotGuard slot_guard;
  karyo::ConcolicResumeOptions resume_opts;
  if (resume_dict && resume_dict != Py_None) {
    if (!PyDict_Check(resume_dict)) {
      PyErr_SetString(PyExc_TypeError, "resume_opts must be a dict");
      return nullptr;
    }
    if (PyObject* rm = PyDict_GetItemString(resume_dict, "resume_module"); rm && rm != Py_None) {
      resume_opts.resume_module = unwrap_shared<karyo::LiftedModule>(rm, kModuleCap);
      if (!resume_opts.resume_module) return nullptr;
    }
    if (PyObject* st = PyDict_GetItemString(resume_dict, "site_targets"); st && st != Py_None) {
      if (!PyDict_Check(st)) {
        PyErr_SetString(PyExc_TypeError, "site_targets must be a dict");
        return nullptr;
      }
      PyObject* k = nullptr;
      PyObject* v = nullptr;
      Py_ssize_t pos = 0;
      while (PyDict_Next(st, &pos, &k, &v)) {
        if (!PySequence_Check(v)) continue;
        std::vector<karyo::VA> tgts;
        PyObject* it = PyObject_GetIter(v);
        PyObject* item = nullptr;
        while (it && (item = PyIter_Next(it)) != nullptr) {
          tgts.push_back(PyLong_AsUnsignedLongLong(item));
          Py_DECREF(item);
        }
        Py_XDECREF(it);
        if (PyErr_Occurred()) return nullptr;
        if (PyLong_Check(k)) {
          uint64_t sid = PyLong_AsUnsignedLongLong(k);
          if (PyErr_Occurred()) return nullptr;
          resume_opts.site_targets[sid] = std::move(tgts);
        } else if (PyUnicode_Check(k)) {
          const char* ks = PyUnicode_AsUTF8(k);
          if (!ks) return nullptr;
          resume_opts.site_targets_by_name[ks] = std::move(tgts);
        } else {
          PyErr_SetString(PyExc_TypeError, "site_targets keys must be int (site_id) or str (block_name)");
          return nullptr;
        }
      }
    }
    if (PyObject* pds = PyDict_GetItemString(resume_dict, "prune_dead_sites"); pds && pds != Py_None) {
      PyObject* it = PyObject_GetIter(pds);
      if (!it) return nullptr;
      PyObject* item = nullptr;
      while ((item = PyIter_Next(it)) != nullptr) {
        uint64_t sid = PyLong_AsUnsignedLongLong(item);
        Py_DECREF(item);
        if (PyErr_Occurred()) {
          Py_DECREF(it);
          return nullptr;
        }
        resume_opts.prune_dead_sites.insert(sid);
      }
      Py_DECREF(it);
      if (PyErr_Occurred()) return nullptr;
    }
    if (PyObject* cfg_d = PyDict_GetItemString(resume_dict, "config"); cfg_d && cfg_d != Py_None) {
      if (!PyDict_Check(cfg_d)) {
        PyErr_SetString(PyExc_TypeError, "resume config must be a dict");
        return nullptr;
      }
      karyo::ConcolicOptions opts_copy;
      if (!parse_concolic_options_dict(cfg_d, opts_copy, &slot_guard.slots)) return nullptr;
      opts_copy.normalize_for_arch(proj->image().arch());
      resume_opts.updated_options = std::move(opts_copy);
    }
  }

  KARYO_PY_TRY
  karyo::ConcolicReport rep;
  {
    nb::gil_scoped_release release;
    rep = proj->resume_concolic(sess, resume_opts, ov.get());
  }
  return concolic_report_to_pydict(rep);
  KARYO_PY_CATCH
}

PyObject* py_project_explore_concolic_batch(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  PyObject* cfg_seq = nullptr;
  PyObject* ov_cap = Py_None;
  if (!PyArg_ParseTuple(args, "OO|O", &cap, &cfg_seq, &ov_cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_cap != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
    if (!ov) return nullptr;
  }

  PyCallbackSlotGuard slot_guard;
  std::vector<karyo::ConcolicOptions> batch_opts;
  PyObject* iter = PyObject_GetIter(cfg_seq);
  if (!iter) return nullptr;
  PyObject* item = nullptr;
  while ((item = PyIter_Next(iter)) != nullptr) {
    karyo::ConcolicOptions co;
    bool ok = parse_concolic_options_dict(item, co, &slot_guard.slots);
    Py_DECREF(item);
    if (!ok) {
      Py_DECREF(iter);
      return nullptr;
    }
    batch_opts.push_back(std::move(co));
  }
  Py_DECREF(iter);
  if (PyErr_Occurred()) return nullptr;

  KARYO_PY_TRY
  std::vector<karyo::ConcolicReport> reps;
  {
    nb::gil_scoped_release release;
    reps = proj->explore_concolic_batch(batch_opts, ov.get());
  }
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(reps.size()));
  for (size_t i = 0; i < reps.size(); ++i) {
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), concolic_report_to_pydict(reps[i]));
  }
  return list;
  KARYO_PY_CATCH
}

PyObject* py_project_differential_test_patched(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  const char* patched_path = nullptr;
  unsigned long num_vectors = 24;
  if (!PyArg_ParseTuple(args, "OKs|k", &cap, &va, &patched_path, &num_vectors)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  auto r = proj->differential_test_patched(va, patched_path, static_cast<uint32_t>(num_vectors));
  PyObject* fin = PyDict_New();
  for (const auto& [k, v] : r.failing_input) {
    PyObject* pv = PyLong_FromUnsignedLongLong(v);
    PyDict_SetItemString(fin, k.c_str(), pv);
    Py_DECREF(pv);
  }
  PyObject* res_list = PyList_New(static_cast<Py_ssize_t>(r.results.size()));
  for (size_t i = 0; i < r.results.size(); ++i) {
    const auto& vr = r.results[i];
    PyList_SET_ITEM(
        res_list, static_cast<Py_ssize_t>(i),
        Py_BuildValue("{s:k,s:s,s:K,s:K,s:O,s:O,s:K,s:K,s:s}", "index", static_cast<unsigned long>(vr.index), "status",
                      vr.status.c_str(), "expected_ret", static_cast<unsigned long long>(vr.expected_ret), "actual_ret",
                      static_cast<unsigned long long>(vr.actual_ret), "orig_halted",
                      vr.orig_halted ? Py_True : Py_False, "patched_halted", vr.patched_halted ? Py_True : Py_False,
                      "orig_insns", static_cast<unsigned long long>(vr.orig_insns), "patched_insns",
                      static_cast<unsigned long long>(vr.patched_insns), "reason", vr.reason.c_str()));
  }
  return Py_BuildValue("{s:O,s:k,s:K,s:K,s:N,s:K,s:K,s:s,s:N}", "passed", r.passed ? Py_True : Py_False,
                       "vectors_tested", static_cast<unsigned long>(r.vectors_tested), "total_insns_a",
                       static_cast<unsigned long long>(r.total_insns_a), "total_insns_b",
                       static_cast<unsigned long long>(r.total_insns_b), "failing_input", fin, "expected_ret",
                       static_cast<unsigned long long>(r.expected_ret), "actual_ret",
                       static_cast<unsigned long long>(r.actual_ret), "reason", r.reason.c_str(), "results", res_list);
  KARYO_PY_CATCH
}

PyObject* py_project_verify_by_emulation(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  PyObject* cases_obj = Py_None;
  PyObject* cand_mod_obj = Py_None;
  const char* patched_path = "";
  int use_raw_shim = 0;
  int stub_iat = 1;
  unsigned long long max_insns = 100000;
  PyObject* ov_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OK|OOsiiKO", &cap, &va, &cases_obj, &cand_mod_obj, &patched_path, &use_raw_shim,
                        &stub_iat, &max_insns, &ov_obj)) {
    return nullptr;
  }
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;

  std::shared_ptr<karyo::LiftedModule> cand_mod;
  if (cand_mod_obj != Py_None) {
    cand_mod = unwrap_shared<karyo::LiftedModule>(cand_mod_obj, kModuleCap);
    if (!cand_mod) return nullptr;
  }

  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_obj != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_obj, kOverlayCap);
    if (!ov) return nullptr;
  }

  std::vector<karyo::EmulationInputCase> cases;
  if (cases_obj != Py_None) {
    PyObject* iter = PyObject_GetIter(cases_obj);
    if (!iter) return nullptr;
    PyObject* item = nullptr;
    while ((item = PyIter_Next(iter)) != nullptr) {
      karyo::EmulationInputCase ic;
      bool ok = parse_emulation_input_case(item, ic);
      Py_DECREF(item);
      if (!ok) {
        Py_DECREF(iter);
        return nullptr;
      }
      cases.push_back(std::move(ic));
    }
    Py_DECREF(iter);
    if (PyErr_Occurred()) return nullptr;
  }

  KARYO_PY_TRY
  auto r = proj->verify_by_emulation(va, cases, cand_mod.get(), patched_path ? patched_path : "", use_raw_shim != 0,
                                     stub_iat != 0, max_insns, ov.get());
  PyObject* fin = PyDict_New();
  for (const auto& [k, v] : r.failing_input) {
    PyObject* pv = PyLong_FromUnsignedLongLong(v);
    PyDict_SetItemString(fin, k.c_str(), pv);
    Py_DECREF(pv);
  }
  PyObject* res_list = PyList_New(static_cast<Py_ssize_t>(r.results.size()));
  for (size_t i = 0; i < r.results.size(); ++i) {
    const auto& vr = r.results[i];
    PyList_SET_ITEM(
        res_list, static_cast<Py_ssize_t>(i),
        Py_BuildValue("{s:k,s:s,s:K,s:K,s:O,s:O,s:K,s:K,s:s}", "index", static_cast<unsigned long>(vr.index), "status",
                      vr.status.c_str(), "expected_ret", static_cast<unsigned long long>(vr.expected_ret), "actual_ret",
                      static_cast<unsigned long long>(vr.actual_ret), "orig_halted",
                      vr.orig_halted ? Py_True : Py_False, "patched_halted", vr.patched_halted ? Py_True : Py_False,
                      "orig_insns", static_cast<unsigned long long>(vr.orig_insns), "patched_insns",
                      static_cast<unsigned long long>(vr.patched_insns), "reason", vr.reason.c_str()));
  }
  return Py_BuildValue("{s:O,s:k,s:K,s:K,s:N,s:K,s:K,s:s,s:N}", "passed", r.passed ? Py_True : Py_False,
                       "vectors_tested", static_cast<unsigned long>(r.vectors_tested), "total_insns_a",
                       static_cast<unsigned long long>(r.total_insns_a), "total_insns_b",
                       static_cast<unsigned long long>(r.total_insns_b), "failing_input", fin, "expected_ret",
                       static_cast<unsigned long long>(r.expected_ret), "actual_ret",
                       static_cast<unsigned long long>(r.actual_ret), "reason", r.reason.c_str(), "results", res_list);
  KARYO_PY_CATCH
}

PyObject* py_z3_verify_equiv(PyObject*, PyObject* args) {
  PyObject* cap_a = nullptr;
  PyObject* cap_b = nullptr;
  PyObject* ov_cap = Py_None;
  unsigned long fuzz_rounds = 64;
  unsigned long timeout_ms = 5000;
  unsigned long max_loop_iters = 4;
  if (!PyArg_ParseTuple(args, "OO|Okkk", &cap_a, &cap_b, &ov_cap, &fuzz_rounds, &timeout_ms, &max_loop_iters)) {
    return nullptr;
  }
  auto ma = unwrap_shared<karyo::LiftedModule>(cap_a, kModuleCap);
  auto mb = unwrap_shared<karyo::LiftedModule>(cap_b, kModuleCap);
  if (!ma || !mb) return nullptr;
  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_cap != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
    if (!ov) return nullptr;
  }
  KARYO_PY_TRY
  karyo::EquivOptions opts;
  opts.fuzz_rounds = static_cast<uint32_t>(fuzz_rounds);
  opts.timeout_ms = static_cast<uint32_t>(timeout_ms);
  opts.max_loop_iters = static_cast<uint32_t>(max_loop_iters);
  opts.overlay = ov.get();

  auto res = karyo::Z3Engine::verify_equiv(*ma, *mb, opts);
  PyObject* ce_dict = PyDict_New();
  for (const auto& [k, v] : res.counterexample) {
    PyObject* py_v = PyLong_FromUnsignedLongLong(v);
    PyDict_SetItemString(ce_dict, k.c_str(), py_v);
    Py_DECREF(py_v);
  }
  return Py_BuildValue("{s:s,s:O,s:O,s:N,s:s}", "status", karyo::equiv_status_name(res.status), "equivalent",
                       res.equivalent ? Py_True : Py_False, "fuzz_passed", res.fuzz_passed ? Py_True : Py_False,
                       "counterexample", ce_dict, "reason", res.reason.c_str());
  KARYO_PY_CATCH
}

PyObject* py_project_resolve_indirect_jumps(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  PyObject* ov_cap = Py_None;
  const char* opt_pipeline = "mem2reg,instcombine,dce";
  unsigned long max_iters = 4;
  unsigned long max_targets = 32;
  if (!PyArg_ParseTuple(args, "OK|Oskk", &cap, &va, &ov_cap, &opt_pipeline, &max_iters, &max_targets)) {
    return nullptr;
  }
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_cap != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
    if (!ov) return nullptr;
  }
  KARYO_PY_TRY
  karyo::LiftOptions lopts;
  lopts.opt_pipeline = opt_pipeline ? opt_pipeline : "";
  auto rep = proj->resolve_indirect_jumps(va, ov.get(), lopts, static_cast<uint32_t>(max_iters),
                                          static_cast<uint32_t>(max_targets));

  PyObject* edges_dict = PyDict_New();
  for (const auto& [insn_va, targets] : rep.resolved_edges) {
    PyObject* k = PyLong_FromUnsignedLongLong(insn_va);
    PyObject* tlist = PyList_New(static_cast<Py_ssize_t>(targets.size()));
    for (size_t i = 0; i < targets.size(); ++i) {
      PyList_SET_ITEM(tlist, static_cast<Py_ssize_t>(i), PyLong_FromUnsignedLongLong(targets[i]));
    }
    PyDict_SetItem(edges_dict, k, tlist);
    Py_DECREF(k);
    Py_DECREF(tlist);
  }

  PyObject* blocks_list = PyList_New(static_cast<Py_ssize_t>(rep.cfg.blocks.size()));
  Py_ssize_t bi = 0;
  for (const auto& [_, bb] : rep.cfg.blocks) {
    PyObject* succs = PyList_New(static_cast<Py_ssize_t>(bb.successors.size()));
    for (size_t s = 0; s < bb.successors.size(); ++s) {
      PyList_SET_ITEM(succs, static_cast<Py_ssize_t>(s), PyLong_FromUnsignedLongLong(bb.successors[s]));
    }
    PyObject* insns = PyList_New(static_cast<Py_ssize_t>(bb.instructions.size()));
    for (size_t j = 0; j < bb.instructions.size(); ++j) {
      const auto& ii = bb.instructions[j];
      PyList_SET_ITEM(insns, static_cast<Py_ssize_t>(j),
                      Py_BuildValue("{s:K,s:B,s:s,s:s}", "va", static_cast<unsigned long long>(ii.va), "length",
                                    ii.length, "mnemonic", ii.mnemonic.c_str(), "text", ii.text.c_str()));
    }
    PyList_SET_ITEM(
        blocks_list, bi++,
        Py_BuildValue("{s:K,s:K,s:N,s:N,s:O,s:O}", "start_va", static_cast<unsigned long long>(bb.start_va), "end_va",
                      static_cast<unsigned long long>(bb.end_va), "instructions", insns, "successors", succs,
                      "has_indirect_branch", bb.has_indirect_branch ? Py_True : Py_False, "is_return_block",
                      bb.is_return_block ? Py_True : Py_False));
  }
  PyObject* unres = PyList_New(static_cast<Py_ssize_t>(rep.cfg.unresolved_indirect_blocks.size()));
  for (size_t u = 0; u < rep.cfg.unresolved_indirect_blocks.size(); ++u) {
    PyList_SET_ITEM(unres, static_cast<Py_ssize_t>(u),
                    PyLong_FromUnsignedLongLong(rep.cfg.unresolved_indirect_blocks[u]));
  }
  PyObject* cfg_dict = Py_BuildValue(
      "{s:K,s:N,s:N,s:O,s:k}", "entry_va", static_cast<unsigned long long>(rep.cfg.entry_va), "blocks", blocks_list,
      "unresolved_indirect_blocks", unres, "truncated", rep.cfg.truncated ? Py_True : Py_False, "reachable_leaders",
      static_cast<unsigned long>(rep.cfg.reachable_leaders));

  PyObject* mod_cap = wrap_shared(std::shared_ptr<karyo::LiftedModule>(std::move(rep.module)), kModuleCap);

  PyObject* diag_dict = PyDict_New();
  for (const auto& [sva, d] : rep.diagnostics) {
    PyObject* cands = PyList_New(static_cast<Py_ssize_t>(d.candidates.size()));
    for (size_t k = 0; k < d.candidates.size(); ++k) {
      PyList_SET_ITEM(cands, static_cast<Py_ssize_t>(k), PyLong_FromUnsignedLongLong(d.candidates[k]));
    }
    PyObject* rej = PyList_New(static_cast<Py_ssize_t>(d.rejected_unmapped.size()));
    for (size_t k = 0; k < d.rejected_unmapped.size(); ++k) {
      PyList_SET_ITEM(rej, static_cast<Py_ssize_t>(k), PyLong_FromUnsignedLongLong(d.rejected_unmapped[k]));
    }
    PyObject* entry = Py_BuildValue("{s:K,s:s,s:N,s:N,s:O}", "insn_va", static_cast<unsigned long long>(d.insn_va),
                                    "status", d.status.c_str(), "candidates", cands, "rejected_unmapped", rej,
                                    "complete", d.complete ? Py_True : Py_False);
    PyObject* key = PyLong_FromUnsignedLongLong(sva);
    PyDict_SetItem(diag_dict, key, entry);
    Py_DECREF(key);
    Py_DECREF(entry);
  }

  return Py_BuildValue("{s:N,s:N,s:N,s:N,s:k}", "cfg", cfg_dict, "module", mod_cap, "resolved_edges", edges_dict,
                       "diagnostics", diag_dict, "iterations", static_cast<unsigned long>(rep.iterations));
  KARYO_PY_CATCH
}

PyObject* py_project_patch_binary(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  const char* out_path = nullptr;
  PyObject* vas_seq = nullptr;
  int raw_shim = 0;
  PyObject* wipe_obj = Py_None;
  PyObject* extra_syms_obj = Py_None;
  PyObject* add_imports_obj = Py_None;
  PyObject* raw_patches_obj = Py_None;
  PyObject* import_rewrites_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OsO|pOOOOO", &cap, &out_path, &vas_seq, &raw_shim, &wipe_obj, &extra_syms_obj,
                        &add_imports_obj, &raw_patches_obj, &import_rewrites_obj))
    return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;

  std::vector<karyo::VA> vas;
  PyObject* iter = PyObject_GetIter(vas_seq);
  if (!iter) return nullptr;
  PyObject* item = nullptr;
  while ((item = PyIter_Next(iter)) != nullptr) {
    vas.push_back(PyLong_AsUnsignedLongLong(item));
    Py_DECREF(item);
  }
  Py_DECREF(iter);
  if (PyErr_Occurred()) return nullptr;

  std::vector<std::pair<karyo::VA, size_t>> wipe_ranges;
  if (!parse_snap_ranges(wipe_obj, wipe_ranges)) return nullptr;

  std::unordered_map<std::string, karyo::VA> extra_syms;
  if (extra_syms_obj && extra_syms_obj != Py_None) {
    if (!PyDict_Check(extra_syms_obj)) {
      PyErr_SetString(PyExc_TypeError, "extra_symbols must be a dict[str, int]");
      return nullptr;
    }
    PyObject *k = nullptr, *v = nullptr;
    Py_ssize_t pos = 0;
    while (PyDict_Next(extra_syms_obj, &pos, &k, &v)) {
      const char* s = PyUnicode_AsUTF8(k);
      if (!s) return nullptr;
      extra_syms[s] = PyLong_AsUnsignedLongLong(v);
      if (PyErr_Occurred()) return nullptr;
    }
  }

  karyo::PatchExtras extras;
  if (add_imports_obj && add_imports_obj != Py_None) {
    if (!PyDict_Check(add_imports_obj)) {
      PyErr_SetString(PyExc_TypeError, "add_imports must be a dict[str, list[str]]");
      return nullptr;
    }
    PyObject *k = nullptr, *v = nullptr;
    Py_ssize_t pos = 0;
    while (PyDict_Next(add_imports_obj, &pos, &k, &v)) {
      const char* dll = PyUnicode_AsUTF8(k);
      if (!dll) return nullptr;
      PyObject* fiter = PyObject_GetIter(v);
      if (!fiter) return nullptr;
      std::vector<std::string> funcs;
      PyObject* fitem = nullptr;
      while ((fitem = PyIter_Next(fiter)) != nullptr) {
        const char* fn = PyUnicode_AsUTF8(fitem);
        if (!fn) {
          Py_DECREF(fitem);
          Py_DECREF(fiter);
          return nullptr;
        }
        funcs.emplace_back(fn);
        Py_DECREF(fitem);
      }
      Py_DECREF(fiter);
      if (PyErr_Occurred()) return nullptr;
      extras.add_imports[dll] = std::move(funcs);
    }
  }

  if (raw_patches_obj && raw_patches_obj != Py_None) {
    PyObject* piter = PyObject_GetIter(raw_patches_obj);
    if (!piter) return nullptr;
    PyObject* pitem = nullptr;
    while ((pitem = PyIter_Next(piter)) != nullptr) {
      unsigned long long pva = 0;
      const char* pdata = nullptr;
      Py_ssize_t plen = 0;
      if (!PyArg_ParseTuple(pitem, "Ky#", &pva, &pdata, &plen)) {
        Py_DECREF(pitem);
        Py_DECREF(piter);
        return nullptr;
      }
      extras.raw_patches.emplace_back(static_cast<karyo::VA>(pva),
                                      std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(pdata),
                                                           reinterpret_cast<const uint8_t*>(pdata) + plen));
      Py_DECREF(pitem);
    }
    Py_DECREF(piter);
    if (PyErr_Occurred()) return nullptr;
  }

  if (import_rewrites_obj && import_rewrites_obj != Py_None) {
    if (!PyDict_Check(import_rewrites_obj)) {
      PyErr_SetString(PyExc_TypeError, "import_rewrites must be a dict[int, str]");
      return nullptr;
    }
    PyObject *k = nullptr, *v = nullptr;
    Py_ssize_t pos = 0;
    while (PyDict_Next(import_rewrites_obj, &pos, &k, &v)) {
      karyo::VA rva = PyLong_AsUnsignedLongLong(k);
      if (PyErr_Occurred()) return nullptr;
      const char* fn = PyUnicode_AsUTF8(v);
      if (!fn) return nullptr;
      extras.import_rewrites[rva] = fn;
    }
  }

  KARYO_PY_TRY
  auto rep = proj->patch_binary(out_path, vas, raw_shim != 0, wipe_ranges, extra_syms, extras);
  PyObject* flist = PyList_New(static_cast<Py_ssize_t>(rep.functions.size()));
  for (size_t i = 0; i < rep.functions.size(); ++i) {
    const auto& f = rep.functions[i];
    PyObject* fdict = Py_BuildValue(
        "{s:K,s:K,s:K,s:k,s:k}", "original_va", static_cast<unsigned long long>(f.original_va), "injected_code_va",
        static_cast<unsigned long long>(f.injected_code_va), "detour_target_va",
        static_cast<unsigned long long>(f.detour_target_va), "code_size", static_cast<unsigned long>(f.code_size),
        "relocations_applied", static_cast<unsigned long>(f.relocations_applied));
    PyList_SET_ITEM(flist, static_cast<Py_ssize_t>(i), fdict);
  }
  PyObject* iat_dict = PyDict_New();
  for (const auto& [nm, va] : rep.import_iat_vas) {
    PyObject* v = PyLong_FromUnsignedLongLong(va);
    PyDict_SetItemString(iat_dict, nm.c_str(), v);
    Py_DECREF(v);
  }
  PyObject* thk_dict = PyDict_New();
  for (const auto& [nm, va] : rep.import_thunk_vas) {
    PyObject* v = PyLong_FromUnsignedLongLong(va);
    PyDict_SetItemString(thk_dict, nm.c_str(), v);
    Py_DECREF(v);
  }
  return Py_BuildValue("{s:s,s:K,s:k,s:k,s:N,s:N,s:N,s:k,s:k}", "output_path", rep.output_path.c_str(),
                       "karyo_section_va", static_cast<unsigned long long>(rep.karyo_section_va), "karyo_section_size",
                       static_cast<unsigned long>(rep.karyo_section_size), "base_relocations_added",
                       static_cast<unsigned long>(rep.base_relocations_added), "functions", flist, "import_iat_vas",
                       iat_dict, "import_thunk_vas", thk_dict, "raw_patches_applied",
                       static_cast<unsigned long>(rep.raw_patches_applied), "import_rewrites_applied",
                       static_cast<unsigned long>(rep.import_rewrites_applied));
  KARYO_PY_CATCH
}

PyObject* py_module_run_passes(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  const char* pipeline = nullptr;
  PyObject* ov_cap = Py_None;
  if (!PyArg_ParseTuple(args, "Os|O", &cap, &pipeline, &ov_cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_cap != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
    if (!ov) return nullptr;
  }
  KARYO_PY_TRY
  auto met = m->run_passes(pipeline, ov.get());
  return metrics_to_dict(met);
  KARYO_PY_CATCH
}

PyObject* py_module_verify(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  std::string err;
  bool ok = m->verify(&err);
  return Py_BuildValue("(ON)", ok ? Py_True : Py_False, py_str_lossy(err));
  KARYO_PY_CATCH
}

PyObject* py_module_emit_coff(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  auto obj = m->emit_coff_object();
  return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(obj.data()), static_cast<Py_ssize_t>(obj.size()));
  KARYO_PY_CATCH
}

PyObject* py_module_extern_symbols(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
  auto syms = m->extern_symbols();
  PyObject* d = PyDict_New();
  for (const auto& [nm, va] : syms) {
    dict_set_u64(d, nm.c_str(), va);
  }
  return d;
  KARYO_PY_CATCH
}

// ---- Workspace & Experiments ----

PyObject* py_ws_current_branch(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  return py_str_lossy(proj->workspace().current_branch());
  KARYO_PY_CATCH
}

PyObject* py_ws_head_commit(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  return py_str_lossy(proj->workspace().head_commit());
  KARYO_PY_CATCH
}

PyObject* py_ws_branches(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  auto br = proj->workspace().list_branches();
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(br.size()));
  for (size_t i = 0; i < br.size(); ++i) {
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), py_str_lossy(br[i]));
  }
  return list;
  KARYO_PY_CATCH
}

PyObject* py_ws_history(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long limit = 50;
  if (!PyArg_ParseTuple(args, "O|k", &cap, &limit)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  auto hist = proj->workspace().history(limit);
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(hist.size()));
  for (size_t i = 0; i < hist.size(); ++i) {
    const auto& c = hist[i];
    PyObject* item =
        Py_BuildValue("{s:N,s:N,s:N,s:N,s:L,s:N}", "id", py_str_lossy(c.id), "parent_id", py_str_lossy(c.parent_id),
                      "branch", py_str_lossy(c.branch), "message", py_str_lossy(c.message), "timestamp",
                      static_cast<long long>(c.timestamp), "metrics_json", py_str_lossy(c.metrics_json));
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
  }
  return list;
  KARYO_PY_CATCH
}

PyObject* py_ws_begin_experiment(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  const char* name = nullptr;
  if (!PyArg_ParseTuple(args, "Os", &cap, &name)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  return PyUnicode_FromString(proj->workspace().begin_experiment(name).c_str());
  KARYO_PY_CATCH
}

PyObject* py_ws_commit_experiment(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  const char* msg = "";
  const char* metrics_json = "{}";
  if (!PyArg_ParseTuple(args, "O|ss", &cap, &msg, &metrics_json)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  return PyUnicode_FromString(proj->workspace().commit_experiment(msg, metrics_json).c_str());
  KARYO_PY_CATCH
}

PyObject* py_ws_rollback_experiment(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  proj->workspace().rollback_experiment();
  Py_RETURN_NONE;
  KARYO_PY_CATCH
}

PyObject* py_ws_checkout(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  const char* ref = nullptr;
  if (!PyArg_ParseTuple(args, "Os", &cap, &ref)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  proj->workspace().checkout(ref);
  Py_RETURN_NONE;
  KARYO_PY_CATCH
}

PyObject* py_ws_save_ir(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  PyObject* mod_cap = nullptr;
  if (!PyArg_ParseTuple(args, "OKO", &cap, &va, &mod_cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  auto m = unwrap_shared<karyo::LiftedModule>(mod_cap, kModuleCap);
  if (!proj || !m) return nullptr;
  KARYO_PY_TRY
  proj->workspace().save_function_ir(va, m->to_bitcode(), m->metrics());
  Py_RETURN_NONE;
  KARYO_PY_CATCH
}

PyObject* py_ws_load_ir(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  const char* ref = "";
  if (!PyArg_ParseTuple(args, "OK|s", &cap, &va, &ref)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  auto bc = proj->workspace().load_function_ir(va, ref ? ref : "");
  if (!bc) Py_RETURN_NONE;
  auto m = karyo::LiftedModule::from_bitcode(*bc, proj->image().arch(), va);
  return wrap_shared(std::shared_ptr<karyo::LiftedModule>(std::move(m)), kModuleCap);
  KARYO_PY_CATCH
}

PyObject* py_ws_save_overlay(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  PyObject* ov_cap = nullptr;
  if (!PyArg_ParseTuple(args, "OKO", &cap, &va, &ov_cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  auto ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
  if (!proj || !ov) return nullptr;
  KARYO_PY_TRY
  proj->workspace().save_function_overlay(va, *ov);
  Py_RETURN_NONE;
  KARYO_PY_CATCH
}

PyObject* py_ws_load_overlay(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  const char* ref = "";
  if (!PyArg_ParseTuple(args, "OK|s", &cap, &va, &ref)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  auto ov = proj->workspace().load_function_overlay(va, ref ? ref : "");
  if (!ov) Py_RETURN_NONE;
  return wrap_shared(std::make_shared<karyo::OverlayMap>(std::move(*ov)), kOverlayCap);
  KARYO_PY_CATCH
}

PyObject* py_ws_diff_function(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  const char* from_ref = "HEAD";
  const char* to_ref = "";
  if (!PyArg_ParseTuple(args, "OK|ss", &cap, &va, &from_ref, &to_ref)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  KARYO_PY_TRY
  auto d = proj->workspace().diff_function(va, from_ref ? from_ref : "HEAD", to_ref ? to_ref : "");
  return Py_BuildValue("{s:s,s:s,s:K,s:i,s:i,s:i,s:d}", "from_commit", d.from_commit.c_str(), "to_commit",
                       d.to_commit.c_str(), "function_va", static_cast<unsigned long long>(d.function_va),
                       "blocks_delta", d.blocks_delta, "insns_delta", d.insns_delta, "indirect_br_delta",
                       d.indirect_br_delta, "insns_ratio", d.insns_ratio);
  KARYO_PY_CATCH
}

nb::object invoke_py_cfunc(PyCFunction fn, const nb::args& args) {
  PyObject* res = fn(nullptr, args.ptr());
  if (!res) throw nb::python_error();
  return nb::steal<nb::object>(res);
}

nb::object invoke_py_noargs(PyCFunction fn) {
  PyObject* res = fn(nullptr, nullptr);
  if (!res) throw nb::python_error();
  return nb::steal<nb::object>(res);
}

}  // namespace

NB_MODULE(_karyo_native, m) {
  m.doc() = "Karyo C++20 native reverse engineering & deobfuscation core";

  nb::class_<ProjectHandle>(m, "ProjectHandle");
  nb::class_<OverlayHandle>(m, "OverlayHandle");
  nb::class_<ModuleHandle>(m, "ModuleHandle");
  nb::class_<SessionHandle>(m, "SessionHandle");
  nb::class_<StateViewHandle>(m, "StateViewHandle");

  auto bind_varargs = [&](const char* name, PyCFunction fn, const char* doc) {
    m.def(name, [fn](nb::args args) -> nb::object { return invoke_py_cfunc(fn, args); }, doc);
  };
  auto bind_noargs = [&](const char* name, PyCFunction fn, const char* doc) {
    m.def(name, [fn]() -> nb::object { return invoke_py_noargs(fn); }, doc);
  };

  bind_varargs("project_create", py_project_create, "Create Karyo project from PE binary.");
  bind_varargs("project_open", py_project_open, "Open existing Karyo workspace.");
  bind_varargs("project_from_raw_code", py_project_from_raw_code, "Create project from raw x86/x64 machine code.");
  bind_varargs("project_info", py_project_info, "Get project metadata.");
  bind_varargs("project_sections", py_project_sections, "List PE sections.");
  bind_varargs("project_imports", py_project_imports, "List PE imports.");
  bind_varargs("project_exports", py_project_exports, "List PE exports.");
  bind_varargs("project_pdata_entries", py_project_pdata_entries, "List Win64 .pdata entries.");
  bind_varargs("project_functions", py_project_functions, "List discovered functions.");
  bind_varargs("project_add_function", py_project_add_function, "Register a function VA in the workspace.");
  bind_varargs("project_triage", py_project_triage, "Rank functions by obfuscation score.");
  bind_varargs("project_disasm", py_project_disasm, "Disassemble instructions at VA.");
  bind_varargs("project_show_disassembly", py_project_show_disassembly, "Show formatted disassembly.");
  bind_varargs("project_build_cfg", py_project_build_cfg, "Build CFG for function.");
  bind_varargs("project_base_overlay", py_project_base_overlay, "Clone base OverlayMap.");
  bind_varargs("project_lift_function", py_project_lift_function, "Lift function to LLVM IR.");
  bind_varargs("project_patch_binary", py_project_patch_binary,
               "Compile COFF objects, inject .karyo section, and patch PE binary.");
  bind_varargs("project_resolve_indirect_jumps", py_project_resolve_indirect_jumps,
               "Interleaved Z3 + LLVM indirect jump CFG recovery.");
  bind_varargs("project_emulate_function", py_project_emulate_function,
               "Run Unicorn concrete micro-emulation on function.");
  bind_varargs("project_differential_test_patched", py_project_differential_test_patched,
               "Run Unicorn differential execution comparing original vs patched PE.");
  bind_varargs("project_verify_by_emulation", py_project_verify_by_emulation,
               "Run relocated-PE Unicorn equivalence verification across custom InputCases.");

  bind_noargs("overlay_create", py_overlay_create, "Create empty OverlayMap.");
  bind_varargs("overlay_clone", py_overlay_clone, "Clone OverlayMap.");
  bind_varargs("overlay_add_region", py_overlay_add_region, "Add memory region to OverlayMap.");
  bind_varargs("overlay_mark_const", py_overlay_mark_const, "Mark existing VA range constant.");
  bind_varargs("overlay_mark_mutable", py_overlay_mark_mutable, "Mark existing VA range mutable.");
  bind_varargs("overlay_mark_volatile", py_overlay_mark_volatile, "Mark existing VA range volatile.");
  bind_varargs("overlay_read", py_overlay_read, "Read bytes from OverlayMap.");
  bind_varargs("overlay_read_const_uint", py_overlay_read_const_uint, "Read constant integer from OverlayMap.");
  bind_varargs("overlay_is_constant", py_overlay_is_constant, "Check if range is constant.");
  bind_varargs("overlay_find_bytes", py_overlay_find_bytes, "Scan overlay for byte pattern.");
  bind_varargs("overlay_find_pattern", py_overlay_find_pattern, "Scan overlay for wildcard hex pattern.");

  bind_varargs("module_ir_string", py_module_ir_string, "Get LLVM IR text.");
  bind_varargs("module_bitcode", py_module_bitcode, "Serialize LLVM module to bitcode.");
  bind_varargs("module_from_bitcode", py_module_from_bitcode, "Restore LLVM module from bitcode.");
  bind_varargs("module_from_ir", py_module_from_ir, "Parse LLVM module from textual IR.");
  bind_varargs("module_from_ir_like", py_module_from_ir_like,
               "Parse textual IR preserving arch, entry_va, and image_bounds from an existing module.");
  bind_varargs("module_image_bounds", py_module_image_bounds, "Return (image_base, image_end) of LLVM module.");
  bind_varargs("module_external_call_targets", py_module_external_call_targets,
               "Return sorted unique target VAs called by module functions.");
  bind_varargs("module_metrics", py_module_metrics, "Get IR complexity metrics.");
  bind_varargs("module_inspect_blocks", py_module_inspect_blocks,
               "Structured read-only view of basic blocks, instructions, operands, and !karyo.va.");
  bind_varargs("module_fold_load_const", py_module_fold_load_const,
               "Fold an integer LoadInst to a ConstantInt and erase it.");
  bind_varargs("module_fold_table_load", py_module_fold_table_load,
               "Fold an indexed addrspace(1) table load into a constant addrspace(0) lookup table.");
  bind_varargs("module_replace_uses_with_const", py_module_replace_uses_with_const,
               "Replace all uses of an integer instruction with a ConstantInt.");
  bind_varargs("module_erase_if_dead", py_module_erase_if_dead,
               "Erase a non-terminator instruction if it has no remaining uses.");
  bind_varargs("module_replace_indirect_br", py_module_replace_indirect_br,
               "Replace an indirectbr or @karyo.jump_indirect with a SwitchInst.");
  bind_varargs("module_redirect_branch", py_module_redirect_branch,
               "Redirect terminator successor edges old_succ -> new_succ safely.");
  bind_varargs("module_eval_boolean_cone", py_module_eval_boolean_cone,
               "Evaluate bounded {0, 1} boolean-domain cone over an IR instruction.");
  bind_varargs("module_dominates", py_module_dominates, "Return True if basic block bb_a dominates basic block bb_b.");
  bind_varargs("module_fold_icmp", py_module_fold_icmp, "Fold an icmp instruction to a constant boolean and erase it.");
  bind_varargs("module_apply_transaction", py_module_apply_transaction,
               "Apply a batch of IR mutation ops atomically with one verify.");
  bind_varargs("module_replace_symbol_addr", py_module_replace_symbol_addr,
               "Replace uses of an integer instruction with ptrtoint @<symbol_name>.");
  bind_varargs("module_fold_branch", py_module_fold_branch,
               "Fold a conditional branch to an unconditional branch with PHI cleanup.");
  bind_varargs("module_prune_switch_default", py_module_prune_switch_default,
               "Redirect a switch default edge to a case block while preserving PHI multiplicity.");
  bind_varargs("module_prune_covered_switches", py_module_prune_covered_switches,
               "Prune unreachable switch default edges whose boolean-domain cone is covered by cases.");
  bind_varargs("module_canonicalize_constant_calls", py_module_canonicalize_constant_calls,
               "Rewrite constant-folded inttoptr calls into named @sub_<va> calls and !karyo.extern_syms.");
  bind_varargs("module_split_overlapping_allocas", py_module_split_overlapping_allocas,
               "Split overlapping i128/<2 x i64> loads and stores on non-escaping stack allocas into i64 pairs.");
  bind_varargs("module_fold_overlay", py_module_fold_overlay, "Fold constant OverlayMap loads.");
  bind_varargs("module_promote_stack", py_module_promote_stack,
               "Promote RSP/ESP stack memory accesses to addrspace(0) allocas.");
  bind_varargs("module_cleanup_partial_regs", py_module_cleanup_partial_regs,
               "Simplify redundant partial-register bitmasks.");
  bind_varargs("module_find_dispatchers", py_module_find_dispatchers,
               "Find control-flow-flattening dispatchers in module.");
  bind_varargs("module_specialize_paths", py_module_specialize_paths,
               "Specialize execution paths across flattened dispatchers.");
  bind_varargs("module_simplify_mba", py_module_simplify_mba, "Simplify linear Mixed Boolean-Arithmetic identities.");
  bind_varargs("module_propagate_branch_conditions", py_module_propagate_branch_conditions,
               "Lower switches on select trees and propagate dominating branch conditions.");
  bind_varargs("module_propagate_finite_sets", py_module_propagate_finite_sets,
               "Run bounded finite-set multi-constant lattice propagation.");
  bind_varargs("module_simplify_mba_cobra", py_module_simplify_mba_cobra,
               "Simplify linear, semilinear, polynomial, and mixed MBAs via Trail of Bits CoBRA.");
  bind_varargs("cobra_simplify_expr", py_cobra_simplify_expr,
               "Simplify a standalone MBA expression string via Trail of Bits CoBRA + Z3.");
  bind_varargs("module_fold_opaque_predicates", py_module_fold_opaque_predicates,
               "Fold provably constant conditional branches via Z3.");
  bind_varargs("module_enumerate_indirect_targets", py_module_enumerate_indirect_targets,
               "Enumerate indirect jump targets via Z3.");
  bind_varargs("module_resolve_indirect_branches", py_module_resolve_indirect_branches,
               "Convert resolved in-module indirect jumps into LLVM SwitchInst.");
  bind_varargs("module_promote_memory_arena", py_module_promote_memory_arena, "Promote memory arena to alloca.");
  bind_varargs("module_cleanup_split_phis", py_module_cleanup_split_phis, "Cleanup split PHIs.");
  bind_varargs("module_localize_stack_frame", py_module_localize_stack_frame,
               "Localize surviving synthetic stack addresses onto local addrspace(0) frame alloca.");
  bind_varargs("state_view_read_reg", py_state_view_read_reg, "Read register from StateView.");
  bind_varargs("state_view_read_mem", py_state_view_read_mem, "Read memory from StateView.");
  bind_varargs("state_view_pc", py_state_view_pc, "Read current PC from StateView.");
  bind_varargs("project_explore_concolic", py_project_explore_concolic, "Run concolic exploration.");
  bind_varargs("project_resume_concolic", py_project_resume_concolic, "Resume live concolic exploration.");
  bind_varargs("project_explore_concolic_batch", py_project_explore_concolic_batch,
               "Run shared-cache batch concolic exploration.");
  bind_varargs("z3_verify_equiv", py_z3_verify_equiv,
               "Fuzz-then-prove semantic equivalence between two LiftedModules.");
  bind_varargs("module_run_passes", py_module_run_passes, "Run LLVM / Karyo pass pipeline.");
  bind_varargs("module_verify", py_module_verify, "Verify LLVM module.");
  bind_varargs("module_emit_coff", py_module_emit_coff, "Emit Windows COFF .obj bytes.");
  bind_varargs("module_extern_symbols", py_module_extern_symbols,
               "Get custom external symbol -> VA map from !karyo.extern_syms.");

  bind_varargs("ws_current_branch", py_ws_current_branch, "Get current branch.");
  bind_varargs("ws_head_commit", py_ws_head_commit, "Get HEAD commit ID.");
  bind_varargs("ws_branches", py_ws_branches, "List branches.");
  bind_varargs("ws_history", py_ws_history, "Get commit history.");
  bind_varargs("ws_begin_experiment", py_ws_begin_experiment, "Begin experiment branch.");
  bind_varargs("ws_commit_experiment", py_ws_commit_experiment, "Commit experiment.");
  bind_varargs("ws_rollback_experiment", py_ws_rollback_experiment, "Rollback experiment.");
  bind_varargs("ws_checkout", py_ws_checkout, "Checkout ref.");
  bind_varargs("ws_save_ir", py_ws_save_ir, "Stage function IR in workspace.");
  bind_varargs("ws_load_ir", py_ws_load_ir, "Load function IR from workspace.");
  bind_varargs("ws_save_overlay", py_ws_save_overlay, "Stage function overlay.");
  bind_varargs("ws_load_overlay", py_ws_load_overlay, "Load function overlay.");
  bind_varargs("ws_diff_function", py_ws_diff_function, "Diff function metrics across refs.");
}
