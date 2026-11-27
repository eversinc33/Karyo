#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <karyo/cobra_mba.hpp>
#include <karyo/project.hpp>
#include <karyo/z3_engine.hpp>

#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr const char* kProjectCap = "karyo.Project";
constexpr const char* kOverlayCap = "karyo.OverlayMap";
constexpr const char* kModuleCap = "karyo.LiftedModule";

template <typename T>
void capsule_destructor(PyObject* cap) {
  auto* ptr = static_cast<std::shared_ptr<T>*>(PyCapsule_GetPointer(cap, PyCapsule_GetName(cap)));
  delete ptr;
}

template <typename T>
PyObject* wrap_shared(std::shared_ptr<T> ptr, const char* name) {
  auto* holder = new std::shared_ptr<T>(std::move(ptr));
  PyObject* cap = PyCapsule_New(holder, name, capsule_destructor<T>);
  if (!cap) delete holder;
  return cap;
}

template <typename T>
std::shared_ptr<T> unwrap_shared(PyObject* cap, const char* name) {
  auto* holder = static_cast<std::shared_ptr<T>*>(PyCapsule_GetPointer(cap, name));
  if (!holder) return nullptr;
  return *holder;
}

karyo::Arch parse_arch(const char* s) {
  std::string a(s ? s : "x86_64");
  if (a == "x86" || a == "x86_32" || a == "i386") return karyo::Arch::X86;
  return karyo::Arch::X86_64;
}

PyObject* metrics_to_dict(const karyo::IRMetrics& m) {
  return Py_BuildValue("{s:k,s:k,s:k,s:k,s:k,s:k,s:k}",
                       "block_count", static_cast<unsigned long>(m.block_count),
                       "insn_count", static_cast<unsigned long>(m.insn_count),
                       "alloca_count", static_cast<unsigned long>(m.alloca_count),
                       "load_count", static_cast<unsigned long>(m.load_count),
                       "store_count", static_cast<unsigned long>(m.store_count),
                       "intrinsic_count", static_cast<unsigned long>(m.intrinsic_count),
                       "indirect_br_count", static_cast<unsigned long>(m.indirect_br_count));
}

#define KARYO_PY_TRY try {
#define KARYO_PY_CATCH                                    \
  } catch (const std::exception& e) {                     \
    PyErr_SetString(PyExc_RuntimeError, e.what());        \
    return nullptr;                                       \
  }

// ---- Project ----

PyObject* py_project_create(PyObject*, PyObject* args) {
  const char* bin_path = nullptr;
  const char* ws_dir = nullptr;
  if (!PyArg_ParseTuple(args, "ss", &bin_path, &ws_dir)) return nullptr;
  KARYO_PY_TRY
    auto p = karyo::Project::create(bin_path, ws_dir);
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
  std::vector<uint8_t> code(static_cast<const uint8_t*>(buf.buf),
                            static_cast<const uint8_t*>(buf.buf) + buf.len);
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
    return Py_BuildValue("{s:s,s:K,s:K,s:s,s:s,s:s}",
                         "arch", karyo::arch_name(img.arch()),
                         "image_base", static_cast<unsigned long long>(img.image_base()),
                         "entry_point", static_cast<unsigned long long>(img.entry_point()),
                         "path", img.path().c_str(),
                         "sha256", img.sha256().c_str(),
                         "workspace_dir", proj->workspace().dir().c_str());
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
      PyObject* item = Py_BuildValue("{s:s,s:K,s:K,s:K,s:s}",
                                     "name", s.name.c_str(),
                                     "va", static_cast<unsigned long long>(s.va),
                                     "virtual_size", static_cast<unsigned long long>(s.virtual_size),
                                     "raw_size", static_cast<unsigned long long>(s.raw_size),
                                     "perm", perm.c_str());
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
      PyObject* item = Py_BuildValue("{s:s,s:s,s:H,s:K}",
                                     "dll", imp.dll.c_str(),
                                     "name", imp.name.c_str(),
                                     "ordinal", imp.ordinal,
                                     "iat_va", static_cast<unsigned long long>(imp.iat_va));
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
      PyObject* item = Py_BuildValue("{s:s,s:k,s:K}",
                                     "name", e.name.c_str(),
                                     "ordinal", static_cast<unsigned long>(e.ordinal),
                                     "va", static_cast<unsigned long long>(e.va));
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
      PyObject* item = Py_BuildValue("{s:K,s:s,s:K,s:s}",
                                     "va", static_cast<unsigned long long>(f.va),
                                     "name", f.name.c_str(),
                                     "size_hint", static_cast<unsigned long long>(f.size_hint),
                                     "source", f.source.c_str());
      PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
    }
    return list;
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
      PyObject* item = Py_BuildValue(
          "{s:K,s:s,s:k,s:k,s:k,s:k,s:k,s:k,s:d,s:d}",
          "va", static_cast<unsigned long long>(r.va),
          "name", r.name.c_str(),
          "block_count", static_cast<unsigned long>(r.block_count),
          "insn_count", static_cast<unsigned long>(r.insn_count),
          "edge_count", static_cast<unsigned long>(r.edge_count),
          "cyclomatic_complexity", static_cast<unsigned long>(r.cyclomatic_complexity),
          "indirect_branch_count", static_cast<unsigned long>(r.indirect_branch_count),
          "bitwise_op_count", static_cast<unsigned long>(r.bitwise_op_count),
          "bitwise_ratio", r.bitwise_ratio,
          "obfuscation_score", r.obfuscation_score);
      PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
    }
    return list;
  KARYO_PY_CATCH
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
      const auto& ii = insns[i];
      PyObject* item = Py_BuildValue("{s:K,s:B,s:s,s:s,s:O,s:O,s:O,s:O,s:O}",
                                     "va", static_cast<unsigned long long>(ii.va),
                                     "length", ii.length,
                                     "mnemonic", ii.mnemonic.c_str(),
                                     "text", ii.text.c_str(),
                                     "is_branch", ii.is_branch ? Py_True : Py_False,
                                     "is_conditional", ii.is_conditional ? Py_True : Py_False,
                                     "is_call", ii.is_call ? Py_True : Py_False,
                                     "is_ret", ii.is_ret ? Py_True : Py_False,
                                     "is_indirect", ii.is_indirect ? Py_True : Py_False);
      PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
    }
    return list;
  KARYO_PY_CATCH
}

bool parse_extra_edges_dict(PyObject* extra_dict,
                            std::unordered_map<karyo::VA, std::vector<karyo::VA>>& extra_edges) {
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
        PyList_SET_ITEM(succs, static_cast<Py_ssize_t>(s),
                        PyLong_FromUnsignedLongLong(bb.successors[s]));
      }
      PyObject* insns = PyList_New(static_cast<Py_ssize_t>(bb.instructions.size()));
      for (size_t j = 0; j < bb.instructions.size(); ++j) {
        const auto& ii = bb.instructions[j];
        PyObject* idict = Py_BuildValue(
            "{s:K,s:B,s:s,s:s,s:O,s:O,s:O,s:O,s:O}",
            "va", static_cast<unsigned long long>(ii.va),
            "length", ii.length,
            "mnemonic", ii.mnemonic.c_str(),
            "text", ii.text.c_str(),
            "is_branch", ii.is_branch ? Py_True : Py_False,
            "is_conditional", ii.is_conditional ? Py_True : Py_False,
            "is_call", ii.is_call ? Py_True : Py_False,
            "is_ret", ii.is_ret ? Py_True : Py_False,
            "is_indirect", ii.is_indirect ? Py_True : Py_False);
        PyList_SET_ITEM(insns, static_cast<Py_ssize_t>(j), idict);
      }
      PyObject* bdict = Py_BuildValue(
          "{s:K,s:K,s:N,s:N,s:O,s:O}",
          "start_va", static_cast<unsigned long long>(bb.start_va),
          "end_va", static_cast<unsigned long long>(bb.end_va),
          "instructions", insns,
          "successors", succs,
          "has_indirect_branch", bb.has_indirect_branch ? Py_True : Py_False,
          "is_return_block", bb.is_return_block ? Py_True : Py_False);
      PyList_SET_ITEM(blocks_list, bi++, bdict);
    }
    PyObject* unres = PyList_New(static_cast<Py_ssize_t>(cfg.unresolved_indirect_blocks.size()));
    for (size_t u = 0; u < cfg.unresolved_indirect_blocks.size(); ++u) {
      PyList_SET_ITEM(unres, static_cast<Py_ssize_t>(u),
                      PyLong_FromUnsignedLongLong(cfg.unresolved_indirect_blocks[u]));
    }
    return Py_BuildValue("{s:K,s:N,s:N}",
                         "entry_va", static_cast<unsigned long long>(cfg.entry_va),
                         "blocks", blocks_list,
                         "unresolved_indirect_blocks", unres);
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
  if (!PyArg_ParseTuple(args, "OK|OppppsOk", &cap, &va, &ov_cap, &elim_dead_flags, &promote_regs,
                        &fold_overlay, &raw_state_abi, &opt_pipeline, &extra_dict, &max_blocks)) {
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
  return wrap_shared(std::make_shared<karyo::OverlayMap>(), kOverlayCap);
}

PyObject* py_overlay_clone(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto ov = unwrap_shared<karyo::OverlayMap>(cap, kOverlayCap);
  if (!ov) return nullptr;
  return wrap_shared(std::make_shared<karyo::OverlayMap>(ov->clone()), kOverlayCap);
}

PyObject* py_overlay_add_region(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  Py_buffer buf{};
  int mut_int = 0;
  const char* label = "";
  if (!PyArg_ParseTuple(args, "OKy*|is", &cap, &va, &buf, &mut_int, &label)) return nullptr;
  auto ov = unwrap_shared<karyo::OverlayMap>(cap, kOverlayCap);
  std::vector<uint8_t> data(static_cast<const uint8_t*>(buf.buf),
                            static_cast<const uint8_t*>(buf.buf) + buf.len);
  PyBuffer_Release(&buf);
  if (!ov) return nullptr;
  ov->add_region(va, std::move(data), static_cast<karyo::MemoryMutability>(mut_int), label);
  Py_RETURN_NONE;
}

PyObject* py_overlay_mark_const(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  unsigned long size = 0;
  const char* label = "const_mark";
  if (!PyArg_ParseTuple(args, "OKk|s", &cap, &va, &size, &label)) return nullptr;
  auto ov = unwrap_shared<karyo::OverlayMap>(cap, kOverlayCap);
  if (!ov) return nullptr;
  bool ok = ov->mark_const_range(va, size, label);
  return PyBool_FromLong(ok ? 1 : 0);
}

PyObject* py_overlay_read(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  unsigned long size = 0;
  if (!PyArg_ParseTuple(args, "OKk", &cap, &va, &size)) return nullptr;
  auto ov = unwrap_shared<karyo::OverlayMap>(cap, kOverlayCap);
  if (!ov) return nullptr;
  auto bytes = ov->read(va, size);
  if (!bytes) Py_RETURN_NONE;
  return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(bytes->data()),
                                   static_cast<Py_ssize_t>(bytes->size()));
}

PyObject* py_overlay_read_const_uint(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  unsigned long width = 0;
  if (!PyArg_ParseTuple(args, "OKk", &cap, &va, &width)) return nullptr;
  auto ov = unwrap_shared<karyo::OverlayMap>(cap, kOverlayCap);
  if (!ov) return nullptr;
  auto v = ov->read_const_uint(va, width);
  if (!v) Py_RETURN_NONE;
  return PyLong_FromUnsignedLongLong(*v);
}

PyObject* py_overlay_is_constant(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  unsigned long size = 1;
  if (!PyArg_ParseTuple(args, "OK|k", &cap, &va, &size)) return nullptr;
  auto ov = unwrap_shared<karyo::OverlayMap>(cap, kOverlayCap);
  if (!ov) return nullptr;
  return PyBool_FromLong(ov->is_constant(va, size) ? 1 : 0);
}

// ---- LiftedModule ----

PyObject* py_module_ir_string(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  std::string s = m->to_ir_string();
  return PyUnicode_FromStringAndSize(s.data(), static_cast<Py_ssize_t>(s.size()));
}

PyObject* py_module_bitcode(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  auto bc = m->to_bitcode();
  return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(bc.data()),
                                   static_cast<Py_ssize_t>(bc.size()));
}

PyObject* py_module_from_bitcode(PyObject*, PyObject* args) {
  Py_buffer buf{};
  const char* arch_s = "x86_64";
  unsigned long long entry_va = 0;
  if (!PyArg_ParseTuple(args, "y*|sK", &buf, &arch_s, &entry_va)) return nullptr;
  std::vector<uint8_t> bc(static_cast<const uint8_t*>(buf.buf),
                          static_cast<const uint8_t*>(buf.buf) + buf.len);
  PyBuffer_Release(&buf);
  KARYO_PY_TRY
    auto m = karyo::LiftedModule::from_bitcode(bc, parse_arch(arch_s), entry_va);
    return wrap_shared(std::shared_ptr<karyo::LiftedModule>(std::move(m)), kModuleCap);
  KARYO_PY_CATCH
}

PyObject* py_module_metrics(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  return metrics_to_dict(m->metrics());
}

PyObject* py_module_fold_overlay(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  PyObject* ov_cap = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &cap, &ov_cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  auto ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
  if (!m || !ov) return nullptr;
  KARYO_PY_TRY
    return PyLong_FromUnsignedLong(m->fold_overlay_constants(*ov));
  KARYO_PY_CATCH
}

PyObject* py_module_promote_stack(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
    return PyLong_FromUnsignedLong(m->promote_stack());
  KARYO_PY_CATCH
}

PyObject* py_module_cleanup_partial_regs(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
    return PyLong_FromUnsignedLong(m->cleanup_partial_regs());
  KARYO_PY_CATCH
}

PyObject* py_module_unflatten_cff(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
    return PyLong_FromUnsignedLong(m->unflatten_cff());
  KARYO_PY_CATCH
}

PyObject* py_module_simplify_mba(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
    return PyLong_FromUnsignedLong(m->simplify_mba());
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
        m->fold_opaque_predicates(ov.get(), static_cast<uint32_t>(timeout_ms)));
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
    auto sets = karyo::Z3Engine::enumerate_indirect_targets(
        *m, ov.get(), static_cast<uint32_t>(max_targets), static_cast<uint32_t>(timeout_ms));
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(sets.size()));
    for (size_t i = 0; i < sets.size(); ++i) {
      const auto& s = sets[i];
      PyObject* tlist = PyList_New(static_cast<Py_ssize_t>(s.targets.size()));
      for (size_t j = 0; j < s.targets.size(); ++j) {
        PyList_SET_ITEM(tlist, static_cast<Py_ssize_t>(j),
                        PyLong_FromUnsignedLongLong(s.targets[j]));
      }
      PyObject* item = Py_BuildValue(
          "{s:K,s:s,s:N,s:O}",
          "insn_va", static_cast<unsigned long long>(s.insn_va),
          "block_name", s.block_name.c_str(),
          "targets", tlist,
          "complete", s.complete ? Py_True : Py_False);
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
    return PyLong_FromUnsignedLong(m->resolve_indirect_branches(
        ov.get(), static_cast<uint32_t>(max_targets), static_cast<uint32_t>(timeout_ms)));
  KARYO_PY_CATCH
}

PyObject* py_module_promote_vm_context(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long ctx_va = 0;
  unsigned long ctx_sz = 256;
  if (!PyArg_ParseTuple(args, "OK|k", &cap, &ctx_va, &ctx_sz)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
    return PyLong_FromUnsignedLong(m->promote_vm_context(ctx_va, static_cast<uint32_t>(ctx_sz)));
  KARYO_PY_CATCH
}

PyObject* py_module_devirtualize_vm(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  PyObject* ov_cap = nullptr;
  unsigned long max_vstates = 128;
  if (!PyArg_ParseTuple(args, "OO|k", &cap, &ov_cap, &max_vstates)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  auto ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
  if (!m || !ov) return nullptr;
  KARYO_PY_TRY
    return PyLong_FromUnsignedLong(m->devirtualize_vm(*ov, static_cast<uint32_t>(max_vstates)));
  KARYO_PY_CATCH
}

PyObject* py_module_simplify_mba_cobra(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  int verify_z3 = 1;
  unsigned long max_vars = 16;
  unsigned long min_ast_size = 3;
  if (!PyArg_ParseTuple(args, "O|pkk", &cap, &verify_z3, &max_vars, &min_ast_size)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
    return PyLong_FromUnsignedLong(m->simplify_mba_cobra(verify_z3 != 0,
                                                         static_cast<uint32_t>(max_vars),
                                                         static_cast<uint32_t>(min_ast_size)));
  KARYO_PY_CATCH
}

PyObject* py_cobra_simplify_expr(PyObject*, PyObject* args) {
  const char* expr = nullptr;
  unsigned long bitwidth = 64;
  int verify_z3 = 1;
  unsigned long max_vars = 16;
  if (!PyArg_ParseTuple(args, "s|kpk", &expr, &bitwidth, &verify_z3, &max_vars)) return nullptr;
  KARYO_PY_TRY
    auto res = karyo::CoBRAEngine::simplify_expression(
        expr, static_cast<uint32_t>(bitwidth), verify_z3 != 0, static_cast<uint32_t>(max_vars));
    PyObject* vars_list = PyList_New(static_cast<Py_ssize_t>(res.variables.size()));
    for (size_t i = 0; i < res.variables.size(); ++i) {
      PyList_SET_ITEM(vars_list, static_cast<Py_ssize_t>(i),
                      PyUnicode_FromString(res.variables[i].c_str()));
    }
    PyObject* active_list = PyList_New(static_cast<Py_ssize_t>(res.active_variables.size()));
    for (size_t i = 0; i < res.active_variables.size(); ++i) {
      PyList_SET_ITEM(active_list, static_cast<Py_ssize_t>(i),
                      PyUnicode_FromString(res.active_variables[i].c_str()));
    }
    return Py_BuildValue(
        "{s:O,s:O,s:O,s:s,s:s,s:s,s:k,s:N,s:N,s:s}",
        "simplified", res.simplified ? Py_True : Py_False,
        "verified", res.verified ? Py_True : Py_False,
        "z3_proven", res.z3_proven ? Py_True : Py_False,
        "input_expr", res.input_expr.c_str(),
        "output_expr", res.output_expr.c_str(),
        "semantic_class", res.semantic_class.c_str(),
        "bitwidth", static_cast<unsigned long>(res.bitwidth),
        "variables", vars_list,
        "active_variables", active_list,
        "reason", res.reason.c_str());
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
  if (!PyArg_ParseTuple(args, "OK|OOOkOpOp", &cap, &va, &ov_cap, &regs_obj, &stop_va_obj,
                        &max_insns, &snaps_obj, &record_trace, &stack_args_obj, &stub_iat)) {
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
  if (!parse_reg_dict(regs_obj, opts.initial_regs)) return nullptr;
  if (!parse_snap_ranges(snaps_obj, opts.snapshot_ranges)) return nullptr;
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

  KARYO_PY_TRY
    auto res = proj->emulate_function(va, ov.get(), opts);

    PyObject* fregs = PyDict_New();
    for (const auto& [k, v] : res.final_regs) {
      PyObject* pv = PyLong_FromUnsignedLongLong(v);
      PyDict_SetItemString(fregs, k.c_str(), pv);
      Py_DECREF(pv);
    }

    PyObject* pcs = PyList_New(static_cast<Py_ssize_t>(res.executed_pcs.size()));
    for (size_t i = 0; i < res.executed_pcs.size(); ++i) {
      PyList_SET_ITEM(pcs, static_cast<Py_ssize_t>(i),
                      PyLong_FromUnsignedLongLong(res.executed_pcs[i]));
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
      PyObject* b = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(sbytes.data()),
                                              static_cast<Py_ssize_t>(sbytes.size()));
      PyDict_SetItem(snaps, k, b);
      Py_DECREF(k);
      Py_DECREF(b);
    }

    return Py_BuildValue(
        "{s:O,s:K,s:K,s:N,s:N,s:N,s:N,s:s}",
        "halted_cleanly", res.halted_cleanly ? Py_True : Py_False,
        "insns_executed", static_cast<unsigned long long>(res.insns_executed),
        "final_pc", static_cast<unsigned long long>(res.final_pc),
        "final_regs", fregs,
        "executed_pcs", pcs,
        "observed_indirect_edges", edges,
        "snapshots", snaps,
        "error", res.error.c_str());
  KARYO_PY_CATCH
}

PyObject* py_project_devirtualize_function(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  PyObject* ov_cap = Py_None;
  PyObject* vm_ctx_va_obj = Py_None;
  unsigned long vm_ctx_sz = 256;
  PyObject* snaps_obj = Py_None;
  PyObject* unpack_stop_obj = Py_None;
  PyObject* seed_regs_obj = Py_None;
  unsigned long max_vstates = 128;
  int raw_state_abi = 0;
  if (!PyArg_ParseTuple(args, "OK|OOkOOOki", &cap, &va, &ov_cap, &vm_ctx_va_obj, &vm_ctx_sz,
                        &snaps_obj, &unpack_stop_obj, &seed_regs_obj, &max_vstates,
                        &raw_state_abi)) {
    return nullptr;
  }
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  std::shared_ptr<karyo::OverlayMap> ov;
  if (ov_cap != Py_None) {
    ov = unwrap_shared<karyo::OverlayMap>(ov_cap, kOverlayCap);
    if (!ov) return nullptr;
  }

  karyo::DevirtOptions dopts;
  dopts.vm_context_size = static_cast<uint32_t>(vm_ctx_sz);
  dopts.max_vstates = static_cast<uint32_t>(max_vstates);
  dopts.raw_state_abi = raw_state_abi != 0;
  if (vm_ctx_va_obj != Py_None) {
    dopts.vm_context_va = PyLong_AsUnsignedLongLong(vm_ctx_va_obj);
    if (PyErr_Occurred()) return nullptr;
  }
  if (unpack_stop_obj != Py_None) {
    dopts.unpack_stop_va = PyLong_AsUnsignedLongLong(unpack_stop_obj);
    if (PyErr_Occurred()) return nullptr;
  }
  if (!parse_snap_ranges(snaps_obj, dopts.snapshot_ranges)) return nullptr;
  if (!parse_reg_dict(seed_regs_obj, dopts.seed_regs)) return nullptr;

  KARYO_PY_TRY
    auto rep = proj->devirtualize_function(va, dopts, ov.get());

    PyObject* blocks_list = PyList_New(static_cast<Py_ssize_t>(rep.cfg.blocks.size()));
    Py_ssize_t bi = 0;
    for (const auto& [_, bb] : rep.cfg.blocks) {
      PyObject* succs = PyList_New(static_cast<Py_ssize_t>(bb.successors.size()));
      for (size_t s = 0; s < bb.successors.size(); ++s) {
        PyList_SET_ITEM(succs, static_cast<Py_ssize_t>(s),
                        PyLong_FromUnsignedLongLong(bb.successors[s]));
      }
      PyObject* insns = PyList_New(static_cast<Py_ssize_t>(bb.instructions.size()));
      for (size_t j = 0; j < bb.instructions.size(); ++j) {
        const auto& ii = bb.instructions[j];
        PyList_SET_ITEM(insns, static_cast<Py_ssize_t>(j),
                        Py_BuildValue("{s:K,s:B,s:s,s:s}", "va",
                                      static_cast<unsigned long long>(ii.va), "length", ii.length,
                                      "mnemonic", ii.mnemonic.c_str(), "text", ii.text.c_str()));
      }
      PyList_SET_ITEM(
          blocks_list, bi++,
          Py_BuildValue("{s:K,s:K,s:N,s:N,s:O,s:O}", "start_va",
                        static_cast<unsigned long long>(bb.start_va), "end_va",
                        static_cast<unsigned long long>(bb.end_va), "instructions", insns,
                        "successors", succs, "has_indirect_branch",
                        bb.has_indirect_branch ? Py_True : Py_False, "is_return_block",
                        bb.is_return_block ? Py_True : Py_False));
    }
    PyObject* unres = PyList_New(static_cast<Py_ssize_t>(rep.cfg.unresolved_indirect_blocks.size()));
    for (size_t u = 0; u < rep.cfg.unresolved_indirect_blocks.size(); ++u) {
      PyList_SET_ITEM(unres, static_cast<Py_ssize_t>(u),
                      PyLong_FromUnsignedLongLong(rep.cfg.unresolved_indirect_blocks[u]));
    }
    PyObject* cfg_dict = Py_BuildValue("{s:K,s:N,s:N}", "entry_va",
                                       static_cast<unsigned long long>(rep.cfg.entry_va),
                                       "blocks", blocks_list, "unresolved_indirect_blocks", unres);

    PyObject* out_ov_cap =
        wrap_shared(std::make_shared<karyo::OverlayMap>(std::move(rep.overlay)), kOverlayCap);
    PyObject* out_mod_cap =
        wrap_shared(std::shared_ptr<karyo::LiftedModule>(std::move(rep.module)), kModuleCap);

    return Py_BuildValue(
        "{s:N,s:N,s:N,s:k,s:k}",
        "cfg", cfg_dict,
        "overlay", out_ov_cap,
        "module", out_mod_cap,
        "vstates_specialized", static_cast<unsigned long>(rep.vstates_specialized),
        "indirect_sites_resolved", static_cast<unsigned long>(rep.indirect_sites_resolved));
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
    return Py_BuildValue(
        "{s:O,s:k,s:K,s:K,s:N,s:K,s:K,s:s}",
        "passed", r.passed ? Py_True : Py_False,
        "vectors_tested", static_cast<unsigned long>(r.vectors_tested),
        "total_insns_a", static_cast<unsigned long long>(r.total_insns_a),
        "total_insns_b", static_cast<unsigned long long>(r.total_insns_b),
        "failing_input", fin,
        "expected_ret", static_cast<unsigned long long>(r.expected_ret),
        "actual_ret", static_cast<unsigned long long>(r.actual_ret),
        "reason", r.reason.c_str());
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
  unsigned long max_insns = 100000;
  if (!PyArg_ParseTuple(args, "OK|OOsiiK", &cap, &va, &cases_obj, &cand_mod_obj, &patched_path,
                        &use_raw_shim, &stub_iat, &max_insns)) {
    return nullptr;
  }
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;

  std::shared_ptr<karyo::LiftedModule> cand_mod;
  if (cand_mod_obj != Py_None) {
    cand_mod = unwrap_shared<karyo::LiftedModule>(cand_mod_obj, kModuleCap);
    if (!cand_mod) return nullptr;
  }

  std::vector<karyo::EmulationInputCase> cases;
  if (cases_obj != Py_None) {
    PyObject* iter = PyObject_GetIter(cases_obj);
    if (!iter) return nullptr;
    PyObject* item = nullptr;
    while ((item = PyIter_Next(iter)) != nullptr) {
      if (!PyDict_Check(item)) {
        Py_DECREF(item);
        Py_DECREF(iter);
        PyErr_SetString(PyExc_TypeError, "Each input case must be a dict");
        return nullptr;
      }
      karyo::EmulationInputCase ic;
      if (PyObject* a_seq = PyDict_GetItemString(item, "args"); a_seq && a_seq != Py_None) {
        PyObject* a_it = PyObject_GetIter(a_seq);
        if (!a_it) { Py_DECREF(item); Py_DECREF(iter); return nullptr; }
        PyObject* av = nullptr;
        while ((av = PyIter_Next(a_it)) != nullptr) {
          karyo::EmulationArg ea;
          if (PyBytes_Check(av)) {
            ea.is_buffer = true;
            char* bptr = nullptr;
            Py_ssize_t blen = 0;
            PyBytes_AsStringAndSize(av, &bptr, &blen);
            ea.buffer.assign(reinterpret_cast<const uint8_t*>(bptr),
                             reinterpret_cast<const uint8_t*>(bptr) + blen);
          } else if (PyByteArray_Check(av)) {
            ea.is_buffer = true;
            const char* bptr = PyByteArray_AsString(av);
            Py_ssize_t blen = PyByteArray_Size(av);
            ea.buffer.assign(reinterpret_cast<const uint8_t*>(bptr),
                             reinterpret_cast<const uint8_t*>(bptr) + blen);
          } else {
            ea.is_buffer = false;
            ea.scalar = PyLong_AsUnsignedLongLongMask(av);
          }
          Py_DECREF(av);
          if (PyErr_Occurred()) { Py_DECREF(a_it); Py_DECREF(item); Py_DECREF(iter); return nullptr; }
          ic.args.push_back(std::move(ea));
        }
        Py_DECREF(a_it);
      }

      if (PyObject* r_d = PyDict_GetItemString(item, "regs")) {
        if (!parse_reg_dict(r_d, ic.regs)) { Py_DECREF(item); Py_DECREF(iter); return nullptr; }
      }

      if (PyObject* sa_seq = PyDict_GetItemString(item, "stack_args"); sa_seq && sa_seq != Py_None) {
        PyObject* sa_it = PyObject_GetIter(sa_seq);
        if (!sa_it) { Py_DECREF(item); Py_DECREF(iter); return nullptr; }
        PyObject* sv = nullptr;
        while ((sv = PyIter_Next(sa_it)) != nullptr) {
          ic.stack_args.push_back(PyLong_AsUnsignedLongLongMask(sv));
          Py_DECREF(sv);
        }
        Py_DECREF(sa_it);
        if (PyErr_Occurred()) { Py_DECREF(item); Py_DECREF(iter); return nullptr; }
      }

      if (PyObject* m_d = PyDict_GetItemString(item, "mem"); m_d && m_d != Py_None && PyDict_Check(m_d)) {
        PyObject *mk, *mv;
        Py_ssize_t mpos = 0;
        while (PyDict_Next(m_d, &mpos, &mk, &mv)) {
          karyo::VA mva = PyLong_AsUnsignedLongLong(mk);
          Py_buffer mbuf{};
          if (PyObject_GetBuffer(mv, &mbuf, PyBUF_SIMPLE) != 0) {
            Py_DECREF(item);
            Py_DECREF(iter);
            return nullptr;
          }
          ic.mem[mva].assign(static_cast<const uint8_t*>(mbuf.buf),
                             static_cast<const uint8_t*>(mbuf.buf) + mbuf.len);
          PyBuffer_Release(&mbuf);
        }
      }

      if (PyObject* cm_seq = PyDict_GetItemString(item, "compare_mem")) {
        if (!parse_snap_ranges(cm_seq, ic.compare_mem)) {
          Py_DECREF(item);
          Py_DECREF(iter);
          return nullptr;
        }
      }

      cases.push_back(std::move(ic));
      Py_DECREF(item);
    }
    Py_DECREF(iter);
  }

  KARYO_PY_TRY
    auto r = proj->verify_by_emulation(va, cases, cand_mod.get(),
                                       patched_path ? patched_path : "",
                                       use_raw_shim != 0, stub_iat != 0, max_insns);
    PyObject* fin = PyDict_New();
    for (const auto& [k, v] : r.failing_input) {
      PyObject* pv = PyLong_FromUnsignedLongLong(v);
      PyDict_SetItemString(fin, k.c_str(), pv);
      Py_DECREF(pv);
    }
    return Py_BuildValue(
        "{s:O,s:k,s:K,s:K,s:N,s:K,s:K,s:s}",
        "passed", r.passed ? Py_True : Py_False,
        "vectors_tested", static_cast<unsigned long>(r.vectors_tested),
        "total_insns_a", static_cast<unsigned long long>(r.total_insns_a),
        "total_insns_b", static_cast<unsigned long long>(r.total_insns_b),
        "failing_input", fin,
        "expected_ret", static_cast<unsigned long long>(r.expected_ret),
        "actual_ret", static_cast<unsigned long long>(r.actual_ret),
        "reason", r.reason.c_str());
  KARYO_PY_CATCH
}

PyObject* py_z3_verify_equiv(PyObject*, PyObject* args) {
  PyObject* cap_a = nullptr;
  PyObject* cap_b = nullptr;
  PyObject* ov_cap = Py_None;
  unsigned long fuzz_rounds = 64;
  unsigned long timeout_ms = 5000;
  unsigned long max_loop_iters = 4;
  if (!PyArg_ParseTuple(args, "OO|Okkk", &cap_a, &cap_b, &ov_cap, &fuzz_rounds, &timeout_ms,
                        &max_loop_iters)) {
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
    return Py_BuildValue(
        "{s:s,s:O,s:O,s:N,s:s}",
        "status", karyo::equiv_status_name(res.status),
        "equivalent", res.equivalent ? Py_True : Py_False,
        "fuzz_passed", res.fuzz_passed ? Py_True : Py_False,
        "counterexample", ce_dict,
        "reason", res.reason.c_str());
  KARYO_PY_CATCH
}

PyObject* py_project_resolve_indirect_jumps(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long long va = 0;
  PyObject* ov_cap = Py_None;
  const char* opt_pipeline = "mem2reg,instcombine,dce";
  unsigned long max_iters = 4;
  unsigned long max_targets = 32;
  if (!PyArg_ParseTuple(args, "OK|Oskk", &cap, &va, &ov_cap, &opt_pipeline, &max_iters,
                        &max_targets)) {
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
        PyList_SET_ITEM(tlist, static_cast<Py_ssize_t>(i),
                        PyLong_FromUnsignedLongLong(targets[i]));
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
        PyList_SET_ITEM(succs, static_cast<Py_ssize_t>(s),
                        PyLong_FromUnsignedLongLong(bb.successors[s]));
      }
      PyObject* insns = PyList_New(static_cast<Py_ssize_t>(bb.instructions.size()));
      for (size_t j = 0; j < bb.instructions.size(); ++j) {
        const auto& ii = bb.instructions[j];
        PyList_SET_ITEM(insns, static_cast<Py_ssize_t>(j),
                        Py_BuildValue("{s:K,s:B,s:s,s:s}", "va",
                                      static_cast<unsigned long long>(ii.va), "length", ii.length,
                                      "mnemonic", ii.mnemonic.c_str(), "text", ii.text.c_str()));
      }
      PyList_SET_ITEM(
          blocks_list, bi++,
          Py_BuildValue("{s:K,s:K,s:N,s:N,s:O,s:O}", "start_va",
                        static_cast<unsigned long long>(bb.start_va), "end_va",
                        static_cast<unsigned long long>(bb.end_va), "instructions", insns,
                        "successors", succs, "has_indirect_branch",
                        bb.has_indirect_branch ? Py_True : Py_False, "is_return_block",
                        bb.is_return_block ? Py_True : Py_False));
    }
    PyObject* unres = PyList_New(static_cast<Py_ssize_t>(rep.cfg.unresolved_indirect_blocks.size()));
    for (size_t u = 0; u < rep.cfg.unresolved_indirect_blocks.size(); ++u) {
      PyList_SET_ITEM(unres, static_cast<Py_ssize_t>(u),
                      PyLong_FromUnsignedLongLong(rep.cfg.unresolved_indirect_blocks[u]));
    }
    PyObject* cfg_dict = Py_BuildValue("{s:K,s:N,s:N}", "entry_va",
                                       static_cast<unsigned long long>(rep.cfg.entry_va),
                                       "blocks", blocks_list, "unresolved_indirect_blocks", unres);

    PyObject* mod_cap =
        wrap_shared(std::shared_ptr<karyo::LiftedModule>(std::move(rep.module)), kModuleCap);

    return Py_BuildValue("{s:N,s:N,s:N,s:k}",
                         "cfg", cfg_dict,
                         "module", mod_cap,
                         "resolved_edges", edges_dict,
                         "iterations", static_cast<unsigned long>(rep.iterations));
  KARYO_PY_CATCH
}

PyObject* py_project_patch_binary(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  const char* out_path = nullptr;
  PyObject* vas_seq = nullptr;
  int raw_shim = 0;
  if (!PyArg_ParseTuple(args, "OsO|p", &cap, &out_path, &vas_seq, &raw_shim)) return nullptr;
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

  KARYO_PY_TRY
    auto rep = proj->patch_binary(out_path, vas, raw_shim != 0);
    PyObject* flist = PyList_New(static_cast<Py_ssize_t>(rep.functions.size()));
    for (size_t i = 0; i < rep.functions.size(); ++i) {
      const auto& f = rep.functions[i];
      PyObject* fdict = Py_BuildValue(
          "{s:K,s:K,s:K,s:k,s:k}",
          "original_va", static_cast<unsigned long long>(f.original_va),
          "injected_code_va", static_cast<unsigned long long>(f.injected_code_va),
          "detour_target_va", static_cast<unsigned long long>(f.detour_target_va),
          "code_size", static_cast<unsigned long>(f.code_size),
          "relocations_applied", static_cast<unsigned long>(f.relocations_applied));
      PyList_SET_ITEM(flist, static_cast<Py_ssize_t>(i), fdict);
    }
    return Py_BuildValue("{s:s,s:K,s:k,s:k,s:N}",
                         "output_path", rep.output_path.c_str(),
                         "karyo_section_va", static_cast<unsigned long long>(rep.karyo_section_va),
                         "karyo_section_size", static_cast<unsigned long>(rep.karyo_section_size),
                         "base_relocations_added", static_cast<unsigned long>(rep.base_relocations_added),
                         "functions", flist);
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
  std::string err;
  bool ok = m->verify(&err);
  return Py_BuildValue("(Os)", ok ? Py_True : Py_False, err.c_str());
}

PyObject* py_module_emit_coff(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto m = unwrap_shared<karyo::LiftedModule>(cap, kModuleCap);
  if (!m) return nullptr;
  KARYO_PY_TRY
    auto obj = m->emit_coff_object();
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(obj.data()),
                                     static_cast<Py_ssize_t>(obj.size()));
  KARYO_PY_CATCH
}

// ---- Workspace & Experiments ----

PyObject* py_ws_current_branch(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  return PyUnicode_FromString(proj->workspace().current_branch().c_str());
}

PyObject* py_ws_head_commit(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  return PyUnicode_FromString(proj->workspace().head_commit().c_str());
}

PyObject* py_ws_branches(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  if (!PyArg_ParseTuple(args, "O", &cap)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  auto br = proj->workspace().list_branches();
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(br.size()));
  for (size_t i = 0; i < br.size(); ++i) {
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), PyUnicode_FromString(br[i].c_str()));
  }
  return list;
}

PyObject* py_ws_history(PyObject*, PyObject* args) {
  PyObject* cap = nullptr;
  unsigned long limit = 50;
  if (!PyArg_ParseTuple(args, "O|k", &cap, &limit)) return nullptr;
  auto proj = unwrap_shared<karyo::Project>(cap, kProjectCap);
  if (!proj) return nullptr;
  auto hist = proj->workspace().history(limit);
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(hist.size()));
  for (size_t i = 0; i < hist.size(); ++i) {
    const auto& c = hist[i];
    PyObject* item = Py_BuildValue("{s:s,s:s,s:s,s:s,s:L,s:s}",
                                   "id", c.id.c_str(),
                                   "parent_id", c.parent_id.c_str(),
                                   "branch", c.branch.c_str(),
                                   "message", c.message.c_str(),
                                   "timestamp", static_cast<long long>(c.timestamp),
                                   "metrics_json", c.metrics_json.c_str());
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
  }
  return list;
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
    auto d = proj->workspace().diff_function(va, from_ref ? from_ref : "HEAD",
                                             to_ref ? to_ref : "");
    return Py_BuildValue("{s:s,s:s,s:K,s:i,s:i,s:i,s:d}",
                         "from_commit", d.from_commit.c_str(),
                         "to_commit", d.to_commit.c_str(),
                         "function_va", static_cast<unsigned long long>(d.function_va),
                         "blocks_delta", d.blocks_delta,
                         "insns_delta", d.insns_delta,
                         "indirect_br_delta", d.indirect_br_delta,
                         "insns_ratio", d.insns_ratio);
  KARYO_PY_CATCH
}

PyMethodDef kMethods[] = {
    {"project_create", py_project_create, METH_VARARGS, "Create Karyo project from PE binary."},
    {"project_open", py_project_open, METH_VARARGS, "Open existing Karyo workspace."},
    {"project_from_raw_code", py_project_from_raw_code, METH_VARARGS,
     "Create project from raw x86/x64 machine code."},
    {"project_info", py_project_info, METH_VARARGS, "Get project metadata."},
    {"project_sections", py_project_sections, METH_VARARGS, "List PE sections."},
    {"project_imports", py_project_imports, METH_VARARGS, "List PE imports."},
    {"project_exports", py_project_exports, METH_VARARGS, "List PE exports."},
    {"project_functions", py_project_functions, METH_VARARGS, "List discovered functions."},
    {"project_triage", py_project_triage, METH_VARARGS, "Rank functions by obfuscation score."},
    {"project_disasm", py_project_disasm, METH_VARARGS, "Disassemble instructions at VA."},
    {"project_build_cfg", py_project_build_cfg, METH_VARARGS, "Build CFG for function."},
    {"project_base_overlay", py_project_base_overlay, METH_VARARGS, "Clone base OverlayMap."},
    {"project_lift_function", py_project_lift_function, METH_VARARGS, "Lift function to LLVM IR."},
    {"project_patch_binary", py_project_patch_binary, METH_VARARGS,
     "Compile COFF objects, inject .karyo section, and patch PE binary."},
    {"project_resolve_indirect_jumps", py_project_resolve_indirect_jumps, METH_VARARGS,
     "Interleaved Z3 + LLVM indirect jump CFG recovery."},
    {"project_emulate_function", py_project_emulate_function, METH_VARARGS,
     "Run Unicorn concrete micro-emulation on function."},
    {"project_devirtualize_function", py_project_devirtualize_function, METH_VARARGS,
     "Devirtualize custom VM function using Unicorn + Z3 + VIP Futamura specialization."},
    {"project_differential_test_patched", py_project_differential_test_patched, METH_VARARGS,
     "Run Unicorn differential execution comparing original vs patched PE."},
    {"project_verify_by_emulation", py_project_verify_by_emulation, METH_VARARGS,
     "Run relocated-PE Unicorn equivalence verification across custom InputCases."},

    {"overlay_create", py_overlay_create, METH_NOARGS, "Create empty OverlayMap."},
    {"overlay_clone", py_overlay_clone, METH_VARARGS, "Clone OverlayMap."},
    {"overlay_add_region", py_overlay_add_region, METH_VARARGS, "Add memory region to OverlayMap."},
    {"overlay_mark_const", py_overlay_mark_const, METH_VARARGS, "Mark existing VA range constant."},
    {"overlay_read", py_overlay_read, METH_VARARGS, "Read bytes from OverlayMap."},
    {"overlay_read_const_uint", py_overlay_read_const_uint, METH_VARARGS,
     "Read constant integer from OverlayMap."},
    {"overlay_is_constant", py_overlay_is_constant, METH_VARARGS, "Check if range is constant."},

    {"module_ir_string", py_module_ir_string, METH_VARARGS, "Get LLVM IR text."},
    {"module_bitcode", py_module_bitcode, METH_VARARGS, "Serialize LLVM module to bitcode."},
    {"module_from_bitcode", py_module_from_bitcode, METH_VARARGS, "Restore LLVM module from bitcode."},
    {"module_metrics", py_module_metrics, METH_VARARGS, "Get IR complexity metrics."},
    {"module_fold_overlay", py_module_fold_overlay, METH_VARARGS, "Fold constant OverlayMap loads."},
    {"module_promote_stack", py_module_promote_stack, METH_VARARGS,
     "Promote RSP/ESP stack memory accesses to addrspace(0) allocas."},
    {"module_cleanup_partial_regs", py_module_cleanup_partial_regs, METH_VARARGS,
     "Simplify redundant partial-register bitmasks."},
    {"module_unflatten_cff", py_module_unflatten_cff, METH_VARARGS,
     "Unflatten control-flow-flattened dispatchers."},
    {"module_simplify_mba", py_module_simplify_mba, METH_VARARGS,
     "Simplify linear Mixed Boolean-Arithmetic identities."},
    {"module_simplify_mba_cobra", py_module_simplify_mba_cobra, METH_VARARGS,
     "Simplify linear, semilinear, polynomial, and mixed MBAs via Trail of Bits CoBRA."},
    {"cobra_simplify_expr", py_cobra_simplify_expr, METH_VARARGS,
     "Simplify a standalone MBA expression string via Trail of Bits CoBRA + Z3."},
    {"module_fold_opaque_predicates", py_module_fold_opaque_predicates, METH_VARARGS,
     "Fold provably constant conditional branches via Z3."},
    {"module_enumerate_indirect_targets", py_module_enumerate_indirect_targets, METH_VARARGS,
     "Enumerate indirect jump targets via Z3."},
    {"module_resolve_indirect_branches", py_module_resolve_indirect_branches, METH_VARARGS,
     "Convert resolved in-module indirect jumps into LLVM SwitchInst."},
    {"module_promote_vm_context", py_module_promote_vm_context, METH_VARARGS,
     "Promote target-memory VM context region into local SSA-promotable alloca."},
    {"module_devirtualize_vm", py_module_devirtualize_vm, METH_VARARGS,
     "Specialize/unroll bytecode VM dispatch loop over Constant OverlayMap."},
    {"z3_verify_equiv", py_z3_verify_equiv, METH_VARARGS,
     "Fuzz-then-prove semantic equivalence between two LiftedModules."},
    {"module_run_passes", py_module_run_passes, METH_VARARGS, "Run LLVM / Karyo pass pipeline."},
    {"module_verify", py_module_verify, METH_VARARGS, "Verify LLVM module."},
    {"module_emit_coff", py_module_emit_coff, METH_VARARGS, "Emit Windows COFF .obj bytes."},

    {"ws_current_branch", py_ws_current_branch, METH_VARARGS, "Get current branch."},
    {"ws_head_commit", py_ws_head_commit, METH_VARARGS, "Get HEAD commit ID."},
    {"ws_branches", py_ws_branches, METH_VARARGS, "List branches."},
    {"ws_history", py_ws_history, METH_VARARGS, "Get commit history."},
    {"ws_begin_experiment", py_ws_begin_experiment, METH_VARARGS, "Begin experiment branch."},
    {"ws_commit_experiment", py_ws_commit_experiment, METH_VARARGS, "Commit experiment."},
    {"ws_rollback_experiment", py_ws_rollback_experiment, METH_VARARGS, "Rollback experiment."},
    {"ws_checkout", py_ws_checkout, METH_VARARGS, "Checkout ref."},
    {"ws_save_ir", py_ws_save_ir, METH_VARARGS, "Stage function IR in workspace."},
    {"ws_load_ir", py_ws_load_ir, METH_VARARGS, "Load function IR from workspace."},
    {"ws_save_overlay", py_ws_save_overlay, METH_VARARGS, "Stage function overlay."},
    {"ws_load_overlay", py_ws_load_overlay, METH_VARARGS, "Load function overlay."},
    {"ws_diff_function", py_ws_diff_function, METH_VARARGS, "Diff function metrics across refs."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    "_karyo_native",
    "Karyo C++20 native reverse engineering & deobfuscation core",
    -1,
    kMethods,
};

}  // namespace

PyMODINIT_FUNC PyInit__karyo_native(void) { return PyModule_Create(&kModuleDef); }
