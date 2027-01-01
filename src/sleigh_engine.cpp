#include <karyo/pcode_normalize.hpp>
#include <karyo/sleigh_engine.hpp>
#include <karyo/x86_reg_layout.hpp>

#include "loadimage.hh"
#include "opcodes.hh"
#include "sleigh.hh"
#include "xml.hh"

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef LoadImage
#undef LoadImage
#endif
#endif

namespace karyo {

namespace {

class OverlayLoadImage final : public ghidra::LoadImage {
 public:
  OverlayLoadImage() : ghidra::LoadImage("karyo_overlay") {}

  void set_context(const OverlayMap* mem, VA target_va) {
    mem_ = mem;
    target_va_ = target_va;
  }

  void clear_context() {
    mem_ = nullptr;
    target_va_ = 0;
  }

  void loadFill(ghidra::uint1* ptr, ghidra::int4 size, const ghidra::Address& addr) override {
    if (!mem_) {
      throw ghidra::LowlevelError("No overlay attached to SLEIGH loader");
    }
    if (size <= 0) return;
    VA base = addr.getOffset();
    if (base == target_va_ && !mem_->read_byte(base)) {
      throw ghidra::LowlevelError("Unmapped instruction address");
    }
    std::memset(ptr, 0, static_cast<size_t>(size));
    for (ghidra::int4 i = 0; i < size; ++i) {
      auto b = mem_->read_byte(base + static_cast<VA>(i));
      if (b) {
        ptr[i] = *b;
      }
    }
  }

  std::string getArchType() const override { return "x86"; }
  void adjustVma(long /*adjust*/) override {}

 private:
  const OverlayMap* mem_ = nullptr;
  VA target_va_ = 0;
};

VarnodeSpace classify_space(const ghidra::AddrSpace* spc) {
  if (!spc) return VarnodeSpace::Other;
  switch (spc->getType()) {
    case ghidra::IPTR_CONSTANT:
      return VarnodeSpace::Const;
    case ghidra::IPTR_INTERNAL:
      return VarnodeSpace::Unique;
    case ghidra::IPTR_PROCESSOR: {
      const std::string& nm = spc->getName();
      if (nm == "register") return VarnodeSpace::Register;
      if (nm == "ram") return VarnodeSpace::Ram;
      return VarnodeSpace::Other;
    }
    default:
      return VarnodeSpace::Other;
  }
}

class KaryoPcodeEmit final : public ghidra::PcodeEmit {
 public:
  KaryoPcodeEmit(const ghidra::Sleigh& sleigh, std::vector<PCodeOp>& out) : sleigh_(sleigh), out_(out) {}

  void dump(const ghidra::Address& /*addr*/, ghidra::OpCode opc, ghidra::VarnodeData* outvar, ghidra::VarnodeData* vars,
            ghidra::int4 isize) override {
    PCodeOp op;
    op.opcode = static_cast<uint32_t>(opc);
    if (outvar) {
      op.output = convert_varnode(*outvar);
    }
    op.inputs.reserve(static_cast<size_t>(isize));
    for (ghidra::int4 i = 0; i < isize; ++i) {
      op.inputs.push_back(convert_varnode(vars[i]));
    }
    out_.push_back(std::move(op));
  }

 private:
  PCodeVarnode convert_varnode(const ghidra::VarnodeData& vn) const {
    PCodeVarnode out;
    out.space = classify_space(vn.space);
    out.offset = vn.offset;
    out.size = vn.size;
    if (out.space == VarnodeSpace::Register) {
      out.reg_name = sleigh_.getRegisterName(vn.space, vn.offset, static_cast<ghidra::int4>(vn.size));
    }
    return out;
  }

  const ghidra::Sleigh& sleigh_;
  std::vector<PCodeOp>& out_;
};

}  // namespace

struct SleighEngine::Impl {
  OverlayLoadImage loader;
  ghidra::ContextInternal context_db;
  ghidra::DocumentStorage doc_storage;
  std::unique_ptr<ghidra::Sleigh> sleigh;
  std::vector<std::string> userops;
  uint32_t lock_userop_idx = UINT32_MAX;
  uint32_t unlock_userop_idx = UINT32_MAX;
};

SleighEngine::SleighEngine(Arch arch, const std::string& spec_dir) : arch_(arch), impl_(std::make_unique<Impl>()) {
  const std::string sla_name = (arch == Arch::X86_64) ? "x86-64.sla" : "x86.sla";
  std::filesystem::path sla_path;

  // 1. Environment override `KARYO_SLEIGH_SPEC_DIR` (enables relocatable wheels / custom installs)
  if (const char* env_dir = std::getenv("KARYO_SLEIGH_SPEC_DIR"); env_dir && env_dir[0] != '\0') {
    std::filesystem::path cand = std::filesystem::path(env_dir) / sla_name;
    if (std::filesystem::exists(cand)) {
      sla_path = cand;
    }
  }
  // 2. Caller-provided / compiled-in spec_dir
  if (sla_path.empty() && !spec_dir.empty()) {
    std::filesystem::path cand = std::filesystem::path(spec_dir) / sla_name;
    if (std::filesystem::exists(cand)) {
      sla_path = cand;
    }
  }
  // 3. Relative to the loaded native library / executable (`sleigh_specs/` or `../sleigh_specs/`)
#if defined(__linux__) || defined(__APPLE__)
  if (sla_path.empty()) {
    static const int kModuleAnchor = 0;
    Dl_info dli{};
    if (dladdr(&kModuleAnchor, &dli) != 0 && dli.dli_fname) {
      std::filesystem::path lib_dir = std::filesystem::path(dli.dli_fname).parent_path();
      for (const auto& rel : {std::filesystem::path("sleigh_specs"), std::filesystem::path("../sleigh_specs"),
                              std::filesystem::path("karyo/sleigh_specs")}) {
        std::filesystem::path cand = lib_dir / rel / sla_name;
        if (std::filesystem::exists(cand)) {
          sla_path = cand;
          break;
        }
      }
    }
  }
#elif defined(_WIN32)
  if (sla_path.empty()) {
    static const int kModuleAnchor = 0;
    HMODULE mod = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&kModuleAnchor), &mod) &&
        mod) {
      std::wstring buf(MAX_PATH, L'\0');
      constexpr size_t kMaxPathChars = 32768;
      for (;;) {
        DWORD n = GetModuleFileNameW(mod, buf.data(), static_cast<DWORD>(buf.size()));
        if (n == 0) {
          buf.clear();
          break;
        }
        if (n < buf.size()) {
          buf.resize(n);
          break;
        }
        if (buf.size() >= kMaxPathChars) {
          buf.clear();
          break;
        }
        buf.resize(std::min(buf.size() * 2, kMaxPathChars));
      }
      if (!buf.empty()) {
        std::filesystem::path lib_dir = std::filesystem::path(buf).parent_path();
        for (const auto& rel : {std::filesystem::path("sleigh_specs"), std::filesystem::path("../sleigh_specs"),
                                std::filesystem::path("karyo/sleigh_specs")}) {
          std::filesystem::path cand = lib_dir / rel / sla_name;
          if (std::filesystem::exists(cand)) {
            sla_path = cand;
            break;
          }
        }
      }
    }
  }
#endif
  if (sla_path.empty()) {
    throw std::runtime_error("SLEIGH spec file not found: " + (std::filesystem::path(spec_dir) / sla_name).string());
  }

  impl_->sleigh = std::make_unique<ghidra::Sleigh>(&impl_->loader, &impl_->context_db);

  std::string xml = "<sleigh>" + sla_path.string() + "</sleigh>";
  std::istringstream ss(xml);
  ghidra::Document* doc = impl_->doc_storage.parseDocument(ss);
  impl_->doc_storage.registerTag(doc->getRoot());

  impl_->sleigh->initialize(impl_->doc_storage);

  // Apply standard Ghidra x86 / x86-64 pspec context defaults
  if (arch == Arch::X86_64) {
    impl_->context_db.setVariableDefault("addrsize", 2);
    impl_->context_db.setVariableDefault("opsize", 1);
    impl_->context_db.setVariableDefault("rexprefix", 0);
    impl_->context_db.setVariableDefault("longMode", 1);
  } else {
    impl_->context_db.setVariableDefault("addrsize", 1);
    impl_->context_db.setVariableDefault("opsize", 1);
  }

  impl_->sleigh->getUserOpNames(impl_->userops);
  for (uint32_t i = 0; i < impl_->userops.size(); ++i) {
    if (impl_->userops[i] == "LOCK") impl_->lock_userop_idx = i;
    else if (impl_->userops[i] == "UNLOCK") impl_->unlock_userop_idx = i;
  }
}

SleighEngine::~SleighEngine() = default;

PCodeInsn SleighEngine::lift_insn(const OverlayMap& mem, VA va) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto hex_va = [](VA a) {
    std::ostringstream oss;
    oss << "0x" << std::hex << a;
    return oss.str();
  };
  if (!mem.is_mapped(va, 1)) {
    throw std::runtime_error("SLEIGH cannot lift unmapped VA " + hex_va(va));
  }

  struct OverlayGuard {
    OverlayLoadImage& loader;
    explicit OverlayGuard(OverlayLoadImage& l, const OverlayMap* m, VA target) : loader(l) {
      loader.set_context(m, target);
    }
    ~OverlayGuard() { loader.clear_context(); }
  } overlay_guard(impl_->loader, &mem, va);
  impl_->sleigh->fastReset();

  PCodeInsn insn;
  insn.va = va;
  KaryoPcodeEmit emitter(*impl_->sleigh, insn.ops);

  ghidra::Address addr(impl_->sleigh->getDefaultCodeSpace(), va);
  try {
    ghidra::int4 len = impl_->sleigh->oneInstruction(emitter, addr);
    if (len <= 0 || !mem.is_mapped(va, static_cast<size_t>(len))) {
      throw std::runtime_error("SLEIGH instruction at " + hex_va(va) + " extends into unmapped memory");
    }
    insn.length = static_cast<uint32_t>(len);
  } catch (const ghidra::LowlevelError& e) {
    throw std::runtime_error("SLEIGH decode error at " + hex_va(va) + ": " + e.explain);
  }
  normalize_pcode_insn(insn, arch_, impl_->lock_userop_idx, impl_->unlock_userop_idx);
  return insn;
}

PCodeBlock SleighEngine::lift_block(const OverlayMap& mem, const BasicBlock& bb) {
  PCodeBlock block;
  block.start_va = bb.start_va;
  block.insns.reserve(bb.instructions.size());
  for (const auto& inst : bb.instructions) {
    block.insns.push_back(lift_insn(mem, inst.va));
  }
  return block;
}

std::string SleighEngine::register_name(uint64_t offset, uint32_t size) const {
  std::lock_guard<std::mutex> lock(mutex_);
  ghidra::AddrSpace* reg_space = impl_->sleigh->getSpaceByName("register");
  if (!reg_space) return "";
  return impl_->sleigh->getRegisterName(reg_space, offset, static_cast<ghidra::int4>(size));
}

std::optional<PCodeVarnode> SleighEngine::register_varnode(const std::string& name) const {
  std::lock_guard<std::mutex> lock(mutex_);
  try {
    const ghidra::VarnodeData& vn = impl_->sleigh->getRegister(name);
    PCodeVarnode out;
    out.space = VarnodeSpace::Register;
    out.offset = vn.offset;
    out.size = vn.size;
    out.reg_name = name;
    return out;
  } catch (const ghidra::LowlevelError&) {
    return std::nullopt;
  }
}

std::string SleighEngine::userop_name(uint32_t index) const {
  if (index < impl_->userops.size() && !impl_->userops[index].empty()) {
    return impl_->userops[index];
  }
  return "userop_" + std::to_string(index);
}

const char* SleighEngine::opcode_name(uint32_t opcode) {
  if (opcode >= static_cast<uint32_t>(ghidra::CPUI_MAX)) return "UNKNOWN";
  return ghidra::get_opname(static_cast<ghidra::OpCode>(opcode));
}

}  // namespace karyo
