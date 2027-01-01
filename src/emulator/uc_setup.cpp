#include "uc_internal.hpp"

#include <karyo/win32_abi_db.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace karyo::emu_detail {

namespace {

bool is_known_reg_lower(Arch arch, const std::vector<RegMapEntry>& rtable, std::string_view low) {
  if (low == "eflags" || low == "rflags" || low == "fpcw" || low == "fptag" || low == "mxcsr" || low == "fs_base" ||
      low == "gs_base") {
    return true;
  }
  int xmm_idx = 0;
  bool xmm_hi = false;
  if (parse_xmm_reg_name(low, arch, xmm_idx, xmm_hi)) {
    return true;
  }
  for (const auto& re : rtable) {
    if (low == re.name) return true;
  }
  return false;
}

void fault_pc_sync_noop_cb(uc_engine* /*uc*/, int /*type*/, uint64_t /*address*/, int /*size*/, int64_t /*value*/,
                           void* /*user_data*/) {}

}  // namespace

std::string to_lower_str(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

bool has_reg_ci(const std::map<std::string, uint64_t>& regs, std::string_view needle) {
  for (const auto& [k, _] : regs) {
    if (detail::ascii_iequals(k, needle)) return true;
  }
  return false;
}

std::optional<uint64_t> lookup_reg_ci(const std::map<std::string, uint64_t>& regs, std::string_view needle) {
  for (const auto& [k, v] : regs) {
    if (detail::ascii_iequals(k, needle)) return v;
  }
  return std::nullopt;
}

bool parse_xmm_reg_name(std::string_view low, Arch arch, int& idx_out, bool& is_hi_out) {
  if (low.size() < 4 || !detail::ascii_iequals(low.substr(0, 3), "xmm")) {
    return false;
  }
  bool is_hi = (low.size() > 6 && detail::ascii_iequals(low.substr(low.size() - 3), "_hi"));
  std::string_view idx_sv = is_hi ? low.substr(3, low.size() - 6) : low.substr(3);
  if (idx_sv.empty() || idx_sv.size() > 2) {
    return false;
  }
  int idx = 0;
  for (char c : idx_sv) {
    if (c < '0' || c > '9') return false;
    idx = idx * 10 + (c - '0');
  }
  const int max_xmm = (arch == Arch::X86_64) ? 16 : 8;
  if (idx < 0 || idx >= max_xmm) {
    return false;
  }
  idx_out = idx;
  is_hi_out = is_hi;
  return true;
}

int uc_id_for_reg(Arch arch, std::string_view canonical_name) {
  if (arch == Arch::X86_64) {
    if (detail::ascii_iequals(canonical_name, "RAX")) return KARYO_UC_REG_RAX;
    if (detail::ascii_iequals(canonical_name, "RBX")) return KARYO_UC_REG_RBX;
    if (detail::ascii_iequals(canonical_name, "RCX")) return KARYO_UC_REG_RCX;
    if (detail::ascii_iequals(canonical_name, "RDX")) return KARYO_UC_REG_RDX;
    if (detail::ascii_iequals(canonical_name, "RSI")) return KARYO_UC_REG_RSI;
    if (detail::ascii_iequals(canonical_name, "RDI")) return KARYO_UC_REG_RDI;
    if (detail::ascii_iequals(canonical_name, "RBP")) return KARYO_UC_REG_RBP;
    if (detail::ascii_iequals(canonical_name, "RSP")) return KARYO_UC_REG_RSP;
    if (detail::ascii_iequals(canonical_name, "R8")) return KARYO_UC_REG_R8;
    if (detail::ascii_iequals(canonical_name, "R9")) return KARYO_UC_REG_R9;
    if (detail::ascii_iequals(canonical_name, "R10")) return KARYO_UC_REG_R10;
    if (detail::ascii_iequals(canonical_name, "R11")) return KARYO_UC_REG_R11;
    if (detail::ascii_iequals(canonical_name, "R12")) return KARYO_UC_REG_R12;
    if (detail::ascii_iequals(canonical_name, "R13")) return KARYO_UC_REG_R13;
    if (detail::ascii_iequals(canonical_name, "R14")) return KARYO_UC_REG_R14;
    if (detail::ascii_iequals(canonical_name, "R15")) return KARYO_UC_REG_R15;
    if (detail::ascii_iequals(canonical_name, "RIP")) return KARYO_UC_REG_RIP;
  } else {
    if (detail::ascii_iequals(canonical_name, "EAX")) return KARYO_UC_REG_EAX;
    if (detail::ascii_iequals(canonical_name, "EBX")) return KARYO_UC_REG_EBX;
    if (detail::ascii_iequals(canonical_name, "ECX")) return KARYO_UC_REG_ECX;
    if (detail::ascii_iequals(canonical_name, "EDX")) return KARYO_UC_REG_EDX;
    if (detail::ascii_iequals(canonical_name, "ESI")) return KARYO_UC_REG_ESI;
    if (detail::ascii_iequals(canonical_name, "EDI")) return KARYO_UC_REG_EDI;
    if (detail::ascii_iequals(canonical_name, "EBP")) return KARYO_UC_REG_EBP;
    if (detail::ascii_iequals(canonical_name, "ESP")) return KARYO_UC_REG_ESP;
    if (detail::ascii_iequals(canonical_name, "EIP")) return KARYO_UC_REG_EIP;
  }
  throw std::logic_error("Unknown canonical register name in emulator reg_table");
}

std::vector<RegMapEntry> build_reg_table(Arch arch) {
  std::vector<RegMapEntry> out;
  const auto gprs = state_gpr_order(arch);
  out.reserve(gprs.size() + 1);
  for (const char* rn : gprs) {
    out.push_back({to_lower_str(rn), uc_id_for_reg(arch, rn)});
  }
  const char* ip = ip_reg_name(arch);
  out.push_back({to_lower_str(ip), uc_id_for_reg(arch, ip)});
  return out;
}

std::map<std::string, uint64_t> read_all_gprs(uc_engine* uc, Arch arch, const std::vector<RegMapEntry>& rtable) {
  std::map<std::string, uint64_t> regs;
  for (const auto& re : rtable) {
    if (arch == Arch::X86_64) {
      uint64_t v64 = 0;
      uc_reg_read(uc, re.uc_id, &v64);
      regs[re.name] = v64;
    } else {
      uint32_t v32 = 0;
      uc_reg_read(uc, re.uc_id, &v32);
      regs[re.name] = v32;
    }
  }
  if (arch == Arch::X86_64) {
    uint64_t efl = 0;
    if (uc_reg_read(uc, KARYO_UC_REG_EFLAGS, &efl) == KARYO_UC_ERR_OK) {
      regs["eflags"] = efl;
    }
    uint64_t gs_b = 0;
    if (uc_reg_read(uc, KARYO_UC_REG_GS_BASE, &gs_b) == KARYO_UC_ERR_OK) {
      regs["gs_base"] = gs_b;
    }
  } else {
    uint64_t efl = 0;
    if (uc_reg_read(uc, KARYO_UC_REG_EFLAGS, &efl) == KARYO_UC_ERR_OK) {
      regs["eflags"] = static_cast<uint32_t>(efl);
    }
    uint64_t fs_b = 0;
    if (uc_reg_read(uc, KARYO_UC_REG_FS_BASE, &fs_b) == KARYO_UC_ERR_OK) {
      regs["fs_base"] = fs_b;
    }
  }
  const int max_xmm = (arch == Arch::X86_64) ? 16 : 8;
  for (int i = 0; i < max_xmm; ++i) {
    uint64_t xmm[2] = {0, 0};
    if (uc_reg_read(uc, KARYO_UC_REG_XMM0 + i, xmm) == KARYO_UC_ERR_OK) {
      std::string base = "xmm" + std::to_string(i);
      regs[base] = xmm[0];
      regs[base + "_hi"] = xmm[1];
    }
  }
  return regs;
}

bool write_reg_by_name(uc_engine* uc, Arch arch, const std::vector<RegMapEntry>& rtable, std::string_view name,
                       uint64_t value, std::string* out_err) {
  if (!uc) {
    if (out_err) *out_err = "write_reg_by_name: null uc_engine";
    return false;
  }
  const std::string low = to_lower_str(std::string(name));
  auto report_err = [&](uc_err e, const char* what) -> bool {
    if (e != KARYO_UC_ERR_OK) {
      if (out_err) *out_err = std::string(what) + " failed: " + uc_strerror(e);
      return false;
    }
    return true;
  };

  if (low == "fpcw") {
    uint64_t v = value & 0xFFFFULL;
    return report_err(uc_reg_write(uc, KARYO_UC_REG_FPCW, &v), "uc_reg_write(FPCW)");
  }
  if (low == "fptag") {
    uint64_t v = value & 0xFFFFULL;
    return report_err(uc_reg_write(uc, KARYO_UC_REG_FPTAG, &v), "uc_reg_write(FPTAG)");
  }
  if (low == "mxcsr") {
    uint64_t v = value & std::numeric_limits<uint32_t>::max();
    return report_err(uc_reg_write(uc, KARYO_UC_REG_MXCSR, &v), "uc_reg_write(MXCSR)");
  }
  if (low == "eflags" || low == "rflags") {
    if (arch == Arch::X86_64) {
      uint64_t v64 = value;
      return report_err(uc_reg_write(uc, KARYO_UC_REG_EFLAGS, &v64), "uc_reg_write(EFLAGS)");
    }
    uint32_t v32 = static_cast<uint32_t>(value);
    return report_err(uc_reg_write(uc, KARYO_UC_REG_EFLAGS, &v32), "uc_reg_write(EFLAGS)");
  }
  if (low == "fs_base") {
    uint64_t v = mask_va(arch, value);
    return report_err(uc_reg_write(uc, KARYO_UC_REG_FS_BASE, &v), "uc_reg_write(FS_BASE)");
  }
  if (low == "gs_base") {
    uint64_t v = mask_va(arch, value);
    return report_err(uc_reg_write(uc, KARYO_UC_REG_GS_BASE, &v), "uc_reg_write(GS_BASE)");
  }

  int xmm_idx = 0;
  bool xmm_hi = false;
  if (parse_xmm_reg_name(low, arch, xmm_idx, xmm_hi)) {
    uint64_t xmm[2] = {0, 0};
    uc_err re = uc_reg_read(uc, KARYO_UC_REG_XMM0 + xmm_idx, xmm);
    if (re != KARYO_UC_ERR_OK) {
      return report_err(re, "uc_reg_read(XMM)");
    }
    xmm[xmm_hi ? 1 : 0] = value;
    return report_err(uc_reg_write(uc, KARYO_UC_REG_XMM0 + xmm_idx, xmm), "uc_reg_write(XMM)");
  }

  for (const auto& re : rtable) {
    if (low == re.name) {
      if (arch == Arch::X86_64) {
        uint64_t v64 = value;
        return report_err(uc_reg_write(uc, re.uc_id, &v64), "uc_reg_write");
      }
      uint32_t v32 = static_cast<uint32_t>(value);
      return report_err(uc_reg_write(uc, re.uc_id, &v32), "uc_reg_write");
    }
  }

  if (out_err) *out_err = "Unknown register '" + std::string(name) + "'";
  return false;
}

uint64_t read_reg_by_name(uc_engine* uc, Arch arch, const std::vector<RegMapEntry>& rtable, std::string_view name) {
  if (!uc) {
    throw std::runtime_error("read_reg_by_name: null uc_engine");
  }
  const std::string low = to_lower_str(std::string(name));
  auto check_read = [&](uc_err e) {
    if (e != KARYO_UC_ERR_OK) {
      throw std::runtime_error("read_reg_by_name failed for '" + low + "': " + uc_strerror(e));
    }
  };

  if (low == "eflags" || low == "rflags") {
    uint64_t v = 0;
    check_read(uc_reg_read(uc, KARYO_UC_REG_EFLAGS, &v));
    return (arch == Arch::X86) ? (v & std::numeric_limits<uint32_t>::max()) : v;
  }
  if (low == "fpcw") {
    uint64_t v = 0;
    check_read(uc_reg_read(uc, KARYO_UC_REG_FPCW, &v));
    return v & 0xFFFFULL;
  }
  if (low == "fptag") {
    uint64_t v = 0;
    check_read(uc_reg_read(uc, KARYO_UC_REG_FPTAG, &v));
    return v & 0xFFFFULL;
  }
  if (low == "mxcsr") {
    uint64_t v = 0;
    check_read(uc_reg_read(uc, KARYO_UC_REG_MXCSR, &v));
    return v & std::numeric_limits<uint32_t>::max();
  }
  if (low == "fs_base") {
    uint64_t v = 0;
    check_read(uc_reg_read(uc, KARYO_UC_REG_FS_BASE, &v));
    return mask_va(arch, v);
  }
  if (low == "gs_base") {
    uint64_t v = 0;
    check_read(uc_reg_read(uc, KARYO_UC_REG_GS_BASE, &v));
    return mask_va(arch, v);
  }

  int xmm_idx = 0;
  bool xmm_hi = false;
  if (parse_xmm_reg_name(low, arch, xmm_idx, xmm_hi)) {
    uint64_t xmm[2] = {0, 0};
    check_read(uc_reg_read(uc, KARYO_UC_REG_XMM0 + xmm_idx, xmm));
    return xmm[xmm_hi ? 1 : 0];
  }

  for (const auto& re : rtable) {
    if (low == re.name) {
      if (arch == Arch::X86_64) {
        uint64_t v64 = 0;
        check_read(uc_reg_read(uc, re.uc_id, &v64));
        return v64;
      }
      uint32_t v32 = 0;
      check_read(uc_reg_read(uc, re.uc_id, &v32));
      return v32;
    }
  }

  throw std::invalid_argument("PcHookContext: unknown register '" + std::string(name) + "'");
}

VA read_pc(uc_engine* uc, Arch arch) {
  if (!uc) return 0;
  if (arch == Arch::X86_64) {
    uint64_t rip = 0;
    if (uc_reg_read(uc, KARYO_UC_REG_RIP, &rip) == KARYO_UC_ERR_OK) return rip;
  } else {
    uint32_t eip = 0;
    if (uc_reg_read(uc, KARYO_UC_REG_EIP, &eip) == KARYO_UC_ERR_OK) return eip;
  }
  return 0;
}

bool write_pc(uc_engine* uc, Arch arch, VA pc, std::string* out_err) {
  if (!uc) {
    if (out_err) *out_err = "write_pc: null uc_engine";
    return false;
  }
  uc_err e = KARYO_UC_ERR_OK;
  if (arch == Arch::X86_64) {
    uint64_t v64 = pc;
    e = uc_reg_write(uc, KARYO_UC_REG_RIP, &v64);
  } else {
    uint32_t v32 = static_cast<uint32_t>(pc);
    e = uc_reg_write(uc, KARYO_UC_REG_EIP, &v32);
  }
  if (e != KARYO_UC_ERR_OK) {
    if (out_err) *out_err = std::string("uc_reg_write(PC) failed: ") + uc_strerror(e);
    return false;
  }
  return true;
}

std::array<uint8_t, 8> encode_x86_gdt_desc(uint32_t base, uint32_t limit, uint8_t access, uint8_t flags) {
  return {
      static_cast<uint8_t>(limit & 0xFFU),
      static_cast<uint8_t>((limit >> 8) & 0xFFU),
      static_cast<uint8_t>(base & 0xFFU),
      static_cast<uint8_t>((base >> 8) & 0xFFU),
      static_cast<uint8_t>((base >> 16) & 0xFFU),
      access,
      static_cast<uint8_t>(((flags & 0x0FU) << 4) | ((limit >> 16) & 0x0FU)),
      static_cast<uint8_t>((base >> 24) & 0xFFU),
  };
}

uc_err GuestMemMutator::write(VA va, const void* data, size_t size) {
  if (size == 0) return KARYO_UC_ERR_OK;
  return uc_mem_write(uc_, mask_va(arch_, va), data, size);
}

uc_err GuestMemMutator::read(VA va, void* dst, size_t size) const {
  if (size == 0) return KARYO_UC_ERR_OK;
  return uc_mem_read(uc_, mask_va(arch_, va), dst, size);
}

uc_err GuestMemMutator::map(VA va, size_t size, uint32_t perms) {
  return uc_mem_map(uc_, mask_va(arch_, va), size, perms);
}

uc_err GuestMemMutator::unmap(VA va, size_t size) {
  return uc_mem_unmap(uc_, mask_va(arch_, va), size);
}

uc_err GuestMemMutator::protect(VA va, size_t size, uint32_t perms) {
  return uc_mem_protect(uc_, mask_va(arch_, va), size, perms);
}

uint64_t UnicornPcHookContext::read_reg(std::string_view name) const {
  return read_reg_by_name(mem_.uc(), mem_.arch(), rtable_, name);
}

void UnicornPcHookContext::write_reg(std::string_view name, uint64_t value) {
  const std::string low = to_lower_str(std::string(name));
  if ((mem_.arch() == Arch::X86_64 && low == "rip") || (mem_.arch() == Arch::X86 && low == "eip")) {
    set_pc(value);
    return;
  }
  if (!is_known_reg_lower(mem_.arch(), rtable_, low)) {
    throw std::invalid_argument("PcHookContext: unknown register '" + std::string(name) + "'");
  }
  std::string err;
  if (!write_reg_by_name(mem_.uc(), mem_.arch(), rtable_, low, value, &err)) {
    throw std::runtime_error("PcHookContext::write_reg failed for " + low + ": " + err);
  }
  mem_.note_reg_write(low, value);
}

std::vector<uint8_t> UnicornPcHookContext::read_mem(VA va, size_t size) const {
  if (size == 0) return {};
  std::vector<uint8_t> buf(size, 0);
  uc_err e = mem_.read(va, buf.data(), size);
  if (e != KARYO_UC_ERR_OK) {
    throw std::runtime_error(std::string("PcHookContext::read_mem failed: ") + uc_strerror(e));
  }
  return buf;
}

void UnicornPcHookContext::write_mem(VA va, const uint8_t* data, size_t size) {
  if (size == 0) return;
  if (data == nullptr) throw std::invalid_argument("PcHookContext::write_mem: null data pointer");
  uc_err e = mem_.write(va, data, size);
  if (e != KARYO_UC_ERR_OK) {
    throw std::runtime_error(std::string("PcHookContext::write_mem failed: ") + uc_strerror(e));
  }
}

void UnicornPcHookContext::set_pc(VA next_pc) {
  redirected = true;
  next_va = mask_va(mem_.arch(), next_pc);
}

void UnicornPcHookContext::stop() {
  stopped = true;
}

bool install_fault_pc_sync_sentinel(uc_engine* uc, Arch arch, uc_hook* out_hook, std::string& out_err) {
  if (!uc) {
    out_err = "install_fault_pc_sync_sentinel: null uc_engine";
    return false;
  }
  const VA sentinel = (arch == Arch::X86_64) ? kFaultPcSyncSentinel64 : kFaultPcSyncSentinel32;
  uc_hook hh = 0;
  uc_err e = uc_hook_add(uc, &hh, KARYO_UC_HOOK_MEM_READ | KARYO_UC_HOOK_MEM_WRITE,
                         reinterpret_cast<void*>(&fault_pc_sync_noop_cb), nullptr, sentinel, sentinel);
  if (e != KARYO_UC_ERR_OK) {
    out_err = std::string("uc_hook_add(fault_pc_sync_sentinel) failed: ") + uc_strerror(e);
    return false;
  }
  if (out_hook) *out_hook = hh;
  return true;
}

bool init_unicorn_machine(uc_engine*& out_uc, Arch arch, const PEImage& image, const OverlayMap& mem,
                          const EmulationOptions& opts, UnicornMachineLayout& out_layout, std::string& out_err) {
  out_uc = nullptr;
  out_layout = UnicornMachineLayout{};

  UcGuard guard;
  const unsigned int mode = (arch == Arch::X86_64) ? KARYO_UC_MODE_64 : KARYO_UC_MODE_32;
  uc_err err = uc_open(KARYO_UC_ARCH_X86, mode, &guard.uc);
  if (err != KARYO_UC_ERR_OK) {
    out_err = std::string("uc_open failed: ") + uc_strerror(err);
    return false;
  }

  auto check_uc = [&](uc_err e, const char* what) -> bool {
    if (e != KARYO_UC_ERR_OK) {
      out_err = std::string(what) + " failed: " + uc_strerror(e);
      return false;
    }
    return true;
  };

  // Enable Haswell CPU model so AES-NI, PCLMULQDQ, RDTSCP, RDRAND, and BMI1/2 execute natively.
  if (!check_uc(uc_ctl(guard.uc, KARYO_UC_CTL_SET_CPU_MODEL, KARYO_UC_CPU_X86_HASWELL), "uc_ctl(CPU_MODEL)")) {
    return false;
  }

  uint64_t stack_base = 0;
  size_t stack_size = 0;
  if (!MicroEmulator::resolve_stack_layout(arch, opts, stack_base, stack_size, &out_err)) {
    return false;
  }
  const uint64_t ret_sentinel = kRetSentinelVa;
  const bool effective_stub_iat = opts.stub_iat || opts.win32_env.has_value();

  std::vector<PermInterval> all_ivs;
  std::vector<std::pair<uint64_t, uint64_t>> sec_covered;

  auto queue_perm = [&](VA va, size_t sz, uint32_t perms) {
    uint64_t p_start = va & ~0xFFFULL;
    uint64_t p_end = (va + std::max<size_t>(1, sz) + 0xFFFULL) & ~0xFFFULL;
    if (p_end > p_start) all_ivs.push_back({p_start, p_end, perms});
  };
  auto queue_map = [&](VA va, size_t sz) { queue_perm(va, sz, KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE); };

  uint64_t first_sec_page = UINT64_MAX;
  for (const auto& sec : image.sections()) {
    size_t sz = static_cast<size_t>(std::max<uint64_t>(sec.virtual_size, sec.raw_size));
    uint32_t perms = mem_perm_to_uc_prot(sec.perm);
    uint64_t p_start = sec.va & ~0xFFFULL;
    uint64_t p_end = (sec.va + std::max<size_t>(1, sz == 0 ? 0x1000 : sz) + 0xFFFULL) & ~0xFFFULL;
    if (p_end > p_start) {
      first_sec_page = std::min(first_sec_page, p_start);
      sec_covered.emplace_back(p_start, p_end);
      all_ivs.push_back({p_start, p_end, perms});
    }
  }
  std::sort(sec_covered.begin(), sec_covered.end());
  {
    size_t sw = 0;
    for (size_t i = 0; i < sec_covered.size(); ++i) {
      if (sw > 0 && sec_covered[i].first <= sec_covered[sw - 1].second) {
        sec_covered[sw - 1].second = std::max(sec_covered[sw - 1].second, sec_covered[i].second);
      } else {
        sec_covered[sw++] = sec_covered[i];
      }
    }
    sec_covered.resize(sw);
  }

  const bool has_pe_headers = !image.raw_bytes().empty() && first_sec_page != UINT64_MAX;
  const uint64_t hdr_page_start = image.image_base() & ~0xFFFULL;
  for (const auto& reg : mem.regions()) {
    uint64_t p_start = reg.va & ~0xFFFULL;
    uint64_t p_end = (reg.va + std::max<size_t>(1, reg.data.size()) + 0xFFFULL) & ~0xFFFULL;
    if (p_end <= p_start) continue;

    // Subtract PE section ranges (which already carry exact PE section W^X permissions) and
    // assign permissions to any remaining overlay sub-ranges outside PE sections.
    uint64_t cur = p_start;
    auto emit_non_sec = [&](uint64_t lo, uint64_t hi) {
      if (hi <= lo) return;
      if (has_pe_headers && lo < first_sec_page && hi > hdr_page_start) {
        if (lo < hdr_page_start) {
          uint32_t p = (reg.mutability == MemoryMutability::Constant) ? (KARYO_UC_PROT_READ | KARYO_UC_PROT_EXEC)
                                                                      : (KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE);
          all_ivs.push_back({lo, hdr_page_start, p});
        }
        uint64_t h_lo = std::max(lo, hdr_page_start);
        uint64_t h_hi = std::min(hi, first_sec_page);
        if (h_hi > h_lo) {
          all_ivs.push_back({h_lo, h_hi, KARYO_UC_PROT_READ});
        }
        if (hi > first_sec_page) {
          uint32_t p = (reg.mutability == MemoryMutability::Constant) ? (KARYO_UC_PROT_READ | KARYO_UC_PROT_EXEC)
                                                                      : (KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE);
          all_ivs.push_back({first_sec_page, hi, p});
        }
      } else {
        uint32_t p = (reg.mutability == MemoryMutability::Constant) ? (KARYO_UC_PROT_READ | KARYO_UC_PROT_EXEC)
                                                                    : (KARYO_UC_PROT_READ | KARYO_UC_PROT_WRITE);
        all_ivs.push_back({lo, hi, p});
      }
    };
    for (const auto& [s_lo, s_hi] : sec_covered) {
      if (s_hi <= cur) continue;
      if (s_lo >= p_end) break;
      if (s_lo > cur) emit_non_sec(cur, s_lo);
      cur = std::max(cur, s_hi);
      if (cur >= p_end) break;
    }
    if (cur < p_end) emit_non_sec(cur, p_end);
  }
  queue_map(stack_base, stack_size);
  queue_perm(ret_sentinel, 0x1000, KARYO_UC_PROT_READ | KARYO_UC_PROT_EXEC);
  if (opts.map_teb_peb) {
    if (arch == Arch::X86_64) {
      queue_map(MicroEmulator::kTebBase64, MicroEmulator::kTebPebSize);
      queue_map(MicroEmulator::kPebBase64, MicroEmulator::kTebPebSize);
    } else {
      queue_map(MicroEmulator::kTebBase32, MicroEmulator::kTebPebSize32);
      queue_map(MicroEmulator::kPebBase32, MicroEmulator::kTebPebSize32);
      queue_map(kGdtBase32, 0x1000);
    }
    queue_perm(MicroEmulator::kKUserSharedDataVa, MicroEmulator::kKUserSharedDataSize, KARYO_UC_PROT_READ);
  }
  if (effective_stub_iat && !image.imports().empty()) {
    size_t stub_region_sz = image.imports().size() * PEImage::kSyntheticImportStride + 0x1000;
    queue_perm(PEImage::kSyntheticImportBase, stub_region_sz, KARYO_UC_PROT_READ | KARYO_UC_PROT_EXEC);
  }

  // Sweep-line over page boundaries to OR permissions on shared pages and coalesce runs.
  std::vector<uint64_t> coords;
  coords.reserve(all_ivs.size() * 2);
  for (const auto& iv : all_ivs) {
    coords.push_back(iv.start);
    coords.push_back(iv.end);
  }
  std::sort(coords.begin(), coords.end());
  coords.erase(std::unique(coords.begin(), coords.end()), coords.end());

  std::vector<PermInterval> coalesced_perms;
  std::vector<std::pair<uint64_t, uint64_t>> map_ivs;
  for (size_t i = 0; i + 1 < coords.size(); ++i) {
    uint64_t lo = coords[i];
    uint64_t hi = coords[i + 1];
    bool covered = false;
    uint32_t perms = KARYO_UC_PROT_NONE;
    for (const auto& iv : all_ivs) {
      if (iv.start <= lo && iv.end >= hi) {
        covered = true;
        perms |= iv.perms;
      }
    }
    if (!covered) continue;
    if (!map_ivs.empty() && map_ivs.back().second == lo) {
      map_ivs.back().second = hi;
    } else {
      map_ivs.emplace_back(lo, hi);
    }
    if (!coalesced_perms.empty() && coalesced_perms.back().end == lo && coalesced_perms.back().perms == perms) {
      coalesced_perms.back().end = hi;
    } else {
      coalesced_perms.push_back({lo, hi, perms});
    }
  }

  // Apply explicit VirtualProtect-style page protection overrides (last-writer-wins) on
  // already-mapped page-aligned ranges while keeping strict W^X defaults when empty.
  if (!opts.protect_ranges.empty()) {
    auto push_coalesced = [](std::vector<PermInterval>& dst, uint64_t lo, uint64_t hi, uint32_t perms) {
      if (hi <= lo) return;
      if (!dst.empty() && dst.back().end == lo && dst.back().perms == perms) {
        dst.back().end = hi;
      } else {
        dst.push_back({lo, hi, perms});
      }
    };

    for (const auto& pr : opts.protect_ranges) {
      if ((static_cast<uint8_t>(pr.perm) & ~0x7u) != 0) {
        out_err = "protect_ranges contains invalid MemPerm bits";
        return false;
      }
      if (pr.size == 0) continue;
      const uint64_t p_start = pr.va & ~0xFFFULL;
      const uint64_t sz = static_cast<uint64_t>(pr.size);
      if (sz > std::numeric_limits<uint64_t>::max() - pr.va) {
        out_err = "protect_ranges address + size overflow";
        return false;
      }
      const uint64_t end_va = pr.va + sz;
      uint64_t p_end = 0;
      if ((end_va & 0xFFFULL) == 0) {
        p_end = end_va;
      } else {
        if (end_va > std::numeric_limits<uint64_t>::max() - 0xFFFULL) {
          out_err = "protect_ranges page-aligned end overflow";
          return false;
        }
        p_end = (end_va + 0xFFFULL) & ~0xFFFULL;
      }
      if (arch == Arch::X86 && p_end > (uint64_t{1} << 32)) {
        std::ostringstream oss;
        oss << "protect_ranges [0x" << std::hex << p_start << ", 0x" << p_end << ") exceeds 32-bit x86 address space";
        out_err = oss.str();
        return false;
      }

      bool fully_mapped = false;
      for (const auto& [iv_lo, iv_hi] : map_ivs) {
        if (iv_lo <= p_start && iv_hi >= p_end) {
          fully_mapped = true;
          break;
        }
      }
      if (!fully_mapped) {
        std::ostringstream oss;
        oss << "protect_ranges covers unmapped memory [0x" << std::hex << p_start << ", 0x" << p_end << ")";
        out_err = oss.str();
        return false;
      }

      const uint32_t uc_perms = mem_perm_to_uc_prot(pr.perm);

      std::vector<PermInterval> next_perms;
      next_perms.reserve(coalesced_perms.size() + 2);
      for (const auto& iv : coalesced_perms) {
        if (iv.end <= p_start || iv.start >= p_end) {
          push_coalesced(next_perms, iv.start, iv.end, iv.perms);
        } else {
          if (iv.start < p_start) {
            push_coalesced(next_perms, iv.start, p_start, iv.perms);
          }
          push_coalesced(next_perms, std::max(iv.start, p_start), std::min(iv.end, p_end), uc_perms);
          if (iv.end > p_end) {
            push_coalesced(next_perms, p_end, iv.end, iv.perms);
          }
        }
      }
      coalesced_perms = std::move(next_perms);
    }
  }

  // Validate requested snapshot ranges upfront against the coalesced mapped intervals so an
  // unmapped or partially-out-of-bounds range fails closed instead of being silently omitted.
  for (const auto& [snap_va, snap_sz] : opts.snapshot_ranges) {
    if (snap_sz == 0) continue;
    const uint64_t sz = static_cast<uint64_t>(snap_sz);
    if (sz > std::numeric_limits<uint64_t>::max() - snap_va) {
      out_err = "snapshot_ranges address + size overflow";
      return false;
    }
    const uint64_t end_va = snap_va + sz;
    if (arch == Arch::X86 && end_va > (uint64_t{1} << 32)) {
      std::ostringstream oss;
      oss << "snapshot_ranges [0x" << std::hex << snap_va << ", 0x" << end_va << ") exceeds 32-bit x86 address space";
      out_err = oss.str();
      return false;
    }
    bool fully_mapped = false;
    for (const auto& [iv_lo, iv_hi] : map_ivs) {
      if (iv_lo <= snap_va && iv_hi >= end_va) {
        fully_mapped = true;
        break;
      }
    }
    if (!fully_mapped) {
      std::ostringstream oss;
      oss << "snapshot_ranges covers unmapped memory [0x" << std::hex << snap_va << ", 0x" << end_va << ")";
      out_err = oss.str();
      return false;
    }
  }

  for (const auto& [iv_lo, iv_hi] : map_ivs) {
    if (!check_uc(uc_mem_map(guard.uc, iv_lo, static_cast<size_t>(iv_hi - iv_lo), KARYO_UC_PROT_ALL), "uc_mem_map")) {
      return false;
    }
  }

  // Write synthetic TEB & PEB first so explicit overlay regions override cleanly if desired.
  if (opts.map_teb_peb) {
    if (arch == Arch::X86_64) {
      std::vector<uint8_t> teb(MicroEmulator::kTebPebSize, 0);
      uint64_t stack_limit = stack_base;
      uint64_t stack_top = stack_base + stack_size;
      std::memcpy(teb.data() + 0x08, &stack_top, 8);
      std::memcpy(teb.data() + 0x10, &stack_limit, 8);
      uint64_t teb_self = MicroEmulator::kTebBase64;
      std::memcpy(teb.data() + 0x30, &teb_self, 8);
      uint64_t peb_addr = MicroEmulator::kPebBase64;
      std::memcpy(teb.data() + 0x60, &peb_addr, 8);

      std::vector<uint8_t> peb(MicroEmulator::kTebPebSize, 0);
      uint64_t img_base = image.image_base();
      std::memcpy(peb.data() + 0x10, &img_base, 8);

      if (!check_uc(uc_mem_write(guard.uc, MicroEmulator::kTebBase64, teb.data(), teb.size()), "uc_mem_write(TEB)")) {
        return false;
      }
      if (!check_uc(uc_mem_write(guard.uc, MicroEmulator::kPebBase64, peb.data(), peb.size()), "uc_mem_write(PEB)")) {
        return false;
      }
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_GS_BASE, &MicroEmulator::kTebBase64),
                    "uc_reg_write(GS_BASE)")) {
        return false;
      }
    } else {
      std::vector<uint8_t> teb(MicroEmulator::kTebPebSize32, 0);
      uint32_t seh_end = std::numeric_limits<uint32_t>::max();
      uint32_t stack_top = static_cast<uint32_t>(stack_base + stack_size);
      uint32_t stack_limit = static_cast<uint32_t>(stack_base);
      uint32_t teb_self = static_cast<uint32_t>(MicroEmulator::kTebBase32);
      uint32_t peb_addr = static_cast<uint32_t>(MicroEmulator::kPebBase32);
      std::memcpy(teb.data() + 0x00, &seh_end, 4);
      std::memcpy(teb.data() + 0x04, &stack_top, 4);
      std::memcpy(teb.data() + 0x08, &stack_limit, 4);
      std::memcpy(teb.data() + 0x18, &teb_self, 4);
      std::memcpy(teb.data() + 0x30, &peb_addr, 4);

      std::vector<uint8_t> peb(MicroEmulator::kTebPebSize32, 0);
      uint32_t img_base = static_cast<uint32_t>(image.image_base());
      std::memcpy(peb.data() + 0x08, &img_base, 4);

      if (!check_uc(uc_mem_write(guard.uc, MicroEmulator::kTebBase32, teb.data(), teb.size()), "uc_mem_write(TEB)")) {
        return false;
      }
      if (!check_uc(uc_mem_write(guard.uc, MicroEmulator::kPebBase32, peb.data(), peb.size()), "uc_mem_write(PEB)")) {
        return false;
      }

      // Populate a minimal 32-bit GDT with flat CS (0x08), DS/ES/SS (0x10), and FS (0x38) -> TEB.
      std::vector<uint8_t> gdt(64, 0);
      auto cs_desc = encode_x86_gdt_desc(0, 0xFFFFFU, 0x9A, 0xC);
      auto ds_desc = encode_x86_gdt_desc(0, 0xFFFFFU, 0x92, 0xC);
      auto fs_desc = encode_x86_gdt_desc(static_cast<uint32_t>(MicroEmulator::kTebBase32),
                                         static_cast<uint32_t>(MicroEmulator::kTebPebSize32 - 1), 0x92, 0x4);
      std::memcpy(gdt.data() + 1 * 8, cs_desc.data(), 8);
      std::memcpy(gdt.data() + 2 * 8, ds_desc.data(), 8);
      std::memcpy(gdt.data() + 7 * 8, fs_desc.data(), 8);
      if (!check_uc(uc_mem_write(guard.uc, kGdtBase32, gdt.data(), gdt.size()), "uc_mem_write(GDT)")) {
        return false;
      }

      karyo_uc_x86_mmr gdtr{0, kGdtBase32, 63, 0};
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_GDTR, &gdtr), "uc_reg_write(GDTR)")) return false;
      uint16_t sel_cs = 0x08;
      uint16_t sel_ds = 0x10;
      uint16_t sel_fs = 0x38;
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_CS, &sel_cs), "uc_reg_write(CS)")) return false;
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_DS, &sel_ds), "uc_reg_write(DS)")) return false;
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_ES, &sel_ds), "uc_reg_write(ES)")) return false;
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_SS, &sel_ds), "uc_reg_write(SS)")) return false;
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_FS, &sel_fs), "uc_reg_write(FS)")) return false;

      uint64_t fs_b = MicroEmulator::kTebBase32;
      uc_err fs_err = uc_reg_write(guard.uc, KARYO_UC_REG_FS_BASE, &fs_b);
      if (fs_err != KARYO_UC_ERR_OK && fs_err != KARYO_UC_ERR_ARG) {
        if (!check_uc(fs_err, "uc_reg_write(FS_BASE)")) return false;
      }
    }

    // Populate minimal read-only Windows KUSER_SHARED_DATA page before overlay writes.
    std::vector<uint8_t> kusd(MicroEmulator::kKUserSharedDataSize, 0);
    const uint32_t tick_mult = uint32_t{0xFA0} << 16;
    const uint32_t nt_build = 19045u;
    const uint32_t nt_product_win_nt = 1u;
    const uint32_t nt_major = 10u;
    const uint32_t nt_minor = 0u;
    const uint32_t active_procs = 1u;
    std::memcpy(kusd.data() + 0x004, &tick_mult, 4);
    // NtSystemRoot (+0x30): UTF-16LE L"C:\\Windows\0"
    constexpr std::string_view kNtSystemRoot = "C:\\Windows";
    for (size_t i = 0; i < kNtSystemRoot.size(); ++i) {
      kusd[0x030 + i * 2] = static_cast<uint8_t>(kNtSystemRoot[i]);
      kusd[0x030 + i * 2 + 1] = 0u;
    }
    std::memcpy(kusd.data() + 0x260, &nt_build, 4);
    std::memcpy(kusd.data() + 0x264, &nt_product_win_nt, 4);
    kusd[0x268] = 1u;
    std::memcpy(kusd.data() + 0x26C, &nt_major, 4);
    std::memcpy(kusd.data() + 0x270, &nt_minor, 4);
    // ProcessorFeatures (+0x274) matching Haswell CPU model.
    constexpr std::array<size_t, 11> kHaswellFeatures = {2, 3, 6, 8, 9, 10, 12, 13, 14, 23, 28};
    for (size_t pf : kHaswellFeatures)
      kusd[0x274 + pf] = 1u;
    std::memcpy(kusd.data() + 0x3C0, &active_procs, 4);
    if (!check_uc(uc_mem_write(guard.uc, MicroEmulator::kKUserSharedDataVa, kusd.data(), kusd.size()),
                  "uc_mem_write(KUSER_SHARED_DATA)")) {
      return false;
    }
  }

  for (const auto& reg : mem.regions()) {
    if (!reg.data.empty()) {
      if (!check_uc(uc_mem_write(guard.uc, reg.va, reg.data.data(), reg.data.size()), "uc_mem_write(overlay)")) {
        return false;
      }
    }
  }
  const uint8_t ret_stub[2] = {0x90, 0xC3};
  if (!check_uc(uc_mem_write(guard.uc, ret_sentinel, ret_stub, sizeof(ret_stub)), "uc_mem_write(ret_sentinel)")) {
    return false;
  }

  // Optional deterministic stubs for imported Win32 IAT functions (`xor eax, eax; ret [N]`),
  // tracking known `noreturn` API stub VAs.
  std::vector<VA> noreturn_stub_vas;
  if (effective_stub_iat && !image.imports().empty()) {
    for (size_t idx = 0; idx < image.imports().size(); ++idx) {
      VA stub_va = PEImage::kSyntheticImportBase + idx * PEImage::kSyntheticImportStride;
      auto api_info = lookup_win32_api(image.imports()[idx].name);
      if (api_info && api_info->is_noreturn) {
        uint8_t stub_code[1] = {0x90};
        if (!check_uc(uc_mem_write(guard.uc, stub_va, stub_code, sizeof(stub_code)), "uc_mem_write(iat_stub)")) {
          return false;
        }
        noreturn_stub_vas.push_back(stub_va);
        continue;
      }
      uint16_t pop_n =
          (arch == Arch::X86) ? static_cast<uint16_t>(win32_stdcall_pop_bytes(image.imports()[idx].name)) : 0;
      if (pop_n > 0) {
        uint8_t stub_code[5] = {0x31, 0xC0, 0xC2, static_cast<uint8_t>(pop_n & 0xFF),
                                static_cast<uint8_t>((pop_n >> 8) & 0xFF)};
        if (!check_uc(uc_mem_write(guard.uc, stub_va, stub_code, sizeof(stub_code)), "uc_mem_write(iat_stub)")) {
          return false;
        }
      } else {
        uint8_t stub_code[3] = {0x31, 0xC0, 0xC3};
        if (!check_uc(uc_mem_write(guard.uc, stub_va, stub_code, sizeof(stub_code)), "uc_mem_write(iat_stub)")) {
          return false;
        }
      }
    }
  }

  const std::string sp_reg = to_lower_str(sp_reg_name(arch));
  const bool caller_supplied_sp = has_reg_ci(opts.initial_regs, sp_reg);
  if (caller_supplied_sp && !opts.stack_args.empty()) {
    out_err = "Cannot combine explicit stack pointer (" + sp_reg + ") in initial_regs with stack_args";
    return false;
  }
  if (!caller_supplied_sp) {
    const uint32_t ptr_sz = arch_ptr_size(arch);
    // RSP % 16 == 8 at Win64 function entry (simulating pushed return address), with room above
    // `sp_init` for Win64 shadow space (`+0x08..+0x20`) and arbitrary caller stack arguments.
    uint64_t sp_init = stack_base + stack_size - 0x1000 - ptr_sz;
    if (arch == Arch::X86_64) {
      uint64_t ret64 = ret_sentinel;
      if (!check_uc(uc_mem_write(guard.uc, sp_init, &ret64, 8), "uc_mem_write(ret_addr)")) return false;
      for (size_t i = 0; i < opts.stack_args.size(); ++i) {
        uint64_t sarg = opts.stack_args[i];
        if (!check_uc(uc_mem_write(guard.uc, sp_init + 0x28 + i * 8, &sarg, 8), "uc_mem_write(stack_arg)")) {
          return false;
        }
      }
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_RSP, &sp_init), "uc_reg_write(RSP)")) return false;
    } else {
      uint32_t ret32 = static_cast<uint32_t>(ret_sentinel);
      uint32_t sp32 = static_cast<uint32_t>(sp_init);
      if (!check_uc(uc_mem_write(guard.uc, sp_init, &ret32, 4), "uc_mem_write(ret_addr)")) return false;
      for (size_t i = 0; i < opts.stack_args.size(); ++i) {
        uint32_t sarg = static_cast<uint32_t>(opts.stack_args[i]);
        if (!check_uc(uc_mem_write(guard.uc, sp_init + 4 + i * 4, &sarg, 4), "uc_mem_write(stack_arg)")) return false;
      }
      if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_ESP, &sp32), "uc_reg_write(ESP)")) return false;
    }
  }

  // Apply W^X page permissions now that all initial memory contents have been populated.
  for (const auto& iv : coalesced_perms) {
    if (!check_uc(uc_mem_protect(guard.uc, iv.start, static_cast<size_t>(iv.end - iv.start), iv.perms),
                  "uc_mem_protect")) {
      return false;
    }
  }

  // Initialize architectural x86 x87/SSE control state (FINIT/reset defaults):
  // Unicorn leaves FPCW=0 (24-bit precision, unmasked exceptions), FPTAG=0x5555, and MXCSR=0,
  // so the first FLDCW after FNSTCW would silently downgrade x87 arithmetic to 24-bit precision.
  {
    uint64_t fpcw = 0x037FULL;
    uint64_t fptag = 0xFFFFULL;
    uint64_t mxcsr = 0x1F80ULL;
    if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_FPCW, &fpcw), "uc_reg_write(FPCW)")) return false;
    if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_FPTAG, &fptag), "uc_reg_write(FPTAG)")) return false;
    if (!check_uc(uc_reg_write(guard.uc, KARYO_UC_REG_MXCSR, &mxcsr), "uc_reg_write(MXCSR)")) return false;
  }

  // Apply caller-provided initial register values (GPRs, XMM, EFLAGS, FS_BASE, GS_BASE, FPCW, MXCSR).
  auto rtable = build_reg_table(arch);
  for (const auto& [rname, rval] : opts.initial_regs) {
    const std::string low = to_lower_str(rname);
    if (!is_known_reg_lower(arch, rtable, low)) {
      continue;
    }
    if (!write_reg_by_name(guard.uc, arch, rtable, low, rval, &out_err)) {
      return false;
    }
  }

  out_layout.stack_base = stack_base;
  out_layout.stack_size = stack_size;
  out_layout.ret_sentinel = ret_sentinel;
  out_layout.mapped_intervals = std::move(map_ivs);
  out_layout.perm_intervals = std::move(coalesced_perms);
  out_layout.noreturn_stub_vas = std::move(noreturn_stub_vas);
  out_layout.rtable = std::move(rtable);
  out_layout.effective_stub_iat = effective_stub_iat;

  out_uc = guard.uc;
  guard.uc = nullptr;
  return true;
}

}  // namespace karyo::emu_detail
