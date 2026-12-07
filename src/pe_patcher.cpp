#include <karyo/pe_patcher.hpp>

#include <LIEF/PE.hpp>
#include <Zydis/Zydis.h>
#include <llvm/BinaryFormat/COFF.h>
#include <llvm/Object/COFF.h>
#include <llvm/Support/MemoryBuffer.h>

#include <algorithm>
#include <climits>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace karyo {

namespace {

size_t align_up(size_t val, size_t align) {
  if (align <= 1) return val;
  return (val + align - 1) & ~(align - 1);
}

int32_t checked_rel32(VA target_va, VA next_ip, int64_t addend, const char* context) {
  __int128 disp = static_cast<__int128>(target_va) + static_cast<__int128>(addend) - static_cast<__int128>(next_ip);
  if (disp < static_cast<__int128>(INT32_MIN) || disp > static_cast<__int128>(INT32_MAX)) {
    throw std::runtime_error(std::string("PEPatcher: rel32 displacement out of range (") + context + ")");
  }
  return static_cast<int32_t>(disp);
}

std::string normalize_dll_name(std::string_view dll) {
  std::string out(dll.size(), '\0');
  for (size_t i = 0; i < dll.size(); ++i) {
    unsigned char c = static_cast<unsigned char>(dll[i]);
    out[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c);
  }
  return out;
}

std::string make_qualified_import_key(std::string_view dll, std::string_view func) {
  std::string out = normalize_dll_name(dll);
  out.push_back('!');
  out.append(func);
  return out;
}

void append_encoded(std::vector<uint8_t>& out, const ZydisEncoderRequest& req) {
  uint8_t buf[16]{};
  ZyanUSize len = sizeof(buf);
  if (!ZYAN_SUCCESS(ZydisEncoderEncodeInstruction(&req, buf, &len))) {
    throw std::runtime_error("Zydis failed to encode shim instruction");
  }
  out.insert(out.end(), buf, buf + len);
}

void emit_sub_add_sp(std::vector<uint8_t>& out, Arch arch, ZydisMnemonic mnem, int64_t imm) {
  ZydisEncoderRequest req{};
  req.mnemonic = mnem;
  req.machine_mode = (arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
  req.operand_count = 2;
  req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
  req.operands[0].reg.value = (arch == Arch::X86_64) ? ZYDIS_REGISTER_RSP : ZYDIS_REGISTER_ESP;
  req.operands[1].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
  req.operands[1].imm.s = imm;
  append_encoded(out, req);
}

void emit_mov_sp_mem_reg(std::vector<uint8_t>& out, Arch arch, int64_t disp, ZydisRegister reg, bool store_to_mem) {
  ZydisEncoderRequest req{};
  req.mnemonic = ZYDIS_MNEMONIC_MOV;
  req.machine_mode = (arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
  req.operand_count = 2;

  ZydisEncoderOperand mem_op{};
  mem_op.type = ZYDIS_OPERAND_TYPE_MEMORY;
  mem_op.mem.base = (arch == Arch::X86_64) ? ZYDIS_REGISTER_RSP : ZYDIS_REGISTER_ESP;
  mem_op.mem.displacement = disp;
  mem_op.mem.size = (arch == Arch::X86_64) ? 8 : 4;

  ZydisEncoderOperand reg_op{};
  reg_op.type = ZYDIS_OPERAND_TYPE_REGISTER;
  reg_op.reg.value = reg;

  if (store_to_mem) {
    req.operands[0] = mem_op;
    req.operands[1] = reg_op;
  } else {
    req.operands[0] = reg_op;
    req.operands[1] = mem_op;
  }
  append_encoded(out, req);
}

void emit_lea_sp_disp(std::vector<uint8_t>& out, Arch arch, ZydisRegister dst, int64_t disp) {
  ZydisEncoderRequest req{};
  req.mnemonic = ZYDIS_MNEMONIC_LEA;
  req.machine_mode = (arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
  req.operand_count = 2;
  req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
  req.operands[0].reg.value = dst;
  req.operands[1].type = ZYDIS_OPERAND_TYPE_MEMORY;
  req.operands[1].mem.base = (arch == Arch::X86_64) ? ZYDIS_REGISTER_RSP : ZYDIS_REGISTER_ESP;
  req.operands[1].mem.displacement = disp;
  req.operands[1].mem.size = (arch == Arch::X86_64) ? 8 : 4;
  append_encoded(out, req);
}

bool should_keep_coff_section(llvm::StringRef name, uint32_t characteristics) {
  if (characteristics & (llvm::COFF::IMAGE_SCN_LNK_INFO | llvm::COFF::IMAGE_SCN_LNK_REMOVE)) {
    return false;
  }
  if (name.starts_with(".debug") || name.starts_with(".llvm") || name == ".drectve") {
    return false;
  }
  return true;
}

std::string demangle_coff_symbol(llvm::StringRef sym_name, Arch arch) {
  if (arch == Arch::X86 && !sym_name.empty()) {
    if (sym_name[0] == '@') {
      sym_name = sym_name.drop_front(1);
    } else if (sym_name[0] == '_') {
      static constexpr llvm::StringLiteral kKaryoPrefix("__karyo_");
      if (!sym_name.starts_with(kKaryoPrefix)) {
        sym_name = sym_name.drop_front(1);
      }
    }
    if (size_t at = sym_name.rfind('@'); at != llvm::StringRef::npos && at > 0) {
      uint64_t stack_bytes = 0;
      if (!sym_name.drop_front(at + 1).getAsInteger(10, stack_bytes)) {
        sym_name = sym_name.take_front(at);
      }
    }
  }
  return sym_name.str();
}

std::optional<VA> parse_karyo_va_symbol(llvm::StringRef sym_name, Arch arch) {
  std::string demangled = demangle_coff_symbol(sym_name, arch);
  llvm::StringRef clean(demangled);
  static constexpr llvm::StringLiteral kVaPrefix("__karyo_va_");
  static constexpr llvm::StringLiteral kSubPrefix("sub_");
  if (clean.starts_with(kVaPrefix)) {
    llvm::StringRef hex_part = clean.drop_front(kVaPrefix.size());
    uint64_t val = 0;
    if (!hex_part.getAsInteger(16, val)) {
      return static_cast<VA>(val);
    }
  }
  if (clean.starts_with(kSubPrefix)) {
    llvm::StringRef hex_part = clean.drop_front(kSubPrefix.size());
    uint64_t val = 0;
    if (hex_part.size() >= 4 && !hex_part.getAsInteger(16, val)) {
      return static_cast<VA>(val);
    }
  }
  return std::nullopt;
}

}  // namespace

std::vector<uint8_t> PEPatcher::build_raw_state_shim(Arch arch, VA shim_va, VA target_fn_va) {
  std::vector<uint8_t> code;
  code.reserve(192);

  if (arch == Arch::X86_64) {
    // Frame layout (RSP % 16 == 8 on entry after caller's `call` + detour `jmp`):
    //   sub rsp, 0xA8  -> RSP % 16 == 0 before inner `call`!
    //   [rsp + 0x00 .. 0x20): 32-byte Win64 shadow space
    //   [rsp + 0x20 .. 0xA0): State64 = 16 x i64 {RAX..R15}
    static constexpr ZydisRegister kGprs64[16] = {
        ZYDIS_REGISTER_RAX, ZYDIS_REGISTER_RBX, ZYDIS_REGISTER_RCX, ZYDIS_REGISTER_RDX,
        ZYDIS_REGISTER_RSI, ZYDIS_REGISTER_RDI, ZYDIS_REGISTER_RBP, ZYDIS_REGISTER_RSP,
        ZYDIS_REGISTER_R8,  ZYDIS_REGISTER_R9,  ZYDIS_REGISTER_R10, ZYDIS_REGISTER_R11,
        ZYDIS_REGISTER_R12, ZYDIS_REGISTER_R13, ZYDIS_REGISTER_R14, ZYDIS_REGISTER_R15,
    };
    emit_sub_add_sp(code, arch, ZYDIS_MNEMONIC_SUB, 0xA8);
    for (int i = 0; i < 16; ++i) {
      if (kGprs64[i] == ZYDIS_REGISTER_RSP) continue;
      emit_mov_sp_mem_reg(code, arch, 0x20 + i * 8, kGprs64[i], /*store_to_mem=*/true);
    }
    // Store pre-decrement caller RSP (`rsp + 0xA8`) into State64.rsp (slot 7)
    emit_lea_sp_disp(code, arch, ZYDIS_REGISTER_RAX, 0xA8);
    emit_mov_sp_mem_reg(code, arch, 0x20 + 7 * 8, ZYDIS_REGISTER_RAX, /*store_to_mem=*/true);
    emit_lea_sp_disp(code, arch, ZYDIS_REGISTER_RCX, 0x20);

    // Encode 5-byte `call rel32`
    VA call_va = shim_va + code.size();
    int32_t rel32 = checked_rel32(target_fn_va, call_va + 5, 0, "x64 raw-state shim call");
    code.push_back(0xE8);
    uint32_t rel_u32 = static_cast<uint32_t>(rel32);
    for (int b = 0; b < 4; ++b)
      code.push_back(static_cast<uint8_t>((rel_u32 >> (8 * b)) & 0xFF));

    for (int i = 0; i < 16; ++i) {
      if (kGprs64[i] == ZYDIS_REGISTER_RSP) continue;
      emit_mov_sp_mem_reg(code, arch, 0x20 + i * 8, kGprs64[i], /*store_to_mem=*/false);
    }
    emit_sub_add_sp(code, arch, ZYDIS_MNEMONIC_ADD, 0xA8);
    code.push_back(0xC3);  // ret
  } else {
    // x86-32 cdecl frame:
    //   sub esp, 0x28
    //   [esp + 0x00]: cdecl arg0 (&State32)
    //   [esp + 0x04 .. 0x24): State32 = 8 x i32 {EAX..ESP}
    static constexpr ZydisRegister kGprs32[8] = {
        ZYDIS_REGISTER_EAX, ZYDIS_REGISTER_EBX, ZYDIS_REGISTER_ECX, ZYDIS_REGISTER_EDX,
        ZYDIS_REGISTER_ESI, ZYDIS_REGISTER_EDI, ZYDIS_REGISTER_EBP, ZYDIS_REGISTER_ESP,
    };
    emit_sub_add_sp(code, arch, ZYDIS_MNEMONIC_SUB, 0x28);
    for (int i = 0; i < 8; ++i) {
      if (kGprs32[i] == ZYDIS_REGISTER_ESP) continue;
      emit_mov_sp_mem_reg(code, arch, 0x04 + i * 4, kGprs32[i], /*store_to_mem=*/true);
    }
    // Store pre-decrement caller ESP (`esp + 0x28`) into State32.esp (slot 7)
    emit_lea_sp_disp(code, arch, ZYDIS_REGISTER_EAX, 0x28);
    emit_mov_sp_mem_reg(code, arch, 0x04 + 7 * 4, ZYDIS_REGISTER_EAX, /*store_to_mem=*/true);
    emit_lea_sp_disp(code, arch, ZYDIS_REGISTER_EAX, 0x04);
    emit_mov_sp_mem_reg(code, arch, 0x00, ZYDIS_REGISTER_EAX, /*store_to_mem=*/true);

    VA call_va = shim_va + code.size();
    int32_t rel32 = checked_rel32(target_fn_va, call_va + 5, 0, "x86 raw-state shim call");
    code.push_back(0xE8);
    uint32_t rel_u32 = static_cast<uint32_t>(rel32);
    for (int b = 0; b < 4; ++b)
      code.push_back(static_cast<uint8_t>((rel_u32 >> (8 * b)) & 0xFF));

    for (int i = 0; i < 8; ++i) {
      if (kGprs32[i] == ZYDIS_REGISTER_ESP) continue;
      emit_mov_sp_mem_reg(code, arch, 0x04 + i * 4, kGprs32[i], /*store_to_mem=*/false);
    }
    emit_sub_add_sp(code, arch, ZYDIS_MNEMONIC_ADD, 0x28);
    code.push_back(0xC3);  // ret
  }

  return code;
}

std::pair<PatchReport, std::vector<uint8_t>> PEPatcher::patch_pe_to_memory(
    const std::vector<uint8_t>& input_pe_bytes, const std::vector<FunctionPatchSpec>& specs,
    const std::unordered_map<std::string, VA>& extra_symbols, const std::vector<std::pair<VA, size_t>>& wipe_ranges,
    const PatchExtras& extras) {
  if (specs.empty() && extras.empty()) {
    throw std::runtime_error("PEPatcher: at least one FunctionPatchSpec or PatchExtras operation is required");
  }

  LIEF::PE::ParserConfig pcfg = LIEF::PE::ParserConfig::all();
  std::unique_ptr<LIEF::PE::Binary> pe = LIEF::PE::Parser::parse(input_pe_bytes, pcfg);
  if (!pe) {
    throw std::runtime_error("PEPatcher: LIEF failed to parse input PE binary");
  }

  const VA image_base = pe->imagebase();

  auto machine = pe->header().machine();
  Arch arch = Arch::X86_64;
  if (machine == LIEF::PE::Header::MACHINE_TYPES::AMD64) {
    arch = Arch::X86_64;
  } else if (machine == LIEF::PE::Header::MACHINE_TYPES::I386) {
    arch = Arch::X86;
  } else {
    throw std::runtime_error("PEPatcher: unsupported PE machine architecture");
  }

  // Capture surviving original EXCEPTION_TABLE (.pdata) entries BEFORE wiping dead regions,
  // because the original exception directory itself may reside inside a wiped range.
  std::vector<std::array<uint32_t, 3>> surviving_pdata;
  if (arch == Arch::X86_64) {
    std::unordered_set<VA> patched_vas;
    for (const auto& spec : specs) {
      patched_vas.insert(spec.original_va);
    }
    auto is_in_wipe = [&](VA va) {
      for (const auto& [w_va, w_sz] : wipe_ranges) {
        if (w_sz > 0 && va >= w_va && va < w_va + w_sz) return true;
      }
      return false;
    };

    const uint8_t* pdata_data = nullptr;
    size_t pdata_size = 0;
    if (auto* dd = pe->data_directory(LIEF::PE::DataDirectory::TYPES::EXCEPTION_TABLE);
        dd && dd->RVA() != 0 && dd->size() > 0) {
      if (auto* sec = pe->section_from_rva(dd->RVA())) {
        size_t off = dd->RVA() - sec->virtual_address();
        auto span = sec->content();
        if (off < span.size()) {
          pdata_data = span.data() + off;
          pdata_size = std::min(static_cast<size_t>(dd->size()), span.size() - off);
        }
      }
    } else if (auto* psec = pe->get_section(".pdata")) {
      auto span = psec->content();
      pdata_data = span.data();
      pdata_size = span.size();
    }

    if (pdata_data && pdata_size > 0) {
      for (size_t off = 0; off + 12 <= pdata_size; off += 12) {
        uint32_t b_rva = 0, e_rva = 0, u_rva = 0;
        std::memcpy(&b_rva, pdata_data + off, 4);
        std::memcpy(&e_rva, pdata_data + off + 4, 4);
        std::memcpy(&u_rva, pdata_data + off + 8, 4);
        if (b_rva == 0 && e_rva == 0 && u_rva == 0) break;
        if (b_rva != 0 && e_rva > b_rva) {
          VA b_va = image_base + b_rva;
          VA e_va = image_base + e_rva;
          if (!is_in_wipe(b_va) && !patched_vas.contains(b_va)) {
            uint32_t trimmed_end_rva = e_rva;
            for (const auto& [w_va, w_sz] : wipe_ranges) {
              if (w_sz > 0 && w_va > b_va && w_va < e_va) {
                uint32_t w_rva = static_cast<uint32_t>(w_va - image_base);
                if (w_rva < trimmed_end_rva) trimmed_end_rva = w_rva;
              }
            }
            if (trimmed_end_rva > b_rva) {
              surviving_pdata.push_back({b_rva, trimmed_end_rva, u_rva});
            }
          }
        }
      }
    }
  }

  // Track overwritten RVA ranges `[start, end)` so stale `.reloc` entries inside
  // wiped/detoured/patched bytes are stripped before rebuilding base relocations.
  std::vector<std::pair<uint32_t, uint32_t>> overwritten_rva_ranges;
  auto record_overwritten_va = [&](VA va, size_t len) {
    if (va >= image_base && len > 0) {
      uint64_t rva_start = va - image_base;
      if (rva_start <= UINT32_MAX && len <= UINT32_MAX - rva_start) {
        uint64_t rva_end = rva_start + len;
        overwritten_rva_ranges.emplace_back(static_cast<uint32_t>(rva_start), static_cast<uint32_t>(rva_end));
      }
    }
  };

  // Wipe specified dead regions with 0xCC (int3) before writing detour jumps
  for (const auto& [wipe_va, wipe_sz] : wipe_ranges) {
    if (wipe_va >= image_base && wipe_sz > 0) {
      record_overwritten_va(wipe_va, wipe_sz);
      VA cur_va = wipe_va;
      VA end_va = wipe_va + wipe_sz;
      while (cur_va < end_va) {
        LIEF::PE::Section* sec = pe->section_from_rva(cur_va - image_base);
        if (!sec) break;
        VA sec_start = image_base + sec->virtual_address();
        VA sec_end = sec_start + sec->size();
        VA chunk_end = std::min(end_va, sec_end);
        if (chunk_end <= cur_va) break;
        size_t off_in_sec = cur_va - sec_start;
        size_t chunk_sz = chunk_end - cur_va;
        auto orig_span = sec->content();
        std::vector<uint8_t> sec_bytes(orig_span.begin(), orig_span.end());
        if (off_in_sec + chunk_sz > sec_bytes.size()) {
          sec_bytes.resize(off_in_sec + chunk_sz, 0xCC);
        }
        std::memset(sec_bytes.data() + off_in_sec, 0xCC, chunk_sz);
        sec->content(sec_bytes);
        cur_va = chunk_end;
      }
    }
  }

  // Build import lookup tables keyed by `(lowercase_dll, name)` with an unambiguous bare-name
  // index (set to `std::nullopt` on multi-DLL collisions so bare lookups fail closed).
  std::unordered_map<std::string, VA> qualified_iat_map;
  std::unordered_map<std::string, std::optional<VA>> bare_iat_map;
  auto register_import_iat = [&](std::string_view dll, std::string_view name, VA iat_va) {
    if (name.empty()) return;
    qualified_iat_map[make_qualified_import_key(dll, name)] = iat_va;
    std::string bare(name);
    auto it = bare_iat_map.find(bare);
    if (it == bare_iat_map.end()) {
      bare_iat_map.emplace(std::move(bare), iat_va);
    } else if (it->second.has_value() && *it->second != iat_va) {
      it->second = std::nullopt;
    }
  };
  auto lookup_import_iat = [&](std::string_view key, bool* ambiguous = nullptr) -> std::optional<VA> {
    if (ambiguous) *ambiguous = false;
    size_t bang = key.find('!');
    if (bang != std::string_view::npos) {
      std::string qkey = make_qualified_import_key(key.substr(0, bang), key.substr(bang + 1));
      auto it = qualified_iat_map.find(qkey);
      if (it != qualified_iat_map.end()) return it->second;
      return std::nullopt;
    }
    auto it = bare_iat_map.find(std::string(key));
    if (it == bare_iat_map.end()) return std::nullopt;
    if (!it->second.has_value()) {
      if (ambiguous) *ambiguous = true;
      return std::nullopt;
    }
    return *it->second;
  };
  if (pe->has_imports()) {
    for (const auto& imp : pe->imports()) {
      const std::string dll_name = imp.name();
      for (const auto& entry : imp.entries()) {
        if (entry.is_ordinal()) {
          register_import_iat(dll_name, "ord_" + std::to_string(entry.ordinal()), image_base + entry.iat_address());
        } else if (!entry.name().empty()) {
          register_import_iat(dll_name, entry.name(), image_base + entry.iat_address());
        }
      }
    }
  }

  PatchReport report;
  std::vector<std::pair<uint32_t, LIEF::PE::RelocationEntry::BASE_TYPES>> new_base_relocs;

  // Non-destructive Import Directory extension & standalone IAT thunks (`.kimp` section).
  // Preserves all existing `.rdata` IAT RVAs untouched while appending new DLL descriptors
  // and emitting 6-byte `jmp [__imp_<Name>]` thunks usable by both lifted IR and `import_rewrites`.
  if (!extras.add_imports.empty() || !extras.import_rewrites.empty()) {
    std::map<std::string, std::vector<std::string>> new_dll_imports;
    struct ThunkRequest {
      std::string report_key;
      std::string lookup_key;
      std::string bare_alias;
    };
    std::vector<ThunkRequest> thunk_reqs;
    std::unordered_set<std::string> thunk_seen;
    auto want_thunk = [&](const std::string& report_key, const std::string& lookup_key,
                          const std::string& bare_alias = {}) {
      if (report_key.empty()) return;
      if (thunk_seen.insert(report_key).second) {
        thunk_reqs.push_back(ThunkRequest{report_key, lookup_key, bare_alias});
      }
    };

    for (const auto& [dll, funcs] : extras.add_imports) {
      for (const auto& fn : funcs) {
        if (fn.empty()) continue;
        std::string qdisplay = dll + "!" + fn;
        std::string qnorm = make_qualified_import_key(dll, fn);
        want_thunk(qdisplay, qdisplay, fn);
        if (!qualified_iat_map.contains(qnorm)) {
          auto& vec = new_dll_imports[dll];
          if (std::find(vec.begin(), vec.end(), fn) == vec.end()) {
            vec.push_back(fn);
          }
        }
      }
    }
    for (const auto& [_, fn] : extras.import_rewrites) {
      want_thunk(fn, fn);
    }

    // Read existing IMAGE_IMPORT_DESCRIPTOR array (20 bytes each, zero-terminated, bounded by directory size)
    std::vector<uint8_t> old_descs;
    if (!new_dll_imports.empty()) {
      if (auto* dd = pe->data_directory(LIEF::PE::DataDirectory::TYPES::IMPORT_TABLE);
          dd && dd->RVA() != 0 && dd->size() >= 20) {
        if (auto* isec = pe->section_from_rva(dd->RVA())) {
          size_t start_off = dd->RVA() - isec->virtual_address();
          auto span = isec->content();
          if (start_off <= span.size()) {
            size_t avail = std::min<size_t>(dd->size(), span.size() - start_off);
            size_t end_off = start_off + avail;
            size_t off = start_off;
            while (off + 20 <= end_off) {
              bool all_zero = true;
              for (size_t k = 0; k < 20; ++k) {
                if (span[off + k] != 0) {
                  all_zero = false;
                  break;
                }
              }
              if (all_zero) break;
              old_descs.insert(old_descs.end(), span.data() + off, span.data() + off + 20);
              off += 20;
            }
          }
        }
      }
    }

    // Pre-size `.kimp` buffer (exact layout filled after LIEF assigns its RVA)
    const uint32_t ptr_sz = (arch == Arch::X86_64) ? 8 : 4;
    std::vector<uint8_t> kimp;
    uint32_t desc_table_sz = 0;
    size_t new_descs_off = 0;
    if (!new_dll_imports.empty()) {
      kimp.insert(kimp.end(), old_descs.begin(), old_descs.end());
      new_descs_off = kimp.size();
      kimp.resize(kimp.size() + (new_dll_imports.size() + 1) * 20, 0);
      desc_table_sz = static_cast<uint32_t>(kimp.size());
    }

    struct NewDllLayout {
      std::string dll;
      std::vector<std::string> funcs;
      size_t ilt_off = 0;
      size_t iat_off = 0;
      size_t dll_name_off = 0;
      std::vector<size_t> ibn_offs;
    };
    std::vector<NewDllLayout> dll_layouts;
    for (const auto& [dll, funcs] : new_dll_imports) {
      NewDllLayout dl;
      dl.dll = dll;
      dl.funcs = funcs;
      while (kimp.size() % ptr_sz != 0)
        kimp.push_back(0);
      dl.ilt_off = kimp.size();
      kimp.resize(kimp.size() + (funcs.size() + 1) * ptr_sz, 0);
      dl.iat_off = kimp.size();
      kimp.resize(kimp.size() + (funcs.size() + 1) * ptr_sz, 0);
      dl.dll_name_off = kimp.size();
      kimp.insert(kimp.end(), dll.begin(), dll.end());
      kimp.push_back(0);
      if (kimp.size() % 2 != 0) kimp.push_back(0);
      for (const auto& fn : funcs) {
        if (kimp.size() % 2 != 0) kimp.push_back(0);
        dl.ibn_offs.push_back(kimp.size());
        kimp.push_back(0);
        kimp.push_back(0);  // Hint = 0
        kimp.insert(kimp.end(), fn.begin(), fn.end());
        kimp.push_back(0);
      }
      dll_layouts.push_back(std::move(dl));
    }

    while (kimp.size() % 16 != 0)
      kimp.push_back(0xCC);
    const size_t thunks_off = kimp.size();
    kimp.resize(kimp.size() + thunk_reqs.size() * 8, 0xCC);

    LIEF::PE::Section kimp_sec(".kimp");
    kimp_sec.characteristics(static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::CNT_CODE) |
                             static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::CNT_INITIALIZED_DATA) |
                             static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::MEM_EXECUTE) |
                             static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::MEM_READ) |
                             static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::MEM_WRITE));
    kimp_sec.virtual_size(static_cast<uint32_t>(kimp.size()));
    kimp_sec.sizeof_raw_data(static_cast<uint32_t>(align_up(kimp.size(), 0x200)));
    kimp_sec.content(kimp);
    LIEF::PE::Section* added_kimp = pe->add_section(kimp_sec);
    if (!added_kimp) {
      throw std::runtime_error("PEPatcher: LIEF failed to add .kimp section");
    }
    const uint32_t kimp_rva = added_kimp->virtual_address();

    // Patch RVAs inside `.kimp` import descriptors, ILT, and IAT
    for (size_t di = 0; di < dll_layouts.size(); ++di) {
      const auto& dl = dll_layouts[di];
      uint32_t ilt_rva = kimp_rva + static_cast<uint32_t>(dl.ilt_off);
      uint32_t iat_rva = kimp_rva + static_cast<uint32_t>(dl.iat_off);
      uint32_t name_rva = kimp_rva + static_cast<uint32_t>(dl.dll_name_off);
      size_t doff = new_descs_off + di * 20;
      std::memcpy(kimp.data() + doff + 0, &ilt_rva, 4);
      std::memcpy(kimp.data() + doff + 12, &name_rva, 4);
      std::memcpy(kimp.data() + doff + 16, &iat_rva, 4);

      for (size_t fi = 0; fi < dl.funcs.size(); ++fi) {
        uint64_t ibn_rva = kimp_rva + static_cast<uint32_t>(dl.ibn_offs[fi]);
        std::memcpy(kimp.data() + dl.ilt_off + fi * ptr_sz, &ibn_rva, ptr_sz);
        std::memcpy(kimp.data() + dl.iat_off + fi * ptr_sz, &ibn_rva, ptr_sz);
        VA iat_va = image_base + iat_rva + fi * ptr_sz;
        register_import_iat(dl.dll, dl.funcs[fi], iat_va);
      }
    }

    // Emit 6-byte `jmp [__imp_<Name>]` thunks for every requested import (deduplicated by IAT VA)
    std::unordered_map<VA, VA> iat_to_thunk_va;
    size_t emitted_thunks = 0;
    for (const auto& req : thunk_reqs) {
      bool ambiguous = false;
      auto iat_opt = lookup_import_iat(req.lookup_key, &ambiguous);
      if (ambiguous) {
        throw std::runtime_error("PEPatcher: ambiguous bare import '" + req.lookup_key +
                                 "' exists in multiple DLLs; specify '<dll>!<name>'");
      }
      if (!iat_opt) {
        throw std::runtime_error("PEPatcher: import '" + req.lookup_key +
                                 "' not found in PE IAT (add it via add_imports)");
      }
      VA iat_va = *iat_opt;
      VA thunk_va = 0;
      if (auto it = iat_to_thunk_va.find(iat_va); it != iat_to_thunk_va.end()) {
        thunk_va = it->second;
      } else {
        size_t toff = thunks_off + emitted_thunks * 8;
        ++emitted_thunks;
        thunk_va = image_base + kimp_rva + toff;
        kimp[toff] = 0xFF;
        kimp[toff + 1] = 0x25;
        if (arch == Arch::X86_64) {
          int32_t disp = checked_rel32(iat_va, thunk_va + 6, 0, "kimp IAT thunk");
          std::memcpy(kimp.data() + toff + 2, &disp, 4);
        } else {
          uint32_t abs32 = static_cast<uint32_t>(iat_va);
          std::memcpy(kimp.data() + toff + 2, &abs32, 4);
          new_base_relocs.emplace_back(static_cast<uint32_t>(kimp_rva + toff + 2),
                                       LIEF::PE::RelocationEntry::BASE_TYPES::HIGHLOW);
        }
        iat_to_thunk_va[iat_va] = thunk_va;
      }
      report.import_iat_vas[req.report_key] = iat_va;
      report.import_thunk_vas[req.report_key] = thunk_va;
      if (!req.bare_alias.empty()) {
        auto bare_it = bare_iat_map.find(req.bare_alias);
        if (bare_it != bare_iat_map.end() && bare_it->second.has_value()) {
          report.import_iat_vas[req.bare_alias] = iat_va;
          report.import_thunk_vas[req.bare_alias] = thunk_va;
        }
      }
    }

    added_kimp->content(kimp);
    if (!new_dll_imports.empty()) {
      if (auto* dd = pe->data_directory(LIEF::PE::DataDirectory::TYPES::IMPORT_TABLE)) {
        dd->RVA(kimp_rva);
        dd->size(desc_table_sz);
      }
    }
  }

  if (!specs.empty()) {
    // Parsed representation of each COFF object laid out inside `.karyo`
    struct ObjectLayout {
      std::unique_ptr<llvm::MemoryBuffer> mem_buf;
      std::unique_ptr<llvm::object::COFFObjectFile> coff;
      std::unordered_map<int32_t, size_t> sec_offsets;
      std::unordered_map<std::string, size_t> local_sym_offsets;
      size_t entry_offset = 0;
      size_t code_size = 0;
      bool has_shim = false;
      size_t shim_offset = 0;
      size_t shim_size = 0;
    };

    std::vector<ObjectLayout> layouts;
    layouts.reserve(specs.size());
    std::vector<uint8_t> karyo_buf;

    // Map from IAT name -> offset of generated 6-byte `jmp [iat]` thunk inside karyo_buf
    std::unordered_map<std::string, size_t> iat_thunk_offsets;

    const size_t proto_shim_size = build_raw_state_shim(arch, 0x10000, 0x10100).size();
    bool has_writable_coff_sec = false;
    size_t max_coff_align = 16;

    // Pass 1: Parse COFF objects and lay out all sections + optional ABI shims + IAT thunks
    for (const auto& spec : specs) {
      ObjectLayout lay;
      lay.mem_buf = llvm::MemoryBuffer::getMemBufferCopy(
          llvm::StringRef(reinterpret_cast<const char*>(spec.coff_object.data()), spec.coff_object.size()));
      auto expected = llvm::object::COFFObjectFile::create(lay.mem_buf->getMemBufferRef());
      if (!expected) {
        throw std::runtime_error("PEPatcher: failed to parse COFF object: " + llvm::toString(expected.takeError()));
      }
      lay.coff = std::move(*expected);

      size_t obj_start = align_up(karyo_buf.size(), 16);
      karyo_buf.resize(obj_start, 0xCC);
      std::optional<size_t> first_text_off;

      for (const llvm::object::SectionRef& sec : lay.coff->sections()) {
        const auto* csec = lay.coff->getCOFFSection(sec);
        auto exp_name = sec.getName();
        llvm::StringRef sname = exp_name ? *exp_name : "";
        if (!should_keep_coff_section(sname, csec->Characteristics)) continue;

        if ((csec->Characteristics & llvm::COFF::IMAGE_SCN_MEM_WRITE) != 0 && csec->SizeOfRawData > 0) {
          has_writable_coff_sec = true;
        }
        size_t align = std::max<size_t>(16, sec.getAlignment().value());
        max_coff_align = std::max(max_coff_align, align);
        size_t sec_off = align_up(karyo_buf.size(), align);
        karyo_buf.resize(sec_off, 0x00);

        int32_t sec_id = static_cast<int32_t>(lay.coff->getSectionID(sec));
        lay.sec_offsets[sec_id] = sec_off;
        if (!first_text_off && (csec->Characteristics & llvm::COFF::IMAGE_SCN_CNT_CODE)) {
          first_text_off = sec_off;
        }

        if (csec->Characteristics & llvm::COFF::IMAGE_SCN_CNT_UNINITIALIZED_DATA) {
          karyo_buf.resize(sec_off + csec->SizeOfRawData, 0x00);
        } else {
          auto exp_contents = sec.getContents();
          if (!exp_contents) {
            throw std::runtime_error("PEPatcher: failed reading COFF section contents");
          }
          llvm::StringRef data = *exp_contents;
          karyo_buf.insert(karyo_buf.end(), data.bytes_begin(), data.bytes_end());
        }
      }

      lay.code_size = karyo_buf.size() - obj_start;

      // Collect defined symbols, allocate COMMON symbols, & reserve IAT thunks for external imports
      for (const llvm::object::SymbolRef& sym : lay.coff->symbols()) {
        auto csym = lay.coff->getCOFFSymbol(sym);
        auto exp_nm = sym.getName();
        if (!exp_nm) {
          llvm::consumeError(exp_nm.takeError());
          continue;
        }
        std::string sname = exp_nm->str();
        int32_t sec_num = csym.getSectionNumber();
        if (sec_num > 0 && lay.sec_offsets.contains(sec_num)) {
          size_t sym_off = lay.sec_offsets[sec_num] + csym.getValue();
          lay.local_sym_offsets[sname] = sym_off;
          lay.local_sym_offsets.try_emplace(demangle_coff_symbol(sname, arch), sym_off);
        } else if (sec_num == 0 && csym.getValue() > 0) {
          // COFF COMMON (tentative BSS) symbol: allocate zero-initialized writable storage
          size_t comm_off = align_up(karyo_buf.size(), 16);
          karyo_buf.resize(comm_off + csym.getValue(), 0x00);
          lay.local_sym_offsets[sname] = comm_off;
          lay.local_sym_offsets.try_emplace(demangle_coff_symbol(sname, arch), comm_off);
          has_writable_coff_sec = true;
        } else if (sec_num == 0) {
          std::string clean = demangle_coff_symbol(sname, arch);
          static constexpr llvm::StringLiteral kIatPrefix("__karyo_iat_");
          if (clean.rfind(kIatPrefix.data(), 0) == 0) {
            clean = clean.substr(kIatPrefix.size());
          }
          bool ambig = false;
          auto iat_opt = lookup_import_iat(clean, &ambig);
          if (ambig) {
            throw std::runtime_error("PEPatcher: ambiguous bare import '" + clean +
                                     "' referenced by COFF symbol; multiple DLLs export this name");
          }
          if (iat_opt.has_value() && !iat_thunk_offsets.contains(clean)) {
            size_t thunk_off = align_up(karyo_buf.size(), 8);
            karyo_buf.resize(thunk_off + 6, 0xCC);
            iat_thunk_offsets[clean] = thunk_off;
          }
        }
      }

      // Resolve entry symbol offset inside this COFF object
      std::string entry_demangled =
          spec.symbol_name.empty() ? std::string() : demangle_coff_symbol(spec.symbol_name, arch);
      if (!spec.symbol_name.empty() && lay.local_sym_offsets.contains(spec.symbol_name)) {
        lay.entry_offset = lay.local_sym_offsets[spec.symbol_name];
      } else if (!entry_demangled.empty() && lay.local_sym_offsets.contains(entry_demangled)) {
        lay.entry_offset = lay.local_sym_offsets[entry_demangled];
      } else if (first_text_off) {
        lay.entry_offset = *first_text_off;
      } else {
        throw std::runtime_error("PEPatcher: COFF object contains no executable .text section");
      }

      if (spec.use_raw_state_shim) {
        lay.has_shim = true;
        lay.shim_offset = align_up(karyo_buf.size(), 16);
        lay.shim_size = proto_shim_size;
        karyo_buf.resize(lay.shim_offset + lay.shim_size, 0xCC);
      }

      layouts.push_back(std::move(lay));
    }

    if (karyo_buf.empty()) {
      karyo_buf.resize(16, 0xCC);
    }

    // Reserve tiny helper stubs in `.karyo` for MSVC `__chkstk`, `karyo.intrinsic.*`, and `karyo.call_indirect`
    const size_t chkstk_stub_off = align_up(karyo_buf.size(), 8);
    karyo_buf.resize(chkstk_stub_off, 0xCC);
    if (arch == Arch::X86_64) {
      // Win64 `__chkstk`: RAX = requested bytes; probe every 4KB down to (caller_rsp - RAX),
      // preserving RAX, RSP, R10, R11.
      karyo_buf.insert(karyo_buf.end(), {
                                            0x48, 0x83, 0xEC, 0x10,        // sub rsp, 16
                                            0x4C, 0x89, 0x14, 0x24,        // mov [rsp], r10
                                            0x4C, 0x89, 0x5C, 0x24, 0x08,  // mov [rsp+8], r11
                                            0x4C, 0x8D, 0x5C, 0x24, 0x18,  // lea r11, [rsp+24]
                                            0x4D, 0x89, 0xDA,              // mov r10, r11
                                            0x49, 0x29, 0xC2,              // sub r10, rax
                                            0x73, 0x03,                    // jae .loop
                                            0x45, 0x31, 0xD2,              // xor r10d, r10d
                                            // .loop:
                                            0x49, 0x81, 0xEB, 0x00, 0x10, 0x00, 0x00,  // sub r11, 0x1000
                                            0x72, 0x0B,                                // jb .done
                                            0x4D, 0x39, 0xD3,                          // cmp r11, r10
                                            0x76, 0x06,                                // jbe .done
                                            0x41, 0xF6, 0x03, 0x00,                    // test byte ptr [r11], 0
                                            0xEB, 0xEC,                                // jmp .loop
                                            // .done:
                                            0x48, 0x85, 0xC0,        // test rax, rax
                                            0x74, 0x04,              // jz .ret
                                            0x41, 0xF6, 0x02, 0x00,  // test byte ptr [r10], 0
                                            // .ret:
                                            0x4C, 0x8B, 0x14, 0x24,        // mov r10, [rsp]
                                            0x4C, 0x8B, 0x5C, 0x24, 0x08,  // mov r11, [rsp+8]
                                            0x48, 0x83, 0xC4, 0x10,        // add rsp, 16
                                            0xC3                           // ret
                                        });
    } else {
      // Win32 `_chkstk` / `_alloca_probe`: EAX = requested bytes; probe every 4KB,
      // allocate ESP = caller_esp - EAX, preserve ECX, and jump to return address.
      karyo_buf.insert(karyo_buf.end(), {
                                            0x51,                    // push ecx
                                            0x8D, 0x4C, 0x24, 0x08,  // lea ecx, [esp+8]
                                            // .loop:
                                            0x3D, 0x00, 0x10, 0x00, 0x00,        // cmp eax, 0x1000
                                            0x72, 0x0F,                          // jb .last
                                            0x81, 0xE9, 0x00, 0x10, 0x00, 0x00,  // sub ecx, 0x1000
                                            0x85, 0x01,                          // test [ecx], eax
                                            0x2D, 0x00, 0x10, 0x00, 0x00,        // sub eax, 0x1000
                                            0xEB, 0xEA,                          // jmp .loop
                                            // .last:
                                            0x29, 0xC1,        // sub ecx, eax
                                            0x85, 0x01,        // test [ecx], eax
                                            0x89, 0xE0,        // mov eax, esp
                                            0x89, 0xCC,        // mov esp, ecx
                                            0x8B, 0x08,        // mov ecx, [eax]
                                            0x8B, 0x40, 0x04,  // mov eax, [eax+4]
                                            0xFF, 0xE0         // jmp eax
                                        });
    }

    const size_t swi_stub_off = align_up(karyo_buf.size(), 8);
    karyo_buf.resize(swi_stub_off, 0xCC);
    karyo_buf.push_back(0xCC);  // int3
    karyo_buf.push_back(0xC3);  // ret

    const size_t fastfail_stub_off = align_up(karyo_buf.size(), 8);
    karyo_buf.resize(fastfail_stub_off, 0xCC);
    if (arch == Arch::X86_64) {
      karyo_buf.insert(karyo_buf.end(), {0xCD, 0x29});  // int 0x29 (RCX already holds code)
    } else {
      karyo_buf.insert(karyo_buf.end(), {0x8B, 0x4C, 0x24, 0x04,  // mov ecx, [esp+4]
                                         0xCD, 0x29});            // int 0x29
    }

    const size_t intr_stub_off = align_up(karyo_buf.size(), 8);
    karyo_buf.resize(intr_stub_off, 0xCC);
    karyo_buf.insert(karyo_buf.end(), {0x31, 0xC0, 0xC3});  // xor eax, eax; ret

    const size_t call_ind_stub_off = align_up(karyo_buf.size(), 8);
    karyo_buf.resize(call_ind_stub_off, 0xCC);
    if (arch == Arch::X86_64) {
      // Win64 `@karyo.call_indirect(target, rcx, rdx, r8, r9)`: shift args and `jmp rax`
      karyo_buf.insert(karyo_buf.end(), {0x48, 0x89, 0xC8,              // mov rax, rcx
                                         0x48, 0x89, 0xD1,              // mov rcx, rdx
                                         0x4C, 0x89, 0xC2,              // mov rdx, r8
                                         0x4D, 0x89, 0xC8,              // mov r8, r9
                                         0x4C, 0x8B, 0x4C, 0x24, 0x28,  // mov r9, [rsp+0x28]
                                         0xFF, 0xE0});                  // jmp rax
    } else {
      // x86 `@karyo.call_indirect(target, ecx, edx, ...)`:
      // Tail-jump via `mov eax, [esp+4]; mov ecx, [esp+8]; mov edx, [esp+12]; jmp eax`
      // so the callee sees the caller's return address directly on top of the stack.
      karyo_buf.insert(karyo_buf.end(), {0x8B, 0x44, 0x24, 0x04,  // mov eax, [esp+4]
                                         0x8B, 0x4C, 0x24, 0x08,  // mov ecx, [esp+8]
                                         0x8B, 0x54, 0x24, 0x0C,  // mov edx, [esp+12]
                                         0xFF, 0xE0});            // jmp eax
    }

    // Scalar float truncation helper. MSVC lowers `llvm.trunc.f64/f32` to a libcall named `trunc`.
    size_t memcpy_stub_off = 0;
    size_t memset_stub_off = 0;
    memcpy_stub_off = align_up(karyo_buf.size(), 8);
    karyo_buf.resize(memcpy_stub_off, 0xCC);
    if (arch == Arch::X86_64) {
      karyo_buf.insert(karyo_buf.end(), {0x57, 0x56,                    // push rdi; push rsi
                                         0x48, 0x89, 0xC8,              // mov rax, rcx
                                         0x48, 0x89, 0xCF,              // mov rdi, rcx
                                         0x48, 0x89, 0xD6,              // mov rsi, rdx
                                         0x4C, 0x89, 0xC1,              // mov rcx, r8
                                         0x4D, 0x85, 0xC0,              // test r8, r8
                                         0x74, 0x18,                    // jz +0x18 (done)
                                         0x48, 0x39, 0xF7,              // cmp rdi, rsi
                                         0x77, 0x05,                    // ja +5 (backward)
                                         0xFC, 0xF3, 0xA4,              // cld; rep movsb
                                         0xEB, 0x0E,                    // jmp +0x0e (done)
                                         0x48, 0x8D, 0x7C, 0x0F, 0xFF,  // lea rdi, [rdi+rcx-1]
                                         0x48, 0x8D, 0x74, 0x0E, 0xFF,  // lea rsi, [rsi+rcx-1]
                                         0xFD, 0xF3, 0xA4, 0xFC,        // std; rep movsb; cld
                                         0x5E, 0x5F, 0xC3});            // pop rsi; pop rdi; ret
    } else {
      karyo_buf.insert(karyo_buf.end(), {0x57, 0x56,              // push edi; push esi
                                         0x8B, 0x7C, 0x24, 0x0C,  // mov edi, [esp+12]
                                         0x8B, 0x74, 0x24, 0x10,  // mov esi, [esp+16]
                                         0x8B, 0x4C, 0x24, 0x14,  // mov ecx, [esp+20]
                                         0x89, 0xF8,              // mov eax, edi
                                         0x85, 0xC9,              // test ecx, ecx
                                         0x74, 0x15,              // jz +0x15 (done)
                                         0x39, 0xF7,              // cmp edi, esi
                                         0x77, 0x05,              // ja +5 (backward)
                                         0xFC, 0xF3, 0xA4,        // cld; rep movsb
                                         0xEB, 0x0C,              // jmp +0x0c (done)
                                         0x8D, 0x7C, 0x0F, 0xFF,  // lea edi, [edi+ecx-1]
                                         0x8D, 0x74, 0x0E, 0xFF,  // lea esi, [esi+ecx-1]
                                         0xFD, 0xF3, 0xA4, 0xFC,  // std; rep movsb; cld
                                         0x5E, 0x5F, 0xC3});      // pop esi; pop edi; ret
    }

    memset_stub_off = align_up(karyo_buf.size(), 8);
    karyo_buf.resize(memset_stub_off, 0xCC);
    if (arch == Arch::X86_64) {
      karyo_buf.insert(
          karyo_buf.end(),
          {
              0x57,                          // push rdi
              0x49, 0x89, 0xC9,              // mov r9, rcx          // KARYO-ALLOW: PEPatcher runtime memset stub
              0x48, 0x89, 0xCF,              // mov rdi, rcx         // KARYO-ALLOW: PEPatcher runtime memset stub
              0x0F, 0xB6, 0xC2,              // movzx eax, dl        // KARYO-ALLOW: PEPatcher runtime memset stub
              0x49, 0xBA, 0x01, 0x01, 0x01,  // mov r10, imm64 lo // KARYO-ALLOW: PEPatcher runtime memset stub
              0x01, 0x01, 0x01, 0x01, 0x01,  // mov r10, imm64 hi // KARYO-ALLOW: PEPatcher runtime memset stub
              0x49, 0x0F, 0xAF, 0xC2,        // imul rax, r10        // KARYO-ALLOW: PEPatcher runtime memset stub
              0x4C, 0x89, 0xC1,              // mov rcx, r8          // KARYO-ALLOW: PEPatcher runtime memset stub
              0x48, 0xC1, 0xE9, 0x03,        // shr rcx, 3           // KARYO-ALLOW: PEPatcher runtime memset stub
              0xFC,                          // cld
              0xF3, 0x48, 0xAB,              // rep stosq            // KARYO-ALLOW: PEPatcher runtime memset stub
              0x44, 0x89, 0xC1,              // mov ecx, r8d         // KARYO-ALLOW: PEPatcher runtime memset stub
              0x83, 0xE1, 0x07,              // and ecx, 7           // KARYO-ALLOW: PEPatcher runtime memset stub
              0xF3, 0xAA,                    // rep stosb
              0x4C, 0x89, 0xC8,              // mov rax, r9          // KARYO-ALLOW: PEPatcher runtime memset stub
              0x5F, 0xC3,                    // pop rdi; ret
          });
    } else {
      karyo_buf.insert(
          karyo_buf.end(),
          {
              0x57,                          // push edi
              0x8B, 0x7C, 0x24, 0x08,        // mov edi, [esp+8]          // KARYO-ALLOW: PEPatcher runtime memset stub
              0x0F, 0xB6, 0x44, 0x24, 0x0C,  // movzx eax, byte [esp+12]  // KARYO-ALLOW: PEPatcher runtime memset stub
              0x69, 0xC0, 0x01, 0x01, 0x01,  // imul eax, 0x01010101 // KARYO-ALLOW: PEPatcher runtime memset stub
              0x01,                          // imm32 hi byte        // KARYO-ALLOW: PEPatcher runtime memset stub
              0x8B, 0x54, 0x24, 0x10,        // mov edx, [esp+16]         // KARYO-ALLOW: PEPatcher runtime memset stub
              0x89, 0xD1,                    // mov ecx, edx
              0xC1, 0xE9, 0x02,              // shr ecx, 2                // KARYO-ALLOW: PEPatcher runtime memset stub
              0xFC,                          // cld
              0xF3, 0xAB,                    // rep stosd
              0x89, 0xD1,                    // mov ecx, edx
              0x83, 0xE1, 0x03,              // and ecx, 3                // KARYO-ALLOW: PEPatcher runtime memset stub
              0xF3, 0xAA,                    // rep stosb
              0x8B, 0x44, 0x24, 0x08,        // mov eax, [esp+8]          // KARYO-ALLOW: PEPatcher runtime memset stub
              0x5F, 0xC3,                    // pop edi; ret
          });
    }

    // Conditionally emit 128-bit (x64) or 64-bit (x86-32) division/remainder helper stubs
    // only when a COFF object references them (LLVM lowers wide sdiv/udiv/srem/urem to these).
    bool needs_div_helpers = false;
    for (const auto& lay : layouts) {
      for (const llvm::object::SymbolRef& sym : lay.coff->symbols()) {
        auto exp_nm = sym.getName();
        if (!exp_nm) {
          llvm::consumeError(exp_nm.takeError());
          continue;
        }
        llvm::StringRef nm = *exp_nm;
        if (nm == "__divti3" || nm == "__udivti3" || nm == "__modti3" || nm == "__umodti3" || nm == "__alldiv" ||
            nm == "__aulldiv" || nm == "__allrem" || nm == "__aullrem" || nm == "_alldiv" || nm == "_aulldiv" ||
            nm == "_allrem" || nm == "_aullrem") {
          needs_div_helpers = true;
          break;
        }
      }
      if (needs_div_helpers) break;
    }

    size_t div_helpers_off = 0;
    if (needs_div_helpers) {
      div_helpers_off = align_up(karyo_buf.size(), 16);
      karyo_buf.resize(div_helpers_off, 0xCC);
      if (arch == Arch::X86_64) {
        // Position-independent Win64 128-bit restoring division helpers (args in [rcx]/[rdx], ret in xmm0):
        //   +0x00: udivmod128 (internal)
        //   +0x31: __udivti3
        //   +0x53: __umodti3
        //   +0x75: __divti3
        //   +0xD8: __modti3
        karyo_buf.insert(
            karyo_buf.end(),
            {
                0x31, 0xD2, 0x45, 0x31, 0xDB, 0xB9, 0x80, 0x00, 0x00, 0x00, 0x48, 0xD1, 0xE0, 0x49, 0xD1, 0xD0, 0x48,
                0xD1, 0xD2, 0x49, 0xD1, 0xD3, 0x4D, 0x39, 0xD3, 0x72, 0x11, 0x77, 0x05, 0x4C, 0x39, 0xCA, 0x72, 0x0A,
                0x4C, 0x29, 0xCA, 0x4D, 0x19, 0xD3, 0x48, 0x83, 0xC8, 0x01, 0xFF, 0xC9, 0x75, 0xDA, 0xC3, 0x48, 0x8B,
                0x01, 0x4C, 0x8B, 0x41, 0x08, 0x4C, 0x8B, 0x0A, 0x4C, 0x8B, 0x52, 0x08, 0xE8, 0xBC, 0xFF, 0xFF, 0xFF,
                0x66, 0x48, 0x0F, 0x6E, 0xC0, 0x66, 0x49, 0x0F, 0x6E, 0xC8, 0x66, 0x0F, 0x6C, 0xC1, 0xC3, 0x48, 0x8B,
                0x01, 0x4C, 0x8B, 0x41, 0x08, 0x4C, 0x8B, 0x0A, 0x4C, 0x8B, 0x52, 0x08, 0xE8, 0x9A, 0xFF, 0xFF, 0xFF,
                0x66, 0x48, 0x0F, 0x6E, 0xC2, 0x66, 0x49, 0x0F, 0x6E, 0xCB, 0x66, 0x0F, 0x6C, 0xC1, 0xC3, 0x53, 0x48,
                0x8B, 0x01, 0x4C, 0x8B, 0x41, 0x08, 0x4C, 0x8B, 0x0A, 0x4C, 0x8B, 0x52, 0x08, 0x4C, 0x89, 0xC3, 0x4C,
                0x31, 0xD3, 0x4D, 0x85, 0xC0, 0x79, 0x0E, 0x48, 0xF7, 0xD0, 0x49, 0xF7, 0xD0, 0x48, 0x83, 0xC0, 0x01,
                0x49, 0x83, 0xD0, 0x00, 0x4D, 0x85, 0xD2, 0x79, 0x0E, 0x49, 0xF7, 0xD1, 0x49, 0xF7, 0xD2, 0x49, 0x83,
                0xC1, 0x01, 0x49, 0x83, 0xD2, 0x00, 0xE8, 0x4B, 0xFF, 0xFF, 0xFF, 0x48, 0x85, 0xDB, 0x79, 0x0E, 0x48,
                0xF7, 0xD0, 0x49, 0xF7, 0xD0, 0x48, 0x83, 0xC0, 0x01, 0x49, 0x83, 0xD0, 0x00, 0x66, 0x48, 0x0F, 0x6E,
                0xC0, 0x66, 0x49, 0x0F, 0x6E, 0xC8, 0x66, 0x0F, 0x6C, 0xC1, 0x5B, 0xC3, 0x53, 0x48, 0x8B, 0x01, 0x4C,
                0x8B, 0x41, 0x08, 0x4C, 0x8B, 0x0A, 0x4C, 0x8B, 0x52, 0x08, 0x4C, 0x89, 0xC3, 0x4D, 0x85, 0xC0, 0x79,
                0x0E, 0x48, 0xF7, 0xD0, 0x49, 0xF7, 0xD0, 0x48, 0x83, 0xC0, 0x01, 0x49, 0x83, 0xD0, 0x00, 0x4D, 0x85,
                0xD2, 0x79, 0x0E, 0x49, 0xF7, 0xD1, 0x49, 0xF7, 0xD2, 0x49, 0x83, 0xC1, 0x01, 0x49, 0x83, 0xD2, 0x00,
                0xE8, 0xEB, 0xFE, 0xFF, 0xFF, 0x48, 0x85, 0xDB, 0x79, 0x0E, 0x48, 0xF7, 0xD2, 0x49, 0xF7, 0xD3, 0x48,
                0x83, 0xC2, 0x01, 0x49, 0x83, 0xD3, 0x00, 0x66, 0x48, 0x0F, 0x6E, 0xC2, 0x66, 0x49, 0x0F, 0x6E, 0xCB,
                0x66, 0x0F, 0x6C, 0xC1, 0x5B, 0xC3,
            });
      } else {
        // Position-independent Win32 64-bit MSVC __stdcall (ret 16) restoring division helpers (ret in edx:eax):
        //   +0x00: udivmod64 (internal)
        //   +0x26: __aulldiv
        //   +0x46: __aullrem
        //   +0x6A: __alldiv
        //   +0xBA: __allrem
        karyo_buf.insert(
            karyo_buf.end(),
            {
                0x31, 0xDB, 0x31, 0xED, 0xB9, 0x40, 0x00, 0x00, 0x00, 0xD1, 0xE0, 0xD1, 0xD2, 0xD1, 0xD3, 0xD1, 0xD5,
                0x39, 0xFD, 0x72, 0x0D, 0x77, 0x04, 0x39, 0xF3, 0x72, 0x07, 0x29, 0xF3, 0x19, 0xFD, 0x83, 0xC8, 0x01,
                0x49, 0x75, 0xE4, 0xC3, 0x53, 0x56, 0x57, 0x55, 0x8B, 0x44, 0x24, 0x14, 0x8B, 0x54, 0x24, 0x18, 0x8B,
                0x74, 0x24, 0x1C, 0x8B, 0x7C, 0x24, 0x20, 0xE8, 0xC1, 0xFF, 0xFF, 0xFF, 0x5D, 0x5F, 0x5E, 0x5B, 0xC2,
                0x10, 0x00, 0x53, 0x56, 0x57, 0x55, 0x8B, 0x44, 0x24, 0x14, 0x8B, 0x54, 0x24, 0x18, 0x8B, 0x74, 0x24,
                0x1C, 0x8B, 0x7C, 0x24, 0x20, 0xE8, 0xA1, 0xFF, 0xFF, 0xFF, 0x89, 0xD8, 0x89, 0xEA, 0x5D, 0x5F, 0x5E,
                0x5B, 0xC2, 0x10, 0x00, 0x53, 0x56, 0x57, 0x55, 0x8B, 0x44, 0x24, 0x14, 0x8B, 0x54, 0x24, 0x18, 0x8B,
                0x74, 0x24, 0x1C, 0x8B, 0x7C, 0x24, 0x20, 0x89, 0xD1, 0x31, 0xF9, 0x51, 0x85, 0xD2, 0x79, 0x0A, 0xF7,
                0xD0, 0xF7, 0xD2, 0x83, 0xC0, 0x01, 0x83, 0xD2, 0x00, 0x85, 0xFF, 0x79, 0x0A, 0xF7, 0xD6, 0xF7, 0xD7,
                0x83, 0xC6, 0x01, 0x83, 0xD7, 0x00, 0xE8, 0x5C, 0xFF, 0xFF, 0xFF, 0x59, 0x85, 0xC9, 0x79, 0x0A, 0xF7,
                0xD0, 0xF7, 0xD2, 0x83, 0xC0, 0x01, 0x83, 0xD2, 0x00, 0x5D, 0x5F, 0x5E, 0x5B, 0xC2, 0x10, 0x00, 0x53,
                0x56, 0x57, 0x55, 0x8B, 0x44, 0x24, 0x14, 0x8B, 0x54, 0x24, 0x18, 0x8B, 0x74, 0x24, 0x1C, 0x8B, 0x7C,
                0x24, 0x20, 0x52, 0x85, 0xD2, 0x79, 0x0A, 0xF7, 0xD0, 0xF7, 0xD2, 0x83, 0xC0, 0x01, 0x83, 0xD2, 0x00,
                0x85, 0xFF, 0x79, 0x0A, 0xF7, 0xD6, 0xF7, 0xD7, 0x83, 0xC6, 0x01, 0x83, 0xD7, 0x00, 0xE8, 0x10, 0xFF,
                0xFF, 0xFF, 0x89, 0xD8, 0x89, 0xEA, 0x59, 0x85, 0xC9, 0x79, 0x0A, 0xF7, 0xD0, 0xF7, 0xD2, 0x83, 0xC0,
                0x01, 0x83, 0xD2, 0x00, 0x5D, 0x5F, 0x5E, 0x5B, 0xC2, 0x10, 0x00,
            });
      }
    }

    // Pass 2: Place code either in a wiped executable range (GT-style in-place patch) or, when no
    // wipe range is given, in a dedicated section. In-place placement keeps the PE layout as-is.
    LIEF::PE::Section* added_sec = nullptr;
    LIEF::PE::Section* text_sec = nullptr;
    size_t text_off = 0;
    VA karyo_va = 0;

    size_t new_pdata_count = 0;
    for (const auto& lay : layouts) {
      for (const llvm::object::SectionRef& sec : lay.coff->sections()) {
        auto exp_name = sec.getName();
        if (!exp_name || *exp_name != ".pdata") continue;
        const auto* csec = lay.coff->getCOFFSection(sec);
        new_pdata_count += csec->SizeOfRawData / 12;
      }
    }

    size_t total_needed = align_up(karyo_buf.size(), 4) + (surviving_pdata.size() + new_pdata_count * 2) * 12 + 16;
    bool placed_in_wipe = false;
    size_t chosen_wipe_avail = 0;

    if (!wipe_ranges.empty()) {
      for (const auto& [w_va, w_sz] : wipe_ranges) {
        if (w_va >= image_base && w_sz > 0) {
          VA place_va = align_up(w_va, max_coff_align);
          if (place_va < w_va + w_sz && (w_va + w_sz) - place_va >= total_needed) {
            LIEF::PE::Section* cand = pe->section_from_rva(place_va - image_base);
            const uint32_t req_chars =
                static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::MEM_EXECUTE) |
                (has_writable_coff_sec ? static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::MEM_WRITE) : 0u);
            if (cand != nullptr && (cand->characteristics() & req_chars) == req_chars) {
              VA cand_end = image_base + cand->virtual_address() +
                            std::max<size_t>(cand->virtual_size(), cand->sizeof_raw_data());
              if (place_va + total_needed <= cand_end) {
                text_sec = cand;
                text_off = static_cast<size_t>((place_va - image_base) - cand->virtual_address());
                karyo_va = place_va;
                chosen_wipe_avail = static_cast<size_t>((w_va + w_sz) - place_va);
                placed_in_wipe = true;
                break;
              }
            }
          }
        }
      }
    }

    if (!placed_in_wipe) {
      LIEF::PE::Section karyo_sec(".karyo");
      karyo_sec.content(karyo_buf);
      uint32_t karyo_chars = static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::CNT_CODE) |
                             static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::MEM_EXECUTE) |
                             static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::MEM_READ);
      if (has_writable_coff_sec) {
        karyo_chars |= static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::CNT_INITIALIZED_DATA) |
                       static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::MEM_WRITE);
      }
      karyo_sec.characteristics(karyo_chars);

      added_sec = pe->add_section(karyo_sec);
      if (!added_sec) {
        throw std::runtime_error("PEPatcher: LIEF failed to add .karyo section");
      }
      karyo_va = image_base + added_sec->virtual_address();
    }

    // Emit 6-byte IAT jump thunks (`FF 25 rel32` on x64, `FF 25 addr32` on x86)
    for (const auto& [imp_name, thunk_off] : iat_thunk_offsets) {
      auto iat_opt = lookup_import_iat(imp_name);
      if (!iat_opt) {
        throw std::runtime_error("PEPatcher: IAT entry missing for " + imp_name);
      }
      VA iat_va = *iat_opt;
      VA thunk_va = karyo_va + thunk_off;
      karyo_buf[thunk_off + 0] = 0xFF;
      karyo_buf[thunk_off + 1] = 0x25;
      if (arch == Arch::X86_64) {
        int32_t rel32 = checked_rel32(iat_va, thunk_va + 6, 0, "karyo IAT thunk");
        std::memcpy(karyo_buf.data() + thunk_off + 2, &rel32, 4);
      } else {
        uint32_t addr32 = static_cast<uint32_t>(iat_va);
        std::memcpy(karyo_buf.data() + thunk_off + 2, &addr32, 4);
        uint32_t rva = static_cast<uint32_t>((thunk_va + 2) - image_base);
        new_base_relocs.emplace_back(rva, LIEF::PE::RelocationEntry::BASE_TYPES::HIGHLOW);
      }
    }

    // Global symbol map across all patched functions (so patched fn A can call patched fn B)
    std::unordered_map<std::string, VA> global_syms;
    auto register_global_sym = [&](const std::string& name, VA addr) {
      global_syms[name] = addr;
      global_syms.try_emplace(demangle_coff_symbol(name, arch), addr);
    };
    for (const auto& spec : specs) {
      for (const auto& [k, v] : spec.extern_symbols) {
        register_global_sym(k, v);
      }
    }
    for (const auto& [k, v] : extra_symbols) {
      register_global_sym(k, v);
    }
    for (size_t i = 0; i < specs.size(); ++i) {
      VA fn_va = karyo_va + layouts[i].entry_offset;
      if (!specs[i].symbol_name.empty()) {
        register_global_sym(specs[i].symbol_name, fn_va);
      }
      // Also map `__karyo_va_<orig_hex>` for mutual calls? Keep `__karyo_va_*` pointing to
      // original VA (which itself gets detoured to the patched function) or directly to fn_va!
      std::ostringstream kv;
      kv << "__karyo_va_" << std::hex << specs[i].original_va;
      VA mapped_va = layouts[i].has_shim ? (karyo_va + layouts[i].shim_offset) : fn_va;
      register_global_sym(kv.str(), mapped_va);
    }

    // Pass 3: Resolve all COFF relocations & emit ABI shims
    report.output_path = "<memory>";
    report.karyo_section_va = karyo_va;
    report.karyo_section_size = static_cast<uint32_t>(karyo_buf.size());

    auto resolve_symbol_va = [&](const ObjectLayout& lay, const llvm::object::SymbolRef& sym) -> VA {
      auto csym = lay.coff->getCOFFSymbol(sym);
      int32_t sec_num = csym.getSectionNumber();
      if (sec_num > 0 && lay.sec_offsets.contains(sec_num)) {
        return karyo_va + lay.sec_offsets.at(sec_num) + csym.getValue();
      }
      if (sec_num == llvm::COFF::IMAGE_SYM_ABSOLUTE) {
        return static_cast<VA>(csym.getValue());
      }
      auto exp_nm = sym.getName();
      if (!exp_nm) {
        throw std::runtime_error("PEPatcher: unnamed external COFF symbol");
      }
      std::string sname = exp_nm->str();
      std::string unmangled = demangle_coff_symbol(sname, arch);
      if (sname == "__chkstk" || sname == "_chkstk" || sname == "___chkstk_ms" || sname == "__alloca_probe" ||
          sname == "_alloca_probe" || sname == "_alloca_probe_16" || unmangled == "_chkstk" ||
          unmangled == "_alloca_probe" || unmangled == "_alloca_probe_16") {
        return karyo_va + chkstk_stub_off;
      }
      if (unmangled == "karyo.call_indirect") {
        return karyo_va + call_ind_stub_off;
      }
      static constexpr llvm::StringLiteral kClobberRegPrefix("karyo.intrinsic.clobber_reg");
      static constexpr llvm::StringLiteral kKaryoIntrPrefix("karyo.intrinsic.");
      static constexpr llvm::StringLiteral kKaryoX86Prefix("karyo.x86.");
      if (unmangled == "karyo.jump_indirect" || unmangled == "karyo.intrinsic.unexplored" ||
          unmangled == "karyo.intrinsic.entry_reg" || unmangled.rfind(kClobberRegPrefix.data(), 0) == 0) {
        throw std::runtime_error("PEPatcher: refusing to patch incomplete COFF object referencing `" + unmangled + "`");
      }
      if (unmangled == "karyo.intrinsic.fastfail") {
        return karyo_va + fastfail_stub_off;
      }
      if (unmangled == "karyo.intrinsic.swi") {
        return karyo_va + swi_stub_off;
      }
      if (unmangled.rfind(kKaryoIntrPrefix.data(), 0) == 0 || unmangled.rfind(kKaryoX86Prefix.data(), 0) == 0) {
        return karyo_va + intr_stub_off;
      }
      if (auto it = lay.local_sym_offsets.find(sname); it != lay.local_sym_offsets.end()) {
        return karyo_va + it->second;
      }
      if (auto it = lay.local_sym_offsets.find(unmangled); it != lay.local_sym_offsets.end()) {
        return karyo_va + it->second;
      }
      if (auto it = global_syms.find(sname); it != global_syms.end()) {
        return it->second;
      }
      if (auto kva = parse_karyo_va_symbol(sname, arch)) {
        return *kva;
      }
      std::string clean = unmangled;
      static constexpr llvm::StringLiteral kIatPrefix("__karyo_iat_");
      if (clean.rfind(kIatPrefix.data(), 0) == 0) {
        clean = clean.substr(kIatPrefix.size());
      }
      if (auto it = iat_thunk_offsets.find(clean); it != iat_thunk_offsets.end()) {
        return karyo_va + it->second;
      }
      if (auto it = global_syms.find(clean); it != global_syms.end()) {
        return it->second;
      }
      if (clean == "memcpy" || clean == "memmove") {
        return karyo_va + memcpy_stub_off;
      }
      if (clean == "memset") {
        return karyo_va + memset_stub_off;
      }
      if (needs_div_helpers) {
        if (arch == Arch::X86_64) {
          if (sname == "__udivti3") return karyo_va + div_helpers_off + 0x31;
          if (sname == "__umodti3") return karyo_va + div_helpers_off + 0x53;
          if (sname == "__divti3") return karyo_va + div_helpers_off + 0x75;
          if (sname == "__modti3") return karyo_va + div_helpers_off + 0xD8;
        } else {
          if (sname == "__aulldiv" || unmangled == "_aulldiv") return karyo_va + div_helpers_off + 0x26;
          if (sname == "__aullrem" || unmangled == "_aullrem") return karyo_va + div_helpers_off + 0x46;
          if (sname == "__alldiv" || unmangled == "_alldiv") return karyo_va + div_helpers_off + 0x6A;
          if (sname == "__allrem" || unmangled == "_allrem") return karyo_va + div_helpers_off + 0xBA;
        }
      }
      throw std::runtime_error("PEPatcher: unresolved external symbol '" + sname + "'");
    };

    for (size_t i = 0; i < specs.size(); ++i) {
      const auto& spec = specs[i];
      auto& lay = layouts[i];
      uint32_t reloc_count = 0;

      for (const llvm::object::SectionRef& sec : lay.coff->sections()) {
        int32_t sec_id = static_cast<int32_t>(lay.coff->getSectionID(sec));
        auto sec_it = lay.sec_offsets.find(sec_id);
        if (sec_it == lay.sec_offsets.end()) continue;
        size_t sec_base_off = sec_it->second;

        for (const llvm::object::RelocationRef& rel : sec.relocations()) {
          const auto* crel = lay.coff->getCOFFRelocation(rel);
          auto sym_it = rel.getSymbol();
          if (sym_it == lay.coff->symbol_end()) {
            throw std::runtime_error("PEPatcher: COFF relocation without target symbol");
          }

          const bool is_abs_sym =
              (lay.coff->getCOFFSymbol(*sym_it).getSectionNumber() == llvm::COFF::IMAGE_SYM_ABSOLUTE);
          VA target_va = resolve_symbol_va(lay, *sym_it);
          size_t patch_off = sec_base_off + crel->VirtualAddress;
          VA patch_va = karyo_va + patch_off;
          uint16_t rtype = crel->Type;
          size_t reloc_width = (arch == Arch::X86_64 && rtype == llvm::COFF::IMAGE_REL_AMD64_ADDR64) ? 8 : 4;
          if (patch_off + reloc_width > karyo_buf.size()) {
            throw std::runtime_error("PEPatcher: COFF relocation offset out of bounds");
          }

          if (arch == Arch::X86_64) {
            if (rtype >= llvm::COFF::IMAGE_REL_AMD64_REL32 && rtype <= llvm::COFF::IMAGE_REL_AMD64_REL32_5) {
              int64_t extra = static_cast<int64_t>(rtype - llvm::COFF::IMAGE_REL_AMD64_REL32);
              int32_t addend = 0;
              std::memcpy(&addend, karyo_buf.data() + patch_off, 4);
              int32_t disp32 = checked_rel32(target_va, patch_va + 4 + static_cast<uint64_t>(extra), addend,
                                             "AMD64 COFF REL32 relocation");
              std::memcpy(karyo_buf.data() + patch_off, &disp32, 4);
            } else if (rtype == llvm::COFF::IMAGE_REL_AMD64_ADDR64) {
              int64_t addend = 0;
              std::memcpy(&addend, karyo_buf.data() + patch_off, 8);
              uint64_t val64 = static_cast<uint64_t>(static_cast<int64_t>(target_va) + addend);
              std::memcpy(karyo_buf.data() + patch_off, &val64, 8);
              if (!is_abs_sym) {
                uint32_t rva = static_cast<uint32_t>(patch_va - image_base);
                new_base_relocs.emplace_back(rva, LIEF::PE::RelocationEntry::BASE_TYPES::DIR64);
              }
            } else if (rtype == llvm::COFF::IMAGE_REL_AMD64_ADDR32NB) {
              int32_t addend = 0;
              std::memcpy(&addend, karyo_buf.data() + patch_off, 4);
              __int128 base_val = is_abs_sym ? static_cast<__int128>(target_va)
                                             : (static_cast<__int128>(target_va) - static_cast<__int128>(image_base));
              __int128 rva128 = base_val + static_cast<__int128>(addend);
              if (rva128 < 0 || rva128 > static_cast<__int128>(UINT32_MAX)) {
                throw std::runtime_error("PEPatcher: AMD64 ADDR32NB RVA out of 32-bit range");
              }
              uint32_t rva_val = static_cast<uint32_t>(rva128);
              std::memcpy(karyo_buf.data() + patch_off, &rva_val, 4);
            } else {
              throw std::runtime_error("PEPatcher: unsupported AMD64 COFF relocation type " + std::to_string(rtype));
            }
          } else {
            // Arch::X86 (i386 COFF)
            if (rtype == llvm::COFF::IMAGE_REL_I386_REL32) {
              int32_t addend = 0;
              std::memcpy(&addend, karyo_buf.data() + patch_off, 4);
              int32_t disp32 = checked_rel32(target_va, patch_va + 4, addend, "I386 COFF REL32 relocation");
              std::memcpy(karyo_buf.data() + patch_off, &disp32, 4);
            } else if (rtype == llvm::COFF::IMAGE_REL_I386_DIR32) {
              int32_t addend = 0;
              std::memcpy(&addend, karyo_buf.data() + patch_off, 4);
              __int128 val128 = static_cast<__int128>(target_va) + static_cast<__int128>(addend);
              if (val128 < 0 || val128 > static_cast<__int128>(UINT32_MAX)) {
                throw std::runtime_error("PEPatcher: I386 DIR32 address out of 32-bit range");
              }
              uint32_t val32 = static_cast<uint32_t>(val128);
              std::memcpy(karyo_buf.data() + patch_off, &val32, 4);
              if (!is_abs_sym) {
                uint32_t rva = static_cast<uint32_t>(patch_va - image_base);
                new_base_relocs.emplace_back(rva, LIEF::PE::RelocationEntry::BASE_TYPES::HIGHLOW);
              }
            } else if (rtype == llvm::COFF::IMAGE_REL_I386_DIR32NB) {
              int32_t addend = 0;
              std::memcpy(&addend, karyo_buf.data() + patch_off, 4);
              __int128 base_val = is_abs_sym ? static_cast<__int128>(target_va)
                                             : (static_cast<__int128>(target_va) - static_cast<__int128>(image_base));
              __int128 rva128 = base_val + static_cast<__int128>(addend);
              if (rva128 < 0 || rva128 > static_cast<__int128>(UINT32_MAX)) {
                throw std::runtime_error("PEPatcher: I386 DIR32NB RVA out of 32-bit range");
              }
              uint32_t rva_val = static_cast<uint32_t>(rva128);
              std::memcpy(karyo_buf.data() + patch_off, &rva_val, 4);
            } else {
              throw std::runtime_error("PEPatcher: unsupported I386 COFF relocation type " + std::to_string(rtype));
            }
          }
          ++reloc_count;
        }
      }

      VA fn_va = karyo_va + lay.entry_offset;
      VA detour_dest_va = fn_va;
      if (lay.has_shim) {
        VA shim_va = karyo_va + lay.shim_offset;
        auto shim_bytes = build_raw_state_shim(arch, shim_va, fn_va);
        if (shim_bytes.size() > lay.shim_size) {
          throw std::runtime_error("PEPatcher: shim exceeded reserved buffer size");
        }
        std::memcpy(karyo_buf.data() + lay.shim_offset, shim_bytes.data(), shim_bytes.size());
        detour_dest_va = shim_va;
      }

      // Write detour jump at `spec.original_va` inside its host PE section
      if (spec.original_va < image_base) {
        throw std::runtime_error("PEPatcher: original_va is below PE image_base");
      }
      uint64_t orig_rva = spec.original_va - image_base;
      LIEF::PE::Section* orig_sec = pe->section_from_rva(orig_rva);
      if (!orig_sec) {
        throw std::runtime_error("PEPatcher: original_va does not map to any PE section");
      }
      uint64_t off_in_sec = orig_rva - orig_sec->virtual_address();
      auto orig_span = orig_sec->content();
      std::vector<uint8_t> sec_bytes(orig_span.begin(), orig_span.end());

      // Prefer 5-byte `JMP rel32`; fall back to 14-byte `FF 25 00 00 00 00 <u64>` on x64 if >2GB
      std::vector<uint8_t> detour;
      __int128 rel = static_cast<__int128>(detour_dest_va) - (static_cast<__int128>(spec.original_va) + 5);
      if (rel >= static_cast<__int128>(INT32_MIN) && rel <= static_cast<__int128>(INT32_MAX)) {
        detour.resize(5);
        detour[0] = 0xE9;
        int32_t rel32 = static_cast<int32_t>(rel);
        std::memcpy(detour.data() + 1, &rel32, 4);
      } else if (arch == Arch::X86_64) {
        detour.resize(14);
        detour[0] = 0xFF;
        detour[1] = 0x25;
        uint32_t zero = 0;
        std::memcpy(detour.data() + 2, &zero, 4);
        std::memcpy(detour.data() + 6, &detour_dest_va, 8);
        new_base_relocs.emplace_back(static_cast<uint32_t>(orig_rva + 6), LIEF::PE::RelocationEntry::BASE_TYPES::DIR64);
      } else {
        throw std::runtime_error("PEPatcher: 32-bit detour jump out of range");
      }

      size_t write_len = std::max<size_t>(detour.size(), spec.pad_size);
      record_overwritten_va(spec.original_va, write_len);
      if (off_in_sec + write_len > sec_bytes.size()) {
        sec_bytes.resize(static_cast<size_t>(off_in_sec + write_len), 0xCC);
      }
      std::memset(sec_bytes.data() + off_in_sec, 0xCC, write_len);
      std::memcpy(sec_bytes.data() + off_in_sec, detour.data(), detour.size());
      orig_sec->content(sec_bytes);

      report.functions.push_back(PatchedFunctionRecord{
          spec.original_va,
          fn_va,
          detour_dest_va,
          static_cast<uint32_t>(lay.code_size),
          reloc_count,
      });
    }

    // Collect new COFF .pdata entries and subtract their intervals from any overlapping
    // surviving original .pdata entries so Windows RtlLookupFunctionEntry sees strictly
    // sorted, non-overlapping [begin, end) ranges (even when patching inside a monolithic .pdata).
    std::vector<std::array<uint32_t, 3>> new_rt_entries;
    for (auto& lay : layouts) {
      for (const llvm::object::SectionRef& sec : lay.coff->sections()) {
        auto exp_name = sec.getName();
        if (!exp_name || *exp_name != ".pdata") continue;
        int32_t sec_id = static_cast<int32_t>(lay.coff->getSectionID(sec));
        auto off_it = lay.sec_offsets.find(sec_id);
        if (off_it == lay.sec_offsets.end()) continue;
        const auto* csec = lay.coff->getCOFFSection(sec);
        size_t off = off_it->second;
        size_t sz = csec->SizeOfRawData;
        for (size_t e = 0; e + 12 <= sz; e += 12) {
          uint32_t begin = 0;
          uint32_t end = 0;
          uint32_t unwind = 0;
          std::memcpy(&begin, karyo_buf.data() + off + e, 4);
          std::memcpy(&end, karyo_buf.data() + off + e + 4, 4);
          std::memcpy(&unwind, karyo_buf.data() + off + e + 8, 4);
          if (begin == 0 && end == 0 && unwind == 0) continue;
          if (begin >= end) {
            throw std::runtime_error("PEPatcher: invalid generated .pdata RUNTIME_FUNCTION entry (begin >= end)");
          }
          new_rt_entries.push_back({begin, end, unwind});
        }
      }
    }

    std::sort(new_rt_entries.begin(), new_rt_entries.end());
    new_rt_entries.erase(std::unique(new_rt_entries.begin(), new_rt_entries.end()), new_rt_entries.end());
    for (size_t idx = 1; idx < new_rt_entries.size(); ++idx) {
      const auto& prev = new_rt_entries[idx - 1];
      const auto& cur = new_rt_entries[idx];
      if (prev[0] < cur[1] && cur[0] < prev[1]) {
        throw std::runtime_error("PEPatcher: overlapping generated .pdata RUNTIME_FUNCTION ranges");
      }
    }

    std::vector<std::array<uint32_t, 3>> split_surviving = surviving_pdata;
    for (const auto& ne : new_rt_entries) {
      uint32_t nb = ne[0];
      uint32_t nend = ne[1];
      std::vector<std::array<uint32_t, 3>> next_surviving;
      next_surviving.reserve(split_surviving.size() + 1);
      for (const auto& se : split_surviving) {
        uint32_t sb = se[0];
        uint32_t send = se[1];
        uint32_t su = se[2];
        if (send <= nb || sb >= nend) {
          next_surviving.push_back(se);
        } else if (sb < nb) {
          // Only preserve the prefix [sb, nb) whose start still matches `su`;
          // never fabricate a trailing [nend, send) entry because UNWIND_CODE offsets
          // inside `su` are relative to `sb`.
          next_surviving.push_back({sb, nb, su});
        }
      }
      split_surviving = std::move(next_surviving);
    }

    std::vector<std::array<uint32_t, 3>> combined_rt = std::move(split_surviving);
    combined_rt.insert(combined_rt.end(), new_rt_entries.begin(), new_rt_entries.end());
    std::sort(combined_rt.begin(), combined_rt.end());
    std::vector<std::array<uint32_t, 3>> rt_entries;
    rt_entries.reserve(combined_rt.size());
    for (auto cur : combined_rt) {
      if (cur[0] >= cur[1]) continue;
      if (!rt_entries.empty()) {
        const auto& prev = rt_entries.back();
        if (prev == cur) continue;
        if (prev[0] < cur[1] && cur[0] < prev[1]) {
          continue;
        }
      }
      rt_entries.push_back(cur);
    }

    if (arch == Arch::X86_64 && !rt_entries.empty()) {
      if (auto* dd = pe->data_directory(LIEF::PE::DataDirectory::TYPES::EXCEPTION_TABLE)) {
        size_t pdata_off = align_up(karyo_buf.size(), 4);
        karyo_buf.resize(pdata_off, 0xCC);
        for (const auto& e : rt_entries) {
          for (uint32_t v : e) {
            for (int b = 0; b < 4; ++b) {
              karyo_buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xFF));
            }
          }
        }
        dd->RVA(static_cast<uint32_t>((karyo_va + pdata_off) - image_base));
        dd->size(static_cast<uint32_t>(rt_entries.size() * 12));
        report.karyo_section_size = static_cast<uint32_t>(karyo_buf.size());
      }
    }

    if (text_sec && karyo_buf.size() > chosen_wipe_avail) {
      throw std::runtime_error("PEPatcher: karyo_buf size exceeds chosen wipe range available space");
    }

    // Add DIR64 (x64) / HIGHLOW (x86) base relocations for absolute image addresses in COFF code
    // sections so patched functions remain ASLR-safe when the image is rebased.
    std::unordered_set<uint32_t> reloc_rvas;
    for (const auto& [rva, _] : new_base_relocs)
      reloc_rvas.insert(rva);
    const uint64_t image_end = image_base + pe->virtual_size();
    {
      ZydisDecoder dec;
      ZydisDecoderInit(&dec, arch == Arch::X86_64 ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32,
                       arch == Arch::X86_64 ? ZYDIS_STACK_WIDTH_64 : ZYDIS_STACK_WIDTH_32);
      for (const auto& lay : layouts) {
        for (const llvm::object::SectionRef& sec : lay.coff->sections()) {
          const auto* csec = lay.coff->getCOFFSection(sec);
          if ((csec->Characteristics & llvm::COFF::IMAGE_SCN_CNT_CODE) == 0) continue;
          int32_t sec_id = static_cast<int32_t>(lay.coff->getSectionID(sec));
          auto off_it = lay.sec_offsets.find(sec_id);
          if (off_it == lay.sec_offsets.end()) continue;
          size_t sec_off = off_it->second;
          size_t sec_sz = csec->SizeOfRawData;
          size_t pos = 0;
          while (pos < sec_sz) {
            ZydisDecodedInstruction ins;
            ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT];
            if (ZYAN_SUCCESS(ZydisDecoderDecodeFull(&dec, karyo_buf.data() + sec_off + pos, sec_sz - pos, &ins, ops))) {
              if (arch == Arch::X86_64) {
                if (ins.mnemonic == ZYDIS_MNEMONIC_MOV && ins.operand_count_visible >= 2 &&
                    ops[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE && ops[1].size == 64 && ins.raw.imm[0].size == 64) {
                  uint64_t imm = ops[1].imm.value.u;
                  if (imm >= image_base && imm < image_end) {
                    size_t imm_off = sec_off + pos + ins.raw.imm[0].offset;
                    uint32_t rva = static_cast<uint32_t>((karyo_va + imm_off) - image_base);
                    if (reloc_rvas.insert(rva).second) {
                      new_base_relocs.emplace_back(rva, LIEF::PE::RelocationEntry::BASE_TYPES::DIR64);
                    }
                  }
                }
              } else if (image_base >= 0x10000) {
                for (uint8_t oi = 0; oi < ins.operand_count_visible; ++oi) {
                  if (ops[oi].type == ZYDIS_OPERAND_TYPE_IMMEDIATE && !ops[oi].imm.is_relative &&
                      ins.raw.imm[0].size == 32) {
                    uint64_t imm = ops[oi].imm.value.u & 0xFFFFFFFFULL;
                    if (imm >= image_base && imm < image_end) {
                      size_t imm_off = sec_off + pos + ins.raw.imm[0].offset;
                      uint32_t rva = static_cast<uint32_t>((karyo_va + imm_off) - image_base);
                      if (reloc_rvas.insert(rva).second) {
                        new_base_relocs.emplace_back(rva, LIEF::PE::RelocationEntry::BASE_TYPES::HIGHLOW);
                      }
                    }
                  } else if (ops[oi].type == ZYDIS_OPERAND_TYPE_MEMORY && ops[oi].mem.base == ZYDIS_REGISTER_NONE &&
                             ops[oi].mem.disp.has_displacement && ins.raw.disp.size == 32) {
                    uint64_t disp_u = static_cast<uint64_t>(ops[oi].mem.disp.value) & 0xFFFFFFFFULL;
                    if (disp_u >= image_base && disp_u < image_end) {
                      size_t disp_off = sec_off + pos + ins.raw.disp.offset;
                      uint32_t rva = static_cast<uint32_t>((karyo_va + disp_off) - image_base);
                      if (reloc_rvas.insert(rva).second) {
                        new_base_relocs.emplace_back(rva, LIEF::PE::RelocationEntry::BASE_TYPES::HIGHLOW);
                      }
                    }
                  }
                }
              }
              pos += ins.length;
            } else {
              pos += 1;
            }
          }
        }
      }
    }

    // Keep section sizes in sync and write the finalized buffer (code, stubs, `.pdata`).
    if (text_sec) {
      auto span = text_sec->content();
      std::vector<uint8_t> text_bytes(span.begin(), span.end());
      size_t need = text_off + karyo_buf.size();
      if (need > text_bytes.size()) text_bytes.resize(need, 0xCC);
      std::memcpy(text_bytes.data() + text_off, karyo_buf.data(), karyo_buf.size());
      text_sec->content(text_bytes);
      text_sec->virtual_size(std::max<uint32_t>(text_sec->virtual_size(), static_cast<uint32_t>(need)));
      text_sec->sizeof_raw_data(
          std::max<uint32_t>(text_sec->sizeof_raw_data(), static_cast<uint32_t>(align_up(need, 0x200))));
    } else {
      added_sec->virtual_size(static_cast<uint32_t>(karyo_buf.size()));
      added_sec->sizeof_raw_data(static_cast<uint32_t>(align_up(karyo_buf.size(), 0x200)));
      added_sec->content(karyo_buf);
    }
  }  // end if (!specs.empty())

  // Helper to write bytes directly into an existing LIEF PE section at `va`.
  auto write_pe_bytes = [&](VA va, const uint8_t* data, size_t len) -> bool {
    if (va < image_base || len == 0) return false;
    LIEF::PE::Section* sec = pe->section_from_rva(va - image_base);
    if (!sec) return false;
    size_t off = (va - image_base) - sec->virtual_address();
    auto span = sec->content();
    std::vector<uint8_t> sec_bytes(span.begin(), span.end());
    if (off + len > sec_bytes.size()) sec_bytes.resize(off + len, 0xCC);
    std::memcpy(sec_bytes.data() + off, data, len);
    sec->content(sec_bytes);
    return true;
  };

  // Apply arbitrary raw byte patches
  for (const auto& [va, bytes] : extras.raw_patches) {
    if (write_pe_bytes(va, bytes.data(), bytes.size())) {
      record_overwritten_va(va, bytes.size());
      ++report.raw_patches_applied;
    }
  }

  // Apply import call/wrapper rewrites (`va -> import_name`)
  for (const auto& [va, api_name] : extras.import_rewrites) {
    auto iat_opt = lookup_import_iat(api_name);
    auto it_thk = report.import_thunk_vas.find(api_name);
    if (!iat_opt || it_thk == report.import_thunk_vas.end()) continue;
    if (va < image_base) continue;
    LIEF::PE::Section* sec = pe->section_from_rva(va - image_base);
    if (!sec) continue;
    size_t off = (va - image_base) - sec->virtual_address();
    auto span = sec->content();
    if (off >= span.size()) continue;
    uint8_t op = span[off];
    if (op == 0xE8 || op == 0xE9) {
      int32_t disp = checked_rel32(it_thk->second, va + 5, 0, "import_rewrite call/jmp");
      uint8_t patch[4];
      std::memcpy(patch, &disp, 4);
      if (write_pe_bytes(va + 1, patch, 4)) {
        record_overwritten_va(va + 1, 4);
        ++report.import_rewrites_applied;
      }
    } else if (arch == Arch::X86_64) {
      int32_t disp = checked_rel32(*iat_opt, va + 6, 0, "import_rewrite jmp [rip+disp32]");
      uint8_t patch[6] = {0xFF, 0x25, 0, 0, 0, 0};
      std::memcpy(patch + 2, &disp, 4);
      if (write_pe_bytes(va, patch, 6)) {
        record_overwritten_va(va, 6);
        ++report.import_rewrites_applied;
      }
    } else {
      uint32_t abs32 = static_cast<uint32_t>(*iat_opt);
      uint8_t patch[6] = {0xFF, 0x25, 0, 0, 0, 0};
      std::memcpy(patch + 2, &abs32, 4);
      if (write_pe_bytes(va, patch, 6)) {
        record_overwritten_va(va, 6);
        new_base_relocs.emplace_back(static_cast<uint32_t>((va + 2) - image_base),
                                     LIEF::PE::RelocationEntry::BASE_TYPES::HIGHLOW);
        ++report.import_rewrites_applied;
      }
    }
  }

  // Pass 4: Emit `.reloc` base relocation blocks if needed for ASLR safety, stripping
  // any stale original relocations that overlap overwritten code/data ranges.
  LIEF::PE::Builder::config_t bcfg;
  bcfg.imports = false;
  bcfg.exports = false;
  bcfg.resources = false;
  bcfg.tls = false;
  bcfg.debug = false;
  bcfg.load_configuration = false;
  bcfg.relocations = false;

  const bool relocs_stripped = pe->header().has_characteristic(LIEF::PE::Header::CHARACTERISTICS::RELOCS_STRIPPED);
  const bool dynamic_base = pe->optional_header().has(LIEF::PE::OptionalHeader::DLL_CHARACTERISTICS::DYNAMIC_BASE);
  if (relocs_stripped && !new_base_relocs.empty() && (dynamic_base || pe->has_relocations())) {
    throw std::runtime_error(
        "PEPatcher: cannot emit base relocations for relocatable PE with RELOCS_STRIPPED characteristic set");
  }
  const bool needs_relocations = !relocs_stripped && (dynamic_base || pe->has_relocations());
  if (needs_relocations) {
    auto entry_overlaps_overwritten = [&](uint32_t rva, LIEF::PE::RelocationEntry::BASE_TYPES rtype) -> bool {
      uint32_t width = (rtype == LIEF::PE::RelocationEntry::BASE_TYPES::DIR64) ? 8u : 4u;
      uint64_t e_end = static_cast<uint64_t>(rva) + width;
      for (const auto& [ov_s, ov_e] : overwritten_rva_ranges) {
        if (rva < ov_e && e_end > ov_s) return true;
      }
      return false;
    };

    std::vector<std::pair<uint32_t, LIEF::PE::RelocationEntry::BASE_TYPES>> surviving_orig_relocs;
    bool stripped_any_stale = false;
    if (pe->has_relocations()) {
      for (const auto& blk : pe->relocations()) {
        uint32_t page_va = blk.virtual_address();
        for (const auto& ent : blk.entries()) {
          if (ent.type() == LIEF::PE::RelocationEntry::BASE_TYPES::ABS) continue;
          uint32_t rva = page_va + ent.position();
          if (entry_overlaps_overwritten(rva, ent.type())) {
            stripped_any_stale = true;
            continue;
          }
          surviving_orig_relocs.emplace_back(rva, ent.type());
        }
      }
    }

    if (!new_base_relocs.empty() || stripped_any_stale) {
      std::map<uint32_t, std::vector<std::pair<uint16_t, LIEF::PE::RelocationEntry::BASE_TYPES>>> by_page;
      for (const auto& [rva, rtype] : surviving_orig_relocs) {
        by_page[rva & ~0xFFFu].emplace_back(static_cast<uint16_t>(rva & 0xFFFu), rtype);
      }
      for (const auto& [rva, rtype] : new_base_relocs) {
        by_page[rva & ~0xFFFu].emplace_back(static_cast<uint16_t>(rva & 0xFFFu), rtype);
      }
      pe->remove_all_relocations();
      for (auto& [page_rva, entries] : by_page) {
        std::sort(entries.begin(), entries.end());
        entries.erase(std::unique(entries.begin(), entries.end()), entries.end());
        LIEF::PE::Relocation block(page_rva);
        for (const auto& [off, rtype] : entries) {
          block.add_entry(LIEF::PE::RelocationEntry(off, rtype));
        }
        if (entries.size() % 2 == 1) {
          block.add_entry(LIEF::PE::RelocationEntry(0, LIEF::PE::RelocationEntry::BASE_TYPES::ABS));
        }
        pe->add_relocation(block);
      }
      // Remove the stale original `.reloc` section so LIEF Builder emits one merged `.reloc`
      // section instead of appending a duplicate `.reloc` section.
      while (pe->get_section(".reloc") != nullptr) {
        pe->remove_section(".reloc", false);
      }
      report.base_relocations_added = static_cast<uint32_t>(new_base_relocs.size());
      if (by_page.empty()) {
        if (auto* dd = pe->data_directory(LIEF::PE::DataDirectory::TYPES::BASE_RELOCATION_TABLE)) {
          dd->RVA(0);
          dd->size(0);
        }
        bcfg.relocations = false;
      } else {
        bcfg.relocations = true;
      }
    }
  }

  LIEF::PE::Builder builder(*pe, bcfg);
  builder.build();
  return {std::move(report), builder.get_build()};
}

PatchReport PEPatcher::patch_pe_bytes(const std::vector<uint8_t>& input_pe_bytes,
                                      const std::vector<FunctionPatchSpec>& specs, const std::string& output_pe_path,
                                      const std::unordered_map<std::string, VA>& extra_symbols,
                                      const std::vector<std::pair<VA, size_t>>& wipe_ranges,
                                      const PatchExtras& extras) {
  auto [report, built_bytes] = patch_pe_to_memory(input_pe_bytes, specs, extra_symbols, wipe_ranges, extras);
  report.output_path = output_pe_path;
  std::ofstream ofs(output_pe_path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    throw std::runtime_error("PEPatcher: could not open output path for writing: " + output_pe_path);
  }
  if (!built_bytes.empty()) {
    ofs.write(reinterpret_cast<const char*>(built_bytes.data()), static_cast<std::streamsize>(built_bytes.size()));
  }
  return report;
}

PatchReport PEPatcher::patch_pe_file(const std::string& input_pe_path, const std::vector<FunctionPatchSpec>& specs,
                                     const std::string& output_pe_path,
                                     const std::unordered_map<std::string, VA>& extra_symbols,
                                     const std::vector<std::pair<VA, size_t>>& wipe_ranges, const PatchExtras& extras) {
  std::ifstream ifs(input_pe_path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("Could not open input PE file: " + input_pe_path);
  }
  std::streamsize sz = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> bytes(static_cast<size_t>(sz));
  if (sz > 0 && !ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
    throw std::runtime_error("Could not read input PE file: " + input_pe_path);
  }
  return patch_pe_bytes(bytes, specs, output_pe_path, extra_symbols, wipe_ranges, extras);
}

}  // namespace karyo
