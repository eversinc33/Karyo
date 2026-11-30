#include <karyo/pe_patcher.hpp>

#include <LIEF/PE.hpp>
#include <Zydis/Zydis.h>
#include <llvm/BinaryFormat/COFF.h>
#include <llvm/Object/COFF.h>
#include <llvm/Support/MemoryBuffer.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <unordered_set>
#include <stdexcept>

namespace karyo {

namespace {

size_t align_up(size_t val, size_t align) {
  if (align <= 1) return val;
  return (val + align - 1) & ~(align - 1);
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
  req.machine_mode =
      (arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
  req.operand_count = 2;
  req.operands[0].type = ZYDIS_OPERAND_TYPE_REGISTER;
  req.operands[0].reg.value = (arch == Arch::X86_64) ? ZYDIS_REGISTER_RSP : ZYDIS_REGISTER_ESP;
  req.operands[1].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
  req.operands[1].imm.s = imm;
  append_encoded(out, req);
}

void emit_mov_sp_mem_reg(std::vector<uint8_t>& out, Arch arch, int64_t disp, ZydisRegister reg,
                         bool store_to_mem) {
  ZydisEncoderRequest req{};
  req.mnemonic = ZYDIS_MNEMONIC_MOV;
  req.machine_mode =
      (arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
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
  req.machine_mode =
      (arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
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
  if (characteristics &
      (llvm::COFF::IMAGE_SCN_LNK_INFO | llvm::COFF::IMAGE_SCN_LNK_REMOVE)) {
    return false;
  }
  if (name.starts_with(".debug") || name.starts_with(".llvm") || name == ".drectve") {
    return false;
  }
  return true;
}

std::optional<VA> parse_karyo_va_symbol(llvm::StringRef sym_name) {
  // Strip optional leading '_' (32-bit x86 COFF mangling)
  if (sym_name.starts_with("_") && !sym_name.starts_with("__karyo_")) {
    sym_name = sym_name.drop_front(1);
  }
  if (sym_name.starts_with("__karyo_va_")) {
    llvm::StringRef hex_part = sym_name.drop_front(std::strlen("__karyo_va_"));
    uint64_t val = 0;
    if (!hex_part.getAsInteger(16, val)) {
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
      emit_mov_sp_mem_reg(code, arch, 0x20 + i * 8, kGprs64[i], /*store_to_mem=*/true);
    }
    emit_lea_sp_disp(code, arch, ZYDIS_REGISTER_RCX, 0x20);

    // Encode 5-byte `call rel32`
    VA call_va = shim_va + code.size();
    int64_t rel = static_cast<int64_t>(target_fn_va) - static_cast<int64_t>(call_va + 5);
    if (rel < INT32_MIN || rel > INT32_MAX) {
      throw std::runtime_error("Shim target function out of rel32 range");
    }
    code.push_back(0xE8);
    uint32_t rel_u32 = static_cast<uint32_t>(static_cast<int32_t>(rel));
    for (int b = 0; b < 4; ++b) code.push_back(static_cast<uint8_t>((rel_u32 >> (8 * b)) & 0xFF));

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
      emit_mov_sp_mem_reg(code, arch, 0x04 + i * 4, kGprs32[i], /*store_to_mem=*/true);
    }
    emit_lea_sp_disp(code, arch, ZYDIS_REGISTER_EAX, 0x04);
    emit_mov_sp_mem_reg(code, arch, 0x00, ZYDIS_REGISTER_EAX, /*store_to_mem=*/true);

    VA call_va = shim_va + code.size();
    int64_t rel = static_cast<int64_t>(target_fn_va) - static_cast<int64_t>(call_va + 5);
    code.push_back(0xE8);
    uint32_t rel_u32 = static_cast<uint32_t>(static_cast<int32_t>(rel));
    for (int b = 0; b < 4; ++b) code.push_back(static_cast<uint8_t>((rel_u32 >> (8 * b)) & 0xFF));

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
    const std::vector<uint8_t>& input_pe_bytes,
    const std::vector<FunctionPatchSpec>& specs,
    const std::unordered_map<std::string, VA>& extra_symbols,
    const std::vector<std::pair<VA, size_t>>& wipe_ranges) {
  if (specs.empty()) {
    throw std::runtime_error("PEPatcher: at least one FunctionPatchSpec is required");
  }

  LIEF::PE::ParserConfig pcfg = LIEF::PE::ParserConfig::all();
  std::unique_ptr<LIEF::PE::Binary> pe = LIEF::PE::Parser::parse(input_pe_bytes, pcfg);
  if (!pe) {
    throw std::runtime_error("PEPatcher: LIEF failed to parse input PE binary");
  }

  const VA image_base = pe->imagebase();

  // Wipe specified dead regions with 0xCC (int3) before writing detour jumps
  for (const auto& [wipe_va, wipe_sz] : wipe_ranges) {
    if (wipe_va >= image_base && wipe_sz > 0) {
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

  auto machine = pe->header().machine();
  Arch arch = Arch::X86_64;
  if (machine == LIEF::PE::Header::MACHINE_TYPES::AMD64) {
    arch = Arch::X86_64;
  } else if (machine == LIEF::PE::Header::MACHINE_TYPES::I386) {
    arch = Arch::X86;
  } else {
    throw std::runtime_error("PEPatcher: unsupported PE machine architecture");
  }

  // Build import lookup table (name -> IAT VA) for `__karyo_iat_<name>` or direct import symbols
  std::unordered_map<std::string, VA> import_iat_map;
  if (pe->has_imports()) {
    for (const auto& imp : pe->imports()) {
      for (const auto& entry : imp.entries()) {
        if (!entry.is_ordinal() && !entry.name().empty()) {
          import_iat_map[entry.name()] = image_base + entry.iat_address();
        }
      }
    }
  }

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

  // Pass 1: Parse COFF objects and lay out all sections + optional ABI shims + IAT thunks
  for (const auto& spec : specs) {
    ObjectLayout lay;
    lay.mem_buf = llvm::MemoryBuffer::getMemBufferCopy(llvm::StringRef(
        reinterpret_cast<const char*>(spec.coff_object.data()), spec.coff_object.size()));
    auto expected = llvm::object::COFFObjectFile::create(lay.mem_buf->getMemBufferRef());
    if (!expected) {
      throw std::runtime_error("PEPatcher: failed to parse COFF object: " +
                               llvm::toString(expected.takeError()));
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

      size_t align = std::max<size_t>(16, sec.getAlignment().value());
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

    // Collect defined symbols & reserve IAT thunks for external imports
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
        lay.local_sym_offsets[sname] = lay.sec_offsets[sec_num] + csym.getValue();
      } else if (sec_num == 0) {
        std::string clean = sname;
        if (arch == Arch::X86 && !clean.empty() && clean[0] == '_') {
          clean = clean.substr(1);
        }
        if (clean.rfind("__karyo_iat_", 0) == 0) {
          clean = clean.substr(std::strlen("__karyo_iat_"));
        }
        if (auto at_pos = clean.find('@'); at_pos != std::string::npos && at_pos > 0) {
          clean = clean.substr(0, at_pos);
        }
        if (import_iat_map.contains(clean) && !iat_thunk_offsets.contains(clean)) {
          size_t thunk_off = align_up(karyo_buf.size(), 8);
          karyo_buf.resize(thunk_off + 6, 0xCC);
          iat_thunk_offsets[clean] = thunk_off;
        }
      }
    }

    // Resolve entry symbol offset inside this COFF object
    if (!spec.symbol_name.empty() && lay.local_sym_offsets.contains(spec.symbol_name)) {
      lay.entry_offset = lay.local_sym_offsets[spec.symbol_name];
    } else if (!spec.symbol_name.empty() &&
               lay.local_sym_offsets.contains("_" + spec.symbol_name)) {
      lay.entry_offset = lay.local_sym_offsets["_" + spec.symbol_name];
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
  karyo_buf.push_back(0xC3);  // ret

  const size_t swi_stub_off = align_up(karyo_buf.size(), 8);
  karyo_buf.resize(swi_stub_off, 0xCC);
  karyo_buf.push_back(0xCC);  // int3
  karyo_buf.push_back(0xC3);  // ret

  const size_t intr_stub_off = align_up(karyo_buf.size(), 8);
  karyo_buf.resize(intr_stub_off, 0xCC);
  karyo_buf.insert(karyo_buf.end(), {0x31, 0xC0, 0xC3});  // xor eax, eax; ret

  const size_t call_ind_stub_off = align_up(karyo_buf.size(), 8);
  karyo_buf.resize(call_ind_stub_off, 0xCC);
  if (arch == Arch::X86_64) {
    // Win64 `@karyo.call_indirect(target, rcx, rdx, r8, r9)`: shift args and `jmp rax`
    karyo_buf.insert(karyo_buf.end(),
                     {0x48, 0x89, 0xC8,                    // mov rax, rcx
                      0x48, 0x89, 0xD1,                    // mov rcx, rdx
                      0x4C, 0x89, 0xC2,                    // mov rdx, r8
                      0x4D, 0x89, 0xC8,                    // mov r8, r9
                      0x4C, 0x8B, 0x4C, 0x24, 0x28,        // mov r9, [rsp+0x28]
                      0xFF, 0xE0});                        // jmp rax
  } else {
    // x86 `@karyo.call_indirect(target, ecx, edx, ...)`: `mov ecx, [esp+8]; mov edx, [esp+12]; call [esp+4]; ret`
    karyo_buf.insert(karyo_buf.end(),
                     {0x8B, 0x4C, 0x24, 0x08,              // mov ecx, [esp+8]
                      0x8B, 0x54, 0x24, 0x0C,              // mov edx, [esp+12]
                      0xFF, 0x54, 0x24, 0x04,              // call dword ptr [esp+4]
                      0xC3});                              // ret
  }

  // Scalar float truncation helper. MSVC lowers `llvm.trunc.f64/f32` to a libcall named `trunc`.
  const size_t trunc_stub_off = align_up(karyo_buf.size(), 8);
  karyo_buf.resize(trunc_stub_off, 0xCC);
  if (arch == Arch::X86_64) {
    // roundsd xmm0, xmm0, 3 (truncate); ret
    karyo_buf.insert(karyo_buf.end(), {0x66, 0x0F, 0x3A, 0x0B, 0xC0, 0x03, 0xC3});
  } else {
    karyo_buf.insert(karyo_buf.end(), {0x31, 0xC0, 0xC3});  // xor eax, eax; ret
  }
  const size_t truncf_stub_off = align_up(karyo_buf.size(), 8);
  karyo_buf.resize(truncf_stub_off, 0xCC);
  if (arch == Arch::X86_64) {
    // roundss xmm0, xmm0, 3 (truncate); ret
    karyo_buf.insert(karyo_buf.end(), {0x66, 0x0F, 0x3A, 0x0A, 0xC0, 0x03, 0xC3});
  } else {
    karyo_buf.insert(karyo_buf.end(), {0x31, 0xC0, 0xC3});
  }

  size_t memcpy_stub_off = 0;
  size_t memset_stub_off = 0;
  memcpy_stub_off = align_up(karyo_buf.size(), 8);
  karyo_buf.resize(memcpy_stub_off, 0xCC);
  if (arch == Arch::X86_64) {
    karyo_buf.insert(karyo_buf.end(),
                     {0x57, 0x56,                          // push rdi; push rsi
                      0x48, 0x89, 0xC8,                    // mov rax, rcx
                      0x48, 0x89, 0xCF,                    // mov rdi, rcx
                      0x48, 0x89, 0xD6,                    // mov rsi, rdx
                      0x4C, 0x89, 0xC1,                    // mov rcx, r8
                      0x4D, 0x85, 0xC0,                    // test r8, r8
                      0x74, 0x18,                          // jz +0x18 (done)
                      0x48, 0x39, 0xF7,                    // cmp rdi, rsi
                      0x77, 0x05,                          // ja +5 (backward)
                      0xFC, 0xF3, 0xA4,                    // cld; rep movsb
                      0xEB, 0x0E,                          // jmp +0x0e (done)
                      0x48, 0x8D, 0x7C, 0x0F, 0xFF,        // lea rdi, [rdi+rcx-1]
                      0x48, 0x8D, 0x74, 0x0E, 0xFF,        // lea rsi, [rsi+rcx-1]
                      0xFD, 0xF3, 0xA4, 0xFC,              // std; rep movsb; cld
                      0x5E, 0x5F, 0xC3});                  // pop rsi; pop rdi; ret
  } else {
    karyo_buf.insert(karyo_buf.end(),
                     {0x57, 0x56,                          // push edi; push esi
                      0x8B, 0x7C, 0x24, 0x0C,              // mov edi, [esp+12]
                      0x8B, 0x74, 0x24, 0x10,              // mov esi, [esp+16]
                      0x8B, 0x4C, 0x24, 0x14,              // mov ecx, [esp+20]
                      0x89, 0xF8,                          // mov eax, edi
                      0x85, 0xC9,                          // test ecx, ecx
                      0x74, 0x15,                          // jz +0x15 (done)
                      0x39, 0xF7,                          // cmp edi, esi
                      0x77, 0x05,                          // ja +5 (backward)
                      0xFC, 0xF3, 0xA4,                    // cld; rep movsb
                      0xEB, 0x0C,                          // jmp +0x0c (done)
                      0x8D, 0x7C, 0x0F, 0xFF,              // lea edi, [edi+ecx-1]
                      0x8D, 0x74, 0x0E, 0xFF,              // lea esi, [esi+ecx-1]
                      0xFD, 0xF3, 0xA4, 0xFC,              // std; rep movsb; cld
                      0x5E, 0x5F, 0xC3});                  // pop esi; pop edi; ret
  }

  memset_stub_off = align_up(karyo_buf.size(), 8);
  karyo_buf.resize(memset_stub_off, 0xCC);
  if (arch == Arch::X86_64) {
    karyo_buf.insert(karyo_buf.end(),
                     {0x57,                                // push rdi
                      0x49, 0x89, 0xC9,                    // mov r9, rcx
                      0x48, 0x89, 0xCF,                    // mov rdi, rcx
                      0x89, 0xD0,                          // mov eax, edx
                      0x4C, 0x89, 0xC1,                    // mov rcx, r8
                      0xFC, 0xF3, 0xAA,                    // cld; rep stosb
                      0x4C, 0x89, 0xC8,                    // mov rax, r9
                      0x5F, 0xC3});                        // pop rdi; ret
  } else {
    karyo_buf.insert(karyo_buf.end(),
                     {0x57,                                // push edi
                      0x8B, 0x7C, 0x24, 0x08,              // mov edi, [esp+8]
                      0x0F, 0xB6, 0x44, 0x24, 0x0C,        // movzx eax, byte ptr [esp+12]
                      0x8B, 0x4C, 0x24, 0x10,              // mov ecx, [esp+16]
                      0x89, 0xFA,                          // mov edx, edi
                      0xFC, 0xF3, 0xAA,                    // cld; rep stosb
                      0x89, 0xD0,                          // mov eax, edx
                      0x5F, 0xC3});                        // pop edi; ret
  }

  // Pass 2: Place code either in a wiped `.text` range (GT-style in-place patch) or, when no
  // wipe range is given, in a dedicated section. In-place placement keeps the PE layout as-is.
  LIEF::PE::Section* added_sec = nullptr;
  LIEF::PE::Section* text_sec = nullptr;
  size_t text_off = 0;
  VA karyo_va = 0;

  if (!wipe_ranges.empty()) {
    VA place_va = align_up(wipe_ranges.front().first, 0x10);
    text_sec = pe->section_from_rva(place_va - image_base);
    if (!text_sec || text_sec->name() != ".text") {
      throw std::runtime_error("PEPatcher: wipe range is not inside .text");
    }
    text_off = static_cast<size_t>((place_va - image_base) - text_sec->virtual_address());
    karyo_va = place_va;
  } else {
    LIEF::PE::Section karyo_sec(".karyo");
    karyo_sec.content(karyo_buf);
    karyo_sec.characteristics(
        static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::CNT_CODE) |
        static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::MEM_EXECUTE) |
        static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::MEM_READ));

    added_sec = pe->add_section(karyo_sec);
    if (!added_sec) {
      throw std::runtime_error("PEPatcher: LIEF failed to add .karyo section");
    }
    karyo_va = image_base + added_sec->virtual_address();
  }

  // Emit 6-byte IAT jump thunks (`FF 25 rel32` on x64, `FF 25 addr32` on x86)
  std::vector<std::pair<uint32_t, LIEF::PE::RelocationEntry::BASE_TYPES>> new_base_relocs;
  for (const auto& [imp_name, thunk_off] : iat_thunk_offsets) {
    VA iat_va = import_iat_map.at(imp_name);
    VA thunk_va = karyo_va + thunk_off;
    karyo_buf[thunk_off + 0] = 0xFF;
    karyo_buf[thunk_off + 1] = 0x25;
    if (arch == Arch::X86_64) {
      int64_t rel = static_cast<int64_t>(iat_va) - static_cast<int64_t>(thunk_va + 6);
      if (rel < INT32_MIN || rel > INT32_MAX) {
        throw std::runtime_error("IAT entry out of RIP-relative range for " + imp_name);
      }
      int32_t rel32 = static_cast<int32_t>(rel);
      std::memcpy(karyo_buf.data() + thunk_off + 2, &rel32, 4);
    } else {
      uint32_t addr32 = static_cast<uint32_t>(iat_va);
      std::memcpy(karyo_buf.data() + thunk_off + 2, &addr32, 4);
      uint32_t rva = static_cast<uint32_t>((thunk_va + 2) - image_base);
      new_base_relocs.emplace_back(rva, LIEF::PE::RelocationEntry::BASE_TYPES::HIGHLOW);
    }
  }

  // Global symbol map across all patched functions (so patched fn A can call patched fn B)
  std::unordered_map<std::string, VA> global_syms = extra_symbols;
  for (const auto& [k, v] : extra_symbols) {
    std::string un_k = k;
    if (arch == Arch::X86 && !un_k.empty() && un_k[0] == '_') {
      un_k = un_k.substr(1);
    } else if (arch == Arch::X86 && !global_syms.contains("_" + k)) {
      global_syms["_" + k] = v;
    }
  }
  for (size_t i = 0; i < specs.size(); ++i) {
    VA fn_va = karyo_va + layouts[i].entry_offset;
    if (!specs[i].symbol_name.empty()) {
      global_syms[specs[i].symbol_name] = fn_va;
      global_syms["_" + specs[i].symbol_name] = fn_va;
    }
    // Also map `__karyo_va_<orig_hex>` for mutual calls? Keep `__karyo_va_*` pointing to
    // original VA (which itself gets detoured to the patched function) or directly to fn_va!
    std::ostringstream kv;
    kv << "__karyo_va_" << std::hex << specs[i].original_va;
    VA mapped_va = layouts[i].has_shim ? (karyo_va + layouts[i].shim_offset) : fn_va;
    global_syms[kv.str()] = mapped_va;
    global_syms["_" + kv.str()] = mapped_va;
  }

  // Pass 3: Resolve all COFF relocations & emit ABI shims
  PatchReport report;
  report.output_path = "<memory>";
  report.karyo_section_va = karyo_va;
  report.karyo_section_size = static_cast<uint32_t>(karyo_buf.size());

  auto resolve_symbol_va = [&](const ObjectLayout& lay,
                               const llvm::object::SymbolRef& sym) -> VA {
    auto csym = lay.coff->getCOFFSymbol(sym);
    int32_t sec_num = csym.getSectionNumber();
    if (sec_num > 0 && lay.sec_offsets.contains(sec_num)) {
      return karyo_va + lay.sec_offsets.at(sec_num) + csym.getValue();
    }
    auto exp_nm = sym.getName();
    if (!exp_nm) {
      throw std::runtime_error("PEPatcher: unnamed external COFF symbol");
    }
    std::string sname = exp_nm->str();
    std::string unmangled = sname;
    if (arch == Arch::X86 && !unmangled.empty() && unmangled[0] == '_') {
      unmangled = unmangled.substr(1);
    }
    if (sname == "__chkstk" || sname == "_chkstk" || sname == "___chkstk_ms" ||
        sname == "__alloca_probe" || sname == "_alloca_probe" || sname == "_alloca_probe_16" ||
        unmangled == "_chkstk" || unmangled == "_alloca_probe" || unmangled == "_alloca_probe_16") {
      return karyo_va + chkstk_stub_off;
    }
    if (unmangled == "karyo.call_indirect" || unmangled == "karyo.jump_indirect") {
      return karyo_va + call_ind_stub_off;
    }
    if (unmangled == "trunc") {
      return karyo_va + trunc_stub_off;
    }
    if (unmangled == "truncf") {
      return karyo_va + truncf_stub_off;
    }
    if (unmangled == "karyo.intrinsic.swi") {
      return karyo_va + swi_stub_off;
    }
    if (unmangled.rfind("karyo.intrinsic.", 0) == 0 ||
        unmangled.rfind("karyo.pcode.", 0) == 0) {
      return karyo_va + intr_stub_off;
    }
    if (auto it = lay.local_sym_offsets.find(sname); it != lay.local_sym_offsets.end()) {
      return karyo_va + it->second;
    }
    if (auto it = global_syms.find(sname); it != global_syms.end()) {
      return it->second;
    }
    if (auto kva = parse_karyo_va_symbol(sname)) {
      return *kva;
    }
    std::string clean = unmangled;
    if (clean.rfind("__karyo_iat_", 0) == 0) {
      clean = clean.substr(std::strlen("__karyo_iat_"));
    }
    if (auto at_pos = clean.find('@'); at_pos != std::string::npos && at_pos > 0) {
      clean = clean.substr(0, at_pos);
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

        VA target_va = resolve_symbol_va(lay, *sym_it);
        size_t patch_off = sec_base_off + crel->VirtualAddress;
        VA patch_va = karyo_va + patch_off;
        uint16_t rtype = crel->Type;

        if (arch == Arch::X86_64) {
          if (rtype >= llvm::COFF::IMAGE_REL_AMD64_REL32 &&
              rtype <= llvm::COFF::IMAGE_REL_AMD64_REL32_5) {
            int64_t extra = static_cast<int64_t>(rtype - llvm::COFF::IMAGE_REL_AMD64_REL32);
            int32_t addend = 0;
            std::memcpy(&addend, karyo_buf.data() + patch_off, 4);
            int64_t disp = static_cast<int64_t>(target_va) + addend -
                           static_cast<int64_t>(patch_va + 4 + extra);
            if (disp < INT32_MIN || disp > INT32_MAX) {
              throw std::runtime_error("PEPatcher: AMD64 REL32 relocation overflow");
            }
            int32_t disp32 = static_cast<int32_t>(disp);
            std::memcpy(karyo_buf.data() + patch_off, &disp32, 4);
          } else if (rtype == llvm::COFF::IMAGE_REL_AMD64_ADDR64) {
            int64_t addend = 0;
            std::memcpy(&addend, karyo_buf.data() + patch_off, 8);
            uint64_t val64 = static_cast<uint64_t>(static_cast<int64_t>(target_va) + addend);
            std::memcpy(karyo_buf.data() + patch_off, &val64, 8);
            uint32_t rva = static_cast<uint32_t>(patch_va - image_base);
            new_base_relocs.emplace_back(rva, LIEF::PE::RelocationEntry::BASE_TYPES::DIR64);
          } else if (rtype == llvm::COFF::IMAGE_REL_AMD64_ADDR32NB) {
            int32_t addend = 0;
            std::memcpy(&addend, karyo_buf.data() + patch_off, 4);
            uint32_t rva_val =
                static_cast<uint32_t>((target_va - image_base) + static_cast<int64_t>(addend));
            std::memcpy(karyo_buf.data() + patch_off, &rva_val, 4);
          } else {
            throw std::runtime_error("PEPatcher: unsupported AMD64 COFF relocation type " +
                                     std::to_string(rtype));
          }
        } else {
          // Arch::X86 (i386 COFF)
          if (rtype == llvm::COFF::IMAGE_REL_I386_REL32) {
            int32_t addend = 0;
            std::memcpy(&addend, karyo_buf.data() + patch_off, 4);
            int64_t disp =
                static_cast<int64_t>(target_va) + addend - static_cast<int64_t>(patch_va + 4);
            int32_t disp32 = static_cast<int32_t>(disp);
            std::memcpy(karyo_buf.data() + patch_off, &disp32, 4);
          } else if (rtype == llvm::COFF::IMAGE_REL_I386_DIR32) {
            int32_t addend = 0;
            std::memcpy(&addend, karyo_buf.data() + patch_off, 4);
            uint32_t val32 = static_cast<uint32_t>(static_cast<int64_t>(target_va) + addend);
            std::memcpy(karyo_buf.data() + patch_off, &val32, 4);
            uint32_t rva = static_cast<uint32_t>(patch_va - image_base);
            new_base_relocs.emplace_back(rva, LIEF::PE::RelocationEntry::BASE_TYPES::HIGHLOW);
          } else if (rtype == llvm::COFF::IMAGE_REL_I386_DIR32NB) {
            int32_t addend = 0;
            std::memcpy(&addend, karyo_buf.data() + patch_off, 4);
            uint32_t rva_val =
                static_cast<uint32_t>((target_va - image_base) + static_cast<int64_t>(addend));
            std::memcpy(karyo_buf.data() + patch_off, &rva_val, 4);
          } else {
            throw std::runtime_error("PEPatcher: unsupported I386 COFF relocation type " +
                                     std::to_string(rtype));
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
    int64_t rel = static_cast<int64_t>(detour_dest_va) - static_cast<int64_t>(spec.original_va + 5);
    if (rel >= INT32_MIN && rel <= INT32_MAX) {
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
    } else {
      throw std::runtime_error("PEPatcher: 32-bit detour jump out of range");
    }

    size_t write_len = std::max<size_t>(detour.size(), spec.pad_size);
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

  // Merge COFF `.pdata` tables into one sorted RUNTIME_FUNCTION array inside `.karyo` and
  // point the PE exception directory at it. The original directory points into the wiped VM
  // region, so leaving it unchanged makes every unwind lookup read 0xCC bytes.
  std::vector<std::array<uint32_t, 3>> rt_entries;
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
        rt_entries.push_back({begin, end, unwind});
      }
    }
  }
  std::sort(rt_entries.begin(), rt_entries.end(),
            [](const auto& a, const auto& b) { return a[0] < b[0]; });
  if (auto* dd = pe->data_directory(LIEF::PE::DataDirectory::TYPES::EXCEPTION_TABLE)) {
    if (rt_entries.empty()) {
      dd->RVA(0);
      dd->size(0);
    } else {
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

  // Add DIR64 relocations for raw `mov r64, imm64` image addresses in `.karyo`. LLVM emits
  // these for constant global pointers; without DIR64 the code breaks if the image is relocated.
  std::unordered_set<uint32_t> reloc_rvas;
  for (const auto& [rva, _] : new_base_relocs) reloc_rvas.insert(rva);
  const uint64_t image_end = image_base + pe->virtual_size();
  for (size_t i = 0; i + 10 <= karyo_buf.size(); ++i) {
    uint8_t b0 = karyo_buf[i];
    uint8_t b1 = karyo_buf[i + 1];
    if ((b0 == 0x48 || b0 == 0x49) && b1 >= 0xB8 && b1 <= 0xBF) {
      uint64_t imm = 0;
      std::memcpy(&imm, karyo_buf.data() + i + 2, sizeof(imm));
      if (imm >= image_base && imm < image_end) {
        uint32_t rva = static_cast<uint32_t>((karyo_va + i + 2) - image_base);
        if (reloc_rvas.insert(rva).second) {
          new_base_relocs.emplace_back(rva, LIEF::PE::RelocationEntry::BASE_TYPES::DIR64);
        }
      }
      i += 9;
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
    text_sec->virtual_size(std::max<uint32_t>(text_sec->virtual_size(),
                                              static_cast<uint32_t>(need)));
    text_sec->sizeof_raw_data(std::max<uint32_t>(text_sec->sizeof_raw_data(),
                                                 static_cast<uint32_t>(align_up(need, 0x200))));
  } else {
    added_sec->virtual_size(static_cast<uint32_t>(karyo_buf.size()));
    added_sec->sizeof_raw_data(static_cast<uint32_t>(align_up(karyo_buf.size(), 0x200)));
    added_sec->content(karyo_buf);
  }

  // Pass 4: Emit `.reloc` base relocation blocks if needed for ASLR safety
  LIEF::PE::Builder::config_t bcfg;
  bcfg.imports = false;
  bcfg.exports = false;
  bcfg.resources = false;
  bcfg.tls = false;
  bcfg.debug = false;
  bcfg.load_configuration = false;
  bcfg.relocations = false;

  const bool needs_relocations =
      pe->optional_header().has(LIEF::PE::OptionalHeader::DLL_CHARACTERISTICS::DYNAMIC_BASE);
  if (needs_relocations && !new_base_relocs.empty()) {
    std::map<uint32_t, std::vector<std::pair<uint16_t, LIEF::PE::RelocationEntry::BASE_TYPES>>>
        by_page;
    for (const auto& [rva, rtype] : new_base_relocs) {
      by_page[rva & ~0xFFFu].emplace_back(static_cast<uint16_t>(rva & 0xFFFu), rtype);
    }
    for (auto& [page_rva, entries] : by_page) {
      std::sort(entries.begin(), entries.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      LIEF::PE::Relocation block(page_rva);
      for (const auto& [off, rtype] : entries) {
        block.add_entry(LIEF::PE::RelocationEntry(off, rtype));
      }
      if (entries.size() % 2 == 1) {
        block.add_entry(
            LIEF::PE::RelocationEntry(0, LIEF::PE::RelocationEntry::BASE_TYPES::ABS));
      }
      pe->add_relocation(block);
    }
    report.base_relocations_added = static_cast<uint32_t>(new_base_relocs.size());
    bcfg.relocations = true;
  }

  LIEF::PE::Builder builder(*pe, bcfg);
  builder.build();
  return {std::move(report), builder.get_build()};
}

PatchReport PEPatcher::patch_pe_bytes(const std::vector<uint8_t>& input_pe_bytes,
                                      const std::vector<FunctionPatchSpec>& specs,
                                      const std::string& output_pe_path,
                                      const std::unordered_map<std::string, VA>& extra_symbols,
                                      const std::vector<std::pair<VA, size_t>>& wipe_ranges) {
  auto [report, built_bytes] = patch_pe_to_memory(input_pe_bytes, specs, extra_symbols, wipe_ranges);
  report.output_path = output_pe_path;
  std::ofstream ofs(output_pe_path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    throw std::runtime_error("PEPatcher: could not open output path for writing: " +
                             output_pe_path);
  }
  if (!built_bytes.empty()) {
    ofs.write(reinterpret_cast<const char*>(built_bytes.data()),
              static_cast<std::streamsize>(built_bytes.size()));
  }
  return report;
}

PatchReport PEPatcher::patch_pe_file(const std::string& input_pe_path,
                                     const std::vector<FunctionPatchSpec>& specs,
                                     const std::string& output_pe_path,
                                     const std::unordered_map<std::string, VA>& extra_symbols,
                                     const std::vector<std::pair<VA, size_t>>& wipe_ranges) {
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
  return patch_pe_bytes(bytes, specs, output_pe_path, extra_symbols, wipe_ranges);
}

}  // namespace karyo
