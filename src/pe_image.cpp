#include <karyo/pe_image.hpp>

#include <LIEF/PE.hpp>
#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/StringExtras.h>
#include <llvm/Support/SHA256.h>

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace karyo {

namespace {

std::string sha256_bytes(const uint8_t* data, size_t len) {
  auto digest = llvm::SHA256::hash(llvm::ArrayRef<uint8_t>(data, len));
  return llvm::toHex(digest, /*LowerCase=*/true);
}

}  // namespace

std::shared_ptr<PEImage> PEImage::load_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("Could not open PE file: " + path);
  }
  std::streamsize sz = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> bytes(static_cast<size_t>(sz));
  if (sz > 0 && !ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
    throw std::runtime_error("Could not read PE file: " + path);
  }
  return load_bytes(bytes, path);
}

std::shared_ptr<PEImage> PEImage::load_bytes(const std::vector<uint8_t>& bytes, const std::string& name) {
  LIEF::PE::ParserConfig cfg = LIEF::PE::ParserConfig::default_conf();
  std::unique_ptr<LIEF::PE::Binary> pe = LIEF::PE::Parser::parse(bytes, cfg);
  if (!pe) {
    throw std::runtime_error("LIEF failed to parse Windows PE binary: " + name);
  }

  auto machine = pe->header().machine();
  Arch arch = Arch::X86_64;
  if (machine == LIEF::PE::Header::MACHINE_TYPES::AMD64) {
    arch = Arch::X86_64;
  } else if (machine == LIEF::PE::Header::MACHINE_TYPES::I386) {
    arch = Arch::X86;
  } else {
    throw std::runtime_error("Unsupported PE machine type (Karyo supports Windows x86/x86-64 only)");
  }

  auto img = std::shared_ptr<PEImage>(new PEImage());
  img->arch_ = arch;
  img->image_base_ = pe->imagebase();
  img->entry_point_ = pe->entrypoint();
  img->path_ = name;
  img->sha256_ = sha256_bytes(bytes.data(), bytes.size());
  img->raw_bytes_ = bytes;

  // 1. Map sections into base_overlay_
  for (const auto& sec : pe->sections()) {
    SectionInfo si;
    si.name = sec.name();
    si.va = img->image_base_ + sec.virtual_address();
    si.virtual_size = sec.virtual_size();
    si.raw_size = sec.sizeof_raw_data();
    si.perm = MemPerm::None;
    if (sec.has_characteristic(LIEF::PE::Section::CHARACTERISTICS::MEM_READ)) {
      si.perm = si.perm | MemPerm::Read;
    }
    if (sec.has_characteristic(LIEF::PE::Section::CHARACTERISTICS::MEM_WRITE)) {
      si.perm = si.perm | MemPerm::Write;
    }
    if (sec.has_characteristic(LIEF::PE::Section::CHARACTERISTICS::MEM_EXECUTE)) {
      si.perm = si.perm | MemPerm::Exec;
    }

    auto span = sec.content();
    size_t mapped_sz =
        static_cast<size_t>(std::max({si.virtual_size, si.raw_size, static_cast<uint64_t>(span.size())}));
    std::vector<uint8_t> buf(mapped_sz, 0);
    if (!span.empty()) {
      std::memcpy(buf.data(), span.data(), std::min(buf.size(), span.size()));
    }

    // Non-writable sections (.text, .rdata, etc.) default to Constant for LLVM folding
    MemoryMutability mut = has_perm(si.perm, MemPerm::Write) ? MemoryMutability::Mutable : MemoryMutability::Constant;
    img->base_overlay_.add_region(si.va, std::move(buf), mut, "sec:" + si.name);
    img->sections_.push_back(std::move(si));
  }

  // Map PE headers read-only at ImageBase (zero-filled up to the page boundary and capped at
  // the first section RVA), matching the Windows loader.
  uint64_t first_section_rva = UINT64_MAX;
  for (const auto& si : img->sections_) {
    if (si.va >= img->image_base_) {
      first_section_rva = std::min<uint64_t>(first_section_rva, si.va - img->image_base_);
    }
  }
  const uint64_t header_bytes =
      std::min<uint64_t>(static_cast<uint64_t>(pe->optional_header().sizeof_headers()), bytes.size());
  const uint64_t mapped_sz = std::min<uint64_t>((header_bytes + 0xFFFULL) & ~0xFFFULL, first_section_rva);
  if (header_bytes > 0 && mapped_sz > 0 && mapped_sz != UINT64_MAX) {
    std::vector<uint8_t> hdr_buf(static_cast<size_t>(mapped_sz), 0);
    std::memcpy(hdr_buf.data(), bytes.data(), static_cast<size_t>(std::min<uint64_t>(header_bytes, mapped_sz)));
    img->base_overlay_.add_region(img->image_base_, std::move(hdr_buf), MemoryMutability::Constant, "pe:headers");
  }

  // 2. Imports (IAT) — bind synthetic loader VAs (`kSyntheticImportBase + idx*16`) into
  //    `base_overlay_` so `read_uint` and Unicorn emulation see valid call targets while
  //    `MemoryMutability::Volatile` prevents static/concolic passes from constant-folding
  //    data loads (`mov rax, [__imp_Foo]`) into synthetic stub addresses. Coalesce contiguous
  //    IAT slots into a single overlay region per run to keep `regions()` compact.
  if (pe->has_imports()) {
    const size_t ptr_sz = (arch == Arch::X86_64) ? 8 : 4;
    std::vector<std::pair<VA, VA>> iat_entries;
    for (const auto& imp : pe->imports()) {
      for (const auto& entry : imp.entries()) {
        ImportInfo ii;
        ii.dll = imp.name();
        ii.name = entry.is_ordinal() ? ("ord_" + std::to_string(entry.ordinal())) : entry.name();
        ii.ordinal = entry.is_ordinal() ? static_cast<uint16_t>(entry.ordinal()) : 0;
        ii.iat_va = img->image_base_ + entry.iat_address();
        size_t idx = img->imports_.size();
        img->iat_index_[ii.iat_va] = idx;

        VA synth_va = kSyntheticImportBase + idx * kSyntheticImportStride;
        iat_entries.emplace_back(ii.iat_va, synth_va);
        img->imports_.push_back(std::move(ii));
      }
    }
    std::stable_sort(iat_entries.begin(), iat_entries.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    size_t i = 0;
    while (i < iat_entries.size()) {
      VA run_start = iat_entries[i].first;
      std::vector<uint8_t> run_bytes;
      VA expected_va = run_start;
      while (i < iat_entries.size() && iat_entries[i].first == expected_va) {
        size_t off = run_bytes.size();
        run_bytes.resize(off + ptr_sz, 0);
        if (arch == Arch::X86_64) {
          uint64_t v64 = iat_entries[i].second;
          std::memcpy(run_bytes.data() + off, &v64, 8);
        } else {
          uint32_t v32 = static_cast<uint32_t>(iat_entries[i].second);
          std::memcpy(run_bytes.data() + off, &v32, 4);
        }
        expected_va += ptr_sz;
        ++i;
      }
      img->base_overlay_.add_region(run_start, std::move(run_bytes), MemoryMutability::Volatile, "iat:coalesced");
    }
  }

  // 3. Exports
  if (const auto* exp = pe->get_export()) {
    for (const auto& entry : exp->entries()) {
      if (entry.is_forwarded()) continue;
      ExportInfo ei;
      ei.name = entry.name();
      ei.ordinal = entry.ordinal();
      ei.va = img->image_base_ + entry.address();
      img->export_index_[ei.va] = img->exports_.size();
      img->exports_.push_back(std::move(ei));
    }
  }

  // 4. Win64 .pdata IMAGE_RUNTIME_FUNCTION_ENTRY table (12-byte <beg, end, unwind> records,
  // zero-terminated per Windows RtlLookupFunctionEntry semantics).
  // Prefer the EXCEPTION_TABLE Data Directory (matching the Windows loader), and fall back to
  // scanning the `.pdata` section only when the directory is absent or yields no valid entries.
  if (arch == Arch::X86_64) {
    const SectionInfo* pdata_sec = nullptr;
    for (const auto& s : img->sections_) {
      if (s.name.rfind(".pdata", 0) == 0) {
        pdata_sec = &s;
        break;
      }
    }
    VA dd_va = 0;
    size_t dd_sz = 0;
    if (const auto* dd = pe->data_directory(LIEF::PE::DataDirectory::TYPES::EXCEPTION_TABLE);
        dd && dd->RVA() != 0 && dd->size() >= 12) {
      dd_va = img->image_base_ + dd->RVA();
      dd_sz = dd->size();
    }

    auto parse_pdata_range = [&](VA range_va, size_t range_sz) -> bool {
      if (range_va == 0 || range_sz < 12) return false;
      std::vector<uint8_t> pd_buf;
      pd_buf.reserve(std::min<size_t>(range_sz, 0x10000));
      for (size_t i = 0; i < range_sz; ++i) {
        auto b = img->base_overlay_.read_byte(range_va + i);
        if (!b) break;
        pd_buf.push_back(*b);
      }
      size_t added = 0;
      for (size_t off = 0; off + 12 <= pd_buf.size(); off += 12) {
        uint32_t beg = 0, end = 0, unw = 0;
        std::memcpy(&beg, pd_buf.data() + off, 4);
        std::memcpy(&end, pd_buf.data() + off + 4, 4);
        std::memcpy(&unw, pd_buf.data() + off + 8, 4);
        if (beg == 0 && end == 0) break;
        if (beg == 0 || end <= beg) continue;
        VA start_va = img->image_base_ + beg;
        VA end_va = img->image_base_ + end;
        VA unwind_va = img->image_base_ + unw;
        if (!img->is_executable(start_va) || !img->is_executable(end_va - 1)) continue;
        img->pdata_entries_.push_back(PDataEntry{start_va, end_va, unwind_va});
        FunctionInfo fi;
        fi.va = start_va;
        fi.size_hint = end_va - start_va;
        std::ostringstream oss;
        oss << "sub_" << std::hex << fi.va;
        fi.name = oss.str();
        fi.source = "pdata";
        img->pdata_functions_.push_back(std::move(fi));
        ++added;
      }
      if (added > 0) {
        std::sort(img->pdata_entries_.begin(), img->pdata_entries_.end(), [](const auto& a, const auto& b) {
          return (a.start_va != b.start_va) ? (a.start_va < b.start_va) : (a.end_va < b.end_va);
        });
      }
      return added > 0;
    };

    bool parsed = false;
    if (dd_va != 0) {
      parsed = parse_pdata_range(dd_va, dd_sz);
    }
    if (!parsed && pdata_sec != nullptr) {
      size_t sec_sz = static_cast<size_t>(std::max<uint64_t>(pdata_sec->virtual_size, pdata_sec->raw_size));
      parsed = parse_pdata_range(pdata_sec->va, sec_sz);
    }
    (void)parsed;
  }

  // 5. Load Configuration SecurityCookie — initialized dynamically by the Windows PE/kernel
  // loader at runtime; mark Volatile by default so static/concolic passes never fold the on-disk
  // placeholder cookie into the `__report_gsfailure` / `int 29h` fail-fast branch.
  if (const auto* lc = pe->load_configuration(); lc && lc->security_cookie() != 0) {
    VA cookie_va = lc->security_cookie();
    size_t cookie_sz = (arch == Arch::X86_64) ? 8 : 4;
    if (img->base_overlay_.is_mapped(cookie_va, cookie_sz)) {
      img->security_cookie_va_ = cookie_va;
      img->base_overlay_.mark_volatile_range(cookie_va, cookie_sz, "load_config:security_cookie");
    }
  }

  // 6. Base relocation table (`.reloc`) — records exact relocated pointer/immediate slots so
  //    static and concolic lifters distinguish true ASLR-relocatable image addresses from plain integers.
  if (pe->has_relocations()) {
    for (const auto& blk : pe->relocations()) {
      const uint64_t page_rva = blk.virtual_address();
      for (const auto& ent : blk.entries()) {
        uint8_t width = 0;
        if (ent.type() == LIEF::PE::RelocationEntry::BASE_TYPES::DIR64) {
          width = 8;
        } else if (ent.type() == LIEF::PE::RelocationEntry::BASE_TYPES::HIGHLOW) {
          width = 4;
        } else {
          continue;
        }
        const VA slot_va = img->image_base_ + page_rva + ent.position();
        img->base_relocs_.emplace_back(slot_va, width);
        img->base_reloc_map_[slot_va] = width;
      }
    }
    std::sort(img->base_relocs_.begin(), img->base_relocs_.end());
    img->base_relocs_.erase(std::unique(img->base_relocs_.begin(), img->base_relocs_.end()), img->base_relocs_.end());
  }

  return img;
}

std::shared_ptr<PEImage> PEImage::from_raw_code(Arch arch, VA image_base, VA code_va, const std::vector<uint8_t>& code,
                                                const std::string& name) {
  auto img = std::shared_ptr<PEImage>(new PEImage());
  img->arch_ = arch;
  img->image_base_ = image_base;
  img->entry_point_ = code_va;
  img->path_ = name;
  img->sha256_ = sha256_bytes(code.data(), code.size());

  SectionInfo si;
  si.name = ".text";
  si.va = code_va;
  si.virtual_size = code.size();
  si.raw_size = code.size();
  si.perm = MemPerm::Read | MemPerm::Exec;
  img->sections_.push_back(si);

  img->base_overlay_.add_region(code_va, code, MemoryMutability::Constant, "sec:.text");
  return img;
}

VA PEImage::image_end() const {
  VA hi = image_base_;
  for (const auto& sec : sections_) {
    uint64_t end = sec.va + std::max<uint64_t>(sec.virtual_size, sec.raw_size);
    end = (end + 0xFFFULL) & ~0xFFFULL;
    if (end > hi) hi = end;
  }
  return hi;
}

std::vector<uint8_t> PEImage::synthesize_pe_bytes() const {
  if (!raw_bytes_.empty()) {
    return raw_bytes_;
  }
  if (sections_.empty()) {
    throw std::runtime_error("PEImage::synthesize_pe_bytes: image has no sections");
  }

  constexpr uint32_t kSecAlign = 0x1000;
  constexpr uint32_t kFileAlign = 0x200;
  auto align_up = [](uint64_t v, uint64_t a) -> uint64_t { return (v + a - 1) & ~(a - 1); };

  const SectionInfo& code_sec = sections_.front();
  const VA code_va = code_sec.va;
  const VA sec_va = code_va & ~static_cast<VA>(kSecAlign - 1);
  VA syn_base = image_base_;
  if (sec_va <= syn_base) {
    syn_base = (sec_va >= kSecAlign) ? (sec_va - kSecAlign) : 0;
  }
  const uint32_t text_rva = static_cast<uint32_t>(sec_va - syn_base);
  const uint32_t code_off = static_cast<uint32_t>(code_va - sec_va);
  const uint32_t entry_rva = static_cast<uint32_t>(entry_point_ - syn_base);

  auto code_bytes = base_overlay_.read(code_va, code_sec.raw_size);
  const size_t code_sz = code_bytes ? code_bytes->size() : 0;
  // Pad `.text` by 0x100 bytes so detour trampolines always fit even for tiny snippets.
  const uint32_t raw_size = static_cast<uint32_t>(align_up(code_off + code_sz + 0x100, kFileAlign));
  const uint32_t virt_size = static_cast<uint32_t>(align_up(code_off + code_sz + 0x100, kSecAlign));
  const uint32_t size_of_image = text_rva + virt_size;

  const bool is64 = (arch_ == Arch::X86_64);
  const uint16_t opt_size = is64 ? 0xF0 : 0xE0;
  const uint32_t pe_off = 0x80;
  const uint32_t hdr_size = kFileAlign;

  std::vector<uint8_t> buf(hdr_size + raw_size, 0);
  auto put_u16 = [&](size_t off, uint16_t v) { std::memcpy(buf.data() + off, &v, 2); };
  auto put_u32 = [&](size_t off, uint32_t v) { std::memcpy(buf.data() + off, &v, 4); };
  auto put_u64 = [&](size_t off, uint64_t v) { std::memcpy(buf.data() + off, &v, 8); };

  // DOS header
  buf[0] = 'M';
  buf[1] = 'Z';
  put_u32(0x3C, pe_off);

  // PE signature + COFF header
  buf[pe_off + 0] = 'P';
  buf[pe_off + 1] = 'E';
  const size_t coff = pe_off + 4;
  put_u16(coff + 0,
          static_cast<uint16_t>(is64 ? LIEF::PE::Header::MACHINE_TYPES::AMD64 : LIEF::PE::Header::MACHINE_TYPES::I386));
  put_u16(coff + 2, 1);  // NumberOfSections
  put_u16(coff + 16, opt_size);
  put_u16(coff + 18, is64 ? 0x0022 : 0x0102);

  // Optional header
  const size_t opt = coff + 20;
  put_u16(opt + 0, is64 ? 0x020B : 0x010B);
  put_u32(opt + 4, raw_size);
  put_u32(opt + 16, entry_rva);
  put_u32(opt + 20, text_rva);
  if (is64) {
    put_u64(opt + 24, syn_base);
  } else {
    put_u32(opt + 24, text_rva);
    put_u32(opt + 28, static_cast<uint32_t>(syn_base));
  }
  put_u32(opt + 32, kSecAlign);
  put_u32(opt + 36, kFileAlign);
  put_u16(opt + 40, 6);
  put_u16(opt + 48, 6);
  put_u32(opt + 56, size_of_image);
  put_u32(opt + 60, hdr_size);
  put_u16(opt + 68, 3);  // WINDOWS_CUI
  put_u32(opt + (is64 ? 108 : 92), 16);

  // Section header `.text`
  const size_t sh = opt + opt_size;
  std::memcpy(buf.data() + sh, ".text", 5);
  put_u32(sh + 8, virt_size);
  put_u32(sh + 12, text_rva);
  put_u32(sh + 16, raw_size);
  put_u32(sh + 20, hdr_size);
  const uint32_t text_chars = static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::CNT_CODE) |
                              static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::MEM_EXECUTE) |
                              static_cast<uint32_t>(LIEF::PE::Section::CHARACTERISTICS::MEM_READ);
  put_u32(sh + 36, text_chars);

  std::memset(buf.data() + hdr_size, 0xCC, raw_size);
  if (code_bytes && !code_bytes->empty()) {
    std::memcpy(buf.data() + hdr_size + code_off, code_bytes->data(), code_bytes->size());
  }
  return buf;
}

std::optional<std::vector<uint8_t>> PEImage::read(VA va, size_t size) const {
  return base_overlay_.read(va, size);
}

bool PEImage::is_mapped(VA va, size_t size) const {
  return base_overlay_.is_mapped(va, size);
}

const SectionInfo* PEImage::section_at(VA va) const {
  for (const auto& s : sections_) {
    uint64_t span = std::max(s.virtual_size, s.raw_size);
    if (va >= s.va && (va - s.va) < span) {
      return &s;
    }
  }
  return nullptr;
}

bool PEImage::is_executable(VA va) const {
  const auto* s = section_at(va);
  return s && has_perm(s->perm, MemPerm::Exec);
}

bool PEImage::is_readonly(VA va) const {
  const auto* s = section_at(va);
  return s && has_perm(s->perm, MemPerm::Read) && !has_perm(s->perm, MemPerm::Write);
}

std::optional<ImportInfo> PEImage::lookup_import(VA iat_va) const {
  auto it = iat_index_.find(iat_va);
  if (it == iat_index_.end()) return std::nullopt;
  return imports_[it->second];
}

std::optional<ExportInfo> PEImage::lookup_export(VA va) const {
  auto it = export_index_.find(va);
  if (it == export_index_.end()) return std::nullopt;
  return exports_[it->second];
}

std::optional<VA> PEImage::read_relocated_va_at(VA slot_va, uint32_t expected_size) const {
  auto it = base_reloc_map_.find(slot_va);
  if (it == base_reloc_map_.end()) return std::nullopt;
  const uint8_t width = it->second;
  if (expected_size != 0 && expected_size != width) return std::nullopt;
  auto val = base_overlay_.read_uint(slot_va, width);
  if (!val) return std::nullopt;
  const VA img_end = image_end();
  if (img_end <= image_base_ || *val < image_base_ || *val >= img_end) return std::nullopt;
  return *val;
}

void PEImage::collect_reloc_targets_in_range(VA lo, VA hi, std::vector<VA>& out) const {
  if (base_relocs_.empty() || lo >= hi) return;
  const VA search_lo = (lo > 8) ? (lo - 8) : 0;
  auto it = std::lower_bound(base_relocs_.begin(), base_relocs_.end(), std::make_pair(search_lo, uint8_t{0}));
  for (; it != base_relocs_.end() && it->first < hi; ++it) {
    const VA slot_lo = it->first;
    const VA slot_hi = slot_lo + it->second;
    if (slot_hi <= lo) continue;
    if (auto target = read_relocated_va_at(slot_lo, it->second)) {
      out.push_back(*target);
    }
  }
}

void collect_insn_reloc_vas(const InstructionInfo& ins, const PEImage* image, VA image_base, VA image_end,
                            std::vector<VA>& out) {
  const VA eff_base = (image_end > image_base) ? image_base : (image ? image->image_base() : 0);
  const VA eff_end = (image_end > image_base) ? image_end : (image ? image->image_end() : 0);
  if (eff_end > eff_base && ins.mnemonic == "lea" && ins.operands.size() >= 2 && ins.operands[1].type == "mem" &&
      (ins.operands[1].base_reg == "rip" || ins.operands[1].base_reg == "eip") && ins.operands[1].index_reg.empty()) {
    const VA target = ins.mem_target
                          ? *ins.mem_target
                          : static_cast<VA>(static_cast<int64_t>(ins.va + ins.length) + ins.operands[1].disp);
    if (target >= eff_base && target < eff_end) {
      out.push_back(target);
    }
  }
  if (image && ins.length > 0) {
    image->collect_reloc_targets_in_range(ins.va, ins.va + ins.length, out);
  }
}

}  // namespace karyo
