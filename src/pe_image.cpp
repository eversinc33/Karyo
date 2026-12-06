#include <karyo/pe_image.hpp>

#include <LIEF/PE.hpp>

#include <array>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace karyo {

namespace {

std::string sha256_bytes(const uint8_t* data, size_t len) {
  static constexpr uint32_t k[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
      0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
      0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
      0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); };
  std::array<uint32_t, 8> state = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                   0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  auto transform = [&](const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) | (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8) | static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t t1 = h + S1 + ch + k[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
  };

  uint8_t buf[64]{};
  size_t blen = 0;
  uint64_t total_bits = static_cast<uint64_t>(len) * 8;
  for (size_t i = 0; i < len; ++i) {
    buf[blen++] = data[i];
    if (blen == 64) {
      transform(buf);
      blen = 0;
    }
  }
  buf[blen++] = 0x80;
  if (blen > 56) {
    while (blen < 64)
      buf[blen++] = 0;
    transform(buf);
    blen = 0;
  }
  while (blen < 56)
    buf[blen++] = 0;
  for (int i = 7; i >= 0; --i) {
    buf[blen++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFF);
  }
  transform(buf);

  std::ostringstream oss;
  oss << std::hex << std::setfill('0');
  for (uint32_t h : state)
    oss << std::setw(8) << h;
  return oss.str();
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

  // 2. Imports (IAT) — also bind synthetic loader VAs (`kSyntheticImportBase + idx*16`) into
  //    `base_overlay_` so `call [iat]` and `mov reg, [iat]; call reg` resolve to exact imports
  //    instead of unlinked Hint/Name RVAs on disk. Coalesce contiguous IAT slots into a single
  //    overlay region per run to keep `regions()` compact.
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
      img->base_overlay_.add_region(run_start, std::move(run_bytes), MemoryMutability::Constant, "iat:coalesced");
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
      std::vector<uint8_t> pd_buf(range_sz, 0);
      size_t valid_len = 0;
      for (size_t i = 0; i < range_sz; ++i) {
        auto b = img->base_overlay_.read_byte(range_va + i);
        if (!b) break;
        pd_buf[valid_len++] = *b;
      }
      size_t added = 0;
      for (size_t off = 0; off + 12 <= valid_len; off += 12) {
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
        std::sort(img->pdata_entries_.begin(), img->pdata_entries_.end(),
                  [](const auto& a, const auto& b) { return a.start_va < b.start_va; });
      }
      return added > 0;
    };

    bool parsed = false;
    if (pdata_sec) {
      size_t sec_sz = static_cast<size_t>(std::max<uint64_t>(pdata_sec->virtual_size, pdata_sec->raw_size));
      if (dd_va >= pdata_sec->va && dd_va < pdata_sec->va + sec_sz) {
        parsed = parse_pdata_range(dd_va, dd_sz);
      } else {
        // Prefer an intact `.pdata` section when a packer redirected EXCEPTION_TABLE away from it,
        // and fall back to the EXCEPTION_TABLE data directory when `.pdata` contains no valid
        // RUNTIME_FUNCTION entries (e.g. protectors that move the table and repurpose `.pdata`).
        parsed = parse_pdata_range(pdata_sec->va, sec_sz);
        if (!parsed && dd_va != 0) {
          parsed = parse_pdata_range(dd_va, dd_sz);
        }
      }
    } else if (dd_va != 0) {
      parsed = parse_pdata_range(dd_va, dd_sz);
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

}  // namespace karyo
