#include <gtest/gtest.h>
#include <karyo/emulator.hpp>
#include <karyo/iat_binding.hpp>
#include <karyo/overlay.hpp>
#include <karyo/pe_image.hpp>
#include <karyo/pe_patcher.hpp>
#include <karyo/project.hpp>
#include <karyo/win32_abi_db.hpp>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

// Constructs a minimal valid Windows PE32+ (AMD64) binary in memory for testing LIEF loading.
std::vector<uint8_t> build_minimal_pe64(const std::vector<uint8_t>& text_code,
                                        const std::vector<uint8_t>& rdata_bytes) {
  std::vector<uint8_t> pe(0x1000, 0);

  auto write_u16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto write_u32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };
  auto write_u64 = [&](size_t off, uint64_t v) { std::memcpy(pe.data() + off, &v, 8); };

  // DOS header
  pe[0] = 'M';
  pe[1] = 'Z';
  write_u32(0x3C, 0x80);  // e_lfanew

  // PE signature
  size_t nt = 0x80;
  pe[nt + 0] = 'P';
  pe[nt + 1] = 'E';
  pe[nt + 2] = 0;
  pe[nt + 3] = 0;

  // COFF File Header (20 bytes at nt+4)
  size_t coff = nt + 4;
  write_u16(coff + 0, 0x8664);   // Machine = AMD64
  write_u16(coff + 2, 2);        // NumberOfSections = 2 (.text, .rdata)
  write_u16(coff + 16, 0xF0);    // SizeOfOptionalHeader = 240
  write_u16(coff + 18, 0x0022);  // Characteristics = EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

  // Optional Header PE32+ (240 bytes at coff+20)
  size_t opt = coff + 20;
  write_u16(opt + 0, 0x020B);        // Magic = PE32+
  write_u32(opt + 16, 0x1000);       // AddressOfEntryPoint
  write_u64(opt + 24, 0x140000000);  // ImageBase
  write_u32(opt + 32, 0x1000);       // SectionAlignment
  write_u32(opt + 36, 0x200);        // FileAlignment
  write_u16(opt + 40, 6);            // MajorOperatingSystemVersion
  write_u16(opt + 48, 6);            // MajorSubsystemVersion
  write_u32(opt + 56, 0x3000);       // SizeOfImage
  write_u32(opt + 60, 0x200);        // SizeOfHeaders
  write_u16(opt + 68, 3);            // Subsystem = CUI
  write_u32(opt + 108, 16);          // NumberOfRvaAndSizes

  // Section table (40 bytes each) at opt + 0xF0
  size_t sec = opt + 0xF0;

  // Section 0: .text (RVA 0x1000, Raw 0x200, Size 0x200, RX)
  std::memcpy(pe.data() + sec, ".text", 5);
  write_u32(sec + 8, static_cast<uint32_t>(text_code.size()));
  write_u32(sec + 12, 0x1000);
  write_u32(sec + 16, 0x200);
  write_u32(sec + 20, 0x200);
  write_u32(sec + 36, 0x60000020);  // CODE | MEM_EXECUTE | MEM_READ

  // Section 1: .rdata (RVA 0x2000, Raw 0x400, Size 0x200, R)
  size_t sec1 = sec + 40;
  std::memcpy(pe.data() + sec1, ".rdata", 6);
  write_u32(sec1 + 8, static_cast<uint32_t>(rdata_bytes.size()));
  write_u32(sec1 + 12, 0x2000);
  write_u32(sec1 + 16, 0x200);
  write_u32(sec1 + 20, 0x400);
  write_u32(sec1 + 36, 0x40000040);  // INITIALIZED_DATA | MEM_READ

  std::memcpy(pe.data() + 0x200, text_code.data(), std::min<size_t>(0x200, text_code.size()));
  std::memcpy(pe.data() + 0x400, rdata_bytes.data(), std::min<size_t>(0x200, rdata_bytes.size()));

  return pe;
}

// Constructs a minimal valid Windows PE32 (I386) binary in memory for testing LIEF loading.
std::vector<uint8_t> build_minimal_pe32(const std::vector<uint8_t>& text_code) {
  std::vector<uint8_t> pe(0x1000, 0);

  auto write_u16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto write_u32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };

  pe[0] = 'M';
  pe[1] = 'Z';
  write_u32(0x3C, 0x80);

  size_t nt = 0x80;
  pe[nt + 0] = 'P';
  pe[nt + 1] = 'E';
  pe[nt + 2] = 0;
  pe[nt + 3] = 0;

  size_t coff = nt + 4;
  write_u16(coff + 0, 0x014C);   // Machine = I386
  write_u16(coff + 2, 1);        // NumberOfSections = 1 (.text)
  write_u16(coff + 16, 0xE0);    // SizeOfOptionalHeader = 224
  write_u16(coff + 18, 0x0102);  // EXECUTABLE_IMAGE | 32BIT_MACHINE

  size_t opt = coff + 20;
  write_u16(opt + 0, 0x010B);       // Magic = PE32
  write_u32(opt + 16, 0x1000);      // AddressOfEntryPoint
  write_u32(opt + 28, 0x00400000);  // ImageBase
  write_u32(opt + 32, 0x1000);      // SectionAlignment
  write_u32(opt + 36, 0x200);       // FileAlignment
  write_u16(opt + 40, 6);           // MajorOperatingSystemVersion
  write_u16(opt + 48, 6);           // MajorSubsystemVersion
  write_u32(opt + 56, 0x2000);      // SizeOfImage
  write_u32(opt + 60, 0x200);       // SizeOfHeaders
  write_u16(opt + 68, 3);           // Subsystem = CUI
  write_u32(opt + 92, 16);          // NumberOfRvaAndSizes

  size_t sec = opt + 0xE0;
  std::memcpy(pe.data() + sec, ".text", 5);
  write_u32(sec + 8, static_cast<uint32_t>(text_code.size()));
  write_u32(sec + 12, 0x1000);
  write_u32(sec + 16, 0x200);
  write_u32(sec + 20, 0x200);
  write_u32(sec + 36, 0x60000020);  // CODE | MEM_EXECUTE | MEM_READ

  std::memcpy(pe.data() + 0x200, text_code.data(), std::min<size_t>(0x200, text_code.size()));
  return pe;
}

}  // namespace

TEST(OverlayMapTest, LayeringMutabilityAndSerialization) {
  karyo::OverlayMap ov;
  ov.add_region(0x1000, {0x01, 0x02, 0x03, 0x04}, karyo::MemoryMutability::Mutable, "base");
  EXPECT_TRUE(ov.is_mapped(0x1000, 4));
  EXPECT_FALSE(ov.is_constant(0x1000, 4));
  EXPECT_EQ(ov.read_uint(0x1000, 4).value(), 0x04030201u);
  EXPECT_FALSE(ov.read_const_uint(0x1000, 4).has_value());

  // Override middle bytes with Constant layer
  ov.add_region(0x1001, {0xAA, 0xBB}, karyo::MemoryMutability::Constant, "patch");
  EXPECT_TRUE(ov.is_constant(0x1001, 2));
  EXPECT_FALSE(ov.is_constant(0x1000, 4));
  EXPECT_EQ(ov.read_const_uint(0x1001, 2).value(), 0xBBAAu);
  EXPECT_EQ(ov.read_uint(0x1000, 4).value(), 0x04BBAA01u);

  // Mark entire 4-byte range constant
  ASSERT_TRUE(ov.mark_const_range(0x1000, 4, "freeze"));
  EXPECT_TRUE(ov.is_constant(0x1000, 4));
  EXPECT_EQ(ov.read_const_uint(0x1000, 4).value(), 0x04BBAA01u);

  // Round-trip binary serialization
  auto blob = ov.serialize();
  auto restored = karyo::OverlayMap::deserialize(blob);
  EXPECT_EQ(restored.layer_count(), ov.layer_count());
  EXPECT_EQ(restored.read_const_uint(0x1000, 4).value(), 0x04BBAA01u);
}

TEST(PEImageTest, LoadSyntheticPE64) {
  // mov eax, 0x1337; ret
  std::vector<uint8_t> code = {0xB8, 0x37, 0x13, 0x00, 0x00, 0xC3};
  std::vector<uint8_t> rdata = {0xEF, 0xBE, 0xAD, 0xDE, 0x00, 0x00, 0x00, 0x00};
  auto pe_bytes = build_minimal_pe64(code, rdata);

  auto img = karyo::PEImage::load_bytes(pe_bytes, "synthetic.exe");
  ASSERT_NE(img, nullptr);
  EXPECT_EQ(img->arch(), karyo::Arch::X86_64);
  EXPECT_EQ(img->image_base(), 0x140000000ULL);
  EXPECT_EQ(img->entry_point(), 0x140001000ULL);
  EXPECT_EQ(img->sections().size(), 2u);
  EXPECT_TRUE(img->is_executable(0x140001000ULL));
  EXPECT_TRUE(img->is_readonly(0x140002000ULL));
  EXPECT_TRUE(img->base_overlay().is_constant(0x140002000ULL, 8));
  EXPECT_EQ(img->base_overlay().read_const_uint(0x140002000ULL, 4).value(), 0xDEADBEEFu);
}

TEST(OverlayTest, DeserializeRejectsOverflowAndInvalidMutability) {
  auto append_u32 = [](std::vector<uint8_t>& buf, uint32_t v) {
    for (int i = 0; i < 4; ++i)
      buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
  };
  auto append_u64 = [](std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i)
      buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
  };

  // Crafted blob with data_len = UINT64_MAX - 10 (would wrap pos + data_len)
  std::vector<uint8_t> overflow_blob = {'K', 'R', 'O', 'V'};
  append_u32(overflow_blob, 1);  // version
  append_u32(overflow_blob, 1);  // count
  append_u64(overflow_blob, 0x1000);
  overflow_blob.push_back(static_cast<uint8_t>(karyo::MemoryMutability::Constant));
  append_u32(overflow_blob, 0);  // label_len
  append_u64(overflow_blob, UINT64_MAX - 10);
  EXPECT_THROW(karyo::OverlayMap::deserialize(overflow_blob), std::runtime_error);

  // Crafted blob with invalid mutability enum byte (99)
  std::vector<uint8_t> bad_mut_blob = {'K', 'R', 'O', 'V'};
  append_u32(bad_mut_blob, 1);
  append_u32(bad_mut_blob, 1);
  append_u64(bad_mut_blob, 0x1000);
  bad_mut_blob.push_back(99);
  append_u32(bad_mut_blob, 0);
  append_u64(bad_mut_blob, 0);
  EXPECT_THROW(karyo::OverlayMap::deserialize(bad_mut_blob), std::runtime_error);
}

TEST(PEImageTest, IATBindingConsistencyAcrossProjectAndConcolic) {
  // Build a minimal PE64 and extend its Import Directory with real Win32 imports.
  std::vector<uint8_t> placeholder_code = {0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xC3};
  std::vector<uint8_t> rdata = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
  auto base_pe = build_minimal_pe64(placeholder_code, rdata);

  karyo::PatchExtras add_extras;
  add_extras.add_imports["KERNEL32.dll"] = {"GetTickCount", "Sleep"};
  add_extras.add_imports["USER32.dll"] = {"MessageBoxA"};
  auto [rep1, pe_with_imports] = karyo::PEPatcher::patch_pe_to_memory(base_pe, {}, {}, {}, add_extras);
  ASSERT_TRUE(rep1.import_iat_vas.contains("GetTickCount"));
  ASSERT_TRUE(rep1.import_iat_vas.contains("Sleep"));
  ASSERT_TRUE(rep1.import_iat_vas.contains("MessageBoxA"));

  const karyo::VA entry_va = 0x140001000ULL;
  const karyo::VA gtc_iat_va = rep1.import_iat_vas.at("GetTickCount");
  const int32_t disp32 = static_cast<int32_t>(static_cast<int64_t>(gtc_iat_va) - static_cast<int64_t>(entry_va + 6));
  std::vector<uint8_t> call_code = {
      0xFF,
      0x15,
      static_cast<uint8_t>(disp32 & 0xFF),
      static_cast<uint8_t>((disp32 >> 8) & 0xFF),
      static_cast<uint8_t>((disp32 >> 16) & 0xFF),
      static_cast<uint8_t>((disp32 >> 24) & 0xFF),
      0xC3,
  };

  karyo::PatchExtras patch_code_extras;
  patch_code_extras.raw_patches.emplace_back(entry_va, call_code);
  auto [rep2, final_pe] = karyo::PEPatcher::patch_pe_to_memory(pe_with_imports, {}, {}, {}, patch_code_extras);
  (void)rep2;

  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() / "karyo_iat_binding_char_test";
  fs::remove_all(tmp_dir);
  fs::create_directories(tmp_dir);
  const fs::path pe_path = tmp_dir / "iat_test.exe";
  const fs::path ws_dir = tmp_dir / "ws";
  {
    std::ofstream ofs(pe_path, std::ios::binary);
    ASSERT_TRUE(ofs.good());
    ofs.write(reinterpret_cast<const char*>(final_pe.data()), static_cast<std::streamsize>(final_pe.size()));
  }

  auto proj = karyo::Project::create(pe_path.string(), ws_dir.string(), false);
  ASSERT_NE(proj, nullptr);

  // 1. Verify PEImage imports and synthetic IAT slot overlay entries.
  const auto& imps = proj->image().imports();
  ASSERT_EQ(imps.size(), 3u);
  for (size_t i = 0; i < imps.size(); ++i) {
    const karyo::VA expected_synth = karyo::PEImage::kSyntheticImportBase + i * karyo::PEImage::kSyntheticImportStride;
    auto slot_val = proj->image().base_overlay().read_const_uint(imps[i].iat_va, 8);
    ASSERT_TRUE(slot_val.has_value());
    EXPECT_EQ(slot_val.value(), expected_synth);
    EXPECT_TRUE(proj->image().base_overlay().is_constant(imps[i].iat_va, 8));
  }
  auto looked_up = proj->image().lookup_import(gtc_iat_va);
  ASSERT_TRUE(looked_up.has_value());
  EXPECT_EQ(looked_up->dll, "KERNEL32.dll");
  EXPECT_EQ(looked_up->name, "GetTickCount");

  // 2. Verify Project::lift_function resolves the IAT call to GetTickCount.
  auto lifted = proj->lift_function(entry_va);
  ASSERT_NE(lifted, nullptr);
  const std::string lifted_ir = lifted->to_ir_string();
  EXPECT_NE(lifted_ir.find("GetTickCount"), std::string::npos) << lifted_ir;

  // 3. Verify ConcolicExplorer resolves the same IAT call consistently to GetTickCount.
  karyo::ConcolicOptions copts;
  copts.entry_va = entry_va;
  copts.num_args = 0;
  auto crep = proj->explore_concolic(copts);
  ASSERT_NE(crep.module, nullptr);
  const std::string concolic_ir = crep.module->to_ir_string();
  EXPECT_NE(concolic_ir.find("GetTickCount"), std::string::npos) << concolic_ir;

  // 4. Verify populate_iat_bindings directly populates both maps identically for PE64.
  karyo::LiftOptions lift_opts;
  karyo::populate_iat_bindings(proj->image(), lift_opts);
  ASSERT_EQ(lift_opts.synth_imports.size(), 3u);
  ASSERT_EQ(lift_opts.iat_imports.size(), 3u);
  for (size_t i = 0; i < imps.size(); ++i) {
    const karyo::VA expected_synth = karyo::PEImage::kSyntheticImportBase + i * karyo::PEImage::kSyntheticImportStride;
    ASSERT_TRUE(lift_opts.synth_imports.contains(expected_synth));
    ASSERT_TRUE(lift_opts.iat_imports.contains(imps[i].iat_va));
    const auto& sb = lift_opts.synth_imports.at(expected_synth);
    const auto& ib = lift_opts.iat_imports.at(imps[i].iat_va);
    EXPECT_EQ(sb.dll, imps[i].dll);
    EXPECT_EQ(sb.name, imps[i].name);
    EXPECT_EQ(sb.iat_va, imps[i].iat_va);
    EXPECT_EQ(sb.synth_va, expected_synth);
    EXPECT_EQ(sb.stdcall_bytes, 0u);
    EXPECT_EQ(ib.dll, sb.dll);
    EXPECT_EQ(ib.name, sb.name);
    EXPECT_EQ(ib.iat_va, sb.iat_va);
    EXPECT_EQ(ib.synth_va, sb.synth_va);
    EXPECT_EQ(ib.stdcall_bytes, 0u);
  }

  fs::remove_all(tmp_dir);
}

TEST(PEImageTest, PopulateIATBindingsComputesX86StdcallBytes) {
  // Build a minimal valid Windows PE32 (x86) binary and add Win32 imports with known stdcall arities.
  std::vector<uint8_t> pe(0x1000, 0);
  auto write_u16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto write_u32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };

  pe[0] = 'M';
  pe[1] = 'Z';
  write_u32(0x3C, 0x80);
  size_t nt = 0x80;
  pe[nt + 0] = 'P';
  pe[nt + 1] = 'E';
  size_t coff = nt + 4;
  write_u16(coff + 0, 0x014C);   // Machine = I386
  write_u16(coff + 2, 1);        // NumberOfSections = 1 (.text)
  write_u16(coff + 16, 0xE0);    // SizeOfOptionalHeader = 224
  write_u16(coff + 18, 0x0102);  // EXECUTABLE_IMAGE | 32BIT_MACHINE

  size_t opt = coff + 20;
  write_u16(opt + 0, 0x010B);       // Magic = PE32
  write_u32(opt + 16, 0x1000);      // AddressOfEntryPoint
  write_u32(opt + 28, 0x00400000);  // ImageBase
  write_u32(opt + 32, 0x1000);      // SectionAlignment
  write_u32(opt + 36, 0x200);       // FileAlignment
  write_u16(opt + 40, 6);           // MajorOperatingSystemVersion
  write_u16(opt + 48, 6);           // MajorSubsystemVersion
  write_u32(opt + 56, 0x2000);      // SizeOfImage
  write_u32(opt + 60, 0x200);       // SizeOfHeaders
  write_u16(opt + 68, 3);           // Subsystem = CUI
  write_u32(opt + 92, 16);          // NumberOfRvaAndSizes

  size_t sec = opt + 0xE0;
  std::memcpy(pe.data() + sec, ".text", 5);
  write_u32(sec + 8, 1);
  write_u32(sec + 12, 0x1000);
  write_u32(sec + 16, 0x200);
  write_u32(sec + 20, 0x200);
  write_u32(sec + 36, 0x60000020);
  pe[0x200] = 0xC3;  // ret

  karyo::PatchExtras extras;
  extras.add_imports["KERNEL32.dll"] = {"GetTickCount", "Sleep"};
  extras.add_imports["USER32.dll"] = {"MessageBoxA"};
  auto [rep, pe_with_imports] = karyo::PEPatcher::patch_pe_to_memory(pe, {}, {}, {}, extras);
  ASSERT_TRUE(rep.import_iat_vas.contains("MessageBoxA"));

  auto img = karyo::PEImage::load_bytes(pe_with_imports, "synthetic_x86.exe");
  ASSERT_NE(img, nullptr);
  ASSERT_EQ(img->arch(), karyo::Arch::X86);

  std::unordered_map<karyo::VA, karyo::IATImportBinding> synth_map;
  std::unordered_map<karyo::VA, karyo::IATImportBinding> iat_map;
  karyo::populate_iat_bindings(*img, synth_map, iat_map);

  ASSERT_EQ(synth_map.size(), 3u);
  ASSERT_EQ(iat_map.size(), 3u);
  EXPECT_EQ(iat_map.at(rep.import_iat_vas.at("GetTickCount")).stdcall_bytes, 0u);
  EXPECT_EQ(iat_map.at(rep.import_iat_vas.at("Sleep")).stdcall_bytes, 4u);
  EXPECT_EQ(iat_map.at(rep.import_iat_vas.at("MessageBoxA")).stdcall_bytes, 16u);
}

TEST(PEImageTest, MapsPEHeadersForPE64AndPE32) {
  auto verify_headers = [](const karyo::PEImage& img, const std::vector<uint8_t>& expected_code) {
    const karyo::VA base = img.image_base();
    const auto& ov = img.base_overlay();

    auto mz = ov.read(base, 2);
    ASSERT_TRUE(mz.has_value());
    EXPECT_EQ(*mz, (std::vector<uint8_t>{'M', 'Z'}));

    auto lfanew = ov.read_const_uint(base + 0x3C, 4);
    ASSERT_TRUE(lfanew.has_value());
    EXPECT_EQ(*lfanew, 0x80u);

    auto pe_sig = ov.read(base + *lfanew, 4);
    ASSERT_TRUE(pe_sig.has_value());
    EXPECT_EQ(*pe_sig, (std::vector<uint8_t>{'P', 'E', 0, 0}));
    auto pe_sig_u32 = ov.read_const_uint(base + *lfanew, 4);
    ASSERT_TRUE(pe_sig_u32.has_value());
    EXPECT_EQ(*pe_sig_u32, 0x00004550u);

    // Headers are mapped constant and zero-filled up to the 0x1000 page boundary (first section RVA).
    EXPECT_TRUE(ov.is_constant(base, 0x1000));
    auto pad_start = ov.read_const_uint(base + 0x200, 4);
    ASSERT_TRUE(pad_start.has_value());
    EXPECT_EQ(*pad_start, 0u);
    auto pad_end = ov.read_const_uint(base + 0xFFC, 4);
    ASSERT_TRUE(pad_end.has_value());
    EXPECT_EQ(*pad_end, 0u);

    // First section (.text at RVA 0x1000) must remain intact.
    auto code_read = ov.read(base + 0x1000, expected_code.size());
    ASSERT_TRUE(code_read.has_value());
    EXPECT_EQ(*code_read, expected_code);
  };

  std::vector<uint8_t> code64 = {0xB8, 0x37, 0x13, 0x00, 0x00, 0xC3};
  std::vector<uint8_t> rdata64 = {0xEF, 0xBE, 0xAD, 0xDE, 0x00, 0x00, 0x00, 0x00};
  auto img64 = karyo::PEImage::load_bytes(build_minimal_pe64(code64, rdata64), "headers64.exe");
  ASSERT_NE(img64, nullptr);
  verify_headers(*img64, code64);

  std::vector<uint8_t> code32 = {0xB8, 0x42, 0x00, 0x00, 0x00, 0xC3};
  auto img32 = karyo::PEImage::load_bytes(build_minimal_pe32(code32), "headers32.exe");
  ASSERT_NE(img32, nullptr);
  verify_headers(*img32, code32);
}

TEST(PEImageTest, EmulateAndConcolicReadOwnPEHeaders) {
  // Function at 0x140001000:
  //   movabs rcx, 0x140000000       ; 48 B9 00 00 00 40 01 00 00 00
  //   mov eax, dword ptr [rcx+0x3C] ; 8B 41 3C
  //   mov eax, dword ptr [rcx+rax]  ; 8B 04 01
  //   ret                           ; C3
  std::vector<uint8_t> code = {
      0x48, 0xB9, 0x00, 0x00, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00, 0x8B, 0x41, 0x3C, 0x8B, 0x04, 0x01, 0xC3,
  };
  std::vector<uint8_t> rdata = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
  auto pe_bytes = build_minimal_pe64(code, rdata);

  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() / "karyo_pe_headers_emu_concolic_test";
  fs::remove_all(tmp_dir);
  fs::create_directories(tmp_dir);
  const fs::path pe_path = tmp_dir / "pe_headers_test.exe";
  const fs::path ws_dir = tmp_dir / "ws";
  {
    std::ofstream ofs(pe_path, std::ios::binary);
    ASSERT_TRUE(ofs.good());
    ofs.write(reinterpret_cast<const char*>(pe_bytes.data()), static_cast<std::streamsize>(pe_bytes.size()));
  }

  auto proj = karyo::Project::create(pe_path.string(), ws_dir.string(), false);
  ASSERT_NE(proj, nullptr);

  const karyo::VA entry_va = 0x140001000ULL;

  // 1. Concrete Unicorn emulation reads [image_base + 0x3C] -> e_lfanew -> [image_base + e_lfanew] == "PE\0\0"
  auto emu = proj->emulate_function(entry_va);
  EXPECT_TRUE(emu.halted_cleanly) << emu.error;
  ASSERT_TRUE(emu.final_regs.contains("rax"));
  EXPECT_EQ(emu.final_regs.at("rax"), 0x00004550ULL);

  // 2. ConcolicExplorer folds both constant PE header reads into `ret i64 17744` (0x00004550).
  karyo::ConcolicOptions copts;
  copts.entry_va = entry_va;
  copts.num_args = 0;
  copts.post_opt.level = karyo::ConcolicOptLevel::Full;
  auto crep = proj->explore_concolic(copts);
  ASSERT_NE(crep.module, nullptr);
  const std::string ir = crep.module->to_ir_string();
  EXPECT_NE(ir.find("ret i64 17744"), std::string::npos) << ir;

  fs::remove_all(tmp_dir);
}

TEST(PEImageTest, EmulatorEnforcesWXPermissionsAndMaxInsnsZero) {
  karyo::MicroEmulator emu(karyo::Arch::X86_64);

  // 1. Writing to read-only `.rdata` (0x140002000) must fault under W^X enforcement.
  //   0x140001000: mov dword ptr [rip + 0xFF6], 0x42   ; C7 05 F6 0F 00 00 42 00 00 00  (next RIP = 0x14000100A)
  //   0x14000100A: ret                                 ; C3
  std::vector<uint8_t> write_rdata_code = {
      0xC7, 0x05, 0xF6, 0x0F, 0x00, 0x00, 0x42, 0x00, 0x00, 0x00, 0xC3,
  };
  std::vector<uint8_t> rdata = {0x11, 0x22, 0x33, 0x44, 0x00, 0x00, 0x00, 0x00};
  auto pe_rdata = karyo::PEImage::load_bytes(build_minimal_pe64(write_rdata_code, rdata), "write_rdata.exe");
  ASSERT_NE(pe_rdata, nullptr);
  auto res_rdata = emu.emulate(*pe_rdata, 0x140001000ULL);
  EXPECT_FALSE(res_rdata.halted_cleanly) << "Write to read-only .rdata should have faulted";
  EXPECT_FALSE(res_rdata.error.empty());

  // 2. Self-modifying write to RX `.text` (0x140001000) must fault under W^X enforcement.
  //   0x140001000: mov byte ptr [rip - 7], 0x90        ; C6 05 F9 FF FF FF 90  (next RIP = 0x140001007 -> target
  //   0x140001000) 0x140001007: ret                                 ; C3
  std::vector<uint8_t> smc_code = {
      0xC6, 0x05, 0xF9, 0xFF, 0xFF, 0xFF, 0x90, 0xC3,
  };
  auto pe_smc = karyo::PEImage::load_bytes(build_minimal_pe64(smc_code, rdata), "smc_text.exe");
  ASSERT_NE(pe_smc, nullptr);
  auto res_smc = emu.emulate(*pe_smc, 0x140001000ULL);
  EXPECT_FALSE(res_smc.halted_cleanly) << "Write to RX .text should have faulted";
  EXPECT_FALSE(res_smc.error.empty());

  // 3. `max_insns == 0` must NOT run unlimited instructions (Unicorn treats count=0 as unlimited).
  //   mov ecx, 50       ; B9 32 00 00 00
  //   dec ecx           ; FF C9
  //   jnz -2            ; 75 FC
  //   mov eax, 1        ; B8 01 00 00 00
  //   ret               ; C3
  std::vector<uint8_t> loop_code = {
      0xB9, 0x32, 0x00, 0x00, 0x00, 0xFF, 0xC9, 0x75, 0xFC, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3,
  };
  auto pe_loop = karyo::PEImage::load_bytes(build_minimal_pe64(loop_code, rdata), "loop.exe");
  ASSERT_NE(pe_loop, nullptr);
  karyo::EmulationOptions zero_opts;
  zero_opts.max_insns = 0;
  zero_opts.count_insns = true;
  auto res_zero = emu.emulate(*pe_loop, 0x140001000ULL, nullptr, zero_opts);
  EXPECT_FALSE(res_zero.halted_cleanly) << "max_insns==0 must not run to clean completion";
  EXPECT_EQ(res_zero.insns_executed, 0u);
  EXPECT_FALSE(res_zero.error.empty());
}

TEST(PEImageTest, EmulatorHitInsnLimitAndVerifyBudgetExceeded) {
  karyo::MicroEmulator emu(karyo::Arch::X86_64);
  const std::vector<uint8_t> rdata(8, 0);

  // Infinite loop: jmp $ (EB FE)
  const std::vector<uint8_t> inf_loop = {0xEB, 0xFE};
  auto pe_inf = karyo::PEImage::load_bytes(build_minimal_pe64(inf_loop, rdata), "inf_loop.exe");
  ASSERT_NE(pe_inf, nullptr);

  karyo::EmulationOptions lim_opts;
  lim_opts.max_insns = 5;
  lim_opts.record_trace = false;
  auto res_lim = emu.emulate(*pe_inf, 0x140001000ULL, nullptr, lim_opts);
  EXPECT_FALSE(res_lim.halted_cleanly);
  EXPECT_TRUE(res_lim.hit_insn_limit);

  karyo::EmulationOptions zero_opts;
  zero_opts.max_insns = 0;
  auto res_zero = emu.emulate(*pe_inf, 0x140001000ULL, nullptr, zero_opts);
  EXPECT_FALSE(res_zero.halted_cleanly);
  EXPECT_TRUE(res_zero.hit_insn_limit);

  // Clean return: mov eax, 7; ret
  const std::vector<uint8_t> clean_ret = {0xB8, 0x07, 0x00, 0x00, 0x00, 0xC3};
  auto pe_clean = karyo::PEImage::load_bytes(build_minimal_pe64(clean_ret, rdata), "clean_ret.exe");
  ASSERT_NE(pe_clean, nullptr);
  auto res_clean = emu.emulate(*pe_clean, 0x140001000ULL);
  EXPECT_TRUE(res_clean.halted_cleanly) << res_clean.error;
  EXPECT_FALSE(res_clean.hit_insn_limit);

  // verify_by_emulation classifies instruction-budget exhaustion structurally as "budget_exceeded".
  karyo::EmulationInputCase ic;
  auto diff = karyo::MicroEmulator::verify_by_emulation(*pe_inf, 0x140001000ULL, *pe_clean, 0x140001000ULL, {ic},
                                                        nullptr, nullptr, false, 10);
  EXPECT_FALSE(diff.passed);
  ASSERT_EQ(diff.results.size(), 1u);
  EXPECT_EQ(diff.results[0].status, "budget_exceeded");
}

TEST(PEImageTest, PEImageSha256MatchesStandardVector) {
  // NIST FIPS 180-4 SHA-256 test vector for "abc" (0x61, 0x62, 0x63):
  const std::vector<uint8_t> abc = {'a', 'b', 'c'};
  auto raw_img = karyo::PEImage::from_raw_code(karyo::Arch::X86_64, 0x140000000ULL, 0x140001000ULL, abc, "abc.bin");
  ASSERT_NE(raw_img, nullptr);
  EXPECT_EQ(raw_img->sha256(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

  // Empty input SHA-256 test vector:
  auto empty_img = karyo::PEImage::from_raw_code(karyo::Arch::X86_64, 0x140000000ULL, 0x140001000ULL, {}, "empty.bin");
  ASSERT_NE(empty_img, nullptr);
  EXPECT_EQ(empty_img->sha256(), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
}

TEST(PEImageTest, Win32AbiDbFastcallAndLeadingUnderscoreSymbols) {
  EXPECT_EQ(karyo::win32_stdcall_pop_bytes("@foo@4"), 0u);
  EXPECT_EQ(karyo::win32_stdcall_pop_bytes("@foo@8"), 0u);
  EXPECT_EQ(karyo::win32_stdcall_pop_bytes("@foo@12"), 4u);
  EXPECT_EQ(karyo::win32_stdcall_pop_bytes("_Bar@12"), 12u);

  auto s_cxx = karyo::lookup_win32_api("_CxxThrowException@8");
  ASSERT_TRUE(s_cxx.has_value());
  EXPECT_TRUE(s_cxx->is_noreturn);

  auto s_exit = karyo::lookup_win32_api("_exit");
  ASSERT_TRUE(s_exit.has_value());
  EXPECT_TRUE(s_exit->is_noreturn);
  EXPECT_EQ(s_exit->x86_stdcall_pop_bytes(), 0u);

  auto s_imp_exit = karyo::lookup_win32_api("__imp__exit");
  ASSERT_TRUE(s_imp_exit.has_value());
  EXPECT_TRUE(s_imp_exit->is_noreturn);

  auto s_ep = karyo::lookup_win32_api("__imp__ExitProcess@4");
  ASSERT_TRUE(s_ep.has_value());
  EXPECT_TRUE(s_ep->is_noreturn);
  EXPECT_EQ(s_ep->x86_stdcall_pop_bytes(), 4u);
}

TEST(PEImageTest, VerifyByEmulationDynamicScratchAvoidsCollisionWithBaseAndMem) {
  // movzx eax, byte ptr [rcx]; mov edx, 0x60000000; add eax, dword ptr [rdx]; ret
  const std::vector<uint8_t> code = {
      0x0F, 0xB6, 0x01,              // movzx eax, byte [rcx]
      0xBA, 0x00, 0x00, 0x00, 0x60,  // mov edx, 0x60000000
      0x03, 0x02,                    // add eax, [rdx]
      0xC3                           // ret
  };
  const std::vector<uint8_t> rdata(8, 0);
  const auto pe_bytes = build_minimal_pe64(code, rdata);
  auto img = karyo::PEImage::load_bytes(pe_bytes, "scratch_collision.exe");
  ASSERT_NE(img, nullptr);

  karyo::EmulationInputCase ic;
  ic.args = {karyo::EmulationArg::from_bytes({0x41})};
  ic.mem[0x60000000ULL] = {0x10, 0x00, 0x00, 0x00};

  auto diff =
      karyo::MicroEmulator::verify_by_emulation(*img, 0x140001000ULL, *img, 0x140001000ULL, {ic}, nullptr, nullptr);
  ASSERT_TRUE(diff.passed) << diff.reason;
  ASSERT_EQ(diff.results.size(), 1u);
  EXPECT_EQ(diff.results[0].expected_ret, 0x51ULL);
}
