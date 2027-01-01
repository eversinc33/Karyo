#include <gtest/gtest.h>
#include <karyo/emulator.hpp>
#include <karyo/iat_binding.hpp>
#include <karyo/intrinsics.hpp>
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

  // Zero-size and unmapped ranges must fail closed (return false without adding empty regions).
  const size_t layers_before = ov.layer_count();
  EXPECT_FALSE(ov.mark_const_range(0x1000, 0, "empty_const"));
  EXPECT_FALSE(ov.mark_mutable_range(0x1000, 0, "empty_mut"));
  EXPECT_FALSE(ov.mark_volatile_range(0x1000, 0, "empty_vol"));
  EXPECT_FALSE(ov.mark_const_range(0x900000, 16, "unmapped"));
  EXPECT_EQ(ov.layer_count(), layers_before);

  // Win32 ABI out-param byte-width table: read-only inputs = 0, fixed scalar/struct out-params = exact width,
  // variable-size output buffers and unknown APIs = std::nullopt (fail closed).
  EXPECT_EQ(karyo::win32_api_arg_write_bytes(karyo::Arch::X86_64, "__karyo_iat_WriteFile", 0),
            std::optional<uint64_t>(0));
  EXPECT_EQ(karyo::win32_api_arg_write_bytes(karyo::Arch::X86_64, "__karyo_iat_WriteFile", 1),
            std::optional<uint64_t>(0));
  EXPECT_EQ(karyo::win32_api_arg_write_bytes(karyo::Arch::X86_64, "__karyo_iat_WriteFile", 3),
            std::optional<uint64_t>(4));
  EXPECT_EQ(karyo::win32_api_arg_write_bytes(karyo::Arch::X86_64, "__karyo_iat_WriteFile", 4),
            std::optional<uint64_t>(32));
  EXPECT_EQ(karyo::win32_api_arg_write_bytes(karyo::Arch::X86, "_WriteFile@20", 4), std::optional<uint64_t>(20));
  EXPECT_EQ(karyo::win32_api_arg_write_bytes(karyo::Arch::X86, "__karyo_iat__WriteFile@20", 3),
            std::optional<uint64_t>(4));
  EXPECT_EQ(karyo::win32_api_arg_write_bytes(karyo::Arch::X86, "__karyo_iat__WriteFile@20", 4),
            std::optional<uint64_t>(20));
  EXPECT_FALSE(karyo::win32_api_arg_write_bytes(karyo::Arch::X86_64, "ReadFile", 1).has_value());
  EXPECT_EQ(karyo::win32_api_arg_write_bytes(karyo::Arch::X86_64, "ReadFile", 3), std::optional<uint64_t>(4));
  EXPECT_EQ(karyo::win32_api_arg_write_bytes(karyo::Arch::X86_64, "RegOpenKeyExW", 4), std::optional<uint64_t>(8));
  EXPECT_EQ(karyo::win32_api_arg_write_bytes(karyo::Arch::X86, "RegOpenKeyExW", 4), std::optional<uint64_t>(4));
  EXPECT_EQ(karyo::win32_api_arg_write_bytes(karyo::Arch::X86_64, "QueryPerformanceCounter", 0),
            std::optional<uint64_t>(8));
  EXPECT_FALSE(karyo::win32_api_arg_write_bytes(karyo::Arch::X86_64, "NotARealWin32Api999", 0).has_value());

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

  // 1. Verify PEImage imports and synthetic IAT slot overlay entries (marked Volatile).
  const auto& imps = proj->image().imports();
  ASSERT_EQ(imps.size(), 3u);
  for (size_t i = 0; i < imps.size(); ++i) {
    const karyo::VA expected_synth = karyo::PEImage::kSyntheticImportBase + i * karyo::PEImage::kSyntheticImportStride;
    EXPECT_FALSE(proj->image().base_overlay().is_constant(imps[i].iat_va, 8));
    EXPECT_FALSE(proj->image().base_overlay().read_const_uint(imps[i].iat_va, 8).has_value());
    auto slot_val = proj->image().base_overlay().read_uint(imps[i].iat_va, 8);
    ASSERT_TRUE(slot_val.has_value());
    EXPECT_EQ(slot_val.value(), expected_synth);
  }
  auto looked_up = proj->image().lookup_import(gtc_iat_va);
  ASSERT_TRUE(looked_up.has_value());
  EXPECT_EQ(looked_up->dll, "KERNEL32.dll");
  EXPECT_EQ(looked_up->name, "GetTickCount");

  // 2. Verify Project::lift_function resolves the IAT call to @__karyo_iat_GetTickCount
  //    without leaving behind a dead load from the IAT slot.
  auto lifted = proj->lift_function(entry_va);
  ASSERT_NE(lifted, nullptr);
  const std::string lifted_ir = lifted->to_ir_string();
  EXPECT_NE(lifted_ir.find("__karyo_iat_GetTickCount"), std::string::npos) << lifted_ir;
  EXPECT_EQ(lifted_ir.find("load i64, ptr addrspace(1)"), std::string::npos) << lifted_ir;

  // 2b. Verify a plain data load `mov rax, [__imp_GetTickCount]; ret` stays a runtime load
  //     and does NOT fold to the synthetic stub address, while a preceding store to the same
  //     IAT slot blocks direct IAT call rewriting.
  {
    const karyo::VA kTestVa = 0x140001000ULL;
    const int32_t load_disp =
        static_cast<int32_t>(static_cast<int64_t>(gtc_iat_va) - static_cast<int64_t>(kTestVa + 7));
    std::vector<uint8_t> data_load_code = {
        0x48,
        0x8B,
        0x05,
        static_cast<uint8_t>(load_disp & 0xFF),
        static_cast<uint8_t>((load_disp >> 8) & 0xFF),
        static_cast<uint8_t>((load_disp >> 16) & 0xFF),
        static_cast<uint8_t>((load_disp >> 24) & 0xFF),
        0xC3,
    };
    karyo::OverlayMap ov_dl = proj->image().clone_overlay();
    ov_dl.add_region(kTestVa, data_load_code, karyo::MemoryMutability::Constant, ".text");
    karyo::LiftOptions lopts;
    karyo::populate_iat_bindings(proj->image(), lopts);
    auto dl_mod = proj->lifter().lift_cfg(proj->disasm().build_cfg(ov_dl, kTestVa), ov_dl, "iat_data_load", lopts);
    const std::string dl_ir = dl_mod->to_ir_string();
    EXPECT_NE(dl_ir.find("load i64, ptr addrspace(1)"), std::string::npos) << dl_ir;
    EXPECT_EQ(dl_ir.find(std::to_string(karyo::PEImage::kSyntheticImportBase)), std::string::npos) << dl_ir;

    // mov [rdx], rcx (3B); call [rip + disp] (6B); ret
    const int32_t c_disp = static_cast<int32_t>(static_cast<int64_t>(gtc_iat_va) - static_cast<int64_t>(kTestVa + 9));
    std::vector<uint8_t> clobbered_iat_code = {
        0x48,
        0x89,
        0x0A,
        0xFF,
        0x15,
        static_cast<uint8_t>(c_disp & 0xFF),
        static_cast<uint8_t>((c_disp >> 8) & 0xFF),
        static_cast<uint8_t>((c_disp >> 16) & 0xFF),
        static_cast<uint8_t>((c_disp >> 24) & 0xFF),
        0xC3,
    };
    karyo::OverlayMap ov_ci = proj->image().clone_overlay();
    ov_ci.add_region(kTestVa, clobbered_iat_code, karyo::MemoryMutability::Constant, ".text");
    auto ci_mod = proj->lifter().lift_cfg(proj->disasm().build_cfg(ov_ci, kTestVa), ov_ci, "iat_clobbered", lopts);
    const std::string ci_ir = ci_mod->to_ir_string();
    EXPECT_EQ(ci_ir.find("__karyo_iat_GetTickCount"), std::string::npos) << ci_ir;
    EXPECT_NE(ci_ir.find(karyo::intrinsics::kCallIndirect.str()), std::string::npos) << ci_ir;
  }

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

  proj.reset();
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

  proj.reset();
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

TEST(PEImageTest, Phase2Soundness_VerifyByEmulationDetectsStdcallVsCdeclEspMismatch) {
  // x86 stdcall (ret 8) vs cdecl (ret), both returning eax = 42.
  const std::vector<uint8_t> stdcall_code = {0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC2, 0x08, 0x00};
  const std::vector<uint8_t> cdecl_code = {0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3};
  auto pe_a = karyo::PEImage::load_bytes(build_minimal_pe32(stdcall_code), "std8.exe");
  auto pe_b = karyo::PEImage::load_bytes(build_minimal_pe32(cdecl_code), "cdecl.exe");
  ASSERT_NE(pe_a, nullptr);
  ASSERT_NE(pe_b, nullptr);

  karyo::EmulationInputCase ic;
  ic.stack_args = {1, 2};
  auto diff =
      karyo::MicroEmulator::verify_by_emulation(*pe_a, 0x00401000ULL, *pe_b, 0x00401000ULL, {ic}, nullptr, nullptr);
  EXPECT_FALSE(diff.passed);
  ASSERT_EQ(diff.results.size(), 1u);
  EXPECT_EQ(diff.results[0].status, "abi_mismatch");
}

TEST(PEImageTest, Phase2Soundness_VerifyByEmulationDetectsCalleeSavedClobberAndDirectionFlag) {
  const std::vector<uint8_t> rdata(8, 0);
  // Good: mov eax, ecx; ret
  const std::vector<uint8_t> good_code = {0x89, 0xC8, 0xC3};
  // Bad 1: xor ebx, ebx; mov eax, ecx; ret (clobbers callee-saved RBX to 0)
  const std::vector<uint8_t> clob_rbx = {0x31, 0xDB, 0x89, 0xC8, 0xC3};
  // Bad 2: std; mov eax, ecx; ret (leaves Direction Flag DF=1)
  const std::vector<uint8_t> dirty_df = {0xFD, 0x89, 0xC8, 0xC3};

  auto pe_good = karyo::PEImage::load_bytes(build_minimal_pe64(good_code, rdata), "good64.exe");
  auto pe_rbx = karyo::PEImage::load_bytes(build_minimal_pe64(clob_rbx, rdata), "rbx64.exe");
  auto pe_df = karyo::PEImage::load_bytes(build_minimal_pe64(dirty_df, rdata), "df64.exe");
  ASSERT_NE(pe_good, nullptr);
  ASSERT_NE(pe_rbx, nullptr);
  ASSERT_NE(pe_df, nullptr);

  karyo::EmulationInputCase ic;
  ic.args = {karyo::EmulationArg::from_scalar(7)};

  auto diff_rbx = karyo::MicroEmulator::verify_by_emulation(*pe_good, 0x140001000ULL, *pe_rbx, 0x140001000ULL, {ic},
                                                            nullptr, nullptr);
  EXPECT_FALSE(diff_rbx.passed);
  ASSERT_EQ(diff_rbx.results.size(), 1u);
  EXPECT_EQ(diff_rbx.results[0].status, "abi_mismatch");

  auto diff_df = karyo::MicroEmulator::verify_by_emulation(*pe_good, 0x140001000ULL, *pe_df, 0x140001000ULL, {ic},
                                                           nullptr, nullptr);
  EXPECT_FALSE(diff_df.passed);
  ASSERT_EQ(diff_df.results.size(), 1u);
  EXPECT_EQ(diff_df.results[0].status, "abi_mismatch");
}

TEST(PEImageTest, Phase2Soundness_VerifyByEmulationDetectsEdxXmm0AndAutoBufferMutation) {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path() / "karyo_phase2_emu_diff_test";
  fs::remove_all(tmp_dir);
  fs::create_directories(tmp_dir);

  // (a) x86 i64 return: original returns eax=1, edx=2; candidate IR returns i64 ((3<<32)|1) (eax=1, edx=3).
  {
    const std::vector<uint8_t> code32 = {
        0xB8, 0x01, 0x00, 0x00, 0x00,  // mov eax, 1
        0xBA, 0x02, 0x00, 0x00, 0x00,  // mov edx, 2
        0xC3                           // ret
    };
    const fs::path exe32 = tmp_dir / "ret64_32.exe";
    {
      std::ofstream ofs(exe32, std::ios::binary);
      auto bytes32 = build_minimal_pe32(code32);
      ofs.write(reinterpret_cast<const char*>(bytes32.data()), static_cast<std::streamsize>(bytes32.size()));
    }
    auto proj = karyo::Project::create(exe32.string(), (tmp_dir / "ws32").string(), false);
    ASSERT_NE(proj, nullptr);

    auto cand = karyo::LiftedModule::from_ir(R"(
define i64 @sub_401000() {
entry:
  ret i64 12884901889
}
)",
                                             karyo::Arch::X86, 0x00401000ULL);
    ASSERT_NE(cand, nullptr);
    cand->set_image_bounds(proj->image().image_base(), proj->image().image_end());

    karyo::EmulationInputCase ic;
    auto diff = proj->verify_by_emulation(0x00401000ULL, {ic}, cand.get());
    EXPECT_FALSE(diff.passed);
    ASSERT_EQ(diff.results.size(), 1u);
    EXPECT_EQ(diff.results[0].status, "ret_mismatch");
  }

  // (b) x64 FP return: original returns xmm0 = 1.0 (0x3FF0000000000000); candidate returns 2.0.
  {
    const std::vector<uint8_t> code64 = {
        0x48, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF0, 0x3F,  // movabs rax, 0x3FF0000000000000 (1.0)
        0x66, 0x48, 0x0F, 0x6E, 0xC0,                                // movq xmm0, rax
        0x31, 0xC0,                                                  // xor eax, eax
        0xC3                                                         // ret
    };
    const fs::path exe64 = tmp_dir / "ret_xmm0_64.exe";
    {
      std::ofstream ofs(exe64, std::ios::binary);
      auto bytes64 = build_minimal_pe64(code64, std::vector<uint8_t>(8, 0));
      ofs.write(reinterpret_cast<const char*>(bytes64.data()), static_cast<std::streamsize>(bytes64.size()));
    }
    auto proj = karyo::Project::create(exe64.string(), (tmp_dir / "ws64").string(), false);
    ASSERT_NE(proj, nullptr);

    auto cand = karyo::LiftedModule::from_ir(R"(
define double @sub_140001000() {
entry:
  ret double 2.0
}
)",
                                             karyo::Arch::X86_64, 0x140001000ULL);
    ASSERT_NE(cand, nullptr);
    cand->set_image_bounds(proj->image().image_base(), proj->image().image_end());

    karyo::EmulationInputCase ic;
    auto diff = proj->verify_by_emulation(0x140001000ULL, {ic}, cand.get());
    EXPECT_FALSE(diff.passed);
    ASSERT_EQ(diff.results.size(), 1u);
    EXPECT_EQ(diff.results[0].status, "ret_mismatch");
  }

  // (c) Auto-marshaled byte-buffer argument mutated differently in place without explicit `compare_mem`.
  {
    const std::vector<uint8_t> rdata(8, 0);
    // mov byte ptr [rcx], 0x41; xor eax, eax; ret
    const std::vector<uint8_t> buf_a = {0xC6, 0x01, 0x41, 0x31, 0xC0, 0xC3};
    // mov byte ptr [rcx], 0x42; xor eax, eax; ret
    const std::vector<uint8_t> buf_b = {0xC6, 0x01, 0x42, 0x31, 0xC0, 0xC3};
    auto pe_a = karyo::PEImage::load_bytes(build_minimal_pe64(buf_a, rdata), "bufa.exe");
    auto pe_b = karyo::PEImage::load_bytes(build_minimal_pe64(buf_b, rdata), "bufb.exe");
    ASSERT_NE(pe_a, nullptr);
    ASSERT_NE(pe_b, nullptr);

    karyo::EmulationInputCase ic;
    ic.args = {karyo::EmulationArg::from_bytes({'a', 'b', 'c', 'd'})};
    auto diff =
        karyo::MicroEmulator::verify_by_emulation(*pe_a, 0x140001000ULL, *pe_b, 0x140001000ULL, {ic}, nullptr, nullptr);
    EXPECT_FALSE(diff.passed);
    ASSERT_EQ(diff.results.size(), 1u);
    EXPECT_EQ(diff.results[0].status, "mem_mismatch");
  }

  fs::remove_all(tmp_dir);
}

TEST(PEImageTest, Phase2Soundness_EmulateX86ReadsFsSegmentTebAndPeb) {
  // x86-32: mov eax, fs:[0x18]; mov edx, fs:[0x30]; mov ecx, fs:[0x00]; ret
  const std::vector<uint8_t> code32 = {
      0x64, 0xA1, 0x18, 0x00, 0x00, 0x00,        // mov eax, fs:[0x18] (TebSelf -> 0x7FFDF000)
      0x64, 0x8B, 0x15, 0x30, 0x00, 0x00, 0x00,  // mov edx, fs:[0x30] (PEB -> 0x7FFD8000)
      0x64, 0x8B, 0x0D, 0x00, 0x00, 0x00, 0x00,  // mov ecx, fs:[0x00] (SEH -> 0xFFFFFFFF)
      0xC3                                       // ret
  };
  auto img = karyo::PEImage::load_bytes(build_minimal_pe32(code32), "fs_teb32.exe");
  ASSERT_NE(img, nullptr);

  karyo::MicroEmulator emu(karyo::Arch::X86);
  karyo::EmulationOptions opts;
  opts.map_teb_peb = true;
  auto res = emu.emulate(*img, 0x00401000ULL, nullptr, opts);
  ASSERT_TRUE(res.halted_cleanly) << res.error;
  EXPECT_EQ(res.final_regs["eax"], 0x7FFDF000ULL);
  EXPECT_EQ(res.final_regs["edx"], 0x7FFD8000ULL);
  EXPECT_EQ(res.final_regs["ecx"], 0xFFFFFFFFULL);
}

TEST(PEImageTest, Phase2Soundness_StubIatHaltsCleanlyOnNoreturnApi) {
  std::vector<uint8_t> placeholder(16, 0x90);
  std::vector<uint8_t> rdata(8, 0);
  auto base_pe = build_minimal_pe64(placeholder, rdata);

  karyo::PatchExtras add_extras;
  add_extras.add_imports["KERNEL32.dll"] = {"ExitProcess"};
  auto [rep1, pe_with_imp] = karyo::PEPatcher::patch_pe_to_memory(base_pe, {}, {}, {}, add_extras);
  ASSERT_TRUE(rep1.import_iat_vas.contains("ExitProcess"));

  const karyo::VA entry_va = 0x140001000ULL;
  const karyo::VA ep_iat_va = rep1.import_iat_vas.at("ExitProcess");
  const int32_t disp32 = static_cast<int32_t>(static_cast<int64_t>(ep_iat_va) - static_cast<int64_t>(entry_va + 6));
  // call qword ptr [__imp_ExitProcess]; ud2
  const std::vector<uint8_t> code = {
      0xFF,
      0x15,
      static_cast<uint8_t>(disp32 & 0xFF),
      static_cast<uint8_t>((disp32 >> 8) & 0xFF),
      static_cast<uint8_t>((disp32 >> 16) & 0xFF),
      static_cast<uint8_t>((disp32 >> 24) & 0xFF),
      0x0F,
      0x0B,  // ud2 (must never execute!)
  };

  karyo::PatchExtras patch_extras;
  patch_extras.raw_patches.emplace_back(entry_va, code);
  auto [rep2, final_pe] = karyo::PEPatcher::patch_pe_to_memory(pe_with_imp, {}, {}, {}, patch_extras);
  (void)rep2;

  auto img = karyo::PEImage::load_bytes(final_pe, "exitproc.exe");
  ASSERT_NE(img, nullptr);

  karyo::MicroEmulator emu(karyo::Arch::X86_64);
  karyo::EmulationOptions opts;
  opts.stub_iat = true;
  opts.initial_regs["rcx"] = 0;
  auto res = emu.emulate(*img, entry_va, nullptr, opts);
  EXPECT_TRUE(res.halted_cleanly) << res.error;
  EXPECT_EQ(res.final_pc, karyo::PEImage::kSyntheticImportBase);
}

TEST(PEImageTest, Win32AbiDbExplicit64BitStackBytes) {
  auto set_ptr_ex = karyo::lookup_win32_api("SetFilePointerEx");
  ASSERT_TRUE(set_ptr_ex.has_value());
  EXPECT_TRUE(set_ptr_ex->is_stdcall);
  EXPECT_EQ(set_ptr_ex->x86_stdcall_pop_bytes(), 20u);
  EXPECT_EQ(karyo::win32_stdcall_pop_bytes("__imp_SetFilePointerEx"), 20u);

  auto set_valid = karyo::lookup_win32_api("SetFileValidData");
  ASSERT_TRUE(set_valid.has_value());
  EXPECT_TRUE(set_valid->is_stdcall);
  EXPECT_EQ(set_valid->x86_stdcall_pop_bytes(), 12u);

  auto ver_mask = karyo::lookup_win32_api("VerSetConditionMask");
  ASSERT_TRUE(ver_mask.has_value());
  EXPECT_TRUE(ver_mask->is_stdcall);
  EXPECT_EQ(ver_mask->x86_stdcall_pop_bytes(), 16u);

  auto close_h = karyo::lookup_win32_api("CloseHandle");
  ASSERT_TRUE(close_h.has_value());
  EXPECT_EQ(close_h->x86_stdcall_pop_bytes(), 4u);
}

TEST(PEImageTest, Win32AbiDbGeneratedTableWdmFastcallVariadicAndDiagnostics) {
  EXPECT_GT(karyo::win32_abi_db_size(), 30000u);

  // WDM / WDK exports (not in the old 122-entry handwritten map).
  auto stall = karyo::lookup_win32_api("KeStallExecutionProcessor");
  ASSERT_TRUE(stall.has_value());
  EXPECT_TRUE(stall->has_known_arity());
  EXPECT_EQ(stall->num_args, 1u);
  EXPECT_EQ(stall->x86_stdcall_pop_bytes(), 4u);

  auto set_bits = karyo::lookup_win32_api("RtlSetBits");
  ASSERT_TRUE(set_bits.has_value());
  EXPECT_EQ(set_bits->num_args, 3u);
  EXPECT_EQ(set_bits->x86_stdcall_pop_bytes(), 12u);

  auto phys = karyo::lookup_win32_api("MmGetPhysicalAddress");
  ASSERT_TRUE(phys.has_value());
  EXPECT_EQ(phys->num_args, 1u);
  EXPECT_EQ(phys->x86_stdcall_pop_bytes(), 4u);

  auto bugcheck = karyo::lookup_win32_api("KeBugCheckEx");
  ASSERT_TRUE(bugcheck.has_value());
  EXPECT_TRUE(bugcheck->is_noreturn);
  EXPECT_EQ(bugcheck->num_args, 5u);
  EXPECT_EQ(bugcheck->x86_stdcall_pop_bytes(), 20u);

  // x86 __fastcall kernel exports corrected via MinGW-w64 lib32 metadata.
  auto iof = karyo::lookup_win32_api("IofCompleteRequest");
  ASSERT_TRUE(iof.has_value());
  EXPECT_TRUE(iof->is_fastcall);
  EXPECT_FALSE(iof->is_stdcall);
  EXPECT_EQ(iof->num_args, 2u);
  EXPECT_EQ(iof->x86_stdcall_pop_bytes(), 0u);

  auto exf = karyo::lookup_win32_api("ExfInterlockedInsertHeadList");
  ASSERT_TRUE(exf.has_value());
  EXPECT_TRUE(exf->is_fastcall);
  EXPECT_EQ(exf->num_args, 3u);
  EXPECT_EQ(exf->x86_stdcall_pop_bytes(), 4u);

  // Variadic cdecl APIs must never clamp arity or emit stdcall stack pop.
  auto dbg = karyo::lookup_win32_api("DbgPrint");
  ASSERT_TRUE(dbg.has_value());
  EXPECT_TRUE(dbg->is_variadic);
  EXPECT_FALSE(dbg->has_known_arity());
  EXPECT_FALSE(dbg->is_stdcall);
  EXPECT_EQ(dbg->x86_stdcall_pop_bytes(), 0u);

  auto wsp = karyo::lookup_win32_api("wsprintfA");
  ASSERT_TRUE(wsp.has_value());
  EXPECT_TRUE(wsp->is_variadic);
  EXPECT_FALSE(wsp->has_known_arity());
  EXPECT_EQ(wsp->x86_stdcall_pop_bytes(), 0u);

  // CRT cdecl & noreturn APIs from MinGW headers / import libs.
  auto mal = karyo::lookup_win32_api("malloc");
  ASSERT_TRUE(mal.has_value());
  EXPECT_FALSE(mal->is_stdcall);
  EXPECT_EQ(mal->num_args, 1u);
  EXPECT_EQ(mal->x86_stdcall_pop_bytes(), 0u);

  auto inv = karyo::lookup_win32_api("_invalid_parameter_noinfo_noreturn");
  ASSERT_TRUE(inv.has_value());
  EXPECT_TRUE(inv->is_noreturn);
  EXPECT_FALSE(inv->is_stdcall);

  // MinGW-only undocumented NTDLL export carries exact x86 stack pop bytes.
  auto ntp = karyo::lookup_win32_api("NtProtectVirtualMemory");
  ASSERT_TRUE(ntp.has_value());
  EXPECT_TRUE(ntp->is_stdcall);
  EXPECT_FALSE(ntp->has_known_arity());
  EXPECT_EQ(ntp->x86_stdcall_pop_bytes(), 20u);

  // Corrupt gendef DATA exports with huge / non-4-aligned @N must be rejected.
  EXPECT_FALSE(karyo::lookup_win32_api("NdrTypeFlags").has_value());
  EXPECT_FALSE(karyo::lookup_win32_api("SimpleTypeAlignment").has_value());
  EXPECT_FALSE(karyo::lookup_win32_api("SimpleTypeBufferSize").has_value());
  EXPECT_FALSE(karyo::lookup_win32_api("SimpleTypeMemorySize").has_value());
  EXPECT_FALSE(karyo::lookup_win32_api("_wctype").has_value());
  EXPECT_EQ(karyo::win32_stdcall_pop_bytes("NdrTypeFlags"), 0u);

  // Header-corrected WDK/kernel FASTCALL exports, gendef FASTCALL, @0 stdcall, @4 fastcall, and Nt/Zw mirroring.
  auto obf_deref = karyo::lookup_win32_api("ObfDereferenceObjectWithTag");
  ASSERT_TRUE(obf_deref.has_value());
  EXPECT_TRUE(obf_deref->is_fastcall);
  EXPECT_FALSE(obf_deref->is_stdcall);
  EXPECT_EQ(obf_deref->num_args, 2u);
  EXPECT_EQ(obf_deref->x86_stdcall_pop_bytes(), 0u);

  auto slist = karyo::lookup_win32_api("InterlockedPushListSList");
  ASSERT_TRUE(slist.has_value());
  EXPECT_TRUE(slist->is_fastcall);
  EXPECT_FALSE(slist->is_stdcall);
  EXPECT_EQ(slist->num_args, 4u);
  EXPECT_EQ(slist->x86_stdcall_pop_bytes(), 8u);

  auto rpc_assoc = karyo::lookup_win32_api("I_RpcGetAssociationContext");
  ASSERT_TRUE(rpc_assoc.has_value());
  EXPECT_TRUE(rpc_assoc->is_stdcall);
  EXPECT_FALSE(rpc_assoc->has_known_arity());
  EXPECT_EQ(rpc_assoc->x86_stdcall_pop_bytes(), 4u);

  auto adsi = karyo::lookup_win32_api("ADSIPrint");
  ASSERT_TRUE(adsi.has_value());
  EXPECT_TRUE(adsi->has_known_arity());
  EXPECT_EQ(adsi->num_args, 0u);
  EXPECT_EQ(adsi->x86_stdcall_pop_bytes(), 0u);

  auto pushlock_acq = karyo::lookup_win32_api("ExfAcquirePushLockExclusive");
  ASSERT_TRUE(pushlock_acq.has_value());
  EXPECT_TRUE(pushlock_acq->is_fastcall);
  EXPECT_TRUE(pushlock_acq->has_known_arity());
  EXPECT_EQ(pushlock_acq->num_args, 1u);
  EXPECT_EQ(pushlock_acq->x86_stdcall_pop_bytes(), 0u);

  auto pushlock_rel = karyo::lookup_win32_api("ExfReleasePushLock");
  ASSERT_TRUE(pushlock_rel.has_value());
  EXPECT_TRUE(pushlock_rel->is_fastcall);
  EXPECT_FALSE(pushlock_rel->has_known_arity());
  EXPECT_EQ(pushlock_rel->x86_stdcall_pop_bytes(), 0u);

  auto nt_flush = karyo::lookup_win32_api("NtFlushInstructionCache");
  ASSERT_TRUE(nt_flush.has_value());
  EXPECT_EQ(nt_flush->num_args, 3u);
  EXPECT_EQ(nt_flush->x86_stdcall_pop_bytes(), 12u);

  auto amsg = karyo::lookup_win32_api("_amsg_exit");
  ASSERT_TRUE(amsg.has_value());
  EXPECT_TRUE(amsg->is_noreturn);
  EXPECT_FALSE(amsg->is_stdcall);
  EXPECT_EQ(amsg->num_args, 1u);

  // x64 WDK/WDM/SEH APIs from MinGW-w64 x64 headers and Code Integrity exports.
  auto ke_acq = karyo::lookup_win32_api("KeAcquireSpinLockRaiseToDpc");
  ASSERT_TRUE(ke_acq.has_value());
  EXPECT_TRUE(ke_acq->has_known_arity());
  EXPECT_EQ(ke_acq->num_args, 1u);
  EXPECT_FALSE(ke_acq->is_stdcall);
  EXPECT_FALSE(ke_acq->is_fastcall);
  EXPECT_FALSE(ke_acq->is_noreturn);
  EXPECT_FALSE(ke_acq->is_variadic);
  EXPECT_TRUE(ke_acq->is_x64_only);

  auto ex_slist = karyo::lookup_win32_api("ExQueryDepthSList");
  ASSERT_TRUE(ex_slist.has_value());
  EXPECT_TRUE(ex_slist->has_known_arity());
  EXPECT_EQ(ex_slist->num_args, 1u);
  EXPECT_FALSE(ex_slist->is_stdcall);
  EXPECT_FALSE(ex_slist->is_fastcall);
  EXPECT_FALSE(ex_slist->is_noreturn);
  EXPECT_TRUE(ex_slist->is_x64_only);

  auto wmi_prov = karyo::lookup_win32_api("IoWMIDeviceObjectToProviderId");
  ASSERT_TRUE(wmi_prov.has_value());
  EXPECT_TRUE(wmi_prov->has_known_arity());
  EXPECT_EQ(wmi_prov->num_args, 1u);
  EXPECT_FALSE(wmi_prov->is_stdcall);
  EXPECT_FALSE(wmi_prov->is_fastcall);
  EXPECT_FALSE(wmi_prov->is_noreturn);
  EXPECT_TRUE(wmi_prov->is_x64_only);

  auto wmi_trace = karyo::lookup_win32_api("WmiTraceMessage");
  ASSERT_TRUE(wmi_trace.has_value());
  EXPECT_TRUE(wmi_trace->is_variadic);
  EXPECT_FALSE(wmi_trace->has_known_arity());
  EXPECT_FALSE(wmi_trace->is_stdcall);
  EXPECT_FALSE(wmi_trace->is_fastcall);
  EXPECT_FALSE(wmi_trace->is_x64_only);
  EXPECT_EQ(wmi_trace->num_args, karyo::Win32ApiSig::kUnknownArity);
  EXPECT_EQ(wmi_trace->x86_stdcall_pop_bytes(), 0u);

  auto seh_handler = karyo::lookup_win32_api("__C_specific_handler");
  ASSERT_TRUE(seh_handler.has_value());
  EXPECT_TRUE(seh_handler->has_known_arity());
  EXPECT_EQ(seh_handler->num_args, 4u);
  EXPECT_FALSE(seh_handler->is_stdcall);
  EXPECT_FALSE(seh_handler->is_fastcall);
  EXPECT_FALSE(seh_handler->is_noreturn);
  EXPECT_TRUE(seh_handler->is_x64_only);

  auto nt_job_tok = karyo::lookup_win32_api("NtOpenJobObjectToken");
  ASSERT_TRUE(nt_job_tok.has_value());
  EXPECT_TRUE(nt_job_tok->has_known_arity());
  EXPECT_EQ(nt_job_tok->num_args, 3u);
  EXPECT_TRUE(nt_job_tok->is_x64_only);
  EXPECT_EQ(nt_job_tok->x86_stdcall_pop_bytes(), 0u);

  auto ci_free = karyo::lookup_win32_api("CiFreePolicyInfo");
  ASSERT_TRUE(ci_free.has_value());
  EXPECT_TRUE(ci_free->has_known_arity());
  EXPECT_EQ(ci_free->num_args, 1u);
  EXPECT_TRUE(ci_free->is_stdcall);
  EXPECT_FALSE(ci_free->is_fastcall);
  EXPECT_FALSE(ci_free->is_noreturn);
  EXPECT_FALSE(ci_free->is_x64_only);
  EXPECT_EQ(ci_free->x86_stdcall_pop_bytes(), 4u);

  auto ci_validate = karyo::lookup_win32_api("CiValidateFileObject");
  ASSERT_TRUE(ci_validate.has_value());
  EXPECT_TRUE(ci_validate->has_known_arity());
  EXPECT_EQ(ci_validate->num_args, 8u);
  EXPECT_TRUE(ci_validate->is_stdcall);
  EXPECT_FALSE(ci_validate->is_fastcall);
  EXPECT_FALSE(ci_validate->is_noreturn);
  EXPECT_FALSE(ci_validate->is_x64_only);
  EXPECT_EQ(ci_validate->x86_stdcall_pop_bytes(), 32u);

  auto ps_peb = karyo::lookup_win32_api("PsGetProcessPeb");
  ASSERT_TRUE(ps_peb.has_value());
  EXPECT_TRUE(ps_peb->has_known_arity());
  EXPECT_EQ(ps_peb->num_args, 1u);
  EXPECT_TRUE(ps_peb->is_stdcall);
  EXPECT_FALSE(ps_peb->is_fastcall);
  EXPECT_FALSE(ps_peb->is_noreturn);
  EXPECT_FALSE(ps_peb->is_x64_only);
  EXPECT_EQ(ps_peb->x86_stdcall_pop_bytes(), 4u);

  // x64-only header entries must fail closed on Arch::X86 unless COFF `@N` decoration is present.
  EXPECT_EQ(karyo::classify_win32_api_abi(karyo::Arch::X86_64, "NtOpenJobObjectToken"),
            karyo::Win32ApiAbiStatus::Known);
  EXPECT_EQ(karyo::classify_win32_api_abi(karyo::Arch::X86, "NtOpenJobObjectToken"),
            karyo::Win32ApiAbiStatus::NotFound);
  EXPECT_EQ(karyo::classify_win32_api_abi(karyo::Arch::X86, "NtOpenJobObjectToken@12"),
            karyo::Win32ApiAbiStatus::Known);
  EXPECT_EQ(karyo::win32_stdcall_pop_bytes("NtOpenJobObjectToken"), 0u);
  EXPECT_EQ(karyo::win32_stdcall_pop_bytes("NtOpenJobObjectToken@12"), 12u);
  EXPECT_EQ(karyo::classify_win32_api_abi(karyo::Arch::X86_64, "KeAcquireSpinLockRaiseToDpc"),
            karyo::Win32ApiAbiStatus::Known);
  EXPECT_EQ(karyo::classify_win32_api_abi(karyo::Arch::X86, "KeAcquireSpinLockRaiseToDpc"),
            karyo::Win32ApiAbiStatus::NotFound);
  EXPECT_EQ(karyo::classify_win32_api_abi(karyo::Arch::X86, "WmiTraceMessage"), karyo::Win32ApiAbiStatus::Known);
  EXPECT_EQ(karyo::classify_win32_api_abi(karyo::Arch::X86, "PsGetProcessPeb"), karyo::Win32ApiAbiStatus::Known);

  // Kernel data globals and compiler stack-probe helpers must stay excluded.
  EXPECT_FALSE(karyo::lookup_win32_api("IoFileObjectType").has_value());
  EXPECT_FALSE(karyo::lookup_win32_api("KdDebuggerNotPresent").has_value());
  EXPECT_FALSE(karyo::lookup_win32_api("MmHighestUserAddress").has_value());
  EXPECT_FALSE(karyo::lookup_win32_api("MmSystemRangeStart").has_value());
  EXPECT_FALSE(karyo::lookup_win32_api("PsLoadedModuleList").has_value());
  EXPECT_FALSE(karyo::lookup_win32_api("PsProcessType").has_value());
  EXPECT_FALSE(karyo::lookup_win32_api("PsThreadType").has_value());
  EXPECT_FALSE(karyo::lookup_win32_api("__chkstk").has_value());

  // Unified ABI classifier across x86 and x64.
  EXPECT_EQ(karyo::classify_win32_api_abi(karyo::Arch::X86_64, "VirtualAlloc"), karyo::Win32ApiAbiStatus::Known);
  EXPECT_EQ(karyo::classify_win32_api_abi(karyo::Arch::X86_64, "DbgPrint"), karyo::Win32ApiAbiStatus::Known);
  EXPECT_EQ(karyo::classify_win32_api_abi(karyo::Arch::X86_64, "NtProtectVirtualMemory"),
            karyo::Win32ApiAbiStatus::X86CleanupOnly);
  EXPECT_EQ(karyo::classify_win32_api_abi(karyo::Arch::X86, "NtProtectVirtualMemory"), karyo::Win32ApiAbiStatus::Known);
  EXPECT_EQ(karyo::classify_win32_api_abi(karyo::Arch::X86, "ExfReleasePushLock"), karyo::Win32ApiAbiStatus::Known);
  EXPECT_EQ(karyo::classify_win32_api_abi(karyo::Arch::X86_64, "ExfReleasePushLock"),
            karyo::Win32ApiAbiStatus::X86CleanupOnly);
  EXPECT_EQ(karyo::classify_win32_api_abi(karyo::Arch::X86, "@CustomFast@12"), karyo::Win32ApiAbiStatus::Known);
  EXPECT_EQ(karyo::classify_win32_api_abi(karyo::Arch::X86_64, "@CustomFast@12"), karyo::Win32ApiAbiStatus::NotFound);

  // Unknown API returns nullopt and formats actionable override instructions.
  EXPECT_FALSE(karyo::lookup_win32_api("MyCustomNonexistentDllApi").has_value());
  const std::string diag64 = karyo::format_unknown_api_diagnostic(karyo::Arch::X86_64, "custom.dll", "SecretFn",
                                                                  0x7DF00000ULL, 0x140002000ULL);
  EXPECT_NE(diag64.find("custom.dll!SecretFn"), std::string::npos);
  EXPECT_NE(diag64.find("CallBoundarySpec(callee_effects="), std::string::npos);
  EXPECT_NE(diag64.find("iat_callee_effects(arities={'SecretFn': <N>})"), std::string::npos);

  const std::string diag32 =
      karyo::format_unknown_api_diagnostic(karyo::Arch::X86, "custom.dll", "SecretFn", 0x7DF00000ULL, 0x402000ULL);
  EXPECT_NE(diag32.find("stdcall_pop_bytes"), std::string::npos);
  EXPECT_NE(diag32.find("calling_conv"), std::string::npos);
  EXPECT_EQ(diag32.find("iat_callee_effects(arities="), std::string::npos);

  const std::string diag_arity_only =
      karyo::format_unknown_api_diagnostic(karyo::Arch::X86_64, "crt.dll", "SomeCdecl", 0x7DF00010ULL, 0x140002010ULL,
                                           karyo::Win32ApiAbiStatus::ArityUnknown);
  EXPECT_EQ(diag_arity_only.find("only x86 stack cleanup bytes"), std::string::npos);
  EXPECT_NE(diag_arity_only.find("exact parameter count is not in win32_abi_db"), std::string::npos);
}

TEST(MicroEmulatorTest, ProtectRangesSelfModifyingTextX64AndX86) {
  // x86-64:
  //   0x00: C6 05 03 00 00 00 42  mov byte ptr [rip + 3], 0x42   ; patches imm8 at offset 10
  //   0x07: EB 00                 jmp short $+2
  //   0x09: B8 00 00 00 00        mov eax, 0
  //   0x0E: C3                    ret
  {
    const std::vector<uint8_t> code64 = {
        0xC6, 0x05, 0x03, 0x00, 0x00, 0x00, 0x42, 0xEB, 0x00, 0xB8, 0x00, 0x00, 0x00, 0x00, 0xC3,
    };
    auto img = karyo::PEImage::load_bytes(build_minimal_pe64(code64, std::vector<uint8_t>(8, 0)), "smc64.exe");
    ASSERT_NE(img, nullptr);

    const karyo::VA text_va = 0x140001000ULL;
    karyo::MicroEmulator emu(karyo::Arch::X86_64);

    // Default strict W^X faults on write to r-x .text.
    auto res_wx = emu.emulate(*img, text_va);
    EXPECT_FALSE(res_wx.halted_cleanly);
    EXPECT_NE(res_wx.error.find("UC_ERR_WRITE_PROT"), std::string::npos) << res_wx.error;

    // Explicit VirtualProtect-style rwx override allows self-modification and captures patched bytes.
    karyo::EmulationOptions opts;
    opts.protect_ranges.push_back(
        {text_va, code64.size(), karyo::MemPerm::Read | karyo::MemPerm::Write | karyo::MemPerm::Exec});
    opts.snapshot_ranges.emplace_back(text_va, code64.size());
    auto res_rwx = emu.emulate(*img, text_va, nullptr, opts);
    ASSERT_TRUE(res_rwx.halted_cleanly) << res_rwx.error;
    EXPECT_EQ(res_rwx.final_regs["rax"], 0x42ULL);
    ASSERT_TRUE(res_rwx.snapshots.contains(text_va));
    ASSERT_EQ(res_rwx.snapshots[text_va].size(), code64.size());
    EXPECT_EQ(res_rwx.snapshots[text_va][10], 0x42u);
  }

  // x86-32:
  //   0x00: C6 05 0A 10 40 00 42  mov byte ptr [0x0040100A], 0x42 ; patches imm8 at offset 10
  //   0x07: EB 00                 jmp short $+2
  //   0x09: B8 00 00 00 00        mov eax, 0
  //   0x0E: C3                    ret
  {
    const std::vector<uint8_t> code32 = {
        0xC6, 0x05, 0x0A, 0x10, 0x40, 0x00, 0x42, 0xEB, 0x00, 0xB8, 0x00, 0x00, 0x00, 0x00, 0xC3,
    };
    auto img = karyo::PEImage::load_bytes(build_minimal_pe32(code32), "smc32.exe");
    ASSERT_NE(img, nullptr);

    const karyo::VA text_va = 0x00401000ULL;
    karyo::MicroEmulator emu(karyo::Arch::X86);

    auto res_wx = emu.emulate(*img, text_va);
    EXPECT_FALSE(res_wx.halted_cleanly);
    EXPECT_NE(res_wx.error.find("UC_ERR_WRITE_PROT"), std::string::npos) << res_wx.error;

    karyo::EmulationOptions opts;
    opts.protect_ranges.push_back(
        {text_va, code32.size(), karyo::MemPerm::Read | karyo::MemPerm::Write | karyo::MemPerm::Exec});
    opts.snapshot_ranges.emplace_back(text_va, code32.size());
    auto res_rwx = emu.emulate(*img, text_va, nullptr, opts);
    ASSERT_TRUE(res_rwx.halted_cleanly) << res_rwx.error;
    EXPECT_EQ(res_rwx.final_regs["eax"], 0x42ULL);
    ASSERT_TRUE(res_rwx.snapshots.contains(text_va));
    ASSERT_EQ(res_rwx.snapshots[text_va].size(), code32.size());
    EXPECT_EQ(res_rwx.snapshots[text_va][10], 0x42u);
  }
}

TEST(MicroEmulatorTest, ProtectRangesExecutableOverlayAndGuardPage) {
  // (a) Mutable overlay scratch buffer outside PE sections (default rw-) made rwx.
  {
    const karyo::VA text_va = 0x140001000ULL;
    const karyo::VA buf_va = 0x150000000ULL;
    // movabs rax, 0x150000000; jmp rax
    const std::vector<uint8_t> code64 = {
        0x48, 0xB8, 0x00, 0x00, 0x00, 0x50, 0x01, 0x00, 0x00, 0x00, 0xFF, 0xE0,
    };
    auto img = karyo::PEImage::load_bytes(build_minimal_pe64(code64, std::vector<uint8_t>(8, 0)), "execbuf.exe");
    ASSERT_NE(img, nullptr);

    karyo::OverlayMap ov = img->clone_overlay();
    // mov eax, 0x1337; ret
    ov.add_region(buf_va, {0xB8, 0x37, 0x13, 0x00, 0x00, 0xC3}, karyo::MemoryMutability::Mutable, "scratch");

    karyo::MicroEmulator emu(karyo::Arch::X86_64);
    auto res_nx = emu.emulate(*img, text_va, &ov);
    EXPECT_FALSE(res_nx.halted_cleanly);
    EXPECT_NE(res_nx.error.find("UC_ERR_FETCH_PROT"), std::string::npos) << res_nx.error;

    karyo::EmulationOptions opts;
    opts.protect_ranges.push_back(
        {buf_va, 0x1000, karyo::MemPerm::Read | karyo::MemPerm::Write | karyo::MemPerm::Exec});
    auto res_exec = emu.emulate(*img, text_va, &ov, opts);
    ASSERT_TRUE(res_exec.halted_cleanly) << res_exec.error;
    EXPECT_EQ(res_exec.final_regs["rax"], 0x1337ULL);
  }

  // (b) Guard page (MemPerm::None) on mapped .rdata faults on read.
  {
    const karyo::VA text_va = 0x140001000ULL;
    const karyo::VA rdata_va = 0x140002000ULL;
    // mov eax, dword ptr [rip + 0xFFA] (0x140002000); ret
    const std::vector<uint8_t> code64 = {0x8B, 0x05, 0xFA, 0x0F, 0x00, 0x00, 0xC3};
    const std::vector<uint8_t> rdata = {0x78, 0x56, 0x34, 0x12, 0x00, 0x00, 0x00, 0x00};
    auto img = karyo::PEImage::load_bytes(build_minimal_pe64(code64, rdata), "guard.exe");
    ASSERT_NE(img, nullptr);

    karyo::MicroEmulator emu(karyo::Arch::X86_64);
    auto res_ok = emu.emulate(*img, text_va);
    ASSERT_TRUE(res_ok.halted_cleanly) << res_ok.error;
    EXPECT_EQ(res_ok.final_regs["rax"], 0x12345678ULL);

    karyo::EmulationOptions opts;
    opts.protect_ranges.push_back({rdata_va, 0x1000, karyo::MemPerm::None});
    auto res_guard = emu.emulate(*img, text_va, nullptr, opts);
    EXPECT_FALSE(res_guard.halted_cleanly);
    EXPECT_NE(res_guard.error.find("UC_ERR_READ_PROT"), std::string::npos) << res_guard.error;
  }
}

TEST(MicroEmulatorTest, ProtectRangesLastWriterWinsPartialSplitAndValidation) {
  const karyo::VA text_va = 0x140001000ULL;
  const karyo::VA arena_va = 0x160000000ULL;
  // mov byte ptr [rcx], 0x55; movzx eax, byte ptr [rcx]; ret
  const std::vector<uint8_t> write_rcx_code = {0xC6, 0x01, 0x55, 0x0F, 0xB6, 0x01, 0xC3};
  auto img = karyo::PEImage::load_bytes(build_minimal_pe64(write_rcx_code, std::vector<uint8_t>(8, 0)), "split.exe");
  ASSERT_NE(img, nullptr);

  karyo::OverlayMap ov = img->clone_overlay();
  ov.add_region(arena_va, std::vector<uint8_t>(0x3000, 0x11), karyo::MemoryMutability::Mutable, "arena3");

  karyo::MicroEmulator emu(karyo::Arch::X86_64);

  // Apply rwx over [arena_va, arena_va + 0x3000), then r-- over middle page [arena_va + 0x1000, arena_va + 0x2000),
  // plus a zero-size no-op entry at an unmapped VA.
  karyo::EmulationOptions base_opts;
  base_opts.protect_ranges.push_back({0xDEAD0000ULL, 0, karyo::MemPerm::Read});
  base_opts.protect_ranges.push_back(
      {arena_va, 0x3000, karyo::MemPerm::Read | karyo::MemPerm::Write | karyo::MemPerm::Exec});
  base_opts.protect_ranges.push_back({arena_va + 0x1000, 0x1000, karyo::MemPerm::Read});

  // Page 0 (left remainder) stays writable.
  {
    auto opts = base_opts;
    opts.initial_regs["rcx"] = arena_va + 0x10;
    auto res = emu.emulate(*img, text_va, &ov, opts);
    ASSERT_TRUE(res.halted_cleanly) << res.error;
    EXPECT_EQ(res.final_regs["rax"], 0x55ULL);
  }
  // Page 1 (middle overridden to r--) faults on write.
  {
    auto opts = base_opts;
    opts.initial_regs["rcx"] = arena_va + 0x1010;
    auto res = emu.emulate(*img, text_va, &ov, opts);
    EXPECT_FALSE(res.halted_cleanly);
    EXPECT_NE(res.error.find("UC_ERR_WRITE_PROT"), std::string::npos) << res.error;
  }
  // Page 2 (right remainder) stays writable.
  {
    auto opts = base_opts;
    opts.initial_regs["rcx"] = arena_va + 0x2010;
    auto res = emu.emulate(*img, text_va, &ov, opts);
    ASSERT_TRUE(res.halted_cleanly) << res.error;
    EXPECT_EQ(res.final_regs["rax"], 0x55ULL);
  }
  // Unaligned range rounds out to full page: overriding [arena_va + 0x2123, +4) to r-- blocks write at arena_va +
  // 0x2000.
  {
    auto opts = base_opts;
    opts.protect_ranges.push_back({arena_va + 0x2123, 4, karyo::MemPerm::Read});
    opts.initial_regs["rcx"] = arena_va + 0x2000;
    auto res = emu.emulate(*img, text_va, &ov, opts);
    EXPECT_FALSE(res.halted_cleanly);
    EXPECT_NE(res.error.find("UC_ERR_WRITE_PROT"), std::string::npos) << res.error;
  }

  // Validation error: unmapped VA.
  {
    karyo::EmulationOptions opts;
    opts.protect_ranges.push_back({0x199999000ULL, 0x1000, karyo::MemPerm::Read});
    auto res = emu.emulate(*img, text_va, &ov, opts);
    EXPECT_FALSE(res.halted_cleanly);
    EXPECT_NE(res.error.find("unmapped"), std::string::npos) << res.error;
  }
  // Validation error: partially unmapped range crossing past .rdata.
  {
    karyo::EmulationOptions opts;
    opts.protect_ranges.push_back({0x140002000ULL, 0x2000, karyo::MemPerm::Read});
    auto res = emu.emulate(*img, text_va, &ov, opts);
    EXPECT_FALSE(res.halted_cleanly);
    EXPECT_NE(res.error.find("unmapped"), std::string::npos) << res.error;
  }
  // Validation error: range spanning an unmapped gap between two mapped regions (.rdata and arena_va).
  {
    karyo::EmulationOptions opts;
    opts.protect_ranges.push_back(
        {0x140002000ULL, static_cast<size_t>(arena_va + 0x1000 - 0x140002000ULL), karyo::MemPerm::Read});
    auto res = emu.emulate(*img, text_va, &ov, opts);
    EXPECT_FALSE(res.halted_cleanly);
    EXPECT_NE(res.error.find("unmapped"), std::string::npos) << res.error;
  }
  // Validation error: invalid MemPerm bits (rejected even when size == 0).
  {
    karyo::EmulationOptions opts;
    opts.protect_ranges.push_back({text_va, 0, static_cast<karyo::MemPerm>(0xFF)});
    auto res = emu.emulate(*img, text_va, &ov, opts);
    EXPECT_FALSE(res.halted_cleanly);
    EXPECT_NE(res.error.find("invalid MemPerm"), std::string::npos) << res.error;
  }
  // Validation error: va + size overflow.
  {
    karyo::EmulationOptions opts;
    opts.protect_ranges.push_back({std::numeric_limits<uint64_t>::max() - 0x10ULL, 0x100, karyo::MemPerm::Read});
    auto res = emu.emulate(*img, text_va, &ov, opts);
    EXPECT_FALSE(res.halted_cleanly);
    EXPECT_NE(res.error.find("overflow"), std::string::npos) << res.error;
  }
  // Validation error: page-aligned end overflow.
  {
    karyo::EmulationOptions opts;
    opts.protect_ranges.push_back({0xFFFFFFFFFFFFF000ULL, 1, karyo::MemPerm::Read});
    auto res = emu.emulate(*img, text_va, &ov, opts);
    EXPECT_FALSE(res.halted_cleanly);
    EXPECT_NE(res.error.find("overflow"), std::string::npos) << res.error;
  }
  // Validation error: Arch::X86 range exceeding 4 GiB.
  {
    auto img32 = karyo::PEImage::load_bytes(build_minimal_pe32({0x31, 0xC0, 0xC3}), "x86_4g.exe");
    ASSERT_NE(img32, nullptr);
    karyo::MicroEmulator emu32(karyo::Arch::X86);

    karyo::EmulationOptions opts1;
    opts1.protect_ranges.push_back({0x100000000ULL, 0x1000, karyo::MemPerm::Read});
    auto res1 = emu32.emulate(*img32, 0x00401000ULL, nullptr, opts1);
    EXPECT_FALSE(res1.halted_cleanly);
    EXPECT_NE(res1.error.find("32-bit"), std::string::npos) << res1.error;

    karyo::EmulationOptions opts2;
    opts2.protect_ranges.push_back({0xFFFFF000ULL, 0x1001, karyo::MemPerm::Read});
    auto res2 = emu32.emulate(*img32, 0x00401000ULL, nullptr, opts2);
    EXPECT_FALSE(res2.halted_cleanly);
    EXPECT_NE(res2.error.find("32-bit"), std::string::npos) << res2.error;
  }
}

TEST(MicroEmulatorTest, ResumePreservesStackSlotAndValidatesSnapshotRanges) {
  // 1. x86-64 resume with explicit RSP must NOT clobber the default sp_init slot with ret_sentinel.
  {
    const karyo::VA text_va = 0x140001000ULL;
    const karyo::VA sp_init =
        karyo::MicroEmulator::kDefaultStackBase + karyo::MicroEmulator::kDefaultStackSize - 0x1000 - 8;
    // mov rax, [rcx]; nop
    const std::vector<uint8_t> code64 = {0x48, 0x8B, 0x01, 0x90};
    auto img = karyo::PEImage::load_bytes(build_minimal_pe64(code64, std::vector<uint8_t>(8, 0)), "resume64.exe");
    ASSERT_NE(img, nullptr);

    const uint64_t live_val = 0x1122334455667788ULL;
    std::vector<uint8_t> slot_bytes(8);
    std::memcpy(slot_bytes.data(), &live_val, 8);
    karyo::OverlayMap ov = img->clone_overlay();
    ov.add_region(sp_init, slot_bytes, karyo::MemoryMutability::Mutable, "live_stack_slot");

    karyo::EmulationOptions opts;
    opts.initial_regs["RSP"] = sp_init - 0x20;
    opts.initial_regs["rcx"] = sp_init;
    opts.stop_va = text_va + 3;
    karyo::MicroEmulator emu(karyo::Arch::X86_64);
    auto res = emu.emulate(*img, text_va, &ov, opts);
    ASSERT_TRUE(res.halted_cleanly) << res.error;
    EXPECT_EQ(res.final_regs["rax"], live_val);
    EXPECT_EQ(res.final_regs["rsp"], sp_init - 0x20);

    // Combining explicit RSP with stack_args fails closed.
    opts.stack_args = {0x42ULL};
    auto res_bad = emu.emulate(*img, text_va, &ov, opts);
    EXPECT_FALSE(res_bad.halted_cleanly);
    EXPECT_NE(res_bad.error.find("stack_args"), std::string::npos) << res_bad.error;
  }

  // 2. x86-32 resume with explicit ESP must NOT clobber default sp_init slot.
  {
    const karyo::VA text_va = 0x00401000ULL;
    const karyo::VA sp_init =
        karyo::MicroEmulator::kDefaultStackBase + karyo::MicroEmulator::kDefaultStackSize - 0x1000 - 4;
    // mov eax, [ecx]; nop
    const std::vector<uint8_t> code32 = {0x8B, 0x01, 0x90};
    auto img32 = karyo::PEImage::load_bytes(build_minimal_pe32(code32), "resume32.exe");
    ASSERT_NE(img32, nullptr);

    const uint32_t live_val = 0xCAFEBABEu;
    std::vector<uint8_t> slot_bytes(4);
    std::memcpy(slot_bytes.data(), &live_val, 4);
    karyo::OverlayMap ov = img32->clone_overlay();
    ov.add_region(sp_init, slot_bytes, karyo::MemoryMutability::Mutable, "live_stack_slot32");

    karyo::EmulationOptions opts;
    opts.initial_regs["esp"] = sp_init - 0x10;
    opts.initial_regs["ecx"] = sp_init;
    opts.stop_va = text_va + 2;
    karyo::MicroEmulator emu32(karyo::Arch::X86);
    auto res = emu32.emulate(*img32, text_va, &ov, opts);
    ASSERT_TRUE(res.halted_cleanly) << res.error;
    EXPECT_EQ(res.final_regs["eax"], live_val);
    EXPECT_EQ(res.final_regs["esp"], sp_init - 0x10);
  }

  // 3. snapshot_ranges validation fails closed instead of silently dropping unmapped/OOB ranges.
  {
    const karyo::VA text_va = 0x140001000ULL;
    auto img = karyo::PEImage::load_bytes(build_minimal_pe64({0x31, 0xC0, 0xC3}, std::vector<uint8_t>(8, 0)),
                                          "snap_validate.exe");
    ASSERT_NE(img, nullptr);
    karyo::MicroEmulator emu(karyo::Arch::X86_64);

    // Exact default stack range succeeds.
    {
      karyo::EmulationOptions opts;
      opts.snapshot_ranges.emplace_back(karyo::MicroEmulator::kDefaultStackBase,
                                        karyo::MicroEmulator::kDefaultStackSize);
      opts.snapshot_ranges.emplace_back(text_va, 0);  // empty range ignored
      auto res = emu.emulate(*img, text_va, nullptr, opts);
      ASSERT_TRUE(res.halted_cleanly) << res.error;
      ASSERT_TRUE(res.snapshots.contains(karyo::MicroEmulator::kDefaultStackBase));
      EXPECT_EQ(res.snapshots.at(karyo::MicroEmulator::kDefaultStackBase).size(),
                karyo::MicroEmulator::kDefaultStackSize);
    }

    // Extending 1 byte past default 512 KB stack fails closed with explicit error.
    {
      karyo::EmulationOptions opts;
      opts.snapshot_ranges.emplace_back(karyo::MicroEmulator::kDefaultStackBase,
                                        karyo::MicroEmulator::kDefaultStackSize + 1);
      auto res = emu.emulate(*img, text_va, nullptr, opts);
      EXPECT_FALSE(res.halted_cleanly);
      EXPECT_NE(res.error.find("unmapped"), std::string::npos) << res.error;
      EXPECT_TRUE(res.snapshots.empty());
    }

    // Completely unmapped range fails closed.
    {
      karyo::EmulationOptions opts;
      opts.snapshot_ranges.emplace_back(0x160000000ULL, 0x100);
      auto res = emu.emulate(*img, text_va, nullptr, opts);
      EXPECT_FALSE(res.halted_cleanly);
      EXPECT_NE(res.error.find("unmapped"), std::string::npos) << res.error;
    }

    // Address + size overflow fails closed.
    {
      karyo::EmulationOptions opts;
      opts.snapshot_ranges.emplace_back(std::numeric_limits<uint64_t>::max() - 0x10ULL, 0x100);
      auto res = emu.emulate(*img, text_va, nullptr, opts);
      EXPECT_FALSE(res.halted_cleanly);
      EXPECT_NE(res.error.find("overflow"), std::string::npos) << res.error;
    }

    // x86-32 range exceeding 4 GiB fails closed.
    {
      auto img32 = karyo::PEImage::load_bytes(build_minimal_pe32({0x31, 0xC0, 0xC3}), "snap_x86_4g.exe");
      ASSERT_NE(img32, nullptr);
      karyo::MicroEmulator emu32(karyo::Arch::X86);
      karyo::EmulationOptions opts;
      opts.snapshot_ranges.emplace_back(0xFFFFF000ULL, 0x1001);
      auto res = emu32.emulate(*img32, 0x00401000ULL, nullptr, opts);
      EXPECT_FALSE(res.halted_cleanly);
      EXPECT_NE(res.error.find("32-bit"), std::string::npos) << res.error;
    }
  }
}

TEST(MicroEmulatorTest, PcHooksCallbackFastReturnStdcallAndBudget) {
  // x86-64:
  //   0x00: E8 0B 00 00 00       call +11 (0x10: helper)
  //   0x05: 48 05 00 01 00 00    add rax, 0x100
  //   0x0B: C3                   ret
  //   0x0C..0x0F: 90 90 90 90
  //   0x10: 0F 0B                ud2 (must NEVER execute when hooked!)
  const karyo::VA text_va = 0x140001000ULL;
  const karyo::VA helper_va = text_va + 0x10;
  const karyo::VA buf_va = 0x140002000ULL;
  const std::vector<uint8_t> code64 = {
      0xE8, 0x0B, 0x00, 0x00, 0x00, 0x48, 0x05, 0x00, 0x01, 0x00, 0x00, 0xC3, 0x90, 0x90, 0x90, 0x90, 0x0F, 0x0B,
  };
  auto img = karyo::PEImage::load_bytes(build_minimal_pe64(code64, std::vector<uint8_t>(16, 0)), "pchook64.exe");
  ASSERT_NE(img, nullptr);
  karyo::MicroEmulator emu(karyo::Arch::X86_64);

  // 1) Callback hook reads rcx, writes memory via write_mem, and skips ud2 via return_from_call.
  {
    karyo::OverlayMap ov = img->clone_overlay();
    ov.add_region(buf_va, std::vector<uint8_t>(16, 0), karyo::MemoryMutability::Mutable, "hook_buf");
    karyo::EmulationOptions opts;
    opts.initial_regs["rcx"] = buf_va;
    opts.snapshot_ranges.emplace_back(buf_va, 4);
    uint64_t hits = 0;
    opts.pc_hooks.push_back(karyo::PcHookSpec::from_callback(helper_va, [&](karyo::PcHookContext& ctx) {
      hits = ctx.hit_count();
      const uint64_t dst = ctx.read_reg("rcx");
      const uint32_t marker = 0x12345678u;
      ctx.write_mem(dst, reinterpret_cast<const uint8_t*>(&marker), 4);
      ctx.return_from_call(0x42ULL);
    }));
    auto res = emu.emulate(*img, text_va, &ov, opts);
    ASSERT_TRUE(res.halted_cleanly) << res.error;
    EXPECT_EQ(hits, 1u);
    EXPECT_EQ(res.final_regs["rax"], 0x142ULL);
    uint32_t got = 0;
    std::memcpy(&got, res.snapshots.at(buf_va).data(), 4);
    EXPECT_EQ(got, 0x12345678u);
  }

  // 2) Declarative zero-GIL return_const works under fast_forward=true too.
  {
    karyo::EmulationOptions opts;
    opts.record_trace = false;
    opts.fast_forward = true;
    opts.pc_hooks.push_back(karyo::PcHookSpec::return_const(helper_va, 0x1000ULL));
    auto res = emu.emulate(*img, text_va, nullptr, opts);
    ASSERT_TRUE(res.halted_cleanly) << res.error;
    EXPECT_EQ(res.final_regs["rax"], 0x1100ULL);
  }

  // 3) Self-redirecting hook obeys max_insns budget instead of looping infinitely.
  {
    karyo::EmulationOptions opts;
    opts.max_insns = 10;
    opts.pc_hooks.push_back(
        karyo::PcHookSpec::from_callback(helper_va, [](karyo::PcHookContext& ctx) { ctx.set_pc(ctx.pc()); }));
    auto res = emu.emulate(*img, text_va, nullptr, opts);
    EXPECT_FALSE(res.halted_cleanly);
    EXPECT_TRUE(res.hit_insn_limit);
  }

  // 4) x86-32 stdcall return_const pops 8 bytes of stack arguments cleanly.
  {
    // 0x00: 6A 02; 6A 01; E8 06 00 00 00 (call +6 -> 0x0F); 83 C0 05 (add eax, 5); C3 (ret); 90; 0F 0B (ud2)
    const karyo::VA t32 = 0x00401000ULL;
    const std::vector<uint8_t> code32 = {
        0x6A, 0x02, 0x6A, 0x01, 0xE8, 0x06, 0x00, 0x00, 0x00, 0x83, 0xC0, 0x05, 0xC3, 0x90, 0x90, 0x0F, 0x0B,
    };
    auto img32 = karyo::PEImage::load_bytes(build_minimal_pe32(code32), "pchook32.exe");
    ASSERT_NE(img32, nullptr);
    karyo::MicroEmulator emu32(karyo::Arch::X86);
    karyo::EmulationOptions opts;
    opts.pc_hooks.push_back(karyo::PcHookSpec::return_const(t32 + 0x0F, 0x20ULL, /*pop=*/8u));
    auto res = emu32.emulate(*img32, t32, nullptr, opts);
    ASSERT_TRUE(res.halted_cleanly) << res.error;
    EXPECT_EQ(res.final_regs["eax"], 0x25ULL);
  }
}
