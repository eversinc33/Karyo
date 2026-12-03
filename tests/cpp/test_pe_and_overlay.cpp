#include <gtest/gtest.h>
#include <karyo/overlay.hpp>
#include <karyo/pe_image.hpp>

#include <cstring>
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
