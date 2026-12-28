#include <gtest/gtest.h>
#include <karyo/project.hpp>
#include <karyo/workspace.hpp>

#include <filesystem>
#include <fstream>

TEST(WorkspaceTest, ExperimentCommitRollbackAndDiff) {
  auto tmp = std::filesystem::temp_directory_path() / "karyo_test_ws_exp";
  std::filesystem::remove_all(tmp);

  auto ws = karyo::Workspace::create(tmp.string(), "dummy.exe", karyo::Arch::X86_64, 0x140000000ULL, 0x140001000ULL,
                                     "deadbeef");
  std::string root = ws->head_commit();
  EXPECT_EQ(ws->current_branch(), "main");

  // Baseline commit
  ws->begin_experiment("baseline");
  karyo::IRMetrics m_base{4, 100, 10, 20, 10, 2, 1};
  ws->save_function_ir(0x140001000ULL, {1, 2, 3, 4}, m_base);
  std::string c1 = ws->commit_experiment("Baseline lift");
  EXPECT_NE(c1, root);
  EXPECT_EQ(ws->current_branch(), "main");
  EXPECT_EQ(ws->head_commit(), c1);

  // Failed experiment -> rollback restores c1 cleanly
  ws->begin_experiment("bad_try");
  karyo::IRMetrics m_bad{8, 250, 20, 40, 20, 5, 3};
  ws->save_function_ir(0x140001000ULL, {9, 9, 9}, m_bad);
  auto diff_bad = ws->diff_function(0x140001000ULL, c1);
  EXPECT_EQ(diff_bad.insns_delta, 150);
  ws->rollback_experiment();
  EXPECT_EQ(ws->current_branch(), "main");
  EXPECT_EQ(ws->head_commit(), c1);
  auto restored = ws->load_function_ir(0x140001000ULL);
  ASSERT_TRUE(restored.has_value());
  EXPECT_EQ(*restored, (std::vector<uint8_t>{1, 2, 3, 4}));

  // Successful experiment -> commit advances main and records diff
  ws->begin_experiment("good_deobf");
  karyo::IRMetrics m_good{1, 12, 0, 0, 0, 0, 0};
  ws->save_function_ir(0x140001000ULL, {5, 6, 7}, m_good);
  auto diff_good = ws->diff_function(0x140001000ULL, c1);
  EXPECT_EQ(diff_good.insns_delta, -88);
  EXPECT_LT(diff_good.insns_ratio, 0.2);
  std::string c2 = ws->commit_experiment("Deobfuscated cleanly");
  EXPECT_EQ(ws->head_commit(), c2);

  // Reopen workspace from disk and verify persistence + checkout
  ws.reset();
  auto ws2 = karyo::Workspace::open(tmp.string());
  EXPECT_EQ(ws2->head_commit(), c2);
  EXPECT_EQ(ws2->load_function_metrics(0x140001000ULL)->insn_count, 12u);

  ws2->checkout(c1);
  EXPECT_EQ(ws2->load_function_metrics(0x140001000ULL)->insn_count, 100u);

  ws2.reset();
  std::filesystem::remove_all(tmp);
}

TEST(WorkspaceTest, GetBlobRejectsPathTraversalAndMalformedHashes) {
  auto tmp = std::filesystem::temp_directory_path() / "karyo_test_ws_traversal";
  std::filesystem::remove_all(tmp);

  auto ws = karyo::Workspace::create(tmp.string(), "dummy.exe", karyo::Arch::X86_64, 0x140000000ULL, 0x140001000ULL,
                                     "deadbeef");
  EXPECT_THROW(ws->get_blob("../../etc/passwd"), std::runtime_error);
  EXPECT_THROW(ws->get_blob("/etc/passwd"), std::runtime_error);
  EXPECT_THROW(ws->get_blob("not_a_64_char_hex_hash"), std::runtime_error);
  EXPECT_THROW(ws->get_blob(std::string(64, 'G')), std::runtime_error);
  // Valid 64-hex hash that does not exist returns nullopt cleanly
  EXPECT_FALSE(ws->get_blob(std::string(64, 'a')).has_value());

  ws.reset();
  std::filesystem::remove_all(tmp);
}

TEST(WorkspaceTest, FromRawCodeProjectCanBeReopenedForX64AndX86) {
  // 1. x86-64 raw-code project: create, commit lifted IR, close, reopen, and verify code + IR + emulation.
  {
    auto tmp = std::filesystem::temp_directory_path() / "karyo_test_reopen_raw64";
    std::filesystem::remove_all(tmp);

    const std::vector<uint8_t> code = {0x48, 0x8D, 0x41, 0x07, 0xC3};  // lea rax, [rcx+7]; ret
    {
      auto proj =
          karyo::Project::from_raw_code(karyo::Arch::X86_64, 0x140000000ULL, 0x140001000ULL, code, tmp.string());
      proj->workspace().begin_experiment("lift");
      auto lm = proj->lift_function(0x140001000ULL);
      ASSERT_NE(lm, nullptr);
      proj->workspace().commit_experiment("Lifted raw64");
    }

    auto reopened = karyo::Project::open(tmp.string());
    ASSERT_NE(reopened, nullptr);
    EXPECT_EQ(reopened->image().arch(), karyo::Arch::X86_64);
    EXPECT_EQ(reopened->image().image_base(), 0x140000000ULL);
    EXPECT_EQ(reopened->image().entry_point(), 0x140001000ULL);
    EXPECT_EQ(reopened->image().path(), "<raw>");
    auto bytes = reopened->image().base_overlay().read(0x140001000ULL, code.size());
    ASSERT_TRUE(bytes.has_value());
    EXPECT_EQ(*bytes, code);
    EXPECT_TRUE(reopened->workspace().load_function_ir(0x140001000ULL).has_value());
    karyo::EmulationOptions eopts;
    eopts.initial_regs["rcx"] = 35;
    auto emu = reopened->emulate_function(0x140001000ULL, nullptr, eopts);
    EXPECT_TRUE(emu.halted_cleanly) << emu.error;
    EXPECT_EQ(emu.final_regs.at("rax"), 42ULL);

    reopened.reset();
    std::filesystem::remove_all(tmp);
  }

  // 2. x86-32 raw-code project reopen preserves 32-bit arch and image bounds.
  {
    auto tmp = std::filesystem::temp_directory_path() / "karyo_test_reopen_raw32";
    std::filesystem::remove_all(tmp);

    const std::vector<uint8_t> code = {0x8B, 0x44, 0x24, 0x04,
                                       0x83, 0xC0, 0x05, 0xC3};  // mov eax,[esp+4]; add eax,5; ret
    {
      auto proj = karyo::Project::from_raw_code(karyo::Arch::X86, 0x00400000ULL, 0x00401000ULL, code, tmp.string());
      ASSERT_NE(proj, nullptr);
    }

    auto reopened = karyo::Project::open(tmp.string());
    ASSERT_NE(reopened, nullptr);
    EXPECT_EQ(reopened->image().arch(), karyo::Arch::X86);
    EXPECT_EQ(reopened->image().image_base(), 0x00400000ULL);
    EXPECT_EQ(reopened->image().entry_point(), 0x00401000ULL);
    karyo::EmulationOptions eopts;
    eopts.stack_args = {10};
    auto emu = reopened->emulate_function(0x00401000ULL, nullptr, eopts);
    EXPECT_TRUE(emu.halted_cleanly) << emu.error;
    EXPECT_EQ(emu.final_regs.at("eax"), 15ULL);

    reopened.reset();
    std::filesystem::remove_all(tmp);
  }
}

TEST(WorkspaceTest, RawCodeBlobPersistenceAndIntegrity) {
  // A raw-code workspace missing its raw_code_blob fails cleanly with a clear error.
  {
    auto tmp = std::filesystem::temp_directory_path() / "karyo_test_reopen_raw_missing";
    std::filesystem::remove_all(tmp);

    {
      auto ws = karyo::Workspace::create(tmp.string(), "<raw>", karyo::Arch::X86_64, 0x140000000ULL, 0x140001000ULL,
                                         "deadbeef");
      ASSERT_NE(ws, nullptr);
    }
    EXPECT_THROW(karyo::Project::open(tmp.string()), std::runtime_error);

    std::filesystem::remove_all(tmp);
  }

  // Empty raw code round-trips cleanly.
  {
    auto tmp = std::filesystem::temp_directory_path() / "karyo_test_reopen_raw_empty";
    std::filesystem::remove_all(tmp);
    const std::vector<uint8_t> empty_code;
    {
      auto proj =
          karyo::Project::from_raw_code(karyo::Arch::X86_64, 0x140000000ULL, 0x140001000ULL, empty_code, tmp.string());
      ASSERT_NE(proj, nullptr);
    }
    auto reopened = karyo::Project::open(tmp.string());
    ASSERT_NE(reopened, nullptr);
    EXPECT_EQ(reopened->image().arch(), karyo::Arch::X86_64);
    EXPECT_EQ(reopened->image().path(), "<raw>");
    EXPECT_TRUE(reopened->workspace().raw_code().has_value());
    EXPECT_TRUE(reopened->workspace().raw_code()->empty());
    reopened.reset();
    std::filesystem::remove_all(tmp);
  }

  // Overwriting an existing raw-code workspace via Workspace::create clears stale raw_code_blob
  // unconditionally (for both non-raw and `<raw>` re-creation), and blob integrity catches
  // corrupt zstd, sha256 mismatch, and missing blob files.
  {
    auto tmp = std::filesystem::temp_directory_path() / "karyo_test_reopen_raw_integrity";
    std::filesystem::remove_all(tmp);
    const std::vector<uint8_t> code_a = {0x90, 0xC3};
    const std::vector<uint8_t> code_b = {0xCC, 0xC3};
    std::string hash_a;
    std::string hash_b;
    {
      auto proj =
          karyo::Project::from_raw_code(karyo::Arch::X86_64, 0x140000000ULL, 0x140001000ULL, code_a, tmp.string());
      hash_a = proj->image().sha256();
      hash_b = proj->workspace().put_blob(code_b);
    }

    // Valid-zstd content whose SHA-256 mismatches the filename hash is rejected by get_blob() and Project::open().
    const auto blob_a_path = tmp / "objects" / (hash_a + ".zst");
    const auto blob_b_path = tmp / "objects" / (hash_b + ".zst");
    const auto saved_a_path = tmp / "objects" / "saved_a.bak";
    std::filesystem::copy_file(blob_a_path, saved_a_path);
    std::filesystem::copy_file(blob_b_path, blob_a_path, std::filesystem::copy_options::overwrite_existing);
    {
      auto ws = karyo::Workspace::open(tmp.string());
      EXPECT_THROW(ws->get_blob(hash_a), std::runtime_error);
    }
    EXPECT_THROW(karyo::Project::open(tmp.string()), std::runtime_error);

    // Corrupt zstd bytes are rejected by get_blob() and Project::open().
    {
      std::ofstream ofs(blob_a_path, std::ios::binary | std::ios::trunc);
      ofs << "not-valid-zstd";
    }
    EXPECT_THROW(karyo::Project::open(tmp.string()), std::runtime_error);

    // Missing .zst file on disk is rejected by Project::open().
    std::filesystem::remove(blob_a_path);
    EXPECT_THROW(karyo::Project::open(tmp.string()), std::runtime_error);

    // Restore valid blob_a, then overwrite workspace with `<raw>` without set_raw_code -> stale blob cleared.
    std::filesystem::rename(saved_a_path, blob_a_path);
    {
      auto ws = karyo::Workspace::create(tmp.string(), "<raw>", karyo::Arch::X86, 0x00400000ULL, 0x00401000ULL, hash_b);
      EXPECT_FALSE(ws->raw_code().has_value());
    }
    EXPECT_THROW(karyo::Project::open(tmp.string()), std::runtime_error);

    // Re-populate raw_code_blob, then overwrite with a non-raw workspace -> raw_code_blob cleared.
    {
      auto ws = karyo::Workspace::open(tmp.string());
      ws->set_raw_code(code_a);
      EXPECT_TRUE(ws->raw_code().has_value());
    }
    {
      auto ws = karyo::Workspace::create(tmp.string(), "other.exe", karyo::Arch::X86_64, 0x140000000ULL, 0x140001000ULL,
                                         hash_a);
      EXPECT_FALSE(ws->raw_code().has_value());
    }
    std::filesystem::remove_all(tmp);
  }
}
