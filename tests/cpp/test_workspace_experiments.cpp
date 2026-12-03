#include <gtest/gtest.h>
#include <karyo/workspace.hpp>

#include <filesystem>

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

  std::filesystem::remove_all(tmp);
}
