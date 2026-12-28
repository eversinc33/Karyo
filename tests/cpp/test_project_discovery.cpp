#include <gtest/gtest.h>

#include <karyo/concolic_explorer.hpp>
#include <karyo/project.hpp>
#include <llvm/Support/Process.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

constexpr karyo::VA kImageBase = 0x140000000ULL;
constexpr uint32_t kTextRva = 0x1000u;
constexpr uint32_t kVm0Rva = 0x2000u;
constexpr uint32_t kPdataRva = 0x3000u;
constexpr uint32_t kRdataRva = 0x4000u;
constexpr uint32_t kSizeOfImage = 0x5000u;

constexpr karyo::VA kTextVa = kImageBase + kTextRva;
constexpr karyo::VA kVm0Va = kImageBase + kVm0Rva;

std::vector<uint8_t> build_pe64_with_vm_and_pdata(const std::vector<uint8_t>& text_code,
                                                  const std::vector<uint8_t>& vm0_code,
                                                  const std::vector<std::array<uint32_t, 3>>& pdata_entries) {
  constexpr uint32_t kHeaderSize = 0x400u;
  constexpr uint32_t kTextFileOff = kHeaderSize;
  constexpr uint32_t kVm0FileOff = kTextFileOff + 0x200u;
  constexpr uint32_t kPdataFileOff = kVm0FileOff + 0x200u;
  constexpr uint32_t kRdataFileOff = kPdataFileOff + 0x200u;
  std::vector<uint8_t> pe(kRdataFileOff + 0x200u, 0);

  auto write_u16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto write_u32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };
  auto write_u64 = [&](size_t off, uint64_t v) { std::memcpy(pe.data() + off, &v, 8); };

  pe[0] = 'M';
  pe[1] = 'Z';
  write_u32(0x3C, 0x80);
  const size_t nt = 0x80;
  pe[nt] = 'P';
  pe[nt + 1] = 'E';

  const size_t coff = nt + 4;
  write_u16(coff + 0, 0x8664);  // AMD64
  write_u16(coff + 2, 4);       // 4 sections: .text, .vm0, .pdata, .rdata
  write_u16(coff + 16, 0xF0);
  write_u16(coff + 18, 0x0022);

  const size_t opt = coff + 20;
  write_u16(opt + 0, 0x020B);  // PE32+
  write_u32(opt + 16, kTextRva);
  write_u64(opt + 24, kImageBase);
  write_u32(opt + 32, 0x1000);
  write_u32(opt + 36, 0x200);
  write_u16(opt + 40, 6);
  write_u16(opt + 48, 6);
  write_u32(opt + 56, kSizeOfImage);
  write_u32(opt + 60, kHeaderSize);
  write_u16(opt + 68, 3);
  write_u32(opt + 108, 16);
  if (!pdata_entries.empty()) {
    write_u32(opt + 112 + 3 * 8, kPdataRva);
    write_u32(opt + 112 + 3 * 8 + 4, static_cast<uint32_t>(pdata_entries.size() * 12));
  }

  auto write_section = [&](size_t idx, const char* name, uint32_t rva, uint32_t file_off, uint32_t chars) {
    const size_t sh = opt + 0xF0 + idx * 40;
    std::memcpy(pe.data() + sh, name, std::min<size_t>(8, std::strlen(name)));
    write_u32(sh + 8, 0x200);
    write_u32(sh + 12, rva);
    write_u32(sh + 16, 0x200);
    write_u32(sh + 20, file_off);
    write_u32(sh + 36, chars);
  };

  write_section(0, ".text", kTextRva, kTextFileOff, 0x60000020u);
  write_section(1, ".vm0", kVm0Rva, kVm0FileOff, 0x60000020u);
  write_section(2, ".pdata", kPdataRva, kPdataFileOff, 0x40000040u);
  write_section(3, ".rdata", kRdataRva, kRdataFileOff, 0x40000040u);

  if (!text_code.empty()) {
    std::memcpy(pe.data() + kTextFileOff, text_code.data(), std::min<size_t>(0x200, text_code.size()));
  }
  if (!vm0_code.empty()) {
    std::memcpy(pe.data() + kVm0FileOff, vm0_code.data(), std::min<size_t>(0x200, vm0_code.size()));
  }
  for (size_t i = 0; i < pdata_entries.size() && (i + 1) * 12 <= 0x200; ++i) {
    write_u32(kPdataFileOff + i * 12 + 0, pdata_entries[i][0]);
    write_u32(kPdataFileOff + i * 12 + 4, pdata_entries[i][1]);
    write_u32(kPdataFileOff + i * 12 + 8, pdata_entries[i][2]);
  }
  pe[kRdataFileOff] = 0x01;  // Minimal Version=1 UNWIND_INFO
  return pe;
}

class TempProjectEnv {
 public:
  TempProjectEnv(const std::vector<uint8_t>& text_code, const std::vector<uint8_t>& vm0_code,
                 const std::vector<std::array<uint32_t, 3>>& pdata_entries) {
    static std::atomic<uint64_t> counter{0};
    const uint64_t id = counter.fetch_add(1, std::memory_order_relaxed);
    const auto pid = static_cast<unsigned long long>(llvm::sys::Process::getProcessId());
    const auto now_ns = static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto base = std::filesystem::temp_directory_path() / ("karyo_proj_disc_" + std::to_string(pid) + "_" +
                                                                std::to_string(now_ns) + "_" + std::to_string(id));
    root_ = base;
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_);
    pe_path_ = root_ / "sample.exe";
    ws_dir_ = root_ / "ws";

    auto pe_bytes = build_pe64_with_vm_and_pdata(text_code, vm0_code, pdata_entries);
    std::ofstream ofs(pe_path_, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(pe_bytes.data()), static_cast<std::streamsize>(pe_bytes.size()));
    ofs.close();

    project_ = karyo::Project::create(pe_path_.string(), ws_dir_.string(), /*discover_functions=*/false);
  }

  ~TempProjectEnv() {
    project_.reset();
    std::error_code ec;
    std::filesystem::remove_all(root_, ec);
  }

  karyo::Project& project() { return *project_; }

 private:
  std::filesystem::path root_;
  std::filesystem::path pe_path_;
  std::filesystem::path ws_dir_;
  std::unique_ptr<karyo::Project> project_;
};

void place(std::vector<uint8_t>& buf, size_t off, const std::vector<uint8_t>& bytes) {
  std::memcpy(buf.data() + off, bytes.data(), bytes.size());
}

size_t index_in_order(const std::vector<karyo::VA>& order, karyo::VA va) {
  auto it = std::find(order.begin(), order.end(), va);
  if (it == order.end()) return order.size();
  return static_cast<size_t>(std::distance(order.begin(), it));
}

}  // namespace

TEST(ProjectDiscoveryTest, PDataCalleesInRangeAndExternalRanges) {
  std::vector<uint8_t> text(0x100, 0xCC);
  // 0x1000: call 0x1020; ret
  place(text, 0x00, {0xE8, 0x1B, 0x00, 0x00, 0x00, 0xC3});
  // 0x1020: mov eax, 1; ret (direct callee)
  place(text, 0x20, {0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3});
  // 0x1040: mov eax, 2; ret (sibling inside range, not directly called)
  place(text, 0x40, {0xB8, 0x02, 0x00, 0x00, 0x00, 0xC3});
  // 0x1080: mov eax, 3; ret (outside query range)
  place(text, 0x80, {0xB8, 0x03, 0x00, 0x00, 0x00, 0xC3});

  const std::vector<std::array<uint32_t, 3>> pdata = {
      {kTextRva + 0x00, kTextRva + 0x10, kRdataRva},
      {kTextRva + 0x20, kTextRva + 0x30, kRdataRva},
      {kTextRva + 0x40, kTextRva + 0x50, kRdataRva},
      {kTextRva + 0x80, kTextRva + 0x90, kRdataRva},
  };

  TempProjectEnv env(text, {}, pdata);
  const std::vector<std::pair<karyo::VA, karyo::VA>> ranges = {
      {kTextVa + 0x00, kTextVa + 0x60}, {kTextVa + 0x18, kTextVa + 0x58},  // Overlapping range checks deduplication.
  };

  auto callees = env.project().pdata_callees_in_range(kTextVa, ranges);
  ASSERT_EQ(callees.size(), 3u);

  EXPECT_EQ(callees[0].begin_va, kTextVa + 0x00);
  EXPECT_EQ(callees[0].end_va, kTextVa + 0x10);
  EXPECT_EQ(callees[0].size, 0x10u);
  EXPECT_EQ(callees[0].section_name, ".text");
  EXPECT_TRUE(callees[0].is_entry_function);
  EXPECT_FALSE(callees[0].has_direct_call_from_range);

  EXPECT_EQ(callees[1].begin_va, kTextVa + 0x20);
  EXPECT_EQ(callees[1].end_va, kTextVa + 0x30);
  EXPECT_EQ(callees[1].section_name, ".text");
  EXPECT_FALSE(callees[1].is_entry_function);
  EXPECT_TRUE(callees[1].has_direct_call_from_range);

  EXPECT_EQ(callees[2].begin_va, kTextVa + 0x40);
  EXPECT_EQ(callees[2].end_va, kTextVa + 0x50);
  EXPECT_FALSE(callees[2].is_entry_function);
  EXPECT_FALSE(callees[2].has_direct_call_from_range);

  auto ext_ranges = env.project().external_ranges_from_pdata(kTextVa, ranges);
  ASSERT_EQ(ext_ranges.size(), 2u);
  EXPECT_EQ(ext_ranges[0], std::make_pair(kTextVa + 0x20, kTextVa + 0x30));
  EXPECT_EQ(ext_ranges[1], std::make_pair(kTextVa + 0x40, kTextVa + 0x50));
}

TEST(ProjectDiscoveryTest, CallGraphDirectTailAndVmEntryJump) {
  std::vector<uint8_t> text(0x80, 0xCC);
  // 0x1000 (root): call 0x1020; jmp 0x1040
  place(text, 0x00, {0xE8, 0x1B, 0x00, 0x00, 0x00, 0xE9, 0x36, 0x00, 0x00, 0x00});
  // 0x1020 (helper): mov eax, 1; ret
  place(text, 0x20, {0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3});
  // 0x1040 (tail_fn): jmp 0x2000 (.vm0)
  place(text, 0x40, {0xE9, 0xBB, 0x0F, 0x00, 0x00});

  // 0x2000 (vm_entry in .vm0): mov eax, 42; ret
  std::vector<uint8_t> vm0 = {0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3};

  const std::vector<std::array<uint32_t, 3>> pdata = {
      {kTextRva + 0x00, kTextRva + 0x10, kRdataRva},
      {kTextRva + 0x20, kTextRva + 0x30, kRdataRva},
      {kTextRva + 0x40, kTextRva + 0x50, kRdataRva},
  };

  TempProjectEnv env(text, vm0, pdata);
  const auto cg = env.project().call_graph(kTextVa, /*max_depth=*/6, /*max_nodes=*/64);

  EXPECT_EQ(cg.root_va, kTextVa);
  ASSERT_EQ(cg.nodes.size(), 4u);
  ASSERT_EQ(cg.edges.size(), 3u);

  std::unordered_map<karyo::VA, const karyo::CallGraphNode*> node_by_va;
  for (const auto& n : cg.nodes) {
    node_by_va[n.va] = &n;
  }

  ASSERT_TRUE(node_by_va.contains(kTextVa + 0x00));
  ASSERT_TRUE(node_by_va.contains(kTextVa + 0x20));
  ASSERT_TRUE(node_by_va.contains(kTextVa + 0x40));
  ASSERT_TRUE(node_by_va.contains(kVm0Va));

  EXPECT_EQ(node_by_va[kTextVa + 0x00]->depth, 0u);
  EXPECT_EQ(node_by_va[kTextVa + 0x00]->in_degree, 0u);
  EXPECT_EQ(node_by_va[kTextVa + 0x00]->out_degree, 2u);
  EXPECT_FALSE(node_by_va[kTextVa + 0x00]->is_vm_section);

  EXPECT_EQ(node_by_va[kTextVa + 0x20]->depth, 1u);
  EXPECT_EQ(node_by_va[kTextVa + 0x20]->in_degree, 1u);
  EXPECT_EQ(node_by_va[kTextVa + 0x20]->out_degree, 0u);
  EXPECT_FALSE(node_by_va[kTextVa + 0x20]->is_vm_section);

  EXPECT_EQ(node_by_va[kTextVa + 0x40]->depth, 1u);
  EXPECT_EQ(node_by_va[kTextVa + 0x40]->in_degree, 1u);
  EXPECT_EQ(node_by_va[kTextVa + 0x40]->out_degree, 1u);
  EXPECT_FALSE(node_by_va[kTextVa + 0x40]->is_vm_section);

  EXPECT_EQ(node_by_va[kVm0Va]->depth, 2u);
  EXPECT_EQ(node_by_va[kVm0Va]->in_degree, 1u);
  EXPECT_EQ(node_by_va[kVm0Va]->out_degree, 0u);
  EXPECT_EQ(node_by_va[kVm0Va]->section_name, ".vm0");
  EXPECT_TRUE(node_by_va[kVm0Va]->is_vm_section);

  bool saw_direct = false;
  bool saw_tail = false;
  bool saw_vm_entry = false;
  for (const auto& e : cg.edges) {
    if (e.from_va == kTextVa + 0x00 && e.to_va == kTextVa + 0x20 && e.kind == "direct_call") saw_direct = true;
    if (e.from_va == kTextVa + 0x00 && e.to_va == kTextVa + 0x40 && e.kind == "tail_jump") saw_tail = true;
    if (e.from_va == kTextVa + 0x40 && e.to_va == kVm0Va && e.kind == "vm_entry_jump") saw_vm_entry = true;
  }
  EXPECT_TRUE(saw_direct);
  EXPECT_TRUE(saw_tail);
  EXPECT_TRUE(saw_vm_entry);

  // Leaf-first deterministic bottom_up_order.
  ASSERT_EQ(cg.bottom_up_order.size(), 4u);
  EXPECT_LT(index_in_order(cg.bottom_up_order, kTextVa + 0x20), index_in_order(cg.bottom_up_order, kTextVa + 0x00));
  EXPECT_LT(index_in_order(cg.bottom_up_order, kVm0Va), index_in_order(cg.bottom_up_order, kTextVa + 0x40));
  EXPECT_LT(index_in_order(cg.bottom_up_order, kTextVa + 0x40), index_in_order(cg.bottom_up_order, kTextVa + 0x00));
}

TEST(ProjectDiscoveryTest, CallGraphCycleTieBreakingAndBounds) {
  // Cycle: fn_a (0x1000) -> fn_b (0x1020) -> fn_a (0x1000), fn_b -> leaf (0x1040).
  std::vector<uint8_t> text(0x80, 0xCC);
  place(text, 0x00, {0xE8, 0x1B, 0x00, 0x00, 0x00, 0xC3});
  place(text, 0x20, {0xE8, 0xDB, 0xFF, 0xFF, 0xFF, 0xE8, 0x16, 0x00, 0x00, 0x00, 0xC3});
  place(text, 0x40, {0xC3});

  TempProjectEnv env(text, {}, {});
  const auto cg = env.project().call_graph(kTextVa, /*max_depth=*/6, /*max_nodes=*/64);

  ASSERT_EQ(cg.nodes.size(), 3u);
  ASSERT_EQ(cg.bottom_up_order.size(), 3u);
  EXPECT_EQ(cg.bottom_up_order[0], kTextVa + 0x40);  // leaf first
  EXPECT_EQ(cg.bottom_up_order[1], kTextVa + 0x20);  // deeper cycle node before shallower caller
  EXPECT_EQ(cg.bottom_up_order[2], kTextVa + 0x00);

  // Depth bound.
  const auto cg_d1 = env.project().call_graph(kTextVa, /*max_depth=*/1, /*max_nodes=*/64);
  ASSERT_EQ(cg_d1.nodes.size(), 2u);
  EXPECT_EQ(cg_d1.nodes[0].va, kTextVa + 0x00);
  EXPECT_EQ(cg_d1.nodes[1].va, kTextVa + 0x20);

  // Node count bound.
  const auto cg_n2 = env.project().call_graph(kTextVa, /*max_depth=*/6, /*max_nodes=*/2);
  EXPECT_EQ(cg_n2.nodes.size(), 2u);
}

TEST(ProjectDiscoveryTest, CallGraphDeeperCyclePrecedesCallers) {
  // root (0x1000, d=0) -> C (0x1020, d=1) -> A (0x1040, d=2) <-> B (0x1060, d=2)
  std::vector<uint8_t> text(0x80, 0xCC);
  place(text, 0x00, {0xE8, 0x1B, 0x00, 0x00, 0x00, 0xC3});  // call 0x1020; ret
  place(text, 0x20, {0xE8, 0x1B, 0x00, 0x00, 0x00, 0xC3});  // call 0x1040; ret
  place(text, 0x40, {0xE8, 0x1B, 0x00, 0x00, 0x00, 0xC3});  // call 0x1060; ret
  place(text, 0x60, {0xE8, 0xDB, 0xFF, 0xFF, 0xFF, 0xC3});  // call 0x1040; ret

  TempProjectEnv env(text, {}, {});
  const auto cg = env.project().call_graph(kTextVa, /*max_depth=*/6, /*max_nodes=*/64);

  ASSERT_EQ(cg.nodes.size(), 4u);
  ASSERT_EQ(cg.bottom_up_order.size(), 4u);
  const size_t idx_root = index_in_order(cg.bottom_up_order, kTextVa + 0x00);
  const size_t idx_c = index_in_order(cg.bottom_up_order, kTextVa + 0x20);
  const size_t idx_a = index_in_order(cg.bottom_up_order, kTextVa + 0x40);
  const size_t idx_b = index_in_order(cg.bottom_up_order, kTextVa + 0x60);
  EXPECT_LT(idx_a, idx_c);
  EXPECT_LT(idx_b, idx_c);
  EXPECT_LT(idx_c, idx_root);
}

TEST(ProjectDiscoveryTest, ConcolicWalkProfileLoopWideningAndBudgets) {
  // Looping function with symbolic bound RCX:
  //   0x1000: xor eax, eax
  //   0x1002: xor edx, edx
  //   0x1004: add eax, 1        (loop header)
  //   0x1007: add edx, eax
  //   0x1009: cmp eax, ecx
  //   0x100B: jl 0x1004
  //   0x100D: mov eax, edx
  //   0x100F: ret
  const std::vector<uint8_t> text = {
      0x31, 0xC0, 0x31, 0xD2, 0x83, 0xC0, 0x01, 0x01, 0xC2, 0x39, 0xC8, 0x7C, 0xF7, 0x89, 0xD0, 0xC3,
  };
  TempProjectEnv env(text, {}, {});

  // Revisit cap hit + loop header widening telemetry.
  karyo::ConcolicOptions opts;
  opts.entry_va = kTextVa;
  opts.budgets.max_node_revisits = 2;
  opts.budgets.max_node_splits = 1;
  opts.budgets.max_nodes = 256;
  const auto rep = env.project().explore_concolic(opts);
  const auto& prof = rep.walk_profile;

  EXPECT_GT(prof.total_live_nodes, 0u);
  EXPECT_FALSE(prof.hot_vas.empty());
  EXPECT_GT(prof.loop_header_count, 0u);
  ASSERT_FALSE(prof.loop_headers.empty());

  const auto lh_it = std::find_if(prof.loop_headers.begin(), prof.loop_headers.end(),
                                  [](const karyo::WalkLoopHeaderInfo& h) { return h.va == kTextVa + 0x04; });
  ASSERT_NE(lh_it, prof.loop_headers.end());
  EXPECT_TRUE(std::is_sorted(lh_it->widened_regs.begin(), lh_it->widened_regs.end()));
  EXPECT_FALSE(lh_it->widened_regs.empty());

  if (rep.revisit_cap_hits > 0) {
    EXPECT_EQ(prof.budget_hit, "max_node_revisits");
    EXPECT_NE(prof.budget_hit_va, 0u);
  } else if (rep.split_cap_hits > 0) {
    EXPECT_EQ(prof.budget_hit, "max_node_splits");
    EXPECT_NE(prof.budget_hit_va, 0u);
  }

  // max_nodes budget hit telemetry.
  karyo::ConcolicOptions cap_opts;
  cap_opts.entry_va = kTextVa;
  cap_opts.budgets.max_nodes = 2;
  const auto cap_rep = env.project().explore_concolic(cap_opts);
  EXPECT_GT(cap_rep.max_nodes_hits, 0u);
  EXPECT_EQ(cap_rep.walk_profile.budget_hit, "max_nodes");
  EXPECT_NE(cap_rep.walk_profile.budget_hit_va, 0u);
}

TEST(ProjectDiscoveryTest, ConcolicWalkProfileExternalCalls) {
  std::vector<uint8_t> text(0x60, 0xCC);
  // 0x1000: call 0x1020 (clobber); call 0x1020 (preserve); call 0x1040 (pure); ret
  place(text, 0x00, {0xE8, 0x1B, 0x00, 0x00, 0x00, 0xE8, 0x16, 0x00, 0x00, 0x00, 0xE8, 0x31, 0x00, 0x00, 0x00, 0xC3});
  place(text, 0x20, {0xC3});
  place(text, 0x40, {0xC3});

  TempProjectEnv env(text, {}, {});

  karyo::ConcolicOptions opts;
  opts.entry_va = kTextVa;
  opts.post_opt.level = karyo::ConcolicOptLevel::None;

  karyo::CallEffect mixed_clobber;
  mixed_clobber.symbol_name = "mixed_helper";
  mixed_clobber.arity = 0;
  mixed_clobber.clobber_constant_memory = true;
  opts.call_boundary.site_effects[kTextVa + 0x00] = mixed_clobber;

  karyo::CallEffect mixed_preserve;
  mixed_preserve.symbol_name = "mixed_helper";
  mixed_preserve.arity = 0;
  mixed_preserve.clobber_constant_memory = false;
  opts.call_boundary.site_effects[kTextVa + 0x05] = mixed_preserve;

  karyo::CallEffect pure_eff;
  pure_eff.symbol_name = "pure_helper";
  pure_eff.arity = 0;
  pure_eff.clobber_constant_memory = false;
  opts.call_boundary.callee_effects[kTextVa + 0x40] = pure_eff;

  const auto rep = env.project().explore_concolic(opts);
  const auto& calls = rep.walk_profile.external_calls;
  ASSERT_EQ(calls.size(), 2u);

  const auto mixed_it = std::find_if(calls.begin(), calls.end(), [](const karyo::WalkExternalCallSummary& c) {
    return c.target_va == kTextVa + 0x20;
  });
  ASSERT_NE(mixed_it, calls.end());
  EXPECT_EQ(mixed_it->symbol_name, "mixed_helper");
  EXPECT_EQ(mixed_it->call_count, 2u);
  EXPECT_TRUE(mixed_it->abi_known);
  EXPECT_FALSE(mixed_it->preserves_const_overlay);

  const auto pure_it = std::find_if(calls.begin(), calls.end(), [](const karyo::WalkExternalCallSummary& c) {
    return c.target_va == kTextVa + 0x40;
  });
  ASSERT_NE(pure_it, calls.end());
  EXPECT_EQ(pure_it->symbol_name, "pure_helper");
  EXPECT_EQ(pure_it->call_count, 1u);
  EXPECT_TRUE(pure_it->abi_known);
  EXPECT_TRUE(pure_it->preserves_const_overlay);
}

TEST(ProjectDiscoveryTest, DiscoverFunctionsSkipsOversizedVmSectionAndBoundsScan) {
  // Synthetic PE64 without `.pdata` containing a small `.text` (entry + direct callee) and a
  // >2 MB executable `.vm0` section packed with repeating prologue/call byte patterns.
  constexpr uint32_t kHeaderSz = 0x400u;
  constexpr uint32_t kSmallTextSz = 0x200u;
  constexpr uint32_t kBigVmSz = 3u * 1024u * 1024u;  // 3 MB (> 2 MB heuristic scan cap)
  constexpr uint32_t kTextFileOff = kHeaderSz;
  constexpr uint32_t kVmFileOff = kTextFileOff + kSmallTextSz;
  constexpr uint32_t kVmRva = 0x2000u;
  constexpr uint32_t kImgSz = kVmRva + kBigVmSz;

  std::vector<uint8_t> pe(kVmFileOff + kBigVmSz, 0);
  auto write_u16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto write_u32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };
  auto write_u64 = [&](size_t off, uint64_t v) { std::memcpy(pe.data() + off, &v, 8); };

  pe[0] = 'M';
  pe[1] = 'Z';
  write_u32(0x3C, 0x80);
  const size_t nt = 0x80;
  pe[nt] = 'P';
  pe[nt + 1] = 'E';
  const size_t coff = nt + 4;
  write_u16(coff + 0, 0x8664);
  write_u16(coff + 2, 2);  // .text + .vm0
  write_u16(coff + 16, 0xF0);
  write_u16(coff + 18, 0x0022);
  const size_t opt = coff + 20;
  write_u16(opt + 0, 0x020B);
  write_u32(opt + 16, kTextRva);
  write_u64(opt + 24, kImageBase);
  write_u32(opt + 32, 0x1000);
  write_u32(opt + 36, 0x200);
  write_u16(opt + 40, 6);
  write_u16(opt + 48, 6);
  write_u32(opt + 56, kImgSz);
  write_u32(opt + 60, kHeaderSz);
  write_u16(opt + 68, 3);
  write_u32(opt + 108, 16);

  auto write_sec = [&](size_t idx, const char* name, uint32_t rva, uint32_t sz, uint32_t foff) {
    const size_t sh = opt + 0xF0 + idx * 40;
    std::memcpy(pe.data() + sh, name, std::strlen(name));
    write_u32(sh + 8, sz);
    write_u32(sh + 12, rva);
    write_u32(sh + 16, sz);
    write_u32(sh + 20, foff);
    write_u32(sh + 36, 0x60000020u);
  };
  write_sec(0, ".text", kTextRva, kSmallTextSz, kTextFileOff);
  write_sec(1, ".vm0", kVmRva, kBigVmSz, kVmFileOff);

  // .text: entry at 0x1000 calls helper at 0x1020 and returns.
  std::memset(pe.data() + kTextFileOff, 0xCC, kSmallTextSz);
  const std::vector<uint8_t> entry_bytes = {0xE8, 0x1B, 0x00, 0x00, 0x00, 0xC3};
  std::memcpy(pe.data() + kTextFileOff, entry_bytes.data(), entry_bytes.size());
  pe[kTextFileOff + 0x20] = 0xC3;

  // Fill 3 MB .vm0 with repeating `sub rsp, 0x28; ret` prologues (16-byte aligned).
  std::memset(pe.data() + kVmFileOff, 0xCC, kBigVmSz);
  for (size_t off = 0; off + 16 <= kBigVmSz; off += 16) {
    pe[kVmFileOff + off + 0] = 0x48;
    pe[kVmFileOff + off + 1] = 0x83;
    pe[kVmFileOff + off + 2] = 0xEC;
    pe[kVmFileOff + off + 3] = 0x28;
    pe[kVmFileOff + off + 4] = 0xC3;
  }

  auto img = karyo::PEImage::load_bytes(pe, "oversized_vm.exe");
  ASSERT_NE(img, nullptr);
  karyo::Disassembler disasm(img->arch());

  const auto t0 = std::chrono::steady_clock::now();
  const auto funcs = disasm.discover_functions(*img, img->base_overlay());
  const auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();

  // Entry and direct callee in `.text` must be found; oversized `.vm0` must not explode discovery.
  bool found_entry = false;
  bool found_callee = false;
  for (const auto& f : funcs) {
    if (f.va == kTextVa) found_entry = true;
    if (f.va == kTextVa + 0x20) found_callee = true;
    EXPECT_LT(f.va, kImageBase + kVmRva) << "oversized .vm0 should be skipped by heuristic byte scan";
  }
  EXPECT_TRUE(found_entry);
  EXPECT_TRUE(found_callee);
  EXPECT_LT(elapsed_ms, 2000);
}

TEST(ProjectDiscoveryTest, DiscoverFunctionsPrioritizesHighVaEntryOverManyPdataEntries) {
  // Synthetic PE64 with 600 lower-VA `.pdata` entries (> 512 CFG scan cap) and `AddressOfEntryPoint`
  // at a higher VA calling a non-`.pdata` helper. Entry point must be scanned first so its direct
  // callee is discovered instead of being starved by lower-VA `.pdata` functions.
  constexpr uint32_t kHeaderSz = 0x400u;
  constexpr uint32_t kTextSz = 0x4000u;
  constexpr uint32_t kPdataSz = 0x2000u;
  constexpr uint32_t kRdataSz = 0x200u;
  constexpr uint32_t kPdataRvaLocal = 0x5000u;
  constexpr uint32_t kRdataRvaLocal = 0x7000u;
  constexpr uint32_t kImgSz = 0x8000u;
  constexpr uint32_t kTextFileOff = kHeaderSz;
  constexpr uint32_t kPdataFileOff = kTextFileOff + kTextSz;
  constexpr uint32_t kRdataFileOff = kPdataFileOff + kPdataSz;
  constexpr uint32_t kNumLowPdata = 600u;
  constexpr uint32_t kEntryOff = 0x3800u;
  constexpr uint32_t kCalleeOff = 0x3820u;

  std::vector<uint8_t> pe(kRdataFileOff + kRdataSz, 0);
  auto write_u16 = [&](size_t off, uint16_t v) { std::memcpy(pe.data() + off, &v, 2); };
  auto write_u32 = [&](size_t off, uint32_t v) { std::memcpy(pe.data() + off, &v, 4); };
  auto write_u64 = [&](size_t off, uint64_t v) { std::memcpy(pe.data() + off, &v, 8); };

  pe[0] = 'M';
  pe[1] = 'Z';
  write_u32(0x3C, 0x80);
  const size_t nt = 0x80;
  pe[nt] = 'P';
  pe[nt + 1] = 'E';
  const size_t coff = nt + 4;
  write_u16(coff + 0, 0x8664);
  write_u16(coff + 2, 3);  // .text, .pdata, .rdata
  write_u16(coff + 16, 0xF0);
  write_u16(coff + 18, 0x0022);
  const size_t opt = coff + 20;
  write_u16(opt + 0, 0x020B);
  write_u32(opt + 16, kTextRva + kEntryOff);
  write_u64(opt + 24, kImageBase);
  write_u32(opt + 32, 0x1000);
  write_u32(opt + 36, 0x200);
  write_u16(opt + 40, 6);
  write_u16(opt + 48, 6);
  write_u32(opt + 56, kImgSz);
  write_u32(opt + 60, kHeaderSz);
  write_u16(opt + 68, 3);
  write_u32(opt + 108, 16);
  write_u32(opt + 112 + 3 * 8, kPdataRvaLocal);
  write_u32(opt + 112 + 3 * 8 + 4, kNumLowPdata * 12u);

  auto write_sec = [&](size_t idx, const char* name, uint32_t rva, uint32_t sz, uint32_t foff, uint32_t chars) {
    const size_t sh = opt + 0xF0 + idx * 40;
    std::memcpy(pe.data() + sh, name, std::strlen(name));
    write_u32(sh + 8, sz);
    write_u32(sh + 12, rva);
    write_u32(sh + 16, sz);
    write_u32(sh + 20, foff);
    write_u32(sh + 36, chars);
  };
  write_sec(0, ".text", kTextRva, kTextSz, kTextFileOff, 0x60000020u);
  write_sec(1, ".pdata", kPdataRvaLocal, kPdataSz, kPdataFileOff, 0x40000040u);
  write_sec(2, ".rdata", kRdataRvaLocal, kRdataSz, kRdataFileOff, 0x40000040u);

  std::memset(pe.data() + kTextFileOff, 0xCC, kTextSz);
  for (uint32_t i = 0; i < kNumLowPdata; ++i) {
    const uint32_t off = i * 16u;
    pe[kTextFileOff + off] = 0xC3;
    write_u32(kPdataFileOff + i * 12u + 0, kTextRva + off);
    write_u32(kPdataFileOff + i * 12u + 4, kTextRva + off + 1);
    write_u32(kPdataFileOff + i * 12u + 8, kRdataRvaLocal);
  }
  const std::vector<uint8_t> entry_bytes = {0xE8, 0x1B, 0x00, 0x00, 0x00, 0xC3};
  std::memcpy(pe.data() + kTextFileOff + kEntryOff, entry_bytes.data(), entry_bytes.size());
  pe[kTextFileOff + kCalleeOff] = 0xC3;
  pe[kRdataFileOff] = 0x01;

  auto img = karyo::PEImage::load_bytes(pe, "high_entry.exe");
  ASSERT_NE(img, nullptr);
  karyo::Disassembler disasm(img->arch());
  const auto funcs = disasm.discover_functions(*img, img->base_overlay());

  const karyo::VA entry_va = kTextVa + kEntryOff;
  const karyo::VA callee_va = kTextVa + kCalleeOff;
  bool found_entry = false;
  bool found_callee = false;
  for (const auto& f : funcs) {
    if (f.va == entry_va) found_entry = true;
    if (f.va == callee_va) found_callee = true;
  }
  EXPECT_TRUE(found_entry);
  EXPECT_TRUE(found_callee) << "high-VA entry_point must not be starved by >512 lower-VA .pdata entries";
}
