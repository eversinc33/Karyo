#include <karyo/cobra_mba.hpp>
#include <karyo/project.hpp>

#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

namespace {

std::string hex_va(karyo::VA va) {
  std::ostringstream oss;
  oss << "0x" << std::hex << va;
  return oss.str();
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        out += c;
        break;
    }
  }
  return out;
}

void print_usage() {
  std::cerr << "Usage:\n"
            << "  karyo-cli init <pe_binary> <workspace.karyo>\n"
            << "  karyo-cli triage <workspace.karyo> [--limit N | N]\n"
            << "  karyo-cli cfg <workspace.karyo> <hex_va>\n"
            << "  karyo-cli lift <workspace.karyo> <hex_va> [--passes PIPELINE | PIPELINE]\n"
            << "  karyo-cli compile <workspace.karyo> <hex_va> <out.obj>\n"
            << "  karyo-cli patch <workspace.karyo> <out.exe> [--raw-shim] <hex_va1> [hex_va2 ...]\n"
            << "  karyo-cli cobra-simplify --expr <mba_expr> [--bitwidth N]\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    print_usage();
    return 1;
  }

  std::string cmd = argv[1];
  try {
    if (cmd == "cobra-simplify" || cmd == "cobra-expr") {
      std::string expr;
      uint32_t bw = 64;
      for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--expr" && i + 1 < argc) {
          expr = argv[++i];
        } else if (a == "--bitwidth" && i + 1 < argc) {
          bw = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (expr.empty()) {
          expr = a;
        } else {
          bw = static_cast<uint32_t>(std::stoul(a));
        }
      }
      if (expr.empty()) {
        print_usage();
        return 1;
      }
      auto res = karyo::CoBRAEngine::simplify_expression(expr, bw, /*verify_z3=*/true);
      std::cout << "{\"simplified\":" << (res.simplified ? "true" : "false")
                << ",\"verified\":" << (res.verified ? "true" : "false")
                << ",\"z3_proven\":" << (res.z3_proven ? "true" : "false")
                << ",\"spot_checked\":" << (res.spot_checked ? "true" : "false") << ",\"bitwidth\":" << res.bitwidth
                << ",\"semantic_class\":\"" << json_escape(res.semantic_class) << "\""
                << ",\"input_expr\":\"" << json_escape(res.input_expr) << "\""
                << ",\"output_expr\":\"" << json_escape(res.output_expr) << "\""
                << ",\"reason\":\"" << json_escape(res.reason) << "\"}\n";
      return res.simplified ? 0 : 2;
    }
    if (cmd == "init") {
      if (argc < 4) {
        print_usage();
        return 1;
      }
      auto proj = karyo::Project::create(argv[2], argv[3]);
      auto funcs = proj->functions();
      std::cout << "{\"workspace\":\"" << json_escape(argv[3]) << "\",\"arch\":\""
                << karyo::arch_name(proj->image().arch()) << "\",\"image_base\":\""
                << hex_va(proj->image().image_base()) << "\",\"entry_point\":\"" << hex_va(proj->image().entry_point())
                << "\",\"functions\":" << funcs.size() << "}\n";
      return 0;
    }

    auto proj = karyo::Project::open(argv[2]);

    if (cmd == "triage") {
      size_t limit = 20;
      for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--limit" && i + 1 < argc) {
          limit = std::stoul(argv[++i]);
        } else if (!a.empty() && a[0] != '-') {
          limit = std::stoul(a);
        }
      }
      auto rows = proj->triage(limit);
      std::cout << "[";
      for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        if (i > 0) std::cout << ",";
        std::cout << "{\"va\":\"" << hex_va(r.va) << "\",\"name\":\"" << json_escape(r.name)
                  << "\",\"blocks\":" << r.block_count << ",\"insns\":" << r.insn_count << ",\"edges\":" << r.edge_count
                  << ",\"cyclomatic_complexity\":" << r.cyclomatic_complexity
                  << ",\"indirect_branches\":" << r.indirect_branch_count << ",\"bitwise_ratio\":" << std::fixed
                  << std::setprecision(3) << r.bitwise_ratio << ",\"obfuscation_score\":" << std::setprecision(2)
                  << r.obfuscation_score << "}";
      }
      std::cout << "]\n";
      return 0;
    }

    if (cmd == "cfg") {
      if (argc < 4) {
        print_usage();
        return 1;
      }
      karyo::VA va = std::stoull(argv[3], nullptr, 0);
      auto cfg = proj->build_cfg(va);
      std::cout << "{\"entry\":\"" << hex_va(cfg.entry_va) << "\",\"block_count\":" << cfg.blocks.size()
                << ",\"reachable_leaders\":" << cfg.reachable_leaders
                << ",\"truncated\":" << (cfg.truncated ? "true" : "false") << ",\"unresolved_indirect\":[";
      for (size_t ui = 0; ui < cfg.unresolved_indirect_blocks.size(); ++ui) {
        if (ui > 0) std::cout << ",";
        std::cout << "\"" << hex_va(cfg.unresolved_indirect_blocks[ui]) << "\"";
      }
      std::cout << "],\"blocks\":[";
      size_t bi = 0;
      for (const auto& [bva, bb] : cfg.blocks) {
        if (bi++ > 0) std::cout << ",";
        std::cout << "{\"va\":\"" << hex_va(bva) << "\",\"insns\":" << bb.instructions.size() << ",\"successors\":[";
        for (size_t si = 0; si < bb.successors.size(); ++si) {
          if (si > 0) std::cout << ",";
          std::cout << "\"" << hex_va(bb.successors[si]) << "\"";
        }
        std::cout << "],\"ret\":" << (bb.is_return_block ? "true" : "false")
                  << ",\"indirect\":" << (bb.has_indirect_branch ? "true" : "false") << "}";
      }
      std::cout << "]}\n";
      return 0;
    }

    if (cmd == "lift") {
      if (argc < 4) {
        print_usage();
        return 1;
      }
      karyo::VA va = std::stoull(argv[3], nullptr, 0);
      karyo::LiftOptions opts;
      for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--passes" && i + 1 < argc) {
          opts.opt_pipeline = argv[++i];
        } else if (!a.empty() && a[0] != '-') {
          opts.opt_pipeline = a;
        }
      }
      auto mod = proj->lift_function(va, nullptr, opts);
      std::cout << mod->to_ir_string();
      return 0;
    }

    if (cmd == "compile") {
      if (argc < 5) {
        print_usage();
        return 1;
      }
      karyo::VA va = std::stoull(argv[3], nullptr, 0);
      auto mod = proj->lift_function(va);
      auto obj = mod->emit_coff_object();
      std::ofstream ofs(argv[4], std::ios::binary);
      ofs.write(reinterpret_cast<const char*>(obj.data()), static_cast<std::streamsize>(obj.size()));
      std::cout << "{\"out_obj\":\"" << json_escape(argv[4]) << "\",\"bytes\":" << obj.size() << "}\n";
      return 0;
    }

    if (cmd == "patch") {
      if (argc < 5) {
        print_usage();
        return 1;
      }
      bool raw_shim = false;
      std::string out_exe;
      std::vector<karyo::VA> vas;
      for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--raw-shim") {
          raw_shim = true;
        } else if (!a.empty() && a[0] == '-') {
          print_usage();
          return 1;
        } else if (out_exe.empty()) {
          out_exe = a;
        } else {
          vas.push_back(std::stoull(a, nullptr, 0));
        }
      }
      if (out_exe.empty() || vas.empty()) {
        print_usage();
        return 1;
      }
      auto rep = proj->patch_binary(out_exe, vas, raw_shim);
      std::cout << "{\"output_path\":\"" << json_escape(rep.output_path) << "\",\"karyo_section_va\":\""
                << hex_va(rep.karyo_section_va) << "\",\"karyo_section_size\":" << rep.karyo_section_size
                << ",\"base_relocations_added\":" << rep.base_relocations_added << ",\"functions\":[";
      for (size_t fi = 0; fi < rep.functions.size(); ++fi) {
        const auto& f = rep.functions[fi];
        if (fi > 0) std::cout << ",";
        std::cout << "{\"original_va\":\"" << hex_va(f.original_va) << "\",\"injected_code_va\":\""
                  << hex_va(f.injected_code_va) << "\",\"detour_target_va\":\"" << hex_va(f.detour_target_va)
                  << "\",\"code_size\":" << f.code_size << ",\"relocations_applied\":" << f.relocations_applied << "}";
      }
      std::cout << "],\"import_iat_vas\":{";
      size_t ii = 0;
      for (const auto& [k, v] : rep.import_iat_vas) {
        if (ii++ > 0) std::cout << ",";
        std::cout << "\"" << json_escape(k) << "\":\"" << hex_va(v) << "\"";
      }
      std::cout << "},\"import_thunk_vas\":{";
      size_t ti = 0;
      for (const auto& [k, v] : rep.import_thunk_vas) {
        if (ti++ > 0) std::cout << ",";
        std::cout << "\"" << json_escape(k) << "\":\"" << hex_va(v) << "\"";
      }
      std::cout << "},\"raw_patches_applied\":" << rep.raw_patches_applied
                << ",\"import_rewrites_applied\":" << rep.import_rewrites_applied << "}\n";
      return 0;
    }

    print_usage();
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 2;
  }
}
