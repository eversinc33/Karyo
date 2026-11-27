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
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out += c; break;
    }
  }
  return out;
}

void print_usage() {
  std::cerr << "Usage:\n"
            << "  karyo-cli init <pe_binary> <workspace.karyo>\n"
            << "  karyo-cli triage <workspace.karyo> [limit]\n"
            << "  karyo-cli cfg <workspace.karyo> <hex_va>\n"
            << "  karyo-cli lift <workspace.karyo> <hex_va> [opt_pipeline]\n"
            << "  karyo-cli compile <workspace.karyo> <hex_va> <out.obj>\n"
            << "  karyo-cli patch <workspace.karyo> <out.exe> <hex_va1> [hex_va2 ...]\n"
            << "  karyo-cli cobra-expr <mba_expr> [bitwidth]\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    print_usage();
    return 1;
  }

  std::string cmd = argv[1];
  try {
    if (cmd == "cobra-expr") {
      uint32_t bw = (argc >= 4) ? static_cast<uint32_t>(std::stoul(argv[3])) : 64;
      auto res = karyo::CoBRAEngine::simplify_expression(argv[2], bw, /*verify_z3=*/true);
      std::cout << "{\"simplified\":" << (res.simplified ? "true" : "false")
                << ",\"verified\":" << (res.verified ? "true" : "false")
                << ",\"z3_proven\":" << (res.z3_proven ? "true" : "false")
                << ",\"bitwidth\":" << res.bitwidth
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
      std::cout << "{\"status\":\"ok\",\"workspace\":\"" << json_escape(argv[3])
                << "\",\"arch\":\"" << karyo::arch_name(proj->image().arch())
                << "\",\"image_base\":\"" << hex_va(proj->image().image_base())
                << "\",\"entry_point\":\"" << hex_va(proj->image().entry_point())
                << "\",\"functions_discovered\":" << funcs.size() << "}\n";
      return 0;
    }

    auto proj = karyo::Project::open(argv[2]);

    if (cmd == "triage") {
      size_t limit = (argc >= 4) ? std::stoul(argv[3]) : 20;
      auto rows = proj->triage(limit);
      std::cout << "[";
      for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        if (i > 0) std::cout << ",";
        std::cout << "{\"va\":\"" << hex_va(r.va) << "\",\"name\":\"" << json_escape(r.name)
                  << "\",\"blocks\":" << r.block_count << ",\"insns\":" << r.insn_count
                  << ",\"cyclomatic\":" << r.cyclomatic_complexity
                  << ",\"indirect_branches\":" << r.indirect_branch_count
                  << ",\"bitwise_ratio\":" << std::fixed << std::setprecision(3) << r.bitwise_ratio
                  << ",\"obfuscation_score\":" << std::setprecision(2) << r.obfuscation_score
                  << "}";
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
      std::cout << "{\"entry\":\"" << hex_va(cfg.entry_va) << "\",\"blocks\":[";
      size_t bi = 0;
      for (const auto& [bva, bb] : cfg.blocks) {
        if (bi++ > 0) std::cout << ",";
        std::cout << "{\"va\":\"" << hex_va(bva) << "\",\"insns\":" << bb.instructions.size()
                  << ",\"successors\":[";
        for (size_t si = 0; si < bb.successors.size(); ++si) {
          if (si > 0) std::cout << ",";
          std::cout << "\"" << hex_va(bb.successors[si]) << "\"";
        }
        std::cout << "]}";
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
      if (argc >= 5) opts.opt_pipeline = argv[4];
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
      ofs.write(reinterpret_cast<const char*>(obj.data()),
                static_cast<std::streamsize>(obj.size()));
      std::cout << "{\"status\":\"ok\",\"coff_path\":\"" << json_escape(argv[4])
                << "\",\"bytes\":" << obj.size() << "}\n";
      return 0;
    }

    if (cmd == "patch") {
      if (argc < 5) {
        print_usage();
        return 1;
      }
      std::vector<karyo::VA> vas;
      for (int i = 4; i < argc; ++i) {
        vas.push_back(std::stoull(argv[i], nullptr, 0));
      }
      auto rep = proj->patch_binary(argv[3], vas);
      std::cout << "{\"status\":\"ok\",\"output_path\":\"" << json_escape(rep.output_path)
                << "\",\"karyo_section_va\":\"" << hex_va(rep.karyo_section_va)
                << "\",\"patched_functions\":" << rep.functions.size() << "}\n";
      return 0;
    }

    print_usage();
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 2;
  }
}
