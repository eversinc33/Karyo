#include <karyo/disasm.hpp>

#include <Zydis/Zydis.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace karyo {

struct Disassembler::Impl {
  ZydisDecoder decoder;
  ZydisFormatter formatter;
};

Disassembler::Disassembler(Arch arch) : arch_(arch), impl_(std::make_unique<Impl>()) {
  ZydisMachineMode mode = (arch == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
  ZydisStackWidth sw = (arch == Arch::X86_64) ? ZYDIS_STACK_WIDTH_64 : ZYDIS_STACK_WIDTH_32;
  if (!ZYAN_SUCCESS(ZydisDecoderInit(&impl_->decoder, mode, sw))) {
    throw std::runtime_error("Failed to initialize ZydisDecoder");
  }
  if (!ZYAN_SUCCESS(ZydisFormatterInit(&impl_->formatter, ZYDIS_FORMATTER_STYLE_INTEL))) {
    throw std::runtime_error("Failed to initialize ZydisFormatter");
  }
}

Disassembler::~Disassembler() = default;

namespace {

bool is_bitwise_or_mba_mnemonic(ZydisMnemonic m) {
  switch (m) {
    case ZYDIS_MNEMONIC_XOR:
    case ZYDIS_MNEMONIC_AND:
    case ZYDIS_MNEMONIC_OR:
    case ZYDIS_MNEMONIC_NOT:
    case ZYDIS_MNEMONIC_NEG:
    case ZYDIS_MNEMONIC_SHL:
    case ZYDIS_MNEMONIC_SHR:
    case ZYDIS_MNEMONIC_SAR:
    case ZYDIS_MNEMONIC_ROL:
    case ZYDIS_MNEMONIC_ROR:
    case ZYDIS_MNEMONIC_ADD:
    case ZYDIS_MNEMONIC_SUB:
    case ZYDIS_MNEMONIC_IMUL:
    case ZYDIS_MNEMONIC_MUL:
      return true;
    default:
      return false;
  }
}

std::string zydis_reg_lower(ZydisRegister r) {
  if (r == ZYDIS_REGISTER_NONE) return "";
  const char* s = ZydisRegisterGetString(r);
  if (!s) return "";
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return std::tolower(c); });
  return out;
}

}  // namespace

std::optional<InstructionInfo> Disassembler::decode_one(const OverlayMap& mem, VA va) const {
  // Fetch up to 15 bytes (max x86 instruction length); tolerate partial tail at end of section
  uint8_t buf[15]{};
  size_t avail = 0;
  for (size_t i = 0; i < 15; ++i) {
    auto b = mem.read_byte(va + i);
    if (!b) break;
    buf[avail++] = *b;
  }
  if (avail == 0) return std::nullopt;

  ZydisDecodedInstruction zinsn;
  ZydisDecodedOperand zops[ZYDIS_MAX_OPERAND_COUNT];
  if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&impl_->decoder, buf, avail, &zinsn, zops))) {
    return std::nullopt;
  }

  InstructionInfo info;
  info.va = va;
  info.length = zinsn.length;
  const char* mn = ZydisMnemonicGetString(zinsn.mnemonic);
  info.mnemonic = mn ? mn : "invalid";

  char text_buf[256]{};
  if (ZYAN_SUCCESS(ZydisFormatterFormatInstruction(&impl_->formatter, &zinsn, zops, zinsn.operand_count_visible,
                                                   text_buf, sizeof(text_buf), va, ZYAN_NULL))) {
    info.text = text_buf;
  } else {
    info.text = info.mnemonic;
  }

  info.is_bitwise_or_arith = is_bitwise_or_mba_mnemonic(zinsn.mnemonic);

  switch (zinsn.meta.category) {
    case ZYDIS_CATEGORY_COND_BR:
      info.is_branch = true;
      info.is_conditional = true;
      break;
    case ZYDIS_CATEGORY_UNCOND_BR:
      info.is_branch = true;
      info.is_conditional = false;
      break;
    case ZYDIS_CATEGORY_CALL:
      info.is_call = true;
      break;
    case ZYDIS_CATEGORY_RET:
      info.is_ret = true;
      break;
    default:
      break;
  }

  if (info.is_branch || info.is_call) {
    if (zinsn.operand_count_visible > 0) {
      const auto& op0 = zops[0];
      if (op0.type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
        ZyanU64 target = 0;
        if (ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&zinsn, &op0, va, &target))) {
          info.direct_target = static_cast<VA>(target);
        }
      } else {
        info.is_indirect = true;
      }
    }
  }

  // Check for RIP/EIP-relative or absolute flat memory operands (exclude FS:/GS: TEB/PEB accesses)
  for (int i = 0; i < zinsn.operand_count_visible; ++i) {
    const auto& op = zops[i];
    if (op.type == ZYDIS_OPERAND_TYPE_MEMORY && op.mem.segment != ZYDIS_REGISTER_GS &&
        op.mem.segment != ZYDIS_REGISTER_FS &&
        (op.mem.base == ZYDIS_REGISTER_RIP || op.mem.base == ZYDIS_REGISTER_EIP ||
         op.mem.base == ZYDIS_REGISTER_NONE)) {
      ZyanU64 mem_addr = 0;
      if (ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&zinsn, &op, va, &mem_addr))) {
        info.mem_target = static_cast<VA>(mem_addr);
        break;
      }
    }
  }

  // Populate structured operands
  info.operands.reserve(zinsn.operand_count_visible);
  for (int i = 0; i < zinsn.operand_count_visible; ++i) {
    const auto& op = zops[i];
    OperandInfo oi;
    oi.size_bits = op.size;

    std::string access_str = "";
    bool rd = (op.actions & ZYDIS_OPERAND_ACTION_MASK_READ) != 0;
    bool wr = (op.actions & ZYDIS_OPERAND_ACTION_MASK_WRITE) != 0;
    if (rd && wr) access_str = "readwrite";
    else if (rd) access_str = "read";
    else if (wr) access_str = "write";
    oi.access = access_str;

    switch (op.type) {
      case ZYDIS_OPERAND_TYPE_REGISTER:
        oi.type = "reg";
        oi.reg = zydis_reg_lower(op.reg.value);
        break;
      case ZYDIS_OPERAND_TYPE_MEMORY:
        oi.type = "mem";
        oi.segment = zydis_reg_lower(op.mem.segment);
        oi.base_reg = zydis_reg_lower(op.mem.base);
        oi.index_reg = zydis_reg_lower(op.mem.index);
        oi.scale = op.mem.scale;
        oi.disp = op.mem.disp.has_displacement ? static_cast<int64_t>(op.mem.disp.value) : 0;
        break;
      case ZYDIS_OPERAND_TYPE_IMMEDIATE:
        oi.type = "imm";
        oi.imm = op.imm.value.u;
        oi.signed_imm = op.imm.value.s;
        oi.is_signed = (op.imm.is_signed != 0);
        if (op.imm.is_relative) {
          ZyanU64 abs_addr = 0;
          if (ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&zinsn, &op, va, &abs_addr))) {
            oi.imm = abs_addr;
          }
        }
        break;
      case ZYDIS_OPERAND_TYPE_POINTER:
        oi.type = "ptr";
        oi.imm = (static_cast<uint64_t>(op.ptr.segment) << 32) | op.ptr.offset;
        break;
      default:
        oi.type = "unknown";
        break;
    }
    info.operands.push_back(std::move(oi));
  }

  info.raw_bytes.assign(buf, buf + zinsn.length);
  return info;
}

std::vector<std::string> Disassembler::implicit_written_regs(const uint8_t* raw_bytes, size_t len) const {
  std::vector<std::string> out;
  if (!raw_bytes || len == 0) return out;
  ZydisDecodedInstruction zinsn;
  ZydisDecodedOperand zops[ZYDIS_MAX_OPERAND_COUNT];
  if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&impl_->decoder, raw_bytes, len, &zinsn, zops))) {
    return out;
  }
  for (int i = zinsn.operand_count_visible; i < zinsn.operand_count; ++i) {
    const auto& op = zops[i];
    if (op.type == ZYDIS_OPERAND_TYPE_REGISTER && (op.actions & ZYDIS_OPERAND_ACTION_MASK_WRITE) != 0) {
      std::string r = zydis_reg_lower(op.reg.value);
      if (!r.empty()) out.push_back(std::move(r));
    }
  }
  return out;
}

std::vector<std::string> Disassembler::implicit_read_regs(const uint8_t* raw_bytes, size_t len) const {
  std::vector<std::string> out;
  if (!raw_bytes || len == 0) return out;
  ZydisDecodedInstruction zinsn;
  ZydisDecodedOperand zops[ZYDIS_MAX_OPERAND_COUNT];
  if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&impl_->decoder, raw_bytes, len, &zinsn, zops))) {
    return out;
  }
  for (int i = zinsn.operand_count_visible; i < zinsn.operand_count; ++i) {
    const auto& op = zops[i];
    if (op.type == ZYDIS_OPERAND_TYPE_REGISTER && (op.actions & ZYDIS_OPERAND_ACTION_MASK_READ) != 0) {
      std::string r = zydis_reg_lower(op.reg.value);
      if (!r.empty()) out.push_back(std::move(r));
    }
  }
  return out;
}

std::vector<InstructionInfo> Disassembler::disassemble_range(const OverlayMap& mem, VA va, size_t max_insns) const {
  std::vector<InstructionInfo> out;
  out.reserve(max_insns);
  VA cur = va;
  for (size_t i = 0; i < max_insns; ++i) {
    auto insn = decode_one(mem, cur);
    if (!insn || insn->length == 0) break;
    cur += insn->length;
    out.push_back(std::move(*insn));
  }
  return out;
}

namespace {

CFG build_cfg_impl(const Disassembler& disasm, const OverlayMap& mem, VA entry_va,
                   const std::unordered_map<VA, std::vector<VA>>& extra_edges, size_t max_blocks, size_t max_insns,
                   size_t* out_decoded_insns) {
  CFG cfg;
  cfg.entry_va = entry_va;

  // Phase 1: Recursive discovery of instructions and basic-block leaders.
  std::set<VA> leaders;
  std::map<VA, InstructionInfo> insn_map;
  std::queue<VA> worklist;
  std::unordered_set<VA> queued;

  auto enqueue = [&](VA addr) {
    if (queued.insert(addr).second && mem.is_mapped(addr)) {
      worklist.push(addr);
    }
  };

  leaders.insert(entry_va);
  enqueue(entry_va);

  while (!worklist.empty() && insn_map.size() < max_insns) {
    VA cur = worklist.front();
    worklist.pop();

    while (insn_map.size() < max_insns) {
      if (insn_map.contains(cur)) break;
      auto insn = disasm.decode_one(mem, cur);
      if (!insn || insn->length == 0) break;

      VA next_va = cur + insn->length;
      auto [it, inserted] = insn_map.emplace(cur, std::move(*insn));
      const InstructionInfo& ii = it->second;

      // Feed any externally-resolved indirect targets for this instruction address
      if (auto ex = extra_edges.find(cur); ex != extra_edges.end()) {
        for (VA t : ex->second) {
          leaders.insert(t);
          enqueue(t);
        }
      }

      auto is_fastfail = [](const InstructionInfo& ins) {
        return ins.mnemonic == "int" && !ins.operands.empty() && ins.operands[0].type == "imm" &&
               ins.operands[0].imm == 0x29;
      };
      if (ii.is_ret || ii.mnemonic == "int3" || ii.mnemonic == "ud2" || ii.mnemonic == "hlt" || is_fastfail(ii)) {
        break;
      }

      if (ii.is_branch) {
        if (ii.direct_target) {
          leaders.insert(*ii.direct_target);
          enqueue(*ii.direct_target);
        }
        if (ii.is_conditional) {
          leaders.insert(next_va);
          enqueue(next_va);
        }
        break;
      }

      // Fall through (including after direct/indirect calls)
      cur = next_va;
    }
  }

  // Phase 2: Partition decoded instructions into basic blocks in BFS order from entry_va
  // so max_blocks truncation always preserves entry_va and nearest reachable blocks.
  std::queue<VA> bfs_q;
  std::unordered_set<VA> bfs_seen;
  auto bfs_push = [&](VA v) {
    if (leaders.contains(v) && insn_map.contains(v) && bfs_seen.insert(v).second) {
      bfs_q.push(v);
    }
  };
  bfs_push(entry_va);

  size_t built = 0;
  bool dropped_blocks = false;
  while (!bfs_q.empty()) {
    if (built >= max_blocks) {
      dropped_blocks = true;
      break;
    }
    VA leader = bfs_q.front();
    bfs_q.pop();

    BasicBlock bb;
    bb.start_va = leader;

    VA cur = leader;
    while (true) {
      auto iit = insn_map.find(cur);
      if (iit == insn_map.end()) break;
      const InstructionInfo& ii = iit->second;
      bb.instructions.push_back(ii);
      VA next_va = cur + ii.length;
      bb.end_va = next_va;

      if (ii.is_ret) {
        if (auto ex = extra_edges.find(cur); ex != extra_edges.end() && !ex->second.empty()) {
          for (VA t : ex->second) {
            if (insn_map.contains(t)) bb.successors.push_back(t);
          }
        } else {
          bb.is_return_block = true;
        }
        break;
      }
      if (ii.mnemonic == "int3" || ii.mnemonic == "ud2" || ii.mnemonic == "hlt" ||
          (ii.mnemonic == "int" && !ii.operands.empty() && ii.operands[0].type == "imm" &&
           ii.operands[0].imm == 0x29)) {
        break;
      }
      if (ii.is_branch) {
        if (ii.direct_target && insn_map.contains(*ii.direct_target)) {
          bb.successors.push_back(*ii.direct_target);
        }
        if (ii.is_conditional && insn_map.contains(next_va)) {
          bb.successors.push_back(next_va);
        }
        if (ii.is_indirect) {
          if (auto ex = extra_edges.find(cur); ex != extra_edges.end() && !ex->second.empty()) {
            for (VA t : ex->second) {
              if (insn_map.contains(t)) bb.successors.push_back(t);
            }
          } else {
            bb.has_indirect_branch = true;
            cfg.unresolved_indirect_blocks.push_back(bb.start_va);
          }
        }
        break;
      }

      // If next_va is another leader, terminate block with fallthrough edge
      if (leaders.contains(next_va)) {
        if (insn_map.contains(next_va)) {
          bb.successors.push_back(next_va);
        }
        break;
      }
      cur = next_va;
    }

    if (!bb.instructions.empty()) {
      // Deduplicate successors while preserving order
      std::vector<VA> uniq;
      for (VA s : bb.successors) {
        if (std::find(uniq.begin(), uniq.end(), s) == uniq.end()) {
          uniq.push_back(s);
          bfs_push(s);
        }
      }
      bb.successors = std::move(uniq);
      cfg.blocks.emplace(bb.start_va, std::move(bb));
      ++built;
    }
  }

  // Prune any dangling successor VAs that were truncated by max_blocks
  for (auto& [va, bb] : cfg.blocks) {
    bb.successors.erase(
        std::remove_if(bb.successors.begin(), bb.successors.end(), [&](VA s) { return !cfg.blocks.contains(s); }),
        bb.successors.end());
  }

  if (out_decoded_insns) {
    *out_decoded_insns = insn_map.size();
  }
  cfg.reachable_leaders = static_cast<uint32_t>(leaders.size());
  cfg.budget_truncated = dropped_blocks || (insn_map.size() >= max_insns);
  cfg.truncated = cfg.budget_truncated || !cfg.unresolved_indirect_blocks.empty();
  return cfg;
}

}  // namespace

CFG Disassembler::build_cfg(const OverlayMap& mem, VA entry_va,
                            const std::unordered_map<VA, std::vector<VA>>& extra_edges, size_t max_blocks) const {
  constexpr size_t kMaxInsnsPerFunc = 32768;
  return build_cfg_impl(*this, mem, entry_va, extra_edges, max_blocks, kMaxInsnsPerFunc, nullptr);
}

std::vector<FunctionInfo> Disassembler::discover_functions(const PEImage& image, const OverlayMap& mem) const {
  std::map<VA, FunctionInfo> funcs;

  auto add_func = [&](VA va, const std::string& name, uint64_t size_hint, const std::string& source) {
    if (va == 0 || !image.is_executable(va)) return;
    auto it = funcs.find(va);
    if (it == funcs.end()) {
      funcs.emplace(va, FunctionInfo{va, name, size_hint, source});
    } else {
      // Prefer richer names (export / entry over synthetic names)
      auto is_named_source = [](const std::string& src) { return src == "export" || src == "entry"; };
      if (!is_named_source(it->second.source) && is_named_source(source)) {
        it->second.name = name;
        it->second.source = source;
      }
      if (it->second.size_hint == 0 && size_hint > 0) {
        it->second.size_hint = size_hint;
      }
    }
  };

  auto hex_name = [](VA va) {
    std::ostringstream oss;
    oss << "sub_" << std::hex << va;
    return oss.str();
  };

  // 1. Entry point
  if (image.entry_point() != 0) {
    add_func(image.entry_point(), "entry_point", 0, "entry");
  }

  // 2. Exports
  for (const auto& exp : image.exports()) {
    std::string nm = exp.name.empty() ? ("ord_" + std::to_string(exp.ordinal)) : exp.name;
    add_func(exp.va, nm, 0, "export");
  }

  // 3. Win64 .pdata exception table
  const auto& pdata_funcs = image.pdata_functions();
  for (const auto& pf : pdata_funcs) {
    add_func(pf.va, pf.name.empty() ? hex_name(pf.va) : pf.name, pf.size_hint, "pdata");
  }

  // 3b. When `.pdata` is absent (PE32 or stripped PE32+), scan reasonably sized executable
  // sections for common function prologues and valid `E8 rel32` direct call targets so
  // indirect-entry binaries still yield a useful function list without stalling on multi-MB
  // VM/protector sections.
  if (pdata_funcs.empty()) {
    constexpr uint64_t kMaxHeuristicSectionBytes = 2ULL * 1024ULL * 1024ULL;
    constexpr size_t kMaxHeuristicFuncs = 2048;
    auto is_boundary_byte = [](uint8_t b) {
      return b == 0xC3 || b == 0xCC || b == 0x90;  // ret / int3 / nop padding
    };
    for (const auto& sec : image.sections()) {
      if (funcs.size() >= kMaxHeuristicFuncs) break;
      if (!image.is_executable(sec.va) || sec.virtual_size == 0 || sec.virtual_size > kMaxHeuristicSectionBytes) {
        continue;
      }
      auto bytes = mem.read(sec.va, static_cast<size_t>(sec.virtual_size));
      if (!bytes || bytes->size() < 4) continue;
      const auto& b = *bytes;
      for (size_t i = 0; i + 4 <= b.size() && funcs.size() < kMaxHeuristicFuncs; ++i) {
        VA cur_va = sec.va + i;
        bool at_boundary = (i == 0) || is_boundary_byte(b[i - 1]) || ((cur_va & 0xF) == 0);
        if (at_boundary) {
          bool is_prologue = false;
          if (arch_ == Arch::X86) {
            // push ebp; mov ebp, esp  |  mov edi, edi; push ebp; mov ebp, esp
            if ((b[i] == 0x55 && (b[i + 1] == 0x8B && b[i + 2] == 0xEC)) ||
                (b[i] == 0x55 && (b[i + 1] == 0x89 && b[i + 2] == 0xE5)) ||
                (i + 5 <= b.size() && b[i] == 0x8B && b[i + 1] == 0xFF && b[i + 2] == 0x55 && b[i + 3] == 0x8B &&
                 b[i + 4] == 0xEC)) {
              is_prologue = true;
            }
          } else {
            // mov [rsp+..], rbx | sub rsp, imm8/imm32 | rex push reg
            if ((b[i] == 0x48 && b[i + 1] == 0x89 && b[i + 2] == 0x5C && b[i + 3] == 0x24) ||
                (b[i] == 0x48 && b[i + 1] == 0x83 && b[i + 2] == 0xEC) ||
                (b[i] == 0x48 && b[i + 1] == 0x81 && b[i + 2] == 0xEC) ||
                (b[i] == 0x40 && (b[i + 1] == 0x53 || b[i + 1] == 0x55 || b[i + 1] == 0x56 || b[i + 1] == 0x57))) {
              is_prologue = true;
            }
          }
          if (is_prologue) {
            auto ins = decode_one(mem, cur_va);
            if (ins && ins->length > 0) {
              add_func(cur_va, hex_name(cur_va), 0, "prologue");
            }
          }
        }
        // Heuristic `E8 rel32` target scan: only accept targets that land on a prologue or push/sub
        if (b[i] == 0xE8 && i + 5 <= b.size()) {
          int32_t rel = 0;
          std::memcpy(&rel, b.data() + i + 1, 4);
          VA tgt = static_cast<VA>(static_cast<int64_t>(cur_va + 5) + rel);
          if (image.is_executable(tgt) && !funcs.contains(tgt)) {
            auto tins = decode_one(mem, tgt);
            if (tins && tins->length > 0 &&
                (tins->mnemonic == "push" || tins->mnemonic == "sub" || tins->mnemonic == "mov" ||
                 tins->mnemonic == "jmp")) {
              // Confirm target is preceded by padding/ret/jmp or 16-byte aligned to filter data false positives
              bool tgt_aligned = ((tgt & 0xF) == 0);
              bool prev_pad = false;
              if (tgt > sec.va && tgt - sec.va <= b.size()) {
                uint8_t pb = b[tgt - sec.va - 1];
                prev_pad = is_boundary_byte(pb);
              }
              if (tgt_aligned || prev_pad) {
                add_func(tgt, hex_name(tgt), 0, "call_scan");
              }
            }
          }
        }
      }
    }
  }

  // 4. Direct call targets discovered by walking known functions.
  //    Seed entry point and exports first so high-VA entries are never starved by lower-VA .pdata/prologue tables.
  std::queue<VA> scan_queue;
  std::unordered_set<VA> scanned;
  for (const auto& [va, fi] : funcs) {
    if ((fi.source == "entry" || fi.source == "export") && scanned.insert(va).second) {
      scan_queue.push(va);
    }
  }
  for (const auto& [va, _] : funcs) {
    if (scanned.insert(va).second) {
      scan_queue.push(va);
    }
  }

  constexpr size_t kMaxAutoDiscover = 8192;
  constexpr size_t kMaxDiscoverCfgScans = 512;
  constexpr size_t kMaxDiscoverTotalInsns = 65536;
  constexpr size_t kMaxDiscoverFuncInsns = 2048;
  size_t cfg_scans = 0;
  size_t total_decoded_insns = 0;
  while (!scan_queue.empty() && funcs.size() < kMaxAutoDiscover && cfg_scans < kMaxDiscoverCfgScans &&
         total_decoded_insns < kMaxDiscoverTotalInsns) {
    VA fva = scan_queue.front();
    scan_queue.pop();
    ++cfg_scans;
    const size_t remaining_insns = kMaxDiscoverTotalInsns - total_decoded_insns;
    const size_t per_func_insns = std::min<size_t>(kMaxDiscoverFuncInsns, remaining_insns);
    size_t decoded_in_func = 0;
    CFG cfg = build_cfg_impl(*this, mem, fva, {}, /*max_blocks=*/512, per_func_insns, &decoded_in_func);
    total_decoded_insns += decoded_in_func;
    for (const auto& [_, bb] : cfg.blocks) {
      for (const auto& insn : bb.instructions) {
        if (insn.is_call && insn.direct_target && image.is_executable(*insn.direct_target)) {
          VA target = *insn.direct_target;
          add_func(target, hex_name(target), 0, "call");
          if (scanned.insert(target).second) {
            scan_queue.push(target);
          }
        }
      }
    }
  }

  std::vector<FunctionInfo> result;
  result.reserve(funcs.size());
  for (auto& [_, fi] : funcs) {
    result.push_back(std::move(fi));
  }
  return result;
}

TriageMetrics Disassembler::score_function(const CFG& cfg, const std::string& name) {
  TriageMetrics m;
  m.va = cfg.entry_va;
  m.name = name;
  m.block_count = static_cast<uint32_t>(cfg.blocks.size());

  uint32_t max_in_degree = 0;
  std::unordered_map<VA, uint32_t> in_degree;

  for (const auto& [_, bb] : cfg.blocks) {
    m.insn_count += static_cast<uint32_t>(bb.instructions.size());
    m.edge_count += static_cast<uint32_t>(bb.successors.size());
    if (bb.has_indirect_branch) {
      ++m.indirect_branch_count;
    }
    for (VA s : bb.successors) {
      uint32_t d = ++in_degree[s];
      if (d > max_in_degree) max_in_degree = d;
    }
    for (const auto& insn : bb.instructions) {
      if (insn.is_bitwise_or_arith) {
        ++m.bitwise_op_count;
      }
    }
  }

  // Cyclomatic complexity: E - N + 2 (clamped >= 1)
  int32_t cc = static_cast<int32_t>(m.edge_count) - static_cast<int32_t>(m.block_count) + 2;
  m.cyclomatic_complexity = static_cast<uint32_t>(std::max<int32_t>(1, cc));
  m.bitwise_ratio =
      m.insn_count > 0 ? static_cast<double>(m.bitwise_op_count) / static_cast<double>(m.insn_count) : 0.0;

  // Composite obfuscation heuristic:
  // - high cyclomatic complexity (CFF / bogus CF)
  // - high fan-in dispatcher node (CFF / VM dispatcher)
  // - indirect branches (VM dispatch / jump-table obfuscation)
  // - high bitwise/arith instruction ratio (MBA)
  double dispatcher_bonus = max_in_degree >= 5 ? static_cast<double>(max_in_degree) * 2.5 : 0.0;
  double mba_bonus = m.bitwise_ratio > 0.45 ? (m.bitwise_ratio - 0.45) * 40.0 : 0.0;
  m.obfuscation_score = static_cast<double>(m.cyclomatic_complexity) * 1.2 +
                        static_cast<double>(m.indirect_branch_count) * 15.0 + dispatcher_bonus + mba_bonus;
  return m;
}

std::vector<uint8_t> Disassembler::encode_jmp_rel32(VA from_va, VA to_va) const {
  int64_t rel = static_cast<int64_t>(to_va) - static_cast<int64_t>(from_va + 5);
  if (rel < INT32_MIN || rel > INT32_MAX) {
    throw std::runtime_error("Target VA out of rel32 jump range");
  }
  ZydisEncoderRequest req;
  std::memset(&req, 0, sizeof(req));
  req.mnemonic = ZYDIS_MNEMONIC_JMP;
  req.machine_mode = (arch_ == Arch::X86_64) ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
  req.branch_type = ZYDIS_BRANCH_TYPE_NEAR;
  req.branch_width = ZYDIS_BRANCH_WIDTH_32;
  req.operand_count = 1;
  req.operands[0].type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
  req.operands[0].imm.s = rel;

  uint8_t buf[16]{};
  ZyanUSize len = sizeof(buf);
  if (!ZYAN_SUCCESS(ZydisEncoderEncodeInstruction(&req, buf, &len))) {
    throw std::runtime_error("Zydis failed to encode JMP rel32");
  }
  return std::vector<uint8_t>(buf, buf + len);
}

namespace {

std::string format_one_instruction(const InstructionInfo& ii, bool show_bytes, const PEImage* image,
                                   const std::unordered_map<VA, std::string>& sym_map) {
  std::ostringstream oss;
  // Address column
  oss << "0x" << std::hex << std::setfill('0') << std::setw(16) << ii.va << ":  ";

  if (show_bytes) {
    std::ostringstream bytes_oss;
    for (size_t b = 0; b < ii.raw_bytes.size(); ++b) {
      if (b > 0) bytes_oss << " ";
      bytes_oss << std::hex << std::setfill('0') << std::setw(2) << static_cast<int>(ii.raw_bytes[b]);
    }
    std::string bstr = bytes_oss.str();
    if (bstr.size() < 26) {
      bstr.append(26 - bstr.size(), ' ');
    } else {
      bstr.resize(26);
    }
    oss << bstr << " ";
  }

  // Instruction text (pad or align nicely)
  oss << ii.text;

  // Annotations
  std::optional<VA> target_sym;
  if (ii.direct_target) {
    target_sym = *ii.direct_target;
  } else if (ii.mem_target) {
    target_sym = *ii.mem_target;
  }

  if (target_sym) {
    auto sit = sym_map.find(*target_sym);
    if (sit != sym_map.end()) {
      oss << "  ; -> " << sit->second;
    } else if (image) {
      // Check imports/exports/pdata explicitly
      // (already covered by sym_map if constructed correctly, but can fallback)
    }
  }

  return oss.str();
}

std::unordered_map<VA, std::string> build_symbol_map(const PEImage* image) {
  std::unordered_map<VA, std::string> map;
  if (!image) return map;

  for (const auto& imp : image->imports()) {
    std::string sym = imp.dll + "!" + imp.name;
    map[imp.iat_va] = sym;
  }
  for (const auto& exp : image->exports()) {
    if (!exp.name.empty()) {
      map[exp.va] = exp.name;
    }
  }
  for (const auto& pf : image->pdata_functions()) {
    if (!pf.name.empty()) {
      map[pf.va] = pf.name;
    }
  }
  return map;
}

}  // namespace

std::string Disassembler::format_disassembly(const OverlayMap& mem, VA va, size_t max_insns, bool show_bytes,
                                             const PEImage* image) const {
  auto insns = disassemble_range(mem, va, max_insns);
  auto sym_map = build_symbol_map(image);
  std::ostringstream oss;
  for (size_t i = 0; i < insns.size(); ++i) {
    if (i > 0) oss << "\n";
    oss << format_one_instruction(insns[i], show_bytes, image, sym_map);
  }
  return oss.str();
}

std::string Disassembler::format_cfg_disassembly(const OverlayMap& mem, const CFG& cfg, bool show_bytes,
                                                 const PEImage* image) const {
  auto sym_map = build_symbol_map(image);

  // Compute predecessor map for blocks
  std::unordered_map<VA, std::vector<VA>> preds;
  for (const auto& [bva, bb] : cfg.blocks) {
    for (VA succ : bb.successors) {
      preds[succ].push_back(bva);
    }
  }

  // Collect and sort block VAs
  std::vector<VA> block_vas;
  block_vas.reserve(cfg.blocks.size());
  for (const auto& [bva, _] : cfg.blocks) {
    block_vas.push_back(bva);
  }
  std::sort(block_vas.begin(), block_vas.end());

  std::ostringstream oss;
  bool first_block = true;
  for (VA bva : block_vas) {
    const auto& bb = cfg.blocks.at(bva);
    if (!first_block) {
      oss << "\n\n";
    }
    first_block = false;

    // Block header: ; === block 0x140001000 .. 0x140001015 (preds: 0x140000ff0 | succs: ...) ===
    oss << "; === block 0x" << std::hex << bb.start_va << " .. 0x" << bb.end_va;

    auto pit = preds.find(bva);
    if (pit != preds.end() && !pit->second.empty()) {
      oss << " (preds: ";
      for (size_t i = 0; i < pit->second.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "0x" << std::hex << pit->second[i];
      }
      oss << ")";
    }

    if (!bb.successors.empty()) {
      oss << (pit != preds.end() && !pit->second.empty() ? " | " : " (") << "succs: ";
      for (size_t i = 0; i < bb.successors.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "0x" << std::hex << bb.successors[i];
      }
      if (pit == preds.end() || pit->second.empty()) {
        oss << ")";
      } else {
        oss << ")";
      }
    } else {
      if (pit == preds.end() || pit->second.empty()) {
        oss << " (succs: none)";
      }
    }
    oss << " ===";

    for (const auto& insn : bb.instructions) {
      oss << "\n" << format_one_instruction(insn, show_bytes, image, sym_map);
    }
  }

  return oss.str();
}

}  // namespace karyo
