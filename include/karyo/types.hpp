#pragma once

#include <array>
#include <compare>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace karyo {

using VA = uint64_t;

enum class Arch : uint8_t {
  X86 = 0,
  X86_64 = 1,
};

/// Calling convention for lifted functions and external calls.
enum class CallingConv : uint8_t {
  Auto = 0,
  Cdecl = 1,
  StdCall = 2,
  ThisCall = 3,
  FastCall = 4,
  VectorCall = 5,
};

/// Value class for a parameter or return value in a Windows x86/x86-64 ABI signature.
enum class AbiValKind : uint8_t {
  Gpr = 0,     // i64 on x64, i32 on x86
  Gpr64 = 1,   // i64 (EDX:EAX) return on x86-32 only
  F32 = 2,     // float (low 32 bits of XMM; 4-byte stack slot)
  F64 = 3,     // double (low 64 bits of XMM; 8-byte stack slot)
  Vec128 = 4,  // <2 x i64> (full 128-bit XMM; 16-byte 16B-aligned stack slot on x86 non-vectorcall)
  Void = 5,    // void (valid for return only)
};

/// Declarative ABI signature for an entry function (static or concolic lifter).
struct FuncAbiSpec {
  CallingConv calling_conv = CallingConv::Auto;
  std::vector<AbiValKind> params;
  std::optional<AbiValKind> ret;

  bool operator==(const FuncAbiSpec&) const = default;

  bool is_custom() const { return calling_conv != CallingConv::Auto || !params.empty() || ret.has_value(); }
};

inline const char* arch_name(Arch a) {
  return a == Arch::X86_64 ? "x86_64" : "x86";
}

inline constexpr unsigned kTargetAS = 1;  // Target PE virtual memory (RAM / overlays)
inline constexpr unsigned kX64GsAS = 256;
inline constexpr unsigned kX86FsAS = 257;

inline uint32_t arch_ptr_size(Arch a) {
  return a == Arch::X86_64 ? 8 : 4;
}

enum class MemPerm : uint8_t {
  None = 0,
  Read = 1 << 0,
  Write = 1 << 1,
  Exec = 1 << 2,
};

inline MemPerm operator|(MemPerm a, MemPerm b) {
  return static_cast<MemPerm>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}

inline bool has_perm(MemPerm p, MemPerm flag) {
  return (static_cast<uint8_t>(p) & static_cast<uint8_t>(flag)) != 0;
}

enum class MemoryMutability : uint8_t {
  Constant = 0,
  Mutable = 1,
  Volatile = 2,
};

struct SectionInfo {
  std::string name;
  VA va = 0;
  uint64_t virtual_size = 0;
  uint64_t raw_size = 0;
  MemPerm perm = MemPerm::None;
};

struct ImportInfo {
  std::string dll;
  std::string name;
  uint16_t ordinal = 0;
  VA iat_va = 0;
};

struct ExportInfo {
  std::string name;
  uint32_t ordinal = 0;
  VA va = 0;
};

struct FunctionInfo {
  VA va = 0;
  std::string name;
  uint64_t size_hint = 0;
  std::string source;  // "entry", "export", "pdata", "call", "user"
};

struct InstructionInfo;
class PEImage;

struct OperandInfo {
  std::string type;        // "reg", "mem", "imm", "ptr"
  uint16_t size_bits = 0;  // operand bit width (e.g. 8, 16, 32, 64, 128)
  std::string access;      // "read", "write", "readwrite", ""
  std::string reg;         // lowercase register name when type == "reg"
  std::string segment;     // lowercase segment name when type == "mem" (e.g. "gs", "fs", "ds", "ss")
  std::string base_reg;    // lowercase base register when type == "mem" ("" if none)
  std::string index_reg;   // lowercase index register when type == "mem" ("" if none)
  uint8_t scale = 0;       // scale factor when type == "mem"
  int64_t disp = 0;        // signed displacement when type == "mem"
  uint64_t imm = 0;        // unsigned immediate value when type == "imm" (or resolved target)
  int64_t signed_imm = 0;  // signed immediate value when type == "imm"
  bool is_signed = false;
};

struct InstructionInfo {
  VA va = 0;
  uint8_t length = 0;
  std::vector<uint8_t> raw_bytes;
  std::string mnemonic;
  std::string text;
  bool is_branch = false;
  bool is_conditional = false;
  bool is_call = false;
  bool is_ret = false;
  bool is_indirect = false;
  bool is_bitwise_or_arith = false;
  std::optional<VA> direct_target;
  std::optional<VA> mem_target;
  std::vector<OperandInfo> operands;
};

struct PDataEntry {
  VA start_va = 0;
  VA end_va = 0;
  VA unwind_va = 0;
};

struct BasicBlock {
  VA start_va = 0;
  VA end_va = 0;  // exclusive
  std::vector<InstructionInfo> instructions;
  std::vector<VA> successors;
  bool has_indirect_branch = false;
  bool is_return_block = false;
};

struct CFG {
  VA entry_va = 0;
  std::map<VA, BasicBlock> blocks;
  std::vector<VA> unresolved_indirect_blocks;
  bool truncated = false;
  bool budget_truncated = false;
  uint32_t reachable_leaders = 0;
};

struct TriageMetrics {
  VA va = 0;
  std::string name;
  uint32_t block_count = 0;
  uint32_t insn_count = 0;
  uint32_t edge_count = 0;
  uint32_t cyclomatic_complexity = 1;
  uint32_t indirect_branch_count = 0;
  uint32_t bitwise_op_count = 0;
  double bitwise_ratio = 0.0;
  double obfuscation_score = 0.0;
};

struct IATImportBinding {
  std::string dll;
  std::string name;
  VA iat_va = 0;
  VA synth_va = 0;
  uint32_t stdcall_bytes = 0;
  bool is_fastcall = false;
};

struct LiftOptions {
  bool eliminate_dead_flags = true;
  bool promote_registers = true;
  bool fold_overlay_constants = true;
  bool model_stack_probes = true;
  bool raw_state_abi = false;
  bool emit_indirect_fallback_intrinsic = false;
  std::string opt_pipeline = "mem2reg,instcombine,dce";
  /// Explicit call targets modeled as register-preserving no-ops (e.g. custom `__chkstk` helpers).
  std::vector<VA> noop_vas;
  /// Synthetic import VA (`0x7DF00000 + idx*16`) -> import metadata & 32-bit stdcall cleanup bytes.
  std::unordered_map<VA, IATImportBinding> synth_imports;
  /// IAT slot VA (`image_base + iat_rva`) -> import metadata.
  std::unordered_map<VA, IATImportBinding> iat_imports;
  /// Authoritative PE image bounds `[image_base, image_end)` for COFF VA symbolization (0 = unset).
  VA image_base = 0;
  VA image_end = 0;
  /// Optional non-owning PE image pointer for `.reloc`-backed image-address provenance.
  const PEImage* reloc_image = nullptr;
  /// When `raw_state_abi` is true, accept caller stack buffer as a second pointer argument
  /// `ptr %karyo_stack` instead of allocating an uninitialized local 64 KB stack alloca.
  bool raw_state_stack_param = false;
  /// Optional declarative entry-function ABI (calling convention, parameter & return classes).
  FuncAbiSpec abi;
};

struct IRMetrics {
  uint32_t block_count = 0;
  uint32_t insn_count = 0;
  uint32_t alloca_count = 0;
  uint32_t load_count = 0;
  uint32_t store_count = 0;
  uint32_t intrinsic_count = 0;
  uint32_t indirect_br_count = 0;
};

struct ExperimentCommit {
  std::string id;
  std::string parent_id;
  std::string branch;
  std::string message;
  int64_t timestamp = 0;
  std::string metrics_json;
};

struct ExperimentDiff {
  std::string from_commit;
  std::string to_commit;
  VA function_va = 0;
  int32_t blocks_delta = 0;
  int32_t insns_delta = 0;
  int32_t indirect_br_delta = 0;
  double insns_ratio = 1.0;
};

/// Key for concrete `cpuid` overrides: `(leaf, subleaf)`.
/// When `subleaf` is `std::nullopt`, the entry matches any `ECX` value for `leaf`
/// (exact `(leaf, ecx)` matches take precedence over wildcard `(leaf, std::nullopt)`).
struct CpuidKey {
  uint32_t leaf = 0;
  std::optional<uint32_t> subleaf;

  auto operator<=>(const CpuidKey&) const = default;
};

using CpuidMap = std::map<CpuidKey, std::array<uint32_t, 4>>;

/// Looks up a concrete `cpuid` override for `(leaf, subleaf)`.
/// Exact `(leaf, subleaf)` match takes precedence when `subleaf` is known; otherwise falls back to
/// wildcard `(leaf, std::nullopt)`. Fails closed (`std::nullopt`) if `subleaf` is unknown and
/// `leaf` has any subleaf-specific entry.
inline std::optional<std::array<uint32_t, 4>> lookup_cpuid(const CpuidMap& overrides, uint32_t leaf,
                                                           std::optional<uint32_t> subleaf) {
  if (overrides.empty()) return std::nullopt;
  if (subleaf) {
    if (auto it = overrides.find(CpuidKey{leaf, *subleaf}); it != overrides.end()) {
      return it->second;
    }
  } else {
    auto it = overrides.lower_bound(CpuidKey{leaf, 0u});
    if (it != overrides.end() && it->first.leaf == leaf && it->first.subleaf.has_value()) {
      return std::nullopt;
    }
  }
  if (auto it = overrides.find(CpuidKey{leaf, std::nullopt}); it != overrides.end()) {
    return it->second;
  }
  return std::nullopt;
}

}  // namespace karyo
