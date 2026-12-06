#pragma once

#include <karyo/overlay.hpp>
#include <karyo/types.hpp>

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace karyo {

enum class VarnodeSpace : uint8_t {
  Const = 0,
  Register = 1,
  Unique = 2,
  Ram = 3,
  Other = 4,
};

struct PCodeVarnode {
  VarnodeSpace space = VarnodeSpace::Const;
  uint64_t offset = 0;
  uint32_t size = 0;  // in bytes
  std::string reg_name;

  bool operator==(const PCodeVarnode& o) const { return space == o.space && offset == o.offset && size == o.size; }
};

struct PCodeOp {
  uint32_t opcode = 0;  // matches ghidra::OpCode
  std::optional<PCodeVarnode> output;
  std::vector<PCodeVarnode> inputs;
};

struct PCodeInsn {
  VA va = 0;
  uint32_t length = 0;
  std::vector<PCodeOp> ops;
};

struct PCodeBlock {
  VA start_va = 0;
  std::vector<PCodeInsn> insns;
};

/// Standalone Ghidra SLEIGH (libsla) x86 / x86-64 P-Code translation engine.
class SleighEngine {
 public:
  explicit SleighEngine(Arch arch, const std::string& spec_dir = KARYO_SLEIGH_SPEC_DIR);
  ~SleighEngine();

  SleighEngine(const SleighEngine&) = delete;
  SleighEngine& operator=(const SleighEngine&) = delete;

  Arch arch() const { return arch_; }

  PCodeInsn lift_insn(const OverlayMap& mem, VA va);
  PCodeBlock lift_block(const OverlayMap& mem, const BasicBlock& bb);

  std::string register_name(uint64_t offset, uint32_t size) const;
  std::optional<PCodeVarnode> register_varnode(const std::string& name) const;
  std::string userop_name(uint32_t index) const;
  static const char* opcode_name(uint32_t opcode);

 private:
  Arch arch_;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  mutable std::mutex mutex_;
};

}  // namespace karyo
