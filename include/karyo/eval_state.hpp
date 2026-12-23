#pragma once

#include <karyo/value_graph.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <vector>

namespace karyo {

struct EvalCell {
  /// Unset  = untouched (falls back to base image / overlay).
  /// Known  = concrete byte `byte`.
  /// Part   = byte `index` (0..63) of `value` in ValueGraph.
  /// Opaque = explicitly invalidated/clobbered (MUST NOT fall back to base image bytes).
  ///          `byte == 0` marks bulk-clobbered/invalidated cells (e.g. call out-param clobber
  ///          windows, unnarrowed whole-stack wipes, opaque instructions, entry caller stack);
  ///          `byte == 1` marks caller-written opaque cells (targeted scalar symbolic stores or
  ///          join merges widening a caller-written byte).
  enum Kind : uint8_t { Unset = 0, Known = 1, Part = 2, Opaque = 3 };

  ValueId value = 0;
  uint8_t index = 0;
  uint8_t byte = 0;
  uint8_t kind = Unset;

  static constexpr EvalCell bulk_opaque() { return EvalCell{0, 0, 0, Opaque}; }
  static constexpr EvalCell written_opaque() { return EvalCell{0, 0, 1, Opaque}; }
  constexpr bool is_caller_written() const { return kind == Known || kind == Part || (kind == Opaque && byte != 0); }

  bool operator==(const EvalCell&) const = default;
};

struct EvalChange {
  bool memory = false;
  uint64_t at = 0;
  EvalCell cell;
};

/// Byte-granular copy-on-write register & virtual-memory state over `ValueGraph`.
/// Stores registers in 64-byte CoW pages and target memory in 256-byte CoW pages so path
/// snapshots are O(1) and join merges skip identical pages in O(1).
class EvalState {
 public:
  static constexpr uint32_t kMaxValueBytes = 64;
  static constexpr size_t kRegPageBytes = 64;
  static constexpr size_t kMemPageBytes = 256;

  /// Callback invoked by `merge` for each contiguous differing byte run `[at, at + size)`.
  /// Returning `0` widens the run to `EvalCell::Opaque`; returning a non-zero `ValueId` writes it.
  using MergeFn = std::function<ValueId(bool memory, uint64_t at, uint32_t size)>;

  /// Optional cap on contiguous differing run length starting at `(memory, at)` (always clamped to `[1, max_len]`).
  /// Prevents merging across distinct register slots (e.g. x86-32 4-byte GPRs or 1-byte status flags).
  using RunLimitFn = std::function<uint32_t(bool memory, uint64_t at, uint32_t max_len)>;

  explicit EvalState(size_t reg_bytes = 0);

  void write_reg(const ValueGraph& g, uint32_t at, uint32_t size, ValueId value,
                 std::vector<EvalChange>* log = nullptr);
  void write_mem(const ValueGraph& g, uint64_t at, uint32_t size, ValueId value,
                 std::vector<EvalChange>* log = nullptr);

  /// Reassembles `[at, at + size)` from `Known`/`Part` cells; returns `std::nullopt` if any byte is `Unset`/`Opaque`.
  std::optional<ValueId> read_reg(ValueGraph& g, uint32_t at, uint32_t size) const;
  std::optional<ValueId> read_mem(ValueGraph& g, uint64_t at, uint32_t size) const;

  /// Arch-width-safe concrete readers (`1 <= size <= 8`); returns `std::nullopt` if any byte is not `Known`.
  std::optional<uint64_t> read_known_reg(uint32_t at, uint32_t size) const;
  std::optional<uint64_t> read_known_mem(uint64_t at, uint32_t size) const;

  EvalCell reg_cell(uint32_t at) const;
  EvalCell mem_cell(uint64_t at) const;
  size_t reg_bytes() const { return reg_bytes_; }

  /// Returns true iff the cell at `at` actually changed.
  bool set_reg_cell(uint32_t at, const EvalCell& cell, std::vector<EvalChange>* log = nullptr);
  bool set_mem_cell(uint64_t at, const EvalCell& cell, std::vector<EvalChange>* log = nullptr);

  /// Returns true iff any byte in `[at, at + size)` is non-`Unset`.
  bool has_written_mem(uint64_t at, uint32_t size) const;

  /// Returns true iff any byte in `[at, at + size)` is caller-written (`Known`, `Part`, or
  /// caller-written `Opaque` with `byte != 0`, excluding `Unset` and bulk-clobbered `Opaque`).
  bool has_defined_mem(uint64_t at, uint32_t size) const;

  /// Reassembles `size` cells (`1 <= size <= kMaxValueBytes`) into a `ValueId`, or `std::nullopt` on `Unset`/`Opaque`.
  static std::optional<ValueId> value_of(ValueGraph& g, const EvalCell* cells, uint32_t size);

  /// Resets `[lo, hi)` memory cells to `Unset` (erasing emptied pages).
  void forget_mem(uint64_t lo, uint64_t hi);

  /// Marks `[lo, hi)` memory cells as `Opaque` (reusing a shared static page for aligned 256-byte spans when
  /// `mark_unset == true && log == nullptr && !caller_written`). When `mark_unset == false`, only marks populated
  /// non-`Unset` cells. When `caller_written == true`, marks cells as caller-written `Opaque` (`byte == 1`);
  /// otherwise marks them as bulk-clobbered `Opaque` (`byte == 0`).
  void mark_mem_opaque(uint64_t lo, uint64_t hi, bool mark_unset = true, std::vector<EvalChange>* log = nullptr,
                       bool caller_written = false);

  /// Marks populated memory cells matching `pred(va)` as `Opaque` (preserves constant sections & arenas).
  void mark_mem_opaque_if(const std::function<bool(uint64_t)>& pred, std::vector<EvalChange>* log = nullptr);

  /// Replays a recorded change log onto this state.
  void apply(const std::vector<EvalChange>& changes);

  /// Joins `other` into `*this`, calling `differing(memory, at, size)` on every differing run (<= 8 bytes).
  /// Returns true iff `*this` changed.
  bool merge(const ValueGraph& g, const EvalState& other, const MergeFn& differing,
             const RunLimitFn& run_limit = nullptr);

  /// Visits every populated non-`Unset` memory cell `(va, cell)` in ascending VA order.
  void for_each_mem_cell(const std::function<void(uint64_t, const EvalCell&)>& fn) const;

  bool operator==(const EvalState& o) const;

 private:
  using RegPage = std::array<EvalCell, kRegPageBytes>;
  using MemPage = std::array<EvalCell, kMemPageBytes>;

  static const std::shared_ptr<const RegPage>& empty_reg_page();
  static const std::shared_ptr<const MemPage>& empty_mem_page();
  static const std::shared_ptr<const MemPage>& opaque_mem_page();

  RegPage& ensure_unique_reg_page(size_t page_idx);
  MemPage& ensure_unique_mem_page(uint64_t page_base);
  bool set_cells(const ValueGraph& g, bool memory, uint64_t at, uint32_t size, ValueId value,
                 std::vector<EvalChange>* log);

  size_t reg_bytes_ = 0;
  std::vector<std::shared_ptr<const RegPage>> regs_;
  std::map<uint64_t, std::shared_ptr<const MemPage>> mem_;
};

}  // namespace karyo
