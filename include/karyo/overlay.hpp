#pragma once

#include <karyo/types.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace karyo {

struct OverlayRegion {
  VA va = 0;
  std::vector<uint8_t> data;
  MemoryMutability mutability = MemoryMutability::Mutable;
  std::string label;
};

/// Layered virtual memory map.
/// Later layers override earlier layers at byte granularity.
class OverlayMap {
 public:
  OverlayMap() = default;

  void add_region(VA va, std::vector<uint8_t> data, MemoryMutability mutability = MemoryMutability::Constant,
                  std::string label = "");

  /// Marks an existing readable VA range as Constant (copies current bytes into a top layer).
  /// Returns false if any byte in the range is unmapped.
  bool mark_const_range(VA va, size_t size, std::string label = "const_mark");

  /// Marks an existing readable VA range as Mutable (copies current bytes into a top layer).
  bool mark_mutable_range(VA va, size_t size, std::string label = "mutable_mark");

  /// Marks an existing readable VA range as Volatile (copies current bytes into a top layer so
  /// concrete emulators still read initial bytes while static/concolic folders treat it as unknown).
  bool mark_volatile_range(VA va, size_t size, std::string label = "volatile_mark");

  /// Reads a single byte and optionally reports its mutability.
  std::optional<uint8_t> read_byte(VA va, MemoryMutability* out_mut = nullptr) const;

  /// Reads `size` contiguous bytes if fully mapped.
  std::optional<std::vector<uint8_t>> read(VA va, size_t size) const;

  /// Reads a little-endian unsigned integer (1, 2, 4, or 8 bytes).
  std::optional<uint64_t> read_uint(VA va, size_t width) const;

  /// Reads a little-endian unsigned integer ONLY if every byte in [va, va+width) is Constant.
  std::optional<uint64_t> read_const_uint(VA va, size_t width) const;

  /// Cursor caching the most recent single-span Constant region for repeated `read_const_uint_cached`
  /// lookups. Valid only while the `OverlayMap` is not modified.
  struct ConstSpanCursor {
    VA start = 0;
    VA end_inclusive = 0;
    const uint8_t* data = nullptr;
    bool valid = false;
  };

  /// Reads a little-endian unsigned integer (1, 2, 4, or 8 bytes) ONLY if every byte in [va, va+width)
  /// is Constant, using `cursor` to avoid repeated interval-map lookups inside the same Constant span.
  inline std::optional<uint64_t> read_const_uint_cached(VA va, size_t width, ConstSpanCursor& cursor) const {
    if (width != 1 && width != 2 && width != 4 && width != 8) {
      return std::nullopt;
    }
    if (cursor.valid && va >= cursor.start && va <= cursor.end_inclusive && (cursor.end_inclusive - va) >= width - 1) {
      const uint8_t* p = cursor.data + static_cast<size_t>(va - cursor.start);
      uint64_t val = 0;
      for (size_t i = 0; i < width; ++i) {
        val |= static_cast<uint64_t>(p[i]) << (8 * i);
      }
      return val;
    }
    return read_const_uint_cached_slow(va, width, cursor);
  }

  /// True iff `[va, va+bytes)` (with 32-bit wraparound when `arch == Arch::X86`) intersects any
  /// Constant span in this overlay.
  bool has_any_constant_overlap(VA va, uint64_t bytes, Arch arch) const;

  /// True iff every byte in [va, va+size) is mapped and marked Constant.
  bool is_constant(VA va, size_t size) const;

  /// True iff every byte in [va, va+size) is mapped.
  bool is_mapped(VA va, size_t size = 1) const;

  /// Scans mapped memory (optionally restricted to `[start_va, end_va)`) for exact occurrences of
  /// `pattern`, returning up to `max_hits` matching virtual addresses in ascending order.
  std::vector<VA> find_bytes(const std::vector<uint8_t>& pattern, std::optional<VA> start_va = std::nullopt,
                             std::optional<VA> end_va = std::nullopt, size_t max_hits = 4096) const;

  /// Scans mapped memory (optionally restricted to `[start_va, end_va)`) for an IDA/YARA-style
  /// hex byte pattern with `?` / `??` wildcards (e.g. `"48 8B C1 4C 8D 15 ?? ?? ?? ?? 49 83 F8 0F"`,
  /// `"F0 0F B1"`, `"4? 89"`), returning up to `max_hits` matching VAs in ascending order.
  /// Throws `std::invalid_argument` on invalid hex characters.
  std::vector<VA> find_pattern(const std::string& pattern, std::optional<VA> start_va = std::nullopt,
                               std::optional<VA> end_va = std::nullopt, size_t max_hits = 4096) const;

  OverlayMap clone() const;
  const std::vector<OverlayRegion>& regions() const { return regions_; }
  size_t layer_count() const { return regions_.size(); }

  /// Binary serialization for content-addressed workspace storage.
  std::vector<uint8_t> serialize() const;
  static OverlayMap deserialize(const std::vector<uint8_t>& blob);

 private:
  struct FlatSpan {
    VA start = 0;
    VA end_inclusive = 0;
    size_t region_idx = 0;
    size_t region_off = 0;
    MemoryMutability mutability = MemoryMutability::Mutable;
  };

  std::optional<uint64_t> read_uint_impl(VA va, size_t width, bool require_const) const;
  std::optional<uint64_t> read_const_uint_cached_slow(VA va, size_t width, ConstSpanCursor& cursor) const;

  std::vector<OverlayRegion> regions_;
  std::map<VA, FlatSpan> spans_;
};

}  // namespace karyo
