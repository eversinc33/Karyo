#pragma once

#include <karyo/types.hpp>
#include <karyo/value_graph.hpp>

#include <cstdint>
#include <iterator>
#include <map>
#include <utility>
#include <vector>

namespace karyo::concolic::block_eval_detail {

constexpr uint64_t kMaxStackBoundSpan = 0x4000ULL;

/// Attempts to bound a symbolic local-stack/arena store address (including `kSelect`, nested
/// `ADD`/`SUB`, constant masking-key cancellation, alignment `AND`, and small `OR`) to bounded
/// half-open `[lo, hi)` windows whose total span is at most `kMaxStackBoundSpan`.
bool try_bound_stack_store_ranges(const ValueGraph& g, ValueId addr_id, uint32_t store_size, ValueId stack_base_val,
                                  VA stack_base, VA stack_arena_end, unsigned ptr_bits,
                                  std::vector<std::pair<VA, VA>>& out_ranges);

inline uint64_t mask_bits(uint64_t v, unsigned bits) {
  if (bits == 0) return 0;
  return (bits >= 64) ? v : (v & ((uint64_t{1} << bits) - 1u));
}

template <typename V>
inline void erase_u64_pair_range(std::map<uint64_t, std::pair<uint32_t, V>>& m, uint64_t start, uint32_t sz) {
  if (m.empty() || sz == 0) return;
  const uint64_t end = (UINT64_MAX - start < sz) ? UINT64_MAX : (start + sz);
  auto it = m.lower_bound(start);
  if (it != m.begin()) {
    auto prev = std::prev(it);
    if (prev->first + prev->second.first > start) it = prev;
  }
  while (it != m.end() && it->first < end) {
    it = m.erase(it);
  }
}

}  // namespace karyo::concolic::block_eval_detail
