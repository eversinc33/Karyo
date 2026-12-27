#include <karyo/overlay.hpp>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace karyo {

void OverlayMap::add_region(VA va, std::vector<uint8_t> data, MemoryMutability mutability, std::string label) {
  if (data.empty()) {
    return;
  }
  const size_t len = data.size();
  const VA s = va;
  const VA e_inc = (UINT64_MAX - va < len - 1) ? UINT64_MAX : (va + static_cast<VA>(len - 1));
  const size_t ridx = regions_.size();
  regions_.push_back(OverlayRegion{va, std::move(data), mutability, std::move(label)});

  // Update non-overlapping sorted interval index in O(log K + overlaps).
  auto it = spans_.upper_bound(s);
  if (it != spans_.begin()) {
    auto prev = std::prev(it);
    if (prev->second.end_inclusive >= s) {
      it = prev;
    }
  }
  std::vector<FlatSpan> remainders;
  while (it != spans_.end() && it->second.start <= e_inc) {
    FlatSpan cur = it->second;
    it = spans_.erase(it);
    if (cur.start < s) {
      remainders.push_back(FlatSpan{cur.start, s - 1, cur.region_idx, cur.region_off, cur.mutability});
    }
    if (cur.end_inclusive > e_inc) {
      size_t delta = static_cast<size_t>((e_inc - cur.start) + 1);
      remainders.push_back(
          FlatSpan{e_inc + 1, cur.end_inclusive, cur.region_idx, cur.region_off + delta, cur.mutability});
    }
  }
  for (const auto& rem : remainders) {
    spans_.emplace(rem.start, rem);
  }
  spans_.emplace(s, FlatSpan{s, e_inc, ridx, 0, mutability});
}

bool OverlayMap::mark_const_range(VA va, size_t size, std::string label) {
  if (size == 0) {
    return false;
  }
  auto bytes = read(va, size);
  if (!bytes) {
    return false;
  }
  add_region(va, std::move(*bytes), MemoryMutability::Constant, std::move(label));
  return true;
}

bool OverlayMap::mark_mutable_range(VA va, size_t size, std::string label) {
  if (size == 0) {
    return false;
  }
  auto bytes = read(va, size);
  if (!bytes) {
    return false;
  }
  add_region(va, std::move(*bytes), MemoryMutability::Mutable, std::move(label));
  return true;
}

bool OverlayMap::mark_volatile_range(VA va, size_t size, std::string label) {
  if (size == 0) {
    return false;
  }
  auto bytes = read(va, size);
  if (!bytes) {
    return false;
  }
  add_region(va, std::move(*bytes), MemoryMutability::Volatile, std::move(label));
  return true;
}

std::optional<uint8_t> OverlayMap::read_byte(VA va, MemoryMutability* out_mut) const {
  auto it = spans_.upper_bound(va);
  if (it == spans_.begin()) return std::nullopt;
  --it;
  const FlatSpan& sp = it->second;
  if (va >= sp.start && va <= sp.end_inclusive) {
    if (out_mut) {
      *out_mut = sp.mutability;
    }
    return regions_[sp.region_idx].data[sp.region_off + static_cast<size_t>(va - sp.start)];
  }
  return std::nullopt;
}

std::optional<std::vector<uint8_t>> OverlayMap::read(VA va, size_t size) const {
  std::vector<uint8_t> out(size);
  if (size == 0) return out;
  VA cur = va;
  size_t remaining = size;
  size_t dst_off = 0;

  auto it = spans_.upper_bound(cur);
  if (it == spans_.begin()) return std::nullopt;
  --it;

  while (remaining > 0) {
    if (it == spans_.end()) return std::nullopt;
    const FlatSpan& sp = it->second;
    if (cur < sp.start || cur > sp.end_inclusive) return std::nullopt;
    uint64_t avail_m1 = sp.end_inclusive - cur;
    size_t chunk = (remaining - 1 <= avail_m1) ? remaining : static_cast<size_t>(avail_m1 + 1);
    const auto& src = regions_[sp.region_idx].data;
    size_t src_off = sp.region_off + static_cast<size_t>(cur - sp.start);
    std::memcpy(out.data() + dst_off, src.data() + src_off, chunk);
    dst_off += chunk;
    remaining -= chunk;
    if (remaining > 0) {
      if (sp.end_inclusive == UINT64_MAX) return std::nullopt;
      cur = sp.end_inclusive + 1;
    }
    ++it;
  }
  return out;
}

std::optional<uint64_t> OverlayMap::read_uint_impl(VA va, size_t width, bool require_const) const {
  if (width != 1 && width != 2 && width != 4 && width != 8) {
    return std::nullopt;
  }
  auto it = spans_.upper_bound(va);
  if (it == spans_.begin()) return std::nullopt;
  --it;
  const FlatSpan& first = it->second;
  if (va < first.start || va > first.end_inclusive) return std::nullopt;
  if (require_const && first.mutability != MemoryMutability::Constant) return std::nullopt;

  if ((first.end_inclusive - va) >= width - 1) {
    const uint8_t* p =
        regions_[first.region_idx].data.data() + first.region_off + static_cast<size_t>(va - first.start);
    uint64_t val = 0;
    for (size_t i = 0; i < width; ++i) {
      val |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return val;
  }

  uint8_t buf[8];
  VA cur = va;
  size_t remaining = width;
  size_t dst_off = 0;
  while (remaining > 0) {
    if (it == spans_.end()) return std::nullopt;
    const FlatSpan& sp = it->second;
    if (cur < sp.start || cur > sp.end_inclusive) return std::nullopt;
    if (require_const && sp.mutability != MemoryMutability::Constant) return std::nullopt;
    const uint64_t avail_m1 = sp.end_inclusive - cur;
    const size_t chunk = (remaining - 1 <= avail_m1) ? remaining : static_cast<size_t>(avail_m1 + 1);
    const auto& src = regions_[sp.region_idx].data;
    const size_t src_off = sp.region_off + static_cast<size_t>(cur - sp.start);
    std::memcpy(buf + dst_off, src.data() + src_off, chunk);
    dst_off += chunk;
    remaining -= chunk;
    if (remaining > 0) {
      if (sp.end_inclusive == UINT64_MAX) return std::nullopt;
      cur = sp.end_inclusive + 1;
    }
    ++it;
  }
  uint64_t val = 0;
  for (size_t i = 0; i < width; ++i) {
    val |= static_cast<uint64_t>(buf[i]) << (8 * i);
  }
  return val;
}

std::optional<uint64_t> OverlayMap::read_uint(VA va, size_t width) const {
  return read_uint_impl(va, width, /*require_const=*/false);
}

std::optional<uint64_t> OverlayMap::read_const_uint(VA va, size_t width) const {
  return read_uint_impl(va, width, /*require_const=*/true);
}

std::optional<uint64_t> OverlayMap::read_const_uint_cached_slow(VA va, size_t width, ConstSpanCursor& cursor) const {
  auto it = spans_.upper_bound(va);
  if (it == spans_.begin()) return std::nullopt;
  --it;
  const FlatSpan& first = it->second;
  if (va < first.start || va > first.end_inclusive || first.mutability != MemoryMutability::Constant) {
    return std::nullopt;
  }
  if ((first.end_inclusive - va) >= width - 1) {
    const uint8_t* span_base = regions_[first.region_idx].data.data() + first.region_off;
    cursor.start = first.start;
    cursor.end_inclusive = first.end_inclusive;
    cursor.data = span_base;
    cursor.valid = true;
    const uint8_t* p = span_base + static_cast<size_t>(va - first.start);
    uint64_t val = 0;
    for (size_t i = 0; i < width; ++i) {
      val |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return val;
  }
  return read_uint_impl(va, width, /*require_const=*/true);
}

bool OverlayMap::has_any_constant_overlap(VA va, uint64_t bytes, Arch arch) const {
  if (bytes == 0) return false;
  auto check_range = [&](VA lo, VA hi_inclusive) -> bool {
    auto it = spans_.upper_bound(lo);
    if (it != spans_.begin()) {
      auto prev = std::prev(it);
      if (prev->second.end_inclusive >= lo) {
        it = prev;
      }
    }
    while (it != spans_.end() && it->second.start <= hi_inclusive) {
      if (it->second.mutability == MemoryMutability::Constant) {
        return true;
      }
      ++it;
    }
    return false;
  };

  if (arch == Arch::X86) {
    constexpr uint64_t kMask32 = (uint64_t{1} << 32) - 1;
    va &= kMask32;
    if (bytes >= (uint64_t{1} << 32)) {
      return check_range(0, kMask32);
    }
    const uint64_t end_excl = va + bytes;
    if (end_excl <= (uint64_t{1} << 32)) {
      return check_range(va, end_excl - 1);
    }
    return check_range(va, kMask32) || check_range(0, (end_excl - 1) & kMask32);
  }

  const VA end_inclusive = (bytes - 1 > UINT64_MAX - va) ? UINT64_MAX : (va + (bytes - 1));
  return check_range(va, end_inclusive);
}

bool OverlayMap::is_constant(VA va, size_t size) const {
  if (size == 0) {
    return false;
  }
  VA cur = va;
  size_t remaining = size;
  auto it = spans_.upper_bound(cur);
  if (it == spans_.begin()) return false;
  --it;
  while (remaining > 0) {
    if (it == spans_.end()) return false;
    const FlatSpan& sp = it->second;
    if (cur < sp.start || cur > sp.end_inclusive || sp.mutability != MemoryMutability::Constant) {
      return false;
    }
    uint64_t avail_m1 = sp.end_inclusive - cur;
    size_t chunk = (remaining - 1 <= avail_m1) ? remaining : static_cast<size_t>(avail_m1 + 1);
    remaining -= chunk;
    if (remaining > 0) {
      if (sp.end_inclusive == UINT64_MAX) return false;
      cur = sp.end_inclusive + 1;
    }
    ++it;
  }
  return true;
}

bool OverlayMap::is_mapped(VA va, size_t size) const {
  if (size == 0) return true;
  VA cur = va;
  size_t remaining = size;
  auto it = spans_.upper_bound(cur);
  if (it == spans_.begin()) return false;
  --it;
  while (remaining > 0) {
    if (it == spans_.end()) return false;
    const FlatSpan& sp = it->second;
    if (cur < sp.start || cur > sp.end_inclusive) return false;
    uint64_t avail_m1 = sp.end_inclusive - cur;
    size_t chunk = (remaining - 1 <= avail_m1) ? remaining : static_cast<size_t>(avail_m1 + 1);
    remaining -= chunk;
    if (remaining > 0) {
      if (sp.end_inclusive == UINT64_MAX) return false;
      cur = sp.end_inclusive + 1;
    }
    ++it;
  }
  return true;
}

std::vector<VA> OverlayMap::find_bytes(const std::vector<uint8_t>& pattern, std::optional<VA> start_va,
                                       std::optional<VA> end_va, size_t max_hits) const {
  std::vector<VA> hits;
  if (pattern.empty() || max_hits == 0 || regions_.empty()) {
    return hits;
  }

  // Gather all mapped regions and sort/coalesce contiguous or overlapping intervals
  struct Interval {
    VA start;
    VA end;
  };
  std::vector<Interval> intervals;
  intervals.reserve(regions_.size());
  for (const auto& r : regions_) {
    if (r.data.empty()) continue;
    VA s = r.va;
    VA e = r.va + static_cast<VA>(r.data.size());
    intervals.push_back({s, e});
  }
  if (intervals.empty()) return hits;

  std::sort(intervals.begin(), intervals.end(), [](const auto& a, const auto& b) { return a.start < b.start; });

  std::vector<Interval> coalesced;
  coalesced.push_back(intervals[0]);
  for (size_t i = 1; i < intervals.size(); ++i) {
    auto& last = coalesced.back();
    if (intervals[i].start <= last.end) {
      last.end = std::max(last.end, intervals[i].end);
    } else {
      coalesced.push_back(intervals[i]);
    }
  }

  VA range_min = start_va.value_or(0);
  VA range_max = end_va.value_or(UINT64_MAX);

  for (const auto& iv : coalesced) {
    if (hits.size() >= max_hits) break;
    VA scan_start = std::max(iv.start, range_min);
    VA scan_end = std::min(iv.end, range_max);
    if (scan_start >= scan_end) continue;
    size_t span_len = static_cast<size_t>(scan_end - scan_start);
    if (span_len < pattern.size()) continue;

    // Optimized flat buffer materialization by painting regions in layer order
    std::vector<uint8_t> buf(span_len, 0);
    for (const auto& r : regions_) {
      if (r.data.empty()) continue;
      VA r_start = r.va;
      VA r_end = r.va + static_cast<VA>(r.data.size());
      VA inter_start = std::max(scan_start, r_start);
      VA inter_end = std::min(scan_end, r_end);
      if (inter_start < inter_end) {
        size_t copy_len = static_cast<size_t>(inter_end - inter_start);
        size_t src_offset = static_cast<size_t>(inter_start - r_start);
        size_t dest_offset = static_cast<size_t>(inter_start - scan_start);
        std::memcpy(buf.data() + dest_offset, r.data.data() + src_offset, copy_len);
      }
    }

    auto it = buf.begin();
    while (hits.size() < max_hits) {
      it = std::search(it, buf.end(), pattern.begin(), pattern.end());
      if (it == buf.end()) break;
      size_t offset = static_cast<size_t>(std::distance(buf.begin(), it));
      VA hit_va = scan_start + offset;
      if (hit_va >= range_min && hit_va < range_max) {
        hits.push_back(hit_va);
      }
      ++it;
    }
  }

  return hits;
}

std::vector<VA> OverlayMap::find_pattern(const std::string& pattern, std::optional<VA> start_va,
                                         std::optional<VA> end_va, size_t max_hits) const {
  std::vector<VA> hits;
  if (pattern.empty() || max_hits == 0 || regions_.empty()) {
    return hits;
  }

  // Pre-process pattern tokens: handle single standalone '?' token before stripping spaces
  // Tokenize by whitespace or parse token by token
  std::vector<std::string> raw_tokens;
  {
    std::string cur_tok;
    for (char c : pattern) {
      if (std::isspace(static_cast<unsigned char>(c))) {
        if (!cur_tok.empty()) {
          raw_tokens.push_back(cur_tok);
          cur_tok.clear();
        }
      } else {
        cur_tok.push_back(c);
      }
    }
    if (!cur_tok.empty()) {
      raw_tokens.push_back(cur_tok);
    }
  }

  std::string clean;
  for (const auto& tok : raw_tokens) {
    if (tok == "?") {
      clean.append("??");
    } else {
      clean.append(tok);
    }
  }

  if (clean.empty() || clean.size() % 2 != 0) {
    throw std::invalid_argument("Invalid or uneven hex byte pattern string");
  }

  size_t pat_len = clean.size() / 2;
  std::vector<uint8_t> vals(pat_len, 0);
  std::vector<uint8_t> masks(pat_len, 0);

  auto parse_nibble = [](char c, uint8_t& val_bits, uint8_t& mask_bits) {
    if (c == '?' || c == '*') {
      val_bits = 0;
      mask_bits = 0;
    } else if (c >= '0' && c <= '9') {
      val_bits = static_cast<uint8_t>(c - '0');
      mask_bits = 0xF;
    } else if (c >= 'a' && c <= 'f') {
      val_bits = static_cast<uint8_t>(10 + (c - 'a'));
      mask_bits = 0xF;
    } else if (c >= 'A' && c <= 'F') {
      val_bits = static_cast<uint8_t>(10 + (c - 'A'));
      mask_bits = 0xF;
    } else {
      throw std::invalid_argument(std::string("Invalid hex character in pattern: ") + c);
    }
  };

  for (size_t i = 0; i < pat_len; ++i) {
    uint8_t hi_val = 0, hi_mask = 0;
    uint8_t lo_val = 0, lo_mask = 0;
    parse_nibble(clean[i * 2], hi_val, hi_mask);
    parse_nibble(clean[i * 2 + 1], lo_val, lo_mask);

    vals[i] = static_cast<uint8_t>((hi_val << 4) | lo_val);
    masks[i] = static_cast<uint8_t>((hi_mask << 4) | lo_mask);
  }

  // Gather and coalesce intervals
  struct Interval {
    VA start;
    VA end;
  };
  std::vector<Interval> intervals;
  intervals.reserve(regions_.size());
  for (const auto& r : regions_) {
    if (r.data.empty()) continue;
    intervals.push_back({r.va, r.va + static_cast<VA>(r.data.size())});
  }
  if (intervals.empty()) return hits;

  std::sort(intervals.begin(), intervals.end(), [](const auto& a, const auto& b) { return a.start < b.start; });

  std::vector<Interval> coalesced;
  coalesced.push_back(intervals[0]);
  for (size_t i = 1; i < intervals.size(); ++i) {
    auto& last = coalesced.back();
    if (intervals[i].start <= last.end) {
      last.end = std::max(last.end, intervals[i].end);
    } else {
      coalesced.push_back(intervals[i]);
    }
  }

  VA range_min = start_va.value_or(0);
  VA range_max = end_va.value_or(UINT64_MAX);

  // Find anchor byte (mask == 0xFF) for memchr acceleration
  int anchor_idx = -1;
  for (size_t j = 0; j < masks.size(); ++j) {
    if (masks[j] == 0xFF) {
      anchor_idx = static_cast<int>(j);
      break;
    }
  }

  for (const auto& iv : coalesced) {
    if (hits.size() >= max_hits) break;
    VA scan_start = std::max(iv.start, range_min);
    VA scan_end = std::min(iv.end, range_max);
    if (scan_start >= scan_end) continue;
    size_t span_len = static_cast<size_t>(scan_end - scan_start);
    if (span_len < pat_len) continue;

    // Materialize flat buffer via layered regions memcpy
    std::vector<uint8_t> buf(span_len, 0);
    for (const auto& r : regions_) {
      if (r.data.empty()) continue;
      VA r_start = r.va;
      VA r_end = r.va + static_cast<VA>(r.data.size());
      VA inter_start = std::max(scan_start, r_start);
      VA inter_end = std::min(scan_end, r_end);
      if (inter_start < inter_end) {
        size_t copy_len = static_cast<size_t>(inter_end - inter_start);
        size_t src_offset = static_cast<size_t>(inter_start - r_start);
        size_t dest_offset = static_cast<size_t>(inter_start - scan_start);
        std::memcpy(buf.data() + dest_offset, r.data.data() + src_offset, copy_len);
      }
    }

    size_t search_limit = span_len - pat_len + 1;
    size_t i = 0;
    while (i < search_limit && hits.size() < max_hits) {
      if (anchor_idx >= 0) {
        size_t target_offset = i + static_cast<size_t>(anchor_idx);
        if (target_offset >= span_len) break;
        uint8_t anchor_val = vals[static_cast<size_t>(anchor_idx)];
        size_t remain = span_len - target_offset;
        const void* found = std::memchr(buf.data() + target_offset, anchor_val, remain);
        if (!found) break;
        size_t found_target_offset = static_cast<size_t>(reinterpret_cast<const uint8_t*>(found) - buf.data());
        i = found_target_offset - static_cast<size_t>(anchor_idx);
        if (i >= search_limit) break;
      }

      // Verify match across all pattern bytes
      bool matched = true;
      for (size_t j = 0; j < pat_len; ++j) {
        if ((buf[i + j] & masks[j]) != vals[j]) {
          matched = false;
          break;
        }
      }

      if (matched) {
        VA hit_va = scan_start + i;
        if (hit_va >= range_min && hit_va < range_max) {
          hits.push_back(hit_va);
        }
        ++i;  // advance by 1 or pat_len; advancing by 1 allows overlapping matches
      } else {
        ++i;
      }
    }
  }

  return hits;
}

OverlayMap OverlayMap::clone() const {
  return *this;
}

namespace {
void append_u64(std::vector<uint8_t>& buf, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
  }
}
void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
  for (int i = 0; i < 4; ++i) {
    buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
  }
}
uint64_t read_u64(const std::vector<uint8_t>& buf, size_t& pos) {
  if (pos > buf.size() || buf.size() - pos < 8) throw std::runtime_error("Truncated overlay blob");
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(buf[pos++]) << (8 * i);
  }
  return v;
}
uint32_t read_u32(const std::vector<uint8_t>& buf, size_t& pos) {
  if (pos > buf.size() || buf.size() - pos < 4) throw std::runtime_error("Truncated overlay blob");
  uint32_t v = 0;
  for (int i = 0; i < 4; ++i) {
    v |= static_cast<uint32_t>(buf[pos++]) << (8 * i);
  }
  return v;
}
}  // namespace

std::vector<uint8_t> OverlayMap::serialize() const {
  std::vector<uint8_t> out;
  // Magic: "KROV" + version 1
  out.insert(out.end(), {'K', 'R', 'O', 'V'});
  append_u32(out, 1);
  append_u32(out, static_cast<uint32_t>(regions_.size()));
  for (const auto& r : regions_) {
    append_u64(out, r.va);
    out.push_back(static_cast<uint8_t>(r.mutability));
    append_u32(out, static_cast<uint32_t>(r.label.size()));
    out.insert(out.end(), r.label.begin(), r.label.end());
    append_u64(out, r.data.size());
    out.insert(out.end(), r.data.begin(), r.data.end());
  }
  return out;
}

OverlayMap OverlayMap::deserialize(const std::vector<uint8_t>& blob) {
  if (blob.size() < 12 || std::memcmp(blob.data(), "KROV", 4) != 0) {
    throw std::runtime_error("Invalid OverlayMap blob magic");
  }
  size_t pos = 4;
  uint32_t version = read_u32(blob, pos);
  if (version != 1) {
    throw std::runtime_error("Unsupported OverlayMap blob version");
  }
  uint32_t count = read_u32(blob, pos);
  OverlayMap map;
  for (uint32_t i = 0; i < count; ++i) {
    VA va = read_u64(blob, pos);
    if (pos >= blob.size()) throw std::runtime_error("Truncated overlay blob");
    uint8_t mut_raw = blob[pos++];
    if (mut_raw > static_cast<uint8_t>(MemoryMutability::Volatile)) {
      throw std::runtime_error("Invalid OverlayMap mutability value");
    }
    auto mut = static_cast<MemoryMutability>(mut_raw);
    uint32_t label_len = read_u32(blob, pos);
    if (static_cast<size_t>(label_len) > blob.size() - pos) {
      throw std::runtime_error("Truncated overlay label");
    }
    std::string label(reinterpret_cast<const char*>(blob.data() + pos), label_len);
    pos += label_len;
    uint64_t data_len = read_u64(blob, pos);
    if (data_len > static_cast<uint64_t>(blob.size() - pos)) {
      throw std::runtime_error("Truncated overlay data");
    }
    std::vector<uint8_t> data(blob.begin() + static_cast<std::ptrdiff_t>(pos),
                              blob.begin() + static_cast<std::ptrdiff_t>(pos + static_cast<size_t>(data_len)));
    pos += static_cast<size_t>(data_len);
    map.add_region(va, std::move(data), mut, std::move(label));
  }
  return map;
}

}  // namespace karyo
