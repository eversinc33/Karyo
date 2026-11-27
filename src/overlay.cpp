#include <karyo/overlay.hpp>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace karyo {

void OverlayMap::add_region(VA va, std::vector<uint8_t> data, MemoryMutability mutability,
                            std::string label) {
  if (data.empty()) {
    return;
  }
  regions_.push_back(OverlayRegion{va, std::move(data), mutability, std::move(label)});
}

bool OverlayMap::mark_const_range(VA va, size_t size, std::string label) {
  auto bytes = read(va, size);
  if (!bytes) {
    return false;
  }
  add_region(va, std::move(*bytes), MemoryMutability::Constant, std::move(label));
  return true;
}

std::optional<uint8_t> OverlayMap::read_byte(VA va, MemoryMutability* out_mut) const {
  for (auto it = regions_.rbegin(); it != regions_.rend(); ++it) {
    if (va >= it->va && (va - it->va) < it->data.size()) {
      if (out_mut) {
        *out_mut = it->mutability;
      }
      return it->data[static_cast<size_t>(va - it->va)];
    }
  }
  return std::nullopt;
}

std::optional<std::vector<uint8_t>> OverlayMap::read(VA va, size_t size) const {
  std::vector<uint8_t> out(size);
  for (size_t i = 0; i < size; ++i) {
    auto b = read_byte(va + i);
    if (!b) {
      return std::nullopt;
    }
    out[i] = *b;
  }
  return out;
}

std::optional<uint64_t> OverlayMap::read_uint(VA va, size_t width) const {
  if (width != 1 && width != 2 && width != 4 && width != 8) {
    return std::nullopt;
  }
  auto bytes = read(va, width);
  if (!bytes) {
    return std::nullopt;
  }
  uint64_t val = 0;
  for (size_t i = 0; i < width; ++i) {
    val |= (static_cast<uint64_t>((*bytes)[i]) << (8 * i));
  }
  return val;
}

std::optional<uint64_t> OverlayMap::read_const_uint(VA va, size_t width) const {
  if (width != 1 && width != 2 && width != 4 && width != 8) {
    return std::nullopt;
  }
  uint64_t val = 0;
  for (size_t i = 0; i < width; ++i) {
    MemoryMutability mut = MemoryMutability::Mutable;
    auto b = read_byte(va + i, &mut);
    if (!b || mut != MemoryMutability::Constant) {
      return std::nullopt;
    }
    val |= (static_cast<uint64_t>(*b) << (8 * i));
  }
  return val;
}

bool OverlayMap::is_constant(VA va, size_t size) const {
  if (size == 0) {
    return false;
  }
  for (size_t i = 0; i < size; ++i) {
    MemoryMutability mut = MemoryMutability::Mutable;
    auto b = read_byte(va + i, &mut);
    if (!b || mut != MemoryMutability::Constant) {
      return false;
    }
  }
  return true;
}

bool OverlayMap::is_mapped(VA va, size_t size) const {
  for (size_t i = 0; i < size; ++i) {
    if (!read_byte(va + i).has_value()) {
      return false;
    }
  }
  return true;
}

std::vector<VA> OverlayMap::find_bytes(const std::vector<uint8_t>& pattern,
                                        std::optional<VA> start_va,
                                        std::optional<VA> end_va,
                                        size_t max_hits) const {
  std::vector<VA> hits;
  if (pattern.empty() || max_hits == 0 || regions_.empty()) {
    return hits;
  }

  // 1. Gather all mapped regions and sort/coalesce contiguous or overlapping intervals
  // Each region represents [r.va, r.va + r.data.size())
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

  // Sort by start VA
  std::sort(intervals.begin(), intervals.end(), [](const auto& a, const auto& b) {
    return a.start < b.start;
  });

  // Coalesce overlapping/adjacent intervals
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

    // Materialize flat bytes for fast scanning via std::search
    std::vector<uint8_t> buf;
    buf.resize(span_len);
    bool ok = true;
    for (size_t i = 0; i < span_len; ++i) {
      auto b = read_byte(scan_start + i);
      if (!b) {
        ok = false;
        break;
      }
      buf[i] = *b;
    }
    if (!ok) continue;

    auto it = buf.begin();
    while (hits.size() < max_hits) {
      it = std::search(it, buf.end(), pattern.begin(), pattern.end());
      if (it == buf.end()) break;
      size_t offset = static_cast<size_t>(std::distance(buf.begin(), it));
      VA hit_va = scan_start + offset;
      if (hit_va >= range_min && hit_va < range_max) {
        hits.push_back(hit_va);
      }
      ++it; // advance past this match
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
  if (pos + 8 > buf.size()) throw std::runtime_error("Truncated overlay blob");
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(buf[pos++]) << (8 * i);
  }
  return v;
}
uint32_t read_u32(const std::vector<uint8_t>& buf, size_t& pos) {
  if (pos + 4 > buf.size()) throw std::runtime_error("Truncated overlay blob");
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
    auto mut = static_cast<MemoryMutability>(blob[pos++]);
    uint32_t label_len = read_u32(blob, pos);
    if (pos + label_len > blob.size()) throw std::runtime_error("Truncated overlay label");
    std::string label(reinterpret_cast<const char*>(blob.data() + pos), label_len);
    pos += label_len;
    uint64_t data_len = read_u64(blob, pos);
    if (pos + data_len > blob.size()) throw std::runtime_error("Truncated overlay data");
    std::vector<uint8_t> data(blob.begin() + static_cast<std::ptrdiff_t>(pos),
                              blob.begin() + static_cast<std::ptrdiff_t>(pos + data_len));
    pos += static_cast<size_t>(data_len);
    map.add_region(va, std::move(data), mut, std::move(label));
  }
  return map;
}

}  // namespace karyo
