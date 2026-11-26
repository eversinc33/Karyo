#include <karyo/overlay.hpp>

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
