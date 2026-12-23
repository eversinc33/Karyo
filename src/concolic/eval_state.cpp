#include <karyo/eval_state.hpp>

#include <opcodes.hh>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace karyo {

namespace {

inline bool page_is_all_unset(const std::array<EvalCell, EvalState::kMemPageBytes>& page) {
  for (const EvalCell& c : page) {
    if (c.kind != EvalCell::Unset) return false;
  }
  return true;
}

}  // namespace

const std::shared_ptr<const EvalState::RegPage>& EvalState::empty_reg_page() {
  static const auto kPage = std::make_shared<const RegPage>(RegPage{});
  return kPage;
}

const std::shared_ptr<const EvalState::MemPage>& EvalState::empty_mem_page() {
  static const auto kPage = std::make_shared<const MemPage>(MemPage{});
  return kPage;
}

const std::shared_ptr<const EvalState::MemPage>& EvalState::opaque_mem_page() {
  static const auto kPage = []() {
    auto p = std::make_shared<MemPage>();
    for (EvalCell& c : *p) {
      c = EvalCell::bulk_opaque();
    }
    return std::shared_ptr<const MemPage>(std::move(p));
  }();
  return kPage;
}

EvalState::EvalState(size_t reg_bytes) : reg_bytes_(reg_bytes) {
  const size_t n_pages = (reg_bytes + kRegPageBytes - 1) / kRegPageBytes;
  regs_.assign(n_pages, empty_reg_page());
}

EvalState::RegPage& EvalState::ensure_unique_reg_page(size_t page_idx) {
  if (regs_[page_idx].use_count() > 1) {
    regs_[page_idx] = std::make_shared<const RegPage>(*regs_[page_idx]);
  }
  return *std::const_pointer_cast<RegPage>(regs_[page_idx]);
}

EvalState::MemPage& EvalState::ensure_unique_mem_page(uint64_t page_base) {
  auto [it, inserted] = mem_.try_emplace(page_base, empty_mem_page());
  if (inserted || it->second.use_count() > 1) {
    it->second = std::make_shared<const MemPage>(*it->second);
  }
  return *std::const_pointer_cast<MemPage>(it->second);
}

EvalCell EvalState::reg_cell(uint32_t at) const {
  if (at >= reg_bytes_) return EvalCell{};
  return (*regs_[at / kRegPageBytes])[at % kRegPageBytes];
}

EvalCell EvalState::mem_cell(uint64_t at) const {
  const uint64_t base = at & ~static_cast<uint64_t>(kMemPageBytes - 1);
  auto it = mem_.find(base);
  if (it == mem_.end()) return EvalCell{};
  return (*it->second)[static_cast<size_t>(at - base)];
}

bool EvalState::set_reg_cell(uint32_t at, const EvalCell& cell, std::vector<EvalChange>* log) {
  if (at >= reg_bytes_) return false;
  const size_t pi = at / kRegPageBytes;
  const size_t off = at % kRegPageBytes;
  if ((*regs_[pi])[off] == cell) return false;
  ensure_unique_reg_page(pi)[off] = cell;
  if (log) log->push_back({false, at, cell});
  return true;
}

bool EvalState::set_mem_cell(uint64_t at, const EvalCell& cell, std::vector<EvalChange>* log) {
  const uint64_t base = at & ~static_cast<uint64_t>(kMemPageBytes - 1);
  const size_t off = static_cast<size_t>(at - base);
  auto it = mem_.find(base);
  if (it == mem_.end()) {
    if (cell.kind == EvalCell::Unset) return false;
    ensure_unique_mem_page(base)[off] = cell;
    if (log) log->push_back({true, at, cell});
    return true;
  }
  if ((*it->second)[off] == cell) return false;
  MemPage& p = ensure_unique_mem_page(base);
  p[off] = cell;
  if (cell.kind == EvalCell::Unset && page_is_all_unset(p)) {
    mem_.erase(base);
  }
  if (log) log->push_back({true, at, cell});
  return true;
}

bool EvalState::set_cells(const ValueGraph& g, bool memory, uint64_t at, uint32_t size, ValueId value,
                          std::vector<EvalChange>* log) {
  if (size == 0 || size > kMaxValueBytes) {
    throw std::invalid_argument("EvalState::write requires size in [1, 64]");
  }
  if (memory) {
    if (UINT64_MAX - at < size - 1) return false;
  } else {
    if (at >= reg_bytes_) return false;
  }
  bool changed = false;
  uint8_t cbytes[16];
  if (value != 0 && size <= 16 && g.extract_constant_bytes(value, cbytes, size)) {
    for (uint32_t i = 0; i < size; ++i) {
      const EvalCell c{0, 0, cbytes[i], EvalCell::Known};
      if (memory) {
        changed |= set_mem_cell(at + i, c, log);
      } else {
        const uint64_t pos = at + i;
        if (pos >= reg_bytes_) break;
        changed |= set_reg_cell(static_cast<uint32_t>(pos), c, log);
      }
    }
    return changed;
  }
  for (uint32_t i = 0; i < size; ++i) {
    const EvalCell c =
        (value == 0) ? EvalCell::bulk_opaque() : EvalCell{value, static_cast<uint8_t>(i), 0, EvalCell::Part};
    if (memory) {
      changed |= set_mem_cell(at + i, c, log);
    } else {
      const uint64_t pos = at + i;
      if (pos >= reg_bytes_) break;
      changed |= set_reg_cell(static_cast<uint32_t>(pos), c, log);
    }
  }
  return changed;
}

void EvalState::write_reg(const ValueGraph& g, uint32_t at, uint32_t size, ValueId value,
                          std::vector<EvalChange>* log) {
  set_cells(g, /*memory=*/false, at, size, value, log);
}

void EvalState::write_mem(const ValueGraph& g, uint64_t at, uint32_t size, ValueId value,
                          std::vector<EvalChange>* log) {
  set_cells(g, /*memory=*/true, at, size, value, log);
}

std::optional<ValueId> EvalState::value_of(ValueGraph& g, const EvalCell* cells, uint32_t size) {
  if (!cells || size == 0 || size > kMaxValueBytes) return std::nullopt;
  for (uint32_t i = 0; i < size; ++i) {
    if (cells[i].kind == EvalCell::Unset || cells[i].kind == EvalCell::Opaque) {
      return std::nullopt;
    }
  }

  // Fast path 1: all bytes concrete (`Known`) and fits in <= 128 bits.
  bool all_known = true;
  for (uint32_t i = 0; i < size; ++i) {
    if (cells[i].kind != EvalCell::Known) {
      all_known = false;
      break;
    }
  }
  if (all_known && size <= 8) {
    uint64_t v = 0;
    for (uint32_t i = 0; i < size; ++i) {
      v |= static_cast<uint64_t>(cells[i].byte) << (i * 8u);
    }
    return g.constant(v, size * 8u);
  }
  if (all_known && size <= 16) {
    uint8_t buf[16] = {};
    for (uint32_t i = 0; i < size; ++i)
      buf[i] = cells[i].byte;
    uint64_t lo = 0, hi = 0;
    std::memcpy(&lo, buf, 8);
    std::memcpy(&hi, buf + 8, 8);
    return g.wide_constant({hi, lo}, size * 8u);
  }

  // Fast path 2: single exact `Part` run `[0 .. size)` matching `value`'s width.
  if (cells[0].kind == EvalCell::Part && cells[0].index == 0) {
    const ValueId base = cells[0].value;
    bool whole = true;
    for (uint32_t i = 1; i < size; ++i) {
      if (cells[i].kind != EvalCell::Part || cells[i].value != base || cells[i].index != i) {
        whole = false;
        break;
      }
    }
    if (whole) {
      const unsigned bv = g.bits(base);
      if (bv == size * 8u) return base;
      if (bv > size * 8u) {
        return g.op(static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), base, 0, size * 8u, 0);
      }
      if (size == 1 && bv < 8u) {
        return g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT), base, 0, 8u);
      }
    }
  }

  // General path: stitch maximal contiguous `Known` or `Part` runs via `SUBPIECE` + `PIECE`.
  ValueId acc = 0;
  uint32_t acc_bytes = 0;
  uint32_t pos = 0;
  while (pos < size) {
    ValueId piece = 0;
    uint32_t run = 0;
    if (cells[pos].kind == EvalCell::Known) {
      uint64_t v = 0;
      while (pos + run < size && run < 8 && cells[pos + run].kind == EvalCell::Known) {
        v |= static_cast<uint64_t>(cells[pos + run].byte) << (run * 8u);
        ++run;
      }
      piece = g.constant(v, run * 8u);
    } else {
      const ValueId base = cells[pos].value;
      const uint8_t start_idx = cells[pos].index;
      run = 1;
      while (pos + run < size && cells[pos + run].kind == EvalCell::Part && cells[pos + run].value == base &&
             cells[pos + run].index == start_idx + run) {
        ++run;
      }
      const unsigned run_bits = run * 8u;
      if (start_idx == 0 && g.bits(base) == run_bits) {
        piece = base;
      } else if (start_idx == 0 && g.bits(base) < run_bits) {
        piece = g.op(static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT), base, 0, run_bits);
      } else {
        piece = g.op(static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), base, 0, run_bits, start_idx);
      }
    }

    if (acc == 0) {
      acc = piece;
      acc_bytes = run;
    } else {
      acc = g.op(static_cast<uint32_t>(ghidra::CPUI_PIECE), piece, acc, (acc_bytes + run) * 8u, acc_bytes);
      acc_bytes += run;
    }
    pos += run;
  }
  return acc;
}

std::optional<ValueId> EvalState::read_reg(ValueGraph& g, uint32_t at, uint32_t size) const {
  if (size == 0 || size > kMaxValueBytes || static_cast<uint64_t>(at) + size > reg_bytes_) {
    return std::nullopt;
  }
  EvalCell buf[kMaxValueBytes];
  for (uint32_t i = 0; i < size; ++i) {
    buf[i] = reg_cell(at + i);
  }
  return value_of(g, buf, size);
}

std::optional<ValueId> EvalState::read_mem(ValueGraph& g, uint64_t at, uint32_t size) const {
  if (size == 0 || size > kMaxValueBytes) return std::nullopt;
  if (UINT64_MAX - at < size - 1) return std::nullopt;
  EvalCell buf[kMaxValueBytes];
  for (uint32_t i = 0; i < size; ++i) {
    buf[i] = mem_cell(at + i);
  }
  return value_of(g, buf, size);
}

std::optional<uint64_t> EvalState::read_known_reg(uint32_t at, uint32_t size) const {
  if (size == 0 || size > 8 || static_cast<uint64_t>(at) + size > reg_bytes_) return std::nullopt;
  uint64_t v = 0;
  for (uint32_t i = 0; i < size; ++i) {
    const EvalCell c = reg_cell(at + i);
    if (c.kind != EvalCell::Known) return std::nullopt;
    v |= static_cast<uint64_t>(c.byte) << (i * 8u);
  }
  return v;
}

std::optional<uint64_t> EvalState::read_known_mem(uint64_t at, uint32_t size) const {
  if (size == 0 || size > 8 || UINT64_MAX - at < size - 1) return std::nullopt;
  uint64_t v = 0;
  for (uint32_t i = 0; i < size; ++i) {
    const EvalCell c = mem_cell(at + i);
    if (c.kind != EvalCell::Known) return std::nullopt;
    v |= static_cast<uint64_t>(c.byte) << (i * 8u);
  }
  return v;
}

bool EvalState::has_written_mem(uint64_t at, uint32_t size) const {
  if (size == 0 || UINT64_MAX - at < size - 1) return false;
  for (uint32_t i = 0; i < size; ++i) {
    if (mem_cell(at + i).kind != EvalCell::Unset) return true;
  }
  return false;
}

bool EvalState::has_defined_mem(uint64_t at, uint32_t size) const {
  if (size == 0 || UINT64_MAX - at < size - 1) return false;
  for (uint32_t i = 0; i < size; ++i) {
    if (mem_cell(at + i).is_caller_written()) return true;
  }
  return false;
}

void EvalState::forget_mem(uint64_t lo, uint64_t hi) {
  if (lo >= hi || mem_.empty()) return;
  const uint64_t first_base = lo & ~static_cast<uint64_t>(kMemPageBytes - 1);
  auto it = mem_.lower_bound(first_base);
  while (it != mem_.end()) {
    const uint64_t base = it->first;
    if (base >= hi) break;
    const bool full_page_fits = (UINT64_MAX - base >= kMemPageBytes);
    const uint64_t page_end = full_page_fits ? (base + kMemPageBytes) : UINT64_MAX;
    const uint64_t start = std::max(lo, base);
    const uint64_t end = std::min(hi, page_end);
    if (full_page_fits && start == base && end == page_end) {
      it = mem_.erase(it);
      continue;
    }
    if (it->second.use_count() > 1) {
      it->second = std::make_shared<const MemPage>(*it->second);
    }
    MemPage& p = *std::const_pointer_cast<MemPage>(it->second);
    for (uint64_t a = start; a < end; ++a) {
      p[static_cast<size_t>(a - base)] = EvalCell{};
    }
    if (page_is_all_unset(p)) {
      it = mem_.erase(it);
    } else {
      ++it;
    }
  }
}

void EvalState::mark_mem_opaque(uint64_t lo, uint64_t hi, bool mark_unset, std::vector<EvalChange>* log,
                                bool caller_written) {
  if (lo >= hi) return;
  const EvalCell opq = caller_written ? EvalCell::written_opaque() : EvalCell::bulk_opaque();

  if (!mark_unset) {
    if (mem_.empty()) return;
    const uint64_t first_base = lo & ~static_cast<uint64_t>(kMemPageBytes - 1);
    for (auto it = mem_.lower_bound(first_base); it != mem_.end() && it->first < hi; ++it) {
      const uint64_t base = it->first;
      const uint64_t page_end = (UINT64_MAX - base < kMemPageBytes) ? UINT64_MAX : (base + kMemPageBytes);
      const uint64_t start = std::max(lo, base);
      const uint64_t end = std::min(hi, page_end);
      bool any = false;
      for (uint64_t a = start; a < end; ++a) {
        const EvalCell& c = (*it->second)[static_cast<size_t>(a - base)];
        if (c.kind != EvalCell::Unset && c != opq) {
          any = true;
          break;
        }
      }
      if (!any) continue;
      if (it->second.use_count() > 1) {
        it->second = std::make_shared<const MemPage>(*it->second);
      }
      MemPage& p = *std::const_pointer_cast<MemPage>(it->second);
      for (uint64_t a = start; a < end; ++a) {
        EvalCell& c = p[static_cast<size_t>(a - base)];
        if (c.kind != EvalCell::Unset && c != opq) {
          c = opq;
          if (log) log->push_back({true, a, opq});
        }
      }
    }
    return;
  }

  uint64_t cur = lo;
  while (cur < hi) {
    const uint64_t base = cur & ~static_cast<uint64_t>(kMemPageBytes - 1);
    const bool full_page_fits = (UINT64_MAX - base >= kMemPageBytes);
    const uint64_t page_end = full_page_fits ? (base + kMemPageBytes) : UINT64_MAX;
    const uint64_t end = std::min(hi, page_end);
    if (full_page_fits && cur == base && end == page_end && !log && !caller_written) {
      mem_[base] = opaque_mem_page();
    } else {
      for (uint64_t a = cur; a < end; ++a) {
        set_mem_cell(a, opq, log);
      }
    }
    if (end == UINT64_MAX) break;
    cur = end;
  }
}

void EvalState::mark_mem_opaque_if(const std::function<bool(uint64_t)>& pred, std::vector<EvalChange>* log) {
  if (!pred || mem_.empty()) return;
  const EvalCell opq = EvalCell::bulk_opaque();
  for (auto& [base, page_ptr] : mem_) {
    if (page_ptr == opaque_mem_page()) continue;
    bool any = false;
    for (size_t off = 0; off < kMemPageBytes; ++off) {
      const EvalCell& c = (*page_ptr)[off];
      if (c.kind != EvalCell::Unset && c != opq && pred(base + off)) {
        any = true;
        break;
      }
    }
    if (!any) continue;
    if (page_ptr.use_count() > 1) {
      page_ptr = std::make_shared<const MemPage>(*page_ptr);
    }
    MemPage& p = *std::const_pointer_cast<MemPage>(page_ptr);
    for (size_t off = 0; off < kMemPageBytes; ++off) {
      EvalCell& c = p[off];
      if (c.kind != EvalCell::Unset && c != opq && pred(base + off)) {
        c = opq;
        if (log) log->push_back({true, base + off, opq});
      }
    }
  }
}

void EvalState::apply(const std::vector<EvalChange>& changes) {
  for (const EvalChange& ch : changes) {
    if (ch.memory) {
      set_mem_cell(ch.at, ch.cell, nullptr);
    } else {
      set_reg_cell(static_cast<uint32_t>(ch.at), ch.cell, nullptr);
    }
  }
}

bool EvalState::merge(const ValueGraph& g, const EvalState& other, const MergeFn& differing,
                      const RunLimitFn& run_limit) {
  bool changed = false;
  const EvalCell opq = EvalCell::bulk_opaque();

  auto append_run = [](std::vector<std::pair<uint64_t, uint64_t>>& runs, uint64_t start, uint64_t len) {
    if (len == 0) return;
    if (!runs.empty() && runs.back().second <= start && start - runs.back().second == runs.back().first) {
      runs.back().second += len;
    } else {
      runs.emplace_back(start, len);
    }
  };

  auto flush_run = [&](bool memory, uint64_t start, uint64_t len) {
    while (len > 0) {
      uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(len, 8u));
      if (run_limit) {
        chunk = std::clamp<uint32_t>(run_limit(memory, start, chunk), 1u, chunk);
      }
      const ValueId merged = differing ? differing(memory, start, chunk) : 0;
      if (merged == 0) {
        for (uint32_t i = 0; i < chunk; ++i) {
          if (memory) {
            const bool cw = mem_cell(start + i).is_caller_written() || other.mem_cell(start + i).is_caller_written();
            changed |= set_mem_cell(start + i, cw ? EvalCell::written_opaque() : EvalCell::bulk_opaque(), nullptr);
          } else {
            changed |= set_reg_cell(static_cast<uint32_t>(start + i), opq, nullptr);
          }
        }
      } else {
        changed |= set_cells(g, memory, start, chunk, merged, nullptr);
      }
      start += chunk;
      len -= chunk;
    }
  };

  // 1. Scan registers page-by-page (skipping shared identical pages in O(1)), coalescing runs
  // across 64-byte page boundaries before mutating `*this`.
  // Lattice TOP semantics: `Opaque ⊔ anything == Opaque` (idempotent, never re-submitted to `differing`).
  std::vector<std::pair<uint64_t, uint64_t>> reg_opaque_runs;
  std::vector<std::pair<uint64_t, uint64_t>> reg_diff_runs;
  for (size_t pi = 0; pi < regs_.size(); ++pi) {
    const auto& b_ptr = (pi < other.regs_.size()) ? other.regs_[pi] : empty_reg_page();
    if (regs_[pi] == b_ptr) continue;
    const RegPage& a = *regs_[pi];
    const RegPage& b = *b_ptr;
    const size_t page_start = pi * kRegPageBytes;
    const size_t page_lim = std::min(kRegPageBytes, reg_bytes_ - page_start);
    const size_t other_lim =
        (page_start < other.reg_bytes_) ? std::min(kRegPageBytes, other.reg_bytes_ - page_start) : 0;
    const EvalCell unset_cell{};
    size_t i = 0;
    while (i < page_lim) {
      const EvalCell& bc = (i < other_lim) ? b[i] : unset_cell;
      if (a[i] == bc || a[i].kind == EvalCell::Opaque) {
        ++i;
        continue;
      }
      if (bc.kind == EvalCell::Opaque) {
        const size_t run_start = i;
        while (i < page_lim) {
          const EvalCell& bc2 = (i < other_lim) ? b[i] : unset_cell;
          if (a[i].kind == EvalCell::Opaque || bc2.kind != EvalCell::Opaque) break;
          ++i;
        }
        append_run(reg_opaque_runs, page_start + run_start, i - run_start);
        continue;
      }
      const size_t run_start = i;
      while (i < page_lim) {
        const EvalCell& bc2 = (i < other_lim) ? b[i] : unset_cell;
        if (a[i] == bc2 || a[i].kind == EvalCell::Opaque || bc2.kind == EvalCell::Opaque) break;
        ++i;
      }
      append_run(reg_diff_runs, page_start + run_start, i - run_start);
    }
  }
  for (const auto& [start, len] : reg_opaque_runs) {
    for (uint64_t off = 0; off < len; ++off) {
      changed |= set_reg_cell(static_cast<uint32_t>(start + off), opq, nullptr);
    }
  }
  for (const auto& [start, len] : reg_diff_runs) {
    flush_run(/*memory=*/false, start, len);
  }

  // 2. Scan memory pages (ordered merge join over `mem_` and `other.mem_`), coalescing runs
  // across 256-byte page boundaries before mutating `*this`.
  // Monotone commutative memory lattice: `Unset < BulkOpaque < WrittenOpaque`, and
  // `(Known | Part) ⊔ BulkOpaque == WrittenOpaque` (lattice TOP).
  auto it_a = mem_.begin();
  auto it_b = other.mem_.begin();
  std::vector<uint64_t> mem_share_opaque_pages;
  std::vector<std::pair<uint64_t, uint64_t>> mem_bulk_opaque_runs;
  std::vector<std::pair<uint64_t, uint64_t>> mem_written_opaque_runs;
  std::vector<std::pair<uint64_t, uint64_t>> mem_diff_runs;
  while (it_a != mem_.end() || it_b != other.mem_.end()) {
    uint64_t base = 0;
    const MemPage* pa = empty_mem_page().get();
    const MemPage* pb = empty_mem_page().get();
    if (it_a != mem_.end() && (it_b == other.mem_.end() || it_a->first < it_b->first)) {
      base = it_a->first;
      pa = it_a->second.get();
      ++it_a;
    } else if (it_b != other.mem_.end() && (it_a == mem_.end() || it_b->first < it_a->first)) {
      base = it_b->first;
      pb = it_b->second.get();
      ++it_b;
    } else {
      base = it_a->first;
      if (it_a->second == it_b->second) {
        ++it_a;
        ++it_b;
        continue;
      }
      pa = it_a->second.get();
      pb = it_b->second.get();
      ++it_a;
      ++it_b;
    }

    if (pa == opaque_mem_page().get() && pb == empty_mem_page().get()) continue;
    if (pa == empty_mem_page().get() && pb == opaque_mem_page().get()) {
      mem_share_opaque_pages.push_back(base);
      continue;
    }

    size_t i = 0;
    while (i < kMemPageBytes) {
      const EvalCell& ca = (*pa)[i];
      const EvalCell& cb = (*pb)[i];
      if (ca == cb) {
        ++i;
        continue;
      }
      if (ca.kind == EvalCell::Opaque || cb.kind == EvalCell::Opaque) {
        const EvalCell target =
            (ca.is_caller_written() || cb.is_caller_written()) ? EvalCell::written_opaque() : EvalCell::bulk_opaque();
        if (ca == target) {
          ++i;
          continue;
        }
        const size_t run_start = i;
        while (i < kMemPageBytes) {
          const EvalCell& ca2 = (*pa)[i];
          const EvalCell& cb2 = (*pb)[i];
          if (ca2 == cb2 || (ca2.kind != EvalCell::Opaque && cb2.kind != EvalCell::Opaque)) break;
          const EvalCell target2 = (ca2.is_caller_written() || cb2.is_caller_written()) ? EvalCell::written_opaque()
                                                                                        : EvalCell::bulk_opaque();
          if (target2 != target || ca2 == target2) break;
          ++i;
        }
        append_run(target.byte != 0 ? mem_written_opaque_runs : mem_bulk_opaque_runs, base + run_start, i - run_start);
        continue;
      }
      const size_t run_start = i;
      while (i < kMemPageBytes && !((*pa)[i] == (*pb)[i]) && (*pa)[i].kind != EvalCell::Opaque &&
             (*pb)[i].kind != EvalCell::Opaque) {
        ++i;
      }
      append_run(mem_diff_runs, base + run_start, i - run_start);
    }
  }

  for (uint64_t base : mem_share_opaque_pages) {
    mem_[base] = opaque_mem_page();
    changed = true;
  }
  for (const auto& [start, len] : mem_bulk_opaque_runs) {
    for (uint64_t off = 0; off < len; ++off) {
      changed |= set_mem_cell(start + off, EvalCell::bulk_opaque(), nullptr);
    }
  }
  for (const auto& [start, len] : mem_written_opaque_runs) {
    for (uint64_t off = 0; off < len; ++off) {
      changed |= set_mem_cell(start + off, EvalCell::written_opaque(), nullptr);
    }
  }
  for (const auto& [start, len] : mem_diff_runs) {
    flush_run(/*memory=*/true, start, len);
  }
  return changed;
}

void EvalState::for_each_mem_cell(const std::function<void(uint64_t, const EvalCell&)>& fn) const {
  if (!fn) return;
  for (const auto& [base, page_ptr] : mem_) {
    const MemPage& p = *page_ptr;
    for (size_t off = 0; off < kMemPageBytes; ++off) {
      if (p[off].kind != EvalCell::Unset) {
        fn(base + off, p[off]);
      }
    }
  }
}

bool EvalState::operator==(const EvalState& o) const {
  if (reg_bytes_ != o.reg_bytes_ || regs_.size() != o.regs_.size()) return false;
  for (size_t pi = 0; pi < regs_.size(); ++pi) {
    if (regs_[pi] == o.regs_[pi]) continue;
    const size_t page_start = pi * kRegPageBytes;
    const size_t lim = std::min(kRegPageBytes, reg_bytes_ - page_start);
    for (size_t i = 0; i < lim; ++i) {
      if (!((*regs_[pi])[i] == (*o.regs_[pi])[i])) return false;
    }
  }
  if (mem_.size() != o.mem_.size()) return false;
  auto it_a = mem_.begin();
  auto it_b = o.mem_.begin();
  while (it_a != mem_.end()) {
    if (it_a->first != it_b->first) return false;
    if (it_a->second != it_b->second && *it_a->second != *it_b->second) return false;
    ++it_a;
    ++it_b;
  }
  return true;
}

}  // namespace karyo
