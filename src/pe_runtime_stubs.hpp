#pragma once

#include <karyo/types.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace karyo::pe_stubs {

struct RuntimeStubOffsets {
  size_t chkstk = 0;
  size_t intr_noop = 0;
  size_t fastfail = 0;
  size_t swi = 0;
  size_t call_indirect = 0;
  size_t memcpy_fn = 0;
  size_t memset_fn = 0;
  bool has_divmod = false;
  size_t umodti3 = 0;
  size_t udivti3 = 0;
  size_t modti3 = 0;
  size_t divti3 = 0;
  size_t aulldiv = 0;
  size_t aullrem = 0;
  size_t alldiv = 0;
  size_t allrem = 0;
  size_t udivmod64 = 0;
};

/// Appends architecture-specific runtime helper stubs to `buf` and returns their offsets.
RuntimeStubOffsets emit_runtime_stubs(std::vector<uint8_t>& buf, Arch arch, bool emit_divmod);

}  // namespace karyo::pe_stubs
