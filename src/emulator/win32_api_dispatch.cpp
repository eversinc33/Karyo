#include "win32_env.hpp"

#include <karyo/win32_abi_db.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace karyo::emu_detail {

using namespace win32_detail;

bool Win32EnvRuntime::dispatch_known_api(const StubTarget& st, uint64_t& out_ret, bool& out_noreturn,
                                         uint32_t& out_pop_override, std::vector<uint64_t>& out_args,
                                         std::optional<VA>& out_context_pc) {
  std::string api = strip_api_decoration(st.name);
  // In Windows ntdll.dll, every Zw* export aliases the identical Nt* syscall entry point.
  if (api.size() > 2 && api[0] == 'Z' && api[1] == 'w') {
    api[0] = 'N';
    api[1] = 't';
  }
  const bool is64 = (arch_ == Arch::X86_64);
  const size_t ptr_sz = arch_ptr_size(arch_);
  const uint64_t inv_h = mask_va(arch_, ~uint64_t{0});

  auto grab = [&](uint32_t n) {
    out_args.resize(n);
    for (uint32_t i = 0; i < n; ++i)
      out_args[i] = read_arg(i);
  };
  auto stdcall_n = [&](uint32_t n) {
    grab(n);
    out_pop_override = is64 ? 0u : (n * 4u);
  };
  auto cdecl_n = [&](uint32_t n) {
    grab(n);
    out_pop_override = 0u;
  };
  auto ok = [&](uint64_t v) {
    out_ret = v;
    return true;
  };
  auto fail = [&](uint32_t err, uint64_t v = 0) {
    write_last_error(err);
    out_ret = v;
    return true;
  };

  auto read_ptr = [&](VA addr, VA& val) -> bool {
    val = 0;
    if (is64) return mem_.read(addr, &val, 8) == KARYO_UC_ERR_OK;
    uint32_t v32 = 0;
    if (mem_.read(mask_va(arch_, addr), &v32, 4) != KARYO_UC_ERR_OK) return false;
    val = v32;
    return true;
  };
  auto write_ptr = [&](VA addr, VA val) -> bool {
    if (is64) return mem_.write(addr, &val, 8) == KARYO_UC_ERR_OK;
    uint32_t v32 = static_cast<uint32_t>(val);
    return mem_.write(mask_va(arch_, addr), &v32, 4) == KARYO_UC_ERR_OK;
  };
  auto find_mod_dll = [&](VA hmod, const std::string& fallback) {
    if (hmod == kernel32_base_) return std::string("kernel32.dll");
    if (hmod == ntdll_base_) return std::string("ntdll.dll");
    if (hmod == ucrtbase_base_) return std::string("ucrtbase.dll");
    for (const auto& [k, v] : proc_name_to_stub_) {
      if (k.starts_with("mod:") && v == hmod) return k.substr(4) + ".dll";
    }
    return fallback;
  };
  auto get_read_stream = [&](VA h_va, const std::vector<uint8_t>*& data_out, size_t*& cur_out) {
    auto it = handles_.find(mask_va(arch_, h_va));
    if (it != handles_.end() && !it->second.closed && it->second.kind == VirtualHandle::Kind::File) {
      data_out = &vfiles_[it->second.path_key];
      cur_out = &it->second.cursor;
    } else {
      data_out = &cfg_.stdin_bytes;
      cur_out = &stdin_cursor_;
    }
  };
  auto write_to_sink = [&](VA h_va, const std::vector<uint8_t>& tmp, bool default_stdout) -> bool {
    auto it = handles_.find(mask_va(arch_, h_va));
    if (h_va == kStdErrHandle ||
        (it != handles_.end() && !it->second.closed && it->second.kind == VirtualHandle::Kind::Stderr)) {
      stderr_bytes_.insert(stderr_bytes_.end(), tmp.begin(), tmp.end());
      return true;
    }
    if (it != handles_.end() && !it->second.closed && it->second.kind == VirtualHandle::Kind::File) {
      auto& d = vfiles_[it->second.path_key];
      if (it->second.cursor + tmp.size() > d.size()) d.resize(it->second.cursor + tmp.size(), 0);
      if (!tmp.empty()) std::memcpy(d.data() + it->second.cursor, tmp.data(), tmp.size());
      it->second.cursor += tmp.size();
      return true;
    }
    if (default_stdout ||
        (it != handles_.end() && !it->second.closed && it->second.kind == VirtualHandle::Kind::Stdout)) {
      stdout_bytes_.insert(stdout_bytes_.end(), tmp.begin(), tmp.end());
      return true;
    }
    return false;
  };
  auto alloc_or_commit = [&](VA req_va, size_t req_sz, uint32_t atype, uint32_t fl_prot) -> std::optional<VA> {
    if (req_sz == 0 || (fl_prot & 0xFFu) == 0) return std::nullopt;
    if (req_va != 0 && (atype & kMemCommit) != 0) {
      for (const auto& e : dyn_regions_) {
        if (e.active && req_va >= e.base && req_va < e.base + e.size) {
          protect_virtual_region(req_va, req_sz, fl_prot);
          return req_va & kPageMask;
        }
      }
    }
    bool is_guard = false;
    const uint32_t base_uc = win_prot_to_uc_prot(fl_prot, is_guard);
    return alloc_virtual_region(req_sz, is_guard ? KARYO_UC_PROT_NONE : base_uc, is_guard, base_uc);
  };

  // --- Virtual memory ---
  if (api == "VirtualAlloc" || api == "VirtualAllocEx") {
    const size_t off = (api == "VirtualAllocEx") ? 1u : 0u;
    stdcall_n(off ? 5u : 4u);
    const size_t sz = static_cast<size_t>(out_args[off + 1]);
    const uint32_t prot = static_cast<uint32_t>(out_args[off + 3]);
    if (sz == 0 || (prot & 0xFFu) == 0) return fail(kErrInvalidParam);
    auto va = alloc_or_commit(mask_va(arch_, out_args[off]), sz, static_cast<uint32_t>(out_args[off + 2]), prot);
    return va ? ok(*va) : fail(kErrNotEnoughMem);
  }
  if (api == "VirtualFree") {
    stdcall_n(3);
    const uint32_t ft = static_cast<uint32_t>(out_args[2]);
    return (ft & kMemRelease) ? (free_virtual_region(out_args[0]) ? ok(1) : fail(kErrInvalidParam))
                              : ok((ft & kMemDecommit) ? 1 : 0);
  }
  if (api == "VirtualProtect") {
    stdcall_n(4);
    uint32_t old_p = 0;
    if (!protect_virtual_region(out_args[0], static_cast<size_t>(out_args[1]), static_cast<uint32_t>(out_args[2]),
                                &old_p))
      return fail(kErrInvalidParam);
    if (out_args[3] != 0) mem_.write(mask_va(arch_, out_args[3]), &old_p, 4);
    return ok(1);
  }
  auto write_mbi = [&](VA target_va, VA buf_va, size_t buf_sz) -> size_t {
    const VA page_va = mask_va(arch_, target_va) & kPageMask;
    const size_t mbi_sz = is64 ? 48 : 28;
    if (buf_va == 0 || buf_sz < mbi_sz) return 0;
    VA abase = page_va;
    uint64_t rsz = kPageSize;
    uint32_t state = kMemFree, prot = kPageNoAccess, type = 0;
    bool found = false;
    for (const auto& e : dyn_regions_) {
      if (e.active && page_va >= e.base && page_va < e.base + e.size) {
        abase = e.base;
        rsz = (e.base + e.size) - page_va;
        state = kMemCommit;
        prot = uc_prot_to_win_prot(e.base_uc_prot, e.is_guard);
        type = kMemPrivate;
        found = true;
        break;
      }
    }
    if (!found) {
      karyo_uc_mem_region* regs = nullptr;
      uint32_t cnt = 0;
      if (uc_mem_regions(mem_.uc(), &regs, &cnt) == KARYO_UC_ERR_OK) {
        for (uint32_t i = 0; i < cnt; ++i) {
          if (regs[i].begin <= page_va && page_va <= regs[i].end) {
            abase = regs[i].begin;
            rsz = (regs[i].end - page_va) + 1;
            state = kMemCommit;
            prot = uc_prot_to_win_prot(regs[i].perms, false);
            type = (page_va >= image_.image_base() && page_va < image_.image_end()) ? kMemImage : kMemPrivate;
            break;
          }
        }
        if (regs) uc_free(regs);
      }
    }
    std::vector<uint8_t> mbi(mbi_sz, 0);
    put_ptr(mbi, 0x00, arch_, page_va);
    put_ptr(mbi, ptr_sz, arch_, abase);
    put_u32(mbi, ptr_sz * 2, prot);
    put_ptr(mbi, is64 ? 0x18 : 0x0C, arch_, rsz);
    put_u32(mbi, is64 ? 0x20 : 0x10, state);
    put_u32(mbi, is64 ? 0x24 : 0x14, prot);
    put_u32(mbi, is64 ? 0x28 : 0x18, type);
    mem_.write(buf_va, mbi.data(), mbi.size());
    return mbi_sz;
  };
  if (api == "VirtualQuery") {
    stdcall_n(3);
    const size_t n = write_mbi(out_args[0], mask_va(arch_, out_args[1]), static_cast<size_t>(out_args[2]));
    return n > 0 ? ok(n) : fail(kErrInvalidParam);
  }
  if (api == "NtQueryVirtualMemory") {
    stdcall_n(6);
    const uint32_t cls = static_cast<uint32_t>(out_args[2]);
    if (cls == 0) {
      const size_t n = write_mbi(out_args[1], mask_va(arch_, out_args[3]), static_cast<size_t>(out_args[4]));
      if (n == 0) return ok(make_ntstatus(0xC000, 0x0004));
      if (out_args[5] != 0) write_ptr(out_args[5], n);
      return ok(0);
    }
    return ok(make_ntstatus(0xC000, 0x0003));
  }
  if (api == "NtReadVirtualMemory" || api == "NtWriteVirtualMemory") {
    stdcall_n(5);
    const VA src = mask_va(arch_, api == "NtReadVirtualMemory" ? out_args[1] : out_args[2]);
    const VA dst = mask_va(arch_, api == "NtReadVirtualMemory" ? out_args[2] : out_args[1]);
    const size_t n = std::min<size_t>(static_cast<size_t>(out_args[3]), kMaxGuestCopyBytes);
    std::vector<uint8_t> tmp(n);
    if (n > 0 &&
        (mem_.read(src, tmp.data(), n) != KARYO_UC_ERR_OK || mem_.write(dst, tmp.data(), n) != KARYO_UC_ERR_OK)) {
      return ok(make_ntstatus(0xC000, 0x0005));
    }
    if (out_args[4] != 0) write_ptr(out_args[4], n);
    return ok(0);
  }
  if (api == "NtFlushInstructionCache" || api == "FlushInstructionCache") {
    stdcall_n(3);
    return ok(api == "FlushInstructionCache" ? 1 : 0);
  }
  if (api == "NtAllocateVirtualMemory") {
    stdcall_n(6);
    VA base_in = 0, sz_in = 0;
    const uint32_t fl_prot = static_cast<uint32_t>(out_args[5]);
    if (!read_ptr(out_args[1], base_in) || !read_ptr(out_args[3], sz_in) || sz_in == 0 || (fl_prot & 0xFFu) == 0)
      return ok(make_ntstatus(0xC000, 0x000D));
    auto va = alloc_or_commit(mask_va(arch_, base_in), static_cast<size_t>(sz_in), static_cast<uint32_t>(out_args[4]),
                              fl_prot);
    if (!va) return ok(make_ntstatus(0xC000, 0x0017));
    write_ptr(out_args[1], *va);
    write_ptr(out_args[3], (sz_in + 0xFFFULL) & kPageMask);
    return ok(0);
  }
  if (api == "NtFreeVirtualMemory") {
    stdcall_n(4);
    VA base_in = 0;
    if (!read_ptr(out_args[1], base_in)) return ok(make_ntstatus(0xC000, 0x000D));
    return ((static_cast<uint32_t>(out_args[3]) & kMemRelease) != 0 && !free_virtual_region(base_in))
               ? ok(make_ntstatus(0xC000, 0x000D))
               : ok(0);
  }
  if (api == "NtProtectVirtualMemory") {
    stdcall_n(5);
    VA base_in = 0, sz_in = 0;
    uint32_t old_p = 0;
    if (!read_ptr(out_args[1], base_in) || !read_ptr(out_args[2], sz_in) ||
        !protect_virtual_region(base_in, static_cast<size_t>(sz_in), static_cast<uint32_t>(out_args[3]), &old_p))
      return ok(make_ntstatus(0xC000, 0x000D));
    if (out_args[4] != 0) mem_.write(mask_va(arch_, out_args[4]), &old_p, 4);
    return ok(0);
  }

  // --- Heap ---
  if (api == "GetProcessHeap") {
    stdcall_n(0);
    return ok(default_heap_handle_);
  }
  if (api == "HeapCreate") {
    stdcall_n(3);
    uint64_t h = next_heap_handle_;
    next_heap_handle_ += kAllocGran;
    return ok(h);
  }
  if (api == "HeapDestroy") {
    stdcall_n(1);
    return ok(1);
  }
  if (api == "HeapAlloc" || api == "RtlAllocateHeap") {
    stdcall_n(3);
    return ok(heap_alloc(out_args[0], static_cast<size_t>(out_args[2]), (out_args[1] & 0x08u) != 0));
  }
  if (api == "HeapReAlloc" || api == "RtlReAllocateHeap") {
    stdcall_n(4);
    return ok(heap_realloc(out_args[0], out_args[2], static_cast<size_t>(out_args[3]), (out_args[1] & 0x08u) != 0));
  }
  if (api == "HeapFree" || api == "RtlFreeHeap") {
    stdcall_n(3);
    return ok(heap_free(out_args[0], out_args[2]) ? 1 : 0);
  }
  if (api == "HeapSize") {
    stdcall_n(3);
    auto sz = heap_size(out_args[2]);
    return ok(sz ? *sz : inv_h);
  }
  if (api == "LocalAlloc" || api == "GlobalAlloc") {
    stdcall_n(2);
    return ok(heap_alloc(default_heap_handle_, static_cast<size_t>(out_args[1]), (out_args[0] & 0x40u) != 0));
  }
  if (api == "LocalFree" || api == "GlobalFree") {
    stdcall_n(1);
    heap_free(default_heap_handle_, out_args[0]);
    return ok(0);
  }

  // --- SEH / VEH ---
  if (api == "AddVectoredExceptionHandler" || api == "RtlAddVectoredExceptionHandler") {
    stdcall_n(2);
    const VA h = mask_va(arch_, out_args[1]);
    return ok((seh_ && h != 0) ? seh_->add_vectored_handler(out_args[0] != 0, h) : 0);
  }
  if (api == "RemoveVectoredExceptionHandler" || api == "RtlRemoveVectoredExceptionHandler") {
    stdcall_n(1);
    return ok((seh_ && seh_->remove_vectored_handler(out_args[0])) ? 1 : 0);
  }
  if (api == "SetUnhandledExceptionFilter") {
    stdcall_n(1);
    return ok(seh_ ? seh_->set_unhandled_exception_filter(mask_va(arch_, out_args[0])) : 0);
  }
  if (api == "RtlUnwind") {
    stdcall_n(4);
    if (seh_ && arch_ == Arch::X86) {
      seh_->rtl_unwind_x86(mask_va(arch_, out_args[0]), mask_va(arch_, out_args[1]), mask_va(arch_, out_args[2]),
                           static_cast<uint32_t>(out_args[3]));
    }
    return ok(out_args[3]);
  }

  // --- Modules / Dynamic resolve ---
  if (api == "GetModuleHandleA" || api == "GetModuleHandleW") {
    stdcall_n(1);
    if (out_args[0] == 0) return ok(image_.image_base());
    auto h = lookup_module_handle(api.back() == 'W' ? read_wstr_utf8(out_args[0]) : read_cstr(out_args[0]));
    return h ? ok(*h) : fail(kErrModNotFound);
  }
  if (api == "LoadLibraryA" || api == "LoadLibraryW" || api == "LoadLibraryExA" || api == "LoadLibraryExW") {
    stdcall_n(api.find("Ex") != std::string::npos ? 3u : 1u);
    const std::string name = (api.back() == 'W') ? read_wstr_utf8(out_args[0]) : read_cstr(out_args[0]);
    if (name.empty()) return fail(kErrModNotFound);
    if (auto h = lookup_module_handle(name)) return ok(*h);
    std::string base_name = normalize_key(extract_basename(name)), stem = base_name;
    if (stem.ends_with(".dll") || stem.ends_with(".exe")) stem.resize(stem.size() - 4);
    VA mod_base = 0;
    std::string dummy;
    if (!emit_synthetic_dll(base_name, {}, mod_base, dummy)) return fail(kErrModNotFound);
    proc_name_to_stub_["mod:" + stem] = mod_base;
    return ok(mod_base);
  }
  if (api == "FreeLibrary") {
    stdcall_n(1);
    return ok(1);
  }
  if (api == "GetProcAddress") {
    stdcall_n(2);
    const VA hmod = mask_va(arch_, out_args[0]), proc_arg = mask_va(arch_, out_args[1]);
    if (hmod == 0 || proc_arg == 0) return fail(kErrProcNotFound);
    const std::string proc = (proc_arg <= 0xFFFFULL) ? ("ord_" + std::to_string(proc_arg)) : read_cstr(proc_arg);
    if (proc.empty()) return fail(kErrProcNotFound);
    if (hmod == image_.image_base()) {
      for (const auto& exp : image_.exports()) {
        if (exp.name == proc || (proc_arg <= 0xFFFFULL && exp.ordinal == proc_arg)) return ok(exp.va);
      }
    }
    const VA stub = resolve_or_create_stub(find_mod_dll(hmod, "dynamic.dll"), proc);
    return stub ? ok(stub) : fail(kErrProcNotFound);
  }
  if (api == "GetModuleFileNameA" || api == "GetModuleFileNameW") {
    stdcall_n(3);
    const VA hmod = mask_va(arch_, out_args[0]), dst = mask_va(arch_, out_args[1]);
    const size_t cap = static_cast<size_t>(static_cast<uint32_t>(out_args[2]));
    if (dst == 0 || cap == 0) return ok(0);
    const std::string dll = (hmod == 0 || hmod == image_.image_base()) ? "" : find_mod_dll(hmod, "");
    const std::string path = dll.empty() ? build_full_module_path(cfg_.module_name) : ("C:\\Windows\\System32\\" + dll);
    const size_t n = std::min<size_t>(path.size(), cap - 1);
    if (api.back() == 'W') {
      auto w = utf8_to_utf16le_z(std::string_view(path).substr(0, n));
      mem_.write(dst, w.data(), w.size());
    } else {
      std::string slice = path.substr(0, n);
      mem_.write(dst, slice.c_str(), slice.size() + 1);
    }
    return ok(n);
  }

  // --- Process / Thread / Anti-debug / Timing ---
  if (api == "GetCurrentProcess") {
    stdcall_n(0);
    return ok(inv_h);
  }
  if (api == "GetCurrentProcessId") {
    stdcall_n(0);
    return ok(cfg_.process_id);
  }
  if (api == "GetCurrentThread") {
    stdcall_n(0);
    return ok(mask_va(arch_, ~uint64_t{1}));
  }
  if (api == "GetCurrentThreadId") {
    stdcall_n(0);
    return ok(cfg_.thread_id);
  }
  if (api == "IsDebuggerPresent") {
    stdcall_n(0);
    uint8_t dbg = 0;
    mem_.read((is64 ? MicroEmulator::kPebBase64 : MicroEmulator::kPebBase32) + 0x02, &dbg, 1);
    return ok(dbg ? 1 : 0);
  }
  if (api == "CheckRemoteDebuggerPresent") {
    stdcall_n(2);
    if (out_args[1] != 0) {
      uint32_t z = 0;
      mem_.write(mask_va(arch_, out_args[1]), &z, 4);
    }
    return ok(1);
  }
  if (api == "NtQueryInformationProcess") {
    stdcall_n(5);
    const uint32_t cls = static_cast<uint32_t>(out_args[1]), blen = static_cast<uint32_t>(out_args[3]);
    const VA buf = mask_va(arch_, out_args[2]), rlen = mask_va(arch_, out_args[4]);
    auto set_rlen = [&](uint32_t n) {
      if (rlen != 0) mem_.write(rlen, &n, 4);
    };
    if (cls == 0) {
      const uint32_t need = is64 ? 48u : 24u;
      set_rlen(need);
      if (buf != 0 && blen >= need) {
        std::vector<uint8_t> pbi(need, 0);
        put_ptr(pbi, ptr_sz, arch_, is64 ? MicroEmulator::kPebBase64 : MicroEmulator::kPebBase32);
        put_ptr(pbi, ptr_sz * 2, arch_, 1);
        put_u32(pbi, ptr_sz * 3, 8);
        put_ptr(pbi, ptr_sz * 4, arch_, cfg_.process_id);
        put_ptr(pbi, ptr_sz * 5, arch_, 4);
        mem_.write(buf, pbi.data(), pbi.size());
      }
      return ok(0);
    }
    if (cls == 7 || cls == 0x1E) {
      set_rlen(static_cast<uint32_t>(ptr_sz));
      if (buf != 0 && blen >= ptr_sz) write_ptr(buf, 0);
      return ok(cls == 7 ? 0u : make_ntstatus(0xC000, 0x0353));
    }
    if (cls == 0x1F) {
      set_rlen(4);
      if (buf != 0 && blen >= 4) {
        const uint32_t one = 1;
        mem_.write(buf, &one, 4);
      }
      return ok(0);
    }
    if (cls == 0x22) {
      set_rlen(4);
      if (buf != 0 && blen >= 4) {
        const uint32_t dep = 2;
        mem_.write(buf, &dep, 4);
      }
      return ok(0);
    }
    if (cls == 0x24) {
      set_rlen(4);
      if (buf != 0 && blen >= 4) {
        const uint32_t ck = make_u32(0x1337, 0xC0DE);
        mem_.write(buf, &ck, 4);
      }
      return ok(0);
    }
    if (cls == 0xFFFFu) {
      set_rlen(0);
      return ok(make_ntstatus(0xC000, 0x0003));
    }
    if (buf != 0 && blen > 0) {
      std::vector<uint8_t> z(std::min<uint32_t>(blen, 256), 0);
      mem_.write(buf, z.data(), z.size());
    }
    set_rlen(blen);
    return ok(0);
  }
  if (api == "NtQueryInformationThread") {
    stdcall_n(5);
    const uint32_t cls = static_cast<uint32_t>(out_args[1]), blen = static_cast<uint32_t>(out_args[3]);
    const VA buf = mask_va(arch_, out_args[2]), rlen = mask_va(arch_, out_args[4]);
    auto set_rlen = [&](uint32_t n) {
      if (rlen != 0) mem_.write(rlen, &n, 4);
    };
    if (cls == 0) {
      const uint32_t need = is64 ? 48u : 28u;
      set_rlen(need);
      if (buf != 0 && blen >= need) {
        std::vector<uint8_t> tbi(need, 0);
        put_ptr(tbi, is64 ? 8 : 4, arch_, is64 ? MicroEmulator::kTebBase64 : MicroEmulator::kTebBase32);
        put_ptr(tbi, is64 ? 16 : 8, arch_, cfg_.process_id);
        put_ptr(tbi, is64 ? 24 : 12, arch_, cfg_.thread_id);
        mem_.write(buf, tbi.data(), tbi.size());
      }
      return ok(0);
    }
    if (cls == 9) {
      set_rlen(static_cast<uint32_t>(ptr_sz));
      if (buf != 0 && blen >= ptr_sz) write_ptr(buf, image_.entry_point());
      return ok(0);
    }
    if (cls == 17) {
      set_rlen(1);
      if (buf != 0 && blen >= 1) {
        const uint8_t z = 0;
        mem_.write(buf, &z, 1);
      }
      return ok(0);
    }
    if (cls == 0xFFFFu) {
      set_rlen(0);
      return ok(make_ntstatus(0xC000, 0x0003));
    }
    if (buf != 0 && blen > 0) {
      std::vector<uint8_t> z(std::min<uint32_t>(blen, 256), 0);
      mem_.write(buf, z.data(), z.size());
    }
    set_rlen(blen);
    return ok(0);
  }
  if (api == "NtSetInformationThread" || api == "NtSetInformationProcess") {
    stdcall_n(4);
    if (api == "NtSetInformationThread" && static_cast<uint32_t>(out_args[1]) == 17 &&
        (out_args[2] != 0 || static_cast<uint32_t>(out_args[3]) != 0)) {
      return ok(make_ntstatus(0xC000, 0x0004));
    }
    return ok(0);
  }
  if (api == "NtGetContextThread" || api == "GetThreadContext") {
    stdcall_n(2);
    const VA ctx_va = mask_va(arch_, out_args[1]);
    if (ctx_va == 0) return ok(api == "GetThreadContext" ? 0 : make_ntstatus(0xC000, 0x000D));
    // Zero hardware debug register fields (Dr0..Dr3, Dr6, Dr7) so anti-HWBP probes see a clean context.
    if (is64) {
      std::array<uint8_t, 48> z{};
      mem_.write(ctx_va + 0x48, z.data(), z.size());
    } else {
      std::array<uint8_t, 24> z{};
      mem_.write(ctx_va + 0x04, z.data(), z.size());
    }
    return ok(api == "GetThreadContext" ? 1 : 0);
  }
  if (api == "NtSetContextThread" || api == "SetThreadContext") {
    stdcall_n(2);
    return ok(api == "SetThreadContext" ? 1 : 0);
  }
  if (api == "NtContinue") {
    stdcall_n(2);
    VA resumed_pc = 0;
    if (seh_ && seh_->apply_context_record(out_args[0], resumed_pc)) {
      out_context_pc = resumed_pc;
      return ok(0);
    }
    return ok(make_ntstatus(0xC000, 0x000D));
  }
  if (api == "NtQuerySystemInformation") {
    stdcall_n(4);
    const uint32_t cls = static_cast<uint32_t>(out_args[0]), blen = static_cast<uint32_t>(out_args[2]);
    const VA buf = mask_va(arch_, out_args[1]), rlen = mask_va(arch_, out_args[3]);
    auto set_rlen = [&](uint32_t n) {
      if (rlen != 0) mem_.write(rlen, &n, 4);
    };
    if (cls == 0) {
      const uint32_t need = is64 ? 64u : 44u;
      set_rlen(need);
      if (buf != 0 && blen >= need) {
        std::vector<uint8_t> sbi(need, 0);
        put_u32(sbi, 8, static_cast<uint32_t>(kPageSize));
        sbi[is64 ? 56 : 40] = 1u;
        mem_.write(buf, sbi.data(), sbi.size());
      }
      return ok(0);
    }
    if (cls == 35) {
      set_rlen(2);
      if (buf != 0 && blen >= 2) {
        const uint8_t kd[2] = {0, 1};
        mem_.write(buf, kd, 2);
      }
      return ok(0);
    }
    if (cls == 73) {
      set_rlen(8);
      if (buf != 0 && blen >= 8) {
        const uint32_t ci[2] = {8u, 1u};
        mem_.write(buf, ci, 8);
      }
      return ok(0);
    }
    if (cls == 0xFFFFu) {
      set_rlen(0);
      return ok(make_ntstatus(0xC000, 0x0003));
    }
    if (buf != 0 && blen > 0) {
      std::vector<uint8_t> z(std::min<uint32_t>(blen, 256), 0);
      mem_.write(buf, z.data(), z.size());
    }
    set_rlen(blen);
    return ok(0);
  }
  if (api == "NtQueryObject") {
    stdcall_n(5);
    const uint32_t blen = static_cast<uint32_t>(out_args[3]);
    const VA buf = mask_va(arch_, out_args[2]), rlen = mask_va(arch_, out_args[4]);
    if (buf != 0 && blen > 0) {
      std::vector<uint8_t> z(std::min<uint32_t>(blen, 256), 0);
      mem_.write(buf, z.data(), z.size());
    }
    if (rlen != 0) {
      const uint32_t n = std::min<uint32_t>(blen, 16u);
      mem_.write(rlen, &n, 4);
    }
    return ok(0);
  }
  if (api == "NtClose") {
    stdcall_n(1);
    auto it = handles_.find(mask_va(arch_, out_args[0]));
    if (it == handles_.end() || it->second.closed) return ok(make_ntstatus(0xC000, 0x0008));
    it->second.closed = true;
    return ok(0);
  }
  if (api == "NtDelayExecution") {
    stdcall_n(2);
    cfg_.tick_base += 1;
    return ok(0);
  }
  if (api == "NtYieldExecution") {
    stdcall_n(0);
    return ok(0);
  }
  if (api == "NtQueryPerformanceCounter") {
    stdcall_n(2);
    const uint64_t qpc = cfg_.tick_base * 10000ULL + (step_fn_ ? step_fn_() : 0ULL) + api_calls_.size() * 100ULL;
    const uint64_t qpf = 10000000ULL;
    if (out_args[0] != 0) mem_.write(mask_va(arch_, out_args[0]), &qpc, 8);
    if (out_args[1] != 0) mem_.write(mask_va(arch_, out_args[1]), &qpf, 8);
    return ok(0);
  }
  if (api == "NtQuerySystemTime") {
    stdcall_n(1);
    const uint64_t ft = (uint64_t{0x01DB} << 48) + cfg_.tick_base * 10000ULL + (step_fn_ ? step_fn_() : 0ULL);
    if (out_args[0] != 0) mem_.write(mask_va(arch_, out_args[0]), &ft, 8);
    return ok(0);
  }
  if (api == "IsProcessorFeaturePresent") {
    stdcall_n(1);
    const uint32_t feat = static_cast<uint32_t>(out_args[0]);
    uint8_t val = 0;
    if (feat < 64) mem_.read(MicroEmulator::kKUserSharedDataVa + 0x274 + feat, &val, 1);
    return ok(val ? 1 : 0);
  }
  if (api == "RtlGetVersion") {
    stdcall_n(1);
    const VA dst = mask_va(arch_, out_args[0]);
    if (dst == 0) return ok(make_ntstatus(0xC000, 0x000D));
    const uint32_t fields[4] = {10u, 0u, 19045u, 2u};
    mem_.write(dst + 4, fields, sizeof(fields));
    return ok(0);
  }
  if (api == "RtlNtStatusToDosError") {
    stdcall_n(1);
    const uint32_t st_code = static_cast<uint32_t>(out_args[0]);
    if (st_code == 0) return ok(0);
    if (st_code == make_ntstatus(0xC000, 0x0008)) return ok(kErrInvalidHandle);
    if (st_code == make_ntstatus(0xC000, 0x000D)) return ok(kErrInvalidParam);
    if (st_code == make_ntstatus(0xC000, 0x0022)) return ok(kErrAccessDenied);
    return ok(317u);
  }
  if (api == "LdrGetDllHandle") {
    stdcall_n(4);
    const VA ustr_va = mask_va(arch_, out_args[2]), out_va = mask_va(arch_, out_args[3]);
    if (out_va == 0) return ok(make_ntstatus(0xC000, 0x000D));
    std::string mod_name;
    if (ustr_va != 0) {
      uint16_t len_bytes = 0;
      VA buf_ptr = 0;
      if (mem_.read(ustr_va, &len_bytes, 2) == KARYO_UC_ERR_OK && read_ptr(ustr_va + (is64 ? 8 : 4), buf_ptr) &&
          buf_ptr != 0) {
        mod_name = read_wstr_utf8(buf_ptr, len_bytes / 2);
      }
    }
    auto h = lookup_module_handle(mod_name);
    if (!h) return ok(make_ntstatus(0xC000, 0x0135));
    write_ptr(out_va, *h);
    return ok(0);
  }
  if (api == "LdrGetProcedureAddress") {
    stdcall_n(4);
    const VA hmod = mask_va(arch_, out_args[0]), astr_va = mask_va(arch_, out_args[1]);
    const uint32_t ord = static_cast<uint32_t>(out_args[2]);
    const VA out_va = mask_va(arch_, out_args[3]);
    if (hmod == 0 || out_va == 0) return ok(make_ntstatus(0xC000, 0x000D));
    std::string proc;
    if (astr_va != 0) {
      uint16_t len_bytes = 0;
      VA buf_ptr = 0;
      if (mem_.read(astr_va, &len_bytes, 2) == KARYO_UC_ERR_OK && read_ptr(astr_va + (is64 ? 8 : 4), buf_ptr) &&
          buf_ptr != 0) {
        proc = read_cstr(buf_ptr, len_bytes);
      }
    } else if (ord != 0) {
      proc = "ord_" + std::to_string(ord);
    }
    if (proc.empty()) return ok(make_ntstatus(0xC000, 0x0139));
    const VA stub = resolve_or_create_stub(find_mod_dll(hmod, "dynamic.dll"), proc);
    if (!stub) return ok(make_ntstatus(0xC000, 0x0139));
    write_ptr(out_va, stub);
    return ok(0);
  }
  if (api == "NtCreateEvent" || api == "CreateEventA" || api == "CreateEventW") {
    stdcall_n(api == "NtCreateEvent" ? 5u : 4u);
    const uint64_t h = next_file_handle_;
    next_file_handle_ += 4;
    handles_[h] = {VirtualHandle::Kind::File, "", 0, false};
    if (api == "NtCreateEvent") {
      if (out_args[0] != 0) write_ptr(out_args[0], h);
      return ok(0);
    }
    return ok(h);
  }
  if (api == "NtSetEvent" || api == "NtResetEvent" || api == "NtWaitForSingleObject" || api == "SetEvent" ||
      api == "ResetEvent" || api == "WaitForSingleObject") {
    stdcall_n(api == "NtWaitForSingleObject" ? 3u : ((api == "SetEvent" || api == "ResetEvent") ? 1u : 2u));
    return ok((api == "SetEvent" || api == "ResetEvent") ? 1 : 0);
  }
  if (api == "RtlZeroMemory" || api == "RtlFillMemory") {
    stdcall_n(api == "RtlZeroMemory" ? 2u : 3u);
    const VA dst = mask_va(arch_, out_args[0]);
    const size_t n = std::min<size_t>(static_cast<size_t>(out_args[1]), kMaxGuestCopyBytes);
    const uint8_t fill = (api == "RtlFillMemory") ? static_cast<uint8_t>(out_args[2]) : 0u;
    if (n > 0 && dst != 0) {
      std::vector<uint8_t> tmp(n, fill);
      mem_.write(dst, tmp.data(), n);
    }
    return ok(0);
  }
  if (api == "RtlCopyMemory" || api == "RtlMoveMemory") {
    stdcall_n(3);
    const VA dst = mask_va(arch_, out_args[0]), src = mask_va(arch_, out_args[1]);
    const size_t n = std::min<size_t>(static_cast<size_t>(out_args[2]), kMaxGuestCopyBytes);
    if (n > 0 && dst != 0 && src != 0) {
      std::vector<uint8_t> tmp(n);
      if (mem_.read(src, tmp.data(), n) == KARYO_UC_ERR_OK) mem_.write(dst, tmp.data(), n);
    }
    return ok(0);
  }
  if (api == "RtlCompareMemory") {
    stdcall_n(3);
    const VA a = mask_va(arch_, out_args[0]), b = mask_va(arch_, out_args[1]);
    const size_t n = std::min<size_t>(static_cast<size_t>(out_args[2]), kMaxGuestCopyBytes);
    size_t matched = 0;
    if (n > 0 && a != 0 && b != 0) {
      std::vector<uint8_t> ba(n), bb(n);
      if (mem_.read(a, ba.data(), n) == KARYO_UC_ERR_OK && mem_.read(b, bb.data(), n) == KARYO_UC_ERR_OK) {
        while (matched < n && ba[matched] == bb[matched])
          ++matched;
      }
    }
    return ok(matched);
  }
  if (api == "GetTickCount" || api == "GetTickCount64") {
    stdcall_n(0);
    const uint64_t t = cfg_.tick_base + (step_fn_ ? (step_fn_() / 1000ULL) : 0ULL) + api_calls_.size();
    return ok(api == "GetTickCount" ? static_cast<uint32_t>(t) : t);
  }
  if (api == "QueryPerformanceCounter" || api == "QueryPerformanceFrequency") {
    stdcall_n(1);
    const uint64_t v = (api == "QueryPerformanceFrequency")
                           ? 10000000ULL
                           : (cfg_.tick_base * 10000ULL + (step_fn_ ? step_fn_() : 0ULL) + api_calls_.size() * 100ULL);
    if (out_args[0] != 0) mem_.write(mask_va(arch_, out_args[0]), &v, 8);
    return ok(1);
  }
  if (api == "Sleep") {
    stdcall_n(1);
    cfg_.tick_base += static_cast<uint32_t>(out_args[0]);
    return ok(0);
  }
  if (api == "ExitProcess" || api == "RtlExitUserProcess") {
    stdcall_n(1);
    exit_code_ = static_cast<uint32_t>(out_args[0]);
    out_noreturn = true;
    return ok(0);
  }
  if (api == "TerminateProcess" || api == "NtTerminateProcess" || api == "NtTerminateThread") {
    stdcall_n(2);
    exit_code_ = static_cast<uint32_t>(out_args[1]);
    out_noreturn = true;
    return ok(api == "TerminateProcess" ? 1 : 0);
  }
  if (api == "exit" || api == "_exit" || api == "abort") {
    cdecl_n(api == "abort" ? 0u : 1u);
    exit_code_ = (api == "abort") ? 3u : static_cast<uint32_t>(out_args[0]);
    out_noreturn = true;
    return ok(0);
  }

  // --- Errors / TLS / FLS / Sync / Pointer encoding ---
  if (api == "GetLastError") {
    stdcall_n(0);
    return ok(read_last_error());
  }
  if (api == "SetLastError") {
    stdcall_n(1);
    write_last_error(static_cast<uint32_t>(out_args[0]));
    return ok(0);
  }
  auto teb_tls_va = [&](uint32_t idx) -> VA {
    return (is64 ? (MicroEmulator::kTebBase64 + 0x1480ULL) : (MicroEmulator::kTebBase32 + 0xE10ULL)) + VA{idx} * ptr_sz;
  };
  if (api == "TlsAlloc" || api == "FlsAlloc") {
    stdcall_n(api == "FlsAlloc" ? 1u : 0u);
    uint32_t idx = std::numeric_limits<uint32_t>::max();
    for (uint32_t i = 0; i < tls_allocated_.size(); ++i)
      if (!tls_allocated_[i]) {
        idx = i;
        break;
      }
    if (idx == std::numeric_limits<uint32_t>::max() && tls_allocated_.size() < kMaxTlsSlots) {
      idx = static_cast<uint32_t>(tls_allocated_.size());
      tls_allocated_.push_back(false);
      tls_values_.push_back(0);
    }
    if (idx == std::numeric_limits<uint32_t>::max())
      return fail(kErrNotEnoughMem, std::numeric_limits<uint32_t>::max());
    tls_allocated_[idx] = true;
    tls_values_[idx] = 0;
    if (idx < 64) write_ptr(teb_tls_va(idx), 0);
    return ok(idx);
  }
  if (api == "TlsFree" || api == "FlsFree" || api == "TlsGetValue" || api == "FlsGetValue" || api == "TlsSetValue" ||
      api == "FlsSetValue") {
    const bool is_set = (api == "TlsSetValue" || api == "FlsSetValue"),
               is_get = (api == "TlsGetValue" || api == "FlsGetValue");
    stdcall_n(is_set ? 2u : 1u);
    const uint32_t idx = static_cast<uint32_t>(out_args[0]);
    if (idx >= tls_allocated_.size() || !tls_allocated_[idx]) return fail(kErrInvalidParam);
    if (is_get) {
      write_last_error(0);
      VA v = tls_values_[idx];
      if (idx < 64) read_ptr(teb_tls_va(idx), v);
      return ok(v);
    }
    if (is_set) {
      const VA v = mask_va(arch_, out_args[1]);
      tls_values_[idx] = v;
      if (idx < 64) write_ptr(teb_tls_va(idx), v);
      return ok(1);
    }
    tls_allocated_[idx] = false;
    tls_values_[idx] = 0;
    if (idx < 64) write_ptr(teb_tls_va(idx), 0);
    return ok(1);
  }
  if (api == "InitializeCriticalSection" || api == "RtlInitializeCriticalSection" ||
      api == "InitializeCriticalSectionAndSpinCount" || api == "InitializeCriticalSectionEx") {
    const uint32_t n =
        (api == "InitializeCriticalSectionEx") ? 3u : (api == "InitializeCriticalSectionAndSpinCount" ? 2u : 1u);
    stdcall_n(n);
    if (out_args[0] != 0) {
      std::array<uint8_t, 40> z{};
      mem_.write(mask_va(arch_, out_args[0]), z.data(), is64 ? 40 : 24);
    }
    return ok(n == 1 ? 0 : 1);
  }
  if (api == "EnterCriticalSection" || api == "RtlEnterCriticalSection" || api == "LeaveCriticalSection" ||
      api == "RtlLeaveCriticalSection" || api == "DeleteCriticalSection" || api == "AcquireSRWLockExclusive" ||
      api == "AcquireSRWLockShared" || api == "ReleaseSRWLockExclusive" || api == "ReleaseSRWLockShared") {
    stdcall_n(1);
    return ok(0);
  }
  if (api == "TryEnterCriticalSection") {
    stdcall_n(1);
    return ok(1);
  }
  if (api == "EncodePointer" || api == "RtlEncodePointer" || api == "DecodePointer" || api == "RtlDecodePointer") {
    stdcall_n(1);
    return ok(mask_va(arch_, out_args[0] ^ pointer_cookie(arch_)));
  }

  // --- Virtual I/O & CLI / Env ---
  if (api == "GetCommandLineA") {
    stdcall_n(0);
    return ok(cmdline_a_va_);
  }
  if (api == "GetCommandLineW") {
    stdcall_n(0);
    return ok(cmdline_w_va_);
  }
  if (api == "GetEnvironmentVariableA" || api == "GetEnvironmentVariableW") {
    stdcall_n(3);
    const bool is_w = (api.back() == 'W');
    const std::string klow = normalize_key(is_w ? read_wstr_utf8(out_args[0]) : read_cstr(out_args[0]));
    const VA dst = mask_va(arch_, out_args[1]);
    const size_t cap = static_cast<size_t>(static_cast<uint32_t>(out_args[2]));
    std::optional<std::string> found;
    for (const auto& [k, v] : cfg_.env_vars) {
      if (normalize_key(k) == klow) {
        found = v;
        break;
      }
    }
    if (!found) return fail(kErrEnvNotFound);
    if (dst == 0 || cap <= found->size()) return ok(found->size() + 1);
    if (is_w) {
      auto w = utf8_to_utf16le_z(*found);
      mem_.write(dst, w.data(), w.size());
    } else mem_.write(dst, found->c_str(), found->size() + 1);
    return ok(found->size());
  }
  if (api == "GetStdHandle") {
    stdcall_n(1);
    const int32_t sid = static_cast<int32_t>(static_cast<uint32_t>(out_args[0]));
    return ok(sid == -10 ? kStdInHandle : sid == -11 ? kStdOutHandle : sid == -12 ? kStdErrHandle : inv_h);
  }
  if (api == "CreateFileA" || api == "CreateFileW") {
    stdcall_n(7);
    const std::string path = (api.back() == 'W') ? read_wstr_utf8(out_args[0]) : read_cstr(out_args[0]);
    if (path.empty()) return fail(kErrFileNotFound, inv_h);
    const std::string key = normalize_key(path);
    const uint32_t disp = static_cast<uint32_t>(out_args[4]);
    const bool exists = (vfiles_.find(key) != vfiles_.end());
    if (disp == 1) {
      if (exists) return fail(kErrFileExists, inv_h);
      vfiles_[key] = {};
    } else if (disp == 2) {
      vfiles_[key].clear();
    } else if (disp == 3) {
      if (!exists) return fail(kErrFileNotFound, inv_h);
    } else if (disp == 4) {
      if (!exists) vfiles_[key] = {};
    } else if (disp == 5) {
      if (!exists) return fail(kErrFileNotFound, inv_h);
      vfiles_[key].clear();
    } else return fail(kErrInvalidParam, inv_h);
    const uint64_t h = next_file_handle_;
    next_file_handle_ += 4;
    handles_[h] = {VirtualHandle::Kind::File, key, 0, false};
    return ok(h);
  }
  if (api == "ReadFile") {
    stdcall_n(5);
    auto it = handles_.find(mask_va(arch_, out_args[0]));
    if (it == handles_.end() || it->second.closed) return fail(kErrInvalidHandle);
    if (it->second.kind != VirtualHandle::Kind::Stdin && it->second.kind != VirtualHandle::Kind::File)
      return fail(kErrAccessDenied);
    const auto& src = (it->second.kind == VirtualHandle::Kind::File) ? vfiles_[it->second.path_key] : cfg_.stdin_bytes;
    size_t& cur = (it->second.kind == VirtualHandle::Kind::File) ? it->second.cursor : stdin_cursor_;
    const size_t n = std::min<size_t>(static_cast<uint32_t>(out_args[2]), cur < src.size() ? src.size() - cur : 0);
    if (n > 0 && out_args[1] != 0) mem_.write(mask_va(arch_, out_args[1]), src.data() + cur, n);
    cur += n;
    if (out_args[3] != 0) {
      const uint32_t n32 = static_cast<uint32_t>(n);
      mem_.write(mask_va(arch_, out_args[3]), &n32, 4);
    }
    return ok(1);
  }
  if (api == "WriteFile") {
    stdcall_n(5);
    auto it = handles_.find(mask_va(arch_, out_args[0]));
    if (it == handles_.end() || it->second.closed) return fail(kErrInvalidHandle);
    const size_t count = std::min<size_t>(static_cast<uint32_t>(out_args[2]), kMaxGuestCopyBytes);
    std::vector<uint8_t> tmp(count);
    if (count > 0 &&
        (out_args[1] == 0 || mem_.read(mask_va(arch_, out_args[1]), tmp.data(), count) != KARYO_UC_ERR_OK)) {
      return fail(kErrInvalidParam);
    }
    if (!write_to_sink(out_args[0], tmp, false)) return fail(kErrAccessDenied);
    if (out_args[3] != 0) {
      const uint32_t n32 = static_cast<uint32_t>(count);
      mem_.write(mask_va(arch_, out_args[3]), &n32, 4);
    }
    return ok(1);
  }
  if (api == "CloseHandle") {
    stdcall_n(1);
    auto it = handles_.find(mask_va(arch_, out_args[0]));
    if (it == handles_.end() || it->second.closed) return fail(kErrInvalidHandle);
    it->second.closed = true;
    return ok(1);
  }
  if (api == "GetFileSize" || api == "GetFileSizeEx") {
    stdcall_n(2);
    auto it = handles_.find(mask_va(arch_, out_args[0]));
    if (it == handles_.end() || it->second.closed) {
      return fail(kErrInvalidHandle, api == "GetFileSize" ? std::numeric_limits<uint32_t>::max() : 0);
    }
    const uint64_t sz = (it->second.kind == VirtualHandle::Kind::File)
                            ? vfiles_[it->second.path_key].size()
                            : (it->second.kind == VirtualHandle::Kind::Stdin ? cfg_.stdin_bytes.size() : 0);
    if (api == "GetFileSizeEx") {
      if (out_args[1] != 0) mem_.write(mask_va(arch_, out_args[1]), &sz, 8);
      return ok(1);
    }
    if (out_args[1] != 0) {
      const uint32_t hi = static_cast<uint32_t>(sz >> 32);
      mem_.write(mask_va(arch_, out_args[1]), &hi, 4);
    }
    return ok(static_cast<uint32_t>(sz));
  }
  if (api == "SetFilePointer") {
    stdcall_n(4);
    auto it = handles_.find(mask_va(arch_, out_args[0]));
    if (it == handles_.end() || it->second.closed) return fail(kErrInvalidHandle, std::numeric_limits<uint32_t>::max());
    int64_t delta = static_cast<int32_t>(static_cast<uint32_t>(out_args[1]));
    if (out_args[2] != 0) {
      int32_t hi = 0;
      if (mem_.read(mask_va(arch_, out_args[2]), &hi, 4) == KARYO_UC_ERR_OK) {
        delta = (static_cast<int64_t>(hi) << 32) | static_cast<uint32_t>(out_args[1]);
      }
    }
    const uint32_t method = static_cast<uint32_t>(out_args[3]);
    int64_t base = 0;
    if (method == 1)
      base = static_cast<int64_t>(it->second.kind == VirtualHandle::Kind::Stdin ? stdin_cursor_ : it->second.cursor);
    else if (method == 2) {
      base = static_cast<int64_t>(it->second.kind == VirtualHandle::Kind::File ? vfiles_[it->second.path_key].size()
                                                                               : cfg_.stdin_bytes.size());
    }
    const uint64_t pos = static_cast<uint64_t>(std::max<int64_t>(0, base + delta));
    if (it->second.kind == VirtualHandle::Kind::Stdin) stdin_cursor_ = static_cast<size_t>(pos);
    else it->second.cursor = static_cast<size_t>(pos);
    if (out_args[2] != 0) {
      const uint32_t hi = static_cast<uint32_t>(pos >> 32);
      mem_.write(mask_va(arch_, out_args[2]), &hi, 4);
    }
    return ok(static_cast<uint32_t>(pos));
  }

  // --- Lean CRT alloc / mem / str / stdio (all __cdecl) ---
  if (api == "malloc") {
    cdecl_n(1);
    return ok(heap_alloc(default_heap_handle_, static_cast<size_t>(out_args[0]), false));
  }
  if (api == "calloc") {
    cdecl_n(2);
    const size_t num = static_cast<size_t>(out_args[0]), sz = static_cast<size_t>(out_args[1]);
    return ok((num != 0 && sz > std::numeric_limits<size_t>::max() / num)
                  ? 0
                  : heap_alloc(default_heap_handle_, num * sz, true));
  }
  if (api == "realloc") {
    cdecl_n(2);
    if (out_args[0] != 0 && out_args[1] == 0) {
      heap_free(default_heap_handle_, out_args[0]);
      return ok(0);
    }
    return ok(heap_realloc(default_heap_handle_, out_args[0], static_cast<size_t>(out_args[1]), false));
  }
  if (api == "free") {
    cdecl_n(1);
    heap_free(default_heap_handle_, out_args[0]);
    return ok(0);
  }
  if (api == "memcpy" || api == "memmove") {
    cdecl_n(3);
    const VA dst = mask_va(arch_, out_args[0]), src = mask_va(arch_, out_args[1]);
    const size_t n = std::min<size_t>(static_cast<size_t>(out_args[2]), kMaxGuestCopyBytes);
    if (n > 0 && dst != 0 && src != 0) {
      std::vector<uint8_t> tmp(n);
      if (mem_.read(src, tmp.data(), n) == KARYO_UC_ERR_OK) mem_.write(dst, tmp.data(), n);
    }
    return ok(dst);
  }
  if (api == "memset") {
    cdecl_n(3);
    const VA dst = mask_va(arch_, out_args[0]);
    const size_t n = std::min<size_t>(static_cast<size_t>(out_args[2]), kMaxGuestCopyBytes);
    if (n > 0 && dst != 0) {
      std::vector<uint8_t> tmp(n, static_cast<uint8_t>(out_args[1]));
      mem_.write(dst, tmp.data(), n);
    }
    return ok(dst);
  }
  if (api == "memcmp") {
    cdecl_n(3);
    const VA a = mask_va(arch_, out_args[0]), b = mask_va(arch_, out_args[1]);
    const size_t n = std::min<size_t>(static_cast<size_t>(out_args[2]), kMaxGuestCopyBytes);
    int cmp = 0;
    if (n > 0 && a != 0 && b != 0) {
      std::vector<uint8_t> ba(n), bb(n);
      if (mem_.read(a, ba.data(), n) == KARYO_UC_ERR_OK && mem_.read(b, bb.data(), n) == KARYO_UC_ERR_OK) {
        for (size_t i = 0; i < n; ++i) {
          if (ba[i] != bb[i]) {
            cmp = (ba[i] < bb[i]) ? -1 : 1;
            break;
          }
        }
      }
    }
    return ok(static_cast<uint32_t>(cmp));
  }
  if (api == "strlen" || api == "wcslen") {
    cdecl_n(1);
    const VA s = mask_va(arch_, out_args[0]);
    const size_t u = (api == "wcslen") ? 2 : 1;
    size_t len = 0;
    while (s != 0 && len < kMaxGuestCopyBytes / u) {
      uint16_t ch = 0;
      if (mem_.read(mask_va(arch_, s + len * u), &ch, u) != KARYO_UC_ERR_OK || ch == 0) break;
      ++len;
    }
    return ok(len);
  }
  if (api == "strcmp" || api == "strncmp") {
    cdecl_n(api == "strncmp" ? 3u : 2u);
    const VA a = mask_va(arch_, out_args[0]), b = mask_va(arch_, out_args[1]);
    const size_t lim =
        (api == "strncmp") ? std::min<size_t>(static_cast<size_t>(out_args[2]), kMaxGuestCopyBytes) : 65536;
    int cmp = 0;
    for (size_t i = 0; i < lim; ++i) {
      uint8_t ca = 0, cb = 0;
      if (a != 0) mem_.read(mask_va(arch_, a + i), &ca, 1);
      if (b != 0) mem_.read(mask_va(arch_, b + i), &cb, 1);
      if (ca != cb) {
        cmp = (ca < cb) ? -1 : 1;
        break;
      }
      if (ca == 0) break;
    }
    return ok(static_cast<uint32_t>(cmp));
  }
  if (api == "strcpy") {
    cdecl_n(2);
    const VA dst = mask_va(arch_, out_args[0]);
    const std::string s = read_cstr(out_args[1], 65536);
    if (dst != 0) mem_.write(dst, s.c_str(), s.size() + 1);
    return ok(dst);
  }
  if (api == "strncpy") {
    cdecl_n(3);
    const VA dst = mask_va(arch_, out_args[0]);
    const size_t n = std::min<size_t>(static_cast<size_t>(out_args[2]), kMaxGuestCopyBytes);
    if (dst != 0 && n > 0) {
      const std::string s = read_cstr(out_args[1], n);
      std::vector<uint8_t> out(n, 0);
      if (!s.empty()) std::memcpy(out.data(), s.data(), std::min(s.size(), n));
      mem_.write(dst, out.data(), n);
    }
    return ok(dst);
  }
  if (api == "puts") {
    cdecl_n(1);
    const std::string s = read_cstr(out_args[0], 65536);
    stdout_bytes_.insert(stdout_bytes_.end(), s.begin(), s.end());
    stdout_bytes_.push_back(static_cast<uint8_t>('\n'));
    return ok(0);
  }
  if (api == "putchar") {
    cdecl_n(1);
    uint8_t ch = static_cast<uint8_t>(out_args[0]);
    stdout_bytes_.push_back(ch);
    return ok(ch);
  }
  if (api == "getchar") {
    cdecl_n(0);
    return ok(stdin_cursor_ < cfg_.stdin_bytes.size() ? cfg_.stdin_bytes[stdin_cursor_++]
                                                      : std::numeric_limits<uint32_t>::max());
  }
  if (api == "fgets") {
    cdecl_n(3);
    const VA dst = mask_va(arch_, out_args[0]);
    const int n = static_cast<int>(static_cast<uint32_t>(out_args[1]));
    if (dst == 0 || n <= 0) return ok(0);
    const std::vector<uint8_t>* src_vec = nullptr;
    size_t* cur = nullptr;
    get_read_stream(out_args[2], src_vec, cur);
    std::vector<uint8_t> line;
    const size_t max_ch = static_cast<size_t>(n - 1);
    while (line.size() < max_ch && *cur < src_vec->size()) {
      const uint8_t ch = (*src_vec)[(*cur)++];
      line.push_back(ch);
      if (ch == '\n') break;
    }
    if (line.empty() && max_ch > 0) return ok(0);
    line.push_back(0);
    mem_.write(dst, line.data(), line.size());
    return ok(dst);
  }
  if (api == "fread") {
    cdecl_n(4);
    const VA dst = mask_va(arch_, out_args[0]);
    const size_t esz = static_cast<size_t>(out_args[1]), cnt = static_cast<size_t>(out_args[2]);
    if (dst == 0 || esz == 0 || cnt == 0 || esz > kMaxGuestCopyBytes / cnt) return ok(0);
    const std::vector<uint8_t>* src_vec = nullptr;
    size_t* cur = nullptr;
    get_read_stream(out_args[3], src_vec, cur);
    const size_t got = std::min(esz * cnt, *cur < src_vec->size() ? src_vec->size() - *cur : 0);
    if (got > 0) mem_.write(dst, src_vec->data() + *cur, got);
    *cur += got;
    return ok(got / esz);
  }
  if (api == "fwrite") {
    cdecl_n(4);
    const VA src = mask_va(arch_, out_args[0]);
    const size_t esz = static_cast<size_t>(out_args[1]), cnt = static_cast<size_t>(out_args[2]);
    if (src == 0 || esz == 0 || cnt == 0 || esz > kMaxGuestCopyBytes / cnt) return ok(0);
    std::vector<uint8_t> tmp(esz * cnt);
    if (mem_.read(src, tmp.data(), tmp.size()) != KARYO_UC_ERR_OK) return ok(0);
    write_to_sink(out_args[3], tmp, true);
    return ok(cnt);
  }

  if (auto sig = lookup_win32_api(api); sig && sig->has_known_arity()) grab(std::min<uint32_t>(sig->num_args, 6u));
  return false;
}

}  // namespace karyo::emu_detail
