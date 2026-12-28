#include <karyo/coff_symbols.hpp>

#include <charconv>

namespace karyo {

namespace {

std::optional<VA> parse_hex_va(std::string_view hex_part) {
  if (hex_part.empty()) {
    return std::nullopt;
  }
  uint64_t val = 0;
  const char* begin = hex_part.data();
  const char* end = begin + hex_part.size();
  auto [ptr, ec] = std::from_chars(begin, end, val, 16);
  if (ec == std::errc{} && ptr == end) {
    return static_cast<VA>(val);
  }
  return std::nullopt;
}

}  // namespace

DemangledCoffSymbol demangle_coff_symbol(std::string_view raw, Arch arch) {
  DemangledCoffSymbol out;
  static constexpr std::string_view kImpPrefix("__imp_");
  if (raw.starts_with(kImpPrefix)) {
    raw.remove_prefix(kImpPrefix.size());
    out.had_imp_prefix = true;
  }

  // Windows __vectorcall decoration (`<name>@@<arg_bytes>`) applies on both x86-64 and x86-32
  // with no leading underscore. Keep `stack_bytes = std::nullopt` because `@@N` counts register
  // arguments too and must never be treated as x86 stdcall stack-cleanup bytes.
  if (size_t vc_at = raw.rfind("@@"); vc_at != std::string_view::npos && vc_at > 0 && vc_at + 2 < raw.size()) {
    std::string_view suffix = raw.substr(vc_at + 2);
    uint32_t arg_bytes = 0;
    bool valid = true;
    for (char c : suffix) {
      if (c < '0' || c > '9') {
        valid = false;
        break;
      }
      arg_bytes = arg_bytes * 10u + static_cast<uint32_t>(c - '0');
      if (arg_bytes > 0xFFFFu) {
        valid = false;
        break;
      }
    }
    if (valid) {
      out.is_vectorcall = true;
      out.vectorcall_arg_bytes = arg_bytes;
      out.base_name = std::string(raw.substr(0, vc_at));
      return out;
    }
  }

  if (arch == Arch::X86 && !raw.empty()) {
    static constexpr std::string_view kKaryoPrefix("__karyo_");
    if (raw.front() == '@') {
      out.is_fastcall = true;
      raw.remove_prefix(1);
    } else if (raw.front() == '_' && !raw.starts_with(kKaryoPrefix)) {
      raw.remove_prefix(1);
    }

    if (size_t at = raw.rfind('@'); at != std::string_view::npos && at > 0 && at + 1 < raw.size()) {
      std::string_view suffix = raw.substr(at + 1);
      uint32_t stack_bytes = 0;
      bool valid = true;
      for (char c : suffix) {
        if (c < '0' || c > '9') {
          valid = false;
          break;
        }
        stack_bytes = stack_bytes * 10u + static_cast<uint32_t>(c - '0');
        if (stack_bytes > 0xFFFFu) {
          valid = false;
          break;
        }
      }
      if (valid) {
        out.stack_bytes = stack_bytes;
        raw = raw.substr(0, at);
      }
    }
  }

  out.base_name = std::string(raw);
  return out;
}

std::optional<VA> parse_karyo_va_symbol(std::string_view raw, Arch arch) {
  const std::string demangled = demangle_coff_symbol(raw, arch).base_name;
  const std::string_view clean(demangled);
  static constexpr std::string_view kVaPrefix("__karyo_va_");
  static constexpr std::string_view kSubPrefix("sub_");

  if (clean.starts_with(kVaPrefix)) {
    if (auto va = parse_hex_va(clean.substr(kVaPrefix.size()))) {
      return va;
    }
  }
  if (clean.starts_with(kSubPrefix)) {
    const std::string_view hex_part = clean.substr(kSubPrefix.size());
    if (hex_part.size() >= 4) {
      if (auto va = parse_hex_va(hex_part)) {
        return va;
      }
    }
  }
  return std::nullopt;
}

std::optional<std::string> parse_karyo_iat_symbol(std::string_view raw, Arch arch) {
  const std::string demangled = demangle_coff_symbol(raw, arch).base_name;
  const std::string_view clean(demangled);
  static constexpr std::string_view kIatPrefix("__karyo_iat_");

  if (clean.starts_with(kIatPrefix) && clean.size() > kIatPrefix.size()) {
    return std::string(clean.substr(kIatPrefix.size()));
  }
  return std::nullopt;
}

}  // namespace karyo
