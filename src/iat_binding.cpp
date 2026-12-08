#include <karyo/iat_binding.hpp>

#include <karyo/win32_abi_db.hpp>

#include <utility>

namespace karyo {

void populate_iat_bindings(const PEImage& img, std::unordered_map<VA, IATImportBinding>& synth_imports,
                           std::unordered_map<VA, IATImportBinding>& iat_imports) {
  const auto& imps = img.imports();
  for (size_t i = 0; i < imps.size(); ++i) {
    IATImportBinding b;
    b.dll = imps[i].dll;
    b.name = imps[i].name;
    b.iat_va = imps[i].iat_va;
    b.synth_va = PEImage::kSyntheticImportBase + i * PEImage::kSyntheticImportStride;
    b.stdcall_bytes = (img.arch() == Arch::X86) ? win32_stdcall_pop_bytes(imps[i].name) : 0;
    synth_imports[b.synth_va] = b;
    iat_imports[b.iat_va] = std::move(b);
  }
}

void populate_iat_bindings(const PEImage& img, LiftOptions& opts) {
  populate_iat_bindings(img, opts.synth_imports, opts.iat_imports);
}

}  // namespace karyo
