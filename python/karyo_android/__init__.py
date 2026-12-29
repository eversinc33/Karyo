"""Static Android indexes with optional ARM lifting and native IR analysis."""

from .reader import Limits, analyze
from .apk_patch import replace_apk_library
from .elf_patch import patch_elf, write_patched_elf
from .emu import emulate_projection
from .equivalence import verify_projection
from .projection import emit_android_object
from .smt import find_input_for_return, solve_projection

__all__ = ['Limits', 'analyze', 'emulate_projection', 'emit_android_object', 'find_input_for_return',
           'replace_apk_library', 'solve_projection', 'verify_projection', 'patch_elf', 'write_patched_elf']
