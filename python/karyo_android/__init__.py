"""Static Android indexes with optional ARM lifting and native IR analysis."""

from .reader import Limits, analyze
from .elf_patch import patch_elf, write_patched_elf
from .projection import emit_android_object

__all__ = ['Limits', 'analyze', 'emit_android_object', 'patch_elf', 'write_patched_elf']
