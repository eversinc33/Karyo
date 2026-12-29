"""Opt-in bounded numeric checks of offline-emitted ARM projection machine code.

Only verified projection .text and a private stack are mapped. Target samples,
IR, external calls and JIT compilation are never execution inputs.
"""

from io import BytesIO

_CODE_BASE = 0x10000
_RETURN = 0x30000
_STACK_BASE = 0x100000
_PAGE = 4096
_TRIPLES = {'aarch64-linux-android': (64, 'EM_AARCH64'),
            'armv7-linux-androideabi': (32, 'EM_ARM'),
            'thumbv7-linux-androideabi': (32, 'EM_ARM')}


def _imports():
    try:
        import unicorn
        from unicorn import arm64_const, arm_const
    except ImportError as exc:
        raise ValueError('Unicorn emulation requires unicorn: python -m pip install ".[arm-emu]"') from exc
    try:
        from llvmlite import binding
    except ImportError as exc:
        raise ValueError('Unicorn emulation requires llvmlite: python -m pip install ".[arm-emu]"') from exc
    return unicorn, arm64_const, arm_const, binding


def _verify(text, llvm):
    if not isinstance(text, str) or '\0' in text or len(text) > 16 * 1024 * 1024:
        raise ValueError('expected bounded textual LLVM IR')
    try:
        with llvm.create_context() as context, llvm.parse_assembly(text, context) as module:
            module.verify()
            functions = [fn for fn in module.functions if not fn.is_declaration]
            if len(functions) != 1 or list(module.global_variables):
                raise ValueError('expected one integer projection without globals')
            fn = functions[0]
            signature = fn.global_value_type
            triple = str(module.triple)
            if triple not in _TRIPLES:
                raise ValueError(f'unsupported ARM triple: {triple}')
            width = _TRIPLES[triple][0]
            args = list(fn.arguments)
            if (signature.is_function_vararg or list(fn.attributes)
                    or str(signature.get_function_return()) != f'i{width}'
                    or not 2 <= len(args) <= (8 if width == 64 else 4)
                    or any(str(arg.type) != f'i{width}' or list(arg.attributes) for arg in args)):
                raise ValueError('unsupported projection signature or argument width')
            return triple, len(args), width
    except RuntimeError as exc:
        raise ValueError(f'LLVM verification failed: {exc}') from exc


def _load_text_section(object_bytes, triple):
    try:
        from elftools.common.exceptions import ELFError
        from elftools.elf.elffile import ELFFile
        from elftools.elf.relocation import RelocationSection
    except ImportError as exc:
        raise ValueError('Unicorn numeric emission requires pyelftools: install ".[arm-emu]"') from exc
    try:
        elf = ELFFile(BytesIO(object_bytes))
        width, machine = _TRIPLES[triple]
        if (not elf.little_endian or elf.elfclass != width
                or elf['e_type'] != 'ET_REL' or elf['e_machine'] != machine):
            raise ValueError('emitted object architecture mismatch')
        text = elf.get_section_by_name('.text')
        if text is None or not text.data() or text['sh_addr'] != 0 or text['sh_flags'] & 7 != 6:
            raise ValueError('emitted object has no supported .text section')
        text_index = elf.get_section_index('.text')
        for section in elf.iter_sections():
            if (isinstance(section, RelocationSection) and section['sh_info'] == text_index
                    and section.num_relocations()):
                raise ValueError('emitted object requires relocation')
            metadata = section.name in ('.eh_frame', '.ARM.exidx', '.ARM.extab') and not section['sh_flags'] & 5
            if section.name != '.text' and not metadata and section['sh_flags'] & 2 and section['sh_size']:
                raise ValueError('emitted object requires external allocated data')
        return text.data()
    except (ELFError, IndexError, TypeError) as exc:
        raise ValueError(f'invalid emitted ELF object: {exc}') from exc


def _emit_machine_code(text, triple):
    from .projection import emit_android_object
    return _load_text_section(emit_android_object(text), triple)


def emulate_projection(llvm_ir: str, *, args=(), max_instructions=4096, stack_size=None,
                       stdin=()) -> dict:
    """Check one offline-emitted projection until a balanced architectural return.

    The instruction budget is a hard ceiling, not evidence of completion.
    Input-dependent memory reads are not part of an integer return projection.
    """
    if type(max_instructions) is not int or not 1 <= max_instructions <= 100_000:
        raise ValueError('max_instructions must be an integer in 1..100000')
    if stack_size is None:
        stack_size = _PAGE
    if type(stack_size) is not int or not _PAGE <= stack_size <= 65536:
        raise ValueError('stack_size must be an integer in 4096..65536')
    try:
        values, input_values = tuple(args), tuple(stdin)
    except TypeError as exc:
        raise ValueError('args and stdin must be integer sequences') from exc
    if input_values:
        raise ValueError('stdin reads are unsupported for integer return projections')
    uc_mod, arm64, arm, llvm = _imports()
    triple, argc, width = _verify(llvm_ir, llvm)
    if len(values) != argc:
        raise ValueError(f'expected {argc} argument values')
    if any(type(value) is not int or not 0 <= value < (1 << width) for value in values):
        raise ValueError(f'argument value outside i{width}')
    payload = _emit_machine_code(llvm_ir, triple)
    if len(payload) > 65536:
        raise ValueError('projection code exceeds mapped private range')
    wide = width == 64
    thumb = triple.startswith('thumb')
    arch = uc_mod.UC_ARCH_ARM64 if wide else uc_mod.UC_ARCH_ARM
    mode = uc_mod.UC_MODE_THUMB if thumb else uc_mod.UC_MODE_ARM
    uc = uc_mod.Uc(arch, mode)
    code_size = (len(payload) + _PAGE - 1) & -_PAGE
    uc.mem_map(_CODE_BASE, code_size, uc_mod.UC_PROT_READ | uc_mod.UC_PROT_EXEC)
    uc.mem_write(_CODE_BASE, payload)
    uc.mem_map(_RETURN, _PAGE, uc_mod.UC_PROT_READ | uc_mod.UC_PROT_EXEC)
    uc.mem_map(_STACK_BASE, (stack_size + _PAGE - 1) & -_PAGE, uc_mod.UC_PROT_READ | uc_mod.UC_PROT_WRITE)
    sp = (_STACK_BASE + stack_size) & -16
    sp_reg = arm64.UC_ARM64_REG_SP if wide else arm.UC_ARM_REG_SP
    pc_reg = arm64.UC_ARM64_REG_PC if wide else arm.UC_ARM_REG_PC
    lr_reg = arm64.UC_ARM64_REG_LR if wide else arm.UC_ARM_REG_LR
    uc.reg_write(sp_reg, sp)
    uc.reg_write(lr_reg, _RETURN | int(thumb))
    registers = arm64 if wide else arm
    prefix = 'UC_ARM64_REG_X' if wide else 'UC_ARM_REG_R'
    for index, value in enumerate(values):
        uc.reg_write(getattr(registers, f'{prefix}{index}'), value)
    failures = []
    instructions = 0

    def fail(message):
        failures.append(message)
        uc.emu_stop()

    def on_code(instance, address, size, user_data):
        nonlocal instructions
        if not _CODE_BASE <= address < address + size <= _CODE_BASE + len(payload):
            fail(f'unmapped projection instruction at {address:#x}')
            return
        instructions += 1

    def on_memory(instance, access, address, size, value, user_data):
        in_stack = _STACK_BASE <= address < address + size <= _STACK_BASE + stack_size
        in_text = _CODE_BASE <= address < address + size <= _CODE_BASE + len(payload)
        if not in_stack and not (access == uc_mod.UC_MEM_READ and in_text):
            fail(f'unmapped projection memory access at {address:#x}')

    hooks = []
    try:
        hooks.append(uc.hook_add(uc_mod.UC_HOOK_CODE, on_code))
        hooks.append(uc.hook_add(uc_mod.UC_HOOK_MEM_READ | uc_mod.UC_HOOK_MEM_WRITE, on_memory))
        uc.emu_start(_CODE_BASE | int(thumb), _RETURN, count=max_instructions)
        if failures:
            raise ValueError(failures[0])
        if uc.reg_read(pc_reg) & ~int(thumb) != _RETURN:
            raise ValueError('instruction budget exhausted before projection return')
        if uc.reg_read(sp_reg) != sp:
            raise ValueError('projection returned with an unbalanced private stack')
        result = uc.reg_read(getattr(registers, f'{prefix}0')) & ((1 << width) - 1)
        return {'status': 'ok', 'return': result, 'bits': width, 'instructions': instructions}
    except uc_mod.UcError as exc:
        raise ValueError(f'Unicorn emulation failed: {exc}') from exc
    finally:
        for hook in hooks:
            uc.hook_del(hook)
