"""Optional Unicorn bounded emulation of compiled Android ARM return projections.

Executes only machine code emitted from a verified LLVM integer projection by
the existing offline LLVM backend. Target sample bytes, external calls,
unmapped memory and unbounded execution are never executed.
"""

_LIMITS = {
    'aarch64-linux-android': (0x1000, 0x10000, 0x30, 0x1f),
    'armv7-linux-androideabi': (0x1000, 0x10000, 0x0, 0xe),
    'thumbv7-linux-androideabi': (0x1000, 0x10000, 0x0, 0xe),
}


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


def _verify(text):
    from llvmlite import binding as llvm
    try:
        with llvm.create_context() as context, llvm.parse_assembly(text, context) as module:
            module.verify()
            functions = [fn for fn in module.functions if not fn.is_declaration]
            if len(functions) != 1 or list(module.global_variables):
                raise ValueError('expected one integer projection without globals')
            fn = functions[0]
            signature = fn.global_value_type
            if signature.is_function_vararg or list(fn.attributes):
                raise ValueError('unsupported function signature')
            return str(module.triple), [str(arg.type) for arg in fn.arguments], str(signature.get_function_return())
    except RuntimeError as exc:
        raise ValueError(f'LLVM verification failed: {exc}') from exc


def emulate_projection(llvm_ir: str, *, args=(), max_instructions=4096, stack_size=None,
                       stdin=()) -> dict:
    """Emulate a bounded ARM numeric projection and return its integer result.

    Only offline-emitted projection code is mapped. `stdin` supplies sequential
    values for input-dependent reads, otherwise private stack reads return zero.
    """
    if not isinstance(llvm_ir, str) or '\0' in llvm_ir:
        raise ValueError('expected textual LLVM IR')
    if type(max_instructions) is not int or not 1 <= max_instructions <= 100_000:
        raise ValueError('max_instructions must be an integer in 1..100000')
    if stack_size is None:
        stack_size = 4096
    elif type(stack_size) is not int or not 4096 <= stack_size <= 65536:
        raise ValueError('stack_size must be an integer in 4096..65536')
    triple, arg_types, ret_type = _verify(llvm_ir)
    if triple not in _LIMITS:
        raise ValueError(f'unsupported ARM triple: {triple}')
    uc_mod, arm64, arm, binding = _imports()
    arch = (uc_mod.UC_ARCH_ARM64 if triple == 'aarch64-linux-android' else uc_mod.UC_ARCH_ARM)
    mode = (uc_mod.UC_MODE_ARM if triple == 'aarch64-linux-android'
            else uc_mod.UC_MODE_THUMB if triple == 'thumbv7-linux-androideabi' else uc_mod.UC_MODE_ARM)
    base, _, _, _ = _LIMITS[triple]
    args = tuple(args)
    if len(args) != len(arg_types):
        raise ValueError(f'expected {len(arg_types)} argument values')
    words = []
    for value, typ in zip(args, arg_types):
        width = int(typ[1:])
        if type(value) is not int or not 0 <= value < (1 << width):
            raise ValueError(f'argument {value!r} outside {typ}')
        words.append(value)
    code_base = base
    payload = _emit_machine_code(llvm_ir, triple, binding, base)
    if len(payload) > stack_size:
        raise ValueError('projection code exceeds mapped private range')
    uc = uc_mod.Uc(arch, mode)
    uc.mem_map(base, stack_size)
    uc.mem_write(code_base, payload)
    sp = base + stack_size - 16
    uc.mem_write(sp, (0).to_bytes(8, 'little') if triple == 'aarch64-linux-android' else (0).to_bytes(4, 'little'))
    if triple == 'aarch64-linux-android':
        uc.reg_write(arm64.UC_ARM64_REG_SP, sp)
        uc.reg_write(arm64.UC_ARM64_REG_LR, base + stack_size - 8)
        for index, value in enumerate(words):
            uc.reg_write(getattr(arm64, f'UC_ARM64_REG_X{index}'), value)
    else:
        uc.reg_write(arm.UC_ARM_REG_SP, sp)
        uc.reg_write(arm.UC_ARM_REG_LR, base + stack_size - 4)
        for index, value in enumerate(words):
            uc.reg_write(getattr(arm, f'UC_ARM_REG_R{index}'), value)
    input_values = list(stdin)
    input_index = 0

    def on_read(uc_instance, access, address, size, value, user_data):
        nonlocal input_index
        if address < base or address + size > base + stack_size:
            raise ValueError(f'unmapped memory read at {address:#x}')
        if input_index < len(input_values):
            number = input_values[input_index]
            input_index += 1
            if type(number) is not int or number < 0 or number >= (1 << (8 * size)):
                raise ValueError('stdin value outside read width')
            uc_instance.mem_write(address, number.to_bytes(size, 'little'))

    def on_write(uc_instance, access, address, size, value, user_data):
        if address < base or address + size > base + stack_size:
            raise ValueError(f'unmapped memory write at {address:#x}')

    def on_code(uc_instance, address, size, user_data):
        if address < base or address + size > base + stack_size:
            raise ValueError(f'unmapped instruction at {address:#x}')

    uc.hook_add(uc_mod.UC_HOOK_MEM_READ, on_read)
    uc.hook_add(uc_mod.UC_HOOK_MEM_WRITE, on_write)
    uc.hook_add(uc_mod.UC_HOOK_CODE, on_code)
    start = code_base | 1 if triple == 'thumbv7-linux-androideabi' else code_base
    try:
        uc.emu_start(start, base + stack_size - 8, count=max_instructions)
    except uc_mod.UcError as exc:
        raise ValueError(f'Unicorn emulation failed: {exc}') from exc
    if triple == 'aarch64-linux-android':
        result = uc.reg_read(arm64.UC_ARM64_REG_X0)
    else:
        result = uc.reg_read(arm.UC_ARM_REG_R0) & 0xffffffff
    width = int(ret_type[1:])
    return {'status': 'ok', 'return': result & ((1 << width) - 1), 'bits': width,
            'instructions': max_instructions}


def _emit_machine_code(text, triple, binding, base):
    try:
        from _karyo_native import emit_android_object
    except ImportError as exc:
        raise ValueError('Unicorn numeric code emission requires a matching _karyo_native build with '
                         'emit_android_object, or pass code_bytes') from exc
    try:
        object_bytes = bytes(emit_android_object(text))
    except RuntimeError as exc:
        raise ValueError(f'numeric code emission failed: {exc}') from exc
    return _load_text_section(object_bytes, base)


def _load_text_section(object_bytes, base):
    """Read a minimal little-endian ELF .text section without external tools."""
    if object_bytes[:4] != b'\x7fELF':
        raise ValueError('emitted object is not ELF')
    wide = object_bytes[4] == 2
    if not wide:
        raise ValueError('only 64-bit ELF numeric sections are supported')
    e_shoff = int.from_bytes(object_bytes[40:48], 'little')
    e_shentsize = int.from_bytes(object_bytes[58:60], 'little')
    e_shnum = int.from_bytes(object_bytes[60:62], 'little')
    e_shstrndx = int.from_bytes(object_bytes[62:64], 'little') or 0

    def shdr(index):
        off = e_shoff + index * e_shentsize
        return {
            'name': int.from_bytes(object_bytes[off:off + 4], 'little'),
            'offset': int.from_bytes(object_bytes[off + 24:off + 32], 'little'),
            'size': int.from_bytes(object_bytes[off + 32:off + 40], 'little'),
        }

    strtab = shdr(e_shstrndx)
    names = object_bytes[strtab['offset']:strtab['offset'] + strtab['size']]
    for index in range(e_shnum):
        sh = shdr(index)
        name = names[sh['name']:names.find(b'\0', sh['name'])]
        if name == b'.text':
            return object_bytes[sh['offset']:sh['offset'] + sh['size']]
    raise ValueError('emitted object has no .text section')
