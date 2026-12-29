"""Optional Unicorn bounded numeric checks for verified Android ARM projections."""

import pytest

pytest.importorskip('pypcode')
pytest.importorskip('llvmlite.binding')
pytest.importorskip('unicorn')

from karyo_android import emulate_projection
from karyo_android.elf import read_elf
from test_elf import image


# add x0,x0,x1; ret
LINEAR = bytes.fromhex('0000018b c0035fd6')
# cbz x0,done; add x0,x1,x0; done: ret
BRANCH = bytes.fromhex('400000b4 2000008b c0035fd6')
LOOP_IR = '''target triple = "aarch64-linux-android"
define i64 @karyo_1100(i64 %x0, i64 %x1) {
entry:
  br label %next
next:
  br label %next
}
'''


def lift(code, **options):
    return read_elf(image(183, 64, code), va=0x1100, lift=True, **options)['llvm_ir']


def test_emulate_emitted_projection():
    result = emulate_projection(lift(LINEAR), args=(3, 4))
    assert result['status'] == 'ok' and result['return'] == 7 and result['bits'] == 64
    assert 1 < result['instructions'] < 4096


def test_emulate_requires_a_real_return_within_budget():
    with pytest.raises(ValueError, match='instruction|budget|return'):
        emulate_projection(lift(LINEAR), args=(3, 4), max_instructions=1)


@pytest.mark.parametrize('mode,code', [
    ('arm', bytes.fromhex('010080e0 1eff2fe1')),
    ('thumb', bytes.fromhex('4018 7047')),
])
def test_emulate_32_bit_projections(mode, code):
    text = read_elf(image(40, 32, code), va=0x1100, mode=mode, lift=True)['llvm_ir']
    result = emulate_projection(text, args=(0xffffffff, 2))
    assert result['return'] == 1 and result['bits'] == 32
    assert 1 < result['instructions'] < 4096


def test_emulate_emitted_branch_projection():
    text = lift(BRANCH)
    assert emulate_projection(text, args=(0, 4))['return'] == 0
    assert emulate_projection(text, args=(8, 4))['return'] == 12


def test_emulate_exact_budget_and_invalid_memory_input():
    result = emulate_projection(lift(LINEAR), args=(3, 4), max_instructions=2, stack_size=4097)
    assert result['instructions'] == 2 and result['return'] == 7
    with pytest.raises(ValueError, match='stdin'):
        emulate_projection(lift(LINEAR), args=(3, 4), stdin=(1,))


def test_emitted_object_rejects_wrong_architecture_and_truncation():
    from karyo_android import emit_android_object
    from karyo_android.emu import _load_text_section
    obj = emit_android_object(lift(LINEAR))
    with pytest.raises(ValueError, match='architecture'):
        _load_text_section(obj, 'armv7-linux-androideabi')
    with pytest.raises(ValueError, match='ELF'):
        _load_text_section(obj[:16], 'aarch64-linux-android')


@pytest.mark.parametrize('payload,match', [
    ('00000014', 'budget'),
    ('80000058 c0035fd6', 'memory'),
    ('00001fd6', 'Unicorn|instruction'),
    ('000000f9 c0035fd6', 'Unicorn|memory'),
])
def test_emitted_code_boundaries_fail_closed(monkeypatch, payload, match):
    from karyo_android import emu
    monkeypatch.setattr(emu, '_emit_machine_code', lambda *args: bytes.fromhex(payload))
    with pytest.raises(ValueError, match=match):
        emulate_projection(lift(LINEAR), args=(0x10000, 4), max_instructions=4)


def test_emulate_rejects_invalid_options_and_unbounded_execution():
    text = lift(LINEAR)
    with pytest.raises(ValueError, match='expected 2 argument'):
        emulate_projection(text, args=(1,))
    with pytest.raises(ValueError, match='outside i64'):
        emulate_projection(text, args=(-1, 2))
    with pytest.raises(ValueError, match='max_instructions'):
        emulate_projection(text, args=(1, 2), max_instructions=0)
    with pytest.raises(ValueError, match='acyclic'):
        emulate_projection(LOOP_IR, args=(0, 0), max_instructions=3)


def test_emulate_requires_llvm_and_unicorn(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == 'unicorn':
            raise ImportError('unicorn')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', blocked)
    with pytest.raises(ValueError, match='unicorn'):
        emulate_projection(lift(LINEAR), args=(1, 2))
