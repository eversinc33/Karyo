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


def test_emulate_original_machine_code_and_branch():
    text = lift(BRANCH)
    assert emulate_projection(text, args=(0, 4))['return'] == 0
    assert emulate_projection(text, args=(8, 4))['return'] == 12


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
