"""Bounded AArch64 control flow, checked by LLVM folding only."""

import pytest

pytest.importorskip('pypcode')
llvm = pytest.importorskip('llvmlite.binding')
from karyo_android.arm_lift import lift_arm
from llvm_checks import folded_return


# mov x0,0; mov x2,3; loop: add x0,x0,7; subs x2,x2,1; b.ne loop; ret
COUNT = '000080d2 620080d2 001c0091 420400f1 c1ffff54 c0035fd6'
# mov x0,7; mov x2,0; dispatch: cbnz x2,done; add x0,x0,5; mov x2,1;
# b dispatch; done: add x0,x0,30; ret
STATE = 'e00080d2 020080d2 820000b5 00140091 220080d2 fdffff17 00780091 c0035fd6'
# mov w2,2; loop: cbz x0,skip; add x1,x1,1; b join; skip: add x1,x1,2;
# join: subs w2,w2,1; b.ne loop; mov x0,x1; ret
BRANCH_LOOP = '42008052 600000b4 21040091 02000014 21080091 42040071 61ffff54 e00301aa c0035fd6'


def lift(code, **options):
    data = bytes.fromhex(code)
    listing = [dict(mode=None, va=0x1100 + i, size=4, file_offset=i) for i in range(0, len(data), 4)]
    return lift_arm(data, 'arm64-v8a', listing, **options)


def fold_values(text, values):
    args = ', '.join(f'i64 {value}' for value in values)
    caller = f'''define i64 @oracle() {{
      %value = call i64 @karyo_1100({args})
      ret i64 %value
    }}'''
    with llvm.parse_assembly(text + caller) as module:
        module.get_function('karyo_1100').linkage = 'internal'
        return folded_return(module, 'oracle')


@pytest.mark.parametrize('code,visits,expected', [
    (COUNT, 3, 21),
    (COUNT.replace('620080d2', '020880d2'), 64, 448),
    (STATE, 2, 42),
    # Never take this backedge: mov x0,0; cbnz x0,.; ret
    ('000080d2 000000b5 c0035fd6', 1, 0),
])
def test_exact_visit_limit(code, visits, expected):
    text = lift(code, unroll=visits)
    assert 'br i1' not in text
    module = llvm.parse_assembly(text)
    for block in module.get_function('karyo_1100').blocks:
        assert '!karyo.va' in str(list(block.instructions)[-1])
    assert folded_return(module, 'karyo_1100') == expected
    with pytest.raises(ValueError, match='loops|visit limit'):
        lift(code, unroll=visits - 1)


def test_constant_control_keeps_symbolic_data():
    # mov w2,3; loop: add x0,x0,x1; subs w2,w2,1; b.ne loop; ret
    text = lift('62008052 0000018b 42040071 c1ffff54 c0035fd6', unroll=3)
    caller = '''define i64 @check() {
      %value = call i64 @karyo_1100(i64 7, i64 11)
      ret i64 %value
    }'''
    with llvm.parse_assembly(text + caller) as module:
        module.get_function('karyo_1100').linkage = 'internal'
        assert folded_return(module, 'check') == 40


def test_default_rejects_loops():
    with pytest.raises(ValueError, match='loops'):
        lift(COUNT)


@pytest.mark.parametrize('bad', [False, True, None, '2', 1.0, -1, 65])
def test_invalid_limit_even_without_cycles(bad):
    with pytest.raises(ValueError, match='unroll'):
        lift('c0035fd6', unroll=bad)


def test_acyclic_symbolic_branch_keeps_ssa():
    code = '400000b4 2000008b c0035fd6'  # cbz x0,done; add x0,x1,x0; done: ret
    original = lift(code)
    assert 'phi i64' in original
    assert lift(code, unroll=1) == original


def test_path_split_constant_loop_with_symbolic_branch():
    with pytest.raises(ValueError, match='constant branch'):
        lift(BRANCH_LOOP, unroll=2)
    text = lift(BRANCH_LOOP, unroll=2, path_split=True)
    assert 'br i1' in text
    assert fold_values(text, (0, 10)) == 14
    assert fold_values(text, (1, 10)) == 12
    assert fold_values(text, (0, 0)) == 4


def test_path_split_rejects_unbounded_self_loop():
    with pytest.raises(ValueError, match='visit limit'):
        lift('000000b5 c0035fd6', unroll=2, path_split=True)


@pytest.mark.parametrize('bad', [None, 'yes', 1])
def test_path_split_requires_boolean(bad):
    with pytest.raises(ValueError, match='path_split'):
        lift(BRANCH_LOOP, unroll=2, path_split=bad)


def test_path_split_requires_unroll():
    with pytest.raises(ValueError, match='unroll'):
        lift(BRANCH_LOOP, path_split=True)
    with pytest.raises(ValueError, match='constant branch'):
        lift(BRANCH_LOOP, unroll=2, path_split=False)


@pytest.mark.parametrize('code,reason', [
    ('00000014', 'visit limit'),  # b .
    ('200080d2 000000b5 c0035fd6', 'visit limit'),  # syntactic exit, always taken backedge
    ('000000b5 c0035fd6', 'constant branch'),  # input-dependent cbnz x0,.
    ('020000b5 c0035fd6', 'unknown input'),  # cbnz x2,. with no definition
    (COUNT.replace('c0035fd6', 'ff4300d1 c0035fd6'), 'unbalanced stack'),
    (COUNT.replace('c0035fd6', '1e0080d2 c0035fd6'), 'return address'),
    (COUNT.replace('c0035fd6', '000040f9 c0035fd6'), 'private stack'),
    (COUNT.replace('c0035fd6', ''), 'outside listing'),
    ('01000014' * 16 + 'f0ffff17', 'global budget'),  # 17 blocks x 64 visits
])
def test_no_partial_result(code, reason):
    with pytest.raises(ValueError, match=reason):
        lift(code, unroll=64)
