"""Static rendering checks. No target or IR execution."""

import pytest

pytest.importorskip('llvmlite.binding')
from karyo_android.arm_pseudocode import render_pseudocode as render  # noqa: E402


@pytest.mark.parametrize('fixture,mode,expected', [
    ('A64', None, ' + '), ('ARM', 'arm', ' + '), ('THUMB', 'thumb', ' + '),
    ('CSEL', None, 'if ('), ('CBZ', None, 'if ('),
])
def test_lifted_projection(fixture, mode, expected):
    pytest.importorskip('pypcode')
    import test_arm_lift
    from test_elf import image, read_elf

    machine, bits, reg = (40, 32, 'r') if mode else (183, 64, 'x')
    data = image(machine, bits, getattr(test_arm_lift, fixture))
    ir = read_elf(data, va=0x1100, mode=mode, lift=True)['llvm_ir']
    text = render(ir)
    assert text == render(ir)
    assert f'u{bits} karyo_1100(u{bits} {reg}0, u{bits} {reg}1)' in text
    assert expected in text and 'return ' in text
    if ' phi ' in ir:
        assert 'next_v' in text


def test_parallel_copies_and_branch_order():
    text = render('''define i8 @rotate(i1 %x0) {
    start: br label %loop
    loop:
      %a = phi i8 [1, %start], [%b, %loop]
      %b = phi i8 [2, %start], [%a, %loop]
      br i1 %x0, label %done, label %loop
    done: ret i8 %a
    }''')
    assert '''if (x0) {
        goto block2;
    } else {
        u8 next_v0 = v1;
        u8 next_v1 = v0;
        v0 = next_v0;
        v1 = next_v1;
        goto block1;''' in text


def test_typed_expressions_and_names():
    text = render('''define i65 @"*/"(i32 %v0, i32 %"a-b") {
      %" = icmp eq " = icmp slt i32 %v0, -1
      %u = icmp uge i32 %v0, %"a-b"
      %c = and i1 %" = icmp eq ", %u
      %a = ashr exact i32 %v0, 2
      %b = lshr i32 %"a-b", 1
      %result = select i1 %c, i32 %a, i32 %b
      %wide = sext i32 %result to i65
      %sum = add nuw nsw i65 %wide, 5
      ret i65 %sum
    }''')
    assert 'u65 projection(u32 arg0, u32 arg1)' in text
    assert '(s32)arg0 < (s32)u32(0xffffffff)' in text
    assert '(u32)arg0 >= (u32)arg1' in text
    assert 'ashr_u32(arg0, u32(2))' in text and 'exact' in text
    assert 'lshr_u32(arg1, u32(1))' in text
    assert 'v2 ? v3 : v4' in text and 'sext_u32_u65(v5)' in text
    assert 'nuw or nsw' in text


def test_integer_intrinsic():
    text = render('''declare i32 @llvm.smax.i32(i32, i32)
    define i32 @f(i32 %x0) {
      %v = call i32 @llvm.smax.i32(i32 %x0, i32 0)
      ret i32 %v
    }''')
    assert 'llvm_smax_u32(x0, u32(0))' in text


@pytest.mark.parametrize('ir', [
    '', 'not LLVM', 'define i32 @f() { ret i64 1 }',
    'define i8 @f() { ret i8 1 } define i8 @g() { ret i8 2 }',
    'define i32 @f() { %p = alloca i32 ret i32 0 }',
    'define i32 @f() { %v = load i32, ptr null ret i32 %v }',
    'define i32 @f() { store i32 1, ptr null ret i32 0 }',
    'define i8 @f() { %v = udiv i8 8, 4 ret i8 %v }',
    'define i8 @f() { ret i8 poison }', 'define i8 @f() { ret i8 undef }',
    'define i32 @f() { ret i32 0, !unknown !0 }\n!0 = !{i32 1}',
    'declare i8 @g() define i8 @f() { %x = call i8 @g() ret i8 %x }',
    'define i8 @f() { entry: br label %end end: %x = phi i8 [1, %end] ret i8 %x }',
])
def test_invalid_or_unmodeled_ir(ir):
    with pytest.raises(ValueError):
        render(ir)
