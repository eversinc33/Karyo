"""Optional Z3 bit-vector solving for verified Android ARM projections."""

import pytest

pytest.importorskip('pypcode')
llvm = pytest.importorskip('llvmlite.binding')
pytest.importorskip('z3')

from karyo_android import analyze, find_input_for_return, solve_projection
from karyo_android.elf import read_elf
from karyo_android.smt import render_model
from test_android import cli
from test_elf import image


# cbz x0,done; add x0,x1,x0; done: ret
BRANCH = bytes.fromhex('400000b4 2000008b c0035fd6')
# add x0,x0,x1; ret
LINEAR = bytes.fromhex('0000018b c0035fd6')
VALID_IR = '''define i64 @karyo_1100(i64 %x0, i64 %x1) {
entry:
  %a = add i64 %x0, %x1
  ret i64 %a
}
'''


def test_solve_path_constraints_and_invert_return():
    lib = read_elf(image(183, 64, BRANCH), va=0x1100, lift=True)
    text = lib['llvm_ir']
    result = solve_projection(text, constraints=['x0 == 0'])
    assert result['status'] == 'sat' and result['model']['x0'] == '0'
    assert result['bits'] == 64
    inverted = find_input_for_return(text, 12, constraints=['x1 == 4'])
    assert inverted['status'] == 'sat' and inverted['model']['x1'] == '4'
    assert int(inverted['model']['x0']) + 4 == 12
    assert 'va_1104_3' in inverted['path']
    assert solve_projection(text, constraints=['return == 12', 'x0 == 0'])['status'] == 'unsat'


def test_solve_shift_and_bitcount_intrinsics():
    text = '''define i64 @karyo_1100(i64 %x0, i64 %x1) {
entry:
  %a = lshr i64 %x0, 1
  %b = call i64 @llvm.ctpop.i64(i64 %a)
  %c = zext i1 true to i64
  %d = add i64 %b, %c
  ret i64 %d
}
declare i64 @llvm.ctpop.i64(i64)
'''
    found = find_input_for_return(text, 3)
    assert found['status'] == 'sat'
    assert found['model']['x0'].isdigit()


def test_rejects_loops_unsupported_effects_and_bad_options():
    loop = '''define i64 @karyo_1100(i64 %x0, i64 %x1) {
entry:
  br label %next
next:
  br label %next
}
'''
    with pytest.raises(ValueError, match='acyclic'):
        solve_projection(loop)
    with pytest.raises(ValueError, match='timeout_ms'):
        solve_projection(VALID_IR, timeout_ms=0)
    with pytest.raises(ValueError, match='unsupported constraint'):
        solve_projection(VALID_IR, constraints=['not_a_constraint'])
    with pytest.raises(ValueError, match='target'):
        find_input_for_return(VALID_IR, '12')


def test_smt_projection_and_cli(tmp_path):
    path = tmp_path / 'linear.so'
    path.write_bytes(image(183, 64, LINEAR))
    report = analyze(path, va=0x1100, smt=True)
    result = report['libraries'][0]['smt']
    assert result['status'] == 'sat' and set(result['model']) == {'x0', 'x1'}
    ok = cli(path, '--va', '0x1100', '--llvm', '--smt')
    assert ok.returncode == 0 and 'define i64' in ok.stdout and not ok.stderr
    bad = cli(path, '--smt')
    assert bad.returncode == 2 and not bad.stdout and 'symbol or VA' in bad.stderr


def test_render_model():
    assert render_model({'status': 'sat', 'model': {'x0': '7', 'x1': '11'}}) == 'x0 = 0x7\nx1 = 0xb\n'
    assert render_model({'status': 'unsat', 'model': {}}) == 'unsat\n'


@pytest.mark.parametrize('operation,a,b,expected', [
    ('select i1 true, i64 %x0, i64 %x1', 7, 11, 7),
    ('srem i64 %x0, 3', (1 << 64) - 7, 0, (1 << 64) - 1),
    ('call i64 @llvm.ctlz.i64(i64 %x0, i1 false)', 8, 0, 60),
    ('call i64 @llvm.cttz.i64(i64 %x0, i1 false)', 8, 0, 3),
    ('call i64 @llvm.ctlz.i64(i64 %x0, i1 false)', 0, 0, 64),
    ('call i64 @llvm.cttz.i64(i64 %x0, i1 false)', 0, 0, 64),
])
def test_smt_numeric_semantics_match_llvm(operation, a, b, expected):
    from test_projection import fold
    text = '''define i64 @karyo_1100(i64 %x0, i64 %x1) {
entry:
  %result = OPERATION
  ret i64 %result
}
declare i64 @llvm.ctlz.i64(i64, i1)
declare i64 @llvm.cttz.i64(i64, i1)
'''.replace('OPERATION', operation)
    assert fold(text, a, b) == expected
    constraints = (f'x0 == {a}', f'x1 == {b}')
    assert find_input_for_return(text, expected, constraints=constraints)['status'] == 'sat'
    assert solve_projection(text, constraints=[*constraints, f'return != {expected}'])['status'] == 'unsat'


@pytest.mark.parametrize('operation', ['shl i64 %x0, 64', 'udiv i64 %x0, 0',
                                        'sdiv i64 %x0, -1', 'add nsw i64 %x0, 1'])
def test_smt_rejects_undefined_arithmetic(operation):
    text = VALID_IR.replace('add i64 %x0, %x1', operation)
    with pytest.raises(ValueError, match='undefined|unsupported'):
        solve_projection(text)


def test_constraints_cannot_refer_to_internal_ssa():
    text = VALID_IR.replace('%a', '%x_internal')
    with pytest.raises(ValueError, match='argument|constraint'):
        solve_projection(text, constraints=['x_internal == 7'])


def test_constraint_generator_applies_to_every_path():
    text = read_elf(image(183, 64, BRANCH), va=0x1100, lift=True)['llvm_ir']
    constraints = (item for item in ['return == 1', 'x0 == 0'])
    assert solve_projection(text, constraints=constraints)['status'] == 'unsat'


def test_definedness_is_checked_before_future_branch_constraints():
    text = '''define i64 @karyo_1100(i64 %x0, i64 %x1) {
entry:
  %a = udiv i64 %x0, %x1
  %ok = icmp ne i64 %x1, 0
  br i1 %ok, label %yes, label %no
yes:
  ret i64 %a
no:
  ret i64 0
}
'''
    with pytest.raises(ValueError, match='undefined'):
        solve_projection(text, constraints=['return == 0'])
    assert solve_projection(text, constraints=['x1 != 0'])['status'] == 'sat'


def test_guarded_arithmetic_is_defined_only_on_its_reachable_prefix():
    text = '''define i64 @karyo_1100(i64 %x0, i64 %x1) {
entry:
  %ok = icmp ult i64 %x1, 64
  br i1 %ok, label %yes, label %no
yes:
  %a = shl i64 %x0, %x1
  ret i64 %a
no:
  ret i64 0
}
'''
    assert find_input_for_return(text, 8, constraints=['x0 == 1'])['status'] == 'sat'


def test_solver_unknown_and_whole_query_deadline_fail_closed(monkeypatch):
    from types import SimpleNamespace
    import z3
    from karyo_android import smt
    monkeypatch.setattr(z3.Solver, 'check', lambda self: z3.unknown)
    with pytest.raises(ValueError, match='inconclusive'):
        solve_projection(VALID_IR)
    ticks = iter([0.0, 1.0])
    monkeypatch.setattr(smt, 'time', SimpleNamespace(monotonic=lambda: next(ticks)))
    with pytest.raises(ValueError, match='timed out'):
        solve_projection(VALID_IR, timeout_ms=10)


@pytest.mark.parametrize('bits', [32, 64])
def test_bitcounts_and_signed_remainders_against_constant_fold(bits):
    from test_projection import fold
    word = f'i{bits}'
    mask = (1 << bits) - 1
    for operation in ['srem INTTYPE %x0, 3', 'srem INTTYPE %x0, -3',
                      'call INTTYPE @llvm.ctpop.INTTYPE(INTTYPE %x0)',
                      'call INTTYPE @llvm.ctlz.INTTYPE(INTTYPE %x0, i1 false)',
                      'call INTTYPE @llvm.cttz.INTTYPE(INTTYPE %x0, i1 false)']:
        text = '''define INTTYPE @karyo_1100(INTTYPE %x0, INTTYPE %x1) {
entry:
  %a = OPERATION
  ret INTTYPE %a
}
declare INTTYPE @llvm.ctpop.INTTYPE(INTTYPE)
declare INTTYPE @llvm.ctlz.INTTYPE(INTTYPE, i1)
declare INTTYPE @llvm.cttz.INTTYPE(INTTYPE, i1)
'''.replace('OPERATION', operation).replace('INTTYPE', word)
        for value in [0, 1, 8, mask, mask - 6, 1 << (bits - 1)]:
            expected = fold(text, value, 0, bits=bits)
            result = solve_projection(text, constraints=[f'x0 == {value}', f'return != {expected}'])
            assert result['status'] == 'unsat', (operation, value, expected)


def test_path_and_constraint_limits_fail_closed():
    lines = ['define i64 @karyo_1100(i64 %x0, i64 %x1) {', 'entry: br label %b0']
    for i in range(7):
        lines.extend([f'b{i}:', f'  %c{i} = icmp eq i64 %x0, {i}',
                      f'  br i1 %c{i}, label %b{i + 1}, label %b{i + 1}'])
    lines.extend(['b7: ret i64 %x0', '}'])
    with pytest.raises(ValueError, match='path limit'):
        solve_projection('\n'.join(lines))
    with pytest.raises(ValueError, match='constraint limit'):
        solve_projection(VALID_IR, constraints=['x0 == 0'] * 257)
