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
