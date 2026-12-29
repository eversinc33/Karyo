"""Return-projection equivalence, counterexamples and opt-in numeric regression."""

import json
import sys

import pytest

pytest.importorskip('llvmlite.binding')
pytest.importorskip('z3')

from karyo_android import verify_projection
from karyo_android.elf import read_elf
from test_android import cli
from test_elf import image
from test_projection import BRANCH_LOOP, VM


SUM = '''target triple = "aarch64-linux-android"
define i64 @sum(i64 %x0, i64 %x1) {
entry:
  %result = add i64 %x0, %x1
  ret i64 %result
}
'''


def test_equivalence_uses_positional_inputs_not_ssa_names():
    other = SUM.replace('@sum', '@other').replace('%x0', '%rhs').replace('%x1', '%lhs')
    result = verify_projection(SUM, other)
    assert result['status'] == 'equivalent' and result['counterexample'] is None
    assert result['bits'] == 64 and result['paths'] == {'reference': 1, 'candidate': 1, 'feasible_pairs': 1}
    assert set(result['regressions'][0]['model']) == {'x0', 'x1'}
    json.dumps(result)


def test_equivalence_returns_replayable_counterexample():
    result = verify_projection(SUM, SUM.replace('add i64', 'sub i64'))
    assert result['status'] == 'different'
    witness = result['counterexample']
    a, b = (int(witness['model'][name]) for name in ('x0', 'x1'))
    mask = (1 << 64) - 1
    assert int(witness['reference_return']) == (a + b) & mask
    assert int(witness['candidate_return']) == (a - b) & mask
    assert witness['reference_return'] != witness['candidate_return']
    assert verify_projection(SUM, SUM.replace('add i64', 'sub i64'), constraints=['x1 == 0'])['status'] == 'equivalent'


def test_native_cleanup_equivalence_on_vm_and_symbolic_paths():
    pytest.importorskip('_karyo_native')
    for code, options in [(VM, {'count': 19, 'unroll': 5}),
                          (BRANCH_LOOP, {'unroll': 2, 'path_split': True})]:
        data = image(183, 64, code)
        source = read_elf(data, va=0x1100, lift=True, **options)['llvm_ir']
        lib = read_elf(data, va=0x1100, native=True, smt=True, **options)
        proof = lib['smt_equivalence']
        assert proof['status'] == 'equivalent'
        assert verify_projection(source, lib['llvm_ir'])['status'] == 'equivalent'
        assert all(case['reference_return'] == case['candidate_return'] for case in proof['regressions'])
        if code == BRANCH_LOOP:
            assert proof['paths']['feasible_pairs'] == 2
            assert {int(case['model']['x0']) == 0 for case in proof['regressions']} == {True, False}


def test_native_cleanup_mismatch_is_not_returned(monkeypatch):
    from karyo_android import projection
    bad = SUM.replace('%result = add i64 %x0, %x1', '%result = add i64 %x0, 1')
    monkeypatch.setattr(projection, '_native_report', lambda text: (bad, {}))
    with pytest.raises(ValueError, match='equivalence'):
        read_elf(image(183, 64, bytes.fromhex('0000018b c0035fd6')), va=0x1100, native=True, smt=True)


def test_cli_native_smt_proof_stays_static(tmp_path):
    pytest.importorskip('_karyo_native')
    path = tmp_path / 'tiny.so'
    path.write_bytes(image(183, 64, VM))
    result = cli(path, '--va', '0x1100', '--count', '19', '--unroll', '5', '--native', '--smt')
    assert result.returncode == 0, result.stderr
    lib = json.loads(result.stdout)['libraries'][0]
    assert lib['smt_equivalence']['status'] == 'equivalent'
    assert all('emulation' not in case for case in lib['smt_equivalence']['regressions'])


@pytest.mark.parametrize('candidate,options,match', [
    (SUM.replace('i64', 'i32'), {}, 'signature|width'),
    (SUM.replace('aarch64-linux-android', 'armv7-linux-androideabi'), {}, 'triple|width'),
    (SUM, {'timeout_ms': 0}, 'timeout'),
    (SUM, {'emulate': 1}, 'emulate'),
    (SUM, {'max_instructions': 0}, 'max_instructions'),
    (SUM, {'constraints': ['return == 0']}, 'argument|return'),
    (SUM, {'constraints': ['x0 == 0', 'x0 != 0']}, 'infeasible'),
    (SUM.replace('add i64 %x0, %x1', 'shl i64 %x0, 64'), {}, 'undefined'),
])
def test_equivalence_rejects_unsound_or_invalid_queries(candidate, options, match):
    with pytest.raises(ValueError, match=match):
        verify_projection(SUM, candidate, **options)


def test_static_equivalence_does_not_load_native_or_unicorn(monkeypatch):
    monkeypatch.setitem(sys.modules, 'unicorn', None)
    monkeypatch.setitem(sys.modules, '_karyo_native', None)
    assert verify_projection(SUM, SUM)['status'] == 'equivalent'
    with pytest.raises(ValueError, match='unicorn|_karyo_native'):
        verify_projection(SUM, SUM, emulate=True)


def test_equivalence_numeric_regressions_and_mismatch(monkeypatch):
    pytest.importorskip('unicorn')
    pytest.importorskip('_karyo_native')
    result = verify_projection(SUM, SUM, emulate=True)
    case = result['regressions'][0]
    assert case['emulation']['reference']['status'] == 'ok'
    assert case['emulation']['candidate']['return'] == int(case['candidate_return'])
    from karyo_android import emu
    monkeypatch.setattr(emu, 'emulate_projection', lambda *args, **kwargs: {'return': 1})
    with pytest.raises(ValueError, match='numeric|SMT'):
        verify_projection(SUM, SUM, constraints=['x0 == 0', 'x1 == 0'], emulate=True)


def test_32_bit_renamed_arguments_and_branch_joins():
    text = '''target triple = "thumbv7-linux-androideabi"
define i32 @before(i32 %r0, i32 %r1) {
entry:
  %zero = icmp eq i32 %r0, 0
  br i1 %zero, label %yes, label %no
yes:
  br label %done
no:
  br label %done
done:
  %result = phi i32 [ %r0, %yes ], [ %r1, %no ]
  ret i32 %result
}
'''
    other = text.replace('%r0', '%r1_save').replace('%r1,', '%other,').replace('%r1)', '%other)')
    result = verify_projection(text, other)
    assert result['status'] == 'equivalent'
    assert result['paths']['feasible_pairs'] == 2
