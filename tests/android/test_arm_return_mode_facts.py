"""Return-only integer forwarding is not a fixed-ISA mode proof."""

import pytest

from karyo_android import arm_constants
from karyo_android.arm_constants import analyze_constants
from test_arm_constants import R, S, UNKNOWN, op, program, var
from test_arm_load_facts import load
from test_arm_mode_facts import SET_MODE, TB


LR = var('register', 144, 4, name='lr')


def _return_program(body, *, indirect=False):
    call = op('CALLIND', S) if indirect else op('CALL', var('ram', 300))
    return program([
        (100, [op('COPY', var('const', 180), output=R),
               op('COPY', var('const', 300), output=S), call]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (180, [op('RETURN', UNKNOWN)]),
        (300, body + [op('RETURN', LR)]),
    ])


def _returned_integer():
    return [op('COPY', var('const', 160), output=R),
            load(UNKNOWN, LR), op('COPY', LR, output=TB)]


@pytest.mark.parametrize('expected', [0, 1], ids=['arm', 'thumb'])
@pytest.mark.parametrize('indirect', [False, True], ids=['direct', 'indirect'])
@pytest.mark.parametrize('masked', [False, True], ids=['unknown-tb', 'unknown-mode-bit'])
def test_matched_return_retains_current_callee_integer_without_mode_proof(expected, indirect, masked):
    body = _returned_integer()
    if masked:
        body.append(op('INT_AND', LR, var('const', 1, 4), output=TB))
    ops, marks = _return_program(body + [op('CALLOTHER', SET_MODE)],
                                indirect=indirect)
    facts = analyze_constants(ops, marks, isa_mode=(TB, expected), inline_depth=1)
    targets = {marks[120] + 1: (marks[160],)}
    if indirect:
        targets[marks[100] + 3] = (marks[300],)
    assert facts.indirect == targets
    assert facts.loads == {}
    assert facts.mode_effects == set()


@pytest.mark.parametrize('expected', [0, 1])
def test_matched_return_still_records_only_an_actual_same_mode_proof(expected):
    ops, marks = _return_program(_returned_integer() + [
        op('COPY', var('const', expected, 4), output=TB), op('CALLOTHER', SET_MODE)])
    facts = analyze_constants(ops, marks, isa_mode=(TB, expected), inline_depth=1)
    assert facts.indirect == {marks[120] + 1: (marks[160],)}
    assert facts.mode_effects == {marks[300] + 5}


@pytest.mark.parametrize('expected', [0, 1])
def test_nested_return_forwards_current_integer_after_link_load_loses_facts(expected):
    ops, marks = program([
        (100, [op('CALL', var('ram', 300))]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, [op('CALL', var('ram', 400))]),
        (320, [load(UNKNOWN, LR), op('COPY', LR, output=TB),
               op('CALLOTHER', SET_MODE), op('RETURN', LR)]),
        (400, _returned_integer() + [op('CALLOTHER', SET_MODE), op('RETURN', LR)]),
    ])
    facts = analyze_constants(ops, marks, isa_mode=(TB, expected), inline_depth=2)
    assert facts.indirect == {marks[120] + 1: (marks[160],)}
    assert facts.mode_effects == set()


@pytest.mark.parametrize('options', [{}, {'inline_depth': 0}], ids=['default', 'zero'])
def test_return_only_forwarding_requires_explicit_positive_depth(options):
    ops, marks = _return_program(_returned_integer() + [op('CALLOTHER', SET_MODE)])
    facts = analyze_constants(ops, marks, isa_mode=(TB, 1), **options)
    assert facts.indirect == {}
    assert facts.mode_effects == set()


@pytest.mark.parametrize('effect', [
    op('CALLOTHER'),
    op('CALLOTHER', SET_MODE, var('const', 0)),
    op('CALLOTHER', SET_MODE, output=S),
    op('CALLOTHER', var('register', 0, name='setISAMode')),
    op('CALLOTHER', var('ram', 0, name='setISAMode')),
    op('CALLOTHER', var('const', 0, name='otherEffect')),
    op('CALLOTHER', var('const', 0, name='setisamode')),
], ids=['empty', 'argumentful', 'outputful', 'register-selector', 'ram-selector',
        'unknown-userop', 'wrong-case'])
def test_matched_return_does_not_relax_userop_shape(effect):
    ops, marks = _return_program(_returned_integer() + [effect])
    facts = analyze_constants(ops, marks, isa_mode=(TB, 1), inline_depth=1)
    assert facts.indirect == {}
    assert facts.mode_effects == set()


@pytest.mark.parametrize('expected,value', [(0, 1), (1, 0), (0, 2), (1, 3)])
def test_matched_return_does_not_preserve_a_known_wrong_tb(expected, value):
    ops, marks = _return_program(_returned_integer() + [
        op('COPY', var('const', value, 4), output=TB), op('CALLOTHER', SET_MODE)])
    facts = analyze_constants(ops, marks, isa_mode=(TB, expected), inline_depth=1)
    assert facts.indirect == {}
    assert facts.mode_effects == set()


@pytest.mark.parametrize('mode', [None, (TB, 2)])
def test_matched_return_requires_a_supported_mode_context(mode):
    ops, marks = _return_program(_returned_integer() + [op('CALLOTHER', SET_MODE)])
    facts = analyze_constants(ops, marks, isa_mode=mode, inline_depth=1)
    assert facts.indirect == {}
    assert facts.mode_effects == set()


@pytest.mark.parametrize('terminal', ['BRANCH', 'BRANCHIND', 'CALL', 'CALLIND'])
def test_same_instruction_nonreturn_control_does_not_preserve_unknown_mode(terminal):
    target = S if terminal.endswith('IND') else var('ram', 400)
    ops, marks = program([
        (100, [op('CALL', var('ram', 300))]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, _returned_integer() + [op('COPY', var('const', 400), output=S),
                                    op('CALLOTHER', SET_MODE), op(terminal, target)]),
        (320, [op('RETURN', LR)]),
        (400, [op('BRANCHIND', R)]),
    ])
    facts = analyze_constants(ops, marks, isa_mode=(TB, 1), inline_depth=2)
    assert facts.indirect == {}
    assert facts.mode_effects == set()


@pytest.mark.parametrize('listed', [False, True], ids=['unlisted-imark', 'listed-imark'])
def test_return_in_a_different_actual_instruction_does_not_preserve_facts(listed):
    ops, marks = _return_program(_returned_integer() + [op('CALLOTHER', SET_MODE),
                                                       op('IMARK', var('ram', 304, 4))])
    if listed:
        marks[304] = marks[300] + 5
    facts = analyze_constants(ops, marks, isa_mode=(TB, 1), inline_depth=1)
    assert facts.indirect == {}
    assert facts.mode_effects == set()


@pytest.mark.parametrize('unlisted_mark', [False, True])
def test_synthetic_cut_is_not_a_real_instruction_mark(unlisted_mark):
    ops, marks = _return_program(_returned_integer() + [op('CALLOTHER', SET_MODE)])
    if unlisted_mark:
        del marks[300]
        # Keep the local call target resolvable but do not point it at its IMARK.
        marks[300] = len(ops) - 2
    else:
        # The helper has no actual instruction marker at all.
        ops[marks[300]] = op('COPY', UNKNOWN, output=S)
    facts = analyze_constants(ops, marks, isa_mode=(TB, 1), inline_depth=1)
    assert facts.indirect == {}
    assert facts.mode_effects == set()


@pytest.mark.parametrize('late_root', [False, True], ids=['root-only', 'late-mixed-root'])
def test_unmatched_or_mixed_root_return_never_supplies_forwarded_integers(late_root):
    blocks = [
        (100, [op('CBRANCH', var('ram', 200), UNKNOWN)] if late_root else
              [op('BRANCH', var('ram', 300))]),
        (110, [op('CALL', var('ram', 300))]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (200, [op('BRANCH', var('ram', 220))]),
        (220, [op('BRANCH', var('ram', 240))]),
        (240, [op('BRANCH', var('ram', 300))]),
        (300, _returned_integer() + [op('CALLOTHER', SET_MODE), op('RETURN', LR)]),
    ]
    ops, marks = program(blocks)
    facts = analyze_constants(ops, marks, isa_mode=(TB, 1), inline_depth=1)
    assert facts.indirect == {}
    assert facts.mode_effects == set()


@pytest.mark.parametrize('kind', ['relative', 'same-continuation', 'multiple', 'missing-continuation'])
def test_fallback_callee_cannot_borrow_an_outer_matched_context(kind):
    call = op('CALL', var('ram', 400))
    inner = _returned_integer()
    if kind == 'relative':
        # Destination is filled with a P-Code relative index after layout.
        call = op('CALL', var('const', 0, 4))
    elif kind == 'same-continuation':
        call = op('CALL', var('ram', 320))
    elif kind == 'multiple':
        inner += [op('INT_AND', UNKNOWN, var('const', 8), output=S),
                  op('INT_ADD', S, var('const', 400), output=S)]
        call = op('CALLIND', S)
    body = [op('CALLOTHER', SET_MODE), op('RETURN', LR)]
    blocks = [
        (100, [op('CALL', var('ram', 300))]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, inner + [call]),
        (320, body if kind == 'same-continuation' else [op('RETURN', LR)]),
        (400, body),
        (408, body),
    ]
    ops, marks = program(blocks)
    if kind == 'relative':
        index = marks[300] + len(inner) + 1
        ops[index] = op('CALL', var('const', marks[400] - index, 4))
    elif kind == 'missing-continuation':
        ops[marks[320]] = op('COPY', UNKNOWN, output=S)
    facts = analyze_constants(ops, marks, isa_mode=(TB, 1), inline_depth=2)
    assert marks[120] + 1 not in facts.indirect
    assert facts.mode_effects == set()
    if kind == 'multiple':
        assert facts.indirect == {marks[300] + len(inner) + 1: (marks[400], marks[408])}
    else:
        assert facts.indirect == {}


def test_return_only_effect_does_not_authorize_a_later_branch_effect():
    ops, marks = _return_program(_returned_integer() + [op('CALLOTHER', SET_MODE)])
    ops.insert(marks[120] + 1, op('CALLOTHER', SET_MODE))
    marks = {address: index + (index > marks[120]) for address, index in marks.items()}
    facts = analyze_constants(ops, marks, isa_mode=(TB, 1), inline_depth=1)
    assert facts.indirect == {}
    assert facts.mode_effects == set()


def test_unknown_userop_between_return_effects_still_kills_current_integer():
    ops, marks = _return_program(_returned_integer() + [
        op('CALLOTHER', SET_MODE), op('CALLOTHER', var('const', 1, name='unknownEffect')),
        op('CALLOTHER', SET_MODE)])
    facts = analyze_constants(ops, marks, isa_mode=(TB, 1), inline_depth=1)
    assert facts.indirect == {}
    assert facts.mode_effects == set()


@pytest.mark.parametrize('budget,value', [('_MAX_WORK', 0), ('_MAX_BLOCKS', 1)])
def test_return_only_forwarding_uses_shared_analysis_budgets(monkeypatch, budget, value):
    ops, marks = _return_program(_returned_integer() + [op('CALLOTHER', SET_MODE)])
    monkeypatch.setattr(arm_constants, budget, value)
    with pytest.raises(ValueError, match='ARM indirect target analysis budget exceeded'):
        analyze_constants(ops, marks, isa_mode=(TB, 1), inline_depth=1)
