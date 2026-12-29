"""Matched return facts on synthetic P-Code, never a second evaluator."""

import pytest

from karyo_android import arm_constants
from karyo_android.arm_constants import analyze_constants
from test_arm_constants import R, S, U, UNKNOWN, op, program, var
from test_arm_load_facts import READ_ONLY, load
from test_arm_mode_facts import SET_MODE, TB
from test_arm_target_sets import _choices


@pytest.mark.parametrize('indirect', [False, True], ids=['CALL', 'CALLIND'])
@pytest.mark.parametrize('depth', [None, 0, 1, 8], ids=['default', 'disabled', 'one', 'eight'])
def test_returned_integer_requires_explicit_return_modeling(indirect, depth):
    call = op('CALLIND', S) if indirect else op('CALL', var('ram', 300))
    ops, marks = program([
        (100, [op('COPY', var('const', 300), output=S), call]),
        (120, [op('INT_ADD', R, var('const', 10), output=R), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, [op('COPY', var('const', 150), output=R), op('RETURN', UNKNOWN)]),
    ])
    options = {} if depth is None else {'inline_depth': depth}
    facts = analyze_constants(ops, marks, **options)
    expected = {marks[100] + 2: (marks[300],)} if indirect else {}
    if depth:
        expected[marks[120] + 2] = (marks[160],)
    assert facts.indirect == expected
    assert facts.loads == {} and facts.mode_effects == set()


@pytest.mark.parametrize('depth', [0, 1])
def test_callee_still_inherits_caller_facts(depth):
    ops, marks = program([
        (100, [op('COPY', var('const', 160), output=R), op('CALL', var('ram', 300))]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, [op('BRANCHIND', R)]),
    ])
    facts = analyze_constants(ops, marks, inline_depth=depth)
    expected = {marks[300] + 1: (marks[160],)}
    if depth:
        expected[marks[120] + 1] = (marks[160],)
    assert facts.indirect == expected


@pytest.mark.parametrize('mode', [0, 1], ids=['arm', 'thumb'])
def test_returned_pointer_and_tb_supply_continuation_load_and_mode_proof(mode):
    ops, marks = program([
        (100, [op('CALL', var('ram', 300))]),
        (120, [op('CALLOTHER', SET_MODE), load(), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, [op('COPY', var('const', 0x1000), output=S),
               op('COPY', var('const', mode, 4), output=TB), op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY, isa_mode=(TB, mode), inline_depth=1)
    assert facts.mode_effects == {marks[120] + 1}
    assert facts.loads == {marks[120] + 2: ((0x1000, 160),)}
    assert facts.indirect == {marks[120] + 3: (marks[160],)}


def test_callee_load_result_is_returned_without_requiring_a_saved_caller_binding():
    ops, marks = program([
        (100, [op('COPY', var('const', 170), output=R), op('CALL', var('ram', 300))]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (170, [op('RETURN', UNKNOWN)]),
        (300, [load(var('const', 0x1000)), op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY, inline_depth=1)
    assert facts.loads == {marks[300] + 1: ((0x1000, 160),)}
    assert facts.indirect == {marks[120] + 1: (marks[160],)}


@pytest.mark.parametrize('mutation', [
    op('COPY', UNKNOWN, output=R),
    op('COPY', UNKNOWN, output=var('register', 4, 4)),
], ids=['whole-register', 'overlapping-register'])
def test_return_does_not_restore_the_old_caller_environment(mutation):
    ops, marks = program([
        (100, [op('COPY', var('const', 160), output=R), op('CALL', var('ram', 300))]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, [mutation, op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks, inline_depth=1).indirect == {}


def test_unique_return_temporary_dies_at_the_continuation_imark():
    ops, marks = program([
        (100, [op('CALL', var('ram', 300))]),
        (120, [op('BRANCHIND', U)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, [op('COPY', var('const', 160), output=U), op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks, inline_depth=1).indirect == {}


@pytest.mark.parametrize('other', [None, 160, 170], ids=['unknown', 'same', 'different'])
def test_all_return_sites_join_before_supplying_a_continuation_fact(other):
    value = UNKNOWN if other is None else var('const', other)
    ops, marks = program([
        (100, [op('CALL', var('ram', 300))]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (170, [op('RETURN', UNKNOWN)]),
        (300, [op('CBRANCH', var('ram', 340), UNKNOWN)]),
        (310, [op('COPY', var('const', 160), output=R), op('RETURN', UNKNOWN)]),
        (340, [op('COPY', value, output=R), op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, inline_depth=1)
    if other is None:
        assert facts.indirect == {}
    elif other == 160:
        assert facts.indirect == {marks[120] + 1: (marks[160],)}
    else:
        assert facts.indirect == {marks[120] + 1: (marks[160], marks[170])}


@pytest.mark.parametrize('count', [8, 9])
def test_returned_finite_set_is_complete_and_capped_at_eight(count):
    values = [160, 170, 180, 190, 200, 210, 220, 230, 240][:count]
    ops, marks = program([
        (100, [op('CALL', var('ram', 1000))]),
        (120, [op('BRANCHIND', R)]),
    ] + _choices(1000, 2000, R, values) + [
        (2000, [op('RETURN', UNKNOWN)]),
    ] + [(address, [op('RETURN', UNKNOWN)]) for address in values])
    facts = analyze_constants(ops, marks, inline_depth=1)
    if count == 8:
        assert facts.indirect == {marks[120] + 1: (
            marks[160], marks[170], marks[180], marks[190],
            marks[200], marks[210], marks[220], marks[230],
        )}
    else:
        assert facts.indirect == {}


@pytest.mark.parametrize('late', [None, 170], ids=['unknown', 'finite-union'])
def test_different_callers_share_the_physical_callee_environment(late):
    delayed = [] if late is None else [op('COPY', var('const', late), output=R)]
    ops, marks = program([
        (100, [op('CBRANCH', var('ram', 130), UNKNOWN)]),
        (110, [op('COPY', var('const', 160), output=R), op('CALL', var('ram', 300))]),
        (120, [op('BRANCHIND', R)]),
        (130, [op('BRANCH', var('ram', 135))]),
        (135, delayed + [op('CALL', var('ram', 300))]),
        (140, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (170, [op('RETURN', UNKNOWN)]),
        (300, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, inline_depth=1)
    if late is None:
        assert facts.indirect == {}
    else:
        assert facts.indirect == {
            marks[120] + 1: (marks[160], marks[170]),
            marks[140] + 1: (marks[160], marks[170]),
        }


def test_return_pops_only_the_matching_physical_callsite():
    """The first callee must not seed a second, unreachable continuation."""
    ops, marks = program([
        (100, [op('CALL', var('ram', 300))]),
        (120, [op('BRANCHIND', R)]),
        (130, [op('CALL', var('ram', 300))]),
        (140, [load(var('const', 0x1008)), op('RETURN', UNKNOWN)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, [op('COPY', var('const', 160), output=R), op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY, inline_depth=1)
    assert facts.indirect == {marks[120] + 1: (marks[160],)}
    assert facts.loads == {}


def test_no_return_callee_does_not_seed_even_literal_continuation_loads():
    ops, marks = program([
        (100, [op('CALL', var('ram', 300))]),
        (120, [load(var('const', 0x1000)), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, [op('BRANCH', var('ram', 300))]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY, inline_depth=1)
    assert facts.loads == {} and facts.indirect == {}


@pytest.mark.parametrize('late', [None, 0, 1], ids=['unknown', 'changed', 'same'])
def test_return_backedge_retracts_mode_load_and_dispatch_but_keeps_discovered_edges(late):
    value = UNKNOWN if late is None else var('const', late, 4)
    ops, marks = program([
        (100, [op('COPY', var('const', 1, 4), output=TB), op('BRANCH', var('ram', 110))]),
        (110, [op('CALL', var('ram', 300))]),
        (120, [op('CALLOTHER', SET_MODE), load(), op('BRANCHIND', R)]),
        (160, [op('COPY', value, output=TB), op('BRANCH', var('ram', 110))]),
        (300, [op('COPY', var('const', 0x1000), output=S), op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY, isa_mode=(TB, 1), inline_depth=1)
    if late == 1:
        assert facts.mode_effects == {marks[120] + 1}
        assert facts.loads == {marks[120] + 2: ((0x1000, 160),)}
        assert facts.indirect == {marks[120] + 3: (marks[160],)}
    else:
        assert facts.mode_effects == set()
        assert facts.loads == {} and facts.indirect == {}


@pytest.mark.parametrize('late', [None, 0], ids=['unknown', 'changed-mode'])
def test_later_caller_revokes_earlier_return_mode_load_and_dispatch(late):
    delayed = [] if late is None else [op('COPY', var('const', late, 4), output=TB)]
    ops, marks = program([
        (100, [op('COPY', var('const', 0x1000), output=S),
               op('CBRANCH', var('ram', 130), UNKNOWN)]),
        (110, [op('COPY', var('const', 1, 4), output=TB), op('CALL', var('ram', 300))]),
        (120, [op('CALLOTHER', SET_MODE), load(), op('BRANCHIND', R)]),
        (130, [op('BRANCH', var('ram', 135))]),
        (135, [op('BRANCH', var('ram', 137))]),
        (137, delayed + [op('CALL', var('ram', 300))]),
        (140, [op('RETURN', UNKNOWN)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY, isa_mode=(TB, 1), inline_depth=1)
    assert facts.mode_effects == set()
    assert facts.loads == {} and facts.indirect == {}


@pytest.mark.parametrize('late', [None, 320], ids=['becomes-unknown', 'becomes-multiple'])
def test_callind_late_target_change_revokes_return_assumptions(late):
    pointer = var('register', 24, name='x10')
    value = UNKNOWN if late is None else var('const', late)
    ops, marks = program([
        (100, [op('COPY', var('const', 300), output=S), op('BRANCH', var('ram', 110))]),
        (110, [op('CALLIND', S)]),
        (120, [op('CALLOTHER', SET_MODE), load(pointer), op('BRANCHIND', R)]),
        (160, [op('COPY', value, output=S), op('BRANCH', var('ram', 110))]),
        (300, [op('COPY', var('const', 0x1000), output=pointer),
               op('COPY', var('const', 1, 4), output=TB), op('RETURN', UNKNOWN)]),
        (320, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY, isa_mode=(TB, 1), inline_depth=1)
    assert facts.mode_effects == set()
    assert facts.loads == {}
    expected = {} if late is None else {marks[110] + 1: (marks[300], marks[320])}
    assert facts.indirect == expected


@pytest.mark.parametrize('kind', ['same', 'same-indirect', 'unknown', 'multiple', 'outside', 'partial'])
def test_unmodeled_calls_clear_the_continuation(kind):
    prelude = [op('COPY', var('const', 160), output=R)]
    if kind == 'same':
        call = op('CALL', var('ram', 120))
    elif kind == 'same-indirect':
        prelude.append(op('COPY', var('const', 120), output=S))
        call = op('CALLIND', S)
    elif kind == 'unknown':
        call = op('CALLIND', UNKNOWN)
    elif kind == 'outside':
        call = op('CALL', var('ram', 0xdead))
    else:
        call = op('CALLIND', S)
        values = [300, 320] if kind == 'multiple' else [300, 0xdead]
        prelude = _choices(1000, 100, S, values) + [(100, prelude + [call])]
    if kind not in ('multiple', 'partial'):
        prelude = [(100, prelude + [call])]
    ops, marks = program(prelude + [
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, [op('COPY', var('const', 160), output=R), op('RETURN', UNKNOWN)]),
        (320, [op('COPY', var('const', 160), output=R), op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, inline_depth=1)
    expected = {marks[100] + 2: (marks[300], marks[320])} if kind == 'multiple' else {}
    if kind == 'same-indirect':
        expected = {marks[100] + 3: (marks[120],)}
    assert facts.indirect == expected


@pytest.mark.parametrize('mapped', [False, True], ids=['not-an-imark', 'unlisted-imark'])
def test_a_nonlocal_continuation_does_not_model_a_return(mapped):
    ops, marks = program([
        (100, [op('CALL', var('ram', 300))]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, [op('COPY', var('const', 160), output=R), op('RETURN', UNKNOWN)]),
    ])
    continuation = marks.pop(120)
    if not mapped:
        ops[continuation] = op('COPY', UNKNOWN, output=S)
        marks[120] = continuation
    assert analyze_constants(ops, marks, inline_depth=1).indirect == {}


def test_relative_pcode_call_is_not_a_local_ram_return_model():
    ops, marks = program([
        (100, [op('CALL', var('const', 0))]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, [op('COPY', var('const', 160), output=R), op('RETURN', UNKNOWN)]),
    ])
    ops[marks[100] + 1] = op('CALL', var('const', marks[300] - (marks[100] + 1)))
    assert analyze_constants(ops, marks, inline_depth=1).indirect == {}


@pytest.mark.parametrize('depth', [1, 2])
def test_nested_call_depth_is_a_hard_analysis_bound(depth):
    ops, marks = program([
        (100, [op('CALL', var('ram', 300))]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, [op('CALL', var('ram', 400))]),
        (320, [op('INT_ADD', R, var('const', 10), output=R), op('RETURN', UNKNOWN)]),
        (400, [op('COPY', var('const', 150), output=R), op('RETURN', UNKNOWN)]),
    ])
    if depth == 1:
        with pytest.raises(ValueError, match='analysis budget|inline depth'):
            analyze_constants(ops, marks, inline_depth=depth)
    else:
        assert analyze_constants(ops, marks, inline_depth=depth).indirect == {
            marks[120] + 1: (marks[160],),
        }


@pytest.mark.parametrize('depth', [1, 8])
def test_recursive_calls_exhaust_the_inline_depth_bound(depth):
    ops, marks = program([
        (100, [op('CALL', var('ram', 300))]),
        (120, [op('BRANCHIND', R)]),
        (300, [op('CALL', var('ram', 300))]),
        (320, [op('RETURN', UNKNOWN)]),
    ])
    with pytest.raises(ValueError, match='analysis budget|inline depth'):
        analyze_constants(ops, marks, inline_depth=depth)


@pytest.mark.parametrize('budget', ['_MAX_WORK', '_MAX_BLOCKS'])
def test_return_flow_uses_bounded_shared_analysis_resources(monkeypatch, budget):
    ops, marks = program([
        (100, [op('CALL', var('ram', 300))]),
        (120, [op('CALL', var('ram', 300))]),
        (140, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, [op('COPY', var('const', 160), output=R), op('RETURN', UNKNOWN)]),
    ])
    monkeypatch.setattr(arm_constants, budget, 1)
    with pytest.raises(ValueError, match='analysis budget|inline depth'):
        analyze_constants(ops, marks, inline_depth=1)


@pytest.mark.parametrize('limit', [5, 64], ids=['context-budget', 'new-context-same-env'])
def test_new_context_is_counted_and_scheduled_even_when_the_physical_env_is_unchanged(monkeypatch, limit):
    ops, marks = program([
        (100, [op('CALL', var('ram', 300))]),
        (120, [op('CALL', var('ram', 300))]),
        (140, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (300, [op('COPY', var('const', 160), output=R), op('RETURN', UNKNOWN)]),
    ])
    # Five physical blocks fit either limit, but the shared callee has two stacks.
    monkeypatch.setattr(arm_constants, '_MAX_BLOCKS', limit)
    if limit == 5:
        with pytest.raises(ValueError, match='analysis budget|inline depth'):
            analyze_constants(ops, marks, inline_depth=1)
    else:
        assert analyze_constants(ops, marks, inline_depth=1).indirect == {
            marks[140] + 1: (marks[160],),
        }


@pytest.mark.parametrize('depth', [True, False, None, '1', 1.0, -1, 9, [], {}])
def test_invalid_inline_depth_fails_before_the_empty_program_fast_path(depth):
    with pytest.raises(ValueError, match='inline.depth'):
        analyze_constants([], {}, inline_depth=depth)
