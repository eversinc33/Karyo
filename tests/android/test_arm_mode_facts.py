"""Synthetic ISA-mode facts, with literal expectations and shared P-Code fixtures."""

import pytest

from karyo_android import arm_constants
from karyo_android.arm_constants import analyze_constants
from test_arm_constants import R, S, UNKNOWN, op, program, var
from test_arm_load_facts import READ_ONLY, TABLE, Overlay, load
from test_arm_target_sets import _choices


TB = var('register', 128, 4, name='TB')
SET_MODE = var('const', 0, 4, name='setISAMode')


@pytest.mark.parametrize('expected', [0, 1], ids=['arm', 'thumb'])
def test_exact_same_mode_effect_preserves_registers_and_table_facts(expected):
    """Catch blanket CALLOTHER clearing even when TB proves the current mode."""
    ops, marks = program([
        (100, [op('COPY', var('const', expected, 4), output=TB),
               op('COPY', var('const', 0x1000), output=S),
               op('CALLOTHER', SET_MODE), load(), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY, isa_mode=(TB, expected))
    assert facts.mode_effects == {marks[100] + 3}
    assert facts.loads == {marks[100] + 4: ((0x1000, 160),)}
    assert facts.indirect == {marks[100] + 5: (marks[160],)}


@pytest.mark.parametrize('expected', [0, 1], ids=['arm', 'thumb'])
def test_mode_effect_is_an_analysis_root_without_load_or_indirect(expected):
    """Catch the old fast return skipping programs containing only mode effects."""
    ops, marks = program([
        (100, [op('COPY', var('const', expected, 4), output=TB),
               op('CALLOTHER', SET_MODE), op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, isa_mode=(TB, expected))
    assert facts.mode_effects == {marks[100] + 2}
    assert facts.loads == {} and facts.indirect == {}


@pytest.mark.parametrize('effect', [
    op('CALLOTHER'),
    op('CALLOTHER', SET_MODE, var('const', 0, 4)),
    op('CALLOTHER', SET_MODE, output=var('unique', 32, 4)),
    op('CALLOTHER', var('register', 160, 4, name='setISAMode')),
    op('CALLOTHER', var('ram', 160, 4, name='setISAMode')),
    op('CALLOTHER', var('const', 0, 4, name='setISA_Mode')),
    op('CALLOTHER', var('const', 0, 4, name='setisamode')),
    op('CALLOTHER', var('const', 0, 4)),
], ids=['no-input', 'extra-input', 'has-output', 'register-selector', 'ram-selector',
        'different-name', 'wrong-case', 'unnamed-selector'])
def test_only_the_exact_effect_shape_can_preserve_facts(effect):
    """Catch accepting selectors by offset, loose names, arity, or output shape."""
    ops, marks = program([
        (100, [op('COPY', var('const', 1, 4), output=TB),
               op('COPY', var('const', 160), output=R), effect, op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, isa_mode=(TB, 1))
    assert facts.mode_effects == set()
    assert facts.loads == {} and facts.indirect == {}


def test_without_mode_context_even_the_exact_effect_clears_facts():
    """Catch silently assuming Thumb from a known TB when no mode was supplied."""
    ops, marks = program([
        (100, [op('COPY', var('const', 1, 4), output=TB),
               op('COPY', var('const', 160), output=R),
               op('CALLOTHER', SET_MODE), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks)
    assert facts.mode_effects == set()
    assert facts.indirect == {}


@pytest.mark.parametrize('expected,value', [(0, 1), (1, 0), (0, 2), (1, 3)])
def test_mismatched_mode_requires_the_whole_tb_value_not_just_its_low_bit(expected, value):
    """Catch mode changes and accidental parity masking of non-bit TB values."""
    ops, marks = program([
        (100, [op('COPY', var('const', value, 4), output=TB),
               op('COPY', var('const', 160), output=R),
               op('CALLOTHER', SET_MODE), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, isa_mode=(TB, expected))
    assert facts.mode_effects == set()
    assert facts.indirect == {}


@pytest.mark.parametrize('mutation', [
    [],
    [op('COPY', UNKNOWN, output=TB)],
    [op('COPY', var('const', 1, 4), output=TB),
     op('COPY', UNKNOWN, output=var('register', 128, 1))],
    [op('COPY', var('const', 1, 4), output=TB),
     op('COPY', var('const', 0, 1), output=var('register', 131, 1))],
    [op('COPY', var('const', 1, 1), output=var('register', 128, 1))],
    [op('INT_DIV', var('const', 2, 4), var('const', 2, 4), output=TB)],
], ids=['undefined', 'unknown-write', 'low-byte-overlap', 'known-high-byte-overlap',
        'partial-definition', 'unsupported-operation'])
def test_unknown_or_incompletely_defined_tb_invalidates_all_facts(mutation):
    """Catch stale whole-register TB facts after partial writes or unknown folds."""
    ops, marks = program([
        (100, mutation + [op('COPY', var('const', 0x1000), output=S),
                          op('CALLOTHER', SET_MODE), load(), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY, isa_mode=(TB, 1))
    assert facts.mode_effects == set()
    assert facts.loads == {} and facts.indirect == {}


@pytest.mark.parametrize('expected', [0, 1])
def test_mixed_tb_set_is_not_proof_of_a_same_mode_effect(expected):
    """Catch checking membership rather than equality with the singleton mode set."""
    ops, marks = program(_choices(1000, 2000, TB, [0, 1]) + [
        (2000, [op('COPY', var('const', 160), output=R),
                op('CALLOTHER', SET_MODE), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, isa_mode=(TB, expected))
    assert facts.mode_effects == set()
    assert facts.indirect == {}


@pytest.mark.parametrize('name,left,right,expected', [
    ('INT_EQUAL', 9, 9, 1),
    ('INT_EQUAL', 9, 8, 0),
    ('INT_NOTEQUAL', 9, 9, 0),
    ('INT_NOTEQUAL', 9, 8, 1),
    ('INT_EQUAL', 0x100000001, 1, 1),
    ('INT_NOTEQUAL', 0x100000001, 1, 0),
])
def test_exact_known_comparisons_can_compute_tb(name, left, right, expected):
    """Catch inverted comparisons and failing to normalize 32-bit input values."""
    ops, marks = program([
        (100, [op(name, var('const', left, 4), var('const', right, 4), output=TB),
               op('CALLOTHER', SET_MODE), op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, isa_mode=(TB, expected))
    assert facts.mode_effects == {marks[100] + 2}
    assert facts.loads == {} and facts.indirect == {}


@pytest.mark.parametrize('name', ['INT_EQUAL', 'INT_NOTEQUAL'])
@pytest.mark.parametrize('unknown_left', [False, True])
def test_comparison_with_one_unknown_operand_remains_unknown(name, unknown_left):
    """Catch treating an unknown comparison as a concrete mode bit."""
    left, right = (UNKNOWN, var('const', 0)) if unknown_left else (var('const', 0), UNKNOWN)
    ops, marks = program([
        (100, [op(name, left, right, output=TB), op('CALLOTHER', SET_MODE),
               op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, isa_mode=(TB, 0))
    assert facts.mode_effects == set()


def test_a_later_unrecognized_effect_does_not_inherit_an_earlier_proof():
    """Catch preserving all CALLOTHER operations after proving just one index."""
    ops, marks = program([
        (100, [op('COPY', var('const', 1, 4), output=TB),
               op('COPY', var('const', 160), output=R), op('CALLOTHER', SET_MODE),
               op('CALLOTHER', var('const', 1, 4, name='otherEffect')),
               op('CALLOTHER', SET_MODE), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, isa_mode=(TB, 1))
    assert facts.mode_effects == {marks[100] + 3}
    assert facts.indirect == {}


@pytest.mark.parametrize('late', [None, 0, 1], ids=['unknown', 'changed-mode', 'same-mode'])
def test_late_incoming_tb_recomputes_effect_and_downstream_load_facts(late):
    """Catch append-only effect/load facts after a longer incoming path arrives."""
    delayed = [] if late is None else [op('COPY', var('const', late, 4), output=TB)]
    ops, marks = program([
        (100, [op('COPY', var('const', 0x1000), output=S),
               op('CBRANCH', var('ram', 130), UNKNOWN)]),
        (110, [op('COPY', var('const', 1, 4), output=TB), op('BRANCH', var('ram', 140))]),
        (130, [op('BRANCH', var('ram', 135))]),
        (135, delayed + [op('BRANCH', var('ram', 140))]),
        (140, [op('CALLOTHER', SET_MODE), load(), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY, isa_mode=(TB, 1))
    if late == 1:
        assert facts.mode_effects == {marks[140] + 1}
        assert facts.loads == {marks[140] + 2: ((0x1000, 160),)}
        assert facts.indirect == {marks[140] + 3: (marks[160],)}
    else:
        assert facts.mode_effects == set()
        assert facts.loads == {} and facts.indirect == {}


@pytest.mark.parametrize('late', [None, 0, 1], ids=['unknown', 'changed-mode', 'same-mode'])
def test_backedge_tb_recomputes_effect_and_downstream_load_facts(late):
    """Catch stale mode proofs when a discovered indirect edge closes a loop."""
    value = UNKNOWN if late is None else var('const', late, 4)
    ops, marks = program([
        (100, [op('COPY', var('const', 1, 4), output=TB),
               op('COPY', var('const', 0x1000), output=S), op('BRANCH', var('ram', 120))]),
        (120, [op('CALLOTHER', SET_MODE), load(), op('BRANCHIND', R)]),
        (160, [op('COPY', value, output=TB), op('BRANCH', var('ram', 120))]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY, isa_mode=(TB, 1))
    if late == 1:
        assert facts.mode_effects == {marks[120] + 1}
        assert facts.loads == {marks[120] + 2: ((0x1000, 160),)}
        assert facts.indirect == {marks[120] + 3: (marks[160],)}
    else:
        assert facts.mode_effects == set()
        assert facts.loads == {} and facts.indirect == {}


@pytest.mark.parametrize('indirect', [False, True])
def test_caller_tb_reaches_callee_but_not_continuation(indirect):
    """Catch dropping callee inputs or leaking TB through an unmodeled return."""
    call = op('CALLIND', R) if indirect else op('CALL', var('ram', 180))
    ops, marks = program([
        (100, [op('COPY', var('const', 1, 4), output=TB),
               op('COPY', var('const', 0x1000), output=S),
               op('COPY', var('const', 180), output=R), call]),
        (120, [op('COPY', var('const', 0x1000), output=S),
               op('CALLOTHER', SET_MODE), load(), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (180, [op('CALLOTHER', SET_MODE), load(), op('BRANCHIND', R)]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY, isa_mode=(TB, 1))
    assert facts.mode_effects == {marks[180] + 1}
    assert facts.loads == {marks[180] + 2: ((0x1000, 160),)}
    expected = {marks[180] + 3: (marks[160],)}
    if indirect:
        expected[marks[100] + 4] = (marks[180],)
    assert facts.indirect == expected


@pytest.mark.parametrize('indirect', [False, True])
def test_callee_equal_to_continuation_has_no_incoming_tb_proof(indirect):
    """Catch preferring callee facts when the same edge is also a continuation."""
    call = op('CALLIND', R) if indirect else op('CALL', var('ram', 120))
    ops, marks = program([
        (100, [op('COPY', var('const', 1, 4), output=TB),
               op('COPY', var('const', 120), output=R), call]),
        (120, [op('CALLOTHER', SET_MODE), op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, isa_mode=(TB, 1))
    assert facts.mode_effects == set()
    assert facts.indirect == ({marks[100] + 3: (marks[120],)} if indirect else {})


@pytest.mark.parametrize('count', [8, 9])
@pytest.mark.parametrize('name,expected', [('INT_EQUAL', 0), ('INT_NOTEQUAL', 1)])
def test_tb_comparison_respects_the_eight_value_input_boundary(count, name, expected):
    """Catch truncating nine incoming values before a comparison collapses them."""
    ops, marks = program(_choices(1000, 2000, S, list(range(2, 2 + count))) + [
        (2000, [op(name, S, var('const', 0), output=TB),
                op('COPY', var('const', 160), output=R),
                op('CALLOTHER', SET_MODE), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, isa_mode=(TB, expected))
    if count == 8:
        assert facts.mode_effects == {marks[2000] + 3}
        assert facts.indirect == {marks[2000] + 4: (marks[160],)}
    else:
        assert facts.mode_effects == set()
        assert facts.indirect == {}


@pytest.mark.parametrize('count', [8, 9])
def test_mode_proof_does_not_bypass_the_table_address_set_limit(count):
    """Catch using a same-mode proof to truncate table alternatives to eight."""
    addresses = [0x1000 + 8 * index for index in range(count)]
    raw = TABLE[:8] * count
    ops, marks = program(_choices(1000, 2000, S, addresses) + [
        (2000, [op('COPY', var('const', 1, 4), output=TB),
                op('CALLOTHER', SET_MODE), load(), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=Overlay([(0x1000, raw, False, len(raw))]),
                              isa_mode=(TB, 1))
    assert facts.mode_effects == {marks[2000] + 2}
    if count == 8:
        assert facts.loads == {marks[2000] + 3: (
            (0x1000, 160), (0x1008, 160), (0x1010, 160), (0x1018, 160),
            (0x1020, 160), (0x1028, 160), (0x1030, 160), (0x1038, 160),
        )}
        assert facts.indirect == {marks[2000] + 4: (marks[160],)}
    else:
        assert facts.loads == {} and facts.indirect == {}


@pytest.mark.parametrize('budget,value', [('_MAX_BLOCKS', 0), ('_MAX_WORK', 0)])
def test_mode_only_analysis_is_subject_to_the_shared_budgets(monkeypatch, budget, value):
    """Catch mode-only analysis escaping the ordinary block/work budget gates."""
    ops, marks = program([
        (100, [op('COPY', var('const', 1, 4), output=TB),
               op('CALLOTHER', SET_MODE), op('RETURN', UNKNOWN)]),
    ])
    monkeypatch.setattr(arm_constants, budget, value)
    with pytest.raises(ValueError, match='analysis budget exceeded'):
        analyze_constants(ops, marks, isa_mode=(TB, 1))


@pytest.mark.parametrize('expected', [0, 1])
def test_read_only_table_can_supply_the_complete_tb_value(expected):
    """Catch treating TB as immediate-only instead of consuming shared LOAD facts."""
    raw = expected.to_bytes(4, 'little')
    ops, marks = program([
        (100, [load(var('const', 0x2000), TB),
               op('COPY', var('const', 160), output=R),
               op('CALLOTHER', SET_MODE), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=Overlay([(0x2000, raw, False, 4)]),
                              isa_mode=(TB, expected))
    assert facts.loads == {marks[100] + 1: ((0x2000, expected),)}
    assert facts.mode_effects == {marks[100] + 3}
    assert facts.indirect == {marks[100] + 4: (marks[160],)}


@pytest.mark.parametrize('offset', [124, 132])
def test_adjacent_nonoverlapping_writes_do_not_destroy_the_tb_proof(offset):
    """Catch inclusive overlap checks invalidating disjoint neighboring registers."""
    ops, marks = program([
        (100, [op('COPY', var('const', 1, 4), output=TB),
               op('COPY', UNKNOWN, output=var('register', offset, 4)),
               op('CALLOTHER', SET_MODE), op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, isa_mode=(TB, 1))
    assert facts.mode_effects == {marks[100] + 3}


def test_unreachable_mode_effect_does_not_acquire_a_listing_order_proof():
    """Catch recording effects from unreachable listing instructions."""
    ops, marks = program([
        (100, [op('COPY', var('const', 1, 4), output=TB), op('BRANCH', var('ram', 140))]),
        (120, [op('CALLOTHER', SET_MODE), op('RETURN', UNKNOWN)]),
        (140, [op('CALLOTHER', SET_MODE), op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, isa_mode=(TB, 1))
    assert facts.mode_effects == {marks[140] + 1}
    assert facts.loads == {} and facts.indirect == {}
