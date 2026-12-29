"""Call-edge constant facts without return summaries or target execution."""

import pytest

from karyo_android import arm_constants
from karyo_android.arm_constants import analyze_constants
from test_arm_constants import R, S, UNKNOWN, op, program, var
from test_arm_load_facts import READ_ONLY, load
from test_arm_target_sets import _choices


@pytest.mark.parametrize('indirect', [False, True])
def test_callee_inherits_caller_target_but_continuation_does_not(indirect):
    call = op('CALLIND', S) if indirect else op('CALL', var('ram', 180))
    ops, marks = program([
        (100, [op('COPY', var('const', 160), output=R),
               op('COPY', var('const', 180), output=S), call]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (180, [op('BRANCHIND', R)]),
    ])
    expected = {marks[180] + 1: (marks[160],)}
    if indirect:
        expected[marks[100] + 3] = (marks[180],)
    assert analyze_constants(ops, marks).indirect == expected


@pytest.mark.parametrize('indirect', [False, True])
def test_callee_receives_all_proven_register_bindings(indirect):
    target_register = var('register', 16, name='x10')
    call = op('CALLIND', target_register) if indirect else op('CALL', var('ram', 180))
    ops, marks = program([
        (100, [op('COPY', var('const', 144), output=R),
               op('COPY', var('const', 16), output=S),
               op('COPY', var('const', 180), output=target_register), call]),
        (120, [op('RETURN', UNKNOWN)]),
        (160, [op('RETURN', UNKNOWN)]),
        (180, [op('INT_ADD', R, S, output=R), op('BRANCHIND', R)]),
    ])
    expected = {marks[180] + 2: (marks[160],)}
    if indirect:
        expected[marks[100] + 4] = (marks[180],)
    assert analyze_constants(ops, marks).indirect == expected


@pytest.mark.parametrize('indirect', [False, True])
@pytest.mark.parametrize('callee_body', [
    [],
    [op('COPY', UNKNOWN, output=R)],
    [op('COPY', var('const', 170), output=R)],
])
@pytest.mark.parametrize('continuation_register', [R, S], ids=['argument', 'call-target'])
def test_continuation_has_no_preserved_registers_or_return_summary(
        indirect, callee_body, continuation_register):
    call = op('CALLIND', S) if indirect else op('CALL', var('ram', 180))
    ops, marks = program([
        (100, [op('COPY', var('const', 160), output=R),
               op('COPY', var('const', 180), output=S), call]),
        (120, [op('BRANCHIND', continuation_register)]),
        (160, [op('RETURN', UNKNOWN)]),
        (170, [op('RETURN', UNKNOWN)]),
        (180, callee_body + [op('RETURN', R)]),
    ])
    expected = {marks[100] + 3: (marks[180],)} if indirect else {}
    assert analyze_constants(ops, marks).indirect == expected


@pytest.mark.parametrize('mutation', [
    op('COPY', UNKNOWN, output=R),
    op('COPY', UNKNOWN, output=var('register', 4, 4)),
    op('INT_DIV', var('const', 320), var('const', 2), output=R),
    op('CALLOTHER', var('const', 0)),
])
def test_callee_unknown_or_overlapping_write_revokes_inherited_target(mutation):
    ops, marks = program([
        (100, [op('COPY', var('const', 160), output=R), op('CALL', var('ram', 180))]),
        (120, [op('RETURN', UNKNOWN)]),
        (160, [op('RETURN', UNKNOWN)]),
        (180, [mutation, op('BRANCHIND', R)]),
    ])
    assert analyze_constants(ops, marks).indirect == {}


def test_callee_known_overwrite_replaces_inherited_target():
    ops, marks = program([
        (100, [op('COPY', var('const', 160), output=R), op('CALL', var('ram', 180))]),
        (120, [op('RETURN', UNKNOWN)]),
        (160, [op('RETURN', UNKNOWN)]),
        (170, [op('RETURN', UNKNOWN)]),
        (180, [op('COPY', var('const', 170), output=R), op('BRANCHIND', R)]),
    ])
    assert analyze_constants(ops, marks).indirect == {marks[180] + 2: (marks[170],)}


@pytest.mark.parametrize('alternative', [None, 160, 170])
@pytest.mark.parametrize('indirect', [False, True])
def test_late_caller_merges_or_revokes_shared_callee_fact(alternative, indirect):
    first_call = op('CALLIND', S) if indirect else op('CALL', var('ram', 180))
    second_call = op('CALLIND', S) if indirect else op('CALL', var('ram', 180))
    definition = [] if alternative is None else [op('COPY', var('const', alternative), output=R)]
    ops, marks = program([
        (100, [op('COPY', var('const', 180), output=S),
               op('CBRANCH', var('ram', 130), UNKNOWN)]),
        (110, [op('COPY', var('const', 160), output=R), first_call]),
        (120, [op('RETURN', UNKNOWN)]),
        (130, [op('BRANCH', var('ram', 135))]),
        (135, [op('BRANCH', var('ram', 140))]),
        (140, definition + [second_call]),
        (150, [op('RETURN', UNKNOWN)]),
        (160, [op('RETURN', UNKNOWN)]),
        (170, [op('RETURN', UNKNOWN)]),
        (180, [op('BRANCHIND', R)]),
    ])
    expected = {}
    if alternative is not None:
        expected[marks[180] + 1] = tuple(sorted({marks[160], marks[alternative]}))
    if indirect:
        expected[marks[110] + 2] = (marks[180],)
        expected[marks[140] + len(definition) + 1] = (marks[180],)
    assert analyze_constants(ops, marks).indirect == expected


@pytest.mark.parametrize('count', [2, 8, 9])
def test_multiple_callsites_union_at_one_physical_callee_with_eight_value_cap(count):
    values = [4000 + 16 * index for index in range(count)]
    selectors = [(100 + 10 * index, [
        op('CBRANCH', var('ram', 1000 + 20 * index), UNKNOWN)
        if index < count - 1 else op('BRANCH', var('ram', 1000 + 20 * index)),
    ]) for index in range(count)]
    callers = []
    for index, value in enumerate(values):
        address = 1000 + 20 * index
        callers.extend([
            (address, [op('COPY', var('const', value), output=R),
                       op('CALL', var('ram', 3000))]),
            (address + 10, [op('RETURN', UNKNOWN)]),
        ])
    ops, marks = program(selectors + callers + [
        (3000, [op('BRANCHIND', R)]),
    ] + [(value, [op('RETURN', UNKNOWN)]) for value in values])
    expected = {marks[3000] + 1: tuple(marks[value] for value in values)} if count <= 8 else {}
    assert analyze_constants(ops, marks).indirect == expected


@pytest.mark.parametrize('count', [2, 8, 9])
def test_finite_caller_argument_set_is_not_reduced_to_a_single_callsite_value(count):
    values = [4000 + 16 * index for index in range(count)]
    ops, marks = program(_choices(1000, 2000, R, values) + [
        (2000, [op('CALL', var('ram', 3000))]),
        (2100, [op('BRANCHIND', R)]),
        (3000, [op('BRANCHIND', R)]),
    ] + [(value, [op('RETURN', UNKNOWN)]) for value in values])
    expected = {marks[3000] + 1: tuple(marks[value] for value in values)} if count <= 8 else {}
    assert analyze_constants(ops, marks).indirect == expected


@pytest.mark.parametrize('outside', [4001, 9000])
def test_inherited_set_with_unmapped_alternative_does_not_publish_partial_target(outside):
    ops, marks = program(_choices(1000, 2000, R, [4000, outside]) + [
        (2000, [op('CALL', var('ram', 3000))]),
        (2100, [op('RETURN', UNKNOWN)]),
        (3000, [op('BRANCHIND', R)]),
        (4000, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {}


@pytest.mark.parametrize('count', [2, 8])
def test_indirect_call_target_set_preserves_every_finite_callee(count):
    callees = [3000 + 16 * index for index in range(count)]
    ops, marks = program(_choices(1000, 2000, S, callees) + [
        (2000, [op('COPY', var('const', 4000), output=R), op('CALLIND', S)]),
        (2100, [op('BRANCHIND', R)]),
    ] + [(callee, [op('BRANCHIND', R)]) for callee in callees] + [
        (4000, [op('RETURN', UNKNOWN)]),
    ])
    expected = {marks[2000] + 2: tuple(marks[callee] for callee in callees)}
    expected.update({marks[callee] + 1: (marks[4000],) for callee in callees})
    assert analyze_constants(ops, marks).indirect == expected


@pytest.mark.parametrize('definition', [
    op('COPY', UNKNOWN, output=S),
    op('INT_AND', UNKNOWN, var('const', 15), output=S),
])
def test_unknown_or_overflowed_indirect_call_target_does_not_guess_a_callee(definition):
    ops, marks = program([
        (100, [op('COPY', var('const', 160), output=R), definition, op('CALLIND', S)]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (180, [op('BRANCHIND', R)]),
    ])
    assert analyze_constants(ops, marks).indirect == {}


def test_multitarget_call_only_clears_the_target_that_is_also_continuation():
    ops, marks = program(_choices(1000, 2000, S, [2100, 3000]) + [
        (2000, [op('COPY', var('const', 4000), output=R), op('CALLIND', S)]),
        (2100, [op('BRANCHIND', R)]),
        (3000, [op('BRANCHIND', R)]),
        (4000, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {
        marks[2000] + 2: (marks[2100], marks[3000]),
        marks[3000] + 1: (marks[4000],),
    }


@pytest.mark.parametrize('indirect', [False, True])
def test_call_target_equal_to_continuation_receives_empty_environment(indirect):
    call = op('CALLIND', S) if indirect else op('CALL', var('ram', 120))
    ops, marks = program([
        (100, [op('COPY', var('const', 160), output=R),
               op('COPY', var('const', 120), output=S), call]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    expected = {marks[100] + 3: (marks[120],)} if indirect else {}
    assert analyze_constants(ops, marks).indirect == expected


@pytest.mark.parametrize('indirect', [False, True])
def test_nested_callee_inherits_facts_without_either_continuation_receiving_them(indirect):
    call = op('CALLIND', S) if indirect else op('CALL', var('ram', 220))
    ops, marks = program([
        (100, [op('COPY', var('const', 160), output=R), op('CALL', var('ram', 180))]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (180, [op('COPY', var('const', 220), output=S), call]),
        (200, [op('BRANCHIND', R)]),
        (220, [op('BRANCHIND', R)]),
    ])
    expected = {marks[220] + 1: (marks[160],)}
    if indirect:
        expected[marks[180] + 2] = (marks[220],)
    assert analyze_constants(ops, marks).indirect == expected


def test_late_unknown_backedge_revokes_inherited_callee_fact():
    ops, marks = program([
        (100, [op('COPY', var('const', 160), output=R), op('CALL', var('ram', 180))]),
        (120, [op('RETURN', UNKNOWN)]),
        (160, [op('COPY', UNKNOWN, output=R), op('BRANCH', var('ram', 180))]),
        (180, [op('BRANCHIND', R)]),
    ])
    assert analyze_constants(ops, marks).indirect == {}


def test_nested_calls_share_the_original_global_work_budget(monkeypatch):
    blocks = [(100, [op('COPY', var('const', 4000), output=R),
                     op('CALL', var('ram', 1000))]),
              (120, [op('RETURN', UNKNOWN)])]
    for index in range(8):
        address = 1000 + 20 * index
        blocks.extend([
            (address, [op('CALL', var('ram', address + 20))]),
            (address + 10, [op('RETURN', UNKNOWN)]),
        ])
    blocks.extend([(1160, [op('BRANCHIND', R)]), (4000, [op('RETURN', UNKNOWN)])])
    ops, marks = program(blocks)
    monkeypatch.setattr(arm_constants, '_MAX_WORK', 10_000)
    assert analyze_constants(ops, marks).indirect == {marks[1160] + 1: (marks[4000],)}
    monkeypatch.setattr(arm_constants, '_MAX_WORK', 40)
    with pytest.raises(ValueError, match='indirect target analysis budget exceeded'):
        analyze_constants(ops, marks)


@pytest.mark.parametrize('indirect', [False, True])
@pytest.mark.parametrize('addresses', [(0x1000,), (0x1000, 0x1008)])
def test_callee_load_uses_inherited_table_addresses_but_continuation_load_does_not(
        indirect, addresses):
    call = op('CALLIND', R) if indirect else op('CALL', var('ram', 3000))
    ops, marks = program(_choices(1000, 2000, S, addresses) + [
        (2000, [op('COPY', var('const', 3000), output=R), call]),
        (2100, [load(), op('BRANCHIND', R)]),
        (3000, [load(), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (170, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY)
    entries = tuple((address, 160 if address == 0x1000 else 170) for address in addresses)
    assert facts.loads == {marks[3000] + 1: entries}
    expected = {marks[3000] + 2: tuple(marks[value] for _, value in entries)}
    if indirect:
        expected[marks[2000] + 2] = (marks[3000],)
    assert facts.indirect == expected


@pytest.mark.parametrize('indirect', [False, True])
@pytest.mark.parametrize('alternative', ['missing', 'unknown', 0x1008, 0x1010, 0x1009])
def test_late_caller_table_address_merges_or_revokes_load_and_branch_facts(
        indirect, alternative):
    first_call = op('CALLIND', R) if indirect else op('CALL', var('ram', 180))
    second_call = op('CALLIND', R) if indirect else op('CALL', var('ram', 180))
    if alternative == 'missing':
        definition = []
    elif alternative == 'unknown':
        definition = [op('COPY', UNKNOWN, output=S)]
    else:
        definition = [op('COPY', var('const', alternative), output=S)]
    ops, marks = program([
        (100, [op('COPY', var('const', 180), output=R),
               op('CBRANCH', var('ram', 130), UNKNOWN)]),
        (110, [op('COPY', var('const', 0x1000), output=S), first_call]),
        (120, [op('RETURN', UNKNOWN)]),
        (130, [op('BRANCH', var('ram', 135))]),
        (135, [op('BRANCH', var('ram', 140))]),
        (140, definition + [second_call]),
        (150, [op('RETURN', UNKNOWN)]),
        (160, [op('RETURN', UNKNOWN)]),
        (170, [op('RETURN', UNKNOWN)]),
        (180, [load(), op('BRANCHIND', R)]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY)
    expected = {}
    if alternative == 0x1008:
        assert facts.loads == {marks[180] + 1: ((0x1000, 160), (0x1008, 170))}
        expected[marks[180] + 2] = (marks[160], marks[170])
    else:
        assert facts.loads == {}
    if indirect:
        expected[marks[110] + 2] = (marks[180],)
        expected[marks[140] + len(definition) + 1] = (marks[180],)
    assert facts.indirect == expected
