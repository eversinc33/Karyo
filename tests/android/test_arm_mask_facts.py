"""Complete mask-derived value sets, consumed through public control and LOAD facts."""

import pytest

from karyo_android import arm_constants
from karyo_android.arm_constants import analyze_constants
from karyo_android.overlay import Overlay
from test_arm_constants import R, S, U, UNKNOWN, op, program, var
from test_arm_load_facts import load
from test_arm_target_sets import _choices


@pytest.mark.parametrize('size,mask,expected', [
    (4, 0, (0,)),
    (8, 0, (0,)),
    (4, 5, (0, 1, 4, 5)),
    (8, 5, (0, 1, 4, 5)),
    (4, 7, (0, 1, 2, 3, 4, 5, 6, 7)),
    (8, 7, (0, 1, 2, 3, 4, 5, 6, 7)),
    (4, 0x80000001, (0, 1, 0x80000000, 0x80000001)),
    (8, 0x8000000000000001, (0, 1, 0x8000000000000000, 0x8000000000000001)),
])
@pytest.mark.parametrize('swapped', [False, True])
def test_unknown_and_mask_proves_every_submask(size, mask, expected, swapped):
    unknown = var('register', UNKNOWN.offset, size)
    result = var('register', R.offset, size)
    operands = (var('const', mask, size), unknown) if swapped else (unknown, var('const', mask, size))
    ops, marks = program([
        (100, [op('INT_AND', *operands, output=result), op('BRANCHIND', result)]),
    ] + [(value, [op('RETURN', UNKNOWN)]) for value in expected])
    facts = analyze_constants(ops, marks)
    assert facts.indirect == {marks[100] + 2: tuple(marks[value] for value in expected)}
    assert facts.loads == {}


@pytest.mark.parametrize('missing', [0, 1, 4, 5])
def test_one_missing_sparse_submask_boundary_invalidates_the_whole_dispatch(missing):
    ops, marks = program([
        (100, [op('INT_AND', UNKNOWN, var('const', 5), output=R), op('BRANCHIND', R)]),
    ] + [(value, [op('RETURN', UNKNOWN)]) for value in (0, 1, 4, 5) if value != missing])
    assert analyze_constants(ops, marks).indirect == {}


@pytest.mark.parametrize('mask', [15, 0x8000000000000007, 0xffffffffffffffff])
def test_over_limit_masks_do_not_guess_a_subset_even_if_listed_targets_fit(mask):
    ops, marks = program([
        (100, [op('INT_AND', UNKNOWN, var('const', mask), output=R), op('BRANCHIND', R)]),
    ] + [(value, [op('RETURN', UNKNOWN)]) for value in (0, 1, 2, 3, 4, 5, 6, 7)])
    facts = analyze_constants(ops, marks)
    assert facts.indirect == {} and facts.loads == {}


@pytest.mark.parametrize('masks,expected', [
    ([1, 4], (0, 1, 4)),
    ([5, 1], (0, 1, 4, 5)),
    ([3, 12], (0, 1, 2, 3, 4, 8, 12)),
    ([7, 3], (0, 1, 2, 3, 4, 5, 6, 7)),
])
@pytest.mark.parametrize('swapped', [False, True])
def test_finite_masks_union_submasks_without_inventing_cross_mask_bits(masks, expected, swapped):
    operands = (S, UNKNOWN) if swapped else (UNKNOWN, S)
    ops, marks = program(_choices(1000, 2000, S, masks) + [
        (2000, [op('INT_AND', *operands, output=R), op('BRANCHIND', R)]),
    ] + [(value, [op('RETURN', UNKNOWN)]) for value in expected])
    facts = analyze_constants(ops, marks)
    assert facts.indirect == {marks[2000] + 2: tuple(marks[value] for value in expected)}
    assert facts.loads == {}


@pytest.mark.parametrize('masks', [[7, 8], [7, 24]])
def test_complete_union_must_fit_even_when_each_mask_is_individually_small(masks):
    ops, marks = program(_choices(1000, 2000, S, masks) + [
        (2000, [op('INT_AND', UNKNOWN, S, output=R), op('BRANCHIND', R)]),
    ] + [(value, [op('RETURN', UNKNOWN)]) for value in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15)])
    assert analyze_constants(ops, marks).indirect == {}


@pytest.mark.parametrize('values,masks,expected', [
    ([4], [5], (4,)),
    ([4, 5], [5], (4, 5)),
    ([4, 5], [1, 4], (0, 1, 4)),
    ([4, 5], [0xffffffffffffffff], (4, 5)),
])
def test_known_operands_keep_exact_results_instead_of_expanding_submasks(values, masks, expected):
    ops, marks = program(_choices(1000, 1500, R, values) + _choices(1500, 2000, S, masks) + [
        (2000, [op('INT_AND', R, S, output=R), op('BRANCHIND', R)]),
    ] + [(value, [op('RETURN', UNKNOWN)]) for value in expected])
    assert analyze_constants(ops, marks).indirect == {
        marks[2000] + 2: tuple(marks[value] for value in expected),
    }


@pytest.mark.parametrize('opcode', ['INT_OR', 'INT_XOR', 'INT_ADD', 'INT_MULT'])
def test_other_unknown_integer_operations_do_not_inherit_the_mask_rule(opcode):
    ops, marks = program([
        (100, [op(opcode, UNKNOWN, var('const', 5), output=R), op('BRANCHIND', R)]),
    ] + [(value, [op('RETURN', UNKNOWN)]) for value in (0, 1, 4, 5)])
    assert analyze_constants(ops, marks).indirect == {}


def test_two_unknown_operands_remain_unknown():
    ops, marks = program([
        (100, [op('INT_AND', UNKNOWN, S, output=R), op('BRANCHIND', R)]),
        (0, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {}


def test_mask_requires_a_finite_definition_on_every_incoming_path():
    ops, marks = program([
        (100, [op('CBRANCH', var('ram', 130), UNKNOWN)]),
        (110, [op('COPY', var('const', 5), output=S), op('BRANCH', var('ram', 140))]),
        (130, [op('BRANCH', var('ram', 140))]),
        (140, [op('INT_AND', UNKNOWN, S, output=R), op('BRANCHIND', R)]),
    ] + [(value, [op('RETURN', UNKNOWN)]) for value in (0, 1, 4, 5)])
    assert analyze_constants(ops, marks).indirect == {}


@pytest.mark.parametrize('target', [R, U])
@pytest.mark.parametrize('half', [0, 4])
def test_unknown_overlapping_write_revokes_mask_derived_values(target, half):
    ops, marks = program([
        (100, [op('INT_AND', UNKNOWN, var('const', 5), output=target),
               op('COPY', UNKNOWN, output=var(target.space.name, target.offset + half, 4)),
               op('BRANCHIND', target)]),
    ] + [(value, [op('RETURN', UNKNOWN)]) for value in (0, 1, 4, 5)])
    assert analyze_constants(ops, marks).indirect == {}


@pytest.mark.parametrize('half', [0, 4])
def test_unknown_overlapping_mask_write_prevents_submask_inference(half):
    ops, marks = program([
        (100, [op('COPY', var('const', 5), output=S),
               op('COPY', UNKNOWN, output=var('register', S.offset + half, 4)),
               op('INT_AND', UNKNOWN, S, output=R), op('BRANCHIND', R)]),
    ] + [(value, [op('RETURN', UNKNOWN)]) for value in (0, 1, 4, 5)])
    assert analyze_constants(ops, marks).indirect == {}


def test_narrow_alias_reads_every_high_word_of_a_mask_derived_set():
    ops, marks = program([
        (100, [op('INT_AND', UNKNOWN, var('const', 0x100000000), output=R),
               op('INT_ZEXT', var('register', 4, 4), output=S),
               op('INT_ADD', S, var('const', 160), output=S), op('BRANCHIND', S)]),
        (160, [op('RETURN', UNKNOWN)]),
        (161, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {marks[100] + 4: (marks[160], marks[161])}


@pytest.mark.parametrize('cross_instruction', [False, True])
def test_mask_derived_unique_values_live_only_within_the_current_instruction(cross_instruction):
    first = [op('INT_AND', UNKNOWN, var('const', 5), output=U)]
    blocks = [(100, first), (120, [op('BRANCHIND', U)])] if cross_instruction else [
        (100, first + [op('BRANCHIND', U)]),
    ]
    ops, marks = program(blocks + [(value, [op('RETURN', UNKNOWN)]) for value in (0, 1, 4, 5)])
    expected = {} if cross_instruction else {marks[100] + 2: (marks[0], marks[1], marks[4], marks[5])}
    assert analyze_constants(ops, marks).indirect == expected


@pytest.mark.parametrize('call_kind', ['CALL', 'CALLIND', 'CALLOTHER'])
def test_call_edges_preserve_mask_facts_only_for_callees(call_kind):
    call = op(call_kind, S) if call_kind == 'CALLIND' else op(call_kind, var('ram', 180))
    ops, marks = program([
        (100, [op('INT_AND', UNKNOWN, var('const', 5), output=R),
               op('COPY', var('const', 180), output=S), call]),
        (120, [op('BRANCHIND', R)]),
        (180, [op('BRANCHIND', R)]),
    ] + [(value, [op('RETURN', UNKNOWN)]) for value in (0, 1, 4, 5)])
    expected = {marks[100] + 3: (marks[180],)} if call_kind == 'CALLIND' else {}
    if call_kind in ('CALL', 'CALLIND'):
        expected[marks[180] + 1] = tuple(marks[value] for value in (0, 1, 4, 5))
    assert analyze_constants(ops, marks).indirect == expected


@pytest.mark.parametrize('backedge_mask', [None, 1, 15])
def test_mask_backedge_rechecks_previously_discovered_targets(backedge_mask):
    replacement = UNKNOWN if backedge_mask is None else var('const', backedge_mask)
    ops, marks = program([
        (100, [op('COPY', var('const', 1), output=S), op('BRANCH', var('ram', 120))]),
        (120, [op('INT_AND', UNKNOWN, S, output=R),
               op('INT_ADD', R, var('const', 140), output=R), op('BRANCHIND', R)]),
        (140, [op('RETURN', UNKNOWN)]),
        (141, [op('COPY', replacement, output=S), op('BRANCH', var('ram', 120))]),
    ])
    expected = {marks[120] + 3: (marks[140], marks[141])} if backedge_mask == 1 else {}
    assert analyze_constants(ops, marks).indirect == expected


@pytest.mark.parametrize('mask,offsets', [
    (5, (0, 1, 4, 5)),
    (7, (0, 1, 2, 3, 4, 5, 6, 7)),
])
def test_masked_table_index_preserves_all_addresses_and_loaded_targets(mask, offsets):
    raw = b''.join(value.to_bytes(8, 'little') for value in (160, 170, 180, 190, 200, 210, 220, 230))
    overlay = Overlay([(0x1000, raw, False, len(raw))])
    ops, marks = program([
        (100, [op('INT_AND', UNKNOWN, var('const', mask), output=S),
               op('INT_MULT', S, var('const', 8), output=S),
               op('INT_ADD', S, var('const', 0x1000), output=S), load(), op('BRANCHIND', R)]),
    ] + [(value, [op('RETURN', UNKNOWN)]) for value in (160, 170, 180, 190, 200, 210, 220, 230)])
    facts = analyze_constants(ops, marks, overlay=overlay)
    expected_entries = (
        ((0x1000, 160), (0x1008, 170), (0x1020, 200), (0x1028, 210)) if mask == 5 else
        ((0x1000, 160), (0x1008, 170), (0x1010, 180), (0x1018, 190),
         (0x1020, 200), (0x1028, 210), (0x1030, 220), (0x1038, 230))
    )
    assert facts.loads == {marks[100] + 4: expected_entries}
    assert facts.indirect == {marks[100] + 5: tuple(marks[value] for _, value in expected_entries)}
    assert tuple((address - 0x1000) // 8 for address, _ in expected_entries) == offsets


@pytest.mark.parametrize('invalid', ['missing-last', 'writable-last', 'relocated-last', 'overlapping-last'])
def test_any_invalid_sparse_table_candidate_revokes_all_facts(invalid):
    raw = (160).to_bytes(8, 'little') * 6
    segments = [(0x1000, raw, False, len(raw))]
    relocations = []
    if invalid == 'missing-last':
        segments = [(0x1000, raw[:40], False, 48)]
    elif invalid == 'writable-last':
        segments = [(0x1000, raw[:40], False, 40), (0x1028, raw[40:], True, 8)]
    elif invalid == 'relocated-last':
        relocations = [(0x102f, 1)]
    else:
        segments.append((0x102f, b'\x00', False, 1))
    ops, marks = program([
        (100, [op('INT_AND', UNKNOWN, var('const', 5), output=S),
               op('INT_MULT', S, var('const', 8), output=S),
               op('INT_ADD', S, var('const', 0x1000), output=S), load(), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=Overlay(segments, relocations))
    assert facts.loads == {} and facts.indirect == {}


def test_over_limit_mask_does_not_collapse_identical_table_values_into_a_small_set():
    raw = (160).to_bytes(8, 'little') * 16
    ops, marks = program([
        (100, [op('INT_AND', UNKNOWN, var('const', 15), output=S),
               op('INT_MULT', S, var('const', 8), output=S),
               op('INT_ADD', S, var('const', 0x1000), output=S), load(), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=Overlay([(0x1000, raw, False, len(raw))]))
    assert facts.loads == {} and facts.indirect == {}


@pytest.mark.parametrize('backedge_mask', [None, 1, 15])
def test_mask_backedge_rechecks_loads_and_indirect_targets_together(backedge_mask):
    replacement = UNKNOWN if backedge_mask is None else var('const', backedge_mask)
    raw = (160).to_bytes(8, 'little') + (170).to_bytes(8, 'little')
    ops, marks = program([
        (100, [op('COPY', var('const', 1), output=U), op('COPY', U, output=S),
               op('BRANCH', var('ram', 120))]),
        (120, [op('INT_AND', UNKNOWN, S, output=R),
               op('INT_MULT', R, var('const', 8), output=R),
               op('INT_ADD', R, var('const', 0x1000), output=R), load(R, R), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (170, [op('COPY', replacement, output=S), op('BRANCH', var('ram', 120))]),
    ])
    facts = analyze_constants(ops, marks, overlay=Overlay([(0x1000, raw, False, 16)]))
    if backedge_mask == 1:
        assert facts.loads == {marks[120] + 4: ((0x1000, 160), (0x1008, 170))}
        assert facts.indirect == {marks[120] + 5: (marks[160], marks[170])}
    else:
        assert facts.loads == {} and facts.indirect == {}


def test_submask_enumeration_is_charged_to_the_existing_work_budget(monkeypatch):
    ops, marks = program([
        (100, [op('INT_AND', UNKNOWN, var('const', 7), output=R),
               op('COPY', UNKNOWN, output=R), op('BRANCHIND', R)]),
    ])
    # Thirteen units cover operation/state costs if enumeration is not charged.
    # Killing the result prevents successor processing from consuming extra work.
    monkeypatch.setattr(arm_constants, '_MAX_WORK', 13)
    with pytest.raises(ValueError, match='analysis budget exceeded'):
        analyze_constants(ops, marks)
