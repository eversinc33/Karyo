"""Finite LOAD facts must be complete before supplying any dispatch alternative."""

from types import SimpleNamespace

import pytest

from karyo_android import arm_constants
from karyo_android.arm_constants import analyze_constants
from karyo_android.overlay import Overlay
from test_arm_constants import R, S, UNKNOWN, op, program, var
from test_arm_target_sets import _choices


TABLE = (160).to_bytes(8, 'little') + (170).to_bytes(8, 'little')
READ_ONLY = Overlay([(0x1000, TABLE, False, 16)])


def load(address=S, output=R, space='ram'):
    address_space = SimpleNamespace(getSpaceFromConst=lambda: SimpleNamespace(name=space))
    return op('LOAD', address_space, address, output=output)


def table_program(addresses):
    return program(_choices(1000, 2000, S, addresses) + [
        (2000, [load(), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (170, [op('RETURN', UNKNOWN)]),
    ])


def test_every_table_address_and_value_is_preserved_at_a_join():
    ops, marks = table_program([0x1000, 0x1008])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY)
    assert facts.loads == {marks[2000] + 1: ((0x1000, 160), (0x1008, 170))}
    assert facts.indirect == {marks[2000] + 2: (marks[160], marks[170])}


@pytest.mark.parametrize('overlay', [
    Overlay(),
    Overlay([(0x1000, TABLE[:8], False, 8)]),
    Overlay([(0x1000, TABLE[:8], False, 16)]),
    Overlay([(0x1000, TABLE, True, 16)]),
    Overlay([(0x1000, TABLE[:8], False, 8), (0x1008, TABLE[8:], True, 8)]),
    Overlay([(0x1000, TABLE, False, 16)], [(0x100f, 1)]),
    Overlay([(0x1000, TABLE, False, 16)], [(0xfff, 2)]),
    Overlay([(0x1000, TABLE, False, 16), (0x1008, TABLE[8:], False, 8)]),
    Overlay([(0x1000, TABLE, False, 16), (0x100f, b'\xff', True, 1)]),
], ids=['unmapped', 'missing-last', 'bss-last', 'writable', 'mixed-writable',
        'relocated-last-byte', 'relocated-first-byte', 'overlap', 'partial-overlap'])
def test_any_invalid_candidate_revokes_the_whole_load_and_target_set(overlay):
    ops, marks = table_program([0x1000, 0x1008])
    facts = analyze_constants(ops, marks, overlay=overlay)
    assert facts.loads == {} and facts.indirect == {}


@pytest.mark.parametrize('width,expected', [(1, 1), (2, 0x0201), (4, 0x04030201), (8, 0x0807060504030201)])
def test_little_endian_entries_are_unsigned_and_do_not_require_an_indirect_branch(width, expected):
    out = var('register', 0, width)
    ops, marks = program([(100, [load(var('const', 0x1000), out), op('RETURN', UNKNOWN)])])
    facts = analyze_constants(ops, marks, overlay=Overlay([(0x1000, bytes(range(1, 9)), False, 8)]))
    assert facts.loads == {1: ((0x1000, expected),)} and facts.indirect == {}


@pytest.mark.parametrize('space,width', [('register', 8), ('ram', 3), ('ram', 16)])
def test_unsupported_space_or_width_is_unknown(space, width):
    ops, marks = program([(100, [load(var('const', 0x1000), var('register', 0, width), space),
                                op('BRANCHIND', R)])])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY)
    assert facts.loads == {} and facts.indirect == {}


@pytest.mark.parametrize('count', [8, 9])
def test_address_set_limit_is_checked_before_collapsing_duplicate_table_values(count):
    raw = (160).to_bytes(8, 'little') * count
    ops, marks = table_program([0x1000 + 8 * index for index in range(count)])
    facts = analyze_constants(ops, marks, overlay=Overlay([(0x1000, raw, False, len(raw))]))
    if count == 8:
        assert facts.loads == {marks[2000] + 1: tuple((0x1000 + 8 * i, 160) for i in range(8))}
        assert facts.indirect == {marks[2000] + 2: (marks[160],)}
    else:
        assert facts.loads == {} and facts.indirect == {}


def test_masked_addresses_are_not_rounded_to_assumed_table_entry_boundaries():
    ops, marks = program([(100, [op('INT_AND', UNKNOWN, var('const', 1), output=S),
                                op('INT_ADD', S, var('const', 0x1000), output=S),
                                load(), op('BRANCHIND', R)])])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY)
    assert facts.loads == {3: ((0x1000, 160), (0x1001, 0xaa00000000000000))}
    assert facts.indirect == {}


def test_unknown_incoming_address_invalidates_an_otherwise_valid_table_load():
    ops, marks = program([
        (100, [op('CBRANCH', var('ram', 130), UNKNOWN)]),
        (110, [op('COPY', var('const', 0x1000), output=S), op('BRANCH', var('ram', 140))]),
        (130, []),
        (140, [load(), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY)
    assert facts.loads == {} and facts.indirect == {}


def test_a_late_unknown_backedge_revokes_stale_load_facts():
    ops, marks = program([
        (100, [op('COPY', var('const', 0x1000), output=S), op('BRANCH', var('ram', 120))]),
        (120, [load(), op('BRANCHIND', R)]),
        (160, [op('COPY', UNKNOWN, output=S), op('BRANCH', var('ram', 120))]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY)
    assert facts.loads == {} and facts.indirect == {}


def test_a_late_valid_backedge_extends_load_and_indirect_alternatives_together():
    ops, marks = program([
        (100, [op('COPY', var('const', 0x1000), output=S), op('BRANCH', var('ram', 120))]),
        (120, [load(), op('BRANCHIND', R)]),
        (160, [op('COPY', var('const', 0x1008), output=S), op('BRANCH', var('ram', 120))]),
        (170, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY)
    assert facts.loads == {marks[120] + 1: ((0x1000, 160), (0x1008, 170))}
    assert facts.indirect == {marks[120] + 2: (marks[160], marks[170])}


@pytest.mark.parametrize('indirect', [False, True])
def test_calls_preserve_callee_table_facts_but_invalidate_continuation(indirect):
    call = op('CALLIND', R) if indirect else op('CALL', var('ram', 180))
    ops, marks = program([
        (100, [op('COPY', var('const', 0x1000), output=S),
               op('COPY', var('const', 180), output=R), call]),
        (120, [load(), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (180, [load(), op('BRANCHIND', R)]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY)
    assert facts.loads == {marks[180] + 1: ((0x1000, 160),)}
    expected = {marks[100] + 3: (marks[180],)} if indirect else {}
    expected[marks[180] + 2] = (marks[160],)
    assert facts.indirect == expected


@pytest.mark.parametrize('offset', [8, 12])
def test_overlapping_pointer_writes_invalidate_table_loads(offset):
    ops, marks = program([
        (100, [op('COPY', var('const', 0x1000), output=S),
               op('COPY', UNKNOWN, output=var('register', offset, 4)), load(), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    facts = analyze_constants(ops, marks, overlay=READ_ONLY)
    assert facts.loads == {} and facts.indirect == {}


def test_address_width_wrap_does_not_read_past_the_target_address_space():
    address = var('const', 0xfffffffc, 4)
    ops, marks = program([(100, [load(address), op('BRANCHIND', R)]), (160, [op('RETURN', UNKNOWN)])])
    overlay = Overlay([(0xfffffffc, TABLE[:8], False, 8)])
    facts = analyze_constants(ops, marks, overlay=overlay)
    assert facts.loads == {} and facts.indirect == {}


def test_table_byte_reads_are_charged_to_the_shared_work_budget(monkeypatch):
    monkeypatch.setattr(arm_constants, '_MAX_WORK', 6)
    ops, marks = program([(100, [load(var('const', 0x1000), var('register', 0, 1)),
                                op('RETURN', UNKNOWN)])])
    assert analyze_constants(ops, marks, overlay=READ_ONLY).loads == {1: ((0x1000, 160),)}
    ops, marks = program([(100, [load(var('const', 0x1000)), op('RETURN', UNKNOWN)])])
    with pytest.raises(ValueError, match='analysis budget exceeded'):
        analyze_constants(ops, marks, overlay=READ_ONLY)


def test_file_backed_table_reads_do_not_change_normal_zero_fill_behavior():
    overlay = Overlay([(0x1000, b'\x01', False, 8)])
    assert overlay.read_const(0x1000, 8) == b'\x01' + bytes(7)
    with pytest.raises(ValueError, match='file-backed'):
        overlay.read_const(0x1000, 8, file_backed=True)
