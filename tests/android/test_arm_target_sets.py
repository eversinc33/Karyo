"""Finite indirect target facts, tested without executing target code."""

import pytest

from karyo_android.arm_constants import analyze_constants
from test_arm_constants import R, S, UNKNOWN, op, program, var


def _choices(start, join, register, values):
    return [(start + 10 * index, [
        op('COPY', var('const', value, register.size), output=register),
        op('CBRANCH', var('ram', join), UNKNOWN) if index < len(values) - 1
        else op('BRANCH', var('ram', join)),
    ]) for index, value in enumerate(values)]


def test_finite_join_preserves_all_local_targets():
    ops, marks = program([
        (100, [op('CBRANCH', var('ram', 130), UNKNOWN)]),
        (110, [op('COPY', var('const', 160), output=R), op('BRANCH', var('ram', 140))]),
        (130, [op('COPY', var('const', 170), output=R)]),
        (140, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (170, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {marks[140] + 1: (marks[160], marks[170])}


@pytest.mark.parametrize('count', [1, 2, 8, 9])
def test_target_set_limit_never_truncates_a_reachable_alternative(count):
    values = [4000 + 16 * index for index in range(count)]
    ops, marks = program(_choices(1000, 2000, R, values) + [
        (2000, [op('BRANCHIND', R)]),
    ] + [(value, [op('RETURN', UNKNOWN)]) for value in values])
    expected = {marks[2000] + 1: tuple(marks[value] for value in values)} if count <= 8 else {}
    assert analyze_constants(ops, marks).indirect == expected


def test_narrow_values_are_masked_before_the_set_limit():
    byte = var('register', 0, 1)
    ops, marks = program(_choices(1000, 2000, byte, [160 + 256 * i for i in range(9)]) + [
        (2000, [op('BRANCHIND', byte)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {marks[2000] + 1: (marks[160],)}


@pytest.mark.parametrize('outside', [4001, 9000])
def test_one_nonboundary_or_external_value_invalidates_the_whole_set(outside):
    ops, marks = program(_choices(1000, 2000, R, [4000, outside]) + [
        (2000, [op('BRANCHIND', R)]),
        (4000, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {}


@pytest.mark.parametrize('mutation', [
    op('COPY', UNKNOWN, output=R),
    op('COPY', UNKNOWN, output=var('register', 0, 4)),
    op('COPY', UNKNOWN, output=var('register', 4, 4)),
    op('LOAD', var('const', 0), var('const', 4000), output=R),
    op('CALLOTHER', var('const', 0)),
])
def test_finite_values_do_not_survive_unknown_outputs_or_overlapping_writes(mutation):
    ops, marks = program(_choices(1000, 2000, R, [4000, 4016]) + [
        (2000, [mutation, op('BRANCHIND', R)]),
        (4000, [op('RETURN', UNKNOWN)]),
        (4016, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {}


def test_every_alternative_of_a_contained_register_view_is_preserved():
    ops, marks = program(_choices(1000, 2000, R, [4000 << 32, 4016 << 32]) + [
        (2000, [op('INT_ZEXT', var('register', 4, 4), output=S), op('BRANCHIND', S)]),
        (4000, [op('RETURN', UNKNOWN)]),
        (4016, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {marks[2000] + 2: (marks[4000], marks[4016])}


def test_arithmetic_masks_each_result_to_the_output_width():
    word = var('register', 0, 4)
    ops, marks = program(_choices(1000, 2000, word, [0xffffff00, 0x7fffff00]) + [
        (2000, [op('INT_ADD', word, var('const', 0x1a0, 4), output=word), op('BRANCHIND', word)]),
        (160, [op('RETURN', UNKNOWN)]),
        (0x800000a0, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {marks[2000] + 2: (marks[160], marks[0x800000a0])}


@pytest.mark.parametrize('left,right,targets', [
    ([4000, 4016], [0, 16], [4000, 4016, 4032]),
    ([4000, 4016, 4032], [0, 4, 8], [4000, 4004, 4008, 4016, 4020, 4024, 4032, 4036, 4040]),
])
def test_operand_combinations_are_exhaustive_or_wholly_unknown(left, right, targets):
    ops, marks = program(_choices(1000, 1500, R, left) + _choices(1500, 2000, S, right) + [
        (2000, [op('INT_ADD', R, S, output=R), op('BRANCHIND', R)]),
    ] + [(value, [op('RETURN', UNKNOWN)]) for value in targets])
    expected = {marks[2000] + 2: tuple(marks[value] for value in targets)} if len(targets) <= 8 else {}
    assert analyze_constants(ops, marks).indirect == expected


@pytest.mark.parametrize('call', [op('CALL', var('ram', 5000)), op('CALLIND', S)])
def test_calls_pass_finite_facts_to_callee_not_continuation(call):
    ops, marks = program(_choices(1000, 2000, R, [4000, 4016]) + [
        (2000, [op('COPY', var('const', 5000), output=S), call]),
        (3000, [op('BRANCHIND', R)]),
        (4000, [op('RETURN', UNKNOWN)]),
        (4016, [op('RETURN', UNKNOWN)]),
        (5000, [op('BRANCHIND', R)]),
    ])
    expected = {marks[2000] + 2: (marks[5000],)} if call.opcode.name == 'CALLIND' else {}
    expected[marks[5000] + 1] = (marks[4000], marks[4016])
    assert analyze_constants(ops, marks).indirect == expected


def test_a_late_backedge_adds_all_new_targets_until_the_fixed_point():
    ops, marks = program([
        (100, [op('COPY', var('const', 140), output=R), op('BRANCH', var('ram', 120))]),
        (120, [op('BRANCHIND', R)]),
        (140, [op('COPY', var('const', 160), output=R), op('BRANCH', var('ram', 120))]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {marks[120] + 1: (marks[140], marks[160])}


def test_a_late_undefined_path_revokes_an_already_finite_set():
    ops, marks = program(_choices(1000, 2000, R, [4000, 4016]) + [
        (2000, [op('BRANCHIND', R)]),
        (4000, [op('RETURN', UNKNOWN)]),
        (4016, [op('COPY', UNKNOWN, output=R), op('BRANCH', var('ram', 2000))]),
    ])
    assert analyze_constants(ops, marks).indirect == {}
