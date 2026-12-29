"""Pure dataflow checks using synthetic P-Code, with no target execution."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from karyo_android import arm_constants
from karyo_android.arm_constants import direct_destination, analyze_constants


@dataclass
class _Var:
    space: object
    offset: int
    size: int
    name: str = ''

    def getRegisterName(self):
        return self.name

    def getUserDefinedOpName(self):
        return self.name


def var(space, offset, size=8, name=''):
    return _Var(SimpleNamespace(name=space), offset, size, name)


def op(name, *inputs, output=None):
    return SimpleNamespace(opcode=SimpleNamespace(name=name), inputs=inputs, output=output)


def program(blocks):
    ops, marks = [], {}
    for address, body in blocks:
        marks[address] = len(ops)
        ops.append(op('IMARK', var('ram', address, 4)))
        ops.extend(body)
    return ops, marks


R = var('register', 0, name='x8')
S = var('register', 8, name='x9')
UNKNOWN = var('register', 64, name='x0')
U = var('unique', 0)


@pytest.mark.parametrize('alternative', [None, 160, 170])
def test_join_requires_a_finite_definition_on_every_path(alternative):
    right = [] if alternative is None else [op('COPY', var('const', alternative), output=R)]
    ops, marks = program([
        (100, [op('CBRANCH', var('ram', 130), UNKNOWN)]),
        (110, [op('COPY', var('const', 160), output=R), op('BRANCH', var('ram', 140))]),
        (130, [op('BRANCH', var('ram', 135))]),
        (135, right + [op('BRANCH', var('ram', 140))]),
        (140, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (170, [op('RETURN', UNKNOWN)]),
    ])
    index = marks[140] + 1
    expected = {} if alternative is None else {index: tuple(sorted({marks[160], marks[alternative]}))}
    assert analyze_constants(ops, marks).indirect == expected


def test_late_loop_edge_revokes_an_already_discovered_target():
    ops, marks = program([
        (100, [op('COPY', var('const', 140), output=R), op('BRANCH', var('ram', 120))]),
        (120, [op('BRANCHIND', R)]),
        (140, [op('COPY', UNKNOWN, output=R), op('BRANCH', var('ram', 120))]),
    ])
    assert analyze_constants(ops, marks).indirect == {}


def test_invariant_constant_survives_a_backedge():
    ops, marks = program([
        (100, [op('COPY', var('const', 140), output=R), op('BRANCH', var('ram', 120))]),
        (120, [op('BRANCHIND', R)]),
        (140, [op('CBRANCH', var('ram', 120), UNKNOWN)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {marks[120] + 1: (marks[140],)}


def test_unreachable_listing_definitions_do_not_supply_a_target():
    ops, marks = program([
        (100, [op('BRANCH', var('ram', 140))]),
        (120, [op('COPY', var('const', 160), output=R)]),
        (140, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {}


@pytest.mark.parametrize('space,offset,size', [
    ('register', 0, 4), ('register', 4, 4), ('unique', 0, 4), ('unique', 4, 4),
])
def test_overlapping_unknown_write_invalidates_the_whole_binding(space, offset, size):
    target = R if space == 'register' else U
    ops, marks = program([
        (100, [op('COPY', var('const', 160), output=target),
               op('COPY', UNKNOWN, output=var(space, offset, size)), op('BRANCHIND', target)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {}


def test_read_a_narrow_view_from_a_complete_constant():
    ops, marks = program([
        (100, [op('COPY', var('const', 160 << 32), output=R),
               op('INT_ZEXT', var('register', 4, 4), output=S), op('BRANCHIND', S)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {marks[100] + 3: (marks[160],)}


@pytest.mark.parametrize('mutation', [
    op('LOAD', var('const', 0), var('const', 160), output=R),
    op('INT_DIV', var('const', 320), var('const', 2), output=R),
    op('CALLOTHER', var('const', 0)),
])
def test_unknown_outputs_and_processor_effects_kill_constants(mutation):
    ops, marks = program([
        (100, [op('COPY', var('const', 160), output=R), mutation, op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {}


def test_unique_temporaries_do_not_survive_an_instruction_boundary():
    ops, marks = program([
        (100, [op('COPY', var('const', 160), output=U)]),
        (120, [op('BRANCHIND', U)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {}


@pytest.mark.parametrize('indirect', [False, True])
def test_calls_preserve_callee_facts_but_invalidate_continuation(indirect):
    call = op('CALLIND', S) if indirect else op('CALL', var('ram', 180))
    ops, marks = program([
        (100, [op('COPY', var('const', 160), output=R),
               op('COPY', var('const', 180), output=S), call]),
        (120, [op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
        (180, [op('BRANCHIND', R)]),
    ])
    expected = {marks[100] + 3: (marks[180],)} if indirect else {}
    expected[marks[180] + 1] = (marks[160],)
    assert analyze_constants(ops, marks).indirect == expected


def test_zero_register_reads_zero_and_ignores_writes():
    zero = var('register', 24, name='xzr')
    ops, marks = program([
        (100, [op('COPY', var('const', 160), output=zero), op('BRANCHIND', zero)]),
        (0, [op('RETURN', UNKNOWN)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {marks[100] + 2: (marks[0],)}


@pytest.mark.parametrize('name,values,sizes,result', [
    ('COPY', [160], [4], 160),
    ('INT_ADD', [0xffffff00, 0x1a0], [4, 4], 160),
    ('INT_SUB', [200, 40], [4, 4], 160),
    ('INT_MULT', [10, 16], [4, 4], 160),
    ('INT_AND', [0x1a0, 0xff], [4, 4], 160),
    ('INT_OR', [128, 32], [4, 4], 160),
    ('INT_XOR', [128, 32], [4, 4], 160),
    ('INT_LEFT', [5, 5], [4, 4], 160),
    ('INT_RIGHT', [640, 2], [4, 4], 160),
    ('INT_SRIGHT', [0xffffff40, 1], [4, 4], 0xffffffa0),
    ('INT_LEFT', [160, 32], [4, 4], 0),
    ('INT_RIGHT', [160, 32], [4, 4], 0),
    ('INT_SRIGHT', [0x80000000, 32], [4, 4], 0xffffffff),
    ('INT_ZEXT', [160], [1], 160),
    ('INT_SEXT', [160], [1], 0xffffffa0),
    ('INT_2COMP', [0xffffff60], [4], 160),
    ('INT_NEGATE', [0xffffff5f], [4], 160),
    ('SUBPIECE', [0xa000, 1], [4, 4], 160),
    ('PIECE', [0, 160], [1, 1], 160),
])
def test_existing_address_constant_subset(name, values, sizes, result):
    out = var('register', 0, 4)
    inputs = [var('const', number, size) for number, size in zip(values, sizes)]
    ops, marks = program([
        (100, [op(name, *inputs, output=out), op('BRANCHIND', out)]),
        (result, [op('RETURN', UNKNOWN)]),
    ])
    assert analyze_constants(ops, marks).indirect == {marks[100] + 2: (marks[result],)}


def test_direct_relative_destination_and_missing_target():
    ops = [op('RETURN', UNKNOWN), op('BRANCH', var('const', 0xffffffff, 4))]
    assert direct_destination(ops, {}, 1) == 0
    assert direct_destination([op('BRANCH', var('ram', 160))], {}, 0) is None
    assert direct_destination([op('BRANCH', R)], {}, 0) is None
    assert analyze_constants([], {}).indirect == {}


def test_direct_only_graph_does_not_spend_indirect_analysis_budget(monkeypatch):
    ops, marks = program([(100, [op('RETURN', UNKNOWN)])])
    monkeypatch.setattr(arm_constants, '_MAX_WORK', 0)
    monkeypatch.setattr(arm_constants, '_MAX_BLOCKS', 0)
    assert analyze_constants(ops, marks).indirect == {}


@pytest.mark.parametrize('budget,value', [('_MAX_BLOCKS', 1), ('_MAX_WORK', 2)])
def test_analysis_budgets_fail_closed(monkeypatch, budget, value):
    ops, marks = program([
        (100, [op('COPY', var('const', 160), output=R), op('BRANCHIND', R)]),
        (160, [op('RETURN', UNKNOWN)]),
    ])
    monkeypatch.setattr(arm_constants, budget, value)
    with pytest.raises(ValueError, match='indirect target analysis budget exceeded'):
        analyze_constants(ops, marks)
