"""Exact indirect-edge facts must not invent facts about other register views."""

from types import SimpleNamespace

import pytest

pytest.importorskip('pypcode')
llvm = pytest.importorskip('llvmlite.binding')
from llvmlite import ir

from karyo_android import arm_cfg, arm_lift
from test_arm_constants import op, program, var
from test_projection import fold


X0 = var('register', 0, name='x0')
X1 = var('register', 8, name='x1')
COUNTER = var('register', 16, name='x2')
TARGET = var('register', 64, name='x8')
NARROW = var('register', 64, 4, name='w8')
PC = var('register', 256, name='pc')
NARROW_PC = var('register', 256, 4, name='pc')
HIGH = var('register', 72, name='x9')
LINK = var('register', 240, name='x30')
UNIQUE = var('unique', 128)
CONDITION = var('unique', 256, 1)


def _const(value):
    return var('const', value)


def _jump(address):
    return op('BRANCH', var('ram', address))


def _lift(monkeypatch, blocks):
    # Only the SLEIGH translation boundary is substituted. Constant facts,
    # Graph construction, SSA state, dispatch and LLVM verification are real.
    ops, marks = program(blocks)
    listing = [dict(mode=None, va=address, size=4, file_offset=index * 4)
               for index, address in enumerate(marks)]
    context = SimpleNamespace(translate=lambda *args, **kwargs: SimpleNamespace(ops=ops))
    monkeypatch.setattr(arm_cfg.pypcode, 'Context', lambda language: context)
    return arm_lift.lift_arm(bytes(4 * len(listing)), 'arm64-v8a', listing,
                             unroll=2, path_split=True)


def _loop_blocks(view, *, overwrite=False, high_bits=False):
    setup = [op('COPY', _const(2), output=COUNTER),
             op('INT_AND', X0, _const(16), output=TARGET),
             op('INT_ADD', TARGET, _const(0x1200), output=TARGET)]
    if high_bits:
        setup.extend([op('INT_AND', X1, _const(1), output=HIGH),
                      op('INT_LEFT', HIGH, _const(32), output=HIGH),
                      op('INT_OR', HIGH, TARGET, output=TARGET)])
    dispatch = []
    if view is UNIQUE:
        dispatch.append(op('COPY', TARGET, output=UNIQUE))
    elif view is PC:
        dispatch.append(op('COPY', TARGET, output=PC))
    elif view is NARROW_PC:
        dispatch.append(op('COPY', NARROW, output=NARROW_PC))
    blocks = [(0x1100, setup + [_jump(0x1110)]),
              (0x1110, dispatch + [op('BRANCHIND', view)])]
    for address, increment, other in [(0x1200, 1, 0x1210), (0x1210, 10, 0x1200)]:
        body = []
        if overwrite:
            body.extend([op('INT_ADD', X0, _const(increment), output=X0),
                         op('COPY', _const(other), output=TARGET)])
        blocks.append((address, body + [_jump(0x1300)]))
    blocks.extend([
        (0x1300, [op('INT_SUB', COUNTER, _const(1), output=COUNTER),
                  op('INT_NOTEQUAL', COUNTER, _const(0), output=CONDITION),
                  op('CBRANCH', var('ram', 0x1110), CONDITION)]),
        (0x1304, ([] if overwrite else [op('COPY', TARGET, output=X0)]) + [op('RETURN', LINK)]),
    ])
    return blocks


@pytest.mark.parametrize('view,key', [(TARGET, 'x8'), (UNIQUE, ('tmp', 128, 8)), (PC, 'pc')],
                         ids=['full-register', 'unique', 'copied-pc'])
def test_full_target_edge_fact_is_local_and_target_writes_replace_it(monkeypatch, view, key):
    translate = arm_lift._Block.translate
    snapshots = []

    def observe(block, graph, start):
        address = graph.address[graph.starts[start]]
        if address in (0x1200, 0x1210):
            # Observe before IMARK drops instruction-local unique temporaries.
            snapshots.append((address, block.state.get(key), block.state.get('x8')))
        return translate(block, graph, start)

    monkeypatch.setattr(arm_lift._Block, 'translate', observe)
    text = _lift(monkeypatch, _loop_blocks(view, overwrite=True))
    assert snapshots
    assert all(isinstance(value, ir.Constant) and value.constant == address
               and isinstance(source, ir.Constant) and source.constant == address
               for address, value, source in snapshots)
    mask = (1 << 64) - 1
    for a in (0, 1, 16, 17, mask, 1 << 63):
        # Both handler orders visit +1 and +10 exactly once. Retaining the
        # first chosen target after its explicit write would produce +2/+20.
        assert fold(text, a, 99) == (a + 11) & mask
    with llvm.parse_assembly(text) as module:
        module.verify()


@pytest.mark.parametrize('view', [NARROW, NARROW_PC], ids=['w8', 'w8-copied-to-pc'])
def test_narrow_target_equality_does_not_zero_unknown_high_register_bits(monkeypatch, view):
    translate = arm_lift._Block.translate
    incoming_full_views = []

    def observe(block, graph, start):
        address = graph.address[graph.starts[start]]
        if address in (0x1200, 0x1210):
            incoming_full_views.append(block.state.get('x8'))
        return translate(block, graph, start)

    monkeypatch.setattr(arm_lift._Block, 'translate', observe)
    text = _lift(monkeypatch, _loop_blocks(view, high_bits=True))
    assert incoming_full_views
    assert all(isinstance(value, ir.Instruction) for value in incoming_full_views)
    for a in (0, 16, 17, (1 << 64) - 1):
        for b in (0, 1, 2, 3, (1 << 64) - 1):
            expected = ((b & 1) << 32) | (0x1200 + (a & 16))
            assert fold(text, a, b) == expected


@pytest.mark.parametrize('view', [TARGET, NARROW, UNIQUE, PC, NARROW_PC],
                         ids=['full-register', 'narrow', 'unique', 'copied-pc', 'narrow-pc'])
def test_edge_fact_is_written_only_after_real_exhaustive_target_comparison(monkeypatch, view):
    finish = arm_lift._Block.finish
    observed = []

    def observe(block, graph, start, successors):
        last = graph.ends[start] - 1
        if graph.ops[last].opcode.name == 'BRANCHIND' and len(successors) > 1:
            before = dict(block.state)
            result = finish(block, graph, start, successors)
            # finish emits comparisons against the original symbolic selector,
            # without replacing its parent's state with a chosen child value.
            assert block.state == before
            comparisons = [instruction for instruction in block.builder.block.instructions
                           if instruction.opname == 'icmp' and instruction.op == 'eq']
            assert comparisons
            comparison = comparisons[-1]
            assert not isinstance(comparison.operands[0], ir.Constant)
            assert isinstance(comparison.operands[1], ir.Constant)
            assert comparison.operands[1].constant == 0x1200
            terminator = block.builder.block.terminator
            assert terminator.opname == 'br' and len(terminator.operands) == 3
            # There are exactly two proven targets: one equality plus the
            # exhaustive final edge, not a fabricated default or first-edge guess.
            assert len(successors) == len(graph.indirect[last]) == 2
            assert list(terminator.operands[1:]) == successors
            observed.append(comparison)
            return result
        return finish(block, graph, start, successors)

    monkeypatch.setattr(arm_lift._Block, 'finish', observe)
    narrow = view is NARROW or view is NARROW_PC
    text = _lift(monkeypatch, _loop_blocks(view, high_bits=narrow))
    assert observed
    for a in (0, 16):
        for b in (0, 1):
            expected = 0x1200 + (a & 16)
            if narrow:
                expected |= (b & 1) << 32
            assert fold(text, a, b) == expected
