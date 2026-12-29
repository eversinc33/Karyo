"""Cyclic indirect dispatch limits and path isolation, without target execution."""

from types import SimpleNamespace

import pytest

pytest.importorskip('pypcode')
llvm = pytest.importorskip('llvmlite.binding')
from llvmlite import ir

from karyo_android import arm_cfg, arm_lift
from test_android import cli
from test_arm_constants import op, program, var
from test_arm_cyclic_dispatch import (A64_CONSTANT, CONSTANT_CASES, SYMBOLIC2,
                                      SYMBOLIC4, TABLE2, TABLE4, cyclic_image, lift_case)
from test_arm_multitarget import CALL_SET, CYCLE, THREE
from test_arm_tables import ARM_INTERWORK, table_image
from test_arm_unroll import BRANCH_LOOP
from test_elf import image, read_elf
from test_projection import fold


@pytest.mark.parametrize('code,machine,bits,mode,count', CONSTANT_CASES)
def test_default_still_rejects_cyclic_indirect_graphs(code, machine, bits, mode, count):
    with pytest.raises(ValueError, match='loops'):
        lift_case(code, machine=machine, bits=bits, mode=mode, count=count)


@pytest.mark.parametrize('path_split', [False, True])
def test_constant_dispatch_visit_bound_is_per_actual_destination(path_split):
    with pytest.raises(ValueError, match='visit limit'):
        lift_case(A64_CONSTANT, unroll=2, path_split=path_split)
    text = lift_case(A64_CONSTANT, unroll=3, path_split=path_split)['llvm_ir']
    assert fold(text, 3, 4) == 3


@pytest.mark.parametrize('code,table', [(SYMBOLIC2, TABLE2), (SYMBOLIC4, TABLE4)])
def test_siblings_do_not_share_visits_or_mutable_register_state(code, table):
    # Every sibling reaches the same dispatcher and counter block twice. A
    # global visits dict rejects this valid bound, while shared state changes
    # later siblings' x0 or decrements their x2 before their own first visit.
    text = lift_case(code, table, unroll=2, path_split=True)['llvm_ir']
    mask = (1 << 64) - 1
    choices = 2 if code == SYMBOLIC2 else 4
    for a in range(choices):
        for b in (0, 3, mask):
            expected = (a + 2 * b, a - 2 * b, a, a | b)[a] & mask
            assert fold(text, a, b) == expected
    with pytest.raises(ValueError, match='visit limit'):
        lift_case(code, table, unroll=1, path_split=True)
    # A failed expansion must not leave cached visits/state for the next lift.
    again = lift_case(code, table, unroll=2, path_split=True)['llvm_ir']
    assert again == text


def test_shared_block_budget_includes_every_dispatch_chain_block(monkeypatch):
    original = arm_lift._optimize
    final_sizes = []

    def observe(module):
        # Probe prefixes have a temporary ret and pending unreachable blocks.
        # The last call is always the completed module passed for verification.
        final_sizes.append(sum(len(fn.blocks) for fn in module.functions))
        return original(module)

    monkeypatch.setattr(arm_lift, '_optimize', observe)
    text = lift_case(SYMBOLIC4, TABLE4, unroll=2, path_split=True)['llvm_ir']
    required = final_sizes[-1]
    assert 1 < required <= 1024
    monkeypatch.setattr(arm_lift, 'MAX_BLOCKS', required)
    assert lift_case(SYMBOLIC4, TABLE4, unroll=2, path_split=True)['llvm_ir'] == text
    monkeypatch.setattr(arm_lift, 'MAX_BLOCKS', required - 1)
    with pytest.raises(ValueError, match='budget exceeded'):
        lift_case(SYMBOLIC4, TABLE4, unroll=2, path_split=True)


def test_probe_work_is_shared_between_indirect_siblings(monkeypatch):
    probe = arm_lift._constant_value
    specialize = arm_lift._edge_state
    charges = []
    edge_charges = []

    def observe(block, value, remaining):
        result, left = probe(block, value, remaining)
        charges.append((remaining, left))
        return result, left

    def observe_edge(state, selector, number, remaining, *, conditional):
        result, left = specialize(state, selector, number, remaining, conditional=conditional)
        charges.append((remaining, left))
        edge_charges.append((remaining, left))
        return result, left

    monkeypatch.setattr(arm_lift, '_constant_value', observe)
    monkeypatch.setattr(arm_lift, '_edge_state', observe_edge)
    lift_case(SYMBOLIC4, TABLE4, unroll=2, path_split=True)
    assert len(charges) > 4
    assert len(edge_charges) >= 4
    assert charges[0][0] == 500_000
    assert all(left < before for before, left in charges)
    assert all(current[0] == previous[1] for previous, current in zip(charges, charges[1:]))


@pytest.mark.parametrize('conditional', [False, True], ids=['indirect', 'conditional'])
def test_edge_fact_budget_has_an_exact_boundary_and_never_mutates_parent(conditional):
    module = ir.Module(name='fact_budget')
    function = ir.Function(module, ir.FunctionType(ir.IntType(64), [ir.IntType(64)]), name='facts')
    builder = ir.IRBuilder(function.append_basic_block('entry'))
    argument = function.args[0]
    flag = builder.zext(builder.icmp_unsigned('==', argument, ir.Constant(argument.type, 7)), ir.IntType(8))
    selector = builder.icmp_unsigned('!=', flag, ir.Constant(flag.type, 0)) if conditional else argument
    state = {'x0': argument, 'flag': flag}
    before = state.copy()
    chosen = 1 if conditional else 7
    specialized, remaining = arm_lift._edge_state(state, selector, chosen, 1000, conditional=conditional)
    cost = 1000 - remaining
    assert len(state) < cost < 1000
    assert isinstance(specialized['x0'], ir.Constant) and specialized['x0'].constant == 7
    exact, remaining = arm_lift._edge_state(state, selector, chosen, cost, conditional=conditional)
    assert exact == specialized and remaining == 0
    with pytest.raises(ValueError, match='edge fact budget exceeded'):
        arm_lift._edge_state(state, selector, chosen, cost - 1, conditional=conditional)
    assert state == before


def test_probe_exact_remaining_boundary_and_failure_remove_temporary_return():
    module = ir.Module(name='probe_budget')
    function = ir.Function(module, ir.FunctionType(ir.IntType(64), []), name='probe')
    builder = ir.IRBuilder(function.append_basic_block('entry'))
    value = builder.add(ir.Constant(ir.IntType(64), 3), ir.Constant(ir.IntType(64), 4))
    block = arm_lift._Block(builder, {}, SimpleNamespace(bits=64))
    original = tuple(builder.block.instructions)
    cost = len(original) + 1  # The temporary return is part of every probe.
    result, remaining = arm_lift._constant_value(block, value, cost)
    assert (result, remaining) == (7, 0)
    assert tuple(builder.block.instructions) == original
    with pytest.raises(ValueError, match='probe budget exceeded'):
        arm_lift._constant_value(block, value, cost - 1)
    assert tuple(builder.block.instructions) == original
    result, remaining = arm_lift._constant_value(block, value, cost)
    assert (result, remaining) == (7, 0)


def _synthetic_loop(monkeypatch, *, padding=0, bad_handler=None, rounds=3):
    """Exercise real Graph/SSA lowering with explicit synthetic P-Code only."""
    x0 = var('register', 0, name='x0')
    x1 = var('register', 8, name='x1')
    counter = var('register', 16, name='x2')
    scratch = var('register', 40, name='x5')
    target = var('register', 64, name='x8')
    condition = var('unique', 0, 1)
    link = var('register', 240, name='x30')

    def constant(value):
        return var('const', value)

    def jump(address):
        return op('BRANCH', var('ram', address))

    blocks = [
        (0x1100, [op('COPY', constant(rounds), output=counter), jump(0x1110)]),
        # Recompute a new SSA target each visit so a concrete incoming x8 edge
        # fact cannot eliminate the next symbolic dispatch's expansion cost.
        (0x1110, [op('INT_AND', x0, constant(3), output=target),
                  op('INT_MULT', target, constant(16), output=target),
                  op('INT_ADD', target, constant(0x1200), output=target),
                  op('BRANCHIND', target)]),
    ]
    for index in range(4):
        body = [op('COPY', constant(0), output=scratch) for _ in range(padding)]
        body.append(op('INT_ADD', x1, constant(index + 1), output=x1))
        if bad_handler is not None and index == 0:
            if bad_handler == 'sp':
                body.append(op('COPY', constant(0), output=var('register', 248, name='sp')))
            elif bad_handler == 'link':
                body.append(op('COPY', constant(0), output=link))
            elif bad_handler == 'unknown':
                body.append(op('COPY', var('register', 56, name='x7'), output=x1))
        blocks.append((0x1200 + index * 16, body + [jump(0x1300)]))
    blocks.extend([
        (0x1300, [op('INT_SUB', counter, constant(1), output=counter),
                  op('INT_NOTEQUAL', counter, constant(0), output=condition),
                  op('CBRANCH', var('ram', 0x1110), condition)]),
        (0x1304, [op('COPY', x1, output=x0), op('RETURN', link)]),
    ])
    ops, marks = program(blocks)
    listing = [dict(mode=None, va=address, size=4, file_offset=index * 4)
               for index, address in enumerate(marks)]
    context = SimpleNamespace(translate=lambda *args, **kwargs: SimpleNamespace(ops=ops))
    monkeypatch.setattr(arm_cfg.pypcode, 'Context', lambda language: context)
    return arm_lift.lift_arm(bytes(len(listing) * 4), 'arm64-v8a', listing,
                             unroll=rounds, path_split=True)


def test_operation_budget_is_shared_not_restarted_at_each_fork(monkeypatch):
    # Four rounds produce 4 + 16 + 64 + 256 handler copies. Each individual
    # path costs under 3,000 ops, but all paths together exceed 100,000 ops.
    # COPY padding emits no LLVM instructions, isolating the probe limit.
    translate = arm_lift._Block.translate
    charged = []
    block_counts = []

    def observe(block, graph, start):
        charged.append(graph.ends[start] - graph.starts[start])
        block_counts.append(len(block.builder.function.blocks))
        return translate(block, graph, start)

    monkeypatch.setattr(arm_lift._Block, 'translate', observe)
    with pytest.raises(ValueError, match='global budget exceeded'):
        _synthetic_loop(monkeypatch, padding=500, rounds=4)
    assert 99_000 < sum(charged) <= 100_000
    assert max(block_counts) < 1024


def test_synthetic_budget_control_has_complete_finite_edges(monkeypatch):
    text = _synthetic_loop(monkeypatch)
    for a in range(4):
        assert fold(text, a, 7) == 7 + 3 * (a + 1)


@pytest.mark.parametrize('bad,reason', [('sp', 'unbalanced stack'), ('link', 'return address'),
                                       ('unknown', 'unknown input')])
def test_one_bad_indirect_sibling_invalidates_the_whole_projection(monkeypatch, bad, reason):
    with pytest.raises(ValueError, match=reason):
        _synthetic_loop(monkeypatch, bad_handler=bad)


@pytest.mark.parametrize('path_split', [False, True])
def test_positive_unroll_does_not_change_acyclic_multitarget_projection(path_split):
    data = image(183, 64, THREE)
    original = read_elf(data, va=0x1100, count=64, lift=True)['llvm_ir']
    text = read_elf(data, va=0x1100, count=64, unroll=2, path_split=path_split)['llvm_ir']
    assert text == original
    assert fold(text, 0, 4) == 10
    assert fold(text, 1, 4) == 14


def test_conditional_loop_remains_a_conditional_not_an_indirect_dispatch():
    text = read_elf(image(183, 64, bytes.fromhex(BRANCH_LOOP)), va=0x1100, count=64,
                    unroll=2, path_split=True)['llvm_ir']
    assert fold(text, 0, 10) == 14
    assert fold(text, 1, 10) == 12


@pytest.mark.parametrize('bad', [0x1115, 0x9000])
def test_one_invalid_candidate_is_not_truncated_in_cyclic_mode(bad):
    raw = bytes.fromhex(TABLE4)
    # Preserve all three valid alternatives, replacing just one table value.
    table = (raw[:8] + bad.to_bytes(8, 'little') + raw[16:]).hex()
    with pytest.raises(ValueError, match='BRANCHIND'):
        lift_case(SYMBOLIC4, table, unroll=2, path_split=True)


def test_positive_unroll_requires_proven_same_isa():
    data = table_image(ARM_INTERWORK, '1c11000024110000', 40, 32)
    text = read_elf(data, va=0x1100, count=11, mode='arm',
                    unroll=2, path_split=True)['llvm_ir']
    assert fold(text, 0, 4, 32) == 0xfffffffc
    assert fold(text, 3, 4, 32) == 7
    changed_mode = table_image(ARM_INTERWORK, '1d11000024110000', 40, 32)
    with pytest.raises(ValueError, match='BRANCHIND'):
        read_elf(changed_mode, va=0x1100, count=11, mode='arm', unroll=2, path_split=True)


@pytest.mark.parametrize('depth', [0, 1])
def test_positive_unroll_does_not_relax_multitarget_call_rejection(depth):
    with pytest.raises(ValueError, match='CALLIND'):
        read_elf(image(183, 64, CALL_SET), va=0x1100, count=64, unroll=4,
                 path_split=True, inline_depth=depth)


@pytest.mark.parametrize('code,table,options,reason', [
    (CYCLE, '', ['--unroll', '4', '--path-split'], 'visit limit'),
    (SYMBOLIC2, TABLE2, ['--unroll', '2'], 'constant indirect target'),
    (SYMBOLIC4, TABLE4, ['--unroll', '1', '--path-split'], 'visit limit'),
])
def test_cli_rejected_cyclic_dispatch_has_no_partial_stdout(tmp_path, code, table, options, reason):
    path = tmp_path / 'cyclic.so'
    original = cyclic_image(code, table)
    path.write_bytes(original)
    result = cli(path, '--va', '0x1100', '--count', '64', '--llvm', *options)
    assert result.returncode == 2
    assert not result.stdout
    assert reason in result.stderr and 'Traceback' not in result.stderr
    assert path.read_bytes() == original
