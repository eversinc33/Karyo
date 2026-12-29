"""Global-store joins with real LLVM predecessors, without target execution."""

from types import SimpleNamespace

import pytest

pytest.importorskip('pypcode')
llvm = pytest.importorskip('llvmlite.binding')
from llvmlite import ir

from karyo_android import arm_lift
from karyo_android.overlay import Overlay
from test_arm_constants import op, var
from test_projection import fold


BASE = 0x2000
INITIAL = bytes(range(7, 39))
RAM = SimpleNamespace(getSpaceFromConst=lambda: SimpleNamespace(name='ram'))
RESULT = var('unique', 0x100)
ADDRESS = var('register', 64, name='x8')
ALIAS = var('register', 72, name='x9')


class _Flow:
    """Build diamonds with independent dictionaries and actual terminating edges."""

    def __init__(self):
        self.module = ir.Module()
        word = ir.IntType(64)
        self.function = ir.Function(self.module, ir.FunctionType(word, [word, word]),
                                    name='karyo_1100')
        self.overlay = Overlay([(BASE, INITIAL, True, len(INITIAL))])
        self.block = self.at(self.function.append_basic_block('entry'), {})

    def at(self, basic_block, state):
        return arm_lift._Block(ir.IRBuilder(basic_block), state,
                               SimpleNamespace(bits=64), self.overlay)

    def split(self, block=None):
        block = self.block if block is None else block
        left = self.function.append_basic_block()
        right = self.function.append_basic_block()
        condition = block.builder.icmp_unsigned('!=', self.function.args[0],
                                                ir.Constant(ir.IntType(64), 0))
        block.builder.cbranch(condition, left, right)
        return self.at(left, block.state.copy()), self.at(right, block.state.copy())

    def join(self, *blocks, reverse=False):
        destination = self.function.append_basic_block()
        sources = []
        for block in blocks:
            block.builder.branch(destination)
            sources.append((block.builder.block, block.state))
        if reverse:
            sources.reverse()
        builder = ir.IRBuilder(destination)
        state = arm_lift._join(builder, sources)
        self.block = arm_lift._Block(builder, state, SimpleNamespace(bits=64), self.overlay)
        return self.block

    def finish(self, value=None):
        builder = self.block.builder
        if value is None:
            value = ir.Constant(ir.IntType(64), 0)
        elif value.type.width < 64:
            value = builder.zext(value, ir.IntType(64))
        builder.ret(value)
        text = str(self.module)
        with llvm.parse_assembly(text) as parsed:
            parsed.verify()
        return text


def _store(block, address, value, width=1):
    pointer = var('const', address) if isinstance(address, int) else address
    block.memory(op('STORE', RAM, pointer, var('const', value, width)), ())


def _load(block, address=BASE, width=1):
    pointer = var('const', address) if isinstance(address, int) else address
    output = var('unique', RESULT.offset, width)
    block.memory(op('LOAD', RAM, pointer, output=output), ())
    return block.read(output)


def _reject(block, address=BASE, width=1):
    with pytest.raises(ValueError, match='partial prior store'):
        _load(block, address, width)


@pytest.mark.parametrize('reverse', [False, True], ids=['store-first', 'store-last'])
def test_conditional_byte_store_never_reverts_to_elf_initial(reverse):
    flow = _Flow()
    left, right = flow.split()
    _store(left, BASE, 99)
    joined = flow.join(left, right, reverse=reverse)
    _reject(joined)
    # A rejected address must not poison a disjoint untouched initial byte.
    text = flow.finish(_load(joined, BASE + 1))
    assert fold(text, 0, 0) == INITIAL[1]
    assert fold(text, 1, 0) == INITIAL[1]


@pytest.mark.parametrize('reverse', [False, True])
def test_different_predecessor_addresses_are_both_remembered(reverse):
    flow = _Flow()
    left, right = flow.split()
    _store(left, BASE, 99)
    _store(right, BASE + 2, 77)
    joined = flow.join(left, right, reverse=reverse)
    for address, width in [(BASE, 1), (BASE + 2, 1), (BASE, 4)]:
        _reject(joined, address, width)
    text = flow.finish(_load(joined, BASE + 4, 4))
    assert fold(text, 1, 0) == int.from_bytes(INITIAL[4:8], 'little')


@pytest.mark.parametrize('offset,width', [(0, 1), (1, 2), (3, 1)])
def test_partial_overwrite_does_not_clean_unknown_word(offset, width):
    flow = _Flow()
    left, right = flow.split()
    _store(left, BASE, 0x11223344, 4)
    joined = flow.join(left, right)
    _store(joined, BASE + offset, 0, width)
    _reject(joined, BASE, 4)
    # Only the overwritten subrange becomes available again.
    text = flow.finish(_load(joined, BASE + offset, width))
    assert fold(text, 0, 0) == 0
    assert fold(text, 1, 0) == 0


@pytest.mark.parametrize('other_writes', [False, True], ids=['absent', 'known'])
def test_unknown_write_survives_nested_join_and_single_predecessor_copy(other_writes):
    flow = _Flow()
    outer_left, outer_right = flow.split()
    left, right = flow.split(outer_left)
    _store(left, BASE, 99)
    joined = flow.join(left, right)
    copied = flow.join(joined)
    _reject(copied)
    if other_writes:
        _store(outer_right, BASE, 55)
    joined = flow.join(copied, outer_right)
    _reject(joined)
    flow.finish()


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('opaque', [False, True], ids=['incompatible-width', 'opaque-value'])
def test_incompatible_global_byte_values_remain_unreadable(reverse, opaque):
    flow = _Flow()
    left, right = flow.split()
    _store(left, BASE, 99)
    right.state['global', BASE] = (arm_lift._Frame(-8) if opaque else
                                   ir.Constant(ir.IntType(16), 77))
    joined = flow.join(left, right, reverse=reverse)
    _reject(joined)
    flow.finish()


@pytest.mark.parametrize('overlap', [False, True], ids=['whole-word', 'overlapping-stores'])
def test_complete_overwrite_restores_readability(overlap):
    flow = _Flow()
    left, right = flow.split()
    _store(left, BASE, 0x11223344, 4)
    joined = flow.join(left, right)
    if overlap:
        _store(joined, BASE, 0xBBAA, 2)
        _store(joined, BASE + 1, 0xDDCC, 2)
        _store(joined, BASE + 3, 0xEE, 1)
        expected = 0xEEDDCCAA
    else:
        _store(joined, BASE, 0xA1B2C3D4, 4)
        expected = 0xA1B2C3D4
    text = flow.finish(_load(joined, BASE, 4))
    assert fold(text, 0, 0) == expected
    assert fold(text, 1, 0) == expected


@pytest.mark.parametrize('same', [False, True], ids=['phi', 'equal-value'])
def test_fully_defined_predecessors_keep_little_endian_word_values(same):
    flow = _Flow()
    first, second = 0x12345678, 0x12345678 if same else 0xABCDEF09
    if same:
        _store(flow.block, BASE, first, 4)
    left, right = flow.split()
    if not same:
        _store(left, BASE, first, 4)
        _store(right, BASE, second, 4)
    joined = flow.join(left, right)
    text = flow.finish(_load(joined, BASE, 4))
    assert fold(text, 1, 0) == first
    assert fold(text, 0, 0) == second
    if not same:
        assert 'phi  i8' in text or 'phi i8' in text


@pytest.mark.parametrize('reverse', [False, True])
def test_overlapping_predecessor_stores_only_merge_the_common_bytes(reverse):
    flow = _Flow()
    left, right = flow.split()
    _store(left, BASE, 0x11223344, 4)
    _store(right, BASE + 1, 0xBBAA, 2)
    joined = flow.join(left, right, reverse=reverse)
    for address, width in [(BASE, 1), (BASE + 3, 1), (BASE, 4)]:
        _reject(joined, address, width)
    text = flow.finish(_load(joined, BASE + 1, 2))
    assert fold(text, 1, 0) == 0x2233
    assert fold(text, 0, 0) == 0xBBAA


def test_no_store_join_reads_original_word_without_seeding_state():
    flow = _Flow()
    left, right = flow.split()
    joined = flow.join(left, right)
    before = joined.state.copy()
    value = _load(joined, BASE, 4)
    assert {k: v for k, v in joined.state.items() if k != ('tmp', RESULT.offset, 4)} == before
    text = flow.finish(value)
    assert fold(text, 0, 0) == int.from_bytes(INITIAL[:4], 'little')


def test_address_alias_and_child_overwrite_do_not_mutate_join_sources():
    flow = _Flow()
    flow.block.write(ADDRESS, ir.Constant(ir.IntType(64), BASE))
    flow.block.write(ALIAS, flow.block.read(ADDRESS))
    left, right = flow.split()
    _store(left, ALIAS, 99)
    # Observe both independent sources before their terminating join edges.
    assert _load(left, ALIAS).type == ir.IntType(8)
    assert _load(right, ALIAS).constant == INITIAL[0]
    snapshots = left.state.copy(), right.state.copy()
    joined = flow.join(left, right)
    assert left.state == snapshots[0] and right.state == snapshots[1]
    _reject(joined, ADDRESS)
    parent = joined.state.copy()
    child = flow.join(joined)
    _store(child, ADDRESS, 55)
    assert joined.state == parent
    assert left.state == snapshots[0] and right.state == snapshots[1]
    text = flow.finish(_load(child, ALIAS))
    assert fold(text, 0, 0) == 55
    assert fold(text, 1, 0) == 55


def test_non_global_partial_definitions_remain_unavailable():
    flow = _Flow()
    left, right = flow.split()
    left.write(ADDRESS, ir.Constant(ir.IntType(64), 99))
    left.write(RESULT, ir.Constant(ir.IntType(64), 99))
    stack = var('register', 80, name='stack_address')
    for block in (left, right):
        block.write(stack, arm_lift._Frame(-8))
    _store(left, stack, 99, 8)
    joined = flow.join(left, right)
    for value in (joined.read(ADDRESS), joined.read(RESULT)):
        with pytest.raises(ValueError, match='unknown input'):
            arm_lift._integer(value, 'test value')
    with pytest.raises(ValueError, match='unresolved or partial stack reload'):
        _load(joined, stack, 8)
    # The global initial-value facility must not initialize registers or stack.
    text = flow.finish(_load(joined, BASE))
    assert fold(text, 0, 0) == INITIAL[0]
