"""CBRANCH edge facts in cyclic projection, without executing target code."""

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
SOURCE = var('register', 64, name='x8')
NARROW = var('register', 64, 4, name='w8')
FLAG = var('register', 80, name='flag')
COPY_FLAG = var('register', 88, name='copied_flag')
UNIQUE = var('unique', 128)
LINK = var('register', 240, name='x30')
MASK = (1 << 64) - 1


def _constant(number, size=8):
    return var('const', number, size)


def _branch(label, condition=None):
    return ('branch', label, condition)


def _lift(monkeypatch, entries, *, unroll=2, path_split=True, arg_count=2):
    # Relative P-Code branches keep instruction-local uniques alive. Substitute
    # only Context, retaining real graph discovery, lowering and LLVM checking.
    labels = {}
    index = 1  # program() inserts the single IMARK.
    for entry in entries:
        if isinstance(entry, str):
            labels[entry] = index
        else:
            index += 1
    body = []
    for entry in entries:
        if isinstance(entry, str):
            continue
        if isinstance(entry, tuple):
            _, target, condition = entry
            delta = labels[target] - (len(body) + 1)
            destination = _constant(delta & 0xffffffff, 4)
            entry = (op('BRANCH', destination) if condition is None else
                     op('CBRANCH', destination, condition))
        body.append(entry)
    ops, _ = program([(0x1100, body)])
    context = SimpleNamespace(translate=lambda *args, **kwargs: SimpleNamespace(ops=ops))
    monkeypatch.setattr(arm_cfg.pypcode, 'Context', lambda language: context)
    listing = [dict(mode=None, va=0x1100, size=4, file_offset=0)]
    return arm_lift.lift_arm(bytes(4), 'arm64-v8a', listing,
                             unroll=unroll, path_split=path_split, arg_count=arg_count)


def _diamond(setup, condition, taken, fallthrough):
    return ['entry', *setup, _branch('taken', condition),
            *fallthrough, _branch('join'),
            'taken', *taken, _branch('join'),
            # A syntactic cycle selects _unroll, but this edge is never taken.
            'join', _branch('entry', _constant(0, 1)), op('RETURN', LINK)]


@pytest.mark.parametrize('comparison', ['INT_EQUAL', 'INT_NOTEQUAL'])
@pytest.mark.parametrize('constant_first', [False, True], ids=['rhs-constant', 'lhs-constant'])
@pytest.mark.parametrize('copied_source', [False, True], ids=['register', 'copied-unique'])
def test_equality_edge_supplies_a_literal_divisor(monkeypatch, comparison, constant_first, copied_source):
    setup = [op('COPY', X0, output=SOURCE)]
    source = SOURCE
    if copied_source:
        setup.append(op('COPY', SOURCE, output=UNIQUE))
        source = UNIQUE
    operands = [_constant(7), source] if constant_first else [source, _constant(7)]
    setup.append(op(comparison, *operands, output=FLAG))
    equal = [op('INT_DIV', X1, source, output=X0)]
    different = [op('COPY', SOURCE, output=X0)]
    taken, fallthrough = ((equal, different) if comparison == 'INT_EQUAL' else (different, equal))
    text = _lift(monkeypatch, _diamond(setup, FLAG, taken, fallthrough))
    # The divisor gate needs an actual LLVM Constant before optimization. A
    # path-sensitive LLVM prefix simplification alone cannot satisfy this gate.
    for a, b, expected in [(7, 84, 12), (7, 0, 0), (0, 84, 0), (8, 84, 8), (MASK, 84, MASK)]:
        assert fold(text, a, b) == expected
    assert 'br i1' in text


@pytest.mark.parametrize('extension', ['INT_ZEXT', 'INT_SEXT'])
@pytest.mark.parametrize('negate', [False, True], ids=['plain', 'not-i1'])
def test_copied_boolean_flags_supply_exact_true_divisors(monkeypatch, extension, negate):
    small = var('unique', 256, 1)
    wrapped = var('unique', 264, 1)
    setup = [op('INT_EQUAL', X0, _constant(7), output=small)]
    boolean = small
    if negate:
        # BOOL_NEGATE emits an i1 xor with a literal true before extension.
        setup.append(op('BOOL_NEGATE', small, output=wrapped))
        boolean = wrapped
    setup.extend([op(extension, boolean, output=FLAG), op('COPY', FLAG, output=COPY_FLAG),
                  op('COPY', FLAG, output=UNIQUE)])
    taken = [op('INT_DIV', X1, UNIQUE, output=X0)]
    fallthrough = [op('COPY', _constant(19), output=X0)]
    text = _lift(monkeypatch, _diamond(setup, COPY_FLAG, taken, fallthrough))
    for a, expected in ([(7, 19), (0, 84)] if negate else [(7, 84), (0, 19)]):
        assert fold(text, a, 84) == expected


@pytest.mark.parametrize('extension', ['INT_ZEXT', 'INT_SEXT'])
@pytest.mark.parametrize('negate', [False, True])
def test_wrapped_comparison_still_proves_the_equal_operand(monkeypatch, extension, negate):
    small = var('unique', 256, 1)
    wrapped = var('unique', 264, 1)
    setup = [op('COPY', X0, output=SOURCE),
             op('INT_EQUAL', SOURCE, _constant(7), output=small)]
    boolean = small
    if negate:
        setup.append(op('BOOL_NEGATE', small, output=wrapped))
        boolean = wrapped
    setup.append(op(extension, boolean, output=FLAG))
    equal = [op('INT_DIV', X1, SOURCE, output=X0)]
    different = [op('COPY', SOURCE, output=X0)]
    taken, fallthrough = ((different, equal) if negate else (equal, different))
    text = _lift(monkeypatch, _diamond(setup, FLAG, taken, fallthrough))
    for a, expected in [(7, 12), (8, 8), (0, 0), (MASK, MASK)]:
        assert fold(text, a, 84) == expected


def test_nonzero_false_is_exact_zero_but_true_retains_the_full_word(monkeypatch):
    setup = [op('COPY', X0, output=SOURCE)]
    taken = [op('COPY', SOURCE, output=X0)]
    # Signed division by -1 accepts only a literal dividend. The false edge
    # proves zero, while the true edge must preserve 2, 255 and the high bits.
    fallthrough = [op('INT_SDIV', SOURCE, _constant(MASK), output=X0)]
    text = _lift(monkeypatch, _diamond(setup, SOURCE, taken, fallthrough))
    for a in (0, 1, 2, 255, 1 << 32, 1 << 63, MASK):
        assert fold(text, a, 84) == a


@pytest.mark.parametrize('comparison', ['INT_EQUAL', 'INT_NOTEQUAL'])
def test_inequality_edge_does_not_invent_an_operand_value(monkeypatch, comparison):
    setup = [op('COPY', X0, output=SOURCE),
             op(comparison, SOURCE, _constant(7), output=FLAG)]
    equal = [op('COPY', _constant(12), output=X0)]
    different = [op('INT_DIV', X1, SOURCE, output=X0)]
    taken, fallthrough = ((equal, different) if comparison == 'INT_EQUAL' else (different, equal))
    with pytest.raises(ValueError, match='nonconstant divisor'):
        _lift(monkeypatch, _diamond(setup, FLAG, taken, fallthrough))


def test_general_nonzero_true_is_not_a_literal_one(monkeypatch):
    setup = [op('COPY', X0, output=SOURCE)]
    with pytest.raises(ValueError, match='nonconstant divisor'):
        _lift(monkeypatch, _diamond(setup, SOURCE,
                                   [op('INT_DIV', X1, SOURCE, output=X0)],
                                   [op('COPY', _constant(0), output=X0)]))


def test_cached_narrow_equality_does_not_erase_unknown_x_high_bits(monkeypatch):
    narrow_copy = var('unique', 144, 4)
    quotient = var('unique', 152, 4)
    wide_quotient = var('unique', 160)
    setup = [op('COPY', X0, output=SOURCE), op('COPY', NARROW, output=narrow_copy),
             op('INT_EQUAL', narrow_copy, _constant(7, 4), output=FLAG)]
    taken = [op('INT_DIV', _constant(84, 4), narrow_copy, output=quotient),
             op('INT_ZEXT', quotient, output=wide_quotient),
             op('INT_ADD', SOURCE, wide_quotient, output=X0)]
    text = _lift(monkeypatch, _diamond(setup, FLAG, taken, [op('COPY', SOURCE, output=X0)]))
    for a, expected in [(7, 19), (0x100000007, 0x100000013),
                        (0x8000000000000007, 0x8000000000000013), (8, 8), (MASK, MASK)]:
        assert fold(text, a, 99) == expected


def test_narrow_comparison_does_not_prove_a_full_width_divisor(monkeypatch):
    setup = [op('COPY', X0, output=SOURCE),
             op('INT_EQUAL', NARROW, _constant(7, 4), output=FLAG)]
    with pytest.raises(ValueError, match='nonconstant divisor'):
        _lift(monkeypatch, _diamond(setup, FLAG,
                                   [op('INT_DIV', X1, SOURCE, output=X0)],
                                   [op('COPY', SOURCE, output=X0)]))


@pytest.mark.parametrize('destination', [SOURCE, FLAG], ids=['source-write', 'flag-write'])
def test_later_symbolic_write_replaces_an_old_edge_fact(monkeypatch, destination):
    setup = [op('COPY', X0, output=SOURCE),
             op('INT_EQUAL', SOURCE, _constant(7), output=FLAG)]
    taken = [op('COPY', X1, output=destination),
             op('INT_DIV', _constant(84), destination, output=X0)]
    with pytest.raises(ValueError, match='nonconstant divisor'):
        _lift(monkeypatch, _diamond(setup, FLAG, taken, [op('COPY', SOURCE, output=X0)]))


def test_new_boolean_ssa_does_not_reuse_a_previous_flag_fact(monkeypatch):
    setup = [op('INT_EQUAL', X0, _constant(7), output=FLAG)]
    taken = [op('INT_EQUAL', X1, _constant(9), output=FLAG),
             op('INT_DIV', _constant(84), FLAG, output=X0)]
    with pytest.raises(ValueError, match='nonconstant divisor'):
        _lift(monkeypatch, _diamond(setup, FLAG, taken, [op('COPY', _constant(0), output=X0)]))


@pytest.mark.parametrize('destination,increment', [(SOURCE, 12), (FLAG, 84)], ids=['source', 'flag'])
def test_overwrite_preserves_the_fact_on_an_unchanged_ssa_copy(monkeypatch, destination, increment):
    quotient = var('unique', 176)
    setup = [op('COPY', X0, output=SOURCE),
             op('INT_EQUAL', SOURCE, _constant(7), output=FLAG),
             op('COPY', destination, output=UNIQUE)]
    taken = [op('COPY', X1, output=destination),
             op('INT_DIV', _constant(84), UNIQUE, output=quotient),
             op('INT_ADD', destination, quotient, output=X0)]
    text = _lift(monkeypatch, _diamond(setup, FLAG, taken, [op('COPY', SOURCE, output=X0)]))
    for b, expected in [(0, increment), (9, increment + 9), (MASK, increment - 1)]:
        assert fold(text, 7, b) == expected
    assert fold(text, 8, 9) == 8


def test_boolean_sibling_facts_are_isolated_and_parent_branch_stays_symbolic(monkeypatch):
    finish = arm_lift._Block.finish
    branches = []

    def observe(block, graph, start, successors):
        before = dict(block.state)
        result = finish(block, graph, start, successors)
        if len(successors) == 2:
            assert block.state == before
            condition = block.builder.block.terminator.operands[0]
            assert not isinstance(condition, ir.Constant)
            branches.append(condition)
        return result

    monkeypatch.setattr(arm_lift._Block, 'finish', observe)
    setup = [op('INT_EQUAL', X0, _constant(7), output=FLAG),
             op('COPY', FLAG, output=COPY_FLAG)]
    text = _lift(monkeypatch, _diamond(setup, FLAG,
                                      [op('COPY', COPY_FLAG, output=X0)],
                                      [op('COPY', COPY_FLAG, output=X0)]))
    assert branches
    for a, expected in [(7, 1), (0, 0), (8, 0), (MASK, 0)]:
        assert fold(text, a, 99) == expected


@pytest.mark.parametrize('other_condition', [False, True], ids=['infinite-edge', 'unrelated-condition'])
def test_possible_infinite_path_is_not_discarded(monkeypatch, other_condition):
    loop = ([op('INT_LESS', X1, _constant(10), output=COPY_FLAG),
             _branch('loop', COPY_FLAG), op('RETURN', LINK)] if other_condition else [_branch('loop')])
    entries = ['entry', op('INT_EQUAL', X0, _constant(7), output=FLAG),
               _branch('loop', FLAG), op('RETURN', LINK), 'loop', *loop]
    with pytest.raises(ValueError, match='visit limit'):
        _lift(monkeypatch, entries)


@pytest.mark.parametrize('comparison', ['INT_LESS', 'INT_SLESS'])
def test_order_comparison_does_not_supply_a_literal_divisor(monkeypatch, comparison):
    setup = [op('COPY', X0, output=SOURCE),
             op(comparison, SOURCE, _constant(7), output=FLAG)]
    with pytest.raises(ValueError, match='nonconstant divisor'):
        _lift(monkeypatch, _diamond(setup, FLAG,
                                   [op('INT_DIV', X1, SOURCE, output=X0)],
                                   [op('COPY', SOURCE, output=X0)]))


@pytest.mark.parametrize('other_operand', ['argument', 'constant-expression'])
def test_equality_without_a_literal_constant_does_not_guess_a_divisor(monkeypatch, other_operand):
    other = X1
    setup = [op('COPY', X0, output=SOURCE)]
    if other_operand == 'constant-expression':
        other = var('unique', 184)
        setup.append(op('INT_ADD', _constant(3), _constant(4), output=other))
    setup.append(op('INT_EQUAL', SOURCE, other, output=FLAG))
    with pytest.raises(ValueError, match='nonconstant divisor'):
        _lift(monkeypatch, _diamond(setup, FLAG,
                                   [op('INT_DIV', _constant(84), SOURCE, output=X0)],
                                   [op('COPY', SOURCE, output=X0)]))


def test_zero_unroll_and_disabled_path_split_keep_their_rejections(monkeypatch):
    entries = _diamond([op('INT_EQUAL', X0, _constant(7), output=FLAG)], FLAG, [], [])
    with pytest.raises(ValueError, match='loops'):
        _lift(monkeypatch, entries, unroll=0, path_split=False)
    with pytest.raises(ValueError, match='constant branch condition'):
        _lift(monkeypatch, entries, path_split=False)


def _fork_tree(depth, padding=0):
    scratch = var('register', 96, name='scratch')
    entries = []
    for level in range(depth):
        source = var('register', level * 8, name=f'x{level}')
        copies = [op('COPY', _constant(0), output=scratch) for _ in range(padding)]
        entries.extend([f'level_{level}', op('INT_EQUAL', source, _constant(7), output=FLAG),
                        _branch(f'taken_{level}', FLAG), *copies, _branch(f'level_{level + 1}'),
                        f'taken_{level}', *copies, _branch(f'level_{level + 1}')])
    entries.extend([f'level_{depth}', _branch('level_0', _constant(0, 1)), op('RETURN', LINK)])
    return entries


def test_block_budget_is_shared_between_conditional_siblings(monkeypatch):
    optimize = arm_lift._optimize
    sizes = []

    def observe(module):
        sizes.append(sum(len(fn.blocks) for fn in module.functions))
        return optimize(module)

    monkeypatch.setattr(arm_lift, '_optimize', observe)
    entries = _fork_tree(3)
    text = _lift(monkeypatch, entries, arg_count=3)
    required = sizes[-1]
    assert 1 < required < 1024
    monkeypatch.setattr(arm_lift, 'MAX_BLOCKS', required)
    assert _lift(monkeypatch, entries, arg_count=3) == text
    monkeypatch.setattr(arm_lift, 'MAX_BLOCKS', required - 1)
    with pytest.raises(ValueError, match='budget exceeded'):
        _lift(monkeypatch, entries, arg_count=3)


def test_probe_work_budget_is_shared_between_conditional_siblings(monkeypatch):
    probe = arm_lift._constant_value
    charges = []

    def observe(block, value, remaining):
        result, left = probe(block, value, remaining)
        charges.append((remaining, left))
        return result, left

    monkeypatch.setattr(arm_lift, '_constant_value', observe)
    _lift(monkeypatch, _fork_tree(3), arg_count=3)
    assert len(charges) > 3
    assert charges[0][0] == 500_000
    assert all(left < before for before, left in charges)
    # Edge-fact discovery may spend the same allowance between LLVM probes.
    assert all(current[0] <= previous[1] for previous, current in zip(charges, charges[1:]))


def test_operation_budget_is_shared_between_conditional_siblings(monkeypatch):
    translate = arm_lift._Block.translate
    charged = []
    sizes = []

    def observe(block, graph, start):
        charged.append(graph.ends[start] - graph.starts[start])
        sizes.append(len(block.builder.function.blocks))
        return translate(block, graph, start)

    monkeypatch.setattr(arm_lift._Block, 'translate', observe)
    # Six independent selectors expand 126 handlers, each padded with COPYs
    # that emit no LLVM. One trace is small, but the shared 100k budget is not.
    with pytest.raises(ValueError, match='global budget exceeded'):
        _lift(monkeypatch, _fork_tree(6, padding=800), arg_count=6)
    assert 99_000 < sum(charged) <= 100_000
    assert max(sizes) < 1024
