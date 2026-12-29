"""Bounded Boolean edge facts, checked by static LLVM folding only."""

import pytest

pytest.importorskip('pypcode')
pytest.importorskip('llvmlite.binding')
from llvmlite import ir

from karyo_android import arm_lift
from test_arm_branch_facts import (
    COPY_FLAG, FLAG, LINK, MASK, NARROW, SOURCE, UNIQUE, X0, X1,
    _branch, _constant, _diamond, _lift,
)
from test_arm_constants import op, var
from test_projection import fold


OTHER = var('register', 72, name='x9')
P = var('unique', 256, 1)
Q = var('unique', 264, 1)
R = var('unique', 272, 1)
INNER = var('unique', 280, 1)
NOT_INNER = var('unique', 288, 1)
OLD = var('unique', 296)
SCRATCH = var('unique', 304)
LEFT_QUOTIENT = var('unique', 312)
RIGHT_QUOTIENT = var('unique', 320)


def _pair(kind):
    comparison = 'INT_EQUAL' if kind == 'BOOL_AND' else 'INT_NOTEQUAL'
    return [op('COPY', X0, output=SOURCE), op('COPY', X1, output=OTHER),
            op(comparison, SOURCE, _constant(7), output=P),
            op(comparison, _constant(9), OTHER, output=Q),
            op(kind, P, Q, output=FLAG)]


def _two_divisors():
    return [op('INT_DIV', _constant(84), SOURCE, output=LEFT_QUOTIENT),
            op('INT_DIV', _constant(90), OTHER, output=RIGHT_QUOTIENT),
            op('INT_ADD', LEFT_QUOTIENT, RIGHT_QUOTIENT, output=X0)]


@pytest.mark.parametrize('kind', ['BOOL_AND', 'BOOL_OR'])
def test_forced_pair_proves_both_literal_divisors(monkeypatch, kind):
    equal, different = _two_divisors(), [op('COPY', _constant(31), output=X0)]
    taken, fallthrough = ((equal, different) if kind == 'BOOL_AND' else (different, equal))
    text = _lift(monkeypatch, _diamond(_pair(kind), FLAG, taken, fallthrough))
    # 84 / 7 + 90 / 9 = 12 + 10 = 22. Neither equality alone suffices.
    for a, b, expected in [(7, 9, 22), (7, 8, 31), (8, 9, 31), (0, 0, 31),
                           (MASK, 9, 31), (7, MASK, 31)]:
        assert fold(text, a, b) == expected
    assert 'br i1' in text


@pytest.mark.parametrize('extension', ['INT_ZEXT', 'INT_SEXT'])
@pytest.mark.parametrize('negate', [False, True])
@pytest.mark.parametrize('comparison', ['INT_EQUAL', 'INT_NOTEQUAL'])
def test_pair_survives_extensions_not_and_literal_boolean_comparison(
        monkeypatch, extension, negate, comparison):
    setup = [*_pair('BOOL_AND')[:-1], op('BOOL_AND', P, Q, output=INNER)]
    setup.append(op(extension, INNER, output=COPY_FLAG))
    selector = COPY_FLAG
    if negate:
        setup.append(op('BOOL_NEGATE', selector, output=INNER))
        selector = INNER
    # Compare the wrapped Boolean to literal zero, with the constant first.
    setup.append(op(comparison, _constant(0, selector.size), selector, output=UNIQUE))
    forced_taken = (comparison == 'INT_NOTEQUAL') != negate
    equal, different = _two_divisors(), [op('COPY', _constant(31), output=X0)]
    taken, fallthrough = ((equal, different) if forced_taken else (different, equal))
    text = _lift(monkeypatch, _diamond(setup, UNIQUE, taken, fallthrough))
    for a, b, expected in [(7, 9, 22), (7, 8, 31), (8, 9, 31), (0, 0, 31)]:
        assert fold(text, a, b) == expected


def test_nested_and_not_or_forces_all_children(monkeypatch):
    setup = [op('COPY', X0, output=SOURCE), op('COPY', X1, output=OTHER),
             op('INT_EQUAL', SOURCE, _constant(7), output=P),
             op('INT_NOTEQUAL', OTHER, _constant(9), output=Q),
             op('INT_NOTEQUAL', _constant(7), SOURCE, output=R),
             op('BOOL_OR', Q, R, output=INNER),
             op('BOOL_NEGATE', INNER, output=NOT_INNER),
             op('BOOL_AND', P, NOT_INNER, output=FLAG)]
    text = _lift(monkeypatch, _diamond(setup, FLAG, _two_divisors(),
                                      [op('COPY', _constant(31), output=X0)]))
    for a, b, expected in [(7, 9, 22), (8, 9, 31), (7, 10, 31), (0, 0, 31)]:
        assert fold(text, a, b) == expected


@pytest.mark.parametrize('kind', ['BOOL_AND', 'BOOL_OR'])
def test_copied_child_flags_are_exact_on_the_forced_edge(monkeypatch, kind):
    left_copy = var('unique', 352, 1)
    right_copy = var('unique', 360, 1)
    setup = [*_pair(kind), op('COPY', FLAG, output=COPY_FLAG),
             op('COPY', P, output=left_copy), op('COPY', Q, output=right_copy)]
    if kind == 'BOOL_AND':
        forced = [op('INT_DIV', _constant(84, 1), left_copy, output=LEFT_QUOTIENT),
                  op('INT_DIV', _constant(90, 1), right_copy, output=RIGHT_QUOTIENT),
                  op('INT_ADD', LEFT_QUOTIENT, RIGHT_QUOTIENT, output=X0)]
        expected = 174  # Both copied child flags are one: 84 + 90.
    else:
        # Both flags are zero. The -1 signed-divisor gate demands literal dividends.
        forced = [op('INT_SDIV', left_copy, _constant(255, 1), output=LEFT_QUOTIENT),
                  op('INT_SDIV', right_copy, _constant(255, 1), output=RIGHT_QUOTIENT),
                  op('INT_ADD', LEFT_QUOTIENT, RIGHT_QUOTIENT, output=X0)]
        expected = 0
    fallback = [op('COPY', _constant(31), output=X0)]
    taken, fallthrough = ((forced, fallback) if kind == 'BOOL_AND' else (fallback, forced))
    text = _lift(monkeypatch, _diamond(setup, COPY_FLAG, taken, fallthrough))
    assert fold(text, 7, 9) == expected
    assert fold(text, 7, 8) == 31
    assert fold(text, 8, 9) == 31


@pytest.mark.parametrize('destination,expected', [(SOURCE, 26), (FLAG, 98)],
                         ids=['source-copy', 'flag-copy'])
def test_overwrite_keeps_only_the_unchanged_old_ssa_fact(monkeypatch, destination, expected):
    # This expression is deliberately not inverted or rewritten by edge facts.
    setup = [op('INT_ADD', X1, _constant(5), output=SCRATCH), *_pair('BOOL_AND'),
             op('COPY', destination, output=OLD)]
    forced = [op('COPY', SCRATCH, output=destination),
              op('INT_DIV', _constant(84), OLD, output=LEFT_QUOTIENT),
              op('INT_ADD', destination, LEFT_QUOTIENT, output=X0)]
    text = _lift(monkeypatch, _diamond(setup, FLAG, forced,
                                      [op('COPY', _constant(31), output=X0)]))
    # Source copy: 14 + 84 / 7 = 26. Flag copy: 14 + 84 / 1 = 98.
    assert fold(text, 7, 9) == expected
    assert fold(text, 8, 9) == 31


@pytest.mark.parametrize('destination', [SOURCE, FLAG], ids=['source', 'combined-flag'])
def test_overwritten_binding_cannot_reuse_a_combination_fact(monkeypatch, destination):
    setup = [op('INT_ADD', X1, _constant(5), output=SCRATCH), *_pair('BOOL_AND')]
    forced = [op('COPY', SCRATCH, output=destination),
              op('INT_DIV', _constant(84), destination, output=X0)]
    with pytest.raises(ValueError, match='nonconstant divisor'):
        _lift(monkeypatch, _diamond(setup, FLAG, forced,
                                   [op('COPY', _constant(31), output=X0)]))


def test_new_child_boolean_ssa_does_not_inherit_an_old_child_fact(monkeypatch):
    setup = _pair('BOOL_AND')
    forced = [op('INT_LESS', X0, X1, output=P),
              op('INT_DIV', _constant(84, 1), P, output=R),
              op('INT_ZEXT', R, output=X0)]
    with pytest.raises(ValueError, match='nonconstant divisor'):
        _lift(monkeypatch, _diamond(setup, FLAG, forced,
                                   [op('COPY', _constant(31), output=X0)]))


def test_narrow_forced_child_preserves_the_wide_high_bits(monkeypatch):
    narrow_copy = var('unique', 336, 4)
    narrow_quotient = var('unique', 344, 4)
    setup = [op('COPY', X0, output=SOURCE), op('COPY', X1, output=OTHER),
             op('COPY', NARROW, output=narrow_copy),
             op('INT_EQUAL', narrow_copy, _constant(7, 4), output=P),
             op('INT_EQUAL', OTHER, _constant(9), output=Q),
             op('BOOL_AND', P, Q, output=FLAG)]
    forced = [op('INT_DIV', _constant(84, 4), narrow_copy, output=narrow_quotient),
              op('INT_ZEXT', narrow_quotient, output=LEFT_QUOTIENT),
              op('INT_DIV', _constant(90), OTHER, output=RIGHT_QUOTIENT),
              op('INT_ADD', LEFT_QUOTIENT, RIGHT_QUOTIENT, output=OLD),
              op('INT_ADD', SOURCE, OLD, output=X0)]
    text = _lift(monkeypatch, _diamond(setup, FLAG, forced,
                                      [op('COPY', SOURCE, output=X0)]))
    for a, b, expected in [(7, 9, 29), (0x100000007, 9, 0x10000001d),
                           (0x8000000000000007, 9, 0x800000000000001d),
                           (8, 9, 8), (7, 8, 7), (MASK, 9, MASK)]:
        assert fold(text, a, b) == expected


def test_narrow_forced_child_does_not_prove_a_wide_divisor(monkeypatch):
    setup = [op('COPY', X0, output=SOURCE),
             op('INT_EQUAL', NARROW, _constant(7, 4), output=P),
             op('INT_EQUAL', X1, _constant(9), output=Q),
             op('BOOL_AND', P, Q, output=FLAG)]
    with pytest.raises(ValueError, match='nonconstant divisor'):
        _lift(monkeypatch, _diamond(setup, FLAG,
                                   [op('INT_DIV', _constant(84), SOURCE, output=X0)],
                                   [op('COPY', _constant(31), output=X0)]))


@pytest.mark.parametrize('kind', ['BOOL_AND', 'BOOL_OR'])
@pytest.mark.parametrize('divisor', [SOURCE, OTHER], ids=['left', 'right'])
def test_unforced_edge_does_not_guess_either_child(monkeypatch, kind, divisor):
    unknown = [op('INT_DIV', _constant(84), divisor, output=X0)]
    forced = [op('COPY', _constant(31), output=X0)]
    taken, fallthrough = ((forced, unknown) if kind == 'BOOL_AND' else (unknown, forced))
    with pytest.raises(ValueError, match='nonconstant divisor'):
        _lift(monkeypatch, _diamond(_pair(kind), FLAG, taken, fallthrough))


@pytest.mark.parametrize('kind', ['INT_AND', 'INT_OR'])
def test_multibit_bitwise_nodes_are_not_inverted_even_for_extended_flags(monkeypatch, kind):
    boolean_kind = 'BOOL_AND' if kind == 'INT_AND' else 'BOOL_OR'
    setup = _pair(boolean_kind)[:-1]
    setup.append(op(kind, P, Q, output=FLAG))
    forced, fallback = _two_divisors(), [op('COPY', _constant(31), output=X0)]
    taken, fallthrough = ((forced, fallback) if kind == 'INT_AND' else (fallback, forced))
    with pytest.raises(ValueError, match='nonconstant divisor'):
        _lift(monkeypatch, _diamond(setup, FLAG, taken, fallthrough))


def test_true_boolean_and_of_words_does_not_guess_literal_one(monkeypatch):
    setup = [op('COPY', X0, output=SOURCE), op('BOOL_AND', SOURCE, X1, output=FLAG)]
    with pytest.raises(ValueError, match='nonconstant divisor'):
        _lift(monkeypatch, _diamond(setup, FLAG,
                                   [op('INT_DIV', _constant(84), SOURCE, output=X0)],
                                   [op('COPY', _constant(31), output=X0)]))


def test_true_boolean_and_retains_arbitrary_nonzero_words(monkeypatch):
    setup = [op('COPY', X0, output=SOURCE), op('BOOL_AND', SOURCE, X1, output=FLAG)]
    text = _lift(monkeypatch, _diamond(setup, FLAG,
                                      [op('COPY', SOURCE, output=X0)],
                                      [op('COPY', _constant(31), output=X0)]))
    for a, b, expected in [(2, 255, 2), (255, 2, 255), (1 << 32, 9, 1 << 32),
                           (MASK, MASK, MASK), (0, 9, 31), (7, 0, 31)]:
        assert fold(text, a, b) == expected


@pytest.mark.parametrize('child', ['arithmetic', 'ordered'])
def test_forced_boolean_child_does_not_add_arithmetic_or_range_inversion(monkeypatch, child):
    setup = [op('COPY', X0, output=SOURCE)]
    if child == 'arithmetic':
        setup.extend([op('INT_ADD', SOURCE, _constant(1), output=SCRATCH),
                      op('INT_EQUAL', SCRATCH, _constant(7), output=P)])
    else:
        setup.append(op('INT_LESS', SOURCE, _constant(7), output=P))
    setup.extend([op('INT_EQUAL', X1, _constant(9), output=Q),
                  op('BOOL_AND', P, Q, output=FLAG)])
    with pytest.raises(ValueError, match='nonconstant divisor'):
        _lift(monkeypatch, _diamond(setup, FLAG,
                                   [op('INT_DIV', _constant(84), SOURCE, output=X0)],
                                   [op('COPY', _constant(31), output=X0)]))


@pytest.mark.parametrize('kind', ['BOOL_AND', 'BOOL_OR'])
def test_a_genuinely_possible_infinite_composite_path_is_not_pruned(monkeypatch, kind):
    # AND's true branch and OR's false branch are both feasible at (7, 9).
    if kind == 'BOOL_AND':
        tail = [_branch('loop', FLAG), op('RETURN', LINK), 'loop', _branch('loop')]
    else:
        tail = [_branch('exit', FLAG), 'loop', _branch('loop'), 'exit', op('RETURN', LINK)]
    with pytest.raises(ValueError, match='visit limit'):
        _lift(monkeypatch, ['entry', *_pair(kind), *tail])


def test_composite_facts_require_cyclic_path_splitting(monkeypatch):
    entries = _diamond(_pair('BOOL_AND'), FLAG, _two_divisors(),
                       [op('COPY', _constant(31), output=X0)])
    with pytest.raises(ValueError, match='constant branch condition'):
        _lift(monkeypatch, entries, path_split=False)
    with pytest.raises(ValueError, match='loops'):
        _lift(monkeypatch, entries, unroll=0, path_split=False)


def test_parent_and_sibling_child_flags_remain_independent(monkeypatch):
    finish = arm_lift._Block.finish
    symbolic_parents = []

    def observe(block, graph, start, successors):
        before = dict(block.state)
        result = finish(block, graph, start, successors)
        if len(successors) == 2:
            assert block.state == before
            selector = block.builder.block.terminator.operands[0]
            assert not isinstance(selector, ir.Constant)
            symbolic_parents.append(selector)
        return result

    monkeypatch.setattr(arm_lift._Block, 'finish', observe)
    setup = _pair('BOOL_AND')
    result = [op('INT_ADD', P, Q, output=R), op('INT_ZEXT', R, output=X0)]
    text = _lift(monkeypatch, _diamond(setup, FLAG, result, result))
    assert symbolic_parents
    for a, b, expected in [(7, 9, 2), (7, 8, 1), (8, 9, 1), (0, 0, 0)]:
        assert fold(text, a, b) == expected


def _raw_pair(kind='and'):
    module = ir.Module(name='boolean_edge_facts')
    word = ir.IntType(64)
    function = ir.Function(module, ir.FunctionType(word, [word, word]), name='facts')
    builder = ir.IRBuilder(function.append_basic_block('entry'))
    left, right = function.args
    predicate = '==' if kind == 'and' else '!='
    p = builder.icmp_unsigned(predicate, left, ir.Constant(word, 7))
    q = builder.icmp_unsigned(predicate, right, ir.Constant(word, 9))
    root = getattr(builder, 'and_' if kind == 'and' else 'or_')(p, q)
    state = {'left': left, 'right': right, 'p': p, 'q': q, 'root': root}
    return builder, state, root


@pytest.mark.parametrize('kind,truth', [('and', 1), ('or', 0)])
def test_fact_budget_exact_boundary_counts_state_and_each_pending_value(kind, truth):
    _, state, root = _raw_pair(kind)
    before = dict(state)
    # Five state entries, then root, two comparisons and two literal operands.
    specialized, remaining = arm_lift._edge_state(state, root, truth, 10, conditional=True)
    assert remaining == 0
    assert state == before
    assert specialized['left'].constant == 7
    assert specialized['right'].constant == 9
    assert specialized['root'].constant == truth
    with pytest.raises(ValueError, match='edge fact budget exceeded'):
        arm_lift._edge_state(state, root, truth, 9, conditional=True)
    assert state == before


@pytest.mark.parametrize('kind,truth', [('and', 1), ('or', 0)])
@pytest.mark.parametrize('constant_first', [False, True])
@pytest.mark.parametrize('literal', [0, 1])
def test_literal_i1_xor_recurses_into_a_forced_combination(kind, truth, constant_first, literal):
    builder, state, root = _raw_pair(kind)
    constant = ir.Constant(ir.IntType(1), literal)
    left, right = (constant, root) if constant_first else (root, constant)
    selector = builder.xor(left, right)
    # Five state entries plus xor, root, p, q, left and right: eleven units.
    specialized, remaining = arm_lift._edge_state(
        state, selector, truth ^ literal, 11, conditional=True)
    assert remaining == 0
    assert specialized['left'].constant == 7
    assert specialized['right'].constant == 9
    assert specialized['root'].constant == truth


@pytest.mark.parametrize('kind,truth', [('and', 0), ('or', 1)])
def test_unforced_fact_boundary_does_not_walk_children(kind, truth):
    _, state, root = _raw_pair(kind)
    # Five state entries plus the selector itself, with no child deduction.
    specialized, remaining = arm_lift._edge_state(state, root, truth, 6, conditional=True)
    assert remaining == 0
    assert specialized['left'] is state['left']
    assert specialized['right'] is state['right']
    assert specialized['p'] is state['p']
    assert specialized['q'] is state['q']
    with pytest.raises(ValueError, match='edge fact budget exceeded'):
        arm_lift._edge_state(state, root, truth, 5, conditional=True)


def test_repeated_pending_boolean_value_is_still_charged():
    builder, original, _ = _raw_pair()
    root = builder.and_(original['p'], original['p'])
    state = {'left': original['left'], 'p': original['p'], 'root': root}
    # Three state entries and four pending pops, including the repeated p.
    specialized, remaining = arm_lift._edge_state(state, root, 1, 7, conditional=True)
    assert remaining == 0
    assert specialized['left'].constant == 7
    with pytest.raises(ValueError, match='edge fact budget exceeded'):
        arm_lift._edge_state(state, root, 1, 6, conditional=True)


def test_boolean_extension_walk_uses_the_same_exact_work_allowance():
    builder, state, root = _raw_pair()
    extended = builder.zext(root, ir.IntType(64))
    selector = builder.icmp_unsigned('!=', extended, ir.Constant(ir.IntType(64), 0))
    # State: 5. Pending: selector, extended, root twice, p, q, left, right: 8.
    # The separate nonzero-extension discovery visits extended once: 1.
    specialized, remaining = arm_lift._edge_state(state, selector, 1, 14, conditional=True)
    assert remaining == 0
    assert specialized['left'].constant == 7
    assert specialized['right'].constant == 9
    with pytest.raises(ValueError, match='edge fact budget exceeded'):
        arm_lift._edge_state(state, selector, 1, 13, conditional=True)


@pytest.mark.parametrize('kind,truth', [('and', 1), ('or', 0)])
def test_indirect_edges_do_not_recurse_into_boolean_operands(kind, truth):
    _, state, root = _raw_pair(kind)
    specialized, remaining = arm_lift._edge_state(state, root, truth, 6, conditional=False)
    assert remaining == 0
    assert specialized['root'].constant == truth
    for key in ('left', 'right', 'p', 'q'):
        assert specialized[key] is state[key]
    with pytest.raises(ValueError, match='edge fact budget exceeded'):
        arm_lift._edge_state(state, root, truth, 5, conditional=False)


def test_two_forced_edges_share_one_allowance_without_resetting_it():
    _, first, first_root = _raw_pair('and')
    _, second, second_root = _raw_pair('or')
    _, remaining = arm_lift._edge_state(first, first_root, 1, 20, conditional=True)
    assert remaining == 10
    _, remaining = arm_lift._edge_state(second, second_root, 0, remaining, conditional=True)
    assert remaining == 0
    _, remaining = arm_lift._edge_state(first, first_root, 1, 19, conditional=True)
    assert remaining == 9
    with pytest.raises(ValueError, match='edge fact budget exceeded'):
        arm_lift._edge_state(second, second_root, 0, remaining, conditional=True)


def test_nested_boolean_edges_share_500000_with_prefix_probes(monkeypatch):
    probe, edge = arm_lift._constant_value, arm_lift._edge_state
    charges = []

    def observe_probe(block, value, remaining):
        result, left = probe(block, value, remaining)
        charges.append(('probe', remaining, left))
        return result, left

    def observe_edge(state, selector, number, remaining, *, conditional):
        result, left = edge(state, selector, number, remaining, conditional=conditional)
        charges.append(('edge', remaining, left))
        return result, left

    monkeypatch.setattr(arm_lift, '_constant_value', observe_probe)
    monkeypatch.setattr(arm_lift, '_edge_state', observe_edge)
    entries = ['entry', *_pair('BOOL_AND'), _branch('taken', FLAG),
               # A second symbolic split must not inherit the first sibling's facts.
               op('INT_EQUAL', SOURCE, _constant(3), output=COPY_FLAG),
               _branch('three', COPY_FLAG), op('COPY', _constant(17), output=X0),
               _branch('join'), 'three', op('COPY', _constant(18), output=X0),
               _branch('join'), 'taken', *_two_divisors(), _branch('join'),
               'join', _branch('entry', _constant(0, 1)), op('RETURN', LINK)]
    text = _lift(monkeypatch, entries)
    assert fold(text, 7, 9) == 22
    assert fold(text, 3, 9) == 18
    assert fold(text, 7, 8) == 17
    assert charges[0][1] == 500_000
    assert sum(kind == 'edge' for kind, _, _ in charges) >= 4
    assert sum(kind == 'probe' for kind, _, _ in charges) >= 3
    assert all(after < before for _, before, after in charges)
    assert all(current[1] == previous[2] for previous, current in zip(charges, charges[1:]))
