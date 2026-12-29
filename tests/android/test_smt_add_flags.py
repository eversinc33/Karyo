"""Public SMT regressions for add overflow promises, without native execution.

Expected values use Python integers and representable ranges, not Z3's overflow
encoding. These fixtures intentionally exercise textual LLVM directly.
"""

import pytest

pytest.importorskip('z3')
pytest.importorskip('llvmlite.binding')

from karyo_android import find_input_for_return, solve_projection, verify_projection


def addition(bits, flags='', *, narrow=False):
    word = f'i{bits}'
    operation_word = 'i8' if narrow else word
    casts = (f'  %left = trunc {word} %x0 to i8\n'
             f'  %right = trunc {word} %x1 to i8\n') if narrow else ''
    left, right = ('%left', '%right') if narrow else ('%x0', '%x1')
    operator = 'add' + (f' {flags}' if flags else '')
    result = f'  %result = zext i8 %sum to {word}\n' if narrow else ''
    returned = '%result' if narrow else '%sum'
    return (f'define {word} @karyo_1100({word} %x0, {word} %x1) {{\n'
            f'entry:\n{casts}'
            f'  %sum = {operator} {operation_word} {left}, {right}\n'
            f'{result}  ret {word} {returned}\n}}\n')


@pytest.mark.parametrize('bits', [32, 64])
@pytest.mark.parametrize('flags,case', [
    ('nuw', 'cross_sign'),
    ('nuw', 'negative_bit_pattern'),
    ('nsw', 'negative_sum'),
    ('nsw', 'mixed_sign'),
    ('nuw nsw', 'positive_sum'),
    ('', 'wrap'),
])
def test_add_values_follow_independent_integer_arithmetic(bits, flags, case):
    modulus = 1 << bits
    signed_max = modulus // 2 - 1
    a, b = {
        'cross_sign': (signed_max, 1),
        'negative_bit_pattern': (modulus - 2, 1),
        'negative_sum': (-7, -9),
        'mixed_sign': (-7, 9),
        'positive_sum': (17, 25),
        'wrap': (modulus - 1, 1),
    }[case]
    expected = (a + b) % modulus
    text = addition(bits, flags)
    constraints = [f'x0 == {a % modulus}', f'x1 == {b % modulus}']
    found = find_input_for_return(text, expected, constraints=constraints)
    assert found['status'] == 'sat'
    assert found['bits'] == bits
    assert int(found['model']['x0']) == a % modulus
    assert int(found['model']['x1']) == b % modulus
    assert solve_projection(text, constraints=[*constraints, f'return != {expected}'])['status'] == 'unsat'


@pytest.mark.parametrize('bits', [32, 64])
@pytest.mark.parametrize('flags,a,b', [
    ('nuw', 127, 1),
    ('nsw', 249, 247),  # i8 -7 + -9 = -16, zext returns 240.
    ('nuw nsw', 10, 20),
    ('', 255, 1),
])
def test_internal_i8_add_uses_its_own_width(bits, flags, a, b):
    # High argument bits must disappear at trunc, not enter the add obligation.
    x0, x1 = a + 256, b + 512
    expected = (a + b) % 256
    text = addition(bits, flags, narrow=True)
    constraints = [f'x0 == {x0}', f'x1 == {x1}']
    assert find_input_for_return(text, expected, constraints=constraints)['status'] == 'sat'
    assert solve_projection(text, constraints=[*constraints, f'return != {expected}'])['status'] == 'unsat'


def masked_add(bits, flags, constant=5):
    word = f'i{bits}'
    operator = 'add' + (f' {flags}' if flags else '')
    return f'''define {word} @karyo_1100({word} %x0, {word} %x1) {{
entry:
  %masked = and {word} %x0, 7
  %sum = {operator} {word} %masked, {constant}
  ret {word} %sum
}}
'''


@pytest.mark.parametrize('bits', [32, 64])
@pytest.mark.parametrize('flags', ['nuw', 'nsw', 'nuw nsw'])
def test_masked_add_is_equivalent_over_entire_input_domain(bits, flags):
    # x0 & 7 is in [0, 7], so adding 5 is in [5, 12] for every input.
    reference = masked_add(bits, '')
    candidate = masked_add(bits, flags)
    for left, right in [(reference, candidate), (candidate, reference)]:
        result = verify_projection(left, right)
        assert result['status'] == 'equivalent'
        assert result['counterexample'] is None
        assert result['bits'] == bits
    assert find_input_for_return(candidate, 12)['status'] == 'sat'
    assert find_input_for_return(candidate, 13)['status'] == 'unsat'
    # A broken encoder returning a constant must not pass equivalence either.
    assert verify_projection(candidate, masked_add(bits, '', 6))['status'] == 'different'


@pytest.mark.parametrize('bits', [32, 64])
@pytest.mark.parametrize('flags,case', [
    ('nuw', 'unsigned'),
    ('nsw', 'signed_positive'),
    ('nsw', 'signed_negative'),
    ('nuw nsw', 'unsigned_only'),
    ('nuw nsw', 'signed_only'),
])
@pytest.mark.parametrize('api', ['solve', 'find', 'verify_reference', 'verify_candidate'])
def test_add_overflow_is_undefined_for_every_public_consumer(bits, flags, case, api):
    modulus = 1 << bits
    signed_min = -(modulus // 2)
    a, b = {
        'unsigned': (modulus - 1, 1),
        'signed_positive': (modulus // 2 - 1, 1),
        'signed_negative': (signed_min, -1),
        # -1 + 1 is signed-valid but unsigned-invalid.
        'unsigned_only': (modulus - 1, 1),
        # max_signed + 1 is unsigned-valid but signed-invalid.
        'signed_only': (modulus // 2 - 1, 1),
    }[case]
    text = addition(bits, flags)
    plain = addition(bits)
    constraints = [f'x0 == {a % modulus}', f'x1 == {b % modulus}']
    wrapped = (a + b) % modulus
    with pytest.raises(ValueError, match='undefined'):
        if api == 'solve':
            solve_projection(text, constraints=constraints)
        elif api == 'find':
            find_input_for_return(text, wrapped, constraints=constraints)
        elif api == 'verify_reference':
            verify_projection(text, plain, constraints=constraints)
        else:
            verify_projection(plain, text, constraints=constraints)


@pytest.mark.parametrize('flags,a,b', [
    ('nuw', 255, 1),
    ('nsw', 127, 1),
    ('nsw', 128, 255),
    ('nuw nsw', 255, 1),
    ('nuw nsw', 127, 1),
])
def test_internal_i8_overflow_is_not_hidden_by_wide_arguments(flags, a, b):
    with pytest.raises(ValueError, match='undefined'):
        solve_projection(addition(64, flags, narrow=True),
                         constraints=[f'x0 == {a}', f'x1 == {b}'])


@pytest.mark.parametrize('flags', ['nuw', 'nsw', 'nuw nsw'])
@pytest.mark.parametrize('output_constraint', ['return == 1', 'result == 1', ('return', 1), 'return != 0'])
def test_return_filter_cannot_restrict_add_definedness(flags, output_constraint):
    text = addition(64, flags)
    # x0=0 is a defined witness returning 1, but other x0 values overflow.
    with pytest.raises(ValueError, match='undefined'):
        solve_projection(text, constraints=['x1 == 1', output_constraint])


@pytest.mark.parametrize('bits', [32, 64])
@pytest.mark.parametrize('flags', ['nuw', 'nsw', 'nuw nsw'])
def test_argument_constraints_can_establish_add_definedness(bits, flags):
    text = addition(bits, flags)
    # Constraint comparisons are signed, so both bounds are needed.
    constraints = ['x0 >= 0', 'x0 <= 7', 'x1 == 5']
    assert find_input_for_return(text, 12, constraints=constraints)['status'] == 'sat'
    assert find_input_for_return(text, 13, constraints=constraints)['status'] == 'unsat'
    assert verify_projection(addition(bits), text, constraints=constraints)['status'] == 'equivalent'


def branch_add(bits, flags, *, guarded):
    word = f'i{bits}'
    # For +1, exclude exactly the upper endpoint of each promised range.
    endpoints = []
    if 'nuw' in flags.split():
        endpoints.append(-1)
    if 'nsw' in flags.split():
        endpoints.append((1 << (bits - 1)) - 1)
    comparisons = f'  %first = icmp ne {word} %x0, {endpoints[0]}\n'
    condition = '%first'
    if len(endpoints) == 2:
        comparisons += (f'  %second = icmp ne {word} %x0, {endpoints[1]}\n'
                        '  %both = and i1 %first, %second\n')
        condition = '%both'
    operation = f'  %sum = add {flags} {word} %x0, 1\n'
    return (f'define {word} @karyo_1100({word} %x0, {word} %x1) {{\n'
            f'entry:\n' + ('' if guarded else operation) + comparisons
            + f'  br i1 {condition}, label %yes, label %no\n'
            + 'yes:\n' + (operation if guarded else '')
            + f'  ret {word} %sum\nno:\n  ret {word} 0\n}}\n')


@pytest.mark.parametrize('bits', [32, 64])
@pytest.mark.parametrize('flags', ['nuw', 'nsw', 'nuw nsw'])
def test_future_branch_cannot_retroactively_guard_add(bits, flags):
    text = branch_add(bits, flags, guarded=False)
    with pytest.raises(ValueError, match='undefined'):
        find_input_for_return(text, 1)


@pytest.mark.parametrize('bits', [32, 64])
@pytest.mark.parametrize('flags', ['nuw', 'nsw', 'nuw nsw'])
def test_predecessor_guard_establishes_add_reachable_prefix(bits, flags):
    text = branch_add(bits, flags, guarded=True)
    assert find_input_for_return(text, 1)['status'] == 'sat'
    assert find_input_for_return(text, 0)['status'] == 'sat'
    # Every excluded endpoint takes the no-add path and is still defined.
    endpoints = []
    if 'nuw' in flags.split():
        endpoints.append(-1)
    if 'nsw' in flags.split():
        endpoints.append((1 << (bits - 1)) - 1)
    for endpoint in endpoints:
        assert find_input_for_return(text, 0, constraints=[f'x0 == {endpoint}'])['status'] == 'sat'
    plain = text.replace(f'add {flags}', 'add')
    assert verify_projection(plain, text)['status'] == 'equivalent'


@pytest.mark.parametrize('opcode', ['sub', 'mul'])
@pytest.mark.parametrize('flags', ['nuw', 'nsw', 'nuw nsw'])
def test_other_opcodes_flags_remain_unsupported_even_for_safe_inputs(opcode, flags):
    text = addition(64, flags).replace('add ', f'{opcode} ')
    # Both 4-2 and 4*2 satisfy either promise. Rejection must be unsupported,
    # not a false claim that these concrete values exhibit undefined arithmetic.
    with pytest.raises(ValueError, match='unsupported'):
        solve_projection(text, constraints=['x0 == 4', 'x1 == 2'])
