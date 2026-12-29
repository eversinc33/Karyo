"""Bounded return-value equivalence and regression checks for ARM projections."""

from .smt import _Query, _check_defined, _constraint_items, _constraints, _model_values, _read_projection


def _regression(model, arguments, reference, candidate):
    return {
        'model': _model_values(model, arguments),
        'reference_return': str(model.eval(reference[1], model_completion=True).as_long()),
        'candidate_return': str(model.eval(candidate[1], model_completion=True).as_long()),
        'reference_path': reference[3],
        'candidate_path': candidate[3],
    }


def _numeric_regressions(reference_ir, candidate_ir, cases, max_instructions):
    from .emu import emulate_projection
    for case in cases:
        values = tuple(int(value) for value in case['model'].values())
        checks = {}
        for label, text in [('reference', reference_ir), ('candidate', candidate_ir)]:
            result = emulate_projection(text, args=values, max_instructions=max_instructions)
            if result['return'] != int(case[f'{label}_return']):
                raise ValueError(f'numeric regression disagrees with SMT for {label} projection')
            checks[label] = result
        case['emulation'] = checks


def verify_projection(reference_ir: str, candidate_ir: str, *, constraints=(), timeout_ms=2000,
                      emulate=False, max_instructions=4096) -> dict:
    """Compare all feasible bounded paths using shared positional integer inputs.

    The proof covers only projected return values under argument assumptions,
    not target machine state, memory effects or correctness of the lifter itself.
    Optional emulation checks each regression input against both emitted objects.
    """
    if type(emulate) is not bool:
        raise ValueError('emulate must be a boolean')
    if type(max_instructions) is not int or not 1 <= max_instructions <= 100_000:
        raise ValueError('max_instructions must be an integer in 1..100000')
    query = _Query(timeout_ms)
    z3 = query.z3
    triple, reference_paths, arguments, reference_defined = _read_projection(reference_ir, z3)
    other_triple, candidate_paths, _, candidate_defined = _read_projection(
        candidate_ir, z3, inputs=list(arguments.values()))
    if triple != other_triple:
        raise ValueError('projection target triple mismatch')
    if len(reference_paths) * len(candidate_paths) > 256:
        raise ValueError('SMT equivalence path-pair limit exceeded')
    items = _constraint_items(constraints)
    assumptions, _ = _constraints(items, arguments, reference_paths[0][1], z3, allow_return=False)
    if query.check(query.solver(assumptions)) != z3.sat:
        raise ValueError('infeasible equivalence argument constraints')
    _check_defined(query, reference_defined + candidate_defined, assumptions)
    cases = []
    counterexample = None
    for reference in reference_paths:
        for candidate in candidate_paths:
            solver = query.solver([*assumptions, *reference[2], *candidate[2]])
            if query.check(solver) != z3.sat:
                continue
            model = solver.model()
            solver.add(reference[1] != candidate[1])
            different = query.check(solver) == z3.sat
            if different:
                model = solver.model()
            case = _regression(model, arguments, reference, candidate)
            cases.append(case)
            if different and counterexample is None:
                counterexample = case
    if not cases:
        raise ValueError('infeasible equivalence path intersections')
    if emulate:
        _numeric_regressions(reference_ir, candidate_ir, cases, max_instructions)
    return {
        'status': 'different' if counterexample is not None else 'equivalent',
        'bits': reference_paths[0][4],
        'paths': {'reference': len(reference_paths), 'candidate': len(candidate_paths), 'feasible_pairs': len(cases)},
        'counterexample': counterexample,
        'regressions': cases,
    }
