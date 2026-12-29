"""Compose optional static ARM analysis without loading native dependencies by default."""


def wants_projection(lift, unroll, native, decompile, inline_depth, arg_count=2, path_split=False,
                     smt=False):
    if type(inline_depth) is not int or not 0 <= inline_depth <= 8:
        raise ValueError('inline_depth must be an integer in 0..8')
    if type(unroll) is not int or not 0 <= unroll <= 64:
        raise ValueError('unroll must be an integer in 0..64')
    if type(arg_count) is not int or not 2 <= arg_count <= 8:
        raise ValueError('arg_count must be an integer in 2..8')
    if any(type(flag) is not bool for flag in (lift, native, decompile, path_split, smt)):
        raise ValueError('lift, native, decompile, path_split and smt must be booleans')
    if path_split and not unroll:
        raise ValueError('path_split requires unroll > 0')
    return (lift or bool(unroll or inline_depth) or native or decompile or arg_count != 2
            or path_split or smt)


def _native_report(text):
    try:
        from _karyo_native import analyze_android_ir
    except ImportError as exc:
        raise ValueError('native ARM analysis requires a matching _karyo_native build with analyze_android_ir') from exc
    try:
        report = analyze_android_ir(text)
    except RuntimeError as exc:
        raise ValueError(f'native ARM analysis failed: {exc}') from exc
    return report.llvm_ir, {
        'triple': report.triple,
        'before': report.before.to_dict(),
        'after': report.after.to_dict(),
        'input_blocks': [
            {'name': block.name, 'va': block.va, 'preds': list(block.preds), 'succs': list(block.succs),
             'opcodes': [inst.opcode for inst in block.insts]}
            for block in report.blocks
        ],
        'dispatcher_candidates': [
            {'block': c.block_name, 'pred_count': c.pred_count, 'succ_count': c.succ_count,
             'has_switch': c.has_switch, 'state_phis': list(c.state_phis)}
            for c in report.dispatcher_candidates
        ],
    }


def project_arm(data, abi, instructions, *, unroll, native, decompile, inline_depth, arg_count=2,
                path_split=False, smt=False, overlay=None):
    from .arm_lift import lift_arm
    text = lift_arm(data, abi, instructions, unroll=unroll, inline_depth=inline_depth, arg_count=arg_count,
                    path_split=path_split, overlay=overlay)
    result = {}
    if native:
        original = text
        text, result['native'] = _native_report(text)
        if smt:
            from .equivalence import verify_projection
            proof = verify_projection(original, text)
            if proof['status'] != 'equivalent':
                raise ValueError('native ARM cleanup failed SMT return-projection equivalence')
            result['smt_equivalence'] = proof
    result['llvm_ir'] = text
    if decompile:
        from .arm_pseudocode import render_pseudocode
        result['pseudocode'] = render_pseudocode(text)
    if smt:
        from .smt import solve_projection
        result['smt'] = solve_projection(text)
    return result


def emit_android_object(llvm_ir: str) -> bytes:
    """Emit a relocatable ELF object from a verified Android ARM integer projection."""
    if not isinstance(llvm_ir, str):
        raise ValueError('llvm_ir must be a string')
    try:
        from _karyo_native import emit_android_object as emit
    except ImportError as exc:
        raise ValueError(
            'Android ELF object emission requires a matching _karyo_native build with emit_android_object') from exc
    try:
        return bytes(emit(llvm_ir))
    except RuntimeError as exc:
        raise ValueError(f'Android ELF object emission failed: {exc}') from exc
