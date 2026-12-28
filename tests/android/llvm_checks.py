"""Fold test expressions and constant call sites without generating or running machine code."""

from llvmlite import binding as llvm


def folded_return(module, name):
    module.verify()
    with llvm.create_pass_builder(None, llvm.create_pipeline_tuning_options()) as pb:
        with llvm.create_new_module_pass_manager() as passes:
            passes.add_ipsccp_pass()
            passes.add_simplify_cfg_pass()
            passes.add_instruction_combine_pass()
            passes.run(module, pb)
    module.verify()
    block, = module.get_function(name).blocks
    ret = list(block.instructions)[-1]
    assert ret.opcode == 'ret'
    result, = ret.operands
    assert result.value_kind == llvm.ValueKind.constant_int, str(ret)
    return result.get_constant_value()
