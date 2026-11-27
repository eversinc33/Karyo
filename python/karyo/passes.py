"""Composable LLVM & Karyo deobfuscation pass descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence, Union


@dataclass(frozen=True)
class PassSpec:
    """Descriptor for an LLVM or Karyo helper pass."""

    name: str

    def to_pipeline_token(self) -> str:
        return self.name


# Karyo custom helper passes
OverlayFold = PassSpec("overlay_fold")
StackPromote = PassSpec("stack_promote")
PartialRegCleanup = PassSpec("partial_reg_cleanup")
CFFUnflatten = PassSpec("cff_unflatten")
MBASimplify = PassSpec("mba_simplify")
CoBRAMBA = PassSpec("cobra_mba")
Z3OpaquePred = PassSpec("z3_opaque_pred")
Z3IndirectBr = PassSpec("z3_indirect_br")
VMDevirt = PassSpec("vm_devirt")

# Common LLVM passes
Mem2Reg = PassSpec("mem2reg")
SROA = PassSpec("sroa")
InstCombine = PassSpec("instcombine")
GVN = PassSpec("gvn")
SCCP = PassSpec("sccp")
SimplifyCFG = PassSpec("simplifycfg")
ADCE = PassSpec("adce")
DCE = PassSpec("dce")
O1 = PassSpec("default<O1>")
O2 = PassSpec("default<O2>")
O3 = PassSpec("default<O3>")

# Prebuilt composable recipes
CLEAN_LIFT_PIPELINE = [
    Mem2Reg,
    PartialRegCleanup,
    InstCombine,
    StackPromote,
    SROA,
    InstCombine,
    OverlayFold,
    SCCP,
    InstCombine,
    SimplifyCFG,
    DCE,
]
DEOBF_STANDARD_PIPELINE = [
    Mem2Reg,
    PartialRegCleanup,
    InstCombine,
    StackPromote,
    SROA,
    InstCombine,
    OverlayFold,
    SCCP,
    GVN,
    InstCombine,
    MBASimplify,
    InstCombine,
    SimplifyCFG,
    ADCE,
]
DEOBF_CFF_PIPELINE = [
    Mem2Reg,
    PartialRegCleanup,
    InstCombine,
    StackPromote,
    SROA,
    InstCombine,
    OverlayFold,
    SimplifyCFG,
    CFFUnflatten,
    MBASimplify,
    O2,
]
DEOBF_Z3_PIPELINE = [
    Mem2Reg,
    PartialRegCleanup,
    InstCombine,
    StackPromote,
    SROA,
    InstCombine,
    OverlayFold,
    SCCP,
    MBASimplify,
    CoBRAMBA,
    InstCombine,
    Z3OpaquePred,
    SimplifyCFG,
    CFFUnflatten,
    MBASimplify,
    CoBRAMBA,
    O2,
]
DEOBF_VM_PIPELINE = [
    Mem2Reg,
    PartialRegCleanup,
    InstCombine,
    StackPromote,
    SROA,
    InstCombine,
    OverlayFold,
    SimplifyCFG,
    VMDevirt,
    MBASimplify,
    CoBRAMBA,
    Z3OpaquePred,
    O2,
]


def format_pipeline(
    items: Union[str, Sequence[Union[str, PassSpec]], Iterable[Union[str, PassSpec]]]
) -> str:
    if isinstance(items, str):
        return items
    tokens = []
    for item in items:
        if isinstance(item, PassSpec):
            tokens.append(item.to_pipeline_token())
        else:
            tokens.append(str(item))
    return ",".join(tokens)
