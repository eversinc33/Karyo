"""Composable LLVM & Karyo deobfuscation pass descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence, Tuple, Union


@dataclass(frozen=True)
class PassSpec:
    """Descriptor for an LLVM or Karyo helper pass."""

    name: str
    params: Tuple[Tuple[str, Any], ...] = ()

    def with_params(self, **kwargs: Any) -> PassSpec:
        merged = dict(self.params)
        merged.update(kwargs)
        return PassSpec(self.name, tuple(merged.items()))

    def __call__(self, **kwargs: Any) -> PassSpec:
        return self.with_params(**kwargs)

    def to_pipeline_token(self) -> str:
        if not self.params:
            return self.name
        parts = []
        for k, v in self.params:
            val_str = ("1" if v else "0") if isinstance(v, bool) else str(v)
            parts.append(f"{k}={val_str}")
        return f"{self.name}<{';'.join(parts)}>"


@dataclass(frozen=True)
class CustomPass:
    """User-defined Python IR pass `(ir_text: str) -> str` composable inside `run_passes`."""

    fn: Callable[[str], str]
    name: str = "custom"


# Karyo custom helper passes
OverlayFold = PassSpec("overlay_fold")
FoldConstOverlayLoops = PassSpec("fold_const_overlay_loops")
FoldLuts = PassSpec("fold_luts")
StackPromote = PassSpec("stack_promote")
PartialRegCleanup = PassSpec("partial_reg_cleanup")
PathSpecialize = PassSpec("path_specialize")
MBASimplify = PassSpec("mba_simplify")
BranchCondProp = PassSpec("branch_cond_prop")
FiniteSetProp = PassSpec("finite_set_prop")
FlagCompareFold = PassSpec("flag_compare_fold")
CoBRAMBA = PassSpec("cobra_mba")
SmtOpaquePred = PassSpec("smt_opaque_pred")
SmtBranchCmp = PassSpec("smt_branch_cmp")
SmtIndirectBr = PassSpec("smt_indirect_br")
CleanupSplitPhis = PassSpec("cleanup_split_phis")
ForwardAllocaLoads = PassSpec("forward_alloca_loads")
DeadAllocaStores = PassSpec("dead_alloca_stores")
DeadAlloca = PassSpec("dead_alloca")
LocalizeStackFrame = PassSpec("localize_stack_frame")
CompactStackFrame = PassSpec("compact_stack_frame")
ScalarizeAllocas = PassSpec("scalarize_allocas")
PruneDeadClobberRanges = PassSpec("prune_dead_clobber_ranges")
PruneCoveredSwitches = PassSpec("prune_covered_switches")
CanonicalizeConstantCalls = PassSpec("canonicalize_constant_calls")
StripDeadTiming = PassSpec("strip_dead_timing")
StripSiteBundles = PassSpec("strip_site_bundles")
StubOpenSitesForPreview = PassSpec("stub_open_sites_for_preview")
ProveLoopInvariants = PassSpec("prove_loop_invariants")
PromoteSymbolicStackWindow = PassSpec("promote_symbolic_stack_window")

# Common LLVM passes
Mem2Reg = PassSpec("mem2reg")
SROA = PassSpec("sroa")
EarlyCSE = PassSpec("early-cse")
DSE = PassSpec("dse")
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
    PathSpecialize,
    MBASimplify,
    O2,
]
DEOBF_SMT_PIPELINE = [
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
    SmtOpaquePred,
    SimplifyCFG,
    PathSpecialize,
    MBASimplify,
    CoBRAMBA,
    O2,
]
CONCOLIC_CLEANUP_PIPELINE = [
    CleanupSplitPhis,
    Mem2Reg,
    InstCombine,
    SimplifyCFG,
    DCE,
]
# Pre-GVN LUT-first recipe for `ConcolicPostOptSpec(level="regs_only")` or LUT-heavy lifted IR:
# runs scalarization + `FoldLuts` before `InstCombine`/`GVN`/`O3` so `InstCombine` does not sink
# diamond/switch table loads across PHIs and GVN PRE does not hoist them into `phi ptr addrspace(1)`.
DEOBF_LUT_PIPELINE = [
    ForwardAllocaLoads,
    DeadAllocaStores,
    PruneDeadClobberRanges,
    SROA,
    EarlyCSE,
    DSE,
    ADCE,
    SimplifyCFG,
    OverlayFold,
    FoldLuts,
    EarlyCSE,
    DSE,
    ADCE,
    SimplifyCFG,
    MBASimplify,
    BranchCondProp,
    FiniteSetProp,
    OverlayFold,
    FoldLuts,
    GVN,
    InstCombine,
    CleanupSplitPhis,
    O3,
    FlagCompareFold,
    BranchCondProp,
    FiniteSetProp,
    ADCE,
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
