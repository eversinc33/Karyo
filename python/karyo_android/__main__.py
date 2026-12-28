"""Print a static Android report as JSON or a selected ARM function as LLVM IR."""

import argparse
import json
import sys

from . import analyze


def main() -> int:
    parser = argparse.ArgumentParser(prog='python -m karyo_android',
                                     description='Read an APK, DEX or ELF shared library without executing it.')
    parser.add_argument('path', help='input file')
    parser.add_argument('--metadata', help='explicit global-metadata.dat for a standalone IL2CPP library')
    parser.add_argument('--member', help='exact APK library path for instruction listing')
    target = parser.add_mutually_exclusive_group()
    target.add_argument('--symbol', help='defined ELF function name')
    target.add_argument('--va', type=lambda text: int(text, 0), help='link-time virtual address (decimal or 0x...)')
    parser.add_argument('--mode', choices=('arm', 'thumb'), help='ARM32 instruction mode for a VA')
    parser.add_argument('--count', type=int, default=16, help='maximum number of instructions (1..4096)')
    output = parser.add_mutually_exclusive_group()
    output.add_argument('--llvm', dest='lift', action='store_true',
                        help='print LLVM IR for the selected ARM function instead of JSON')
    output.add_argument('--decompile', action='store_true',
                        help='print fixed-width ARM return-value pseudocode instead of JSON')
    parser.add_argument('--native', action='store_true',
                        help='use the optional Karyo C++ ARM analysis and simplification passes')
    parser.add_argument('--unroll', type=int, default=0, metavar='N',
                        help='statically specialize constant loop edges, at most N visits per block (1..64)')
    parser.add_argument('--path-split', action='store_true',
                        help='with --unroll, fork symbolic branch conditions into bounded path traces')
    parser.add_argument('--smt', action='store_true',
                        help='include Z3 bit-vector satisfiability and argument model for the projection')
    parser.add_argument('--inline-depth', type=int, default=0, metavar='N',
                        help='inline local direct ARM32/Thumb/AArch64 calls up to depth N (1..8)')
    parser.add_argument('--arg-count', type=int, default=2, metavar='N',
                        help='include N AAPCS argument registers in the projection (2..4 ARM32, 2..8 AArch64)')
    args = parser.parse_args()
    try:
        report = analyze(**vars(args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    except ModuleNotFoundError as exc:
        if (args.lift or args.native or args.decompile or args.unroll or args.inline_depth or args.path_split
                or args.smt
                or args.arg_count != 2) and exc.name in (
                'capstone', 'elftools', 'llvmlite', 'pypcode'):
            parser.error('LLVM lifting requires the arm-llvm extra: python -m pip install ".[arm-llvm]"')
        if exc.name not in ('capstone', 'elftools'):
            raise
        parser.error('ELF analysis requires the android extra: python -m pip install ".[android]"')
    if args.lift or args.decompile:
        field = 'pseudocode' if args.decompile else 'llvm_ir'
        text, = (lib[field] for lib in report['libraries'] if field in lib)
        sys.stdout.write(text)
        return 0
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write('\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
