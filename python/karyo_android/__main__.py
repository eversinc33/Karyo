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
    parser.add_argument('--llvm', dest='lift', action='store_true',
                        help='print LLVM IR for the selected ARM function instead of JSON')
    args = parser.parse_args()
    try:
        report = analyze(**vars(args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    except ModuleNotFoundError as exc:
        if args.lift and exc.name in ('capstone', 'elftools', 'llvmlite', 'pypcode'):
            parser.error('LLVM lifting requires the arm-llvm extra: python -m pip install ".[arm-llvm]"')
        if exc.name not in ('capstone', 'elftools'):
            raise
        parser.error('ELF analysis requires the android extra: python -m pip install ".[android]"')
    if args.lift:
        ir, = (lib['llvm_ir'] for lib in report['libraries'] if 'llvm_ir' in lib)
        sys.stdout.write(ir)
        return 0
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write('\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
