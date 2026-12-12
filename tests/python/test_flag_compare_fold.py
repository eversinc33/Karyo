"""`flag_compare_fold`: the lifted `SF xor OF` signed-condition idiom folded back into one compare.

Each case is checked against every value of its i8 inputs with an oracle written here (Python integer semantics of
`icmp` and the `*.with.overflow` intrinsics), independent of Karyo's evaluator.
"""

from __future__ import annotations

import random
import re

import karyo

N = 8
MASK = (1 << N) - 1
MIN, MAX = -(1 << (N - 1)), (1 << (N - 1)) - 1
PREDS = ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"]
OVS = ["sadd", "uadd", "ssub", "usub"]

HEADER = """
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"
"""
DECLS = "".join(
    f"declare {{i8, i1}} @llvm.{o}.with.overflow.i8(i8, i8)\n" for o in OVS
)


def s8(v: int) -> int:
    v &= MASK
    return v - (1 << N) if v >> (N - 1) else v


def cmp(p: str, a: int, b: int) -> bool:
    if p in ("eq", "ne"):
        return ((a & MASK) == (b & MASK)) == (p == "eq")
    a, b = (s8(a), s8(b)) if p[0] == "s" else (a & MASK, b & MASK)
    return {"lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}[p[1:]]


def overflow(o: str, a: int, b: int) -> bool:
    if o[0] == "s":
        t = s8(a) + s8(b) if o[1:] == "add" else s8(a) - s8(b)
        return not MIN <= t <= MAX
    t = (a & MASK) + (b & MASK) if o[1:] == "add" else (a & MASK) - (b & MASK)
    return not 0 <= t <= MASK


def run(ir: str) -> str:
    mod = karyo.module_from_ir(HEADER + ir + DECLS, arch="x86_64", entry_va=0x140001000)
    mod.run_passes("flag_compare_fold")
    ok, err = mod.verify()
    assert ok, err
    return mod.text


def result_of(text: str, values: dict[str, int]):
    """The folded result as a function of x, or None when the xor is still there."""
    m = re.search(r"ret i1 (true|false|%[\w.]+)", text)
    assert m, text
    if m.group(1) in ("true", "false"):
        return lambda x: m.group(1) == "true"
    d = re.search(re.escape(m.group(1)) + r" = icmp (slt|sgt) i8 (%[\w.]+), (-?\d+)", text)
    if not d:
        assert re.search(r"= (xor i1|icmp (eq|ne) i1)", text), text
        return None
    pred, v, t = d.group(1), d.group(2), int(d.group(3))
    assert v in values, text
    return lambda x: cmp(pred, values[v](x), t)


def atom_ir(name: str, y: str, kind: tuple) -> tuple[str, callable]:
    """IR for one side and its meaning as a function of y."""
    if kind[0] == "icmp":
        _, p, k, const_left = kind
        if const_left:
            sw = {"slt": "sgt", "sle": "sge", "sgt": "slt", "sge": "sle", "ult": "ugt", "ule": "uge", "ugt": "ult",
                  "uge": "ule"}.get(p, p)
            return f"  %{name} = icmp {sw} i8 {k}, {y}\n", lambda yv: cmp(p, yv, k)
        return f"  %{name} = icmp {p} i8 {y}, {k}\n", lambda yv: cmp(p, yv, k)
    _, o, k, const_left = kind
    args = f"i8 {k}, i8 {y}" if const_left else f"i8 {y}, i8 {k}"
    ir = f"  %{name}.r = call {{i8, i1}} @llvm.{o}.with.overflow.i8({args})\n" \
         f"  %{name} = extractvalue {{i8, i1}} %{name}.r, 1\n"
    return ir, (lambda yv: overflow(o, k, yv)) if const_left else (lambda yv: overflow(o, yv, k))


def random_kind(rng: random.Random) -> tuple:
    k = rng.randrange(MIN, MAX + 1)
    if rng.random() < 0.5:
        return ("icmp", rng.choice(PREDS), k, rng.random() < 0.2)
    return ("ov", rng.choice(OVS), k, rng.random() < 0.3)


def threshold_exists(f, offsets) -> bool:
    """Whether f, over all x, is constant or one signed threshold on x + c for one of the offsets."""
    for c in offsets:
        vals = [f(s8(v - c)) for v in range(MIN, MAX + 1)]
        runs = sum(1 for i in range(1, len(vals)) if vals[i] != vals[i - 1]) + 1
        if runs <= 2:
            return True
    return False


def test_constant_offsets_exhaustive_i8():
    """Shape A on random pairs of sides: every fold is right for all 256 x, and every case that is one threshold (or a
    constant) is folded. Few random pairs are (14 of these 1500, a floor: a fold of something more is checked too);
    the flag-shaped cases are the next test."""
    rng = random.Random(20261211)
    folded = 0
    for case in range(1500):
        c1, c2 = rng.choice([0, rng.randrange(256)]), rng.choice([0, rng.randrange(256)])
        k1, k2 = random_kind(rng), random_kind(rng)
        op = rng.choice(["xor i1", "icmp ne i1", "icmp eq i1"])
        body = ""
        y1 = "%x" if c1 == 0 else "%y1"
        y2 = "%x" if c2 == 0 else "%y2"
        if c1:
            body += f"  %y1 = add i8 %x, {s8(c1)}\n"
        if c2:
            body += f"  %y2 = sub i8 %x, {s8(-c2)}\n"
        ir1, f1 = atom_ir("a1", y1, k1)
        ir2, f2 = atom_ir("a2", y2, k2)
        body += ir1 + ir2 + f"  %r = {op} %a1, %a2\n  ret i1 %r\n"
        text = run(f"define i1 @f(i8 %x) {{\nentry:\n{body}}}\n")

        def truth(x, f1=f1, f2=f2, c1=c1, c2=c2, op=op):
            v = f1((x + c1) & MASK) != f2((x + c2) & MASK)
            return (not v) if op == "icmp eq i1" else v

        got = result_of(text, {"%x": lambda x: x & MASK, "%y1": lambda x, c1=c1: (x + c1) & MASK,
                               "%y2": lambda x, c2=c2: (x + c2) & MASK})
        if got is None:
            assert not threshold_exists(truth, {0, c1, c2}), f"case {case}: a threshold exists, not folded:\n{text}"
            continue
        folded += 1
        for x in range(MIN, MAX + 1):
            assert got(x) == truth(x), f"case {case}, x = {x}:\n{text}"
    assert folded >= 14


def test_signed_condition_forms_i8():
    """`cmp x, k` and a signed condition, in the forms the lifter and InstCombine leave: the sign of `x - k` (or its
    inverse) against the overflow bit of `x - k` (the intrinsic, or InstCombine's compare of x, either way round),
    combined by xor, icmp ne or icmp eq. Each is `x <s k` or `x >=s k`, and must be folded to it."""
    ks = sorted({MIN, MIN + 1, -2, -1, 0, 1, 2, MAX - 1, MAX} | set(random.Random(3).sample(range(MIN, MAX + 1), 30)))
    for k in ks:
        sfs = {"sf": (f"  %a1 = icmp slt i8 %y, 0\n", lambda x: s8(x - k) < 0),
               "not sf": (f"  %a1 = icmp sgt i8 %y, -1\n", lambda x: s8(x - k) >= 0)}
        ofs = {"intrinsic": ("  %o = call {i8, i1} @llvm.ssub.with.overflow.i8(i8 %x, i8 " + str(k) + ")\n"
                             "  %a2 = extractvalue {i8, i1} %o, 1\n", lambda x: overflow("ssub", x, k))}
        if k > 0:
            ofs["of"] = (f"  %a2 = icmp slt i8 %x, {MIN + k}\n", lambda x: s8(x) < MIN + k)
            ofs["not of"] = (f"  %a2 = icmp sgt i8 %x, {MIN + k - 1}\n", lambda x: s8(x) > MIN + k - 1)
        elif k < 0:
            ofs["of"] = (f"  %a2 = icmp sgt i8 %x, {MAX + k}\n", lambda x: s8(x) > MAX + k)
            ofs["not of"] = (f"  %a2 = icmp slt i8 %x, {MAX + k + 1}\n", lambda x: s8(x) < MAX + k + 1)
        for sfn, (sf_ir, sf) in sfs.items():
            for ofn, (of_ir, of) in ofs.items():
                for op in ("xor i1", "icmp ne i1", "icmp eq i1"):
                    ir = (f"define i1 @f(i8 %x) {{\nentry:\n  %y = add i8 %x, {s8(-k)}\n{sf_ir}{of_ir}"
                          f"  %r = {op} %a1, %a2\n  ret i1 %r\n}}\n")
                    text = run(ir)
                    got = result_of(text, {"%x": lambda x: x & MASK, "%y": lambda x: (x - k) & MASK})
                    assert got is not None, (k, sfn, ofn, op, text)
                    for x in range(MIN, MAX + 1):
                        want = sf(x) != of(x)
                        if op == "icmp eq i1":
                            want = not want
                        assert got(x) == want, (k, sfn, ofn, op, x, text)


def test_constant_offsets_with_nsw_poison_i8():
    """Where an `add nsw` on the way wraps, the original is poison: the fold must agree everywhere else."""
    rng = random.Random(7)
    folded = 0
    for case in range(600):
        c1, c2 = rng.randrange(1, 256), rng.randrange(1, 256)
        k1, k2 = random_kind(rng), random_kind(rng)
        ir1, f1 = atom_ir("a1", "%y1", k1)
        ir2, f2 = atom_ir("a2", "%y2", k2)
        body = f"  %y1 = add nsw i8 %x, {s8(c1)}\n  %y2 = add i8 %x, {s8(c2)}\n" + ir1 + ir2 + \
            "  %r = xor i1 %a1, %a2\n  ret i1 %r\n"
        text = run(f"define i1 @f(i8 %x) {{\nentry:\n{body}}}\n")
        got = result_of(text, {"%x": lambda x: x & MASK, "%y1": lambda x, c1=c1: (x + c1) & MASK,
                               "%y2": lambda x, c2=c2: (x + c2) & MASK})
        if got is None:
            continue
        folded += 1
        for x in range(MIN, MAX + 1):
            if not MIN <= x + s8(c1) <= MAX:
                continue  # poison in the original
            assert got(x) == (f1((x + c1) & MASK) != f2((x + c2) & MASK)), f"case {case}, x = {x}:\n{text}"
    assert folded > 100


def test_sign_and_overflow_of_a_difference_exhaustive_i8():
    """Shape B, in its eight sign-bit tests (signed and unsigned forms), as xor, icmp ne and icmp eq, with the difference from `sub` or the
    intrinsic: always one compare of a and b, equal to the original for all 65536 pairs."""
    tests = {"slt 0": True, "sle -1": True, "sgt -1": False, "sge 0": False,
             "ugt 127": True, "uge -128": True, "ult -128": False, "ule 127": False}
    for test, negative in tests.items():
        pred, k = test.split()
        for op in ("xor i1", "icmp ne i1", "icmp eq i1"):
            for diff in ("sub", "intrinsic"):
                d = "  %d = sub i8 %a, %b\n" if diff == "sub" else "  %d = extractvalue {i8, i1} %o, 0\n"
                ir = ("define i1 @f(i8 %a, i8 %b) {\nentry:\n  %o = call {i8, i1} @llvm.ssub.with.overflow.i8(i8 %a, i8 %b)\n"
                      f"{d}  %s = icmp {pred} i8 %d, {k}\n  %of = extractvalue {{i8, i1}} %o, 1\n"
                      f"  %r = {op} %s, %of\n  ret i1 %r\n}}\n")
                text = run(ir)
                m = re.search(r"%r = icmp (slt|sge) i8 %a, %b", text)
                assert m, text
                for a in range(256):
                    for b in range(256):
                        sign = cmp(pred, (a - b) & MASK, int(k))
                        orig = sign != overflow("ssub", a, b)
                        if op == "icmp eq i1":
                            orig = not orig
                        assert cmp(m.group(1), a, b) == orig, (test, op, diff, a, b)
                        if not (op == "icmp eq i1"):
                            assert orig == (cmp("slt", a, b) if negative else cmp("sge", a, b))


def test_left_alone():
    """Different roots, a non-threshold, and a mismatched difference stay as they are."""
    cases = [
        # two roots
        "define i1 @f(i8 %x, i8 %z) {\nentry:\n  %a1 = icmp slt i8 %x, 3\n  %a2 = icmp sgt i8 %z, 5\n"
        "  %r = xor i1 %a1, %a2\n  ret i1 %r\n}\n",
        # true only at x = 5 and x = 7: three runs
        "define i1 @f(i8 %x) {\nentry:\n  %a1 = icmp eq i8 %x, 5\n  %a2 = icmp eq i8 %x, 7\n"
        "  %r = xor i1 %a1, %a2\n  ret i1 %r\n}\n",
        # the sign of a - b against the overflow of b - a
        "define i1 @f(i8 %a, i8 %b) {\nentry:\n  %d = sub i8 %a, %b\n  %s = icmp slt i8 %d, 0\n"
        "  %o = call {i8, i1} @llvm.ssub.with.overflow.i8(i8 %b, i8 %a)\n  %of = extractvalue {i8, i1} %o, 1\n"
        "  %r = xor i1 %s, %of\n  ret i1 %r\n}\n",
    ]
    for ir in cases:
        text = run(ir)
        assert re.search(r"%r = xor i1", text), text


def test_lifted_dispatcher_compare():
    """The shape the lifter leaves for `cmp eax, 0x2FE16DC7` and a signed condition after InstCombine, which writes the
    overflow bit inverted (`s >s -1344204090` is "no overflow"): the xor is `s >=s 803279559`, written as InstCombine
    writes it."""
    ir = ("define i1 @f(i32 %s) {\nentry:\n  %d = add i32 %s, -803279559\n  %sf = icmp slt i32 %d, 0\n"
          "  %of = icmp sgt i32 %s, -1344204090\n  %r = xor i1 %of, %sf\n  ret i1 %r\n}\n")
    text = run(ir)
    assert re.search(r"%r = icmp sgt i32 %s, 803279558", text), text
