"""Loops of the steps in the machine code of the k26 kernels, from files made by `cuobjdump -sass`.

    python3 -I sass_loops.py name=path [name=path ...]

For each kernel of each file: instructions, indirect jumps, checks for a warp that is not whole, elections, and the
size and content of the innermost loop around the products and around the copies. Reads the files as text only.
"""
import re
import sys

INS = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?);")


def functions(path):
    out, cur = [], None
    for line in open(path, errors="replace"):
        if "Function :" in line:
            cur = (line.split("Function :")[1].strip(), [])
            out.append(cur)
            continue
        m = INS.search(line)
        if m and cur is not None:
            cur[1].append((int(m.group(1), 16), m.group(2).strip()))
    return out


def short(name):
    m = re.search(r"k2(\d)(\d)gemm(1?)ILi(\d)", name)
    if not m:
        return None
    return "k2%s %s BT%s" % (m.group(1), "gemm1" if m.group(3) else "gemm ", m.group(4))


def loops(ins):
    """(start, end) of every backward branch"""
    out = []
    for a, t in ins:
        m = re.search(r"\bBRA(?:\.U)?\s+(?:!?U?P\d+,\s*)?0x([0-9a-f]+)", t)
        if m and not t.lstrip("@!UP0123456789 ").startswith("BRA.DIV"):
            tgt = int(m.group(1), 16)
            if tgt <= a:
                out.append((tgt, a))
    return out


def inner(lp, addr):
    best = None
    for s, e in lp:
        if s <= addr <= e and (best is None or e - s < best[1] - best[0]):
            best = (s, e)
    return best


def stats(ins, lo, hi):
    body = [t for a, t in ins if lo <= a <= hi]
    c = lambda w: sum(1 for t in body if w in t)
    return "%3d ins, ELECT %d, BRA.DIV %d, YIELD %d, R2UR %d, LDC %d, TRYWAIT %d" % (
        len(body), c("ELECT"), c("BRA.DIV"), c("YIELD"), c("R2UR"), c("LDC"), c("TRYWAIT"))


def norm(ins):
    """the instructions without addresses of branches, to compare two builds"""
    return [re.sub(r"0x[0-9a-f]+", "#", t) for a, t in ins]


def main():
    files = [a.split("=", 1) for a in sys.argv[1:]]
    table = {}
    for name, path in files:
        for fn, ins in functions(path):
            k = short(fn)
            if k is None or not k.startswith("k26"):
                continue
            table[(name, k)] = ins
            c = lambda w: sum(1 for a, t in ins if w in t)
            lp = loops(ins)
            print("%-10s %s: %4d ins, BRX %d, BRA.DIV %2d, ELECT %2d, YIELD %2d, R2UR %3d, STL/LDL %d" % (
                name, k, len(ins), c("BRX"), c("BRA.DIV"), c("ELECT"), c("YIELD"), c("R2UR"), c("STL") + c("LDL")))
            mma = [a for a, t in ins if t.startswith("UTCHMMA") or " UTCHMMA" in t]
            seen = set()
            for a in mma:
                l = inner(lp, a)
                if l and l not in seen:
                    seen.add(l)
                    print("%-10s    products loop %04x..%04x: %s" % ("", l[0], l[1], stats(ins, *l)))
            seen = set()
            for a in [a for a, t in ins if "UTMALDG" in t]:
                l = inner(lp, a)
                if l is None:
                    continue
                # the loop of a turn is the one that also holds a wait
                while l and not any("TRYWAIT" in t for x, t in ins if l[0] <= x <= l[1]):
                    outer = [q for q in lp if q[0] <= l[0] and q[1] >= l[1] and q != l]
                    l = min(outer, key=lambda q: q[1] - q[0]) if outer else None
                if l and l not in seen:
                    seen.add(l)
                    print("%-10s    copies loop   %04x..%04x: %s" % ("", l[0], l[1], stats(ins, *l)))
    # which builds have the same instructions as the first file, kernel by kernel
    first = files[0][0]
    print()
    for name, _ in files[1:]:
        for k in sorted({k for n, k in table if n == first}):
            if (name, k) in table:
                same = norm(table[(name, k)]) == norm(table[(first, k)])
                print("%-10s %s: %s as %s" % (name, k, "the same instructions" if same else "differs", first))


main()
