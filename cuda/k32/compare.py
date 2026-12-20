"""Check which earlier kernel timings can be reused after a rebuild."""
from pathlib import Path
import re
import sys


def instructions(path):
    kernels = {}
    current = None
    for line in Path(path).read_text().splitlines():
        if "Function : " in line:
            current = line.split("Function : ")[1].strip()
            kernels[current] = []
        if current:
            kernels[current].extend(re.findall(r"/\* (0x[a-fA-F0-9]{16}) \*/", line))
    assert kernels and all(kernels.values()), f"missing SASS in {path}"
    return kernels


if __name__ == "__main__":
    old, new = map(instructions, sys.argv[1:])
    changed = [name for name in old if old[name] != new.get(name)]
    print(f"{len(old)-len(changed)} of {len(old)} kernel encodings unchanged from {sys.argv[1]}")
    for name in changed:
        print("changed or removed", name)
