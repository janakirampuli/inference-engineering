"""Check trial geometry and barrier reuse before launching a sweep."""
import re
from pathlib import Path

directory = Path(__file__).resolve().parent
source = (directory / "sweep.sh").read_text().replace("\\\n", " ")
count = 0
for shapes, cases in re.findall(r"^run (\S+)\s+(s30_\S+)", source, re.M):
    for shape in shapes.split(","):
        layout, dims = shape.split(":")
        m, k, n = map(int, dims.split("x"))
        for case in cases.split(","):
            mode, width = divmod(int(case[4:]), 1000)
            assert layout == "nn" and k % 8 == n % 8 == 0
            assert (1+(m-1)//128)*(1+(n-1)//width) <= 148, (shape, width)
            size = (128 + width)*128
            stages = (9 if width == 64 else 7) - int(mode in (1,3))
            steps = (k+63)//64
            assert 2*stages + 1 < 32 and width*512 <= stages*size <= 224*1024
            if mode in (2,3,5):
                assert steps in ((16,) if width == 64 else (4,6,8,16,24))
            releases = {}
            for s in range(steps):
                slot, phase = s%stages, (s//stages)%2
                if s >= stages:
                    assert releases.pop(slot) == (s-stages,phase^1)
                if s+stages < steps:
                    releases[slot] = s,phase
            assert not releases
            writers = 16 if mode in (4,5) else 8
            boxes = [(w%4,box//4) for w in range(writers) for box in range(w,width//8,writers)]
            assert sorted(boxes) == [(i,j) for i in range(4) for j in range(width//32)]
            count += 1
assert count
print(count, "legal launches, exact ring phases and output boxes")
