"""Check the 32x32 output boxes and input buffer bounds without a GPU."""
from itertools import product


def coverage(m, n, boxes):
    seen = set()
    for y, x in boxes:
        if x >= n:  # Tensor maps suppress the last column overhang.
            continue
        assert (y, x) not in seen
        seen.add((y, x))
    assert seen == set(product(range(0, m, 32), range(0, n, 32)))


def ring(stages, steps, kib, output, scratch=0):
    assert output <= stages*kib and stages*kib+scratch <= 224
    slot = phase = 0
    for i in range(steps):
        assert (slot, phase) == (i % stages, (i//stages) % 2)
        slot += 1
        if slot == stages:
            slot = 0
            phase ^= 1


if __name__ == "__main__":
    # Two tiles use the same ring without resetting the phase between them.
    ring(7, 80, 28, 96, 16)
    coverage(2560, 2560, (
        (512*r+256*t+128*rank+32*warp, 192*c+32*j)
        for r, c, t, rank, warp, j in product(range(5), range(14), range(2), range(2), range(4), range(6))
    ))
    ring(5, 8, 44, 112)
    assert [i % 5 + 5 for i in range(5, 8)] == [5, 6, 7]
    coverage(128, 32768, (
        (32*warp, 224*c+32*j) for c, warp, j in product(range(147), range(4), range(7))
    ))
    for m, n, width, stages in [(128, 4096, 64, 9), (4096, 256, 128, 7)]:
        ring(stages, 7168//128, (128+width)//8, width//4)
        coverage(m, n, (
            (128*r+64*rank+(warp%2)*32, width*c+width//2*(warp//2)+x)
            for r, c, rank, warp, x in product(range(m//128), range(n//width), range(2),
                                               range(4), range(0, width//2, 32))
        ))
    print("K33 coverage, shared memory and barrier phases passed")
