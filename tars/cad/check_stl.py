#!/usr/bin/env python3
"""Quick STL check: bounding box, volume, watertight/manifold edges.

Stdlib only (admesh is not packaged in this nixpkgs).  Reads binary STL.
Usage: python3 check_stl.py stl/*.stl
"""
import struct
import sys
from collections import Counter


def read_stl(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:5] == b"solid":
        verts = []
        for line in data.decode("ascii", "replace").splitlines():
            tok = line.split()
            if len(tok) == 4 and tok[0] == "vertex":
                verts.append(tuple(float(v) for v in tok[1:]))
        return [tuple(verts[i:i + 3]) for i in range(0, len(verts) - 2, 3)]
    n = struct.unpack_from("<I", data, 80)[0]
    tris = []
    off = 84
    for _ in range(n):
        vals = struct.unpack_from("<12fH", data, off)
        v = vals[3:12]
        tris.append(((v[0], v[1], v[2]), (v[3], v[4], v[5]), (v[6], v[7], v[8])))
        off += 50
    return tris


def check(path):
    tris = read_stl(path)
    pts = [p for t in tris for p in t]
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    edges = Counter()
    vol = 0.0
    for a, b, c in tris:
        for e in ((a, b), (b, c), (c, a)):
            edges[tuple(sorted(e))] += 1
        vol += (a[0] * (b[1] * c[2] - b[2] * c[1])
                - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
    bad = sum(1 for k, n in edges.items() if n != 2)
    verdict = "WATERTIGHT" if bad == 0 else "NON-MANIFOLD (%d bad edges)" % bad
    print("%s: %d tris, bbox %.2f x %.2f x %.2f mm "
          "[%.1f,%.1f,%.1f]..[%.1f,%.1f,%.1f], volume %.1f cm3, %s"
          % (path, len(tris), hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2],
             lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], vol/1000.0, verdict))
    return bad


if __name__ == "__main__":
    sys.exit(1 if any(check(p) for p in sys.argv[1:]) else 0)
