"""Substrate geometry: rectangular block or STL (voxelised), and the voxel grid."""
import struct
import numpy as np


class Grid:
    def __init__(self, origin, dx, shape):
        self.origin = np.asarray(origin, float)   # min corner [m]
        self.dx = float(dx)
        self.shape = tuple(int(s) for s in shape)
        nx, ny, nz = self.shape
        self.xc = self.origin[0] + (np.arange(nx) + 0.5) * dx
        self.yc = self.origin[1] + (np.arange(ny) + 0.5) * dx
        self.zc = self.origin[2] + (np.arange(nz) + 0.5) * dx

    @property
    def ncell(self):
        return int(np.prod(self.shape))

    def index_of(self, p):
        i = np.floor((np.asarray(p) - self.origin) / self.dx).astype(int)
        return np.clip(i, 0, np.array(self.shape) - 1)

    def to_dict(self):
        return {"origin": self.origin.tolist(), "dx": self.dx, "shape": list(self.shape)}


def read_stl(path):
    """Return triangles (n,3,3) in file units. Handles ASCII and binary STL."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                count=n, offset=84)
            return rec["v"].astype(float)
    txt = data.decode("latin-1")
    vals = [list(map(float, l.split()[1:4])) for l in txt.splitlines() if l.strip().lower().startswith("vertex")]
    v = np.asarray(vals, float)
    return v[: (len(v) // 3) * 3].reshape(-1, 3, 3)


def stl_bounds(tris):
    p = tris.reshape(-1, 3)
    return p.min(0), p.max(0)


def voxelize_stl(tris, grid):
    """Ray-parity voxelisation along +z of a closed triangle mesh (metres)."""
    nx, ny, nz = grid.shape
    xs = grid.xc + 1.234e-9
    ys = grid.yc + 2.345e-9
    hits_col, hits_z = [], []
    dx = grid.dx
    for tri in tris:
        a, b, c = tri
        xmin, xmax = tri[:, 0].min(), tri[:, 0].max()
        ymin, ymax = tri[:, 1].min(), tri[:, 1].max()
        i0 = max(0, int(np.floor((xmin - grid.origin[0]) / dx - 0.5)))
        i1 = min(nx - 1, int(np.ceil((xmax - grid.origin[0]) / dx - 0.5)))
        j0 = max(0, int(np.floor((ymin - grid.origin[1]) / dx - 0.5)))
        j1 = min(ny - 1, int(np.ceil((ymax - grid.origin[1]) / dx - 0.5)))
        if i1 < i0 or j1 < j0:
            continue
        X, Y = np.meshgrid(xs[i0:i1 + 1], ys[j0:j1 + 1], indexing="ij")
        v0 = b[:2] - a[:2]
        v1 = c[:2] - a[:2]
        den = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(den) < 1e-30:
            continue
        px, py = X - a[0], Y - a[1]
        u = (px * v1[1] - v1[0] * py) / den
        v = (v0[0] * py - px * v0[1]) / den
        m = (u >= 0) & (v >= 0) & (u + v <= 1)
        if not m.any():
            continue
        z = a[2] + u[m] * (b[2] - a[2]) + v[m] * (c[2] - a[2])
        I = np.arange(i0, i1 + 1)[:, None].repeat(j1 - j0 + 1, 1)[m]
        J = np.arange(j0, j1 + 1)[None, :].repeat(i1 - i0 + 1, 0)[m]
        hits_col.append(I * ny + J)
        hits_z.append(z)
    mask = np.zeros(grid.shape, bool)
    if not hits_col:
        return mask
    col = np.concatenate(hits_col)
    z = np.concatenate(hits_z)
    order = np.lexsort((z, col))
    col, z = col[order], z[order]
    starts = np.nonzero(np.r_[True, col[1:] != col[:-1]])[0]
    ends = np.r_[starts[1:], len(col)]
    for s, e in zip(starts, ends):
        zz = z[s:e]
        i, j = divmod(int(col[s]), ny)
        for q in range(0, len(zz) - 1, 2):
            mask[i, j] |= (grid.zc >= zz[q]) & (grid.zc <= zz[q + 1])
    return mask
