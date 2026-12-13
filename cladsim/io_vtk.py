"""Legacy binary VTK writers (open in ParaView / VisIt)."""
import numpy as np


def _hdr(f, title):
    f.write(b"# vtk DataFile Version 3.0\n")
    f.write((title[:250] + "\n").encode())
    f.write(b"BINARY\n")


def write_image(path, grid, cell_fields, title="CladSim thermal"):
    nx, ny, nz = grid.shape
    with open(path, "wb") as f:
        _hdr(f, title)
        f.write(b"DATASET STRUCTURED_POINTS\n")
        f.write(f"DIMENSIONS {nx+1} {ny+1} {nz+1}\n".encode())
        o = grid.origin * 1e3
        f.write(f"ORIGIN {o[0]:.6g} {o[1]:.6g} {o[2]:.6g}\n".encode())
        d = grid.dx * 1e3
        f.write(f"SPACING {d:.6g} {d:.6g} {d:.6g}\n".encode())
        f.write(f"CELL_DATA {nx*ny*nz}\n".encode())
        for name, a in cell_fields.items():
            f.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n".encode())
            f.write(np.asarray(a, np.float32).transpose(2, 1, 0).astype(">f4").tobytes())
            f.write(b"\n")


def write_mech(path, mech, title="CladSim mechanics (coordinates in mm)", extra=None):
    act = mech.act
    conn = mech.conn[act]
    used = np.unique(conn)
    remap = -np.ones(mech.nn, np.int64)
    remap[used] = np.arange(len(used))
    pts = mech.xyz[used] * 1e3
    U = mech.u.reshape(-1, 3)[used] * 1e3
    ef = mech.element_fields()
    ef.update(extra or {})
    ids = mech.cand[act]
    with open(path, "wb") as f:
        _hdr(f, title)
        f.write(b"DATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {len(pts)} float\n".encode())
        f.write(pts.astype(">f4").tobytes() + b"\n")
        nc = len(conn)
        f.write(f"CELLS {nc} {nc*9}\n".encode())
        cells = np.column_stack([np.full(nc, 8), remap[conn]]).astype(">i4")
        f.write(cells.tobytes() + b"\n")
        f.write(f"CELL_TYPES {nc}\n".encode())
        f.write(np.full(nc, 12, ">i4").tobytes() + b"\n")
        f.write(f"POINT_DATA {len(pts)}\n".encode())
        f.write(b"VECTORS displacement_mm float\n")
        f.write(U.astype(">f4").tobytes() + b"\n")
        f.write(f"CELL_DATA {nc}\n".encode())
        for name, a in ef.items():
            v = a.ravel()[ids]
            f.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n".encode())
            f.write(v.astype(">f4").tobytes() + b"\n")
        f.write(b"SCALARS T_C float 1\nLOOKUP_TABLE default\n")
        f.write((mech.T_now[act] - 273.15).astype(">f4").tobytes() + b"\n")
