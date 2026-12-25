"""
Minimal reader for Eclipse binary output (no external dependency).

Binary files are Fortran unformatted, big-endian: every array is a 16-byte header
record (8-char keyword, int32 count, 4-char type) followed by data records
(at most 1000 numbers / 105 strings each).

    read_summary(smspec, unsmry) -> {"TIME": (n,), ("WOPR", "P1"): (n,), ...}
    read_restart(unrst, keys=("PRESSURE",)) -> {"PRESSURE": (n_steps, n_cells), "SEQNUM": ...}
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

_DTYPE = {"INTE": ">i4", "REAL": ">f4", "DOUB": ">f8", "LOGI": ">i4"}


def _block(typ):
    if typ == "CHAR" or typ.startswith("C0"):
        return 105
    return 1000


def iter_records(path, skip=()):
    """Yield (keyword, type, numpy array or list of str) for every array in the file.

    Streams the file record by record (a 1e8-cell UNRST does not have to fit in memory);
    arrays whose keyword is in `skip` are jumped over and yielded as None.
    """
    with open(path, "rb") as f:
        while True:
            m = f.read(4)
            if len(m) < 4:
                return
            (L,) = struct.unpack(">i", m)
            head = f.read(L)
            f.read(4)
            kw = head[:8].decode("ascii", "replace").strip()
            (n,) = struct.unpack(">i", head[8:12])
            typ = head[12:16].decode("ascii", "replace")
            if typ == "CHAR":
                width = 8
            elif typ.startswith("C0"):
                width = int(typ[1:])
            else:
                width = None
            parts, left = [], n
            while left > 0:
                (L,) = struct.unpack(">i", f.read(4))
                if kw in skip:
                    f.seek(L + 4, 1)
                else:
                    parts.append(f.read(L))
                    f.read(4)
                left -= min(left, _block(typ))
            if kw in skip:
                yield kw, typ, None
                continue
            raw = b"".join(parts)
            if width is not None:
                out = [raw[k * width:(k + 1) * width].decode("ascii", "replace").strip() for k in range(n)]
            elif typ in _DTYPE:
                dt = _DTYPE[typ]
                out = np.frombuffer(raw, dtype=dt).astype(np.int64 if typ == "INTE" else np.float32 if typ == "REAL" else np.float64)
            else:                                                   # MESS etc.
                out = raw
            yield kw, typ, out


def read_summary(smspec, unsmry):
    spec = {kw: v for kw, _, v in iter_records(smspec)}
    keys = spec["KEYWORDS"]
    names = spec.get("WGNAMES") or spec.get("NAMES") or [""] * len(keys)
    rows = [v for kw, _, v in iter_records(unsmry) if kw == "PARAMS"]
    P = np.stack(rows)                                         # (n_ministeps, n_vectors)
    out = {}
    for c, (k, w) in enumerate(zip(keys, names)):
        if k in ("TIME", "DAYS", "YEARS"):
            out.setdefault(k, P[:, c])
        elif k.startswith("W") and w and not w.startswith(":+"):
            out[(k, w)] = P[:, c]
        elif k.startswith("F"):
            out[k] = P[:, c]
    if "TIME" not in out and "DAYS" in out:
        out["TIME"] = out["DAYS"]
    return out


def at_report_steps(summary, dt_days, n_steps):
    """Keep the rows at t = dt, 2 dt, ..., n dt (summary may hold ministeps)."""
    t = summary["TIME"]
    targets = dt_days * np.arange(1, n_steps + 1)
    idx = np.array([int(np.argmin(np.abs(t - tt))) for tt in targets])
    if np.max(np.abs(t[idx] - targets)) > 1e-3 * dt_days:
        raise ValueError(f"summary has no rows at the report times (closest: {t[idx]})")
    return {k: v[idx] for k, v in summary.items()}


def read_restart(unrst, keys=("PRESSURE",), skip=("SWAT", "SGAS", "RS", "RV")):
    """Arrays of every report step written to the restart file, in order (float32)."""
    out = {k: [] for k in keys}
    seq = []
    for kw, _, v in iter_records(unrst, skip=tuple(x for x in skip if x not in keys)):
        if kw == "SEQNUM":
            seq.append(int(v[0]))
        elif kw in out:
            out[kw].append(np.asarray(v, dtype=np.float32))
    res = {k: np.stack(v) for k, v in out.items() if v}
    res["SEQNUM"] = np.array(seq)
    return res


def find_file(case_dir, suffix):
    hits = sorted(Path(case_dir).rglob(f"*{suffix}")) + sorted(Path(case_dir).rglob(f"*{suffix.lower()}"))
    return hits[0] if hits else None
