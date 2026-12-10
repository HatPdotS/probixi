"""Per-reflection error model of a probixi database.

With spot-free boxes (``null_boxes``, written by the integration of every frame)
and ``reflections.model_var``, ``err_a`` is the noise model's variance of ``y`` at
zero signal, calibrated on the boxes: a factor for its read part and one for its
photon part (one for both when the photon share barely varies), then one per
panel-edge band and kind; ``err_b`` is the signal gain times the photon factor.
Without them, the earlier fit below applies.


For ``y = intensity + n_pixels * background - background_model``, the disk sum less
the model background (ADU), and ``S`` the signal in the disk (ADU)::

    Var(y | S) = err_a + err_b S

``err_a`` is the variance at zero signal: the disk's summed per-pixel variance
(``background_model_var * bg_annulus_pixels / n_pixels``) times factors, the
robust variance of ``y`` over it on unmasked reflections :data:`REF_OFFSET` past
their crystal's limit: one per disk size and one per distance band to a panel
edge, by edge kind.
A sum of per-pixel variances leaves out the covariance of pixels that move
together, which is what the edge factors pick up. ``err_b`` is ADU per signal
photon. A relative variance of the signal (a term in ``S^2``) is not recorded: it
has the form of the scale error, which the merging program fits. The
distribution is the deviance-scaled Poisson of TorchSX with that variance
(:data:`FAMILY`).

``error_model`` records the fit and, in ``heldout``, its check on held-out frames
(factors fitted on one half of the frames, the other half scored);
``error_model_cells`` the factors.
"""

from __future__ import annotations

import json
from statistics import NormalDist
from typing import Optional

import numpy as np

from .db import (
    MODEL_VAR_ALPHA,
    MODEL_VAR_MIN_OBS,
    MODEL_VAR_SAMPLE,
    MODEL_VAR_SEED,
    _probixi_version,
)
from .geometry import parse_axis_vector, parse_geometry

__all__ = ["FAMILY", "EDGE_BANDS", "SHARED_GAP", "calibrate_error_model", "edge_kinds"]

#: distribution of y given S that err_a, err_b parameterise
FAMILY = "poisson_deviance"
#: band edges (px) of the distance from the predicted centre to the nearest panel
#: edge row; at the last edge and beyond a reflection is interior
EDGE_BANDS = (0.0, 3.0, 5.0, 7.0, 9.0)
#: an edge with another panel within this many pixels beyond it is shared
SHARED_GAP = 4
#: margin (nm^-1) past a crystal's limit that keeps its signal out of the reference
REF_OFFSET = 1.0
_SIDES = ("min_ss", "max_ss", "min_fs", "max_fs")
#: tail probabilities, each side, of the held-out check
_TAILS = (1e-3, 1e-5)


def edge_kinds(conn, gap: int = SHARED_GAP) -> dict[tuple[str, str], str]:
    """Kind of each panel edge: ``{free,shared}_{ss,fs}``, or ``edge_{ss,fs}``.

    An edge is shared when another panel lies within ``gap`` pixels beyond it
    (the geometry stored in ``geometry.geometry_file``), free otherwise; ``ss``
    edges are the ``min_ss``/``max_ss`` sides. Without a readable geometry the
    kind says only the direction.
    """
    panels = conn.execute("SELECT name, min_fs, max_fs, min_ss, max_ss FROM panels").fetchall()
    row = conn.execute("SELECT geometry_file FROM geometry LIMIT 1").fetchone()
    lab = {}
    try:
        geom = parse_geometry(row[0]) if row and row[0] else None
        for name, d in (geom.panels if geom else {}).items():
            fs, ss = parse_axis_vector(d.get("fs")), parse_axis_vector(d.get("ss"))
            if fs and ss:
                lab[str(name)] = (
                    np.array([float(d["corner_x"]), float(d["corner_y"])]),
                    np.array([fs, ss]).T,
                    int(d["max_fs"]) - int(d["min_fs"]) + 1,
                    int(d["max_ss"]) - int(d["min_ss"]) + 1,
                )
    except Exception:  # noqa: BLE001 - an unreadable geometry leaves the kinds by direction
        lab = {}

    def covered(xy, skip):
        for name, (corner, m, w, h) in lab.items():
            if name == skip:
                continue
            u, v = np.linalg.solve(m, xy - corner)
            if -0.5 <= u <= w - 0.5 and -0.5 <= v <= h - 0.5:
                return True
        return False

    out = {}
    for name, *_ in panels:
        name = str(name)
        for side in _SIDES:
            axis = side[-2:]
            if name not in lab:
                out[name, side] = f"edge_{axis}"
                continue
            corner, m, w, h = lab[name]
            hits = 0
            for t in np.linspace(0.1, 0.9, 5):
                u, v = {
                    "min_ss": (t * (w - 1), -gap),
                    "max_ss": (t * (w - 1), h - 1 + gap),
                    "min_fs": (-gap, t * (h - 1)),
                    "max_fs": (w - 1 + gap, t * (h - 1)),
                }[side]
                hits += covered(corner + m @ np.array([u, v]), name)
            out[name, side] = f"{'shared' if hits >= 3 else 'free'}_{axis}"
    return out


def _band_sql(d: str) -> str:
    cases = " ".join(
        f"WHEN {d} < {hi} THEN {i}" for i, hi in enumerate(EDGE_BANDS[1:])
    )
    return f"CASE {cases} END"


# rowid, nearest edge kind and band (NULL: interior or no panel) of every reflection
_CELLS_SQL = """
    SELECT s.rid, CASE WHEN s.band IS NULL THEN NULL ELSE k.kind END AS kind, s.band
    FROM (
        SELECT rid, panel, band,
               CASE WHEN a = d THEN 'min_ss' WHEN b = d THEN 'max_ss'
                    WHEN c = d THEN 'min_fs' ELSE 'max_fs' END AS side
        FROM (
            SELECT rid, panel, a, b, c, e, least(a, b, c, e) AS d,
                   {band} AS band
            FROM (
                SELECT r.rowid AS rid, r.panel,
                       r.ss - p.min_ss AS a, p.max_ss - r.ss AS b,
                       r.fs - p.min_fs AS c, p.max_fs - r.fs AS e
                FROM {table} r LEFT JOIN panels p ON r.panel = p.name
            )
        )
    ) AS s LEFT JOIN _errmodel_kinds k ON k.panel = s.panel AND k.side = s.side
"""


def _scale(im, v) -> Optional[float]:
    # robust variance of im / sqrt(v): the factor that calibrates v on a signal-free sample
    if im.size < MODEL_VAR_MIN_OBS:
        return None
    z = im / np.sqrt(v)
    s = 1.4826 * np.median(np.abs(z - np.median(z)))
    return float(s * s) if s > 0 else None


def _fit(im, v0, n_pix, kind, band):
    # factor per disk size on interior rows, then per (kind, band) on edge rows
    interior = band < 0
    pooled = _scale(im[interior], v0[interior])
    if pooled is None:
        return None
    disk = {}
    for n in np.unique(n_pix):
        m = interior & (n_pix == n)
        if m.sum() >= MODEL_VAR_MIN_OBS:
            k = _scale(im[m], v0[m])
            if k is not None:
                disk[int(n)] = (k, int(m.sum()))
    kd = _factors((pooled, disk, {}), n_pix, kind, band)
    edge = {}
    for kd_name in np.unique(kind[~interior]):
        for b in range(len(EDGE_BANDS) - 1):
            m = (kind == kd_name) & (band == b)
            if m.sum() >= MODEL_VAR_MIN_OBS:
                k = _scale(im[m], v0[m] * kd[m])
                if k is not None:
                    edge[str(kd_name), b] = (k, int(m.sum()))
    return pooled, disk, edge


def _factors(fit, n_pix, kind, band):
    pooled, disk, edge = fit
    sizes, inv = np.unique(n_pix, return_inverse=True)
    out = np.array([disk.get(int(n), (pooled,))[0] for n in sizes])[inv]
    for (k, b), (f, _) in edge.items():
        out[(kind == k) & (band == b)] *= f
    return out


def _score(im, bg, var, gain):
    # deviance residuals of y under FAMILY with variance var (Gaussian where bg <= 0)
    lam = bg / gain
    n = (im + bg) / gain
    vph = var / gain**2
    pos = lam > 0
    nn = np.clip(n, 1e-12, None)
    dev = np.where(
        pos,
        2.0 * (np.where(n > 0, nn * np.log(nn / np.where(pos, lam, 1.0)), 0.0) - (n - lam)),
        0.0,
    )
    r = np.where(
        pos,
        np.sign(n - lam) * np.sqrt(np.clip(dev, 0.0, None) * np.where(pos, lam, 1.0) / vph),
        (n - lam) / np.sqrt(vph),
    )
    out = {
        "n": int(r.size),
        "robust_var": float((1.4826 * np.median(np.abs(r - np.median(r)))) ** 2) if r.size else None,
    }
    for p in _TAILS:
        t = NormalDist().inv_cdf(1.0 - p)
        out[f"low_{p:g}"] = float(np.mean(r < -t) / p) if r.size else None
        out[f"high_{p:g}"] = float(np.mean(r > t) / p) if r.size else None
    return out


def calibrate_error_model(
    conn,
    *,
    signal_gain: Optional[float] = None,
    alpha: Optional[float] = MODEL_VAR_ALPHA,
    gap: int = SHARED_GAP,
    offset: float = REF_OFFSET,
) -> Optional[dict]:
    """Write ``err_a``, ``err_b`` and the ``error_model`` tables.

    Parameters
    ----------
    conn : duckdb.DuckDBPyConnection
        Writable connection to a probixi database.
    signal_gain : float, optional
        ADU per signal photon, ``err_b``. None takes ``integration.adu_per_photon``.
    alpha : float or None, default 1e-3
        Largest ``enrich_p`` of a reference lattice; None, or too few reference
        reflections under it, uses every lattice.
    gap : int, default :data:`SHARED_GAP`
        Pixels beyond an edge within which another panel makes it shared.
    offset : float, default :data:`REF_OFFSET`
        A reference reflection lies this far (nm^-1) past its crystal's limit.

    Returns
    -------
    dict or None
        The ``error_model`` row, or None when no reference could be fitted (the
        columns are then left as they were).
    """
    tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
    if not {"integration", "reflections", "crystals", "panels"} <= tables:
        return None
    row = conn.execute("SELECT adu_per_photon, bg_annulus_pixels FROM integration LIMIT 1").fetchone()
    if row is None:
        return None
    gain_db, n_bg = float(row[0] or 0.0), float(row[1] or 0.0)
    gain = float(signal_gain) if signal_gain else gain_db
    if not gain > 0:
        return None
    if not _has_null_boxes(conn, tables) and not n_bg > 0:
        return None

    kinds = edge_kinds(conn, gap)
    conn.execute("CREATE OR REPLACE TEMP TABLE _errmodel_kinds (panel VARCHAR, side VARCHAR, kind VARCHAR)")
    if kinds:
        conn.executemany(
            "INSERT INTO _errmodel_kinds VALUES (?, ?, ?)",
            [(p, s, k) for (p, s), k in kinds.items()],
        )
    cells = _CELLS_SQL.format(band=_band_sql("d"), table="reflections")
    conn.execute(f"CREATE OR REPLACE TEMP TABLE _errmodel_cells AS {cells}")
    if _has_null_boxes(conn, tables):
        record = _calibrate_on_null_boxes(conn, gain, signal_gain, kinds, gap, alpha, offset)
        if record is not None:
            return record

    ref = None
    for a in (alpha, None) if alpha is not None else (None,):
        gate, params = ("", []) if a is None else ("AND c.enrich_p <= ?", [float(a)])
        ref = conn.execute(
            f"""
            SELECT im, bg, v0, n_pix, kind, band, half FROM (
                SELECT r.intensity + r.n_pixels * r.background - r.background_model AS im,
                       r.background_model AS bg,
                       r.background_model_var * ? / r.n_pixels AS v0,
                       r.n_pixels AS n_pix, coalesce(x.kind, '') AS kind,
                       coalesce(x.band, -1) AS band, hash(r.frame_id) % 2 AS half
                FROM reflections r JOIN crystals c USING (crystal_id)
                JOIN _errmodel_cells x ON x.rid = r.rowid
                WHERE c.diffraction_limit_nm_inv > 0
                  AND r.resolution_nm_inv > c.diffraction_limit_nm_inv + ? {gate}
                  AND r.n_pixels > 0 AND r.background_model IS NOT NULL
                  AND r.background_model_var > 0
                  AND coalesce(r.n_masked, 0) = 0 AND coalesce(r.n_overlap, 0) = 0
            ) AS past_limit
            USING SAMPLE reservoir({MODEL_VAR_SAMPLE} ROWS) REPEATABLE ({MODEL_VAR_SEED})
            """,
            [n_bg, float(offset), *params],
        ).fetchnumpy()
        if ref["im"].size >= 2 * MODEL_VAR_MIN_OBS:
            break
    im, bg, v0 = (np.asarray(ref[k], dtype=np.float64) for k in ("im", "bg", "v0"))
    n_pix, band, half = (np.asarray(ref[k]).astype(np.int64) for k in ("n_pix", "band", "half"))
    kind = np.asarray(ref["kind"]).astype(str)

    # held-out check: fit on one half of the frames, score the other
    check = {}
    tr, te = half == 0, half == 1
    fit_tr = _fit(im[tr], v0[tr], n_pix[tr], kind[tr], band[tr]) if tr.any() and te.any() else None
    if fit_tr is not None:
        single = v0[te] * fit_tr[0]
        cell = v0[te] * _factors(fit_tr, n_pix[te], kind[te], band[te])
        groups = {"all": np.ones(te.sum(), bool), "interior": band[te] < 0}
        for k in sorted(set(kind[te][band[te] >= 0])):
            groups[k] = (kind[te] == k) & (band[te] >= 0)
        for label, var in (("one_factor", single), ("cells", cell)):
            check[label] = {
                g: _score(im[te][m], bg[te][m], var[m], gain) for g, m in groups.items() if m.any()
            }
    fit = _fit(im, v0, n_pix, kind, band)
    if fit is None:
        conn.execute("DROP TABLE IF EXISTS _errmodel_cells")
        conn.execute("DROP TABLE IF EXISTS _errmodel_kinds")
        return None
    pooled, disk, edge = fit

    conn.execute(
        "CREATE OR REPLACE TABLE error_model_cells (term VARCHAR, n_pixels INTEGER, "
        "edge_kind VARCHAR, d_lo DOUBLE, d_hi DOUBLE, factor DOUBLE, n_ref BIGINT)"
    )
    rows = [("pooled", None, None, None, None, pooled, int((band < 0).sum()))]
    rows += [("disk", n, None, None, None, k, m) for n, (k, m) in sorted(disk.items())]
    rows += [
        ("edge", None, kd, EDGE_BANDS[b], EDGE_BANDS[b + 1], k, m)
        for (kd, b), (k, m) in sorted(edge.items())
    ]
    conn.executemany("INSERT INTO error_model_cells VALUES (?, ?, ?, ?, ?, ?, ?)", rows)

    for col in ("err_a", "err_b"):
        conn.execute(f"ALTER TABLE reflections ADD COLUMN IF NOT EXISTS {col} DOUBLE")
    conn.execute(
        f"""
        UPDATE reflections SET
            err_a = CASE WHEN reflections.n_pixels > 0 AND reflections.background_model_var >= 0
                         THEN reflections.background_model_var * {n_bg} / reflections.n_pixels
                              * f.factor END,
            err_b = CASE WHEN reflections.n_pixels > 0 THEN {gain} END
        FROM (
            SELECT x.rid, coalesce(kd.factor, {pooled}) * coalesce(ke.factor, 1.0) AS factor
            FROM _errmodel_cells x JOIN reflections r ON r.rowid = x.rid
            LEFT JOIN error_model_cells kd ON kd.term = 'disk' AND kd.n_pixels = r.n_pixels
            LEFT JOIN error_model_cells ke ON ke.term = 'edge' AND ke.edge_kind = x.kind
                 AND ke.d_lo = list_extract({list(EDGE_BANDS)}, x.band + 1)
        ) AS f
        WHERE reflections.rowid = f.rid
        """
    )
    conn.execute("DROP TABLE IF EXISTS _errmodel_cells")
    conn.execute("DROP TABLE IF EXISTS _errmodel_kinds")

    record = {
        "family": FAMILY,
        "method": "past_limit",
        "y": "intensity + n_pixels * background - background_model (ADU)",
        "base": "background_model_var * bg_annulus_pixels / n_pixels",
        "signal_gain": gain,
        "err_b": gain,
        "k_read": None,
        "k_photon": None,
        "factor_mode": None,
        "photon_share": None,
        "signal_gain_source": "argument" if signal_gain else "integration.adu_per_photon",
        "ref": "all" if a is None else "enrich_pass",
        "alpha": None if a is None else float(a),
        "offset_nm_inv": float(offset),
        "n_ref": int(im.size),
        "shared_gap_px": float(gap),
        "edge_kinds": json.dumps({f"{p}/{s}": k for (p, s), k in sorted(kinds.items())}),
        "heldout": json.dumps(check),
        "probixi_version": _probixi_version(),
    }
    conn.execute(_ERROR_MODEL_SCHEMA)
    conn.execute(
        f"INSERT INTO error_model ({', '.join(record)}) VALUES ({', '.join('?' * len(record))})",
        list(record.values()),
    )
    return record


_ERROR_MODEL_SCHEMA = """
CREATE OR REPLACE TABLE error_model (
    family             VARCHAR,
    method             VARCHAR,
    y                  VARCHAR,
    base               VARCHAR,
    signal_gain        DOUBLE,
    err_b              DOUBLE,
    k_read             DOUBLE,
    k_photon           DOUBLE,
    factor_mode        VARCHAR,
    photon_share       VARCHAR,
    signal_gain_source VARCHAR,
    ref                VARCHAR,
    alpha              DOUBLE,
    offset_nm_inv      DOUBLE,
    n_ref              BIGINT,
    shared_gap_px      DOUBLE,
    edge_kinds         VARCHAR,
    heldout            VARCHAR,
    probixi_version    VARCHAR
)
"""


#: the photon share of ``model_var`` must spread this much (5 to 95%) over the
#: spot-free boxes for the read and photon parts to get factors of their own;
#: otherwise one factor scales both (and ``err_b`` with the photon part)
SHARE_SPREAD = 0.3
#: boxes farther than this from 0, in calibrated sigma, are left out of the fit
FIT_CLIP = 5.0


def _has_null_boxes(conn, tables) -> bool:
    if "null_boxes" not in tables:
        return False
    cols = {r[0] for r in conn.execute("DESCRIBE reflections").fetchall()}
    if not {"model_var", "model_var_photon"} <= cols:
        return False
    n = conn.execute("SELECT count(*) FROM null_boxes WHERE model_var > 0").fetchone()[0]
    return n >= MODEL_VAR_MIN_OBS


def _fit_parts(y, a, ap, two: bool):
    """Factors ``(k_read, k_photon)`` of ``y^2 = k_read (a - ap) + k_photon ap``:
    weighted least squares (weights 1/a^2) over the values within FIT_CLIP
    calibrated sigma, clipped twice; with ``two`` False one factor for both."""
    ar = np.clip(a - ap, 0.0, None)
    kr = kp = 1.0
    for _ in range(3):
        base = kr * ar + kp * ap
        keep = (y * y) < (FIT_CLIP**2) * base
        w = 1.0 / a[keep] ** 2
        y2, r_, p_ = y[keep] ** 2, ar[keep], ap[keep]
        if two:
            m = np.array([[np.sum(w * r_ * r_), np.sum(w * r_ * p_)], [np.sum(w * r_ * p_), np.sum(w * p_ * p_)]])
            rhs = np.array([np.sum(w * y2 * r_), np.sum(w * y2 * p_)])
            try:
                k = np.linalg.solve(m, rhs)
            except np.linalg.LinAlgError:
                k = np.array([np.nan, np.nan])
            if not (np.all(np.isfinite(k)) and np.all(k > 0)):
                return _fit_parts(y, a, ap, False)
            kr, kp = float(k[0]), float(k[1])
        else:
            t = r_ + p_
            kr = kp = float(np.sum(w * y2 * t) / np.sum(w * t * t))
    return kr, kp, two


def _robust_var(z) -> Optional[float]:
    if z.size < 2:
        return None
    s = 1.4826 * np.median(np.abs(z - np.median(z)))
    return float(s * s)


def _calibrate_on_null_boxes(conn, gain, signal_gain, kinds, gap, alpha, offset) -> Optional[dict]:
    """``err_a`` and ``err_b`` from the noise model's ``model_var`` and the signal
    gain, calibrated on the run's spot-free boxes (``null_boxes``): a read and a
    photon factor (one for both when the photon share barely varies), then one
    factor per panel-edge band and kind with enough boxes. The held-out check
    fits on one half of the frames and scores the other, and scores the
    reflections past their crystal's limit with the calibrated variance."""
    cells = _CELLS_SQL.format(band=_band_sql("d"), table="null_boxes")
    conn.execute(f"CREATE OR REPLACE TEMP TABLE _errmodel_null_cells AS {cells}")
    rows = conn.execute(
        """
        SELECT nb.excess AS y, nb.model_var AS a, nb.model_var_photon AS ap, nb.background_model AS bg,
               nb.n_pixels AS n_pix, coalesce(nb.n_masked, 0) AS n_masked, coalesce(x.kind, '') AS kind,
               coalesce(x.band, -1) AS band, hash(nb.frame_id) % 2 AS half
        FROM null_boxes nb JOIN _errmodel_null_cells x ON x.rid = nb.rowid
        WHERE nb.model_var > 0 AND nb.excess IS NOT NULL AND nb.n_pixels > 0
        """
    ).fetchnumpy()
    conn.execute("DROP TABLE IF EXISTS _errmodel_null_cells")
    y, a, ap, bg = (np.asarray(rows[k], dtype=np.float64) for k in ("y", "a", "ap", "bg"))
    ap = np.clip(np.nan_to_num(ap, nan=0.0), 0.0, a)
    n_pix, n_masked, band, half = (np.asarray(rows[k]).astype(np.int64) for k in ("n_pix", "n_masked", "band", "half"))
    kind = np.asarray(rows["kind"]).astype(str)
    whole = n_masked == 0
    interior = whole & (band < 0)
    if interior.sum() < MODEL_VAR_MIN_OBS:
        return None
    share = ap[interior] / a[interior]
    q05, q50, q95 = (float(v) for v in np.quantile(share, [0.05, 0.5, 0.95]))
    two = q95 - q05 >= SHARE_SPREAD

    def fit(sel):
        kr, kp, used_two = _fit_parts(y[sel & interior], a[sel & interior], ap[sel & interior], two)
        base = kr * (a - ap) + kp * ap
        edge = {}
        for kd in np.unique(kind[whole & (band >= 0)]):
            for b in range(len(EDGE_BANDS) - 1):
                m = sel & whole & (kind == kd) & (band == b)
                if m.sum() >= MODEL_VAR_MIN_OBS:
                    f = _robust_var(y[m] / np.sqrt(base[m]))
                    if f:
                        edge[str(kd), b] = (f, int(m.sum()))
        return kr, kp, used_two, edge

    def var_of(fitted, sel):
        kr, kp, _, edge = fitted
        v = kr * (a[sel] - ap[sel]) + kp * ap[sel]
        for (kd, b), (f, _) in edge.items():
            v = np.where((kind[sel] == kd) & (band[sel] == b), v * f, v)
        return v

    check = {}
    tr, te = half == 0, half == 1
    if (tr & interior).sum() >= MODEL_VAR_MIN_OBS and (te & whole).any():
        fit_tr = fit(tr)
        groups = {"all": te & whole, "interior": te & interior, "masked": te & ~whole}
        for kd in sorted(set(kind[te & whole & (band >= 0)])):
            groups[kd] = te & whole & (kind == kd) & (band >= 0)
        for label, model in (("model", None), ("calibrated", fit_tr)):
            out = {}
            for g, m in groups.items():
                if not m.any():
                    continue
                v = a[m] if model is None else var_of(model, m)
                out[g] = _score(y[m], bg[m], v, gain * (1.0 if model is None else model[1]))
            check[label] = out
    kr, kp, used_two, edge = fit(np.ones_like(whole))
    # control: the calibrated scatter by disk size, past the limit, and on masked disks
    base_all = var_of((kr, kp, used_two, edge), np.ones_like(whole))
    z_all = y / np.sqrt(base_all)
    control = {}
    sizes, counts = np.unique(n_pix[interior], return_counts=True)
    for n in sizes[np.argsort(counts)[::-1][:6]]:
        m = interior & (n_pix == n)
        control[f"disk_{int(n)}"] = {"n": int(m.sum()), "robust_var": _robust_var(z_all[m])}
    control["masked"] = {"n": int((~whole).sum()), "robust_var": _robust_var(z_all[~whole])}

    conn.execute(
        "CREATE OR REPLACE TABLE error_model_cells (term VARCHAR, n_pixels INTEGER, "
        "edge_kind VARCHAR, d_lo DOUBLE, d_hi DOUBLE, factor DOUBLE, n_ref BIGINT)"
    )
    n_fit = int(interior.sum())
    cell_rows = [("read", None, None, None, None, kr, n_fit), ("photon", None, None, None, None, kp, n_fit)]
    cell_rows += [
        ("edge", None, kd, EDGE_BANDS[b], EDGE_BANDS[b + 1], f, m) for (kd, b), (f, m) in sorted(edge.items())
    ]
    conn.executemany("INSERT INTO error_model_cells VALUES (?, ?, ?, ?, ?, ?, ?)", cell_rows)
    for col in ("err_a", "err_b"):
        conn.execute(f"ALTER TABLE reflections ADD COLUMN IF NOT EXISTS {col} DOUBLE")
    conn.execute(
        f"""
        UPDATE reflections SET
            err_a = CASE WHEN reflections.model_var > 0 THEN
                         ({kr} * greatest(reflections.model_var - coalesce(reflections.model_var_photon, 0.0), 0.0)
                          + {kp} * least(coalesce(reflections.model_var_photon, 0.0), reflections.model_var))
                         * f.factor END,
            err_b = CASE WHEN reflections.n_pixels > 0 THEN {kp * gain} END
        FROM (
            SELECT x.rid, coalesce(ke.factor, 1.0) AS factor
            FROM _errmodel_cells x
            LEFT JOIN error_model_cells ke ON ke.term = 'edge' AND ke.edge_kind = x.kind
                 AND ke.d_lo = list_extract({list(EDGE_BANDS)}, x.band + 1)
        ) AS f
        WHERE reflections.rowid = f.rid
        """
    )
    # the reflections past their crystal's limit under the calibrated variance
    for a_ in (alpha, None) if alpha is not None else (None,):
        gate, params = ("", []) if a_ is None else ("AND c.enrich_p <= ?", [float(a_)])
        ref = conn.execute(
            f"""
            SELECT r.intensity + r.n_pixels * r.background - r.background_model AS im,
                   r.background_model AS bg, r.err_a AS v
            FROM reflections r JOIN crystals c USING (crystal_id)
            WHERE c.diffraction_limit_nm_inv > 0
              AND r.resolution_nm_inv > c.diffraction_limit_nm_inv + ? {gate}
              AND r.n_pixels > 0 AND r.background_model IS NOT NULL AND r.err_a > 0
              AND coalesce(r.n_masked, 0) = 0 AND coalesce(r.n_overlap, 0) = 0
            USING SAMPLE reservoir({MODEL_VAR_SAMPLE} ROWS) REPEATABLE ({MODEL_VAR_SEED})
            """,
            [float(offset), *params],
        ).fetchnumpy()
        if ref["im"].size >= MODEL_VAR_MIN_OBS:
            break
    if ref["im"].size:
        check["past_limit"] = _score(
            np.asarray(ref["im"], dtype=np.float64), np.asarray(ref["bg"], dtype=np.float64),
            np.asarray(ref["v"], dtype=np.float64), kp * gain,
        )
    check["control"] = control
    conn.execute("DROP TABLE IF EXISTS _errmodel_cells")
    conn.execute("DROP TABLE IF EXISTS _errmodel_kinds")

    record = {
        "family": FAMILY,
        "method": "null_boxes",
        "y": "intensity + n_pixels * background - background_model (ADU)",
        "base": "model_var: the noise model's variance of y at zero signal (read and photon parts)",
        "signal_gain": gain,
        "err_b": kp * gain,
        "k_read": kr,
        "k_photon": kp,
        "factor_mode": "read_photon" if used_two else "one",
        "photon_share": json.dumps({"q05": q05, "q50": q50, "q95": q95}),
        "signal_gain_source": "argument" if signal_gain else "integration.adu_per_photon",
        "ref": "null_boxes",
        "alpha": None if alpha is None else float(alpha),
        "offset_nm_inv": float(offset),
        "n_ref": n_fit,
        "shared_gap_px": float(gap),
        "edge_kinds": json.dumps({f"{p}/{s}": k for (p, s), k in sorted(kinds.items())}),
        "heldout": json.dumps(check),
        "probixi_version": _probixi_version(),
    }
    conn.execute(_ERROR_MODEL_SCHEMA)
    conn.execute(
        f"INSERT INTO error_model ({', '.join(record)}) VALUES ({', '.join('?' * len(record))})",
        list(record.values()),
    )
    return record
