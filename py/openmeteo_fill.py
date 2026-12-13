"""Rebuild our ab_met HRDPS files from Open-Meteo's archive of the same model (added 2026-11-25).

Why: our own HRDPS history on dklinux/Dropbox only starts ~2026-07-28 (earlier Supabase copies were deleted
in Aug 2026 before the archive existed). Open-Meteo keeps the same Environment Canada HRDPS (2.5 km) from
2023-05-28 on, free on AWS (s3 openmeteo, CC BY 4.0 - credit "Weather data by Open-Meteo.com").
Kevin 2026-11-25: fill the Jan 1 -> Jul 27 2026 gap "so it is consistent"; older dates on request.

Tested 2026-11-25 on Oct 1 2026 (a day we have from our own pull): wind speed within 0.005 m/s mean /
0.02-0.04 m/s RMSE, direction <0.5 deg, temperatures identical (Open-Meteo is degC, ours K). Open-Meteo
directions are already earth-relative.

What Open-Meteo does NOT have: HRDPS's boundary-layer height (hpblSfc), which odour/ls_model.py uses as zi
(missing -> 800 m everywhere, badly wrong for winter inversions). We ESTIMATE it with a bulk Richardson
number profile (surface -> 40/80/120 m -> pressure levels up to 700 hPa, Ric = 0.25) - see hpbl_estimate()
and the test numbers in its docstring. dpt2 is computed from tmp2 + rh2 (Magnus).

Files: met_data style ab_met_<YYYYMMDD>_<HH>Z_f<LLL>.json.gz with run = valid hour floored to 6 h and
lead = 0-5, same as hpfx_backfill.py, meta.source = "Open-Meteo HRDPS archive (openmeteo_fill.py)".

Needs the `omfiles` package (not in the main venv): /opt/airquality/tools/openmeteo/venv/bin/python
"""
import gzip
import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import omfiles
from pyproj import CRS, Transformer

BUCKET = "https://openmeteo.s3.amazonaws.com/data/cmc_gem_hrdps"
CHUNK_H = 84
NY, NX = 1290, 2540
SW = (-133.62952, 39.626034)      # lon, lat of row 0 / col 0 (static/meta.json bbox)
NE = (-40.708527, 47.87646)
# our target grid (hrdps_regrid GRID_VERSION 2)
LAT_N, DLAT, NLAT = 62.0, 0.0225, 623
LON_W, DLON, NLON = -134.0, 0.0375, 1228
GRID = {"lo1": LON_W, "la1": LAT_N, "dx": DLON, "dy": DLAT, "nx": NLON, "ny": NLAT}
GRID_VERSION = 2
NEAR = [40, 80, 120]
PLEVS = [1015, 1000, 985, 970, 950, 925, 900, 875, 850, 800, 750, 700]
SURFACE_VARS = ([f"wind_speed_{z}m" for z in (10, 40, 80, 120)] + [f"wind_direction_{z}m" for z in (10, 40, 80, 120)]
                + [f"temperature_{z}m" for z in (2, 40, 80, 120)] + ["relative_humidity_2m", "pressure_msl"])
PLEV_VARS = [f"{v}_{p}hPa" for p in PLEVS for v in ("temperature", "wind_speed", "wind_direction", "geopotential_height")]
ALL_VARS = SURFACE_VARS + PLEV_VARS
G, RD, KAPPA, RIC = 9.80665, 287.05, 0.2857, 0.25


def chunk_of(t):
    return int(t.timestamp() // 3600) // CHUNK_H


def chunk_start(c):
    return datetime.fromtimestamp(c * CHUNK_H * 3600, timezone.utc)


def download(var, c, folder):
    path = os.path.join(folder, f"{var}_{c}.om")
    if not os.path.exists(path):
        tmp = path + ".part"
        for attempt in range(4):
            try:
                urllib.request.urlretrieve(f"{BUCKET}/{var}/chunk_{c}.om", tmp)
                os.replace(tmp, path)
                break
            except Exception:
                if attempt == 3:
                    raise
    return path


class Regrid:
    """Bilinear from Open-Meteo's rotated HRDPS grid to our regular lat/lon grid."""

    def __init__(self, wkt):
        rot = CRS.from_wkt(wkt)
        to_rot = Transformer.from_crs(CRS.from_epsg(4326), rot, always_xy=True)
        x0, y0 = to_rot.transform(*SW)
        x1, y1 = to_rot.transform(*NE)
        dx, dy = (x1 - x0) / (NX - 1), (y1 - y0) / (NY - 1)
        lats = LAT_N - DLAT * np.arange(NLAT)
        lons = LON_W + DLON * np.arange(NLON)
        LON, LAT = np.meshgrid(lons, lats)
        rx, ry = to_rot.transform(LON, LAT)
        fi, fj = (rx - x0) / dx, (ry - y0) / dy
        self.i0 = np.clip(np.floor(fi).astype(int), 0, NX - 2)
        self.j0 = np.clip(np.floor(fj).astype(int), 0, NY - 2)
        self.wx = np.clip(fi - self.i0, 0, 1)
        self.wy = np.clip(fj - self.j0, 0, 1)
        self.inside = (fi >= 0) & (fi <= NX - 1) & (fj >= 0) & (fj <= NY - 1)
        # only this window of the source grid is ever read (~30 % of it: rows 284-1012, cols 89-1439)
        self.J0, self.J1 = int(self.j0.min()), int(self.j0.max()) + 2
        self.I0, self.I1 = int(self.i0.min()), int(self.i0.max()) + 2
        self.window = (slice(self.J0, self.J1), slice(self.I0, self.I1))
        self.i0 -= self.I0
        self.j0 -= self.J0

    def __call__(self, a):
        i0, j0, wx, wy = self.i0, self.j0, self.wx, self.wy
        out = (a[j0, i0] * (1 - wx) * (1 - wy) + a[j0, i0 + 1] * wx * (1 - wy)
               + a[j0 + 1, i0] * (1 - wx) * wy + a[j0 + 1, i0 + 1] * wx * wy)
        return np.where(self.inside, out, np.nan)


def uv(speed, direction):
    d = np.radians(direction)
    return -speed * np.sin(d), -speed * np.cos(d)


def hpbl_estimate(rg, get, hsurf):
    """Boundary-layer height (m above ground) from a bulk Richardson profile, on our grid.

    Ri_b(z) = g/theta_s * (theta(z) - theta_s) * z / (u(z)^2 + v(z)^2 + 100 u*^2), first z with Ri_b >= 0.25,
    linearly interpolated (Vogelezang & Holtslag 1996 form; u* ~ 0.07 * U10). Profile: 2 m, 40/80/120 m, then
    the pressure levels above 120 m AGL up to 700 hPa. Clamped 50-4000 m.
    """
    t2 = rg(get("temperature_2m")) + 273.15
    msl = rg(get("pressure_msl"))
    ps = msl * np.exp(-G * hsurf / (RD * (t2 + 0.0065 * hsurf / 2)))
    th_s = t2 * (1000.0 / ps) ** KAPPA
    u10, v10 = uv(rg(get("wind_speed_10m")), rg(get("wind_direction_10m")))
    us2 = 100 * (0.07 * np.hypot(u10, v10)) ** 2
    zs, ths, w2s = [], [], []
    for z in NEAR:
        tk = rg(get(f"temperature_{z}m")) + 273.15
        p = ps * np.exp(-G * z / (RD * tk))
        u, v = uv(rg(get(f"wind_speed_{z}m")), rg(get(f"wind_direction_{z}m")))
        zs.append(np.full_like(t2, z)); ths.append(tk * (1000.0 / p) ** KAPPA); w2s.append(u * u + v * v)
    for p in PLEVS:
        zagl = rg(get(f"geopotential_height_{p}hPa")) - hsurf
        tk = rg(get(f"temperature_{p}hPa")) + 273.15
        u, v = uv(rg(get(f"wind_speed_{p}hPa")), rg(get(f"wind_direction_{p}hPa")))
        ok = (zagl > 130) & (p < ps)
        zs.append(np.where(ok, zagl, np.nan)); ths.append(np.where(ok, tk * (1000.0 / p) ** KAPPA, np.nan))
        w2s.append(np.where(ok, u * u + v * v, np.nan))
    Z, TH, W2 = np.stack(zs), np.stack(ths), np.stack(w2s)
    ri = G / th_s * (TH - th_s) * Z / np.maximum(W2 + us2, 0.1)
    ri = np.where(np.isfinite(ri), ri, -np.inf)
    zi = np.full(t2.shape, np.nan)
    prev_z, prev_ri = np.zeros_like(t2), np.zeros_like(t2)
    for k in range(Z.shape[0]):
        hit = np.isnan(zi) & (ri[k] >= RIC) & np.isfinite(Z[k])
        f = np.clip((RIC - prev_ri) / np.where(ri[k] - prev_ri == 0, 1, ri[k] - prev_ri), 0, 1)
        zi = np.where(hit, prev_z + f * (Z[k] - prev_z), zi)
        upd = np.isfinite(Z[k])
        prev_z = np.where(upd, Z[k], prev_z); prev_ri = np.where(upd, ri[k], prev_ri)
    zi = np.where(np.isnan(zi), prev_z, zi)     # never stable within the profile -> top of it
    return np.clip(zi, 50, 4000)


def dewpoint(t_c, rh):
    a, b = 17.625, 243.04
    g = np.log(np.clip(rh, 1, 100) / 100.0) + a * t_c / (b + t_c)
    return b * g / (a - g)


def build_hour(rg, get, hsurf):
    """All ab_met fields for one hour (our names and units)."""
    f = {}
    for z in (10, 40, 80, 120):
        u, v = uv(rg(get(f"wind_speed_{z}m")), rg(get(f"wind_direction_{z}m")))
        f[f"ugrd{z}"], f[f"vgrd{z}"] = u, v
    for z in (2, 40, 80, 120):
        f[f"tmp{z}"] = rg(get(f"temperature_{z}m")) + 273.15
    rh = rg(get("relative_humidity_2m"))
    f["rh2"] = rh
    f["dpt2"] = dewpoint(f["tmp2"] - 273.15, rh) + 273.15
    f["hpblSfc"] = hpbl_estimate(rg, get, hsurf)
    return f


def write_file(path, valid, fields):
    """Same JSON layout as hpfx_backfill.py. orjson + gzip level 3: ~3 s per file instead of ~17 s with json +
    gzip 6 (files ~6 % bigger). NaN (should not happen - the grid is inside Open-Meteo's domain) -> null."""
    import orjson
    run = valid.replace(hour=valid.hour - valid.hour % 6)
    lead = int((valid - run).total_seconds() // 3600)
    payload = {"meta": {"run": run.strftime("%Y-%m-%dT%H:%M:%SZ"), "lead": lead, "valid": valid.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "grid_version": GRID_VERSION, "winds": "earth-relative (u east, v north), m/s",
                        "source": "Open-Meteo HRDPS archive (openmeteo_fill.py); hpblSfc ESTIMATED (bulk Richardson), "
                                  "not HRDPS's own. Weather data by Open-Meteo.com, CC BY 4.0"},
               "grid": GRID, "fields": {k: [np.round(v.astype(np.float64), 2)] for k, v in fields.items()}}
    body = orjson.dumps(payload, option=orjson.OPT_SERIALIZE_NUMPY)
    part = path + ".part"
    with open(part, "wb") as fh:
        fh.write(gzip.compress(body, 3))
    os.replace(part, path)


def file_name(valid):
    run = valid.replace(hour=valid.hour - valid.hour % 6)
    return f"ab_met_{run:%Y%m%d_%H}Z_f{(valid.hour % 6):03d}.json.gz"


class Chunk:
    def __init__(self, c, folder):
        self.c, self.folder, self.r = c, folder, {}

    def reader(self, var):
        if var not in self.r:
            self.r[var] = omfiles.OmFileReader.from_path(download(var, self.c, self.folder))
        return self.r[var]

    def getter(self, t_index, window=(slice(None), slice(None))):
        return lambda var: np.asarray(self.reader(var)[window + (slice(t_index, t_index + 1),)][:, :, 0], dtype=np.float64)

    def block(self, t0, t1, window, variables=ALL_VARS):
        """All variables for hours t0..t1-1 of this chunk, our window only (float32). Returns get(var, k)."""
        data = {v: np.asarray(self.reader(v)[window + (slice(t0, t1),)], dtype=np.float32) for v in variables}
        return lambda k: (lambda var: data[var][:, :, k - t0].astype(np.float64))

    def close(self, delete=True):
        for r in self.r.values():
            try:
                r.close()
            except Exception:
                pass
        if delete:
            for var in self.r:
                p = os.path.join(self.folder, f"{var}_{self.c}.om")
                if os.path.exists(p):
                    os.remove(p)
        self.r = {}


def static(folder):
    meta = json.load(urllib.request.urlopen(f"{BUCKET}/static/meta.json"))
    hs = os.path.join(folder, "HSURF.om")
    if not os.path.exists(hs):
        urllib.request.urlretrieve(f"{BUCKET}/static/HSURF.om", hs)
    rg = Regrid(meta["crs_wkt"])
    hsurf = rg(np.asarray(omfiles.OmFileReader.from_path(hs)[rg.window], dtype=np.float64))
    return rg, hsurf


# ---------------------------------------------------------------- bulk fill (Dropbox archive)

WORK = "/opt/airquality/tools/openmeteo/work"     # downloads + staged files; excluded from the Dropbox backup
BLOCK_H = 6


def log(msg):
    print(f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {msg}", flush=True)


def fill(start, end, part=0, parts=1, dry=False):
    """Build every missing hour in [start, end) and put it in the Dropbox wind archive (wind_archive.REMOTE),
    checked with rclone cryptcheck, then listed in met_data/archived_files.txt so wind_archive.ensure_window()
    restores it for LS / back-trajectory runs. Nothing is kept on dklinux."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import wind_archive as wa
    met_dir = wa.MET_DIR
    os.makedirs(WORK, exist_ok=True)
    rg, hsurf = static(WORK)
    for c in range(chunk_of(start), chunk_of(end - timedelta(hours=1)) + 1):
        if c % parts != part:
            continue
        c0 = chunk_start(c)
        have = wa.archived_names()
        hours = [k for k in range(CHUNK_H) if start <= c0 + timedelta(hours=k) < end
                 and file_name(c0 + timedelta(hours=k)) not in have
                 and not os.path.exists(os.path.join(met_dir, file_name(c0 + timedelta(hours=k))))]
        if not hours:
            continue
        if dry:
            log(f"chunk {c} ({c0:%Y-%m-%d %H}Z): would build {len(hours)} hours")
            continue
        t_start = datetime.now(timezone.utc)
        dl = os.path.join(WORK, f"dl_{c}")
        stage = os.path.join(WORK, f"stage_{c}")
        os.makedirs(dl, exist_ok=True); os.makedirs(stage, exist_ok=True)
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(lambda v: download(v, c, dl), ALL_VARS))
        ch = Chunk(c, dl)
        names = []
        for b0 in range(min(hours), max(hours) + 1, BLOCK_H):
            ks = [k for k in hours if b0 <= k < b0 + BLOCK_H]
            if not ks:
                continue
            at = ch.block(min(ks), max(ks) + 1, rg.window)
            for k in ks:
                valid = c0 + timedelta(hours=k)
                name = file_name(valid)
                write_file(os.path.join(stage, name), valid, build_hour(rg, at(k), hsurf))
                names.append(name)
        ch.close(delete=True)
        os.rmdir(dl)
        lst = os.path.join(WORK, f"names_{c}.txt")
        open(lst, "w").write("\n".join(names) + "\n")
        subprocess.run([wa.RCLONE, "copy", stage, wa.REMOTE, "--files-from", lst, "--transfers", "4", "--tpslimit", "8",
                        "--retries", "5", "--no-traverse", "-q"], check=True, timeout=7200)
        r = subprocess.run([wa.RCLONE, "cryptcheck", stage, wa.REMOTE, "--files-from", lst, "--one-way",
                            "--checkers", "8", "--combined", "-", "-q"], capture_output=True, text=True, timeout=7200)
        ok = {line[2:] for line in r.stdout.splitlines() if line.startswith("= ")}
        with wa._locked():
            with open(wa.ARCHIVE_INDEX + ".part", "w") as f:
                f.write("\n".join(sorted(wa.archived_names() | ok)) + "\n")
            os.replace(wa.ARCHIVE_INDEX + ".part", wa.ARCHIVE_INDEX)
        for n in ok:
            os.remove(os.path.join(stage, n))
        bad = [n for n in names if n not in ok]
        mins = (datetime.now(timezone.utc) - t_start).total_seconds() / 60
        log(f"chunk {c} ({c0:%Y-%m-%d %H}Z): {len(ok)} files in Dropbox + indexed, {len(bad)} NOT confirmed"
            f"{' e.g. ' + bad[0] if bad else ''} ({mins:.0f} min)")
        os.remove(lst)
        if not bad:
            os.rmdir(stage)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-01-01")
    ap.add_argument("--end", default="2026-08-15", help="exclusive; our own history starts 2026-08-15 00Z")
    ap.add_argument("--part", default="0/1", help="i/n: this worker takes chunks with c %% n == i")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    i, n = map(int, a.part.split("/"))
    s0 = datetime.fromisoformat(a.start).replace(tzinfo=timezone.utc)
    e0 = datetime.fromisoformat(a.end).replace(tzinfo=timezone.utc)
    log(f"fill {s0:%Y-%m-%d} -> {e0:%Y-%m-%d} part {i}/{n}")
    fill(s0, e0, i, n, a.dry_run)
    log("done")
