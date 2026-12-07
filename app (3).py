"""
GeoSpectra AI - time series + spatial map maker for optical indices (Google Earth Engine).

Run:
    pip install -r requirements.txt
    earthengine authenticate          # once
    streamlit run app.py

Design rules
  * All index maths is done by this code (formula -> safe AST -> Earth Engine ops). No AI in the maths.
  * AI is used ONLY to look up a formula for an index you ask for (free local model via Ollama),
    and only after the offline Spyndex library (200+ indices) had no exact match.
  * Every option is a dropdown / input with a default.
"""
from __future__ import annotations

import ast
import copy
import datetime as dt
import hashlib
import io
import json
import os
import re
import tempfile
import uuid
import zipfile

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize

# =============================================================================
# 1. STATIC TABLES
# =============================================================================
ALL_BANDS = ["aerosol", "blue", "green", "red", "re1", "re2", "re3", "nir", "nir2", "swir1", "swir2"]

S2_BANDS = {"aerosol": "B1", "blue": "B2", "green": "B3", "red": "B4", "re1": "B5", "re2": "B6",
            "re3": "B7", "nir": "B8", "nir2": "B8A", "swir1": "B11", "swir2": "B12"}
LS89_BANDS = {"aerosol": "SR_B1", "blue": "SR_B2", "green": "SR_B3", "red": "SR_B4",
              "nir": "SR_B5", "swir1": "SR_B6", "swir2": "SR_B7"}
LS57_BANDS = {"blue": "SR_B1", "green": "SR_B2", "red": "SR_B3", "nir": "SR_B4",
              "swir1": "SR_B5", "swir2": "SR_B7"}
LS_IDS = {"LC08": "LANDSAT/LC08/C02/T1_L2", "LC09": "LANDSAT/LC09/C02/T1_L2",
          "LE07": "LANDSAT/LE07/C02/T1_L2", "LT05": "LANDSAT/LT05/C02/T1_L2"}

SENSORS = {
    "Sentinel-2": dict(kind="s2", scale=10, since=dt.date(2017, 3, 28)),
    "Landsat 8": dict(kind="ls", codes=["LC08"], scale=30, since=dt.date(2013, 4, 11)),
    "Landsat 9": dict(kind="ls", codes=["LC09"], scale=30, since=dt.date(2021, 10, 31)),
    "Landsat 8+9": dict(kind="ls", codes=["LC08", "LC09"], scale=30, since=dt.date(2013, 4, 11)),
    "Landsat 7": dict(kind="ls", codes=["LE07"], scale=30, since=dt.date(1999, 1, 1)),
    "Landsat 5": dict(kind="ls", codes=["LT05"], scale=30, since=dt.date(1984, 3, 16)),
    "Landsat 5+7+8+9": dict(kind="ls", codes=["LT05", "LE07", "LC08", "LC09"], scale=30,
                            since=dt.date(1984, 3, 16)),
}

SCL_NAMES = {0: "No data", 1: "Saturated / defective", 2: "Dark area pixels", 3: "Cloud shadow",
             4: "Vegetation", 5: "Not vegetated (bare)", 6: "Water", 7: "Unclassified",
             8: "Cloud (medium prob.)", 9: "Cloud (high prob.)", 10: "Thin cirrus", 11: "Snow / ice"}
# SCL classes to KEEP, by index type
SCL_PRESETS = {"vegetation": [4, 5], "water": [4, 5, 6], "burn": [2, 4, 5, 7],
               "snow": [4, 5, 6, 11], "urban": [4, 5, 6, 7], "other": [4, 5, 6, 7]}
SCL_PRESET_LABELS = {"Vegetation / crops": "vegetation", "Water": "water", "Burn scars": "burn",
                     "Snow / ice": "snow", "Urban / built-up": "urban", "All land + water": "other"}
AUTO_LABEL = "Auto (from index type)"
NONE_LABEL = "No SCL mask"

LS_QA_BITS = {"Fill": 0, "Dilated cloud": 1, "Cirrus": 2, "Cloud": 3, "Cloud shadow": 4, "Snow / ice": 5}

CATS = ["vegetation", "water", "burn", "snow", "urban", "other"]

# name: (expression in common band names, category, default colour range)
BUILTIN = {
    "NDVI": ("(nir - red) / (nir + red)", "vegetation", (-0.2, 1.0)),
    "EVI": ("2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1)", "vegetation", (-0.2, 1.0)),
    "SAVI": ("1.5 * (nir - red) / (nir + red + 0.5)", "vegetation", (-0.2, 1.0)),
    "MSAVI2": ("(2 * nir + 1 - sqrt((2 * nir + 1) ** 2 - 8 * (nir - red))) / 2", "vegetation", (-0.2, 1.0)),
    "GNDVI": ("(nir - green) / (nir + green)", "vegetation", (-0.2, 1.0)),
    "NDRE (Sentinel-2 only)": ("(nir - re1) / (nir + re1)", "vegetation", (-0.2, 0.8)),
    "CIgreen": ("nir / green - 1", "vegetation", (0.0, 8.0)),
    "VARI": ("(green - red) / (green + red - blue)", "vegetation", (-0.5, 0.8)),
    "NDWI (McFeeters, open water)": ("(green - nir) / (green + nir)", "water", (-0.8, 0.8)),
    "MNDWI": ("(green - swir1) / (green + swir1)", "water", (-0.8, 0.8)),
    "LSWI (= NDMI)": ("(nir - swir1) / (nir + swir1)", "water", (-0.6, 0.8)),
    "AWEInsh": ("4 * (green - swir1) - (0.25 * nir + 2.75 * swir2)", "water", (-1.0, 1.0)),
    "NBR": ("(nir - swir2) / (nir + swir2)", "burn", (-1.0, 1.0)),
    "NDBI": ("(swir1 - nir) / (swir1 + nir)", "urban", (-0.8, 0.8)),
    "BSI": ("((swir1 + red) - (nir + blue)) / ((swir1 + red) + (nir + blue))", "vegetation", (-0.6, 0.6)),
    "NDTI": ("(swir1 - swir2) / (swir1 + swir2)", "vegetation", (-0.3, 0.5)),
}

INDEX_SOURCES = ["Built-in list", "Spyndex library (200+ indices, offline)",
                 "AI formula finder (free local Ollama)", "Type my own formula"]

CMAPS = ["RdYlGn", "viridis", "YlGn", "Greens", "BrBG", "Spectral", "RdYlBu", "RdBu", "Blues", "YlGnBu",
         "plasma", "magma", "inferno", "cividis", "turbo", "terrain", "gist_earth", "coolwarm", "PiYG",
         "PuOr", "Greys", "Oranges", "YlOrRd", "cubehelix"]
CUSTOM_CMAP = "Custom gradient (pick colours)"
DEF_GRAD = ["#a50026", "#fee08b", "#d9ef8b", "#1a9850", "#006837", "#00441b", "#000000"]

# =============================================================================
# 2. FORMULA ENGINE (safe AST -> numpy test / Earth Engine)
# =============================================================================
ALLOWED_FUNCS = {"sqrt": 1, "abs": 1, "exp": 1, "log": 1, "ln": 1, "min": 2, "max": 2, "pow": 2}


def to_np(n, env):
    """Evaluate the formula tree with numpy (used for the dry-run test)."""
    if isinstance(n, ast.Expression):
        return to_np(n.body, env)
    if isinstance(n, ast.Constant):
        return float(n.value)
    if isinstance(n, ast.Name):
        return env[n.id]
    if isinstance(n, ast.UnaryOp):
        v = to_np(n.operand, env)
        return -v if isinstance(n.op, ast.USub) else v
    if isinstance(n, ast.BinOp):
        a, b, op = to_np(n.left, env), to_np(n.right, env), n.op
        if isinstance(op, ast.Add):
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, ast.Mult):
            return a * b
        if isinstance(op, ast.Div):
            return a / b
        if isinstance(op, ast.Pow):
            return np.power(a, b)
        if isinstance(op, ast.Mod):
            return np.mod(a, b)
    if isinstance(n, ast.Call):
        f = {"sqrt": np.sqrt, "abs": np.abs, "exp": np.exp, "log": np.log, "ln": np.log,
             "min": np.minimum, "max": np.maximum, "pow": np.power}[n.func.id]
        return f(*[to_np(a, env) for a in n.args])
    raise ValueError("Unsupported element in formula")


def to_ee(n, env):
    """Turn the formula tree into Earth Engine image operations (env: band name -> ee.Image)."""
    import ee
    if isinstance(n, ast.Expression):
        return to_ee(n.body, env)
    if isinstance(n, ast.Constant):
        return ee.Image.constant(float(n.value))
    if isinstance(n, ast.Name):
        return env[n.id]
    if isinstance(n, ast.UnaryOp):
        v = to_ee(n.operand, env)
        return ee.Image.constant(0).subtract(v) if isinstance(n.op, ast.USub) else v
    if isinstance(n, ast.BinOp):
        a, b, op = to_ee(n.left, env), to_ee(n.right, env), n.op
        if isinstance(op, ast.Add):
            return a.add(b)
        if isinstance(op, ast.Sub):
            return a.subtract(b)
        if isinstance(op, ast.Mult):
            return a.multiply(b)
        if isinstance(op, ast.Div):
            return a.divide(b)
        if isinstance(op, ast.Pow):
            return a.pow(b)
        if isinstance(op, ast.Mod):
            return a.mod(b)
    if isinstance(n, ast.Call):
        f, args = n.func.id, [to_ee(a, env) for a in n.args]
        if f == "sqrt":
            return args[0].sqrt()
        if f == "abs":
            return args[0].abs()
        if f == "exp":
            return args[0].exp()
        if f in ("log", "ln"):
            return args[0].log()
        if f == "min":
            return args[0].min(args[1])
        if f == "max":
            return args[0].max(args[1])
        if f == "pow":
            return args[0].pow(args[1])
    raise ValueError("Unsupported element in formula")


def parse_formula(expr: str, allowed_bands=ALL_BANDS):
    """Validate a formula. Returns (tree, sorted list of bands used). Raises ValueError with a friendly message."""
    expr = (expr or "").strip().replace("^", "**")
    if not expr:
        raise ValueError("Formula is empty.")
    if len(expr) > 500:
        raise ValueError("Formula is too long.")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"Can't parse the formula: {e.msg}")
    used = set()

    def walk(n):
        if isinstance(n, ast.Expression):
            walk(n.body)
        elif isinstance(n, ast.BinOp):
            if not isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod)):
                raise ValueError("Only + - * / ** % are allowed.")
            walk(n.left)
            walk(n.right)
        elif isinstance(n, ast.UnaryOp):
            if not isinstance(n.op, (ast.USub, ast.UAdd)):
                raise ValueError("Only unary + and - are allowed.")
            walk(n.operand)
        elif isinstance(n, ast.Constant):
            if isinstance(n.value, bool) or not isinstance(n.value, (int, float)):
                raise ValueError("Only numbers are allowed as constants.")
        elif isinstance(n, ast.Name):
            if n.id not in allowed_bands:
                raise ValueError(f"Unknown name '{n.id}'. Use band names: {', '.join(allowed_bands)}")
            used.add(n.id)
        elif isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.func.id not in ALLOWED_FUNCS or n.keywords:
                raise ValueError(f"Allowed functions: {', '.join(ALLOWED_FUNCS)}")
            if len(n.args) != ALLOWED_FUNCS[n.func.id]:
                raise ValueError(f"{n.func.id}() needs {ALLOWED_FUNCS[n.func.id]} argument(s).")
            for a in n.args:
                walk(a)
        else:
            raise ValueError(f"Not allowed in a formula: {type(n).__name__}")

    walk(tree)
    if not used:
        raise ValueError("The formula must use at least one band.")
    rng = np.random.default_rng(0)
    env = {b: rng.uniform(0.02, 0.6, 500) for b in allowed_bands}
    with np.errstate(all="ignore"):
        out = np.asarray(to_np(tree, env), dtype=float)
    if not np.isfinite(out).any():
        raise ValueError("The formula gives no valid numbers on test data - please check it.")
    return tree, sorted(used)


def available_bands(sensor: str):
    d = SENSORS[sensor]
    if d["kind"] == "s2":
        return list(S2_BANDS)
    sets = [set(LS89_BANDS if c in ("LC08", "LC09") else LS57_BANDS) for c in d["codes"]]
    common = set.intersection(*sets)
    return [b for b in ALL_BANDS if b in common]


# ---- Spyndex (offline index library) ----------------------------------------
SPY_BANDS = {"A": "aerosol", "B": "blue", "G": "green", "R": "red", "RE1": "re1", "RE2": "re2",
             "RE3": "re3", "N": "nir", "N2": "nir2", "S1": "swir1", "S2": "swir2"}


def spy_search(query: str):
    """Return [(score, short_name, long_name, domain)] best first. Raises ImportError if spyndex is missing."""
    import spyndex
    q = (query or "").strip().lower()
    if not q:
        return []
    tokens = re.findall(r"[a-z0-9]+", q)
    out = []
    for k, ix in spyndex.indices.items():
        sk, ln = k.lower(), str(ix.long_name).lower()
        if q == sk or sk in tokens:
            score = 0
        elif q in sk or q in ln:
            score = 1
        elif tokens and all(t in ln for t in tokens):
            score = 2
        else:
            continue
        out.append((score, k, str(ix.long_name), str(ix.application_domain)))
    out.sort()
    return out[:40]


def spy_convert(key: str):
    """Spyndex index -> (name, expression in our band names, category)."""
    import spyndex
    ix = spyndex.indices[key]
    consts = spyndex.constants

    def repl(m):
        t = m.group(0)
        if t in SPY_BANDS:
            return SPY_BANDS[t]
        if t == "ln":
            return "log"
        if t in ALLOWED_FUNCS:
            return t
        if t in consts:
            d = consts[t].default
            if d is None:
                raise ValueError(f"{key} needs the constant '{t}' which has no default value.")
            return f"({d})"
        return t

    expr = re.sub(r"(?<![\w.])[A-Za-z_]\w*", repl, str(ix.formula))
    dom = str(ix.application_domain).lower()
    cat = dom if dom in CATS else "vegetation"
    return key, expr, cat


# ---- Free local AI (Ollama) -------------------------------------------------
def ask_ollama(model: str, request: str, bands, host: str):
    import requests
    prompt = (
        "You are a remote-sensing expert. Give the standard formula for the spectral index the user asks for.\n"
        f"Use ONLY these lowercase band names: {', '.join(bands)}.\n"
        "Use python arithmetic with + - * / ** and parentheses; allowed functions: sqrt, abs, exp, log. Use plain numbers for constants.\n"
        'Reply with JSON only: {"name": str, "expression": str, "category": "vegetation|water|burn|snow|urban|other", "note": str}\n'
        'Example 1 request: NDVI -> {"name":"NDVI","expression":"(nir - red) / (nir + red)","category":"vegetation","note":"Rouse 1974"}\n'
        'Example 2 request: enhanced vegetation index -> {"name":"EVI","expression":"2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1)","category":"vegetation","note":"Huete 2002"}\n'
        f"Request: {request}"
    )
    try:
        r = requests.post(host.rstrip("/") + "/api/generate", timeout=240, json={
            "model": model, "prompt": prompt, "stream": False, "format": "json",
            "options": {"temperature": 0, "num_ctx": 2048}})
    except requests.exceptions.ConnectionError:
        raise RuntimeError(f"Can't reach Ollama at {host}. Install it from https://ollama.com, then run:  ollama pull {model}")
    if r.status_code == 404:
        raise RuntimeError(f"Model '{model}' isn't downloaded. Run:  ollama pull {model}")
    r.raise_for_status()
    txt = r.json().get("response", "")
    try:
        data = json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, re.S)
        if not m:
            raise RuntimeError("The model didn't return usable JSON. Try again or use a bigger model.")
        data = json.loads(m.group(0))
    cat = str(data.get("category", "other")).lower()
    return (str(data.get("name") or "AI_index")[:40], str(data.get("expression", "")).strip(),
            cat if cat in CATS else "other", str(data.get("note", "")))


# =============================================================================
# 3. EARTH ENGINE PIPELINE
# =============================================================================
def ee_reducer(name: str):
    import ee
    return getattr(ee.Reducer, name)()


def build_collection(cfg: dict, ee_geom, start: dt.date, end: dt.date):
    """ImageCollection of single-band 'idx' images (masked, scaled, index computed)."""
    import ee
    sd = SENSORS[cfg["sensor"]]
    s = ee.Date(start.isoformat())
    e = ee.Date(end.isoformat()).advance(1, "day")
    used = cfg["bands"]
    tree, _ = parse_formula(cfg["expr"])

    def finish(idx, img, m, tile, sat, cloud_key):
        idx = idx.updateMask(m)
        idx = idx.updateMask(idx.abs().lt(1e6)).rename("idx")      # drop inf / NaN
        return idx.set({"sid": img.get("system:index"), "cloud": img.get(cloud_key), "tile": tile,
                        "sat": sat, "system:time_start": img.get("system:time_start")})

    if sd["kind"] == "s2":
        base = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(ee_geom).filterDate(s, e)
                .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", cfg["max_cloud"])))
        csp = cfg["csp"]
        if csp["on"]:
            base = base.linkCollection(ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"), [csp["band"]])
        orig = [S2_BANDS[b] for b in used]
        keep = cfg["scl_keep"]

        def proc(img):
            raw = img.select(orig)
            refl = raw.multiply(0.0001).rename(used)
            m = ee.Image(1)
            if cfg["zero_nan"]:                                    # raw 0 = no data
                m = m.And(raw.reduce(ee.Reducer.min()).gt(0))
            if keep:
                scl = img.select("SCL")
                k = scl.eq(keep[0])
                for c in keep[1:]:
                    k = k.Or(scl.eq(c))
                m = m.And(k)
            if csp["on"]:
                m = m.And(img.select(csp["band"]).gte(csp["thr"]))
            idx = to_ee(tree, {b: refl.select(b) for b in used})
            return finish(idx, img, m, img.get("MGRS_TILE"), img.get("SPACECRAFT_NAME"), "CLOUDY_PIXEL_PERCENTAGE")

        return base.map(proc)

    # ---- Landsat (Collection 2 Level 2) ----
    bits = [LS_QA_BITS[f] for f in cfg["ls_flags"]]
    cols = []
    for code in sd["codes"]:
        mp = LS89_BANDS if code in ("LC08", "LC09") else LS57_BANDS
        orig = [mp[b] for b in used]
        col = (ee.ImageCollection(LS_IDS[code]).filterBounds(ee_geom).filterDate(s, e)
               .filter(ee.Filter.lte("CLOUD_COVER", cfg["max_cloud"])))

        def proc(img, orig=orig):
            raw = img.select(orig)
            refl = raw.multiply(0.0000275).add(-0.2).rename(used)
            m = ee.Image(1)
            if cfg["zero_nan"]:
                m = m.And(raw.reduce(ee.Reducer.min()).gt(0))
            qa = img.select("QA_PIXEL")
            for b in bits:
                m = m.And(qa.bitwiseAnd(1 << b).eq(0))
            idx = to_ee(tree, {b: refl.select(b) for b in used})
            tile = (ee.Number(img.get("WRS_PATH")).format("%d").cat("-")
                    .cat(ee.Number(img.get("WRS_ROW")).format("%d")))
            return finish(idx, img, m, tile, img.get("SPACECRAFT_ID"), "CLOUD_COVER")

        cols.append(col.map(proc))
    out = cols[0]
    for c in cols[1:]:
        out = out.merge(c)
    return out


def _stats_per_image(col, ee_geom, scale, red):
    import ee

    def f(img):
        val = img.reduceRegion(reducer=ee_reducer(red), geometry=ee_geom, scale=scale,
                               maxPixels=1e9, tileScale=4).get("idx")
        vf = img.mask().reduceRegion(reducer=ee.Reducer.mean(), geometry=ee_geom, scale=scale,
                                     maxPixels=1e9, tileScale=4).get("idx")
        return ee.Feature(None, {"date": ee.Date(img.get("system:time_start")).format("YYYY-MM-dd"),
                                 "value": val, "valid": vf, "cloud": img.get("cloud"),
                                 "tile": img.get("tile"), "sat": img.get("sat"), "id": img.get("sid")})

    return ee.FeatureCollection(col.map(f))


def _stats_daily_mosaic(col, ee_geom, scale, red):
    import ee
    dates = (ee.List(col.aggregate_array("system:time_start"))
             .map(lambda t: ee.Date(t).format("YYYY-MM-dd")).distinct())

    def f(d):
        d = ee.String(d)
        st_ = ee.Date(d)
        imgs = col.filterDate(st_, st_.advance(1, "day"))
        mos = imgs.sort("cloud", False).mosaic().rename("idx")      # lowest cloud ends on top
        val = mos.reduceRegion(reducer=ee_reducer(red), geometry=ee_geom, scale=scale,
                               maxPixels=1e9, tileScale=4).get("idx")
        vf = mos.mask().reduceRegion(reducer=ee.Reducer.mean(), geometry=ee_geom, scale=scale,
                                     maxPixels=1e9, tileScale=4).get("idx")
        return ee.Feature(None, {"date": d, "value": val, "valid": vf, "n_img": imgs.size(),
                                 "tile": "mosaic"})

    return ee.FeatureCollection(dates.map(f))


def fetch_timeseries(cfg, ee_geom, mosaic: bool, progress=None) -> pd.DataFrame:
    start, end = cfg["start"], cfg["end"]
    windows, cur = [], start
    while cur <= end:
        w_end = min(cur + dt.timedelta(days=119), end)
        windows.append((cur, w_end))
        cur = w_end + dt.timedelta(days=1)
    rows = []
    for i, (a, b) in enumerate(windows):
        col = build_collection(cfg, ee_geom, a, b)
        fc = (_stats_daily_mosaic if mosaic else _stats_per_image)(col, ee_geom, cfg["scale"], cfg["spatial_red"])
        for f in fc.getInfo().get("features", []):
            p = f.get("properties", {})
            rows.append({k: p.get(k) for k in ["date", "value", "valid", "cloud", "tile", "sat", "id", "n_img"]})
        if progress:
            progress.progress((i + 1) / len(windows), text=f"Processed {b.isoformat()}")
    cols = ["date", "value", "valid", "cloud", "tile", "sat", "id", "n_img"]
    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    for c in ["value", "valid", "cloud", "n_img"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["valid"] = df["valid"] * 100.0
    return df.sort_values(["date", "tile"]).reset_index(drop=True)


def fetch_raster(cfg, ee_geom, shp_geom, mode, a, b, comp_red, sel_id, scale):
    """Download the index as a float GeoTIFF from GEE. Returns dict(arr, bounds, transform, label, scale)."""
    import ee
    import rasterio
    import requests
    import shapely

    if mode == "image":
        col = build_collection(cfg, ee_geom, a, a)
        img = ee.Image(col.filter(ee.Filter.eq("sid", sel_id)).first())
        label = f"image {a.isoformat()}"
    elif mode == "mosaic":
        col = build_collection(cfg, ee_geom, a, a)
        img = col.sort("cloud", False).mosaic()
        label = f"{a.isoformat()} (daily mosaic)"
    else:
        col = build_collection(cfg, ee_geom, a, b)
        img = getattr(col, comp_red)()
        label = f"{comp_red} composite {a.isoformat()} to {b.isoformat()}"
    img = img.select("idx").toFloat()

    # keep the request under the 50 MB GEE limit
    minx, miny, maxx, maxy = shp_geom.bounds
    lat0 = (miny + maxy) / 2
    w_m = (maxx - minx) * 111320 * np.cos(np.deg2rad(lat0))
    h_m = (maxy - miny) * 110574
    scale_eff = float(scale)
    if (w_m / scale_eff) * (h_m / scale_eff) > 6e6:
        scale_eff = float(np.ceil(np.sqrt(w_m * h_m / 6e6)))

    url = img.clip(ee_geom).unmask(-9999).getDownloadURL(
        {"bands": ["idx"], "region": ee_geom, "scale": scale_eff, "crs": "EPSG:4326", "format": "GEO_TIFF"})
    r = requests.get(url, timeout=600)
    r.raise_for_status()
    content = r.content
    if content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            content = z.read([n for n in z.namelist() if n.lower().endswith((".tif", ".tiff"))][0])
    with rasterio.MemoryFile(content) as mf, mf.open() as src:
        arr = src.read(1).astype("float32")
        bounds, transform = src.bounds, src.transform
    arr[arr <= -9998] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return {"arr": arr, "bounds": tuple(bounds), "transform": transform, "label": label, "scale": scale_eff}


# =============================================================================
# 4. TABLE LOGIC (duplicates, aggregation, smoothing)
# =============================================================================
FREQ = {"Weekly": "W-MON", "Monthly": "MS", "Quarterly": "QS", "Yearly": "YS"}
SMOOTHERS = ["None", "Rolling mean (3 points)", "Rolling mean (5 points)",
             "Linear gap fill (weekly/monthly/quarterly/yearly only)"]


def mark_use(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    df = df.copy()
    df["dup"] = df.duplicated("date", keep=False)
    df["use"] = True
    if strategy.startswith("Highest valid"):
        best = df.sort_values(["date", "valid"], ascending=[True, False]).drop_duplicates("date").index
        df["use"] = df.index.isin(best)
    elif strategy.startswith("Lowest scene"):
        tmp = df.assign(cloud=df["cloud"].fillna(999))
        best = tmp.sort_values(["date", "cloud"]).drop_duplicates("date").index
        df["use"] = df.index.isin(best)
    return df


def aggregate(sel: pd.DataFrame, step: str, red: str) -> pd.DataFrame:
    d = sel[["date", "value", "valid"]].dropna(subset=["value"]).sort_values("date")
    if d.empty:
        return pd.DataFrame(columns=["date", "value", "valid", "n_obs"])
    if step == "Per acquisition":
        out = d.copy()
        out["n_obs"] = 1
        return out.reset_index(drop=True)
    r = d.set_index("date").resample(FREQ[step], label="left", closed="left")
    out = r.agg({"value": red, "valid": "mean"})
    out["n_obs"] = r["value"].count()
    return out[out["n_obs"] > 0].reset_index()


def smooth(agg: pd.DataFrame, step: str, mode: str) -> pd.DataFrame:
    out = agg.copy()
    out["smooth"] = np.nan
    if mode == "None" or len(out) < 3:
        return out
    if mode.startswith("Rolling"):
        w = 3 if "(3" in mode else 5
        out["smooth"] = out["value"].rolling(w, center=True, min_periods=1).mean()
    elif mode.startswith("Linear gap fill") and step in FREQ:
        full = pd.date_range(out["date"].min(), out["date"].max(), freq=FREQ[step])
        out = out.set_index("date").reindex(full)
        out["smooth"] = out["value"].interpolate("time")
        out.index.name = "date"
        out = out.reset_index()
    return out


# =============================================================================
# 5. SPATIAL PLOT
# =============================================================================
def _nice_len(m):
    c = [v for v in [50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000, 20000, 25000, 50000,
                     100000, 200000, 500000] if v <= m]
    return c[-1] if c else m


def build_cmap(o: dict):
    if o["cmap"] == CUSTOM_CMAP:
        cm = LinearSegmentedColormap.from_list("custom", o["grad_colors"], N=256)
    else:
        cm = matplotlib.colormaps[o["cmap"]]
    if o["reverse"]:
        cm = cm.reversed()
    cm = copy.copy(cm)
    if o["bins_on"]:
        cm = ListedColormap(cm(np.linspace(0, 1, o["bins"])))
    cm.set_bad((0, 0, 0, 0) if o["nan_color"] == "transparent" else o["nan_color"])
    return cm


def color_limits(arr, o):
    vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        return 0.0, 1.0
    m = o["range_mode"]
    if m.startswith("Auto (2"):
        vmin, vmax = np.percentile(vals, [2, 98])
    elif m.startswith("Auto (min"):
        vmin, vmax = vals.min(), vals.max()
    elif m.startswith("Index default"):
        vmin, vmax = o["default_rng"]
    else:
        vmin, vmax = o["vmin"], o["vmax"]
    if vmin >= vmax:
        vmax = vmin + 1e-6
    return float(vmin), float(vmax)


def _draw_geom(ax, geom, **kw):
    polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
    for p in polys:
        if p.geom_type != "Polygon":
            continue
        ax.plot(*p.exterior.xy, **kw)
        for ring in p.interiors:
            ax.plot(*ring.xy, **kw)


def make_map_figure(arr, bounds, geom, o, default_title):
    left, bottom, right, top = bounds
    lat0 = (bottom + top) / 2
    fig, ax = plt.subplots(figsize=(o["fig_w"], o["fig_h"]))
    if not np.isfinite(arr).any():
        ax.text(0.5, 0.5, "No valid pixels for this selection", ha="center", va="center")
        ax.set_axis_off()
        return fig
    cm = build_cmap(o)
    vmin, vmax = color_limits(arr, o)
    if o["bins_on"]:
        norm = BoundaryNorm(np.linspace(vmin, vmax, o["bins"] + 1), cm.N, clip=True)
    else:
        norm = Normalize(vmin, vmax)
    im = ax.imshow(arr, extent=(left, right, bottom, top), cmap=cm, norm=norm,
                   interpolation="nearest", origin="upper")
    if o["show_aoi"] and geom is not None:
        _draw_geom(ax, geom, color=o["aoi_color"], linewidth=o["aoi_lw"])
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_aspect(1 / max(np.cos(np.deg2rad(lat0)), 0.05))
    ax.set_title(o["title"] or default_title)
    cb = fig.colorbar(im, ax=ax, orientation=o["cb_orient"], shrink=o["cb_shrink"], pad=0.04, extend=o["cb_extend"])
    cb.set_label(o["cb_label"])
    ticks = np.linspace(vmin, vmax, o["cb_ticks"])
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{t:.{o['cb_dec']}f}" for t in ticks])
    if o["show_axes"]:
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.tick_params(labelsize=8)
        if o["grid"]:
            ax.grid(True, alpha=0.3, linewidth=0.5)
    else:
        ax.set_axis_off()
    if o["scalebar"]:
        width_m = (right - left) * 111320 * np.cos(np.deg2rad(lat0))
        L = _nice_len(width_m / 4)
        ldeg = L / (111320 * np.cos(np.deg2rad(lat0)))
        x0, y0 = left + 0.05 * (right - left), bottom + 0.05 * (top - bottom)
        ax.plot([x0, x0 + ldeg], [y0, y0], color="black", linewidth=3, solid_capstyle="butt")
        ax.text(x0 + ldeg / 2, y0 + 0.015 * (top - bottom), f"{L / 1000:g} km" if L >= 1000 else f"{L:g} m",
                ha="center", va="bottom", fontsize=8)
    if o["north"]:
        ax.annotate("N", xy=(0.94, 0.93), xytext=(0.94, 0.80), xycoords="axes fraction", ha="center",
                    fontsize=11, fontweight="bold",
                    arrowprops=dict(facecolor="black", width=3, headwidth=9, headlength=10))
    fig.tight_layout()
    return fig


def raster_to_tif_bytes(arr, transform):
    import rasterio
    h, w = arr.shape
    with rasterio.MemoryFile() as mf:
        with mf.open(driver="GTiff", height=h, width=w, count=1, dtype="float32", crs="EPSG:4326",
                     transform=transform, nodata=np.nan, compress="deflate") as dst:
            dst.write(arr.astype("float32"), 1)
        return mf.read()


def fig_bytes(fig, fmt, dpi, transparent):
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight", transparent=transparent)
    return buf.getvalue()


# =============================================================================
# 6. STREAMLIT HELPERS
# =============================================================================
@st.cache_resource(show_spinner="Connecting to Earth Engine...")
def init_ee(project: str):
    import ee
    if project:
        ee.Initialize(project=project)
    else:
        ee.Initialize()
    return True


@st.cache_data(show_spinner=False)
def list_layers(data: bytes, name: str):
    if not name.lower().endswith(".gpkg"):
        return []
    try:
        import pyogrio
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "in.gpkg")
            with open(p, "wb") as f:
                f.write(data)
            return [str(x[0]) for x in pyogrio.list_layers(p)]
    except Exception:
        return []


@st.cache_data(show_spinner="Reading file...")
def read_vector(data: bytes, name: str, layer):
    import geopandas as gpd
    suffix = name.lower().rsplit(".", 1)[-1]
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "in." + suffix)
        with open(p, "wb") as f:
            f.write(data)
        path = p
        if suffix == "zip":
            with zipfile.ZipFile(p) as z:
                z.extractall(td)
            found = [os.path.join(r, f) for r, _, fs in os.walk(td) for f in fs
                     if f.lower().endswith((".shp", ".gpkg", ".geojson"))]
            if not found:
                raise ValueError("No .shp / .gpkg / .geojson found inside the zip.")
            path = found[0]
        return gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)


def prepare_geometry(gdf, choice, label_col):
    """Return shapely geometry in EPSG:4326 (valid, 2D, simplified if huge) and a list of notes."""
    import shapely
    notes = []
    if choice.startswith("All features"):
        geom = shapely.union_all(list(gdf.geometry))
    else:
        geom = gdf.geometry.iloc[int(choice.split(":")[0])]
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    if geom.geom_type == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
        geom = shapely.union_all(polys)
    try:
        geom = shapely.force_2d(geom)
    except Exception:
        pass
    n = shapely.get_num_coordinates(geom)
    if n > 8000:
        geom = geom.simplify(0.0001, preserve_topology=True)
        notes.append(f"Geometry had {n:,} vertices - simplified (~10 m tolerance) to keep Earth Engine happy.")
    return geom, notes


def to_ee_geom(geom):
    import ee
    import shapely
    return ee.Geometry(json.loads(shapely.to_geojson(geom)), None, False)


def area_ha(geom):
    import geopandas as gpd
    return float(gpd.GeoSeries([geom], crs=4326).to_crs(6933).area.iloc[0] / 1e4)


def finalize_spec(name, expr, cat, rng, sensor):
    """Validate formula for this sensor. Returns spec dict or None (shows the error)."""
    try:
        _, bands = parse_formula(expr)
    except ValueError as e:
        st.error(str(e))
        return None
    missing = [b for b in bands if b not in available_bands(sensor)]
    if missing:
        st.error(f"{sensor} doesn't have band(s): {', '.join(missing)}. Pick another sensor or formula.")
        return None
    st.caption(f"✅ Bands used: {', '.join(bands)}")
    return dict(name=name, expr=expr.strip().replace("^", "**"), cat=cat, rng=rng, bands=bands)


def editable_formula(found, sensor):
    uid = found["uid"]
    if found.get("note"):
        st.caption(found["note"])
    name = st.text_input("Index name", found["name"], key=f"nm_{uid}")
    expr = st.text_input("Formula (edit if needed)", found["expr"], key=f"ex_{uid}")
    cat = st.selectbox("Index type (drives masking preset)", CATS, index=CATS.index(found["cat"]), key=f"ct_{uid}")
    return finalize_spec(name, expr, cat, (-1.0, 1.0), sensor)


def index_ui(sensor):
    src = st.selectbox("Index source", INDEX_SOURCES, key="idx_source")
    st.caption("Bands you can type: " + ", ".join(available_bands(sensor)))
    found = st.session_state.get("found")
    if found and found.get("src") != src:
        found = None

    if src == INDEX_SOURCES[0]:
        name = st.selectbox("Index", list(BUILTIN), key="builtin_name")
        expr, cat, rng = BUILTIN[name]
        st.code(expr, language=None)
        return finalize_spec(name.split(" (")[0], expr, cat, rng, sensor)

    if src == INDEX_SOURCES[1]:
        q = st.text_input("Search (short or long name)", "NDRE", key="spy_query")
        try:
            hits = spy_search(q)
        except ImportError:
            st.error("Run:  pip install spyndex")
            return None
        if hits:
            labels = {h[1]: f"{h[1]} - {h[2]} ({h[3]})" for h in hits}
            pick = st.selectbox("Matches", list(labels), format_func=lambda k: labels[k], key="spy_pick")
            if st.button("Use this index", key="spy_use"):
                try:
                    n, e, c = spy_convert(pick)
                    st.session_state["found"] = dict(uid=uuid.uuid4().hex[:8], name=n, expr=e, cat=c,
                                                     src=src, note="From the Spyndex library (no AI used).")
                    st.rerun()
                except ValueError as ex:
                    st.error(str(ex))
        else:
            st.info("No match.")
        return editable_formula(found, sensor) if found else None

    if src == INDEX_SOURCES[2]:
        req = st.text_area("Name or describe the index", placeholder="e.g. NDRE, or 'chlorophyll red-edge index'", key="ai_query")
        c1, c2 = st.columns(2)
        model = c1.text_input("Ollama model", "qwen2.5:3b", key="ai_model",
                              help="Small = no crashes. Others: qwen2.5:1.5b, llama3.2:3b, gemma2:2b, phi3:mini")
        host = c2.text_input("Ollama address", "http://localhost:11434", key="ai_host")
        if st.button("🔎 Find formula", key="ai_go") and req.strip():
            try:
                hits = spy_search(req)
            except ImportError:
                hits = []
            try:
                if hits and hits[0][0] == 0:
                    n, e, c = spy_convert(hits[0][1])
                    note = "Exact match in the Spyndex library - no AI needed."
                else:
                    with st.spinner("Asking the local model (first call can take ~30 s)..."):
                        n, e, c, note = ask_ollama(model, req, available_bands(sensor), host)
                    note = "Suggested by a local AI model - double-check the formula. " + note
                st.session_state["found"] = dict(uid=uuid.uuid4().hex[:8], name=n, expr=e, cat=c, src=src, note=note)
                st.rerun()
            except Exception as ex:
                st.error(str(ex))
        return editable_formula(found, sensor) if found else None

    name = st.text_input("Index name", "MyIndex", key="own_name")
    expr = st.text_input("Formula", "(nir - red) / (nir + red)", key="own_expr")
    cat = st.selectbox("Index type (drives masking preset)", CATS, key="own_cat")
    return finalize_spec(name, expr, cat, (-1.0, 1.0), sensor)


CONFIG_KEYS = [
    "gee_project", "sensor", "start_date", "end_date", "max_cloud", "idx_source", "builtin_name", "spy_query",
    "ai_query", "ai_model", "ai_host", "own_name", "own_expr", "own_cat", "scl_preset", "csp_on", "csp_thr",
    "csp_band", "ls_flags", "zero_nan", "scale_s2", "scale_ls", "spatial_red", "min_valid", "dup_mode",
    "dup_strategy", "t_step", "t_red", "smooth_mode", "line_color", "smooth_color", "template", "ts_title",
    "map_mode", "comp_red", "cmap", "reverse", "grad_n", "bins_on", "bins_n", "range_mode", "vmin", "vmax",
    "cb_label", "cb_orient", "cb_ticks", "cb_dec", "cb_extend", "cb_shrink", "nan_color", "fig_w", "fig_h",
    "dpi", "show_aoi", "aoi_color", "aoi_lw", "north", "scalebar", "show_axes", "grid", "map_title",
    "bg", "out_fmt",
] + [f"grad_c{i}" for i in range(7)]
DATE_KEYS = {"start_date", "end_date"}


def apply_loaded_config(up):
    sig = f"{up.name}-{up.size}"
    if st.session_state.get("_cfg_sig") == sig:
        return
    try:
        cfg = json.loads(up.getvalue().decode("utf-8"))
        for k, v in cfg.items():
            if k in CONFIG_KEYS:
                st.session_state[k] = dt.date.fromisoformat(v) if k in DATE_KEYS else v
        st.session_state["_cfg_sig"] = sig
        st.rerun()
    except Exception as e:
        st.session_state["_cfg_sig"] = sig
        st.sidebar.error(f"Couldn't load settings: {e}")


def dump_config():
    out = {}
    for k in CONFIG_KEYS:
        if k in st.session_state:
            v = st.session_state[k]
            out[k] = v.isoformat() if isinstance(v, (dt.date, dt.datetime)) else v
    return json.dumps(out, indent=2).encode("utf-8")


def map_controls(spec):
    """All spatial-plot options. Returns the options dict."""
    o = {}
    with st.expander("🎨 Map style (changes apply instantly, no re-download)", expanded=True):
        c1, c2, c3 = st.columns(3)
        o["cmap"] = c1.selectbox("Colour ramp", CMAPS + [CUSTOM_CMAP], key="cmap")
        o["reverse"] = c1.checkbox("Reverse ramp", False, key="reverse")
        o["grad_colors"] = []
        if o["cmap"] == CUSTOM_CMAP:
            n = c1.slider("Number of colours", 2, 7, 3, key="grad_n")
            cols = c1.columns(n)
            o["grad_colors"] = [cols[i].color_picker(f"{i + 1}", DEF_GRAD[i], key=f"grad_c{i}") for i in range(n)]
        o["bins_on"] = c1.checkbox("Discrete classes (instead of smooth gradient)", False, key="bins_on")
        o["bins"] = c1.slider("Number of classes", 3, 20, 7, key="bins_n") if o["bins_on"] else 7

        o["range_mode"] = c2.selectbox("Legend min / max", [
            "Auto (2-98 percentile)", "Auto (min-max)", "Index default range", "Manual"], key="range_mode")
        o["default_rng"] = spec["rng"]
        o["vmin"] = c2.number_input("Min (manual)", value=float(spec["rng"][0]), format="%.3f", key="vmin")
        o["vmax"] = c2.number_input("Max (manual)", value=float(spec["rng"][1]), format="%.3f", key="vmax")
        o["nan_color"] = c2.selectbox("No-data colour", ["white", "lightgrey", "black", "transparent"], key="nan_color")
        o["bg"] = c2.selectbox("Figure background", ["white", "transparent"], key="bg")

        o["cb_label"] = c3.text_input("Legend title", spec["name"], key="cb_label")
        o["cb_orient"] = c3.selectbox("Legend orientation", ["vertical", "horizontal"], key="cb_orient")
        o["cb_ticks"] = c3.slider("Legend ticks", 3, 12, 6, key="cb_ticks")
        o["cb_dec"] = c3.slider("Tick decimals", 0, 4, 2, key="cb_dec")
        o["cb_extend"] = c3.selectbox("Legend arrows", ["neither", "both", "min", "max"], key="cb_extend")
        o["cb_shrink"] = c3.slider("Legend size", 0.3, 1.0, 0.8, 0.05, key="cb_shrink")

        d1, d2, d3 = st.columns(3)
        o["title"] = d1.text_input("Map title (blank = auto)", "", key="map_title")
        o["fig_w"] = d1.slider("Width (in)", 4, 16, 8, key="fig_w")
        o["fig_h"] = d1.slider("Height (in)", 4, 14, 6, key="fig_h")
        o["show_aoi"] = d2.checkbox("Draw study-area outline", True, key="show_aoi")
        o["aoi_color"] = d2.color_picker("Outline colour", "#000000", key="aoi_color")
        o["aoi_lw"] = d2.slider("Outline width", 0.5, 5.0, 1.2, 0.1, key="aoi_lw")
        o["show_axes"] = d3.checkbox("Show lon/lat axes", True, key="show_axes")
        o["grid"] = d3.checkbox("Grid", False, key="grid")
        o["north"] = d3.checkbox("North arrow", True, key="north")
        o["scalebar"] = d3.checkbox("Scale bar", True, key="scalebar")
    return o


# =============================================================================
# 7. APP
# =============================================================================
def main():
    st.set_page_config(page_title="GeoSpectra AI", page_icon="🛰️", layout="wide")
    st.title("🛰️ GeoSpectra AI")
    st.caption("Time series + spatial maps of optical indices from Google Earth Engine (Sentinel-2 / Landsat)")

    # ------------------------------------------------------------------ sidebar
    with st.sidebar:
        with st.expander("💾 Save / load settings"):
            up_cfg = st.file_uploader("Load settings (.json)", type=["json"], key="cfg_up")
            if up_cfg is not None:
                apply_loaded_config(up_cfg)
            st.download_button("Download current settings", dump_config(), "geospectra_settings.json",
                               "application/json")

        st.header("1 · Earth Engine")
        project = st.text_input("Cloud project ID", key="gee_project",
                                help="Your Google Cloud project registered for Earth Engine (free for non-commercial use). "
                                     "First time: run `earthengine authenticate` in a terminal.")

        st.header("2 · Study area")
        up = st.file_uploader("Upload .zip (shapefile), .gpkg or .geojson", type=["zip", "gpkg", "geojson", "json"],
                              key="aoi_file")
        geom, ee_ok = None, False
        if up is not None:
            try:
                data = up.getvalue()
                layer = None
                layers = list_layers(data, up.name)
                if len(layers) > 1:
                    layer = st.selectbox("Layer", layers, key="aoi_layer")
                gdf = read_vector(data, up.name, layer)
                gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
                gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)
                if gdf.empty:
                    st.error("The file has no polygon features.")
                else:
                    if gdf.crs is None:
                        st.warning("No CRS in file - assuming EPSG:4326.")
                        gdf = gdf.set_crs(4326)
                    gdf = gdf.to_crs(4326)
                    cols = [c for c in gdf.columns if c != "geometry"]
                    label_col = st.selectbox("Label column", ["(row number)"] + cols, key="aoi_label")
                    opts = ["All features (dissolved)"] + [
                        f"{i}: {'' if label_col == '(row number)' else gdf.iloc[i][label_col]}"
                        for i in range(min(len(gdf), 500))]
                    choice = st.selectbox("Study area", opts, key="aoi_choice")
                    geom, notes = prepare_geometry(gdf, choice, label_col)
                    for n in notes:
                        st.info(n)
                    st.metric("Area", f"{area_ha(geom):,.1f} ha")
                    fig, ax = plt.subplots(figsize=(3, 3))
                    _draw_geom(ax, geom, color="#1a9850")
                    ax.set_aspect("equal")
                    ax.set_axis_off()
                    st.pyplot(fig)
                    plt.close(fig)
            except Exception as e:
                st.error(f"Couldn't read the file: {e}")
                geom = None
        else:
            st.info("Upload a polygon file to begin.")

        try:
            ee_ok = init_ee(project.strip())
        except Exception as e:
            st.error(f"Earth Engine isn't ready: {e}\n\nRun `earthengine authenticate` in a terminal, "
                     "then enter your Cloud project ID above.")

    tab_setup, tab_ts, tab_map, tab_notes = st.tabs(["⚙️ Setup", "📈 Time series", "🗺️ Spatial map", "❓ Notes"])

    # ------------------------------------------------------------------ setup
    with tab_setup:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Imagery")
            sensor = st.selectbox("Sensor", list(SENSORS), key="sensor")
            sd = SENSORS[sensor]
            start = st.date_input("Start date", dt.date.today() - dt.timedelta(days=365), key="start_date")
            end = st.date_input("End date", dt.date.today(), key="end_date")
            max_cloud = st.number_input("Max scene cloud cover (%)", 0, 100, 30, key="max_cloud")
            scale = st.number_input("Analysis scale (m)", 5, 1000, int(sd["scale"]), key=f"scale_{sd['kind']}",
                                    help="Pixel size used for statistics and map download.")
            spatial_red = st.selectbox("Statistic inside the study area", ["mean", "median", "min", "max", "stdDev"],
                                       key="spatial_red")
            min_valid = st.number_input("Drop images with fewer valid pixels than (%)", 0, 100, 10, key="min_valid")
            if isinstance(start, dt.date) and start < sd["since"]:
                st.warning(f"{sensor} data starts around {sd['since'].isoformat()}.")
            if sensor == "Landsat 7":
                st.caption("Landsat 7 after mid-2003 has scan-line gaps (SLC-off); valid % will be lower.")
        with c2:
            st.subheader("Index")
            spec = index_ui(sensor)
        with c3:
            st.subheader("Masking")
            keep, ls_flags = None, []
            csp = {"on": False, "thr": 0.6, "band": "cs_cdf"}
            if sd["kind"] == "s2":
                preset = st.selectbox("SCL mask preset", [AUTO_LABEL] + list(SCL_PRESET_LABELS) + [NONE_LABEL],
                                      key="scl_preset")
                if preset != NONE_LABEL:
                    if preset == AUTO_LABEL:
                        resolved = spec["cat"] if spec else "vegetation"
                    else:
                        resolved = SCL_PRESET_LABELS[preset]
                    keep = st.multiselect("SCL classes to KEEP", list(SCL_NAMES), SCL_PRESETS[resolved],
                                          format_func=lambda k: f"{k} - {SCL_NAMES[k]}",
                                          key=f"scl_keep_{resolved}")
                csp["on"] = st.checkbox("Use Cloud Score+ (recommended)", True, key="csp_on")
                if csp["on"]:
                    csp["band"] = st.selectbox("Cloud Score+ band", ["cs_cdf", "cs"], key="csp_band",
                                               help="cs_cdf is the more robust one for most work.")
                    csp["thr"] = st.slider("Keep pixels with score >=", 0.0, 1.0, 0.6, 0.05, key="csp_thr")
            else:
                default_flags = [f for f in LS_QA_BITS if not (f == "Snow / ice" and spec and spec["cat"] == "snow")]
                ls_flags = st.multiselect("Mask these QA_PIXEL flags", list(LS_QA_BITS), default_flags, key="ls_flags")
            zero_nan = st.checkbox("Treat 0 / fill pixels as no-data (NaN)", True, key="zero_nan")

    start_ok = isinstance(start, dt.date) and isinstance(end, dt.date) and start <= end
    if not start_ok:
        st.sidebar.error("Check your dates (start must be before end).")
    ready = bool(spec) and geom is not None and ee_ok and start_ok

    cfg = None
    gh = ""
    if ready:
        cfg = dict(sensor=sensor, start=start, end=end, max_cloud=max_cloud, scale=scale, expr=spec["expr"],
                   bands=spec["bands"], scl_keep=keep, csp=csp, ls_flags=ls_flags, zero_nan=zero_nan,
                   spatial_red=spatial_red)
        gh = hashlib.md5(geom.wkb).hexdigest()

    # ------------------------------------------------------------------ time series
    with tab_ts:
        if not ready:
            st.info("Finish the Setup tab (study area, Earth Engine, valid formula) to enable this tab.")
        else:
            a1, a2, a3 = st.columns(3)
            dup_mode = a1.selectbox("Several images on one date", ["Pick one per date (auto / manual)",
                                                                   "Mosaic same-date images"], key="dup_mode")
            strategy = a1.selectbox("Auto-pick rule", ["Highest valid pixels", "Lowest scene cloud %", "Keep all"],
                                    key="dup_strategy", help="Used when picking one image per date. You can still override below.")
            step = a2.selectbox("Time step", ["Per acquisition"] + list(FREQ), key="t_step")
            t_red = a2.selectbox("Combine values within a step by", ["mean", "median", "min", "max"], key="t_red")
            smooth_mode = a3.selectbox("Smoothing / gap fill", SMOOTHERS, key="smooth_mode")
            template = a3.selectbox("Plot theme", ["plotly_white", "plotly", "ggplot2", "seaborn", "simple_white",
                                                   "plotly_dark"], key="template")
            b1, b2, b3 = st.columns(3)
            line_color = b1.color_picker("Line colour", "#1a9850", key="line_color")
            smooth_color = b2.color_picker("Smoothed line colour", "#d73027", key="smooth_color")
            ts_title = b3.text_input("Plot title (blank = auto)", "", key="ts_title")

            sig = hashlib.md5((json.dumps(cfg, default=str, sort_keys=True) + gh + dup_mode).encode()).hexdigest()
            if st.button("🚀 Fetch time series from Earth Engine", type="primary"):
                prog = st.progress(0.0, text="Starting...")
                try:
                    df = fetch_timeseries(cfg, to_ee_geom(geom), dup_mode.startswith("Mosaic"), prog)
                    st.session_state["ts_raw"] = {"df": df, "sig": sig, "mosaic": dup_mode.startswith("Mosaic"),
                                                  "cfg": cfg, "spec": spec}
                    st.session_state["ts_ver"] = st.session_state.get("ts_ver", 0) + 1
                except Exception as e:
                    st.error(f"Earth Engine error: {e}\n\nTips: increase the analysis scale, shorten the date range, "
                             "or use a smaller study area.")
                prog.empty()

            res = st.session_state.get("ts_raw")
            if res is not None:
                if res["sig"] != sig:
                    st.warning("Setup changed since the last fetch - press the button again to refresh.")
                raw = res["df"]
                if raw.empty:
                    st.warning("No images found. Try a wider date range or a higher cloud limit.")
                else:
                    if res["mosaic"]:
                        df = raw.assign(dup=False, use=True)
                    else:
                        df = mark_use(raw, strategy)
                        dups = df[df["dup"]]
                        if not dups.empty:
                            with st.expander(f"🔀 {dups['date'].nunique()} dates have more than one image - review / override",
                                             expanded=False):
                                view = dups[["use", "date", "tile", "sat", "cloud", "valid", "value", "id"]].copy()
                                view["date"] = view["date"].dt.date
                                edited = st.data_editor(
                                    view, hide_index=True, key=f"dups_{strategy}_{st.session_state.get('ts_ver', 0)}",
                                    disabled=["date", "tile", "sat", "cloud", "valid", "value", "id"],
                                    column_config={
                                        "use": st.column_config.CheckboxColumn("Use"),
                                        "cloud": st.column_config.NumberColumn("Scene cloud %", format="%.1f"),
                                        "valid": st.column_config.NumberColumn("Valid px %", format="%.1f"),
                                        "value": st.column_config.NumberColumn(res["spec"]["name"], format="%.4f")})
                                df.loc[edited.index, "use"] = edited["use"].values
                    sel = df[df["use"] & df["value"].notna() & (df["valid"] >= min_valid)]
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Images / dates found", len(raw))
                    m2.metric("Used after filters", len(sel))
                    m3.metric("Dates with duplicates", int(df.loc[df["dup"], "date"].nunique()) if not res["mosaic"] else 0)
                    agg = smooth(aggregate(sel, step, t_red), step, smooth_mode)
                    if agg.empty:
                        st.warning("Nothing left after filtering - lower the valid-pixel threshold.")
                    else:
                        import plotly.graph_objects as go
                        nm = res["spec"]["name"]
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=agg["date"], y=agg["value"], mode="lines+markers", name="observed",
                            line=dict(color=line_color, width=2), marker=dict(size=7),
                            customdata=np.c_[agg["valid"].fillna(0), agg["n_obs"].fillna(0)],
                            hovertemplate="%{x|%Y-%m-%d}<br>" + nm + ": %{y:.4f}<br>valid px: %{customdata[0]:.0f}%"
                                          "<br>n: %{customdata[1]:.0f}<extra></extra>"))
                        if agg["smooth"].notna().any():
                            fig.add_trace(go.Scatter(x=agg["date"], y=agg["smooth"], mode="lines", name="smoothed",
                                                     line=dict(color=smooth_color, width=3)))
                        fig.update_layout(template=template, xaxis_title="Date", yaxis_title=nm,
                                          title=ts_title or f"{nm} - {step.lower()} {t_red} ({res['cfg']['sensor']})",
                                          height=480)
                        st.plotly_chart(fig)
                        st.caption("Tip: use the camera icon on the plot to save a PNG.")
                        with st.expander("Table"):
                            st.dataframe(agg)
                        d1, d2 = st.columns(2)
                        d1.download_button("⬇️ Download plotted series (CSV)", agg.to_csv(index=False).encode(),
                                           f"{nm}_timeseries.csv", "text/csv")
                        d2.download_button("⬇️ Download all per-image values (CSV)",
                                           df.drop(columns=["dup"], errors="ignore").to_csv(index=False).encode(),
                                           f"{nm}_per_image.csv", "text/csv")

    # ------------------------------------------------------------------ spatial map
    with tab_map:
        if not ready:
            st.info("Finish the Setup tab to enable this tab.")
        else:
            res = st.session_state.get("ts_raw")
            raw = res["df"] if res is not None and not res["df"].empty else None
            mode_label = st.selectbox("Map source", ["Single image (from time-series table)", "Daily mosaic (pick a date)",
                                                      "Composite over a period"], key="map_mode")
            mode, a, b, sel_id, comp_red = None, None, None, None, "median"
            if mode_label.startswith("Single"):
                mode = "image"
                if raw is None or res["mosaic"]:
                    st.info("Fetch a 'Pick one per date' time series first - its images appear here.")
                else:
                    r_ = raw.dropna(subset=["value"]).copy()
                    labels = {i: f"{r.date.date()} · {r.tile} · cloud {r.cloud:.0f}% · valid {r.valid:.0f}%"
                              for i, r in r_.iterrows()}
                    pick = st.selectbox("Image", list(labels), format_func=lambda i: labels[i], key="map_img")
                    a, sel_id = r_.loc[pick, "date"].date(), r_.loc[pick, "id"]
            elif mode_label.startswith("Daily"):
                mode = "mosaic"
                if raw is not None:
                    ds = sorted(raw.dropna(subset=["value"])["date"].dt.date.unique())
                    a = st.selectbox("Date", ds, key="map_date_sel") if ds else None
                else:
                    a = st.date_input("Date", end, key="map_date")
            else:
                mode = "composite"
                m1, m2, m3 = st.columns(3)
                a = m1.date_input("From", start, key="map_a")
                b = m2.date_input("To", end, key="map_b")
                comp_red = m3.selectbox("Combine images by", ["median", "mean", "max", "min"], key="comp_red")
            map_scale = st.number_input("Download scale (m)", 5, 1000, int(scale), key="map_scale",
                                        help="Large areas are automatically coarsened to stay under the Earth Engine download limit.")
            can_fetch = a is not None and (mode != "composite" or (b is not None and a <= b)) and (mode != "image" or sel_id is not None)
            if st.button("🛰️ Fetch raster", type="primary", disabled=not can_fetch):
                with st.spinner("Downloading raster from Earth Engine..."):
                    try:
                        out = fetch_raster(cfg, to_ee_geom(geom), geom, mode, a, b, comp_red, sel_id, map_scale)
                        out["spec"] = spec
                        st.session_state["raster"] = out
                        if out["scale"] != float(map_scale):
                            st.info(f"Area is large - used {out['scale']:.0f} m pixels to fit the download limit.")
                    except Exception as e:
                        st.error(f"Couldn't get the raster: {e}\n\nTry a coarser scale, a smaller area, or another date.")

            rs = st.session_state.get("raster")
            if rs is not None:
                sp = rs["spec"]
                o = map_controls(sp)
                arr = rs["arr"]
                if st.checkbox("Treat exact 0 values as no-data", False, key="zero_raster"):
                    arr = np.where(arr == 0, np.nan, arr)
                fig = make_map_figure(arr, rs["bounds"], geom, o, f"{sp['name']} - {rs['label']}")
                st.pyplot(fig)
                vals = arr[np.isfinite(arr)]
                if vals.size:
                    s1, s2, s3, s4 = st.columns(4)
                    s1.metric("Valid pixels", f"{100 * vals.size / arr.size:.0f}%")
                    s2.metric("Min", f"{vals.min():.3f}")
                    s3.metric("Mean", f"{vals.mean():.3f}")
                    s4.metric("Max", f"{vals.max():.3f}")
                e1, e2, e3 = st.columns(3)
                fmt = e1.selectbox("Image format", ["png", "pdf", "svg"], key="out_fmt")
                dpi = e2.slider("DPI", 72, 600, 300, key="dpi")
                e1.download_button(f"⬇️ Download map ({fmt})", fig_bytes(fig, fmt, dpi, o["bg"] == "transparent"),
                                   f"{sp['name']}_map.{fmt}", f"image/{'svg+xml' if fmt == 'svg' else fmt}"
                                   if fmt != "pdf" else "application/pdf")
                e3.download_button("⬇️ Download GeoTIFF", raster_to_tif_bytes(arr, rs["transform"]),
                                   f"{sp['name']}_raster.tif", "image/tiff")
                plt.close(fig)

    # ------------------------------------------------------------------ notes
    with tab_notes:
        st.markdown("""
**How the numbers are made**
1. Images are filtered by area, dates and scene cloud % (default 30).
2. Masks: Sentinel-2 uses the **SCL** classes you keep (preset follows the index type) and optional **Cloud Score+**;
   Landsat uses the **QA_PIXEL** flags. Raw 0 / fill pixels become no-data.
3. Reflectance is scaled (S2 ×0.0001; Landsat ×0.0000275 − 0.2) and the index is computed from your formula.
4. For every image the study-area statistic (mean / median / ...) and the **valid-pixel %** are stored.
5. Same-date images: pick one (auto rule or manual) or mosaic them.
6. Values are aggregated per acquisition / week / month / quarter / year, optionally smoothed.

**Formulas** use these band names: `aerosol blue green red re1 re2 re3 nir nir2 swir1 swir2`
(`re*` / `nir2` are Sentinel-2 only). Functions: `sqrt abs exp log min max pow`.

**AI formula finder** only looks up a formula (Spyndex library first, then a small local model via Ollama).
It never runs code: the formula is parsed by a strict whitelist and shown to you to edit before use.

**Limits** - Earth Engine caps downloads at ~50 MB (the app coarsens the scale automatically);
Sentinel-2 SR coverage is global from late 2018 (Europe/parts of the world from Mar 2017).
""")


if __name__ == "__main__":
    main()
