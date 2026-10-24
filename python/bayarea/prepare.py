"""Turn the raw Bay Area downloads into one grid file for the slime experiment.

    .venv/Scripts/python python/bayarea/prepare.py [--km-per-px 0.4] [--hubs 30]

Writes data/bayarea/prepared.json:
  grid      size, km per pixel and the projection (equirectangular around the map centre)
  land      base64 uint8 mask, 1 = land (cartographic tract polygons, clipped to the shoreline)
  tracts    every Bay Area tract as [x, y, population] in grid pixels (population-weighted centres)
  hubs      population-weighted k-means clusters of the tracts: the slime's food sources
  rail      base64 uint8 mask of the selected passenger rail lines, 1 px wide
  lines     the same lines as polylines in grid pixels, per system, for drawing
  stations  stops on those lines
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
import random
import zipfile
from pathlib import Path

import shapefile
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "bayarea" / "raw"
OUT = REPO / "data" / "bayarea" / "prepared.json"

BAY_COUNTIES = {"001", "013", "041", "055", "075", "081", "085", "095", "097"}
# Map window: San Jose to Santa Rosa, the coast to the Delta's edge.
SOUTH, NORTH, WEST, EAST = 37.15, 38.45, -122.85, -121.55
LAT0 = (SOUTH + NORTH) / 2
KM_PER_DEG_LAT = 110.57
KM_PER_DEG_LON = 111.32 * math.cos(math.radians(LAT0))


# Places where something crosses the water today (approximate endpoints, lat/lon). The slime may
# cross only here, so it gets the same water crossings the real network has.
CROSSINGS = {
    "Golden Gate Bridge": [(37.8060, -122.4770), (37.8340, -122.4790)],
    "Bay Bridge / Transbay Tube": [(37.7880, -122.3900), (37.8110, -122.3620), (37.8240, -122.3040)],
    "San Mateo Bridge": [(37.5740, -122.2850), (37.5810, -122.2560), (37.6220, -122.1450)],
    "Dumbarton Bridge": [(37.4880, -122.1300), (37.5100, -122.0900)],
    "Richmond-San Rafael Bridge": [(37.9430, -122.4830), (37.9330, -122.3930)],
    "Carquinez Bridge": [(38.0520, -122.2250), (38.0680, -122.2290)],
    "Benicia-Martinez Bridge": [(38.0200, -122.1200), (38.0460, -122.1240)],
}


def system_of(tags: dict) -> str | None:
    """Which regional passenger system a route belongs to, or None to leave it out."""
    net = tags.get("network")
    name = tags.get("name") or ""
    if net in ("BART", "Caltrain", "VTA", "SMART", "ACE"):
        return net
    if net == "Muni" and tags.get("route") == "light_rail":
        return "Muni Metro"
    if net == "Amtrak" and "Capitol Corridor" in name:
        return "Capitol Corridor"
    return None


class Grid:
    def __init__(self, km_per_px: float):
        self.km = km_per_px
        self.w = math.ceil((EAST - WEST) * KM_PER_DEG_LON / km_per_px)
        self.h = math.ceil((NORTH - SOUTH) * KM_PER_DEG_LAT / km_per_px)

    def xy(self, lat: float, lon: float) -> tuple[float, float]:
        return (lon - WEST) * KM_PER_DEG_LON / self.km, (NORTH - lat) * KM_PER_DEG_LAT / self.km

    def inside(self, x: float, y: float) -> bool:
        return 0 <= x < self.w and 0 <= y < self.h


def b64(mask: bytes) -> str:
    return base64.b64encode(mask).decode()


def land_mask(g: Grid, supersample: int = 4) -> bytearray:
    """Rasterise every California tract polygon in the window, at 4x, then keep a cell if any of it is land."""
    S = supersample
    img = Image.new("L", (g.w * S, g.h * S), 0)
    draw = ImageDraw.Draw(img)
    with zipfile.ZipFile(RAW / "cb_2020_06_tract_500k.zip") as z:
        names = {Path(n).suffix: n for n in z.namelist()}
        sf = shapefile.Reader(
            shp=io.BytesIO(z.read(names[".shp"])), shx=io.BytesIO(z.read(names[".shx"])), dbf=io.BytesIO(z.read(names[".dbf"]))
        )
        for shape in sf.iterShapes():
            if not shape.points:
                continue
            bx0, by0, bx1, by1 = shape.bbox  # lon/lat
            if bx1 < WEST or bx0 > EAST or by1 < SOUTH or by0 > NORTH:
                continue
            parts = list(shape.parts) + [len(shape.points)]
            for a, b in zip(parts[:-1], parts[1:]):
                ring = [g.xy(lat, lon) for lon, lat in shape.points[a:b]]
                draw.polygon([(x * S, y * S) for x, y in ring], fill=255)
    # Holes in tract polygons are rare in this data; fill-only is fine for a land mask.
    small = img.reduce(S)  # mean over SxS blocks
    return bytearray(1 if v > 0 else 0 for v in small.getdata())


def kmeans(points: list[tuple[float, float, float]], k: int, seed: int = 7, iters: int = 60):
    """Population-weighted k-means with k-means++ seeding."""
    rnd = random.Random(seed)
    total = sum(p[2] for p in points)
    centers = [rnd.choices(points, weights=[p[2] for p in points])[0][:2]]
    while len(centers) < k:
        d2 = [p[2] * min((p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 for c in centers) for p in points]
        centers.append(rnd.choices(points, weights=d2)[0][:2])
    assign = [0] * len(points)
    for _ in range(iters):
        for i, p in enumerate(points):
            assign[i] = min(range(k), key=lambda j: (p[0] - centers[j][0]) ** 2 + (p[1] - centers[j][1]) ** 2)
        new = []
        for j in range(k):
            members = [p for p, a in zip(points, assign) if a == j]
            wsum = sum(p[2] for p in members) or 1
            new.append((sum(p[0] * p[2] for p in members) / wsum, sum(p[1] * p[2] for p in members) / wsum))
        if all(abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6 for a, b in zip(new, centers)):
            break
        centers = new
    pops = [0.0] * k
    for p, a in zip(points, assign):
        pops[a] += p[2]
    return [(c[0], c[1], pops[j] / total * total) for j, c in enumerate(centers)]


def nearest_land(g: Grid, land: bytearray, x: float, y: float) -> tuple[int, int]:
    xi, yi = int(x), int(y)
    best = None
    for r in range(0, 40):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if max(abs(dx), abs(dy)) != r:
                    continue
                xx, yy = xi + dx, yi + dy
                if 0 <= xx < g.w and 0 <= yy < g.h and land[yy * g.w + xx]:
                    d = dx * dx + dy * dy
                    if best is None or d < best[0]:
                        best = (d, xx, yy)
        if best:
            return best[1], best[2]
    return xi, yi


def rail(g: Grid):
    data = json.loads((RAW / "rail_routes.json").read_text(encoding="utf-8"))
    img = Image.new("L", (g.w, g.h), 0)
    draw = ImageDraw.Draw(img)
    lines: dict[str, list[list[list[float]]]] = {}
    stations: dict[tuple[str, str], tuple[float, float, str]] = {}
    seen_ways: set[int] = set()
    for rel in data["elements"]:
        if rel.get("type") != "relation":
            continue
        system = system_of(rel.get("tags", {}))
        if not system:
            continue
        for m in rel.get("members", []):
            if m["type"] == "way" and m.get("geometry") and m.get("role", "") in ("", "forward", "backward"):
                if m["ref"] in seen_ways:
                    continue
                seen_ways.add(m["ref"])
                pts = [g.xy(p["lat"], p["lon"]) for p in m["geometry"] if p]
                if len(pts) < 2:
                    continue
                draw.line(pts, fill=255, width=1)
                lines.setdefault(system, []).append([[round(x, 2), round(y, 2)] for x, y in pts])
            elif m["type"] == "node" and m.get("role", "").startswith("stop") and "lat" in m:
                x, y = g.xy(m["lat"], m["lon"])
                stations[(system, str(m["ref"]))] = (x, y, system)
    mask = bytearray(1 if v else 0 for v in img.getdata())
    st = [{"x": round(x, 2), "y": round(y, 2), "system": s} for (x, y, s) in stations.values() if g.inside(x, y)]
    return mask, lines, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--km-per-px", type=float, default=0.4)
    ap.add_argument("--hubs", type=int, default=30)
    args = ap.parse_args()
    g = Grid(args.km_per_px)
    print(f"grid {g.w} x {g.h} px at {g.km} km/px")

    land = land_mask(g)
    print(f"land: {sum(land) / len(land):.0%} of the window")
    crossings = Image.new("L", (g.w, g.h), 0)
    cdraw = ImageDraw.Draw(crossings)
    crossing_lines = {}
    for name, pts in CROSSINGS.items():
        xy = [g.xy(lat, lon) for lat, lon in pts]
        cdraw.line(xy, fill=255, width=3)
        crossing_lines[name] = [[round(x, 2), round(y, 2)] for x, y in xy]
    added = 0
    for i, v in enumerate(crossings.getdata()):
        if v and not land[i]:
            land[i] = 1
            added += 1
    print(f"crossings: {added} water px opened at {len(CROSSINGS)} bridges and tunnels")

    tracts = []
    with open(RAW / "CenPop2020_Mean_TR06.txt", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["COUNTYFP"] not in BAY_COUNTIES:
                continue
            x, y = g.xy(float(r["LATITUDE"]), float(r["LONGITUDE"]))
            pop = int(r["POPULATION"])
            if g.inside(x, y) and pop > 0:
                tracts.append((x, y, float(pop)))
    in_window = sum(t[2] for t in tracts)
    print(f"tracts in window: {len(tracts)}, {in_window / 1e6:.2f} M people")

    hubs = []
    for x, y, pop in sorted(kmeans(tracts, args.hubs), key=lambda h: -h[2]):
        lx, ly = nearest_land(g, land, x, y)
        hubs.append({"x": lx + 0.5, "y": ly + 0.5, "pop": round(pop)})

    rail_mask, lines, stations = rail(g)
    print(f"rail: {sum(rail_mask)} px of track, {len(stations)} stops, systems {sorted(lines)}")

    OUT.write_text(json.dumps({
        "grid": {"width": g.w, "height": g.h, "kmPerPx": g.km, "bounds": {"south": SOUTH, "north": NORTH, "west": WEST, "east": EAST}, "lat0": LAT0},
        "land": b64(bytes(land)),
        "tracts": [[round(x, 2), round(y, 2), int(p)] for x, y, p in tracts],
        "hubs": hubs,
        "rail": b64(bytes(rail_mask)),
        "lines": lines,
        "crossings": crossing_lines,
        "stations": stations,
        "sources": json.loads((RAW / "SOURCES.json").read_text()),
    }, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")

    # Quick look: land, rail and hubs.
    prev = Image.new("RGB", (g.w, g.h))
    px = prev.load()
    for y in range(g.h):
        for x in range(g.w):
            i = y * g.w + x
            px[x, y] = (230, 70, 40) if rail_mask[i] else ((205, 214, 195) if land[i] else (40, 60, 80))
    d = ImageDraw.Draw(prev)
    for h in hubs:
        r = 1 + 4 * math.sqrt(h["pop"] / hubs[0]["pop"])
        d.ellipse([h["x"] - r, h["y"] - r, h["x"] + r, h["y"] + r], fill=(242, 194, 27))
    prev.resize((g.w * 2, g.h * 2), Image.NEAREST).save(OUT.with_name("preview.png"))


if __name__ == "__main__":
    main()
