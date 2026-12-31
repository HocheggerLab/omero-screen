#!/usr/bin/env python
"""Generate the synthetic timelapse for testing tracking on an OMERO Dataset.

Writes three images (OME-TIFF, TCYX, uint16, channels DAPI + GFP, 0.6 um/px,
24 x 512 x 512) of textured nuclei that random-walk and divide, plus the
ground truth: per-frame label masks (``<name>_gt.npy``, T x Y x X, label =
track id) and a track table (``ground_truth.csv``: image, t, track_id,
parent_track_id, x, y, radius; a daughter's parent_track_id is its mother's
track_id, 0 for founders). Two images divide (``ctrl``), one does not
(``arrest``). Seeded, so every run writes the same pixels.

    uv run python scripts/make_tracking_example.py OUT_DIR

Import the OME-TIFFs into one Dataset, attach a metadata sheet (Sheet1
DAPI 0 / GFP 1; Sheet2 Image_ID, cell_line, condition) and run
``omero-screen --dataset ID --track``. The same data is on Zenodo
(OMERO-Screen demo data, concept record 25010469).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

T, SIZE, PX = 24, 512, 0.6
IMAGES = {  # name -> (n nuclei, division probability per frame)
    "tracking_ctrl_1": (18, 0.012),
    "tracking_ctrl_2": (18, 0.012),
    "tracking_arrest_1": (18, 0.0),
}


@dataclass
class Nucleus:
    """One simulated nucleus: its track, position, size and texture."""

    track_id: int
    parent: int
    x: float
    y: float
    r: float
    r_target: float
    texture_seed: int


def _place(
    rng: np.random.Generator, nuclei: list[Nucleus], r: float
) -> tuple[float, float]:
    for _ in range(1000):
        x, y = rng.uniform(r + 15, SIZE - r - 15, 2)
        if all(np.hypot(x - n.x, y - n.y) > n.r + r + 12 for n in nuclei):
            return x, y
    raise RuntimeError("could not place nucleus")


def _step(rng: np.random.Generator, nuclei: list[Nucleus]) -> None:
    """Random walk with soft repulsion; reflect at the borders."""
    for n in nuclei:
        dx, dy = rng.normal(0, 1.8, 2)
        for m in nuclei:
            if m is n:
                continue
            d = np.hypot(n.x - m.x, n.y - m.y)
            gap = n.r + m.r + 4
            if 0 < d < gap:
                push = (gap - d) / 2
                dx += push * (n.x - m.x) / d
                dy += push * (n.y - m.y) / d
        n.x = float(np.clip(n.x + dx, n.r + 2, SIZE - n.r - 2))
        n.y = float(np.clip(n.y + dy, n.r + 2, SIZE - n.r - 2))
        n.r += 0.25 * (n.r_target - n.r)


def _render(rng: np.random.Generator, nuclei: list[Nucleus]):
    yy, xx = np.mgrid[:SIZE, :SIZE]
    dapi = np.zeros((SIZE, SIZE), np.float32)
    gfp = np.zeros((SIZE, SIZE), np.float32)
    labels = np.zeros((SIZE, SIZE), np.uint16)
    for n in nuclei:
        # slightly elliptical nucleus with a fixed per-track texture
        tex_rng = np.random.default_rng(n.texture_seed)
        ecc = 0.85 + 0.15 * tex_rng.random()
        angle = tex_rng.uniform(0, np.pi)
        ca, sa = np.cos(angle), np.sin(angle)
        u = ((xx - n.x) * ca + (yy - n.y) * sa) / n.r
        v = (-(xx - n.x) * sa + (yy - n.y) * ca) / (n.r * ecc)
        d2 = u**2 + v**2
        inside = d2 <= 1
        labels[inside] = n.track_id
        brightness = 1500 + 800 * tex_rng.random()
        dapi += brightness * np.clip(1.15 - 0.4 * d2, 0, None) * inside
        gfp += 400 * np.exp(-d2 / 6.0)  # diffuse cytoplasm around the nucleus
    texture = ndi.gaussian_filter(rng.normal(0, 1, (SIZE, SIZE)), 1.5)
    dapi *= 1 + 0.25 * texture
    dapi = ndi.gaussian_filter(dapi, 1.2) + 120
    gfp = ndi.gaussian_filter(gfp, 2.0) + 150
    dapi = rng.poisson(np.clip(dapi, 0, None)).astype(np.uint16)
    gfp = rng.poisson(np.clip(gfp, 0, None)).astype(np.uint16)
    return dapi, gfp, labels


def simulate(
    name: str, n0: int, p_div: float, seed: int, out: Path
) -> pd.DataFrame:
    """Simulate one image, write its OME-TIFF and labels; return its tracks."""
    rng = np.random.default_rng(seed)
    nuclei: list[Nucleus] = []
    next_id = 1
    for _ in range(n0):
        r = rng.uniform(10, 13)
        x, y = _place(rng, nuclei, r)
        nuclei.append(
            Nucleus(next_id, 0, x, y, r, r, int(rng.integers(1 << 30)))
        )
        next_id += 1
    stack = np.zeros((T, 2, SIZE, SIZE), np.uint16)
    gt = np.zeros((T, SIZE, SIZE), np.uint16)
    rows = []
    for t in range(T):
        if t > 0:
            for n in list(nuclei):
                if rng.random() < p_div and t < T - 3:
                    a = rng.uniform(0, np.pi)
                    off = n.r * 0.9
                    nuclei.remove(n)
                    for s in (1, -1):
                        r = n.r * 0.75
                        nuclei.append(
                            Nucleus(
                                next_id,
                                n.track_id,
                                n.x + s * off * np.cos(a),
                                n.y + s * off * np.sin(a),
                                r,
                                n.r_target * 0.95,
                                int(rng.integers(1 << 30)),
                            )
                        )
                        next_id += 1
            _step(rng, nuclei)
        dapi, gfp, labels = _render(rng, nuclei)
        stack[t, 0], stack[t, 1], gt[t] = dapi, gfp, labels
        rows += [
            {
                "image": name,
                "t": t,
                "track_id": n.track_id,
                "parent_track_id": n.parent,
                "x": round(n.x, 2),
                "y": round(n.y, 2),
                "radius": round(n.r, 2),
            }
            for n in nuclei
        ]
    tifffile.imwrite(
        out / f"{name}.ome.tif",
        stack,
        ome=True,
        photometric="minisblack",
        metadata={
            "axes": "TCYX",
            "PhysicalSizeX": PX,
            "PhysicalSizeY": PX,
            "PhysicalSizeXUnit": "µm",
            "PhysicalSizeYUnit": "µm",
            "Channel": {"Name": ["DAPI", "GFP"]},
        },
    )
    np.save(out / f"{name}_gt.npy", gt)
    df = pd.DataFrame(rows)
    n_div = int(
        (df.drop_duplicates("track_id").parent_track_id > 0).sum() // 2
    )
    print(
        f"{name}: {df.track_id.nunique()} tracks, {n_div} divisions, "
        f"{df[df.t == 0].shape[0]} -> {df[df.t == T - 1].shape[0]} nuclei"
    )
    return df


def main() -> None:
    """Write all images and the combined ground-truth table to OUT_DIR."""
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    frames = [
        simulate(name, n0, p, seed, out)
        for seed, (name, (n0, p)) in enumerate(IMAGES.items(), start=7)
    ]
    pd.concat(frames).to_csv(out / "ground_truth.csv", index=False)


if __name__ == "__main__":
    main()
