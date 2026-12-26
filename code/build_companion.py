"""Build the static viewer from the primary HFF maps and check the displayed results."""

import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr

import download_and_analyze as study

TABLES = study.ROOT / "paper" / "tables"
OFFSETS = [(0, 0), (0, -3), (3, 0), (0, 3), (-3, 0)]


def table(name):
    with (TABLES / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def settings(rows):
    return {(float(row["dx_arcsec"]), float(row["dy_arcsec"]), row.get("cluster")): row
            for row in rows if row["window_arcsec"] == "150"}


def tiles(a):
    n = len(a) // 5
    return a.reshape(n, 5, n, 5).mean(axis=(1, 3))


def encode(field):
    scale = float(np.max(np.abs(field))) or 1.0
    values = np.rint(field / scale * 32767).astype("<i2")
    return [scale, base64.b64encode(values.tobytes()).decode("ascii")]


def surfaces(r, name, team, pairs):
    scores, frames = [], []
    for dx, dy in OFFSETS:
        for i in (range(1, 6) if dx or dy else [0]):
            x, y = 25 + i * dx // 3, 25 + i * dy // 3
            patch = r[y:y+250, x:x+250]
            diff = np.abs(patch - patch[::-1, ::-1])
            # The mismatch is centrosymmetric, so the viewer only needs one half.
            frames.append(tiles(diff)[:25])
        published = float(pairs[dx, dy, name][team])
        np.testing.assert_allclose(diff.sum() / (2 * np.abs(patch).sum()), published,
                                   rtol=0, atol=1e-10)
        scores.append(published)
    return dict(scores=scores, frames=encode(np.asarray(frames)))


def build(data_dir):
    config = yaml.safe_load(study.CONFIG.read_text())
    grid = config["grid"]
    if (grid["side_arcsec"], grid["step_arcsec"], grid["sigma_arcsec"],
            grid["centering_window_arcsec"], grid["shift_arcsec"]) != (180, .6, 12, 150, 3):
        raise ValueError("Companion requires the v2.0.0 sky grid and window settings")
    sigma = grid["sigma_arcsec"] / grid["step_arcsec"]
    weights = study.edge_weights(300, sigma)
    rows = {(r["cluster"], r["team"]): r for r in study.manifest(config)
            if r["role"] == "primary"}
    paths = {key: study.obtain(data_dir, row, False) for key, row in rows.items()}
    pairs = settings(table("pairs"))
    summary = settings(table("sensitivity"))
    boundary = {(r["cluster"], r["team"]): r for r in table("boundaries")
                if r["role"] == "primary"}
    clusters = []
    for name, label in study.CLUSTERS.items():
        sky = study.sky_grid(study.fits.getheader(paths[name, "diego"]), grid)
        cluster = dict(name=label)
        fields = []
        for team in ("cats", "diego"):
            image, header = study.load_fits_convergence(paths[name, team])
            field = study.sample_sky(image, header, sky)
            fields.append(field)
            r = study.residual(field, sigma)
            check = study.boundary_check(field, r, sigma)
            dx = float(boundary[name, team]["dx"])
            np.testing.assert_allclose(check["dx"], dx, atol=1e-6, rtol=0)
            item = surfaces(r, name, team, pairs)
            item.update(version=rows[name, team]["version"], dx=dx,
                        field=encode(tiles(field)), smooth=encode(tiles(field-r)),
                        residual=encode(tiles(r)), edge=encode(tiles(field * weights)))
            cluster[team] = item
        cluster["difference"] = encode(tiles(np.abs(fields[0] - fields[1])))
        clusters.append(cluster)
    rho = []
    for j, (x, y) in enumerate(OFFSETS):
        scores = [[c[t]["scores"][j] for c in clusters] for t in ("cats", "diego")]
        value = float(summary[x, y, None]["rho"])
        np.testing.assert_allclose(spearmanr(*scores).statistic, value, atol=1e-12)
        rho.append(value)
    return dict(clusters=clusters, offsets=OFFSETS, rho=rho, weights=weights.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=study.ROOT / "data")
    parser.add_argument("--output", type=Path, default=study.ROOT / "docs" / "fields.js")
    args = parser.parse_args()
    payload = json.dumps(build(args.data_dir), separators=(",", ":"), allow_nan=False)
    args.output.write_text("window.DSMT = " + payload + ";\n", encoding="utf-8")
    print("Verified 60 scores, five correlations and 12 boundary moments.")
    print("Wrote", args.output, args.output.stat().st_size, "bytes")
