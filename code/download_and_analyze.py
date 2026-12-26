#!/usr/bin/env python3
"""Verify public Frontier Fields kappa maps and reproduce the DSMT methods study."""

import argparse
import csv
import hashlib
import math
import urllib.request
from pathlib import Path

import numpy as np
import yaml
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, map_coordinates

from dsmt_analysis import (compute_asymmetry, compute_dipole_moment, edge_weights,
                           load_fits_convergence, permutation_correlation)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "pilot_study.yaml"
ARCHIVE = "https://archive.stsci.edu/pub/hlsp/frontier"


def manifest(config):
    rows = []
    for item in config["maps"]:
        cluster, team, version = (item[k] for k in ("cluster", "team", "version"))
        name = f"hlsp_frontier_model_{cluster}_{team}_{version}_kappa.fits"
        url = f"{ARCHIVE}/{cluster}/models/{team}/{version}/{name}"
        rows.append(dict(item, filename=name, url=url))
    if len({row["filename"] for row in rows}) != len(rows):
        raise ValueError("Duplicate map in manifest")
    pairs = [(r["cluster"], r["team"]) for r in rows if r["role"] == "primary"]
    expected = {(c, t) for c in ("macs0416", "abell2744", "abell370")
                for t in ("cats", "diego")}
    if set(pairs) != expected or len(pairs) != len(expected):
        raise ValueError("Expected one primary reconstruction per team and cluster")
    return rows


def verify(body, row):
    if len(body) != row["bytes"] or hashlib.sha256(body).hexdigest() != row["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch for {row['filename']}")


def obtain(root, row, download):
    path = root / row["filename"]
    if path.exists():
        with path.open("rb") as source:
            verify(source.read(row["bytes"] + 1), row)
    elif download:
        with urllib.request.urlopen(row["url"], timeout=180) as response:
            body = response.read(row["bytes"] + 1)
        verify(body, row)
        root.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as dest:
            dest.write(body)
    else:
        raise FileNotFoundError(f"{path} missing. Run with --download first.")
    print("Verified", path.name, flush=True)
    return path


def residual(image, sigma):
    return image - gaussian_filter(image, sigma, mode="reflect", truncate=4.0)


def scores(image):
    return dict(asymmetry=compute_asymmetry(image), rms=np.sqrt(np.mean(image**2)))


def native(image, header, sigma):
    step = abs(header["CDELT1"]) * 3600
    size = image.shape[0]
    if image.shape != (size, size) or not np.isclose(abs(header["CDELT2"])*3600, step):
        raise ValueError("The native diagnostic assumes a square CATS grid")
    r = residual(image, sigma)
    magnitude, dx, dy = compute_dipole_moment(r)
    weights = edge_weights(size, sigma)
    rim = int(4*sigma + 0.5)
    interior = np.max(np.abs(weights[rim:-rim]))
    edge = [weights @ image.sum(axis=i) for i in (0, 1)]
    if interior > 1e-9 or not np.allclose([dx, dy], edge, rtol=2e-9, atol=1e-6):
        raise ArithmeticError("Reflected first-moment identity failed")
    return dict(side_px=size, step_arcsec=step, sigma_px=sigma,
                sigma_arcsec=sigma * step, d_pixel_per_n=magnitude / image.size,
                d_arcsec_cubed=magnitude * step**3, max_interior_weight=interior,
                **scores(r))


def pixels(arcsec, step):
    count = round(arcsec / step)
    if count <= 0 or not math.isclose(count * step, arcsec):
        raise ValueError("Angular size must span a positive integer number of pixels")
    return count


def sky_grid(reference, grid):
    step = grid["step_arcsec"]
    n = pixels(grid["side_arcsec"], step)
    target = WCS(naxis=2)
    target.wcs.crpix = [(n+1)/2] * 2
    target.wcs.crval = [reference["CRVAL1"], reference["CRVAL2"]]
    target.wcs.cdelt = [-step/3600, step/3600]
    target.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    y, x = np.indices((n, n))
    return target.all_pix2world(x, y, 0)


def sample_sky(image, header, sky):
    x, y = WCS(header).celestial.all_world2pix(*sky, 0)
    sampled = map_coordinates(image, [y, x], order=1, mode="constant", cval=np.nan)
    if not np.isfinite(sampled).all():
        raise ValueError("Incomplete sky coverage. Refusing to fill missing pixels.")
    return sampled


def windows(r, grid):
    step = grid["step_arcsec"]
    shift = pixels(grid["shift_arcsec"], step)
    for width in grid["windows_arcsec"]:
        n = pixels(width, step)
        margin = len(r) - n
        if margin < 0 or margin % 2:
            raise ValueError("Window must center exactly on the common grid")
        offsets = [(0, 0)]
        if width == grid["centering_window_arcsec"]:
            offsets.extend([(shift, 0), (-shift, 0), (0, shift), (0, -shift)])
        for dx, dy in offsets:
            x0, y0 = margin//2 + dx, margin//2 + dy
            if min(x0, y0) < 0 or max(x0, y0) + n > len(r):
                raise ValueError("Shifted window extends outside filtered field")
            sub = r[y0:y0+n, x0:x0+n]
            yield dict(window_arcsec=width, dx_arcsec=dx*step, dy_arcsec=dy*step,
                       **scores(sub))


def write_table(folder, name, rows):
    with (folder / f"{name}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyze(rows, paths, config, out):
    grid = config["grid"]
    references = {r["cluster"]: fits.getheader(paths[r["filename"]])
                  for r in rows if r["team"] == "diego" and r["role"] == "primary"}
    native_rows, matched, shifted = [], [], []
    for row in rows:
        info = {k: row[k] for k in ("cluster", "team", "version", "role")}
        image, header = load_fits_convergence(paths[row["filename"]])
        if row["team"] == "cats":
            native_rows.append(dict(info, **native(image, header, config["native_sigma_pixels"])))
        if row["role"] == "primary":
            ref = references[row["cluster"]]
            field = sample_sky(image, header, sky_grid(ref, grid))
            r = residual(field, grid["sigma_arcsec"] / grid["step_arcsec"])
            for measurement in windows(r, grid):
                target = shifted if measurement["dx_arcsec"] or measurement["dy_arcsec"] else matched
                target.append(dict(info, center_ra_deg=ref["CRVAL1"],
                                   center_dec_deg=ref["CRVAL2"], **measurement))
        del image

    ranks = []
    for team in ("cats", "diego"):
        for width in grid["windows_arcsec"]:
            subset = {r["cluster"]: r["asymmetry"] for r in matched
                      if r["team"] == team and r["window_arcsec"] == width}
            ordered = ["macs0416", "abell2744", "abell370"]
            rho, p = permutation_correlation([1600, 2000, 3000], [subset[c] for c in ordered])
            ranks.append(dict(team=team, window_arcsec=width, n_clusters=len(subset),
                              rho_legacy_labels=rho, exact_two_sided_p=p))
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("inputs", rows), ("native", native_rows), ("matched", matched),
                       ("shifted", shifted), ("legacy_ranks", ranks)):
        write_table(out, name, data)
        print(f"{name}.csv  {len(data)} rows")
    draw_checks(matched, shifted, grid, out)


def draw_checks(matched, shifted, grid, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True)
    width = grid["centering_window_arcsec"]
    clusters = [("abell2744", "Abell 2744", "#884096", "o"),
                ("abell370", "Abell 370", "#087972", "s"),
                ("macs0416", "MACS J0416", "#215399", "^")]
    for ax, team, title in zip(axes, ("cats", "diego"), ("CATS", "Diego")):
        for cluster, label, color, mark in clusters:
            def select(rows):
                return [r for r in rows if r["team"] == team and r["cluster"] == cluster]
            center = select(matched)
            ax.plot([r["window_arcsec"] for r in center], [r["asymmetry"] for r in center],
                    color=color, marker=mark, ms=7, lw=2, label=label)
            offsets = select(shifted)
            ax.scatter([width] * len(offsets), [r["asymmetry"] for r in offsets],
                       color=color, marker="_", s=165, zorder=3)
        ax.set(title=title, xticks=grid["windows_arcsec"], xlabel="Square width (arcsec)")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.13, y=0.12)
    axes[0].set_ylabel("Rotational asymmetry")
    fig.suptitle("One sky grid per cluster, two lens reconstructions", weight="bold", y=.96)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(.5, .89))
    fig.subplots_adjust(top=.72, left=.09, right=.97, bottom=.23, wspace=.13)
    fig.text(.5, .045, f"Short bars show four {grid['shift_arcsec']}″ shifts of the {width}″ window. "
             "They indicate sensitivity to centering.", ha="center", color="#3b465a")
    fig.savefig(out / "fig_map_checks.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing maps from MAST")
    parser.add_argument("--analyze", action="store_true", help="Measure all verified maps")
    parser.add_argument("--summary", action="store_true", help="Print map manifest")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text())
    rows = manifest(config)
    if args.summary or not (args.download or args.analyze):
        for row in rows:
            print(row["role"], row["url"], row["bytes"])
    if args.download or args.analyze:
        paths = {r["filename"]: obtain(args.data_dir, r, args.download) for r in rows}
        if args.analyze:
            analyze(rows, paths, config, args.output_dir)


if __name__ == "__main__":
    main()
