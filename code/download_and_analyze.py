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
from scipy.stats import spearmanr

from dsmt_analysis import (compute_asymmetry, compute_dipole_moment, edge_weights,
                           load_fits_convergence, permutation_correlation)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "pilot_study.yaml"
CLUSTERS = {
    "abell2744": "Abell 2744", "abell370": "Abell 370", "abells1063": "Abell S1063",
    "macs0416": "MACS J0416", "macs0717": "MACS J0717", "macs1149": "MACS J1149",
}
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
    expected = {(c, t) for c in CLUSTERS for t in ("cats", "diego")}
    if set(pairs) != expected or len(pairs) != len(expected):
        raise ValueError("Expected one primary reconstruction per team and cluster")
    alternates = [(r["cluster"], r["team"], r["version"]) for r in rows
                  if r["role"] != "primary"]
    if (alternates != [("abell2744", "cats", "v4")] or
            any(r["role"] not in {"primary", "alternate"} for r in rows)):
        raise ValueError("Expected the Abell 2744 CATS v4 version check")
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
    check = boundary_check(image, r, sigma)
    magnitude = np.hypot(check["dx"], check["dy"])
    return dict(side_px=size, step_arcsec=step, sigma_px=sigma,
                sigma_arcsec=sigma * step, d_pixel_per_n=magnitude / image.size,
                d_arcsec_cubed=magnitude * step**3, **check, **scores(r))


def boundary_check(image, r, sigma):
    """Check the reflected-filter identity on the entire, unmasked grid."""
    size = len(image)
    rim = int(4*sigma + 0.5)
    if image.shape != (size, size) or not 0 < 2*rim < size:
        raise ValueError("A square grid with nonempty interior is required")
    _, dx, dy = compute_dipole_moment(r)
    weights = edge_weights(size, sigma)
    interior = np.max(np.abs(weights[rim:-rim]))
    edge = [weights @ image.sum(axis=i) for i in (0, 1)]
    error = np.max(np.abs(np.array([dx, dy]) - edge))
    if interior > 1e-9 or error > 1e-6:
        raise ArithmeticError("Reflected first-moment identity failed")
    return dict(dx=dx, dy=dy, max_interior_weight=interior, max_component_error=error)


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


def paired_scores(measurements):
    """Pair by sky setting and cluster, with a single primary map per team."""
    groups = {}
    for r in measurements:
        if r["role"] != "primary":
            continue
        key = (r["window_arcsec"], r["dx_arcsec"], r["dy_arcsec"])
        pair = groups.setdefault(key, {}).setdefault(r["cluster"], {})
        if r["team"] in pair:
            raise ValueError("Repeated primary measurement")
        pair[r["team"]] = r["asymmetry"]

    pairs, summary = [], []
    for (width, dx, dy), objects in sorted(groups.items()):
        if set(objects) != set(CLUSTERS) or any(set(p) != {"cats", "diego"} for p in objects.values()):
            raise ValueError("Unpaired cluster or reconstruction")
        setting = dict(window_arcsec=width, dx_arcsec=dx, dy_arcsec=dy)
        values = []
        for name in CLUSTERS:
            cats, diego = objects[name]["cats"], objects[name]["diego"]
            pairs.append(dict(setting, cluster=name, cats=cats, diego=diego,
                              abs_difference=abs(cats - diego)))
            values.append((cats, diego))
        a, b = np.array(values).T
        omissions = [spearmanr(np.delete(a, i), np.delete(b, i)).statistic
                     for i in range(len(a))]
        summary.append(dict(setting, n_clusters=len(a), rho=spearmanr(a, b).statistic,
                            median_abs_difference=np.median(abs(a - b)),
                            omit_one_min=min(omissions), omit_one_max=max(omissions)))
    return pairs, summary


def analyze(rows, paths, config, out):
    grid = config["grid"]
    references = {r["cluster"]: fits.getheader(paths[r["filename"]])
                  for r in rows if r["team"] == "diego" and r["role"] == "primary"}
    native_rows, edges, measurements = [], [], []
    sigma = grid["sigma_arcsec"] / grid["step_arcsec"]
    for row in rows:
        info = {k: row[k] for k in ("cluster", "team", "version", "role")}
        image, header = load_fits_convergence(paths[row["filename"]])
        if row["team"] == "cats":
            native_rows.append(dict(info, **native(image, header, config["native_sigma_pixels"])))
        ref = references[row["cluster"]]
        field = sample_sky(image, header, sky_grid(ref, grid))
        r = residual(field, sigma)
        edges.append(dict(info, **boundary_check(field, r, sigma)))
        for measurement in windows(r, grid):
            measurements.append(dict(info, center_ra_deg=ref["CRVAL1"],
                                     center_dec_deg=ref["CRVAL2"], **measurement))
        del image

    pairs, summary = paired_scores(measurements)
    ranks = []
    for team in ("cats", "diego"):
        for width in grid["windows_arcsec"]:
            subset = {r["cluster"]: r[team] for r in pairs
                      if r["window_arcsec"] == width and r["dx_arcsec"] == r["dy_arcsec"] == 0}
            ordered = ["macs0416", "abell2744", "abell370"]
            rho, p = permutation_correlation([1600, 2000, 3000], [subset[c] for c in ordered])
            ranks.append(dict(team=team, window_arcsec=width, n_clusters=len(ordered),
                              rho_legacy_labels=rho, exact_two_sided_p=p))
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("inputs", rows), ("native", native_rows), ("boundaries", edges),
                       ("measurements", measurements), ("pairs", pairs), ("sensitivity", summary),
                       ("legacy_ranks", ranks)):
        write_table(out, name, data)
        print(f"{name}.csv  {len(data)} rows")
    draw_checks(pairs, summary, grid, out)


def draw_checks(pairs, summary, grid, out):
    import matplotlib.pyplot as plt

    ink, teal, rust, grey = "#173348", "#00766e", "#aa4b24", "#506777"
    width = grid["centering_window_arcsec"]
    center = [r for r in pairs if r["window_arcsec"] == width and r["dx_arcsec"] == r["dy_arcsec"] == 0]
    center.sort(key=lambda v: v["cats"], reverse=True)
    settings = [r for r in summary if not (r["dx_arcsec"] or r["dy_arcsec"])]
    settings += sorted((r for r in summary if r["dx_arcsec"] or r["dy_arcsec"]),
                       key=lambda r: (not r["dx_arcsec"], -r["dx_arcsec"], -r["dy_arcsec"]))

    def style(ax, title):
        ax.set_title(title, loc="left", color=ink, fontsize=12, pad=16, weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", colors=ink, length=0, pad=7, labelsize=10)
        ax.grid(axis="x", color="#dce4e8", linewidth=.75)
        ax.set_axisbelow(True)
        ax.xaxis.label.set_color(grey)

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.4, 4.55))
    fig.subplots_adjust(left=.128, right=.964, bottom=.17, top=.82, wspace=.56)
    style(a, f"A    Asymmetry at the {width}″ reference window")
    for j, v in enumerate(center):
        a.plot([v["cats"], v["diego"]], [j-.085, j+.085], lw=1.7, color="#9eb1bd")
    for key, name, dy, color, marker in [("cats", "CATS", -.085, teal, "o"),
                                         ("diego", "Diego", .085, rust, "s")]:
        a.scatter([v[key] for v in center], np.arange(len(center))+dy, label=name,
                  color=color, marker=marker, s=48, zorder=3)
    a.set_yticks(range(len(center)), [CLUSTERS[v["cluster"]] for v in center])
    a.set(xlim=(.26, .82), ylim=(len(center)-.17, -.63), xlabel="Rotational asymmetry  A")
    a.legend(frameon=False, ncol=2, loc="lower right", fontsize=9, handletextpad=.3)
    style(b, "B    Rank agreement between teams")
    labels = []
    for j, r in enumerate(settings):
        dx, dy = r["dx_arcsec"], r["dy_arcsec"]
        name = f'{r["window_arcsec"]}″'
        if dx or dy:
            name += f'   {dx or dy:+g}″ {"x" if dx else "y"}'
        labels.append(name)
        b.plot([r["omit_one_min"], r["omit_one_max"]], [j, j],
               color="#b0bfca", lw=4, solid_capstyle="round")
        b.scatter(r["rho"], j, s=47, marker="D" if j<3 else "o", color=ink if j<3 else teal, zorder=3)
        b.text(1.05, j, f'{r["rho"]:.3f}', va="center", color=ink, size=9)
    b.axhline(2.5, color="#dce4e8", lw=1)
    b.set_yticks(range(len(settings)), labels)
    b.set(xlim=(-.17, 1.24), ylim=(len(settings)-.4, -.6),
          xticks=[-.1, 0, .25, .5, .75, 1], xlabel="Spearman rank correlation  ρ")
    b.set_xticklabels(["−.1", "0", ".25", ".50", ".75", "1"])
    fig.savefig(out / "fig_six_clusters.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.25))
    fig.subplots_adjust(left=.09, right=.97, bottom=.23, top=.83)
    n = pixels(grid["side_arcsec"], grid["step_arcsec"])
    sigma = grid["sigma_arcsec"] / grid["step_arcsec"]
    radius = int(4*sigma+.5)
    style(ax, "First-moment response to a unit pixel at each column")
    ax.axvspan(-.5, radius-.5, color="#f8eee6")
    ax.axvspan(n-radius-.5, n-.5, color="#f8eee6")
    ax.axhline(0, color=grey, lw=.6)
    ax.plot(edge_weights(n, sigma), lw=2.8, color=teal)
    for x, label in [(radius/2, "Boundary"), (n/2, "Zero interior weight"),
                     (n-1-radius/2, "Boundary")]:
        ax.text(x, 10, label, ha="center", color=ink, fontsize=11)
    ax.set(xlim=(-.5, n-.5), ylim=(-18, 18), xlabel="Column index", ylabel="Weight (pixels)",
           xticks=[0, radius, n-radius, n-1])
    fig.savefig(out / "fig_boundary_response.png", dpi=200)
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
