#!/usr/bin/env python3
"""Audit the archived GEFE interpolation. No observational fit or prediction."""

import argparse
import csv
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.constants import c, hbar

GYR_OVER_HBAR = u.Gyr.to(u.s) / hbar.to_value(u.eV * u.s)
PROJECTION = (np.sin(np.deg2rad(75)) / np.sin(np.deg2rad(80)))**2
MASSES = (1e-33, 1e-32, 3e-32, 1e-31, 3e-31, 1e-30, 3e-30, 1e-29, 1e-28)
SCENARIOS = {
    "note": (1600, 0.50, 0.20),
    "pilot_speed": (2000, 0.50, 0.20),
    "pilot_speed_and_times": (2000, 0.55, 0.15),
}


def response(x):
    return x**2 / (1 + x**2)


def ratio(energy, v1, t1, t2):
    x = energy * GYR_OVER_HBAR
    return (2700 / v1)**2 * PROJECTION * response(x*t2) / response(x*t1)


def audit_row(energy):
    x = energy * GYR_OVER_HBAR
    row = dict(mass_energy_eV=energy, reduced_compton_mpc=(hbar*c/(energy*u.eV)).to_value(u.Mpc),
               x_0_50=x*.50, x_0_20=x*.20, response_ratio=response(x*.20)/response(x*.50))
    for name, args in SCENARIOS.items():
        value = ratio(energy, *args)
        row[name + "_ratio"] = value
        row[name + "_scaled"] = 0.044 * value
    return row


def draw(out):
    import matplotlib.pyplot as plt

    energy = np.logspace(-33, -28, 401)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for (v1, t1, t2), color, style in zip(SCENARIOS.values(),
                                         ("#215399", "#087972", "#884096"),
                                         ("-", "--", "-.")):
        ax.semilogx(energy, ratio(energy, v1, t1, t2), color=color, ls=style, lw=2.5,
                    label=f"{v1} km/s     {t1:.2f} / {t2:.2f} Gyr")
    ax.set(xlabel="Assumed mass energy (eV)", ylabel="Illustrative ratio  D₂ / D₁",
           xlim=(1e-33, 1e-28), ylim=(0, 3.02))
    ax.set_title("GEFE interpolation depends on the assumed speed and times",
                 weight="bold", loc="left", pad=16)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    fig.subplots_adjust(left=.105, right=.965, bottom=.235, top=.86)
    fig.text(.105, .047, "Sensitivity calculation only. The curves use the same 2700 km/s "
             "proxy and projection factor.", color="#3b465a", fontsize=10)
    fig.savefig(out / "fig_gefe_sensitivity.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results")
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / "gefe.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(audit_row(MASSES[0])), lineterminator="\n")
        writer.writeheader()
        writer.writerows(map(audit_row, MASSES))
    draw(out)
    print(f"gefe.csv  {len(MASSES)} illustrative rows and fig_gefe_sensitivity.png")


if __name__ == "__main__":
    main()
