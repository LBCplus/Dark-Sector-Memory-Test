#!/usr/bin/env python3
"""
make_theory_predictions.py

Regenerate paper/figures/fig_theory_predictions.png to include GEFE as a
fourth candidate model alongside superfluid DM, non-Markovian EFT, and
nonlocal gravity.

GEFE is plotted as a band spanning its surviving m_chi window, with two
representative curves (light-field and heavy-field branches) overlaid.

Produces: paper/figures/fig_theory_predictions.png (overwrites existing).

Usage:
    cd code/
    python make_theory_predictions.py
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ---------------------------------------------------------------------------
# Model functional forms
# ---------------------------------------------------------------------------

def superfluid_dm(v, v_crit=1500.0, amplitude=0.08, width=300.0):
    """Sigmoid saturation at v_crit (Berezhiani & Khoury 2015, Sivakumar+ 2025)."""
    return amplitude / (1.0 + np.exp(-(v - v_crit) / width))


def non_markovian_eft(v, beta=1.28, norm_v=1500.0, norm_val=0.0016):
    """
    Power-law response from heavy-field memory kernel (Chaudhuri+ 2025).

    Calibrated to match original figure: norm_val at norm_v.
    """
    amplitude = norm_val / (norm_v**beta)
    return amplitude * v**beta


def nonlocal_gravity(v, amplitude=0.012, v0=500.0):
    """Logarithmic response from nonlocal Einstein operator (Maggiore 2014)."""
    return amplitude * np.log(1.0 + v / v0)


def gefe_memory(x):
    """
    GEFE memory function M(x) = x^2 / (1 + x^2).

    x = m_chi * t_merge in natural units.
    """
    return x**2 / (1.0 + x**2)


def gefe_prediction(v, amplitude, m_chi_eV, t_merge_fn):
    """
    GEFE dipole amplitude as a function of infall velocity.

    Parameters
    ----------
    v : array_like
        Infall velocity in km/s.
    amplitude : float
        A = alpha * g_s / (c^2 * Lambda^2 * m_chi^2); absorbs all
        coupling constants and the 1/m_chi^2 prefactor.
    m_chi_eV : float
        Scalar field mass in eV.
    t_merge_fn : callable
        Function mapping v (km/s) -> t_merge (Gyr). For the pilot sample
        we use a linear interpolation fit through (1600, 0.5), (2700, 0.2).

    Returns
    -------
    D : array_like
        Predicted dipole amplitude (dimensionless).
    """
    # Convert m_chi from eV to inverse Gyr for the x = m_chi * t_merge product.
    # hbar / eV = 6.582e-16 s. 1 Gyr = 3.156e16 s. So m_chi [Gyr^-1] =
    # m_chi [eV] / 6.582e-16 * 3.156e16 = m_chi [eV] * 4.80e31.
    m_chi_invGyr = m_chi_eV * 4.80e31

    t_merge = t_merge_fn(v)
    x = m_chi_invGyr * t_merge
    M = gefe_memory(x)

    # f_geom = 1 for POS mergers; we're plotting the POS band
    return amplitude * (v**2) * M


def t_merge_of_v(v):
    """Linear interp: v=1600 -> 0.5 Gyr (A2744), v=2700 -> 0.2 Gyr (A2146)."""
    return np.interp(v, [1600.0, 2700.0], [0.5, 0.2])


# ---------------------------------------------------------------------------
# Calibrate GEFE amplitude against A2744 observation
# ---------------------------------------------------------------------------

def calibrate_gefe_amplitude(D_obs_A2744, m_chi_eV, v_A2744=1600.0):
    """Fix A so GEFE reproduces D_obs_A2744 at v = 1600 km/s for given m_chi."""
    m_chi_invGyr = m_chi_eV * 4.80e31
    x_A2744 = m_chi_invGyr * t_merge_of_v(v_A2744)
    M_A2744 = gefe_memory(x_A2744)
    return D_obs_A2744 / (v_A2744**2 * M_A2744)


# ---------------------------------------------------------------------------
# Main plotting
# ---------------------------------------------------------------------------

def make_figure(out_path):
    v = np.linspace(500.0, 4000.0, 400)

    # Three existing curves (with their theoretical-uncertainty envelopes)
    sf = superfluid_dm(v)
    sf_lo = 0.7 * sf
    sf_hi = 1.3 * sf

    nm = non_markovian_eft(v)
    nm_lo = 0.8 * nm
    nm_hi = 1.2 * nm

    nl = nonlocal_gravity(v)
    nl_lo = 0.75 * nl
    nl_hi = 1.25 * nl

    # GEFE: show two representative curves and a band between them
    D_A2744_obs = 0.044

    # Heavy-field branch: m_chi >> 1/t_merge so M -> 1, giving pure v^2 scaling
    m_chi_heavy = 3e-30  # eV
    A_heavy = calibrate_gefe_amplitude(D_A2744_obs, m_chi_heavy)
    gefe_heavy = gefe_prediction(v, A_heavy, m_chi_heavy, t_merge_of_v)

    # Light-field branch: m_chi t_merge < 1, memory ratio suppresses A2146
    m_chi_light = 3e-31  # eV
    A_light = calibrate_gefe_amplitude(D_A2744_obs, m_chi_light)
    gefe_light = gefe_prediction(v, A_light, m_chi_light, t_merge_of_v)

    # Intermediate for the "sweet spot" curve
    m_chi_mid = 1e-30
    A_mid = calibrate_gefe_amplitude(D_A2744_obs, m_chi_mid)
    gefe_mid = gefe_prediction(v, A_mid, m_chi_mid, t_merge_of_v)

    # Build the GEFE band as envelope of the three curves
    stack = np.vstack([gefe_heavy, gefe_mid, gefe_light])
    gefe_lo = stack.min(axis=0)
    gefe_hi = stack.max(axis=0)

    # LambdaCDM scatter band (kept from original)
    lcdm_center = 0.020
    lcdm_width = 0.010

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(11, 7.5))

    # LambdaCDM scatter
    ax.axhline(lcdm_center, color="#555555", linewidth=1.5, zorder=1)
    ax.fill_between(v, lcdm_center - lcdm_width, lcdm_center + lcdm_width,
                    color="#888888", alpha=0.18, zorder=0,
                    label="ΛCDM scatter")

    # Superfluid DM
    ax.fill_between(v, sf_lo, sf_hi, color="#1f77b4", alpha=0.18)
    ax.plot(v, sf, color="#1f77b4", linewidth=2.5,
            label="Superfluid DM (Sivakumar+ 2025)")

    # Non-Markovian EFT
    ax.fill_between(v, nm_lo, nm_hi, color="#9467bd", alpha=0.18)
    ax.plot(v, nm, color="#9467bd", linewidth=2.5,
            label="Non-Markovian EFT (Chaudhuri+ 2025)")

    # Nonlocal gravity
    ax.fill_between(v, nl_lo, nl_hi, color="#2ca02c", alpha=0.18)
    ax.plot(v, nl, color="#2ca02c", linewidth=2.5,
            label="Nonlocal Gravity (Maggiore+ 2014)")

    # GEFE band + representative curves
    ax.fill_between(v, gefe_lo, gefe_hi, color="#d62728", alpha=0.12,
                    label="GEFE band (m_χ sweep)")
    ax.plot(v, gefe_mid, color="#d62728", linewidth=2.5,
            label="GEFE (m_χ = 10$^{-30}$ eV, sweet spot)")
    ax.plot(v, gefe_heavy, color="#d62728", linewidth=1.3, linestyle="--",
            alpha=0.6,
            label="GEFE heavy-field limit")
    ax.plot(v, gefe_light, color="#d62728", linewidth=1.3, linestyle=":",
            alpha=0.6,
            label="GEFE light-field limit")

    # v_crit marker
    ax.axvline(1500, color="#1f77b4", linestyle="--", alpha=0.5, linewidth=1)
    ax.text(1510, 0.003, "v_crit", color="#1f77b4", fontsize=9)

    # A2744 calibration point
    ax.plot(1600, D_A2744_obs, marker="o", markersize=10,
            color="black", markerfacecolor="white", markeredgewidth=2,
            zorder=5, label="A2744 (calibration)")

    # A2146 prediction region
    ax.axvspan(2500, 2900, color="#fffacd", alpha=0.3, zorder=0)
    ax.text(2700, 0.118, "A2146\n(prediction)", ha="center", fontsize=9,
            color="#555555", style="italic")

    ax.set_xlabel("Infall velocity $v_\\mathrm{infall}$ (km/s)", fontsize=13)
    ax.set_ylabel("Wake signature amplitude |Δκ|$_\\mathrm{wake}$", fontsize=13)
    ax.set_title("Theoretical predictions for cluster-merger memory signatures\n"
                 "(four candidate models; GEFE calibrated against A2744)",
                 fontsize=13)
    ax.set_xlim(500, 4000)
    ax.set_ylim(0, 0.14)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "paper" / "figures" / "fig_theory_predictions.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    make_figure(out)
