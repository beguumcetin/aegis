"""Night (02:00-05:00) pressure plots for the presentation.

Outputs: reports/figures/night_normal_vs_leak.png, reports/figures/night_4_scenarios.png
Run: .venv/bin/python scripts/plot_night_example.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aegis.config import FIGURES_DIR, NIGHT_SAMPLES, NIGHT_START_H
from aegis.simulator import pump_max_flow_for, simulate_building
from aegis.types import BuildingConfig, DayScenario

INK, MUTED, GRID = "#1f2933", "#6b7785", "#e6e9ee"
BLUE, PUMP, ALERT = "#1d5fa6", "#f0a31a", "#c8372d"

CFG = BuildingConfig("DEMO-32", 32, 100.0, 3.0, 4.5, 2.8,
                     pump_max_flow_for(32, 3.0, 4.5, 6.0), 6.0, True)
N0 = NIGHT_START_H * 3600


def night_starts(r):
    return int(((r.pump_on_s >= N0) & (r.pump_on_s < N0 + NIGHT_SAMPLES)).sum())


def pick_night(scenario, seed):
    """Representative night: the simulated day whose night start count equals the median."""
    res = simulate_building(CFG, [scenario] * 25, seed=seed)
    counts = np.array([night_starts(r) for r in res])
    return res[int(np.argmin(np.abs(counts - np.median(counts))))]


def draw(ax, r, title, accent, note=None):
    t = np.arange(NIGHT_SAMPLES) / 3600.0 + NIGHT_START_H
    ax.axhline(CFG.cut_out_bar, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.axhline(CFG.cut_in_bar, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.text(5.0, CFG.cut_out_bar, " duruş 4,5 bar", color=MUTED, fontsize=9, va="bottom", ha="right")
    ax.text(5.0, CFG.cut_in_bar, " kalkış 3,0 bar", color=MUTED, fontsize=9, va="top", ha="right")
    for a, b in zip(r.pump_on_s, r.pump_off_s):
        ax.axvspan(a / 3600.0, max(b, a + 75) / 3600.0, color=PUMP, alpha=0.55, lw=0, zorder=2)
    ax.plot(t, r.night_pressure_bar, color=BLUE, lw=1.0, zorder=3)
    n = night_starts(r)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=8)
    ax.text(0.995, 1.04, f"{n} pompa çalışması", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=12, fontweight="bold", color=accent)
    if note:
        ax.text(0.005, 0.04, note, transform=ax.transAxes, fontsize=9.5, color=MUTED, va="bottom")
    ax.set_xlim(2, 5)
    ax.set_ylim(CFG.cut_in_bar - 0.45, CFG.cut_out_bar + 0.35)
    ax.set_xticks(np.arange(2, 5.01, 0.5))
    ax.set_xticklabels([f"{int(h):02d}:{int(round((h % 1) * 60)):02d}" for h in np.arange(2, 5.01, 0.5)])
    ax.set_ylabel("Basınç (bar)", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b8c0cc")
    ax.tick_params(colors=MUTED)


def legend(fig):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Line2D([0], [0], color=BLUE, lw=1.5, label="Şebeke basıncı"),
         Patch(color=PUMP, alpha=0.55, label="Pompa çalışıyor")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.0))


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white", "axes.facecolor": "white"})
    normal = pick_night(DayScenario(), 101)
    leak = pick_night(DayScenario("leak", leak_lph=43.0), 102)
    cv = pick_night(DayScenario("check_valve", check_valve_burst_l=2.0, check_valve_seep_lph=12.0), 103)
    tank = pick_night(DayScenario("tank_fault", precharge_bar_actual=0.5), 104)
    sub = "32 daire · 100 L tank · 3,0 / 4,5 bar"

    fig, axs = plt.subplots(2, 1, figsize=(11, 7.4), sharex=True)
    draw(axs[0], normal, "Normal gece: pompa nadiren çalışır", "#2e7d4f")
    draw(axs[1], leak, "Gizli kaçak (43 L/saat): basınç yavaşça düşer, pompa tekrar tekrar çalışır", ALERT)
    axs[1].set_xlabel("Saat (gece)", color=INK)
    fig.suptitle(f"Hidrofor gece davranışı, 02:00–05:00  ·  {sub}", x=0.01, ha="left", fontsize=11, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    legend(fig)
    fig.savefig(FIGURES_DIR / "night_normal_vs_leak.png", dpi=200)
    plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(15, 8), sharex=True, sharey=True)
    draw(axs[0, 0], normal, "Normal", "#2e7d4f")
    draw(axs[0, 1], leak, "Tesisat kaçağı (43 L/saat)", ALERT)
    draw(axs[1, 0], cv, "Çek valf arızası", "#8a4fb3", note="her duruştan sonra hızlı basınç düşüşü")
    draw(axs[1, 1], tank, "Basınç tankı arızası", "#b35a1f", note="her kullanımda sert basınç düşüşü, gündüz sık çalışma")
    for ax in axs[:, 1]:
        ax.set_ylabel("")
    for ax in axs[0, :]:
        ax.set_xlabel("")
    for ax in axs[1, :]:
        ax.set_xlabel("Saat (gece)", color=INK)
    fig.suptitle(f"Dört senaryoda hidrofor gece davranışı, 02:00–05:00  ·  {sub}", x=0.01, ha="left",
                 fontsize=12, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    legend(fig)
    fig.savefig(FIGURES_DIR / "night_4_scenarios.png", dpi=200)
    plt.close(fig)
    print([night_starts(x) for x in (normal, leak, cv, tank)])


if __name__ == "__main__":
    main()
