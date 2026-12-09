"""
Figures for the inflation transmission network.

Colour follows the job each chart does, not taste:

  rolling connectedness   one series, so one hue and no legend; the title names it
  net transmitters        polarity, so a diverging blue/red scale with a gray zero
  variance decomposition  magnitude, so a single hue ramp light to dark
  network graph           nodes carry polarity on the same diverging scale, and
                          identity comes from a direct text label on every node,
                          never from hue
  forecast gains          polarity again, same diverging scale

Marks are thin, grids are recessive hairlines, and no chart puts a number on
every data point.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

# ---- palette ---------------------------------------------------------------
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
BLUE = "#257de0"
RED = "#ec4647"
MID = "#efefef"

SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#9dc8f7", "#519ced", "#257de0",
                 "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list(
    "div_br", [BLUE, "#9dc8f7", MID, "#f7a9a9", RED])


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": BASELINE,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "legend.frameon": False,
        "legend.fontsize": 9,
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.facecolor": SURFACE,
    })


def _clean(ax, keep_left=True):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if not keep_left:
        ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)


# ---- 1. rolling connectedness ----------------------------------------------

EVENTS = [
    ("2007-12-01", "2009-06-01", "Financial crisis"),
    ("2020-03-01", "2023-06-01", "Pandemic and inflation surge"),
]


def plot_rolling_tci(tci: pd.Series, out: str, window: int = 96,
                     title: str | None = None):
    """
    System wide connectedness over time: the share of the average category's
    forecast error variance that comes from other categories.

    One series, so there is no legend and no second axis; shaded spans carry
    the historical context and only the peak is labelled.
    """
    setup_style()
    fig, ax = plt.subplots(figsize=(9.5, 4.2))

    # Draw the data FIRST. Placing the span labels before this would read a
    # default y limit of (0, 1) and drop them far below the plot.
    ax.plot(tci.index, tci.values * 100, color=BLUE, linewidth=2, zorder=3)

    peak = tci.idxmax()
    ax.scatter([peak], [tci.max() * 100], s=36, color=BLUE,
               edgecolor=SURFACE, linewidth=2, zorder=4)
    ax.annotate(f"peak {tci.max() * 100:.0f}%  {peak:%b %Y}",
                xy=(peak, tci.max() * 100),
                xytext=(-8, -16), textcoords="offset points",
                fontsize=9, color=INK, fontweight="bold", ha="right")

    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi)
    for start, end, label in EVENTS:
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        if e < tci.index.min() or s > tci.index.max():
            continue
        ax.axvspan(max(s, tci.index.min()), min(e, tci.index.max()),
                   color=GRID, alpha=0.75, zorder=0)
        ax.text(max(s, tci.index.min()), hi, f" {label}",
                fontsize=8, color=INK_2, va="top", ha="left", zorder=5)

    ax.set_title(title or
                 "Connectedness steps up in 2020 and stays high through 2026")
    ax.set_ylabel("Share of category inflation variance\nexplained by other categories (%)")
    ax.set_xlabel(f"Estimated on a rolling {window} month window, dated at window end")
    _clean(ax)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_rolling_multi(series: dict, out: str, title: str | None = None):
    """
    Connectedness at several window lengths, as stacked panels.

    Deliberately NOT one plot with several lines. The level of connectedness
    depends strongly on the window: a shorter window fits the same VAR on less
    data and manufactures spurious connection, so a 36 month estimate sits far
    above a 96 month one for reasons that have nothing to do with the economy.
    Drawing them together on one axis would invite exactly the comparison that
    is invalid. Separate panels, each with its own scale, keep the honest
    comparison (within a window, across time) easy and the dishonest one
    (across windows) visibly out of reach.
    """
    setup_style()
    keys = list(series)
    fig, axes = plt.subplots(len(keys), 1, figsize=(9.5, 2.5 * len(keys)),
                             sharex=True)
    if len(keys) == 1:
        axes = [axes]

    for ax, key in zip(axes, keys):
        s = series[key]
        for start, end, label in EVENTS:
            a, b = pd.Timestamp(start), pd.Timestamp(end)
            if b < s.index.min() or a > s.index.max():
                continue
            ax.axvspan(max(a, s.index.min()), min(b, s.index.max()),
                       color=GRID, alpha=0.75, zorder=0)
        ax.plot(s.index, s.values * 100, color=BLUE, linewidth=1.8, zorder=3)
        peak = s.idxmax()
        ax.scatter([peak], [s.max() * 100], s=28, color=BLUE,
                   edgecolor=SURFACE, linewidth=1.5, zorder=4)
        ax.annotate(f"peak {peak:%b %Y}", xy=(peak, s.max() * 100),
                    xytext=(8, 4), textcoords="offset points",
                    fontsize=8, color=INK)
        ax.set_ylabel(f"{key}\n(% of variance)", fontsize=8.5)
        _clean(ax)

    for start, end, label in EVENTS:
        a = pd.Timestamp(start)
        if a >= series[keys[0]].index.min():
            axes[0].text(a, axes[0].get_ylim()[1], f" {label}", fontsize=8,
                         color=INK_2, va="top", ha="left")

    axes[0].set_title(title or
                      "Connectedness rises in crises, but the level depends on the window")
    axes[-1].set_xlabel("Each panel is a different rolling window length. "
                        "Compare within a panel, never across them.")
    fig.align_ylabels(axes)
    fig.savefig(out)
    plt.close(fig)
    return out


# ---- 2. net transmitters and receivers -------------------------------------

def plot_net_ranking(ranked: pd.DataFrame, out: str, title: str | None = None):
    """Diverging bars: who sends more inflation than they receive."""
    setup_style()
    r = ranked.sort_values("net")
    n = len(r)
    fig, ax = plt.subplots(figsize=(8.2, max(4.5, 0.26 * n)))

    vmax = float(np.abs(r["net"]).max())
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    colors = [DIVERGING(norm(v)) for v in r["net"]]

    ax.barh(range(n), r["net"].to_numpy() * 100, color=colors, height=0.72)
    ax.axvline(0, color=BASELINE, linewidth=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels(r.index, fontsize=8)
    ax.set_xlabel("Net connectedness: variance sent minus variance received "
                  "(percentage points)")
    ax.set_title(title or "Energy sends inflation outward, services absorb it")

    # barh draws index 0 at the bottom and the frame is sorted ascending, so
    # the transmitters sit at the TOP of the chart. Label them there.
    ax.text(0.98, 0.97, "net transmitters", transform=ax.transAxes,
            ha="right", va="top", color=RED, fontsize=9, fontweight="bold")
    ax.text(0.02, 0.03, "net receivers", transform=ax.transAxes,
            ha="left", va="bottom", color=BLUE, fontsize=9, fontweight="bold")
    ax.grid(axis="y", visible=False)
    _clean(ax, keep_left=False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(out)
    plt.close(fig)
    return out


# ---- 3. the transmission network -------------------------------------------

def plot_network(conn, out: str, top_edges: int = 40,
                 groups: dict | None = None, title: str | None = None):
    """
    The flagship figure.

    Nodes are laid out with net transmitters on the left and net receivers on
    the right, so the picture reads as a flow from upstream to downstream
    rather than as an undifferentiated hairball. A spring layout would place
    nodes by force balance, which looks organic and says nothing.

    Every node carries its name, so colour is free to encode net position
    instead of identity.
    """
    import networkx as nx

    setup_style()
    net = conn.net.sort_values(ascending=False)
    edges = conn.edges(top_n=top_edges)

    G = nx.DiGraph()
    for name in net.index:
        G.add_node(name)
    for _, e in edges.iterrows():
        G.add_edge(e["source"], e["target"], weight=float(e["weight"]))

    # x carries net position. y must NOT track rank, or every node lands on a
    # diagonal and the labels collide; the outside-in sequence below spreads
    # neighbouring ranks vertically apart from each other.
    n = len(net)
    slots = []
    lo, hi = 0, n - 1
    while lo <= hi:
        slots.append(lo)
        if lo != hi:
            slots.append(hi)
        lo, hi = lo + 1, hi - 1
    y_of_rank = {rank: slot for rank, slot in zip(range(n), slots)}
    pos = {name: (float(net[name]), float(y_of_rank[rank]))
           for rank, name in enumerate(net.index)}

    vmax = float(np.abs(net).max())
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    node_colors = [DIVERGING(norm(net[nd])) for nd in G.nodes()]
    node_sizes = [120 + 1800 * float(conn.to[nd]) for nd in G.nodes()]

    fig, ax = plt.subplots(figsize=(13, 8.5))

    if len(edges):
        widths = edges["weight"].to_numpy()
        widths = 0.4 + 3.6 * (widths - widths.min()) / max(float(np.ptp(widths)), 1e-9)
        nx.draw_networkx_edges(
            G, pos, ax=ax, edge_color=INK_2, alpha=0.3,
            width=list(widths), arrowsize=9, arrowstyle="-|>",
            connectionstyle="arc3,rad=0.12", node_size=node_sizes)

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=node_sizes, edgecolors=SURFACE,
                           linewidths=1.5)
    for name, (x, y) in pos.items():
        ax.text(x, y + 0.16, name, fontsize=7.2, ha="center", va="bottom",
                color=INK, zorder=6)

    ax.axvline(0, color=BASELINE, linewidth=1, linestyle="-", zorder=0)
    ax.text(vmax * 0.95, -0.45, "net transmitters", color=RED, fontsize=10,
            fontweight="bold", ha="right")
    ax.text(-vmax * 0.95, -0.45, "net receivers", color=BLUE, fontsize=10,
            fontweight="bold", ha="left")
    ax.set_title(title or
                 "The inflation transmission network: node size is variance exported, "
                 "arrows are the strongest links")
    ax.set_xlabel("Net connectedness (left: absorbs inflation, right: spreads it)")
    ax.set_yticks([])
    ax.grid(visible=False)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.savefig(out)
    plt.close(fig)
    return out


# ---- 4. variance decomposition heatmap -------------------------------------

def plot_heatmap(theta: pd.DataFrame, out: str, drop_diagonal: bool = True,
                 order: list | None = None, boundaries: list | None = None,
                 title: str | None = None):
    """
    The full decomposition. Magnitude, so one hue light to dark.

    The diagonal (each category's own share) is blanked: it is far larger than
    every off diagonal entry and would otherwise compress the scale so much
    that the network itself became invisible.
    """
    setup_style()
    M = theta.copy()
    if order is not None:
        keep = [c for c in order if c in M.index]
        M = M.loc[keep, keep]
    if drop_diagonal:
        vals = M.to_numpy(float).copy()
        np.fill_diagonal(vals, np.nan)
        M = pd.DataFrame(vals, index=M.index, columns=M.columns)

    fig, ax = plt.subplots(figsize=(10.5, 9))
    cmap = SEQ_BLUE.copy()
    cmap.set_bad(MID)
    im = ax.imshow(M.to_numpy(float) * 100, cmap=cmap, aspect="auto",
                   vmin=0, vmax=float(np.nanpercentile(M.to_numpy(float) * 100, 99)))

    ax.set_xticks(range(len(M.columns)))
    ax.set_xticklabels(M.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(M.index)))
    ax.set_yticklabels(M.index, fontsize=7)
    ax.set_xlabel("shock originates in")
    ax.set_ylabel("variance explained for")
    ax.set_title(title or "Who explains whose inflation (percent of forecast error variance)")
    ax.grid(visible=False)
    if boundaries:
        for b in boundaries:
            ax.axhline(b - 0.5, color=INK_2, linewidth=0.7, alpha=0.6)
            ax.axvline(b - 0.5, color=INK_2, linewidth=0.7, alpha=0.6)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=8, color=INK_2)
    fig.savefig(out)
    plt.close(fig)
    return out


# ---- 5. forecast gains ------------------------------------------------------

def plot_forecast_gains(results: pd.DataFrame, out: str,
                        sig_col: str = "q_vs_ar", alpha: float = 0.05,
                        title: str | None = None):
    """
    Out of sample improvement from network chosen predictors.

    Significance is marked with a dot beside the bar rather than with a second
    colour, so the diverging scale keeps meaning sign and nothing else.
    """
    setup_style()
    r = results.sort_values("gain_vs_ar")
    n = len(r)
    fig, ax = plt.subplots(figsize=(8.6, max(4.5, 0.26 * n)))

    vmax = float(np.abs(r["gain_vs_ar"]).max())
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    colors = [DIVERGING(norm(v)) for v in r["gain_vs_ar"]]

    ax.barh(range(n), r["gain_vs_ar"].to_numpy() * 100, color=colors, height=0.72)
    ax.axvline(0, color=BASELINE, linewidth=1)

    if sig_col in r.columns:
        xs = r["gain_vs_ar"].to_numpy() * 100
        pad = 0.02 * (np.nanmax(np.abs(xs)) or 1)
        for i, (val, q) in enumerate(zip(xs, r[sig_col].to_numpy(float))):
            if np.isfinite(q) and q < alpha:
                ax.scatter([val + np.sign(val) * pad], [i], s=13, color=INK,
                           zorder=4)
        ax.scatter([], [], s=13, color=INK,
                   label=f"improvement significant after FDR control (q < {alpha})")
        ax.legend(loc="lower right", fontsize=8.5)

    ax.set_yticks(range(n))
    ax.set_yticklabels(r.index, fontsize=8)
    ax.set_xlabel("Reduction in out of sample forecast error versus an "
                  "own history baseline (%)")
    ax.set_title(title or "Where knowing the network improves the forecast")
    ax.grid(axis="y", visible=False)
    _clean(ax, keep_left=False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(out)
    plt.close(fig)
    return out
