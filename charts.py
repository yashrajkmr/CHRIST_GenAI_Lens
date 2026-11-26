"""Reusable Matplotlib chart builders for CHRIST GenAI Lens."""

from __future__ import annotations

from textwrap import fill

import matplotlib.dates as mdates
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

from survey import USER_FREQUENCIES, VERIFICATION

# Consistent theme colors matching .streamlit/config.toml
DEEP_TEAL = "#0D4145"
FOREST_INK = "#163A3B"
PAPER = "#FAF6EE"
MUTED_TEXT = "#53646A"
GRID_LINE = "#DFE6DF"

TEAL = "#147D78"
AMBER = "#D6A04C"
CORAL = "#C95E4B"
SLATE_BLUE = "#5178A0"
SOFT_SAGE = "#78A8A0"
VIOLET = "#8272A6"

CATEGORICAL_PALETTE = [TEAL, AMBER, SLATE_BLUE, CORAL, SOFT_SAGE, VIOLET]

TOOL_COLORS = {
    "ChatGPT": TEAL,
    "Gemini": SLATE_BLUE,
    "Microsoft Copilot": AMBER,
    "Claude": VIOLET,
    "Perplexity": CORAL,
    "Other": SOFT_SAGE,
}

VERIFICATION_COLORS = {
    "Always": "#0D4145",
    "Often": "#147D78",
    "Sometimes": "#D6A04C",
    "Rarely": "#D9825B",
    "Never": "#C95E4B",
}

TEAL_CMAP = LinearSegmentedColormap.from_list(
    "christ_teal",
    ["#F3F8F7", "#CBE5E1", "#7BBDB5", "#147D78", "#0D4145"],
)


def _new_figure(figsize: tuple[float, float] = (6.4, 3.6)) -> tuple[Figure, any]:
    fig = Figure(figsize=figsize, dpi=140, layout="constrained", facecolor=PAPER)
    ax = fig.subplots()
    ax.set_facecolor(PAPER)
    return fig, ax


def _style_axes(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CDD8D0")
    ax.spines["bottom"].set_color("#CDD8D0")
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID_LINE, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=9, colors=FOREST_INK, length=0, pad=5)


def plot_monthly_volume(monthly_df: pd.DataFrame, cumulative: bool = False) -> Figure | None:
    """Line + soft area trend of monthly or cumulative responses, marking final partial month."""
    if monthly_df.empty:
        return None

    fig, ax = _new_figure((7.2, 3.4))
    y_col = "cumulative_responses" if cumulative else "responses"
    x = monthly_df["month"]
    y = monthly_df[y_col].astype(float)

    if len(monthly_df) == 1:
        ax.bar(x, y, width=14, color=TEAL, alpha=0.88, edgecolor=DEEP_TEAL)
        ax.annotate(
            f"{int(y.iloc[0]):,}",
            xy=(x.iloc[0], y.iloc[0]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color=FOREST_INK,
        )
    else:
        has_partial = bool(monthly_df["is_partial_month"].iloc[-1])
        if has_partial and not cumulative and len(monthly_df) >= 2:
            ax.plot(x.iloc[:-1], y.iloc[:-1], color=TEAL, linewidth=2.3, marker="o", markersize=5.5, zorder=3)
            ax.plot(
                x.iloc[-2:],
                y.iloc[-2:],
                color=AMBER,
                linewidth=2.2,
                linestyle="--",
                marker="o",
                markersize=6,
                zorder=4,
                label="Partial final month",
            )
            ax.fill_between(x.iloc[:-1], y.iloc[:-1], color=TEAL, alpha=0.14)
            ax.fill_between(x.iloc[-2:], y.iloc[-2:], color=AMBER, alpha=0.14)
        else:
            ax.plot(x, y, color=TEAL, linewidth=2.3, marker="o", markersize=5.5, zorder=3)
            ax.fill_between(x, y, color=TEAL, alpha=0.15)
            if has_partial:
                ax.scatter([x.iloc[-1]], [y.iloc[-1]], color=AMBER, edgecolor=FOREST_INK, s=55, zorder=5, label="Partial final month")

        for xi, yi, part in zip(x, y, monthly_df["is_partial_month"]):
            lbl = f"{int(yi):,}" + ("*" if part else "")
            ax.annotate(
                lbl,
                xy=(xi, yi),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                fontweight="bold" if part else "normal",
                color=FOREST_INK,
            )
        if has_partial:
            ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=FOREST_INK)

    ax.set_ylim(0, max(float(y.max()) * 1.22, 2.0))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{int(val):,}"))
    ax.set_xticks(x)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.set_ylabel("Cumulative responses" if cumulative else "Monthly responses", fontsize=9.5, color=FOREST_INK)
    ax.set_title("Cumulative responses over time" if cumulative else "Monthly response volume", loc="left", fontsize=11, fontweight="bold", color=FOREST_INK, pad=10)
    _style_axes(ax, grid_axis="y")
    return fig


def plot_preferred_tools(tool_df: pd.DataFrame) -> Figure | None:
    """Ranked horizontal bar chart of preferred AI tools among valid AI users."""
    if tool_df.empty:
        return None

    ordered = tool_df.sort_values("count", ascending=True)
    n_total = int(ordered["count"].sum())
    fig, ax = _new_figure((6.0, 3.4))

    colors = [TOOL_COLORS.get(str(t), SOFT_SAGE) for t in ordered["tool"]]
    labels = [fill(str(x), 20) for x in ordered["tool"]]
    bars = ax.barh(labels, ordered["count"], color=colors, height=0.58)

    max_val = float(ordered["count"].max())
    ax.set_xlim(0, max(max_val * 1.32, 1.5))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{int(val):,}"))

    for bar, cnt, pct in zip(bars, ordered["count"], ordered["share_pct"]):
        ax.text(
            bar.get_width() + max_val * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{int(cnt):,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.5,
            color=FOREST_INK,
        )

    ax.set_xlabel("Valid AI user responses", fontsize=9.5, color=FOREST_INK)
    ax.set_title(f"Preferred AI tools (N = {n_total:,})", loc="left", fontsize=11, fontweight="bold", color=FOREST_INK, pad=10)
    _style_axes(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    return fig


def plot_frequency_distribution(freq_df: pd.DataFrame) -> Figure | None:
    """Vertical bar chart of academic usage frequency in ordinal order (Daily to Never)."""
    if freq_df.empty or freq_df["count"].sum() == 0:
        return None

    n_total = int(freq_df["count"].sum())
    fig, ax = _new_figure((6.2, 3.4))

    shades = {"Daily": DEEP_TEAL, "Several times a week": TEAL, "Once a week": SOFT_SAGE, "Rarely": AMBER, "Never": CORAL}
    bar_colors = [shades.get(f, TEAL) for f in freq_df["frequency"]]
    labels = [fill(str(f), 13) for f in freq_df["frequency"]]
    bars = ax.bar(labels, freq_df["count"], color=bar_colors, width=0.56)

    max_val = float(freq_df["count"].max())
    ax.set_ylim(0, max(max_val * 1.24, 1.5))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{int(val):,}"))

    for bar, cnt, pct in zip(bars, freq_df["count"], freq_df["share_pct"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_val * 0.025,
            f"{int(cnt):,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color=FOREST_INK,
        )

    ax.set_ylabel("Eligible responses", fontsize=9.5, color=FOREST_INK)
    ax.set_title(f"Usage frequency distribution (N = {n_total:,})", loc="left", fontsize=11, fontweight="bold", color=FOREST_INK, pad=10)
    _style_axes(ax, grid_axis="y")
    return fig


def plot_verification_donut(ver_df: pd.DataFrame) -> Figure | None:
    """Donut chart showing regular verification (Always + Often) vs less regular habits."""
    non_zero = ver_df[ver_df["count"] > 0].copy()
    if non_zero.empty:
        return None

    total = int(non_zero["count"].sum())
    regular_n = int(non_zero.loc[non_zero["verification"].isin(["Always", "Often"]), "count"].sum())
    regular_pct = 100.0 * regular_n / total

    fig, ax = _new_figure((6.0, 3.4))
    colors = [VERIFICATION_COLORS[v] for v in non_zero["verification"]]
    wedges, _ = ax.pie(
        non_zero["count"],
        startangle=90,
        counterclock=False,
        colors=colors,
        wedgeprops={"width": 0.34, "edgecolor": PAPER, "linewidth": 2.2},
    )

    ax.text(0, 0.12, f"{regular_pct:.1f}%", ha="center", va="center", fontsize=21, fontweight="bold", color=FOREST_INK)
    ax.text(0, -0.14, "verify regularly", ha="center", va="center", fontsize=9.5, color=MUTED_TEXT)
    ax.text(0, -0.34, f"(N = {total:,})", ha="center", va="center", fontsize=8.5, color=MUTED_TEXT)

    legend_labels = [
        f"{row['verification']}: {int(row['count']):,} ({row['share_pct']:.1f}%)"
        for _, row in non_zero.iterrows()
    ]
    ax.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(0.95, 0.5),
        frameon=False,
        fontsize=8.8,
        labelcolor=FOREST_INK,
    )
    ax.set_title("Answer verification habits (valid AI users)", loc="left", fontsize=11, fontweight="bold", color=FOREST_INK, pad=8)
    return fig


def plot_adoption_by_programme(prog_df: pd.DataFrame, overall_adoption: float | None) -> Figure | None:
    """Grouped vertical bar chart comparing AI users (%) vs non-users (%) per programme."""
    valid = prog_df[prog_df["adoption_pct"].notna()].sort_values("adoption_pct", ascending=False)
    if valid.empty:
        return None

    fig, ax = _new_figure((7.4, 3.8))
    x = list(range(len(valid)))
    width = 0.36
    adopt_vals = [float(v) for v in valid["adoption_pct"]]
    nonuser_vals = [100.0 - v for v in adopt_vals]

    bars_u = ax.bar([i - width / 2 for i in x], adopt_vals, width=width, color=TEAL, label="AI users (%)")
    bars_n = ax.bar([i + width / 2 for i in x], nonuser_vals, width=width, color=AMBER, label="Non-users (%)")

    if overall_adoption is not None:
        ax.axhline(
            overall_adoption,
            color=CORAL,
            linestyle="--",
            linewidth=1.4,
            label=f"Selected avg ({overall_adoption:.1f}%)",
        )

    for bar, val in zip(bars_u, adopt_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.8,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=FOREST_INK,
        )
    for bar, val in zip(bars_n, nonuser_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.8,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=MUTED_TEXT,
        )

    ax.set_xticks(x, labels=[str(p) for p in valid["programme"]])
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{int(y)}%"))
    ax.set_ylabel("Share of eligible respondents (%)", fontsize=9.5, color=FOREST_INK)
    ax.set_title("Programme-wise AI adoption vs non-usage (grouped)", loc="left", fontsize=11, fontweight="bold", color=FOREST_INK, pad=10)
    ax.legend(loc="upper right", frameon=True, facecolor=PAPER, edgecolor=GRID_LINE, fontsize=8.3, ncol=3)
    _style_axes(ax, grid_axis="y")
    return fig


def plot_programme_tool_heatmap(pct_df: pd.DataFrame, row_counts: pd.Series) -> Figure | None:
    """Row-normalized heatmap of Programme x Preferred AI Tool (% share within programme)."""
    if pct_df.empty:
        return None

    fig, ax = _new_figure((7.2, max(3.4, 0.45 * len(pct_df) + 1.4)))
    data = pct_df.to_numpy(dtype=float)
    vmax = max(float(pct_df.max().max()), 50.0)
    im = ax.imshow(data, cmap=TEAL_CMAP, aspect="auto", vmin=0, vmax=vmax)

    y_labels = [f"{prog} (N={int(row_counts[prog]):,})" for prog in pct_df.index]
    x_labels = [fill(str(col), 13) for col in pct_df.columns]
    ax.set_xticks(list(range(len(x_labels))), labels=x_labels)
    ax.set_yticks(list(range(len(y_labels))), labels=y_labels)
    ax.tick_params(axis="both", length=0, labelsize=8.8, colors=FOREST_INK)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = float(data[i, j])
            text_color = "#FFFFFF" if val >= vmax * 0.55 else FOREST_INK
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color=text_color)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.ax.tick_params(labelsize=8, colors=FOREST_INK)
    cbar.set_label("% of programme AI users", fontsize=8.5, color=FOREST_INK)

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Programme × preferred AI tool (row-normalized %)", loc="left", fontsize=11, fontweight="bold", color=FOREST_INK, pad=10)
    return fig


def plot_purpose_by_programme(ct_counts: pd.DataFrame, ct_pct: pd.DataFrame, row_counts: pd.Series, show_pct: bool = True) -> Figure | None:
    """100% stacked (or raw count stacked) horizontal bar of academic purposes by programme."""
    if ct_pct.empty:
        return None

    matrix = (ct_pct if show_pct else ct_counts).iloc[::-1]
    row_counts_ord = row_counts.loc[matrix.index]

    fig, ax = _new_figure((7.4, max(3.6, 0.45 * len(matrix) + 1.5)))
    y_pos = list(range(len(matrix)))
    left = [0.0] * len(matrix)

    for idx, purpose in enumerate(matrix.columns):
        vals = [float(v) for v in matrix[purpose]]
        color = CATEGORICAL_PALETTE[idx % len(CATEGORICAL_PALETTE)]
        ax.barh(y_pos, vals, left=left, height=0.62, color=color, edgecolor=PAPER, linewidth=0.6, label=purpose)
        if show_pct:
            for r_i, v in enumerate(vals):
                if v >= 11.0:
                    txt_color = "#FFFFFF" if idx in (0, 2, 3, 5) else FOREST_INK
                    ax.text(left[r_i] + v / 2, r_i, f"{v:.0f}%", ha="center", va="center", fontsize=7.8, fontweight="bold", color=txt_color)
        left = [l_val + v for l_val, v in zip(left, vals)]

    y_labels = [f"{prog} (N={int(row_counts_ord[prog]):,})" for prog in matrix.index]
    ax.set_yticks(y_pos, labels=y_labels)
    if show_pct:
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x)}%"))
        ax.set_xlabel("Share of valid AI users (%)", fontsize=9.5, color=FOREST_INK)
        ax.set_title("Academic purposes by programme (100% stacked)", loc="left", fontsize=11, fontweight="bold", color=FOREST_INK, pad=10)
    else:
        max_tot = max(left) if left else 1.0
        ax.set_xlim(0, max(max_tot * 1.15, 1.5))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
        ax.set_xlabel("AI user responses", fontsize=9.5, color=FOREST_INK)
        ax.set_title("Academic purposes by programme (counts)", loc="left", fontsize=11, fontweight="bold", color=FOREST_INK, pad=10)

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=8.3, labelcolor=FOREST_INK)
    _style_axes(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    return fig


def plot_usefulness_boxplot(df: pd.DataFrame) -> Figure | None:
    """Bounded 1-5 boxplot of usefulness by AI usage frequency (excluding Never)."""
    users = df[df["is_ai_user"] & df["is_rating_valid"]].copy()
    if users.empty:
        return None

    ordered_freqs = [f for f in USER_FREQUENCIES if f in users["frequency"].unique()]
    if not ordered_freqs:
        return None

    groups = [users.loc[users["frequency"] == f, "usefulness"].astype(float).tolist() for f in ordered_freqs]
    labels = [f"{fill(f, 14)}\n(N={len(g):,})" for f, g in zip(ordered_freqs, groups)]

    fig, ax = _new_figure((6.2, 3.6))
    bp = ax.boxplot(
        groups,
        tick_labels=labels,
        patch_artist=True,
        widths=0.48,
        medianprops={"color": DEEP_TEAL, "linewidth": 2.2},
        whiskerprops={"color": MUTED_TEXT, "linewidth": 1.2},
        capprops={"color": MUTED_TEXT, "linewidth": 1.2},
        flierprops={"marker": "o", "markersize": 3.5, "markerfacecolor": CORAL, "markeredgecolor": "none", "alpha": 0.45},
    )

    box_colors = [TEAL, SOFT_SAGE, AMBER, CORAL]
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
        patch.set_edgecolor(FOREST_INK)
        patch.set_linewidth(1.0)

    means = [sum(g) / len(g) for g in groups]
    ax.scatter(range(1, len(groups) + 1), means, marker="D", s=34, color="#FFFFFF", edgecolor=DEEP_TEAL, linewidth=1.4, zorder=5, label="Mean rating")

    ax.set_ylim(0.75, 5.25)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_ylabel("Perceived usefulness (1–5)", fontsize=9.5, color=FOREST_INK)
    ax.set_title("Usefulness by AI usage frequency (AI users only)", loc="left", fontsize=11, fontweight="bold", color=FOREST_INK, pad=10)
    ax.legend(loc="lower left", frameon=True, facecolor=PAPER, edgecolor=GRID_LINE, fontsize=8.3)
    _style_axes(ax, grid_axis="y")
    return fig


def plot_usefulness_histogram(dist_df: pd.DataFrame) -> Figure | None:
    """Discrete integer 1-5 rating distribution bar chart complementing the boxplot."""
    if dist_df.empty or dist_df["count"].sum() == 0:
        return None

    total = int(dist_df["count"].sum())
    fig, ax = _new_figure((5.8, 3.6))
    bar_colors = [CORAL, "#D9825B", AMBER, SOFT_SAGE, TEAL]
    bars = ax.bar(dist_df["rating"].astype(str), dist_df["count"], color=bar_colors, width=0.55)

    max_val = float(dist_df["count"].max())
    ax.set_ylim(0, max(max_val * 1.24, 1.5))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{int(val):,}"))

    for bar, cnt, pct in zip(bars, dist_df["count"], dist_df["share_pct"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_val * 0.025,
            f"{int(cnt):,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=FOREST_INK,
        )

    ax.set_xlabel("Usefulness score (1 = low, 5 = high)", fontsize=9.5, color=FOREST_INK)
    ax.set_ylabel("AI user ratings", fontsize=9.5, color=FOREST_INK)
    ax.set_title(f"Discrete rating distribution (N = {total:,})", loc="left", fontsize=11, fontweight="bold", color=FOREST_INK, pad=10)
    _style_axes(ax, grid_axis="y")
    return fig


def plot_verification_stacked(pct_df: pd.DataFrame, row_counts: pd.Series, dimension_label: str = "Preferred AI tool") -> Figure | None:
    """100% stacked horizontal bar of verification habits across tool or usage frequency."""
    if pct_df.empty:
        return None

    pct_ord = pct_df.iloc[::-1]
    counts_ord = row_counts.loc[pct_ord.index]
    fig, ax = _new_figure((7.0, max(3.2, 0.52 * len(pct_ord) + 1.4)))
    y_pos = list(range(len(pct_ord)))
    left = [0.0] * len(pct_ord)

    for level in VERIFICATION:
        vals = [float(v) for v in pct_ord[level]] if level in pct_ord.columns else [0.0] * len(pct_ord)
        ax.barh(
            y_pos,
            vals,
            left=left,
            height=0.58,
            color=VERIFICATION_COLORS[level],
            edgecolor=PAPER,
            linewidth=0.6,
            label=level,
        )
        for idx, v in enumerate(vals):
            if v >= 10.0:
                txt_color = "#FFFFFF" if level in ("Always", "Often", "Never") else FOREST_INK
                ax.text(left[idx] + v / 2, idx, f"{v:.0f}%", ha="center", va="center", fontsize=8, fontweight="bold", color=txt_color)
        left = [l_val + v for l_val, v in zip(left, vals)]

    y_labels = [f"{cat} (N={int(counts_ord[cat]):,})" for cat in pct_ord.index]
    ax.set_yticks(y_pos, labels=y_labels)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x)}%"))
    ax.set_xlabel("Share of valid AI users (%)", fontsize=9.5, color=FOREST_INK)
    ax.set_title(f"Answer verification by {dimension_label.lower()}", loc="left", fontsize=11, fontweight="bold", color=FOREST_INK, pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=5, frameon=False, fontsize=8.3, labelcolor=FOREST_INK)
    _style_axes(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    return fig


def plot_monthly_adoption_trend(monthly_df: pd.DataFrame) -> Figure | None:
    """Line chart of monthly AI adoption rate (%)."""
    valid = monthly_df[monthly_df["adoption_pct"].notna()].copy()
    if valid.empty:
        return None

    fig, ax = _new_figure((7.0, 3.4))
    x = valid["month"]
    y = valid["adoption_pct"].astype(float)

    if len(valid) == 1:
        ax.bar(x, y, width=14, color=TEAL)
    else:
        ax.plot(x, y, color=DEEP_TEAL, linewidth=2.2, marker="o", markersize=5.5)

    for xi, yi, part in zip(x, y, valid["is_partial_month"]):
        ax.annotate(
            f"{yi:.1f}%" + ("*" if part else ""),
            xy=(xi, yi),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8.2,
            fontweight="bold" if part else "normal",
            color=FOREST_INK,
        )

    low = max(0.0, float(y.min()) - 12.0)
    high = min(105.0, max(float(y.max()) + 12.0, 100.0))
    ax.set_ylim(low, high)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:.0f}%"))
    ax.set_xticks(x)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.set_ylabel("Monthly AI adoption (%)", fontsize=9.5, color=FOREST_INK)
    ax.set_title("Monthly AI adoption rate (% of eligible responses)", loc="left", fontsize=11, fontweight="bold", color=FOREST_INK, pad=10)
    _style_axes(ax, grid_axis="y")
    return fig


def plot_data_quality_audit(anomaly_df: pd.DataFrame) -> Figure | None:
    """Grouped before-vs-after horizontal bar of data-cleaning effectiveness by anomaly category."""
    if anomaly_df.empty:
        return None

    nonzero = anomaly_df[anomaly_df["Affected rows"] > 0].sort_values("Affected rows", ascending=True)
    if nonzero.empty:
        return None

    fig, ax = _new_figure((7.0, max(3.5, 0.56 * len(nonzero) + 1.4)))
    y = list(range(len(nonzero)))
    height = 0.36
    before_vals = [float(v) for v in nonzero["Affected rows"]]
    after_vals = (
        [float(v) for v in nonzero["Remaining after clean"]]
        if "Remaining after clean" in nonzero.columns
        else [0.0] * len(nonzero)
    )

    bars_b = ax.barh([i + height / 2 for i in y], before_vals, height=height, color=CORAL, label="Before cleaning")
    ax.barh([i - height / 2 for i in y], after_vals, height=height, color=TEAL, label="After cleaning (retained partial)")

    max_val = max(max(before_vals), max(after_vals), 1.0)
    ax.set_xlim(0, max(max_val * 1.38, 1.8))
    ax.set_yticks(y, labels=[fill(str(cat), 26) for cat in nonzero["Anomaly category"]])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{int(val):,}"))

    for bar, b_val, a_val in zip(bars_b, before_vals, after_vals):
        ax.text(
            b_val + max_val * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{int(b_val):,} → {int(a_val):,}",
            va="center",
            ha="left",
            fontsize=8.2,
            color=FOREST_INK,
        )

    ax.legend(loc="lower right", frameon=True, facecolor=PAPER, edgecolor=GRID_LINE, fontsize=8.3)
    ax.set_xlabel("Affected rows (Before vs After Pandas cleaning)", fontsize=9.2, color=FOREST_INK)
    ax.set_title("Data cleaning effectiveness (Before vs After)", loc="left", fontsize=11, fontweight="bold", color=FOREST_INK, pad=10)
    _style_axes(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    return fig
