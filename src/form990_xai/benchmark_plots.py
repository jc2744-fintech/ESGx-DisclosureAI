"""Dependency-free SVG figures for TaxGuard-Bench (light and dark variants).

Each figure is written twice (``*_light.svg`` / ``*_dark.svg``) so a README can switch with
``<picture>`` and ``prefers-color-scheme``. Colors come from a CVD-validated categorical
palette; series keep the same color across every figure (color follows the method).
"""

from __future__ import annotations

import math
from html import escape
from pathlib import Path
from typing import Any

THEMES: dict[str, dict[str, Any]] = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "muted": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "neutral": "#b4b4b4",
        "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
        "ramp": [
            "#cce3fd",
            "#b6d5f8",
            "#9dc8f7",
            "#84b9f3",
            "#6aabf1",
            "#519ced",
            "#338ced",
            "#257de0",
            "#2370cd",
            "#1b64be",
            "#1757ac",
            "#0f4a96",
            "#0e3d7e",
        ],
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "neutral": "#5e5e5e",
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
        "ramp": [
            "#0e3d7e",
            "#0f4a96",
            "#1757ac",
            "#1b64be",
            "#2370cd",
            "#257de0",
            "#338ced",
            "#519ced",
            "#6aabf1",
            "#84b9f3",
            "#9dc8f7",
            "#b6d5f8",
            "#cce3fd",
        ],
    },
}

#: Fixed slot per method: a method keeps its color in every chart.
METHOD_SLOTS = {
    "fusion": 0,
    "hgb": 1,
    "isolation_forest": 2,
    "rules": 3,
    "deep": 4,
    "structured_lr": 5,
    "text_lr": 6,
    "graph_lr": 7,
}
OURS = {"fusion", "deep", "fusion_weak"}
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MECHANISM_NAMES = {
    "overhead_inflation": "Overhead",
    "governance_breakdown": "Governance",
    "insider_benefit": "Insider benefit",
    "financial_distress": "Distress",
    "revenue_anomaly": "Revenue anomaly",
    "narrative_disclosure": "Narrative",
    "network_exposure": "Network",
}


class _Svg:
    def __init__(self, width: int, height: int, theme: dict[str, Any], title: str) -> None:
        self.width, self.height, self.t = width, height, theme
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}" font-family="{FONT}">',
            f"<title>{escape(title)}</title>",
            f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="{theme["surface"]}"/>',
        ]

    def text(
        self,
        x: float,
        y: float,
        value: str,
        *,
        size: float = 12,
        color: str | None = None,
        anchor: str = "start",
        weight: int = 400,
        baseline: str = "auto",
    ) -> None:
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color or self.t["ink"]}" '
            f'text-anchor="{anchor}" font-weight="{weight}" dominant-baseline="{baseline}">{escape(value)}</text>'
        )

    def line(
        self, x1: float, y1: float, x2: float, y2: float, color: str, width: float = 1.0, dash: str | None = None
    ) -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
            f'stroke-width="{width}" stroke-linecap="round"{extra}/>'
        )

    def hbar(self, x: float, y: float, length: float, thickness: float, color: str, radius: float = 4) -> None:
        """Horizontal bar: square at the baseline, rounded (4px) at the data end."""
        if length <= 0:
            return
        r = min(radius, length, thickness / 2)
        self.parts.append(
            f'<path d="M{x:.1f},{y:.1f} H{x + length - r:.1f} Q{x + length:.1f},{y:.1f} {x + length:.1f},{y + r:.1f} '
            f"V{y + thickness - r:.1f} Q{x + length:.1f},{y + thickness:.1f} {x + length - r:.1f},{y + thickness:.1f} "
            f'H{x:.1f} Z" fill="{color}"/>'
        )

    def rect(self, x: float, y: float, w: float, h: float, fill: str, rx: float = 0) -> None:
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"/>')

    def polyline(self, points: list[tuple[float, float]], color: str, width: float = 2.0) -> None:
        coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.parts.append(
            f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )

    def dot(self, x: float, y: float, color: str, r: float = 4) -> None:
        self.parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{self.t["surface"]}" stroke-width="2"/>'
        )

    def swatch(self, x: float, y: float, color: str, label: str, kind: str = "box") -> float:
        if kind == "line":
            self.line(x, y, x + 16, y, color, 2.5)
        else:
            self.rect(x, y - 5, 10, 10, color, rx=2)
        self.text(x + (22 if kind == "line" else 15), y + 4, label, size=11.5, color=self.t["muted"])
        return x + (22 if kind == "line" else 15) + 6.4 * len(label) + 18

    def legend(self, items: list[tuple[str, str, str]], y: float, x: float = 24.0) -> float:
        """Lay out (color, label, kind) swatches, wrapping to new rows; returns the last row's y."""
        for color, label, kind in items:
            needed = (22 if kind == "line" else 15) + 6.4 * len(label) + 18
            if x + needed > self.width - 16 and x > 24:
                x, y = 24.0, y + 20
            x = self.swatch(x, y, color, label, kind)
        return y

    def header(self, title: str, subtitle: str) -> None:
        self.text(24, 32, title, size=16, weight=600)
        self.text(24, 52, subtitle, size=12, color=self.t["muted"])

    def save(self, path: Path) -> None:
        path.write_text("\n".join([*self.parts, "</svg>"]) + "\n", encoding="utf-8")


def _label(results: dict[str, Any], key: str) -> str:
    return results["methods"][key]["label"]


def _leaderboard(results: dict[str, Any], theme: dict[str, Any]) -> _Svg:
    aggregate = results["aggregate"]
    keys = sorted(aggregate, key=lambda k: -aggregate[k]["average_precision"]["mean"])
    row, top, left, plot_w = 36, 96, 270, 380
    svg = _Svg(720, top + row * len(keys) + 46, theme, "TaxGuard-Bench leaderboard (AUPRC)")
    seeds = len(results["config"]["seeds"])
    svg.header(
        "Out-of-time AUPRC on TaxGuard-Bench",
        f"Mean of {seeds} held-out synthetic cohort{'s' if seeds != 1 else ''} · whiskers ±1 SD · trained ≤ "
        f"{results['config']['train_through']}, tested on later filings",
    )
    x = svg.swatch(24, 76, theme["series"][0], "TaxGuard models")
    svg.swatch(x, 76, theme["neutral"], "baselines")
    bottom = top + row * len(keys)
    for tick in range(0, 11, 2):
        gx = left + plot_w * tick / 10
        svg.line(gx, top - 6, gx, bottom, theme["grid"])
        svg.text(gx, bottom + 18, f"{tick / 10:.1f}", size=11, color=theme["muted"], anchor="middle")
    svg.line(left, top - 6, left, bottom, theme["axis"])
    labels = {"none": "no labels", "weak": "weak labels", "gold": "reviewed labels"}
    for i, key in enumerate(keys):
        stat = aggregate[key]["average_precision"]
        y = top + i * row
        color = theme["series"][0] if key in OURS else theme["neutral"]
        svg.text(left - 12, y + 13, _label(results, key), size=12.5, anchor="end", weight=600 if key in OURS else 400)
        svg.text(
            left - 12,
            y + 27,
            labels[results["methods"][key]["supervision"]],
            size=10.5,
            color=theme["muted"],
            anchor="end",
        )
        length = plot_w * stat["mean"]
        svg.hbar(left, y + 6, length, 16, color)
        if stat["std"] > 0:
            lo, hi = left + plot_w * (stat["mean"] - stat["std"]), left + plot_w * (stat["mean"] + stat["std"])
            svg.line(lo, y + 14, hi, y + 14, theme["ink"], 1.2)
            svg.line(lo, y + 10, lo, y + 18, theme["ink"], 1.2)
            svg.line(hi, y + 10, hi, y + 18, theme["ink"], 1.2)
        end = left + plot_w * (stat["mean"] + stat["std"])
        svg.text(end + 8, y + 18, f"{stat['mean']:.3f}", size=12, weight=600 if key in OURS else 400)
    svg.text(
        left + plot_w / 2,
        bottom + 36,
        "area under the precision-recall curve (higher is better)",
        size=11,
        color=theme["muted"],
        anchor="middle",
    )
    return svg


def _line_chart(
    theme: dict[str, Any],
    title: str,
    subtitle: str,
    xs: list[float],
    series: list[tuple[str, int, list[float]]],
    *,
    x_label: str,
    y_label: str,
    x_fmt,
    y_range: tuple[float, float],
    reference: tuple[float, str] | None = None,
    oracle: list[float] | None = None,
    markers: bool = False,
    x_domain: tuple[float, float] | None = None,
    x_ticks: list[float] | None = None,
) -> _Svg:
    items = [(theme["series"][slot], name, "line") for name, slot, _ in series]
    if oracle is not None:
        items.append((theme["muted"], "perfect ranking", "line"))
    probe = _Svg(720, 10, theme, title)
    rows = int((probe.legend(items, 78) - 78) / 20)
    left, top, plot_w, plot_h = 70, 100 + 20 * rows, 600, 300
    svg = _Svg(720, top + plot_h + 64, theme, title)
    svg.header(title, subtitle)
    svg.legend(items, 78)
    x0, x1 = x_domain or (min(xs), max(xs))
    y0, y1 = y_range

    def px(v: float) -> float:
        return left + plot_w * (v - x0) / (x1 - x0)

    def py(v: float) -> float:
        return top + plot_h * (1 - (v - y0) / (y1 - y0))

    for step in range(6):
        value = y0 + (y1 - y0) * step / 5
        svg.line(left, py(value), left + plot_w, py(value), theme["grid"])
        svg.text(left - 10, py(value) + 4, f"{value:.1f}", size=11, color=theme["muted"], anchor="end")
    ticks = x_ticks or [x0 + (x1 - x0) * i / 5 for i in range(6)]
    for value in ticks:
        svg.text(px(value), top + plot_h + 20, x_fmt(value), size=11, color=theme["muted"], anchor="middle")
    svg.line(left, top + plot_h, left + plot_w, top + plot_h, theme["axis"])
    if reference is not None:
        rx, label = reference
        svg.line(px(rx), top, px(rx), top + plot_h, theme["muted"], 1.5, dash="6 4")
        svg.text(px(rx) + 6, top + 12, label, size=11, color=theme["muted"])
    if oracle is not None:
        svg.polyline([(px(a), py(b)) for a, b in zip(xs, oracle)], theme["muted"], 1.5)
        svg.parts[-1] = svg.parts[-1].replace("/>", ' stroke-dasharray="2 4"/>')
    for _, slot, values in series:
        points = [(px(a), py(b)) for a, b in zip(xs, values)]
        svg.polyline(points, theme["series"][slot])
        if markers:
            for xp, yp in points:
                svg.dot(xp, yp, theme["series"][slot])
    svg.text(left + plot_w / 2, top + plot_h + 44, x_label, size=11.5, color=theme["muted"], anchor="middle")
    svg.parts.append(
        f'<text x="18" y="{top + plot_h / 2:.1f}" font-size="11.5" fill="{theme["muted"]}" '
        f'text-anchor="middle" transform="rotate(-90 18 {top + plot_h / 2:.1f})">{escape(y_label)}</text>'
    )
    return svg


def _budget(results: dict[str, Any], theme: dict[str, Any]) -> _Svg:
    grid = results["budget_curves"]["grid"]
    curves = results["budget_curves"]["recall"]
    keys = [k for k in ("fusion", "deep", "hgb", "isolation_forest", "rules") if k in curves]
    prevalence = sum(c["test_positive_rate"] for c in results["cohorts"]) / len(results["cohorts"])
    oracle = [min(1.0, g / prevalence) for g in grid]
    return _line_chart(
        theme,
        "Recall at every review budget",
        "Share of all review-worthy filings found when reviewers open the top-ranked share "
        f"(prevalence {prevalence:.0%})",
        grid,
        [(_label(results, k), METHOD_SLOTS[k], curves[k]) for k in keys],
        x_label="review budget (share of filings opened)",
        y_label="recall",
        x_fmt=lambda v: f"{v:.0%}",
        y_range=(0.0, 1.0),
        reference=(0.10, "10% budget"),
        oracle=oracle,
        x_domain=(0.0, 0.5),
        x_ticks=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
    )


def _noise(results: dict[str, Any], theme: dict[str, Any]) -> _Svg:
    rows = results["label_noise"]
    levels = sorted({r["noise"] for r in rows})
    keys = [k for k in ("fusion", "hgb", "structured_lr") if any(r["method"] == k for r in rows)]
    series = [
        (
            _label(results, k) if k in results["methods"] else k,
            METHOD_SLOTS[k],
            [next(r["average_precision"] for r in rows if r["method"] == k and r["noise"] == lv) for lv in levels],
        )
        for k in keys
    ]
    low = math.floor(min(min(s[2]) for s in series) * 10) / 10
    return _line_chart(
        theme,
        "Robustness to noisy review labels",
        "Training labels flipped at random; AUPRC measured on untouched out-of-time labels",
        levels,
        series,
        x_label="share of training labels flipped",
        y_label="AUPRC",
        x_fmt=lambda v: f"{v:.0%}",
        y_range=(max(0.0, low - 0.1), 1.0),
        markers=True,
        x_ticks=levels,
    )


def _heatmap(results: dict[str, Any], theme: dict[str, Any]) -> _Svg:
    table = results["mechanism_recall_at_budget"]
    keys = [
        k
        for k in ("rules", "isolation_forest", "structured_lr", "text_lr", "graph_lr", "hgb", "fusion", "deep")
        if k in table
    ]
    mechanisms = [m for m in MECHANISM_NAMES if any(m in table[k] for k in keys)]
    left, top, cell_w, cell_h = 230, 116, 66, 34
    svg = _Svg(
        max(720, left + cell_w * len(mechanisms) + 30),
        top + cell_h * len(keys) + 52,
        theme,
        "Recall by planted mechanism",
    )
    svg.header(
        "Which planted mechanisms each method catches",
        "Recall within the top 10% of the review queue, by mechanism · mean over cohorts",
    )
    for j, mechanism in enumerate(mechanisms):
        words = MECHANISM_NAMES[mechanism].split(" ")
        lines = [words[0], " ".join(words[1:])] if len(words) > 1 else ["", words[0]]
        for k, line in enumerate(lines):
            if line:
                svg.text(
                    left + cell_w * j + cell_w / 2,
                    top - 26 + 14 * k,
                    line,
                    size=11,
                    color=theme["muted"],
                    anchor="middle",
                )
    ramp = theme["ramp"]
    for i, key in enumerate(keys):
        y = top + cell_h * i
        svg.text(
            left - 12,
            y + cell_h / 2 + 4,
            _label(results, key),
            size=12,
            anchor="end",
            weight=600 if key in OURS else 400,
        )
        for j, mechanism in enumerate(mechanisms):
            value = table[key].get(mechanism, float("nan"))
            x = left + cell_w * j
            if not math.isfinite(value):
                svg.rect(x + 1, y + 1, cell_w - 2, cell_h - 2, theme["grid"], rx=3)
                continue
            step = min(len(ramp) - 1, int(round(value * (len(ramp) - 1))))
            fill = ramp[step]
            svg.rect(x + 1, y + 1, cell_w - 2, cell_h - 2, fill, rx=3)
            light_fill = (step < 6) if theme is THEMES["light"] else (step >= 7)
            svg.text(
                x + cell_w / 2,
                y + cell_h / 2 + 4,
                f"{value:.0%}",
                size=11.5,
                anchor="middle",
                color="#0b0b0b" if light_fill else "#ffffff",
                weight=500,
            )
    svg.text(
        left,
        top + cell_h * len(keys) + 28,
        "darker = caught more often" if theme is THEMES["light"] else "brighter = caught more often",
        size=11,
        color=theme["muted"],
    )
    return svg


def _explanations(results: dict[str, Any], theme: dict[str, Any]) -> _Svg:
    hits = results["explanation_hit_rates"]
    faith = results["deletion_faithfulness"]
    svg = _Svg(780, 310, theme, "Explanation quality")
    svg.header(
        "Do explanations point at the real cause?",
        "Left: planted mechanism named by the top-1 / top-3 reasons (true positives in the top 10%). "
        "Right: deletion test.",
    )
    keys = [k for k in ("rules", "isolation_forest", "fusion") if k in hits]
    dark_blue, light_blue = (
        (theme["ramp"][9], theme["ramp"][3]) if theme is THEMES["light"] else (theme["ramp"][9], theme["ramp"][4])
    )
    x = svg.swatch(24, 80, dark_blue, "top-1 reason")
    svg.swatch(x, 80, light_blue, "any of top-3 reasons")
    left, top, plot_w = 140, 104, 170
    for i, key in enumerate(keys):
        y = top + i * 62
        svg.text(
            left - 10,
            y + 22,
            _label(results, key).replace(" + robust-z", "").replace(" (11 LFs, noisy-OR)", ""),
            size=12,
            anchor="end",
            weight=600 if key in OURS else 400,
        )
        for k, (name, color) in enumerate((("top1_hit_rate", dark_blue), ("top3_hit_rate", light_blue))):
            value = hits[key][name]
            svg.hbar(left, y + 6 + k * 20, plot_w * value, 16, color)
            svg.text(left + plot_w * value + 6, y + 19 + k * 20, f"{value:.0%}", size=11.5)
    svg.line(left, top, left, top + 62 * len(keys) - 10, theme["axis"])
    rl, rt, rw, note = 575, 124, 120, 410
    svg.text(note, rt - 20, "Mean drop in TaxGuard fusion score after removing…", size=12, color=theme["muted"])
    bars = [
        ("its top-3 reasons", faith["drop_top3_reasons"], theme["series"][0]),
        ("3 random features", faith["drop_random3_features"], theme["neutral"]),
    ]
    for i, (name, value, color) in enumerate(bars):
        y = rt + i * 48
        svg.text(rl - 10, y + 13, name, size=12, anchor="end")
        svg.hbar(rl, y + 2, rw * min(1.0, value / max(faith["base_score"], 1e-9)), 16, color)
        label = f"−{value:.3f}" if value >= 0.0005 else "≈ 0"
        svg.text(rl + rw * min(1.0, value / max(faith["base_score"], 1e-9)) + 6, y + 15, label, size=12, weight=600)
    svg.line(rl, rt - 4, rl, rt + 84, theme["axis"])
    svg.text(note, rt + 116, f"Mean score before removal: {faith['base_score']:.3f}.", size=11, color=theme["muted"])
    svg.text(
        note,
        rt + 132,
        f"Records falling below the review threshold: {faith['flipped_below_threshold_top3']:.0%}",
        size=11,
        color=theme["muted"],
    )
    svg.text(
        note,
        rt + 148,
        f"vs {faith['flipped_below_threshold_random3']:.0%} after removing random features.",
        size=11,
        color=theme["muted"],
    )
    return svg


FIGURES = {
    "leaderboard": _leaderboard,
    "review_budget": _budget,
    "mechanism_recall": _heatmap,
    "label_noise": _noise,
    "explanations": _explanations,
}


def render_all(results: dict[str, Any], directory: str | Path) -> list[Path]:
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, builder in FIGURES.items():
        if name == "label_noise" and len({row["noise"] for row in results.get("label_noise", [])}) < 2:
            continue
        for mode, theme in THEMES.items():
            path = out / f"{name}_{mode}.svg"
            builder(results, theme).save(path)
            written.append(path)
    return written
