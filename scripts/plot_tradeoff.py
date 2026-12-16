"""从 results/tradeoff/points.csv 生成报告插图和离线交互图。

在项目根目录执行 python scripts/plot_tradeoff.py。图与页面共用同一份坐标、
标记和局部放大范围。页面的配对差区间取自 matched_speed.csv 和
results/replication/summary.json，三组结果分别显示。
"""
from __future__ import annotations

import base64
import csv
import html
import io
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
from fontTools import subset
from fontTools.ttLib import TTFont
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.path import Path as PlotPath
from matplotlib.transforms import Bbox

if __package__:
    from .report_plot_style import (
        ACCENT, DEFAULT_FONTS, GOLD, GRID, INK, MUTED, NEG, save_report_figure, use_report_fonts,
    )
else:
    from report_plot_style import (
        ACCENT, DEFAULT_FONTS, GOLD, GRID, INK, MUTED, NEG, save_report_figure, use_report_fonts,
    )

ROOT = Path(__file__).resolve().parents[1]
ALPHAS = (1.0, 0.5, 0.25, 0.1)
SPLITS = {"test": "原测试", "holdout": "复测"}
SETTINGS = {
    "iqn": ALPHAS, "mask": ALPHAS, "governor": (17.5, 22.5, 27.5),
    "matched": (None,), "ppo": (None,), "rule": (None,), "ddqn": (None,),
}
TITLES = {
    "iqn": "IQN", "mask": "IQN 加掩码", "governor": "车速阈值对照",
    "matched": "均速对照", "ppo": "PPO", "rule": "规则策略", "ddqn": "Double DQN",
}
COLORS = {
    "iqn": ACCENT, "mask": GOLD, "governor": "#4164A0", "matched": NEG,
    "ppo": "#79518A", "rule": INK, "ddqn": MUTED,
}
MARKERS = {"iqn": "o", "mask": "s", "governor": "^", "matched": "D", "ppo": "P", "rule": "*", "ddqn": "X"}
LINES = {"iqn": "-", "mask": "--", "governor": ":"}
REFERENCE = "iqn-0.25"


@dataclass(frozen=True)
class Point:
    split: str
    series: str
    setting: float | None
    mean_speed_ms: float
    crash_rate_pct: float
    n: int
    crashes: int | None
    speed_low_ms: float
    speed_high_ms: float
    crash_low_pct: float
    crash_high_pct: float
    episode_speed_sd_ms: float | None = None

    @property
    def id(self) -> str:
        return self.series if self.setting is None else f"{self.series}-{self.setting:g}"

    @property
    def xy(self):
        return self.mean_speed_ms, self.crash_rate_pct


def read_points(path: Path) -> dict[str, list[Point]]:
    """校验后再作图。保留零碰撞回合数和无实际计数的加权估计之间的区别。"""
    def integer(value):
        x = float(value)
        if not x.is_integer():
            raise ValueError(f"计数必须为整数，实际为 {value!r}")
        return int(x)

    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(Point.__annotations__) - {"episode_speed_sd_ms"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name} 缺少列 {sorted(missing)}")
        for line, row in enumerate(reader, 2):
            try:
                p = Point(
                    row["split"], row["series"], float(row["setting"]) if row["setting"] else None,
                    float(row["mean_speed_ms"]), float(row["crash_rate_pct"]), integer(row["n"]),
                    integer(row["crashes"]) if row["crashes"] else None,
                    float(row["speed_low_ms"]), float(row["speed_high_ms"]),
                    float(row["crash_low_pct"]), float(row["crash_high_pct"]),
                    float(row["episode_speed_sd_ms"]) if "episode_speed_sd_ms" in row else None,
                )
                key = (p.split, p.series, p.setting)
                if p.split not in SPLITS or p.setting not in SETTINGS.get(p.series, ()):
                    raise ValueError(f"未知测试集或策略设置 {key}")
                if key in rows:
                    raise ValueError(f"重复的策略设置 {key}")
                if p.n != (100 if p.series == "rule" else 300):
                    raise ValueError(f"样本数与实验设计不符 {p.n}")
                if p.episode_speed_sd_ms is not None and not 0 <= p.episode_speed_sd_ms < math.inf:
                    raise ValueError("回合均速标准差无效")
                if p.series == "matched":
                    if p.crashes is not None:
                        raise ValueError("均速对照为加权期望，不应填写碰撞回合数")
                elif (p.crashes is None or not 0 <= p.crashes <= p.n
                      or not math.isclose(p.crash_rate_pct, 100 * p.crashes / p.n, abs_tol=0.005)):
                    raise ValueError("碰撞回合数、总回合数与碰撞率不符")
                if not (0 <= p.mean_speed_ms < math.inf and 0 <= p.crash_rate_pct <= 100
                        and 0 <= p.speed_low_ms <= p.speed_high_ms < math.inf
                        and 0 <= p.crash_low_pct <= p.crash_high_pct <= 100):
                    raise ValueError("平均车速、碰撞率或区间端点无效")
                rows[key] = p
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path.name} 第 {line} 行存在错误，{exc}") from exc
    order = [(series, setting) for series, settings in SETTINGS.items() for setting in settings]
    try:
        return {s: [rows[s, name, value] for name, value in order] for s in SPLITS}
    except KeyError as exc:
        raise ValueError(f"{path.name} 中缺少策略设置 {exc}") from exc


def read_contrasts(path: Path, rows) -> dict:
    """差值的区间只取自配对重采样，不用两组各自的区间推算。"""
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            split = row["split"]
            if split == "trimmed":
                continue
            if split not in rows or split in result:
                raise ValueError(f"{path.name} 中的测试样本未知或重复，{split}")
            group = {p.id: p for p in rows[split]}
            target, control = group[REFERENCE], group["matched"]
            expected = {
                "n": target.n,
                "target_speed_ms": target.mean_speed_ms, "matched_speed_ms": control.mean_speed_ms,
                "target_crash_pct": target.crash_rate_pct, "matched_crash_pct": control.crash_rate_pct,
                "speed_delta_ms": target.mean_speed_ms - control.mean_speed_ms,
                "crash_delta_pp": target.crash_rate_pct - control.crash_rate_pct,
            }
            for key, value in expected.items():
                if not math.isclose(float(row[key]), value, abs_tol=1e-6):
                    raise ValueError(f"{path.name} 和 points.csv 不一致，{split} 的 {key}")
            result[split] = {}
            for metric, unit in [("speed", "ms"), ("crash", "pp")]:
                limits = [float(row[f"{metric}_{end}_{unit}"]) for end in ("low", "high")]
                if not all(map(math.isfinite, limits)) or limits[0] > limits[1]:
                    raise ValueError(f"{path.name} 的配对差区间无效，{split} 的 {metric}")
                result[split][metric] = limits
    if result.keys() != rows.keys():
        raise ValueError(f"{path.name} 缺少原测试或复测的配对差")
    return result


def repeated_comparisons(directory):
    """Use paired intervals from each experiment. Do not pool repeated models."""
    with (directory / "tradeoff/matched_speed.csv").open(encoding="utf-8-sig", newline="") as src:
        data = {row["split"]: row for row in csv.DictReader(src)}
    report = json.loads((directory / "replication/summary.json").read_text(encoding="utf-8"))
    data["independent"] = report["comparison"]
    panels = []
    for name, label in [*SPLITS.items(), ("independent", "新模型复核")]:
        row = data[name]
        if int(row["n"]) != 300 or row["split"] != name:
            raise ValueError(f"均速对照的样本不符，{name}")
        item = {"label": label}
        for metric, unit in [("speed", "ms"), ("crash", "pp")]:
            value = float(row[f"{metric}_delta_{unit}"])
            item[metric] = [value]
            for kind in ("", "refit_"):
                limits = [float(row[f"{kind}{metric}_{side}_{unit}"]) for side in ("low", "high")]
                if not all(map(math.isfinite, [value, *limits])) or limits[0] > limits[1]:
                    raise ValueError(f"均速对照的差值或区间无效，{name}")
                item[metric].append(limits)
        panels.append(item)
    return panels


def domains(rows):
    """两批测试使用相同的坐标刻度。局部范围包含两批均速对照和 IQN 的三个较小 α。"""
    all_points = [p for part in rows.values() for p in part]
    focus = [p for p in all_points if p.series == "matched" or
             (p.series in ("iqn", "mask") and p.setting <= 0.5)]

    def axes(points, x_step, y_step, y_top):
        lo = math.floor(min(p.mean_speed_ms for p in points) / x_step - 0.22)
        hi = math.ceil(max(p.mean_speed_ms for p in points) / x_step + 0.22)
        return {"x": [i * x_step for i in range(lo, hi + 1)], "y": list(range(0, y_top + 1, y_step))}

    maximum = max(p.crash_rate_pct for p in focus)
    y_step = next(step for step in (1, 2, 3, 4, 5, 10, 20, 25) if step * 5 >= maximum * 1.08)
    y_top = min(100, math.ceil(max(1, maximum * 1.08) / y_step) * y_step)
    return {"full": axes(all_points, 2, 20, 100), "zoom": axes(focus, 0.5, y_step, y_top)}


def inside(p, domain):
    return (domain["x"][0] <= p.mean_speed_ms <= domain["x"][-1]
            and 0 <= p.crash_rate_pct <= domain["y"][-1])


def marker_style(key):
    # 空心圆和较小的实心方块可以同时显示重合或接近的观测。
    hollow = key in ("iqn", "governor")
    return dict(
        color=COLORS[key], marker=MARKERS[key], markeredgewidth=1.4 if hollow else 0.5,
        markersize={"mask": 4.5, "iqn": 7, "rule": 10}.get(key, 6.5),
        markerfacecolor="none" if hollow else COLORS[key],
        markeredgecolor=COLORS[key] if hollow else "white",
    )


def label_points(ax, visible, zoom):
    """按实测字宽放置标签，避开坐标轴、数据点和先前的标签。"""
    renderer = ax.figure.canvas.get_renderer()
    scale = renderer.points_to_pixels(1)
    limits = ax.get_window_extent(renderer)
    marks = [ax.transData.transform(p.xy) for p in visible]
    curves = [line.get_path().transformed(line.get_transform()) for line in ax.lines
              if line.get_linestyle() != "None"]
    taken = [Bbox.from_bounds(x - 4 * scale, y - 4 * scale, 8 * scale, 8 * scale) for x, y in marks]
    leaders = []
    labels = []
    for p, (x, y) in zip(visible, marks):
        if p.series == "matched" and not zoom:
            continue  # 全图的图例已列出该标记，在局部图中直接标注。
        if p.series not in LINES:
            text = TITLES[p.series]
        elif p.series == "governor":
            text = f"{p.setting:g}"
        elif zoom or p.setting == 1:
            text = f"α={p.setting:g}"
        else:
            continue
        labels.append((p, x, y, text))
    labels.sort(key=lambda t: (t[0].series in LINES, t[0].id != REFERENCE, t[0].series == "mask"))
    size = 8.5
    for p, x, y, text in labels:
        width, height, _ = renderer.get_text_width_height_descent(text, FontProperties(size=size), False)
        w, h = width + 3 * scale, max(height, size * scale) + 2 * scale
        candidates = []
        for r in (6, 13, 23, 34):
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (1, 1), (-1, 1), (0, -1), (1, -1), (-1, -1)):
                cx, cy = x + dx * (w / 2 + r * scale), y + dy * (h / 2 + r * scale)
                box = Bbox.from_bounds(cx - w / 2, cy - h / 2, w, h)
                if not (limits.contains(*box.min) and limits.contains(*box.max)) or box.count_overlaps(taken):
                    continue
                leader = PlotPath([(x, y), (cx, cy)])
                if any(leader.intersects_bbox(b, filled=False) for b in taken[len(marks):]):
                    continue
                if any(line.intersects_bbox(box, filled=False) for line in leaders):
                    continue
                crossings = sum(curve.intersects_bbox(box, filled=False) for curve in curves)
                score = r * (1.3 if dx and dy else 1) + 9 * crossings
                candidates.append((score, cx, cy, box, leader, r >= 9 or bool(dx and dy)))
        if not candidates:
            continue
        _, cx, cy, box, leader, show_line = min(candidates, key=lambda item: item[0])
        taken.append(box)
        arrow = None
        if show_line:
            leaders.append(leader)
            arrow = dict(arrowstyle="-", color=COLORS[p.series],
                         lw=0.65, shrinkA=1, shrinkB=4, alpha=0.8)
        ax.annotate(text, xy=p.xy, xytext=((cx-x)/scale, (cy-y)/scale),
                    ha="center", va="center", textcoords="offset points",
                    color=COLORS[p.series], fontsize=size, arrowprops=arrow, zorder=10,
                    bbox=dict(facecolor="white", alpha=0.92, pad=0.4, edgecolor="none"))


def panel(ax, points, domain, zoom, zoom_domain):
    xt, yt = domain["x"], domain["y"]
    ax.set_xticks(xt, [f"{v:g}" for v in xt])
    ax.set_yticks(yt)
    ax.set_xlim(xt[0], xt[-1])
    # 预留刻度线以下的标签空间。碰撞率为零的点仍落在零刻度线上。
    ax.set_ylim(-yt[-1] * (0.165 if zoom else 0.055), yt[-1] * 1.025)
    ax.set_title("原测试的局部放大" if zoom else "原测试的全部设置", fontsize=10, pad=5)
    ax.set_xlabel("平均车速（m/s）", fontsize=9)
    ax.set_ylabel("碰撞率（%）", fontsize=9, labelpad=2)
    ax.tick_params(labelsize=8.5)
    ax.grid()
    if not zoom:
        left, right = zoom_domain["x"][0], zoom_domain["x"][-1]
        ax.add_patch(Rectangle((left, 0), right - left, zoom_domain["y"][-1],
                               ec="#8FABA9", facecolor="#EAF5F2", ls="--", lw=0.8, zorder=0))
    visible = [p for p in points if inside(p, domain)]
    for key, ls in LINES.items():
        # 先按参数顺序连线再裁剪。放大时不能把两个不相邻的参数值直接相连。
        group = [p for p in points if p.series == key]
        ax.plot(*zip(*(p.xy for p in group)), color=COLORS[key], ls=ls, lw=1.25, zorder=2)
    for p in visible:
        ax.plot(*p.xy, linestyle="none", **marker_style(p.series), zorder=4 if p.series == "mask" else 3)
    label_points(ax, visible, zoom)


def comparison_table(fig, rows):
    """上下两批结果分开报告，均速对照保留其实际的统计单位。"""
    def text(x, y, s, color=INK, weight="normal", anchor="left", size=9):
        fig.text(x, y, s, ha=anchor, va="center", color=color, weight=weight, fontsize=size)

    def rule(y):
        fig.add_artist(Line2D((0.017, 0.983), (y, y), transform=fig.transFigure, lw=0.8, color=GRID))

    rule(0.328)
    for x, s in [(0.023, "样本"), (0.132, "策略"), (0.348, "平均车速（m/s）"),
                 (0.58, "碰撞率（%）"), (0.815, "碰撞回合数 / 总数")]:
        text(x, 0.301, s, MUTED, "bold", size=8.5)
    rule(0.277)
    for index, (split, part) in enumerate(rows.items()):
        data = {p.id: p for p in part}
        for j, key in enumerate((REFERENCE, "matched")):
            y = 0.246 - index * 0.108 - j * 0.047
            p = data[key]
            if not j:
                text(0.023, y, SPLITS[split])
            text(0.132, y, "IQN  α=0.25" if not j else "均速对照", COLORS[p.series], "bold")
            for x, value, low, high in (
                (0.348, p.mean_speed_ms, p.speed_low_ms, p.speed_high_ms),
                (0.58, p.crash_rate_pct, p.crash_low_pct, p.crash_high_pct),
            ):
                text(x+0.05, y, f"{value:.2f}", anchor="right")
                text(x+0.062, y, f"[{low:.2f}, {high:.2f}]", MUTED, size=8.2)
            text(0.825, y, f"{p.crashes} / {p.n}" if p.crashes is not None else "加权期望")
        rule(y - 0.029)
    notes = (
        "车速阈值对照采用 α=1 的 IQN。本车纵向速度超过阈值时，将保持或加速指令改为减速。",
        "均速对照每回合按校准概率随机选择一次车速阈值。计算期望时先在配对单元内加权，再对 300 个单元取平均。",
        "方括号内为固定校准权重后，分别对训练种子和测试种子重采样所得的 95% 置信区间。",
    )
    for i, note in enumerate(notes):
        text(0.023, 0.026 - i * 0.036, note, MUTED, size=8.5)


def report_figure(rows, bounds, directory):
    use_report_fonts()
    fig = plt.figure(figsize=(7.1, 5.0))
    try:
        fig.suptitle("标准车流下的平均车速与碰撞率", y=1.0)
        keys = ["iqn", "mask", "governor", "matched"]
        handles = [Line2D([], [], **marker_style(k), ls=LINES.get(k, "none"), lw=1.3) for k in keys]
        fig.legend(handles, ["IQN", "IQN（仅测试时使用掩码）", "车速阈值对照（m/s）", "均速对照"],
                   loc="upper center", bbox_to_anchor=(0.5, 0.952), fontsize=8.8,
                   handletextpad=0.4, columnspacing=1.3, ncols=4)
        for i, view in enumerate(("full", "zoom")):
            ax = fig.add_axes((0.085 + i * 0.493, 0.451, 0.395, 0.39))
            panel(ax, rows["test"], bounds[view], i == 1, bounds["zoom"])
        comparison_table(fig, rows)
        save_report_figure(fig, "tradeoff", directory)
    finally:
        plt.close(fig)


# 页面不依赖网络或外部字体。保留全部坐标与区间，显示时才对数值取近似值。
PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>标准车流下的平均车速与碰撞率 · 高速公路换道决策</title>
<style>
@font-face{font-family:PJ;src:url(data:font/woff;base64,__REGULAR__) format('woff');font-weight:400}
@font-face{font-family:PJ;src:url(data:font/woff;base64,__BOLD__) format('woff');font-weight:700}
:root{--ink:#14202b;--muted:#526579;--accent:#007d77;--soft:#e5f4f0;--line:#d8e0df;
  --paper:#f7f8f5;--white:#fff;--grid:#e3e9e7;--frame:clamp(14px,3.8vw,52px);
  font:16px/1.62 PJ,"PingFang SC","Microsoft Yahei",sans-serif;color:var(--ink);background:var(--paper)}
*{box-sizing:border-box}
body,h1,h2,p,figure{margin:0}
html{border-top:5px solid var(--ink)}
body:before{content:"";position:absolute;top:0;left:0;height:5px;width:19%;background:var(--accent)}
body{max-width:1300px;margin:auto;padding:clamp(19px,3.4vw,42px) var(--frame) 22px}
strong,b,h1,h2,th,summary{font-weight:700}
header,.tools,.legend,.pill,.eyebrow,.split,.delta,.option,.chartcap{display:flex;align-items:center}
header,.tools,.delta,.chartcap{justify-content:space-between;gap:12px}
header{align-items:flex-end;margin-bottom:23px}
.eyebrow{color:var(--accent);font-weight:700;font-size:14px;gap:9px;letter-spacing:.035em}
.eyebrow svg{width:43px;height:20px}
h1{font-size:clamp(23px,3.1vw,38px);letter-spacing:-.025em;line-height:1.28;margin-top:.32em}
h2{font-size:19px;line-height:1.45}
button,select{color:inherit;font:inherit;border:1px solid var(--line);background:var(--white);
 border-radius:7px;padding:6px 12px;min-height:42px;cursor:pointer;font-size:14px}
button:hover,select:hover{background:var(--soft)}
:focus-visible{outline:3px solid #08716b;outline-offset:3px}
.split{border-radius:9px;padding:3px;align-self:center;background:#e6eae8}
.split button{font-weight:700;min-width:84px;border:0;background:transparent;color:var(--muted)}
.split button[aria-pressed=true]{color:white;background:var(--ink)}
.split button:hover:not([aria-pressed=true]){color:var(--accent)}
.board{display:grid;grid-template-columns:minmax(0,1fr) minmax(368px,35%);background:var(--white);
 border:1px solid var(--line);border-radius:13px;overflow:hidden}
figure,aside{min-width:0;padding:clamp(17px,2.12vw,28px)}
figure{display:flex;flex-direction:column}
small,.small,#status,.keys,.caption,footer{font-size:13px;color:var(--muted)}
.tools{flex-wrap:wrap;margin-bottom:7px}
#zoom{color:var(--accent);display:flex;align-items:center;gap:6px;white-space:nowrap;font-weight:700}
#zoom svg{width:16px;height:16px}
#zoom[aria-pressed=true]{background:var(--soft);border-color:var(--accent)}
#zoom[aria-pressed=true] #plus{display:none}
#area{position:relative;flex:auto;min-height:340px}
#plot{display:block;width:100%;height:100%;position:absolute;inset:0;overflow:visible}
#plot text{fill:var(--muted);font-size:13px}
#plot .axis{fill:var(--ink);font-size:14px}
#plot .label{font-size:13px;paint-order:stroke;stroke:white;stroke-width:4;stroke-linejoin:round}
#plot .badge{fill:#fff;font-weight:700;font-size:13px}
#plot g[data-key]{cursor:pointer}
#plot :is(.label,.flag){pointer-events:none}
#tip{position:absolute;z-index:3;pointer-events:none;border-radius:7px;background:var(--ink);color:white;
 box-shadow:0 2px 12px #16273918;max-width:min(270px,95%);padding:11px 14px;line-height:1.7;font-size:13px}
#tip strong{display:block;font-size:14px}
#tip .sub{color:#c3dfdd;font-size:12px}
#tip[hidden]{display:none}
.legend{flex-wrap:wrap;gap:6px 20px;font-size:13px;margin:9px auto;justify-content:center}
.pill{gap:6px;white-space:nowrap}
.pill svg{width:25px;height:18px}
.chartcap{margin-top:7px;border-top:1px solid var(--grid);padding-top:10px;align-items:flex-start}
.keys{flex:1}
#status{white-space:nowrap}
aside{border-left:1px solid var(--line);background:#fbfcfa}
.option{margin:13px 0;gap:9px}
.option .letter{flex:0 0 24px}
.letter{display:inline-grid;place-items:center;font:700 13px PJ,sans-serif;width:24px;height:24px;border-radius:6px;background:var(--ink);color:#fff}
select{display:block;width:100%;min-width:0}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th{text-align:left}
#pair{table-layout:fixed;margin-top:14px}
#pair th:first-child{width:25%}
#pair td,#pair th{padding:8px 3px;text-align:right;vertical-align:top}
#pair th:first-child{text-align:left;padding-left:0;color:var(--muted);font-size:13px;font-weight:400}
#pair td:last-child,#pair th:last-child{padding-right:0}
#pair tr{border-bottom:1px solid var(--line)}
#pair .num{font-size:clamp(19px,1.7vw,23px);font-weight:700;line-height:1.28}
#pair small{display:block;font-size:12px;line-height:1.7;white-space:nowrap}
#pair .colkey{font-size:13px;font-weight:700}
#pair .colkey svg{width:19px;height:16px;vertical-align:middle}
#pair .count{font-size:14px;font-weight:700}
.delta{align-items:flex-start;gap:5px;margin:16px 0 9px}
.delta p{flex:1}
.delta b{display:block;font-size:21px;line-height:1.45;white-space:nowrap}
.delta span{font-weight:400;font-size:15px}
.delta .interval{font-size:12px;line-height:1.7}
.delta small{display:block;font-size:12px}
#annotation{border-top:1px solid var(--line);padding-top:10px}
#annotation:empty{display:none}
.dataset,.methods{border-bottom:1px solid var(--line)}
#repeats .tools{gap:8px;margin-bottom:13px}
#repeats .tools p{max-width:62ch}
#repeats button{padding:6px 11px}
#studies{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:10px 0}
.study{padding:14px 19px 8px;background:white;border:1px solid var(--line);border-radius:9px;break-inside:avoid}
.study h2{font-size:17px}
.study .comparison{display:grid;grid-template-columns:84px minmax(0,1fr);align-items:center;gap:4px;font-size:14px}
.study .estimate{font-variant-numeric:tabular-nums;padding:8px 0 0}
.study .estimate span{color:var(--muted)}
.study .estimate small{float:right;font-size:13px}
.study .rail{height:31px;position:relative;display:block}
.study .rail:before,.study .zero,.study .limits,.study .value{content:"";position:absolute;display:block;top:50%}
.study .rail:before{border-top:1px solid var(--grid);width:100%}
.study .zero{height:100%;transform:translateY(-50%);border-left:1px dashed var(--muted)}
.study .limits{height:9px;border-inline:2px solid var(--accent);transform:translateY(-50%)}
.study .limits:before{content:"";position:absolute;left:0;right:0;top:3px;border-top:3px solid var(--accent)}
.study .value{width:11px;height:11px;border-radius:50%;background:var(--accent);transform:translate(-50%,-50%);box-shadow:0 0 0 2px white}
.study .scale{position:relative;display:flex;justify-content:space-between;color:var(--muted);font-size:12px}
.study .scale span{position:absolute;transform:translateX(-50%)}
#weight-note{padding:0 0 16px}
@media(max-width:980px){#studies{grid-template-columns:1fr}}
@media(max-width:520px){
 #repeats .tools{display:block}
 #repeats .split{display:inline-flex;margin-top:8px}
 .study{padding:14px 10px}
 .study .comparison{grid-template-columns:68px minmax(0,1fr);font-size:13px}
 .study .estimate small{font-size:12px}
 #repeats button{padding:5px 9px;font-size:13px}
}
@media(max-width:360px){.study .estimate small{display:block;float:none}}
summary{font-size:17px;cursor:pointer;padding:18px 0;color:var(--ink)}
summary::marker{color:var(--accent)}
summary:hover{color:var(--accent)}
#all{margin:0 0 17px}
#all td,#all th{font-weight:400;padding:9px 11px;border-bottom:1px solid var(--grid);text-align:right}
#all th:first-child{text-align:left}
#all thead th{color:var(--muted);font-size:13px}
#all tbody tr:hover{background:var(--soft)}
#all button{display:inline-flex;align-items:center;gap:6px;background:transparent;min-height:32px;padding:0;border:0;text-align:left}
#all button:hover{text-decoration:underline}
#all svg{width:20px;height:18px;flex-shrink:0}
#all .selected{background:#eaf3f0}
#all small{display:inline-block;min-width:110px}
.info{display:grid;grid-template-columns:1fr 1fr;gap:18px 34px;margin-bottom:20px}
.info h2{font-size:15px;margin-bottom:2px}
.info p,.caption{color:var(--muted);font-size:14px;line-height:1.82}
footer{padding-top:16px;word-break:break-word}
footer code{font:inherit}
.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap}
@media(max-width:1000px){
 .board{grid-template-columns:minmax(0,1fr) 350px}
 .legend{gap:6px 12px}
 #all small{display:block;min-width:0}
}
@media(min-width:841px) and (max-height:815px){
 body{padding-top:17px}
 h1{font-size:30px;margin-top:4px}
 header{margin-bottom:16px}
 figure,aside{padding:16px 20px}
 .option{margin:9px 0}
 #area{min-height:290px}
 #pair{margin-top:7px}
 #pair td,#pair th{padding-block:5px}
 .delta{margin-top:11px}
 #annotation{padding-top:8px;line-height:1.5}
}
@media(max-width:840px){
 .board{grid-template-columns:minmax(0,1fr)}
 #area{min-height:clamp(300px,61vw,385px)}
 .selectors{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:13px}
 aside{border-top:1px solid var(--line);border-left:none}
 .option{min-width:0;margin-bottom:0}
 .info{grid-template-columns:1fr}
 .delta p{flex:0 1 50%}
 #pair small{font-size:13px}
}
@media(max-width:620px){
 header{align-items:flex-start;flex-direction:column;gap:14px;margin-bottom:15px}
 .split{align-self:stretch}
 .split button{min-width:0;flex:1}
 .eyebrow{font-size:13px}
 figure,aside{padding:14px}
 .tools{margin-bottom:2px}
 .tools h2{font-size:16px}
 #area{min-height:294px}
 .keys,.legend,#status{font-size:12px}
 .legend{margin:8px auto 4px;gap:5px 12px;justify-content:flex-start}
 .pill{gap:3px}
 .pill svg{width:21px}
 .chartcap{flex-wrap:wrap}
 .chartcap .keys{flex-basis:100%}
 #status{display:none}
 #plot text,#plot .label{font-size:12px}
 #plot .axis{font-size:13px}
 .selectors{display:block}
 .option{margin-top:9px}
 #pair{margin-top:5px}
 #pair .num{font-size:19px}
 #pair small{font-size:11px}
 #pair .count{font-size:13px}
 .delta b{font-size:19px}
 .delta span{font-size:13px}
 #all,#all tbody,#all tr,#all td,#all th{display:block}
 #all tr{margin-bottom:9px;padding:9px 12px;background:white;border:1px solid var(--line);border-radius:7px}
 #all td,#all th{padding:3px 0;border:none}
 #all thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
 #all td:before{content:attr(data-label);float:left;font-size:13px;color:var(--muted)}
 #all small{display:inline-block;margin-left:6px;font-size:12px}
 #all button{font-weight:700;min-height:42px}
 #zoom{font-size:13px;padding:6px 9px}
}
@media(max-width:365px){
 h1{font-size:21px}
 figure,aside{padding:12px}
 #pair th:first-child{width:24%}
 #pair small{font-size:10px}
 .delta b{font-size:17px}
 .delta span{font-size:12px}
 .delta .interval{font-size:11px}
 .tools h2{font-size:15px}
 #zoom{padding:5px 7px}
 #zoom svg{display:none}
 #plot .label{font-size:11px}
}
@media print{
 html{border-top:0}
 body{padding:0}
 .board{display:block}
 #area{height:320px}
 #zoom,.keys,footer,.split button:not([aria-pressed=true]),#tip{display:none}
 aside{border-left:0;border-top:1px solid var(--line)}
 .delta{margin-bottom:0}
 .split,.split button[aria-pressed=true]{background:none;color:var(--ink)}
 figure,aside,#all tr,.info section{break-inside:avoid}
}
</style>
</head>
<body>
<header>
 <div>
  <div class="eyebrow">
   <svg viewBox="0 0 48 21" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2">
    <path d="M0 4H15C23 4 25 14 34 14H48M0 16H15C23 16 25 6 34 6H48"/>
    <path d="M0 10H48" stroke-dasharray="4 4" opacity=".5"/>
   </svg>
   高速公路换道决策 · 补充实验
  </div>
  <h1>标准车流下的平均车速与碰撞率</h1>
 </div>
 <div class="split" role="group" aria-label="选择测试样本">
  <button type="button" data-split="test" aria-pressed="true">原测试</button>
  <button type="button" data-split="holdout" aria-pressed="false">复测</button>
 </div>
</header>
<main>
<div class="board">
 <figure>
  <div class="tools">
   <div><h2 id="chart-title">各策略的测试结果</h2><small id="sample"></small></div>
   <button type="button" id="zoom" aria-pressed="false">
    <svg viewBox="0 0 22 22" stroke="currentColor" stroke-width="2" fill="none" aria-hidden="true">
      <circle cx="9" cy="9" r="7"/><path d="M14 14L21 21M5 9H13"/><path id="plus" d="M9 5V13"/>
    </svg>
    <span id="view">局部放大</span>
   </button>
  </div>
  <div id="area">
   <svg id="plot" tabindex="0" role="group" aria-labelledby="chart-title" aria-describedby="keys"></svg>
   <div id="tip" role="status" hidden></div>
  </div>
  <div class="legend" id="legend"></div>
  <figcaption class="chartcap">
   <span class="keys" id="keys">点击图中的点可更换 B。用 Tab 键选中图表后，按方向键查看各点，按回车键选择。</span>
   <span id="status"></span>
  </figcaption>
 </figure>
 <aside aria-labelledby="pair-title">
  <h2 id="pair-title">两种设置的比较</h2>
  <div class="selectors">
   <label class="option"><span class="letter">A</span><select id="pick-a" aria-label="选择设置 A"></select></label>
   <label class="option"><span class="letter">B</span><select id="pick-b" aria-label="选择设置 B"></select></label>
  </div>
  <table id="pair" aria-label="两种设置的平均车速、碰撞率和统计单位"></table>
  <div class="delta" aria-live="polite" aria-atomic="true" id="delta"></div>
  <p class="small" id="annotation"></p>
 </aside>
</div>
<details class="methods" id="repeats" open>
 <summary>三组均速对照的结果</summary>
 <div class="tools">
   <p class="caption">差值为 IQN（α = 0.25）减去均速对照。圆点表示差值，横线表示 95% 置信区间。原测试和复测使用相同的三个模型。第三组重新训练了三个模型，另取两批车流校准和测试。</p>
   <div class="split" role="group" aria-label="均速对照的校准方式">
    <button type="button" data-fit="1" aria-pressed="true">固定校准概率</button>
    <button type="button" data-fit="2" aria-pressed="false">重新估计概率</button>
   </div>
 </div>
 <div id="studies" aria-live="polite"></div>
 <p class="caption" id="weight-note"></p>
</details>
<details class="dataset" id="records">
 <summary id="table-title">全部设置的数值与区间</summary>
 <p class="caption">点击策略名称可将其选为 B。方括号内为各项估计的 95% 置信区间。</p>
 <table id="all" aria-labelledby="table-title">
  <thead><tr><th scope="col">策略设置</th><th scope="col">平均车速（m/s）</th>
  <th scope="col">碰撞率（%）</th><th scope="col">碰撞回合数 / 总回合数</th></tr></thead>
  <tbody id="table-body"></tbody>
 </table>
</details>
<details class="methods">
 <summary>实验设计与统计方法</summary>
 <div class="info">
  <section><h2>测试样本</h2><p>每批有 100 个测试种子。学习策略在 3 个训练种子下各测试 100 个回合，规则策略测试 100 个回合。图中的 PPO 和 Double DQN 均采用分项奖励。每个回合先对各决策步的纵向车速求平均，再对回合等权平均。碰撞率为发生碰撞的回合所占的比例。</p></section>
  <section><h2>IQN 与动作掩码</h2><p>α 决定估计动作价值时使用的分位区间。α 为 1 时，按期望回报选择动作。α 为 0.25 时，按最低四分之一回报的均值选择动作。掩码组仅在测试时排除不满足车道边界、净距和预计碰撞时间要求的动作。</p></section>
  <section><h2>车速阈值对照</h2><p>固定 IQN 的参数并取 α = 1。当本车纵向速度超过阈值时，将保持或加速指令改为减速，换道指令不变。三个阈值分别为 17.5、22.5 和 27.5 m/s。连线只连接同一策略在不同参数下的结果。</p></section>
  <section><h2>均速对照</h2><p>用独立的校准种子 40000–40099 分别为三个模型确定各方案的概率，使平均车速接近 IQN 在 α = 0.25 时的平均车速。候选方案为不干预或使用上述三个车速阈值之一。每回合开始时按这些概率随机选择一次方案。</p></section>
  <section><h2>均速对照的统计单位</h2><p>每个训练种子与每个测试种子组成一个配对单元。先在各单元内按校准概率对不同方案的结果加权，再对 300 个单元取平均，得到期望值。计算回合均速的标准差时，分别对回合均速及其平方加权，再按总体标准差的公式计算。</p></section>
  <section><h2>95% 置信区间</h2><p>对训练种子和测试种子进行 10,000 次双向重采样，取 2.5% 和 97.5% 分位数。规则策略只对测试种子重采样，均速对照的权重保持固定。仅 IQN（α = 0.25）与均速对照的比较另列配对差的区间。碰撞回合很少或为零时，区间不能作为安全保证。</p></section>
 </div>
</details>
</main>
<footer>数据来源为 <code>results/tradeoff/points.csv</code>__CONTRAST_SOURCE__，新模型的结果见 <code>results/replication/summary.json</code>。比较栏先按原始数值计算差值，再对结果取近似值。</footer>
<noscript>查看交互图时需要启用 JavaScript。</noscript>
<script id="points" type="application/json">__DATA__</script>
<script>
'use strict';
const byId = id => document.getElementById(id);
const {rows, bounds, titles, colors, splits, contrasts, repeats} = JSON.parse(byId('points').textContent);
const plot = byId('plot'), area = byId('area'), tip = byId('tip');
const picks = [byId('pick-a'), byId('pick-b')];
const choices = ['iqn-0.25', 'matched'];
let split = 'test', zoom = false, marks = [], cursor = -1;
const series = ['iqn','mask','governor'];
const dashes = {iqn:'', mask:'7 5', governor:'2 4'};
const fmt = value => value.toFixed(2);
// Both choices use the same axes. Only the uncertainty in calibration changes.
function showStudies(fit) {
  const number=x=>fmt(x).replace('-', '−');
  const out=byId('studies');
  out.replaceChildren();
  for(const [key,heading,unit] of [['speed','平均车速差（m/s）',0.25],['crash','碰撞率差（百分点）',5]]){
    const all=repeats.flatMap(r=>r[key].flat());
    const low=unit*Math.floor(Math.min(-unit,...all)/unit);
    const high=unit*Math.ceil(Math.max(unit,...all)/unit);
    const x=v=>(v-low)/(high-low)*100+'%';
    const section=document.createElement('section');
    section.className='study';
    section.innerHTML='<h2>'+heading+'</h2>';
    for(const row of repeats){
      const center=row[key][0], [a,b]=row[key][fit];
      const note=a<=0&&b>=0?'包含零':b<0?'低于零':'高于零';
      section.insertAdjacentHTML('beforeend',
        '<div class="comparison"><b>'+row.label+'</b><div class="estimate"><small>'+note+'</small>'+
        '<strong>'+difference(center)+'</strong> <span>['+number(a)+', '+number(b)+']</span>'+
        '<div class="rail" aria-hidden="true"><i class="zero" style="left:'+x(0)+'"></i>'+
        '<i class="limits" style="left:'+x(a)+';width:'+((b-a)/(high-low)*100)+'%"></i>'+
        '<i class="value" style="left:'+x(center)+'"></i></div></div></div>');
    }
    section.insertAdjacentHTML('beforeend','<div class="comparison"><div></div><div class="scale">'+
      String(low).replace('-','−')+'<span style="left:'+x(0)+'">0</span><div>'+high+'</div></div></div>');
    out.appendChild(section);
  }
  byId('weight-note').textContent=fit===1?
    '每组有 300 对回合。固定校准得到的选档概率，分别对训练种子和测试种子重采样。':
    '每次重采样时，另从 100 组校准车流中有放回地抽取 100 组，重新确定各个模型的减速阈值和选档概率。';
  document.querySelectorAll('[data-fit]').forEach(b=>b.setAttribute('aria-pressed',Number(b.dataset.fit)===fit));
}
document.querySelectorAll('[data-fit]').forEach(b=>b.addEventListener('click',()=>showStudies(Number(b.dataset.fit))));
showStudies(1);
const current = id => rows[split].find(p => p.id === id);
function label(p) {
  if (p.series === 'governor') return titles[p.series] + ' · ' + p.setting + ' m/s';
  if (p.setting !== null) return titles[p.series] + ' · α = ' + p.setting;
  return titles[p.series];
}
function count(p) {
  return p.crashes === null ? '加权期望（' + p.n + ' 个配对单元）' : p.crashes + ' / ' + p.n;
}
function difference(value) {
  if (!value) return '0.00';
  const abs = Math.abs(value);
  return (value < 0 ? '−' : '+') + (abs < 0.005 ? abs.toPrecision(2) : fmt(abs));
}
function ci(p, metric) {
  const unit = metric === 'speed' ? '_ms' : '_pct';
  return '[' + fmt(p[metric+'_low'+unit]) + ', ' + fmt(p[metric+'_high'+unit]) + ']';
}

// 图例、数据点和比较栏使用同一组颜色与形状。
function symbol(key) {
  const shape = {
    iqn:'<circle r="7" fill="none" stroke="currentColor" stroke-width="2.6"/>',
    mask:'<rect x="-4.5" y="-4.5" width="9" height="9"/>',
    governor:'<path d="M0 -7L7 6H-7Z" fill="none" stroke="currentColor" stroke-width="2.3"/>',
    matched:'<path d="M0 -8L8 0L0 8L-8 0Z"/>',
    ppo:'<path d="M-3 -7H3V-3H7V3H3V7H-3V3H-7V-3H-3Z"/>',
    rule:'<path d="M0 -9L2.5 -3L9 -2.5L4 2L5.5 8L0 4.5L-5.5 8L-4 2L-9 -2.5L-2.5 -3Z"/>',
    ddqn:'<path d="M-7 -4L-4 -7L0 -3L4 -7L7 -4L3 0L7 4L4 7L0 3L-4 7L-7 4L-3 0Z"/>'
  };
  return '<g fill="currentColor" color="'+colors[key]+'">'+shape[key]+'</g>';
}
function icon(key, line=false) {
  const segment = line && series.includes(key)
    ? '<path d="M-13 0H13" stroke="'+colors[key]+'" stroke-width="1.8" stroke-dasharray="'+dashes[key]+'"/>' : '';
  return '<svg aria-hidden="true" viewBox="-14 -10 28 20">'+segment+symbol(key)+'</svg>';
}
const svg = (name, attrs, parent=plot, text=null) => {
  const el = document.createElementNS('http://www.w3.org/2000/svg', name);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  if (text !== null) el.textContent = text;
  parent.appendChild(el);
  return el;
};
function drawLabels(width, left, top, right, bottom) {
  const taken = marks.map(p => [p.x-8,p.y-8,p.x+8,p.y+8]);
  const overlaps = (a,b) => a[0]<b[2] && a[2]>b[0] && a[1]<b[3] && a[3]>b[1];
  const labels = svg('g', {class:'flag', 'aria-hidden':'true'});
  const priority = p => choices.includes(p.id) ? 0 : (series.includes(p.series) ? 2 : 1);
  for (const {point:p,x,y} of [...marks].sort((a,b) => priority(a.point)-priority(b.point))) {
    const pick = choices.indexOf(p.id);
    let name;
    if (pick >= 0) name = pick === 0 ? 'A' : 'B';
    else if (!series.includes(p.series)) name = titles[p.series];
    else if (width < 435) continue;
    else if (p.series === 'governor') name = p.setting + ' m/s';
    else if (zoom || p.setting === 1) name = 'α='+p.setting;
    else continue;
    const text = svg('text',{class:pick >= 0 ? 'badge' : 'label','text-anchor':'middle'},labels,name);
    const w = pick >= 0 ? 24 : text.getComputedTextLength()+8, h=23;
    const options = [[1,0],[-1,0],[0,-1],[0,1],[1,-1],[-1,-1],[1,1],[-1,1]];
    let loc;
    search: for (const r of [10,21,36,52,71]) {
      for (const [dx,dy] of options) {
        const cx=x+dx*(r+w/2), cy=y+dy*(r+h/2);
        const test=[cx-w/2,cy-h/2,cx+w/2,cy+h/2];
        if (test[0]<left || test[2]>right || test[1]<top || test[3]>bottom || taken.some(b=>overlaps(b,test))) continue;
        loc={cx,cy,test,r};
        break search;
      }
    }
    if (!loc) {text.remove();continue;}
    const {cx,cy,test,r}=loc;
    taken.push(test);
    if (pick>=0 || r>10) {
      const len=Math.hypot(cx-x,cy-y);
      svg('line',{x1:x+8*(cx-x)/len, y1:y+8*(cy-y)/len, x2:cx,y2:cy,
                  stroke:colors[p.series], 'stroke-width':1.2},labels);
    }
    if (pick>=0) svg('rect',{x:cx-w/2,y:cy-h/2,width:w,height:h,rx:5,fill:colors[p.series]},labels);
    else text.style.fill=colors[p.series];
    text.setAttribute('x',cx);
    text.setAttribute('y',cy+4.4);
    labels.appendChild(text);
  }
}
function hideTip() {
  tip.hidden = true; cursor = -1;
  byId('halo')?.setAttribute('visibility','hidden');
}
function showTip(i) {
  if (i<0 || i>=marks.length) return;
  cursor=i;
  const {point:p,x,y}=marks[i], halo=byId('halo');
  halo.setAttribute('cx',x); halo.setAttribute('cy',y);
  halo.setAttribute('visibility','visible');
  tip.innerHTML='<strong>'+label(p)+'</strong>'+fmt(p.mean_speed_ms)+' m/s　'+fmt(p.crash_rate_pct)+'%'+
    '<div class="sub">'+(p.crashes===null ? count(p) : '碰撞回合数 / 总回合数　'+count(p))+'</div>'+
    (p.episode_speed_sd_ms===null?'':'<div class="sub">回合均速的标准差　'+fmt(p.episode_speed_sd_ms)+' m/s</div>');
  tip.hidden=false;
  const w=tip.offsetWidth, h=tip.offsetHeight;
  tip.style.left=Math.max(0,Math.min(area.clientWidth-w, x-w/2))+'px';
  tip.style.top=(y-h-16>0 ? y-h-16 : y+16)+'px';
}
function paint() {
  const active=marks[cursor]?.point.id;
  hideTip();
  const width=area.clientWidth, height=area.clientHeight;
  if (!width || !height) return;
  const domain=bounds[zoom?'zoom':'full'], xs=domain.x, ys=domain.y;
  const left=width<400?32:42, right=width-14, top=38, bottom=height-50;
  const X=v=>left+(v-xs[0])*(right-left)/(xs.at(-1)-xs[0]);
  const Y=v=>bottom-v*(bottom-top)/ys.at(-1);
  plot.setAttribute('viewBox','0 0 '+width+' '+height);
  plot.replaceChildren();
  svg('title',{},plot,splits[split]+'中各设置的平均车速与碰撞率');
  const clip=svg('clipPath',{id:'range'},svg('defs',{}));
  svg('rect',{x:left,y:top,width:right-left,height:bottom-top},clip);
  const zoomBox=bounds.zoom;
  if (!zoom) svg('rect',{x:X(zoomBox.x[0]),y:Y(zoomBox.y.at(-1)),
    width:X(zoomBox.x.at(-1))-X(zoomBox.x[0]),height:bottom-Y(zoomBox.y.at(-1)),
    fill:'#eaf5f2',stroke:'#8faba9','stroke-dasharray':'5 4'});
  for (const tick of ys) {
    svg('line',{x1:left,x2:right,y1:Y(tick),y2:Y(tick),stroke:tick===0?'#bac6c6':'var(--grid)'});
    svg('text',{x:left-9,y:Y(tick)+4,'text-anchor':'end'},plot,tick);
  }
  const step=Math.max(1,Math.ceil((xs.length-1)*37/(right-left)));
  xs.forEach((tick,i)=>{
    if (i%step!==0 && i!==xs.length-1) return;
    svg('line',{x1:X(tick),x2:X(tick),y1:top,y2:bottom,stroke:'var(--grid)'});
    svg('text',{x:X(tick),y:bottom+22,'text-anchor':'middle'},plot,tick);
  });
  svg('text',{x:left,y:15,class:'axis'},plot,'碰撞率（%）');
  svg('text',{x:(left+right)/2,y:height-3,class:'axis','text-anchor':'middle'},plot,'平均车速（m/s）');
  const curves=svg('g',{'clip-path':'url(#range)'});
  for (const key of series) {
    const points=rows[split].filter(p=>p.series===key);
    const path=points.map(p=>X(p.mean_speed_ms)+','+Y(p.crash_rate_pct)).join(' ');
    svg('polyline',{points:path,fill:'none',stroke:colors[key],'stroke-width':2.3,
        'stroke-linejoin':'round','stroke-dasharray':dashes[key]},curves);
  }
  marks=rows[split].map(p=>({point:p,x:X(p.mean_speed_ms),y:Y(p.crash_rate_pct)}))
    .filter(({x,y})=>x>=left && x<=right && y>=top && y<=bottom);
  svg('circle',{id:'halo',r:12,fill:'none',stroke:'#14202b','stroke-width':1.7,visibility:'hidden'});
  for (const {point:p,x,y} of marks) {
    const mark=svg('g',{transform:'translate('+x+' '+y+')','data-key':p.id});
    mark.innerHTML='<circle r="14" fill="transparent"/>'+symbol(p.series);
  }
  drawLabels(width,left,top,right,bottom+8);
  const outside=choices.map((id,i)=>marks.some(m=>m.point.id===id)?'':(i===0?'A':'B')).filter(Boolean);
  byId('sample').textContent=outside.length?outside.join('、')+' 在放大范围外':
    '测试种子 '+(split==='test'?'20000–20099':'30000–30099');
  byId('status').textContent='显示 '+marks.length+' / '+rows[split].length+' 个点';
  byId('zoom').setAttribute('aria-pressed',zoom);
  byId('view').textContent=zoom?'查看全图':'局部放大';
  if (active) showTip(marks.findIndex(m=>m.point.id===active));
}
function deltaColumn(metric, value, pair) {
  const [title,unit]=metric==='speed'?['平均车速差','m/s']:['碰撞率差','个百分点'];
  let interval='';
  if (pair) {
    const [low,high]=pair[metric];
    const values=choices[0]==='matched'?[-high,-low]:[low,high];
    interval='<small class="interval">['+values.map(fmt).join(', ')+']</small>';
  }
  return '<p><small>'+title+'（A 减 B）</small><b>'+difference(value)+' <span>'+unit+'</span></b>'+interval+'</p>';
}
function updateComparison() {
  const selected=choices.map(current);
  picks.forEach((select,i)=>{select.value=choices[i];});
  const [a,b]=selected, ds=a.mean_speed_ms-b.mean_speed_ms, dr=a.crash_rate_pct-b.crash_rate_pct;
  const columns=fn=>selected.map(p=>'<td>'+fn(p)+'</td>').join('');
  const row=(name,content)=>'<tr><th scope="row">'+name+'</th>'+content+'</tr>';
  const metric=(value,ciText)=>'<span class="num">'+value+'</span><small>'+ciText+'</small>';
  const spread=a.episode_speed_sd_ms===null?'':row('回合均速<small>标准差</small>',
    columns(p=>'<span class="count">'+fmt(p.episode_speed_sd_ms)+'</span> m/s'));
  byId('pair').innerHTML='<thead><tr><th>指标</th>'+selected.map((p,i)=>'<th scope="col" class="colkey">'+
      icon(p.series)+' '+(i===0?'A':'B')+'</th>').join('')+'</tr></thead><tbody>'+
    row('平均车速<small>m/s</small>',columns(p=>metric(fmt(p.mean_speed_ms),ci(p,'speed'))))+
    row('碰撞率<small>%</small>',columns(p=>metric(fmt(p.crash_rate_pct)+'%',ci(p,'crash'))))+
    row('碰撞回合<small>/ 总回合</small>',columns(p=>p.crashes===null?
      '<span class="count">加权期望</span><small>'+p.n+' 个配对单元</small>':'<span class="count">'+count(p)+'</span>'))+
    spread+'</tbody>';
  const pair=choices.includes('iqn-0.25')&&choices.includes('matched')?contrasts[split]:null;
  byId('delta').innerHTML=deltaColumn('speed',ds,pair)+deltaColumn('crash',dr,pair);
  const notes=['方括号内为 95% 置信区间。'];
  if (spread) notes.push('标准差描述各回合平均车速的离散程度。');
  if (choices.includes('matched')) notes.push('均速对照按校准概率选择车速阈值。');
  if (pair) notes.push(pair.crash[0]<=0 && pair.crash[1]>=0 ?
    '碰撞率差的区间包含零。' : '碰撞率差的区间不包含零。');
  if (selected.some(p=>p.crashes===0)) notes.push('未观测到碰撞的组仍可能发生碰撞。');
  byId('annotation').textContent=notes.join('');
  byId('table-title').textContent=splits[split]+'的全部 '+rows[split].length+' 种设置';
  const body=byId('table-body');
  body.innerHTML=rows[split].map(p=>'<tr class="'+(choices.includes(p.id)?'selected':'')+'">'+
    '<th scope="row"><button type="button" data-id="'+p.id+'">'+icon(p.series)+label(p)+'</button></th>'+
    '<td data-label="车速（m/s）">'+fmt(p.mean_speed_ms)+' <small>'+ci(p,'speed')+'</small></td>'+
    '<td data-label="碰撞率（%）">'+fmt(p.crash_rate_pct)+' <small>'+ci(p,'crash')+'</small></td>'+
    '<td data-label="碰撞统计">'+count(p)+'</td></tr>').join('');
}
function change(which,id) {
  if (!current(id)) return;
  hideTip();
  if (choices[1-which]===id) choices.reverse();
  else choices[which]=id;
  if (zoom && !marks.some(m=>m.point.id===id)) zoom=false;
  updateComparison();
  paint();
}
function nearest(event) {
  const rect=plot.getBoundingClientRect();
  let best=-1, radius=event.pointerType==='touch'?20:14;
  marks.forEach(({x,y},i)=>{
    const distance=Math.hypot(event.clientX-rect.left-x,event.clientY-rect.top-y);
    if (distance<radius) {radius=distance;best=i;}
  });
  return best;
}
plot.addEventListener('pointermove',e=>{
  if (e.pointerType==='touch') return;
  const i=nearest(e);
  if (i<0) hideTip();
  else if (i!==cursor) showTip(i);
});
plot.addEventListener('click',e=>{
  const i=nearest(e);
  if (i<0) {hideTip();return;}
  const id=marks[i].point.id;
  change(1,id);
  showTip(marks.findIndex(m=>m.point.id===id));
});
plot.addEventListener('pointerleave',hideTip);
plot.addEventListener('blur',hideTip);
plot.addEventListener('keydown',e=>{
  if (e.key==='Escape') {hideTip();return;}
  if (e.key==='Enter' || e.key===' ') {
    e.preventDefault();
    if (cursor>=0) change(1,marks[cursor].point.id);
    return;
  }
  const delta={ArrowRight:1,ArrowDown:1,ArrowLeft:-1,ArrowUp:-1}[e.key];
  if (!delta) return;
  e.preventDefault();
  const i=cursor<0?(delta>0?0:marks.length-1):(cursor+delta+marks.length)%marks.length;
  showTip(i);
});
document.querySelectorAll('[data-split]').forEach(button=>{
  button.addEventListener('click',()=>{
    split=button.dataset.split;
    document.querySelectorAll('[data-split]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.split===split));
    updateComparison();
    paint();
  });
});
byId('zoom').addEventListener('click',()=>{zoom=!zoom;paint();});
picks.forEach((select,index)=>{
  for (const p of rows.test) select.add(new Option(label(p),p.id));
  select.addEventListener('change',()=>change(index,select.value));
});
byId('table-body').addEventListener('click',event=>{
  const id=event.target.closest('button')?.dataset.id;
  if (!id) return;
  change(1,id);
  byId('pick-b').focus();
});
byId('legend').innerHTML=Object.entries(titles).map(([key,name])=>'<span class="pill">'+icon(key,true)+name+'</span>').join('');
updateComparison();
paint();
new ResizeObserver(paint).observe(area);
document.fonts.ready.then(paint);
</script>
<script id="font-license" type="text/plain">__LICENSE__</script>
</body>
</html>
"""


def webfont(path, page):
    """将页面所需的字形和字体许可一并放入 HTML，避免离线放映时换用系统字体。"""
    face = TTFont(path, recalcTimestamp=False)
    chars = {ord(ch) for ch in page if ch.isprintable()}
    missing = chars - face.getBestCmap().keys()
    if missing:
        raise ValueError(f"{path.name} 缺少字形 {''.join(map(chr, sorted(missing)))}")
    shrink = subset.Subsetter()
    shrink.populate(unicodes=chars)
    shrink.subset(face)
    face.flavor = "woff"
    buffer = io.BytesIO()
    face.save(buffer)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def interactive_page(rows, bounds, contrasts, repeats):
    data = {name: [dict(asdict(p), id=p.id) for p in points] for name, points in rows.items()}
    payload = dict(rows=data, bounds=bounds, colors=COLORS, titles=TITLES, splits=SPLITS, contrasts=contrasts, repeats=repeats)
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    document = PAGE.replace("__DATA__", text.replace("<", r"\u003c"))
    document = document.replace("__CONTRAST_SOURCE__", " 和 <code>results/tradeoff/matched_speed.csv</code>")
    fonts = Path(os.environ.get("PJ_REPORT_FONT_DIR", DEFAULT_FONTS))
    for weight in ("Regular", "Bold"):
        font = webfont(fonts / f"NotoSansSC-{weight}.ttf", document)
        document = document.replace(f"__{weight.upper()}__", font)
    license_text = (DEFAULT_FONTS / "OFL.txt").read_text(encoding="utf-8")
    return document.replace("__LICENSE__", html.escape(license_text, quote=False))


def generate(root=ROOT):
    inputs = root / "results" / "tradeoff"
    rows = read_points(inputs / "points.csv")
    contrasts = read_contrasts(inputs / "matched_speed.csv", rows)
    bounds = domains(rows)
    page = interactive_page(rows, bounds, contrasts, repeated_comparisons(root / "results"))
    directory = root / "report" / "figs"
    directory.mkdir(exist_ok=True, parents=True)
    report_figure(rows, bounds, directory)
    dest = root / "docs" / "tradeoff.html"
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    generate()
