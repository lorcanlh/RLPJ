"""主报告和补充实验图表共用的本地字体与绘图格式。"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

INK = "#14202B"
MUTED = "#526579"
ACCENT = "#007D77"
NEG = "#B4412F"
GRID = "#E6E2DA"
GOLD = "#B16A16"
DEFAULT_FONTS = Path(__file__).resolve().parents[1] / "report" / "fonts"


def use_report_fonts() -> None:
    """注册报告附带的两种字重。试排时可用 PJ_REPORT_FONT_DIR 指定本地字体目录。"""
    directory = Path(os.environ.get("PJ_REPORT_FONT_DIR", DEFAULT_FONTS)).resolve()
    family = "PJ Report Sans"
    for style, weight in (("Regular", 400), ("Bold", 700)):
        path = directory / f"NotoSansSC-{style}.ttf"
        if not path.is_file():
            raise FileNotFoundError(f"缺少报告字体 {path}")
        if not any(f.name == family and f.fname == str(path) for f in font_manager.fontManager.ttflist):
            # 使用项目专属字体族名，避免系统内的同名字体覆盖报告所附字形。
            font_manager.fontManager.ttflist.append(font_manager.FontEntry(
                fname=str(path), name=family, style="normal", variant="normal",
                weight=weight, stretch="normal", size="scalable",
            ))
    mpl.rcParams.update({
        "font.family": family, "font.size": 10,
        "font.weight": "normal", "text.color": INK,
        "axes.unicode_minus": True, "axes.axisbelow": True,
        "axes.labelsize": 10, "axes.labelcolor": INK, "axes.labelpad": 5,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.titlepad": 9, "axes.edgecolor": "#A0AAB0", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=[ACCENT, MUTED, NEG, GOLD]),
        "figure.titlesize": 12, "figure.titleweight": "bold",
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "xtick.major.pad": 4, "ytick.major.pad": 4,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "grid.color": GRID, "grid.linewidth": 0.7, "grid.alpha": 1.0,
        "legend.frameon": False, "legend.fontsize": 9.5, "legend.labelcolor": INK,
        "lines.linewidth": 1.8, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "figure.dpi": 140,
    })


def save_report_figure(fig, stem: str, directory: Path) -> None:
    """导出同一张图的 PNG 和矢量 PDF，不写入构建时间。"""
    fig.savefig(directory / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
