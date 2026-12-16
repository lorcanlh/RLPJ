# TeX 编译与页面预览

项目报告已编译并生成逐页预览。

| 文档 | 页数 | 行宽超出次数 | 行内间距过大次数 |
|---|---:|---:|---:|
| 项目报告（`main.pdf`） | 40 | 0 | 0 |

表中两项排版统计分别对应 TeX 的 Overfull hbox 和 Underfull hbox。预览图用于检查文字裁切、图表位置、公式边界和空白页。

运行 `make report` 后可在 `results/page_previews` 目录内查看各页预览图，以及项目报告的缩略图汇总。
课堂正式放映使用 `slides/standalone.html`，课堂展示 PDF 为 `slides/classroom_slides.pdf`。
