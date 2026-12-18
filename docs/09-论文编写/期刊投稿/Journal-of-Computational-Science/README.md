# Journal of Computational Science 投稿包

依据 [Guide for Authors PDF](Guide%20for%20authors%20-%20Journal%20of%20Computational%20Science%20-%20ISSN%201877-7503%20_%20ScienceDirect.com%20by%20Elsevier.pdf)（网页打印时间：2026-12-08）整理。稿件类型按 **regular article** 准备；指南中的 6 页、20 条文献及 4 个图表上限仅适用于 Communications。

## 投稿文件

| 文件 | 用途 |
|---|---|
| [Manuscript.docx](submission/Manuscript.docx) | 单栏、可编辑正文；10 张正文表为 Word 表格，公式为 Word 数学对象 |
| [Supplementary_material.docx](submission/Supplementary_material.docx) | 附表 S1–S8，作为独立补充材料上传 |
| [Highlights.docx](submission/Highlights.docx) | 独立的 5 条 Highlights，每条不超过 85 个字符 |
| [Author_biography.docx](submission/Author_biography.docx) | 唯一作者的英文简介，少于 100 词 |
| [figures/](submission/figures/) | Figure 1–8 的独立矢量 PDF 图件和用于 Word 审阅的高清 PNG |
| [Supplementary_data.csv](submission/Supplementary_data.csv) | 图 2 的 40 组离散残差与误差坐标（Supplementary Data S1） |

Markdown 文件是编辑源稿；[render_submission_figures.py](render_submission_figures.py) 从实验数据重绘八幅图，[build_submission.py](build_submission.py) 将高清 PNG 插入 Word 主稿。图件的矢量 PDF 可单独用于投稿。PDF 指南是参考文件。

## 已按指南核对

- 英文摘要约 **238 词**，低于 250 词上限；6 个英文关键词位于要求的 1–7 个范围内。
- 正文为单栏 Word；表格与公式可编辑；8 幅图均以代码重绘为矢量 PDF 和 600 dpi PNG，并在正文引用。
- 参考文献按文内首次出现顺序编号，正文使用方括号，文末已改为期刊示例的基本著录格式。
- 补充材料在正文中逐表引用，文档内保留表题和解释；正文直接链接到 GitHub 固定版本 `5eb2f6c` 中的代码、配置、参考数据和结果。

## 作者已提供的信息与待核对处

通讯作者为黄宗兴（`zongxingh@163.com`）；单位采用数学学院英文网页的丹霞路 485 号、邮编 230000。作者已说明本人独立完成研究与写作、无基金、无利益冲突；主稿据此填写了单一作者的 CRediT、无资助及无利益冲突声明。指导老师邢燕未列为作者或致谢。

投稿系统的文件上传页提供两种利益冲突处理方式：上传声明文件，或勾选“无利益冲突”确认。作者已勾选后页面显示 **Confirmed**，该项无需再上传 `declarationStatement.docx`；此文件可留作记录。

正式提交前由作者核对科学内容、作者简介和声明。稿末的生成式 AI 使用说明披露 Codex 对稿件和绘图代码的辅助；八幅图由代码依据实验记录绘制，图注无需重复这段说明。
