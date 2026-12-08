# Journal of Computational Science 投稿包

依据 [Guide for Authors PDF](Guide%20for%20authors%20-%20Journal%20of%20Computational%20Science%20-%20ISSN%201877-7503%20_%20ScienceDirect.com%20by%20Elsevier.pdf)（网页打印时间：2026-12-08）整理。稿件类型按 **regular article** 准备；指南中的 6 页、20 条文献及 4 个图表上限仅适用于 Communications。

## 投稿文件

| 文件 | 用途 |
|---|---|
| [Manuscript.docx](submission/Manuscript.docx) | 单栏、可编辑正文；10 张正文表为 Word 表格，公式为 Word 数学对象 |
| [Supplementary_material.docx](submission/Supplementary_material.docx) | 附表 S1–S8，作为独立补充材料上传 |
| [Highlights.docx](submission/Highlights.docx) | 独立的 5 条 Highlights，每条不超过 85 个字符 |
| [figures/](submission/figures/) | Figure 1–8 的独立图件；Figure 1 为新绘流程示意，Figure 8 从附表 S8 的九组数值重新绘制 |

Markdown 文件是编辑源稿，由 [build_submission.py](build_submission.py) 生成上述 Word 文件。修改源稿后重新运行脚本并检查生成文件。PDF 指南是参考文件，无须上传到期刊系统。

## 已按指南核对

- 英文摘要约 **238 词**，低于 250 词上限；6 个英文关键词位于要求的 1–7 个范围内。
- 正文为单栏 Word；表格与公式可编辑；8 幅图另存为独立文件并在正文引用。
- 参考文献按文内首次出现顺序编号，正文使用方括号，文末已改为期刊示例的基本著录格式。
- 补充材料在正文中逐表引用，文档内保留表题和解释；代码、参考数据和预测数组的仓库版本固定为 `5eb2f6c`。

## 投稿前仍需作者填写和确认

1. 首页作者英文姓名、顺序、完整单位邮址和通讯作者邮箱；每位作者**不超过 100 词**的英文简介，以可编辑文件提交。
2. 基金与资助方作用、CRediT 作者贡献、利益冲突声明。期刊指南要求在投稿系统完成利益冲突声明工具并上传生成的 `.doc/.docx`；真实内容须由作者确认。
3. 核对文末生成式 AI 使用声明的具体工具、用途和作者审核情况；作者确认后移除方括号提示。
4. 在投稿系统提供研究数据链接，并确认 GitHub 固定版本中的数据满足期刊 Option C 的存储要求。若有不能分享的数据，按系统要求解释原因。
5. 检查独立图件的清晰度、颜色与版权。Figure 2、3、5、6、7 是现有栅格图件；若编辑部按线图分辨率严格要求，应从原始绘图代码重新导出。Graphical abstract 为鼓励提交项，本包未制作。

当前文件仍是**待填作者信息的投稿工作稿**，提交前须由全体作者核对科学内容和所有声明。
