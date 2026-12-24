# SR-PINN-RK 改投稿

本版按[改进计划](../2026-12-24-基于已完成实验的论文改进计划.md)重排全文，采用单栏审阅版式。此前两刊的工作稿与提交记录保留在原目录。

| 内容 | Word 版 | 编辑源稿 |
|---|---|---|
| 中文正文 | [中文稿](中文稿.docx) | [Markdown](中文稿.md) |
| 中文补充数据 | [中文附录](中文附录.docx) | [Markdown](中文附录.md) |
| 英文正文 | [Manuscript](Manuscript.docx) | [Markdown](Manuscript.md) |
| 英文补充数据 | [Supplementary material](Supplementary_material.docx) | [Markdown](Supplementary_material.md) |
| 研究亮点 | [Highlights](Highlights.docx) | [Markdown](Highlights.md) |

## 结果与来源

| 正文 | 数据 | 核查方法 |
|---|---|---|
| 图 2 | [残差与误差](data/residual.csv) | 保留原投稿的 40 个散点 |
| 表 4、图 3、附表 11 和 11b | [误差分解](data/response.csv) | 正式组 5 条轨迹、开发组 3 条轨迹分别统计。每条轨迹有 3 个单区间重训结果 |
| 图 4、附表 13 | [区域误差与位置偏移](data/space.csv) | 逐区域平方误差差值求和，再与全域差核对 |
| 表 5、图 5、附表 3b | [触发矩阵](data/trigger.csv)与[网格审计](../../../../code/enhance_sr_pinn_rk/outputs/validation/q2_discretization/grid_indicator_audit.json) | 16 条轨迹比较两种规则，另对 5 条标称轨迹比较三种读取网格 |
| 表 7、图 7、附表 9 和 10 | [时机对照](data/timing.csv) | 区间 3 或 4 总计 8000 步 Adam，较原设置增加 7000 步。统一积分窗口为 0.6–0.9。分量消融附表 6 另用 0.5–0.9 |

## 复算与排版

在本目录用项目的 tf-env 环境执行 `python evidence.py` 重新生成四份分析 CSV 和 [PDF、PNG 图件](figures/)。脚本读取[实验输出](../../../../code/enhance_sr_pinn_rk/outputs/)下的 revision_20261221、formal_gradient、formal_viscosity、formal_q2、validation 及原投稿绘图脚本。入口为[补充训练程序](../../../../code/enhance_sr_pinn_rk/src/experiments/run_revision_20261221.py)。复算不启动模型训练。

正文和附录中的数字为定稿时从数据表核对的数值。更换实验数据时需要先同步 Markdown 表格和文字，再运行 `python build_word.py`。排版需要 python-docx 和 Pandoc 3，环境变量 PANDOC 可指定可执行文件。Word 公式与表格可编辑。

## 改投前核对

目前仅列出已有确切资料的黄宗兴。补齐共同作者的姓名、单位、顺序、实际贡献与声明后，再确认最终署名。旧 JCS 作者简介、利益冲突文件和旧提交包仅作历史记录。新实验原始预测尚未包含在文中引用的 GitHub 版本中，公开后更新数据声明和固定版本链接。
