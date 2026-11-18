# 复现材料

`checkpoint_manifest.json` 记录论文相关模型检查点的相对路径、文件大小和 SHA-256。清单由 `build_checkpoint_manifest.py` 生成，未修改训练结果。

正式实验逐种子表和 dtPINN 对照表分别位于 `../数据表/`。图表由 `code/enhance_sr_pinn_rk/src/diagnostics/` 下的只读汇总脚本生成。

论文写作中的所有数值应优先回溯到这些数据表或 `code/enhance_sr_pinn_rk/outputs/` 下的原始 `eval_metrics.json`、`result.json` 和预测数组。
