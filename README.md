# enhance-runge-kutta

基于梯度增强的 Runge-Kutta 自回归物理信息神经网络（SR-PINN-RK）求解含时偏微分方程。

本仓库是硕士学位论文课题的研究代码与文档存档。

## 课题简介

以韦昌等（力学学报, 2024）提出的 **SR-PINN-RK** 为基线，研究两类增强机制：
**梯度增强（G-final）** 与 **区间级自适应采点（RAR-Replace）**，
目标是抑制多时间步自回归预测中的误差累积。

主要算例：

| 方程 | 角色 |
|---|---|
| Burgers（`ν=0.01/π`，激波） | 主实验 |
| Allen-Cahn（多界面） | 跨 PDE 验证 |
| 热传导 | 平滑负对照 |

## 环境

```bash
conda activate tf-env          # Python 3.10.14 + TensorFlow 2.16.2
```

依赖：TensorFlow 2.16.2、NumPy、SciPy、PyYAML。硬件为 Apple M4 Pro（Metal 后端）。

**注意**：禁止并行运行多个 TensorFlow 进程，所有实验串行执行。

## 运行

```bash
# 基线（固定 250 点，Burgers）
python code/sr_pinn_rk/src/experiments/run_train.py \
  --config code/sr_pinn_rk/configs/burgers_q50_seed42_n250.yaml

# 增强实验（梯度增强 / 自适应采点 / 联合）
python code/enhance_sr_pinn_rk/src/experiments/run_train.py \
  --config code/enhance_sr_pinn_rk/configs/burgers_q50_seed42_n250_rar_replace.yaml
```

跑之前先验证配置：

```bash
python -m unittest discover -s code/enhance_sr_pinn_rk/tests -p 'test_*.py' -v
```

## 目录结构

```text
code/
├── common_tf/            公共模块：MLP、RK 系数表、L-BFGS-B 桥接、指标、数据
├── pinn/                 阶段一：连续时间 PINN
├── pinn_rk/              阶段二：离散时间 PINN-RK
├── sr_pinn_rk/           阶段三：SR-PINN-RK 基线（论文算法复现）
├── enhance_sr_pinn_rk/   阶段四：增强模型与消融实验
└── common_tf/data/references/   基准数据与高精度参考解

docs/
├── README.md             文档总索引（建议从这里开始）
├── 01-课题定义/           修订版开题报告
├── 02-实验方案/           当前实验方案与复现协议
├── 03-方法与实现/         方法形式化定义与实施细节
├── 04-实验结论/           结果对比
├── 05-方法学核查/         文献审计与实现审查
├── 06-汇报材料/           进度汇报
├── 07-项目状态/           历史状态记录（已过时）
└── 08-参考资料/           原始开题报告、文献、架构说明
```

## 文档入口

**请从 [`docs/README.md`](docs/README.md) 开始**，其中按用途列出全部文档并标注时效（✅ 有效 / 📌 历史 / ⚠️ 已过时）。

需要快速了解现状，按顺序读三份：

1. [`docs/06-汇报材料/2026-09-18-progress-report-for-advisor.md`](docs/06-汇报材料/2026-09-18-progress-report-for-advisor.md) — 做到哪、遇到什么问题
2. [`docs/01-课题定义/2026-09-19-thesis-proposal-revised.md`](docs/01-课题定义/2026-09-19-thesis-proposal-revised.md) — 课题目标
3. [`docs/02-实验方案/2026-09-19-next-experiment-plan-revised.md`](docs/02-实验方案/2026-09-19-next-experiment-plan-revised.md) — 接下来怎么做

## 重要说明

**关于随机性与统计**：本课题的基线对网络初始权重高度敏感。实测 4 个随机种子的最大相对误差为
`4.60e-3 / 4.77e-3 / 9.43e-3 / 1.72e-2`（标准差 `5.92e-3`，变异系数 `0.66`），
而待检验的方法改进量级约 `5e-4`。**因此单次运行的精度比较不具备判别力**，
所有结论须由共享 seed 的配对实验支撑。详见 `docs/05-方法学核查/` 下的文献审计与
`code/sr_pinn_rk/SEED_STUDY.md`。

**关于文档时效**：部分早期文档的结论已被后续实验推翻，顶部加有 ⚠️ 废弃横幅。
这些文档保留不删，以保留完整推理链。

## 参考

- 韦昌等. 基于 Runge-Kutta 的自回归物理信息神经网络求解偏微分方程. 力学学报, 2024, 56(8): 2482–2493.
- Raissi M, Perdikaris P, Karniadakis GE. Physics-informed neural networks. *J. Comput. Phys.*, 2019, 378: 686–707.
- Yu J, Lu L, Meng X, Karniadakis GE. Gradient-enhanced physics-informed neural networks for forward and inverse PDE problems. *CMAME*, 2022, 393: 114823.
