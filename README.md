# crystal-rl

Chemeleon2 (Nature Machine Intelligence 2026, DOI 10.1038/s42256-026-01262-4) 的 DNG 主实验复现验证。

官方代码：https://github.com/hspark1212/chemeleon2 （commit 9183780，Fix mmd-reward-oom）

## 验证结论

评价流程和 GRPO 训练链路均已验证可复现论文结果（MP-20）：

| 实验 | 指标 | 本复现 | 论文 Table 1 |
|---|---|---|---|
| 作者 RL 模型的 10,000 结构（官方 benchmarks/dng） | mSUN | 0.2604 | 0.260 |
| | Uniqueness / Novelty | 0.7947 / 0.965 | 0.795 / 0.965 |
| | Metastability / Composition Validity | 0.409 / 0.8882 | 0.409 / 0.888 |
| Base LDM 重新生成 10,000 结构 | mSUN | 0.0769 | 0.076 |
| | Uniqueness / Novelty | 0.9623 / 0.7095 | 0.962 / 0.710 |
| GRPO 训练（100 step，官方配置） | 训练与验证奖励 | 1.63–1.78，loss 收敛，KL < 1e-5 | — |

完整 5,000 step 训练未进行（单卡 A800 约需 3.6 天）。

## 目录

- `code/`：官方仓库 checkout（不含 .venv 与模型权重，权重按 checkpoints/checkpoints.yaml 从 HuggingFace `hspark1212/chemeleon2-checkpoints` 自动下载）
- `scripts/`：复现用脚本（资产检查、特征一致性验证、评价、Alex-MP-20 参考特征生成）
- `reports/`：运行日志与中间结果
- `outputs/`：作者结构的评价结果、Base LDM 基线的 10,000 结构与评价
- `paper/`：论文 arXiv 2511.07158 文本

## 环境

Python 3.11，依赖按官方 uv.lock 安装（torch 2.6.0+cu124、mace-torch 0.3.14、pymatgen 2025.6.14）。
MACE 势能用 `medium-mpa-0`（论文指定 MACE-MPA-0），需预先放到 `~/.cache/mace/macempa0mediummodel`。
评价与训练需 `LC_ALL=C.UTF-8 PYTHONUTF8=1`，否则 SMACT 读数据文件会以 ASCII 解码失败。

## 复现中的关键发现

1. **Alex-MP-20 的参考数据**：官方 `configs/experiment/alex_mp_20/rl_dng.yaml` 把 `reference_dataset` 留在 `mp-20`，按论文应改为 `alex-mp-20`。官方基准包未含 Alex-MP-20 的结构与特征文件；本复现用官方 `src.utils.featurizer.featurize`（已验证能以 <1e-5 绝对误差复现官方 MP-20 特征文件）对 Alexandria 数据集（MatterGen 发布，675,204 结构）生成了对应特征，并用作者的 10,000 结构验证：Uniqueness 0.8867（论文 0.887）、Novelty 0.9752（论文 0.975）。
2. **Alex-MP-20 凸包**：`ppd-alex_mp_20_entries_uncorrected_250730.pkl.gz` 官方未发布，需按 `code/benchmarks/README.md` 从 MatterGen 的 `reference_MP2020correction.gz` 构建，因此 Alex-MP-20 的能量类指标（Metastability、mSUN）本次未复现。
3. **GRPO 配置与论文一致**：G=64、batch 5、clip 1e-3、KL 权重 1.0、熵权重 1e-5、AdamW lr 1e-5、四种奖励权重 1.0/1.0/1.0/0.1（`configs/rl_module/rl_module.yaml`）。
