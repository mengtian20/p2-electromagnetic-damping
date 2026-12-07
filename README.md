# 弹簧磁体—线圈系统的非均匀电磁阻尼

本仓库提供课程论文《弹簧磁体—线圈系统的非均匀电磁阻尼——位置、振幅、几何与自感的影响》的计算代码、最终数据和论文图件。

研究对象为弹簧悬挂磁体与闭合线圈组成的一维振子。模型从磁通匝链、电路方程和机械方程出发，依次考虑位置—振幅耦合、有限长度线圈、有限尺寸磁体以及自感与完整 RL 回路。数值计算采用常微分方程积分，不是有限元仿真。

## 仓库内容

- `代码/`：模型、参数扫描、轨迹计算、绘图和独立检查脚本。
- `数值结果/`：论文使用的最终 CSV、摘要 JSON、PNG 图件及复核所需的辅助图件。
- `MANIFEST.sha256`：随仓库发布文件的 SHA-256 校验清单。

主要数据包括：

| 数据 | 规模 |
| --- | --- |
| 位置—振幅扫描 | 549 行 |
| 背景阻尼交叉 | 7737 行 |
| 三构型完整轨迹 | 3082 个正峰 |
| 有限长度线圈扫描 | 915 行 |
| 有限尺寸磁体扫描 | 4758 行 |
| RL 小振幅扫描 | 12636 行 |
| RL 代表轨迹 | 96 组、14436 个正峰 |

数据文件已经随仓库提供，查看结果或运行检查脚本不需要先重跑完整扫描。

## 环境与安装

推荐使用 Python 3.10 或更高版本。依赖版本记录在 `代码/requirements.txt`。

在仓库根目录运行：

```bash
python -m pip install -r 代码/requirements.txt
```

脚本通过 `Path(__file__).resolve().parents[1]` 定位仓库根目录，因此不依赖某台计算机的绝对路径。计算结果写入 `数值结果/`。

## 检查现有结果与复现

以下脚本读取最终数据，重新计算关键公式或代表轨迹，并在 `数值结果/` 生成相应的独立检查 JSON。阶段1—4还会重跑对应计算脚本，比较前后文件的 SHA-256，因此首次运行需要等待计算完成；阶段6默认直接复核现有数据，只有添加 `--reproduce` 才重跑有限磁体计算。

```bash
python 代码/validate_stage1.py
python 代码/validate_stage2.py
python 代码/validate_stage3.py
python 代码/validate_stage4.py
python 代码/validate_stage6.py
python 代码/selfcheck_rl_circuit.py
python 代码/validate_stage7.py
```

各脚本会打印检查项、阈值和实际结果。有限磁体的两条早期快速衰减轨迹保留了慢变包络偏差超过 `5×10^-3` 的结果，没有通过修改阈值将其隐藏。

重新绘制术语修订后的图2和图6：

```bash
python 代码/redraw_paper_figures.py
```

重新生成理论模型示意图：

```bash
python 代码/make_paper_schematic.py
```

## 从头重算

完整轨迹计算可能需要较长时间。建议先备份需要保留的结果，再按以下顺序逐项运行：

```bash
python 代码/run_baseline.py
python 代码/run_position_amplitude_scan.py
python 代码/run_background_crossover.py
python 代码/run_three_configuration_compare.py
python 代码/run_coil_length_sensitivity.py
python 代码/run_finite_magnet_sensitivity.py
python 代码/run_rl_circuit_sensitivity.py
python 代码/postprocess_rl.py
python 代码/redraw_paper_figures.py
```

`run_rl_circuit_sensitivity.py` 默认一次完成全部 96 组代表轨迹。也可用环境变量 `P2_RL_SHARD` 和 `P2_RL_SHARD_TOTAL` 将轨迹分组运行；分片总数应能整除 6。全部分片完成后运行：

```bash
python 代码/merge_rl_shards.py 6
```

随后再运行 `postprocess_rl.py`、独立检查脚本和 `redraw_paper_figures.py`。

## 结果使用边界

相同方程、无量纲参数、初始条件和数值容差可用于复现本文曲线与表格。无量纲最优值不能直接作为实物加工尺寸：实际改变线圈或磁体几何时，匝数分布、电阻、自感、总磁矩和安装偏差可能同时变化，需要根据具体装置重新标定参数并选择模型。

本仓库未附加开源许可证；在另行说明前，保留相应权利。
