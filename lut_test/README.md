# LUT 测试与报告归档

本目录归档本次新增的 LUT 实验代码、RISC-V 指令接入实现、机器码验证和报告。
本次 Git 提交只新增 `lut_test/`，不修改仓库原有路径中的文件。
整理过程未重新运行数值测试、模拟器测试或模型训练。

## 查看报告

- [完整 RISC-V LUT 报告：含基线、仅 FC1、仅 FC2、两层均用 LUT](reports/lut_rvsim/report_complete.html)
- [单层/双层机器码验证审计](reports/lut_rvsim/audit.json)
- [前期完整参数扫描报告](reports/lut_full_tests/report.html)
- [小规模实验报告](reports/lut_experiments/summary.md)

HTML 报告依赖同目录的图表和 JSON；本归档已保留全部相对链接。
报告内的绝对路径是实验执行时的位置，属于历史记录。

## 目录

```text
lut_test/
  project/                 可独立运行的项目快照
    rvsim/lut.py            描述符驱动 LUT 协处理器
    rvsim/                  配套汇编器、内核和模拟器快照
    demos/                  实验 1/2/4、分析及双层机器码验证入口
    tests/                  LUT 数值、指令、路由和单层全量验证
    tools/                  完整资源扫描、分组验证和临界点补测脚本
    data/mnist/             对应的 MNIST 数据
    checkpoints/            原有模型权重的副本（未重新训练）
    results/                对应原始结果和必要的基线记录
  reports/                 已交付报告、图表和审计记录
  environment.yml          Python 与主要依赖版本
  requirements-lock.txt    打包时 aichip 的 Python 包版本
  manifest.json            归档文件校验和
```

由于 LUT 新文件依赖对原汇编器和内核的配套修改，这里保留完整代码快照，
而不要求修改原仓库文件才能使用。快照文件不含 `.git`、缓存或临时进度文件。
模型和数据与原文件按字节一致；Git 会复用相同内容的 blob。

## 后续按需复现（本次整理未执行）

在 `aichip` 环境中，将当前目录切换到本目录的 `project/` 后使用：

```powershell
conda activate aichip
Set-Location 'E:\Projects\codex\6053_project\lut_test\project'
python -B tests/test_lut_rvsim.py
python -B -m demos.run_lut_rvsim --images 10000 --e2e-images 10
python -B tests/validate_lut_single.py --images 10000 --e2e-images 10
```

命令中的输出均位于该快照的 `project/results/`，不会写入外层项目。
既有 `reports/` 是已归档证据，不会自动随未来复现而更新。
如需新建环境，可从本目录的 `environment.yml` 创建；请勿删除已有环境。

## 已完成的主要结果

单位：五层矩阵乘的指令级模拟周期，包含已建模的调用开销。

| 配置 | 混合 GEMM 基线 | 仅 FC1 用 LUT | 仅 FC2 用 LUT | FC1、FC2 均用 LUT |
|---|---:|---:|---:|---:|
| INT4 | 58,029 | 57,326 | 57,758 | 57,055 |
| INT2 | 53,866 | 53,696 | 53,758 | 53,588 |

各方案完整 MNIST 验证保持原准确率：INT4 98.74%，INT2 96.27%。
单层全量验证中，两个 FC 都执行机器码，未使用 LUT 的 FC 执行混合 GEMM。
完整测试中其他三层使用 NumPy，另有覆盖十类的全层机器码样本验证。
LUT 为指令级架构模型，不是 RTL 或实际芯片测试，亦未验证等面积收益。

## 文件完整性

`.gitattributes` 禁用归档内的自动换行转换，以保留历史哈希和报告校验和。
`manifest.json` 记录归档基准提交、来源和全部文件的 SHA-256（自身除外）。
各报告保留实验当时的源码哈希；后续目录位置变化不表示重新执行过实验。
