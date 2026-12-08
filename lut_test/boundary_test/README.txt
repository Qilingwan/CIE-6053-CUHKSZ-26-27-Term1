GEMM/LUT能力边界：阶段0～2
本目录为独立实验工作区。原项目和lut_test不改动，不训练模型，不执行RTL或综合。

一键执行（aichip环境）：
Set-Location 'E:\Projects\codex\6053_project\lut_test\boundary_test'
python -B run.py --stage all
或运行 run_boundary.ps1（可用 -Python 指定Python路径）。

分阶段：
python -B run.py --stage 0
python -B run.py --stage 1
python -B run.py --stage 2

产物：
report.html 完整报告；结论.txt 结论；summary.json 摘要。
stage0/ 原周期、提交及源码/模型/数据/工具清单。
config/ 固定候选及预定义条件；不逐条件重新调优。
stage1/ 固定预留容量与时序规则。
stage2/scan.jsonl 逐条件/方案/相位记录，不可行点不伪称数值通过。
stage2/phase_ranges.json 相位范围。
stage2/shape_results.json 真实FC形状、M=1/2/4、尾部、零值及极值。
stage2/traces/ 代表性总线请求、授权、等待轨迹。
logs/ 新资源/时序及既有设备、路由、缓存、111次E2E回归。
reference/ 冻结的参考源码、模型、数据及历史结果，不改写。
manifest.json 新增代码和主要结果哈希，不含大参考文件和缓存。

新模型固定GEMM K块8、双缓冲、共享数据总线。
LUT保留原g/建表通道，Nmax128；有效读能力4/8/16，读取延迟1/2/3，II=1。
固定物理16路和最大流水深度3的容量不随扫描回收。
所有容量包括RAM、累加/流水/描述符/控制寄存器，不包括主存、CPU寄存器、
外部系统DMA控制和软件日志；没有自动溢出或输出分块。
同容量上限不是等面积；固定K=8设备也不是各预算下最优GEMM的证明。

总线由独立DMA竞争，不伪造阻塞CPU的后续数据访问。各层连续推进相位。
只对相同输入、运行时版本、条件、有效相位的已逐值核对内核结果复用缓存。
默认十类E2E与额外竞争压力样本不使用该缓存。
历史一万张证据只属于冻结旧调度；新有限缓冲调度本次是针对性回归。

阶段3/4未执行，阶段5未请求。RTL仿真、综合、物理时序和功耗均未验证。
未来RTL工具安装位置按用户要求为 D:\ProgramData\aichip，本入口不会安装或调用工具。
