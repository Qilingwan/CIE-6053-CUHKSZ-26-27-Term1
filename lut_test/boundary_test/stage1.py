from common import *
import time
def run():
    begin=time.perf_counter()
    from engine import capacity
    commands=[log_command("stage1_resource_tests.log",[sys.executable,"-B",str(ROOT/"tests_engine.py")],ROOT)]
    for script in ("tests/test_lut_rvsim.py","tests/test_lut_single_routes.py","tests/test_sim_cache.py","tests/test_e2e.py"):
        commands.append(log_command(Path(script).stem+".log",[sys.executable,"-B",script]))
    from result_checks import validate_report_inputs
    validate_report_inputs()
    review=json.loads((REF/"results/review_regression.json").read_text(encoding="utf-8"))
    assert review["all_passed"]
    resources={cfg:{variant:capacity(cfg,variant) for variant in ("none","fc1","fc2","both")} for cfg in ("int4","int2")}
    write("stage1/resources.json",resources)
    write("stage1/ports.json",dict(
        gemm_scratch="Logical concurrent A-word read + B-word read + one DMA write into a different slot; physical bank/port mapping unverified",
        lut_tables="Two independent tables; lookup max16 reads/cycle on consumer table, builder fixed1/4 generated sums and writes on other table",
        arena_repartition="Only after task completion; storage count is logical reservation, not implementation area",
        external_bus="One beat per cycle after deterministic DMA arbitration",
        no_replication_assumed=True,
        physical_port_timing_verified=False))

    write("stage1/timing_rules.txt","""统一资源和计时规则（仅指令级模拟）
1. 历史模型冻结于 reference；新模型使用独立加速器工厂执行真实 RV32 内核。
2. GEMM 每次供给8个K步的小块，A/B各双缓冲，不保存整个操作数。
3. 4x4/1x16几何在任务完成后重分区共用RAM arena；活跃任务内缓冲不可重叠。
4. 含LUT设备固定Nmax=128、双表、双权重组缓冲、单激活组、128x32b累加器、
   16x32b控制寄存器、10x32b描述符寄存器及176字节固定查表/累加流水寄存器。FC1/FC2顺序共用容量，不能相加层或缩小Nmax。
固定读取流水按16路、最大延迟3预留96B（8位值+7位列号+valid）；\n   累加一级另预留80B（32位值+7位列号+valid），扫描延迟变化不回收寄存器。\n5. RAM及寄存器均计入预算，主存8MiB、CPU寄存器和Python日志不计入。
   不实现自动溢出/输出分块；超预算不可行，未执行的数值检查用null而不是通过。
6. 表为单份逻辑多读存储；4/8/16表示固定物理16路的激活限制，扫描不重调g、
   建表通道、Nmax或缓冲数。若以后用复制实现端口，必须重算容量；
   本阶段容量不是物理面积或FPGA映射的证明。
7. 总线周期16，DMA占25%/50%固定优先时隙。分散/突发占比相同，周期内全部16个起始相位。
   阻塞CPU不生成后续访存。两种加速器使用同一beat仲裁器，跨层持续推进DMA相位。
8. 查表延迟1/2/3和启动间隔II=1分离。每比特平面ceil(N/ports)批，尾批响应
   后再过1个累加阶段，下一平面随后启动；实际数值执行使用相同ports分批。
9. 串行、权重预取、建表重叠共用同一物理双缓冲。策略不回收暂时不用的容量。
10. GEMM旧max(整块加载,K)不是有限缓冲证明。新模型计首次供给、排空、尾组
    字节对齐和DMA等待。新周期不能与旧基线混算，必须比较同条件新GEMM。
共享仲裁器视为SoC系统接口，固定时隙配置存于外部系统控制，不计入加速器预算。
   设备16个控制寄存器包括本地接口/缓冲状态；软件统计和事件日志不是硬件存储。
11. CPU驱动、模块控制、描述符读取/启动、等待、写回均计时。服务量可重叠；
    独占时间线总和等于经过时间，不能把等待服务量再加到总周期。
12. LUT原生M=1,N<=128。M>1只提供显式逐行调用，每行重复描述符/CPU开销和权重读取。
13. 历史全量证据只属于冻结原模型。新有限缓冲调度进行针对性功能/周期回归；
    不把历史全量记录伪称为新调度全量验证，最终设备全量核对属于后续阶段6。
14. RTL、综合、功耗均未运行，阶段3~5不在此次执行范围。
""")
    write("stage1/status.json",dict(passed=True,commands=commands,original_report_preflight=True,
        report_fault_injection_reused=dict(cases=len(review["cases"]),all_passed=True,sha256=digest(REF/"results/review_regression.json")),
        elapsed_seconds=time.perf_counter()-begin))
    print("Stage 1 PASS: resource/timing and original regression gates.",flush=True)

def refresh_resource_gate():
    cmd=log_command("stage1_resource_tests.log",[sys.executable,"-B",str(ROOT/"tests_engine.py")],ROOT)
    status=read("stage1/status.json")
    status["resource_gate"]=dict(command=cmd,engine_sha256=digest(ROOT/"engine.py"),
                                tests_sha256=digest(ROOT/"tests_engine.py"),log_sha256=digest(ROOT/"logs/stage1_resource_tests.log"))
    write("stage1/status.json",status)
    print("Resource accounting refresh PASS",flush=True)
