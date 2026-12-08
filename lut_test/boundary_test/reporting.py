"""Build an evidence-separated report from completed boundary records."""
from common import *
import html,collections,itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
LABELS={"none":"混合GEMM","fc1":"仅FC1用LUT","fc2":"仅FC2用LUT","both":"两层均用LUT"}
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def run():
    status=read("stage2/status.json")
    assert all(read("stage"+str(i)+"/status.json")["passed"] for i in (0,1,2))
    ranges=read("stage2/phase_ranges.json")
    rows=[json.loads(line) for line in (ROOT/"stage2/scan.jsonl").read_text(encoding="utf-8").splitlines()]
    shapes=read("stage2/shape_results.json");old=read("stage0/baselines.json")
    changes=read("stage2/model_changes.json");specs=read("config/scan_conditions.json")["scenarios"]
    resources=read("stage1/resources.json");versions=read("stage0/versions.json")
    assert len(rows)==status["records"] and len(shapes)==status["shape_records"]
    for r in rows:
        assert r["engine_sha256"]==digest(ROOT/"engine.py")
        assert r["version_manifest_sha256"]==digest(ROOT/"stage0/versions.json")
        assert r["reserved_storage"]==resources[r["cfg"]][r["variant"]]
        if r["feasible"]:
            assert r["numeric_equal"] is True
            assert sum(r["timeline"].values())==r["cycles"]
            assert r["cpu_call_overhead"]+r["module_elapsed"]==r["cycles"]
            assert r["bus_requests"]==r["bus_grants"]
            assert r["bus_wait_service"]==r["dma_wait_service"]+r["bus_queue_wait_service"]
        else:assert r["cycles"] is None and r["numeric_equal"] is None and r["speedup"] is None
    figs=ROOT/"figs";figs.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(16,14),sharey=True)
    for ax,cfg in zip(axes,("int4","int2")):
        data=np.full((len(specs),3),np.nan)
        for i,spec in enumerate(specs):
            for j,var in enumerate(("fc1","fc2","both")):
                r=next(v for v in ranges if v["scenario_id"]==spec["id"] and v["cfg"]==cfg and v["variant"]==var)
                if r["speedup_min"] is not None:data[i,j]=r["speedup_min"]
        cmap=plt.get_cmap("RdYlGn").copy();cmap.set_bad("#d4d4d4")
        im=ax.imshow(data,cmap=cmap,norm=TwoSlopeNorm(vmin=.80,vcenter=1,vmax=1.06),aspect="auto")
        ax.set_xticks(range(3),["FC1 only","FC2 only","Both"])
        ax.set_yticks(range(len(specs)),[s["id"]+" "+("combo" if s["family"]=="combination" else s["factor"]) for s in specs]);ax.set_title(cfg+"; minimum sampled-phase speedup")
        for i,j in itertools.product(range(len(specs)),range(3)):
            ax.text(j,i,"X" if np.isnan(data[i,j]) else f"{data[i,j]:.3f}",ha="center",va="center",fontsize=10)
    fig.subplots_adjust(left=.14,right=.89,bottom=.05,top=.95,wspace=.18)
    cax=fig.add_axes([.925,.22,.015,.56])
    fig.colorbar(im,cax=cax,label="Same-condition GEMM / candidate cycles")
    fig.savefig(figs/"benefit_heatmap.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for ax,cfg in zip(axes,("int4","int2")):
        defaults=[next(r for r in rows if r["scenario_id"]=="S000" and r["cfg"]==cfg and r["variant"]==v) for v in ("none","fc1","fc2","both")]
        bottom=np.zeros(4)
        for key in ("compute","build","control","bus","wait","cpu"):
            values=[r["timeline"][key] for r in defaults]
            ax.bar(range(4),values,bottom=bottom,label=key);bottom+=values
        ax.set_xticks(range(4),["GEMM","FC1","FC2","Both"]);ax.set(title=cfg,ylabel="Elapsed cycles, exclusive attribution");ax.legend(fontsize=7,ncol=3)
    fig.tight_layout();fig.savefig(figs/"cycle_breakdown.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,cfg in zip(axes,("int4","int2")):
        for K,N in ((400,120),(120,84)):
            seq=sorted([r for r in shapes if r["cfg"]==cfg and r["fixture"]=="random" and r["shape"][1:]==[K,N]],key=lambda r:r["shape"][0])
            ax.plot([r["shape"][0] for r in seq],[r["speedup"] for r in seq],marker="o",label=f"K={K}, N={N}")
        ax.axhline(1,color="black",linestyle="--");ax.set(xticks=[1,2,4],xlabel="M, LUT serial row calls",ylabel="Bulk GEMM / row-loop LUT cycles",title=cfg);ax.legend()
    fig.tight_layout();fig.savefig(figs/"batch_boundary.png",dpi=160);plt.close(fig)
    base={cfg:next(r for r in rows if r["scenario_id"]=="S000" and r["cfg"]==cfg and r["variant"]=="none") for cfg in ("int4","int2")}
    both={cfg:next(r for r in rows if r["scenario_id"]=="S000" and r["cfg"]==cfg and r["variant"]=="both") for cfg in base}
    reduction={cfg:1-both[cfg]["cycles"]/base[cfg]["cycles"] for cfg in base}
    conclusion=[
        "GEMM/LUT能力边界：阶段0～2结论（仅指令级模拟）",
        "1. 八项历史周期全部准确复现，源码、模型、数据与历史全量证据哈希有效；没有重新训练或覆盖原始基线。",
        "2. 旧GEMM的max(整块加载,K)不能证明有限双缓冲下可实现同样重叠。新模型固定K流块8，"
        "计入首次供给、末块排空、尾部与子字节beat粒度；加速比只与同条件新GEMM比较。",
        f"3. 默认4 B/cycle、无DMA、16有效读取、延迟1且II=1、建表重叠、4KiB预算："
        f"INT4 {base['int4']['cycles']:,}->{both['int4']['cycles']:,}，减少{100*reduction['int4']:.3f}%；"
        f"INT2 {base['int2']['cycles']:,}->{both['int2']['cycles']:,}，减少{100*reduction['int2']:.3f}%。",
        "4. 固定Nmax=128及最大读流水深度3。含LUT设备INT4需2332 B（RAM1540+寄存器792），"
        "INT2需1081 B（RAM289+寄存器792）；本组预算点中分别需至少4KiB/2KiB。"
        "其中176 B为固定读响应和累加流水寄存器。超预算不自动搬运或分块。",
        "5. INT4在无竞争8/16 B/cycle时双层方案失去收益。INT2降到每周期4次读取时变慢；"
        "但INT4在4 B/cycle下降到4有效读口仍有小幅收益。两种位宽改串行策略均变慢。",
        "6. DMA竞争不一定抹去LUT收益，取决于两个算法的供给和重叠。记录的是固定周期DMA，"
        "周期内全部16个起始相位的范围，不代表任意流量或永久阈值。十组组合中保留了负面和不可行结果。",
        "7. LUT原生只支持M=1,N<=128。M>1采用显式逐行调用，每行付出描述符、CPU启动和重复读权重成本。"
        "FC1尺寸(K=400,N=120)的M=4时，两种位宽的逐行LUT都输给一次批量GEMM；N>128不支持，没有假设自动输出分块。",
        f"8. 执行{status['records']}条资源记录：{status['numeric_comparisons']}条可行且数值一致，"
        f"{status['infeasible']}条容量不可行；{status['shape_records']}条形状/极值记录中"
        f"{status['shape_numeric_passes']}条通过，18条N>128不支持；84次新模型全层推理完全一致。",
        "9. 原设备一万张验证按哈希复用。新有限缓冲调度本次只做针对性数值/周期回归，"
        "没有将历史准确率证据冒称为新调度全量验证，最终设备全量检查留待阶段6。",
        "10. 逻辑多端口存储、一周期MAC、固定控制寄存器数量及理想取指仍是模型假设。"
        "同容量上限不等于等面积；固定K=8 GEMM也不声称是每个预算下最优设计。RTL、综合、布局布线时序和功耗均未验证。",
    ]
    write("结论.txt","\n\n".join(conclusion)+"\n")
    summary=dict(evidence_level="instruction_level_simulation",default_cycle_reductions=reduction,
        default_cycles={cfg:{"gemm":base[cfg]["cycles"],"both":both[cfg]["cycles"]} for cfg in base},
        phase_group_classification=dict(collections.Counter(r["interpretation"] for r in ranges if r["variant"]!="none")),
        status=status,stages={"0":"passed","1":"passed","2":"passed","3":"not_executed","4":"not_executed","5":"not_requested"},
        power="unverified",retuned=False,new_schedule_full_10000="not_run")
    write("summary.json",summary)
    parts=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>GEMM/LUT能力边界：阶段0～2</title>
<style>body{max-width:1240px;margin:32px auto;padding:0 24px;font:16px/1.7 system-ui;color:#183047}h1,h2{line-height:1.4}.note{background:#fff1cd;padding:16px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;margin:18px 0;font-size:13px}td,th{border:1px solid #cbd5e1;padding:7px;text-align:left}th{background:#edf3f8}img{max-width:100%}pre{background:#edf3f8;padding:16px;overflow:auto}a{color:#125ca4}</style><h1>GEMM/LUT能力边界：阶段0～2</h1>
<p class="note">仅指令级模拟。没有安装或运行RTL工具，没有RTL仿真、综合、布局布线或功耗结论。容量是冻结结构的字节预留模型，不是综合面积。</p><h2>主要结论</h2>''']
    parts.extend("<p>"+html.escape(s)+"</p>" for s in conclusion[1:])
    parts+=['<h2>阶段0：原始基线独立保存并复现</h2>',f"<p>Git基准提交 {versions['commit']}；新增实验代码未提交，以manifest.json的哈希标识。Python {versions['tools']['python']} / NumPy {versions['tools']['numpy']} / Matplotlib {versions['tools']['matplotlib']}。历史源码、模型和数据哈希已核对。</p>"]
    oldtable=[];newtable=[]
    for cfg in ("int4","int2"):
        oldtable.append([cfg.upper()]+[f'{next(r["cycles"] for r in old if r["cfg"]==cfg and r["variant"]==v):,}' for v in ("none","fc1","fc2","both")])
        newtable.append([cfg.upper()]+[f'{next(r["finite_buffer_cycles"] for r in changes if r["cfg"]==cfg and r["variant"]==v):,}' for v in ("none","fc1","fc2","both")])
    parts.append(table(["历史指令级模型","混合GEMM","仅FC1 LUT","仅FC2 LUT","两层均LUT"],oldtable))
    parts+=['<p><a href="stage0/versions.json">版本/哈希</a> · <a href="stage0/baselines.json">复现统计</a> · <a href="config/fixed_profiles.json">冻结配置</a></p><h2>阶段1：预留容量与执行规则</h2>']
    parts.append(table(["设备","RAM B","寄存器 B","总计 B","256B","1KiB","2KiB","4KiB"],[
        [cfg+"/"+("GEMM" if v=="none" else "GEMM+LUT"),resources[cfg][v]["ram_bytes"],resources[cfg][v]["register_bytes"],resources[cfg][v]["total_bytes"]]+["可行" if resources[cfg][v]["total_bytes"]<=n else "不可行" for n in (256,1024,2048,4096)]
        for cfg in ("int4","int2") for v in ("none","both")]))
    parts+=['<p>FC1/FC2顺序共享同一RAM arena与累加器银行，任务结束后才重分区。活跃双缓冲同时计入。含LUT设备另保留96B读取流水和80B累加级，按物理16路、最大延迟3固定预留；扫描不回收暂时关闭的端口或流水级容量。</p>',
        '<p>主存8MiB、CPU寄存器、外部系统DMA控制及软件统计对象不计入设备预算，本地控制状态64B已计入。表为单份逻辑多读存储，若用复制实现端口须另计容量，物理端口代价未验证。</p>',
        '<p><a href="stage1/resources.json">资源清单</a> · <a href="stage1/timing_rules.txt">完整计时规则</a> · <a href="stage1/status.json">回归状态</a></p>',
        '<h2>新模型周期：不与历史GEMM混算收益</h2>',table(["有限缓冲模型","混合GEMM","仅FC1 LUT","仅FC2 LUT","两层均LUT"],newtable),
        '<p>GEMM固定K块8、A/B双缓冲，计入首块加载、排空、尾部与小块beat粒度。LUT默认核心周期与原实现一致。后续一律比较同条件新GEMM，模型变化见 <a href="stage2/model_changes.json">逐项变化</a>及<a href="stage2/model_change_explanation.txt">原因</a>。</p>',
        '<h2>阶段2：单因素后代表性组合</h2>',
        f"<p>{len(specs)}组条件、{status['records']}条记录，先单因素，再10组预定义组合。有DMA用周期内全部16个起始相位；读取延迟1/2/3与启动间隔II=1分离。未重新调优。</p>",
        '<img src="figs/benefit_heatmap.png" alt="采样相位最小收益热图"><p>大于1表示快于同条件GEMM，X为不可行。图中显示最小采样相位加速比；完整整数周期和相位范围见JSON。小数位不是实际芯片测量精度。</p>']
    parts.append(table(["ID","分类","总线B/cycle","DMA占用/模式","预算B","读能力","延迟","策略"],[
        [s["id"],s["family"],s["conditions"]["bus"],str(s["conditions"]["dma_percent"])+"%/"+s["conditions"]["pattern"],s["conditions"]["budget"],s["conditions"]["ports"],s["conditions"]["latency"],s["conditions"]["strategy"]] for s in specs]))
    parts.append('<h2>双层方案：采样相位周期与收益范围</h2>')
    parts.append(table(["ID","位宽","相位","周期范围","加速比范围","判定"],[
        [r["scenario_id"],r["cfg"],r["phases"],str(r["cycles_min"])+".."+str(r["cycles_max"]) if r["cycles_min"] is not None else "未执行",
         f'{r["speedup_min"]:.9f}..{r["speedup_max"]:.9f}' if r["speedup_min"] is not None else "—",r["interpretation"]] for r in ranges if r["variant"]=="both"]))
    parts+=['<h2>经过时间与服务工作量</h2><img src="figs/cycle_breakdown.png" alt="独占周期拆解">',
        '<p>每周期只归属一次，优先级：计算、建表、模块控制、传输、等待、CPU。bus_wait_service是可被计算隐藏的等待服务量，不能再次加到总周期。cpu_call_overhead已包含描述符及其等待、启动和CPU驱动。</p>',
        '<h2>形状与批量边界</h2><img src="figs/batch_boundary.png" alt="真实FC批量边界">',
        '<p>M&gt;1是显式逐行调用，不是原生批量LUT；每行付出描述符/CPU开销并重读权重。N&gt;128无输出分块，明确不支持。</p>']
    parts.append(table(["位宽","M,K,N","原生LUT","调用数","调用开销","LUT周期","GEMM周期","加速比"],[
        [r["cfg"],r["shape"],r["native_lut_supported"],r.get("calls"),r.get("cpu_call_overhead"),r["lut_cycles"],r["baseline_cycles"],f'{r["speedup"]:.4f}' if r["speedup"] else "—"]
        for r in shapes if r["fixture"]=="random" and r["shape"][1:] in ([400,120],[120,84])]))
    parts+=['<h2>运行状态与证据边界</h2>',table(["项目","状态","范围"],[
        ["阶段0","已运行","八项周期复现及历史全量证据哈希复核"],
        ["阶段1","已运行","12项新资源/时序测试；原10项设备、3项路由、缓存和111次E2E回归；报告故障注入记录按哈希复用"],
        ["阶段2","已运行",f"{status['numeric_comparisons']}条可行资源记录、{status['shape_numeric_passes']}条形状验证、84次新模型全层推理"],
        ["新模型一万张验证","未运行","当前仅针对性回归，历史全量证据属于旧调度"],
        ["阶段3/4 RTL","未执行","工具未安装或执行"],
        ["阶段5综合","未请求","不报告综合资源/时序/功耗"],
        ["原始基线/lut_test/外层文件","未改动","原目录文件哈希校验通过"]]),
        '<h2>一键入口及原始记录</h2><pre>conda activate aichip\nSet-Location E:\\Projects\\codex\\6053_project\\lut_test\\boundary_test\npython -B run.py --stage all\n# 分阶段命令\npython -B run.py --stage 0\npython -B run.py --stage 1\npython -B run.py --stage 2</pre>',
        '<p><a href="stage2/scan.jsonl">逐条资源JSONL</a> · <a href="stage2/phase_ranges.json">相位范围</a> · <a href="stage2/shape_results.json">形状/极值记录</a> · <a href="stage2/functional_e2e.json">新模型全层回归</a> · <a href="stage2/traces/int4_both_phase5.json">代表性请求/授权/等待轨迹</a> · <a href="结论.txt">结论文本</a> · <a href="summary.json">摘要JSON</a></p>',
        '<p>所有结果只适用于冻结候选及所测条件，既不证明永久阈值，也不是严格等面积/等功耗结论。后续改变数据通路、流水或存储映射时应重跑受影响验证。</p></html>']
    write("report.html","\n".join(parts))
    write("execution_status.json",dict(stages=summary["stages"],power="unverified",rtl_tools_installed=False,
        new_training=False,original_results_overwritten=False,legacy_full_validation="hash_valid_reused",
        new_finite_model_full_validation="not_run",external_integrity=protect()))
    write("integrity.json",protect())
    write("manifest.json",{p.relative_to(ROOT).as_posix():dict(bytes=p.stat().st_size,sha256=digest(p))
        for p in sorted(ROOT.rglob("*")) if p.is_file() and not any(k in (".cache","reference") for k in p.relative_to(ROOT).parts) and p.name!="manifest.json"})
    print("Report, conclusions, figures and manifest written under",ROOT,flush=True)
if __name__=="__main__":run()
