"""Finite-buffer instruction-level model with one shared beat arbiter.

No original source is modified. BoundaryAccel is injected into the frozen
kernel factory while a real RV32 kernel executes. Arithmetic, buffer slicing
and timing respond to the same configured widths/chunk sizes/lookup lanes.
"""
from common import REF, ROOT
from dataclasses import dataclass, asdict, replace
import math, struct
from contextlib import contextmanager
import numpy as np
from rvsim.accel import AIAccel, unpack
from rvsim.lut import MAGIC, VERSION, PROFILES, checked_range, indices_from_bytes, accumulate32
from rvsim import kernels

@dataclass(frozen=True)
class Conditions:
    bus: int = 4
    dma_percent: int = 0
    pattern: str = "spread"
    phase: int = 0
    budget: int = 4096
    ports: int = 16
    latency: int = 1
    strategy: str = "build"
    ii: int = 1

    def check(self):
        if self.bus not in (4,8,16) or self.dma_percent not in (0,25,50):
            raise ValueError("Unsupported bus or DMA occupancy")
        if self.pattern not in ("spread","burst") or self.ports not in (4,8,16):
            raise ValueError("Unsupported arbitration pattern or active lookup lanes")
        if self.latency not in (1,2,3) or self.ii != 1 or self.strategy not in ("serial","weight","build"):
            raise ValueError("Unsupported pipeline")
        if self.budget <= 0 or not 0 <= self.phase < 16:
            raise ValueError("Invalid capacity or phase")

def capacity(cfg, variant):
    """Physical reservation for ONE unified sequential device, not layer sums.

    Scratch arena is repartitioned only BETWEEN completed tasks. Within a task
    all simultaneously live slots are charged. Shared register bank is 16x32b
    for GEMM only or 128x32b if LUT is present. Controller16x32b, descriptor10x32b.
    """
    bits = int(cfg[3:])
    # Max of 8-bit 4x4 and low-bit 1x16 stream layouts; K-chunk is eight.
    gemm_ram = max(2*(8*4*8//8 + 8*4*8//8),
                   2*(math.ceil(8*bits/8) + math.ceil(8*16*bits/8)))
    lut = variant != "none"
    g = PROFILES[bits]["group"]
    tables = 2*(1<<g) if lut else 0
    weights = 2*math.ceil(128*bits*g/8) if lut else 0
    activation = math.ceil(g*bits/8) if lut else 0
    ram = max(gemm_ram, tables+weights+activation)
    acc = 128*4 if lut else 16*4
    controller = 16*4
    descriptor = 10*4 if lut else 0
    # Fixed 16 lanes, max read latency three. Each read token: u8 value,
    # seven-bit destination and valid bit (16 bits). Accumulator token:
    # INT32 value, seven-bit destination and valid (40 bits).
    lookup_pipeline = (3*16*16 + 16*40)//8 if lut else 0
    return dict(ram_bytes=ram, register_bytes=acc+controller+descriptor+lookup_pipeline,
                total_bytes=ram+acc+controller+descriptor+lookup_pipeline,
                shared_arena_bytes=ram, shared_accumulator_bytes=acc,
                gemm_stream_ram_bytes=gemm_ram, lut_table_bytes=tables,
                lut_weight_bytes=weights, lut_activation_bytes=activation,
                controller_register_bytes=controller, descriptor_register_bytes=descriptor,
                lookup_pipeline_register_bytes=lookup_pipeline,lookup_max_latency=3 if lut else None,
                max_n=128 if lut else None,
                main_ram_bytes_excluded=1<<23,
                reuse="Same RAM arena and register bank reused only after a completed layer/task",
                port_storage_assumption="Logical multi-read table, no replicated copies; physical port implementation unverified")

def lookup_plan(N,bits,ports,latency,ii=1):
    if not 1<=N<=128 or ports not in (4,8,16) or latency not in (1,2,3) or ii!=1:
        raise ValueError("Unsupported lookup pipeline")
    batches=math.ceil(N/ports)
    duration=(batches-1)*ii+latency+1
    plan=[]
    for bit in range(bits):
        for batch,col in enumerate(range(0,N,ports)):
            issue=bit*duration+batch*ii
            plan.append(dict(bit=bit,col=col,count=min(ports,N-col),
                             issue=issue,response=issue+latency,retire=issue+latency+1))
    return bits*duration,plan

class Bus:
    def __init__(self, cond, trace=False):
        cond.check()
        self.c=cond; self.free=0; self.events=[]; self.requests=0
        self.grants=0; self.wait=0; self.queue_wait=0; self.dma_wait=0; self.read_bytes=0; self.write_bytes=0
        self.trace=trace
    def occupied(self,t):
        if not self.c.dma_percent: return False
        slot=(t+self.c.phase)%16
        if self.c.pattern=="burst": return slot < self.c.dma_percent*16//100
        return slot % (4 if self.c.dma_percent==25 else 2)==0
    def event(self,resource,kind,start,end):
        if end>start: self.events.append(dict(resource=resource,kind=kind,start=start,end=end))
    def transfer(self,ready,count,kind,address=0,write=False):
        if count<=0: raise ValueError("Empty bus transfer")
        t=max(ready,self.free)
        self.queue_wait+=t-ready;self.wait+=t-ready
        self.event("wait","bus_queue_wait",ready,t)
        # Requests are synchronous in-order on one master; no virtual CPU traffic.
        for offset in range(0,count,self.c.bus):
            requested=t
            while self.occupied(t): t+=1
            self.requests+=1; self.grants+=1; self.wait+=t-requested;self.dma_wait+=t-requested
            self.event("wait","dma_wait",requested,t)
            self.event("bus",kind,t,t+1)
            if self.trace:
                self.events[-1].update(requested=ready if offset==0 else requested,address=address+offset,
                                       bytes=min(self.c.bus,count-offset))
            t+=1
        self.free=t
        if write:self.write_bytes+=count
        else:self.read_bytes+=count
        return t
    def timeline(self,end):
        changes={}
        for e in self.events:
            changes.setdefault(e["start"],[]).append((e["resource"],1))
            changes.setdefault(e["end"],[]).append((e["resource"],-1))
        changes.setdefault(0,[]);changes.setdefault(end,[])
        active={r:0 for r in ("compute","build","control","bus","wait")}
        total={r:0 for r in ("compute","build","control","bus","wait","cpu")}
        points=sorted(changes)
        for a,b in zip(points,points[1:]):
            for r,d in changes[a]: active[r]+=d
            r=next((r for r in ("compute","build","control","bus","wait") if active[r]),"cpu")
            total[r]+=b-a
        assert sum(total.values())==end
        return total

class BoundaryAccel(AIAccel):
    def __init__(self, env, cycles=None):
        super().__init__(cycles)
        self.env=env
        self.reg_file=np.zeros(128 if env.variant!="none" else 16,dtype=np.int64)
    def now(self,cpu):
        return self.env.offset+cpu.st.cycles
    def transfer(self,cpu,ready,count,kind,address=0,write=False):
        old=self.env.bus.grants
        finish=self.env.bus.transfer(ready,count,kind,address,write)
        ops=self.env.bus.grants-old
        if write:
            cpu.st.mem_wr_bytes+=count;cpu.st.mem_wr_ops+=ops
        else:
            cpu.st.mem_rd_bytes+=count;cpu.st.mem_rd_ops+=ops
        return finish
    def _cal_blocked(self,cpu,a,b):
        c=self.env.c;bus=self.env.bus
        start=self.now(cpu)
        rows,cols=self.tile_rows,self.tile_cols
        current=start+2
        bus.event("control","gemm_cal_setup",start,current)
        compute=current;slot_free=[current,current]
        tasks=[]
        for q,k0 in enumerate(range(0,self.K,8)):
            length=min(8,self.K-k0);slot=q%2
            na=math.ceil(length*rows*self.bits/8);nb=math.ceil(length*cols*self.bits/8)
            aa=a+k0*rows*self.bits//8;bb=b+k0*cols*self.bits//8
            ready=max(current,slot_free[slot])
            ae=self.transfer(cpu,ready,na,"gemm_activation",aa)
            be=self.transfer(cpu,ae,nb,"gemm_weight",bb)
            cs=max(compute,ae,be);ce=cs+length
            bus.event("compute","gemm_outer_products",cs,ce)
            tasks.extend([(ae,"A",slot,aa,na,length),(be,"B",slot,bb,nb,length),
                          (ce,"C",slot,0,0,length)])
            compute=ce;slot_free[slot]=ce;current=be
        # Commit data reads/compute in completion order, with only two live slots.
        ab=[None,None];wb=[None,None]
        acc=self.reg_file[:16].reshape(rows,cols);acc[:]=0
        for _,kind,slot,address,count,length in sorted(tasks,key=lambda t:t[0]):
            if kind=="A":
                ab[slot]=np.array(unpack(cpu.mem.read(address,count),self.bits,rows*length),dtype=np.int64).reshape(length,rows)
            elif kind=="B":
                wb[slot]=np.array(unpack(cpu.mem.read(address,count),self.bits,cols*length),dtype=np.int64).reshape(length,cols)
            else:
                acc[:]=(acc+ab[slot].T@wb[slot])&0xffffffff
        self.out=acc
        self.n_mac+=16*self.K
        self.env.accel_spans.append((start,compute))
        return None,compute-start,"gemm_cal"
    def execute(self,cpu,f7,f3,a,b,rd_old):
        if f7==4:
            if f3 or b: raise ValueError("Invalid LUT fields")
            return self.lut(cpu,a)
        if f7==2:
            start=self.now(cpu);t=start+1
            self.env.bus.event("control","gemm_writeback_setup",start,t)
            for i in range(self.tile_rows):
                address=a+i*self.N*4
                t=self.transfer(cpu,t,self.tile_cols*4,"gemm_writeback",address,True)
                for j in range(self.tile_cols):
                    cpu.mem.store(address+j*4,4,int(self.out[i,j]))
            self.env.accel_spans.append((start,t))
            return None,t-start,"gemm_wb"
        return super().execute(cpu,f7,f3,a,b,rd_old)
    def lut(self,cpu,desc):
        c=self.env.c;bus=self.env.bus;start=self.now(cpu)
        checked_range(cpu.mem,desc,40)
        fields=struct.unpack("<10I",cpu.mem.read(desc,40))
        magic,version,K,N,bits,aa,ww,cc,flags,reserved=fields
        if magic!=MAGIC or version!=VERSION or bits not in PROFILES or not 1<=N<=128 or not 1<=K<=65535 or flags or reserved or desc%4 or cc%4:
            raise ValueError("Unsupported LUT descriptor")
        g=PROFILES[bits]["group"];builders=PROFILES[bits]["builders"]
        groups=math.ceil(K/g);na=math.ceil(g*bits/8);nw=math.ceil(N*bits*g/8)
        spans=[checked_range(cpu.mem,desc,40),checked_range(cpu.mem,aa,groups*na),
               checked_range(cpu.mem,ww,groups*nw),checked_range(cpu.mem,cc,N*4)]
        if any(max(x[0],y[0])<min(x[1],y[1]) for i,x in enumerate(spans) for y in spans[i+1:]):
            raise ValueError("Overlapping LUT memory ranges")
        # Launch and descriptor transfer are timed through the same shared bus.
        t=start+1;bus.event("control","lut_launch",start,t)
        t=self.transfer(cpu,t,40,"lut_descriptor",desc)
        self.env.descriptor_overhead+=t-start
        prologue=2*groups+2
        bus.event("control","lut_controller",t,t+prologue)
        t+=prologue
        builder=compute=t;tf=[t,t];wf=[t,t]
        build_duration=g+1+sum(math.ceil(((1<<level)-1)/builders) for level in range(1,g))
        # Latency and initiation interval are independent. One accumulator stage
        # follows the pipelined table response; bit planes serialize.
        compute_duration,plan=lookup_plan(N,bits,c.ports,c.latency,c.ii)
        self.env.lookup_requests+=groups*bits*N
        self.env.lookup_issue_batches+=groups*len(plan)
        tasks=[]
        for gi in range(groups):
            slot=gi%2
            if c.strategy=="weight":
                # A distinct weight buffer may prefetch while previous compute runs.
                we=self.transfer(cpu,max(t,wf[slot]),nw,"lut_weight",ww+gi*nw)
                ready=max(we,builder,tf[slot],compute)
                ae=self.transfer(cpu,ready,na,"lut_activation",aa+gi*na)
                bs=max(builder,ae);be=bs+build_duration
            else:
                ready=max(t,builder,tf[slot])
                if c.strategy=="serial":ready=max(ready,compute)
                ae=self.transfer(cpu,ready,na,"lut_activation",aa+gi*na)
                bs=max(builder,ae);be=bs+build_duration
                wr=max(ae,wf[slot])
                if c.strategy=="serial":wr=max(wr,be,compute)
                we=self.transfer(cpu,wr,nw,"lut_weight",ww+gi*nw)
            bus.event("build","subset_table",bs,be);builder=be
            cs=max(compute,be,we);ce=cs+compute_duration
            bus.event("compute","lookup_pipeline",cs,ce)
            tasks.extend([(ae,"A",slot,gi),(be,"T",slot,gi),(we,"W",slot,gi),(ce,"C",slot,gi)])
            compute=ce;tf[slot]=wf[slot]=ce;t=we
        activation=None;tables=[None,None];indices=[None,None]
        acc=self.reg_file[:N];acc[:]=0
        for _,kind,slot,gi in sorted(tasks,key=lambda t:t[0]):
            if kind=="A":
                activation=np.array(indices_from_bytes(cpu.mem.read(aa+gi*na,na),bits,g),dtype=np.int64)
                if np.any(activation>((1<<(bits-1))-1)): raise ValueError("Bad activation")
                if gi==groups-1 and np.any(activation[K-gi*g:]):raise ValueError("Bad activation padding")
            elif kind=="T":
                table=np.zeros(1<<g,dtype=np.int64)
                for element in range(g):
                    length=1<<element
                    table[length:2*length]=table[:length]+activation[element]
                tables[slot]=table
            elif kind=="W":
                indices[slot]=np.array(indices_from_bytes(cpu.mem.read(ww+gi*nw,nw),g,bits*N),dtype=np.int64).reshape(bits,N)
                if gi==groups-1 and K%g and np.any(indices[slot]>>(K%g)):raise ValueError("Bad weight padding")
            else:
                for token in plan:
                    bit,col,last=token["bit"],token["col"],token["col"]+token["count"]
                    coefficient=-(1<<bit) if bit==bits-1 else 1<<bit
                    acc[col:last]=(acc[col:last]+coefficient*tables[slot][indices[slot][bit,col:last]])&0xffffffff
        finish=self.transfer(cpu,compute,N*4,"lut_writeback",cc,True)
        for n,value in enumerate(acc):cpu.mem.store(cc+n*4,4,int(value))
        self.env.accel_spans.append((start,finish))
        return None,finish-start,"lut_run"

class Environment:
    def __init__(self,cfg,variant,cond,trace=False):
        self.cfg=cfg;self.variant=variant;self.c=cond;self.bus=Bus(cond,trace)
        self.offset=0;self.calls=[];self.lookup_requests=0;self.lookup_issue_batches=0;self.accel_spans=[];self.descriptor_overhead=0;self.storage=capacity(cfg,variant)
    @contextmanager
    def factory(self):
        previous=kernels.AIAccel
        kernels.AIAccel=lambda cycles=None: BoundaryAccel(self,cycles)
        try:yield
        finally:kernels.AIAccel=previous
    def matmul(self,A,B,mode,bits):
        if bits not in (2,4,8):raise ValueError("Boundary device supports model widths 2/4/8 only")
        if self.storage["total_bytes"]>self.c.budget:
            raise ValueError("Capacity infeasible; no spill/tiling implementation")
        if mode=="lut" and (A.shape[0]!=1 or B.shape[1]>128):
            raise ValueError("Native LUT supports M=1,N<=128 only")
        before=len(self.bus.events);w0=self.bus.wait
        with self.factory():
            result,stats=kernels.run_matmul(A,B,mode,bits,accel_cycles={"bus_bytes":self.c.bus})
        entry=dict(mode=mode,shape=[*A.shape,B.shape[1]],bits=bits,cycles=stats.cycles,
                   wait_service=self.bus.wait-w0,stats=stats.as_dict(),
                   events=len(self.bus.events)-before,offset=self.offset)
        self.offset+=stats.cycles
        self.calls.append(entry)
        return result
    def summary(self):
        spans=sum(b-a for a,b in self.accel_spans)
        overhead=self.offset-spans+self.descriptor_overhead
        dma=(self.offset//16)*(self.c.dma_percent*16//100)+sum(self.bus.occupied(t) for t in range(self.offset%16))
        return dict(cycles=self.offset,cpu_call_overhead=overhead,
                    module_elapsed=self.offset-overhead,descriptor_launch_elapsed=self.descriptor_overhead,
                    lookup_requests=self.lookup_requests,lookup_issue_batches=self.lookup_issue_batches,
                    bus_requests=self.bus.requests,bus_grants=self.bus.grants,
                    dma_reserved_cycles=dma,bus_wait_service=self.bus.wait,
                    dma_wait_service=self.bus.dma_wait,bus_queue_wait_service=self.bus.queue_wait,
                    read_bytes=self.bus.read_bytes,write_bytes=self.bus.write_bytes,
                    storage=self.storage,timeline=self.bus.timeline(self.offset),calls=self.calls)
