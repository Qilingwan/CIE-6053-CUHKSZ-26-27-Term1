from common import *
import unittest
import numpy as np
from engine import *
class ResourceTests(unittest.TestCase):
    def test_fixed_capacity(self):
        for cfg,total,base in (("int4",2332,264),("int2",1081,256)):
            self.assertEqual(capacity(cfg,"both")["total_bytes"],total)
            self.assertEqual(capacity(cfg,"none")["total_bytes"],base)
            self.assertEqual(capacity(cfg,"fc1"),capacity(cfg,"both"))
            self.assertEqual(capacity(cfg,"fc2"),capacity(cfg,"both"))
    def test_arbitration_hand_cases(self):
        b=Bus(Conditions(dma_percent=25,pattern="spread"))
        self.assertEqual(b.transfer(0,16,"read"),6)
        self.assertEqual(b.wait,2)
        self.assertEqual(b.requests,b.grants)
        b=Bus(Conditions(dma_percent=50,pattern="burst"))
        self.assertEqual(b.transfer(0,16,"read"),12)
        self.assertEqual(b.wait,8)
    def test_latency_not_ii(self):
        A=np.ones((1,8),np.int64);B=np.ones((8,33),np.int64);totals=[]
        for latency in (1,2,3):
            env=Environment("int4","both",Conditions(latency=latency))
            np.testing.assert_array_equal(env.matmul(A,B,"lut",4),A@B)
            totals.append(env.offset)
        self.assertEqual(totals[1]-totals[0],4)
        self.assertEqual(totals[2]-totals[1],4)
    def test_ports_affect_execution(self):
        A=np.ones((1,8),np.int64);B=np.ones((8,120),np.int64);totals=[]
        for ports in (4,8,16):
            env=Environment("int4","both",Conditions(ports=ports))
            np.testing.assert_array_equal(env.matmul(A,B,"lut",4),A@B)
            totals.append(env.offset)
        self.assertGreater(totals[0],totals[1]);self.assertGreater(totals[1],totals[2])
    def test_gemm_tails_and_resource_exclusion(self):
        rng=np.random.default_rng(6053)
        for bits in (2,4):
            lim=1<<(bits-1)
            for M,K,N in ((1,1,1),(1,7,17),(2,37,33),(4,9,15)):
                A=rng.integers(0,lim,(M,K),dtype=np.int64);B=rng.integers(-lim,lim,(K,N),dtype=np.int64)
                env=Environment(f"int{bits}","none",Conditions(dma_percent=50,pattern="burst",phase=5))
                np.testing.assert_array_equal(env.matmul(A,B,"gemm_hybrid",bits),(A@B).astype(np.int32))
                self.assertEqual(sum(env.summary()["timeline"].values()),env.offset)
                for resource in ("bus","compute","build"):
                    events=sorted([e for e in env.bus.events if e["resource"]==resource],key=lambda e:e["start"])
                    self.assertTrue(all(a["end"]<=b["start"] for a,b in zip(events,events[1:])))
    def test_lut_strategies_extremes(self):
        for bits in (2,4):
            lim=1<<(bits-1);A=np.full((1,37),lim-1,np.int64);B=np.full((37,84),-lim,np.int64)
            for strategy in ("serial","weight","build"):
                env=Environment(f"int{bits}","both",Conditions(strategy=strategy,dma_percent=25,phase=9))
                np.testing.assert_array_equal(env.matmul(A,B,"lut",bits),A@B)
                self.assertEqual(sum(env.summary()["timeline"].values()),env.offset)
    def test_infeasible_and_native_batch(self):
        env=Environment("int4","both",Conditions(budget=2048))
        with self.assertRaises(ValueError):env.matmul(np.ones((1,8),int),np.ones((8,16),int),"lut",4)
        self.assertEqual(env.bus.requests,0)
        env=Environment("int4","both",Conditions())
        with self.assertRaises(ValueError):env.matmul(np.ones((2,8),int),np.ones((8,16),int),"lut",4)
    def test_legacy_lut_default(self):
        rng=np.random.default_rng(44)
        for bits in (2,4):
            lim=1<<(bits-1);A=rng.integers(0,lim,(1,120));B=rng.integers(-lim,lim,(120,84))
            expected,st=kernels.run_matmul(A,B,"lut",bits)
            env=Environment(f"int{bits}","both",Conditions())
            np.testing.assert_array_equal(env.matmul(A,B,"lut",bits),expected)
            self.assertEqual(env.offset,st.cycles)
            self.assertEqual(env.bus.read_bytes,st.mem_rd_bytes)
    def test_pipeline_occupancy_bounds(self):
        for N in (1,15,16,17,33,84,120,128):
            for ports in (4,8,16):
                for latency in (1,2,3):
                    duration,plan=lookup_plan(N,4,ports,latency)
                    self.assertEqual(max(p["retire"] for p in plan),duration)
                    for t in range(duration+1):
                        pending=sum(p["count"] for p in plan if p["issue"]<=t<p["response"])
                        accum=sum(p["count"] for p in plan if p["response"]<=t<p["retire"])
                        self.assertLessEqual(pending,48)
                        self.assertLessEqual(accum,16)
    def test_prefetch_overlaps_previous_compute(self):
        env=Environment("int4","both",Conditions(strategy="weight"))
        A=np.ones((1,37),np.int64);B=np.ones((37,120),np.int64)
        env.matmul(A,B,"lut",4)
        loads=[e for e in env.bus.events if e["kind"]=="lut_weight"]
        comps=[e for e in env.bus.events if e["resource"]=="compute"]
        self.assertTrue(any(max(a["start"],b["start"])<min(a["end"],b["end"]) for a in loads for b in comps))
    def test_queued_request_wait_recorded(self):
        b=Bus(Conditions())
        self.assertEqual(b.transfer(0,16,"first"),4)
        self.assertEqual(b.transfer(0,4,"second"),5)
        self.assertEqual(b.queue_wait,4)
        self.assertEqual(b.wait,4)
        self.assertEqual(b.dma_wait,0)
    def test_no_cpu_memory_and_accounting(self):
        env=Environment("int2","both",Conditions(dma_percent=50))
        A=np.ones((1,8),np.int64);B=np.ones((8,16),np.int64)
        env.matmul(A,B,"lut",2)
        self.assertTrue(all(e["kind"]!="cpu_memory" for e in env.bus.events))
        s=env.summary()
        self.assertEqual(s["bus_grants"],s["bus_requests"])
        self.assertEqual(s["cpu_call_overhead"]+s["module_elapsed"],s["cycles"])
if __name__=="__main__":unittest.main(verbosity=2)
