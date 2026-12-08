"""Machine encoding, device correctness, timing, memory safety and isolation."""
import sys
import struct
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rvsim import CPU,Memory,assemble
from rvsim.accel import AIAccel
from rvsim.kernels import run_matmul
from rvsim.lut import MAGIC,VERSION,PROFILES,accumulate32
from demos.lut_feasibility import LUTConfig,lut_cost


class LUTInstructionTests(unittest.TestCase):
    def fixture(self,bits=2,K=1,N=1,**changes):
        mem=Memory(4096)
        fields=dict(magic=MAGIC,version=VERSION,K=K,N=N,bits=bits,A=512,W=1024,C=2048,flags=0,reserved=0)
        fields.update(changes)
        mem.write(256,struct.pack('<10I',*fields.values()))
        mem.write(0,assemble('li t0, 256\nlut.run t0\necall')[0])
        mem.store(512,1,1);mem.store(1024,1,1)
        return mem,CPU(mem,AIAccel())

    def test_encoding(self):
        code,_=assemble('lut.run t0')
        self.assertEqual(code,bytes.fromhex('77800208'))
        # Literal fields: opcode custom-3=0x77, rs1=x5, funct7=4.
        self.assertEqual(int.from_bytes(code,'little'),0x08028077)
        with self.assertRaises(Exception):assemble('lut.run t0, t1')

    def test_hand_computed_single_group(self):
        mem,cpu=self.fixture()
        s=cpu.run()
        self.assertEqual(mem.load(2048,4),1)
        # Controller4 + A1 + build16 + compute4 + output1 = 26.
        self.assertEqual(s.lut['core_cycles'],26)
        # Descriptor10 + launch1 + li1 + ecall1 = 13 additional cycles.
        self.assertEqual(s.cycles,39)
        self.assertEqual(s.mem_rd_bytes,40+1+1)
        self.assertEqual(s.mem_wr_bytes,4)
        self.assertEqual(s.by_class['lut_run'],1)

    def test_random_shapes_profiles_and_buses(self):
        rng=np.random.default_rng(6053)
        for bits in (2,4):
            limit=1<<(bits-1)
            for K,N in ((1,1),(7,17),(37,31),(120,84),(400,120)):
                A=rng.integers(0,limit,(1,K),dtype=np.int64)
                B=rng.integers(-limit,limit,(K,N),dtype=np.int64)
                for bus in (4,8,16):
                    actual,stats=run_matmul(A,B,'lut',bits,accel_cycles={'bus_bytes':bus})
                    np.testing.assert_array_equal(actual,(A@B).astype(np.int32))
                    p=PROFILES[bits]
                    cfg=LUTConfig(group=p['group'],bus_bytes=bus,lookup_ports=16,accumulator_lanes=16,
                                  builder_lanes=p['builders'],weight_bits=bits,activation_bits=bits,
                                  scheduled=True,overlap=True,build_overlap=True,table_buffers=2,output_tile=128)
                    predicted=lut_cost(1,K,N,cfg)
                    self.assertEqual(stats.lut['core_cycles'],predicted['cycles'])
                    # Fixed hardware reserves two tables even for a single group.
                    extra_table = (2 - min(2, (K + p['group'] - 1) // p['group'])) * (1 << p['group'])
                    self.assertEqual(stats.lut['local_state_bytes'],predicted['local_state_bytes'] + extra_table)
                    self.assertEqual(stats.lut['lookups'],predicted['lookup_count'])
                    self.assertEqual(stats.lut['subset_additions'],predicted['subset_additions'])
                    self.assertEqual(stats.mem_rd_bytes,40+predicted['read_bytes'])
                    self.assertEqual(stats.cycles,predicted['cycles']+3+1+(40+bus-1)//bus)

    def test_exhaustive_int2_tuples(self):
        codes=np.arange(256,dtype=np.int64)
        B=np.stack([(codes>>(2*i))&3 for i in range(4)])
        B=np.where(B>=2,B-4,B)
        for code in range(16):
            A=np.array([[(code>>i)&1 for i in range(4)]],np.int64)
            for offset in (0,128):
                actual,_=run_matmul(A,B[:,offset:offset+128],'lut',2)
                np.testing.assert_array_equal(actual,A@B[:,offset:offset+128])

    def test_wrap_primitive(self):
        self.assertEqual(accumulate32(0x7fffffff,1),0x80000000)
        self.assertEqual(accumulate32(0,-1),0xffffffff)
        self.assertEqual(accumulate32(0xffffffff,1),0)

    def test_bad_descriptors_and_no_output_write(self):
        for changes in (dict(magic=0),dict(version=2),dict(flags=1),dict(reserved=1),
                        dict(K=0),dict(K=65536),dict(N=129),dict(bits=8),
                        dict(C=512),dict(C=4096),dict(C=2049),dict(W=256)):
            mem,cpu=self.fixture(**changes)
            before=bytes(mem.b[2048:2052])
            with self.assertRaises(ValueError):cpu.run()
            self.assertEqual(bytes(mem.b[2048:2052]),before)
        mem,cpu=self.fixture()
        mem.store(512,1,2) # INT2 activations restricted to 0/1.
        with self.assertRaises(ValueError):cpu.run()
        mem,cpu=self.fixture()
        mem.store(1024,1,2) # nonzero padded weight (K=1).
        with self.assertRaises(ValueError):cpu.run()

    def test_repeated_launches_and_gemm_state(self):
        mem,cpu=self.fixture()
        mem.write(0,assemble('li t0, 256\nlut.run t0\nlut.run t0\necall')[0])
        stats=cpu.run()
        self.assertEqual(stats.by_class['lut_run'],2)
        self.assertEqual(len(stats.lut_runs),2)
        self.assertEqual(mem.load(2048,4),1)
        self.assertEqual(cpu.accel.tile_rows,4)
        self.assertEqual(cpu.accel.tile_cols,4)

    def test_gemm_before_and_after_lut_same_cpu(self):
        mem,cpu=self.fixture()
        mem.write(3000,bytes([0x21,0x43]))
        mem.write(3072,bytes([0x11])*32)
        src = """li a0, 65552
li a1, 1769476
gemm.set a0, a1
li t0, 256
lut.run t0
li a2, 3000
li a3, 3072
li a4, 3200
gemm.cal a2, a3
gemm.wb a4
ecall
"""
        mem.write(0,assemble(src)[0])
        stats=cpu.run()
        self.assertEqual(mem.load(2048,4),1)
        self.assertEqual([mem.load(3200+4*i,4) for i in range(16)],[10]*16)
        self.assertEqual((cpu.accel.tile_rows,cpu.accel.tile_cols),(1,16))
        self.assertEqual(stats.by_class['gemm_cal'],1)
        self.assertEqual(stats.by_class['lut_run'],1)

    def test_instruction_fields_and_descriptor_alignment(self):
        for word in (0x08029077,0x08628077):
            mem,cpu=self.fixture()
            mem.store(4,4,word)
            cpu.x[6]=1
            with self.assertRaises(ValueError):cpu.run()
        mem,cpu=self.fixture()
        mem.write(0,assemble('lut.run t0')[0]);cpu.x[5]=257
        with self.assertRaises(ValueError):cpu.run()

    def test_pipeline_resource_dependencies(self):
        A=np.ones((1,37),np.int64);B=np.ones((37,17),np.int64)
        _,stats=run_matmul(A,B,'lut',4)
        events=stats.lut['events']
        for resource in ('bus','builder','execute','control'):
            seq=sorted([e for e in events if e['resource']==resource],key=lambda e:e['start'])
            self.assertTrue(all(a['end']<=b['start'] for a,b in zip(seq,seq[1:])))
        for gi in range(5):
            build=next(e for e in events if e['kind']=='build' and e['group']==gi)
            weight=next(e for e in events if e['kind']=='weight_load' and e['group']==gi)
            execute=next(e for e in events if e['kind']=='lookup_accumulate' and e['group']==gi)
            self.assertGreaterEqual(execute['start'],max(build['end'],weight['end']))


if __name__=='__main__':unittest.main(verbosity=2)
