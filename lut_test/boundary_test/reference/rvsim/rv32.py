"""RV32IM instruction-level simulator.

Executes real 32-bit RISC-V machine code from memory, counts cycles,
retired instructions and data-memory traffic. Custom opcode 0x77
(custom-3 space) is forwarded to an attached coprocessor (see accel.py).
"""
MASK = 0xFFFFFFFF


def sx(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def s32(v):
    return sx(v, 32)


class Memory:
    def __init__(self, size=1 << 22):
        self.b = bytearray(size)

    def load(self, addr, n, signed=False):
        return int.from_bytes(self.b[addr:addr + n], 'little', signed=signed) & MASK

    def store(self, addr, n, v):
        self.b[addr:addr + n] = (v & ((1 << (8 * n)) - 1)).to_bytes(n, 'little')

    def write(self, addr, data: bytes):
        self.b[addr:addr + len(data)] = data

    def read(self, addr, n):
        return bytes(self.b[addr:addr + n])


# Cycle cost per instruction class (simple in-order 5-stage core, RI5CY-like).
DEFAULT_CYCLES = dict(alu=1, mul=1, div=35, load=2, store=1,
                      branch=1, branch_taken=3, jump=2, system=1)


class Stats:
    def __init__(self):
        self.cycles = 0
        self.instret = 0
        self.by_class = {}
        self.mem_rd_bytes = 0   # data-memory bytes read (CPU + accelerator)
        self.mem_wr_bytes = 0   # data-memory bytes written
        self.mem_rd_ops = 0
        self.mem_wr_ops = 0

    def add(self, cls, cyc):
        self.cycles += cyc
        self.instret += 1
        self.by_class[cls] = self.by_class.get(cls, 0) + 1

    def as_dict(self):
        return dict(cycles=self.cycles, instret=self.instret,
                    mem_rd_bytes=self.mem_rd_bytes, mem_wr_bytes=self.mem_wr_bytes,
                    mem_rd_ops=self.mem_rd_ops, mem_wr_ops=self.mem_wr_ops,
                    by_class=dict(self.by_class))

    def __repr__(self):
        d = self.as_dict()
        return (f"cycles={d['cycles']:,} instret={d['instret']:,} "
                f"rd={d['mem_rd_bytes']:,}B wr={d['mem_wr_bytes']:,}B {d['by_class']}")


class CPU:
    def __init__(self, mem, accel=None, cycles=None):
        self.mem = mem
        self.x = [0] * 32
        self.pc = 0
        self.accel = accel
        self.cyc = dict(DEFAULT_CYCLES, **(cycles or {}))
        self.st = Stats()
        self.halted = False

    # -- memory helpers that count traffic --
    def dload(self, addr, n, signed):
        self.st.mem_rd_bytes += n
        self.st.mem_rd_ops += 1
        return self.mem.load(addr, n, signed)

    def dstore(self, addr, n, v):
        self.st.mem_wr_bytes += n
        self.st.mem_wr_ops += 1
        self.mem.store(addr, n, v)

    def run(self, entry=0, max_steps=10 ** 9):
        self.pc = entry
        self.halted = False
        n = 0
        while not self.halted:
            self.step()
            n += 1
            if n >= max_steps:
                raise RuntimeError("max_steps exceeded")
        return self.st

    def step(self):
        pc = self.pc
        inst = self.mem.load(pc, 4)
        op = inst & 0x7F
        rd = (inst >> 7) & 31
        f3 = (inst >> 12) & 7
        rs1 = (inst >> 15) & 31
        rs2 = (inst >> 20) & 31
        f7 = inst >> 25
        x = self.x
        a, b = x[rs1], x[rs2]
        npc = pc + 4
        r = None
        c = self.cyc

        if op == 0x33:  # R-type
            if f7 == 1:  # M extension
                sa, sb = s32(a), s32(b)
                if f3 == 0: r = sa * sb
                elif f3 == 1: r = (sa * sb) >> 32
                elif f3 == 2: r = (sa * b) >> 32
                elif f3 == 3: r = (a * b) >> 32
                elif f3 == 4:
                    if sb == 0: r = MASK
                    else:
                        q = abs(sa) // abs(sb)
                        r = q if (sa < 0) == (sb < 0) else -q
                elif f3 == 5: r = MASK if b == 0 else a // b
                elif f3 == 6:
                    if sb == 0: r = sa
                    else:
                        q = abs(sa) // abs(sb)
                        q = q if (sa < 0) == (sb < 0) else -q
                        r = sa - q * sb
                elif f3 == 7: r = a if b == 0 else a % b
                self.st.add('mul' if f3 < 4 else 'div', c['mul'] if f3 < 4 else c['div'])
            else:
                if f3 == 0: r = a - b if f7 == 0x20 else a + b
                elif f3 == 1: r = a << (b & 31)
                elif f3 == 2: r = int(s32(a) < s32(b))
                elif f3 == 3: r = int(a < b)
                elif f3 == 4: r = a ^ b
                elif f3 == 5: r = (s32(a) >> (b & 31)) if f7 == 0x20 else a >> (b & 31)
                elif f3 == 6: r = a | b
                elif f3 == 7: r = a & b
                self.st.add('alu', c['alu'])
        elif op == 0x13:  # I-type ALU
            imm = sx(inst >> 20, 12)
            sh = imm & 31
            if f3 == 0: r = a + imm
            elif f3 == 2: r = int(s32(a) < imm)
            elif f3 == 3: r = int(a < (imm & MASK))
            elif f3 == 4: r = a ^ (imm & MASK)
            elif f3 == 6: r = a | (imm & MASK)
            elif f3 == 7: r = a & (imm & MASK)
            elif f3 == 1: r = a << sh
            elif f3 == 5: r = (s32(a) >> sh) if (inst >> 30) & 1 else a >> sh
            self.st.add('alu', c['alu'])
        elif op == 0x03:  # loads
            addr = (a + sx(inst >> 20, 12)) & MASK
            n, sg = {0: (1, True), 1: (2, True), 2: (4, False), 4: (1, False), 5: (2, False)}[f3]
            r = self.dload(addr, n, sg)
            self.st.add('load', c['load'])
        elif op == 0x23:  # stores
            imm = sx(((inst >> 25) << 5) | ((inst >> 7) & 31), 12)
            self.dstore((a + imm) & MASK, 1 << f3, b)
            self.st.add('store', c['store'])
        elif op == 0x63:  # branches
            imm = sx(((inst >> 31) & 1) << 12 | ((inst >> 7) & 1) << 11 |
                     ((inst >> 25) & 0x3F) << 5 | ((inst >> 8) & 0xF) << 1, 13)
            sa, sb = s32(a), s32(b)
            t = {0: a == b, 1: a != b, 4: sa < sb, 5: sa >= sb, 6: a < b, 7: a >= b}[f3]
            if t:
                npc = (pc + imm) & MASK
            self.st.add('branch', c['branch_taken'] if t else c['branch'])
        elif op == 0x6F:  # jal
            imm = sx(((inst >> 31) & 1) << 20 | ((inst >> 12) & 0xFF) << 12 |
                     ((inst >> 20) & 1) << 11 | ((inst >> 21) & 0x3FF) << 1, 21)
            r = npc
            npc = (pc + imm) & MASK
            self.st.add('jump', c['jump'])
        elif op == 0x67:  # jalr
            r = npc
            npc = (a + sx(inst >> 20, 12)) & MASK & ~1
            self.st.add('jump', c['jump'])
        elif op == 0x37:  # lui
            r = inst & 0xFFFFF000
            self.st.add('alu', c['alu'])
        elif op == 0x17:  # auipc
            r = pc + (inst & 0xFFFFF000)
            self.st.add('alu', c['alu'])
        elif op == 0x73:  # ecall / ebreak -> halt
            self.halted = True
            self.st.add('system', c['system'])
        elif op == 0x77:  # custom AI instructions
            if self.accel is None:
                raise RuntimeError(f"custom instruction at pc={pc:#x} but no accelerator")
            r, cyc, cls = self.accel.execute(self, f7, f3, a, b, x[rd])
            self.st.add(cls, cyc)
        else:
            raise RuntimeError(f"illegal instruction {inst:#010x} at pc={pc:#x}")

        if rd and r is not None:
            x[rd] = r & MASK
        self.pc = npc
