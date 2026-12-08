"""Custom AI instructions on opcode 0x77, after the course slides (Session 7 / Session 2).

  funct7=0  GEMM_SET  rs1 = (M<<16)|N , rs2 = (type<<16)|K
  funct7=1  GEMM_CAL  rs1 = base address of A tile, rs2 = base address of B tile
  funct7=2  GEMM_WB   rs1 = write-back address of the 4x4 C tile
  funct7=3  DOT.{H,B,N,C}  rd = sum_i rs1[i]*rs2[i]  (FlexBits packed dot product)
            funct3: 0=H(2x16b) 1=B(4x8b) 2=N(8x4b) 3=C(16x2b); +4 = unsigned

GEMM data layout (as on the slides, M and N are the leading dimensions):
  A is stored K x M (row k holds A[0..M-1, k]),  B is stored K x N,
  C = A^T-layout x B, written as M x N int32, row stride N*4 bytes.
GEMM_CAL drives a 4x4 PE array: for k = 0..K-1 it loads 4 elements of A
and 4 of B and performs 16 MACs into the output registers.

type: 0=32-bit 1=16-bit 2=8-bit 3=4-bit 4=2-bit (3 and 4 are our FlexBits-style
extension; sub-byte elements are packed little-endian, element 0 in low bits).
type | 8 = BLOCKED layout (our extension): each 4-wide tile of A and of B is stored
contiguously as K x 4 elements, so GEMM_CAL can stream the whole tile in full
bus-width bursts instead of one short load per k-step. This lets 4-bit / 2-bit
data actually use the bandwidth saved by packing.

type | 16 selects a 1x16 array, and requires the blocked-layout flag (8).
GEMM_SET therefore selects both layout and geometry on the same accelerator.
All geometries retain 16 MACs/step; area and clock equivalence are not assumed.

Exploratory extensions (blocked layout only; unused by the original modes):

type | 32 = SUBWORD lanes: each PE splits its 8-bit multiplier into
  lanes = max(1, 8 // bits) narrow multipliers, so one PE step consumes
  `lanes` consecutive k values (INT4: 2, INT2: 4). PE cycles = ceil(K / lanes).

GEMM_CAL funct3 = operand reuse (gemm.cal / .ra / .rb / .rab):
  bit0 = reuse the A tile, bit1 = reuse the B tile held in the local tile
  buffer from the previous GEMM_CAL. A reused tile is neither read from memory
  nor counted as traffic. Each operand buffer holds one tile of at most
  `tile_buf_bytes`; larger tiles are not retained, and GEMM_SET clears both.

  funct7=4  GEMM_QSET rs1 = address of a requantization block, read once per
            layer: int32 M0, int32 shift, int32 qmax, then N int32 biases
            (one per padded output column, BIAS_FRAC_BITS fractional bits in
            accumulator units).
  funct7=5  GEMM_WBQ  rs1 = write-back address, rs2 = first column index j0.
            Fused requantize + ReLU with F = BIAS_FRAC_BITS, s = shift + F:
              q = clip((((acc << F) + bias[j]) * M0 + 2^(s-1)) >> s, 0, qmax)
            stored as one byte per element (row stride N bytes). Hardware per
            element: a 40-bit adder, a 40x32 multiplier, shifter and clamp.
"""
from .rv32 import MASK, sx

BIAS_FRAC_BITS = 8   # fractional bits of GEMM_QSET biases (finer than one accumulator unit)
TYPE_BITS = {0: 32, 1: 16, 2: 8, 3: 4, 4: 2}
DOT_BITS = {0: 16, 1: 8, 2: 4, 3: 2}

DEFAULT_ACCEL_CYCLES = dict(
    bus_bytes=4,      # data bus width per cycle (same 32-bit port as the CPU)
    set=1,
    cal_overhead=2,   # address-unit setup + PE drain
    pe_mac=1,         # one 4x4 outer-product step; overlapped with loads
    wb_overhead=1,
    dot=1,
    tile_buf_bytes=2048,  # capacity of each local operand tile buffer (reuse)
    requant=1,            # GEMM_WBQ multiply/shift/clamp stage
)


def unpack(word_bytes, bits, count, signed=True, start=0):
    v = int.from_bytes(word_bytes, 'little')
    out = []
    for i in range(start, start + count):
        e = (v >> (i * bits)) & ((1 << bits) - 1)
        out.append(sx(e, bits) if signed else e)
    return out


class AIAccel:
    def __init__(self, cycles=None):
        self.cyc = dict(DEFAULT_ACCEL_CYCLES, **(cycles or {}))
        if not isinstance(self.cyc['bus_bytes'], int) or self.cyc['bus_bytes'] <= 0:
            raise ValueError('bus_bytes must be a positive integer')
        self.M = self.N = self.K = 0
        self.bits = 8
        self.blocked = False
        self.tile_rows = self.tile_cols = 4
        self.lanes = 1
        self.held = {'A': None, 'B': None}   # unpacked tiles kept for reuse
        self.rq = None                       # (M0, shift, qmax, biases)
        self.out = [[0] * 4 for _ in range(4)]
        self.n_mac = 0

    def _load4(self, cpu, addr, bits):
        nbytes = max(1, 4 * bits // 8)
        cpu.st.mem_rd_bytes += nbytes
        cpu.st.mem_rd_ops += 1
        raw = cpu.mem.read(addr, nbytes)
        return unpack(raw, bits, 4), -(-nbytes // self.cyc['bus_bytes'])

    def _tile(self, cpu, name, addr, count, reuse):
        """Unpacked operand tile and its bus bursts (0 when reused from the buffer)."""
        if reuse:
            if self.held[name] is None:
                raise RuntimeError(f'GEMM_CAL reuses tile {name} that is not held')
            return self.held[name], 0
        n = (count * self.bits + 7) // 8
        cpu.st.mem_rd_bytes += n
        bursts = -(-n // self.cyc['bus_bytes'])
        cpu.st.mem_rd_ops += bursts
        vals = unpack(cpu.mem.read(addr, n), self.bits, count)
        self.held[name] = vals if n <= self.cyc['tile_buf_bytes'] else None
        return vals, bursts

    def _cal_blocked(self, cpu, a, b, f3):
        c, K = self.cyc, self.K
        rows, cols = self.tile_rows, self.tile_cols
        A, ba = self._tile(cpu, 'A', a, rows * K, f3 & 1)
        B, bb = self._tile(cpu, 'B', b, cols * K, f3 & 2)
        bursts = ba + bb
        acc = [[0] * cols for _ in range(rows)]
        for k in range(K):
            av, bv = A[rows * k:rows * k + rows], B[cols * k:cols * k + cols]
            for i in range(rows):
                ai, row = av[i], acc[i]
                for j in range(cols):
                    row[j] += ai * bv[j]
        self.out = acc
        self.n_mac += 16 * K
        # loads stream into a small tile buffer, overlapped with the PE array
        pe_steps = -(-K // self.lanes)
        return None, c['cal_overhead'] + max(bursts, pe_steps * c['pe_mac']), 'gemm_cal'

    def _tile_values(self):
        return [(i, j, v) for i, row in enumerate(self.out) for j, v in enumerate(row)]

    def execute(self, cpu, f7, f3, a, b, rd_old):
        c = self.cyc
        if f7 == 0:  # GEMM_SET
            self.M, self.N = a >> 16, a & 0xFFFF
            t, self.K = b >> 16, b & 0xFFFF
            if t & ~63 or (t & 7) not in TYPE_BITS:
                raise ValueError('Unsupported GEMM type')
            if t & 48 and not t & 8:
                raise ValueError('1x16 and subword GEMM require blocked layout')
            self.bits = TYPE_BITS[t & 7]
            self.blocked = bool(t & 8)
            self.tile_rows, self.tile_cols = (1, 16) if t & 16 else (4, 4)
            self.lanes = max(1, 8 // self.bits) if t & 32 else 1
            self.held = {'A': None, 'B': None}
            self.out = [[0] * self.tile_cols for _ in range(self.tile_rows)]
            return None, c['set'], 'gemm_set'
        if f7 == 1:  # GEMM_CAL
            bits = self.bits
            if self.blocked:
                return self._cal_blocked(cpu, a, b, f3)
            if f3:
                raise ValueError('Operand reuse requires blocked layout')
            rowA = self.M * bits // 8
            rowB = self.N * bits // 8
            acc = [[0] * 4 for _ in range(4)]
            load_cyc = 0
            for k in range(self.K):
                av, ca = self._load4(cpu, a + k * rowA, bits)
                bv, cb = self._load4(cpu, b + k * rowB, bits)
                load_cyc += max(ca + cb, c['pe_mac'])
                for i in range(4):
                    ai = av[i]
                    row = acc[i]
                    for j in range(4):
                        row[j] += ai * bv[j]
            self.out = acc
            self.n_mac += 16 * self.K
            return None, c['cal_overhead'] + load_cyc, 'gemm_cal'
        if f7 == 2:  # GEMM_WB
            for i in range(self.tile_rows):
                for j in range(self.tile_cols):
                    cpu.mem.store(a + (i * self.N + j) * 4, 4, self.out[i][j])
            cpu.st.mem_wr_bytes += 64
            cpu.st.mem_wr_ops += 16
            return None, c['wb_overhead'] + -(-64 // c['bus_bytes']), 'gemm_wb'
        if f7 == 4:  # GEMM_QSET
            n = 12 + 4 * self.N
            raw = cpu.mem.read(a, n)
            words = [int.from_bytes(raw[i:i + 4], 'little', signed=True) for i in range(0, n, 4)]
            m0, shift, qmax = words[:3]
            if not (0 < m0 < 1 << 31 and 0 < shift < 63 and 0 < qmax < 128):
                raise ValueError('Invalid requantization parameters')
            self.rq = (m0, shift, qmax, words[3:])
            bursts = -(-n // c['bus_bytes'])
            cpu.st.mem_rd_bytes += n
            cpu.st.mem_rd_ops += bursts
            return None, c['set'] + bursts, 'gemm_qset'
        if f7 == 5:  # GEMM_WBQ
            if self.rq is None:
                raise RuntimeError('GEMM_WBQ before GEMM_QSET')
            m0, shift, qmax, bias = self.rq
            for i, j, v in self._tile_values():
                s = shift + BIAS_FRAC_BITS
                acc = (sx(v, 32) << BIAS_FRAC_BITS) + bias[b + j]
                q = min(max((acc * m0 + (1 << (s - 1))) >> s, 0), qmax)
                cpu.mem.store(a + i * self.N + j, 1, q)
            n = self.tile_rows * self.tile_cols
            beats = -(-n // c['bus_bytes'])
            cpu.st.mem_wr_bytes += n
            cpu.st.mem_wr_ops += beats
            return None, c['wb_overhead'] + c['requant'] + beats, 'gemm_wbq'
        if f7 == 3:  # DOT
            bits = DOT_BITS[f3 & 3]
            signed = not (f3 & 4)
            n = 32 // bits
            xa = unpack(a.to_bytes(4, 'little'), bits, n, signed)
            xb = unpack(b.to_bytes(4, 'little'), bits, n, signed)
            self.n_mac += n
            return sum(p * q for p, q in zip(xa, xb)) & MASK, c['dot'], 'dot'
        raise RuntimeError(f"unknown custom funct7={f7}")
