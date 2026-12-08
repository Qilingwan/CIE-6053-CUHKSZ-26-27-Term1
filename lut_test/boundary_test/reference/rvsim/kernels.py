"""Code generators for matrix multiply on the simulator, plus host-side helpers.

All kernels compute C[M,N] (int32) = sum_k A[m,k] * B[k,n].
Implementations:
  scalar : plain RV32IM triple loop (naive baseline).
  scalar_opt: RV32IM, contiguous layout + 4x unrolled K loop (optimized baseline). Elements stored as int8/16/32
           (sub-byte types are stored one per byte: a scalar core can't do better
           without unpacking).
  gemm   : GEMM_SET / GEMM_CAL / GEMM_WB on the 4x4 PE array (M, N padded to 4).
  gemm_blk: same instructions, BLOCKED tile layout -> burst loads (our extension).
  gemm_vec: blocked 1x16 geometry (type flag 16); N padded to 16, M unpadded.
  gemm_hybrid: dispatch M=1 INT2/INT4 to gemm_vec, otherwise gemm_blk.
  dot    : FlexBits DOT.{H,B,N,C}: A row-major and B column-major, packed along K
           into 32-bit words (K padded to 32/bits).
"""
import numpy as np
from .assembler import assemble
from .rv32 import CPU, Memory
from .accel import AIAccel, TYPE_BITS

BITS_TO_TYPE = {v: k for k, v in TYPE_BITS.items()}
DOT_SUFFIX = {16: 'h', 8: 'b', 4: 'n', 2: 'c'}
LOAD = {1: 'lb', 2: 'lh', 4: 'lw'}

A_ADDR, B_ADDR, C_ADDR = 0x10000, 0x100000, 0x200000


def pad_to(x, mult):
    return -(-x // mult) * mult


def pack(arr, bits):
    """Pack a 1-D int array into little-endian bytes, `bits` per element."""
    arr = np.asarray(arr, dtype=np.int64).ravel()
    if bits >= 8:
        return arr.astype({8: '<i1', 16: '<i2', 32: '<i4'}[bits]).tobytes()
    per = 8 // bits
    arr = np.concatenate([arr, np.zeros((-len(arr)) % per, np.int64)])
    u = (arr & ((1 << bits) - 1)).reshape(-1, per)
    shifts = np.arange(per) * bits
    return (u << shifts).sum(axis=1).astype(np.uint8).tobytes()


# ---------------------------------------------------------------- scalar
def scalar_asm(M, N, K, eb):
    """A stored K x M, B stored K x N (same layout as GEMM), eb = bytes/element."""
    ld = LOAD[eb]
    return f"""
    li s0, {A_ADDR}
    li s1, {B_ADDR}
    li s2, {C_ADDR}
    li s3, {M}
    li s4, {N}
    li s5, {K}
    li s6, {M * eb}         # row stride of A
    li s7, {N * eb}         # row stride of B
    li t0, 0                # i
Li: li t1, 0                # j
Lj: li t3, 0                # acc
    li t2, 0                # k
    li a0, {eb}
    mul a1, t0, a0
    add a1, s0, a1          # pA = A + i*eb
    mul a2, t1, a0
    add a2, s1, a2          # pB = B + j*eb
Lk: {ld} t4, 0(a1)
    {ld} t5, 0(a2)
    mul t4, t4, t5
    add t3, t3, t4
    add a1, a1, s6
    add a2, a2, s7
    addi t2, t2, 1
    blt t2, s5, Lk
    mul a3, t0, s4          # C + (i*N + j)*4
    add a3, a3, t1
    slli a3, a3, 2
    add a3, s2, a3
    sw t3, 0(a3)
    addi t1, t1, 1
    blt t1, s4, Lj
    addi t0, t0, 1
    blt t0, s3, Li
    ecall
"""


def scalar_opt_asm(M, N, K, eb):
    """Optimized scalar baseline: contiguous rows (A row-major, B column-major),
    K loop unrolled x4, pointer-bump addressing. K must be a multiple of 4."""
    assert K % 4 == 0
    ld = LOAD[eb]
    body = ''.join(f"""    {ld} t4, {u * eb}(a1)
    {ld} t5, {u * eb}(a2)
    mul t4, t4, t5
    add t3, t3, t4
""" for u in range(4))
    return f"""
    li s0, {A_ADDR}
    li s1, {B_ADDR}
    li s2, {C_ADDR}
    li s3, {M}
    li s4, {N}
    li s5, {K * eb}         # row stride in bytes
    mv a3, s2
    li t0, 0
    mv a4, s0
Li: li t1, 0
    mv a5, s1
Lj: li t3, 0
    mv a1, a4
    mv a2, a5
    add a6, a4, s5
Lk:
{body}    addi a1, a1, {4 * eb}
    addi a2, a2, {4 * eb}
    blt a1, a6, Lk
    sw t3, 0(a3)
    addi a3, a3, 4
    add a5, a5, s5
    addi t1, t1, 1
    blt t1, s4, Lj
    add a4, a4, s5
    addi t0, t0, 1
    blt t0, s3, Li
    ecall
"""


# ---------------------------------------------------------------- GEMM
def gemm_asm(M, N, K, bits, blocked=False, vector=False):
    """CPU tile loop; padded dimensions must match the selected PE geometry."""
    rows, cols = (1, 16) if vector else (4, 4)
    assert M % rows == 0 and N % cols == 0
    if vector and not blocked:
        raise ValueError('1x16 GEMM requires blocked layout')
    t = BITS_TO_TYPE[bits] | (8 if blocked else 0) | (16 if vector else 0)
    tileA = ((K if blocked else 1) * rows * bits + 7) // 8
    tileB = ((K if blocked else 1) * cols * bits + 7) // 8
    extra_stride = f'li s6, {tileB}' if vector else ''
    b_stride = 's6' if vector else 's5'
    return f"""
    li s0, {A_ADDR}
    li s1, {B_ADDR}
    li s2, {C_ADDR}
    li t0, {(M << 16) | N}
    li t1, {(t << 16) | K}
    gemm.set t0, t1
    li s3, {M}
    li s4, {N}
    li s5, {tileA}          # byte step between tiles
    {extra_stride}
    li t0, 0                # i0
    mv a1, s0               # A tile base
Li: li t1, 0                # j0
    mv a2, s1               # B tile base
    mul a3, t0, s4
    slli a3, a3, 2
    add a3, s2, a3          # C + i0*N*4
Lj: gemm.cal a1, a2
    gemm.wb a3
    add a2, a2, {b_stride}
    addi a3, a3, {cols * 4}
    addi t1, t1, {cols}
    blt t1, s4, Lj
    add a1, a1, s5
    addi t0, t0, {rows}
    blt t0, s3, Li
    ecall
"""


# ---------------------------------------------------------------- DOT
def dot_asm(M, N, K, bits):
    """A: M rows of K packed elements, B: N rows (columns of B) of K packed elements."""
    per = 32 // bits
    assert K % per == 0
    W = K // per            # 32-bit words per row
    sfx = DOT_SUFFIX[bits]
    return f"""
    li s0, {A_ADDR}
    li s1, {B_ADDR}
    li s2, {C_ADDR}
    li s3, {M}
    li s4, {N}
    li s5, {W * 4}          # row stride in bytes
    mv a3, s2               # C pointer
    li t0, 0
    mv a4, s0               # A row
Li: li t1, 0
    mv a5, s1               # B row
Lj: li t3, 0
    mv a1, a4
    mv a2, a5
    add a6, a4, s5          # end of A row
Lk: lw t4, 0(a1)
    lw t5, 0(a2)
    dot.{sfx} t6, t4, t5
    add t3, t3, t6
    addi a1, a1, 4
    addi a2, a2, 4
    blt a1, a6, Lk
    sw t3, 0(a3)
    addi a3, a3, 4
    add a5, a5, s5
    addi t1, t1, 1
    blt t1, s4, Lj
    add a4, a4, s5
    addi t0, t0, 1
    blt t0, s3, Li
    ecall
"""


# ---------------------------------------------------------------- runner
def resolve_mode(mode, rows, bits):
    """Validated batch-1 low-bit policy; first/last INT8 layers keep 4x4."""
    if mode == 'gemm_hybrid':
        return 'gemm_vec' if rows == 1 and bits in (2, 4) else 'gemm_blk'
    return mode


def run_matmul(A, B, mode, bits, cpu_cycles=None, accel_cycles=None):
    """A: (M,K) int, B: (K,N) int. Returns (C as np.int32 (M,N), Stats)."""
    A = np.asarray(A, np.int64); B = np.asarray(B, np.int64)
    if A.ndim != 2 or B.ndim != 2 or not all(A.shape) or not all(B.shape) or A.shape[1] != B.shape[0]:
        raise ValueError('Expected compatible nonempty matrices')
    if bits not in BITS_TO_TYPE:
        raise ValueError('Unsupported element width')
    M, K = A.shape; N = B.shape[1]
    mode = resolve_mode(mode, M, bits)
    mem = Memory(1 << 23)
    if mode == 'lut':
        return run_lut_matmul(A, B, bits, cpu_cycles, accel_cycles)
    if mode == 'scalar':
        eb = max(1, bits // 8)
        mem.write(A_ADDR, pack(A.T, eb * 8))
        mem.write(B_ADDR, pack(B, eb * 8))
        src, Mo, No = scalar_asm(M, N, K, eb), M, N
    elif mode == 'scalar_opt':
        eb = max(1, bits // 8)
        Kp = pad_to(K, 4)
        Ap = np.zeros((M, Kp), np.int64); Ap[:, :K] = A
        Bp = np.zeros((N, Kp), np.int64); Bp[:, :K] = B.T
        mem.write(A_ADDR, pack(Ap, eb * 8))
        mem.write(B_ADDR, pack(Bp, eb * 8))
        src, Mo, No = scalar_opt_asm(M, N, Kp, eb), M, N
    elif mode == 'gemm':
        Mp, Np = pad_to(M, 4), pad_to(N, 4)
        Ap = np.zeros((Mp, K), np.int64); Ap[:M] = A
        Bp = np.zeros((K, Np), np.int64); Bp[:, :N] = B
        mem.write(A_ADDR, pack(Ap.T, bits))
        mem.write(B_ADDR, pack(Bp, bits))
        src, Mo, No = gemm_asm(Mp, Np, K, bits), Mp, Np
    elif mode == 'gemm_vec':
        Mp, Np = M, pad_to(N, 16)
        Bp = np.zeros((K, Np), np.int64); Bp[:, :N] = B
        # Each row is separately byte-aligned, including odd INT2/INT4 K.
        a_raw = b''.join(pack(row, bits) for row in A)
        b_raw = pack(Bp.reshape(K, Np // 16, 16).transpose(1, 0, 2), bits)
        if max(Mp, Np, K) > 65535 or A_ADDR + len(a_raw) > B_ADDR or B_ADDR + len(b_raw) > C_ADDR or C_ADDR + Mp*Np*4 > len(mem.b):
            raise ValueError('1x16 matrices exceed instruction or memory capacity')
        mem.write(A_ADDR, a_raw)
        mem.write(B_ADDR, b_raw)
        src, Mo, No = gemm_asm(Mp, Np, K, bits, blocked=True, vector=True), Mp, Np
    elif mode == 'gemm_blk':
        Mp, Np = pad_to(M, 4), pad_to(N, 4)
        Ap = np.zeros((Mp, K), np.int64); Ap[:M] = A
        Bp = np.zeros((K, Np), np.int64); Bp[:, :N] = B
        # blocked layout: tile i -> K x 4 contiguous
        Ab = Ap.reshape(Mp // 4, 4, K).transpose(0, 2, 1)
        Bb = Bp.reshape(K, Np // 4, 4).transpose(1, 0, 2)
        mem.write(A_ADDR, pack(Ab, bits))
        mem.write(B_ADDR, pack(Bb, bits))
        src, Mo, No = gemm_asm(Mp, Np, K, bits, blocked=True), Mp, Np
    elif mode == 'dot':
        Kp = pad_to(K, 32 // bits)
        Ap = np.zeros((M, Kp), np.int64); Ap[:, :K] = A
        Bp = np.zeros((N, Kp), np.int64); Bp[:, :K] = B.T
        mem.write(A_ADDR, pack(Ap, bits))
        mem.write(B_ADDR, pack(Bp, bits))
        src, Mo, No = dot_asm(M, N, Kp, bits), M, N
    else:
        raise ValueError(mode)
    code, _ = assemble(src)
    mem.write(0, code)
    cpu = CPU(mem, AIAccel(accel_cycles), cpu_cycles)
    st = cpu.run(0)
    C = np.frombuffer(mem.read(C_ADDR, Mo * No * 4), '<i4').reshape(Mo, No)[:M, :N]
    return C.copy(), st


def lut_asm(descriptor):
    """CPU launches a blocking descriptor-driven LUT pipeline."""
    return f"li t0, {descriptor}\nlut.run t0\necall\n"


def run_lut_matmul(A, B, bits, cpu_cycles=None, accel_cycles=None):
    """Fixed-profile batch-1 LUT. Weight bit-plane packing is offline host work.

    Descriptor traffic, launch and CPU setup/termination are timed; host packing
    and im2col are excluded, as for the existing GEMM kernels.
    """
    import struct
    from .lut import MAGIC, VERSION, PROFILES, DESCRIPTOR_ADDR
    if bits not in PROFILES or A.shape[0] != 1 or not 1 <= B.shape[1] <= 128:
        raise ValueError('LUT kernel supports M=1, N<=128, INT2/INT4 only')
    K, N = A.shape[1], B.shape[1]
    if not 1 <= K <= 65535:
        raise ValueError('LUT K out of range')
    maximum = (1 << (bits - 1)) - 1
    if A.min() < 0 or A.max() > maximum or B.min() < -maximum-1 or B.max() > maximum:
        raise ValueError('LUT operands outside configured signed ranges')
    g = PROFILES[bits]['group']
    groups = (K + g - 1) // g
    ap = np.zeros(groups * g, np.int64); ap[:K] = A[0]
    bp = np.zeros((groups * g, N), np.int64); bp[:K] = B
    raw_a = pack(ap, bits)
    raw_weights = bytearray()
    for gi in range(groups):
        block = bp[gi*g:(gi+1)*g] & ((1 << bits) - 1)
        indices = np.zeros((bits, N), np.int64)
        for bit in range(bits):
            for element in range(g):
                indices[bit] |= ((block[element] >> bit) & 1) << element
        raw_weights.extend(pack(indices, g))
    mem = Memory(1 << 23)
    if A_ADDR + len(raw_a) > B_ADDR or B_ADDR + len(raw_weights) > C_ADDR:
        raise ValueError('LUT inputs exceed allocated memory regions')
    mem.write(A_ADDR, raw_a); mem.write(B_ADDR, bytes(raw_weights))
    mem.write(DESCRIPTOR_ADDR, struct.pack('<10I', MAGIC, VERSION, K, N, bits,
                                          A_ADDR, B_ADDR, C_ADDR, 0, 0))
    code, _ = assemble(lut_asm(DESCRIPTOR_ADDR)); mem.write(0, code)
    cpu = CPU(mem, AIAccel(accel_cycles), cpu_cycles)
    stats = cpu.run(0)
    result = np.frombuffer(mem.read(C_ADDR, N * 4), '<i4').reshape(1, N).copy()
    return result, stats
