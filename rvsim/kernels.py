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
  gemm_reuse / gemm_reuse_sw / gemm_fused: gemm_hybrid geometry plus, cumulatively,
           operand-tile reuse, subword PE lanes, and fused requantizing write-back
           (see EXTENSIONS and the accel.py docstring).
  gemm_implicit / gemm_ternary / gemm_final: gemm_fused plus implicit im2col for
           convolutions (GEMM_FMAP), the ternary popcount datapath for 2-bit
           layers, or both.
  dot    : FlexBits DOT.{H,B,N,C}: A row-major and B column-major, packed along K
           into 32-bit words (K padded to 32/bits).
"""
import numpy as np
from .assembler import assemble
from .rv32 import CPU, Memory
from .accel import AIAccel, TYPE_BITS, DEFAULT_ACCEL_CYCLES

BITS_TO_TYPE = {v: k for k, v in TYPE_BITS.items()}
DOT_SUFFIX = {16: 'h', 8: 'b', 4: 'n', 2: 'c'}
LOAD = {1: 'lb', 2: 'lh', 4: 'lw'}

A_ADDR, B_ADDR, C_ADDR = 0x10000, 0x100000, 0x200000
Q_ADDR = 0x8000          # GEMM_QSET block (fused modes)
FMAP_DESC = 0x9000       # GEMM_FMAP descriptor (implicit im2col); the map itself sits at A_ADDR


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
def gemm_plan(M, N, K, bits, blocked=False, vector=False, reuse_cap=None,
              implicit=False, ternary=False):
    """Tile geometry, tile sizes in bytes and loop order for a padded GEMM.

    With reuse_cap (operand buffer bytes) the order is chosen by choose_order;
    without it the original row-tile-outer loop is used and nothing is reused.
    Implicit im2col streams no A bytes (tileA = 0); ternary A is 1 bit/element.
    """
    rows, cols = (1, 16) if vector else (4, 4)
    assert M % rows == 0 and N % cols == 0
    a_bits = 1 if ternary else bits
    tileA = 0 if implicit else ((K if blocked else 1) * rows * a_bits + 7) // 8
    tileB = ((K if blocked else 1) * cols * bits + 7) // 8
    order, reuse = ('ij', False) if reuse_cap is None else \
        choose_order(M // rows, N // cols, tileA, tileB, reuse_cap)
    return dict(rows=rows, cols=cols, tileA=tileA, tileB=tileB, order=order, reuse=reuse)


def gemm_asm(M, N, K, bits, blocked=False, vector=False,
             reuse_cap=None, subword=False, fused=False, implicit=False, ternary=False):
    """CPU tile loop; padded dimensions must match the selected PE geometry.

    Order 'ij' walks row tiles outside and column tiles inside (A tile resident),
    'ji' the reverse (B tile resident); see gemm_plan. With reuse the first inner
    tile is peeled and the remaining inner GEMM_CALs reuse the resident tile.
    fused=True configures GEMM_QSET from Q_ADDR and writes 8-bit outputs with
    GEMM_WBQ (row stride N bytes) instead of int32 GEMM_WB.
    implicit=True loads the feature map with GEMM_FMAP from FMAP_DESC and passes
    output-pixel indices instead of A tile addresses; ternary=True selects the
    popcount datapath (and replaces subword lanes).
    """
    if vector and not blocked:
        raise ValueError('1x16 GEMM requires blocked layout')
    if (reuse_cap is not None or subword or implicit or ternary) and not blocked:
        raise ValueError('Operand reuse, subword lanes, implicit im2col and ternary '
                         'require blocked layout')
    plan = gemm_plan(M, N, K, bits, blocked, vector, reuse_cap, implicit, ternary)
    rows, cols, tileA, tileB = plan['rows'], plan['cols'], plan['tileA'], plan['tileB']
    order, reuse = plan['order'], plan['reuse']
    if implicit and order == 'ij' and reuse:
        raise ValueError('Implicit im2col has no A tile to keep resident')
    t = (BITS_TO_TYPE[bits] | (8 if blocked else 0) | (16 if vector else 0)
         | (64 if ternary else 32 if subword else 0))
    cal = 'gemm.cal.f' if implicit else 'gemm.cal'
    a_init = 'li a1, 0                # first output pixel' if implicit else 'mv a1, s0               # A tile base'
    a_step = rows if implicit else tileA
    esz = 1 if fused else 4
    head = f"""
    li s0, {A_ADDR}
    li s1, {B_ADDR}
    li s2, {C_ADDR}
    li t0, {(M << 16) | N}
    li t1, {(t << 16) | K}
    gemm.set t0, t1
"""
    if fused:
        head += f"""    li t2, {Q_ADDR}
    gemm.qset t2
"""
    if implicit:
        head += f"""    li t2, {FMAP_DESC}
    gemm.fmap t2
"""
    wb = 'gemm.wbq a3, t1' if fused else 'gemm.wb a3'
    if order == 'ij':
        # B tiles step by tileB; s5 (the A step) serves both only when they are equal.
        own_b = a_step != tileB
        extra_stride = f'li s6, {tileB}' if own_b else ''
        b_stride = 's6' if own_b else 's5'
        step = f"""    {wb}
    add a2, a2, {b_stride}
    addi a3, a3, {cols * esz}
    addi t1, t1, {cols}
"""
        c_row = '' if fused else '\n    slli a3, a3, 2'
        if reuse:
            inner = f"""    gemm.cal a1, a2
{step}    bge t1, s4, Lx
Lj: gemm.cal.ra a1, a2
{step}    blt t1, s4, Lj
Lx: """
        else:
            inner = f"""Lj: {cal} a1, a2
{step}    blt t1, s4, Lj
"""
        return head + f"""    li s3, {M}
    li s4, {N}
    li s5, {a_step}          # byte step between tiles
    {extra_stride}
    li t0, 0                # i0
    {a_init}
Li: li t1, 0                # j0
    mv a2, s1               # B tile base
    mul a3, t0, s4{c_row}
    add a3, s2, a3          # C + i0*N*esz
{inner}    add a1, a1, s5
    addi t0, t0, {rows}
    blt t0, s3, Li
    ecall
"""
    if order != 'ji':
        raise ValueError(order)
    step = f"""    {wb}
    add a1, a1, s5
    add a3, a3, s7
    addi t0, t0, {rows}
"""
    if reuse:
        inner = f"""    {cal} a1, a2
{step}    bge t0, s3, Lx
Li: {cal + ('rb' if implicit else '.rb')} a1, a2
{step}    blt t0, s3, Li
Lx: """
    else:
        inner = f"""Li: {cal} a1, a2
{step}    blt t0, s3, Li
"""
    return head + f"""    li s3, {M}
    li s4, {N}
    li s5, {a_step}          # A tile step
    li s6, {tileB}          # B tile step
    li s7, {rows * N * esz}   # C step between row tiles
    li t1, 0                # j0
    mv a2, s1               # B tile base
    mv a4, s2               # C column base
Lj: li t0, 0                # i0
    {a_init.split('#')[0].strip()}
    mv a3, a4
{inner}    add a2, a2, s6
    addi a4, a4, {cols * esz}
    addi t1, t1, {cols}
    blt t1, s4, Lj
    ecall
"""


def choose_order(Mt, Nt, na, nb, cap):
    """Loop order and reuse that minimise streamed operand bytes.

    'ij' keeps an A tile resident across Nt column tiles, 'ji' keeps a B tile
    resident across Mt row tiles; a tile larger than the buffer cannot be kept.
    """
    plans = [(Mt * Nt * (na + nb), 'ij', False)]
    if na <= cap and Nt > 1:
        plans.append((Mt * na + Mt * Nt * nb, 'ij', True))
    if nb <= cap and Mt > 1:
        plans.append((Nt * nb + Mt * Nt * na, 'ji', True))
    _, order, reuse = min(plans, key=lambda p: p[0])
    return order, reuse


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
# Exploratory modes: the gemm_hybrid geometry policy plus cumulative extensions.
EXTENSIONS = {
    'gemm_reuse': dict(reuse=True),
    'gemm_reuse_sw': dict(reuse=True, subword=True),
    'gemm_fused': dict(reuse=True, subword=True, fused=True),
    'gemm_implicit': dict(reuse=True, subword=True, fused=True, implicit=True),
    'gemm_ternary': dict(reuse=True, subword=True, fused=True, ternary=True),
    'gemm_final': dict(reuse=True, subword=True, fused=True, implicit=True, ternary=True),
}


def resolve_mode(mode, rows, bits):
    """Validated batch-1 low-bit policy; first/last INT8 layers keep 4x4."""
    if mode == 'gemm_hybrid' or mode in EXTENSIONS:
        return 'gemm_vec' if rows == 1 and bits in (2, 4) else 'gemm_blk'
    return mode


def fmap_bytes(fmap, bits):
    """GEMM_FMAP feature map: C x H x W elements packed in c, y, x order."""
    return pack(np.asarray(fmap['x'], np.int64).ravel(), bits)


def requant_block(requant, Np):
    """GEMM_QSET memory block: int32 M0, shift, qmax, then Np int32 biases."""
    bias = np.zeros(Np, np.int64)
    bias[:len(requant['bias'])] = requant['bias']
    words = np.concatenate([[requant['m0'], requant['shift'], requant['qmax']], bias])
    if np.abs(words).max() >= 1 << 31:
        raise ValueError('Requantization parameters exceed int32')
    return words.astype('<i4').tobytes()


def run_matmul(A, B, mode, bits, cpu_cycles=None, accel_cycles=None, requant=None, fmap=None):
    """A: (M,K) int, B: (K,N) int. Returns (C as np.int32 (M,N), Stats).

    requant (fused modes): dict(m0, shift, qmax, bias[N]) for GEMM_QSET;
    the result is then the fused 8-bit activation (M,N) instead of int32 sums.
    fmap (implicit-im2col modes, convolutions): dict(x=(C,H,W) ints, k, pad) whose
    im2col is A; the simulator then reads x instead of A. Ternary modes run 2-bit
    layers on the popcount datapath, which requires A in {0,1} and B in {-1,0,1}.
    """
    A = np.asarray(A, np.int64); B = np.asarray(B, np.int64)
    if A.ndim != 2 or B.ndim != 2 or not all(A.shape) or not all(B.shape) or A.shape[1] != B.shape[0]:
        raise ValueError('Expected compatible nonempty matrices')
    if bits not in BITS_TO_TYPE:
        raise ValueError('Unsupported element width')
    M, K = A.shape; N = B.shape[1]
    ext = EXTENSIONS.get(mode, {})
    if requant is not None and not ext.get('fused'):
        raise ValueError('requant requires a fused mode')
    if fmap is not None and not ext.get('implicit'):
        raise ValueError('fmap requires an implicit-im2col mode')
    ternary = ext.get('ternary', False) and bits == 2
    if ternary and (not np.isin(A, (0, 1)).all() or not np.isin(B, (-1, 0, 1)).all()):
        raise ValueError('Ternary layers need A in {0,1} and B in {-1,0,1}')
    a_bits = 1 if ternary else bits
    cap = dict(DEFAULT_ACCEL_CYCLES, **(accel_cycles or {}))['tile_buf_bytes'] \
        if ext.get('reuse') else None
    opts = dict(reuse_cap=cap, subword=ext.get('subword', False), fused=requant is not None,
                implicit=fmap is not None, ternary=ternary)
    mode = resolve_mode(mode, M, bits)
    mem = Memory(1 << 23)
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
        a_raw = fmap_bytes(fmap, a_bits) if fmap is not None else \
            b''.join(pack(row, a_bits) for row in A)
        b_raw = pack(Bp.reshape(K, Np // 16, 16).transpose(1, 0, 2), bits)
        if max(Mp, Np, K) > 65535 or A_ADDR + len(a_raw) > B_ADDR or B_ADDR + len(b_raw) > C_ADDR or C_ADDR + Mp*Np*4 > len(mem.b):
            raise ValueError('1x16 matrices exceed instruction or memory capacity')
        mem.write(A_ADDR, a_raw)
        mem.write(B_ADDR, b_raw)
        src, Mo, No = gemm_asm(Mp, Np, K, bits, blocked=True, vector=True, **opts), Mp, Np
    elif mode == 'gemm_blk':
        Mp, Np = pad_to(M, 4), pad_to(N, 4)
        Ap = np.zeros((Mp, K), np.int64); Ap[:M] = A
        Bp = np.zeros((K, Np), np.int64); Bp[:, :N] = B
        # blocked layout: tile i -> K x 4 contiguous
        Ab = Ap.reshape(Mp // 4, 4, K).transpose(0, 2, 1)
        Bb = Bp.reshape(K, Np // 4, 4).transpose(1, 0, 2)
        # Tiles are packed separately so each starts on a byte (1-bit A, odd K).
        mem.write(A_ADDR, fmap_bytes(fmap, a_bits) if fmap is not None else
                  b''.join(pack(tile, a_bits) for tile in Ab))
        mem.write(B_ADDR, pack(Bb, bits))
        src, Mo, No = gemm_asm(Mp, Np, K, bits, blocked=True, **opts), Mp, Np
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
    if len(code) > Q_ADDR:
        raise ValueError('Program overlaps the requantization block')
    mem.write(0, code)
    if requant is not None:
        block = requant_block(requant, No)
        if Q_ADDR + len(block) > FMAP_DESC:
            raise ValueError('Requantization block exceeds its region')
        mem.write(Q_ADDR, block)
    if fmap is not None:
        C, H, W = np.shape(fmap['x'])
        mem.write(FMAP_DESC, np.array([A_ADDR, C, H, W, fmap['k'], fmap['pad']], '<i4').tobytes())
    cpu = CPU(mem, AIAccel(accel_cycles), cpu_cycles)
    st = cpu.run(0)
    if requant is not None:
        C = np.frombuffer(mem.read(C_ADDR, Mo * No), np.uint8).reshape(Mo, No)[:M, :N]
        return C.astype(np.int32), st
    C = np.frombuffer(mem.read(C_ADDR, Mo * No * 4), '<i4').reshape(Mo, No)[:M, :N]
    return C.copy(), st
