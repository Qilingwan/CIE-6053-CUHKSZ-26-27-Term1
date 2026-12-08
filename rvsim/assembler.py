"""Two-pass RV32IM assembler (+ custom AI instructions) producing real machine code."""
import re

ABI = ['zero', 'ra', 'sp', 'gp', 'tp', 't0', 't1', 't2', 's0', 's1'] + \
      [f'a{i}' for i in range(8)] + [f's{i}' for i in range(2, 12)] + [f't{i}' for i in range(3, 7)]
REG = {n: i for i, n in enumerate(ABI)}
REG.update({f'x{i}': i for i in range(32)})
REG['fp'] = 8

R_OPS = {  # name: (funct7, funct3)
    'add': (0, 0), 'sub': (0x20, 0), 'sll': (0, 1), 'slt': (0, 2), 'sltu': (0, 3),
    'xor': (0, 4), 'srl': (0, 5), 'sra': (0x20, 5), 'or': (0, 6), 'and': (0, 7),
    'mul': (1, 0), 'mulh': (1, 1), 'mulhsu': (1, 2), 'mulhu': (1, 3),
    'div': (1, 4), 'divu': (1, 5), 'rem': (1, 6), 'remu': (1, 7)}
I_OPS = {'addi': 0, 'slti': 2, 'sltiu': 3, 'xori': 4, 'ori': 6, 'andi': 7}
SH_OPS = {'slli': (0, 1), 'srli': (0, 5), 'srai': (0x20, 5)}
LD_OPS = {'lb': 0, 'lh': 1, 'lw': 2, 'lbu': 4, 'lhu': 5}
ST_OPS = {'sb': 0, 'sh': 1, 'sw': 2}
BR_OPS = {'beq': 0, 'bne': 1, 'blt': 4, 'bge': 5, 'bltu': 6, 'bgeu': 7}
DOT_OPS = {'dot.h': 0, 'dot.b': 1, 'dot.n': 2, 'dot.c': 3,
           'dotu.h': 4, 'dotu.b': 5, 'dotu.n': 6, 'dotu.c': 7}
# funct3 bit0/bit1 = reuse A/B tile, bit2 = A from the GEMM_FMAP feature map (implicit im2col)
CAL_OPS = {'gemm.cal': 0, 'gemm.cal.ra': 1, 'gemm.cal.rb': 2, 'gemm.cal.rab': 3,
           'gemm.cal.f': 4, 'gemm.cal.frb': 6}
CUSTOM = 0x77


def enc_r(f7, rs2, rs1, f3, rd, op): return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op
def enc_i(imm, rs1, f3, rd, op): return ((imm & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op
def enc_s(imm, rs2, rs1, f3, op):
    return (((imm >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((imm & 0x1F) << 7) | op
def enc_b(imm, rs2, rs1, f3, op):
    return (((imm >> 12) & 1) << 31) | (((imm >> 5) & 0x3F) << 25) | (rs2 << 20) | (rs1 << 15) | \
           (f3 << 12) | (((imm >> 1) & 0xF) << 8) | (((imm >> 11) & 1) << 7) | op
def enc_u(imm, rd, op): return (imm & 0xFFFFF000) | (rd << 7) | op
def enc_j(imm, rd, op):
    return (((imm >> 20) & 1) << 31) | (((imm >> 1) & 0x3FF) << 21) | (((imm >> 11) & 1) << 20) | \
           (((imm >> 12) & 0xFF) << 12) | (rd << 7) | op


def hi_lo(v):
    v &= 0xFFFFFFFF
    lo = v & 0xFFF
    if lo >= 0x800:
        lo -= 0x1000
    hi = ((v - lo) >> 12) & 0xFFFFF
    return hi, lo


def fits12(v): return -2048 <= v < 2048


class AsmError(Exception):
    pass


def _num(s, labels=None):
    s = s.strip()
    if labels is not None and s in labels:
        return labels[s]
    return int(s, 0)


def _reg(s):
    s = s.strip()
    if s not in REG:
        raise AsmError(f"bad register '{s}'")
    return REG[s]


def _mem(s):
    m = re.fullmatch(r'\s*(-?[\w]*)\s*\(\s*(\w+)\s*\)\s*', s)
    if not m:
        raise AsmError(f"bad memory operand '{s}'")
    return int(m.group(1) or '0', 0), _reg(m.group(2))


def _size(mn, ops):
    """Number of 32-bit words an instruction expands to (known in pass 1)."""
    if mn == 'li':
        try:
            return 1 if fits12(_num(ops[1])) else 2
        except ValueError:
            return 2
    if mn == 'la':
        return 2
    return 1


def _parse(src):
    lines = []
    for raw in src.splitlines():
        line = raw.split('#')[0].strip()
        while ':' in line:
            lab, line = line.split(':', 1)
            lines.append(('label', lab.strip(), None))
            line = line.strip()
        if line:
            parts = line.split(None, 1)
            mn = parts[0].lower()
            ops = [o.strip() for o in parts[1].split(',')] if len(parts) > 1 else []
            lines.append(('inst', mn, ops))
    return lines


def assemble(src, base=0):
    """Assemble source text. Returns (bytes, labels)."""
    items = _parse(src)
    labels, pc = {}, base
    for kind, a, ops in items:
        if kind == 'label':
            labels[a] = pc
        else:
            pc += 4 * _size(a, ops)
    words, pc = [], base
    for kind, mn, ops in items:
        if kind == 'label':
            continue
        try:
            w = _encode(mn, ops, pc, labels)
        except (AsmError, KeyError, ValueError, IndexError) as e:
            raise AsmError(f"{mn} {', '.join(ops)}: {e}") from None
        words.extend(w)
        pc += 4 * len(w)
    return b''.join(w.to_bytes(4, 'little') for w in words), labels


def _encode(mn, ops, pc, labels):
    if mn in R_OPS:
        f7, f3 = R_OPS[mn]
        return [enc_r(f7, _reg(ops[2]), _reg(ops[1]), f3, _reg(ops[0]), 0x33)]
    if mn in I_OPS:
        imm = _num(ops[2])
        if not fits12(imm): raise AsmError("immediate out of range")
        return [enc_i(imm, _reg(ops[1]), I_OPS[mn], _reg(ops[0]), 0x13)]
    if mn in SH_OPS:
        f7, f3 = SH_OPS[mn]
        return [enc_r(f7, _num(ops[2]) & 31, _reg(ops[1]), f3, _reg(ops[0]), 0x13)]
    if mn in LD_OPS:
        imm, rs1 = _mem(ops[1])
        return [enc_i(imm, rs1, LD_OPS[mn], _reg(ops[0]), 0x03)]
    if mn in ST_OPS:
        imm, rs1 = _mem(ops[1])
        return [enc_s(imm, _reg(ops[0]), rs1, ST_OPS[mn], 0x23)]
    if mn in BR_OPS:
        off = _num(ops[2], labels) - pc
        return [enc_b(off, _reg(ops[1]), _reg(ops[0]), BR_OPS[mn], 0x63)]
    if mn in ('beqz', 'bnez'):
        off = _num(ops[1], labels) - pc
        return [enc_b(off, 0, _reg(ops[0]), 0 if mn == 'beqz' else 1, 0x63)]
    if mn == 'jal':
        if len(ops) == 1: ops = ['ra'] + ops
        return [enc_j(_num(ops[1], labels) - pc, _reg(ops[0]), 0x6F)]
    if mn == 'j':
        return [enc_j(_num(ops[0], labels) - pc, 0, 0x6F)]
    if mn == 'jalr':
        if len(ops) == 1: return [enc_i(0, _reg(ops[0]), 0, 1, 0x67)]
        if '(' in ops[1]:
            imm, rs1 = _mem(ops[1])
        else:
            rs1, imm = _reg(ops[1]), _num(ops[2]) if len(ops) > 2 else 0
        return [enc_i(imm, rs1, 0, _reg(ops[0]), 0x67)]
    if mn == 'ret':
        return [enc_i(0, 1, 0, 0, 0x67)]
    if mn in ('lui', 'auipc'):
        return [enc_u(_num(ops[1]) << 12, _reg(ops[0]), 0x37 if mn == 'lui' else 0x17)]
    if mn in ('li', 'la'):
        rd, v = _reg(ops[0]), _num(ops[1], labels)
        if mn == 'li' and fits12(v):
            return [enc_i(v, 0, 0, rd, 0x13)]
        hi, lo = hi_lo(v)
        return [enc_u(hi << 12, rd, 0x37), enc_i(lo, rd, 0, rd, 0x13)]
    if mn == 'mv':
        return [enc_i(0, _reg(ops[1]), 0, _reg(ops[0]), 0x13)]
    if mn == 'nop':
        return [enc_i(0, 0, 0, 0, 0x13)]
    if mn == 'ecall':
        return [0x00000073]
    if mn == 'ebreak':
        return [0x00100073]
    # ---- custom AI instructions ----
    if mn == 'gemm.set':
        return [enc_r(0, _reg(ops[1]), _reg(ops[0]), 0, 0, CUSTOM)]
    if mn in CAL_OPS:
        return [enc_r(1, _reg(ops[1]), _reg(ops[0]), CAL_OPS[mn], 0, CUSTOM)]
    if mn == 'gemm.wb':
        return [enc_r(2, 0, _reg(ops[0]), 0, 0, CUSTOM)]
    if mn == 'gemm.qset':
        return [enc_r(4, 0, _reg(ops[0]), 0, 0, CUSTOM)]
    if mn == 'gemm.fmap':
        return [enc_r(6, 0, _reg(ops[0]), 0, 0, CUSTOM)]
    if mn == 'gemm.wbq':
        return [enc_r(5, _reg(ops[1]), _reg(ops[0]), 0, 0, CUSTOM)]
    if mn in DOT_OPS:
        return [enc_r(3, _reg(ops[2]), _reg(ops[1]), DOT_OPS[mn], _reg(ops[0]), CUSTOM)]
    raise AsmError(f"unknown mnemonic '{mn}'")
