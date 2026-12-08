"""Exact INT2/INT4 subset-sum LUT and a 1x16 instruction-level GEMM prototype.

LUT numerical execution is Python/NumPy; LUT cycles are analytical estimates.
The 1x16 prototype executes assembled instructions on the existing RV32 CPU.
Neither model is RTL or an equal-area hardware comparison.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np

from rvsim.accel import AIAccel, unpack
from rvsim.assembler import assemble
from rvsim.kernels import A_ADDR, B_ADDR, C_ADDR, pack, pad_to
from rvsim.rv32 import CPU, Memory


def validate_int4(A, B):
    A, B = np.asarray(A), np.asarray(B)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[0]:
        raise ValueError('Expected compatible nonempty 2D matrices')
    if not all(A.shape) or not all(B.shape):
        raise ValueError('Empty matrices are unsupported')
    if A.dtype.kind not in 'iu' or B.dtype.kind not in 'iu':
        raise ValueError('Integer inputs required')
    if A.min() < 0 or A.max() > 7 or B.min() < -8 or B.max() > 7:
        raise ValueError('Prototype supports activations 0..7 and signed INT4 weights')
    return A.astype(np.int64), B.astype(np.int64)


class PackedLUTWeights:
    """Offline bit-plane packing, one g-bit index per weight bit and group.

    The NumPy array is a convenient host representation. packed_bytes reports
    the compact architecture representation, rather than Python object memory.
    """
    def __init__(self, B, group=4, *, weight_bits=4, activation_bits=4):
        if group not in (2, 4, 8):
            raise ValueError('group must be 2, 4, or 8')
        if weight_bits not in (2, 4) or activation_bits not in (2, 4):
            raise ValueError('Supported bit widths: 2 and 4')
        self.weight_bits = weight_bits
        self.activation_max = (1 << (activation_bits - 1)) - 1
        self.coefficients = tuple(1 << b for b in range(weight_bits - 1)) + (-(1 << (weight_bits - 1)),)
        B = np.asarray(B)
        if B.ndim != 2 or not all(B.shape) or B.dtype.kind not in 'iu':
            raise ValueError('Nonempty integer weights required')
        limit = 1 << (weight_bits - 1)
        if B.min() < -limit or B.max() >= limit:
            raise ValueError('Weights exceed configured signed range')
        self.K, self.N = B.shape
        self.group = group
        self.groups = math.ceil(self.K / group)
        padded = np.zeros((self.groups * group, self.N), np.int64)
        padded[:self.K] = B
        weights = (padded & ((1 << weight_bits) - 1)).reshape(self.groups, group, self.N)
        self.indices = np.zeros((self.groups, weight_bits, self.N), np.uint8)
        for bit in range(weight_bits):
            for element in range(group):
                self.indices[:, bit] |= (((weights[:, element] >> bit) & 1)
                                         << element).astype(np.uint8)
        self.packed_bytes = self.groups * math.ceil(weight_bits * group * self.N / 8)

    def multiply(self, A):
        A = np.asarray(A)
        if A.ndim != 2 or A.shape[1] != self.K or not A.shape[0]:
            raise ValueError('Activation shape does not match packed weights')
        if A.dtype.kind not in 'iu' or A.min() < 0 or A.max() > self.activation_max:
            raise ValueError('Activations exceed configured nonnegative range')
        padded = np.zeros((len(A), self.groups * self.group), np.int64)
        padded[:, :self.K] = A
        output = np.zeros((len(A), self.N), np.int64)
        for group_index in range(self.groups):
            a = padded[:, group_index * self.group:(group_index + 1) * self.group]
            table = np.zeros((len(A), 1 << self.group), np.int64)
            for element in range(self.group):
                start = 1 << element
                table[:, start:2 * start] = table[:, :start] + a[:, element, None]
            for bit, coefficient in enumerate(self.coefficients):
                output += coefficient * table[:, self.indices[group_index, bit]]
        return output.astype(np.int32)


@dataclass(frozen=True)
class LUTConfig:
    group: int = 4
    bus_bytes: int = 4
    lookup_ports: int = 4
    accumulator_lanes: int = 4
    builder_lanes: int = 1
    overlap: bool = False
    weight_bits: int = 4
    activation_bits: int = 4
    output_tile: int | None = None
    local_memory_bytes: int | None = None
    build_overlap: bool = False
    table_buffers: int = 1
    table_policy: str = 'rebuild'
    scheduled: bool = False


def lut_cost(M, K, N, config):
    """Streaming one table per row/group; all N INT32 accumulators resident.

    Build uses a dedicated adder bank and counts zero/singleton initialization.
    Each bit-plane performs N lookups followed by N shift/adds. The overlap
    case assumes independent LUT/accumulator stages and weight prefetch with
    two buffers. Four pipeline drain cycles per group are charged. No overlap
    is assumed between groups or between table construction and computation.
    Control is an explicit proposed-controller budget, NOT decoded RV32 ISA.
    """
    if config.scheduled:
        return scheduled_lut_cost(M, K, N, config)
    if (config.weight_bits, config.activation_bits) != (4, 4) or config.build_overlap or config.output_tile is not None or config.local_memory_bytes is not None:
        raise ValueError('Nonlegacy configurations require scheduled=True')
    g = config.group
    if g not in (2, 4, 8) or min(M, K, N, config.bus_bytes,
            config.lookup_ports, config.accumulator_lanes, config.builder_lanes) <= 0:
        raise ValueError('Invalid shape or hardware configuration')
    groups = math.ceil(K / g)
    count = M * groups
    entries = 1 << g
    # Zero + singleton entries are initialized separately, one write/cycle.
    init = g + 1
    build_steps = sum(math.ceil(((1 << level) - 1) / config.builder_lanes)
                      for level in range(1, g))
    build = count * (init + build_steps)
    a_bytes = math.ceil(g * 4 / 8)
    w_bytes = math.ceil(N * 4 * g / 8)
    a_load = count * math.ceil(a_bytes / config.bus_bytes)
    w_load = count * math.ceil(w_bytes / config.bus_bytes)
    lookup = count * 4 * math.ceil(N / config.lookup_ports)
    accum = count * 4 * math.ceil(N / config.accumulator_lanes)
    if config.overlap:
        per_group_compute = 4 * (math.ceil(N / min(config.lookup_ports,
                                                     config.accumulator_lanes)) + 1)
        execution = count * max(math.ceil(w_bytes / config.bus_bytes), per_group_compute)
    else:
        execution = w_load + lookup + accum
    writeback = M * math.ceil(N * 4 / config.bus_bytes)
    control = 1 + M * (2 * groups + 1)  # set; build/run per group; write per row
    total = control + a_load + build + execution + writeback
    return dict(config=asdict(config), cycles=total, control_cycles=control,
                activation_load_cycles=a_load, table_build_cycles=build,
                weight_load_cycles=w_load, lookup_service_cycles=lookup,
                accumulation_service_cycles=accum, overlapped_execution_cycles=execution,
                writeback_cycles=writeback, lookup_count=count * N * 4,
                subset_additions=count * (entries - 1 - g),
                read_bytes=count * (a_bytes + w_bytes), write_bytes=M * N * 4,
                table_bytes=entries, accumulator_bytes=N * 4,
                weight_buffer_bytes=w_bytes * (2 if config.overlap else 1),
                activation_buffer_bytes=a_bytes,
                local_state_bytes=entries + N * 4 + a_bytes +
                                  w_bytes * (2 if config.overlap else 1),
                port_implementation='assumed arbitrary-address multi-read table; area unverified',
                cycle_source='analytical model, not instruction-level execution')


def scheduled_lut_cost(M, K, N, config):
    """Conservative task schedule, not ISA/RTL execution.

    One shared, nonpreemptive bus; separate builder and execution unit.
    A complete weight tile must arrive before execution. With overlap=True,
    its load may overlap the previous execution (two weight buffers). Table
    slots remain occupied until execution ends. Builder writes one entry per
    cycle at minimum; lookup/accumulator pipeline drains once per bit plane.
    Retain policy stores ALL K-group tables when output columns are tiled.
    Control and writeback serialize rows/output tiles. No bank conflicts,
    cache misses or physical area estimates are modeled.
    """
    g, b = config.group, config.weight_bits
    positive = (M, K, N, config.bus_bytes, config.lookup_ports,
                config.accumulator_lanes, config.builder_lanes, config.table_buffers)
    if any(type(v) is not int or v <= 0 for v in positive):
        raise ValueError('Dimensions and resource counts must be positive integers')
    if g not in (2, 4, 8) or b not in (2, 4) or config.activation_bits not in (2, 4):
        raise ValueError('Unsupported group or bit width')
    if config.table_policy not in ('retain', 'rebuild'):
        raise ValueError('Unknown table policy')
    if config.build_overlap and config.table_buffers < 2:
        raise ValueError('Build overlap requires at least two table buffers')
    if config.output_tile is not None and (type(config.output_tile) is not int or config.output_tile <= 0):
        raise ValueError('output_tile must be positive')
    if config.local_memory_bytes is not None and (type(config.local_memory_bytes) is not int or config.local_memory_bytes <= 0):
        raise ValueError('local_memory_bytes must be positive')
    tile = min(N, config.output_tile or N)
    widths = [min(tile, N - start) for start in range(0, N, tile)]
    groups = math.ceil(K / g)
    entries = 1 << g
    entry_bytes = max(1, math.ceil((g * ((1 << (config.activation_bits - 1)) - 1)).bit_length() / 8))
    table_bytes = entries * entry_bytes
    retained = config.table_policy == 'retain' and len(widths) > 1
    slots = groups if retained else min(groups, config.table_buffers)
    a_bytes = math.ceil(g * config.activation_bits / 8)
    weight_bytes = math.ceil(tile * b * g / 8)
    weight_buffers = 2 if config.overlap else 1
    memory = dict(table_bytes=table_bytes, table_storage_bytes=slots * table_bytes,
                  accumulator_bytes=tile * 4, activation_buffer_bytes=a_bytes,
                  weight_buffer_bytes=weight_bytes * weight_buffers)
    capacity = sum(memory[k] for k in ('table_storage_bytes', 'accumulator_bytes',
                                      'activation_buffer_bytes', 'weight_buffer_bytes'))
    if config.local_memory_bytes is not None and capacity > config.local_memory_bytes:
        raise ValueError(f'Local memory needs {capacity} bytes, limit is {config.local_memory_bytes}')
    # Writes include zero/singletons and generated sums. builder_lanes counts
    # independent add/write lanes; zero/singleton initialization stays serial.
    build_duration = g + 1 + sum(math.ceil(((1 << level) - 1) / config.builder_lanes)
                                 for level in range(1, g))
    events = []
    bus = builder = execution = 0
    control_total = 0
    build_count = read_bytes = lookup_count = 0
    def event(resource, kind, start, duration, row, tile_index, group_index):
        if duration:
            events.append(dict(resource=resource, kind=kind, start=start,
                               end=start + duration, row=row, tile=tile_index, group=group_index))
        return start + duration
    for row in range(M):
        ready = [None] * groups
        free = [execution] * slots
        for ti, width in enumerate(widths):
            boundary = max(bus, builder, execution)
            control = 1 + 2 * groups + 1
            control_total += control
            base = event('control', 'control', boundary, control, row, ti, -1)
            bus = builder = execution = base
            weight_free = [base] * weight_buffers
            for gi in range(groups):
                slot = gi if retained else gi % slots
                if ready[gi] is None or not retained:
                    start = max(bus, builder, free[slot], base)
                    if not config.build_overlap:
                        start = max(start, execution)
                    loaded = event('bus', 'activation_load', start,
                                   math.ceil(a_bytes / config.bus_bytes), row, ti, gi)
                    bus = loaded
                    ready[gi] = event('builder', 'build', max(builder, loaded),
                                      build_duration, row, ti, gi)
                    builder = ready[gi]
                    build_count += 1
                    read_bytes += a_bytes
                wi = gi % weight_buffers
                weight_start = max(bus, weight_free[wi], base)
                if not config.overlap:
                    weight_start = max(weight_start, execution, ready[gi])
                wbytes = math.ceil(width * b * g / 8)
                bus = event('bus', 'weight_load', weight_start,
                            math.ceil(wbytes / config.bus_bytes), row, ti, gi)
                read_bytes += wbytes
                if config.overlap:
                    duration = b * (math.ceil(width / min(config.lookup_ports, config.accumulator_lanes)) + 1)
                else:
                    duration = b * (math.ceil(width / config.lookup_ports) + math.ceil(width / config.accumulator_lanes))
                execution = event('execute', 'lookup_accumulate', max(execution, ready[gi], bus),
                                  duration, row, ti, gi)
                weight_free[wi] = execution
                free[slot] = execution
                lookup_count += width * b
            bus = event('bus', 'writeback', max(bus, execution),
                        math.ceil(width * 4 / config.bus_bytes), row, ti, -1)
    total = max(bus, builder, execution)
    service = {kind: sum(e['end'] - e['start'] for e in events if e['kind'] == kind)
               for kind in ('activation_load', 'weight_load', 'build', 'lookup_accumulate', 'writeback')}
    # Exclusive wall-time attribution: one category per interval, even when
    # builder/bus/execute overlap. Unlike service times these sum to total.
    changes = {}
    for e in events:
        changes.setdefault(e['start'], []).append((e['resource'], 1))
        changes.setdefault(e['end'], []).append((e['resource'], -1))
    timeline = dict(control=0, compute=0, build=0, transfer=0, idle=0)
    priority = [('control', 'control'), ('execute', 'compute'), ('builder', 'build'), ('bus', 'transfer')]
    points = sorted(changes)
    active = {resource: 0 for resource, _ in priority}
    for left, right in zip(points, points[1:]):
        for resource, delta in changes[left]:
            active[resource] += delta
        category = next((name for resource, name in priority if active[resource]), 'idle')
        timeline[category] += right - left
    return dict(config=asdict(config), cycles=total, **memory, local_state_bytes=capacity,
                table_builds=build_count, table_build_cycles=service['build'],
                activation_load_cycles=service['activation_load'], weight_load_cycles=service['weight_load'],
                execution_service_cycles=service['lookup_accumulate'], writeback_cycles=service['writeback'],
                control_cycles=control_total, service_cycles=service, timeline_cycles=timeline,
                hidden_service_cycles=control_total + sum(service.values()) - total,
                lookup_count=lookup_count, subset_additions=build_count * (entries - 1 - g),
                read_bytes=read_bytes, write_bytes=M * N * 4, events=events,
                cycle_source='analytical task schedule, not instruction-level execution',
                resource_note='separate builder; abstract multi-read table; area and banks unverified')


class Array1x16(AIAccel):
    """Experimental meaning of blocked GEMM, using the same 16 MAC count."""
    def _cal_blocked(self, cpu, a, b):
        a_bytes = math.ceil(self.K * self.bits / 8)
        b_bytes = self.K * 16 * self.bits // 8
        av = unpack(cpu.mem.read(a, a_bytes), self.bits, self.K)
        bv = unpack(cpu.mem.read(b, b_bytes), self.bits, self.K * 16)
        self.flat_out = [0] * 16
        for k in range(self.K):
            for j in range(16):
                self.flat_out[j] += av[k] * bv[k * 16 + j]
        reads = math.ceil(a_bytes / self.cyc['bus_bytes']) + math.ceil(b_bytes / self.cyc['bus_bytes'])
        cpu.st.mem_rd_bytes += a_bytes + b_bytes
        cpu.st.mem_rd_ops += reads
        self.n_mac += 16 * self.K
        cycles = self.cyc['cal_overhead'] + max(reads, self.K * self.cyc['pe_mac'])
        return None, cycles, 'gemm_cal'

    def execute(self, cpu, f7, f3, a, b, rd_old):
        if f7 == 2:
            for j, value in enumerate(self.flat_out):
                cpu.mem.store(a + j * 4, 4, value)
            cpu.st.mem_wr_bytes += 64
            cpu.st.mem_wr_ops += 16
            cycles = self.cyc['wb_overhead'] + math.ceil(64 / self.cyc['bus_bytes'])
            return None, cycles, 'gemm_wb'
        return super().execute(cpu, f7, f3, a, b, rd_old)


def run_1x16(A, B, bus_bytes=4):
    A, B = validate_int4(A, B)
    M, K = A.shape
    N = B.shape[1]
    Np = pad_to(N, 16)
    if M > 65535 or K > 65535 or Np > 65535 or bus_bytes <= 0:
        raise ValueError('Shape exceeds demo instruction encoding')
    a_stride = math.ceil(K / 2)
    b_stride = K * 16 // 2
    padded = np.zeros((K, Np), np.int64)
    padded[:, :N] = B
    a_raw = b''.join(pack(row, 4) for row in A)
    b_raw = pack(padded.reshape(K, Np // 16, 16).transpose(1, 0, 2), 4)
    if A_ADDR + len(a_raw) > B_ADDR or B_ADDR + len(b_raw) > C_ADDR or C_ADDR + M*Np*4 > 1 << 23:
        raise ValueError('Matrices exceed demo memory layout')
    memory = Memory(1 << 23)
    memory.write(A_ADDR, a_raw)
    memory.write(B_ADDR, b_raw)
    source = f'''
        li s0, {A_ADDR}
        li s1, {B_ADDR}
        li s2, {C_ADDR}
        li t0, {(M << 16) | Np}
        li t1, {(11 << 16) | K}
        gemm.set t0, t1
        li s3, {M}
        li s4, {Np}
        li s5, {a_stride}
        li s6, {b_stride}
        li t0, 0
        mv a1, s0
    Rows:
        li t1, 0
        mv a2, s1
        mul a3, t0, s4
        slli a3, a3, 2
        add a3, s2, a3
    Columns:
        gemm.cal a1, a2
        gemm.wb a3
        add a2, a2, s6
        addi a3, a3, 64
        addi t1, t1, 16
        blt t1, s4, Columns
        add a1, a1, s5
        addi t0, t0, 1
        blt t0, s3, Rows
        ecall
    '''
    code, _ = assemble(source)
    memory.write(0, code)
    cpu = CPU(memory, Array1x16(dict(bus_bytes=bus_bytes)))
    stats = cpu.run(0)
    output = np.frombuffer(memory.read(C_ADDR, M*Np*4), '<i4').reshape(M, Np)
    return output[:, :N].copy(), stats
