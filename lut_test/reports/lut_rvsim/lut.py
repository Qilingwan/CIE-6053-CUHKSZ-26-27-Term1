"""Blocking descriptor-driven LUT device on custom-3 funct7=4.

The device executes actual reads, subset additions, indexed table accesses and
INT32 writeback. Its timing is an independently scheduled abstract pipeline,
not RTL. No call into demos/ or to an analytical cost function is made here.
CPU is blocked throughout RUN; internal build/read/compute engines overlap.
"""
import math
import struct
from .rv32 import MASK

MAGIC = 0x4C555431
VERSION = 1
DESCRIPTOR_BYTES = 40
DESCRIPTOR_ADDR = 0x8000
# Fixed candidate profiles: separate builder, 16 lookup and accumulator lanes,
# two table slots, two weight slots, one activation staging buffer.
PROFILES = {4: dict(group=8, ports=16, builders=4),
            2: dict(group=4, ports=16, builders=1)}


def accumulate32(accumulator, term):
    return (accumulator + term) & MASK


def checked_range(mem, addr, count):
    if type(addr) is not int or addr < 0 or count <= 0 or addr + count > len(mem.b):
        raise ValueError('LUT memory range outside simulator RAM')
    return addr, addr + count


def indices_from_bytes(raw, width, count):
    """Unsigned g-bit indices, independent from GEMM signed unpacking."""
    if width == 8:
        return list(raw[:count])
    per = 8 // width
    mask = (1 << width) - 1
    return [(raw[i // per] >> ((i % per) * width)) & mask for i in range(count)]


def execute_lut(cpu, descriptor, bus_bytes):
    checked_range(cpu.mem, descriptor, DESCRIPTOR_BYTES)
    if descriptor % 4:
        raise ValueError('LUT descriptor must be word aligned')
    raw = cpu.mem.read(descriptor, DESCRIPTOR_BYTES)
    magic, version, K, N, bits, a_addr, w_addr, c_addr, flags, reserved = struct.unpack('<10I', raw)
    if magic != MAGIC or version != VERSION or flags or reserved:
        raise ValueError('Invalid LUT descriptor header or reserved fields')
    if bits not in PROFILES or not 1 <= K <= 65535 or not 1 <= N <= 128:
        raise ValueError('LUT supports M=1, K=1..65535, N=1..128, INT2/INT4')
    if c_addr % 4:
        raise ValueError('LUT output must be word aligned')
    profile = PROFILES[bits]
    g, ports, builders = profile['group'], profile['ports'], profile['builders']
    groups = math.ceil(K / g)
    a_bytes = math.ceil(g * bits / 8)
    w_bytes = math.ceil(N * bits * g / 8)
    spans = [checked_range(cpu.mem, descriptor, DESCRIPTOR_BYTES),
             checked_range(cpu.mem, a_addr, groups * a_bytes),
             checked_range(cpu.mem, w_addr, groups * w_bytes),
             checked_range(cpu.mem, c_addr, N * 4)]
    if any(max(a[0], b[0]) < min(a[1], b[1])
           for i, a in enumerate(spans) for b in spans[i+1:]):
        raise ValueError('LUT descriptor/input/weights/output ranges must not overlap')

    # Queue prologue: one setup, two internal commands per group, one finish.
    # This is an explicit controller assumption, separate from CPU instructions.
    control = 2 * groups + 2
    bus = builder = compute = control
    table_free = [control, control]
    weight_free = [control, control]
    build_duration = g + 1 + sum(math.ceil(((1 << level) - 1) / builders)
                                  for level in range(1, g))
    compute_duration = bits * (math.ceil(N / ports) + 1)
    events = []
    def task(kind, resource, start, duration, group):
        end = start + duration
        events.append(dict(kind=kind, resource=resource, start=start, end=end, group=group))
        return end
    task('control', 'control', 0, control, -1)
    for gi in range(groups):
        slot = gi % 2
        loaded = task('activation_load', 'bus', max(bus, builder, table_free[slot]),
                      math.ceil(a_bytes / bus_bytes), gi)
        bus = loaded
        builder = task('build', 'builder', max(builder, loaded), build_duration, gi)
        bus = task('weight_load', 'bus', max(bus, weight_free[slot]),
                   math.ceil(w_bytes / bus_bytes), gi)
        compute = task('lookup_accumulate', 'execute', max(compute, builder, bus),
                       compute_duration, gi)
        table_free[slot] = weight_free[slot] = compute
    finish = task('writeback', 'bus', max(bus, compute), math.ceil(N * 4 / bus_bytes), -1)

    activation = None
    tables = [None, None]
    weights = [None, None]
    accumulators = [0] * N
    additions = lookups = 0
    service = {}
    cpu.st.mem_rd_bytes += DESCRIPTOR_BYTES
    cpu.st.mem_rd_ops += math.ceil(DESCRIPTOR_BYTES / bus_bytes)
    for event in sorted(events, key=lambda e: e['end']):
        kind, gi = event['kind'], event['group']
        slot = gi % 2
        service[kind] = service.get(kind, 0) + event['end'] - event['start']
        if kind == 'activation_load':
            raw_a = cpu.mem.read(a_addr + gi * a_bytes, a_bytes)
            activation = indices_from_bytes(raw_a, bits, g)
            maximum = (1 << (bits - 1)) - 1
            if any(a > maximum for a in activation):
                raise ValueError('LUT requires nonnegative signed-range activations')
            # Padding is explicitly specified zero, never an extra input value.
            if gi == groups - 1 and any(activation[K - gi*g:]):
                raise ValueError('LUT activation padding must be zero')
            cpu.st.mem_rd_bytes += a_bytes
            cpu.st.mem_rd_ops += math.ceil(a_bytes / bus_bytes)
        elif kind == 'build':
            table = [0] * (1 << g)
            for mask in range(1, 1 << g):
                low = mask & -mask
                index = low.bit_length() - 1
                table[mask] = table[mask ^ low] + activation[index]
                # Singletons are initialization writes, not subset additions.
                additions += int(mask != low)
            tables[slot] = table
        elif kind == 'weight_load':
            raw_w = cpu.mem.read(w_addr + gi * w_bytes, w_bytes)
            indices = indices_from_bytes(raw_w, g, bits * N)
            if gi == groups - 1 and K % g:
                if any(index >> (K % g) for index in indices):
                    raise ValueError('LUT weight padding must be zero')
            weights[slot] = indices
            cpu.st.mem_rd_bytes += w_bytes
            cpu.st.mem_rd_ops += math.ceil(w_bytes / bus_bytes)
        elif kind == 'lookup_accumulate':
            table, indices = tables[slot], weights[slot]
            for bit in range(bits):
                coefficient = -(1 << bit) if bit == bits - 1 else (1 << bit)
                for n in range(N):
                    value = table[indices[bit * N + n]]
                    accumulators[n] = accumulate32(accumulators[n], coefficient * value)
                    lookups += 1
        elif kind == 'writeback':
            for n, value in enumerate(accumulators):
                cpu.mem.store(c_addr + n * 4, 4, value)
            cpu.st.mem_wr_bytes += N * 4
            cpu.st.mem_wr_ops += math.ceil(N * 4 / bus_bytes)
    overhead = 1 + math.ceil(DESCRIPTOR_BYTES / bus_bytes)
    # This device has no MAC array. Count actual primitive work separately.
    cpu.st.lut = dict(profile=dict(bits=bits, **profile), K=K, N=N,
                      core_cycles=finish, descriptor_launch_cycles=overhead,
                      instruction_cycles=overhead + finish,
                      table_bytes=2 * (1 << g), accumulator_bytes=N * 4,
                      activation_buffer_bytes=a_bytes, weight_buffer_bytes=2 * w_bytes,
                      local_state_bytes=2*(1 << g) + N*4 + a_bytes + 2*w_bytes,
                      useful_products=K*N,
                      lookups=lookups, subset_additions=additions,
                      service_cycles=service, events=events,
                      scope='blocking instruction, internal task-scheduled pipeline; not RTL')
    if not hasattr(cpu.st, 'lut_runs'):
        cpu.st.lut_runs = []
    cpu.st.lut_runs.append(cpu.st.lut)
    return None, overhead + finish, 'lut_run'
