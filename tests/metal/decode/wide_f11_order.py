"""Check the frozen production order independently of the C++ planner and cache."""

from collections import Counter, OrderedDict, defaultdict
import hashlib
import struct

from wide_f11_replay import require


def plans(line, prices, histogram, loaded):
    """Reprice the original split and each legal tile, preferring control on ties."""
    costs, *excluded = line.split(" unsupported=")
    require(costs == "costs_1_to_8_16_32_64=" + ",".join(map(str, prices)), "stale pool prices")
    widths = {str(w): cost for w, cost in zip((16, 32, 64), prices[8:]) if cost and w // 2 < max(histogram)}
    for width in excluded:
        require(width in widths, "invalid unsupported width")
        del widths[width]
    require(loaded or not widths, "missing control fallback")
    best = [(0, "")]
    for n in range(1, max(histogram) + 1):
        control = sum(prices[min(8, n - i) - 1] for i in range(0, n, 8))
        choices = [(control, f"{n}/control")]
        for width, cost in widths.items():
            if n > int(width) // 2:
                used = min(n, int(width))
                tail, suffix = best[n - used]
                choices.append((cost + tail, f"{used}/{width}" + ("+" + suffix if suffix else "")))
        best.append(min(choices, key=lambda p: p[0]))
    return [f"jobs={n} runs={histogram[n]} plan={best[n][1]}" for n in sorted(histogram)]


def _entry(n):
    for _ in range(8):
        n = (n >> 1) ^ (0x82F63B78 if n & 1 else 0)
    return n


class Checksum:
    """Incremental CRC32C, keeping only one layer of jobs in memory."""
    table = [_entry(n) for n in range(256)]

    def __init__(self):
        self.value = 0

    def add(self, *words):
        crc = self.value ^ 0xFFFFFFFF
        table = self.table
        for byte in struct.pack(f"<{len(words)}I", *words):
            crc = table[(crc ^ byte) & 255] ^ (crc >> 8)
        self.value = crc ^ 0xFFFFFFFF


def model(path, digest, args):
    """Read the snapshot after STBLRTRC validation. Scan keys in acquisition order."""
    with path.open("rb") as stream:
        raw = stream.read((64 << 20) + 1)
    require(52 <= len(raw) <= 64 << 20 and hashlib.sha256(raw).hexdigest() == digest, "changed route snapshot")
    magic, version, flags, layers, experts, k, origin, prompt, decode = struct.unpack_from("<8s6I2Q", raw)
    require(magic == b"STBLRTRC" and version in (1, 2) and flags in (0, 1) and not origin and
            1 <= layers <= 1024 and 1 <= k <= min(8, experts) and experts <= args.pool and
            prompt > 8 and prompt * layers * k <= 2**23, "wrong production route shape")
    # No lookahead. Locate the fixed-stride records from the end, independently
    # of the shared reader's variable-length header and bias traversal.
    prefix = 8 * version
    stride = prefix + (layers * k * 2 + 3) // 4 * 4
    offset = len(raw) - 4 - (prompt + decode) * stride + prefix
    require(offset >= 48 + prefix, "short production route snapshot")
    limit = min(experts, 8 * k)
    pool = args.lease_pool or experts
    requested = args.pipeline == "on"
    pipeline = requested and args.pinned_routes >= 2 and pool >= 2
    width = min(limit, pool // 2 if pipeline else pool)
    require(pool <= experts and limit * args.pinned_routes <= args.capacity <= layers * experts,
            "wrong production cache settings")
    summary = dict(source="synthetic_routes" if flags else "capture_flagged_routes", pool=args.pool, seed=args.seed,
                   top_k=k, packed=int(args.layout == "batch"), max_span=min(prompt, args.span),
                   jobs=prompt * layers * k, batches="modeled", routes="file", leases="modeled",
                   residency="modeled_lru", history="cold_single_call", mtp="unsupported", prefetch="unsupported",
                   capture_settings="unverified")
    order = dict(order="production", route_crc32c=int.from_bytes(raw[-4:], "little"), version=version,
                 layers=layers, experts=experts, prefill_records=prompt, skipped_decode=decode,
                 spans=(prompt + args.span - 1) // args.span, capacity=args.capacity,
                 lease_pool=pool, pinned_routes=args.pinned_routes, acquire_limit=limit, pipeline_requested=int(requested),
                 pipeline=int(pipeline), lease_width=width)
    lru = OrderedDict()
    histogram = Counter()
    workload, acquisitions, victims, residents = (Checksum() for _ in range(4))
    leases = ahead = peak = union = lookups = misses = evictions = batches = 0
    route = struct.Struct(f"<{k}H")
    for start in range(0, prompt, args.span):
        rows = min(prompt - start, args.span)
        for layer in range(layers):
            groups = defaultdict(list)
            for pos in range(start, start + rows):
                for rank, expert in enumerate(route.unpack_from(raw, offset + pos * stride + layer * k * 2)):
                    slot = (args.seed + layer + expert) % args.pool
                    groups[layer * experts + expert].append((pos, rank, expert, slot))
            keys = sorted(groups, key=lambda key: (key not in lru, -len(groups[key]), key))
            union = max(union, len(keys))
            lookups += len(keys)
            held = set()
            for first in range(0, len(keys), width):
                lease = keys[first:first + width]
                leases += 1
                ahead += bool(held)
                peak = max(peak, len(held) + len(lease))
                acquisitions.add(start, layer, len(lease), bool(held))
                protected = held.union(lease)
                jobs = []
                for key in lease:
                    hit = key in lru
                    victim = 0xFFFFFFFF
                    if hit:
                        lru.move_to_end(key)
                    else:
                        misses += 1
                        if len(lru) == args.capacity:
                            victim = next(old for old in lru if old not in protected)
                            del lru[victim]
                            victims.add(victim)
                            evictions += 1
                        lru[key] = None
                    acquisitions.add(key, len(groups[key]), hit, victim)
                    jobs.extend(groups[key])
                held = set(lease) if pipeline else set()
                for i in range(0, len(jobs), 8 * k):
                    batch = jobs[i:i + 8 * k]
                    batches += 1
                    workload.add(start, rows, layer, len(batch))
                    histogram.update(Counter(job[2] for job in batch).values())
                    for job in batch:
                        workload.add(*job)
    for key in lru:
        residents.add(key)
    summary.update(submissions=batches, runs=sum(histogram.values()))
    order.update(leases=leases, ahead_leases=ahead, peak_pinned=peak, peak_union=union, lookups=lookups,
                 hits=lookups - misses, misses=misses, evictions=evictions, victims_crc32c=victims.value,
                 resident_crc32c=residents.value, leases_crc32c=acquisitions.value, schedule_crc32c=workload.value)
    return summary, order, histogram
