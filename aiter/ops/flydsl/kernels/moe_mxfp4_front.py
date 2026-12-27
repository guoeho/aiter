# SPDX-License-Identifier: MIT
"""Fused routing for M <= 704 and work lists for 705 <= M <= 1536."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from aiter.aot.flydsl.aot_launch import aot_factory

from .moe_mxfp4_qrow import _quant_row
from .moe_sorting_kernel import (
    _allwave_inclusive_prefix_sum,
    _lds_load_raw,
    _lds_store_raw,
)
from .tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor


@aot_factory("moe_mxfp4_front")
@cache
def build_front(masked, bm, parts, direct=False):
    """One 384-thread sort block and one Q1/clear block per token."""

    @fx.struct
    class Shared:
        hist: fx.Array[fx.Int32, 384, 16]
        scratch: fx.Array[fx.Int32, 6, 16]

    @flyc.kernel(known_block_size=[384, 1, 1])
    def front(
        x: fx.Int64,
        q: fx.Int64,
        scales: fx.Int64,
        ids: fx.Int64,
        w: fx.Int64,
        mask: fx.Int64,
        sids: fx.Int64,
        sw: fx.Int64,
        se: fx.Int64,
        nd: fx.Int64,
        y: fx.Int64,
        m: fx.Int32,
    ):
        block = fx.Int32(fx.block_idx.x)
        t = fx.Int32(fx.thread_idx.x)
        lane = t % 64
        wave = t // 64
        lds = fx.SharedAllocator().allocate(Shared).peek()
        if block == 0:
            # Each route owns a distinct output row, also for a hot expert.
            hist = lds.hist.ptr
            _lds_store_raw(hist, fx.Int32(0), t)
            gpu.barrier()
            routes = []
            for part in range_constexpr(parts):
                index = t + part * 384
                valid = index < m * 6
                safe = valid.select(index, fx.Int32(0))
                eid = fx.Int32(buf_copy_load(ptr_buf_tensor(ids), safe))
                weight = fx.Int32(buf_copy_load(ptr_buf_tensor(w), safe))
                rank = fx.Int32(-1)
                if valid & (eid >= 0) & (eid < 384):
                    rank = fx.atomic_add(
                        hist + fx.Int64(eid), fx.Int32(1), syncscope="workgroup"
                    )
                routes.append((eid, rank, weight))
            gpu.barrier()
            live = fx.Int32(1)
            if const_expr(masked):
                live = fx.Int32(buf_copy_load(ptr_buf_tensor(mask), t))
            count = fx.Int32(_lds_load_raw(hist, t))
            blocks = ((count + bm - 1) // bm) * live
            # Pack 9 bits for up to 504 blocks, 13 for 4224 routes and
            # 9 bits of expert count in the same prefix scan.
            val = live * (4194304 + count * 512) + blocks
            _, prefix = _allwave_inclusive_prefix_sum(
                val, lane, wave, lds.scratch.ptr, 6, 64
            )
            nblocks = prefix & 511
            through = (prefix // 512) & 8191
            if t == 383:
                counts = ptr_buf_tensor(nd)
                buf_copy_store(counts, fx.Int32(0), nblocks * bm)
                buf_copy_store(counts, fx.Int32(1), m)
                buf_copy_store(counts, fx.Int32(2), through)
            base = (nblocks - blocks) * bm
            _lds_store_raw(hist, (live > 0).select(base, fx.Int32(-1)), t)
            dst_t, dst_w = ptr_buf_tensor(sids), ptr_buf_tensor(sw)
            if blocks > 0:
                for k in range(nblocks - blocks, nblocks, fx.Int32(1)):
                    # W13 and W2 use the same dense row range. Only the
                    # route IDs and weights retain padding between experts.
                    first_row = through - count + (k + blocks - nblocks) * bm
                    # The last field counts live rows in this block minus one.
                    code = prefix // 4194304 - 1 + first_row * 512
                    rows = fx.min(through - first_row, fx.Int32(bm))
                    code = code + (rows - 1) * 4194304
                    buf_copy_store(ptr_buf_tensor(se), k, code)
                # Keep the first partial vector disjoint from the live slots.
                first = base + count
                aligned = (first + 3) // 4
                sentinel = m + 6 * (1 << 24)
                for row in range(first, aligned * 4, fx.Int32(1)):
                    buf_copy_store(dst_t, row, sentinel)
                    buf_copy_store(dst_w, row, fx.Int32(0))
                fill_t = fx.Vector.from_elements([sentinel.ir_value()] * 4, fx.Int32)
                fill_w = fx.Vector.from_elements([fx.Int32(0).ir_value()] * 4, fx.Int32)
                for idx in range(aligned, nblocks * (bm // 4), fx.Int32(1)):
                    buf_copy_store(
                        ptr_buf_tensor(sids, unit_elems=4), idx, fill_t, unit_elems=4
                    )
                    buf_copy_store(
                        ptr_buf_tensor(sw, unit_elems=4), idx, fill_w, unit_elems=4
                    )
            gpu.barrier()
            for part in range_constexpr(parts):
                e, rank, weight = routes[part]
                if rank >= 0:
                    offset = fx.Int32(_lds_load_raw(hist, e))
                    if offset >= 0:
                        index = t + part * 384
                        code = index // 6 + (index % 6) * fx.Int32(1 << 24)
                        buf_copy_store(dst_t, offset + rank, code)
                        buf_copy_store(dst_w, offset + rank, weight)
        else:
            row = block - 1
            buf = ptr_buf_tensor(y, unit_elems=4)
            zeros = fx.Vector.from_elements([fx.Int32(0).ir_value()] * 4, fx.Int32)
            buf_copy_store(buf, row * 640 + t, zeros, unit_elems=4)
            if t < 256:
                buf_copy_store(buf, row * 640 + t + 384, zeros, unit_elems=4)
            # Up to 32 tokens, the one-wave quantizer would outlast the sort.
            if const_expr(bm == 16):
                block_scale = _quant_row(
                    x, q, row, t, 5120, scratch=lds.scratch.ptr, direct=direct
                )
                if t == 0:
                    buf_copy_store(
                        ptr_buf_tensor(scales, fx.Float32),
                        row,
                        block_scale,
                        elem=fx.Float32,
                    )
            elif wave == 0:
                scale = _quant_row(x, q, row, lane, 5120)
                if lane == 0:
                    buf_copy_store(
                        ptr_buf_tensor(scales, fx.Float32), row, scale, elem=fx.Float32
                    )

    @flyc.jit
    def launch(
        x: fx.Int64,
        q: fx.Int64,
        scales: fx.Int64,
        ids: fx.Int64,
        w: fx.Int64,
        mask: fx.Int64,
        sids: fx.Int64,
        sw: fx.Int64,
        se: fx.Int64,
        nd: fx.Int64,
        y: fx.Int64,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        front(x, q, scales, ids, w, mask, sids, sw, se, nd, y, m).launch(
            grid=(fx.Int64(m + 1), 1, 1), block=(384, 1, 1), stream=stream
        )

    return launch


@aot_factory("moe_mxfp4_map")
@cache
def build_map():
    """Split the sorted 64-row blocks and assign 16-row output offsets.

    At most 522 blocks fit in the target range. Each thread reads the
    three boundaries of one block. Since padding is a suffix, the number
    of live groups is one plus the number of those boundaries still live.
    """

    @fx.struct
    class Shared:
        scratch: fx.Array[fx.Int32, 9, 16]
        total: fx.Array[fx.Int32, 1, 4]

    @flyc.kernel(known_block_size=[576, 1, 1])
    def part(
        ids: fx.Int64,
        e: fx.Int64,
        count: fx.Int64,
        se: fx.Int64,
        le: fx.Int64,
        nd: fx.Int64,
        m: fx.Int32,
        threshold: fx.Int32,
    ):
        t = fx.Int32(fx.thread_idx.x)
        lds = fx.SharedAllocator().allocate(Shared).peek()
        limit = fx.Int32(ptr_buf_tensor(count)[0])
        live = t < limit // 64
        large = fx.Int32(0)
        short_first, short_last = fx.Int32(0), fx.Int32(0)
        if live:
            # Record each half-tile's last 16 rows once for both GEMMs.
            r16 = fx.Int32(buf_copy_load(ptr_buf_tensor(ids), t * 64 + 16))
            r48 = fx.Int32(buf_copy_load(ptr_buf_tensor(ids), t * 64 + 48))
            short_first = ((r16 & 0xFFFFFF) >= m).select(fx.Int32(1048576), fx.Int32(0))
            short_last = ((r48 & 0xFFFFFF) >= m).select(fx.Int32(1048576), fx.Int32(0))
            token = fx.Int32(buf_copy_load(ptr_buf_tensor(ids), t * 64 + 32))
            large = ((token & 0xFFFFFF) < m).select(fx.Int32(1), fx.Int32(0))
        # Count occupied groups of 16 in the high bits of the same scan.
        groups = 3 + large - (short_first + short_last) // 1048576
        groups = live.select(groups, fx.Int32(0))
        _, combined = _allwave_inclusive_prefix_sum(
            groups * 1024 + large, t % 64, t // 64, lds.scratch.ptr, 9, 64
        )
        prefix = combined & fx.Int32(1023)
        end_group = combined // 1024
        if t == 575:
            _lds_store_raw(lds.total.ptr, prefix, fx.Int32(0))
            out = ptr_buf_tensor(nd)
            ns = (prefix <= threshold).select(
                limit // 64 + prefix, limit // 64 - prefix
            )
            nl = (prefix <= threshold).select(fx.Int32(0), prefix)
            for i in range_constexpr(2):
                buf_copy_store(out, fx.Int32(i * 3 + 1), m)
                buf_copy_store(out, fx.Int32(i * 3 + 2), end_group * 16)
            buf_copy_store(out, fx.Int32(6), limit)
            buf_copy_store(out, fx.Int32(0), ns * 32)
            buf_copy_store(out, fx.Int32(3), nl * 64)
        gpu.barrier()
        total = fx.Int32(_lds_load_raw(lds.total.ptr, fx.Int32(0)))
        if live:
            eid = fx.Int32(buf_copy_load(ptr_buf_tensor(e), t))
            # Low 9 bits hold a local expert, the next 11 index up to
            # 1152 half-tiles. Bit 20 skips the last 16 rows.
            # Bits 21..30 encode up to (1536*6 + 384*15)/16 = 936
            # groups. Q2 follows the original IDs and uses this same base.
            first = end_group - groups
            code = eid + t * 1024 + first * 2097152
            buf_copy_store(ptr_buf_tensor(nd), t + 7, first * 16)
            if total <= threshold:
                offset = t + prefix - large
                buf_copy_store(ptr_buf_tensor(se), offset, code + short_first)
                if large > 0:
                    buf_copy_store(
                        ptr_buf_tensor(se),
                        offset + 1,
                        code + 512 + 4194304 + short_last,
                    )
            else:
                if large > 0:
                    buf_copy_store(ptr_buf_tensor(le), prefix - 1, code + short_last)
                else:
                    buf_copy_store(ptr_buf_tensor(se), t - prefix, code + short_first)

    @flyc.jit
    def launch(
        ids: fx.Int64,
        e: fx.Int64,
        count: fx.Int64,
        se: fx.Int64,
        le: fx.Int64,
        nd: fx.Int64,
        m: fx.Int32,
        threshold: fx.Int32,
        stream: fx.Stream,
    ):
        part(ids, e, count, se, le, nd, m, threshold).launch(
            grid=(1, 1, 1), block=(576, 1, 1), stream=stream
        )

    return launch
