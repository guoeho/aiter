# SPDX-License-Identifier: MIT
"""Local MXFP4 MoE with per-row FNUZ activations on gfx942.

The two FP8 MFMA specializations build on MHYangAMD's ROCm/aiter#7153.
Here the weights own the metadata, including exact zeros and K32 exponents.
"""

import math
from bisect import bisect_left
from functools import cache, lru_cache
from typing import NamedTuple

import torch

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.aot.flydsl.call_warm_up import HOST_CONTEXT, replayed_entry
from aiter.jit.utils.chip_info import get_gfx_runtime, get_num_xcds
from aiter.ops.quant import dynamic_per_token_scaled_quant


class Projection(NamedTuple):
    weight: torch.Tensor
    base: torch.Tensor
    ref: torch.Tensor
    subnormals: bool


class MXFP4MoE(NamedTuple):
    w13: Projection
    w2: Projection


def _prepare(w: torch.Tensor, s: torch.Tensor, standard: bool) -> Projection:
    from .kernels.moe_mxfp4_pack import build_exponents, build_mxfp4_pack
    from .kernels.tensor_shim import _run_compiled, ptr_arg

    e, n, k2 = w.shape
    g = k2 // 16
    if s.data_ptr() % 8:
        s = s.clone()
    base = s.new_empty((e, n // 16, g // 8, 16, 4))
    ref = s.new_empty((e, n))
    spans = torch.empty_like(ref)
    _run_compiled(
        build_exponents.lazy(g, standard),
        s.data_ptr(),
        base.data_ptr(),
        ref.data_ptr(),
        spans.data_ptr(),
        e * n,
        torch.cuda.current_stream(),
    )
    span = spans.amax().item()
    if span > 14:
        raise ValueError("need finite E8M0 and a per-row span <= 14")
    # The pack kernel uses 128-bit loads even on contiguous sliced input.
    if w.data_ptr() % 16:
        w = w.clone()
    clean = torch.empty_like(w)
    _run_compiled(
        build_mxfp4_pack.lazy(n, g, standard),
        ptr_arg(w),
        ptr_arg(clean),
        e,
        torch.cuda.current_stream(),
    )
    return Projection(clean, base, ref, span > 11)


def prepare_mxfp4_moe(
    w13: torch.Tensor,
    scale13: torch.Tensor,
    w2: torch.Tensor,
    scale2: torch.Tensor,
    *,
    preshuffled: bool = False,
) -> MXFP4MoE:
    """Prepare private uint8 tensors before capture. Keep the result alive.

    Input is logical [E, N, K/2] packed low nibble first with [E, N, K/32]
    E8M0 bytes. Gate rows precede up rows. With preshuffled=True use
    shuffle_weight_a16w4(w, 16, False) and shuffle_scale_a16w4(s.flatten(0, 1), E, False).
    Preserve the gate-then-up order (GGUU). Views can lose layout tags,
    so the caller must still pass the matching preshuffled flag.
    Requires finite E8M0 with max - min <= 14 in every output row.
    """
    if not w13.is_cuda or get_gfx_runtime() != "gfx942":
        raise NotImplementedError("FP8 MXFP4 MoE requires gfx942")
    if w13.device.index != torch.cuda.current_device():
        raise ValueError("make the weight device current before packing")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prepare MXFP4 weights before graph capture")
    if not isinstance(preshuffled, bool):
        raise TypeError("preshuffled must be a bool")
    if w13.ndim != 3 or w2.ndim != 3:
        raise ValueError("expected rank-three packed weights")
    e, h, i2 = w2.shape
    if (
        not e
        or not h
        or not i2
        or h % 256
        or i2 % 128
        or w13.shape != (e, 4 * i2, h // 2)
    ):
        raise ValueError("require paired MXFP4 weights with H and I divisible by 256")
    if max(h * 2 * i2, e * h * i2 // 16) >= (1 << 31):
        raise ValueError("per-expert weights or scale array exceeds signed offsets")
    for w, s in ((w13, scale13), (w2, scale2)):
        if any(
            t.device != w13.device or not t.is_contiguous() or t.dtype != torch.uint8
            for t in (w, s)
        ):
            raise ValueError(
                "expected contiguous uint8 weights and scales on one device"
            )
        if any(getattr(t, "gate_up_interleave", False) for t in (w, s)):
            raise ValueError("interleaved gate/up (GUGU) is unsupported")
        if not preshuffled and (
            getattr(w, "is_shuffled", False) or hasattr(s, "gate_up_interleave")
        ):
            raise ValueError("pass preshuffled=True for A16W4 preshuffled inputs")
        if preshuffled and getattr(w, "aiter_shuffle_layout", (16, 16)) != (16, 16):
            raise ValueError("expected the N16 A16W4 preshuffle")
        shape = (e, w.shape[1], w.shape[2] // 16)
        if s.shape != shape and not (
            preshuffled and s.shape == (e * shape[1], shape[2])
        ):
            raise ValueError("incompatible K32 scales")
    return MXFP4MoE(
        _prepare(w13, scale13, preshuffled), _prepare(w2, scale2, preshuffled)
    )


def _quantize_routed(x, count, ids, tokens, q, scale, stream, mapped):
    """Padding rows are masked by the W2 epilogue and need no input."""
    from .kernels.moe_mxfp4_qrow import build_quant_rows
    from .kernels.tensor_shim import _run_compiled

    n, k = x.shape
    _run_compiled(
        build_quant_rows.lazy(k, False, mapped),
        x.data_ptr(),
        q.data_ptr(),
        scale.data_ptr(),
        ids.data_ptr(),
        count.data_ptr(),
        tokens,
        ids.numel() // 2 if mapped else n // 2,
        stream,
    )


@lru_cache(maxsize=128)
def _decode_layout(m, experts, deterministic):
    """Byte offsets only. All storage belongs to the current call and stream."""
    bm = 16 if m <= 32 else 32
    routes = 6 * m
    blocks = (routes + min(experts, routes) * (bm - 1)) // bm
    size = 0

    def reserve(nbytes):
        nonlocal size
        offset = size
        size += (nbytes + 255) // 256 * 256
        return offset

    # W13 finishes reading Q1 before Q2 starts. For up to four tokens
    # W2 instead quantizes each live BF16 row in LDS.
    q = reserve(m * 5120 if m <= 4 else (routes + bm) * 2304)
    scale = reserve(4 * (m if m <= 4 else routes + bm))
    ids = reserve(4 * blocks * bm)
    weights = reserve(4 * blocks * bm)
    codes = reserve(4 * blocks)
    counts = reserve(3 * 4)
    slots = deterministic and m != 1
    # A separate Q2 kernel consumes BF16 z before W2 writes its slots.
    z = reserve(routes * (5120 if slots and m > 4 else 2304) * 2)
    target = reserve(routes * 5120 * 2) if slots and m <= 4 else z
    return size, blocks, q, scale, ids, weights, codes, counts, z, target


def _work_lists(a, c, d, m, experts, stream):
    from .kernels.moe_mxfp4_front import build_map
    from .kernels.tensor_shim import _run_compiled

    # One short tail per expert. If the long list is too short to
    # amortize a separate grid, each of its tiles yields two short tiles.
    threshold = 16
    se = c.new_empty(experts + 2 * threshold)
    le = c.new_empty(m * 6 // 33)
    # Two triples (padded rows, tokens, compressed rows), then the
    # original padded length and the Q2 destination for each sort block.
    nd = d.new_empty(7 + c.numel())
    args = a, c, d, se, le, nd
    _run_compiled(build_map.lazy(), *(v.data_ptr() for v in args), m, threshold, stream)
    return ((32, se, nd[:3]), (64, le, nd[3:6])), nd[6:]


def _launch_options(block, m, tuned, deterministic, local_experts):
    """Return W13 and W2 launch options for one local list of blocks."""
    if not tuned:
        if block == 16:
            return (
                {"tile_n": 64, "tile_k": 256, "b_nt": 2},
                {"tile_n": 128, "tile_k": 128, "b_nt": 2},
            )
        return (
            {"tile_n": 128, "tile_k": 128, "b_nt": 0},
            {"tile_n": 128, "tile_k": 128, "b_nt": 0},
        )
    if block == 16:
        # Use a fixed K accumulation order across batch sizes when requested.
        tiny = m == 1 and not deterministic
        waves = 1 if deterministic else (4 if tiny else 2)
        first = {
            "tile_n": 64 // waves,
            "tile_k": 128 if tiny else 256,
            "k_wave": waves,
            "b_nt": 2,
            "waves_per_eu": 2,
            "xcd_swizzle": 1,
            "prefetch": 2 if m > 4 and deterministic else 1,
        }
        small = m <= 4
        second = {
            "tile_n": 64 if small and local_experts < 384 else 128,
            "tile_k": 128 if small and local_experts == 384 else 256,
            "b_nt": 2,
            "xcd_swizzle": 0,
            "waves_per_eu": 3 if small else None,
        }
    elif block == 32:
        first = {
            "tile_n": 64,
            "tile_k": 256,
            "b_nt": 2,
            "waves_per_eu": 3,
            "xcd_swizzle": 1,
        }
        second = {
            "tile_n": 512 if m > 704 else 128,
            "tile_k": 256 if m <= 128 else 128,
            "b_nt": 2,
            "xcd_swizzle": int(m > 128),
            "waves_per_eu": 4 if m > 128 else None,
        }
    else:
        first = {
            "tile_n": 128,
            "tile_k": 256,
            "b_nt": 0,
            "stream_tail": 1536 < m <= 3072,
            "waves_per_eu": 3,
            "xcd_swizzle": 1,
            "prefetch": 2,
        }
        size = 256 if m <= 5120 else 128
        second = {
            "tile_n": size,
            "tile_k": size,
            "b_nt": int(m > 5120),
            "xcd_swizzle": 1 if 1536 < m <= 1792 else 8,
            "waves_per_eu": 4,
        }
    return first, second


def _decode_tiles(xcds, e, stop, masked, sub13, sub2, deterministic):
    bm = 16 if stop <= 32 else 32
    first, second = _launch_options(bm, stop, True, deterministic, e)
    mode = "compact1" if stop == 1 else "compact4" if stop <= 4 else "compact"

    def opts(tile, sub):
        return {
            "BM": bm,
            "NE": e,
            "D_INTER": 2304,
            "TILE_N": tile["tile_n"],
            "TILE_K": tile["tile_k"],
            "b_cache_mod": tile["b_nt"],
            "xcd_swizzle": tile["xcd_swizzle"],
            "num_xcds": xcds,
            "waves_per_eu": tile["waves_per_eu"],
            "rocm_arch": "gfx942",
            "a_dtype": "fp8",
            "fp8_subnormals": sub,
            "row_mode": mode,
        }

    one = opts(first, sub13)
    one.update(
        D_HIDDEN=5120,
        TOPK=6,
        act="silu_clamped",
        k_wave=first.get("k_wave", 1),
        prefetch=first.get("prefetch", 1),
    )
    if stop == 1 and deterministic:
        one.update(TILE_N=32, TILE_K=256, k_wave=2, row_mode="compact1_pair")
    two = opts(second, sub2)
    two.update(N_OUT=5120, topk=6, epilog="reduce" if deterministic else "atomic")
    if stop == 1 and deterministic:
        two.update(
            TILE_N=32,
            TILE_K=256,
            waves_per_eu=None,
            row_mode="single_sum",
            epilog="slot_sum",
            prefetch=3,
        )
    return one, two


@aot_factory("moe_mxfp4_decode")
@cache
def _build_decode(xcds, e, stop, masked, sub13, sub2, deterministic):
    """One compiled host launch for all decode stages, preserving stream order."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from .kernels.moe_2stage_a16wmix.gemm1 import compile_gemm1_a16w4_port
    from .kernels.moe_2stage_a16wmix.gemm2 import (
        compile_gemm2_a16w4_port,
        compile_single_sum,
    )
    from .kernels.moe_mxfp4_front import build_front
    from .kernels.moe_mxfp4_qrow import build_quant_rows
    from .kernels.moe_reduce import compile_moe_reduction

    first, second = _decode_tiles(xcds, e, stop, masked, sub13, sub2, deterministic)
    fuse = second["epilog"] == "slot_sum"
    reduce_slots = (
        compile_moe_reduction(
            topk=6,
            model_dim=5120,
            dtype_str="bf16",
            use_mask=masked,
            num_experts=384 if masked else 0,
            streaming_loads=True,
        )
        if deterministic and not fuse
        else None
    )
    inline = stop <= 4
    parts = 1 if stop <= 32 else 2 if stop <= 128 else 8 if stop <= 512 else 11
    front = build_front(masked, first["BM"], parts, inline)
    qrow = None if inline else build_quant_rows(2304, True)
    g1 = compile_gemm1_a16w4_port(**first)
    g2 = compile_single_sum(e, sub2) if fuse else compile_gemm2_a16w4_port(**second)
    n1, n2 = 2304 // first["TILE_N"], 5120 // second["TILE_N"]

    @flyc.jit
    def launch(
        x: fx.Int64,
        q: fx.Int64,
        xs: fx.Int64,
        ids: fx.Int64,
        w: fx.Int64,
        mask: fx.Int64,
        a: fx.Int64,
        b: fx.Int64,
        c: fx.Int64,
        d: fx.Int64,
        y: fx.Int64,
        m: fx.Int32,
        blocks: fx.Int32,
        limit: fx.Float32,
        w1: fx.Int64,
        s1: fx.Int64,
        r1: fx.Int64,
        z: fx.Int64,
        w2: fx.Int64,
        s2: fx.Int64,
        r2: fx.Int64,
        zq: fx.Int64,
        zs: fx.Int64,
        target: fx.Int64,
        stream: fx.Stream,
    ):
        front(x, q, xs, ids, w, mask, a, b, c, d, y, m, stream)
        one = fx.Float32(1.0)
        g1(
            q,
            w1,
            s1,
            c,
            d,
            a,
            m,
            blocks * n1,
            one,
            one,
            one,
            one,
            limit,
            xs,
            r1,
            z,
            stream,
        )
        if fx.const_expr(not inline):
            qrow(z, zq, zs, a, d, m, m * 3, stream)
        if fx.const_expr(fuse):
            g2(zq, w2, s2, r2, c, d, a, b, y, stream)
        else:
            g2(zq, w2, s2, c, d, a, b, m, blocks, blocks * n2, zs, r2, target, stream)
        if fx.const_expr(deterministic and not fuse):
            ptr = fx.PointerType.get(
                fx.Int8.ir_type, address_space=fx.AddressSpace.Global, alignment=1
            )
            reduce_slots(
                fx.inttoptr(ptr, target),
                fx.inttoptr(ptr, y),
                fx.inttoptr(ptr, mask),
                fx.inttoptr(ptr, ids),
                fx.inttoptr(ptr, w),
                m,
                stream,
            )

    launch.compile_hints.update(g1.compile_hints)
    return launch


_DECODE_EDGES = (1, 4, 32, 128, 512, 704)


def _decode(x, ids, w, mask, w13, w2, m, experts, stream, xcds, limit, deterministic):
    from .kernels.tensor_shim import _run_compiled

    stop = _DECODE_EDGES[bisect_left(_DECODE_EDGES, m)]
    exe = _build_decode.lazy(
        xcds,
        experts,
        stop,
        mask is not None,
        w13.subnormals,
        w2.subnormals,
        deterministic,
    )
    size, blocks, q, scale, a, b, c, d, z, target = _decode_layout(
        m, experts, deterministic
    )
    scratch = x.new_empty(size, dtype=torch.uint8)
    base = scratch.data_ptr()
    out = torch.empty_like(x)
    dst = out.data_ptr()
    _run_compiled(
        exe,
        x.data_ptr(),
        base + q,
        base + scale,
        ids.data_ptr(),
        w.data_ptr(),
        (ids if mask is None else mask).data_ptr(),
        base + a,
        base + b,
        base + c,
        base + d,
        dst,
        m,
        blocks,
        limit,
        w13.weight.data_ptr(),
        w13.base.data_ptr(),
        w13.ref.data_ptr(),
        base + z,
        w2.weight.data_ptr(),
        w2.base.data_ptr(),
        w2.ref.data_ptr(),
        base + (z if m <= 4 else q),
        0 if m <= 4 else base + scale,
        base + target if deterministic and m != 1 else dst,
        stream,
    )
    return out


def _tile_edges(signature, arch, cu_num):
    return _DECODE_EDGES + (1536, 1792, 3072, 5120)


def flydsl_mxfp4_moe(
    x: torch.Tensor,
    weights: MXFP4MoE,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    swiglu_limit: float = 10.0,
    expert_mask: torch.Tensor | None = None,
    deterministic: bool = False,
) -> torch.Tensor:
    """Compute a BF16 local routed sum. Use prepare_mxfp4_moe before capture.

    topk_ids is int32 [M, k], topk_weights is float32 [M, k] and x is
    BF16 [M, H]. Route IDs lie in [0, global_experts) and are distinct
    within each token. A global int32 mask
    must contain exactly E ones and zeros elsewhere, in global order. The
    E prepared experts must occur in the same order. Keep all inputs contiguous
    and the prepared weights alive until the last graph replay completes.

    The default uses BF16 atomics. For batch-invariant results, set
    deterministic=True to fix the K accumulation order and sum contributions
    in slot order. The [M, topk, H] BF16 slots reuse the intermediate
    storage after quantization. For H5120, I2304, 384 global experts and
    topk=6, M=1 reduces in LDS and M=2..4 needs separate slot storage.
    """
    if not x.is_cuda or get_gfx_runtime() != "gfx942":
        raise NotImplementedError("FP8 MXFP4 MoE requires gfx942")
    if x.device.index != torch.cuda.current_device():
        raise ValueError("make the input device current before launching")
    if not isinstance(deterministic, bool):
        raise TypeError("deterministic must be a bool")
    if not isinstance(weights, MXFP4MoE):
        raise TypeError("pass the result of prepare_mxfp4_moe")
    if weights.w2.weight.ndim != 3:
        raise ValueError("invalid packed W2")
    e, h, i2 = weights.w2.weight.shape
    if not e or not h or not i2 or h % 256 or i2 % 128:
        raise ValueError("invalid packed projection dimensions")
    for proj, n, k in ((weights.w13, 4 * i2, h), (weights.w2, h, 2 * i2)):
        if (
            proj.weight.shape != (e, n, k // 2)
            or proj.ref.shape != (e, n)
            or proj.base.shape != (e, n // 16, k // 256, 16, 4)
            or proj.weight.dtype != torch.uint8
            or proj.base.dtype != torch.uint8
            or proj.ref.dtype != torch.uint8
            or not isinstance(proj.subnormals, bool)
        ):
            raise ValueError("incompatible prepared weight or scale metadata")
    return _run(
        x,
        tuple(weights.w13),
        tuple(weights.w2),
        topk_ids,
        topk_weights,
        swiglu_limit=swiglu_limit,
        expert_mask=expert_mask,
        deterministic=deterministic,
    )


@replayed_entry(
    "flydsl_mxfp4_moe",
    tokens=("x", "topk_ids", "topk_weights"),
    context=HOST_CONTEXT,
    edges=f"{__name__}:_tile_edges",
    archs=("gfx942",),
)
def _run(
    x: torch.Tensor,
    w13: tuple,
    down: tuple,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    swiglu_limit: float = 10.0,
    expert_mask: torch.Tensor | None = None,
    deterministic: bool = False,
) -> torch.Tensor:
    """Return the BF16 local expert sum. Routing IDs refer to global experts."""
    from .kernels.tensor_shim import current_stream_arg

    w1, w2 = Projection(*w13), Projection(*down)
    e, h, i2 = w2.weight.shape
    i = 2 * i2
    if (
        x.ndim != 2
        or x.shape[1] != h
        or x.dtype != torch.bfloat16
        or not swiglu_limit > 0
        or not math.isfinite(swiglu_limit)
    ):
        raise ValueError("expected BF16 hidden states and a positive SwiGLU limit")
    m = x.shape[0]
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[0] != m
        or topk_ids.dtype != torch.int32
        or topk_weights.shape != topk_ids.shape
        or topk_weights.dtype != torch.float32
    ):
        raise ValueError("expected int32 IDs and float32 weights of shape [M, topk]")
    k = topk_ids.shape[1]
    ne = e if expert_mask is None else expert_mask.numel()
    if expert_mask is not None and (
        expert_mask.shape != (ne,) or expert_mask.dtype != torch.int32 or ne < e
    ):
        raise ValueError("expected an int32 vector of global expert flags")
    if not 0 < k <= min(255, ne) or not 0 < m < 2**24:
        raise ValueError("invalid M or top-k")
    device = x.device
    for t in (x, topk_ids, topk_weights, expert_mask, *w1[:3], *w2[:3]):
        if t is not None and (t.device != device or not t.is_contiguous()):
            raise ValueError("all buffers must be contiguous and on the input device")
    # Use the caller's current stream for this invocation only.
    stream = current_stream_arg(device)
    num_xcds = get_num_xcds(device_index=device.index)
    target = (h, i, ne, k) == (5120, 2304, 384, 6)
    if target and m <= _DECODE_EDGES[-1]:
        return _decode(
            x,
            topk_ids,
            topk_weights,
            expert_mask,
            w1,
            w2,
            m,
            e,
            stream,
            num_xcds,
            swiglu_limit,
            deterministic,
        )

    from aiter.fused_moe import moe_sorting

    from .kernels.moe_2stage_a16wmix import flydsl_a16w4_gemm1, flydsl_a16w4_gemm2

    if target:
        bm = 64
    else:
        bm = 16 if m * k < 12 * ne else 32
    mapped = target and m <= 1536
    # Each touched local expert needs at most bm - 1 padding rows.
    routes = m * k
    if deterministic and routes * h * 2 >= 2**32:
        raise ValueError("per-slot buffer exceeds 32-bit offsets")
    max_blocks = (routes + min(e, routes) * (bm - 1)) // bm
    max_rows = max_blocks * bm
    if max(m * h * 2, max_rows * i * 2) >= 2**32:
        raise ValueError("activation or intermediate exceeds 32-bit buffer offsets")
    a, b, c, d, out = moe_sorting(
        topk_ids,
        topk_weights,
        ne,
        h,
        x.dtype,
        bm,
        expert_mask=expert_mask,
        accumulate=not deterministic,
    )
    if deterministic and not out.numel():
        out = torch.empty_like(x)
    # Bound the grid and scratch without reading back the device count.
    if c.numel() > max_blocks:
        c = c[:max_blocks]
    if mapped:
        lists, quant_count = _work_lists(a, c, d, m, e, stream)
        # Compress only the intermediate. Each local expert needs at
        # most 15 padding rows, even when its work spans both grids.
        sorted_size = (routes + 15 * e) // 16 * 16
    else:
        lists, quant_count = [(bm, c, d)], d
        sorted_size = c.numel() * bm
    # The two quantizations never overlap on the invocation stream. The
    # BF16 intermediate is dead after Q2, before any slot is written.
    q = x.new_empty(max(m * h, sorted_size * i), dtype=torch.float8_e4m3fnuz)
    scales = x.new_empty((max(m, sorted_size), 1), dtype=torch.float32)
    xq, xs = q[: m * h].view(m, h), scales[:m]
    dynamic_per_token_scaled_quant(xq, x, xs)
    scratch = x.new_empty(max(sorted_size * i, routes * h if deterministic else 0))
    z = scratch[: sorted_size * i].view(sorted_size, i)
    launches = []
    for block, codes, limits in lists:
        first, second = _launch_options(block, m, target, deterministic, e)
        common = {
            "sorted_expert_ids": codes,
            "cumsum_tensor": limits,
            "NE": e,
            "D_HIDDEN": h,
            "D_INTER": i,
            "topk": k,
            "tile_m": block,
            "num_xcds": num_xcds,
            "stream": stream,
            "a_dtype": "fp8",
            "row_mode": "mapped" if mapped else "sorted",
        }
        launches.append((second, common))
        flydsl_a16w4_gemm1(
            a_bf16=xq,
            a_scale=xs,
            w1_u8=w1.weight,
            w1_scale_u8=w1.base,
            w1_sref=w1.ref,
            fp8_subnormals=w1.subnormals,
            inter_sorted_bf16=z,
            m_indices=a,
            n_tokens=m,
            act="silu_clamped",
            swiglu_limit=swiglu_limit,
            **first,
            **common,
        )
    zq, zs = q[: sorted_size * i].view(sorted_size, i), scales[:sorted_size]
    if i == 2304:
        _quantize_routed(z, quant_count, a, m, zq, zs, stream, mapped)
    else:
        dynamic_per_token_scaled_quant(zq, z, zs, num_rows=d)
    slots = scratch[: routes * h].view(routes, h) if deterministic else out
    for second, common in launches:
        flydsl_a16w4_gemm2(
            inter_sorted_bf16=zq,
            a_scale=zs,
            w2_u8=w2.weight,
            w2_scale_u8=w2.base,
            w2_sref=w2.ref,
            fp8_subnormals=w2.subnormals,
            sorted_token_ids=a,
            sorted_weights=b,
            flat_out=slots,
            epilog="reduce" if deterministic else "atomic",
            M_logical=m,
            max_sorted=sorted_size,
            **second,
            **common,
        )
    if deterministic:
        from .moe_kernels import _run_moe_reduction

        _run_moe_reduction(
            slots,
            out,
            m,
            k,
            h,
            expert_mask,
            topk_ids,
            stream=stream,
            streaming_loads=True,
        )
    return out
