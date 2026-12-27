# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx942 a8w4 MoE.

Pass ``--mxfp4 -t 1 16 1024`` for the BF16 routed path with per-token
FP8 and clamped SwiGLU. Both the atomic and fixed-order reductions are
checked and timed. Use ``--dim 512,512 --experts 8`` for a small test.

The default benchmark covers SiTUv2 with MXFP8 A x MXFP4 W.

On every gfx942 (MI300X CI runners included) the stage-1 kernel is checked alone against
torch, in a few seconds. On MI325X, where the path is enabled, it is also run through the
production fused_moe path:

``AITER_SITUV2_A8W4=1`` makes fused_moe quantise x to MXFP8 (E4M3FNUZ) and dispatch the
``_g942`` stage-1 kernels (``moe_2stage_a16wmix/gemm1_a8w4_gfx942.py``) with the a16w4
stage 2, using the gfx942 rows of ``kimik3_a8w4_tuned_fmoe.csv``. W1 / W1-scale are the
a16w4 preshuffle relaid by ``shuffle_{weight,scale}_a8w4_gfx942``.

Candidates (both through fused_moe):
  a16w4  bf16 x (the default path)       -> checked against the bf16 torch reference
  a8w4   MXFP8 x (AITER_SITUV2_A8W4=1)   -> checked against the torch reference on x rounded
                                            to MXFP8 (same maths, so near-exact) and, as
                                            ``bf16 err``, against the bf16 reference
"""

import argparse
import functools
import itertools
import os

import pandas as pd
import torch

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import (
    fused_moe,
    fused_topk,
    moe_sorting,
    torch_moe_stage1,
    torch_moe_stage2,
)
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import flydsl_mxfp4_moe, prepare_mxfp4_moe
from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import flydsl_a8w4_gemm1_gfx942
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.flydsl.moe_kernels import (
    A8W4_GFX942_QI_MAX_TOKEN,
    a8w4_gfx942_supported,
    get_flydsl_kernel_params,
    is_a8w4_gfx942_kernel,
)
from aiter.ops.shuffle import (
    shuffle_scale_a8w4_gfx942,
    shuffle_scale_a16w4,
    shuffle_weight_a8w4_gfx942,
    shuffle_weight_a16w4,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility.fp4_utils import (
    e8m0_to_f32,
    gfx942_mxfp8_block_exponent,
    mxfp4_to_f32,
)

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx942"]  # the a8w4 kernel decodes FP4 -> FP8 for the gfx942 fp8 MFMA
EXPERT, TOPK = 896, 16  # Kimi-K3 routed experts
BETA, LINEAR_BETA = 4.0, 25.0  # Kimi-K3 SiTUv2
QI_MAX_TOKEN = A8W4_GFX942_QI_MAX_TOKEN  # `_qi` rows refuse pre-quantised x
CSV = os.path.join(
    os.path.dirname(aiter.__file__), "configs/model_configs/kimik3_a8w4_tuned_fmoe.csv"
)


def mxfp8_quant(x):
    """Torch MXFP8 quantiser with the kernels' exponent rule: x [M, K] ->
    (E4M3FNUZ [M, K] in natural K order, E8M0 [M, K / 32]), the form a pre-quantised
    caller (e.g. an MXFP8 dispatch) passes as x + a1_scale. One power-of-two scale per
    32 values with amax / scale <= 240. Not aiter's dynamic_mxfp8_quant, which derives
    the scale for E4M3FN (max 448) and clips ~12 % of the values for E4M3FNUZ."""
    M, K = x.shape
    xb = x.float().view(M, K // 32, 32)
    e = gfx942_mxfp8_block_exponent(xb.abs().amax(-1, keepdim=True))
    q = (xb * torch.exp2(-e.float())).to(torch.float8_e4m3fnuz).view(M, K)
    return q.contiguous(), (e + 127).to(torch.uint8).view(M, K // 32).view(
        dtypes.fp8_e8m0
    )


def mxfp8_round(x):
    """x rounded to MXFP8 E4M3FNUZ and back (exact in bf16): the a8w4 kernel's input."""
    q, e8m0 = mxfp8_quant(x)
    scale = torch.exp2(e8m0.view(torch.uint8).float() - 127).repeat_interleave(32, 1)
    return (q.float() * scale).to(x.dtype)


def run_torch(x, w1_qt, w2_qt, w1_scale, w2_scale, topk_weights, topk_ids, inter_dim):
    """bf16 SiTUv2 SEPARATED MoE reference. Not timed."""
    token, dtype = x.shape[0], x.dtype
    o1 = torch_moe_stage1(
        x,
        w1_qt.view(dtypes.fp4x2),
        w2_qt.view(dtypes.fp4x2),
        topk_weights,
        topk_ids,
        dtype=dtype,
        activation=ActivationType.Situv2,
        quant_type=QuantType.per_1x32,
        a1_scale=None,
        w1_scale=w1_scale,
        doweight=False,
        situ_beta=BETA,
        situ_linear_beta=LINEAR_BETA,
    )
    return torch_moe_stage2(
        o1.view(token, TOPK, inter_dim),
        w1_qt.view(dtypes.fp4x2),
        w2_qt.view(dtypes.fp4x2),
        topk_weights,
        topk_ids,
        dtype=dtype,
        quant_type=QuantType.per_1x32,
        w2_scale=w2_scale,
        a2_scale=None,
        doweight=True,
    )


def cos_diff(x, y):
    x, y = x.double(), y.double()
    return float(1 - 2 * (x * y).sum() / (x * x + y * y).sum())


@benchmark()
def test_moe_a8w4_gfx942(token, model_dim, inter_dim, dtype):
    E = EXPERT
    torch.manual_seed(0)
    x = torch.randn((token, model_dim), dtype=dtype)
    w1 = torch.randn((E, inter_dim * 2, model_dim), dtype=dtype)
    w2 = torch.randn((E, model_dim, inter_dim), dtype=dtype)
    score = torch.randn((token, E), dtype=dtype)
    topk_weights, topk_ids = fused_topk(x, score, TOPK, True)

    tq = aiter.get_torch_quant(QuantType.per_1x32)
    w1_qt, w1_scale = tq(w1, quant_dtype=dtypes.fp4x2)
    w2_qt, w2_scale = tq(w2, quant_dtype=dtypes.fp4x2)
    del w1, w2
    w1_qt = w1_qt.view(E, inter_dim * 2, model_dim // 2)
    w2_qt = w2_qt.view(E, model_dim, inter_dim // 2)
    w1_scale_e = w1_scale.view(E, inter_dim * 2, model_dim // 32)
    w2_scale_e = w2_scale.view(E, model_dim, inter_dim // 32)

    ref_args = (w1_qt, w2_qt, w1_scale_e, w2_scale_e, topk_weights, topk_ids, inter_dim)
    ref_bf16 = run_torch(x, *ref_args)
    ref_mxfp8 = run_torch(mxfp8_round(x), *ref_args)

    # caller contract: a16w4 GGUU preshuffle; a8w4 relays W1 / W1-scale once more
    w1_s = shuffle_weight_a16w4(w1_qt, 16, False)
    w2_s = shuffle_weight_a16w4(w2_qt, 16, False)
    w1_sc = shuffle_scale_a16w4(w1_scale, E, False)
    w2_sc = shuffle_scale_a16w4(w2_scale, E, False)
    w1_s8 = shuffle_weight_a8w4_gfx942(w1_s)
    w1_sc8 = shuffle_scale_a8w4_gfx942(w1_sc)

    def moe(a8w4, x=x, a1_scale=None, relaid=None):
        # relaid: W1 / W1-scale layout, by default the one the path reads
        relaid = a8w4 if relaid is None else relaid

        def f():
            # fused_moe reads the opt-in flag per call. Set it either way, so a flag
            # the caller already exported cannot turn the a16w4 candidate into a8w4,
            # and put the caller's value back afterwards.
            prev = os.environ.get("AITER_SITUV2_A8W4")
            os.environ["AITER_SITUV2_A8W4"] = "1" if a8w4 else "0"
            try:
                return fused_moe(
                    x,
                    w1_s8 if relaid else w1_s,
                    w2_s,
                    topk_weights,
                    topk_ids,
                    w1_scale=w1_sc8 if relaid else w1_sc,
                    w2_scale=w2_sc,
                    quant_type=QuantType.per_1x32,
                    activation=ActivationType.Situv2,
                    doweight_stage1=False,
                    gate_mode=GateMode.SEPARATED.value,
                    beta=BETA,
                    linear_beta=LINEAR_BETA,
                    a1_scale=a1_scale,
                    dtype=dtype,
                )
            finally:
                if prev is None:
                    os.environ.pop("AITER_SITUV2_A8W4", None)
                else:
                    os.environ["AITER_SITUV2_A8W4"] = prev

        return f

    candidates = {"a16w4": (moe(False), ref_bf16), "a8w4": (moe(True), ref_mxfp8)}

    flops = (
        2 * token * TOPK * 3 * inter_dim * model_dim
    )  # gate+up (2I x D) + down (D x I)
    n_exp = min(E, token * TOPK)  # experts touched
    w_bytes = n_exp * 3 * inter_dim * model_dim // 2 * (1 + 1 / 16)  # fp4 + e8m0 / 32
    nbytes = w_bytes + 2 * token * model_dim * x.element_size()

    ret = {"gfx": get_gfx_runtime()}
    outs = {}
    for name, (fn, ref) in candidates.items():
        out, us = run_perftest(fn)
        outs[name] = out
        assert not out.isnan().any().item(), f"{name}: NaN in output"
        # The MoE output is O(1e3) here and both paths and the torch reference round the
        # bf16 intermediate differently (1-3 bf16 ulps of the output, <= 1.2 % of max|ref|),
        # so atol scales with the output; the a16w4 default path gets err 0 at this setting.
        err = checkAllclose(
            ref.to(dtypes.fp32),
            out.to(dtypes.fp32),
            rtol=1e-2,
            atol=2e-2 * ref.abs().max().item(),
            msg=f"{name}: fused_moe vs torch",
        )
        assert err == 0, (name, err)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        ret[f"{name} cos"] = cos_diff(ref, out)
    # Self-check: the tolerance above must catch a localized error. Zero one output
    # row and confirm err > 0, so a silent wrong-output bug would not pass the loop above.
    _probe = outs["a8w4"].clone()
    _probe[0] = 0
    _probe_err = checkAllclose(
        ref_mxfp8.to(dtypes.fp32),
        _probe.to(dtypes.fp32),
        rtol=1e-2,
        atol=2e-2 * ref_mxfp8.abs().max().item(),
        printLog=False,
    )
    assert _probe_err > 0, "self-check: zeroing one output row was not caught"
    # Pre-quantised x (MXFP8 + a1_scale, as from an MXFP8 dispatch): the moe_sort rows
    # read it as is and must give the a8w4 output of bf16 x (up to the run-to-run
    # order of the stage-2 sums, cos diff ~1e-5); the `_qi` rows (M <= 8) quantise x
    # themselves and must refuse it instead of dropping its scales.
    try:
        out_q = moe(True, *mxfp8_quant(x))()
    except ValueError as e:
        assert "quantises x itself" in str(e), e
        assert token <= QI_MAX_TOKEN, (
            token,
            "pre-quantised x refused above the _qi rows",
        )
        ret["a8w4 fp8 x"] = "refused"
    else:
        ret["a8w4 fp8 x"] = cos_diff(outs["a8w4"], out_q)
        assert ret["a8w4 fp8 x"] < 1e-4, ret
    # W1 in the layout the other path reads (same shape and dtype) must raise, not give
    # wrong output: the a8w4 relayout is told apart only by its a8w4_gfx942_layout tag.
    for a8w4 in (True, False):
        try:
            moe(a8w4, relaid=not a8w4)()
        except ValueError as e:
            assert "a8w4_gfx942_layout" in str(e), e
        else:
            raise AssertionError(f"a8w4={a8w4} ran on the other W1 layout")
    # the precision cost of the opt-in path: a8w4 vs the bf16-activation reference
    ret["a8w4 bf16 cos"] = cos_diff(ref_bf16, outs["a8w4"])
    assert ret["a8w4 bf16 cos"] < 1e-2, ret
    return ret


def test_stage1_kernel(
    token,
    kernel_name,
    model_dim=1536,
    inter_dim=512,
    E=8,
    topk=4,
    act="situv2",
    limit=None,
):
    """The stage-1 kernel alone against torch on x rounded to MXFP8, on any gfx942.

    The MI325X-only gate is about speed, so the numerics are checked on MI300X too (the
    CI runners), bypassing it. Kept to a few seconds: few experts, and model_dim 1536
    instead of Kimi-K3's 3584 (the K loop is unrolled, so compile time grows with it);
    like 3584 it leaves k_wave 4 an odd number of K tiles per wave (3 vs 7), so the
    odd-tail path is still covered. With E = topk every expert gets every token, so
    token = tile_m fills each M tile with real rows (the `_qi` A swizzle and per-row
    x-scale slots are the identity on row 0 alone).
    """
    p = get_flydsl_kernel_params(kernel_name)
    tile_m = p["tile_m"]
    assert is_a8w4_gfx942_kernel(p), kernel_name
    torch.manual_seed(0)
    x = torch.randn((token, model_dim), dtype=dtypes.bf16)
    # / 8 keeps every output below SiTUv2's saturation at 100 (~1 % of them reach it
    # with unit W1), where a wrong W1 scale would not show
    w1 = torch.randn((E, inter_dim * 2, model_dim), dtype=dtypes.bf16) / 8
    w2 = torch.randn((E, model_dim, inter_dim), dtype=dtypes.bf16)
    topk_weights, topk_ids = fused_topk(
        x, torch.randn((token, E), dtype=dtypes.bf16), topk, True
    )
    tq = aiter.get_torch_quant(QuantType.per_1x32)
    w1_qt, w1_scale = tq(w1, quant_dtype=dtypes.fp4x2)
    w2_qt, _ = tq(w2, quant_dtype=dtypes.fp4x2)
    w1_qt = w1_qt.view(E, inter_dim * 2, model_dim // 2)
    w2_qt = w2_qt.view(E, model_dim, inter_dim // 2)
    ref = torch_moe_stage1(
        mxfp8_round(x),
        w1_qt.view(dtypes.fp4x2),
        w2_qt.view(dtypes.fp4x2),
        topk_weights,
        topk_ids,
        dtype=dtypes.bf16,
        activation=ActivationType.Situv2 if act == "situv2" else ActivationType.Silu,
        quant_type=QuantType.per_1x32,
        a1_scale=None,
        w1_scale=w1_scale.view(E, inter_dim * 2, model_dim // 32),
        doweight=False,
        swiglu_limit=limit,
        situ_beta=BETA,
        situ_linear_beta=LINEAR_BETA,
    ).view(token, topk, inter_dim)

    w1_s8 = shuffle_weight_a8w4_gfx942(shuffle_weight_a16w4(w1_qt, 16, False))
    w1_sc8 = shuffle_scale_a8w4_gfx942(shuffle_scale_a16w4(w1_scale, E, False))
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, _ = moe_sorting(
        topk_ids, topk_weights, E, model_dim, dtypes.bf16, tile_m
    )
    if p["x_layout"] == "bf16":  # `_qi`: the kernel quantises x itself
        a, a_scale = x, None
    else:  # the HIP quant fused_moe runs, read in its sorted layout
        a, a_scale = aiter.fused_dynamic_mxfp8_quant_moe_sort(
            x,
            sorted_ids=sorted_ids,
            num_valid_ids=num_valid_ids,
            token_num=token,
            topk=topk,
            block_size=tile_m,
            sorted_weights=sorted_weights,
            num_experts_upper_bound=E,
        )
        a_scale = a_scale.view(torch.uint8)
    out = torch.zeros(
        (sorted_expert_ids.numel() * tile_m, inter_dim), dtype=dtypes.bf16
    )
    run = functools.partial(
        flydsl_a8w4_gemm1_gfx942,
        a_fp8=a,
        a_scale_u8=a_scale,
        w1_u8=w1_s8.view(torch.uint8),
        w1_scale_u8=w1_sc8.view(torch.uint8).view(-1),
        sorted_expert_ids=sorted_expert_ids,
        cumsum_tensor=num_valid_ids.to(torch.int32),
        m_indices=sorted_ids.to(torch.int32),
        inter_sorted_bf16=out,
        n_tokens=token,
        NE=E,
        D_HIDDEN=model_dim,
        D_INTER=inter_dim,
        tile_m=tile_m,
        tile_n=p["tile_n"],
        tile_k=p["tile_k"],
        k_wave=p.get("k_wave", 1),
        b_nt=p.get("b_nt"),
        xcd_swizzle=p.get("xcd_swizzle", 0),
        waves_per_eu=p.get("waves_per_eu"),
        act=act,
        situ_beta=BETA,
        situ_linear_beta=LINEAR_BETA,
        swiglu_limit=float("inf") if limit is None else limit,
        x_layout=p["x_layout"],
    )
    # the output is by sorted position: row i holds (token, slot) of sorted_ids[i]
    ids = sorted_ids[: int(num_valid_ids[0])].to(torch.int64)
    tok, slot = ids & 0xFFFFFF, ids >> 24
    real = tok < token  # padding rows of each expert block
    assert int(real.sum()) == token * topk

    def check(log=True):
        got = torch.empty_like(ref)
        got[tok[real], slot[real]] = out[: ids.numel()][real]
        # Same MXFP8 x and FP4 W as the reference, so every element must be within
        # the default tolerances (the kernel and torch differ only in summation order
        # and the bf16 rounding of the gate / up sums).
        err = checkAllclose(
            ref, got, msg=f"{kernel_name} M={token} vs torch: ", printLog=log
        )
        return err, cos_diff(ref, got)

    # The check must catch a wrong scale on one MX block of one column, which a cos
    # bound with room to spare would not: double the up scale of K block 0 for the
    # largest output of token 0 / slot 0 (where the gate is negative SiTUv2 is ~0 and
    # hides it), then relay it as the caller does.
    # A SiLU limit clamps exactly the large values this probes, so the check runs
    # unclamped; the same kernels are checked that way above.
    if limit is None:
        col = int(ref[0, 0].abs().argmax())
        bad = w1_scale.view(torch.uint8).clone().view(E, inter_dim * 2, -1)
        bad[int(topk_ids[0, 0]), inter_dim + col, 0] += 1
        bad = shuffle_scale_a16w4(
            bad.view(w1_scale.dtype).view(w1_scale.shape), E, False
        )
        sc = w1_sc8.view(torch.uint8).view(-1)  # the buffer the kernel reads
        good = sc.clone()
        sc.copy_(shuffle_scale_a8w4_gfx942(bad).view(torch.uint8).view(-1))
        run()
        err, cos = check(log=False)
        assert err > 0, (kernel_name, token, "one wrong W1 block scale passed", cos)
        sc.copy_(good)
    run()
    err, cos = check()
    assert err == 0, (kernel_name, token, err, cos)
    # Decode runs under CUDA graphs, so the launch must be capturable (one compiled
    # launcher per config: no module load / unload per call) and replay the same output.
    eager = out.clone()
    out.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager), (kernel_name, token, "graph replay differs")
    aiter.logger.info(
        "a8w4 gfx942 stage 1 %s M=%d vs torch: cos diff %.2e (CUDA graph replay identical)",
        kernel_name,
        token,
        cos,
    )


def test_gate_off_mi325x():
    """Off MI325X the a8w4 stage 1 must refuse (on MI300X it is slower than a16w4)
    rather than run; checked before any tensor is read."""
    from aiter.fused_moe import _flydsl_stage1_wrapper

    x = torch.zeros((1, 256), dtype=dtypes.bf16)
    w1 = torch.zeros((4, 256, 128), dtype=torch.uint8)
    ids = torch.zeros(32, dtype=torch.int32)
    name = "flydsl_moe1_afp8_wfp4_bf16_t16x32x128_g942_kw4_qi"
    try:
        _flydsl_stage1_wrapper(
            x, w1, None, ids, ids[:2], ids[:1], None, 1, kernelName=name
        )
    except NotImplementedError as e:
        assert "MI325X only" in str(e), e
    else:
        raise AssertionError(f"{name} ran on {torch.cuda.get_device_name()}")


def test_csv_qi_rows():
    """A `_qi` stage 1 refuses pre-quantised x, so the tuned CSV may use it only for
    M <= QI_MAX_TOKEN; above that, MXFP8 x + a1_scale from a dispatch must be accepted.
    """
    df = pd.read_csv(CSV)
    df = df[df["kernelName1"].map(is_a8w4_gfx942_kernel)]
    assert len(df), CSV
    qi = df[df["kernelName1"].str.endswith("_qi")]
    bad = qi[qi["token"] > QI_MAX_TOKEN]
    assert bad.empty, bad[["token", "inter_dim", "kernelName1"]].to_string()
    aiter.logger.info(
        "%d gfx942 a8w4 rows, %d _qi rows, all at M <= %d",
        len(df),
        len(qi),
        QI_MAX_TOKEN,
    )


def test_relayout_refuses_gugu():
    """The a8w4 relayouts read the separated (GGUU) a16w4 preshuffle. A gate/up
    interleaved (GUGU) weight or scale has the same shape and dtype, so the relayout
    must refuse it by its gate_up_interleave tag instead of producing a wrong W1."""
    E, inter_dim, model_dim = 2, 128, 256
    w = torch.zeros((E, inter_dim * 2, model_dim // 2), dtype=torch.uint8)
    s = torch.zeros((E * inter_dim * 2, model_dim // 32), dtype=torch.uint8)
    shuffle_weight_a8w4_gfx942(shuffle_weight_a16w4(w, 16, False))
    shuffle_scale_a8w4_gfx942(shuffle_scale_a16w4(s, E, False))
    for relayout, gugu in (
        (shuffle_weight_a8w4_gfx942, shuffle_weight_a16w4(w, 16, True)),
        (shuffle_scale_a8w4_gfx942, shuffle_scale_a16w4(s, E, True)),
    ):
        try:
            relayout(gugu)
        except ValueError as e:
            assert "GUGU" in str(e), e
        else:
            raise AssertionError(f"{relayout.__name__} accepted a GUGU input")
    aiter.logger.info("a8w4 gfx942 relayouts refuse GUGU weight and scale")


def test_stage1_dispatch_by_name():
    """Stage 1 runs the gfx942 a8w4 kernel only for the `_g942` names: any other
    registered fp8 x fp4 stage-1 name (the gfx950 family is registered on every arch)
    must raise on gfx942 instead of running this kernel on inputs meant for another."""
    from aiter.fused_moe import _flydsl_stage1_wrapper
    from aiter.ops.flydsl.moe_kernels import _KERNEL_PARAMS

    name = next(
        k
        for k, v in _KERNEL_PARAMS.items()
        if k.startswith("flydsl_moe1_")
        and v.get("a_dtype") == "fp8"
        and v.get("b_dtype") == "fp4"
        and not is_a8w4_gfx942_kernel(v)
    )
    E, model_dim, inter_dim = 4, 256, 128
    x = torch.zeros((1, model_dim), dtype=dtypes.fp8)
    w1 = torch.zeros((E, inter_dim * 2, model_dim // 2), dtype=torch.uint8)
    ids = torch.zeros(32, dtype=torch.int32)
    try:
        _flydsl_stage1_wrapper(
            x, w1, None, ids, ids[:2], ids[:1], None, TOPK, kernelName=name
        )
    except NotImplementedError as e:
        assert "_g942" in str(e), e
    else:
        raise AssertionError(f"{name} ran the gfx942 a8w4 stage 1")
    aiter.logger.info("non-_g942 fp8 x fp4 stage-1 name %s refused on gfx942", name)


def _routed_fp8_reference(x, ids, weights, w13, s13, w2, s2):
    """Decode the input bytes independently, including both signed zeros."""

    def quantize(t):
        f = t.float()
        scale = f.abs().amax(-1, keepdim=True) * (1.0 / 240)
        inv = torch.where(scale > 0, scale, 1.0).reciprocal()
        codes = (f * inv).clamp(-240, 240).to(torch.float8_e4m3fnuz)
        return codes.double() * scale

    def decode(w, s):
        return (mxfp4_to_f32(w) * e8m0_to_f32(s).repeat_interleave(32, -1)).double()

    a = quantize(x)
    out = torch.zeros_like(x, dtype=torch.float64)
    # Negative entries denote remote slots of a sharded reference.
    for e in ids[ids >= 0].unique().tolist():
        tokens, slots = torch.where(ids == e)
        gate, up = (a[tokens] @ decode(w13[e], s13[e]).T).chunk(2, -1)
        z = torch.nn.functional.silu(gate.clamp_max(10)) * up.clamp(-10, 10)
        y = quantize(z.bfloat16()) @ decode(w2[e], s2[e]).T
        out[tokens] += y * weights[tokens, slots, None]
    return out.float()


def _check_routed_fp8(out, ref):
    """Check the whole result and each token after BF16 weighted summation."""
    assert out.dtype == dtypes.bf16 and out.shape == ref.shape
    y = out.float()
    err = checkAllclose(ref, y, rtol=0.02, atol=ref.abs().max().item() * 0.015)
    assert err == 0, err
    diff = y - ref
    assert diff.norm() <= 0.015 * ref.norm()
    assert (diff.norm(dim=1) <= 0.04 * ref.norm(dim=1)).all()
    return err


def test_mxfp4_exponent_range():
    if get_gfx_runtime() != "gfx942":
        return
    # Contiguous byte slices need not be aligned for a 128-bit load.
    w = torch.arange(256, device="cuda", dtype=torch.uint8).repeat(2, 512, 1)
    w = torch.nn.functional.pad(w.flatten(), (1, 0))[1:].view_as(w)
    assert w.is_contiguous() and w.data_ptr() % 16
    s = torch.full((2, 512, 16), 121, device="cuda", dtype=torch.uint8)
    w13, s13 = w.repeat(1, 2, 1), s.repeat(1, 2, 1)
    for span in (0, 6, 7, 11, 12, 13, 14):
        s[..., 0] = 121 - span
        p = prepare_mxfp4_moe(w13, s13, w, s)
        # Undo N16 K128, check that nibble 8 alone becomes 0.
        inv = p.w2.weight.view(-1, 4, 4, 16, 16).permute(0, 3, 1, 2, 4).reshape_as(w)
        lo, hi = w & 15, w >> 4
        assert torch.equal(inv & 15, torch.where(lo == 8, 0, lo))
        assert torch.equal(inv >> 4, torch.where(hi == 8, 0, hi))
        packed = p.w2.base.transpose(2, 3).reshape(2, 512, 8)
        nibbles = torch.stack((packed & 15, packed >> 4), -1).reshape_as(s)
        assert torch.equal(nibbles + p.w2.ref[..., None] - 9, s)
        assert p.w2.subnormals == (span > 11) and not p.w13.subnormals
    for highest in range(7):
        s.fill_(highest)
        s[..., 0] = 0
        p = prepare_mxfp4_moe(w13, s13, w, s)
        assert (p.w2.ref == 1).all() and not p.w2.subnormals
        packed = p.w2.base.transpose(2, 3).reshape(2, 512, 8)
        assert torch.equal(packed[..., 0] & 15, torch.full_like(packed[..., 0], 8))
        assert torch.equal(
            packed[..., 0] >> 4, torch.full_like(packed[..., 0], highest + 8)
        )
    s.fill_(121)
    for code in (106, 255):
        s[1, 0, 0] = code
        try:
            prepare_mxfp4_moe(w13, s13, w, s)
        except ValueError as err:
            assert "E8M0" in str(err)
        else:
            raise AssertionError(f"invalid E8M0 row accepted: {code}")


def test_mxfp4_weight_roundtrip():
    """Read every W2 entry through the FP8 MFMA without a reduction error."""
    if get_gfx_runtime() != "gfx942":
        return
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import flydsl_a16w4_gemm2

    n = 512
    idx = torch.arange(n, dtype=torch.int32)
    # Rotate both nibbles through all 16 codes in each K32 group.
    lo = (idx[:, None] + idx[None, : n // 2]) & 15
    w = (lo | ((15 - lo) << 4)).to(torch.uint8).unsqueeze(0)
    w13 = w.repeat(1, 2, 1)
    s13 = torch.full((1, 2 * n, n // 32), 121, dtype=torch.uint8)
    q = torch.eye(n).to(torch.float8_e4m3fnuz)
    ones = torch.ones(n)
    for span in (11, 14):
        # Cover every exponent distance in both the fast and subnormal paths.
        d = (idx[:, None] + idx[None, : n // 32]) % (span + 1)
        s = (121 - d).to(torch.uint8).unsqueeze(0)
        p = prepare_mxfp4_moe(w13, s13, w, s).w2
        assert p.subnormals == (span > 11)
        out = torch.zeros(n, n, dtype=torch.bfloat16)
        flydsl_a16w4_gemm2(
            inter_sorted_bf16=q,
            a_scale=ones,
            w2_u8=p.weight,
            w2_scale_u8=p.base,
            w2_sref=p.ref,
            fp8_subnormals=p.subnormals,
            sorted_token_ids=idx,
            sorted_weights=ones,
            flat_out=out,
            M_logical=n,
            max_sorted=n,
            tile_n=128,
            tile_k=128,
            b_nt=2,
            sorted_expert_ids=torch.zeros(n // 16, dtype=torch.int32),
            cumsum_tensor=torch.tensor([n, n], dtype=torch.int32),
            NE=1,
            D_HIDDEN=n,
            D_INTER=n,
            topk=1,
            tile_m=16,
            a_dtype="fp8",
        )
        ref = mxfp4_to_f32(w[0]) * e8m0_to_f32(s[0]).repeat_interleave(32, -1)
        torch.testing.assert_close(out.float(), ref.T, rtol=0, atol=0)


def test_mxfp4_input_checks():
    """Reject invalid structural metadata before dispatch or capture."""
    if get_gfx_runtime() != "gfx942":
        return
    import pytest

    w = torch.zeros(2, 256, 128, dtype=torch.uint8)
    s = torch.full((2, 256, 8), 121, dtype=torch.uint8)
    w13, s13 = w.repeat(1, 2, 1), s.repeat(1, 2, 1)
    args = [
        shuffle_weight_a16w4(w13, 16, False),
        shuffle_scale_a16w4(s13.flatten(0, 1), 2, False),
        shuffle_weight_a16w4(w, 16, False),
        shuffle_scale_a16w4(s.flatten(0, 1), 2, False),
    ]
    with pytest.raises(ValueError, match="preshuffled"):
        prepare_mxfp4_moe(*args)
    for idx, bad_layout, message in (
        (0, shuffle_weight_a16w4(w13, 16, True), "GUGU"),
        (1, shuffle_scale_a16w4(s13.flatten(0, 1), 2, True), "GUGU"),
        (0, shuffle_weight_a16w4(w13, 32, False), "N16"),
    ):
        data = args.copy()
        data[idx] = bad_layout
        with pytest.raises(ValueError, match=message):
            prepare_mxfp4_moe(*data, preshuffled=True)
    with pytest.raises(ValueError, match="K32"):
        prepare_mxfp4_moe(w13, s13.flatten(), w, s)
    with pytest.raises(ValueError, match="uint8"):
        prepare_mxfp4_moe(w13, s13, w.to(torch.int8), s)
    with pytest.raises(ValueError, match="paired"):
        prepare_mxfp4_moe(w, s, w, s)
    p = prepare_mxfp4_moe(w13, s13, w, s)
    x = torch.ones(2, 256, dtype=torch.bfloat16)
    ids = torch.zeros(2, 1, dtype=torch.int32)
    weights = torch.ones(2, 1, dtype=torch.float32)
    with pytest.raises(TypeError, match="deterministic"):
        flydsl_mxfp4_moe(x, p, ids, weights, deterministic=1)
    with pytest.raises(ValueError, match="metadata"):
        bad = p._replace(w2=p.w2._replace(ref=p.w2.ref.flatten()))
        flydsl_mxfp4_moe(x, bad, ids, weights)
    with pytest.raises(ValueError, match="int32"):
        flydsl_mxfp4_moe(x, p, ids.long(), weights)
    with pytest.raises(ValueError, match="contiguous"):
        flydsl_mxfp4_moe(x.T.contiguous().T, p, ids, weights)
    with pytest.raises(ValueError, match="flags"):
        flydsl_mxfp4_moe(x, p, ids, weights, expert_mask=ids[0])
    for limit in (0.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="limit"):
            flydsl_mxfp4_moe(x, p, ids, weights, swiglu_limit=limit)


def test_mxfp4_replay_mask():
    """Reuse a graph after changing expert ownership and routing on the device."""
    if get_gfx_runtime() != "gfx942":
        return
    gen = torch.Generator(device="cuda").manual_seed(7153)

    def projection(n):
        w = torch.randint(256, (2, n, 256), generator=gen, dtype=torch.uint8)
        s = torch.randint(118, 122, (2, n, 16), generator=gen, dtype=torch.uint8)
        return w, s

    raw = (*projection(1024), *projection(512))
    x = torch.randn(31, 512, generator=gen, dtype=dtypes.bf16)
    ids = torch.tensor([[0, 2]], dtype=torch.int32).repeat(len(x), 1)
    weights = torch.full(ids.shape, 0.5, dtype=torch.float32)
    mask = torch.tensor([1, 0, 1, 0], dtype=torch.int32)
    p = prepare_mxfp4_moe(*raw)

    def run():
        return flydsl_mxfp4_moe(x, p, ids, weights, expert_mask=mask)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        with torch.cuda.graph(graph, stream=stream):
            out = run()
    torch.cuda.current_stream().wait_stream(stream)
    local = ids // 2
    for remote in (False, True):
        mask.copy_(torch.tensor([0, 1, 0, 1] if remote else [1, 0, 1, 0]))
        graph.replay()
        if remote:
            assert torch.count_nonzero(out) == 0
        else:
            ref = _routed_fp8_reference(x, local, weights, *raw)
            _check_routed_fp8(out, ref)
    ids.add_(1)
    x.neg_()
    graph.replay()
    ref = _routed_fp8_reference(x, local, weights, *raw)
    _check_routed_fp8(out, ref)
    full = flydsl_mxfp4_moe(x, p, ids, weights, expert_mask=mask, deterministic=True)
    single = flydsl_mxfp4_moe(
        x[-1:], p, ids[-1:], weights[-1:], expert_mask=mask, deterministic=True
    )
    _check_routed_fp8(full, ref)
    assert torch.equal(full[-1:].view(torch.int16), single.view(torch.int16))


def test_mxfp4_single_token_slots():
    """All top-6 subsets, including all-remote, on one captured graph."""
    if get_gfx_runtime() != "gfx942":
        return
    gen = torch.Generator(device="cuda").manual_seed(297)

    def projection(n, k):
        w = torch.randint(256, (6, n, k // 2), generator=gen, dtype=torch.uint8)
        s = torch.randint(115, 123, (6, n, k // 32), generator=gen, dtype=torch.uint8)
        return w, s

    raw = (*projection(4608, 5120), *projection(5120, 2304))
    packed = prepare_mxfp4_moe(*raw)
    x = torch.randn(64, 5120, generator=gen, dtype=dtypes.bf16)
    slots = torch.arange(6)
    live = ((torch.arange(64)[:, None] >> slots) & 1).bool()
    local = (slots * 5 + 3) % 6
    ids = torch.where(live, local + 378, slots).int()
    weights = torch.randn(64, 6, generator=gen).softmax(-1)
    mask = (torch.arange(384) >= 378).int()

    def run(x, ids, weights):
        return flydsl_mxfp4_moe(
            x, packed, ids, weights, expert_mask=mask, deterministic=True
        )

    expected = run(x, ids, weights)
    ref = _routed_fp8_reference(x, torch.where(live, local, -1), weights, *raw)
    _check_routed_fp8(expected, ref)
    buffers = [t[:1].clone() for t in (x, ids, weights)]
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(*buffers)
        with torch.cuda.graph(graph, stream=stream):
            out = run(*buffers)
    torch.cuda.current_stream().wait_stream(stream)
    got = torch.empty_like(expected)
    for i in reversed(range(64)):
        for buf, source in zip(buffers, (x, ids, weights)):
            buf[0].copy_(source[i])
        graph.replay()
        got[i].copy_(out[0])
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
    assert torch.count_nonzero(got[0]) == 0


def test_mxfp4_dynamic_blocks():
    """Cross the 16-long-tile threshold on replay with only two local experts."""
    if get_gfx_runtime() != "gfx942":
        return
    gen = torch.Generator(device="cuda").manual_seed(325)

    def projection(n, k):
        w = torch.randint(256, (2, n, k // 2), generator=gen, dtype=torch.uint8)
        s = torch.randint(118, 122, (2, n, k // 32), generator=gen, dtype=torch.uint8)
        return w, s

    raw = (*projection(4608, 5120), *projection(5120, 2304))
    # Replacing either signed zero by a nonzero FNUZ subnormal leaks
    # the sum of the intermediate activations into these two outputs.
    raw[2][:, 0].zero_()
    raw[2][:, 1].fill_(0x88)
    p = prepare_mxfp4_moe(*raw)

    def standard(w, s):
        return shuffle_weight_a16w4(w, 16, False), shuffle_scale_a16w4(
            s.flatten(0, 1), len(w), False
        )

    other = prepare_mxfp4_moe(
        *standard(*raw[:2]), *standard(*raw[2:]), preshuffled=True
    )
    for a, b in zip(p, other):
        assert a.subnormals == b.subnormals
        assert all(torch.equal(x, y) for x, y in zip(a[:3], b[:3]))
    x = torch.randn(1025, 5120, generator=gen, dtype=dtypes.bf16)
    ids = torch.tensor([[3, 7, 1, 2, 4, 5]], dtype=torch.int32).repeat(len(x), 1)
    weights = torch.randn(ids.shape, generator=gen).softmax(-1)
    mask = torch.zeros(384, dtype=torch.int32)
    mask[3] = mask[383] = 1

    # The first four tokens exercise W2's in-kernel quantization, the
    # fifth crosses to a separate kernel. Include a zero activation.
    ids[:3, 1] = 383
    x[2].zero_()
    local = torch.full_like(ids[:5], -1)
    local[:, 0], local[:3, 1] = 0, 1
    ref = _routed_fp8_reference(x[:5], local, weights[:5], *raw)
    fixed = None
    for m in (5, 4, 2, 1):
        for deterministic in (False, True):
            out = flydsl_mxfp4_moe(
                x[:m],
                p,
                ids[:m],
                weights[:m],
                expert_mask=mask,
                deterministic=deterministic,
            )
            _check_routed_fp8(out, ref[:m])
            assert torch.count_nonzero(out[:, :2]) == 0
            if deterministic:
                if fixed is None:
                    fixed = out.view(torch.int16)
                else:
                    assert torch.equal(fixed[:m], out.view(torch.int16))

    # Use both halves of the last block around the compact -> mapped
    # transition. The first local expert receives every token.
    ids[3:49, 1] = 383
    local = torch.full_like(ids[:705], -1)
    local[:, 0], local[:49, 1] = 0, 1
    ref = _routed_fp8_reference(x[:705], local, weights[:705], *raw)
    for m in (704, 705):
        out = flydsl_mxfp4_moe(x[:m], p, ids[:m], weights[:m], expert_mask=mask)
        _check_routed_fp8(out, ref[:m])

    def run():
        return flydsl_mxfp4_moe(x, p, ids, weights, expert_mask=mask)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        with torch.cuda.graph(graph, stream=stream):
            out = run()
    torch.cuda.current_stream().wait_stream(stream)
    for count in (32, 33, 0):
        ids[:, 1] = 7
        ids[:count, 1] = 383
        graph.replay()
        local = torch.full_like(ids, -1)
        local[:, 0], local[:count, 1] = 0, 1
        ref = _routed_fp8_reference(x, local, weights, *raw)
        _check_routed_fp8(out, ref)
        assert torch.count_nonzero(out[:, :2]) == 0
    ids[:, 0] = 8
    graph.replay()
    assert torch.count_nonzero(out) == 0


@benchmark()
def benchmark_mxfp4_moe(token, model_dim, inter_dim, experts, topk, span):
    """BF16 -> per-row FP8 -> clamped SwiGLU -> per-row FP8 -> BF16."""
    if not 0 <= span <= 14:
        raise ValueError("expected a row exponent span of 0 to 14")
    gen = torch.Generator(device="cuda").manual_seed(326)

    def projection(n, k):
        w = torch.randint(256, (experts, n, k // 2), generator=gen, dtype=torch.uint8)
        s = torch.randint(
            max(121 - span, 118),
            122,
            (experts, n, k // 32),
            generator=gen,
            dtype=torch.uint8,
        )
        s[..., 0], s[..., 1] = 121 - span, 121
        return w, s

    raw = (*projection(2 * inter_dim, model_dim), *projection(model_dim, inter_dim))
    x = torch.randn(token, model_dim, generator=gen, dtype=dtypes.bf16)
    scores, ids = torch.randn(token, experts, generator=gen).topk(topk)
    ids, weights = ids.int(), scores.softmax(-1)
    p = prepare_mxfp4_moe(*raw)
    ref = _routed_fp8_reference(x, ids, weights, *raw)
    del raw
    args = x, p, ids, weights
    candidates = {
        "atomic": flydsl_mxfp4_moe,
        "fixed": functools.partial(flydsl_mxfp4_moe, deterministic=True),
    }
    flops = 6 * token * topk * model_dim * inter_dim
    # Logical I/O, counting each selected expert's weights and metadata once.
    nbytes = sum(t.nbytes for w in p for t in w[:3]) // experts * ids.unique().numel()
    nbytes += 2 * x.nbytes + ids.nbytes + weights.nbytes
    ret = {}
    for name, fn in candidates.items():
        _check_routed_fp8(fn(*args), ref)
        out, us = run_perftest(fn, *args, working_set_bytes=nbytes)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = _check_routed_fp8(out, ref)
    return ret


def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="gfx942 a8w4 SiTUv2 through fused_moe or routed MXFP4 with clamped SwiGLU",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="*",
        default=[dtypes.bf16],
        help="activation / output dtype",
    )
    parser.add_argument(
        "-t",
        "--token",
        type=int,
        nargs="*",
        # 512 is the largest M with a FlyDSL row; from 1024 the asm 1-stage rows take
        # over (test_moe_mxfp4fp8_gfx942_asm.py)
        default=[1, 2, 16, 128, 512],
        help="number of tokens",
    )
    parser.add_argument(
        "-dim",
        "--dim",
        type=dtypes.str2tuple,
        nargs="*",
        default=None,
        help="model_dim,inter_dim (default 5120,2304 for --mxfp4 or Kimi-K3 TP6 and TP8)",
    )
    parser.add_argument(
        "--mxfp4",
        action="store_true",
        help="run the routed BF16 to BF16 MXFP4 benchmark",
    )
    parser.add_argument(
        "--experts", type=int, default=384, help="expert count for --mxfp4"
    )
    parser.add_argument(
        "--topk", type=int, default=6, help="experts per token for --mxfp4"
    )
    parser.add_argument(
        "--span",
        type=int,
        default=7,
        choices=range(15),
        help="E8M0 row span for --mxfp4",
    )
    args = parser.parse_args()
    if args.dim is None:
        args.dim = [(5120, 2304)] if args.mxfp4 else [(3584, 512), (3584, 384)]
    if args.mxfp4 and (
        args.dtype != [dtypes.bf16] or not 0 < args.topk <= min(255, args.experts)
    ):
        parser.error("--mxfp4 requires BF16 and 1 <= topk <= min(255, experts)")
    return args


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "a8w4 gfx942 MoE unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    args = parse_args()
    if args.mxfp4:
        test_mxfp4_exponent_range()
        test_mxfp4_replay_mask()
        test_mxfp4_dynamic_blocks()
        test_mxfp4_single_token_slots()
        rows = [
            benchmark_mxfp4_moe(token, h, i, args.experts, args.topk, args.span)
            for (h, i), token in itertools.product(args.dim, args.token)
        ]
        aiter.logger.info(
            "MXFP4 routed MoE\n%s", pd.DataFrame(rows).to_markdown(index=False)
        )
        return
    # Every gfx942, MI300X CI runners included: the numerics of every stage-1 kernel
    # in kimik3_a8w4_tuned_fmoe.csv (checked against the CSV below), and dispatch by
    # name. Tile families: _qi (x quantised in-kernel), moe_sort, bnt0, BM=32, TILE_K=256.
    tested = set()

    def stage1(token, name, **kw):
        test_stage1_kernel(token, f"flydsl_moe1_afp8_wfp4_bf16_{name}", **kw)
        tested.add(f"flydsl_moe1_afp8_wfp4_bf16_{name}")

    stage1(1, "t16x32x256_g942_kw2_qi")  # the M = 1 decode shape
    # _qi with full M tiles (16 real rows), every _qi variant of the CSV
    for name in (
        "t16x32x256_g942_kw2_qi",
        "t16x64x128_g942_kw2_qi",
        "t16x32x128_g942_kw2_qi",
        "t16x128x128_g942_qi",
        "t16x64x128_g942_qi",
    ):
        stage1(16, name, E=2, topk=2)
    stage1(16, "t16x64x128_g942_kw2")  # moe_sort
    stage1(16, "t16x128x256_g942")  # TILE_K=256
    stage1(128, "t16x128x128_g942_kw2")
    stage1(128, "t16x128x128_g942_bnt0_kw2")  # bnt0
    stage1(128, "t32x128x128_g942")  # BM=32
    stage1(128, "t32x128x128_g942_bnt0")  # BM=32 bnt0
    stage1(128, "t32x128x256_g942_bnt0")  # BM=32 TILE_K=256
    # SiLU with a limit clamps gate and up first, as the a16w4 stage 1 does
    stage1(16, "t16x64x128_g942_kw2", act="silu", limit=1.0)
    df = pd.read_csv(CSV)
    in_csv = set(df["kernelName1"][df["kernelName1"].map(is_a8w4_gfx942_kernel)])
    assert (
        in_csv <= tested
    ), f"CSV stage-1 kernels not checked: {sorted(in_csv - tested)}"
    test_stage1_dispatch_by_name()
    test_csv_qi_rows()
    test_relayout_refuses_gugu()
    if not a8w4_gfx942_supported():
        test_gate_off_mi325x()
        aiter.logger.warning(
            "a8w4 gfx942 MoE through fused_moe is enabled on MI325X only (on MI300X "
            "it is slower than a16w4); skipping it on %s",
            torch.cuda.get_device_name(),
        )
        return

    for dtype in args.dtype:
        df = [
            test_moe_a8w4_gfx942(token, model_dim, inter_dim, dtype)
            for (model_dim, inter_dim), token in itertools.product(args.dim, args.token)
        ]
        df = pd.DataFrame(df)
        aiter.logger.info(
            "a8w4 gfx942 MoE summary (markdown):\n%s", df.to_markdown(index=False)
        )


if __name__ == "__main__":
    main()
