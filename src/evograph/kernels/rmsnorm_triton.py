"""Custom Fused RMSNorm + Residual Add Triton Kernel (Forward + Backward Autograd).

Fuses `h = x + residual; y = (h * rsqrt(mean(h^2) + eps)) * weight` into a single SRAM-resident
row reduction kernel, eliminating intermediate HBM reads/writes of the residual sum `h` while
returning both `(y, h)` for downstream skip connections (standard Qwen / Llama transformer block).
"""

from __future__ import annotations

from typing import Any

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _fused_rmsnorm_residual_fwd_kernel(  # type: ignore[no-untyped-def]
        x_ptr,
        res_ptr,
        w_ptr,
        y_ptr,
        h_ptr,
        rstd_ptr,
        stride_row,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,  # noqa: N803
    ):
        row_idx = tl.program_id(0)
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols

        row_off = row_idx * stride_row + offs
        x = tl.load(x_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(res_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        h = x + r
        tl.store(h_ptr + row_off, h, mask=mask)

        var = tl.sum(h * h, axis=0) / n_cols
        rstd = tl.rsqrt(var + eps)
        tl.store(rstd_ptr + row_idx, rstd)

        y = (h * rstd) * w
        tl.store(y_ptr + row_off, y, mask=mask)

    @triton.jit
    def _fused_rmsnorm_residual_bwd_kernel(  # type: ignore[no-untyped-def]
        dy_ptr,
        dh_out_ptr,
        h_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        dw_group_ptr,
        stride_row,
        n_rows,
        n_cols,
        N_GROUPS: tl.constexpr,  # noqa: N803
        BLOCK_SIZE: tl.constexpr,  # noqa: N803
    ):
        """Persistent grid-strided two-stage backward kernel.

        Each of `N_GROUPS` programs strides across rows (`gid, gid + N_GROUPS, ...`),
        computing `dx` per row while accumulating `dw` entirely in FP32 SRAM registers.
        Writes only `[N_GROUPS, n_cols]` partial sums to HBM (128x less HBM traffic than
        materializing per-row `[n_rows, n_cols]` partials).
        """
        gid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols

        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

        row_idx = gid
        while row_idx < n_rows:
            row_off = row_idx * stride_row + offs
            dy = tl.load(dy_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
            dh_up = tl.load(dh_out_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
            h = tl.load(h_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row_idx).to(tl.float32)

            h_hat = h * rstd
            wdy = dy * w
            c1 = tl.sum(wdy * h_hat, axis=0) / n_cols
            dh = (wdy - h_hat * c1) * rstd + dh_up
            tl.store(dx_ptr + row_off, dh, mask=mask)

            dw_acc += dy * h_hat
            row_idx += N_GROUPS

        tl.store(dw_group_ptr + gid * n_cols + offs, dw_acc, mask=mask)


def rmsnorm_residual_eager(
    x: Any,
    residual: Any,
    weight: Any,
    eps: float = 1e-6,
) -> tuple[Any, Any]:
    """Reference PyTorch eager RMSNorm + Residual Add (FP32 internal accumulation)."""
    import torch

    h = x + residual
    h_f32 = h.float()
    rstd = torch.rsqrt(h_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (h_f32 * rstd).to(x.dtype) * weight
    return y, h


def fused_rmsnorm_residual_triton(
    x: Any,
    residual: Any,
    weight: Any,
    eps: float = 1e-6,
) -> tuple[Any, Any]:
    """Differentiable Triton Fused RMSNorm + Residual Add with automatic PyTorch fallback."""
    import torch

    if not TRITON_AVAILABLE or not x.is_cuda:
        return rmsnorm_residual_eager(x, residual, weight, eps=eps)

    class _FusedRMSNormResidualFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x_in: Any,
            res_in: Any,
            w_in: Any,
            eps_val: float,
        ) -> tuple[Any, Any]:
            orig_shape = x_in.shape
            n_cols = orig_shape[-1]
            x_2d = x_in.contiguous().view(-1, n_cols)
            r_2d = res_in.contiguous().view(-1, n_cols)
            w_1d = w_in.contiguous()
            n_rows = x_2d.shape[0]

            y_2d = torch.empty_like(x_2d)
            h_2d = torch.empty_like(x_2d)
            rstd = torch.empty((n_rows,), device=x_in.device, dtype=torch.float32)

            block_size = triton.next_power_of_2(n_cols)
            num_warps = 4 if block_size <= 2048 else 8
            _fused_rmsnorm_residual_fwd_kernel[(n_rows,)](
                x_2d,
                r_2d,
                w_1d,
                y_2d,
                h_2d,
                rstd,
                x_2d.stride(0),
                n_cols,
                eps_val,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
            ctx.save_for_backward(h_2d, w_1d, rstd)
            ctx.n_cols = n_cols
            ctx.block_size = block_size
            ctx.num_warps = num_warps
            ctx.orig_shape = orig_shape
            ctx.w_dtype = w_in.dtype
            return y_2d.view(orig_shape), h_2d.view(orig_shape)

        @staticmethod
        def backward(ctx: Any, dy: Any, dh_out: Any) -> tuple[Any, Any, Any, None]:
            h_2d, w_1d, rstd = ctx.saved_tensors
            n_cols = ctx.n_cols
            n_rows = h_2d.shape[0]
            dy_2d = dy.contiguous().view(-1, n_cols)
            dh_2d = (
                dh_out.contiguous().view(-1, n_cols)
                if dh_out is not None
                else torch.zeros_like(dy_2d)
            )
            dx_2d = torch.empty_like(h_2d)
            n_groups = min(64, n_rows)
            dw_groups = torch.empty((n_groups, n_cols), device=h_2d.device, dtype=torch.float32)

            _fused_rmsnorm_residual_bwd_kernel[(n_groups,)](
                dy_2d,
                dh_2d,
                h_2d,
                w_1d,
                rstd,
                dx_2d,
                dw_groups,
                h_2d.stride(0),
                n_rows,
                n_cols,
                N_GROUPS=n_groups,
                BLOCK_SIZE=ctx.block_size,
                num_warps=ctx.num_warps,
            )
            dx = dx_2d.view(ctx.orig_shape)
            dw = dw_groups.sum(dim=0).to(ctx.w_dtype)
            # Since h = x + residual, dL/dx == dL/dresidual == dh (no extra clone needed)
            return dx, dx, dw, None

    out_y, out_h = _FusedRMSNormResidualFn.apply(x, residual, weight, eps)
    return out_y, out_h
