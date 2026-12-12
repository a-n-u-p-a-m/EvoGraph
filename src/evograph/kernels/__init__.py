"""Accelerator engineering: Liger Kernel integration and custom tiled Triton kernels."""

from evograph.kernels.swiglu_triton import (
    KernelBenchmarkResult,
    apply_liger_optimizations,
    benchmark_swiglu_backends_torch,
    fused_swiglu_autograd,
    fused_swiglu_backward_triton,
    fused_swiglu_triton,
    fused_topk_moe_gating,
    swiglu_backward_reference_python,
    swiglu_reference_python,
    swiglu_tiled_python,
)

__all__ = [
    "KernelBenchmarkResult",
    "apply_liger_optimizations",
    "benchmark_swiglu_backends_torch",
    "fused_swiglu_autograd",
    "fused_swiglu_backward_triton",
    "fused_swiglu_triton",
    "fused_topk_moe_gating",
    "swiglu_backward_reference_python",
    "swiglu_reference_python",
    "swiglu_tiled_python",
]
