"""Attribution Patching (AtP) on the visual tokens at the connector output.

For one clean/corrupted example (same text, different image):

  A. clean forward, VisualHook "capture": V_clean (detached), m_clean
  B. corrupted forward, VisualHook "grad": V_corr is a leaf of the graph, m_corr
  C. m_corr.backward(): g = d m_corr / d V_corr  (PyTorch autograd, model frozen, eval mode)
  D. A_i = sum_d g[i, d] * (V_clean[i, d] - V_corr[i, d])

A_i is the first-order (linear) estimate of m(corrupted run with token i set to its clean value)
- m_corr. Positive: patching token i is predicted to raise the True-vs-False margin; negative:
to lower it. Signs are kept. sum_i A_i estimates the effect of patching every token.

`forward` is any callable enc -> scalar margin tensor (model.forward_margin bound to a model),
`module` the connector module (adapter.get_module(model)); this keeps the maths testable on toy
models (tests/test_whitebox_math.py).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from interpretability.adapters import VisualHook


@dataclass
class AtPResult:
    m_clean: float
    m_corr: float
    v_clean: torch.Tensor      # (n_images, n_tokens, d), detached, model dtype, model device
    v_corr: torch.Tensor       # same, detached
    grad: torch.Tensor         # d m_corr / d V_corr, same shape, float32
    scores: torch.Tensor       # (n_tokens,) float32, on CPU
    diff_norm: torch.Tensor    # (n_tokens,) ||V_clean_i - V_corr_i||_2, float32, CPU
    grad_norm: torch.Tensor    # (n_tokens,) ||g_i||_2, float32, CPU

    @property
    def delta(self) -> float:
        return self.m_clean - self.m_corr


def attribution_scores(grad: torch.Tensor, v_clean: torch.Tensor, v_corr: torch.Tensor
                       ) -> torch.Tensor:
    """A_i = sum_d grad[..., i, d] * (v_clean - v_corr)[..., i, d], summed over images too:
    shape (n_tokens,), float32."""
    if not (grad.shape == v_clean.shape == v_corr.shape):
        raise ValueError(f"shape mismatch: grad {tuple(grad.shape)}, clean "
                         f"{tuple(v_clean.shape)}, corrupted {tuple(v_corr.shape)}")
    a = grad.float() * (v_clean.float() - v_corr.float())
    a = a.sum(-1)
    return a.reshape(-1, a.shape[-1]).sum(0) if a.dim() > 1 else a


def check_gradient(grad: torch.Tensor | None) -> None:
    """Raise unless the gradient reached the visual tokens (not None, finite, not all zero)."""
    if grad is None:
        raise RuntimeError("no gradient reached the visual tokens (graph disconnected)")
    if not torch.isfinite(grad).all():
        raise RuntimeError("non-finite gradient at the visual tokens")
    if not bool((grad != 0).any()):
        raise RuntimeError("gradient at the visual tokens is identically zero")


def run_atp(forward: Callable[[dict], torch.Tensor], module: torch.nn.Module,
            enc_clean: dict, enc_corr: dict) -> AtPResult:
    with torch.no_grad(), VisualHook(module, "capture") as h:
        m_clean = float(forward(enc_clean))
    v_clean = h.value
    with torch.enable_grad(), VisualHook(module, "grad") as h:
        m = forward(enc_corr)
        if not m.requires_grad:
            raise RuntimeError("corrupted margin does not depend on the visual-token leaf")
        m.backward()
    leaf = h.value
    grad = leaf.grad
    check_gradient(grad)
    grad = grad.detach().float()
    v_corr = leaf.detach()
    del leaf
    scores = attribution_scores(grad, v_clean, v_corr).cpu()
    diff = (v_clean.float() - v_corr.float())
    diff_norm = diff.norm(dim=-1).reshape(-1, diff.shape[-2]).pow(2).sum(0).sqrt().cpu()
    grad_norm = grad.norm(dim=-1).reshape(-1, grad.shape[-2]).pow(2).sum(0).sqrt().cpu()
    return AtPResult(m_clean=m_clean, m_corr=float(m.detach()), v_clean=v_clean, v_corr=v_corr,
                     grad=grad, scores=scores, diff_norm=diff_norm, grad_norm=grad_norm)
