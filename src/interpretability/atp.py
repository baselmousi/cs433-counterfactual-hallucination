"""Attribution Patching (AtP) on the visual tokens at the connector output.

For a "clean" and a "corrupted" input with the same text and different images:

    V_clean, m_clean   visual tokens and margin of the clean input
    V_corr,  m_corr    the same for the corrupted input (the run being explained)
    g = gradient of m w.r.t. the visual tokens, averaged over `steps` points on the straight
        line from V_corr to V_clean (integrated gradients); steps = 1: at V_corr only (plain AtP)
    A_i = sum_d g[i, d] * (V_clean[i, d] - V_corr[i, d])

A_i estimates how much m changes when token i gets its clean value. With one step this is the
slope at V_corr, which over-estimates large changes and is noisy: on Qwen2.5-VL-7B it put as
much score on blank padding as on the picture. Averaging the slope along the path fixes the
systematic part: with enough steps sum_i A_i = m_clean - m_corr (AtPResult.completeness = 1).

PyTorch autograd, model frozen and in eval mode.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from interpretability.vision import Vision


@dataclass
class AtPResult:
    m_clean: float
    m_corr: float
    v_clean: torch.Tensor      # (n_images, n_tokens, d), detached, model dtype, model device
    v_corr: torch.Tensor       # same
    grad: torch.Tensor         # gradient averaged over the steps, same shape, float32
    scores: torch.Tensor       # (n_tokens,) float32, on CPU
    diff_norm: torch.Tensor    # (n_tokens,) ||V_clean_i - V_corr_i||_2, float32, CPU
    grad_norm: torch.Tensor    # (n_tokens,) ||g_i||_2, float32, CPU

    @property
    def delta(self) -> float:
        return self.m_clean - self.m_corr

    @property
    def completeness(self) -> float:
        """sum of scores / (m_clean - m_corr): 1 = the scores account for the whole gap."""
        return float(self.scores.sum()) / self.delta if self.delta else float("nan")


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


def run_atp(vision: Vision, enc_clean: dict, enc_corr: dict, steps: int = 1,
            clean: tuple[float, torch.Tensor] | None = None,
            corr: tuple[float, torch.Tensor] | None = None) -> AtPResult:
    """`clean` / `corr`: vision.capture() of the two inputs, if already done."""
    m_clean, v_clean = clean or vision.capture(enc_clean)
    m_corr, v_corr = corr or vision.capture(enc_corr)
    total = torch.zeros_like(v_corr, dtype=torch.float32)
    for k in range(steps):
        at = 0.0 if steps == 1 else (k + 0.5) / steps
        leaf = (v_corr + at * (v_clean - v_corr)).detach().clone().requires_grad_(True)
        with torch.enable_grad():
            m = vision.margin(enc_corr, leaf)
            if not m.requires_grad:
                raise RuntimeError("the margin does not depend on the visual tokens")
            m.backward()
        check_gradient(leaf.grad)
        total += leaf.grad.float()
    grad = total / steps
    diff = v_clean.float() - v_corr.float()

    def norms(x):
        return x.norm(dim=-1).reshape(-1, x.shape[-2]).pow(2).sum(0).sqrt().cpu()

    return AtPResult(m_clean=m_clean, m_corr=m_corr, v_clean=v_clean, v_corr=v_corr, grad=grad,
                     scores=attribution_scores(grad, v_clean, v_corr).cpu(),
                     diff_norm=norms(diff), grad_norm=norms(grad))
