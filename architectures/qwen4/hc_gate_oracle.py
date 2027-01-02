"""Tiny token-local Qwen4exp hyper-connection algebra; independent host oracle.
No ggml, model weights, runtime dispatch, hardware, or precision claim.
Source: llama.cpp 74e7f44650e264c311e777cd894e24f9847dc050,
src/models/qwen4exp.cpp:358-455,499-582 (merged/unmerged projections).
Matrices are output rows, vectors stream-major (n_embd contiguous).
"""
from math import exp, isfinite, sqrt


def _vector(v, n):
    if len(v) != n or any(not isfinite(x) for x in v):
        raise ValueError("shape or nonfinite vector")
    return tuple(v)


def _mat(m, rows, cols):
    if len(m) != rows:
        raise ValueError("matrix row count")
    return tuple(_vector(r, cols) for r in m)


def _sigmoid(x):
    if x >= 0:
        return 1 / (1 + exp(-x))
    y = exp(x)
    return y / (1 + y)


def _project(rows, x, scale=1):
    y = tuple(scale * sum(a*b for a,b in zip(row,x)) for row in rows)
    return _vector(y, len(rows))


def mix(streams, gamma, up, *, down=None, inject=None, merged=None, eps=1e-6):
    """Return per-coordinate gated normalized mean, injection logits (or None).

    Specify either separate down and optional inject (head mode), or merged
    with down rows followed by hc injection rows. Gamma is already folded.
    Injection logits and latent projection are divided by stream count.
    """
    hc = len(streams)
    if hc < 2 or not streams[0] or not isfinite(eps) or eps <= 0:
        raise ValueError("invalid stream count, width or epsilon")
    h = len(streams[0])
    n = hc*h
    streams = _mat(streams, hc, h)
    gamma = _mat(gamma, hc, h)
    norm = []
    for x,g in zip(streams,gamma):
        # Stable arithmetic protects the independent oracle against overflow.
        scale = max(max(abs(a) for a in x), sqrt(eps))
        d = sqrt(sum((a/scale)**2 for a in x)/h + (sqrt(eps)/scale)**2)
        norm.extend((a/scale)/d*b for a,b in zip(x,g))
    norm = _vector(norm,n)
    if merged is not None:
        if down is not None or inject is not None or len(merged)<=hc:
            raise ValueError("ambiguous or incomplete merged projection")
        merged = _mat(merged,len(merged),n)
        lo_dim = len(merged)-hc
        projected = _project(merged,norm,1/hc)
        lo, scatter = projected[:lo_dim], projected[lo_dim:]
    else:
        if down is None or not down:
            raise ValueError("missing low-rank projection")
        lo_dim = len(down)
        lo = _project(_mat(down,lo_dim,n),norm,1/hc)
        scatter = None if inject is None else _project(_mat(inject,hc,n),norm,1/hc)
    lo = tuple(x*_sigmoid(x) for x in lo)
    gates = _project(_mat(up,n,lo_dim),lo)
    mixed = tuple(sum(norm[c*h+j]*_sigmoid(gates[c*h+j]) for c in range(hc))/hc
                  for j in range(h))
    return _vector(mixed,h), scatter


def combine(streams, update, inject):
    """Identity residual scatter plus block output weighted by 2*sigmoid."""
    hc = len(streams)
    if hc < 2 or not streams[0] or inject is None:
        raise ValueError("invalid residual or missing scatter")
    h = len(streams[0])
    streams = _mat(streams,hc,h)
    update = _vector(update,h)
    inject = _vector(inject,hc)
    return tuple(_vector(tuple(x + 2*_sigmoid(a)*y for x,y in zip(s,update)),h)
                 for s,a in zip(streams,inject))
