"""Tiny Qwen4 QSA sequence-order mask oracle; no weights, GPU, or timing.
Reference: llama.cpp 74e7f44650e264c311e777cd894e24f9847dc050,
src/llama-memory-hybrid-idx.cpp:813-828,944-998;
src/models/qwen4exp.cpp:879-955.
Scores here are supplied *after* rectified head-score reduction.
"""
from math import isfinite

def select(sequences, query, n_kv, scores, block=4, budget=2048):
    """Return live physical cache rows (sorted) and their dense binary mask.

    sequences maps sequence ID to (position, physical row) pairs. query is
    (sequence ID, position, row). Each score is keyed by sequence ID and
    zero-based block rank. The query's rank uses the pair, not position
    alone, and only completed causal blocks compete. Tail is always kept.
    Ties are broken by block rank for reproducibility, not backend parity.
    """
    if not isinstance(block,int) or block < 2 or not isinstance(budget,int) or budget < block or budget % block:
        raise ValueError("invalid block/budget")
    if not isinstance(n_kv,int) or n_kv < 1:
        raise ValueError("invalid cache capacity")
    sid, pos, row = query
    if sid not in sequences:
        raise ValueError("unknown sequence")
    ordered = {}
    for s, cells in sequences.items():
        cells = sorted(cells)
        if len(set(cells)) != len(cells) or len({r for _,r in cells}) != len(cells):
            raise ValueError("duplicate sequence cell")
        if any(not isinstance(p,int) or not isinstance(r,int) or p < 0 or not 0 <= r < n_kv for p,r in cells):
            raise ValueError("invalid sequence cell")
        ordered[s] = cells
    cells = ordered[sid]
    if (pos,row) not in cells:
        raise ValueError("query cell absent")
    visible = cells[:cells.index((pos,row))+1]
    n_full, tail = divmod(len(visible),block)
    ranked = []
    for i in range(n_full):
        score = scores.get((sid,i))
        if score is None or not isfinite(score) or score < 0:
            raise ValueError("missing/invalid visible block score")
        ranked.append((score,i))
    chosen = sorted(ranked,key=lambda pair:(-pair[0],pair[1]))[:budget//block]
    rows = {r for _,i in chosen for _,r in visible[i*block:(i+1)*block]}
    if tail:
        rows.update(r for _,r in visible[-tail:])
    return sorted(rows), [0 if i in rows else float("-inf") for i in range(n_kv)]

