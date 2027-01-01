"""Independent CPU-only cache dispatch/custody oracle; deliberately not llama.cpp's CRF policy.

All payloads are tiny little-endian dense FP32 fixture weights. The cache models one
stage/layout group, with global slots shared by its layers. No GPU or GGUF access.
"""
from dataclasses import dataclass
from hashlib import sha256
import math
import struct
from types import MappingProxyType

N_EXPERT, TOP_K = 256, 8


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(payload):
    return sha256(payload).hexdigest()


def valid_digest(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


@dataclass(frozen=True)
class Identity:
    checkpoint: str
    ple: str
    layout: str
    width: int
    hidden: int

    def __post_init__(self):
        need(all(valid_digest(s) for s in (self.checkpoint, self.ple, self.layout)),
             "unbound checkpoint/PLE/layout")
        need(type(self.width) is int and 1 <= self.width <= 64 and
             type(self.hidden) is int and 1 <= self.hidden <= 64, "fixture dimensions")

    @property
    def payload_bytes(self):
        return 3 * self.width * self.hidden * 4


@dataclass(frozen=True)
class Token:
    hidden: tuple
    ids: tuple
    weights: tuple


@dataclass(frozen=True)
class Entry:
    key: tuple
    raw: bytes
    last_use: int


def _vector(x, n):
    need(isinstance(x, tuple) and len(x) == n and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        for v in x), "vector shape/value")


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def _expert(identity, raw, x):
    """Perform gate/up/SwiGLU/down from actual serialized payload."""
    need(type(raw) is bytes and len(raw) == identity.payload_bytes, "expert byte length")
    values = struct.unpack("<" + "f" * (len(raw) // 4), raw)
    need(all(math.isfinite(v) for v in values), "nonfinite payload")
    w, h = identity.width, identity.hidden
    n = w * h
    gate, up, down = values[:n], values[n:2*n], values[2*n:]
    g = [sum(a*b for a, b in zip(gate[j*w:(j+1)*w], x)) for j in range(h)]
    u = [sum(a*b for a, b in zip(up[j*w:(j+1)*w], x)) for j in range(h)]
    mid = tuple(g[j] * _sigmoid(g[j]) * u[j] for j in range(h))
    result = tuple(sum(a*b for a,b in zip(down[j*h:(j+1)*h], mid)) for j in range(w))
    _vector(result, w)
    return result


class ExpertCache:
    """Bounded fixture cache with transactional metadata/byte custody.

    read(key) must return exact immutable bytes matching the bound per-expert digest.
    The upload cap is *logical tensor bytes*, not a measured physical PCIe budget.
    No asynchronous work, slot pointers, or live-device commit is implemented.
    """

    def __init__(self, identity, layers, slots, expected, expected_shared):
        need(isinstance(identity, Identity), "model identity")
        need(isinstance(layers, tuple) and layers and len(set(layers)) == len(layers)
             and all(type(x) is int and 0 <= x < 40 for x in layers), "layer ownership")
        need(type(slots) is int and TOP_K <= slots <= 4096, "slot capacity")
        catalog = {(layer, e) for layer in layers for e in range(N_EXPERT)}
        need(set(expected) == catalog and all(valid_digest(x) for x in expected.values()),
             "incomplete/wrong expert digest inventory")
        need(set(expected_shared) == set(layers) and all(valid_digest(x) for x in expected_shared.values()),
             "incomplete shared+gate digest inventory")
        self._expected_shared = MappingProxyType(dict(expected_shared))
        self._identity = identity
        self._layers = frozenset(layers)
        self._expected = MappingProxyType(dict(expected))
        self._slots = tuple(None for _ in range(slots))
        self._clock = 0

    def snapshot(self):
        return self._clock, self._slots

    def dispatch(self, identity, layer, tokens, upload_limit_bytes, read, *,
                 shared_payload, shared_gate):
        need(identity == self._identity, "checkpoint/PLE/layout changed; rebuild cache")
        need(type(layer) is int and layer in self._layers, "layer not owned")
        need(type(upload_limit_bytes) is int and upload_limit_bytes >= 0, "upload limit")
        need(isinstance(tokens, tuple) and 1 <= len(tokens) <= 8, "decode microbatch")
        _vector(shared_gate, identity.width)
        gate_format = "<" + "f" * identity.width
        try:
            gate_raw = struct.pack(gate_format, *shared_gate)
        except (OverflowError, struct.error) as exc:
            raise ValueError("shared gate encoding") from exc
        need(type(shared_payload) is bytes and
             digest(shared_payload + gate_raw) == self._expected_shared[layer], "shared expert/gate identity")
        shared_gate = struct.unpack(gate_format, gate_raw)
        for token in tokens:
            need(isinstance(token, Token), "token type")
            _vector(token.hidden, identity.width)
            _vector(token.weights, TOP_K)
            need(isinstance(token.ids, tuple) and len(token.ids) == TOP_K
                 and all(type(i) is int and 0 <= i < N_EXPERT for i in token.ids)
                 and len(set(token.ids)) == TOP_K, "selected top8 IDs")
            need(all(w >= 0 for w in token.weights) and
                 math.isfinite(sum(token.weights)) and sum(token.weights) > 0, "route weights")

        # Every selected hit is protected before any eviction; reused IDs across
        # tokens map to one physical read/fill, not one per token/rank.
        keys = tuple(dict.fromkeys((layer, e) for t in tokens for e in t.ids))
        protected = set(keys)
        old = self._slots
        hot = {entry.key: i for i, entry in enumerate(old) if entry is not None}
        need(len(hot) == sum(e is not None for e in old), "duplicate resident key")
        hits = {k for k in keys if k in hot}
        misses = [k for k in keys if k not in hot]
        need(len(keys) <= len(old), "distinct routes exceed fixture slots")
        raw_miss = {}
        for k in misses:
            raw = read(k)
            need(type(raw) is bytes and len(raw) == identity.payload_bytes and
                 digest(raw) == self._expected[k], "missing/corrupt expert payload")
            raw_miss[k] = raw

        # This is deliberately simple LRU, not upstream CRF or zero-slot policy.
        # Work only on a candidate list until all reads & arithmetic succeed.
        tick = self._clock + 1
        candidate = list(old)
        for k in hits:
            content = old[hot[k]].raw
            need(digest(content) == self._expected[k], "stale/corrupt hit")
            candidate[hot[k]] = Entry(k, content, tick)
        fills, evictions, host = [], [], set()
        filled_bytes = 0
        for k in misses:
            if filled_bytes + identity.payload_bytes > upload_limit_bytes:
                host.add(k)
                continue
            free = next((i for i,e in enumerate(candidate) if e is None), None)
            victims = [(e.last_use, i) for i,e in enumerate(candidate)
                       if e is not None and e.key not in protected]
            if free is None and not victims:
                host.add(k)
                continue
            slot = free if free is not None else min(victims)[1]
            if candidate[slot] is not None:
                evictions.append(candidate[slot].key)
            candidate[slot] = Entry(k, raw_miss[k], tick)
            fills.append((k, slot))
            filled_bytes += identity.payload_bytes
        resident = {e.key: e.raw for e in candidate if e is not None}
        need(all(k in resident or k in host for k in keys), "incomplete dispatch")
        need(not (protected & set(evictions)), "evicted current selection")
        need(len(resident) == sum(e is not None for e in candidate), "duplicate candidate")

        outputs, ownership, host_tokens = [], [], 0
        for t in tokens:
            cpu = [0.0] * identity.width
            device = cpu.copy()
            path = []
            for e, weight in zip(t.ids, t.weights):
                key = (layer, e)
                on_host = key in host
                path.append("host" if on_host else "device-slot")
                raw = raw_miss[key] if on_host else resident[key]
                dst = cpu if on_host else device
                for i, value in enumerate(_expert(identity, raw, t.hidden)):
                    dst[i] += weight * value
            # Shared expert remains outside the routed cache; exactly once.
            s = _sigmoid(sum(a*b for a,b in zip(t.hidden, shared_gate)))
            shared = _expert(identity, shared_payload, t.hidden)
            y = tuple(cpu[i] + device[i] + s * shared[i] for i in range(identity.width))
            _vector(y, identity.width)
            outputs.append(y)
            ownership.append(tuple(path))
            host_tokens += int("host" in path)

        # A failed read, hash, decode or vector leaves committed state unchanged.
        # A real uploader cannot promise rollback once a slot has been overwritten:
        # it needs explicit completion, generation and invalidation receipts.
        self._slots = tuple(candidate)
        self._clock = tick
        return {"outputs": tuple(outputs), "ownership": tuple(ownership),
                "unique_hits": len(hits), "unique_misses": len(misses),
                "fills": tuple(fills), "evictions": tuple(evictions),
                "host_keys": tuple(k for k in keys if k in host),
                "weight_upload_bytes": filled_bytes,
                "fixture_backing_read_bytes": len(raw_miss) * identity.payload_bytes,
                "host_input_bytes": host_tokens * identity.width * 4,
                "host_partial_bytes": host_tokens * identity.width * 4,
                "shared_evaluations": len(tokens),
                "ple_upload_bytes": 0,  # PLE is bound, never part of this routed dispatch.
                "wire_bytes": None}
