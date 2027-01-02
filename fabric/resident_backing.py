"""Offline reference lifecycle for immutable resident banks. No CUDA bindings.
A future trusted loader/transport must enforce this contract; never accepts raw GGML pointers.
"""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from threading import RLock
from collections import deque

def digest(b): return sha256(b).hexdigest()

@dataclass(frozen=True)
class BankKey:
    model_sha: str
    tensor: str
    version: int
    quant: str
    experts: int
    expert_bytes: int
    activation_bytes: int
    output_values: int
    weight_sha: str
    output_type: str = 'F32'

@dataclass(frozen=True)
class DeviceKey:
    pci: str
    context_generation: int
    module_sha: str

@dataclass(frozen=True)
class Ticket:
    serial: int
    generation: int
    key: BankKey
    device: DeviceKey
    routes: tuple
    activation: bytes

def valid_sha(s):
    return type(s) is str and len(s)==64 and all(c in "0123456789abcdef" for c in s)

class Residency:
    """One-bank CPU oracle reference. Trusted code, not a hostile Python sandbox.
    Transport must exclusively own allocation, synchronously copy admission bytes,
    and return success only upon actual completed transfer. Device identity is an
    explicit context generation, not an address or path. No adapter => fail closed.
    """
    def __init__(self, capacity):
        if type(capacity) is not int or capacity<=0: raise ValueError("capacity")
        self.capacity=capacity
        self.lock=RLock()
        self.generation=self.serial=0
        self.key=self.device=self.backing=self.pending=None
        self.ledger=deque(maxlen=1024)
        self._drop=None

    def _record(self,event,**kw):
        self.ledger.append(dict(event=event,generation=self.generation,**kw))

    def invalidate(self,reason):
        with self.lock:
            drop=self._drop
            self.generation+=1
            self.key=self.device=self.backing=self.pending=self._drop=None
            self._record("invalidate",reason=reason)
            if drop:
                try: drop()
                except Exception: self._record("drop_failed",reason=reason)

    def admit(self,key,device,backing,transport=None):
        # Loader cannot prove a live bytearray/read-only memoryview immutable;
        # even a readonly view can alias a mutable allocation. Retire old lease.
        with self.lock:
            self.invalidate("new admission")
            good=(isinstance(key,BankKey) and isinstance(device,DeviceKey)
                  and valid_sha(key.model_sha) and valid_sha(key.weight_sha)
                  and valid_sha(device.module_sha) and type(key.version) is int and key.version>0
                  and type(device.context_generation) is int and device.context_generation>0
                  and key.output_type in ('F32','BF16')
                  and bool(key.tensor) and bool(key.quant) and bool(device.pci)
                  and all(type(v) is int and v>0 for v in (key.experts,key.expert_bytes,key.activation_bytes,key.output_values))
                  and type(backing) is bytes and len(backing)==key.experts*key.expert_bytes
                  and len(backing)+8*(key.activation_bytes+4+key.output_values*4)<=self.capacity and digest(backing)==key.weight_sha
                  and transport is not None)
            if not good:
                self._record("fallback",reason="unproven immutable identity/extent/capacity/transport")
                return False
            # Device upload acknowledgement must be tied to the same explicit
            # allocation context, content digest and exact extent. Adapter is trusted.
            try:
                self._drop=transport.drop
                epoch=self.generation
                ack=transport.upload(device,backing)
                if self.generation!=epoch: raise ValueError('reentrant admission')
                expected=(device,key.weight_sha,len(backing))
                if ack!=expected: raise ValueError("upload receipt")
            except Exception:
                self.invalidate("failed upload")
                self._record("fallback",reason="failed upload")
                return False
            self.key,self.device,self.backing=key,device,backing
            self._record("admit",weight_bytes=len(backing),digest=key.weight_sha)
            return True

    def begin(self,key,device,backing,routes,activation):
        with self.lock:
            # The caller MUST use the same immutable object held by this lease
            # for its authoritative CPU operator, not an external live tensor.
            # Equality of raw addresses, digest strings or read-only views is not enough.
            if (self.backing is None or key!=self.key or device!=self.device
                or backing is not self.backing or type(backing) is not bytes):
                self.invalidate("identity/backing/epoch changed")
                self._record("fallback",reason="unproven live source")
                return None
            if self.pending is not None:
                self.invalidate("overlapping dispatch")
                self._record("fallback",reason="overlapping dispatch")
                return None
            if (type(routes) is not tuple or not 1<=len(routes)<=8
                or any(type(r) is not int or not 0<=r<key.experts for r in routes)
                or len(set(routes))!=len(routes) or type(activation) is not bytes
                or len(activation)!=len(routes)*key.activation_bytes):
                self._record("fallback",reason="invalid routes/activation")
                return None
            self.serial+=1
            t=Ticket(self.serial,self.generation,key,device,routes,activation)
            self.pending=t
            self._record("begin",selected_bytes_validated=0,weight_upload_bytes=0,
                         activation_bytes=len(activation)+4*len(routes),output_bytes=4*len(routes)*key.output_values)
            return t

    def finish(self,ticket,values,oracle,bf16_crop=None):
        # The independent oracle consumes the same sealed source, routes and
        # activation; no acceptance or output until all values checked.
        with self.lock:
            if ticket is not self.pending or ticket is None:
                self.invalidate("stale/mismatched completion")
                self._record("fallback",reason="stale completion")
                return None
            try:
                if ticket.key.output_type=='BF16' and bf16_crop is None: raise ValueError('missing BF16 crop')
                refs=tuple(oracle(self.backing,ticket.routes,ticket.activation))
                got=tuple(values)
                expected=len(ticket.routes)*ticket.key.output_values
                if len(refs)!=expected or len(got)!=expected: raise ValueError("oracle extent")
                for x,y in zip(refs,got):
                    if not (isfinite(x) and isfinite(y) and abs(x-y)<=1e-3+1e-4*abs(x)):
                        raise ValueError("oracle mismatch")
                    if bf16_crop is not None and bf16_crop(x)!=bf16_crop(y): raise ValueError("crop mismatch")
            except Exception:
                self.invalidate("oracle failure")
                self._record("fallback",reason="oracle failure")
                return None
            if self.pending is not ticket or self.generation!=ticket.generation:
                self.invalidate("reentrant identity change")
                self._record("fallback",reason="reentrant identity change")
                return None
            self.pending=None
            self._record("accept",oracle_values=expected)
            return got

    def fail(self,ticket):
        with self.lock:
            self.invalidate("transport failure or stale ticket")
            self._record("fallback",reason="transport failure")
