"""One read then one optional write per head and time, arbitrary integer addresses.

Sort by address once, preserving temporal order. No predecessor or future
labels cross a group boundary. The portable path uses a parallel affine scan.
The GPU path scans disjoint runs with FP32 register state and reverse adjoints.
"""
from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


@dataclass
class Schedule:
    # Negative code -1-id means a run starts here. Low bit of id = write.
    events: torch.Tensor
    shape: tuple
    path: str = "unused"


def schedule(read, write):
    """Each tensor is [batch,time,head]. Addresses are local to batch/head."""
    if read.ndim != 3 or read.shape != write.shape or read.dtype not in (torch.int32, torch.int64):
        raise ValueError("matching integral B,T,H expected")
    if write.dtype != read.dtype or write.device != read.device:
        raise ValueError("address tensors must share dtype and device")
    B, T, H = read.shape
    if not B*T*H:
        raise ValueError("empty streams are not represented by a schedule")
    # Flatten only after isolating independent streams. No padded time limit.
    address = torch.stack((read, write), dim=-1).permute(0,2,1,3).reshape(B,H,2*T)
    sorted_a, order = address.sort(stable=True, dim=-1)
    ids = torch.arange(address.numel(), device=address.device,
                       dtype=torch.int32 if address.numel() <= 2**31-1 else torch.int64)
    ids = ids.view(B,T,H,2).transpose(1,2).reshape_as(address).gather(2,order)
    start = torch.ones_like(ids, dtype=torch.bool)
    start[...,1:] = sorted_a[...,1:] != sorted_a[...,:-1]
    return Schedule(torch.where(start,-1-ids,ids).reshape(-1), tuple(read.shape))


def portable(plan, val, gate):
    """Differentiable Hillis-Steele reference. A zero slope resets a run."""
    d = val.shape[-1]
    v, g = val.reshape(-1,d), gate.reshape(-1,1)
    code = plan.events.view(-1, 2*plan.shape[1])
    idx = torch.where(code < 0,-1-code,code).long()
    b = torch.stack((torch.zeros_like(v),g*v),dim=1).reshape(-1,d)[idx]
    a = torch.stack((torch.ones_like(g),1-g),dim=1).reshape(-1,1)[idx]
    a = a.masked_fill((code < 0).unsqueeze(-1),0)
    r = 1
    while r < a.shape[1]:
        b = torch.cat((b[:,:r],b[:,r:] + a[:,r:] * b[:,:-r]), dim=1)
        a = torch.cat((a[:,:r],a[:,r:] * a[:,:-r]), dim=1)
        r *= 2
    both = b.new_empty((idx.numel(),d))
    return both.index_copy_(0,idx.flatten(),b.reshape(-1,d))[::2].reshape_as(val)


if triton is not None:
    @triton.jit
    def _runs(E, V, G, OUT, PRE, DO, DV, DG, N, D: tl.constexpr, WIDTH: tl.constexpr,
              BACK: tl.constexpr, SAVE: tl.constexpr):
        i = tl.program_id(0).to(tl.int64)
        here = tl.load(E+i)
        if BACK:
            # Start with the end of a segment and travel in reverse.
            begin = tl.load(E+i+1, mask=i+1 < N, other=-1) < 0
        else:
            begin = here < 0
        if begin:
            lane = tl.arange(0, WIDTH)
            valid = lane < D
            state = tl.full((WIDTH,), 0., tl.float32)
            more = begin
            while more:
                item = tl.where(here < 0, -1-here, here).to(tl.int64)
                row = item // 2
                offset = row*D + lane
                if (item & 1) == 1:
                    g = tl.load(G+row).to(tl.float32)
                    value = tl.load(V+offset, mask=valid, other=0.).to(tl.float32)
                    if BACK:
                        prior = tl.load(PRE+offset, mask=valid, other=0.)
                        tl.store(DG+row, tl.sum(state*(value-prior), 0))
                        tl.store(DV+offset, state*g, mask=valid)
                        state = (1.-g)*state
                    else:
                        if SAVE:
                            tl.store(PRE+offset, state, mask=valid)
                        state = (1.-g)*state + g*value
                else:
                    if BACK:
                        state += tl.load(DO+offset, mask=valid, other=0.).to(tl.float32)
                    else:
                        tl.store(OUT+offset, state, mask=valid)
                if BACK:
                    more = here >= 0
                    i -= 1
                    here = tl.load(E+i, mask=more, other=-1)
                else:
                    i += 1
                    here = tl.load(E+i, mask=i<N, other=-1)
                    more = here >= 0


class _RunFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, events, value, gate, width, warps, save):
        out = torch.empty_like(value)
        pre = torch.empty_like(value, dtype=torch.float32) if save else out
        _runs[(events.numel(),)](events, value, gate, out, pre, out, out, out, events.numel(),
                                 value.shape[-1], width, False, save, num_warps=warps)
        if save:
            ctx.save_for_backward(events, value, gate, pre)
            ctx.launch = (width, warps)
        return out

    @staticmethod
    def backward(ctx, upstream):
        e,v,g,p = ctx.saved_tensors
        width,warps = ctx.launch
        dv, dg = torch.empty_like(v), torch.empty_like(g)
        _runs[(e.numel(),)](e,v,g,dv,p,upstream.contiguous(),dv,dg,e.numel(),
                            v.shape[-1],width,True,True,num_warps=warps)
        return None,dv,dg,None,None,None


def scan(plan, value, gate):
    """Unchanged control law on CPU or GPU. Floating reductions may reassociate."""
    if tuple(value.shape[:-1]) != plan.shape or tuple(gate.shape) != plan.shape:
        raise ValueError("shape inconsistent with schedule")
    if value.device != gate.device or value.device != plan.events.device:
        raise ValueError("events and state must be colocated")
    d = value.shape[-1]
    if d < 1:
        raise ValueError("empty value")
    if (triton is not None and value.is_cuda and torch.version.cuda and
            value.dtype == gate.dtype == torch.float32):
        props = torch.cuda.get_device_properties(value.device)
        block = triton.next_power_of_2(d)
        # One value component per participating lane. No cross-block
        # reductions. Oversized heads retain the general scan.
        if block <= getattr(props, 'max_threads_per_block', props.warp_size) and plan.events.numel() <= 2**31-1:
            warps = max(1, block // props.warp_size)
            plan.path = f"register:{warps}x{props.warp_size}"
            save = torch.is_grad_enabled() and (value.requires_grad or gate.requires_grad)
            with torch.cuda.device(value.device):
                return _RunFunction.apply(plan.events,value.contiguous(),gate.contiguous(),
                                          block,warps,save)
    plan.path = "parallel-affine"
    return portable(plan,value,gate)
