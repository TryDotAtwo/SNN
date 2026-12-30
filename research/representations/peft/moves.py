"""Direct finite-action fitting for a frozen linear decoder (PyTorch).

Rows are output tokens. A shared pair of input coordinates has one scale.
The model is stored in actual 4/8-bit integer codes. No dense training delta,
dense gradient or new optimizer state is retained.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import torch
import torch.nn.functional as F


def usable(device):
    if device.type == "cuda":
        # Free plus allocator-owned reusable blocks. Rounding, fragmentation and
        # non-Torch allocations can still trigger the bisection fallback.
        return torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    import psutil
    return psutil.virtual_memory().available


def slices(n, tile):
    for i in range(0,n,tile):
        yield slice(i, min(n,i+tile))


def packed(q, bits):
    if bits == 8:
        return q.to(torch.int8)
    if bits != 4:
        raise ValueError("the current integer backend implements 4 or 8 bits")
    if q.size(1) % 2:
        q = F.pad(q,(0,1))
    v = (q.to(torch.int16)+8).to(torch.uint8)
    return v[:,::2] | (v[:,1::2] << 4)


def unpacked(a, d, bits):
    if bits == 8:
        return a.to(torch.int16)
    return torch.stack((a&15,a>>4),-1).flatten(1)[:,:d].to(torch.int16)-8


@dataclass
class Grid:
    code: torch.Tensor
    step: torch.Tensor
    bits: int
    dtype: torch.dtype

    @property
    def device(self):
        return self.code.device

    @property
    def shape(self):
        return len(self.code), len(self.step)

    @property
    def nbytes(self):
        return self.code.nbytes + self.step.nbytes

    def words(self, rows):
        return unpacked(self.code[rows],len(self.step),self.bits)

    def weight(self, rows):
        return (self.words(rows)*self.step).to(self.dtype)

    @classmethod
    @torch.no_grad()
    def from_weight(cls, w, bits, device, center=True):
        """Stream the checkpoint. Intermediate memory is at most one output tile."""
        if bits not in (4,8):
            raise ValueError(bits)
        m,d = w.shape
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        # Streaming reduction over the source, on whichever device owns it.
        lo, hi = torch.aminmax(w,dim=0)
        origin = w.mean(0,dtype=torch.float32) if center else torch.zeros_like(lo,dtype=torch.float32)
        r = torch.maximum(origin-lo,hi-origin)
        origin = origin.to(device)
        if d%2:
            r = F.pad(r,(0,1))
        step = r.view(-1,2).amax(1).repeat_interleave(2)[:d].to(device)/(2**(bits-1)-1)
        denom = torch.where(step==0,1.,step)
        code = torch.empty((m,(d*bits+7)//8),device=device,dtype=torch.int8 if bits==8 else torch.uint8)
        # Equalizing vocabulary and feature block widths bounds scratch by O(d^2).
        for sl in slices(m, d):
            q = ((w[sl].to(device,torch.float32)-origin)/denom).round_()
            code[sl] = packed(q,bits)
        return cls(code,step,bits,dtype)


@dataclass
class Cache:
    x: torch.Tensor
    y: torch.Tensor
    doc: torch.Tensor
    def __len__(self):
        return len(self.y)

    @classmethod
    def load(cls, root, split, device):
        z = torch.load(root/(split+".pt"),map_location="cpu",weights_only=True,mmap=True)
        return cls(z["x"].to(device,torch.float16 if device.type=="cuda" else torch.float32),
                   z["y"].to(device),z["doc"])


@dataclass
class Layout:
    outputs: int
    tokens: int
    available: int
    dtype: str

    @classmethod
    def choose(cls, grid, n, groups=1, workspace=None):
        m,d = grid.shape
        space = usable(grid.device)
        if workspace is not None:
            space = min(space,workspace)
        # One FP32 score per family plus the reduction workspace, integer
        # words, temporary scores, and weight conversion live on a column tile.
        # Logits, differences, exponentials and a scan live on a token tile.
        # Restrict scratch to the size of the live data if memory is abundant.
        # This also bounds work for a streaming path on small jobs.
        reserve = m * (groups*5+8) * 4 + n*8
        free = min(space-reserve, grid.nbytes+n*d*grid.step.element_size()+reserve)
        col = 4*d*(groups+5)
        row = 4*d*6
        pair = 4*6
        if free < col+row+pair:
            raise MemoryError("one output tile cannot fit under the workspace cap")
        # Minimize estimated repeated operand bytes, a/v + b/t, under
        # col*v + row*t + pair*v*t <= free. Here the streamed operands are
        # the group responses and the packed base.
        a = groups*d*4
        b = d*grid.bits/8
        ratio = math.sqrt(a / (b*(col*row+pair*free)))
        v = min(m,max(1,int(free*ratio/(1+col*ratio))))
        v = min(v,(free-row)//(col+pair))
        t = min(n,max(1,(free-col*v)//(row+pair*v)))
        if t == n:
            v = min(m,(free-row*t)//(col+pair*t))
        return cls(int(v),int(t),int(space),str(grid.dtype))


def split_retry(fn, layout):
    """Capacity failures defer a layout. Never skip a sample or a candidate."""
    while True:
        oom = False
        try:
            return fn(layout)
        except torch.cuda.OutOfMemoryError:
            if layout.tokens==layout.outputs==1:
                raise
            oom = True
        if oom:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            if layout.tokens >= layout.outputs:
                layout.tokens = max(1,layout.tokens//2)
            else:
                layout.outputs = max(1,layout.outputs//2)


@torch.no_grad()
def partition(g, c, layout, bias=None):
    """Streaming log normalizer and true-token logit."""
    lz = torch.full((len(c),),-torch.inf,device=g.device)
    real = torch.zeros_like(lz)
    for cols in slices(g.shape[0],layout.outputs):
        w = g.weight(cols)
        for rows in slices(len(c),layout.tokens):
            z = F.linear(c.x[rows],w).float()
            if bias is not None:
                z += bias[cols]
            lz[rows] = torch.logaddexp(lz[rows],torch.logsumexp(z,1))
            y = c.y[rows]-cols.start
            real[rows] += torch.where((y>=0)&(y<len(w)),
                    z.gather(1,y.clamp(0,len(w)-1)[:,None]).flatten(),0.)
    return lz,real

# One pair has columns (1,1),(1,-1); the final unpaired channel is a singleton.
# The finest signed shift is a kernel move, a double shift stays on the
# second lattice. The negative single uses -2+1 on the same coordinate.
# In the diagnostic dictionary a direct editor is allowed exactly the same moves.
FAMILIES = ("axis+", "axis-", "second+", "second-", "null", "joint-", "joint+")
STEP = (1,-1,2,-2,1,-1,3)


def pair_sum(x):
    d = x.size(-1)
    if d%2:
        x = F.pad(x,(0,1))
    return torch.stack((x[...,::2]+x[...,1::2],x[...,::2]-x[...,1::2]),-1).flatten(-2)[...,:d]


def legal(words, kind, bits):
    """Check exact final range. Never clamp to make an alternative fit."""
    delta = STEP[kind]
    lo, hi = -(1<<(bits-1)), (1<<(bits-1))-1
    if kind<2:
        return (words+delta>=lo)&(words+delta<=hi)
    d = words.size(1)
    if d%2:
        words = F.pad(words,(0,1))
    a,b = words[:,::2]+delta, words[:,1::2]
    left = (a>=lo)&(a<=hi)
    ok = torch.stack((left&(b+delta>=lo)&(b+delta<=hi),
                      left&(b-delta>=lo)&(b-delta<=hi)),-1)
    return ok.flatten(1)[:,:d]


def alter(words, indices, kinds):
    """Apply a selected action to each row. -1 means no action."""
    row = torch.arange(len(words),device=words.device)
    delta = torch.as_tensor(STEP,device=words.device,dtype=words.dtype)[kinds.clamp_min(0)]
    delta = torch.where(kinds>=0,delta,0)
    pair = kinds>=2
    first = torch.where(pair,indices-indices%2,indices)
    second = first+1
    words[row,first] += delta
    extra = torch.where(pair&(second<words.size(1)),delta*(1-2*(indices%2)),0)
    words[row,second.clamp_max(words.size(1)-1)] += extra.to(words.dtype)
    return words


@dataclass
class Plan:
    kind: torch.Tensor
    index: torch.Tensor
    bias: torch.Tensor
    gain: torch.Tensor

    def subset(self,keep):
        return Plan(torch.where(keep,self.kind,-1),self.index,
                    torch.where(keep,self.bias,0.),torch.where(keep,self.gain,0.))

    def merge_(self, grid, layout):
        for sl in slices(len(self.kind),layout.outputs):
            q = alter(grid.words(sl),self.index[sl],self.kind[sl])
            grid.code[sl] = packed(q,grid.bits)


@dataclass
class Statistics:
    exposure: torch.Tensor
    count: torch.Tensor
    raw: torch.Tensor
    conditional: torch.Tensor
    raw_index: torch.Tensor
    cond_index: torch.Tensor
    log_ratio: torch.Tensor
    groups: tuple

    def intercept(self):
        e,n = self.exposure.double(),self.count.double()
        delta = ((n-e).square()-n).sum()
        if delta<=0:
            return torch.zeros_like(self.exposure)
        a = e.square().sum()/delta
        return (torch.log(n+a)-torch.log(e+a)).float()

    def plan(self, families, bias):
        e,n = self.exposure,self.count
        beta = self.intercept() if bias else torch.zeros_like(e)
        base = (n*beta-e*torch.expm1(beta)).float()
        if not families:
            return Plan(torch.full_like(n,-1,dtype=torch.long),torch.zeros_like(n,dtype=torch.long),beta,base)
        pos = torch.tensor([self.groups.index(k) for k in families],device=e.device)
        scores = self.conditional if bias else self.raw
        val,best = scores[pos].max(0)
        g = pos[best]
        j = torch.arange(len(e),device=e.device)
        active = (val>0)&((n>0) if bias else True)
        kind = torch.as_tensor(self.groups,device=e.device)[g]
        idx = (self.cond_index if bias else self.raw_index)[g,j]
        shift = self.log_ratio[g,j] if bias else torch.zeros_like(e)
        return Plan(torch.where(active,kind,-1),idx,
                    beta-torch.where(active,shift,0.),base+torch.where(active,val,0.))

@torch.no_grad()
def accumulate(g,c,layout,lz,groups):
    m,d = g.shape
    device = g.device
    n = torch.bincount(c.y,minlength=m).float()
    e = torch.zeros_like(n,dtype=torch.float64)
    def field(dtype=torch.float32):
        return torch.empty((len(groups),m),device=device,dtype=dtype)
    raw,shape,ratio = field(),field(),field()
    ir,ic = field(torch.long),field(torch.long)
    for sl in slices(m,layout.outputs):
        w,words = g.weight(sl),g.words(sl)
        # a[j,k] = sum p_ij expm1(u_ik). gold is the analogous
        # hard-label sufficient statistic for the axis responses.
        a = torch.zeros((len(groups),len(w),d),device=device)
        gold = torch.zeros((len(w),d),device=device)
        shift = torch.full((len(w),),-torch.inf,device=device)
        scaled = torch.zeros_like(shift)
        for rows in slices(len(c),layout.tokens):
            x = c.x[rows]
            p = F.linear(x,w).float().sub_(lz[rows,None])
            nxt = torch.maximum(shift,p.amax(0))
            rescale = (shift-nxt).exp()
            a.mul_(rescale[None,:,None])
            scaled.mul_(rescale)
            shift = nxt
            p.sub_(shift[None,:]).exp_()
            scaled += p.sum(0)
            axis = x.float()*g.step
            pair = pair_sum(axis)
            idx = c.y[rows]-sl.start
            gold.index_add_(0,idx.clamp(0,len(w)-1),axis*((idx>=0)&(idx<len(w)))[:,None])
            for i,kind in enumerate(groups):
                response = axis if kind<2 else pair
                a[i].addmm_(p.T,(response*STEP[kind]).expm1_())
        local = scaled[:,None]
        e[sl] = scaled.double()*shift.double().exp()
        total = n[sl,None]
        for i,kind in enumerate(groups):
            valid = legal(words,kind,g.bits)
            truth = (gold if kind<2 else pair_sum(gold))*STEP[kind]
            gain = (truth-a[i]*shift.exp()[:,None]).masked_fill_(~valid,-torch.inf)
            raw[i,sl],ir[i,sl] = gain.max(1)
            # A finite zero action is implicit. Unsupported numerical events
            # are never interpreted as improvements.
            logz = torch.log1p(a[i]/local)
            valid = valid & torch.isfinite(logz)
            merit = (truth-total*logz).masked_fill_(~valid,-torch.inf)
            best,ix = merit.max(1)
            shape[i,sl],ic[i,sl] = best,ix
            ratio[i,sl] = logz.gather(1,ix[:,None]).flatten()
        del a,w,words,gold
    if not torch.isfinite(e).all() or ((e<=0)&(n>0)).any() or torch.isnan(raw).any() or torch.isposinf(raw).any():
        raise ArithmeticError("unresolved softmax exposure or overflow; use a higher-precision path")
    return Statistics(e,n,raw,shape,ir,ic,ratio,tuple(groups))


@torch.no_grad()
def fit(g,train,groups=None,workspace=None):
    """Choose tiles, train exact finite actions. No rank or mixture input."""
    groups = tuple(range(len(STEP))) if groups is None else tuple(groups)
    layout = Layout.choose(g,len(train),len(groups),workspace)
    lz,true = split_retry(lambda plan: partition(g,train,plan),layout)
    stats = split_retry(lambda plan: accumulate(g,train,plan,lz,groups),layout)
    return stats,layout,(lz-true).double().mean().item()


def response(x,g,plan,cols):
    """Actual effects for the selected edits, independent of document length."""
    ix,kind = plan.index[cols],plan.kind[cols]
    mul = torch.as_tensor(STEP,device=x.device)[kind.clamp_min(0)]
    mul = torch.where(kind>=0,mul,0)
    pair = kind>=2
    left = torch.where(pair,ix-ix%2,ix)
    right = left+1
    extra = torch.where(pair&(right<x.shape[1]),mul*(1-2*(ix%2)),0)
    right = right.clamp_max(x.shape[1]-1)
    return (x[:,left].float()*(g.step[left]*mul)+
            x[:,right].float()*(g.step[right]*extra)+plan.bias[cols])


@torch.no_grad()
def frontier(g,valid,layout,lz,plan,max_slots=None):
    """Select a prefix on validation in O(tokens * vocabulary), not V rescans.

    For each example sum the exact changes of the partition, in descending
    training credit order. Entries outside the legal budget are not evaluated.
    """
    m,d = g.shape
    k = int((plan.gain>0).sum())
    if max_slots is not None:
        if max_slots<0:
            raise ValueError("negative slot cap")
        k = min(k,max_slots)
    order = torch.argsort(plan.gain,descending=True,stable=True)[:k]
    delta = torch.zeros(k+1,device=g.device,dtype=torch.float64)
    carry = torch.zeros(len(valid),device=g.device,dtype=torch.float64)
    for colblock in slices(k,layout.outputs):
        cols = order[colblock]
        w = g.weight(cols)
        sums = delta[colblock.start+1:colblock.stop+1]
        for rows in slices(len(valid),layout.tokens):
            x = valid.x[rows]
            p = F.linear(x,w).float().sub_(lz[rows,None]).exp_()
            u = response(x,g,plan,cols)
            y = valid.y[rows,None]
            # Sum the linear target term across examples before scanning.
            credit = (u*(y==cols)).sum(0,dtype=torch.float64)
            z = (p*u.expm1_()).cumsum(1,dtype=torch.float64)
            z.add_(carry[rows,None])
            carry[rows] = z[:,-1]
            sums += z.log1p_().sum(0)
            # Prefix linear term is aggregated across output tiles below.
            if rows.start==0:
                total = credit
            else:
                total += credit
        if colblock.start==0:
            gold_before = 0.
        acc = total.cumsum(0)+gold_before
        sums -= acc
        gold_before = acc[-1]
    if not torch.isfinite(delta).all():
        raise ArithmeticError("invalid validation prefix")
    chosen = int(delta.argmin())
    keep = torch.zeros(m,device=g.device,dtype=torch.bool)
    keep[order[:chosen]] = True
    return plan.subset(keep), chosen, float(delta[chosen])/len(valid), k


@torch.no_grad()
def evaluate(g,c,layout,plan=None):
    if plan is None:
        z,y = partition(g,c,layout)
        return z-y
    # Form and decode only the affected final tile, exactly as at deployment.
    def run(plan_layout):
        z = torch.full((len(c),),-torch.inf,device=g.device)
        y = torch.zeros_like(z)
        for cols in slices(g.shape[0],plan_layout.outputs):
            q = alter(g.words(cols),plan.index[cols],plan.kind[cols])
            words = packed(q,g.bits)
            w = (unpacked(words,g.shape[1],g.bits)*g.step).to(g.dtype)
            for rows in slices(len(c),plan_layout.tokens):
                pred = F.linear(c.x[rows],w).float()+plan.bias[cols]
                z[rows] = torch.logaddexp(z[rows],pred.logsumexp(1))
                ids = c.y[rows]-cols.start
                y[rows] += torch.where((ids>=0)&(ids<len(w)),
                    pred.gather(1,ids.clamp(0,len(w)-1)[:,None]).flatten(),0.)
        return z-y
    return split_retry(run,layout)
