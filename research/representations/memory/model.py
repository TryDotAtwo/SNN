"""Decoder-only next-token model and equal-parameter mixer controls.

All models use the same causal local branch, pre-norm, read gate, and
vocabulary. No question id, parser, supporting fact, span, or target is
available to the memory. See architecture.md for timing and state semantics.
"""
from dataclasses import dataclass
from math import log, sqrt

import torch
from torch import nn
import torch.nn.functional as F

from events import schedule, scan


@dataclass(frozen=True)
class Shape:
    vocab: int
    width: int
    heads: int
    layers: int
    kernel: int

    def __post_init__(self):
        if min(vars(self).values()) < 1 or self.width % self.heads:
            raise ValueError("positive dimensions and integral head width required")


def index_plan(tokens, heads):
    B,T = tokens.shape
    device = tokens.device
    delta = torch.arange(1,heads+1, device=device)
    t = torch.arange(T, device=device)[:,None] - delta
    source = t.clamp_min(0)
    read = tokens[:,:,None].expand(-1,-1,heads)
    write = tokens[:,source]
    # At event (t,h), gather from (t-delay_h,h) in the same sample.
    gather = (source*heads+torch.arange(heads,device=device)).flatten()
    return schedule(read,write),gather,(t>=0).unsqueeze(0)


def rotary(x, pos, rates):
    # x[B,H,T,D], including single-step decode. Odd tail is left untouched.
    d2 = 2*rates.numel()
    a = pos[:,None]*rates
    c,s = a.cos(),a.sin()
    u,v = x[...,:d2:2],x[...,1:d2:2]
    rot = torch.stack((u*c-v*s,u*s+v*c),-1).flatten(-2)
    return torch.cat((rot,x[...,d2:]),dim=-1) if d2 < x.shape[-1] else rot


def linear_chunks(q,k,v):
    # q,k,v[B,H,T,D], ELU+1 feature map. Append a 1 for normalization.
    B,H,T,d = q.shape
    state = q.new_zeros(B,H,d,d+1)
    outputs = []
    for lo in range(0,T,d):
        sl = slice(lo,lo+d)
        a,b,c = q[:,:,sl],k[:,:,sl],F.pad(v[:,:,sl], (0,1),value=1.)
        read = a @ state + (a @ b.transpose(-1,-2)).tril() @ c
        outputs.append(read[...,:-1]/read[...,-1:].clamp_min(torch.finfo(q.dtype).tiny))
        state = state + b.transpose(-1,-2) @ c
    return torch.cat(outputs,2)


def delta_chunks(q,k,v,log_keep,beta):
    """Gated delta rule, exact triangular form over reals. FP32 state.

    A chunk's new innovations Y solve (I + strictly_lower(G))Y =
    beta * (V - exp(cum_log_keep) K S_in). Chunk width d balances
    pairwise and state contractions. O(T*d^2) rather than storing all S_t.
    """
    B,H,T,d = q.shape
    pad = (-T)%d
    def blocks(x):
        return F.pad(x,(0,0,0,pad)).reshape(B,H,-1,d,x.shape[-1])
    q,k,v = blocks(q),blocks(k),blocks(v)
    b = blocks(beta.unsqueeze(-1))
    z = blocks(log_keep.unsqueeze(-1)).cumsum(-2)
    # Mask *before* exp so an unused upper triangle cannot overflow.
    decay = (z-z.transpose(-1,-2)).tril().exp().tril()
    left = ((b*k @ k.transpose(-1,-2))*decay).tril(-1)
    rhs = torch.cat((b*v,b*z.exp()*k),dim=-1)
    solved = torch.linalg.solve_triangular(left,rhs,upper=False,unitriangular=True)
    direct,old = solved.split(d,-1)
    scores = (q @ k.transpose(-1,-2))*decay
    incoming = q*z.exp()
    carry = k*(z[...,-1:,:]-z).exp()
    final = z[...,-1:,:].exp()
    state = q.new_zeros(B,H,d,d)
    out = []
    for j in range(q.shape[2]):
        new = direct[:,:,j] - old[:,:,j] @ state
        out.append(incoming[:,:,j] @ state + scores[:,:,j] @ new)
        state = final[:,:,j]*state + carry[:,:,j].transpose(-1,-2) @ new
    return torch.cat(out,dim=2)[:,:,:T]


class Mixer(nn.Module):
    def __init__(self, s, kind):
        super().__init__()
        self.s,self.kind = s,kind
        D,H = s.width,s.heads
        self.d = d = D//H
        self.accelerated = None
        if kind == "gru":
            self.body = nn.GRU(D,D,batch_first=True)
            return
        if kind not in ("link","last","full","linear","gdn"):
            raise ValueError(f"unknown mixer {kind}")
        self.qkv = nn.Linear(D,D if kind=="last" else 3*D,bias=False)
        if kind == "full":
            # Conventional RoPE frequency base from RoFormer.
            self.register_buffer("rates",10000.**(-torch.arange(d//2)*2./d))
        if kind == "gdn":
            self.ab = nn.Linear(D,2*H,bias=False)
            # FLA GatedDeltaNet rate parametrization and initial range.
            dt = torch.empty(H).uniform_(log(.001),log(.1)).exp()
            self.time_bias = nn.Parameter(torch.log(torch.expm1(dt)))
            self.log_rate = nn.Parameter(torch.empty(H).uniform_(0,16).log())
            if torch.cuda.is_available():
                try:
                    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
                    self.accelerated = chunk_gated_delta_rule
                except ImportError:
                    pass
        self.out = nn.Linear(D,D,bias=False)
        self.gate = nn.Linear(D,D,bias=False)

    def projections(self,x):
        B,T,D = x.shape
        H = self.s.heads
        vec = self.qkv(x).float()
        if self.kind == "last":
            return None,None,vec.view(B,T,H,-1)
        return vec.view(B,T,3,H,-1).unbind(2)

    def gdn(self,x,q,k,v):
        q = F.normalize(F.silu(q),dim=-1)
        k = F.normalize(F.silu(k),dim=-1)
        a, b = self.ab(x).float().chunk(2,-1)
        alpha = -self.log_rate.exp()*F.softplus(a+self.time_bias)
        return q,k,F.silu(v),alpha,b.sigmoid()

    def mixout(self,x,y):
        v = F.rms_norm(y,(self.d,)).flatten(2)
        return self.out(F.silu(self.gate(x))*v.to(x.dtype))

    def forward(self,x,plan=None):
        B,T,D = x.shape
        if self.kind == "gru":
            return self.body(x)[0]
        q,k,v = self.projections(x)
        if self.kind in ("link","last"):
            events,src,valid = plan
            if self.kind == "last":
                g = valid.expand(B,-1,-1).float()
            else:
                delayed = k.flatten(1,2).index_select(1,src).reshape_as(k)
                g = torch.sigmoid((q*delayed).sum(-1)/sqrt(self.d))*valid
            y = scan(events,v,g)
        elif self.kind == "full":
            t = torch.arange(T,device=x.device)
            q,k = (rotary(a.transpose(1,2),t,self.rates) for a in (q,k))
            y = F.scaled_dot_product_attention(q,k,v.transpose(1,2),is_causal=True).transpose(1,2)
        elif self.kind == "linear":
            y = linear_chunks((F.elu(q)+1).transpose(1,2),(F.elu(k)+1).transpose(1,2),
                              v.transpose(1,2)).transpose(1,2)
        else:
            q,k,v,a,b = self.gdn(x,q,k,v)
            if self.accelerated is not None and x.is_cuda and torch.is_autocast_enabled():
                low = torch.get_autocast_dtype('cuda')
                y,_ = self.accelerated(q.to(low),k.to(low),v.to(low),g=a,beta=b)
                y = y.float()
            else:
                y = delta_chunks(*(u.transpose(1,2) for u in (q,k,v,a,b))).transpose(1,2)
        return self.mixout(x,y)

    def fresh(self,B,max_tokens,device):
        H,d,V,D = self.s.heads,self.d,self.s.vocab,self.s.width
        def zeros(*shape):
            return torch.zeros(shape,device=device)
        if self.kind == "gru":
            return {"h":zeros(1,B,D)}
        if self.kind in ("link","last"):
            state = {"bank":zeros(B,H,V,d)}
            if self.kind == "link":
                # Delay j needs j key vectors, no hidden trace proportional to T.
                state["keys"] = zeros(B,H*(H+1)//2,d)
            return state
        if self.kind == "full":
            return {"k":zeros(B,H,max_tokens,d),"v":zeros(B,H,max_tokens,d)}
        return {"state":zeros(B,H,d,d+int(self.kind=="linear"))}

    def step(self,x,s,t,token,old_ids):
        B = x.shape[0]
        H,d = self.s.heads,self.d
        if self.kind == "gru":
            y,s["h"] = self.body(x.contiguous(),s["h"])
            return y
        q,k,v = self.projections(x)
        if self.kind in ("link","last"):
            bank = s["bank"]
            batch = torch.arange(B,device=x.device)[:,None]
            h = torch.arange(H,device=x.device)
            # Read before any writes. Advanced indexing materializes the old value.
            y = bank[batch,h,token[:,None]].unsqueeze(1)
            if self.kind=="link":
                slot = h*(h+1)//2 + (t % (h+1))
                delayed = s["keys"][:,slot]
                g = ((q[:,0]*delayed).sum(-1)/sqrt(d)).sigmoid()
                s["keys"][:,slot] = k[:,0]
            else:
                g = v.new_ones(B,H)
            active = (h<t)
            addr = old_ids[:,(t-h-1)%H]
            prior = bank[batch,h,addr]
            g = (g*active).unsqueeze(-1)
            bank[batch,h,addr] = (1-g)*prior+g*v[:,0]
        elif self.kind == "full":
            pos = torch.full((1,),t,device=x.device)
            q,k = (rotary(a.transpose(1,2),pos,self.rates) for a in (q,k))
            s["k"][:,:,t:t+1] = k
            s["v"][:,:,t:t+1] = v.transpose(1,2)
            y = F.scaled_dot_product_attention(q,s["k"][:,:,:t+1],s["v"][:,:,:t+1]).transpose(1,2)
        elif self.kind == "linear":
            q,k = F.elu(q[:,0])+1,F.elu(k[:,0])+1
            s["state"] += k.unsqueeze(-1)*F.pad(v[:,0],(0,1),value=1.).unsqueeze(-2)
            z = (q.unsqueeze(-2) @ s["state"]).transpose(1,2)
            y = z[...,:-1]/z[...,-1:].clamp_min(torch.finfo(q.dtype).tiny)
        else:
            q,k,v,a,b = self.gdn(x,q,k,v)
            q,k,v = q[:,0],k[:,0],v[:,0]
            m = s["state"]
            m *= a[:,0,:,None,None].exp()
            innovation = b[:,0,:,None]*(v-(m*k.unsqueeze(-1)).sum(-2))
            m += k.unsqueeze(-1)*innovation.unsqueeze(-2)
            y = ((m*q.unsqueeze(-1)).sum(-2)/sqrt(d)).unsqueeze(1)
        return self.mixout(x,y)


class Block(nn.Module):
    def __init__(self,s,kind):
        super().__init__()
        D = s.width
        self.local = nn.Conv1d(D,D,s.kernel,padding=s.kernel-1,groups=D,bias=False)
        self.mix = Mixer(s,kind)
        # Conventional four dense projections and a 4D two-matrix FFN
        # define the common 12 D^2 ceiling, excluding the shared convolution.
        remain = 12*D*D-sum(p.numel() for p in self.mix.parameters())
        f = remain//(2*D)
        if f < 1:
            raise ValueError("increase width to accommodate recurrent parameters")
        self.ff = nn.Sequential(nn.Linear(D,f,bias=False),nn.GELU(),nn.Linear(f,D,bias=False))

    def forward(self,x,plan):
        z = F.rms_norm(x,(x.shape[-1],))
        c = self.local(z.transpose(1,2))[:,:,:x.shape[1]].transpose(1,2)
        x = x + F.silu(c)
        x = x + self.mix(F.rms_norm(x,(x.shape[-1],)), plan)
        return x + self.ff(F.rms_norm(x,(x.shape[-1],)))

    def step(self,x,s,t,token,old_ids):
        z = F.rms_norm(x,(x.shape[-1],))
        frames = torch.cat((s["local"],z),dim=1)
        c = (self.local.weight[:,0].T*frames).sum(1,keepdim=True)
        s["local"].copy_(frames[:,1:])
        x = x + F.silu(c)
        x = x + self.mix.step(F.rms_norm(x,(x.shape[-1],)),s,t,token,old_ids)
        return x + self.ff(F.rms_norm(x,(x.shape[-1],)))


class Decoder(nn.Module):
    def __init__(self,s,kind):
        super().__init__()
        self.s,self.kind = s,kind
        self.table = nn.Embedding(s.vocab,s.width)
        nn.init.normal_(self.table.weight,std=1/sqrt(s.width))
        self.blocks = nn.ModuleList([Block(s,kind) for _ in range(s.layers)])
        self.last_path = None

    def logits(self,x):
        return F.linear(F.rms_norm(x,(self.s.width,)),self.table.weight)

    def forward(self,tokens,end=None):
        plan = index_plan(tokens,self.s.heads) if self.kind in ("link","last") else None
        x = self.table(tokens)
        for b in self.blocks:
            x = b(x,plan)
        if plan is not None:
            self.last_path = plan[0].path
        elif self.kind == "gdn":
            self.last_path = ("fla" if self.blocks[0].mix.accelerated is not None and
                              x.is_cuda and torch.is_autocast_enabled() else "triangular")
        else:
            self.last_path = self.kind
        if end is not None:
            x = x[torch.arange(tokens.shape[0],device=tokens.device),end]
        return self.logits(x)

    def fresh(self,batch,max_tokens=None):
        if self.kind=="full" and not max_tokens:
            raise ValueError("declare required KV capacity")
        d = self.table.weight.device
        blocks = []
        for layer in self.blocks:
            state = layer.mix.fresh(batch,max_tokens,d)
            state["local"] = torch.zeros(batch,self.s.kernel-1,self.s.width,device=d)
            blocks.append(state)
        old = (torch.zeros(batch,self.s.heads,dtype=torch.long,device=d)
               if self.kind in ("link","last") else None)
        return {"blocks":blocks,"tokens":old,"time":0}

    @torch.no_grad()
    def step(self,token,state,logits=True):
        if token.ndim != 1:
            raise ValueError("one token per stream")
        t,old = state["time"],state["tokens"]
        x = self.table(token).unsqueeze(1)
        for b,st in zip(self.blocks,state["blocks"]):
            x = b.step(x,st,t,token,old)
        if old is not None:
            old[:,t % self.s.heads] = token
        state["time"] += 1
        return self.logits(x[:,0]) if logits else None

    @torch.no_grad()
    def generate(self,prompt,count):
        """Greedy batch generation, equal prompt lengths, incremental state."""
        if prompt.ndim!=2 or not prompt.shape[1] or count<1:
            raise ValueError("nonempty equal-length prompt and positive count required")
        state = self.fresh(prompt.shape[0],prompt.shape[1]+count-1)
        for i in range(prompt.shape[1]-1):
            self.step(prompt[:,i],state,logits=False)
        last = prompt[:,-1]
        output = []
        for _ in range(count):
            last = self.step(last,state).argmax(-1)
            output.append(last)
        return torch.stack(output,1)


def state_bytes(state):
    if isinstance(state,torch.Tensor):
        return state.numel()*state.element_size()
    if isinstance(state,dict):
        return sum(map(state_bytes,state.values()))
    if isinstance(state,(list,tuple)):
        return sum(map(state_bytes,state))
    return 0
