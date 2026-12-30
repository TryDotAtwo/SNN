"""Compare training, gradients and explicit recurrent reads on an actual stream."""
import argparse
import importlib.metadata
import json
import subprocess
import time

import torch
import events
from streams import babi


def environment():
    env = dict(torch=str(torch.__version__), cuda=torch.version.cuda,
               triton=getattr(events.triton,"__version__",None),
               device_count=torch.cuda.device_count(),threads=torch.get_num_threads())
    if torch.cuda.is_available():
        dev = torch.cuda.current_device()
        env.update(device=torch.cuda.get_device_name(dev),
                   capability=torch.cuda.get_device_capability(dev),
                   properties=str(torch.cuda.get_device_properties(dev)),
                   memory=torch.cuda.mem_get_info(dev))
        for label,command in (("driver", ["nvidia-smi","--query-gpu=driver_version,name,power.limit","--format=csv,noheader"]),
                              ("compiler", ["nvcc","--version"])):
            try:
                env[label] = subprocess.check_output(command, text=True).strip()
            except Exception as exc:
                env[label] = repr(exc)
    for dist in ("flash-linear-attention","fla-core","cupy-cuda12x"):
        try:
            env[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            pass
    print("ENV",json.dumps(env),flush=True)


def exercise(ids, heads, dim, device):
    B,T = ids.shape
    z = ids.to(device)
    times = torch.arange(T, device=device)[:,None]
    lag = torch.arange(heads, device=device)
    r = z[:,:,None].expand(-1,-1,heads)
    w = z[:,(times-lag).clamp_min(0)]
    plan = events.schedule(r,w)
    size = (B,T,heads)
    x = torch.randn((*size,dim),device=device).requires_grad_()
    gate = torch.rand(size,device=device)
    gate[:,0] = 1
    gate[:,1] = 0
    gate = gate.masked_fill((times-lag < 0).unsqueeze(0),0).requires_grad_()
    go = torch.randn_like(x)
    tic = time.perf_counter()
    y = events.scan(plan,x,gate)
    dx,dg = torch.autograd.grad(y,(x,gate),go)
    if x.is_cuda:
        torch.cuda.synchronize()
    first = time.perf_counter()-tic
    # Different expression tree and precision catch wrong segmented adjoints.
    v = x.detach().double().requires_grad_()
    f = gate.detach().double().requires_grad_()
    ref = events.portable(plan,v,f)
    dv,df = torch.autograd.grad(ref,(v,f),go.double())
    # Independent causal oracle, including read-before-write for equal ids.
    bank = torch.zeros((B,heads,int(ids.max())+1,dim),dtype=v.dtype)
    batch, h = torch.arange(B)[:,None], torch.arange(heads)
    rr,ww,x0,g0 = (a.detach().cpu() for a in (r,w,v,f))
    series = []
    for j in range(T):
        series.append(bank[batch,h,rr[:,j]])
        src = bank[batch,h,ww[:,j]]
        a = g0[:,j,:,None]
        bank[batch,h,ww[:,j]] = (1-a)*src + a*x0[:,j]
    gold = torch.stack(series,1)
    checks = [(y.cpu(),gold),(ref.cpu(),gold),(dx,dv),(dg,df)]
    # Forward operations are convex; this allowance is a conservative
    # first-order arithmetic scale for serial accumulation and reductions.
    eps = torch.finfo(x.dtype).eps
    diffs = []
    for got,want in checks:
        err = float((got.double()-want).abs().max())
        diffs.append(err)
        bound = eps*(T+dim)*max(1.,float(want.abs().max()))
        if not err <= bound:
            raise AssertionError((plan.path,err,bound))
    print("SCAN",json.dumps(dict(path=plan.path,shape=list(x.shape),max_abs=diffs,
                                  setup_and_first_s=first)),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", type=int, required=True)
    p.add_argument("--heads", type=int, required=True)
    p.add_argument("--dim", type=int, required=True)
    a = p.parse_args()
    torch.manual_seed(0)
    environment()
    vocab, samples = babi(a.tasks, splits=("train",))
    print("SPLITS",len(vocab),{k:len(v) for k,v in samples.items()},flush=True)
    # Longest training prompt in each task; right padding changes no earlier answers.
    ids = [torch.tensor(max((x for x,y,t in samples["train"] if t == task),key=len))
           for task in a.tasks]
    batch = torch.nn.utils.rnn.pad_sequence(ids,batch_first=True)
    exercise(batch,a.heads,a.dim,"cuda" if torch.cuda.is_available() else "cpu")
    print("SCAN_OK",flush=True)
