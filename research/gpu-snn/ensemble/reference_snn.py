# SPDX-License-Identifier: Apache-2.0
"""Independent source-library controls. No third-party code in the repository."""
import hashlib,importlib.util,math,time
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
from urllib.request import urlopen
import numpy as np
import cupy as cp
import torch
from torch import nn
import torch.nn.functional as fn
from peers import Peer,NAMES

REV="f8756254ab8d0e3337eb69542c684b922d6b6cbd"
BLOBS={"sparch/models/snns.py":"8720bf60f67473fb776cf434a5a2aac503745c00",
       "LICENSES/BSD-3-Clause.txt":"ea890afbc70c94011b765722a95e2c8c7d4f1233"}
NATIVE={"shd":("SpArch-adLIF","SpArch-RadLIF"),"nmnist":("SpikingJelly-convLIF",)}

@lru_cache(None)
def library():
    root=Path("external")/REV
    for name,sha in BLOBS.items():
        out=root/name
        if not out.is_file():
            out.parent.mkdir(exist_ok=True,parents=True)
            for attempt in range(4):
                try:
                    with urlopen("https://raw.githubusercontent.com/idiap/sparch/"+REV+"/"+name,
                                 timeout=45) as r:data=r.read()
                    break
                except OSError:
                    if attempt==3:raise
                    time.sleep(2**attempt)
        else:data=out.read_bytes()
        blob=b"blob "+str(len(data)).encode()+b"\0"+data
        if hashlib.sha1(blob).hexdigest()!=sha:raise ValueError("external source changed")
        out.write_bytes(data)
    spec=importlib.util.spec_from_file_location("sp_arch",root/"sparch"/"models"/"snns.py")
    ext=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    return ext

def torch_view(a):
    if isinstance(a,np.ndarray):return torch.as_tensor(a,device="cuda")
    return torch.from_dlpack(a)

def verify(p):
    """Check a real prefix containing hidden-state transfer and a record boundary."""
    ext=library()
    x=cp.ascontiguousarray(p.x[:2][:,:p.segment+1])
    b,t,d=x.shape
    refs={}
    for name in NAMES:
        model=Peer(p,name)
        h=model.h
        inp,par,r,head=model.params
        layer=getattr(ext,name+"Layer")(d,h,b,normalization="none",use_bias=True).cuda()
        # Use the public implementation unmodified except matching initial
        # conditions for this oracle. Reference training uses its own states.
        with torch.no_grad():
            layer.W.weight.copy_(torch_view(cp.ascontiguousarray(inp[:-1].T)))
            layer.W.bias.copy_(torch_view(inp[-1]))
            for key,val in zip(("alpha","beta","a","b"),par):
                if hasattr(layer,key):getattr(layer,key).copy_(torch_view(val))
            if model.rec:layer.V.weight.copy_(torch_view(r))
        with patch.object(torch,"rand",torch.zeros):
            z=layer(torch_view(x))
        ctx=model.forward(x,model.params,True)
        diff=int(cp.sum(ctx[2]!=cp.from_dlpack(z.detach())))
        if diff:raise ArithmeticError("spike disagreement on fitting prefix "+name)
        signal=cp.sin(cp.arange(b*t*h,dtype=cp.float32)).reshape(b,t,h)
        (z*torch_view(signal)).sum().backward()
        di,dp,dr=model.backward(ctx,signal,x,False)
        def err(actual,ref):
            q=ref.detach().cpu().numpy().astype(float)
            return float(np.linalg.norm(actual.get()-q)/max(np.linalg.norm(q),np.finfo('f').tiny))
        errors=dict(input=err(di[:-1],layer.W.weight.grad.T),bias=err(di[-1],layer.W.bias.grad))
        for j,key in enumerate(("alpha","beta","a","b")):
            if hasattr(layer,key):errors[key]=err(dp[j],getattr(layer,key).grad)
        if model.rec:errors["recurrent"]=err(dr,layer.V.weight.grad)
        # Float32 matrix inner products involve up to D, H, or B*T terms.
        if any(not math.isfinite(x) or x>np.finfo('f').eps*(t+h+d+b*t) for x in errors.values()):
            raise ArithmeticError("gradient disagreement "+name+" "+repr(errors))
        refs[name]=dict(spikes=int(ctx[2].sum()),compared=b*t*h,changed=diff,relative_l2=errors)
    return dict(commit=REV,prefix=t,records=b,initial="zero",rows=refs)

class ConvLIF(nn.Module):
    """SpikingJelly multi-step LIF with two spatial convolutions on pooled events."""
    def __init__(self,p):
        super().__init__()
        from spikingjelly.activation_based import neuron,surrogate,functional
        self.clear_states=functional.reset_net
        self.side=math.isqrt(p.d//2)
        if p.d!=2*self.side**2:raise ValueError("polarities required")
        self.convs=nn.ModuleList();self.cells=nn.ModuleList()
        prev=2
        for channels in (12,64):
            self.convs.append(nn.Sequential(nn.Conv2d(prev,channels,5,padding=2,bias=False),
                                            nn.BatchNorm2d(channels)))
            self.cells.append(neuron.LIFNode(tau=2.,step_mode="m",backend="cupy",
                surrogate_function=surrogate.ATan(),detach_reset=True))
            prev=channels
        self.readout=nn.Linear(prev*(self.side//4)**2,p.k)
    def forward(self,x):
        self.clear_states(self)
        b,t,d=x.shape
        x=x.transpose(0,1).reshape(t*b,2,self.side,self.side).contiguous()
        for conv,neuron in zip(self.convs,self.cells):
            x=conv(x)
            x=neuron(x.reshape(t,b,*x.shape[1:])).flatten(0,1)
            x=fn.avg_pool2d(x,2)
        return self.readout(x.reshape(t,b,-1).mean(0))

class External:
    def __init__(self,p,name):
        torch.manual_seed(p.seed)
        self.kind=name;self.p=p;self.speech=name.startswith("SpArch-")
        self.meta=dict(torch=torch.__version__,cuda=torch.version.cuda)
        if self.speech:
            self.net=library().SNN(input_shape=(p.batch,p.t,p.d),
                layer_sizes=[128,128,128,p.k],neuron_type=name.split("-")[1],
                dropout=.1,normalization="batchnorm",use_bias=False,
                bidirectional=False,use_readout_layer=True).cuda()
            self.meta.update(sparch=REV,readout="original",initial="original_random")
            self.h=3*128
        else:
            from importlib.metadata import version
            self.net=ConvLIF(p).cuda()
            side=self.net.side
            self.h=12*side**2+64*(side//2)**2
            self.meta.update(spikingjelly=version("spikingjelly"),backend="cupy",
                             conv=[12,64],kernel=5,readout="time_mean_linear")
        self.count=sum(x.numel() for x in self.net.parameters())
        self.optim=torch.optim.Adam(self.net.parameters(),lr=.01 if self.speech else .001)
        self.scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(self.optim,mode="min",
                       factor=.7,patience=10,threshold=0.,threshold_mode="abs") if self.speech else None
        self.peak=self.live=0
        self.active=None
        self.targets=torch.as_tensor(p.x.x.y[:p.fit],device="cuda",dtype=torch.long)
        torch.cuda.reset_peak_memory_stats()
    def copy_weights(self):
        return {k:v.detach().clone() for k,v in self.net.state_dict().items()}
    def step(self,ids):
        self.net.train();self.active=None
        x=torch_view(self.p.x.x[ids])
        y=self.targets[torch_view(ids).long()]
        self.optim.zero_grad(set_to_none=True)
        z=self.net(x)
        if self.speech:z=z[0]
        loss=fn.cross_entropy(z,y)
        loss.backward()
        self.optim.step()
        self.peak=torch.cuda.max_memory_allocated()
        self.live=max(self.live,cp.get_default_memory_pool().used_bytes())
        return loss.detach()
    @torch.no_grad()
    def predict(self,x,weights,world=None):
        if world:raise ValueError("terminal event classifiers only")
        if self.active is not weights:
            self.net.load_state_dict(weights)
            self.net.eval();self.active=weights
        z=self.net(torch_view(x))
        if self.speech:z=z[0]
        return z[:,None].cpu().numpy()
