"""Federalist raw UTF8 frozen hash; train and test code are separate calls."""
import hashlib,urllib.request,base64,json,time,numpy as np,math,resource
from pretrain_architecture_finite_actions_20261231 import fit as basefit,pack
from pretrain_architecture_finite_actions_suffix_20261231 import fit as sufffit
from pretrain_architecture_residual_actions_20261231 import suffixwire
from pretrain_architecture_fiber_growth_20261231 import fit
from pretrain_architecture_fiber_growth_codec_20261231 import Model
from pretrain_architecture_residual_actions_bench_20261231 import score as suffixscore
def data():
 with urllib.request.urlopen('https://www.gutenberg.org/cache/epub/18/pg18.txt',timeout=60) as f:r=f.read()
 assert len(r)==1213410 and hashlib.sha256(r).hexdigest()=='a6c9d1135a04d10955fe11d210b7f642e1c2341d4f2c8369b9a832cc97839d94';return r
def train():
 raw=data()[65536:131072];F,E,_,_,z=basefit(raw);b=pack(F,E);full,cal,stats=fit(raw,F,E);ss,sm=sufffit(raw,len(full));sx=suffixwire(ss);q=dict(base=b,full=full,cal=cal,suffix=sx)
 return dict(source='Federalist Papers',train_sha=hashlib.sha256(raw).hexdigest(),base_stats=z,stats=stats,suffix_stats=sm,shas={k:hashlib.sha256(v).hexdigest() for k,v in q.items()},cp={k:base64.b64encode(v).decode() for k,v in q.items()},peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def test(j):
 raw=data()[327680:393216];b={k:base64.b64decode(v) for k,v in j['cp'].items()}
 for k,v in b.items():assert hashlib.sha256(v).hexdigest()==j['shas'][k]
 D=j['suffix_stats']['maxdepth'];info={}
 for k in ['base','cal','full']:
    z=Model(b[k]);ll=clip=0.;age_old=prone=0;late=0.;oldgain=0.;all_rows=set();oldpage=[];pg=0.
    for t,x in enumerate(raw):
        if t%4096==0:z.reset()
        w,n=z.masses();u,N=z.masses(cut=D);q=math.log(w[x])-math.log(n);d=(math.log(u[x])-math.log(N));ll+=q;clip+=d
        all_rows.add((z.B.state,z.b))
        if z.age is not None and z.age>=D:age_old+=1;late+=q;oldgain+=q-d;prone+=any(v*N!=u[j]*n for j,v in enumerate(w))
        z.observe(x);pg+=q-d
        if t%4096==4095:oldpage.append(pg);pg=0.
    info[k]=dict(ll=ll,bpb=-ll/(len(raw)*math.log(2)),clipped_ll=clip,clipped_bpb=-clip/(len(raw)*math.log(2)),old_write_positions=age_old,old_positions_with_changed_distribution=prone,old_write_gain_nat=oldgain,page_old_write_gains=oldpage,observed_state_bit_pairs=len(all_rows),wire=len(b[k]))
 info['suffix']=suffixscore(raw,b['suffix']);return dict(eval_sha=hashlib.sha256(raw).hexdigest(),bytes=len(raw),D=D,results=info)
