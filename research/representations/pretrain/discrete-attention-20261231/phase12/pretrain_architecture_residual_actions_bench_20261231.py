import numpy as np,base64,hashlib,json,math,time
from pretrain_architecture_finite_actions_bench_20261231 import corpus,arrays
from pretrain_architecture_finite_actions_suffix_20261231 import fit as fit_suffix
from pretrain_architecture_residual_actions_20261231 import fit,suffixwire,report
from pretrain_architecture_residual_actions_codec_20261231 import Model
def b64(b):return base64.b64encode(b).decode()
def sha(b):return hashlib.sha256(b).hexdigest()
def run(name,previous):
 a=corpus(name,'train');assert sha(a)==previous['train_sha']
 F,_=arrays(previous['cp']);G,_=arrays(previous['seed']);cap=len(base64.b64decode(previous['cp']))
 B,full,seed,stats=fit(a,cap,G,F)
 stronger,ss=fit_suffix(a,len(full));strong=suffixwire(stronger);assert len(strong)==ss['wire']
 return dict(name=name,train_sha=sha(a),stats=stats,control_stats=ss,shas={k:sha(v) for k,v in [('full',full),('base',B),('seed',seed),('control',strong)]},cp={k:b64(v) for k,v in [('full',full),('base',B),('seed',seed),('control',strong)]})
def score(a,b,width=4096):
 z=Model(b);ll=0.;zsum=0;largest=0
 for t,x in enumerate(a):
    if t%width==0:z.reset()
    w,n=z.masses();ll+=math.log(w[x])-math.log(n);zsum+=int(sum(w)==n);largest=max(largest,n.bit_length());z.observe(x)
 return dict(ll=ll,avg_bpb=-ll/(len(a)*math.log(2)),all_normalized=(zsum==len(a)),max_total_mass_bits=largest,wire=len(b))
