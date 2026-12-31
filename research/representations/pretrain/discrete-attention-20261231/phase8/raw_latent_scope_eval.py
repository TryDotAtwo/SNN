"""Frozen evaluation. Protocol metadata is only consulted to judge already produced raw output.
An observed demonstration is genuine external input. For an uninformative scenario the model
is not expected to guess a hidden choice with certainty. Score all raw bytes, not just queries.
"""
import collections,math,itertools,time,copy
from record_fold import bgp
from raw_latent_scope import Kernel
def eval_(groups,bg,ops,scope,tick):
 C=collections.defaultdict(lambda:dict(n=0,exact=0,raw_true_probability=0.));ll=bgll=0.;nn=0;work=peak=bits=0;t0=time.perf_counter()
 for batch in groups:
  for e in batch:
   model=Kernel(ops,scope,tick);h=[256,256];ld=0.;dd=0.
   for x in e.prefix:
    lp=math.log(bgp(bg,h,x));dd+=lp;ld+=model.observe(x,lp);h=(h+[x])[-2:]
   # Free greedy: no allowed-answer set, names, labels or target content enters predictor.
   # Gold-independent upper length 3 is max observed training answer length incl marker;
   # any correct evaluation completion must have this length exactly.
   kk=copy.deepcopy(model);hh=h.copy();out=bytearray()
   for _ in range(3):
    v=[bgp(bg,hh,y) for y in range(256)];p=kk.vector(v);x=max(range(256),key=lambda j:p[j]);out.append(x)
    kk.observe(x,math.log(v[x]));hh=(hh+[x])[-2:]
    if x==kk.o:break
   a=0.
   for x in e.answer:
    lp=math.log(bgp(bg,h,x));dd+=lp;z=model.observe(x,lp);a+=z;ld+=z;h=(h+[x])[-2:]
   ll+=ld;bgll+=dd;nn+=len(e.raw);work+=model.lookups;peak=max(peak,model.max_states);bits=max(bits,model.max_bits)
   i,j=e.wanted;coh=['all','mixed_required' if e.bits[i]!=e.bits[j] else 'same_required']
   if e.known_required:coh+=['known_both','known_mixed' if e.bits[i]!=e.bits[j] else 'known_same']
   for n in coh:
    z=C[n];z['n']+=1;z['exact']+=bytes(out)==e.answer;z['raw_true_probability']+=math.exp(a)
 for z in C.values():z['raw_true_probability']/=z['n']
 return dict(subgroups=dict(C),bpb=-ll/nn/math.log(2),gain_over_bg_nats=ll-bgll,bytes=nn,max_active_assignments=peak,max_bound_keys=bits,native_retrieval_ops_scoring=work,seconds=time.perf_counter()-t0)
