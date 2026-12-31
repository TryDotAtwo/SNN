"""Raw-only categorical transition invariant preflight, no model fit/repair.
Load official GSM8K TRAIN as previously pinned, filter frozen pair hashes
before accessing output span, only selected inner FIT. Read actual frozen
transition state, never compute arithmetic/reference target.
"""
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as F
from hashlib import sha256
import json,time
from learned_native_fst import Native,LEX,ABC,AI,N,PP,EOS,pair_views
ABI=[('first','learned_native_fst.bin','71dcaa0f52b6b9e48c27a97559403ef8e373d21d7878638747ecbd2dd112a50f',2),
     ('second','learned_native_fst2.bin','01c6e54531b8da08eb7973065ea27c53cce0fd2f3e9195f29e86aa228ac2e1d4',3)]
RAW_SHA='182ebeaf47d111f57c1768d0feb4b8837126a735c5d8c53cadbe481cee99cbc4'
def uv(n):
 out=bytearray()
 while n>=128:out.append((n&127)|128);n>>=7
 out.append(n);return bytes(out)
def field(x):return uv(len(x))+x
def admitted(a,b,k):
 x=field(a)+field(b)
 return all(int.from_bytes(sha256(('NFT%d'%j).encode()+b'\0'+x).digest(),'big')%5!=0 for j in range(1,k+1))
def hist():
 # Reconstruct only same frozen actual inner-FIT event ledger. Source scan
 # obtains raw activation from the whole raw TRAIN stream; unadmitted pair
 # targets are not extracted or counted.
 W=[Native.load(Path(p).read_bytes()) for _,p,_,_ in ABI]
 assert all(m.wire_sha256==r[2] for m,r in zip(W,ABI))
 H=[Counter()for _ in W];E=[Counter()for _ in W];h=sha256();docs=0
 for line in open('gsm8k_train.jsonl','rb'):
  j=json.loads(line);a=j['question'].encode();b=j['answer'].encode();docs+=1
  for x in (a,b):h.update(len(x).to_bytes(8,'little'));h.update(x)
  d=a+b'\n'+b;R=list(LEX.finditer(d))
  for k,(P,abi) in enumerate(zip(W,ABI)):
   for i,(a,b) in enumerate(zip(R,R[1:])):
    if d[a.end():b.start()]!=P.op or not d.startswith(P.bound,b.end()):continue
    pre=d[R[i-1].end() if i else 0:a.start()]
    if not pre.endswith(P.left):continue
    A,B=a.group(),b.group()
    if not admitted(A,B,abi[3]):continue
    p=b.end()+len(P.bound)
    if k==0:
     c=LEX.match(d,p)
     if c is None:E[k]['no_numeric']+=1;continue
     raw=c.group();E[k]['whole']+=1
     if c.end()==len(d) or d[c.end()]!=P.marker:E[k]['other_marker_or_end']+=1
    else:
     if p==len(d):E[k]['at_horizon']+=1;continue
     e=p
     while e<len(d) and d[e] in AI:e+=1
     if e==len(d):E[k]['prefix']+=1;continue
     if d[e]!=P.marker:E[k]['miss']+=1;continue
     raw=d[p:e];E[k]['whole']+=1
    U=pair_views(A,B,P.orientation);v=raw[::-1] if P.orientation&4 else raw;s=0
    for t,y in enumerate(tuple(v)+(EOS,)):
     u=U[t] if t<len(U) else PP;targ=P.cell(s,u)[0]
     # Input symbols as actual ABI indices; no numerical attribute or known arithmetic.
     H[k][(u//N,u%N,s,targ,AI[y])]+=1;s=targ
 assert h.hexdigest()==RAW_SHA
 assert E[0]=={'whole':2863} and sum(H[0].values())==9706,(E[0],sum(H[0].values()))
 assert E[1]=={'whole':2180,'miss':379},E[1]
 return W,H,E,docs
def rank(rows):
 # Exact rational row echelon; preserve one independent original witness
 # row per pivot. No floating singular threshold.
 piv={};witness=[]
 for i,r in enumerate(rows):
  v=[F(x) for x in r]
  for j,a in sorted(piv.items()):
   if v[j]:
    c=v[j];v=[x-c*y for x,y in zip(v,a)]
  j=next((j for j,x in enumerate(v) if x),None)
  if j is not None:
   c=v[j];piv[j]=[x/c for x in v];witness.append(i)
 return len(piv),witness
def features(tuples):
 vals=[sorted(set(x[j] for x in tuples))for j in range(len(tuples[0]))]
 M=[];a=0;ix=[]
 for v in vals:
  ix.append({x:a+i for i,x in enumerate(v)});a+=len(v)
 for x in tuples:
  r=[0]*a
  for t,v in zip(ix,x):r[t[v]]=1
  M.append(r)
 return M,vals
def analyze(H):
 # EOS is a terminal choice, no claimed conservation relation after
 # termination. All nonterminal observed output symbols (including '.')
 # retained, no frequency or correctness filter.
 rows=sorted(x for x in H if x[-1]!=AI[EOS]);X=[x[:-1]for x in rows]
 M,vals=features(rows);A,xvals=features(X);r,w=rank(M);s,wx=rank(A)
 full=sum(map(len,vals))-len(vals)+1;xmax=sum(map(len,xvals))-len(xvals)+1
 ysize=len(vals[-1]);# all charges with nonconstant output weight possible dim <= max deficit
 assert 0<=r-s<=ysize-1 and r<=full and s<=xmax
 # Independent elementary witness: two distinct outputs at same input
 # roles/state/dest force their coefficients equal.
 G=defaultdict(set);by=defaultdict(set)
 for x in rows:by[x[:-1]].add(x[-1])
 for yset in by.values():
  for a in yset:G[a].update(yset)
 unseen=set(vals[-1]);comp=[]
 while unseen:
  z=unseen.pop();Q=[z];V={z}
  while Q:
   for y in G[Q.pop()]:
    if y in unseen:unseen.remove(y);Q.append(y);V.add(y)
  comp.append(sorted(V))
 return dict(nonterminal_observations=sum(H[x]for x in rows),eos_observations=sum(n for x,n in H.items() if x[-1]==AI[EOS]),
   distinct_nonterminal_tuples=len(rows),role_alphabets=vals,feature_dimension=sum(map(len,vals)),
   gauge_constraints=len(vals)-1,ambient_rank=full,exact_rank=r,extra_invariants=full-r,
   input_state_rank=s,input_state_ambient=xmax,output_alphabet_size=ysize,
   output_dependent_invariants=ysize-1-(r-s),observed_output_cooccurrence_components=comp,
   multivalued_input_state_keys=sum(len(v)>1 for v in by.values()),
   input_state_keys=len(by),rank_basis=[rows[i]for i in w],input_rank_basis=[X[i]for i in wx])
def run():
 t=time.perf_counter();W,H,E,docs=hist();out={}
 for r,P,h,e in zip(ABI,W,H,E):
  a=analyze(h);out[r[0]]=dict(cp_sha=P.wire_sha256,orientation=P.orientation,exact_fit_events=dict(e),
   total_observations=sum(h.values()),histogram=[[list(x),n]for x,n in sorted(h.items())],analysis=a)
 print(json.dumps(dict(data_sha=RAW_SHA,raw_train_docs=docs,scope='unselected event outcomes never extracted; complete observed inner FIT nonterminal transition tuple support, terminal separate; actual frozen latent states; no arithmetic or model fit',seconds=time.perf_counter()-t,providers=out)))
if __name__=='__main__':run()
