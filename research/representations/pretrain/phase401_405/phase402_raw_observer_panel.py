"""Proper raw continuation TRAIN feature admission. Causal input geometry
only proposes physical role and positive graph-observer operations; own
raw response string is ordinary later observation. No semantic output
labels, previous frozen tests, target-dependent feature admission, or
hardcoded True/False. All actual feature rows include misses and zeros.
"""
from pathlib import Path
from recovered_portable_role_checkpoint import restore
from raw_typed_grammar import Grammar
from recovered_source_base import u
from collections import Counter,defaultdict
from fractions import Fraction as F
from functools import lru_cache
from directed_source_score import ticks
import json,base64,hashlib,sys,time,resource

def blob(w):return u(len(w))+w
def encode(x,ids=None):
 if x is None:return b'\0'
 if type(x)is int:return b'\1'+u(x)
 if type(x)is bytes:
  a=b'\2'+blob(x)
  if ids is not None and x in ids:
   b=b'\3'+u(ids[x]);return min((a,b),key=lambda z:(len(z),z))
  return a
 if type(x)is tuple:return b'\4'+u(len(x))+b''.join(encode(v,ids)for v in x)
 raise ValueError('actual observable raw feature value')
def fields():
 z=Path('phase401_continuation_train.private.jsonl').read_bytes();assert hashlib.sha256(z).hexdigest()=='a4f2dbf1bd763a941cdbdb063ee5f9f232cc5e0ef9155e59be252985862afb33';return tuple(tuple(base64.b64decode(x,validate=True)for x in r['fields'])for r in map(json.loads,z.splitlines()))
def type_wire(K):return b'FOB1'+encode(K)

def geometry(G,inputs):
 # Root-only inherited paid parser; actual field ordinals, template and
 # capture ports are physical IDs. Prior graph observed before target.
 columns=defaultdict(dict);lasts=[];fields0=[];counts=Counter();visits=Counter()
 for n,frame in enumerate(inputs):
  B,L={},{};E=defaultdict(Counter);F0={};N=Counter()
  for j,w in enumerate(frame[:-1]):
   F0[j]=w
   # Existing input grammar has two field policies. Its generic input
   # transfer is defined on actual previous field ordinals 0,1; no
   # assumption on final target string/label, no target parsed.
   for b,d in G.blocks(w,bool(j)):
    t,V=G.parse(b);A=tuple((G.templates[t].namespaces[k] if G.templates[t].namespaces[k] is not None else 1+k,v)for k,v in enumerate(V));R=tuple((j,t,k)for k in range(len(V)))
    for r,v in zip(R,A):L[r]=v;N[r]+=1
    for i,x in enumerate(A):
     for k,y in enumerate(A):E[(j,t,i,k)][x,y]+=1
  lasts.append(L);fields0.append(F0);anchors=defaultdict(list);out=defaultdict(list);inc=defaultdict(list)
  for r,v in L.items():anchors[v].append(r);columns[(0,r)][n]=v[1];columns[(1,r)][n]=N[r]
  for j,w in F0.items():columns[(2,j)][n]=w
  for a,x in L.items():
   for b,y in L.items():
    if a>=b:continue
    columns[(3,a,b)][n]=(x[1],y[1]);columns[(4,a,b)][n]=int(x==y)
  for r,H in E.items():
   columns[(5,r)][n]=sum(H.values())
   for (x,y),c in H.items():out[x].append((r,y,c));inc[y].append((r,x,c))
  O=Counter();T=Counter();D=Counter()
  # Direct observer and two-edge bag composition over actual complete
  # recorded physical roles. Candidate roster admitted by source only.
  for x,aa in anchors.items():
   for r,y,c in out[x]:
    visits['direct_edge_visits']+=1
    for a in aa:
     for b in anchors.get(y,()):O[(6,a,b,r)]+=c
    for s,z,d in out[y]:
     visits['two_edge_visits']+=1
     for a in aa:
      for b in anchors.get(z,()):T[(7,a,b,r,s)]+=c*d
  # Same-anchor same-route detached operation: middle identity removed,
  # normalize complete witness total via learned observer's count state.
  for a,x in L.items():
   A0=Counter()
   for r,y,c in out[x]:A0[r]+=c
   for b,y in L.items():
    B0=Counter()
    for s,z,d in inc[y]:B0[s]+=d
    for r,c in A0.items():
     for s,d in B0.items():D[(8,a,b,r,s)]+=c*d;visits['detached_pairs']+=1
  for H in (O,T,D):
   for k,v in H.items():columns[k][n]=v
  counts['prior_blocks_mentions']+=sum(N.values());counts['prior_relation_occurrences']+=sum(sum(H.values())for H in E.values());counts['frames']+=1
 return columns,lasts,fields0,dict(counts),dict(visits)

def make_vector(k,C,lasts,M):
 group=k[0]
 # Missing actual anchors distinguished from observed count zero.
 if group in (6,7,8):return tuple(C.get(i,0)if k[1]in lasts[i]and k[2]in lasts[i]else None for i in range(M))
 if group==5:return tuple(C.get(i,0)for i in range(M))
 return tuple(C.get(i)for i in range(M))
def partition(V):
 D={};return tuple(D.setdefault(x,len(D))for x in V)
def state_wire(V,targets,ids,output_ids):
 C=defaultdict(Counter)
 for x,y in zip(V,targets):C[x][y]+=1
 Q=tuple(sorted((encode(x,ids),tuple(sorted((output_ids[y],n)for y,n in H.items())))for x,H in C.items()));return b'FOS1'+u(len(Q))+b''.join(blob(x)+u(len(H))+b''.join(u(y)+u(n)for y,n in H)for x,H in Q)

def run(inputs,G,old_atoms,sec):
 t=time.monotonic();cols,last,fields0,geom,vis=geometry(G,inputs);Y=tuple(a[-1]for a in inputs);M=len(Y);ids={x:i for i,x in enumerate(old_atoms)};output_ids={x:i for i,x in enumerate(sorted(set(Y)))};G0=Counter();P=[]
 for i,y in enumerate(Y):P.append((G0[y]+F(1,1<<(9*len(y)+1)))/(i+1));G0[y]+=1
 # Complete proper baseline raw field distribution with normalized fixed
 # reserve U(w)=2^{-(9|w|+1)}; output dictionary is learned raw bytes.
 # Exact directed ticks per relative ratio; cache by actual exposure.
 @lru_cache(maxsize=None)
 def step(i,n,c):
  if not n:return 0,0
  return ticks((1+F(c)/P[i])/(n+1),24)
 scorecache={};top={};cnt=0;N=Counter();miss=Counter();start=time.monotonic();rawmax={};reason=None
 for k,C in cols.items():
  if time.monotonic()-t>sec:reason='declared wall offer';break
  v=make_vector(k,C,last,M);q=partition(v);m=scorecache.get(q)
  if m is None:
   H=defaultdict(Counter);S=Counter();lo=hi=0
   for i,(x,y)in enumerate(zip(q,Y)):
    a,b=step(i,S[x],H[x][y]);lo+=a;hi+=b;S[x]+=1;H[x][y]+=1
   m=(lo,hi);scorecache[q]=m
  lo,hi=m;state=state_wire(v,Y,ids,output_ids);cp=type_wire(k);fee=8*(len(cp)+len(state));gain=lo/(1<<24)-fee;upper=hi/(1<<24)-fee;mode=k[0];N[mode]+=1;miss[mode]+=all(x is None for x in v);cnt+=1
  r=dict(mode=mode,raw_gain=[lo/(1<<24),hi/(1<<24)],cp_bytes=len(cp),additional_state_bytes=len(state),paid=[gain,upper],states=len(set(q)),positive_observer_count=len(C),ordinary_nonmissing=sum(x is not None for x in v),positive_integer_count=sum(type(x)is int and x>0 for x in v));key=(gain,-fee,cp)
  if mode not in top or key>top[mode][0]:top[mode]=(key,r,cp,state,k)
  if mode not in rawmax or lo>rawmax[mode][0]:rawmax[mode]=(lo,r)
 R=dict(scope='all offered observed past-input root-role raw continuation feature families TRAIN, full proper raw field conditional donor model with old reserve; finite positive graph observer roster, no answer semantics or frozen evaluation',frames=M,geometry=geom,visits=vis,offered_features=len(cols),evaluated_features=cnt,complete=cnt==len(cols),reason=reason,unique_observed_partitions=len(scorecache),mode_counts=dict(N),mode_best=[top[m][1]for m in sorted(top)],raw_best=[rawmax[m][1]for m in sorted(rawmax)],baseline_output_distinct=len(output_ids),old_output_state_bytes=len(u(len(G0)))+sum(len(blob(w))+len(u(n))for w,n in G0.items()),score_cache=step.cache_info()._asdict(),seconds=time.monotonic()-t,geometry_seconds=start-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 return R,top
if __name__=='__main__':
 I=fields();cp,P,g,C,ri,ro=restore(Path('phase394_portable_role_checkpoint.private.bin').read_bytes());R,T=run(I,g.G,tuple(w for w,n in g.atoms),float(sys.argv[1]));Path('phase402_raw_observer_panel.json').write_text(json.dumps(R,indent=2));
 for m,(key,r,cp,state,k) in T.items():Path(f'phase402_mode_{m}.cp.private.bin').write_bytes(cp);Path(f'phase402_mode_{m}.state.private.bin').write_bytes(state)
 print(json.dumps(R))
