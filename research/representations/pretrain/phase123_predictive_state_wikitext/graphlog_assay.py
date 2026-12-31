"""Explicit source-sealed GraphLog structured graph→opaque relation assay.
Caller separately invokes FIT and TEST after frozen model and evaluator.
No hidden proof/path/metadata fields used. Do not open entire archive or other members.
"""
import json,zipfile,hashlib,resource,sys
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as F
from functools import reduce
from math import gcd
from time import perf_counter
from binary_composition_learning import Model,decode,train,predict,normalize,layer_dag,pair_observation,uv,readuv,canonical,ratio_bag,interval

def token(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def member_rows(archive,member):
 with zipfile.ZipFile(archive)as z:
  meta=z.getinfo(member['path']);assert meta.CRC==member['crc'] and meta.file_size==member['bytes']
  h=hashlib.sha256();N=0
  with z.open(meta)as f:
   for line in f:
    h.update(line);N+=len(line);d=json.loads(line)
    q=d['query'];assert len(q)==3
    # Retain ONLY provided graph triples and query endpoints/gold label.
    e=tuple((u,v,token(l))for u,v,l in d['edges']);yield e,q[0],q[1],token(q[2])
  assert N==member['bytes']
  member_rows.last_sha=h.hexdigest()
def mapping(raw,S):
 I={s:j for j,s in enumerate(S)};return tuple((tuple((u,v,I.get(l,-1))for u,v,l in e),s,t,I.get(y,-1))for e,s,t,y in raw)

def path_stats(e,s,t,byte_cap=None):
 L,E,V=layer_dag(e,s,t)
 if L is None or L==0:return L,(),Counter(),Counter(),None
 G=defaultdict(list);H=defaultdict(list)
 for u,v,a in E:G[u].append((v,a));H[v].append((u,a))
 f={s:1};b={t:1}
 for i in range(1,L+1):
  for v in V[i]:f[v]=sum(f[u]for u,a in H[v])
 for i in range(L-1,-1,-1):
  for u in V[i]:b[u]=sum(b[v]for v,a in G[u])
 single=Counter();pair=Counter()
 for u,v,a in E:single[a]+=f[u]*b[v]
 for i in range(1,L):
  for v in V[i]:
   for u,a in H[v]:
    for w,c in G[v]:pair[a,c]+=f[u]*b[w]
 assert sum(single.values())==f[t]*L and sum(pair.values())==f[t]*(L-1)
 # All shortest word language with counts, no hidden proof. Explicit
 # conservative named path expansion bound; if not admitted use other
 # flat controls without approximating the key. Python object overhead
 # not a hard guarantee (actual RSS recorded).
 if byte_cap is not None and sum(f.values())*(L+1)*16>byte_cap:return L,tuple(E),single,pair,None
 D={s:Counter({():1})}
 for i in range(1,L+1):
  for v in V[i]:
   q=Counter()
   for u,a in H[v]:
    for w,n in D[u].items():q[w+(a,)]+=n
   D[v]=q
 q=D[t];g=reduce(gcd,q.values());desc=tuple(sorted((w,n//g)for w,n in q.items()))
 return L,tuple(E),single,pair,desc

def flat(M,L,single,pair):
 if L==1 and single:
  C=[F(0)]*len(M.symbols)
  for a,n in single.items():
   if 0<=a<len(C):C[a]+=n
   else:
    for j,p in enumerate(M.base):C[j]+=n*p
  return normalize(C)
 if not pair:return M.base
 C=[F(0)]*len(M.symbols)
 for (a,b),n in pair.items():
  q=M.law(a,b)if min(a,b)>=0 else M.base
  for j,p in enumerate(q):C[j]+=n*p
 return normalize(C)
class Lookup:
 def __init__(self,S,allcounts,rows):self.S=tuple(S);self.all=tuple(allcounts);self.rows=dict(rows);self.base=normalize([2*x+1 for x in self.all])
 def predict(self,desc):return normalize([2*x+1 for x in self.rows[desc]])if desc in self.rows else self.base
 def wire(self):
  # exact portable UTF8 token labels, variable-int path-word and target counts
  b=bytearray(b'FLC1'+uv(len(self.S)))
  for s in self.S:b+=uv(len(s))+s
  for n in self.all:b+=uv(n)
  b+=uv(len(self.rows))
  for D,c in sorted(self.rows.items()):
   b+=uv(len(D))
   for w,n in D:
    b+=uv(len(w))+b''.join(uv(a)for a in w)+uv(n)
   b+=b''.join(uv(x)for x in c)
  return bytes(b)
 @classmethod
 def read(cls,w):
  assert w[:4]==b'FLC1';C,i=readuv(w,4);S=[];A=[];R={}
  for _ in range(C):n,i=readuv(w,i);S.append(w[i:i+n]);i+=n
  for _ in range(C):n,i=readuv(w,i);A.append(n)
  k,i=readuv(w,i)
  for _ in range(k):
   z,i=readuv(w,i);D=[];a=[]
   for _ in range(z):
    l,i=readuv(w,i);v=[]
    for _ in range(l):x,i=readuv(w,i);v.append(x)
    n,i=readuv(w,i);D.append((tuple(v),n))
   for _ in range(C):x,i=readuv(w,i);a.append(x)
   R[tuple(D)]=tuple(a)
  M=cls(S,A,R);assert M.wire()==w and i==len(w);return M
class Bag:
 def __init__(self,S,prior,counts):
  self.S=tuple(S);self.prior=tuple(prior);self.counts=tuple(dict(c)for c in counts);self.V=tuple(sorted(set().union(*(set(c)for c in counts))));self.known=set(self.V)
  self.base=normalize([2*x+1 for x in self.prior]);self.total=tuple(sum(c.values())for c in self.counts)
 def predict(self,features):
  # Separate OOV bucket with positive reserve. Proper label posterior.
  P=[];K=len(self.V)+1
  for j,c in enumerate(self.counts):
   z=self.base[j];d=2*self.total[j]+K
   for f,n in features.items():z*=F(2*c.get(f,0)+1,d)**n
   P.append(z)
  return normalize(P)
 def wire(self):
  b=bytearray(b'BAG1'+uv(len(self.S)))
  for s in self.S:b+=uv(len(s))+s
  for n in self.prior:b+=uv(n)
  b+=uv(len(self.V));I={f:i for i,f in enumerate(self.V)}
  for f in self.V:b+=uv(len(f))+b''.join(uv(x)for x in f)
  for c in self.counts:
   b+=uv(len(c))
   for f,n in sorted(c.items()):b+=uv(I[f])+uv(n)
  return bytes(b)
def bag_read(w):
 assert w[:4]==b'BAG1';C,i=readuv(w,4);S=[];P=[];V=[];A=[]
 for _ in range(C):n,i=readuv(w,i);S.append(w[i:i+n]);i+=n
 for _ in range(C):n,i=readuv(w,i);P.append(n)
 k,i=readuv(w,i)
 for _ in range(k):
  n,i=readuv(w,i);f=[]
  for _ in range(n):x,i=readuv(w,i);f.append(x)
  V.append(tuple(f))
 for _ in range(C):
  n,i=readuv(w,i);c={}
  for _ in range(n):x,i=readuv(w,i);v,i=readuv(w,i);c[V[x]]=v
  A.append(c)
 M=Bag(S,P,A);assert i==len(w)and M.wire()==w;return M

def features(e,L,pair):
 C=Counter((0,l+1)for u,v,l in e);C[(1,0 if L is None else L+1)]+=1
 # Relative shortest-pair evidence, count each pair type present once, not
 # path multiplicities multiplying an already huge feature vector.
 for a,b in pair:C[(2,a+1,b+1)]+=1
 return C

def fit(archive,selected,out,seconds):
 start=perf_counter();M=json.loads(Path(selected).read_text());meta=M['members']['train.jsonl'];raw=list(member_rows(archive,meta));train_sha=member_rows.last_sha;load_s=perf_counter()-start
 S=tuple(sorted({l for e,s,t,y in raw for u,v,l in e}|{y for e,s,t,y in raw}));D=mapping(raw,S);del raw;C=len(S);obs=[];prior=[0]*C;prior2=[0]*C;rows={};bag=[Counter()for _ in S];bag2=[Counter()for _ in S];dep=Counter();desc_refused=0;pair_counts=Counter();amb=0
 t0=perf_counter()
 for e,s,t,y in D:
  L,E,one,pair,desc=path_stats(e,s,t,M['mem_cap']);dep[str(L)]+=1;prior[y]+=1
  if desc is not None:rows.setdefault(desc,[0]*C)[y]+=1
  else:desc_refused+=1
  f=features(e,L,pair);bag[y].update(f)
  if L==2:
   z=pair_observation(e,s,t,y);obs.append(z);prior2[y]+=1;bag2[y].update(f);amb+=len(z.pairs)>1;pair_counts.update(p for p,w in z.pairs)
 controls_s=perf_counter()-t0
 if not obs:raise RuntimeError('no binary observations')
 t0=perf_counter();F0=Lookup(S,prior,rows);B0=Bag(S,prior,bag);B2=Bag(S,prior2,bag2);P0=perf_counter()-t0
 # Fit on binary observations only, one-byte physical lowbit tickets.
 Q,Z=train(S,obs,seconds=max(0.,seconds-(perf_counter()-start)),max_k=8)
 # Full actual checkpoint and controls, decode equality on write; all test unopened.
 Cps={'composition':Q.wire(),'prior':Model(S,Q.base,{}).wire(),'full_lookup':F0.wire(),'full_bag':B0.wire(),'matched_bag':B2.wire()};models={}
 for name,w in Cps.items():
  p=f'{out}.{name}.bin';Path(p).write_bytes(w);models[name]=dict(path=p,bytes=len(w),sha256=sha(w))
 assert Lookup.read(Cps['full_lookup']).wire()==Cps['full_lookup'];assert bag_read(Cps['full_bag']).wire()==Cps['full_bag'];assert bag_read(Cps['matched_bag']).wire()==Cps['matched_bag'];assert decode(Cps['composition']).wire()==Cps['composition']
 before=[Q.base[o.y]for o in obs];after=[Q.probability(o)for o in obs];gain=interval(ratio_bag(after,before,len(Cps['composition'])-len(Cps['prior'])))
 R=dict(scope='official selected TRAIN member only; depth2 subset fit, full train references, no test/valid',world=M['world'],train_sha256=train_sha,train_rows=len(D),train_depths=dict(dep),binary_rows=len(obs),binary_ambiguous=amb,binary_distinct_pairs=len(pair_counts),symbols=C,full_descriptor_rows=len(rows),descriptor_refused=desc_refused,training=Z,fit_paid_gain_bits=gain,models=models,qualifies=bool(Q.rows and gain[0]>0),times=dict(source_parse=load_s,structured_controls=controls_s,control_build=P0,total=perf_counter()-start),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path(out+'.json').write_text(json.dumps(R,indent=2));print(json.dumps(R,sort_keys=True))
if __name__=='__main__':fit(*sys.argv[1:4],float(sys.argv[4]))
