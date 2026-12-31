"""Independent exact rational reference for TAP1/TAP2. No model fitting data."""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict
from hashlib import sha256
import json,random,struct,sys,subprocess,tempfile,os

def boundaries(raw):
 raw.decode("utf-8")
 return [b&192!=128 for b in raw]

def occurrences(raw,bd,tokens):
 out=[[] for _ in raw]
 for t in range(len(raw)):
  if not bd[t]:continue
  for j,w in enumerate(tokens):
   w.decode("utf-8")
   if raw.startswith(w,t):out[t].append((min(len(raw),t+len(w)),j,False))
   elif len(raw)-t<len(w) and w.startswith(raw[t:]):
    out[t].append((len(raw),j,True))
 return out

def direct(raw,p,q,tokens,gates,return_paths=False):
 # gates[q]=(u8 gate, {id: normalized exact ticket probability})
 bd=boundaries(raw);o=occurrences(raw,bd,tokens);T=len(raw)
 a=[F(0)]*(T+1);a[0]=F(1);e=[[]for _ in raw]
 for t in range(T):
  g,tickets=gates.get(q[t],(0,{})) if bd[t] else (0,{})
  if g:
   assert 0<g<256 and sum(tickets.values())==1 and min(tickets.values())>0
  f=1-F(g,256);a[t+1]+=a[t]*f;e[t].append((t+1,f))
  for end,j,_ in o[t]:
   if j not in tickets:continue
   w=F(g,256)*tickets[j]
   for u in range(t,end):w/=p[u]
   a[end]+=a[t]*w;e[t].append((end,w))
 if not return_paths:return a[T]
 def enum(t):
  if t==T:return [F(1)]
  return [w*z for end,w in e[t] for z in enum(end)]
 z=enum(0);assert sum(z)==a[T]
 return a[T],max(z),len(z)

def sparse(raw,p,q,tokens,key,j,g):
 bd=boundaries(raw);o=occurrences(raw,bd,tokens);L=[]
 for t in range(len(raw)):
  if q[t]!=key:continue
  for end,token,censored in o[t]:
   if token!=j:continue
   cov=sum(bd[u] and q[u]==key for u in range(t,end))
   inv=F(1)
   for u in range(t,end):inv/=p[u]
   L.append((t,end,cov,inv))
 N=sum(a and b==key for a,b in zip(bd,q))
 c=sum(v[2] for v in L);m=len(L);u=max(0,N-c)
 cap=0 if not m else min(255,(256*m+m+u-1)//(m+u))
 f=1-F(g,256);z=[F(1)]
 for i,(t,end,cov,inv) in enumerate(L):
  pred=sum(ee<=t for _,ee,_,_ in L[:i])
  assert i==0 or end>=L[i-1][1]
  z.append(z[-1]+z[pred]*F(g,256)*inv/f**cov)
 return f**N*z[-1],cap

def component_score(raw,p,q,tokens,gates):
 # Exact factor decomposition for a fixed active map. A union over all candidate
 # supports provides safe components for every selection in that union.
 bd=boundaries(raw);o=occurrences(raw,bd,tokens)
 par={k:k for k in gates}
 def find(x):
  while par[x]!=x:x=par[x]
  return x
 def union(a,b):
  if a in par and b in par:par[find(a)]=find(b)
 for t in range(len(raw)):
  if not bd[t] or q[t] not in gates:continue
  _,a=gates[q[t]]
  for end,j,_ in o[t]:
   if j not in a:continue
   for u in range(t,end):
    if bd[u]:union(q[t],q[u])
 groups=defaultdict(dict)
 for k,a in gates.items():groups[find(k)][k]=a
 z=F(1)
 for a in groups.values():z*=direct(raw,p,q,tokens,a)
 return z,len(groups)

def decode(blob):
 if blob[:4]!=b"TAP2":return blob,{},-1
 p=4
 def u(n):
  nonlocal p
  assert p+n<=len(blob)
  a=int.from_bytes(blob[p:p+n],"little");p+=n;return a
 def var():
  v=0;k=0
  while True:
   x=u(1);v|=(x&127)<<k
   if x<128:
    assert k==0 or x>0
    return v
   k+=7;assert k<64
 def raw(n):
  nonlocal p
  assert p+n<=len(blob)
  x=blob[p:p+n];p+=n;return x
 def tok():
  x=raw(var());assert x;x.decode("utf-8");return x
 inner=raw(u(4));mode=u(1);m=u(2);r={}
 def install(q,g,w):
  assert q not in r and 0<g<256;r[q]=(g,w)
 if mode==0:
  for _ in range(m):q=var();g=u(1);install(q,g,tok())
 elif mode in (1,2):
  w=[tok()for _ in range(var())];assert len(set(w))==len(w)
  if mode==1:
   for _ in range(m):
    q=var();g=u(1);j=var();assert j<len(w);install(q,g,w[j])
  else:
   for q in range(var()):
    j=var()
    if j:assert j<=len(w);install(q,u(1),w[j-1])
 else:raise AssertionError(mode)
 assert len(r)==m and p==len(blob)
 return inner,r,mode

def interval(a):
 return F.from_float(a["lo_m"])*F(2)**a["lo_e"],F.from_float(a["hi_m"])*F(2)**a["hi_e"]

def generic():
 rng=random.Random(20261231);tokens=[x.encode()for x in ["a","b","aa","ab","ba","é","aé","éa","aba","aaé","ébb"]]
 sparse_checks=path_checks=gate_checks=component_checks=component_parts=censored=0
 for i in range(96):
  raw="".join(rng.choice("abé")for _ in range(rng.randint(1,7))).encode()
  p=[F(rng.randint(1,7),8)for _ in raw];q=[rng.randrange(3)for _ in raw];bd=boundaries(raw)
  censored+=sum(z for r in occurrences(raw,bd,tokens)for _,_,z in r)
  rules={}
  for k in range(3):
   if rng.randrange(2):rules[k]=(rng.randrange(1,256),{rng.randrange(len(tokens)):F(1)})
  a,v,n=direct(raw,p,q,tokens,rules,True);assert a>=v and n>=1;path_checks+=1
  z,c=component_score(raw,p,q,tokens,rules);assert z==a;component_checks+=1;component_parts+=c
  key=rng.randrange(3);j=rng.randrange(len(tokens));g=rng.randrange(1,256)
  s,cap=sparse(raw,p,q,tokens,key,j,g)
  assert s==direct(raw,p,q,tokens,{key:(g,{j:F(1)})});sparse_checks+=1
  # Verify the whole omitted grid is nonincreasing in gate for each fixture.
  old=F(1) if cap==0 else sparse(raw,p,q,tokens,key,j,cap)[0]
  for g in range(cap+1,256):
   z,_=sparse(raw,p,q,tokens,key,j,g);assert z<=old;old=z;gate_checks+=1
 # Proper all-path mass differs from max latent path on ambiguous tokenization.
 a,v,n=direct(b"aaa",[F(1,4)]*3,[0]*3,[b"a",b"aa"],{0:(128,{0:F(1,2),1:F(1,2)})},True)
 assert a>v and n>1
 return dict(path_checks=path_checks,sparse_checks=sparse_checks,omitted_gate_checks=gate_checks,component_checks=component_checks,component_parts=component_parts,censored_edges=censored,ambiguous={"relative":str(a),"viterbi_relative":str(v),"latent_paths":n})

def executable(exe):
 # Manufactured causal state = previous raw byte/layout, with overlapping
 # UTF8 chunks and a strict terminal prefix; no old model data.
 raw=("!aébcd"*36+"!aé").encode()
 q=[0 if t==0 else int(raw[t-1]) for t in range(len(raw))]
 bd=boundaries(raw);p=[F(1,16)]*len(raw)
 tokens=[x.encode()for x in ["aéb","!aéb","bc","bcd","cd","d!","!a","aé","abc","ébc"]]
 with tempfile.TemporaryDirectory()as d:
  def put(name,x):
   path=d+"/"+name;open(path,"wb").write(x);return path
  a=put("raw",raw);e=put("events",struct.pack("<Q",len(raw))+b"".join(struct.pack("<IBdd",x,y,float(z),float(z))for x,y,z in zip(q,bd,p)))
  pl=put("proposal",struct.pack("<I",len(tokens))+b"".join(struct.pack("<II",len(w),1)+w for w in tokens))
  inner=b"UAP1manufactured";ip=put("inner",inner)
  cp=d+"/model";res=d+"/result"
  proc=subprocess.run([exe,a,e,pl,ip,res,cp,"10","10000"],capture_output=True,check=True)
  r=json.load(open(res));z=open(cp,"rb").read();base,rr,mode=decode(z)
  assert base==inner and len(z)==r["total_bytes"] and len(rr)==r["rules"]>0
  rules={k:(g,{tokens.index(w):F(1)})for k,(g,w)in rr.items()}
  exact=direct(raw,p,q,tokens,rules);a,b=interval(r["raw_score"]);assert a<=exact<=b
  assert exact>2**(8*(len(z)-len(inner))) and a>2**(8*(len(z)-len(inner)))
  return dict(bytes=len(raw),model_bytes=len(z),added=len(z)-len(inner),mode=mode,rules=len(rr),exact_in_enclosure=True,actual_paid_positive=True,gate_tests=r["gate_tests"],gate_pruned=r["gate_pruned"])
if __name__=="__main__":
 print(json.dumps({"generic":generic(),"compiled":executable(sys.argv[1]) if len(sys.argv)>1 else None},sort_keys=True))
