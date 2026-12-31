"""Safe domain-extending onward transducer topology births by compatible
residual-state union, independent/shared finite-map roots both admissible."""
import time,itertools,hashlib,gzip
from collections import defaultdict,Counter
from dataclasses import replace
import pretrain_native_shared_normalizer_deploy_20261231 as D
def compatible(a,b,overlap):
 f,C=a;g,E=b
 if f is not None and g is not None and f!=g:return None
 same=0
 for x,y in E.items():
  if x in C:
   if C[x]!=y:return None
   same+=1
 if overlap and not same and not(f is not None and g is not None):return None
 # Proxy structural saved entries, not actual compressed bytes.
 return same+int(f is not None and g is not None)
def merge_forest(maps,providers,overlap=True,seconds=float('inf')):
 start=time.perf_counter();maps,P=D.dedup(maps,providers);T=D.Trie();roots=[T.compile(m) for m in maps]
 old=T.states;levels=defaultdict(list);depth=[]
 for i,(f,C) in enumerate(old):
  d=max((depth[j]+1 for a,o,j in C),default=0);depth.append(d);levels[d].append(i)
 new=D.Trie();remap={};counts=Counter()
 for d,I in sorted(levels.items()):
  groups=[];G=[]
  for i in I:
   f,C=old[i];v=(f,{a:(o,remap[j]) for a,o,j in C});take=None;best=-1
   if time.perf_counter()-start<seconds:
    for k,z in enumerate(groups):
     score=compatible(v,z,overlap);counts['pair_checks']+=1
     if score is not None and score>best:best=score;take=k
   if take is None:groups.append(v);G.append([i])
   else:
    g,E=groups[take];groups[take]=(f if g is None else g,E|v[1]);G[take].append(i);counts['unions']+=1
  # States all reference earlier depths. Hash-cons identical full rows.
  for (f,C),I0 in zip(groups,G):
   z=(f,tuple((a,o,j) for a,(o,j) in sorted(C.items())));k=new.ids.get(z)
   if k is None:k=len(new.states);new.ids[z]=k;new.states.append(z)
   for i in I0:remap[i]=k
 nr=[(p,remap[i]) for p,i in roots];blob=new.raw(nr)
 # Every finite observed pair independently verifies exact unchanged law.
 r=D.Reader(blob);M=D.readforest(r);assert r.i==len(r.w)
 pairs=0
 for m,z in zip(maps,M):
  for x,y in m.items():assert z.get(x)==y;pairs+=1
 return blob,P,M,dict(old_states=len(old),new_states=len(new.states),old_edges=sum(len(x[1]) for x in old),
    new_edges=sum(len(x[1]) for x in new.states),old_roots=len(roots),verified_pairs=pairs,overlap=overlap,
    wall_s=time.perf_counter()-start,complete=time.perf_counter()-start<seconds,**counts)
def graphwire(blob,P):
 if not P:return b''
 w=b'UNR1T'+blob+D.uv(len(P))+b''.join(p.wire() for p in sorted(P,key=lambda x:x.role));z=b'UZ1'+gzip.compress(w,mtime=0)
 return min((w,z),key=lambda x:(len(x),x))
def score(data,pack,overlap=True,seconds=float('inf')):
 import pretrain_native_shared_normalizer_learner_20261231 as L
 start=time.perf_counter();blob,P,M,info=merge_forest(pack['maps'],pack['providers'],overlap,seconds);out=[];details={};raw=0.
 for p in P:
  Y=tuple(D.predict(p,r[:p.role],M) for r in data.fields);g,v,a,h=data.fitgate(p.role,Y);out.append(replace(p,gate=g));raw+=v
  details[p.role]=dict(raw=v,active=a,hits=h,gate=g)
 w=graphwire(blob,out);dec=D.Model(w);assert len(dec.P)==len(out)
 # Actual opaque strings accepted outside old domain; count on *every
 # observed operand symbol*, no known Unicode validation.
 oldmaps,oldP=D.dedup(pack['maps'],pack['providers']);alphabet=set(t for row in data.toks for x in row for t in x)
 extended=[]
 for m,z in zip(oldmaps,M):
  n=sum(x not in m and z.get(x) is not None for x in alphabet);extended.append(n)
 info.update(observed_lexemes=len(alphabet),newly_accepted_observed_lexemes=extended,score_wall_s=time.perf_counter()-start)
 return dict(wire=w,raw=raw,net=raw-len(w)*8*L.LN2,detail=details,meta=info,
    providers=out,blob=blob,maps=pack['maps'])
