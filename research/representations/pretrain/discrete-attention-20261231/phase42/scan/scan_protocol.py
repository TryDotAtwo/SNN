"""Prospectively frozen paired-token train/test protocol. Corpus syntax only."""
from synchronous_macro import tok,fit,pack,unpack,Grammar,AMBIG
from shared_template_adapter import solve
from pathlib import Path
import argparse,json,time,resource,hashlib
from functools import lru_cache
from collections import Counter

def read_pairs(path):
 rows=[]
 for l in Path(path).read_text().splitlines():
  if not l.strip():continue
  if not l.startswith('IN: ') or ' OUT: ' not in l:raise ValueError('format')
  x,y=l[4:].split(' OUT: ',1)
  rows.append((tuple(x.split()),tuple(y.split())))
 assert rows
 return rows

class Phrases:
 def __init__(self,lits):
  self.lits=lits
 def decode(self,x,exclude=False):
  # Shortest number of phrase indices; tie canonical lex list of phrase inputs.
  N=len(x);best=[None]*(N+1);best[N]=(0,(),())
  for i in reversed(range(N)):
   for j in range(i+1,N+1):
    if exclude and i==0 and j==N:continue
    p=x[i:j];y=self.lits.get(p)
    if y is None or best[j]is None:continue
    v=(1+best[j][0],(p,)+best[j][1],y+best[j][2])
    if best[i]is None or v[:2]<best[i][:2]:best[i]=v
  return None if best[0]is None else best[0][2]

def prune_phrases(T):
 # Earlier retained phrases shorter; subsequent equal/longer phrases cannot
 # be part of this query except its whole literal (if retained).
 L={};P=Phrases(L)
 for x,y in sorted(T.items(),key=lambda a:(len(a[0]),a[0])):
  if P.decode(x)!=y:L[x]=y
 assert all(P.decode(x)==y for x,y in T.items())
 return L

class Nearest:
 def __init__(self,L):
  self.L=L;self.trie={}
  for x in L:
   d=self.trie
   for t in x:d=d.setdefault(t,{})
   d[None]=x
 def decode(self,x):
  if x in self.L:return self.L[x]
  best=None;M=len(x)
  # Trie DP Levenshtein, admissible row-min lower bound.
  def visit(node,row):
   nonlocal best
   if best is not None and min(row)>best[0]:return
   if None in node:
    v=(row[-1],node[None])
    if best is None or v<best:best=v
   for t,sub in node.items():
    if t is None:continue
    r=[row[0]+1]
    for j,q in enumerate(x,1):r.append(min(row[j]+1,r[-1]+1,row[j-1]+int(q!=t)))
    visit(sub,r)
  visit(self.trie,list(range(M+1)))
  return self.L[best[1]] if best is not None else None

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def mem():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def fit_main(inp,out,secs):
 start=time.perf_counter();D=read_pairs(inp);v,T,I=tok(D)
 out=Path(out);out.mkdir(exist_ok=True)
 parse_seconds=time.perf_counter()-start
 (out/'literal.sgm').write_bytes(pack(v,T,[]))
 t=time.perf_counter();L=prune_phrases(T);(out/'phrase.sgm').write_bytes(pack(v,L,[]));phrase_t=time.perf_counter()-t
 G,R=fit(v,T,solve,seconds=max(0,secs-(time.perf_counter()-start)))
 (out/'grammar.sgm').write_bytes(pack(v,G.lits,G.rules))
 V,H=unpack((out/'grammar.sgm').read_bytes());assert V==v and all(H.derive(x)==y for x,y in T.items())
 R.update(rows=len(D),unique_pairs=len(T),vocab=len(v),train_sha256=digest(inp),parse_s=parse_seconds,phrase_s=phrase_t,phrase_wire=(out/'phrase.sgm').stat().st_size,phrase_count=len(L),full_time=time.perf_counter()-start,peak_rss_kib=mem(),grammar_examples_exact=len(T),files={f:digest(out/f)for f in ['literal.sgm','phrase.sgm','grammar.sgm']})
 (out/'fit.json').write_text(json.dumps(R,indent=2));print(json.dumps(R),flush=True)

def eval_main(inp,out):
 D=read_pairs(inp);out=Path(out);R={}
 models={}
 for n in ('literal','phrase','grammar'):
  v,G=unpack((out/(n+'.sgm')).read_bytes());models[n]=(v,G)
 V,L=models['literal'];v,P=models['phrase'];w,G=models['grammar'];assert V==v==w
 I={t:i for i,t in enumerate(V)}
 cases=[(tuple(I.get(t,-1)for t in x),y)for x,y in D]
 A=Nearest(L.lits);B=Phrases(L.lits);C=Phrases(P.lits)
 for n,fn in [('literal_nearest',A.decode),('phrase_full',B.decode),('phrase_pruned',C.decode),('grammar_unique',G.derive)]:
  t=time.perf_counter();c=Counter()
  for x,y in cases:
   z=fn(x)
   if z is None:c['none']+=1
   elif z is AMBIG:c['ambiguous']+=1
   elif tuple(V[q]for q in z)==y:c['exact']+=1
   else:c['wrong']+=1
  assert sum(c.values())==len(cases)
  R[n]=dict(c,seconds=time.perf_counter()-t)
 R.update(rows=len(D),test_sha256=digest(inp),peak_rss_kib=mem())
 (out/'eval.json').write_text(json.dumps(R,indent=2));print(json.dumps(R),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit','eval']);p.add_argument('input');p.add_argument('out');p.add_argument('--seconds',type=float,default=None);a=p.parse_args()
 if a.mode=='fit':assert a.seconds is not None;fit_main(a.input,a.out,a.seconds)
 else:eval_main(a.input,a.out)
