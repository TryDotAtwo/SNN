"""One frozen official new-world TEST + deterministic nominal symmetry variant.
Only evaluator sees gold q[2]; raw learner gets original serialized edges and
query endpoints. No model selection or adaptation, every input retained.
"""
from pathlib import Path
from raw_graph_role_deploy import RawGraph
from raw_graph_role_fit import offprob
from raw_graph_controls import desc_key
from raw_record_schema import Schema
from big_factor_log_intervals import bounded
from fractions import Fraction as F
from collections import Counter,defaultdict
from time import perf_counter
import zipfile,json,hashlib,sys,resource

def serialize(e,q):
 return tuple(json.dumps(x,ensure_ascii=True,separators=(',',':')).encode()for x in (e,q))
def symmetry(e,q):
 nodes=set(q)
 for u,v,l in e:nodes.add(u);nodes.add(v)
 S=sorted(nodes,key=lambda x:json.dumps(x,ensure_ascii=True,separators=(',',':')))
 if all(type(x)==int for x in S):
  b=max(S)+1;D={x:b+i for i,x in enumerate(S)}
 else:
  # New literal spellings guaranteed distinct and not pre-existing.
  p='__renamed_node__'
  while any(isinstance(x,str)and x.startswith(p)for x in S):p='_ '+p
  D={x:p+str(i)for i,x in enumerate(S)}
 return [[D[u],D[v],l]for u,v,l in reversed(e)],[D[x]for x in q]
def iso(role,e,q,s,t):
 z=role.parse(role.S.split(s),role.Q.split(t))
 if z is None:return False
 E,u,v=z
 if len(E)!=len(e):return False
 for rev in (False,True):
  U={};V={};ok=True
  for (a,b,l),(x,y,r)in zip(e,E):
   if rev:a,b=b,a
   for i,j in ((a,x),(b,y)):
    if i in U and U[i]!=j or j in U.values()and U.get(i)!=j:ok=False
    U[i]=j
   if l in V and V[l]!=r or r in V.values()and V.get(l)!=r:ok=False
   V[l]=r
  a,b=q[::-1]if rev else q
  for i,j in ((a,u),(b,v)):
   if i in U and U[i]!=j or j in U.values()and U.get(i)!=j:ok=False
   U[i]=j
  if ok:return True
 return False
class Stats:
 def __init__(self):self.n=0;self.good=0;self.oov=0;self.R=Counter();self.fallback=0
 def add(self,G,q,y,route):
  p=G.prob(q,y);assert p>0;self.n+=1;self.good+=G.map_known(q)==y;self.oov+=y not in G.C;self.fallback+=q is None;self.R[p.denominator]+=1;self.R[p.numerator]-=1
 def report(self,fee):
  l,u,_=bounded(self.R.items(),F(1,4));return dict(rows=self.n,correct=self.good,known_label_MAP_accuracy=self.good/self.n if self.n else None,OOV=self.oov,fallback=self.fallback,NLL=[str(l),str(u)],NLL_display=list(map(float,(l,u))),paid_display=list(map(float,(l+8*fee,u+8*fee))),bytes=fee)

def main(archive,manifest,out):
 t=perf_counter();F0=json.load(open(manifest));assert hashlib.md5(Path(archive).read_bytes()).hexdigest()=='6aeda25d56251328dcdca0b23b4abe0a'
 for k,h in F0['sources'].items():assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==h
 M={};fee={}
 for name,d in F0['models'].items():
  z=Path(d['path']).read_bytes();assert hashlib.sha256(z).hexdigest()==d['sha']and len(z)==d['bytes'];M[name]=RawGraph(z);fee[name]=len(z)
 C=M['composition'];M['flat']=C;fee['flat']=fee['composition'];M['OFF']=C;fee['OFF']=len(C.off)
 # Frozen checks above precede official TEST first access.
 member='comp_r10_n100_ov/train/rule_11/test.jsonl';Z=zipfile.ZipFile(archive);data=Z.read(member);testsha=hashlib.sha256(data).hexdigest();assert testsha!=F0['train_member_sha']
 rows=data.splitlines();cap=max(1,int(next(z.split()[1]for z in open('/proc/meminfo')if z.startswith('MemAvailable:')))*1024//2//len(rows));R={v:{n:defaultdict(Stats)for n in M}for v in ('original','renamed_reversed')};counts=Counter();times=Counter()
 for line in rows:
  d=json.loads(line);q0=d['query'];e=d['edges'];y=json.dumps(q0[2],ensure_ascii=True,separators=(',',':')).encode();qr=q0[:2];a,b=symmetry(e,qr);Qlaw=[]
  for name,ed,qq in [('original',e,qr),('renamed_reversed',a,b)]:
   s,q=serialize(ed,qq);counts[name+'_isomorphic']+=iso(C.role,ed,qq,s,q)
   v=perf_counter();p,meta=C.law(s,q,cap=cap);times[name+'_composition']+=perf_counter()-v;Qlaw.append(p);L=meta['depth'];D=meta.get('descriptor');rel_oov=bool(D is not None and any(j<0 for w,n in D for j in w));counts[name+'_relation_OOV']+=rel_oov;seen=bool(D is not None and not rel_oov and desc_key(D,C.S)in M['role_lookup'].M.rows)
   counts[name+'_depth_'+str(L)]+=1;groups=('all','depth_'+str(L),'descriptor_seen'if seen else'descriptor_unseen')
   for n,G in M.items():
    v=perf_counter()
    if n=='composition':z,m=p,meta
    elif n=='OFF':z,m=None,{'route':'OFF'}
    elif n=='flat':z,m=G.law(s,q,'flat',cap)
    else:z,m=G.law(s,q,cap=cap)
    times[name+'_'+n]+=perf_counter()-v
    for g in groups:R[name][n][g].add(G,z,y,m['route'])
  counts['composition_exact_symmetry']+=Qlaw[0]==Qlaw[1];counts['composition_both_valid']+=Qlaw[0]is not None and Qlaw[1]is not None
 result={v:{n:{g:r.report(fee[n])for g,r in A.items()}for n,A in B.items()}for v,B in R.items()}
 O=dict(scope='single official rule11 TEST + deterministic node rename and reversed edges, all frozen CP; no adaptation',test_member=member,test_sha=testsha,rows=len(rows),counts=dict(counts),models=F0['models'],aggregate=result,times=dict(times),seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path(out).write_text(json.dumps(O,indent=2));print(json.dumps({v:{n:A['all']for n,A in B.items()}for v,B in result.items()}));print(json.dumps({'counts':dict(counts),'seconds':O['seconds']}))
if __name__=='__main__':main(*sys.argv[1:])
