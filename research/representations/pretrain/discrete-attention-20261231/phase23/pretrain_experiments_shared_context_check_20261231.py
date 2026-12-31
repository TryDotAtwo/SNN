"""Independent exact brute local ticket + antichain oracle on small document."""
import sys,struct,subprocess,json,tempfile,collections,math
from pathlib import Path
from fractions import Fraction as F
from shared_decode import parse,slow,PATH,DOC

def gsize(c,r):
 if not r:return 0
 z=2*len(c)+(r==1)
 return len(c)+(1 if z<128 else 2)+(r!=1)+2*r
def pack(root,g):
 v=bytearray(b'CGM1'+bytes(root)+struct.pack('<I',len(g)))
 for c,r in sorted(g.items()):
  z=2*len(c)+(len(r)==1)
  if z>=128:v.extend(((z&127)|128,z>>7))
  else:v.append(z)
  v.extend(c)
  if len(r)!=1:v.append(len(r))
  for p,q in sorted(r.items()):v.extend((p,q))
 return bytes(v)
def prob(raw,root,g):
 v=1
 for i,y in enumerate(raw):
  q=slow(root,g,raw[i-i%DOC:i])
  for p,b in PATH[y]:v*=q[p] if b else 256-q[p]
 return v
def local(raw,root,g,c,idx):
 # root None; BOS b''; real suffix c nonempty.
 inherited=list(root);cur=list(root)
 if c is not None and c:
  for k in range(1,len(c)):
   for p,q in g.get(c[:k],{}).items():inherited[p]=q
 cur=inherited.copy()
 if c is not None:
  for p,q in g.get(c,{}).items():cur[p]=q
 n=collections.defaultdict(lambda:[0,0])
 for i in idx:
  h=raw[i-i%DOC:i][::-1];actual=slow(root,g,raw[i-i%DOC:i])
  for p,b in PATH[raw[i]]:
   if c is None:
    shadow=(not h and p in g.get(b'',{})) or any(p in g.get(h[:k],{}) for k in range(1,len(h)+1))
   elif not c:shadow=False
   else:shadow=any(p in g.get(h[:k],{}) for k in range(len(c)+1,len(h)+1))
   if not shadow:
    assert actual[p]==cur[p];n[p][b]+=1
 def power(q,a,b):return (256-q)**a*q**b
 ratio=F(1);G=[]
 for p,(a,b) in n.items():
  best=max((power(q,a,b),-q) for q in range(1,256))[0]
  if c is None:ratio*=F(best,power(root[p],a,b));continue
  ratio*=F(power(inherited[p],a,b),power(cur[p],a,b));G.append(F(best,power(inherited[p],a,b)))
 if c is None:return ratio
 G=sorted((a for a in G if a>1),reverse=True);prior=gsize(c,len(g.get(c,{})));best=F(2)**(8*prior)*ratio
 for k,t in enumerate(G,1):
  ratio*=t;best=max(best,ratio*F(2)**(8*(prior-gsize(c,k))))
 return best
def oracle(raw,root,g):
 occ={};pos=list(range(len(raw)))
 for i in pos:
  h=raw[i-i%DOC:i][::-1]
  for k in range(1,len(h)+1):occ.setdefault(h[:k],[]).append(i)
 rep=collections.defaultdict(list)
 for c,ii in occ.items():rep[tuple(ii)].append(c)
 menu={c for c in g if c}
 for v in rep.values():
  v.sort(key=len);menu.add(v[0])
  for i,c in enumerate(v[:-1]):
   if c in g:menu.add(v[i+1])
 children=collections.defaultdict(list);children[None].append(b'')
 for c in menu:
  p=c[:-1]
  while p and p not in menu:p=p[:-1]
  children[p or None].append(c)
 def rec(c):
  idx=pos if c is None else ([i for i in pos if not i%DOC] if not c else occ.get(c,[]));v=F(1)
  for t in children[c]:v*=rec(t)
  return max(F(1),v,local(raw,root,g,c,idx))
 return rec(None),len(menu)+2
def run(bin):
 raw=(b'abracadabra\n'*DOC)[:DOC];root=bytes([128])*255;groups={b'':{0:10},b'a':{0:50,1:20},b'ba':{0:60,7:80},b'zz':{9:99}}
 cp=pack(root,groups);gold,n=oracle(raw,root,groups)
 with tempfile.TemporaryDirectory() as d:
  p=Path(d);(p/'raw').write_bytes(raw);(p/'old').write_bytes(cp)
  s=json.loads(subprocess.check_output([bin,'sweep',str(p/'raw'),str(p/'old'),str(p/'new'),'9330','90'],text=True));new=(p/'new').read_bytes();r,g=parse(new);v=F(prob(raw,r,g),prob(raw,root,groups))*F(2)**(8*(len(cp)-len(new)))
  assert v==gold,(v,gold,s)
  st=json.loads(subprocess.check_output([bin,'score',str(p/'raw'),str(p/'new')],text=True));x=math.prod(i**z for i,z in enumerate(st['counts']) if i);assert x==prob(raw,r,g)
  print(json.dumps(dict(type='CONTROL',exact_antichain_objective_equal=True,exact_native_factor_ledger=True,oracle_contexts=n,native_candidate_nodes=s['candidate_context_nodes'],old_wire=len(cp),new_wire=len(new),model_edited=s['edits'])))
def branch_control(bin):
 raw=(b'AB'*DOC)[:DOC]
 g={b'':{0:111},b'A':{1:80},b'BA':{0:50},b'zz':{7:200}}
 n=collections.defaultdict(lambda:[0,0])
 for i,y in enumerate(raw):
  h=raw[i-i%DOC:i][::-1]
  for p,b in PATH[y]:
   shadow=(not h and p in g.get(b'',{})) or any(p in g.get(h[:k],{}) for k in range(1,len(h)+1))
   if not shadow:n[p][b]+=1
 root=bytearray([128]*255)
 for p,(a,b) in n.items():root[p]=-max(((256-q)**a*q**b,-q) for q in range(1,256))[1]
 cp=pack(root,g);gold,n=oracle(raw,root,g)
 with tempfile.TemporaryDirectory() as d:
  p=Path(d);(p/'raw').write_bytes(raw);(p/'old').write_bytes(cp)
  s=json.loads(subprocess.check_output([bin,'sweep',str(p/'raw'),str(p/'old'),str(p/'new'),'9330','90'],text=True));new=(p/'new').read_bytes();r,z=parse(new);v=F(prob(raw,r,z),prob(raw,root,g))*F(2)**(8*(len(cp)-len(new)))
  assert v==gold and s['edits']>1,(s,v==gold)
  print(json.dumps(dict(type='BRANCH_CONTROL',exact_multi_context_antichain_objective_equal=True,edits=s['edits'],group_births=s['group_births'],group_deaths=s['group_deaths'],old_wire=len(cp),new_wire=len(new))))
if __name__=='__main__':run(sys.argv[1]);branch_control(sys.argv[1])
