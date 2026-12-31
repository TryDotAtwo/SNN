"""Portable exact shared-context raw predictor, Aho–Corasick and Moore quotient.
Training and runtime representation are distinct; arrays are native CPU storage, no GPU claim.
"""
import sys,math,json,time,struct,collections,hashlib
from pathlib import Path
import numpy as np
DOC=256
def parse_old(cp):
 tree=cp[:4]==b'SBT1';p=4 if tree else 0
 if tree:n=struct.unpack_from('<I',cp,p)[0];p+=4
 else:n=len(cp)
 b=cp[p:p+n];p+=n;assert b[:6]==b'SBN1\x00\x00';root=bytes(b[6:261]);v=struct.unpack_from('<I',b,261)[0];s=265;rs={}
 for _ in range(v):
  c,q=struct.unpack_from('<HB',b,s);s+=3;i,k=divmod(c,255);ctx=b'' if i==256 else bytes([i]);rs.setdefault(ctx,{})[k]=q
 assert b[s:]==bytes(4)
 if tree:
  v=struct.unpack_from('<I',cp,p)[0];p+=4
  for _ in range(v):
   c,k=struct.unpack_from('<HB',cp,p);p+=3;i,h=divmod(c,255);ctx=bytes([i])+cp[p:p+k];p+=k;q=cp[p];p+=1;rs.setdefault(ctx,{})[h]=q
 assert p==len(cp);return root,rs
def parse(cp):
 if cp[:4]!=b'CGM1':return parse_old(cp)
 root=cp[4:259];n=struct.unpack_from('<I',cp,259)[0];p=263;group={}
 for _ in range(n):
  v=cp[p];p+=1
  if v>=128:v=(v&127)|(cp[p]<<7);p+=1
  k=v//2;ctx=cp[p:p+k];p+=k
  if v%2:r=1
  else:r=cp[p];p+=1
  assert ctx not in group and r>0;rr={}
  for _ in range(r):
   a,b=cp[p:p+2];p+=2;assert a not in rr and a<255 and b>0;rr[a]=b
  group[ctx]=rr
 assert p==len(cp) and min(root)>0;return root,group
def slow(root,group,h):
 q=list(root)
 if not h:
  for p,v in group.get(b'',{}).items():q[p]=v
 else:
  for k in range(1,min(255,len(h))+1):
   for p,v in group.get(bytes(reversed(h[-k:])),{}).items():q[p]=v
 return bytes(q)
def bitpath(y):
 h=1;a=[]
 for j in range(7,-1,-1):
  b=(y>>j)&1;a.append((h-1,b));h=2*h+b
 return a
PATH=[bitpath(y) for y in range(256)]
def numerators(q):
 z=[1]
 for d in range(8):
  w=[]
  for i,p in enumerate(z):
   k=q[(1<<d)+i-1];w.extend((p*(256-k),p*k))
  z=w
 assert sum(z)==1<<64 and min(z)>0;return z
def compile_ac(root,group):
 st=time.perf_counter();nxt=[{}];rows=[{}]
 for key,r in group.items():
  if not key:continue
  u=0
  for x in reversed(key):
   if x not in nxt[u]:nxt[u][x]=len(nxt);nxt.append({});rows.append({})
   u=nxt[u][x]
  rows[u]=r
 n=len(nxt);width=np.uint16 if n<=65536 else np.uint32;go=np.zeros((n,256),width);fail=np.zeros(n,width);q=np.empty((n,255),np.uint8);q[0]=list(root);Q=collections.deque()
 for x,u in nxt[0].items():go[0,x]=u;Q.append(u)
 while Q:
  u=Q.popleft();f=int(fail[u]);go[u]=go[f];q[u]=q[f]
  for p,v in rows[u].items():q[u,p]=v
  for x,v in nxt[u].items():go[u,x]=v;fail[v]=go[f,x];Q.append(v)
 def classify(keys):
  tab={};out=[];rep=[]
  for i,k in enumerate(keys):
   if k not in tab:tab[k]=len(tab);rep.append(i)
   out.append(tab[k])
  return np.array(out,np.int64),rep
 cl,rep=classify(v.tobytes() for v in q);output_classes=len(rep);steps=0
 while True:
  c,r=classify((int(cl[i]),cl[go[i]].tobytes()) for i in range(n));steps+=1
  if len(r)==len(rep):cl,rep=c,r;break
  cl,rep=c,r
 k=len(rep);wid=np.uint16 if k<=65536 else np.uint32;g=cl[go[rep]].astype(wid)
 z=q[rep].copy();outidx,outr=classify(v.tobytes() for v in z);owid=np.uint16 if len(outr)<=65536 else np.uint32;outidx=outidx.astype(owid);oq=z[outr].copy()
 assert np.array_equal(cl[go],g[cl]) and np.array_equal(q,oq[outidx[cl]])
 bos=slow(root,group,b'')
 return dict(go=g,oq=oq,out=outidx,root=int(cl[0]),bos=bos),dict(original_states=n,output_vector_classes=output_classes,quotient_states=k,distinct_quotient_output_vectors=len(outr),refinement_steps=steps,raw_table_bytes=go.nbytes+q.nbytes,quotient_payload_bytes=g.nbytes+oq.nbytes+outidx.nbytes+len(bos),compile_sec=time.perf_counter()-st)
def evalac(model,raw):
 go=model['go'];oq=model['oq'];out=model['out'];root=model['root'];bos=bytes(model['bos']);cnt=[0]*256;state=root
 st=time.perf_counter()
 for i,y in enumerate(raw):
  if i%DOC==0:state=root;q=bos
  else:q=oq[out[state]]
  for p,b in PATH[y]:
   k=int(q[p]);cnt[k if b else 256-k]+=1
  state=int(go[state,y])
 return cnt,time.perf_counter()-st
def check(cp,raw):
 root,group=parse(cp);m,z=compile_ac(root,group);s=m['root'];prefix=b'';norm=0
 for y in raw[:DOC]:
  a=slow(root,group,prefix);q=m['bos'] if not prefix else m['oq'][m['out'][s]].tobytes();assert a==q;numerators(q);norm+=1
  s=int(m['go'][s,y]);prefix+=bytes([y])
 cnt,sec=evalac(m,raw);print(json.dumps(dict(kind='COMPILE',stats=z,exact_all_byte_control=norm,counts=cnt,score_sec=sec,bits=math.fsum(c*(8-math.log2(i)) for i,c in enumerate(cnt) if i),sha256=hashlib.sha256(cp).hexdigest())),flush=True)
if __name__=='__main__':check(Path(sys.argv[1]).read_bytes(),Path(sys.argv[2]).read_bytes())

