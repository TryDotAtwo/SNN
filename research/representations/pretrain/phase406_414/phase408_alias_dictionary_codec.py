"""Exact joint shared raw-string checkpoint code, no independent role
gain summation. Actual inherited frozen grammar atoms (not TRAIN raw
corpus) reconstructed byte-identically. Alias map selected input-only;
compare ordinary front-coded dictionary control. No prediction claim.
"""
from pathlib import Path
from recovered_portable_role_checkpoint import restore
from phase165_joint_raw_grammar import Gen
from raw_typed_grammar import Grammar
from phase402_raw_observer_panel import encode,blob
from causal_native_package import Reader,finish
from recovered_source_base import u
import pickle,json,time

def roster(T):return u(len(T))+b''.join(blob(encode(r))+blob(a)+blob(b)for r,a,b in T)
def match(w,a,b):return w[len(a):len(w)-len(b)if b else len(w)] if w.startswith(a)and w.endswith(b)and len(w)>len(a)+len(b)else None
def common(a,b):
 n=0
 for x,y in zip(a,b):
  if x!=y:break
  n+=1
 return n

def front(G):
 q=b'GFC1'+blob(G.G.wire())+u(G.reserve)+u(len(G.atoms));prior=b''
 for w,n in G.atoms:
  k=common(prior,w);q+=u(k)+blob(w[k:])+u(n);prior=w
 q+=b''.join(u(x)for t,d in G.rows for x in t+d);return q

def front_read(z):
 R=Reader(z);assert R.raw(4)==b'GFC1';G=Grammar.read(R.blob());reserve=R.uint();A=[];v=b''
 for _ in range(R.uint()):
  k=R.uint();assert k<=len(v);w=v[:k]+R.blob();A.append((w,R.uint()));v=w
 rows=tuple((tuple(R.uint()for _ in G.templates),tuple(R.uint()for _ in range(len(d)+1)))for d in(G.source_delims,G.query_delims));M=Gen(G,rows,A,reserve);finish(R,front(M));return M

def alias(G,T):
 V=tuple(sorted(G.atoms,key=lambda a:(len(a[0]),a[0])));ids={w:i for i,(w,n)in enumerate(V)};z=b'GAX1'+blob(G.G.wire())+roster(T)+u(G.reserve)+u(len(V));stats={'literal':0,'derived':0}
 for i,(w,n)in enumerate(V):
  A=[(b'\0'+blob(w),0)]
  for j,(r,a,b)in enumerate(T):
   y=match(w,a,b)
   if y is not None and y in ids and ids[y]<i:A.append((b'\1'+u(j)+u(ids[y]),1))
  q,k=min(A,key=lambda x:(len(x[0]),x[0]));z+=q+u(n);stats['derived'if k else'literal']+=1
 z+=b''.join(u(x)for t,d in G.rows for x in t+d);return z,stats

def alias_read(z,T):
 R=Reader(z);assert R.raw(4)==b'GAX1';G=Grammar.read(R.blob());assert R.uint()==len(T)
 for r,a,b in T:assert R.blob()==encode(r)and R.blob()==a and R.blob()==b
 reserve=R.uint();A=[]
 for i in range(R.uint()):
  k=R.raw(1)[0]
  if k==0:w=R.blob()
  else:
   assert k==1;j=R.uint();v=R.uint();assert j<len(T)and v<i;_,a,b=T[j];w=a+A[v][0]+b
  n=R.uint();assert n>0;A.append((w,n))
 rows=tuple((tuple(R.uint()for _ in G.templates),tuple(R.uint()for _ in range(len(d)+1)))for d in(G.source_delims,G.query_delims));M=Gen(G,rows,A,reserve);finish(R,alias(M,T)[0]);return M

def main():
 t=time.monotonic();cp,P,G,C,ri,ro=restore(Path('phase394_portable_role_checkpoint.private.bin').read_bytes());D=pickle.loads(Path('phase407_lossless_alias_proposal.private.bin').read_bytes());T=tuple((r,a,b)for r,(a,b)in sorted(D.items()));x,stats=alias(G,T);y=front(G);assert alias_read(x,T).wire()==G.wire()and front_read(y).wire()==G.wire();R=dict(scope='actual frozen inherited grammar joint raw atom dictionary reversible codec with all input-only role alias metadata, ordinary exact front-code control; no full model likelihood or runtime',atoms=len(G.atoms),old_wire_bytes=len(G.wire()),front_control_bytes=len(y),alias_wire_bytes=len(x),alias_roster_bytes=len(roster(T)),alias_entries=stats,alias_saves_vs_old=len(G.wire())-len(x),alias_saves_vs_front=len(y)-len(x),exact_roundtrip=True,seconds=time.monotonic()-t);Path('phase408_alias_dictionary_codec.json').write_text(json.dumps(R,indent=2));Path('phase408_alias_dictionary_codec.private.bin').write_bytes(x);print(json.dumps(R))
if __name__=='__main__':main()
