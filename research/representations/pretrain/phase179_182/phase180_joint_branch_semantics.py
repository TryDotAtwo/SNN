"""Actual source finite tied event-operation proposals under ALL latent parses.
NumPy long-double ranking only, no certified acceptance until independent
positive interval `joint_latent_parse` replay. Event inventory from actual
Grammar; no internal answer labels or ontology. Input marginal immutable.
"""
from pathlib import Path
from collections import defaultdict,Counter
from fractions import Fraction
from raw_typed_grammar import Grammar
from raw_typed_answer import Bare,AnswerRow,AnswerStats,compact_answer_wire
from raw_lexical_odds import read_frames,put,get
from phase167_adaptive_raw_grammar import Adaptive
from phase171_joint_answer_train import gwire,joint
from phase165_joint_raw_grammar import blob
import sys,json,time,resource,struct,math
import numpy as np

def inventory(G):
 A=[]
 for j in range(2):
  A.extend((('grammar',j),('baseline',j),('stop',j)))
  for t,q in enumerate(G.templates):
   A.append(('template',j,t))
   for s in range(len(q.namespaces)):A.extend((('raw',j,t,s),('atom',j,t,s)))
  for d in range(len(G.source_delims if j==0 else G.query_delims)):A.append(('delimiter',j,d))
 # Explicit finite event classes; atom byte identities ignored only in
 # this offered abstraction, not a general impossibility claim.
 return tuple((e,k)for e in A for k in (0,1)) # set1 or toggle

def gate_state(X,event,index):
 j=index.get(event)
 if j is None:return X
 a,b=j;Y=X.copy();Y[a,1]=X[a].sum();Y[a,0]=0;Y[b]=X[b,::-1];return Y

def canonical_baseline(M,w,j,ini,index):
 # Completed raw field only; no gold answer or future bytes. Execute the
 # same explicit event semantics on the deterministic canonical parse.
 v=gate_state(ini,('baseline',j),index)
 for block,d in M.G.blocks(w,bool(j)):
  k,A=M.G.parse(block);v=gate_state(v,('template',j,k),index)
  for slot,a in enumerate(A):
   v=gate_state(v,('atom' if a in M.counts else 'raw',j,k,slot),index)
  if d:v=gate_state(v,('delimiter',j,d-1),index)
 return gate_state(v,('stop',j),index)

def field(M,w,j,logs,ini,lam,length,index):
 n=len(w);H=len(ini);zero=np.zeros((H,2),dtype=np.longdouble);B=np.zeros((n+1,H,2),dtype=np.longdouble);B[0]=lam*gate_state(ini,('grammar',j),index);A=M.matches(w);rr=np.longdouble(M.reserve)/M.total;W={r:np.longdouble(r)/M.total for _,r in M.atoms};t,d=M.rows[j];TT=np.array(t,dtype=np.longdouble)/sum(t);DD=np.array(d,dtype=np.longdouble)/sum(d);DW=tuple(M.G.tok.words[k]for k in (M.G.source_delims if j==0 else M.G.query_delims));S=[]
 for q in M.G.templates:
  op=[]
  for k,a in enumerate(q.anchors):
   if k:op.append(None)
   op.append(a)
  S.append((op,np.zeros((len(op)+1,n+1,H,2),dtype=np.longdouble),np.zeros((len(op),H,2),dtype=np.longdouble)))
 def inv(p,q):return np.exp2(logs[q]-logs[p])
 for i in range(n+1):
  v=zero.copy()
  for k,(ops,V,C)in enumerate(S):
   V[0,i]+=gate_state(B[i],('template',j,k),index)*TT[k]
   slot=0
   for h,a in enumerate(ops):
    x=V[h,i]
    if a is not None:
     if w.startswith(a,i):q=i+len(a);V[h+1,q]+=x*inv(i,q)
    else:
     C[h]=C[h]*np.longdouble(.5)+gate_state(x,('raw',j,k,slot),index)*rr;V[h+1,i]+=C[h]*np.longdouble(.5)
     for q,r in A[i]:V[h+1,q]+=gate_state(x,('atom',j,k,slot),index)*W[r]*inv(i,q)
     slot+=1
   v+=V[-1,i]
  if i==n:out=gate_state(v,('stop',j),index)*DD[0]+(1-lam)*canonical_baseline(M,w,j,ini,index)*length
  else:
   for k,a in enumerate(DW):
    if w.startswith(a,i):q=i+len(a);B[q]+=gate_state(v,('delimiter',j,k),index)*DD[k+1]*inv(i,q)
 total=out.sum(axis=1);assert np.all(np.isfinite(total))and np.all(total>0);return out/total[:,None],float(np.max(total)/np.min(total))

def fit_heads(p,y,A,counts):
 # Two proper finite output rows; source numerical concave proposal.
 # Quantile rate precision from actual frame count; final exact scorer separate.
 N=len(y);p=np.asarray(p,dtype=float);y=np.asarray(y,dtype=float);a=np.array([np.mean(y),np.mean(y)]);w=np.stack((1-p,p),axis=1);last=-np.inf
 for t in range(N):
  v=np.clip(w@a,np.finfo(float).tiny,1-np.finfo(float).eps);r=w*a[None,:]/v[:,None];s=w*(1-a)[None,:]/(1-v[:,None]);a1=(r*y[:,None]).sum(axis=0);b1=(s*(1-y)[:,None]).sum(axis=0);u=np.divide(a1,a1+b1,out=a.copy(),where=(a1+b1)>0);u=np.clip(u,0,1)
  q=w@u;l=float(np.sum(np.log2(np.where(y>0,np.maximum(q,np.finfo(float).tiny),np.maximum(1-q,np.finfo(float).tiny)))))
  if l<=last:break
  if np.max(abs(u-a))<=1/(N*(N+1)):a=u;break
  a=u;last=l
 scales={N,1};m=127
 while m<N:scales.add(m);m=128*(m+1)-1
 rows=[]
 for v in a:
  R={AnswerRow(1,tuple((i,c)for i,c in enumerate(counts)if c))}
  for n in scales:
   R.add(AnswerRow(1,tuple((i,c)for i,c in enumerate((round(n*(1-v)),round(n*v)))if c)))
  rows.append(tuple(R))
 return rows

def event_wire(e,k):
 tag={'grammar':0,'baseline':1,'stop':2,'template':3,'raw':4,'atom':5,'delimiter':6}[e[0]];return bytes((tag,k))+b''.join(put(i)for i in e[1:])
def wire(P,gate,G,A,e,k,R):return b'JXL2'+blob(P)+put(gate[0])+put(gate[1])+blob(gwire(G))+blob(event_wire(e,k))+put(len(A))+b''.join(blob(w)for w in A)+b''.join(blob(compact_answer_wire(r,len(A)))for r in R)

def run(inp,ans,seconds):
 t=time.perf_counter();I,Y=read_frames(inp,ans);A=tuple(sorted(set(Y)));assert len(A)==2 # initial actual binary answer assay, generic head extension elsewhere
 G=Grammar.read(Path('phase160_grammar_13.private.bin').read_bytes());P=Path('phase166_joint_input_ppm.private.bin').read_bytes();gate=tuple(json.load(open('phase170_ppm_reserve_grammar.json'))['best']['rate']);p0=4;V=[]
 for _ in range(6):v,p0=get(P,p0);V.append(v)
 L=((V[2],V[3]),(V[4],V[5]));lam=np.longdouble(gate[0])/gate[1];R=inventory(G);index={e:(i,i+1)for i,(e,k)in enumerate(R)if k==0};H=len(R);M=Adaptive(G);ledger=Path('phase170_ppm_byte.private.bin').read_bytes();pos=12;post=[];maxspread=1.;n=0
 for f in I:
  if time.perf_counter()-t>seconds:break
  state=np.zeros((H,2),dtype=np.longdouble);state[:,0]=1
  for j,k in enumerate(('source','query')):
   w=f[k];rows=list(struct.iter_unpack('<QqQq',ledger[pos:pos+32*len(w)]));pos+=32*len(w);l=np.array([np.log2(np.longdouble(a))+b for a,b,c,d in rows],dtype=np.longdouble);logs=np.concatenate((np.zeros(1,dtype=np.longdouble),np.cumsum(l)));a,b=L[j];length=np.longdouble(a)/(a+b)*(np.longdouble(b)/(a+b))**len(w);state,s=field(M,w,j,logs,state,lam,length,index);maxspread=max(maxspread,s);M.update(w,j)
  post.append(np.array(state[:,1],dtype=float));n+=1
 if n!=len(I):return dict(status='deferred',frames=n,events=H,seconds=time.perf_counter()-t,maxspread=maxspread),None
 assert pos==len(ledger);Q=np.stack(post).T;y=np.array([A.index(w)for w in Y]);counts=[sum(y==i)for i in range(2)];B=Bare(A,AnswerRow(1,tuple((i,int(c))for i,c in enumerate(counts))));basecp=joint(P,gate,G,B.wire());base=sum(math.log2(float(B.default.prob(A,w)))for w in Y)-8*len(basecp);best=None;offers=0
 for j,p in enumerate(Q):
  heads=fit_heads(p,y,A,[int(c)for c in counts])
  for a in heads[0]:
   for b in heads[1]:
    ra=np.array([float(a.prob(A,w))for w in A]);rb=np.array([float(b.prob(A,w))for w in A]);q=(1-p)*ra[y]+p*rb[y];z=wire(P,gate,G,A,*R[j],(a,b));s=float(np.sum(np.log2(q)))-8*len(z)-base;offers+=1
    if best is None or s>best[0]:best=(s,j,z,a,b,p)
 out=dict(scope='TRAIN actual all-placement latent state with canonical baseline branch same semantic operation menu NUMERIC proposal only, no accepted result/test',frames=n,candidates=H,head_offers=offers,baseline_bytes=len(basecp),best_numeric_paid_gain=best[0],best_bytes=len(best[2]),max_mass_spread=maxspread,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);private=dict(event=list(R[best[1]][0]),map=R[best[1]][1],rows=[dict(reserve=r.reserve,extra=r.extra)for r in best[3:5]]);Path('phase180_latent_candidate.private.json').write_text(json.dumps(private));return out,best[2]
if __name__=='__main__':
 R,z=run(sys.argv[1],sys.argv[2],float(sys.argv[3]));Path('phase180_latent_proposal.json').write_text(json.dumps(R,indent=2));
 if z:Path('phase180_latent_candidate.private.bin').write_bytes(z)
 print(json.dumps(R))
