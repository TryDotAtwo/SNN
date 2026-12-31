"""SGM1: proper raw variable-length latent segment operator LM.
Uses only raw repeated spelling proposals (no prescribed segmentation).
"""
import ctypes,collections,hashlib,heapq,json,math,resource,struct,sys,time
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import latent as L
import qrnn as Q
DOC=256;CAP=9330
def base_table(cp):
 assert cp[:6]==b'SBN1\0\0';q=np.frombuffer(cp[6:261],np.uint8).copy();z=np.tile(q,257);n=struct.unpack_from('<I',cp,261)[0];p=265
 for _ in range(n):i,v=struct.unpack_from('<HB',cp,p);p+=3;z[i]=v
 assert p+4==len(cp) and cp[p:]==bytes(4) and np.all(z>0);return z.reshape(257,255)
def basenum(raw,B):
 x=np.frombuffer(raw,np.uint8).reshape(-1,DOC);p=np.empty(x.shape,np.int32);p[:,0]=256;p[:,1:]=x[:,:-1];h=np.ones(x.shape,np.int32);v=np.ones(x.shape,np.uint64)
 for b in range(7,-1,-1):
  t=(x>>b)&1;q=B[p,h-1].astype(np.uint64);v*=np.where(t,q,256-q);h=2*h+t
 return v.reshape(-1)
def shape(S,D):return [(S,D+1),(D+1,S),(D+1,2),(S,)]
def wiresize(base,S,lex):
 return 12+len(base)+sum(2+len(s) for s in lex)+(sum(math.prod(z) for z in shape(S,len(lex)))+1)//2
def pack(base,S,lex,q):
 assert len(set(lex))==len(lex) and all(2<=len(x)<=DOC for x in lex)
 w=b'SGM1'+struct.pack('<IHH',len(base),S,len(lex))+base+b''.join(struct.pack('<H',len(t))+t for t in lex)
 v=np.concatenate([r.reshape(-1) for r in q]).astype(np.uint8);assert max(v)<=15 and all(r.shape==s for r,s in zip(q,shape(S,len(lex))))
 if len(v)%2:v=np.r_[v,np.uint8(0)]
 out=w+(v[::2]|(v[1::2]<<4)).tobytes();assert len(out)==wiresize(base,S,lex);return out
def unpack(cp):
 assert cp[:4]==b'SGM1';n,S,D=struct.unpack_from('<IHH',cp,4);base=cp[12:12+n];p=12+n;lex=[]
 for _ in range(D):
  k=struct.unpack_from('<H',cp,p)[0];p+=2;assert 2<=k<=DOC;lex.append(cp[p:p+k]);p+=k
 z=np.frombuffer(cp[p:],np.uint8);v=np.empty(2*len(z),np.uint8);v[::2]=z&15;v[1::2]=z>>4;j=0;qs=[]
 for s in shape(S,D):k=math.prod(s);qs.append(v[j:j+k].reshape(s).copy());j+=k
 assert j<=len(v)<j+2 and not np.any(v[j:]) and pack(base,S,lex,qs)==cp;return base,S,lex,qs
def proposal(raw):
 # Sorted document-bounded suffixes and compressed-trie intervals; every repeated prefix at each edge.
 sa=sorted(raw[i:j] for j in range(DOC,len(raw)+1,DOC) for i in range(j-DOC,j))
 stack=[(0,len(sa),0)];heap=[];seen=0;peak=0
 while stack:
  lo,hi,d=stack.pop();n=hi-lo
  if n<2:continue
  a,b=sa[lo],sa[hi-1];l=d
  while l<min(len(a),len(b)) and a[l]==b[l]:l+=1
  for k in range(max(2,d),l+1):
   seen+=1;score=n*(k-1)-k
   if score>0:
    v=(score,k,a[:k],n)
    if len(heap)<CAP:heapq.heappush(heap,v)
    elif v>heap[0]:heapq.heapreplace(heap,v)
  i=lo
  while i<hi and len(sa[i])<=l:i+=1
  while i<hi:
   j=i+1;c=sa[i][l]
   while j<hi and len(sa[j])>l and sa[j][l]==c:j+=1
   if j-i>=2:stack.append((i,j,l+1))
   i=j
  peak=max(peak,len(stack))
 return sorted(heap,reverse=True),seen,peak
def layout(base,rank,raw):
 # Resource proxy: number of distinguishable ordered source/destination classes vs spelling menu count.
 # Maximize min(D,S^2) at actual code cap; no quality fits or claimed optimal width.
 lex=[r[2] for r in rank];prefix=np.r_[0,np.cumsum([len(x)+2 for x in lex])]
 best=None;allsize=[]
 for S in range(2,len(set(raw))+2):
  lo=0;hi=len(lex)+1
  while hi-lo>1:
   m=(lo+hi)//2;z=12+len(base)+int(prefix[m])+(sum(math.prod(a) for a in shape(S,m))+1)//2
   if z<=CAP:lo=m
   else:hi=m
  d=lo;t=(min(d,S*S),d,-S)
  if best is None or t>best[0]:best=(t,S,d)
  allsize.append([S,d])
 _,S,D=best;assert D>0;return S,lex[:D],allsize
def lattice(raw,lex):
 ns=[{}];term=[0];under=[[]]
 for t,x in enumerate(lex,1):
  u=0
  for b in x:
   if b not in ns[u]:ns[u][b]=len(ns);ns.append({});term.append(0);under.append([])
   u=ns[u][b];under[u].append(t)
  assert term[u]==0;term[u]=t
 of=[0];ts=[];ls=[];complete=censored=0
 for end in range(DOC,len(raw)+1,DOC):
  for i in range(end-DOC,end):
   ts.append(0);ls.append(1);u=0;j=i
   while j<end:
    u=ns[u].get(raw[j],-1)
    if u<0:break
    j+=1
    if term[u]:ts.append(term[u]);ls.append(j-i);complete+=1
   if j==end and u>=0:
    for t in under[u]:
     if t!=term[u]:ts.append(t);ls.append(0);censored+=1
   of.append(len(ts))
 return (np.array(of,np.int64),np.array(ts,np.uint16),np.array(ls,np.uint16)),dict(complete_lexeme_paths=complete,censored_lexeme_paths=censored,edges=len(ts),trie_nodes=len(ns))
def cluster(raw,S):
 a=sorted(set(raw))+[256];d={x:i for i,x in enumerate(a)};K=len(a)
 y=np.array([d[x] for x in raw],np.int32).reshape(-1,DOC);p=np.empty(y.shape,np.int32);p[:,0]=K-1;p[:,1:]=y[:,:-1]
 C=np.bincount((p*K+y).reshape(-1),minlength=K*K).reshape(K,K);g=[([i],r.copy()) for i,r in enumerate(C)]
 def h(v):
  n=int(v.sum());return n*math.log2(n)-math.fsum(int(x)*math.log2(int(x)) for x in v if x) if n else 0.
 while len(g)>S:
  loss=[h(v) for _,v in g];_,a0,b0=min((h(g[i][1]+g[j][1])-loss[i]-loss[j],j,i) for i in range(len(g)) for j in range(i))
  x,v=g[a0];y,w=g[b0];g[a0]=(x+y,v+w);g.pop(b0)
 lab={}
 for k,(ii,_) in enumerate(g):
  for i in ii:lab[a[i]]=k
 return lab
def qinit(c):
 return np.rint(np.log2(2*np.asarray(c,np.float64)+1)).clip(0,15).astype(np.uint8)
def init(raw,base,S,lex,G,lab):
 off,ts,ls=G;D=len(lex)+1;e=np.zeros((S,D),np.int64);r=np.zeros((D,S),np.int64);m=np.zeros((D,2),np.int64);p=np.zeros(S,np.int64)
 for z in range(0,len(raw),DOC):
  dp=[0]*(DOC+1);sel=[0]*DOC
  for i in range(DOC-1,-1,-1):
   k=z+i;v=min((dp[i+int(ls[j])]+1,-int(ls[j]),int(ts[j]),j) for j in range(off[k],off[k+1]) if ls[j]);dp[i]=v[0];sel[i]=v[3]
  s=lab[256];p[s]+=1;i=0
  while i<DOC:
   j=sel[i];t=int(ts[j]);n=int(ls[j]);v=lab[raw[z+i+n-1]];e[s,t]+=1;r[t,v]+=1;m[t,int(v!=s)]+=1;s=v;i+=n
 return pack(base,S,lex,list(map(qinit,[e,r,m,p])))
def loadlib(path):
 l=ctypes.CDLL(path);P=ctypes.c_void_p;l.seg_run.argtypes=[P]*8+[ctypes.c_int64,ctypes.c_int,ctypes.c_int,ctypes.c_int]+[P]*7;l.seg_run.restype=ctypes.c_int;return l
def ptr(a):return a.ctypes.data_as(ctypes.c_void_p)
def compare(new,old,cn,co):
 a,M=new;b,N=old;ds=[(1<<64)-M,(1<<64)-N]
 aa=Q.Score();aa.N=a.N;aa.S=a.S-8*len(cn);aa.Z=collections.Counter(a.Z)
 bb=Q.Score();bb.N=b.N;bb.S=b.S-8*len(co);bb.Z=collections.Counter(b.Z)
 low=Q.Score();low.N=aa.N;low.S=aa.S-128;low.Z=collections.Counter(aa.Z)
 for d in ds:low.Z[d]-=1
 if Q.cmp(low,bb)>0:return 1
 hi=Q.Score();hi.N=aa.N;hi.S=aa.S+128;hi.Z=collections.Counter(aa.Z)
 for d in ds:hi.Z[d]+=1
 if Q.cmp(hi,bb)<0:return -1
 return 0
def run(cp,G,bn,lib,fit=False,DOC=DOC):
 base,S,lex,q=unpack(cp);V=len(lex)+1;N=len(bn);d=N//DOC;m=np.empty(d,np.uint64);h=np.empty(d,np.int64)
 cnt=[np.zeros(r.shape,np.float64) for r in q];dc=np.zeros((d,V),np.float64) if fit else np.empty(1,np.float64)
 args=[ptr(x) for x in cnt+[dc]] if fit else [None]*5
 err=lib.seg_run(*[ptr(x) for x in q],*[ptr(x) for x in G],ptr(bn),N,S,V,DOC,ptr(m),ptr(h),*args)
 if err:raise ValueError("positive segment certificate domain "+str(err))
 sc=Q.Score();sc.N=d;sc.S=sum(map(int,h))
 for v in m:sc.Z[int(v)]-=1
 M=(4*S+32)*len(G[1])+d*(S+4);assert M*2<(1<<64)
 return (sc,M),cnt,dc
def fitq(cp,c,deadline):
 b,S,lex,q=unpack(cp);out=[]
 for z,a in zip(q,c):
  W=z.shape[-1];v=np.empty_like(z.reshape(-1,W))
  for i,(row,counts) in enumerate(zip(z.reshape(-1,W),a.reshape(-1,W))):
   if time.perf_counter()>=deadline:return None
   vv=L.tickets(counts);v[i]=L.rowfit(vv,row)
  out.append(v.reshape(z.shape))
 return pack(b,S,lex,out)
def drop(cp,t):
 b,S,lex,(E,R,M,P)=unpack(cp);assert t>0;lex=lex[:t-1]+lex[t:];return pack(b,S,lex,[np.delete(E,t,1),np.delete(R,t,0),np.delete(M,t,0),P])
def birth(cp,x,n,nt):
 b,S,lex,(E,R,M,P)=unpack(cp);w=np.sum(np.left_shift(1,E.astype(np.int64)),axis=1);rate=n/max(n+1.,nt);q=np.rint(np.log2(np.maximum(1,w*rate))).clip(0,15).astype(np.uint8)
 return pack(b,S,lex+[x],[np.column_stack((E,q)),np.vstack((R,np.zeros((1,S),np.uint8))),np.vstack((M,np.zeros((1,2),np.uint8))),P])
def train(raw,base,seconds,out,initout,lib):
 start=time.perf_counter();deadline=start+seconds;sec=lambda:time.perf_counter()-start
 bn=basenum(raw,base_table(base));t=sec();rank,seen,peak=proposal(raw);t2=sec();S,lex,layouts=layout(base,rank,raw);G,stats=lattice(raw,lex);lab=cluster(raw,S);cp=init(raw,base,S,lex,G,lab);Path(initout).write_bytes(cp);cur,_,_=run(cp,G,bn,lib);ini=cur[0].bits();iw=len(cp);history=[];accepted=attempted=0;structaccepted=0;blocked=set();last=None
 print(json.dumps(dict(kind="initial",wire=iw,states=S,lexemes=len(lex),ranked=len(rank),repeated_prefixes=seen,stack_peak=peak,base_sec=t,proposal_sec=t2-t,layout_sizes=layouts,stats=stats,bits=ini,wall=sec(),sha256=hashlib.sha256(cp).hexdigest())),flush=True)
 def trial(cand,G2,kind,candidate_stats=None,extra=None):
  nonlocal cp,cur,G,stats,accepted,attempted,structaccepted
  if cand is None or cand==cp:return False
  t0=sec();s,_,_=run(cand,G2,bn,lib);sg=compare(s,cur,cand,cp);attempted+=1;row=dict(kind=kind,iteration=attempted,old_wire=len(cp),wire=len(cand),before=cur[0].bits(),candidate=s[0].bits(),before_mdl=cur[0].bits()+8*len(cp),candidate_mdl=s[0].bits()+8*len(cand),exact_sign=sg,score_sec=sec()-t0,accepted=sg>0,wall=sec(),candidate_sha256=hashlib.sha256(cand).hexdigest())
  if extra:row.update(extra)
  if sg>0:
   cp=cand;cur=s;G=G2;accepted+=1
   if kind!="EM":structaccepted+=1;stats=candidate_stats;blocked.clear()
  history.append(row);print(json.dumps(row),flush=True);return sg>0
 stop="wall"
 while sec()<seconds:
  t0=sec();_,cnt,dc=run(cp,G,bn,lib,True);t1=sec();last=cnt
  c=fitq(cp,cnt,deadline);t2=sec()
  if c is None:stop="incomplete row sweep";break
  changed=trial(c,G,"EM",extra=dict(fb_sec=t1-t0,mstep_sec=t2-t1,expected_segments=float(cnt[0].sum()),expected_complete_transitions=float(cnt[2].sum()),state_init_total=float(cnt[3].sum())))
  # Conservative deletion proposal from posterior union bound: approximate counts only rank; actual MDL sign independently tested.
  b,S,lex,q=unpack(cp);struct_changed=False
  if sec()<seconds and lex:
   bounds=[]
   for t,x in enumerate(lex,1):
    u=dc[:,t]
    if np.all(u<1) and np.all(u>=0):
     loss=float(-np.log2(1-u).sum());v=drop(cp,t);save=8*(len(cp)-len(v));bounds.append((save-loss,-t,v,loss))
   if bounds:
    gain,nt,v,loss=max(bounds,key=lambda z:(z[0],z[1]))
    if gain>0 and ("drop",-nt,hashlib.sha256(cp).hexdigest()) not in blocked:
     bs,ss,lx,qs=unpack(v);t3=sec();G2,st=lattice(raw,lx)
     struct_changed=trial(v,G2,"DROP",st,dict(pre_em_posterior_deletion_estimate_bits=loss,predicted_net_estimate=gain,prep_sec=sec()-t3));blocked.add(("drop",-nt,hashlib.sha256(cp).hexdigest()))
  if sec()<seconds:
   b,S,lex,q=unpack(cp);chosen=set(lex)
   # One highest-ranked feasible raw-repeat birth per structurally unchanged lexicon; no mask sweep.
   kk=hashlib.sha256(b''.join(struct.pack('<H',len(x))+x for x in lex)).hexdigest()
   if ("birth",kk) not in blocked:
    v=None
    for _,_,x,n in rank:
     if x not in chosen and wiresize(b,S,lex+[x])<=CAP:
      v=birth(cp,x,n,float(cnt[0].sum()));break
    if v is not None:
     bs,ss,lx,qs=unpack(v);t3=sec();G2,st=lattice(raw,lx);ok=trial(v,G2,"BIRTH",st,dict(raw_repeat_count=n,prep_sec=sec()-t3));struct_changed|=ok
    blocked.add(("birth",kk))
  if not changed and not struct_changed:stop="no accepted proposal";break
 final,_,_=run(cp,G,bn,lib);assert final[0].S==cur[0].S and final[0].Z==cur[0].Z;Path(out).write_bytes(cp);b,S,lex,q=unpack(cp)
 print(json.dumps(dict(type="FIT",wire=len(cp),states=S,lexemes=len(lex),lexeme_lengths=dict(collections.Counter(map(len,lex))),base_wire=len(b),parameters=sum(x.size for x in q),initial_wire=iw,initial_bits=ini,train_bits=final[0].bits(),train_bpb=final[0].bits()/len(raw),mdlloss=final[0].bits()+8*len(cp),accepted=accepted,attempted=attempted,structural_accepts=structaccepted,stop=stop,roundoff_M=final[1],loss_error_bound_bits=4*final[1]/(1<<64),wall=sec(),peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,lattice=stats,cmp=dict(Q.COUNTS),rows=dict(L.C),sha256=hashlib.sha256(cp).hexdigest(),history=history)),flush=True)
if __name__=="__main__":
 mode=sys.argv[1];lib=loadlib(sys.argv[-1]);raw=Path(sys.argv[2]).read_bytes()
 if mode=="train":train(raw,Path(sys.argv[3]).read_bytes(),float(sys.argv[4]),sys.argv[5],sys.argv[6],lib)
 elif mode=="eval":
  st=time.perf_counter();cp=Path(sys.argv[3]).read_bytes();base,S,lex,q=unpack(cp);bn=basenum(raw,base_table(base));G,z=lattice(raw,lex);s,_,_=run(cp,G,bn,lib);v=s[0].bits()
  print(json.dumps(dict(type="EVAL",wire=len(cp),bits=v,bpb=v/len(raw),lattice=z,roundoff_M=s[1],loss_error_bound_bits=4*s[1]/(1<<64),sec=time.perf_counter()-st,rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,sha256=hashlib.sha256(cp).hexdigest())),flush=True)
