"""Joint complete two-state path action algebra on source-learned lexical
key menu. No relation names, one-edge label assumption or holdout access.
Controller overlays proper conditional edge model; outer checkpoint charged.
"""
from clutrr_phase71_sparse_edges import SparseEdge
from clutrr_phase71_edge import *
from path_action_controller import Model as PAC,Data,Budget,action_bank,fit_bank,flatten_features
from raw_semantic_prompt_affine_assay import logb
import resource,sys
@dataclass
class PACHead:
 B:SparseEdge
 model:PAC
 gate:tuple
 @property
 def base(self):return self.B.base
 @property
 def schema(self):return self.B.schema
 @property
 def A(self):return self.B.A
 def wire(self):
  assert self.model.base==self.B.wire() and self.model.C==len(self.A);return b'PEH1'+field(self.model.wire())+put(self.gate[0])+put(self.gate[1])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'PEH1';w,p=readfield(z,4);a,p=get(z,p);b,p=get(z,p)
  if w[:4]==b'PAC1':v,_=readfield(w,4)
  else:v=w
  B=SparseEdge.read(v);X=cls(B,PAC.read(w,v,len(B.A)),(a,b));assert p==len(z)and X.wire()==z;return X
 def laws(self,Q):
  keys=set(self.model.actions);U=[]
  for w,q in Q:
   paths,k=self.schema.parse(w,q);b=self.B.output(paths);P=[(F(1),flatten_features(p,lambda e:ef(e)&keys))for p in paths or ()];U.append(self.model.law(b,P))
  return U
 def replace_base(self,B):
  X=SparseEdge(B,self.B.schema,self.B.A,self.B.P,self.B.mode,self.B.rows,self.B.gate);M=PAC(X.wire(),len(X.A),self.model.actions,self.model.bits,self.model.tickets);return PACHead(X,M,self.gate)

def fit(path,out):
 t=perf_counter();raw=Path('clutrr_phase72_fit.raw').read_bytes();R=list(records(raw));B=SparseEdge.read(Path(path).read_bytes());I={y:i for i,y in enumerate(B.A)};keys=set(B.rows);G=Counter()
 for i,w,q,y in R:
  paths,k=B.schema.parse(w,q);b=B.output(paths);P=tuple((F(1),flatten_features(p,lambda e:ef(e)&keys))for p in paths or ());G[b,I[y+b'\n\n'],P]+=1
 D=Data([(b,y,P,n)for (b,y,P),n in G.items()],len(B.A));scale=len(raw)/Path('clutrr_phase68_fit.raw').stat().st_size;end=t+83.846*scale;avail=int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2;resource.setrlimit(resource.RLIMIT_AS,(avail,avail));# named records cap includes actual path bitset byte width and Python object envelope; OS AS is authoritative
 rec_cap=avail//max(1,sys.getsizeof(0)+sys.getsizeof(())+(len(D.paths)+7)//8);bit_cap=avail*8;Ab=Budget(None,rec_cap,end,bit_cap);u=perf_counter();K,J=action_bank(D,Ab,allow_reset=True,method='algebra');sec=perf_counter()-u;print('bank',len(K),J.get('complete'),sec,D.path_tokens,D.weight_records,len(D.keys),flush=True)
 trials=[];best=PAC(B.wire(),len(B.A),{});best_ratio=F(1);b=1;W=Budget(None,rec_cap,end,bit_cap);W.work=Ab.work;W.peak=Ab.peak
 while perf_counter()<end:
  u=perf_counter();X,r,H=fit_bank(D,B.wire(),(b,),K,J,W);P=PACHead(B,X,(1,1));fee=(len(P.wire())-len(B.wire()))-(len(X.wire())-len(B.wire()));a=r*F(2)**(-8*fee);iv=logb(a);trials.append(dict(bits=b,ratio=list(map(float,iv)),candidate_bytes=len(P.wire()),action_bytes=len(X.wire()),actions=len(X.actions),complete=H['complete'],seconds=perf_counter()-u,solved=H.get('readout_solved'),pruned=H.get('bound_pruned')));print('width',trials[-1],flush=True)
  if a>best_ratio:best=X;best_ratio=a
  if not H['complete'] or perf_counter()>=end:break
  b+=1
  # At least one ticket value must be represented; unbounded precision
  # never silently claimed. Next width is only offered under actual time.
 J0=dict(scope='source-only previously learned feature bank, complete 2-state action monoid for offered bank; actual paid complete wrapper, ongoing precision cap; no test',records=len(R),groups=len(G),keys=len(D.keys),paths=len(D.paths),path_tokens=D.path_tokens,weight_records=D.weight_records,action_bank=J,bank_seconds=sec,trials=trials,seconds=perf_counter()-t,positive=best_ratio>1)
 if best_ratio>1:
  M=PACHead(B,best,(1,1));z=M.wire();assert PACHead.read(z).wire()==z;Path(out+'.head').write_bytes(z);ns,n=rawtable(raw,M);Path(out+'.nsl').write_bytes(ns);J0.update(bytes=len(z),matched=n,conditional_gain=list(map(float,logb(best_ratio))),actions=len(best.actions),bits=best.bits)
 Path(out+'_result.json').write_text(json.dumps(J0,indent=2,default=str));print('complete',J0['positive'],J0['seconds'],flush=True)
if __name__=='__main__':fit(*sys.argv[1:])
