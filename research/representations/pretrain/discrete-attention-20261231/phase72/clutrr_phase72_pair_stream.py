"""Exact bounded streaming fix for measured dense occupancy resource failure.
Same expanded FIT and one/two-key grammar, no new holdout or architecture tuning.
"""
from clutrr_phase72_pac import *
from path_action_controller import actionwire
from path_action_stream import stream_fit
from compact_occupancy import CompactOccupancy
if __name__=='__main__':
 t=perf_counter();raw=Path('clutrr_phase72_fit.raw').read_bytes();R=list(records(raw));S=Schema.read(Path('clutrr_phase68_schema.bin').read_bytes());A=tuple(sorted({y+b'\n\n'for i,w,q,y in R}));B0=Path('clutrr_phase68_raw_ppm_copy.bin').read_bytes();I={y:i for i,y in enumerate(A)};P=[0]*len(A);Q=Counter()
 for i,w,q,y in R:
  y=I[y+b'\n\n'];P[y]+=1;paths,k=S.parse(w,q);p=tuple((F(1),flatten_features(x,ef))for x in paths or());Q[y,p]+=1
 B=SparseEdge(B0,S,A,tuple(P),0,{},(1,1));prior=law(B.P);D=Data([(prior,y,p,n)for(y,p),n in Q.items()],len(A));scale=len(raw)/Path('clutrr_phase68_fit.raw').stat().st_size;end=t+83.846*scale;avail=int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2;resource.setrlimit(resource.RLIMIT_AS,(avail,avail));rc=avail//max(sys.getsizeof(F(1))+sys.getsizeof(())+(len(D.paths)+7)//8,1);BC=avail*8;C=CompactOccupancy(D)
 # Observed zero-occupancy key + long action-wire batch tariff; revisit
 # cache sized by prior actual dense failure class count. Larger actual
 # keys use direct scoring; this is NOT a maximum entry size.
 q=sorted(D.keys,key=lambda x:(-len(x),x))[:2];entry=C.payload_bytes(C.key(0))+len(actionwire({k:i+1 for i,k in enumerate(q)}));prev=json.load(open('clutrr_phase72_pair_result.json'))['action_bank']['occupancy_classes'];bank_cap=entry;cache_cap=prev*entry;print('data',len(D.keys),len(D.paths),len(D.obs),D.path_tokens,D.weight_records,'compact_key',C.payload_bytes(C.key(0)),'batch_bytes',bank_cap,'cache_bytes',cache_cap,flush=True)
 X,r,H=stream_fit(D,B.wire(),(1,),C,full=True,bank_bytes_cap=bank_cap,cache_bytes_cap=cache_cap,record_cap=rc,bit_cap=BC,deadline=end,pairs_first=True,include_singles=True);M=PACHead(B,X,(1,1));fee=len(M.wire())-len(X.wire());r*=F(2)**(-8*fee);iv=logb(r);O=dict(scope='same expanded FIT complete offered <=2-key class if both generation and widths complete; bounded actual streaming; no test',records=len(R),data=dict(keys=len(D.keys),paths=len(D.paths),groups=len(D.obs),path_tokens=D.path_tokens,weight_records=D.weight_records),bank_bytes_cap=bank_cap,cache_bytes_cap=cache_cap,compact_key_bytes=C.payload_bytes(C.key(0)),conditional_paid=list(map(float,iv)),source_cp_bytes=len(M.wire()),actions=len(X.actions),positive=r>1,result=H,seconds=perf_counter()-t)
 if r>1:
  z=M.wire();assert PACHead.read(z).wire()==z;Path('clutrr_phase72_pair_stream_selected.head').write_bytes(z);ns,n=rawtable(raw,M);Path('clutrr_phase72_pair_stream_selected.nsl').write_bytes(ns);O['matched']=n
 Path('clutrr_phase72_pair_stream_result.json').write_text(json.dumps(O,indent=2,default=str));print('complete',O['positive'],O['conditional_paid'],O['seconds'],flush=True)
