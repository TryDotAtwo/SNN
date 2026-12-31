"""Actual expanded-source, endpoint-only two-key action support birth.
Offered complete one/two-key full monoid, adaptive sparse pair admission.
Lowest nonzero dyadic readout width, explicit resource refusal. No test.
"""
from clutrr_phase72_pac import *
from path_action_pair import pair_bank
if __name__=='__main__':
 t=perf_counter();raw=Path('clutrr_phase72_fit.raw').read_bytes();R=list(records(raw));S=Schema.read(Path('clutrr_phase68_schema.bin').read_bytes());A=tuple(sorted({y+b'\n\n'for i,w,q,y in R}));B0=Path('clutrr_phase68_raw_ppm_copy.bin').read_bytes();I={y:i for i,y in enumerate(A)};P=[0]*len(A);Q=Counter()
 for i,w,q,y in R:
  y=I[y+b'\n\n'];P[y]+=1;paths,k=S.parse(w,q);p=tuple((F(1),flatten_features(x,ef))for x in paths or());Q[y,p]+=1
 B=SparseEdge(B0,S,A,tuple(P),0,{},(1,1));prior=law(B.P);D=Data([(prior,y,p,n)for(y,p),n in Q.items()],len(A));scale=len(raw)/Path('clutrr_phase68_fit.raw').stat().st_size;end=t+83.846*scale;avail=int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2;resource.setrlimit(resource.RLIMIT_AS,(avail,avail));rc=avail//max(sys.getsizeof(F(1))+sys.getsizeof(())+(len(D.paths)+7)//8,1);BC=avail*8;U=Budget(None,rc,end,BC);print('data',len(D.keys),len(D.paths),len(D.obs),D.path_tokens,D.weight_records,'cap',rc,flush=True)
 K,J=pair_bank(D,B.wire(),U,method='join');print('bank',len(K),{k:J.get(k)for k in ['complete','reason','pairs_generated','combined_action_maps','seconds']},flush=True);V=Budget(None,rc,end,BC);V.work=U.work;V.peak=U.peak;X,r,H=fit_bank(D,B.wire(),(1,),K,J,V);M=PACHead(B,X,(1,1));fee=len(M.wire())-len(X.wire());r*=F(2)**(-8*fee);iv=logb(r);out=dict(scope='expanded FIT complete offered one/two-key action monoid, exact lowest-width readout; source-only no global optimum',records=len(R),data=dict(keys=len(D.keys),paths=len(D.paths),groups=len(D.obs),path_tokens=D.path_tokens,weight_records=D.weight_records),action_bank=J,complete=H['complete'],conditional_paid=list(map(float,iv)),source_cp_bytes=len(M.wire()),actions=len(X.actions),timings=dict(total=perf_counter()-t,readout=H.get('readout_solved')),positive=r>1)
 if r>1:
  z=M.wire();assert PACHead.read(z).wire()==z;Path('clutrr_phase72_pair_selected.head').write_bytes(z);ns,n=rawtable(raw,M);Path('clutrr_phase72_pair_selected.nsl').write_bytes(ns);out['matched']=n
 Path('clutrr_phase72_pair_result.json').write_text(json.dumps(out,indent=2,default=str));print('complete',out['positive'],out['conditional_paid'],out['timings'],flush=True)
