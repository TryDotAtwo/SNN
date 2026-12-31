from clutrr_phase71_sparse_edges import *
if __name__=='__main__':
 t=perf_counter();raw=Path('clutrr_phase68_fit.raw').read_bytes();R=list(records(raw));M=SparseEdge.read(Path('clutrr_phase71_continuous_selected.head').read_bytes());V,inv,Q,P=build_data(M.schema,R,M.A);assert P==M.P;Q=route(Q,M.mode);Z=prepare(Q,len(V));end=t+83.846;updates=[]
 while perf_counter()<end:
  N,j=best_edit(M,V,inv,Q,Z,end);updates.append(j);print(j,flush=True)
  if N is None:break
  M=N
 z=M.wire();assert SparseEdge.read(z).wire()==z;Path('clutrr_phase71_refined_selected.head').write_bytes(z);ns,n=rawtable(raw,M);Path('clutrr_phase71_refined_selected.nsl').write_bytes(ns);J=dict(scope='exact low-bit all-use replacement from accepted joint row birth, source only',updates=updates,bytes=len(z),matched=n,mode=M.mode,active_features=len(M.rows),active_weights=sum(map(len,M.rows.values())),seconds=perf_counter()-t);Path('clutrr_phase71_refine_result.json').write_text(json.dumps(J,indent=2));print('complete',J['bytes'],J['seconds'],flush=True)
