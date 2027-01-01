"""Actual decoded causal LCP scheduler and deterministic typed state source replay.
Does not use private LKS/term incidence/feature schedule; actual observed causal y.
Both old target probabilities and source extent independently owner-bound; exact
sparse native probability point over actual runtime color trajectory.
"""
from pathlib import Path
import json,time,hashlib,resource,sys
from array import array
from latent_stack_content import Model,Dispatch
from latent_content_terms import deterministic
from raw_graph_language import Clock,STOP
from joint_latent_parse import Limits
from predictive_state_operations import Work
from sparse_relative_heads import PackedSource,decoded_color_score
from sparse_relative_heads_native import Native
from phase315_content_source import read

def main(seconds,cells,out):
    t=time.perf_counter();J=json.loads(Path('phase314_global_target_ledger.private.json').read_text());R=json.loads(Path('phase325_affine_joint_fit.json').read_text());N=J['events'];assert R['events']==J['events'];z=Path('phase325_affine_joint_fit.proposal.private.bin').read_bytes();M=Model.read(z);assert hashlib.sha256(M.old).hexdigest()==J['binding']['old_sha256'];a=R['fit']['point'];assert a['cp_sha256']==hashlib.sha256(z).hexdigest();s=bytes.fromhex(J['binding']['source_jsonl_sha256']);o=bytes.fromhex(J['binding']['old_sha256']);Y=read(J['columns']['y']);I=read(J['columns']['inverse']);cap=N*(1+len(M.ops)+len(M.code.nodes)+len(M.routers))**3;L=Limits(cap,cells,seconds);W=Work(cap,cells,seconds);P=PackedSource(Y,I,N,24,L,W,s,o,owner_certified=True)
    C=Clock(M,L);D=Dispatch(M,L);T=[M.initial];X=[M.prior.terms[0][0]];A=array('I');assert A.itemsize==4 and sys.byteorder=='little';O=tuple(sum(x.dim for x in M.types[:i])for i in range(len(M.types)));calls=0;resets=0;peak=1
    try:
        for y in P.y:
            y=int(y);A.append(O[T[-1]]+X[-1]);V=C.features();ops=D.dispatch(tuple(T),V,y,L)
            for i in ops:
                a0=M.ops[i];k=len(a0.inputs);assert tuple(T[-k:])==a0.inputs;h=deterministic(M,i,tuple(X[-k:]));calls+=1;W.charge(1+k,kind='actual runtime deterministic state')
                if a0.mode:T.append(a0.output);X.append(h)
                else:T[-k:]=[a0.output];X[-k:]=[h]
            peak=max(peak,len(T));reset=C.commit(y);assert C.fields==D.fields
            if reset:T=[M.initial];X=[M.prior.terms[0][0]];resets+=1
        assert len(A)==N and C.fields==J['binding']['fields'] and C.fields%M.reset==0 and len(T)==1
        p=A.tobytes();assert p==Path('phase325_affine_joint_fit.colors.private.bin').read_bytes();q=decoded_color_score(P,M,p,owner_certified=True,native=Native('./libsparse_relative_heads_native.so'));S=P.S;assert all(abs(v/S-u)<1/S for v,u in zip(q['paid'],a['paid']))and all(abs(v/S-u)<1/S for v,u in zip(q['raw'],a['raw']));Path(out+'.colors.private.bin').write_bytes(p)
        result=dict(scope='actual causal LCP public scheduler and deterministic rows replay independently of source term quotient; old targets owner directed; no heldout or full GPU/runtime throughput claim',complete=True,actual_term_color_parity=True,events=N,fields=C.fields,resets=resets,operations=calls,peak_typed_depth=peak,actual_raw=[v/S for v in q['raw']],actual_paid=[v/S for v in q['paid']],cp_bytes=len(z),cp_sha256=hashlib.sha256(z).hexdigest(),colors_sha256=hashlib.sha256(p).hexdigest(),named_work=W.n,limits=L.receipt(),seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        Path(out+'.json').write_text(json.dumps(result,indent=2));return result
    finally:D.close();C.close()
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2))
