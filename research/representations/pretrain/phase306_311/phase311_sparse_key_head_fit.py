"""ROOT ONLY exact source head fitting over actual immutable color panels.
All actual deterministic one-constructor offers, source duplicate schedules reuse.
No held-out or runtime claim. Numeric KKT proposals certified by directed native point/tangent.
"""
import json,time,hashlib,resource,sys
from pathlib import Path
from latent_stack_keyed import Model
from sparse_relative_heads import PackedSource,ColorPanel,decoded_color_score
from sparse_relative_heads_native import Native
from joint_latent_parse import Limits,Refused
from predictive_state_operations import Work

def read(row):
    z=Path(row['path']).read_bytes();assert len(z)==row['bytes'] and hashlib.sha256(z).hexdigest()==row['sha256'];return z

def main(seconds,cells,out):
    start=time.perf_counter();J=json.loads(Path('phase308_natural_target_ledger.private.json').read_text());C=json.loads(Path('phase309_natural_key_colors.private.json').read_text());assert J['binding']==C['source_binding'] and J['events']==C['events'];N=J['events'];b=J['binding'];s=bytes.fromhex(b['source_jsonl_sha256']);o=bytes.fromhex(b['old_sha256']);y=read(J['columns']['y']);inv=read(J['columns']['inverse'])
    # Actual N and alphabet bound on nested numerical bisection work. Candidate count bound is complete offered operations, not statistical threshold. Performance refusal is deferral.
    K=258;D=1+3*N*K//16;outer=D.bit_length()+1;inner=(D*K).bit_length()+1;cap=N*len(C['columns'])*(outer*inner*4+16*K)
    L=Limits(cap,cells,seconds);W=Work(cap,cells,seconds);P=PackedSource(y,inv,N,24,L,W,s,o,owner_certified=True);V=Native('./libsparse_relative_heads_native.so');S=P.S;R=[];best=None;bestcp=None;bestcolor=None
    with ColorPanel(P) as panel:
        for row in C['columns']:
            z=read(row);cp=Path(row['neutral_cp_path']).read_bytes();assert hashlib.sha256(cp).hexdigest()==row['neutral_cp_sha256'];M=Model.read(cp);assert hashlib.sha256(M.old).digest()==o
            t=time.perf_counter();Q=panel.fit(M,z,owner_certified=True,native=V,refit_sparse=True);B=Q['best'];r=dict(id=row['id'],label=row['label'],states=row['states'],groups=Q['groups'],raw_upper=Q['upper']/S,paid_upper=Q['paid_upper']/S,offer_count=len(Q['offers']),seconds=time.perf_counter()-t)
            if B:
                r.update(raw=[a/S for a in B['raw']],paid=[a/S for a in B['paid']],cp_bytes=len(B['cp']),cp_sha256=hashlib.sha256(B['cp']).hexdigest())
                if best is None or B['paid'][0]>best['paid'][0]:best=B;bestcp=B['cp'];bestcolor=z;bestid=row['id']
            R.append(r);print(json.dumps(r),flush=True)
        decoded=None
        if best:
            M=Model.read(bestcp);Q=decoded_color_score(P,M,bestcolor,owner_certified=True,native=V);assert Q['events']==N and Q['raw']==best['raw'] and Q['paid']==best['paid'];decoded=dict(id=bestid,raw=[a/S for a in Q['raw']],paid=[a/S for a in Q['paid']],cp_bytes=len(bestcp),cp_sha256=hashlib.sha256(bestcp).hexdigest());Path(out+'.proposal.private.bin').write_bytes(bestcp)
        O=dict(scope='actual complete natural TRAIN deterministic source schedules, exact directed sparse head fit; finite offered one-birth points, source quotient only',events=N,binding=b,offers=R,decoded_best=decoded,actual_occurrence_groups=len(panel.groups),named_work=W.n,work_cap=cap,limits=L.receipt(),seconds=time.perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(out+'.json').write_text(json.dumps(O,indent=2));return O
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2))
