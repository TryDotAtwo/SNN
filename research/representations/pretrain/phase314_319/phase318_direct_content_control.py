"""Exact matched no-stack control for actual selected LCP code, same RSG source.
No test data, code is FROZEN by phase316 and not separately selected.
"""
import json,time,hashlib,resource,sys
from pathlib import Path
from latent_stack_content import Model
from latent_direct_content import Model as CD,fit,decoded_score
from latent_content_code import Code
from latent_stack_language import Head,Emission
from sparse_relative_heads import PackedSource
from sparse_relative_heads_native import Native
from joint_latent_parse import Limits
from predictive_state_operations import Work
from phase315_content_source import read

def main(seconds,cells,out):
    t=time.perf_counter();J=json.loads(Path('phase314_global_target_ledger.private.json').read_text());R=json.loads(Path('phase316_content_birth_fit.json').read_text());assert R['binding']==J['binding'];N=J['events'];s=bytes.fromhex(J['binding']['source_jsonl_sha256']);o=bytes.fromhex(J['binding']['old_sha256']);z=Path('phase316_content_birth_fit.proposal.private.bin').read_bytes();M=Model.read(z);assert hashlib.sha256(M.old).digest()==o and any(q.get('cp_sha256')==hashlib.sha256(z).hexdigest()for q in R['offers']);Y=read(J['columns']['y']);I=read(J['columns']['inverse']);D=1+3*N*258//16;cap=N*(8*D.bit_length()*(D*258).bit_length()+64*258);L=Limits(cap,cells,seconds);W=Work(cap,cells,seconds);P=PackedSource(Y,I,N,24,L,W,s,o,owner_certified=True);V=Native('./libsparse_relative_heads_native.so');S=P.S;Q=[]
    for name,A in [('same_code',CD.from_content(M)),('boundary_only',CD(M.old,Code(),Head(Emission(1)),M.reset))]:
        q=fit(P,A,native=V,owner_certified=True);b=q['best'];r=dict(control=name,active_paid_upper=q['paid_upper']/S,upper=max(0,q['paid_upper']/S),offers=len(q['offers']),groups=q['groups']);
        if b and b['cp'].startswith(b'CDH1'):
            B=CD.read(b['cp']);x=decoded_score(P,B,native=V,owner_certified=True);assert x['raw']==b['raw'] and x['paid']==b['paid'];r.update(cp_bytes=len(x['cp']),paid=[v/S for v in x['paid']],raw=[v/S for v in x['raw']],cp_sha256=hashlib.sha256(x['cp']).hexdigest());Path(out+'.'+name+'.private.bin').write_bytes(x['cp'])
        else:r.update(cp_bytes=len(M.old),paid=[0,0],raw=[0,0])
        Q.append(r)
    R0=dict(scope='actual same RSG natural TRAIN; exact matched previous-observed same frozen Code or pair-boundary only, no stack/hidden carried numerical axis; not all direct contexts',events=N,binding=J['binding'],controls=Q,seconds=time.perf_counter()-t,named_work=W.n,limits=L.receipt(),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(R0,indent=2));return R0
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2))
