"""Same natural TRAIN, one input-geometry-selected repeat-key policy, exact free-term scope.
No test access. Complete directed scores under previous accepted proper raw law.
"""
import json,time,hashlib,resource,sys
from pathlib import Path
from itertools import zip_longest
from natural_raw_graph_admission_driver import source
from raw_graph_old_mass import masses
from latent_stack_keyed import Model
from latent_key_partition import Packet
from latent_free_terms import DAG,Algebra,constructor_offers,score_algebra,exact_score
from predictive_state_operations import Work
from joint_latent_parse import Limits

def main(seconds,cells,out):
    start=time.perf_counter();A,pbi,rli,b=source();J=json.loads(Path('phase306_natural_key_geometry.json').read_text());E=b['events'];assert all(b[k]==v for k,v in J['binding'].items()if k in b)
    # Pareto input-only geometry selection: maximize repeated nonlocal returns; minimum physical bytes, minimum peak depth. This actual row is minimum fee AND maximum nonlocal returns, with bounded live stack. No score-based selection.
    a=min(J['offers'],key=lambda q:(q['price'],-q['geometry'].get('nonlocal_returns',0),q['geometry'].get('peak_keys',0)));assert a['geometry'].get('nonlocal_returns',0)==max(q['geometry'].get('nonlocal_returns',0)for q in J['offers']);i=a['id']
    cp=Path(f'phase306_natural_key_geometry.{i}.cp.private.bin').read_bytes();z=Path(f'phase306_natural_key_geometry.{i}.schedule.private.bin').read_bytes();assert hashlib.sha256(cp).hexdigest()==a['cp_sha256'] and hashlib.sha256(z).hexdigest()==a['packet_sha256'];M=Model.read(cp)
    s=bytes.fromhex(b['source_jsonl_sha256']);o=hashlib.sha256(M.old).digest();assert o.hex()==J['binding']['old_sha256'];P=Packet.read(z,s,cp,expected_events=E)
    O=a['geometry']['pushes']+a['geometry']['retired'];nops=len(M.ops);bits=24
    # Named operation visits: acquisition <=3O, interpretation per finite offered constructor <=3(1+O), plus complete exact selected score. Budget extra admission head-profile operations and old state accounting separately.
    capwork=3*O*(3+4*nops)+16*E
    L=Limits(capwork,cells,seconds);W=Work(capwork,cells,seconds);rows=[];stats={}
    def raw():
        for i,j,p in masses(A,M.old,pbi,rli,owner_certified=True,stats=stats,L=L):
            for y,by in zip((*A[i][j],256),p,strict=True):yield y,by
    Z=[]
    with DAG(M,bits,L,W,s,o,E,bins=False,retain_event_ids=True) as D:
        for (y,by),(ops,r) in zip(raw(),P.programs(),strict=True):D.add_schedule(y,by,ops,r,owner_certified=True);Z.append((y,by))
        D.seal();acq=time.perf_counter();U=D.summary();S=1<<bits;scored=time.perf_counter();best=None;bestQ=None
        Q=Algebra.unit(M)
        for q in (Q,*tuple(constructor_offers(D,Q,cells))):
            R=score_algebra(D,q);B=R['best'];row=dict(states=R['states'],neutral_bytes=R['neutral_bytes'],upper_bits=R['upper']/S,paid_upper_bits=R['paid_upper']/S)
            if B:
                row.update(lower_bits=B['lower']/S,paid_lower_bits=B['paid_lower']/S,cp_bytes=len(B['cp']))
                if best is None or B['paid_lower']>best['paid_lower']:best,bestQ=B,q
            rows.append(row)
        fit=time.perf_counter();actual=None
        if best is not None and best['paid_lower']>0:
            z=best['cp'];H=Model.read(z);r=exact_score(D,bestQ,H,iter(Z),source_token=s,old_token=o,owner_certified=True)
            actual=dict(raw=[v/S for v in r['raw']],paid=[v/S for v in r['paid']],events=r['events'],cp_bytes=len(z),cp_sha256=hashlib.sha256(z).hexdigest());Path(out+'.proposal.private.bin').write_bytes(z)
        R=dict(scope='actual natural TRAIN only; exact same public repeat-key schedule deterministic free-term relaxation; unit and one constructor birth offers, no stochastic exclusion',binding=b,offer_id=a['id'],neutral_bytes=len(cp),old_bytes=len(M.old),free_terms={k:(v/S if k.endswith('upper')or k=='raw_ceiling'else v)for k,v in U.items()},old_state_stats=stats,offers=rows,decoded_source_score=actual,limits=L.receipt(),named_work=W.n,work_cap=capwork,acquisition_seconds=acq-start,summary_seconds=scored-acq,fit_seconds=fit-scored,seconds=time.perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        Path(out+'.json').write_text(json.dumps(R,indent=2));return R
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2))
