"""One frozen independent natural prose transfer, never a fitting source.
Same trained RSG causal old law committed exactly once per observed event;
actual decoded LCP deterministic raw/content scheduler and two frozen CDH
controls score their proper next-symbol rows. No parameter refit.
"""
from pathlib import Path
import json,hashlib,time,resource,sys
from fractions import Fraction as F
from latent_stack_content import Model,Dispatch
from latent_content_terms import deterministic
from latent_direct_content import Model as CD
from latent_stack_checkpoint import Checkpoint
from global_ppm_suffix import Reader
from jmr_online import Limits as OldLimits,Refused as OldRefused
from joint_latent_parse import Limits,Refused
from raw_graph_language import Clock,STOP
from predictive_state_operations import ticks

def main(seconds,out):
 t=time.perf_counter();freeze=Path('phase323_prose_transfer_freeze.json');V=json.loads(freeze.read_text());R=json.loads(Path('phase323_prose_source_receipt.json').read_text());assert hashlib.sha256(freeze.read_bytes()).hexdigest()==R['freeze_sha256'];z=Path('phase323_pg74_source.private.txt').read_bytes();assert hashlib.sha256(z).hexdigest()==R['source_sha256'];rows=z.splitlines(keepends=True);a=[i for i,r in enumerate(rows)if r.startswith(b'*** START OF THE PROJECT GUTENBERG EBOOK')];b=[i for i,r in enumerate(rows)if r.startswith(b'*** END OF THE PROJECT GUTENBERG EBOOK')];assert len(a)==len(b)==1;A=rows[a[0]+1:a[0]+1+R['rows']];assert len(A)==R['rows'] and sum(map(len,A))+len(A)==R['events'] and hashlib.sha256(b''.join(A)).hexdigest()==R['body_prefix_sha256']
 paths={'lcp_cp':'phase316_content_birth_fit.proposal.private.bin','lcp_trained':'phase321_portable_content.trained.private.bin','rsg_trained':'phase312_global_suffix.trained.private.bin','direct_same_code':'phase318_direct_content_control.same_code.private.bin','direct_boundary':'phase318_direct_content_control.boundary_only.private.bin'};K={k:Path(v).read_bytes()for k,v in paths.items()};assert all(len(K[k])==r['bytes']and hashlib.sha256(K[k]).hexdigest()==r['sha256']for k,r in V['models'].items());M=Model.read(K['lcp_cp']);D=[CD.read(K[k])for k in ('direct_same_code','direct_boundary')];assert all(x.old==M.old and x.reset==M.reset for x in D);X=Checkpoint.from_old(K['lcp_cp'],K['rsg_trained'],owner_certified=True);assert X.wire()==K['lcp_trained'];old=Reader.restore(K['rsg_trained'],OldLimits(512<<20,2**22,2**63-1,seconds));assert old.B.R.fields==X.fields and X.fields%M.reset==0
 L=Limits(R['events']*(1+len(M.ops)+len(M.code.nodes)+len(M.routers))**3,20000000,seconds);C=Clock(M,L);C.fields=X.fields;E=Dispatch(M,L,fields=X.fields);Q=[Clock(x,L)for x in D]
 for q in Q:q.fields=X.fields
 T=[M.initial];p=[M.prior.terms[0][0]];state=[0,0];bits=24;S=1<<bits;tot=[[0,0]for _ in range(4)];pair_tot=[[0,0]for _ in range(4)];events=fields=0;completed_events=completed_fields=0;reason=None
 def emission(h,y,b):
  return (h.reserve*b+dict(h.extra).get(y,0))/h.total
 def add(j,x):
  a,b=ticks(x,bits);pair_tot[j][0]+=a;pair_tot[j][1]+=b
 try:
  for w in A:
   for y in (*w,STOP):
    # observe returns probability of actual pre-event old law; all
    # frozen heads read pre-event states, then advance causally.
    b0=old.observe(y);assert 0<b0<=1;h=M.heads[T[-1]];r=dict(h.rows).get(p[-1],h.default);q=emission(r,y,b0);add(0,1/b0);add(1,q/b0)
    for j,x in enumerate(D):add(j+2,emission(x.head(state[j]),y,b0)/b0)
    ops=E.dispatch(tuple(T),C.features(),y,L)
    for i in ops:
     o=M.ops[i];n=len(o.inputs);assert tuple(T[-n:])==o.inputs;r=deterministic(M,i,tuple(p[-n:]));
     if o.mode:T.append(o.output);p.append(r)
     else:T[-n:]=[o.output];p[-n:]=[r]
    reset=C.commit(y)
    if reset:T=[M.initial];p=[M.prior.terms[0][0]]
    for j,x in enumerate(D):
     v=x.state(Q[j].features(),y,L);state[j]=0 if Q[j].commit(y)else v
    events+=1
   fields+=1;assert C.fields==E.fields==old.B.R.fields and all(x.fields==C.fields for x in Q)
   if fields%2==0:
    assert len(T)==1 and state==[0,0]
    for j,x in enumerate(pair_tot):tot[j][0]+=x[0];tot[j][1]+=x[1]
    pair_tot=[[0,0]for _ in tot];completed_fields=fields;completed_events=events
 except (OldRefused,Refused)as e:reason=str(e)
 finally:E.close();C.close();[q.close()for q in Q];old.close()
 complete=reason is None and completed_fields==R['rows']and completed_events==R['events'];D0=dict(scope='frozen independent public-domain prose continuation, online old counts shared; no model fitting or tuning, no logical reasoning claim',complete=complete,reason=reason,source=R,completed_fields=completed_fields,completed_events=completed_events,actual_attempted_events=events,old_nll_bits=[v/S for v in tot[0]],lcp_raw_gain_bits=[v/S for v in tot[1]],direct_same_code_raw_gain_bits=[v/S for v in tot[2]],direct_boundary_raw_gain_bits=[v/S for v in tot[3]],lcp_minus_direct_same_code_bits=[(tot[1][0]-tot[2][1])/S,(tot[1][1]-tot[2][0])/S],lcp_minus_boundary_bits=[(tot[1][0]-tot[3][1])/S,(tot[1][1]-tot[3][0])/S],seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path(out+'.json').write_text(json.dumps(D0,indent=2));return D0
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),sys.argv[2]),indent=2))
