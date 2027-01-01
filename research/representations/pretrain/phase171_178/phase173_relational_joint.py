"""Actual TRAIN proper native relation overlay, exact same-input fee.
Binary latent namespace carrier is minimum nontrivial probe, arbitrary
finite row/fact/head library supported; no internal teacher labels.
"""
import sys,json,time,resource
from collections import Counter
from pathlib import Path
from raw_lexical_odds import read_frames,put
from raw_typed_answer import Model,Bare,AnswerStats,AnswerRow,Planner
from compact_relation_overlay import birth,Overlay
from relation_source_acquire import Source,linked
from phase171_joint_answer_train import joint
from phase165_joint_raw_grammar import blob
from predictive_state_operations import Work,Refused
I,Y=read_frames(sys.argv[1],sys.argv[2]);X=tuple((r['source'],r['query'],a)for r,a in zip(I,Y));bits=(len(X)*128).bit_length()+1;scale=1<<bits;A=tuple(sorted(set(Y)));H=AnswerStats(tuple(sorted(Counter(Y).items())),bits);B=Bare(A,AnswerRow.counts(H,A));S=Model.read(Path(sys.argv[3]).read_bytes()).scheme;P=Path('phase166_joint_input_ppm.private.bin').read_bytes();gate=tuple(json.load(open('phase170_ppm_reserve_grammar.json'))['best']['rate']);base=joint(P,gate,S.G,B.wire());prefix=b'JXA1'+blob(P)+put(gate[0])+put(gate[1])+b'\2';off=len(base)-len(prefix)-1;cpmax=off+(-H.score(B.default,A)[0])//(8*scale);# Use actual upper wrapper length for certain admission of any retained CP, final exact.
threshold=-8*(len(base)-len(prefix)-len(B.wire())-len(put(cpmax)))*scale
seconds=float(sys.argv[4]);rec=int(sys.argv[5]);W=Work(sys.maxsize,rec,seconds);t=time.perf_counter();semiring=int(sys.argv[6]);support=bool(int(sys.argv[7]));out={}
try:
 plans=tuple(Planner.build(S,s,q,W)for s,q,a in X);dims=tuple((n,2)for n in sorted({n for T in S.G.templates for n in T.namespaces if n is not None}));alts=tuple(AnswerRow(1,((i,dict(H.counts)[a]),))for i,a in enumerate(A));O=birth(B,dims,S.mode,semiring,False,alts,plans,rec,W,schema=S,support_head=support);Q=Source(O,X,W,rec,bits,plans=plans,source_token='actual source receipt');R=linked(Q,cp_cap=cpmax,required_paid=threshold,active_only=True,controls=True)
 out=dict(scope='actual TRAIN proper native relation overlay fixed carrier, same-input joint physical fee; no heldout',semiring=semiring,support_head=support,frames=Q.N,graphs=len(Q.graphs),fact_cells=len(Q.by_fact),head_cells=len(Q.by_head),raw_upper_bits=Q.raw_upper/scale,standalone_nonold_fee_floor_bits=Q.nonold_fee_floor()/scale,required_relative_paid_bits=threshold/scale,cp_cap=cpmax,baseline_joint_bytes=len(base),complete=R['complete'],stats=R['stats'],reason=R['reason'],universal_mixture_upper_bits=R['universal_mixture_upper']/scale,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 if R['cp']:
  c=R['cp'];m=Overlay.read(c);assert m.scheme.G.wire()==S.G.wire();j=prefix+blob(c);f=8*(len(c)-len(B.wire()))*scale;r=tuple(v+f for v in R['paid']);paid=tuple(v-8*(len(j)-len(base))*scale for v in r);out.update(candidate_joint_bytes=len(j),candidate_cp_bytes=len(c),hits=R['hits'],raw_gain_bits=[v/scale for v in r],paid_gain_same_input=[v/scale for v in paid],strict_winner=paid[0]>0,controls={k:{kk:(list(vv)if isinstance(vv,tuple)else vv) for kk,vv in v.items()}for k,v in R['controls'].items()});Path(f'phase173_relational_{semiring}_{int(support)}.private.bin').write_bytes(j)
except (Refused,MemoryError,RecursionError)as e:out=dict(status='deferred',reason=str(e),seconds=time.perf_counter()-t,work=W.n)
p=f'phase173_relational_{semiring}_{int(support)}.json';Path(p).write_text(json.dumps(out,indent=2));print(json.dumps(out))
