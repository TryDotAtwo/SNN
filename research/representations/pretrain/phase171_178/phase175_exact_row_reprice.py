"""Actual full-joint price of finite exact answer-row ticket alternatives.
Fixed learned operation program and actual whole source row exposures.
All integer scales 1..actual group N plus observed shared rows; no arbitrary
cutoff or answer labels in execution. Whole CP and strict replay authority.
"""
from pathlib import Path
from collections import Counter,defaultdict
from raw_lexical_odds import read_frames
from raw_typed_answer import Model,Bare,AnswerStats,AnswerRow,verify
from phase171_joint_answer_train import read_joint,joint
from predictive_state_operations import Work,Refused
import sys,json,time,resource

def replace(M,old,new):
 d=new if M.default==old else M.default
 R=tuple((s,tuple((k,new if r==old else r)for k,r in A))for s,A in M.readouts)
 return Model(M.scheme,M.value_types,M.op_types,M.effects,M.esigs,M.answers,d,R)

def run(inp,ans,seedpath,sec,records):
 t=time.perf_counter();end=t+sec;I,Y=read_frames(inp,ans);X=tuple((r['source'],r['query'],a)for r,a in zip(I,Y));P,gate,G,M=read_joint(Path(seedpath).read_bytes());bits=(len(X)*128).bit_length()+1;scale=1<<bits;A=M.answers;W=Work(sys.maxsize,records,sec);H=AnswerStats(tuple(sorted(Counter(Y).items())),bits);B=Bare(A,AnswerRow.counts(H,A));base_score=verify(B,X,bits,W);base=joint(P,gate,G,B.wire());baseline=tuple(v-8*len(base)*scale for v in base_score['raw']);z=joint(P,gate,G,M.wire());q=verify(M,X,bits,W);paid=tuple(v-8*len(z)*scale for v in q['raw']);stats=Counter();hist=[];complete=False;reason=None;best=(M,z,q,paid)
 try:
  while time.perf_counter()<end and not isinstance(M,Bare):
   H={}
   for s,q,y in X:
    r=M.row(s,q,W);H[r]=H.get(r,Counter());H[r][y]+=1
   S={r:AnswerStats(tuple(sorted(C.items())),bits)for r,C in H.items()};R={r:e.score(r,A)for r,e in S.items()};L=sum(a for a,b in R.values());U=sum(b for a,b in R.values());assert max(L,best[2]['raw'][0])<=min(U,best[2]['raw'][1]);candidate=None
   for r,e in S.items():
    Q=set(S)|{r,AnswerRow.counts(e,A)}
    for n in range(1,e.N+1):
     W.charge(1,kind='actual finite scale candidate');Q.add(AnswerRow.scaled(e,A,n))
    for w in Q:
     if w==r:continue
     stats['offered']+=1;v=e.score(w,A);a=L-R[r][0]+v[0];b=U-R[r][1]+v[1];m=replace(M,r,w);c=joint(P,gate,G,m.wire());fee=8*len(c)*scale;stats['priced']+=1
     if a-fee>paid[1] and (candidate is None or a-fee>candidate[0]):candidate=(a-fee,m,c,(a,b))
     W.charge(1,kind='actual full source row price')
   if candidate is None:complete=True;break
   _,M,z,est=candidate;M=read_joint(z)[-1];q=verify(M,X,bits,W);assert max(est[0],q['raw'][0])<=min(est[1],q['raw'][1]);p=tuple(v-8*len(z)*scale for v in q['raw']);assert p[0]>paid[1];paid=p;best=(M,z,q,paid);hist.append(dict(bytes=len(z),hits=q['hits'],NLL=[-q['raw'][1]/scale,-q['raw'][0]/scale],paid_gain_vs_same_input=[(paid[0]-baseline[1])/scale,(paid[1]-baseline[0])/scale],elapsed=time.perf_counter()-t))
 except (Refused,MemoryError,RecursionError)as e:reason=str(e)
 M,z,q,paid=best;R=dict(scope='TRAIN actual shared input joint fixed operation row ticket finite menu; no heldout',baseline_bytes=len(base),baseline_hits=base_score['hits'],joint_bytes=len(z),hits=q['hits'],NLL=[-q['raw'][1]/scale,-q['raw'][0]/scale],paid_gain_same_input=[(paid[0]-baseline[1])/scale,(paid[1]-baseline[0])/scale],strict_winner=paid[0]>baseline[1],complete_local=complete,reason=reason,stats=dict(stats),history=hist,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return R,z
if __name__=='__main__':
 R,z=run(sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]),int(sys.argv[5]));Path('phase175_row_reprice.json').write_text(json.dumps(R,indent=2));Path('phase175_row_reprice.private.bin').write_bytes(z);print(json.dumps(R))
