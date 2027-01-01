"""Shared proper input-law + typed answer CP, finite exact local learning.
Input gate fixed from already measured source; same law in every candidate.
Only strict verified whole joint paid answer improvements count. Internal
active-path proposals may be negative vs stronger whole baseline; reported.
"""
import sys,json,time,resource
from pathlib import Path
from collections import Counter
from itertools import chain
from raw_lexical_odds import read_frames,put,get
from raw_typed_grammar import Grammar,Scheme
from raw_typed_answer import Model,Bare,AnswerRow,AnswerStats,build_trace,verify,compact_scheme_wire,compact_scheme_read,code_floor
from causal_native_package import Reader,finish
from phase165_joint_raw_grammar import blob,readblob
from rta_all_use import Epoch,ContrastProposals
from predictive_state_operations import Work,Refused

def gwire(G):return min(b'\0'+G.wire(),b'\1'+compact_scheme_wire(Scheme(G,0,1,0)),key=lambda x:(len(x),x))
def gread(z):
 if z[0]==0:return Grammar.read(z[1:])
 if z[0]!=1:raise ValueError('actual grammar codec')
 R=Reader(z[1:]);S=compact_scheme_read(R);finish(R,compact_scheme_wire(S));assert S.mode==0 and S.max_nodes==1 and S.max_scope==0 and not S.core_map;return S.G

def joint(P,gate,G,cp):
 m=Model.read(cp);q=b'JXA1'+blob(P)+put(gate[0])+put(gate[1]);w=m.wire()
 if isinstance(m,Bare):return q+b'\0'+blob(gwire(G))+blob(w)
 assert m.scheme.G.wire()==G.wire();return q+b'\1'+blob(w)
def read_joint(z):
 if z[:4]!=b'JXA1':raise ValueError('actual joint CP')
 P,p=readblob(z,4);a,p=get(z,p);b,p=get(z,p);tag=z[p];p+=1
 if tag==0:g,p=readblob(z,p);G=gread(g);w,p=readblob(z,p);M=Model.read(w);assert isinstance(M,Bare)
 elif tag==1:w,p=readblob(z,p);M=Model.read(w);assert isinstance(M,Model);G=M.scheme.G
 else:raise ValueError('actual joint tag')
 assert p==len(z) and joint(P,(a,b),G,M.wire())==z;return P,(a,b),G,M

def run(inp,ans,seedpath,seconds,records,mode=None):
 t=time.perf_counter();end=t+seconds;I,Y=read_frames(inp,ans);X=tuple((r['source'],r['query'],a)for r,a in zip(I,Y));bits=(len(X)*128).bit_length()+1;scale=1<<bits;A=tuple(sorted(set(Y)));H=AnswerStats(tuple(sorted(Counter(Y).items())),bits);B=Bare(A,AnswerRow.counts(H,A));P=Path('phase166_joint_input_ppm.private.bin').read_bytes();gate=tuple(json.load(open('phase170_ppm_reserve_grammar.json'))['best']['rate']);seed=Model.read(Path(seedpath).read_bytes());G=seed.scheme.G;S=seed.scheme if mode is None else Scheme(G,mode,seed.scheme.max_nodes,seed.scheme.max_scope,seed.scheme.value_mode,seed.scheme.core_map);K=seed.effects.K;receipt=Path('phase170_ppm_reserve_grammar.private.bin').read_bytes();assert receipt[:4]==b'JMR1';p0,j0=readblob(receipt,4);g0,j0=readblob(receipt,j0);a0,j0=get(receipt,j0);b0,j0=get(receipt,j0);assert j0==len(receipt) and p0==P and (a0,b0)==gate and g0==b'JAG1'+blob(G.wire());floor=code_floor(S,A,True);active_floor=len(b'JXA1'+blob(P)+put(gate[0])+put(gate[1])+b'\1')+len(put(floor))+floor;W=Work(sys.maxsize,records,seconds);base=verify(B,X,bits,W);basecp=joint(P,gate,G,B.wire());B0=tuple(v-8*len(basecp)*scale for v in base['raw']);T,A0,report=build_trace(X,S,W,bits,records);assert A0==A
 start=seed if mode is None else None;hist=[];stat=Counter();reason=None;complete=False;bestglobal=(B0[0],basecp,base['raw'],base['hits']);last=None
 def independent(c,estimate=None):
  z=joint(P,gate,G,c);p,g,G0,m=read_joint(z);assert p==P and g==gate and G0.wire()==G.wire();q=verify(m,X,bits,W);r=tuple(q['raw']);a=tuple(v-8*len(z)*scale for v in r)
  if estimate is not None:assert max(estimate[0],r[0])<=min(estimate[1],r[1]);return z,m,a,r,q['hits']
  return z,m,a,r,q['hits']
 try:
  while time.perf_counter()<end:
   E=Epoch(T,S,K,A,bits,W,records,start);c=E.wire();z,m,paid,raw,hits=independent(c,E.raw)
   current=(paid,z,m,raw,hits);last=current
   if paid[0]>max(bestglobal[0],B0[1]):bestglobal=(paid[0],z,raw,hits)
   stat['epochs']+=1; chosen=None
   # No arbitrary number of rounds. First strict local paid improvement
   # under complete code and independent score; keep active seed path
   # separate from global bare control to avoid immediate collapse.
   for J in chain(E.edits(),ContrastProposals(E,records).offers()):
    stat['offered']+=1;D=E.trial(J);stat['dirty_effects']+=D.dirty_effects;stat['changed_calls']+=D.changed_calls
    # Universal lower physical cost is the actual constant joint control,
    # but active candidates can never be omitted just by numeric estimate.
    if D.raw[1]-8*active_floor*scale<=paid[1]:continue
    cp=E.wire(D);m0=Model.read(cp)
    if isinstance(m0,Bare):continue
    v=joint(P,gate,G,cp);fee=8*len(v)*scale;stat['priced']+=1
    if D.raw[0]-fee<=paid[1]:continue
    q,m2,pay,rx,h=independent(cp,D.raw)
    if pay[0]<=paid[1]:continue
    chosen=(q,m2,pay,rx,h);stat['verified_accepted']+=1
    hist.append(dict(bytes=len(q),paid=[x/scale for x in pay],hits=h,raw_NLL=[-rx[1]/scale,-rx[0]/scale],elapsed=time.perf_counter()-t))
    if pay[0]>max(bestglobal[0],B0[1]):bestglobal=(pay[0],q,rx,h)
    break
   if chosen is None:complete=True;break
   q,start,pay,rx,h=chosen;last=(pay,q,start,rx,h)
 except (Refused,MemoryError,RecursionError)as e:reason=str(e)
 # Report actual best active path vs same input law; do not claim global.
 W2=Work(sys.maxsize,records,30);M=read_joint(bestglobal[1])[-1];q=verify(M,X,bits,W2);bestpaid=tuple(v-8*len(bestglobal[1])*scale for v in q['raw']);R=dict(scope='TRAIN exact shared-input paid answer extension; same fixed normalized input law, finite local offers, no heldout',mode=S.mode,trace=report,baseline_bytes=len(basecp),baseline_NLL=[-base['raw'][1]/scale,-base['raw'][0]/scale],baseline_hits=base['hits'],baseline_paid=[v/scale for v in B0],best_bytes=len(bestglobal[1]),best_hits=q['hits'],best_NLL=[-q['raw'][1]/scale,-q['raw'][0]/scale],paid_gain_vs_same_input=[(bestpaid[0]-B0[1])/scale,(bestpaid[1]-B0[0])/scale],strict_winner=bestpaid[0]>B0[1],last_active=None if last is None else dict(bytes=len(last[1]),hits=last[4],paid=[v/scale for v in last[0]],NLL=[-last[3][1]/scale,-last[3][0]/scale]),history=hist,stats=dict(stat),complete_local=complete,reason=reason,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return R,bestglobal[1],last[1]if last else basecp
if __name__=='__main__':
 R,z,a=run(sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]),int(sys.argv[5]),None if len(sys.argv)==6 else int(sys.argv[6]));p='phase171_joint_answer'+(''if len(sys.argv)==6 else '_mode'+sys.argv[6]);Path(p+'.json').write_text(json.dumps(R,indent=2));Path(p+'.private.bin').write_bytes(z);Path(p+'_active.private.bin').write_bytes(a);print(json.dumps({k:v for k,v in R.items()if k!='history'}))
