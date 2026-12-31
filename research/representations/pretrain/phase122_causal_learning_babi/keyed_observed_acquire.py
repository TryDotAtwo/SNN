"""One source-derived shared stochastic write-gate birth over actual
frozen KWR1 programs. No new raw hypotheses or target annotations.
Exact single-skip all-use derivative and disjoint lower, robust
optimistic whole-score upper, actual code. At most one full candidate
chart replay, only strict certified paid improvement accepted.
"""
from pathlib import Path
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
from time import perf_counter
import argparse,json,hashlib,resource,sys,os
from reward_transducer_search import Meter,Refuse,uv
from morphology_raw_prequential import root_neighbor,width_caps
from keyed_observed_effect import Model
from keyed_observed_chart import Compiler,Chart,Read,Write,local,kernel_bound,signed_log
import causal_keyed_writer as K

@dataclass(frozen=True)
class Moment:
    count:int
    single:F # sum exact all-use single-failure likelihood ratios
    old:F
    upper:F # unconstrained history-independent ratio upper vs old

def moments(M,D,C,max_bits=None):
    """All deterministic-old uses once. A single skipped write
    affects exactly its key reads until next deterministic overwrite.
    Several keys written atomically share one event ratio."""
    def chk(q):
        if max_bits is not None and max(q.numerator.bit_length(),q.denominator.bit_length())>max_bits:raise Refuse("single-skip coefficient cap")
        return q
    V={};P=defaultdict(set);A=[];old=upper=F(1);last=dict(D.last)
    for e in D.events:
        C.charge()
        if isinstance(e,Write):
            for j,W in e.rows:
                r=len(A);A.append(F(1))
                for k,v in W:
                    C.charge();V[k]=(v,V[k][0]if k in V else None,r);P[k].add(v)
        else:
            N,Z=local(M,e,{k:v[0]for k,v in V.items()});L=chk(N/Z);old=chk(old*L)
            upper=chk(upper*kernel_bound(M,e,P)/L)
            for j,key in e.keys:
                C.charge();k=j,key
                if k not in V:continue
                v,u,i=V[k];b=M.modules[j].rate
                n=N-b*e.inverse*int(K.match(v,e.residual));z=Z-b
                if u is not None:
                    z+=b
                    if K.match(u,e.residual):n+=b*e.inverse
                A[i]=chk(A[i]*(n/z)/L)
                if last[k]==e.at:del V[k];P.pop(k,None)
        C.charge(0,len(A)+len(V)+sum(map(len,P.values())))
    return Moment(len(A),chk(sum(A,F(0))),old,upper)

def logsum(Q,bits,C):
    a=b=0
    for q in Q:
        C.charge();l,h=signed_log(q,bits);a+=l;b+=h
    return a,b
def derivative(A,d,bits,C):
    """Derivative of log exact no/one-skip lower, in natural-log units.
    Directed rational accumulation preserves sign without huge LCM."""
    B=1<<bits;a=b=0
    for u in A:
        if not u.count:continue
        C.charge();m,S=u.count,u.single
        z=-(m-1)/(1-d)+(S-1)/(1+d*(S-1))
        n=z.numerator*B;v=z.denominator;a+=n//v;b+=-((-n)//v)
    return a,b
def lower(A,q,bits,C):
    l,h=signed_log(q,bits);n=sum(max(0,u.count-1)for u in A);a,b=n*l,n*h
    for u in A:
        if not u.count:continue
        C.charge();r=q+(1-q)*u.single;z,t=signed_log(r,bits);a+=z;b+=t
    return a,b
def one_skip_bounds(A,q,bits,C):
    """Disjoint no/one-skip mass; all other configurations bounded
    by the same per-doc optimistic raw ratio. Valid finite-rate
    envelope, not independent product of distinct skipped paths."""
    a=b=0
    for u in A:
        if not u.count:continue
        C.charge();m=u.count;x=q**m;y=(1-q)*q**(m-1);l=x+y*u.single
        r=l+(1-x-m*y)*u.upper
        a+=signed_log(l,bits)[0];b+=signed_log(r,bits)[1]
    return a,b

def cell_fee_lower(M):
    """For this offered all-shared nontrivial gate family, the same
    nested KWR payload plus canonical layout; positive numerator and
    denominator require ≥1 ULEB byte each, realized at 1/2."""
    q=F(1,2);return len(Model(M,(q,)*len(M.modules)).wire())-len(M.wire())
def propose(M,A,bits,C):
    B=1<<bits;U=logsum((u.upper for u in A),bits,C);fee=8*cell_fee_lower(M);d0=derivative(A,F(0),bits,C)
    report=dict(pointwise_upper_ticks=U,minimum_uncertain_fee_bits=fee,derivative_zero_ticks=d0)
    if U[1]<=fee*B:return None,dict(report,reason="all shared nontrivial gates excluded by optimistic raw upper")
    if d0[0]<=0:return None,dict(report,reason="no certified positive first-order support; multi-skip alternative unresolved")
    # Actual deployable finite unsigned ticket fields inherited from
    # KWR width menu, not a tuned iteration count. The dyadic bracket
    # width below 1/D^2 isolates at most one exact coded rational.
    cap=width_caps()[-1];lo=F(0);hi=F(1);ambiguous=False;seed=None
    while hi-lo>F(1,cap*cap):
        C.charge();x=(lo+hi)/2;a,b=derivative(A,x,bits,C)
        if a>0:lo=x
        elif b<0:hi=x
        else:seed=x;ambiguous=True;break
    Q=set()
    for d in width_caps():
        for n in width_caps():
            C.charge()
            for x in (1-lo,1-hi)+(()if seed is None else(1-seed,)):
                if x>0:Q.update(root_neighbor(x,d,n))
            # Endpoints closest to deterministic write and no write.
            if d>1:Q.add(F(d-1,d));Q.add(F(1,d))
    best=None;trials=0
    for q in sorted(q for q in Q if 0<q<1 and q.numerator<=cap and q.denominator<=cap):
        C.charge();w=Model(M,(q,)*len(M.modules)).wire();f=8*(len(w)-len(M.wire()))
        if U[1]<=f*B:continue
        l,h=lower(A,q,bits,C);trials+=1;v=l-f*B
        if best is None or v>best[0]or v==best[0]and(len(w),w)<(len(best[2]),best[2]):best=(v,q,w,l,h,f)
    report.update(proposed_rates=trials,lower_optimum_bracket=(str(lo),str(hi)),derivative_ambiguity=ambiguous)
    if best is None:return None,dict(report,reason="no paid-feasible coded neighbor")
    v,q,w,l,h,f=best;L,H=one_skip_bounds(A,q,bits,C)
    report.update(candidate_gate=str(q),candidate_bytes=len(w),candidate_fee_bits=f,one_skip_lower_ticks=(l,h),candidate_envelope_ticks=(L,H))
    if H<=f*B:return None,dict(report,reason="selected finite-rate upper cannot pay; other rates unresolved")
    return (q,w),dict(report,reason="one supported candidate exact chart warranted; finite proposal not global optimum")

def resource_plan(as_limit,N,modules):
    vm=int(Path('/proc/self/statm').read_text().split()[0])*os.sysconf('SC_PAGE_SIZE');head=max(0,as_limit-vm)
    # Actual minimal object payload estimates separate from hard AS.
    estimate=sys.getsizeof(((),F(1)))+sys.getsizeof(F(1))+2*sys.getsizeof(0)
    records=head//max(1,estimate);work=max(1,N)*max(1,records)*max(1,modules+len(width_caps())**2)
    return dict(as_limit=as_limit,vm_before=vm,headroom=head,estimated_record_bytes=estimate,record_cap=records,work_cap=work,
        named_payload_cap=head,coefficient_bit_cap=max(1,8*head))
def run(a):
    t=perf_counter();end=t+a.seconds;oldwire=Path(a.kwr).read_bytes();M=K.Model.read(oldwire);raw=Path(a.raw).read_bytes();meta=json.loads(Path(a.metadata).read_text());sha=hashlib.sha256(raw).hexdigest()
    if meta['sha']!=sha or meta['bytes']!=len(raw)or len(meta['offsets'])!=meta['docs']+1 or meta['offsets'][0]!=0 or meta['offsets'][-1]!=len(raw)or any(x>=y for x,y in zip(meta['offsets'],meta['offsets'][1:])):raise ValueError("actual source binding")
    if not M.modules:raise ValueError("actual nonempty supported KWR source CP")
    ledger=K.load_inverse_ledger(a.ledger,sha,M.base)
    if ledger is None:raise ValueError("existing exact same-source inverse ledger")
    R=resource_plan(a.as_limit,len(raw),len(M.modules));C=Meter(R['work_cap'],R['record_cap'],max(0,end-perf_counter()));out=oldwire;report=dict(scope="KEL1 shared causal observed write effect, exact raw all-use source; no heldout or new parser",source_sha=sha,source_bytes=len(raw),docs=meta['docs'],base_bytes=len(M.base),old_bytes=len(oldwire),old_sha=hashlib.sha256(oldwire).hexdigest(),resource_plan=R)
    def finish(status):
        report.update(status=status,bytes=len(out),cp_bytes=len(out),cp_sha=hashlib.sha256(out).hexdigest(),seconds=perf_counter()-t,work=C.work,peak_named_records=C.peak,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        Path(a.out+'.bin').write_bytes(out);Path(a.out+'.json').write_text(json.dumps(report,indent=2)+'\n');return report
    try:
        S=K.Source(raw,meta['offsets'],M.base,C,ledger);E=Compiler(S,M,C);bits=E.bits;B=1<<bits
        report['compiled']=E.report();report['tick_bits']=bits
        if E.bytes>R['named_payload_cap']:raise Refuse("actual compiled event payload")
        del raw,ledger,S
        A=tuple(moments(M,d,C,R['coefficient_bit_cap'])for d in E.docs);report['live_gate_occurrences']=sum(u.count for u in A)
        old=logsum((u.old for u in A),bits,C);report['old_relative_raw_ticks']=old;report['old_paid_lower_bits']=str(F(old[0],B)-8*(len(oldwire)-len(M.base)))
        choice,pr=propose(M,A,bits,C);report['proposal']=pr
        if choice is None:return finish(pr['reason'])
        q,w=choice;del A
        D=Chart(C,M,max_payload=R['named_payload_cap'],max_bits=R['coefficient_bit_cap']);score=D.score(E.docs,(q,)*len(M.modules),bits);report['exact_candidate']=D.report();report['candidate_relative_raw_ticks']=score
        fee=8*(len(w)-len(oldwire));lo=F(score[0]-old[1],B)-fee;hi=F(score[1]-old[0],B)-fee
        report['paid_gain_vs_old_bits']=(str(lo),str(hi));report['candidate_paid_vs_base_bits']=(str(F(score[0],B)-8*(len(w)-len(M.base))),str(F(score[1],B)-8*(len(w)-len(M.base))))
        if lo>0:
            X=Model.load(w)
            if X.wire()!=w:raise RuntimeError("portable gate restore")
            out=w;return finish("strict paid exact source acceptance; unoffered gates unresolved")
        return finish("candidate not strictly paid; old deterministic CP retained")
    except (Refuse,MemoryError)as e:return finish("resource refusal; old CP retained: "+str(e))
def main():
    p=argparse.ArgumentParser()
    for k in ('kwr','raw','metadata','ledger','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args();print(json.dumps(run(a),sort_keys=True))
if __name__=='__main__':main()

