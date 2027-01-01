"""Root-only actual source verification of JXA1 *online* prefix law.

No fitting, no test, no raw in report. Teacher forcing feeds each
observed byte and then STOP; the Reader never receives field length.
Independent actual Phase170 all-path directed DP uses the EXISTING
old inverse packet (no second old observer). Whole-answer MAP uses
the frozen decoded row, before the actual answer bytes are decoded.

Default exact chronology; auto may switch only at a completed frame
using measured *full* prefix cost and a same-law directed companion.
"""
import time
START=time.perf_counter()
import argparse,base64,hashlib,json,math,mmap,os,resource,struct,sys
from pathlib import Path
from fractions import Fraction as F
from collections import Counter

class Mismatch(RuntimeError):pass
def require(x,k):
    if not x:raise Mismatch(k)
def load(path):
    return json.loads(Path(path).read_text())
def down(x):
    if type(x)is int:return F(x)
    if not math.isfinite(x):raise ValueError("actual finite report bound")
    return F(math.nextafter(x,-math.inf))
def up(x):
    if type(x)is int:return F(x)
    if not math.isfinite(x):raise ValueError("actual finite report bound")
    return F(math.nextafter(x,math.inf))
def prior_interval(q):
    if len(q)!=2:raise ValueError("actual ordered prior interval")
    a,b=down(q[0]),up(q[1])
    if a>b:raise ValueError("actual ordered prior bounds")
    return a,b
def overlap(a,b):
    return max(a[0],b[0])<=min(a[1],b[1])
def human(q):
    # Widen float presentation outward. Integer tick values also
    # retained as authoritative output where available.
    return [math.nextafter(float(q[0]),-math.inf),math.nextafter(float(q[1]),math.inf)]
def cmp_shift(a,k,b):
    if min(a,b)<0 or k<0:raise ValueError("actual positive dyadic comparison")
    if not a:return -int(bool(b))
    if not b:return 1
    x=a.bit_length()+k;y=b.bit_length()
    if x!=y:return 1 if x>y else -1
    z=a<<k;return (z>b)-(z<b)
def cmp_dyad(q,m,e):
    if q<=0 or m<=0:raise Mismatch("nonpositive existing old inverse")
    x=q.numerator;y=q.denominator*m
    return -cmp_shift(y,e,x)if e>=0 else cmp_shift(x,-e,y)
def packet_row(B,i):
    return struct.unpack_from("<QqQq",B,12+32*i)

class Score:
    """Streaming directed log ledger of exact/boxed whole fields.
    No retained per-field huge factors. Existing mantissa_bounds
    width<=3 ticks per exact integer factor; precision from actual
    complete number of fields and requested total tick error."""
    def __init__(self,p,log):
        self.p=p;self.log=log;self.l=0;self.h=0;self.n=0;self.max_bits=0
    def nll(self,q):
        if not 0<q<=1:raise Mismatch("actual positive whole-field mass")
        a,b=self.log(q.numerator,self.p);c,d=self.log(q.denominator,self.p)
        self.max_bits=max(self.max_bits,q.numerator.bit_length(),q.denominator.bit_length())
        return c-b,d-a
    def add(self,q):
        if type(q)is tuple:
            a,b=q;require(0<a<=b<=1,"actual ordered field probability enclosure")
            l=self.nll(b)[0];h=self.nll(a)[1]
        else:l,h=self.nll(q)
        self.l+=l;self.h+=h;self.n+=1
    @property
    def bound(self):return F(self.l,1<<self.p),F(self.h,1<<self.p)
    def receipt(self):
        return dict(fields=self.n,tick_bits=self.p,ticks=[self.l,self.h],NLL=human(self.bound),maximum_factor_bits=self.max_bits)

def reference_quote(M,n,prec):
    # Named payload of actual old packet rows, two prefix-product
    # arrays, one DP chart (lo/hi sequential), and max distinct
    # atom match endpoints per cut. NOT Python/Decimal RSS.
    a=max((len(w)for w,c in M.atoms),default=0)
    states=sum(2*len(t.anchors)for t in M.G.templates)
    matches=(n+1)*(min(n,a)+1)
    cell=16+(4*prec+7)//8
    return 32*n+cell*(n+1)*(2+states)+16*matches

def reference_named(M):
    # Actual counted atom literal bytes, possible trie prefixes and
    # row counters; owner Python object heap and temporary parser
    # work still governed by hard AS/outer wall.
    W=sum(len(w)for w,c in M.atoms)
    return 50+sum(16+len(w)+max(1,(c.bit_length()+7)//8)for w,c in M.atoms)+64*(1+W)+sum(16 for t,d in M.rows for c in(*t,*d))

def field_reference(M,w,j,packet,at,prec,gate,length,prefix_inv,ratio):
    rows=tuple(packet_row(packet,i)for i in range(at,at+len(w)))
    PL=prefix_inv(rows,prec,True);PU=prefix_inv(rows,prec,False);A=M.matches(w)
    l=F(ratio(M,w,j,A,PL,PU,prec,True));h=F(ratio(M,w,j,A,PL,PU,prec,False))
    require(0<l<=h,"actual Phase170 ratio enclosure")
    a,b=length[j];z=F(a*b**len(w),(a+b)**(len(w)+1))
    p=F(1)/F(PU[-1]);q=F(1)/F(PL[-1])
    lo=p*((1-gate)*z+gate*l);hi=min(F(1),q*((1-gate)*z+gate*h))
    require(0<lo<=hi,"actual prior whole-field directed mass")
    M.update(w,j)
    return lo,hi

def read_pair(a,b,hash_a,hash_b):
    x=a.readline();y=b.readline()
    if not x and not y:return None
    require(bool(x)and bool(y),"actual paired source/answer extent")
    hash_a.update(x);hash_b.update(y);A=json.loads(x);B=json.loads(y)
    require(type(A)is dict and type(B)is dict and A.get("id")==B.get("id")and "id"in A and "id"in B,"actual paired source framing")
    require(set(A)=={"id","source","query"}and set(B)=={"id","answer"},"actual source-only frame schema")
    return base64.b64decode(A["source"],validate=True),base64.b64decode(A["query"],validate=True),B,len(x)+len(y)

def verify_old(r,packet,i,y):
    # Existing PBI1 is INVERSE old probability, not probability.
    r.ready();m,e,n,f=packet_row(packet,i);p=r.old(y)
    z=1/p
    require(cmp_dyad(z,m,e)>=0 and cmp_dyad(z,n,f)<=0,'actual exact PPM target outside frozen PBI1 inverse')
    # Original independent reference constructs dyadic integers;
    # do not admit a corrupt huge exponent as a resource loophole.
    if max(abs(e),abs(f))+64>r.L.bits:raise Mismatch('actual inverse packet limb contract')
    return p

def exact_field(r,w,packet,at,L,stats):
    z=F(1)
    for i,y in enumerate(w):
        verify_old(r,packet,at+i,y);stats["old_targets_verified"]+=1
        q=r.observe(y);stats['input_bytes_committed']+=1;z=L.mul(z,q)
        if r.V is not None:
            stats["max_ready_records"]=max(stats["max_ready_records"],len(r.V.D))
            stats["max_ready_named"]=max(stats["max_ready_named"],r.V.named)
    q=r.observe(256);require(0<q<=1,'actual positive input STOP')
    stats['online_input_stops']+=1;z=L.mul(z,q)
    return z

def run(a):
    # Heavy dependency import is inside full host/AS and wall cost.
    from jmr_online import Reader,Spec,Limits
    from raw_typed_answer import Bare
    from predictive_state_operations import Work,Refused
    from phase167_adaptive_raw_grammar import Adaptive
    from phase170_ppm_reserve_grammar import prefix_inv,ratio
    from big_factor_log_intervals import mantissa_bounds
    C=Path(a.cp).read_bytes();M=Spec.read(C)
    old=Path(a.ppm_cp).read_bytes()
    require(M.answer is not None and M.P.wire()==old,"actual joint/old CP binding")
    I=load(a.prior_ppm_report);J=load(a.prior_grammar_report);A=load(a.prior_answer_report)
    Fm=int(I["frames"]);N=int(I["raw_bytes"]);require(Fm>0 and N>=0,"actual prior source geometry")
    require(J["fields"]==2*Fm and J["paid_winner"] and F(*J["best"]["rate"])==M.gate,
            "actual prior accepted input gate")
    jmr=Spec(M.P,M.G,M.gate).wire()
    require(jmr==Path(a.prior_jmr_cp).read_bytes(),'actual prior accepted JMR CP byte binding')
    require(len(jmr)==J["best"]["bytes"]and len(old)==I["best"]["bytes"]and len(C)==A["joint_bytes"],
            "actual prior physical CP extents")
    prior_base=prior_interval(I["best"]["raw_NLL"]);prior_gain=prior_interval(J["best"]["paid"])
    fee=8*(len(jmr)-len(old));prior_input=(prior_base[0]-prior_gain[1]-fee,prior_base[1]-prior_gain[0]-fee)
    prior_answer=prior_interval(A["NLL"])
    baseline=None;basebytes=0
    if a.baseline_cp:
        z=Path(a.baseline_cp).read_bytes();Z=Spec.read(z)
        require(isinstance(Z.answer,Bare)and Z.P.wire()==M.P.wire()and Z.G.wire()==M.G.wire()and Z.gate==M.gate,
                "actual identical input law matched bare answer")
        require(len(z)==A["baseline_bytes"],"actual prior baseline physical tariff")
        baseline=Z.answer;basebytes=len(z)
    epsilon=F(a.log_error);require(epsilon>0,"actual positive aggregate log error contract")
    # Input and answer combined have at most 6*frames factors; ≤3
    # ticks per factor. Same precision sufficient for each subtotal.
    p=2
    while F(18*Fm,1<<p)>epsilon/2:p+=1
    input_score=Score(p,mantissa_bounds);answer_score=Score(p,mantissa_bounds);base_score=Score(p,mantissa_bounds)
    remain=a.seconds-(time.perf_counter()-START)
    if remain<=0:raise Refused('actual startup consumed wall budget')
    L=Limits(a.named_bytes,a.integer_bits,a.work,remain)
    remain=a.seconds-(time.perf_counter()-START)
    if remain<=0:raise Refused('actual startup consumed wall budget')
    W=Work(a.work,a.answer_records,remain)
    ref=Adaptive(M.G);prec=int(J["precision"]);require(prec>0,"actual prior directed precision")
    stats=Counter();timing=Counter();mode=a.route
    directed=None
    if a.route in("auto","directed"):
        try:from jmr_directed import Session as directed
        except ImportError:
            if a.route=="directed":raise
    use_directed=(a.route=="directed");first_switch=None
    source_hash=hashlib.sha256();answer_hash=hashlib.sha256();status="complete";reason=None
    expected_symbols=N+2*Fm;physical_packet=0;worst_exact_cost=0.;worst_directed_cost=0.;frames=0;hit=0;basehit=0;map_count=0;base_map_count=0
    start=START
    with open(a.inverse_packet,"rb")as fp, mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ)as P,open(a.source_frames,"rb")as sf,open(a.answer_frames,"rb")as af:
        physical_packet=len(P)
        require(P[:4]==b"PBI1"and len(P)==12+32*N and struct.unpack_from("<Q",P,4)[0]==N,
                "actual frozen inverse packet extent")
        external=physical_packet+reference_named(ref)+(len(C)+len(old)+basebytes)
        r=Reader(C,L,W,_external=external)
        pos=0
        try:
            while True:
                L.check();s0=time.perf_counter();z=read_pair(sf,af,source_hash,answer_hash)
                if z is None:break
                src,query,answer,linebytes=z
                require(frames<Fm,"actual source frame count")
                r.external=external+linebytes+len(src)+len(query);r.ready()
                route="directed"if use_directed else"exact"
                frame_symbols=len(src)+len(query)+2
                for j,w in enumerate((src,query)):
                    require(r.phase==j and pos+len(w)<=N,"actual input causal extent")
                    t=time.perf_counter()
                    if use_directed:
                        T=directed(r,precision=prec,error=epsilon/(4*Fm))
                        for i,y in enumerate(w):
                            p0=verify_old(r,P,pos+i,y);stats["old_targets_verified"]+=1
                            T.observe(y,p0);stats["input_bytes_committed"]+=1
                        z=T.stop();del T;stats['online_input_stops']+=1
                    else:z=exact_field(r,w,P,pos,L,stats)
                    timing[route+"_online_input_seconds"]+=time.perf_counter()-t
                    t=time.perf_counter();r.ready();L.check(0,reference_quote(ref,len(w),prec),"actual independent Phase170 chart admission")
                    prior=field_reference(ref,w,j,P,pos,prec,M.gate,M.P.length,prefix_inv,ratio)
                    timing["independent_input_reference_seconds"]+=time.perf_counter()-t
                    q=(z,z)if type(z)is not tuple else z
                    require((prior[0]<=z<=prior[1])if type(z)is not tuple else overlap(q,prior),
                            "actual online whole prefix/STOP vs prior all-path law")
                    input_score.add(z);stats[route+"_parity_input_fields"]+=1
                    if type(z)is tuple:
                        stats["directed_interval_overlap"]+=1
                        if prior[0]<=z[0]<=z[1]<=prior[1]:stats["directed_contained_in_reference"]+=1
                    pos+=len(w);external=physical_packet+reference_named(ref)+(len(C)+len(old)+basebytes)
                    r.external=external+linebytes+len(src)+len(query);r.ready()
                # Actual selected row already prepared by reader at
                # query STOP. MAP before decode of any gold bytes.
                t=time.perf_counter();require(r.phase==2 and r.answer is not None,"actual answer phase")
                row=r.answer.row;pred=row.map(M.answer.answers)
                bp=None if baseline is None else baseline.default.map(baseline.answers)
                gold=base64.b64decode(answer["answer"],validate=True)
                r.external+=len(gold)+len(pred)+(0 if bp is None else len(bp));r.ready()
                direct=row.prob(M.answer.answers,gold);z=F(1)
                for y in gold:
                    q=r.observe(y);stats['answer_bytes_committed']+=1;z=L.mul(z,q)
                q=r.observe(256);stats['online_answer_stops']+=1;z=L.mul(z,q)
                require(z==direct,'actual decoded answer whole prefix/STOP exact equality')
                answer_score.add(z);hit+=int(pred==gold);map_count+=1
                if baseline is not None:
                    base_score.add(baseline.default.prob(baseline.answers,gold));basehit+=int(bp==gold);base_map_count+=1
                timing["answer_map_and_exact_score_seconds"]+=time.perf_counter()-t
                frames+=1;stats[route+"_frames"]+=1;r.external=external;r.ready()
                cost=(time.perf_counter()-s0)/frame_symbols
                if use_directed:worst_directed_cost=max(worst_directed_cost,cost)
                else:worst_exact_cost=max(worst_exact_cost,cost)
                # Measured full prefix rate, no arbitrary small
                # panel. Conservative empirical max, NOT a bound on
                # unknown future runtime. Auto no quality change.
                left=expected_symbols-pos-2*frames
                estimate=worst_exact_cost*max(0,left);remain=a.seconds-(time.perf_counter()-START)
                if a.route=="auto"and directed is not None and not use_directed and left>0 and estimate>remain:
                    use_directed=True;first_switch=dict(after_frames=frames,remaining_input_symbols=left,measured_worst_full_seconds_per_symbol=worst_exact_cost,predicted_remaining_exact_seconds=estimate,remaining_wall=remain)
            require(frames==Fm and pos==N and r.phase==0 and r.inputs==2*Fm and r.answers==Fm,
                    "actual complete source/field extent")
        except Refused as e:status="resource_partial";reason=str(e)
        except MemoryError:status="resource_partial";reason="actual allocation refusal"
        except Mismatch as e:status="mismatch";reason=str(e)
        R=r.receipt()
        pos_done=pos
    complete=(status=="complete"and frames==Fm and pos_done==N)
    answer_receipt=answer_score.receipt();input_receipt=input_score.receipt()
    checks=dict(input_prior_overlap=None if not complete else overlap(input_score.bound,prior_input),
                answer_prior_overlap=None if not complete else overlap(answer_score.bound,prior_answer),
                answer_prior_map_equal=None if not complete else hit==A["hits"])
    paid=None;prior_paid=None
    if baseline is not None:
        paid=(base_score.bound[0]-answer_score.bound[1]-8*(len(C)-basebytes),base_score.bound[1]-answer_score.bound[0]-8*(len(C)-basebytes))
        prior_paid=prior_interval(A["paid_gain_same_input"])
        checks["answer_paid_prior_overlap"]=None if not complete else overlap(paid,prior_paid)
    if complete and not all(checks.values()):status='mismatch';reason='actual full aggregate prior comparison';complete=False
    if complete and input_score.bound[1]-input_score.bound[0]>epsilon:
        status='mismatch';reason='actual aggregate directed log width contract';complete=False
    return dict(scope="TRAIN-only causal online prefix/STOP replay, frozen actual CP, no target field length in model, actual whole-string MAP policy",
        status=status,reason=reason,complete=complete,cp_bytes=len(C),cp_sha256=hashlib.sha256(C).hexdigest(),
        old_cp_bytes=len(old),frozen_input_jmr_bytes=len(jmr),baseline_bytes=basebytes,
        source_frames_expected=Fm,source_frames_completed=frames,input_bytes_expected=N,input_bytes_reference_complete=pos_done,
        input_fields_reference_complete=input_score.n,answer_fields_complete=answer_score.n,
        input_score=input_receipt,answer_score=answer_receipt,answer_map_hits=hit,answer_map_denominator=map_count,
        matched_baseline_score=None if baseline is None else base_score.receipt(),matched_baseline_hits=None if baseline is None else basehit,matched_baseline_map_denominator=None if baseline is None else base_map_count,
        paid_answer_gain=None if paid is None else human(paid),prior_input_NLL=human(prior_input),prior_answer_NLL=human(prior_answer),
        prior_paid_answer_gain=None if prior_paid is None else human(prior_paid),prior_checks=checks,
        packet_bytes=physical_packet,input_prefix_stream_sha256=source_hash.hexdigest(),answer_prefix_stream_sha256=answer_hash.hexdigest(),
        exact_directed_stats=dict(stats),stage_seconds=dict(timing),route_requested=a.route,directed_available=directed is not None,
        measured_worst_full_exact_seconds_per_input_symbol=worst_exact_cost,measured_worst_full_directed_seconds_per_input_symbol=worst_directed_cost,
        auto_switch=first_switch,reader=R,answer_work=dict(work=W.n,peak_records=W.peak,stages=dict(W.stats)),
        total_seconds=time.perf_counter()-START,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        hard_AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],log_tick_error_contract=str(epsilon/2),directed_total_input_error_contract=str(epsilon/2),
        empirical_budget_forecast_not_worst_case_proof=True)

def main():
    P=argparse.ArgumentParser()
    P.add_argument('--cp',required=True);P.add_argument('--ppm-cp',required=True);P.add_argument('--prior-jmr-cp',required=True);P.add_argument('--baseline-cp')
    P.add_argument("--source-frames",required=True);P.add_argument("--answer-frames",required=True);P.add_argument("--inverse-packet",required=True)
    P.add_argument("--prior-ppm-report",required=True);P.add_argument("--prior-grammar-report",required=True);P.add_argument("--prior-answer-report",required=True)
    P.add_argument("--seconds",type=float,required=True);P.add_argument("--as-limit",type=int);P.add_argument("--named-bytes",type=int)
    P.add_argument("--integer-bits",type=int);P.add_argument("--work",type=int,default=sys.maxsize);P.add_argument("--answer-records",type=int)
    P.add_argument("--log-error",default="1/128");P.add_argument("--route",choices=("exact","auto","directed"),default="auto");P.add_argument("--report",required=True)
    a=P.parse_args()
    if not math.isfinite(a.seconds)or a.seconds<=0:raise ValueError("actual positive wall contract")
    if a.as_limit is not None:
        lo,hi=resource.getrlimit(resource.RLIMIT_AS)
        if a.as_limit<1 or hi!=resource.RLIM_INFINITY and a.as_limit>hi:raise ValueError("actual admissible AS")
        resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,hi))
    if a.named_bytes is None:
        a.named_bytes=resource.getrlimit(resource.RLIMIT_AS)[0]
        if a.named_bytes==resource.RLIM_INFINITY:raise ValueError("declare actual named byte cap or hard AS")
    if a.integer_bits is None:a.integer_bits=8*a.named_bytes # one maximum named integer, NOT fitted width
    if a.answer_records is None:a.answer_records=a.named_bytes # owner logical record cap, hard AS authoritative
    try:R=run(a)
    except (MemoryError,Mismatch,RuntimeError)as e:
        # Actual runtime Refused is imported by run; avoid any raw
        # object repr for unexpected decoder/adapter exceptions.
        reason=str(e)if isinstance(e,Mismatch)or type(e).__name__=='Refused'else type(e).__name__
        R=dict(status='startup_resource_or_contract_refusal',complete=False,reason=reason,total_seconds=time.perf_counter()-START,
            peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # No per-frame output, no private bytes. Atomic aggregate only.
    path=Path(a.report);tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(R,indent=2));os.replace(tmp,path);print(json.dumps(R))
    return 0 if R.get("complete")else 2

if __name__=="__main__":raise SystemExit(main())

