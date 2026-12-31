"""All source guard support classes, exact routing of one already
acquired proper Row. No per-guard row fitting or atom histogram.

Neutral PST1 base, one clone with fixed actual Row. Shared map set or
toggle only reaches clone. For actual sorted triggers in each reset
doc, absorbing uses signed row-gain suffix after first trigger;
toggle uses alternating suffix sums. Per-event directed integer ticks
are additive; alternate sums computed on SAME lower (upper) ticks,
not subtracting unrelated log intervals. Packed cumulative arrays and
DFS merge of disjoint child atom postings; no N Python interval
objects. All support classes priced exact physical guard/map fee,
actual decoded whole source replay verifies selected code.
"""
from array import array
from heapq import merge
from bisect import bisect_right
from fractions import Fraction as F
from collections import Counter
import sys,resource
from predictive_state_operations import Model,Row,Refused,ticks
from reward_transducer_search import uv
from pst_guard_forest_v2 import Forest,field_delta,tail_bytes
from pst_compact_acquire_v2 import Postings,code_for,as_admit

class Signed:
    def __init__(self,bound):
        self.width=max(1,(bound.bit_length()+8)//8);self.code=None
        for c,w in (('b',1),('h',2),('i',4),('q',8)):
            if array(c).itemsize==w and self.width<=w:self.code=c;self.width=w;break
        self.A=array(self.code)if self.code is not None else bytearray();self.append(0)
    def append(self,x):
        if self.code is not None:self.A.append(x)
        else:self.A.extend(x.to_bytes(self.width,'little',signed=True))
    def __getitem__(self,i):
        if self.code is not None:return int(self.A[i])
        a=i*self.width;return int.from_bytes(self.A[a:a+self.width],'little',signed=True)
    @property
    def bytes(self):return sys.getsizeof(self.A)

class PositiveSuffix:
    """Signed tick reference positive part is nonnegative monotone."""
    def __init__(self,P,a,b):self.P=P;self.a=a;self.b=b
    def __len__(self):return self.b-self.a+1
    def __getitem__(self,i):
        if not 0<=i<len(self):raise IndexError
        return self.P[self.b]-self.P[self.a+i]

class Prefix:
    def __init__(self,T,B,row,bits,W,external):
        self.T=T;self.B=B;self.O=B.O;self.V={};nlo=nhi=pos=0;bound=0
        for k,p in T.P.items():
            W.charge(1,external+len(self.V),'fixed_row_atom_ticks');a,b=ticks(row.prob(p,k[1])/p,bits);self.V[k]=(a,b)
            n=len(B.post[B.ids[k]]);nlo+=n*a;nhi+=n*b;pos+=n*max(0,b);bound+=n*max(abs(a),abs(b))
        self.total=(nlo,nhi);self.positive=pos;self.bound=bound;self.external=external+len(self.V);self.L=self.H=self.P=None
    def build(self,W):
        n=self.T.N;w=max(1,(self.bound.bit_length()+8)//8);w=next((x for x in(1,2,4,8)if x>=w),w)
        # Actual packed payload upper (each absolute prefix <= sum
        # absolute per-event ticks); no arbitrary integer width cap.
        if self.external+3*(n+1)>W.rc or not as_admit(3*(n+1)*w):raise Refused('actual fixed-row prefix capacity')
        L=Signed(self.bound);H=Signed(self.bound);P=Signed(self.bound);a=b=p=0
        for D in self.T.docs:
            for k in D:
                W.charge(1,self.external+3*(n+1),'fixed_row_packed_prefix');x,y=self.V[k];a+=x;b+=y;p+=max(0,y);L.append(a);H.append(b);P.append(p)
        if(a,b)!=(self.total)or p!=self.positive:raise AssertionError('actual prefix/atom totals')
        self.L,self.H,self.P=L,H,P;self.records=3*(n+1);self.payload=L.bytes+H.bytes+P.bytes
    def upper_rows(self):return tuple(PositiveSuffix(self.P,a,b)for a,b in zip(self.O,self.O[1:]))
    def suffix(self,d,p):
        b=self.O[d+1];return self.L[b]-self.L[p+1],self.H[b]-self.H[p+1]

def fit_fixed_row(tape,row,work,competitor_paid=0,cp_cap=None,progress=None,postings=None,external_records=0):
    """One actual fixed-row architecture search, exact all source
    single guards / two entry maps. competitor_paid is verified
    same-base paid lower in the existing source bits scale; e.g.
    independently trained row-only model. No claim all row choices.
    """
    if not isinstance(row,Row)or type(competitor_paid)is not int:raise ValueError('actual acquired proper row and integer paid ticks')
    M0=Model(tape.base);cp=M0.wire(work);bits=(8*max(1,tape.N)).bit_length()+8;scale=8*(1<<bits)
    best=max(0,competitor_paid);winner=None;pending=None;tele=Counter();info={};upper=None;status='all offered fixed-row source guard classes, wider/other rows unresolved'
    def verify(q):
        nonlocal best,winner
        if q is None or q[0]<=best:return
        L,U,g,f,M,lo,hi,fee=q;N=M.clone(0).row(1,row).bind((g,),f);z=N.wire(work)
        if scale*(len(z)-len(cp))!=fee:raise AssertionError('actual fixed map/guard fee')
        X=Model.read(z);a,b=tape.score(M0,X,bits,work)
        if(a,b)!=(lo,hi):raise AssertionError('exact alternating/first suffix source ticks')
        winner=X;best=L;tele['verified_incumbents']+=1
        if progress:progress(X,dict(scope='fixed acquired row, learned causal guard routing',raw_lo=a,raw_hi=b,fee=fee,paid_lo=L,bits=bits,_wire=z))
    try:
        if row==Row():return None,dict(status='neutral row, no source gain',paid_lower=best,upper=best,bits=bits)
        ext=external_records+tape.N+len(tape.P)
        B=Postings(tape,work,ext)if postings is None else postings
        if B.T is not tape:raise ValueError('same actual packed source')
        ext+=B.records;P=Prefix(tape,B,row,bits,work,ext)
        S=M0.clone(0).row(1,row);maps=((1,1),(1,0));mincp=min(len(S.bind((b'',),f).wire(work))for f in maps)
        upper=max(best,P.positive-scale*(mincp-len(cp)))
        info.update(global_row_ticks=P.total,global_positive_tick_upper=P.positive,posting_payload=B.bytes)
        if upper<=best:return None,dict(status='all fixed-row guard subsets safely nonpayable',paid_lower=best,upper=best,bits=bits,info=info)
        cap=len(cp)+(P.positive-best-1)//scale
        if cp_cap is not None:cap=min(cap,cp_cap)
        if mincp>cap:return None,dict(status='all actual fixed-row code offers refused by hard/payable cap',paid_lower=best,upper=best,bits=bits,info=info)
        P.build(work);ext=P.external+P.records;info['prefix_payload']=P.payload
        max_seen=best
        for mode in (0,1):
            M=Model(tape.base,mode=mode);F0=B.first(M);G=Forest(M,F0,P.upper_rows(),work,ext+2*len(F0));S=M.clone(0).row(1,row)
            info['forest_'+str(mode)]=G.stats()
            # Exact physical prefix common for each offered map, plus
            # actual representative field/reference/count tariff.
            FEE=[]
            for f in maps:
                Z=S.bind((b'',),f);r=Z.default
                prefix=len(Z.prefix(work));tail=tail_bytes(S);n=len(S.dispatch)
                FEE.append(tuple(prefix+tail+x.field+len(uv(r))+len(uv(n+x.new))-len(uv(n))for x in G.classes))
            fee_min=tuple(min(a,b)for a,b in zip(*FEE));sub=[]
            for j,x in enumerate(G.classes):sub.append(min((fee_min[j],)+tuple(sub[h]for h in x.children)))
            code=code_for(max(0,tape.N-1));info['merge_packed_payload_envelope']=2*tape.N*array(code).itemsize
            # All leaves are disjoint event key posting arrays. DFS
            # retains only disjoint sibling packed supports plus one
            # active merge output (actual ≤2N position payload).
            def materialize(j):
                A=[B.post[F0.D[k]]for k in G.keys(j)];n=sum(map(len,A))
                if n==tape.N:return range(tape.N)
                if len(A)==1:return A[0]
                if not as_admit(n*array(code).itemsize):raise Refused('actual packed pruned support peak')
                work.charge(n*max(1,len(A).bit_length()),kind='fixed_row_pruned_support_merge')
                return array(code,merge(*A))
            def walk(j,need):
                nonlocal best,pending,max_seen
                x=G.classes[j];u=x.upper-scale*(sub[j]-len(cp))
                if u<=best or sub[j]>cap:
                    tele['subtrees_score_pruned']+=1
                    return materialize(j)if need else None
                A=[walk(h,True)for h in x.children]
                if x.terminal is not None:A.append(B.post[F0.D[x.terminal]])
                n=sum(map(len,A));allpos=n==tape.N
                if allpos:Q=range(tape.N)
                elif len(A)==1:Q=A[0]
                else:Q=merge(*A)
                # If parent needs support, output only one packed array;
                # root consumes stream and discards. Borrow actual leaf.
                out=None
                if need and not allpos and len(A)>1:
                    if not as_admit(n*array(code).itemsize):raise Refused('actual packed support merge peak')
                    out=array(code)
                # Exact source score; lower/upper ticks from same
                # additive per-event arrays, signed sums okay.
                al=ah=tl=th=0;d=-1;par=0;last_doc=-1;own=x.upper-scale*(fee_min[j]-len(cp))>best and fee_min[j]<=cap
                if own or out is not None:
                    work.charge(n*max(1,len(A).bit_length()),kind='fixed_row_packed_union_score')
                    for p in Q:
                        if out is not None:out.append(p)
                        if not own:continue
                        if d<0 or p>=B.O[d+1]:
                            d=bisect_right(B.O,p)-1;par=0
                        l,h=P.suffix(d,p)
                        if not par:
                            tl+=l;th+=h
                        else:tl-=l;th-=h
                        # Absorbing once per reset doc.
                        if last_doc!=d:
                            al+=l;ah+=h;last_doc=d
                        par^=1
                    if own:
                        tele['exact_guard_scores']+=1
                        for a,(f,lo,hi)in enumerate(((maps[0],al,ah),(maps[1],tl,th))):
                            if lo>hi:raise AssertionError('actual subset directed tick order')
                            size=FEE[a][j]
                            if size>cap:continue
                            fee=scale*(size-len(cp));L=lo-fee;U=hi-fee;max_seen=max(max_seen,U);tele['actual_map_scores']+=1
                            if L>best and(pending is None or L>pending[0]):
                                pending=(L,U,x.rep,f,M,lo,hi,fee)
                                if winner is None:verify(pending);pending=None
                if not need:return None
                if allpos:return range(tape.N)
                if len(A)==1:return A[0]
                return out
            for j in G.roots:walk(j,False)
            verify(pending);pending=None
            del G,F0
        upper=max(best,max_seen)
    except (Refused,MemoryError)as e:status='resource partial: '+str(e)
    return winner,dict(scope='exact offered one acquired row, source support quotient, set/toggle maps',status=status,bits=bits,
        paid_lower=best,upper=upper,stats=dict(tele),info=info,work=work.n,peak_named=work.peak,work_by_kind=dict(work.stats),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
