"""Resource-aware KWR1 source selector, same deployed wire/law.

Defer full writer occurrence index until positive colored predecessor
support is known; reader groups by actual (doc,key) join. Shared-structure
birth proposal constructs writer union by exact local latest-winner gain
at a source-derived fixed rate, charging inner writer marginal bytes
before the common reader/header. Exact full normalized candidate score
and actual KWR1 code remain authority. No global subset optimum claimed.
"""
import causal_keyed_writer as K
from causal_keyed_writer import *
from collections import defaultdict
from dataclasses import dataclass

class SparseSource(Source):
    def bank(self):
        C=self.C
        def build(types,writer):
            schemas={};keys=[];rows=[];nk=nr=0
            for X in types:
                A=[]
                for k in range(len(X)):
                    if X[k] in (b'\t',b'\n'):continue
                    for v in (range(len(X))if writer else(-1,)):
                        C.charge()
                        if writer and (v==k or not emit((X[v],))):continue
                        G=tuple(None if i in(k,v)else x for i,x in enumerate(X));S=Schema(G,(k,),(v,)if writer else());z=S.wire();j=schemas.get(z)
                        if j is None:j=len(keys);schemas[z]=j;keys.append(set())
                        D=(X[k],)
                        if D not in keys[j]:keys[j].add(D);nk+=1
                        A.append((j,D,emit((X[v],))if writer else None));nr+=1;C.charge(0,self.named+len(schemas)+nk+nr)
                rows.append(tuple(A))
            W=tuple(w for w,j in sorted(schemas.items(),key=lambda z:z[1])if len(keys[j])>=(1 if writer else 2));I={w:i for i,w in enumerate(W)};J={j:I[w]for w,j in schemas.items()if w in I}
            return tuple(Schema.read(w)for w in W),tuple(tuple((J[j],k,v)for j,k,v in A if j in J)for A in rows)
        self.W,self.Wtypes=build(self.line_types,True);self.Wwire=tuple(w.wire()for w in self.W);self.named+=len(self.W)+sum(map(len,self.Wtypes))
        self.R,self.Rtypes=build(self.query_types,False);self.Rwire=tuple(r.wire()for r in self.R);self.named+=len(self.R)+sum(map(len,self.Rtypes))
        self.Rocc=[[]for _ in self.R];self.Rgroups=[defaultdict(list)for _ in self.R];n=0
        for z,q in enumerate(self.Q):
            for r,k,v in self.Rtypes[q.pattern]:
                C.charge();n+=1;C.charge(0,self.named+2*n);self.Rocc[r].append((z,k));self.Rgroups[r][q.doc,k].append(z)
        self.reads=n;self.named+=2*n
        self.writes=sum(len(self.Wtypes[j])for d,t,j in self.L) # actual source incidences, not retained index yet
    def pair_upper(self):
        U=super().pair_upper();self.live_writers=frozenset(w for r,w in U);C=self.C;self.Wocc={w:defaultdict(list)for w in self.live_writers};n=0
        for d,t,j in self.L:
            for w,k,v in self.Wtypes[j]:
                C.charge()
                if w not in self.live_writers:continue
                n+=1;C.charge(0,self.named+len(U)+n);self.Wocc[w][d,k].append((t,v))
        self.retained_writes=n;self.named+=len(U)+n;return U
    def winners(self,r,w):
        """Sparse actual latest predecessor for this writer on all queries
        of one reader. Key-intersection grouped; no reader×writer×tape."""
        A=self.Wocc[w];B=self.Rgroups[r];C=self.C;R=[]
        for k,V in (A.items()if len(A)<=len(B)else B.items()):
            if k not in A or k not in B:continue
            X=A[k];Q=B[k];j=-1
            for z in Q:
                C.charge();i=self.Q[z].at
                while j+1<len(X)and X[j+1][0]<=i:C.charge();j+=1
                if j>=0:
                    t,v=X[j];R.append((z,(t,self.Wwire[w],v),match(v,self.Q[z].residual)))
            C.charge(0,self.named+len(R))
        return tuple(R)
    def effects(self,r,W):
        D={}
        for w in W:
            for z,p,m in self.winners(r,w):
                if z not in D or p>D[z][0]:D[z]=(p,m)
        return tuple(sorted((z,m)for z,(p,m)in D.items()))

class UnionFit(Fit):
    def seed(self,r,w,A):
        # Source scalar proposal prices only the actual inner writer
        # record + rate fields, not the common reader/header. Positive
        # seed is not accepted model or evidence of full payment.
        own=self.fee
        try:
            self.fee=lambda r,W,q:8*(len(blob(self.S.Wwire[w]))+len(uv(q.numerator))+len(uv(q.denominator)))
            return super().offer(r,(w,),A)
        finally:self.fee=own
    def structure(self,r,W):
        """One exact latest-winner greedy structural proposal at an actual
        source-derived seed rate. Handles individual zero common-reader
        payment and overlapping overwrite; omissions stay unresolved."""
        q=None;C=self.S.C
        for w in W:
            C.charge();A=self.S.effects(r,(w,));P=self.seed(r,w,A)
            if P:q=P[1];break
        if q is None:return ()
        B=1<<self.bits;local={}
        def rewards(z):
            if z not in local:
                a,b=log_ticks(1+q/self.Z[z],self.bits);u,v=log_ticks(1+q*self.S.Q[z].inverse/self.N[z],self.bits)
                local[z]=((0,0),(-b,-a),(u-b,v-a))
            return local[z]
        latest={};selected=[]
        for w in W:
            C.charge();A=self.S.winners(r,w);d=0;change=[]
            for z,p,m in A:
                o=latest.get(z)
                if o is not None and p<=o[0]:continue
                old=0 if o is None else 2 if o[1]else 1;new=2 if m else 1
                if new!=old:
                    U=rewards(z);d+=U[new][0]-U[old][1]
                change.append((z,p,m))
            k=len(selected);fee=8*(len(blob(self.S.Wwire[w]))+len(uv(k+1))-len(uv(k)))
            if d>fee*B:
                selected.append(w)
                for z,p,m in change:latest[z]=(p,m)
        return tuple(sorted(selected))

def run(a):
    st=perf_counter();end=st+a.seconds;raw=Path(a.raw).read_bytes();meta=json.loads(Path(a.metadata).read_text());off=meta['offsets'];base=Path(a.base).read_bytes();sha=hashlib.sha256(raw).hexdigest()
    if meta.get('sha',sha)!=sha:raise ValueError('source metadata binding')
    L=load_inverse_ledger(getattr(a,'ledger',None),sha,base)
    Path(a.out+'.bin').write_bytes(base);C=Meter(a.work,a.records,max(0,end-perf_counter()));S=None;F0=None;counts=Counter();timing={}
    def save(status):
        z=F0.M.wire()if F0 else base;Path(a.out+'.bin').write_bytes(z);R=dict(status=status,source_bytes=len(raw),source_sha=sha,docs=len(off)-1,base_bytes=len(base),cp_bytes=len(z),cp_sha=hashlib.sha256(z).hexdigest(),counts=dict(counts),named_work=C.work,peak_named=C.peak,seconds=perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,timing=timing,scope='KWR1 exact framed raw law, sparse positive predecessor support, finite greedy joint writer offers incl shared writer-record seed, no gold/task labels/global optimum')
        if S:R.update(launches=len(S.Q),completed_lines=len(S.L),line_types=len(S.line_types),query_types=len(S.query_types),writer_schemas=len(getattr(S,'W',())),reader_schemas=len(getattr(S,'R',())),write_events=getattr(S,'writes',None),retained_write_events=getattr(S,'retained_writes',None),read_events=getattr(S,'reads',None),matching_pair_events=getattr(S,'pair_emitted',None),live_writers=len(getattr(S,'live_writers',())))
        if F0:R.update(accepted=F0.accepted,raw_gain_lo=float(F0.lo),raw_gain_hi=float(F0.hi),paid_gain_lo=float(F0.lo-8*(len(z)-len(base))))
        Path(a.out+'.json').write_text(json.dumps(R,indent=2));return R
    try:
        S=SparseSource(raw,off,base,C,L);timing['raw_base_marker_compile']=perf_counter()-st;t=perf_counter();S.bank();timing['schema_quote']=perf_counter()-t;t=perf_counter();U=S.pair_upper();timing['colored_predecessor_join_and_sparse_occ']=perf_counter()-t;F0=UnionFit(S);counts['compatible_pairs']=len(U);counts['individually_cross_key_pairs']=sum(m for u,n,m in U.values())
        print(json.dumps(dict(timing,pairs=len(U),writer_schemas=len(S.W),live_writers=len(S.live_writers),retained_writes=S.retained_writes)),flush=True)
        G=defaultdict(list);B=1<<S.bits
        for(r,w),(u,n,multi)in U.items():G[r].append((F(u,B)-8*len(S.Wwire[w]),w,u,multi))
        R=sorted(G,key=lambda r:(-sum(max(F(0),v)for v,w,u,m in G[r]),S.Rwire[r]));save('structural menu prepared')
        for r in R:
            C.charge();A=sorted(G[r],reverse=True);W=tuple(w for v,w,u,m in A if v>0)
            if not W:counts['nonpositive_inline_priority_deferred']+=1;continue
            menu={tuple(sorted(W))};single=next((w for v,w,u,m in A if v>0 and m),None)
            if single is not None:menu.add((single,))
            t=perf_counter();V=F0.structure(r,W);timing['union_greedy']=timing.get('union_greedy',0)+perf_counter()-t
            if V:menu.add(V)
            best=None
            for V in sorted(menu,key=lambda u:(len(u),u)):
                counts['module_offers']+=1;t=perf_counter();E=S.effects(r,V)
                if not S.reusable(r,E):counts['distinct_key_deferred']+=1;continue
                P=F0.offer(r,V,E);timing['scalar_and_effects']=timing.get('scalar_and_effects',0)+perf_counter()-t
                if P:
                    lo,hi=F0.raw(E,P[1]);v=lo-P[2]
                    if v>0 and(best is None or v>best[0]):best=(v,V,E,P)
            if best:
                _,V,E,P=best;Y=F0.accept(r,V,E,P)
                if Y:save('strict source increment; further modules unresolved');print(json.dumps({'accepted':len(F0.accepted),'paid':float(F0.lo-8*(len(F0.M.wire())-len(base)))}),flush=True)
        return save('finite structural proposal pass exhausted; writer subset combinations unresolved')
    except (Refuse,MemoryError)as ex:return save('resource refusal/partial: '+str(ex))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('raw','metadata','base','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--ledger');p.add_argument('--seconds',type=float,required=True);p.add_argument('--records',type=int,required=True);p.add_argument('--work',type=int,required=True);a=p.parse_args();print(json.dumps(run(a),default=str),flush=True)
