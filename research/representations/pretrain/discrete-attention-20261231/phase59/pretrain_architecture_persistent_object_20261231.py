"""Persistent object-label structural EM with latent address alternatives.
Old trace posterior supplied exactly by existing causal parser/controller.
All reference labels bound once per lifetime; same-object aliases collapsed,
parameter tying across distinct objects NEVER identifies their draws.
Standalone object-row module over shared old typed ABI; no raw corpus.
"""
from pretrain_architecture_structural_em_20261231 import *
from pretrain_architecture_recognition_cut_20261231 import add_scores,scale,minus,scmp,logscore
from itertools import product
from functools import cmp_to_key
from collections import defaultdict,Counter
from math import prod

def put(n):
    assert n>=0;out=bytearray()
    while n>=128:out.append((n&127)|128);n>>=7
    out.append(n);return bytes(out)
def get(data,i):
    j=i;n=s=0
    while True:
        if i>=len(data):raise ValueError('truncated')
        b=data[i];i+=1;n|=(b&127)<<s
        if b<128:
            assert data[j:i]==put(n);return n,i
        s+=7
class Schema:
    """Fixed old causal factor ABI. Birth contexts specify number of already
    live reference slots; use contexts specify same + old proper law."""
    def __init__(self,birth,use):
        self.birth=dict(birth);self.use={k:(a,tuple(map(F,p))) for k,(a,p) in use.items()}
        assert all(isinstance(k,int) and isinstance(a,int) and k>=0 and a>=0 for k,a in self.birth.items())
        assert all(isinstance(k,int) and isinstance(a,int) and k>=0 and a>=0 and len(p)>0 and min(p)>=0 and sum(p)==1 for k,(a,p) in self.use.items())
    def arity(self,kind,c):return self.birth[c] if kind==0 else self.use[c][0]
    def outdim(self,kind,c,r):return r if kind==0 else len(self.use[c][1])
    def fallback(self,kind,c,r):return (F(1,r),)*r if kind==0 else self.use[c][1]

class ObjectModel:
    """Canonical sparse row overrides, proper fallback on every unseen label
    tuple. Code incremental to shared old schema/controller and decoder."""
    def __init__(self,schema,r,b,overrides=None):
        self.schema=schema;self.r=r;self.b=b;self.D=1<<b;self.rows={} if overrides is None else dict(overrides)
        assert isinstance(r,int) and isinstance(b,int) and r>=1 and b>=0
        for k,row in self.rows.items():self.check(k,row)
    def check(self,k,row):
        kind,c,labels=k
        assert kind in (0,1) and len(labels)==self.schema.arity(kind,c) and all(0<=x<self.r for x in labels)
        assert len(row)==self.schema.outdim(kind,c,self.r) and all(isinstance(x,int) for x in row) and sum(row)==self.D and min(row)>=0
    def supports_old(self):
        return all(k[0]==0 or all(not x or p for x,p in zip(row,self.schema.use[k[1]][1])) for k,row in self.rows.items())
    def law(self,k):
        assert len(k[2])==self.schema.arity(k[0],k[1]) and all(0<=x<self.r for x in k[2])
        if k in self.rows:return tuple(F(x,self.D) for x in self.rows[k])
        kind,c,_=k;return self.schema.fallback(kind,c,self.r)
    def entry(self,k,row):
        self.check(k,row);kind,c,labels=k;q=comp_bits(self.D,len(row))
        return bytes([kind])+put(c)+b''.join(put(x) for x in labels)+comp_rank(row,self.D).to_bytes((q+7)//8,'little')
    def header(self,n):return b'OBJ1'+put(self.r)+put(self.b)+put(n)
    def pack(self):
        return self.header(len(self.rows))+b''.join(self.entry(k,self.rows[k]) for k in sorted(self.rows))
    @classmethod
    def unpack(cls,schema,body):
        assert body[:4]==b'OBJ1';r,i=get(body,4);b,i=get(body,i);n,i=get(body,i);m=cls(schema,r,b)
        for _ in range(n):
            kind=body[i];i+=1;c,i=get(body,i);labels=[]
            for __ in range(schema.arity(kind,c)):x,i=get(body,i);labels.append(x)
            k=(kind,c,tuple(labels));out=schema.outdim(kind,c,r);q=comp_bits(m.D,out);L=(q+7)//8
            assert i+L<=len(body);v=int.from_bytes(body[i:i+L],'little');i+=L
            assert k not in m.rows;m.rows[k]=comp_unrank(v,m.D,out);m.check(k,m.rows[k])
        assert i==len(body) and m.pack()==body;return m

class ObjectRuntime:
    """Sampled private labels persist through identity-addressed lifetime.
    Controller supplies actual causal IDs/contexts; not learned here.
    Exact raw likelihood requires separate belief/trace marginal evaluator."""
    def __init__(self,model):self.model=model;self.live={}
    def birth_law(self,c,refs):
        return self.model.law((0,c,tuple(self.live[x] for x in refs)))
    def bind(self,o,z):
        assert o not in self.live and 0<=z<self.model.r;self.live[o]=z
    def use_law(self,c,refs):return self.model.law((1,c,tuple(self.live[x] for x in refs)))
    def release(self,o):del self.live[o]
    def payload_bits(self):return len(self.live)*(self.model.r-1).bit_length()

def incidence(live,refs):
    """Local distinct identity classes. Two IDs with tied key remain two
    distinct classes, but multiple references to same lifetime share label."""
    ids=[];slot=[]
    for o in refs:
        assert o in live
        if o not in ids:ids.append(o)
        slot.append(ids.index(o))
    return tuple(live[o] for o in ids),tuple(slot)

class FactorData:
    """Expected old posterior factor incidence.
    docs=[(multiplicity, [(posterior_weight, events),...]),...].
    events B(context,id,recognition_key,refs), U(context,refs,outcome),
    R(id). Old alternatives exhaustive only if declared by caller.
    Object IDs unique lifetimes within a trace; key may tie distributions.
    """
    def __init__(self,schema,docs):
        self.schema=schema;self.docs=tuple((m,tuple((F(w),tuple(E)) for w,E in ts)) for m,ts in docs)
        self.birth_weight=defaultdict(F);self.factors=defaultdict(F);self.old_score=defaultdict(F)
        self.peak_live=0;self.weighted_live_events=F(0);self.num_traces=0
        for mult,alts in self.docs:
            assert isinstance(mult,int) and mult>0 and sum(w for w,E in alts)==1 and min(w for w,E in alts)>=0
            for w,E in alts:
                if not w:continue
                W=w*mult;self.num_traces+=1;live={};seen=set()
                for ev in E:
                    self.weighted_live_events+=W*len(live)
                    if ev[0]=='B':
                        _,c,o,key,refs=ev
                        assert o not in live and o not in seen and len(refs)==schema.arity(0,c)
                        assert all(x in live for x in refs)
                        # Birth output label is new distinct class, after all refs.
                        keys,slots=incidence(live,refs)
                        idx=(0,c,keys+(key,),slots,-1)
                        self.factors[idx]+=W;self.birth_weight[key]+=W;live[o]=key;seen.add(o)
                    elif ev[0]=='U':
                        _,c,refs,b=ev
                        assert len(refs)==schema.arity(1,c) and 0<=b<schema.outdim(1,c,1)
                        p=schema.use[c][1][b];assert p>0
                        keys,slots=incidence(live,refs);self.factors[1,c,keys,slots,b]+=W
                        addterm(self.old_score,W,p)
                    elif ev[0]=='R':
                        _,o=ev;assert o in live;del live[o]
                    else:raise ValueError('unknown event')
                    self.peak_live=max(self.peak_live,len(live))
        self.factors={k:v for k,v in self.factors.items() if v}
        self.keys=tuple(self.birth_weight);self.inc=defaultdict(set)
        for f in self.factors:
            for k in set(f[2]):self.inc[k].add(f)
        assert all(k in self.birth_weight for k in self.inc)

class ObjectRecognition:
    def __init__(self,data,r,R=None):
        self.data=data;self.schema=data.schema;self.r=r;assert r>=1
        self.R={k:tuple([F(1,r)]*r) if R is None else tuple(map(F,R(k))) for k in data.keys}
        assert all(len(v)==r and min(v)>=0 and sum(v)==1 for v in self.R.values())
        self.counts={};self.route_score=defaultdict(F);self.factor_calls=0
        for k,w in data.birth_weight.items():
            for p in self.R[k]:
                if p:addterm(self.route_score,w*p,p)
        for f,w in data.factors.items():self.put_factor(f,w)
        self.validate()
    def assignments(self,f,override=None):
        kind,c,keys,slots,b=f
        laws=[(override[k] if override is not None and k in override else self.R[k]) for k in keys]
        for z in product(*(tuple((i,p) for i,p in enumerate(row) if p) for row in laws)):
            prob=prod(p for i,p in z);labels=tuple(z[j][0] for j in slots)
            out=z[-1][0] if kind==0 else b
            yield (kind,c,labels),out,prob
    def put_factor(self,f,w):
        self.factor_calls+=1
        for k,b,p in self.assignments(f):
            row=self.counts.setdefault(k,[F(0)]*self.schema.outdim(k[0],k[1],self.r));row[b]+=w*p
    def validate(self):
        assert all(min(row)>=0 for row in self.counts.values())
        assert sum(sum(row) for row in self.counts.values())==sum(self.data.factors.values())
    def edit(self,k,new):
        new=tuple(map(F,new));assert len(new)==self.r and min(new)>=0 and sum(new)==1
        old=self.R[k];W=self.data.birth_weight[k]
        for f in self.data.inc[k]:self.put_factor(f,-self.data.factors[f])
        for p in old:
            if p:addterm(self.route_score,-W*p,p)
        self.R[k]=new
        for p in new:
            if p:addterm(self.route_score,W*p,p)
        for f in self.data.inc[k]:self.put_factor(f,self.data.factors[f])
    def score_counts(self,model):
        z={}
        for k,row in self.counts.items():
            a=row_log(row,model.law(k))
            if a is None:return None
            z=add_scores(z,a)
        return z
    def paid(self,model):
        z=self.score_counts(model)
        if z is None:return None
        out=defaultdict(F,minus(minus(z,self.data.old_score),self.route_score))
        out[2]-=8*len(model.pack());return dict(out)
    def local_score(self,model,key,new):
        assert len(new)==self.r and min(new)>=0 and sum(new)==1
        z={};W=self.data.birth_weight[key]
        for p in new:
            if p:z=add_scores(z,logscore(p,-W*p))
        for f in self.data.inc[key]:
            w=self.data.factors[f]
            for k,b,p in self.assignments(f,{key:new}):
                q=model.law(k)[b]
                if not q:return None
                z=add_scores(z,logscore(q,w*p))
        return z
    def coordinate(self,model,key,D,max_grid=None):
        """Exact coordinate: linear + entropy iff each incident factor has
        at most one distinct object class carrying the tied key. Otherwise
        polynomial factor score, complete finite simplex grid oracle under cap.
        """
        assert D>=1
        repeated=max(f[2].count(key) for f in self.data.inc[key]) if self.data.inc[key] else 0
        W=self.data.birth_weight[key];best=None;mode='linear_entropy'
        if repeated<=1:
            A={}
            for i in range(self.r):
                v=tuple(F(i==j) for j in range(self.r));s=self.local_score(model,key,v)
                if s is not None:A[i]=s
            if not A:return {'status':'no_finite_grid_recognition'}
            k={i:0 for i in A}
            for _ in range(D):
                i0=None;z0=None
                for i,v in A.items():
                    c=k[i];z=defaultdict(F,v)
                    if c:addterm(z,W*c,F(c))
                    addterm(z,-W*(c+1),F(c+1))
                    if i0 is None or scmp(z,z0)>0:i0=i;z0=z
                k[i0]+=1
            best=tuple(F(k.get(i,0),D) for i in range(self.r))
        else:
            mode='tied_polynomial_grid';N=comb(D+self.r-1,self.r-1)
            if max_grid is not None and N>max_grid:return {'status':'unresolved_cap','required':N,'multiplicity':repeated}
            score=None
            for i in range(N):
                r=tuple(F(x,D) for x in comp_unrank(i,D,self.r));z=self.local_score(model,key,r)
                if z is not None and (score is None or scmp(z,score)>0):best=r;score=z
            if best is None:return {'status':'no_finite_grid_recognition'}
        old=self.local_score(model,key,self.R[key]);z=self.local_score(model,key,best)
        improve=old is None or scmp(z,old)>0
        if improve:self.edit(key,best)
        self.validate();return {'status':'exact_coordinate','mode':mode,'improved':improve,'multiplicity':repeated,'route':best}

def row_log(c,p):
    z=defaultdict(F)
    try:
        for w,q in zip(c,p):
            if w:addterm(z,w,q)
    except ValueError:return None
    return dict(z)

def fit_width(R,b):
    """Exact conditional row ticket fit + exact sparse override selection
    by actual entry wire and all possible row counts (varint header price)."""
    q=ObjectModel(R.schema,R.r,b);base=R.paid(q);assert base is not None
    opts=[]
    for k,row in R.counts.items():
        if not any(row):continue
        p=rowfit(row,q.D)
        if p is None:continue
        l=row_log(row,tuple(F(v,q.D) for v in p));old=row_log(row,q.law(k))
        d=defaultdict(F,minus(l,old));d[2]-=8*len(q.entry(k,p));opts.append((k,p,dict(d)))
    opts.sort(key=cmp_to_key(lambda x,y:-scmp(x[2],y[2]) or (-1 if x[0]<y[0] else int(x[0]>y[0]))))
    best=base;K=0;cur={}
    for j,(k,p,d) in enumerate(opts,1):
        cur=add_scores(cur,d)
        score=defaultdict(F,add_scores(base,cur));score[2]-=8*(len(q.header(j))-len(q.header(0)))
        if scmp(score,best)>0:best=dict(score);K=j
    m=ObjectModel(R.schema,R.r,b,{k:p for k,p,d in opts[:K]})
    assert scmp(R.paid(m),best)==0
    return m,best

def fit_model(R,widths):
    best=None
    for b in widths:
        q,t=fit_width(R,b)
        if best is None or scmp(t,best[1])>0:best=q,t
    return best

def trace_ratio(schema,model,E,max_terms=None):
    """Exact along ONE old trace, preserving object identity and releases.
    Weight is Q(new trace marginalized labels)/P(old trace), on positive old
    support. Hidden address trace alternatives handled outside by posterior.
    """
    live=[];S={():F(1)};peak=1;ops=0;maxlive=0
    if max_terms is not None and max_terms<1:return {'status':'unresolved_cap','peak':0,'ops':0}
    for ev in E:
        if ev[0]=='B':
            _,c,o,key,refs=ev;assert o not in live
            ix=[live.index(x) for x in refs];T={}
            for a,w in S.items():
                p=model.law((0,c,tuple(a[i] for i in ix)))
                if max_terms is not None and len(T)+sum(bool(v) for v in p)>max_terms:return {'status':'unresolved_cap','peak':peak,'ops':ops}
                for j,v in enumerate(p):
                    if v:T[a+(j,)]=w*v;ops+=1
            live.append(o);S=T
        elif ev[0]=='U':
            _,c,refs,b=ev;ix=[live.index(x) for x in refs];base=schema.use[c][1][b];T={}
            for a,w in S.items():
                p=model.law((1,c,tuple(a[i] for i in ix)))[b]
                if p:T[a]=w*p/base;ops+=1
            S=T
        else:
            _,o=ev;i=live.index(o);live.pop(i);T=defaultdict(F)
            for a,w in S.items():T[a[:i]+a[i+1:]]+=w;ops+=1
            S=dict(T)
        peak=max(peak,len(S));maxlive=max(maxlive,len(live))
        if max_terms is not None and len(S)>max_terms:return {'status':'unresolved_cap','peak':peak,'ops':ops}
    return {'status':'exact','ratio':sum(S.values()),'peak':peak,'work':ops,'maxlive':maxlive}

def raw_ratio(data,model,support_complete=False,max_terms=None,max_product_bits=None):
    """Exact raw gain ONLY if old trace alternatives exhaust candidate
    support; otherwise positive supported contribution gives a lower bound
    (not an exact full raw score). No renormalization of ignored alternatives."""
    if support_complete and not model.supports_old():return {'status':'unresolved_support_expansion'}
    r=F(1,1<<(8*len(model.pack())));work=0;peak=0
    for mult,alts in data.docs:
        q=F(0)
        for w,E in alts:
            if not w:continue
            z=trace_ratio(data.schema,model,E,max_terms)
            if z['status']!='exact':return z
            q+=w*z['ratio'];peak=max(peak,z['peak']);work+=z['work']
        if max_product_bits is not None and max(q.numerator.bit_length(),q.denominator.bit_length())*mult+max(r.numerator.bit_length(),r.denominator.bit_length())>max_product_bits:
            return {'status':'unresolved_product_cap'}
        r*=q**mult
    return {'status':'exact' if support_complete else 'supported_lower','paid_ratio':r,'peak_terms':peak,'work':work}

def entropy_score(rows,prec=30):
    """Exact interval of unrestricted categorical complete score."""
    l=u=F(0)
    for row in rows:
        N=sum(row)
        for c in row:
            if c:
                a,b=log2_i(c/N,prec);l+=c*a;u+=c*b
    return l,u

def object_information(R,prec=30):
    """Predictive gain vs ordinary unrestricted same-old-context M-step
    and nonnegative birth unpredictability tax; aggregate product R."""
    old={}
    for (kind,c,labels),row in R.counts.items():
        if kind==1:
            v=old.setdefault(c,[F(0)]*len(row))
            for i,x in enumerate(row):v[i]+=x
    use=entropy_score([row for (kind,c,l),row in R.counts.items() if kind==1],prec)
    base=entropy_score(old.values(),prec);birth=entropy_score([row for (kind,c,l),row in R.counts.items() if kind==0],prec)
    route=interval(R.route_score,prec)
    pred=(use[0]-base[1],use[1]-base[0])
    penalty=(route[0]-birth[1],route[1]-birth[0])
    gain=(pred[0]-penalty[1],pred[1]-penalty[0])
    return {'prediction':pred,'birth_penalty':penalty,'continuous_gain':gain}

def grid_size(r,D):return comb(D+r-1,r-1)

def factor_plan(R,tickets,max_cells=None,max_work=None):
    """Named scope-only variable-elimination plan, weighted min-clique
    cardinality heuristic. No numerical score tables allocated yet."""
    keys=tuple(R.data.keys);idx={k:i for i,k in enumerate(keys)}
    D={i:(tickets if isinstance(tickets,int) else tickets[k]) for i,k in enumerate(keys)}
    assert all(int(x)==x and x>=1 for x in D.values())
    D={i:int(x) for i,x in D.items()};M={i:grid_size(R.r,D[i]) for i in D}
    scopes=[frozenset(idx[k] for k in f[2]) for f in R.data.factors]+[frozenset((i,)) for i in D]
    init=sum(prod(M[i] for i in S) for S in scopes);peak=max((prod(M[i] for i in S) for S in scopes),default=1)
    work=init;order=[];remaining=set(D);resident=init;back_cells=0;merge_lookups=0
    label_upper=sum(prod(M[ix] for ix in {idx[k] for k in f[2]})*R.r**len(f[2]) for f in R.data.factors)
    while remaining:
        candidates=[]
        for i in remaining:
            U=frozenset().union(*(S for S in scopes if i in S))
            assert i in U
            size=prod(M[j] for j in U);candidates.append((size,len(U),i,U))
        size,_,i,U=min(candidates);remaining.remove(i);order.append(i);peak=max(peak,size);work+=size
        inc=[S for S in scopes if i in S];out=prod(M[j] for j in U if j!=i)
        merge_lookups+=size*len(inc)
        resident=max(resident,sum(prod(M[j] for j in S) for S in scopes)+back_cells+2*out)
        back_cells+=out;scopes=[S for S in scopes if i not in S]+[U-{i}]
    p={'keys':keys,'grid_den':D,'domains':M,'order':order,'initial_cells':init,'peak_scope_cells':peak,'peak_resident_table_cells':resident,'grid_law_cells':sum(M.values()),'factor_label_terms_upper':label_upper,'merge_lookup_upper':merge_lookups,'work_cells':work}
    if (max_cells is not None and max(peak,resident)>max_cells) or (max_work is not None and work>max_work):p['status']='unresolved_cap'
    else:p['status']='exact_plan'
    return p

def object_joint_grid(R,model,tickets,max_cells=None,max_work=None,commit=True):
    """Exact global max-sum elimination over arbitrary recognition key graph
    on finite simplex grids. Factor scopes preserve tied-key multiplicity
    separately from actual object identity classes. Logical table caps only."""
    plan=factor_plan(R,tickets,max_cells,max_work)
    if plan['status']!='exact_plan':return plan
    keys=plan['keys'];ix={k:i for i,k in enumerate(keys)};M=plan['domains']
    laws={i:tuple(tuple(F(x,plan['grid_den'][i]) for x in comp_unrank(j,plan['grid_den'][i],R.r)) for j in range(M[i])) for i in M}
    tables=[];work=0
    def iterator(S):return product(*(range(M[i]) for i in S))
    for f,w in R.data.factors.items():
        S=tuple(sorted({ix[k] for k in f[2]}));T={}
        for a in iterator(S):
            override={keys[i]:laws[i][v] for i,v in zip(S,a)};score={};ok=True;work+=1
            for q,b,p in R.assignments(f,override):
                z=model.law(q)[b]
                if not z:ok=False;break
                score=add_scores(score,logscore(z,w*p))
            if ok:T[a]=score
        tables.append((S,T))
    for i in M:
        T={};w=R.data.birth_weight[keys[i]]
        for j,a in enumerate(laws[i]):
            z={};work+=1
            for p in a:
                if p:z=add_scores(z,logscore(p,-w*p))
            T[j,]=z
        tables.append(((i,),T))
    back=[]
    for i in plan['order']:
        inc=[(S,T) for S,T in tables if i in S];tables=[(S,T) for S,T in tables if i not in S]
        U=tuple(sorted(set().union(*(set(S) for S,T in inc))));V=tuple(j for j in U if j!=i)
        pos={v:j for j,v in enumerate(U)};positions=[tuple(pos[j] for j in S) for S,T in inc];T={};arg={}
        rem=tuple(pos[j] for j in V)
        for a in iterator(U):
            z={};ok=True;work+=1
            for (_,Q),p in zip(inc,positions):
                a0=tuple(a[j] for j in p)
                if a0 not in Q:ok=False;break
                z=add_scores(z,Q[a0])
            if not ok:continue
            v=tuple(a[j] for j in rem)
            if v not in T or scmp(z,T[v])>0:T[v]=z;arg[v]=a[pos[i]]
        if not T:return {'status':'no_finite_grid_recognition','plan':plan,'work':work}
        tables.append((V,T));back.append((i,V,arg))
    z={}
    for S,T in tables:
        assert not S
        if () not in T:return {'status':'no_finite_grid_recognition','plan':plan,'work':work}
        z=add_scores(z,T[()])
    new={}
    for i,V,arg in reversed(back):
        v=tuple(new[j] for j in V);new[i]=arg[v]
    routes={keys[i]:laws[i][j] for i,j in new.items()}
    paid=defaultdict(F,minus(z,R.data.old_score));paid[2]-=8*len(model.pack());paid=dict(paid)
    before=R.paid(model);improved=before is None or scmp(paid,before)>0
    if commit and improved:
        for k,v in routes.items():
            if v!=R.R[k]:R.edit(k,v)
        R.validate();assert scmp(R.paid(model),paid)==0
    assert work==plan['work_cells']
    return {'status':'exact_joint_grid','paid':paid,'routes':routes,'improved':improved,'plan':plan,'work':work}

def choose_object_recognition(R,model,tickets,max_cells,max_work,coordinate_grid_cap):
    """Exact arbitrary-factor elimination when named plan fits; otherwise
    per-key exact conditional updates (polynomial grid cap if tied).
    No deferred candidate treated as a global optimum."""
    z=object_joint_grid(R,model,tickets,max_cells,max_work,True)
    if z['status']!='unresolved_cap':return z
    out={}
    for k in R.data.keys:
        D=tickets if isinstance(tickets,int) else tickets[k]
        out[k]=R.coordinate(model,k,D,coordinate_grid_cap)
    return {'status':'coordinate_only','plan':z,'results':out}

def one_step_object(data,r,init,widths,tickets,limits,replay=None):
    """One proper structural label proposal. Actual learned row code, exact
    old-posterior recognition update, second exact row fit, then paid
    Jensen or authorized complete raw replay. Recognition not deployed."""
    R=ObjectRecognition(data,r,init);Q,val=fit_model(R,widths)
    route=choose_object_recognition(R,Q,tickets,*limits)
    q,v=fit_model(R,widths)
    if scmp(v,R.paid(Q))>0:Q,val=q,v
    else:val=R.paid(Q)
    if sign(val)>0:return {'status':'certified_paid','Q':Q,'paid':val,'recognition':route}
    if replay is not None:
        z=raw_ratio(data,Q,*replay)
        if z['status'] in ('exact','supported_lower') and z['paid_ratio']>1:
            return {'status':'positive_raw' if z['status']=='exact' else 'positive_supported_lower','Q':Q,'paid':val,'raw':z,'recognition':route}
        if z['status']=='exact':return {'status':'not_improving_candidate','paid':val,'raw':z,'recognition':route}
    return {'status':'unresolved_raw_gain','Q':Q,'paid':val,'recognition':route}

