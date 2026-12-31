"""Phase7 native latent associative transition memory, causal raw-byte model.
The raw learner has no observed parser boundary labels. Closed segment role
interpreter tokenizes by a previously raw-learned marker mask, writes latest
interior k-gram→next full token record; queries last k core tokens. Segment
boundaries sampled by causal marker hazard or deterministic copied record.
"""
from collections import defaultdict,Counter
from fractions import Fraction as F
from functools import lru_cache
from dataclasses import dataclass
import math,hashlib,json
import latent_record_liveness as L

def var(n):
    assert isinstance(n,int) and n>=0
    out=bytearray()
    while n>=128:out.append((n&127)|128);n>>=7
    out.append(n);return bytes(out)
def blob(b):return var(len(b))+b
def unvar(b,i):
    n=0;s=0
    while True:
        x=b[i];i+=1;n|=(x&127)<<s
        if x<128:return n,i
        s+=7
def unblob(b,i):
    n,i=unvar(b,i);return b[i:i+n],i+n

@dataclass(frozen=True)
class Grammar:
    mask: tuple
    strips: tuple # strictly shrinking prefix/suffix deletions
    axis: int
    role: tuple
    @classmethod
    def learned(cls,checkpoint):
        a=checkpoint['affix'];r=checkpoint['head']
        strips=tuple(sorted(set((bytes.fromhex(x[0]),bytes.fromhex(x[1])) for x,k in a['layers']
             if k and (x[0] or x[1]) and not x[2] and not x[3])))
        return cls(tuple(sorted(set(a['mask']))),strips,int(r['axis']),tuple(sorted(set(r['bytes']))))

@dataclass(frozen=True)
class Program:
    grammar: Grammar
    k: int
    role_mode: int # literal, unique affix core, typed abstraction
    hazard_mode: int # all marker opportunities, only suffix-cue opportunities, forced at cue + optional others
    hazard_ticks: int # 1..4 on denominator 4 inherited low-bit grid
    gate_ticks: int # 1..3, keep positive BG
    def wire(self):
        a=self.grammar
        assert self.k>0 and self.role_mode in (0,1,2) and self.hazard_mode in (0,1,2)
        assert 1<=self.hazard_ticks<=4 and 1<=self.gate_ticks<=3
        m=blob(bytes(a.mask));st=b''
        if self.role_mode==1 or self.hazard_mode!=0:
            st=var(len(a.strips))+b''.join(blob(x)+blob(y) for x,y in a.strips)
        role=(var(a.axis)+var(len(a.role))+b''.join(var(x) for x in a.role)) if self.role_mode==2 else b''
        return b'LR1'+m+var(self.k)+bytes([self.role_mode,self.hazard_mode,self.hazard_ticks,self.gate_ticks])+st+role
    @classmethod
    def unpack(cls,w):
        assert w[:3]==b'LR1'
        m,i=unblob(w,3);k,i=unvar(w,i);rm,hm,h,g=w[i:i+4];i+=4
        st=[]
        if rm==1 or hm:
            n,i=unvar(w,i)
            for _ in range(n):
                a,i=unblob(w,i);b,i=unblob(w,i);st.append((a,b))
        axis=0;role=b''
        if rm==2:
            axis,i=unvar(w,i);n,i=unvar(w,i);role=[]
            for _ in range(n):x,i=unvar(w,i);role.append(x)
        assert i==len(w)
        p=cls(Grammar(tuple(m),tuple(st),axis,tuple(role)),k,rm,hm,h,g)
        assert p.wire()==w
        return p

def lexical_records(doc,mask):
    """(start,end,nonempty raw token+actual terminator or final open prefix,closed)"""
    s=0
    for t,b in enumerate(doc,1):
        if b in mask:
            if t>s+1:yield s,t,doc[s:t],True
            s=t
    if s<len(doc):yield s,len(doc),doc[s:],False

class Interpreter:
    def __init__(self,p):
        self.p=p;self.mask=frozenset(p.grammar.mask);self.role=frozenset(p.grammar.role)
        self.h=F(p.hazard_ticks,4);self.g=F(p.gate_ticks,4)
        assert self.mask and len(self.mask)<256
        for a,b in p.grammar.strips:
            assert a or b
            assert not any(x in self.mask for x in a+b)
    def applicable(self,w,a,b):
        return len(w)>len(a)+len(b) and w.startswith(a) and w.endswith(b)
    @lru_cache(None)
    def canonical(self,w):
        if self.p.role_mode!=1:return w
        stack=[w];seen={w};ends=set()
        while stack:
            v=stack.pop();nexts=set(v[len(a):len(v)-len(b)] for a,b in self.p.grammar.strips if self.applicable(v,a,b))
            if not nexts:ends.add(v)
            for u in nexts-seen:seen.add(u);stack.append(u)
        return next(iter(ends)) if len(ends)==1 else w
    @lru_cache(None)
    def core(self,record):
        # Used only on actually completed nonempty lexical records.
        assert record and record[-1] in self.mask
        w=record[:-1]
        if self.p.role_mode==2:
            j=self.p.grammar.axis;i=j//2
            f=(w[i] if j%2==0 else w[-1-i]) if i<len(w) else 256
            return (1,b'') if f in self.role else (0,w)
        return (0,self.canonical(w))
    def fields(self,span):
        return tuple(record for s,t,record,closed in lexical_records(span,self.mask) if closed)
    def parse(self,span):
        return [(self.fields(span),F(1))]
    def key(self,fields):
        k=self.p.k
        return tuple(self.core(x) for x in fields[-k:]) if len(fields)>=k else None
    def write(self,fields):
        k=self.p.k
        a=tuple(self.core(x) for x in fields)
        return {a[i-k:i]:fields[i] for i in range(k,len(fields))}
    def abstract(self,fields,possible):
        k=self.key(fields)
        return (frozenset([None]),frozenset()) if k is None else (possible(k),frozenset([k]))
    def concrete(self,fields,read):
        k=self.key(fields)
        return None if k is None else read(k)
    def gate(self,fields):return self.g if len(fields)>=self.p.k else F(0)
    def hazard_table(self,doc):
        out={};s=0
        for t,b in enumerate(doc,1):
            if b not in self.mask:continue
            w=doc[s:t-1];s=t
            cue=any(self.applicable(w,a,b) for a,b in self.p.grammar.strips)
            m=self.p.hazard_mode
            h=self.h if m==0 else (self.h if cue else F(0)) if m==1 else (F(1) if cue else self.h)
            if h:out[t]=h
        return out
    def graph(self,doc,q,one_step=False):
        h=self.hazard_table(doc)
        return L.latent_reachable_hub_graph(doc,q,self.parse,self.write,2,self.gate,None,None,lambda x:x,
             abstract_proposal=self.abstract,concrete_proposal=self.concrete,
             hazard=lambda s,p:h.get(len(p),F(0)),relative=True,one_step=one_step)
    def optimistic_hits(self,doc,q):
        # Relax all possible literal interior writes to ALL earlier adjacent
        # lexical transitions. Correct even when hidden cuts / role ambiguity
        # remove some of these writes, or prior segment lacked k fields.
        keyvals=defaultdict(set);prior=[];hit={};k=self.p.k
        for s,t,r,closed in lexical_records(doc,self.mask):
            key=tuple(prior[-k:]) if len(prior)>=k else None
            if key is not None:
                vals=keyvals.get(key,())
                if (r in vals) if closed else any(v.startswith(r) for v in vals):
                    prod=F(1)
                    for x in q[s:t]:prod*=x
                    hit[s]=(t,1/prod)
            if closed:
                if key is not None:keyvals[key].add(r)
                prior.append(self.core(r))
        return hit
    def upper(self,doc,q,hit=None):
        # Exact optimistic state relaxation in relative units O(T) after hit
        # support. h independent of s; boundary BG continuation recurrence.
        if hit is None:hit=self.optimistic_hits(doc,q)
        hs=self.hazard_table(doc);T=len(doc);BG=F(1);U={T:F(1)}
        for s in reversed(range(T)):
            if s and doc[s-1] not in self.mask:continue
            val=BG
            if s in hit:
                t,r=hit[s];assert t in U
                val=max(BG,(1-self.g)*BG+self.g*r*U[t])
            U[s]=val
            h=hs.get(s,F(0))
            BG=h*val+(1-h)*BG
        return U[0]
    def scalar(self,doc,q,cap=None):
        g,m=self.graph(doc,q)
        z,c=L.projected_score(g,cap=cap);m.update(c)
        return z,m

class WB:
    """Same BOS-aware order-two Witten-Bell / KT frozen raw background."""
    def __init__(self,docs,order=2):
        self.order=order;rows=defaultdict(Counter)
        for d in docs:
            h=(256,)*order
            for x in d:
                for j in range(order+1):rows[h[-j:] if j else ()][x]+=1
                h=(*h[1:],x) if order else ()
        self.rows={z:(sum(c.values()),len(c),c) for z,c in rows.items()}
    @lru_cache(None)
    def p(self,h,x):
        n,_,c=self.rows[()];p=F(2*c.get(x,0)+1,2*n+256)
        for j in range(1,self.order+1):
            z=self.rows.get(h[-j:])
            if z:
                n,k,c=z;p=(c.get(x,0)+k*p)/(n+k)
        return p
    def wire(self):
        return b'WB1'+var(self.order)+var(len(self.rows))+b''.join(var(len(z))+b''.join(var(x) for x in z)+var(len(c))+b''.join(bytes([x])+var(n) for x,n in sorted(c.items())) for z,(_,_,c) in sorted(self.rows.items(),key=lambda x:(len(x[0]),x[0])))
    @classmethod
    def unpack(cls,w):
        assert w[:3]==b'WB1';n,i=unvar(w,3);r,i=unvar(w,i);self=cls.__new__(cls);self.order=n;self.rows={}
        for _ in range(r):
            l,i=unvar(w,i);z=[]
            for _ in range(l):x,i=unvar(w,i);z.append(x)
            k,i=unvar(w,i);c={}
            for _ in range(k):x=w[i];i+=1;v,i=unvar(w,i);c[x]=v
            assert len(c)==k and all(c.values());self.rows[tuple(z)]=(sum(c.values()),k,c)
        assert i==len(w) and self.wire()==w;return self
    def likelihood(self):
        # Exact whole training likelihood from independent raw count table,
        # multiply repeated (history,byte) probabilities with a balanced tree.
        terms=[self.p(z,x)**n for z,(_,_,c) in self.rows.items() if len(z)==self.order for x,n in c.items()]
        while len(terms)>1:terms=[terms[i]*terms[i+1] if i+1<len(terms) else terms[i] for i in range(0,len(terms),2)]
        return terms[0] if terms else F(1)
    def q(self,doc):
        h=(256,)*self.order;r=[]
        for x in doc:
            r.append(self.p(h,x));h=(*h[1:],x) if self.order else ()
        return r

def logf(x):
    if not x:return -math.inf
    return math.log(x.numerator)-math.log(x.denominator)

def candidate_proposals(grammar,docs,qs):
    # All k with a possible copied hit, separately for each role mode.
    # Any k+1 hit implies a k-suffix-key hit; no-hit ends that source family.
    for role in (0,1,2):
        k=1
        while True:
            p=Program(grammar,k,role,0,1,1);I=Interpreter(p)
            hits=[I.optimistic_hits(d,q) for d,q in zip(docs,qs)]
            if not any(hits):break
            for hm in range(3 if grammar.strips else 1):
                for h in range(1,5):
                    if hm in (0,2) and h==4:continue # no interior writes under forced token-close BG from empty memory
                    for g in range(1,4):
                        c=Program(grammar,k,role,hm,h,g);J=Interpreter(c)
                        # Compare with full code actually transmitted; removed
                        # prior roles/affix data not read by decoded form.
                        ups=[J.upper(d,q,u) for d,q,u in zip(docs,qs,hits)]
                        total=F(1)
                        for u in ups:total*=u
                        score=total/(1<<(8*len(c.wire())))
                        yield c,ups,score,sum(map(len,hits))
            k+=1

def graph_operation_bound(g):
    # Conservative projected-state expansion upper from Cartesian may domains,
    # no claim about Python byte/time. Includes scalar edge tests per state.
    a=L.live(g);may,reach=L.mayvalues(g);total=0;largest=0
    for i in reach:
        N=1
        for k in a[i]:N*=len(may(i,k))
        largest=max(largest,N);total+=N*(1+len(g.out[i]))
    return total,largest

def rate_vector(g,doc,reference,candidates,operation_cap=None):
    """Exact joint finite hazard/gate replacements on a shared support graph.
    Reference has h=g=1/4 for the same role/operation/hazard-mode. All
    admitted rates in [1/4,1] (hazard), [1/4,3/4] (gate) have support
    contained in this graph: forced h=1 only removes BG paths.
    """
    ref=reference.p;assert ref.hazard_ticks==ref.gate_ticks==1
    assert all((c.k,c.role_mode,c.hazard_mode)==(ref.k,ref.role_mode,ref.hazard_mode) for c in candidates)
    h=reference.hazard_table(doc);pref=[0]
    for t in range(1,len(doc)+1):pref.append(pref[-1]+int(h.get(t)==F(1,4)))
    factors={}
    for i,es in enumerate(g.out):
        for j,e in enumerate(es):
            kind=getattr(e,'kind',None)
            if kind=='bg_target':
                s,t,censored=e.span;n=pref[t-1]-pref[s]
                opt=not censored and h.get(t)==F(1,4)
                factors[i,j]=tuple(F(4-c.hazard_ticks,3)**n*(c.hazard_ticks if opt else 1) for c in candidates)
            elif kind=='copy_target':factors[i,j]=tuple(F(c.gate_ticks) for c in candidates)
            elif kind=='bg_select':pass
            else:raise ValueError('untyped source edge')
    avail=tuple(F(4-c.gate_ticks,3) for c in candidates);ones=tuple(F(1) for c in candidates)
    Ls=L.live(g);may,reach=L.mayvalues(g);fixed=[{} for _ in Ls];amb=[set() for _ in Ls]
    for i in reach:
        for k in Ls[i]:
            v=may(i,k);assert v
            if len(v)==1:fixed[i][k]=next(iter(v))
            else:amb[i].add(k)
    K=len(candidates);front=[{} for _ in g.out]
    key0=frozenset((k,g.initial.get(k)) for k in amb[0]);front[0][key0]=list(ones)
    ans=[F(0)]*K;visits=0;tests=0;updates=0;peak=1
    for i,es in enumerate(g.out):
        now=front[i];front[i]={}
        for key,masses in now.items():
            m=dict(key);visits+=1
            def rd(k):
                assert k in Ls[i]
                return fixed[i][k] if k in fixed[i] else m[k]
            term=L.checked_term(g.term[i],rd)
            if term:
                for z,p in enumerate(masses):ans[z]+=p*term
            for j,e in enumerate(es):
                if operation_cap is not None and tests+updates+1>operation_cap:return None,{'tests':tests,'updates':updates,'incomplete':True}
                tests+=1
                if not e.hi:continue
                w,d=L.checked_step(e,rd)
                if not w:continue
                if e.kind=='bg_select':
                    assert w in (F(1),F(3,4));f=ones if w==1 else avail
                else:f=factors[i,j]
                if operation_cap is not None and tests+updates+K>operation_cap:return None,{'tests':tests,'updates':updates,'incomplete':True}
                a=[p*w*v if p and v else F(0) for p,v in zip(masses,f)];updates+=K
                if not any(a):continue
                dest=frozenset((k,d[k] if k in d else rd(k)) for k in amb[e.dst])
                # Projected map state equivalence determined on union of all models.
                if dest in front[e.dst]:front[e.dst][dest]=[u+v for u,v in zip(front[e.dst][dest],a)]
                else:front[e.dst][dest]=a
        peak=max(peak,sum(map(len,front)))
    return ans,{'visits':visits,'tests':tests,'updates':updates,'union_pending_peak':peak,'incomplete':False}

def exact_corpus_group(docs,qs,grammar,role,k,mode,candidates,operation_budget=None,progress=None):
    # Whole-corpus product only if all docs completed. Budget is a caller-
    # supplied scalar operation ledger (NOT memory/time). Unfinished ranks
    # may be bounded separately by prior upper envelope, not treated as zero.
    candidates=tuple(candidates);ref=Interpreter(Program(grammar,k,role,mode,1,1))
    total=[F(1)]*len(candidates);n=0;ledger=0;peak=0;counts=[0,0,0]
    for d,q in zip(docs,qs):
        g,m=ref.graph(d,q);counts[0]+=m['arcs'];counts[1]+=m['hazard_calls'];counts[2]+=m['compiled_may']
        if operation_budget is not None:
            available=operation_budget-ledger
            if available<=0:return None,{'done_docs':n,'ledger':ledger,'compiled':counts,'incomplete':True}
        else:available=None
        z,x=rate_vector(g,d,ref,candidates,operation_cap=available);ledger+=x['tests']+x['updates']
        if z is None:return None,{'done_docs':n,'ledger':ledger,'compiled':counts,'incomplete':True}
        for i,v in enumerate(z):total[i]*=v
        peak=max(peak,x['union_pending_peak']);n+=1
        if progress is not None:progress(n,ledger)
    return total,{'done_docs':n,'ledger':ledger,'compiled_arcs_hazard_may':counts,'peak_entries':peak,'incomplete':False}

def integer_rate_vector(g,doc,q,reference,candidates,operation_cap=None):
    """Exact integer numerator DP on a raw-coordinate denominator gauge.
    Supported ABI: scalar evidence, relative graph, literal parse probability
    1, candidate h/g denominator4, graph.raw_times from forward compiler.
    """
    ref=reference.p;assert ref.hazard_ticks==ref.gate_ticks==1
    assert all((c.k,c.role_mode,c.hazard_mode)==(ref.k,ref.role_mode,ref.hazard_mode) for c in candidates)
    K=len(candidates);T=len(doc)
    if not T:return [F(1)]*K,{'tests':0,'updates':0,'union_pending_peak':1,'scale_bits':1,'incomplete':False}
    assert len(g.raw_times)==len(g.out)
    hs=reference.hazard_table(doc);pref=[0]
    for t in range(1,T+1):pref.append(pref[-1]+int(hs.get(t)==F(1,4)))
    covered=[0]*(T+1);boundaries={t for t,phase in g.raw_times if t and phase!=1}
    for es in g.out:
        for e in es:
            if e.kind=='copy_target':
                s,t,_=e.span;covered[s]+=1;covered[t]-=1
    scale={0:1};depth=0;D=1;cover_count=0
    for j in range(T):
        depth+=covered[j]
        if depth:D*=q[j].numerator;cover_count+=1
        t=j+1
        if hs.get(t)==F(1,4):D*=4
        if t in boundaries:D*=4
        scale[t]=D
    factors={}
    def integral(x):
        assert x.denominator==1
        return x.numerator
    for i,es in enumerate(g.out):
        si,ph=g.raw_times[i]
        di=scale[si]*(4 if ph==1 else 1)
        for j,e in enumerate(es):
            t,phase=g.raw_times[e.dst]
            dt=scale[t]*(4 if phase==1 else 1)
            R=F(dt,di);kind=e.kind
            if kind=='bg_target':
                s,z,censored=e.span;n=pref[z-1]-pref[s]
                opt=not censored and hs.get(z)==F(1,4)
                assert e.lo==e.hi
                factors[i,j]=tuple(integral(e.hi*F(4-c.hazard_ticks,3)**n*(c.hazard_ticks if opt else 1)*R) for c in candidates)
            elif kind=='copy_target':
                factors[i,j]=tuple(integral(e.hi*c.gate_ticks*R) for c in candidates)
            else:assert kind=='bg_select' and R==4
    available=tuple(4-c.gate_ticks for c in candidates);unavailable=(4,)*K
    Ls=L.live(g);may,reach=L.mayvalues(g);fixed=[{} for _ in Ls];amb=[set() for _ in Ls]
    for i in reach:
        for k in Ls[i]:
            v=may(i,k);assert v
            if len(v)==1:fixed[i][k]=next(iter(v))
            else:amb[i].add(k)
    front=[{} for _ in g.out]
    key0=frozenset((k,g.initial.get(k)) for k in amb[0]);front[0][key0]=[1]*K
    ans=[0]*K;visits=tests=updates=0;peak=1
    for i,es in enumerate(g.out):
        now=front[i];front[i]={}
        for key,masses in now.items():
            m=dict(key);visits+=1
            def rd(k):
                assert k in Ls[i]
                return fixed[i][k] if k in fixed[i] else m[k]
            term=L.checked_term(g.term[i],rd)
            if term:
                assert g.raw_times[i][0]==T and term==1
                for z,p in enumerate(masses):ans[z]+=p
            for j,e in enumerate(es):
                if operation_cap is not None and tests+updates+1>operation_cap:return None,{'tests':tests,'updates':updates,'incomplete':True}
                tests+=1
                if not e.hi:continue
                w,d=L.checked_step(e,rd)
                if not w:continue
                if e.kind=='bg_select':
                    assert w in (F(1),F(3,4));f=unavailable if w==1 else available
                else:
                    assert w==e.hi
                    f=factors[i,j]
                if operation_cap is not None and tests+updates+K>operation_cap:return None,{'tests':tests,'updates':updates,'incomplete':True}
                a=[p*v for p,v in zip(masses,f)];updates+=K
                if not any(a):continue
                dest=frozenset((k,d[k] if k in d else rd(k)) for k in amb[e.dst])
                if dest in front[e.dst]:front[e.dst][dest]=[u+v for u,v in zip(front[e.dst][dest],a)]
                else:front[e.dst][dest]=a
        peak=max(peak,sum(map(len,front)))
    return [F(x,D) for x in ans],{'visits':visits,'tests':tests,'updates':updates,'union_pending_peak':peak,
                    'scale_bits':D.bit_length(),'copy_covered_bytes':cover_count,
                    'incomplete':False}

def package(base,program=None):
    return b'LA1'+blob(base.wire())+blob(program.wire() if program is not None else b'')

def unpack_package(data):
    assert data[:3]==b'LA1';b,i=unblob(data,3);p,i=unblob(data,i);assert i==len(data)
    return WB.unpack(b),Program.unpack(p) if p else None

def read_pinned_train():
    # Reproduce predeclared upstream TRAIN only; never validation/test.
    import urllib.request,io,csv,ast
    url='https://raw.githubusercontent.com/kliang5/CLUTRR_huggingface_dataset/66579a30eeefa8d254d6cc8d10044be4a249528e/gen_train23_test2to10/train.csv'
    data=urllib.request.urlopen(url,timeout=45).read()
    pin='433834e398432566ada893abf3345c1d330a9ad354372d8abced31deeec2c8a8'
    assert hashlib.sha256(data).hexdigest()==pin
    rows=list(csv.DictReader(io.StringIO(data.decode('utf8'))))
    rows.sort(key=lambda r:hashlib.sha256(r['id'].encode()).digest())
    labels='aunt son-in-law grandfather brother sister father mother grandmother uncle daughter-in-law grandson granddaughter father-in-law mother-in-law nephew son daughter niece husband wife sister-in-law'.split()
    docs=[];used=0;sha=hashlib.sha256()
    for row in rows:
        u,v=ast.literal_eval(row['query'])
        doc=(row['story']+'\n'+u+'\t'+v+'\n'+(row.get('target_text') or labels[int(row['target'])])+'\n').encode('utf8')
        if used+len(doc)>65536:break
        used+=len(doc);sha.update(len(doc).to_bytes(8,'big'));sha.update(doc);docs.append(doc.translate(None,b'[]'))
    assert used==65436 and len(docs)==335 and sha.hexdigest()=='53a559fba4dba2482b949af3152d293b38fe14cf3d88c4b101fd7ed79e2d0463'
    h=hashlib.sha256()
    for d in docs:h.update(len(d).to_bytes(8,'big'));h.update(d)
    assert sum(map(len,docs))==62082
    return docs,{'pinned_csv_sha256':pin,'raw_train_digest':sha.hexdigest(),'unmarked_digest':h.hexdigest(),'docs':len(docs),'raw_bytes':used,'unmarked_bytes':sum(map(len,docs))}

def read_pinned_disjoint_train():
    """Prospectively declared frozen evaluation: next contiguous same sorted
    TRAIN chunk after the already pinned fit prefix, identical byte budget.
    No official val/test, no content-based filtering or retuning.
    """
    import urllib.request,io,csv,ast
    url='https://raw.githubusercontent.com/kliang5/CLUTRR_huggingface_dataset/66579a30eeefa8d254d6cc8d10044be4a249528e/gen_train23_test2to10/train.csv'
    data=urllib.request.urlopen(url,timeout=45).read()
    pin='433834e398432566ada893abf3345c1d330a9ad354372d8abced31deeec2c8a8';assert hashlib.sha256(data).hexdigest()==pin
    rows=list(csv.DictReader(io.StringIO(data.decode('utf8'))));rows.sort(key=lambda r:hashlib.sha256(r['id'].encode()).digest())
    labels='aunt son-in-law grandfather brother sister father mother grandmother uncle daughter-in-law grandson granddaughter father-in-law mother-in-law nephew son daughter niece husband wife sister-in-law'.split()
    def make(row):
        u,v=ast.literal_eval(row['query'])
        return (row['story']+'\n'+u+'\t'+v+'\n'+(row.get('target_text') or labels[int(row['target'])])+'\n').encode('utf8')
    def digest(ds):
        s=hashlib.sha256()
        for d in ds:s.update(len(d).to_bytes(8,'big'));s.update(d)
        return s.hexdigest()
    fit=[make(r) for r in rows[:335]];assert sum(map(len,fit))==65436 and digest(fit)=='53a559fba4dba2482b949af3152d293b38fe14cf3d88c4b101fd7ed79e2d0463'
    out=[];total=0
    for row in rows[335:]:
        d=make(row)
        if total+len(d)>65536:break
        total+=len(d);out.append(d)
    tr={d.translate(None,b'[]') for d in fit};ds=[d.translate(None,b'[]') for d in out]
    return ds,{'split':'pinned public TRAIN next contiguous chunk after fit335','raw_docs':len(out),'raw_bytes':total,
               'unmarked_bytes':sum(map(len,ds)),'raw_digest':digest(out),'unmarked_digest':digest(ds),
               'exact_unmarked_doc_content_overlap_with_fit':sum(d in tr for d in ds),'pinned_csv_sha256':pin}
