"""Actual JCG1/JNV1 fixed-topology tied edit trace, no corpus access.
Candidate gate and shape coordinate uses positive polynomial in a normalized probability x.
Context coordinate identity refers to source row syntax, never merged numerical automaton state.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import Counter,defaultdict
import math,struct
from gsm_arithmetic_deploy import Cursor
from gsm_raw_arithmetic import field,uv
import renew_poly as P
from joint_native import Offers,Base,unpack,relative
from invocation_shape2 import abstraction,copy
from invocation_train import parse
from invocation_pipeline import eligible
from learned_native_fst import LEX
import shared_decode as C

ALPHA=F(255,256)
def leaf(model,raw):
    t=model.tree;path=();v=abstraction(raw,model.mode)[::-1];i=0
    if model.mode>=0:
        while i<len(v) and v[i] in t[1]:
            e,n=t[1][v[i]]
            if v[i:i+len(e)]!=e:break
            i+=len(e);path+=e;t=n
    return path,t[0]
def tree_rows(t,path=()):
    yield path,t[0]
    for e,n in t[1].values():yield from tree_rows(n,path+e)

@dataclass
class Native:
    j:int
    end:int
    g:F
    a:F                       # UNCONDITIONAL raw-cylinder strength g*f
    vectors:object=None       # per-shape (strength, unconditional atom strength)
    totals:object=None        # unnormalized weighted sums
    def terms(self,site,edit):
        if edit[0]=='shape' and self.vectors is not None and edit[1]==site.row:
            i=edit[2];gi,ai=self.vectors[i];n=2*site.counts.get(i,0)+1
            D=site.den-n;assert D>0
            G,A=self.totals
            return P.affine((G-n*gi)/D,gi),P.affine((A-n*ai)/D,ai)
        return P.constant(self.g),P.constant(self.a)
@dataclass
class Site:
    row:object
    counts:object
    den:int
    providers:list

class Trace:
    def __init__(self,doc,wire,root,optimized=True):
        self.doc=bytes(doc);self.base,self.provider=unpack(wire)
        self.O=Offers(self.provider,root);self.M=M=self.O.M
        self.root,self.contexts=C.parse(self.base)
        self.count_rows=dict(tree_rows(M.tree)) if M.tree is not None else {}
        self.base_factors=[];self.base_cells=[];self.sites={};self.count=Counter()
        L=sorted({len(k) for k in self.contexts if k})
        for p,y in enumerate(doc):
            owner=[None]*255;q=list(self.root)
            keys=[b''] if p==0 else [doc[p-k:p][::-1]for k in L if k<=p]
            for key in keys:
                for i,w in self.contexts.get(key,{}).items():q[i]=w;owner[i]=key
            B={}
            for i,b in C.PATH[y]:
                u=q[i]if b else 256-q[i];assert 1<=u<=255
                B[(owner[i],i)]=(q[i],b)
            self.base_cells.append(B)
            self.base_factors.append(F(math.prod((w if b else 256-w)for w,b in B.values()),1<<64))
            self.count['base_uses']+=len(B)
        starts=set()
        for u in self.O.triggers:
            p=doc.find(u)
            while p>=0:
                end=p+len(u)
                if end<len(doc):starts.add(end)
                p=doc.find(u,p+1)
        for p in sorted(starts):
            pre=doc[:p];offers,_=self.O.offer(pre)
            row=cnt=None;den=0;hs=()
            if M.tree is not None and pre.endswith(M.trigger):
                hs=tuple(z.group()for z in LEX.finditer(pre))
                if hs:
                    row,cnt=leaf(M,pre);den=2*sum(cnt.values())+len(M.S)
            providers=[]
            for j in M.order:
                if j not in offers and not (j in (0,2) and hs):continue
                if j in (0,2) and hs:
                    marker=M.bound if j==0 else bytes([M.F.marker])
                    k=doc.find(marker,p);end=k+len(marker) if k>=0 else len(doc);x=doc[p:end]
                    V=[]
                    for g in M.S:
                        e=copy(hs,g,M.bound);gg=ALPHA;z=F(0)
                        if j==0:
                            z=ALPHA*int(e.startswith(x))
                        elif not eligible(g,M.F,M.G):
                            gg=F(0)
                        elif e.startswith(x):
                            z=ALPHA
                        elif x.startswith(e):
                            stop,w,gg0=parse(e,0,M.bound);assert stop==len(e) and w is not None
                            # Native prefix continuation consumed only on matching shape.
                            z=ALPHA*M.op(w,gg0)(x[len(e):])
                            self.count['operation_cylinder_calls']+=1
                        V.append((gg,z))
                    G=sum(((2*cnt.get(i,0)+1)*g for i,(g,a)in enumerate(V)),F(0))
                    A=sum(((2*cnt.get(i,0)+1)*a for i,(g,a)in enumerate(V)),F(0))
                    assert all(0<=a<=g<=1 for g,a in V)
                    if j in offers:
                        f,g,d=offers[j]
                        assert d==marker and g==G/den and g*f(x)==A/den
                        self.count["provider_local_checks"]+=1
                    else:assert G==0 and A==0
                    providers.append(Native(j,end,G/den,A/den,tuple(V),(G,A)))
                    self.count["shape_alternatives"]+=len(V)
                elif j in offers:
                    f,g,d=offers[j];k=doc.find(d,p);end=k+len(d) if k>=0 else len(doc)
                    a=g*f(doc[p:end]);assert 0<=a<=g<=1
                    providers.append(Native(j,end,g,a))
            if providers:self.sites[p]=Site(row,cnt,den,providers)
        self.count["sites"]=len(self.sites)
        self.count["native_offers"]=sum(len(s.providers)for s in self.sites.values())
        self.count["observed_matching_offers"]=sum(a.a>0 for s in self.sites.values()for a in s.providers)
        # Independent CGM numerical compiler agreement (exact absolute probabilities).
        nums=Base(self.base).raw(doc);assert all(v==F(n,1<<64)for v,n in zip(self.base_factors,nums))
        # Baseline support contains ALL candidates in these fixed-topology edits:
        # every installed gate positive, every shape pseudo-ticket positive and
        # strictly positive fallback reserve at every active row. Endpoints can
        # remove paths only. For an expanded topology a union must be rebuilt.
        assert all(0<g<=256 for g in self.M.k.values())
        self.deps=defaultdict(list);self.sdep=defaultdict(list)
        for p,B in enumerate(self.base_cells):
            for key in B:self.deps[('base',)+key].append(p)
        for p,s in self.sites.items():
            for z in s.providers:
                self.deps[('gate',z.j)].append(p)
            if s.row is not None and any(z.vectors is not None for z in s.providers):self.sdep[s.row].append(p)
        self.baseline_rows=[self.row_edges(p,('off',))for p in range(len(doc))]
        z=[e for E in self.baseline_rows for e in E]
        self.components=[];self.comp_of=[-1]*len(doc);a=0;self.baseline=F(1)
        for m,E in P.factored(len(doc),z):
            w=P.paths(m,E,0);assert w>0
            i=len(self.components);self.comp_of[a:a+m]=[i]*m
            self.components.append((a,a+m,w));self.baseline*=w;a+=m
        assert a==len(doc)
    def footprint(self,edit):
        if edit[0]=='shape':return self.sdep.get(edit[1],())
        return self.deps.get(edit,())
    def family(self,edit,values,force=None):
        """Sparse ratio against unchanged incumbent: recompute only touched components.
        Candidate union proof above required; graph-expanding topology edits must recompile.
        """
        X=[self.at(edit,x)for x in values];groups=defaultdict(set)
        for p in self.footprint(edit):groups[self.comp_of[p]].add(p)
        E=[];at=0;base=F(1);uses=0
        for i,changed in sorted(groups.items()):
            a,b,w=self.components[i];base*=w
            for p in range(a,b):
                H=self.row_edges(p,edit)if p in changed else self.baseline_rows[p]
                for u,v,z in H:
                    assert a<=u<v<=b   # guard traced support union
                    E.append((u-a+at,v-a+at,z))
            at+=b-a;uses+=len(changed)
        Fm=P.Family(at,E,X,force)
        Fm.f/=base
        Fm.log["document_vertices"]=len(self.doc)+1
        Fm.log["touched_raw_vertices"]=at
        Fm.log["dependency_sites"]=uses
        Fm.log["untouched_components"]=len(self.components)-len(groups)
        return Fm
    def at(self,edit,v):
        if edit[0] in ('gate','base'):return F(v,256)
        c=self.count_rows[edit[1]];n=2*c.get(edit[2],0)+1;D=2*sum(c.values())+len(self.M.S)-n
        assert D>0 and v>=0
        return F(2*v+1,D+2*v+1)
    def incumbent(self,edit):
        if edit[0]=='gate':return self.M.k[edit[1]]
        if edit[0]=='base':
            d,i=edit[1:]
            return self.root[i]if d is None else self.contexts[d][i]
        return self.count_rows[edit[1]].get(edit[2],0)
    def row_edges(self,p,edit):
        E=[]
        B=self.base_factors[p]
        r=P.ONE
        if p in self.sites:
            site=self.sites[p]
            for v in site.providers:
                g,a=v.terms(site,edit)
                k=P.affine(0,1)if edit==('gate',v.j) else P.constant(F(self.M.k[v.j],256))
                start=P.mul(k,g);emit=P.mul(k,a)
                z=P.mul(r,emit)
                if z!=P.ZERO:E.append((p,v.end,z))
                # 1 - selection mass in SAME homogeneous degree.
                d=len(start)-1
                z=P.canon(tuple(F(math.comb(d,i))-u for i,u in enumerate(start)))
                r=P.mul(r,z)
        if edit[0]=='base' and edit[1:] in self.base_cells[p]:
            w,b=self.base_cells[p][edit[1:]]
            q=B/F(w if b else 256-w,256)
            b=P.affine(0,q)if b else P.affine(q,0)
        else:b=P.constant(B)
        E.append((p,p+1,P.mul(r,b)))
        return E
    def edges(self,edit=('off',)):
        return [e for p in range(len(self.doc))for e in self.row_edges(p,edit)]
    def edited_wire(self,edit,value):
        """Serialize exactly one fixed-topology cell replacement; no mutation of source files."""
        b=self.base;p=self.provider
        if edit[0]=='gate':
            assert 1<=value<=256   # active installed wire (0 changes serialization topology)
            a=bytearray(p);mode,n=a[4:6]
            j=next(i for i in range(n)if a[6+2*i]==edit[1])
            a[7+2*j]=value-1;p=bytes(a)
        elif edit[0]=='base':
            assert 1<=value<=255 and b[:4]==b'CGM1'
            a=bytearray(b);key,i=edit[1:]
            if key is None:a[4+i]=value
            else:
                n=struct.unpack_from('<I',a,259)[0];pos=263;done=False
                for _ in range(n):
                    v=a[pos];pos+=1
                    if v>=128:v=(v&127)|(a[pos]<<7);pos+=1
                    k=v//2;c=bytes(a[pos:pos+k]);pos+=k
                    if v%2:r=1
                    else:r=a[pos];pos+=1
                    for _ in range(r):
                        j=a[pos]
                        if c==key and j==i:a[pos+1]=value;done=True
                        pos+=2
                assert done and pos==len(a)
            b=bytes(a)
        elif edit[0]=='shape':
            assert value>=0;path,i=edit[1:]
            r=Cursor(p);assert r.take(4)==b'JNV1';mode,n=r.take(2);r.take(2*n)
            r.field();r.field()
            for _ in range(r.u()):
                for _ in range(r.u()):r.field()
            ranges={}
            def walk(path):
                a=r.i;C={}
                for _ in range(r.u()):
                    j=r.u();C[j]=r.u()
                ranges[path]=(a,r.i,C)
                for _ in range(r.u()):
                    e=tuple(r.u()for _ in range(r.u()));walk(path+e)
            walk(())
            a,z,C=ranges[path]
            if i not in C and value==0:return b'JCG1'+struct.pack('<II',len(b),len(p))+b+p
            C[i]=value;body=uv(len(C))+b''.join(uv(k)+uv(v)for k,v in sorted(C.items()));p=p[:a]+body+p[z:]
        else:raise ValueError(edit)
        return b'JCG1'+struct.pack('<II',len(b),len(p))+b+p
    def production(self,edit,value):
        """Independent exact graph replay using actual JCG relative scorer after edit.
        Not a production wire mutation; the codec cost and topology are chosen by caller.
        """
        doc=self.doc;M=self.M
        if edit[0]=='gate':
            j=edit[1];old=M.k[j];M.k[j]=value
            try:graph,_=self.O.graph(doc)
            finally:M.k[j]=old
            nums=Base(self.base).raw(doc)
        elif edit[0]=='shape':
            r=self.count_rows[edit[1]];i=edit[2];old=r.get(i)
            r[i]=value
            try:graph,_=self.O.graph(doc)
            finally:
                if old is None:del r[i]
                else:r[i]=old
            nums=Base(self.base).raw(doc)
        elif edit[0]=='base':
            graph,_=self.O.graph(doc);key,i=edit[1:];r=bytearray(self.root);g={a:b.copy()for a,b in self.contexts.items()}
            if key is None:r[i]=value
            else:g[key][i]=value
            ac,_=C.compile_ac(r,g);u=ac['root'];nums=[]
            for p,y in enumerate(doc):
                t=ac['bos'] if p==0 else ac['oq'][ac['out'][u]]
                nums.append(math.prod((int(t[j])if b else 256-int(t[j]))for j,b in C.PATH[y]))
                u=int(ac['go'][u,y])
        else:
            graph,_=self.O.graph(doc);nums=Base(self.base).raw(doc)
        return F(math.prod(nums),1<<(64*len(nums)))*relative(graph,nums,None)[0]

    def wire_delta(self,edit,value):
        if edit[0]=='gate':
            assert 1<=value<=256;return 0
        if edit[0]=='base':
            assert 1<=value<=255;return 0
        assert edit[0]=='shape' and value>=0
        row,i=edit[1:];C=self.count_rows[row]
        if i in C:return len(uv(value))-len(uv(C[i]))
        if not value:return 0
        return len(uv(len(C)+1))-len(uv(len(C)))+len(uv(i))+len(uv(value))
    def coordinates(self):
        yield from self.deps
        for row in self.sdep:
            if len(self.M.S)>1:
                for i in range(len(self.M.S)):yield ('shape',row,i)

class Corpus:
    """Independent reset docs with *one* frozen common wire, sparse joint edit ratios.
    Not a joint multiple-coordinate solver. Each coordinate menu has one exact replacement.
    No re-read/recompile old data merely to select a grid point.
    """
    def __init__(self,traces):
        self.T=list(traces);assert self.T
        self.ref=self.T[0];self.docdeps=defaultdict(set);self.rows=defaultdict(set)
        for i,t in enumerate(self.T):
            assert t.base==self.ref.base and t.provider==self.ref.provider
            for key in t.deps:self.docdeps[key].add(i)
            for key in t.sdep:self.rows[key].add(i)
    def coordinates(self):
        yield from self.docdeps
        for row in self.rows:
            if len(self.ref.M.S)>1:
                for i in range(len(self.ref.M.S)):yield ('shape',row,i)
    def families(self,edit,values,force=None):
        ids=self.rows.get(edit[1],())if edit[0]=='shape' else self.docdeps.get(edit,())
        return [self.T[i].family(edit,values,force)for i in sorted(ids)]
    def vector(self,edit,values,force=None,priced=False):
        fs=self.families(edit,values,force);ref=self.ref
        z=[]
        for v in values:
            x=ref.at(edit,v);r=math.prod(f.exact(x)for f in fs)
            if priced:r*=F(2)**(-8*ref.wire_delta(edit,v))
            z.append(F(r))
        return z,fs
    def best_grid(self,edit,values):
        """Actual byte-wire-priced finite coordinate menu; normalized ratio baseline=1."""
        ref=self.ref;xs=[ref.at(edit,x)for x in values]
        fs=self.families(edit,values);ds=[8*ref.wire_delta(edit,v)for v in values];m=min(ds)
        old=ref.incumbent(edit);i=values.index(old)if old in values else None
        j,r,log=P.choose(fs,xs,[d-m for d in ds],i)
        return values[j],r*F(2)**(-m),log
