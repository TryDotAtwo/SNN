"""Exact online role-capture grammar with one shared native-semantics
PPM observer. Source-only. Reuses jmr_online PPMConfig/PPM/Limits,
Program and Bank; no duplicate old byte model or answer phase.
Field snapshot fixed until actual STOP, then canonical public update.
"""
from fractions import Fraction as F
from collections import Counter
from causal_native_package import u,blob,Reader as Code,finish
from predictive_state_operations import Refused
from role_capture_ppm import Adaptive,captures
from raw_typed_grammar import ANY
from jmr_online import PPMConfig,PPM,Limits,Program,Bank,STOP,nbytes,qbytes

BAS=(0,);END=(4,)

def model_named(M,L):
    """Named actual payload, not Python object heap/RSS."""
    z=0
    for t,d in M.rows:
        for n in (*t,*d):L.integer(n);z+=8+nbytes(n)
    for n,m in M.length+M.copy:
        L.integer(n);L.integer(m);z+=16+nbytes(n)+nbytes(m)
    for C in M.byte:
        for y,n in C.items():L.integer(n);z+=16+nbytes(n)
    for C in (M.global_atoms,*M.atoms,*M.donors.values()):
        for w,n in C.items():L.integer(n);z+=16+len(w)+nbytes(n)
    for n in (*M.atotal,M.global_total):L.integer(n)
    z+=sum(32+16*len(A)for A in M.trie.A)+sum(nbytes(n)for n in M.atotal)+nbytes(M.global_total)
    return z

def field_named(A,L):
    z=sum(32+16*len(C)for C in A.copy_trie.A)
    for r,C in A.A.items():
        z+=80+sum(qbytes(L.q(q))for q in(C.hazard,C.reserve,C.gcoef,C.acoef,C.dcoef))+nbytes(C.byte_escape)+nbytes(C.byte_total)
        for w,n in C.donors.items():L.integer(n);z+=16+len(w)+nbytes(n)
    return z

class MassIndex:
    """Actual subtree integer tickets shared by all uses of each
    role count object. Sparse prefix projection if it fits actual
    named/work limits; exact direct subtree traversal otherwise.
    Global/local and copy are separate additive atom paths, so no
    need independent marginal or expanded donor recipe product.
    """
    def __init__(self,A,L,extra):
        self.A=A;self.L=L;self.extra=extra;self.named=0;self.D={};self.routes=Counter();self.other=lambda:0
        for X in A.A.values():
            self.prepare(0,X.global_atoms)
            if X.acoef:self.prepare(0,X.atoms)
            if X.dcoef:self.prepare(1,X.donors)
    def tree(self,t):return self.A.trie if t==0 else self.A.copy_trie
    def prepare(self,t,C):
        if not C:return
        key=t,id(C)
        if key in self.D:return
        L=self.L;T=self.tree(t);visits=sum(1+len(w)for w in C);total=L.integer(sum(C.values()))
        # At most one actual nonzero prefix ticket per visited node,
        # a node ID/count record of named16 + count limb. No guessing.
        extent=min(visits,len(T.A))*(16+nbytes(total))
        if L.resident+self.extra+self.named+extent>L.cap or L.n+visits>L.work:
            self.D[key]=None;self.routes['direct']+=1;return
        L.check(visits,self.extra+self.named+extent,'actual role atom subtree projection')
        P={}
        for w,n in C.items():
            q=0;P[q]=P.get(q,0)+n
            for y in w:q=T.A[q][y];P[q]=P.get(q,0)+n
        self.named+=sum(16+nbytes(v)for v in P.values());self.D[key]=P;self.routes['sparse']+=1
    def term_count(self,t,C,node):
        w=self.tree(t).terminal[node];return 0 if w is None else C.get(w,0)
    def total_count(self,t,C,node):
        if not C:return 0
        P=self.D.get((t,id(C)))
        if P is not None:return P.get(node,0)
        L=self.L;T=self.tree(t);q=0;S=[node]
        while S:
            L.check(1,self.other()+16*len(S),'actual exact role atom direct subtree')
            x=S.pop();w=T.terminal[x]
            if w is not None:q=L.integer(q+C.get(w,0))
            L.check(0,self.other()+16*(len(S)+len(T.A[x])),'actual role atom direct frontier')
            S.extend(T.A[x].values())
        return q
    def atom(self,r,t,node,total):
        X=self.A.A[r];f=self.total_count if total else self.term_count;L=self.L
        if t==0:
            a=L.mul(X.gcoef,f(t,X.global_atoms,node))
            if X.acoef:a=L.add(a,L.mul(X.acoef,f(t,X.atoms,node)))
            return a
        return L.mul(X.dcoef,f(t,X.donors,node))

class Closure:
    """Ready keys (0,) old continue; (1,dest,roleID) capture
    reserve continue; (2,wordID,offset,dest) deterministic bytes;
    (3,dest,roleID,trie,node) atom coefficient; (4,) actual STOP.
    Atom coefficient multiplied by unconsumed subtree mass.
    """
    def __init__(self,F0):
        self.F=F0;self.L=F0.L;self.V=Bank(self.L);self.E=Bank(self.L);self.V.other=lambda:self.E.named;self.E.other=lambda:self.V.named;F0.M.other=lambda:self.V.named+self.E.named
    def gate(self,g,a):self.E.add((g,),a)
    def base(self,a):
        if a:
            n,d=self.F.P.length[self.F.A.j];z=n+d;L=self.L
            self.V.add(END,L.mul(a,F(n,z)))
            if d:self.V.add(BAS,L.mul(a,F(d,z)))
    def raw(self,g,r,a):
        if a:
            h=self.F.law(r).hazard;L=self.L
            self.gate(g,L.mul(a,h));self.V.add((1,g,r),L.mul(a,1-h))
    def atom(self,g,r,t,node,a):
        if not a:return
        L=self.L;F0=self.F;z=F0.mass(r,t,node,True);v=F0.mass(r,t,node,False)
        if v:self.gate(g,L.mul(a,v))
        if z>v:self.V.add((3,g,r,t,node),a)
    def lit(self,w,k,g,a):
        if not a:return
        if k==len(self.F.C.words[w]):self.gate(g,a)
        else:self.V.add((2,w,k,g),a)
    def close(self):
        F0=self.F;P=F0.C;A=F0.A;L=self.L
        for i in range(len(P.gates)):
            L.check(1,self.V.named+self.E.named,'actual role epsilon gate')
            a=self.E.get((i,))
            if not a:continue
            if i==0:
                for g,p in zip(P.starts,A.T):self.gate(g,L.mul(a,p))
            elif i==P.end:
                self.V.add(END,L.mul(a,A.K[0]))
                for w,p in zip(P.delims[A.j],A.K[1:]):self.lit(w,0,0,L.mul(a,p))
            else:
                kind,w,g=P.gates[i]
                if kind==0:self.lit(w,0,g,a)
                else:
                    r=F0.gaterole[i];X=F0.law(r)
                    self.raw(g,r,L.mul(a,X.reserve))
                    self.atom(g,r,0,0,a)
                    if X.dcoef:self.atom(g,r,1,0,a)
        z=F(0)
        for k,a in self.V.D.items():
            if k[0]==3:
                _,g,r,t,i=k;q=L.add(F0.mass(r,t,i,True),-F0.mass(r,t,i,False));a=L.mul(a,q)
            z=L.add(z,a)
        if not z:raise ArithmeticError('actual positive role-grammar prefix support')
        for k,a in self.V.D.items():self.V.put(k,L.div(a,z))
        self.V.other=lambda:0;F0.M.other=lambda:0
        return self.V,z

def validate_field_support(A,L):
    """Actual installed Grammar ALWAYS contains ANY as template0,
    one capture between empty anchors. Positive template and STOP
    tickets, positive reserve, 0<h<1 and strict positive old PPM
    byte component imply G(w STOP)>0 for EVERY finite raw w:
    choose ANY once, its reserve emits w, then field STOP.
    Therefore all prefix cylinders and next byte/STOP conditionals
    positive, including off-source histories. Not a fixed-literal
    grammar assumption; this is mandatory actual decoder ABI.
    """
    if not A.G.templates or A.G.templates[0]!=ANY or (A.j,0,0)not in A.A or not A.T or not A.K or min(A.T)<=0 or min(A.K)<=0 or sum(A.T)!=1 or sum(A.K)!=1:
        raise ValueError('actual strictly positive mandatory ANY/template/STOP support')
    sums={}
    def total(C):
        k=id(C)
        if k not in sums:
            L.check(len(C)+1,24*(len(sums)+1),'actual distinct positive capture ticket map validation')
            if any(type(v)is not int or v<=0 for v in C.values()):raise ValueError('actual positive adaptive capture tickets')
            sums[k]=sum(C.values())
        return sums[k]
    for r,X in A.A.items():
        L.check(1,24*len(sums),'actual capture role normalization validation')
        if not 0<X.hazard<1 or X.reserve<=0 or X.gcoef<=0 or min(X.acoef,X.dcoef)<0 or type(X.byte_escape)is not int or X.byte_escape<=0 or type(X.byte_total)is not int or X.byte_total!=X.byte_escape+total(X.byte_counts):
            raise ValueError('actual strictly positive capture reserve/hazard/byte law')
        if X.reserve+X.gcoef*total(X.global_atoms)+X.acoef*total(X.atoms)+X.dcoef*total(X.donors)!=1:
            raise ValueError('actual normalized capture atom/copy law')
    return A

class Frontier:
    """Frozen field kernel. All hypotheses share same old causal
    byte state; role reserve affine row factors through one old p.
    Atom subtree tickets exact or direct, no target-selected parse.
    """
    def __init__(self,A,C,P,L,gate):
        validate_field_support(A,L)
        self.A=A;self.C=C;self.P=P;self.L=L;self.gate=gate;self.roles=tuple(A.A);I={r:i for i,r in enumerate(self.roles)}
        self.gaterole={P0+2*s+1:I[A.j,k,s]for k,P0 in enumerate(C.starts)for s in range(len(A.G.templates[k].namespaces))}
        self.fixed=field_named(A,L)+sum(24+8*len(r)for r in self.roles)+16*len(self.gaterole)
        L.check(0,self.fixed,'actual role field snapshot')
        self.M=MassIndex(A,L,self.fixed)
    @property
    def named(self):return self.fixed+self.M.named
    def law(self,r):return self.A.A[self.roles[r]]
    def mass(self,r,t,node,total):return self.M.atom(self.roles[r],t,node,total)
    def start(self):
        C=Closure(self);C.base(1-self.gate)
        if self.gate:C.gate(0,self.gate)
        V,z=C.close()
        if z!=1:raise ArithmeticError('actual proper initial role field mass')
        return V
    def parts(self,V,y=None):
        L=self.L;r=F(0);D={}if y is None else F(0);named=0;self.M.other=lambda:named
        def add(c,q):
            nonlocal D,named
            if not q:return
            if y is not None:
                if c==y:D=L.add(D,q)
                return
            old=D.get(c);v=L.add(F(0)if old is None else old,q)
            named+=16+qbytes(v)if old is None else qbytes(v)-qbytes(old)
            L.check(1,named,'actual role sparse byte correction');D[c]=v
        for key,a in V.D.items():
            L.check(1,kind='actual role ready prefix query');t=key[0]
            if t==0:r=L.add(r,a)
            elif t==1:
                X=self.law(key[2]);r=L.add(r,L.mul(a,F(X.byte_escape,X.byte_total)))
                if y is None:
                    for c,n in X.byte_counts.items():add(c,L.mul(a,F(n,X.byte_total)))
                else:add(y,L.mul(a,F(X.byte_counts.get(y,0),X.byte_total)))
            elif t==2:add(self.C.words[key[1]][key[2]],a)
            elif t==3:
                _,g,rid,k,i=key;A=self.M.tree(k).A[i]
                if y is None:
                    for c,v in A.items():add(c,L.mul(a,self.mass(rid,k,v,True)))
                else:
                    v=A.get(y)
                    if v is not None:add(y,L.mul(a,self.mass(rid,k,v,True)))
        self.M.other=lambda:0
        return r,D
    def advance(self,V,y,p):
        """One shared old target p; ratio coordinates cancel all
        neutral raw-byte reserve factors. p=1 is permitted only
        if no old/raw continuation ready at this prefix.
        """
        L=self.L;C=Closure(self)
        for key,a in V.D.items():
            L.check(1,C.V.named+C.E.named,'actual role ready marginal transition');t=key[0]
            if t==0:C.base(a)
            elif t==1:
                _,g,r=key;X=self.law(r);C.raw(g,r,L.mul(a,X.byte_ratio(y,1/p)))
            elif t==2:
                _,w,i,g=key
                if self.C.words[w][i]==y:C.lit(w,i+1,g,L.div(a,p))
            elif t==3:
                _,g,r,k,i=key;z=self.M.tree(k).A[i].get(y)
                if z is not None:C.atom(g,r,k,z,L.div(a,p))
        N,z=C.close();q=L.mul(p,z)
        if not 0<q<=1:raise ArithmeticError('actual role grammar next probability')
        return N,q

class RoleReader:
    """Input-only exact JMR1 runner for both JAG1 and JCR1 seeds.
    Alternate source/query actual STOP; PPM sees only observed
    source/query bytes, not internal stops. Input kernel reusable
    by joint answer owner; no hidden source parser update before
    field end. Execution refusal fail-stop, exact CP law unchanged.
    """
    def __init__(self,cp,L,external=0,committed=None,ppm=None,fields=0):
        if type(external)is not int or external<0:raise ValueError('actual additional resident caller bytes')
        self.external=external;self.cp=bytes(cp);self.L=L;L.at(len(self.cp)+external);R=Code(self.cp)
        if R.raw(4)!=b'JMR1':raise ValueError('actual role input field mixture CP')
        old=R.blob();g=R.blob();a,b=R.uint(),R.uint();self.rate=F(a,b)
        if not 0<self.rate<=1:raise ValueError('actual positive role grammar mixture')
        self.PC=PPMConfig.read(old)
        if (committed is None)!=(ppm is None):raise ValueError('actual jointly restored role/old PPM state')
        self.M=Adaptive.read(g)if committed is None else committed
        if type(self.M)is not Adaptive or self.M.initial_wire()!=g:raise ValueError('actual committed canonical role model identity')
        if committed is not None:
            from role_capture_state import state_validate
            state_validate(self.M)
        finish(R,b'JMR1'+blob(old)+blob(self.M.initial_wire())+u(self.rate.numerator)+u(self.rate.denominator))
        if ppm is not None and(not isinstance(ppm,PPM)or ppm.C!=self.PC or ppm.L is not L):raise ValueError('actual committed old PPM observer identity')
        if type(fields)is not int or fields<0 or self.M.next_field!=fields%2 or committed is None and fields:raise ValueError('actual committed alternating field boundary')
        self.P=PPM(self.PC,L)if ppm is None else ppm;self.C=Program(self.M.G,L);self.phase=self.M.next_field;self.prefix=bytearray();self.F=None;self.V=None;self.poison=False;self.fields=fields;self.oldrow=None
        self.modelbytes=model_named(self.M,L);self.ready();self.start()
    def named(self):
        return self.external+len(self.cp)+self.P.named+self.C.named+self.modelbytes+len(self.prefix)+(0 if self.F is None else self.F.named)+(0 if self.V is None else self.V.named)+(0 if self.oldrow is None else sum(16+qbytes(x)for x in self.oldrow))
    def ready(self):
        if self.poison:raise Refused('actual role reader fail-stop')
        self.L.at(self.named())
    def start(self):
        self.ready();L=self.L;z,w=self.M.donor_forecast(self.phase)
        # Logical forecast counts actual fields/raw bytes; an
        # 8-byte named field reference conservative preadmission.
        L.check(w,8*z+128*sum(r[0]==self.phase for r in self.M.roles),'actual role field donor preadmission')
        A=self.M.snapshot(self.phase);F0=Frontier(A,self.C,self.PC,L,self.rate)
        # Closure temp checked with actual retained snapshot/index.
        L.at(self.named()+F0.named);V=F0.start();self.F=F0;self.V=V;self.ready()
    def old(self,y=None):
        if self.oldrow is not None:return self.oldrow if y is None else self.oldrow[y]
        if y is not None:return self.P.target(y)
        self.oldrow=self.P.law();self.ready();return self.oldrow
    def law(self):
        self.ready();L=self.L;B=self.old()if any(k[0]in(0,1)for k in self.V.D)else (F(0),)*256;r,D=self.F.parts(self.V)
        Q=tuple(L.add(L.mul(r,p),D.get(y,F(0)))for y,p in enumerate(B))+(self.V.get(END),)
        L.check(256,sum(16+qbytes(q)for q in Q)+sum(16+qbytes(q)for q in D.values()),'actual normalized role input row')
        if min(Q)<0 or sum(Q)!=1:raise ArithmeticError('actual role field law normalization')
        return Q
    def probability(self,y):
        self.ready()
        if type(y)is not int or not 0<=y<=STOP:raise ValueError('actual byte/STOP')
        if y==STOP:return self.V.get(END)
        r,D=self.F.parts(self.V,y);return self.L.add(self.L.mul(r,self.old(y))if r else F(0),D)
    def observe(self,y):
        self.ready();L=self.L
        if type(y)is not int or not 0<=y<=STOP:raise ValueError('actual byte/STOP')
        if y==STOP:
            q=self.V.get(END)
            if not q:raise ValueError('actual impossible field STOP')
            try:
                w=bytes(self.prefix);L.check(1+len(w)*(1+len(self.M.G.tok.merges)+len(self.M.G.templates)),len(w)*56,'actual complete raw field adaptation')
                C=tuple(captures(self.M.G,w,self.phase));M=self.M
                # All mutable count limbs bounded by total actual
                # prior ticket exposure plus this complete field.
                vmax=max(M.global_total,*[sum(x.values())for x in M.byte],*[sum(x)for x in M.length+M.copy],*[sum(t)+sum(d)for t,d in M.rows]);vmax+=len(w)+len(C)+1;L.integer(vmax);b=nbytes(vmax)
                growth=sum(3*(16+len(v)+b)+(64+b)*len(v)+6*b for r,ns,v,a,q1 in C)+b*sum(len(t)+len(d)for t,d in M.rows)
                dfore,dwork=M.donor_forecast(self.phase)
                L.check(dwork,len(w)*56+growth+8*dfore,'actual post-field role count/storage and donor scratch preadmission')
                M.update(w,self.phase,C);self.phase=1-self.phase;self.fields+=1;self.modelbytes=model_named(M,L)
                self.F=None;self.V=None;self.prefix=bytearray();self.oldrow=None;self.ready();self.start()
            except BaseException:self.poison=True;raise
            return q
        try:
            p=self.old(y)if any(k[0]in(0,1)for k in self.V.D)else F(1)
            V,q=self.F.advance(self.V,y,p);return self._commit_byte(y,V,q)
        except BaseException:self.poison=True;raise
    def _commit_byte(self,y,V,q):
        # Private exact next frontier prepared from this SAME current
        # observer; local mixture wrapper also advances it once.
        L=self.L
        try:
            L.check(0,V.named+1,'actual role input commit');self.prefix.append(y)
            try:self.P.observe(y,V.named+1)
            except BaseException:self.prefix.pop();raise
            self.V=V;self.oldrow=None;self.ready();return q
        except BaseException:self.poison=True;raise
    def receipt(self):
        return dict(cp_bytes=len(self.cp),phase=self.phase,fields=self.fields,old_bytes=self.P.n,old_used_bytes=12*self.P.used,
            named_adaptive=self.modelbytes,named_field=0 if self.F is None else self.F.named,
            projection_routes={}if self.F is None else dict(self.F.M.routes),ready_records=0 if self.V is None else len(self.V.D),current_named=self.named(),limits=self.L.receipt(),poisoned=self.poison)

