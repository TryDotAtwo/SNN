"""Portable proper source-role/form predictor over an existing JQG2 old law.

Causal completed source bodies only. Independent prior observed role
path draws are synchronized on arbitrary ordered typed hole signatures.
Global compatible valid pair measure, strict old reserve, exact
matched direct control renders ORIGINAL form donor with SAME accepted
pair mass. A simple prior lexical control is separately reported.
Source STOP resets the new memory; old query/answer law unchanged.

Ordinary incremental execution: per-new-donor ordered pairs only.
Actual projected form/identity tables may materialize complete raw
output mass where their product geometry admits; otherwise exact
synchronized DAG prefix/target queries. No future atom dictionary,
no partial normalization, no hand-coded semantic template.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from types import SimpleNamespace
from causal_native_package import Reader as Code,u,blob,finish
from subspan_role_program import Model as RoleModel
from causal_maximal_atoms import Registry
from causal_role_form_dag import Delimiters,Donor,Product,STOP
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from phase234_query_library import decode as decode_old

@dataclass(frozen=True)
class Model:
    old:bytes
    role:RoleModel
    rate:F
    direct:bool=False
    fields:tuple=() # actual completed ordinal, STOP, delimiter context
    def __post_init__(self):
        if type(self.old)is not bytes or not isinstance(self.role,RoleModel)or type(self.direct)is not bool or type(self.fields)is not tuple or len(self.fields)!=self.role.context or len(set(self.fields))!=len(self.fields)or any(type(x)is not int or x not in(0,1,2)for x in self.fields):raise ValueError("actual causal source role model")
        if type(self.rate)is not int and not isinstance(self.rate,F)or not 0<self.rate<1:raise ValueError("actual strict old source reserve")
        object.__setattr__(self,"rate",F(self.rate));decode_old(self.old)
    def wire(self):return b"CSF1"+blob(self.old)+blob(self.role.wire())+bytes((self.direct,))+u(self.rate.numerator)+u(self.rate.denominator)+u(len(self.fields))+b"".join(map(u,self.fields))
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"CSF1":raise ValueError("actual CSF1 role/form law")
        b=R.blob();a=RoleModel.read(R.blob());k=R.raw(1)[0]
        if k not in(0,1):raise ValueError("actual matched direct mode")
        p=F(R.uint(),R.uint());M=cls(b,a,p,bool(k),tuple(R.uint()for _ in range(R.uint())));finish(R,M.wire());return M
    def context(self,E):
        v=(E.ordinal,int(E.final),E.delimiter)
        return tuple(v[i]for i in self.fields)
    def delimiters(self):
        _,_,G,_,_=decode_old(self.old);return tuple((i+1,G.tok.words[k])for i,k in enumerate(G.source_delims))

@dataclass(frozen=True)
class Step:
    active:bool
    total:tuple
    hit:tuple
    direct:tuple
    lexical:tuple
    donors:int
    def ratios(self,A,old):
        B=A.bound(*old)
        if not B[0]:raise Refused("actual positive old source span mass")
        if not self.active:return A.one,A.one,A.one
        if not self.total[0]:raise Refused("actual compatible pair denominator unresolved")
        return A.div(A.div(self.hit,self.total),B),A.div(A.div(self.direct,self.total),B),A.div(self.lexical,B)
    def target(self,A,old,rate,*,direct=False):
        b=A.bound(*old);q=F(rate)
        if not self.active:return b
        if not self.total[0]:raise Refused("actual positive compatible pair denominator")
        return A.add(A.mul(A.number(1-q),b),A.mul(A.number(q),A.div(self.direct if direct else self.hit,self.total)))

def _get(D,k,A):return D.get(k,A.zero)

class Engine:
    """One source epoch, complete actual chronological event commits.
    Pair table and general product routes preserve EXACT same law.
    All retained graph, dictionary and output tables have actual named
    ownership; arithmetic limb/host memory cost separately guarded.
    """
    def __init__(self,M,A,source_token,*,owner_certified=False,delimiters=None,marks=False):
        if not isinstance(M,Model)or owner_certified is not True or source_token is None or type(marks)is not bool:raise ValueError("actual same causal raw source owner")
        self.M=M;self.A=A;self.L=A.L;self.token=source_token;self.marks=marks;self.valid=False;self.frame=None;self.ordinal=0;self.epoch=0;self.H=None;self.R=None;self.D=None
        self.stats={"events":0,"donors":0,"arcs":0,"projected":0,"pair_tables":0,"pair_products":0,"pair_disjoint":0,"atoms_born":0,"table_words_peak":0,"donor_peak":0}
        try:
            D=M.delimiters()
            if delimiters is not None and tuple(delimiters)!=D:raise ValueError("actual old source delimiter binding")
            self.D=Delimiters(D,self.L);self.R=Registry(self.L,source_token,owner_certified=True);self._clear(initial=True);self.valid=True
        except BaseException:self.close();raise
    def _clear(self,initial=False):
        if not initial:
            for x in self.donors:x.close()
            self.H.close();self.R.reset();self.epoch+=1
        self.H=Arena(self.L);self.donors=[];self.products=[];self.table={};self.control={};self.words={};self.total=self.A.zero;self.ordinal=0;self.frame=None
    def close(self):
        self.valid=False
        for x in getattr(self,"donors",()):x.close()
        self.donors=[];self.products=[];self.table={};self.control={};self.words={}
        if self.H is not None:self.H.close();self.H=None
        if self.R is not None:self.R.close();self.R=None
        if self.D is not None:self.D.close();self.D=None
    def _check(self):
        if not self.valid:raise ValueError("actual live causal source memory")
    def _event(self,E):
        self._check()
        if type(E.body)is not bytes or type(E.final)is not bool or type(E.reset)is not bool or E.final!=E.reset or type(E.ordinal)is not int or E.ordinal!=self.ordinal or self.frame is not None and E.frame!=self.frame:raise ValueError("actual causal complete source event chronology")
        if not self.D.accept(E.body,E.final,E.delimiter)or tuple(E.word)!=(*E.body,*self.D.term(E.final,E.delimiter)):raise ValueError("actual complete first delimiter / STOP word")
    def _put(self,D,k,w,*,payload=0):
        if not w[1]:return
        A=self.A
        if k not in D:self.H.add(3+payload);D[k]=w
        else:D[k]=A.add(D[k],w)
    def _table_offer(self,X,Y):
        """Complete prior pair output table, or None before publication.
        Actual projected support product compares with general product
        geometry; resource refusal does not change pair law.
        """
        if X.projected is None or Y.projected is None:return None
        A=self.A;L=self.L;D=self.D;F0=X.projected[0];I0=Y.projected[1];term=D.term(X.final,X.delimiter);extent=len(X.body)+len(Y.body)+len(term)
        n=sum(len(U)*len(I0.get(s,()))for s,U in F0.items());cap=max(0,L.cells-L.live);quote=n*(3+extent)
        dg=(len(X.rows)+X.arcs)*(len(Y.rows)+Y.arcs)*len(D.rows)
        if quote>cap or n*(1+extent)>dg:return None
        H=Arena(L);T={};M=A.zero
        try:
            for s,U in F0.items():
                V=I0.get(s,{})
                for gaps,a in U.items():
                    for ids,b in V.items():
                        L.charge(1+len(ids));parts=[gaps[0]]
                        for i,w in enumerate(ids):parts.extend((w,gaps[i+1]))
                        body=b"".join(parts);L.charge(len(body))
                        if not D.accept(body,X.final,X.delimiter):continue
                        k=(*body,*term);w=A.mul(a,b)
                        if not w[1]:continue
                        if k not in T:H.add(3+len(k));T[k]=w
                        else:T[k]=A.add(T[k],w)
                        M=A.add(M,w)
            # Stage every actual global table addition before publishing.
            H.add(3*len(T));U={};extra=0
            for k,w in T.items():
                if k not in self.table:extra+=3+len(k)
                U[k]=A.add(_get(self.table,k,A),w)
            self.H.add(extra)
            try:self.table.update(U)
            except BaseException:self.valid=False;raise
            return M
        except Refused:return None
        finally:H.close()
    def _pair(self,X,Y):
        A=self.A
        # Exact zero-hole shortcut should not first pay a table product.
        if X.signatures.isdisjoint(Y.signatures):
            n=A.mul(X.zero,Y.zero);self._put(self.table,X.word(self.D),n,payload=len(X.word(self.D)));self.stats["pair_disjoint"]+=1
        else:
            n=self._table_offer(X,Y)
            if n is not None:self.stats["pair_tables"]+=1
            else:
                p=Product(X,Y,self.D,A);n=p.total
                if n[1]:self.H.add(5+len(p.word));self.products.append(p)
                self.stats["pair_products"]+=1
        w=X.word(self.D);self._put(self.control,w,n,payload=len(w));self.total=A.add(self.total,n);self.stats["table_words_peak"]=max(self.stats["table_words_peak"],len(self.table))
    def _append(self,E):
        A=self.A;L=self.L
        with self.R.bank()as B:X=Donor(B,self.M.role,self.M.context(E),E.body,E.final,E.delimiter,(self.token,self.epoch,self.ordinal),A,marks=self.marks)
        # A partially acquired new donor is owned immediately, so
        # failure poisons state but releases every actual lease on close.
        try:self.H.add(1);self.donors.append(X)
        except BaseException:X.close();raise
        self.stats["donors"]+=1;self.stats["arcs"]+=X.arcs;self.stats["projected"]+=X.projected is not None;self.stats["donor_peak"]=max(self.stats["donor_peak"],len(self.donors))
        for Y in self.donors[:-1]:self._pair(X,Y);self._pair(Y,X)
        self._pair(X,X);self._put(self.words,tuple(E.word),A.one,payload=len(E.word))
        self.stats["atoms_born"]+=self.R.commit(0,E.body)
    def commit(self,E):
        self._event(E)
        try:
            self.frame=E.frame;self.stats["events"]+=1
            if E.reset:self._clear()
            else:self._append(E);self.ordinal+=1
        except BaseException:self.valid=False;raise
    def prefix_mass(self,prefix,*,direct=False,complete=False):
        """Unnormalized actual prior dynamic word mass. complete=True
        is owner assertion that this is a valid full first-cut word;
        then prefix-free support allows exact table lookup.
        """
        self._check();p=tuple(prefix);A=self.A;L=self.L
        if any(type(v)is not int or not 0<=v<=STOP for v in p):raise ValueError("actual raw extended prefix")
        if not p:return self.total
        D=self.control if direct else self.table
        if complete:z=_get(D,p,A)
        else:
            z=A.zero
            for q,w in D.items():
                L.charge(1+len(p))
                if len(p)<=len(q)and q[:len(p)]==p:z=A.add(z,w)
        if not direct:
            for q in self.products:
                z=A.add(z,q.mass(p))
        return z
    def target(self,E):
        self._event(E);A=self.A;active=bool(self.total[1])
        if active and not self.total[0]:raise Refused("actual positive compatible prior normalizer unresolved")
        if not active:
            if self.donors:raise ArithmeticError("positive zero-hole prior witness missing")
            return Step(False,self.total,A.zero,A.zero,A.zero,0)
        w=tuple(E.word);h=self.prefix_mass(w,complete=True);d=self.prefix_mass(w,direct=True,complete=True);b=A.div(_get(self.words,w,A),A.number(len(self.donors)))
        return Step(True,self.total,h,d,b,len(self.donors))
    def step(self,E):
        z=self.target(E);self.commit(E);return z
    def receipt(self):return dict(self.stats,named=self.L.receipt(),scope="actual complete causal source role/form compatible pair law and matched original-form control")

class Reader:
    """Free exact raw-byte/STOP decoder over actual existing JQG2 Reader.
    Same source prefix law as source Engine; every raw observation
    advances old shadow once, query bytes wholly delegated. Owner
    supplies actual shared resource accounting. Directed source A is
    NOT silently converted to an exact sampling law: require exact A.
    """
    def __init__(self,M,old,A,source_token,*,owner_certified=False,owns_old=False):
        if owner_certified is not True or A.precision is not None or getattr(old,"cp",None)!=M.old or old.phase!=0:raise ValueError("actual exact same old source reader boundary")
        from causal_query_library_online import QueryLibraryReader
        if not isinstance(old,QueryLibraryReader)or old.poison or old.source or old.qprefix or old.V is not None or old.experts or old.old.R.poison or old.old.R.prefix or old.old.R.fields%2:raise ValueError("actual complete source/frame boundary (not mid-source)")
        from causal_completed_span import Provider
        _,_,G,_,_=decode_old(M.old)
        self.M=M;self.old=old;self.A=A;self.E=Engine(M,A,source_token,owner_certified=True);self.G=G;self.P=Provider(G,2);self.prefix=();self.b=A.one;self.frame=old.old.R.fields//2;self.valid=True;self.owns_old=owns_old
    @property
    def phase(self):return self.old.phase
    def _mass(self,p,b):
        A=self.A
        if not self.E.total[1]:return b
        q=self.M.rate;h=self.E.prefix_mass(p,direct=self.M.direct);return A.add(A.mul(A.number(1-q),b),A.mul(A.number(q),A.div(h,self.E.total)))
    def probability(self,y):
        if not self.valid:raise ValueError("actual source reader fail-stop")
        if self.phase:return self.old.probability(y)
        p=self.old.probability(y);A=self.A;q=A.div(self._mass(self.prefix+(y,),A.mul(self.b,A.number(p))),self._mass(self.prefix,self.b))
        if q[0]!=q[1]:raise ArithmeticError("actual exact source prefix law")
        return q[0]
    def law(self):
        if not self.valid:raise ValueError("actual source reader fail-stop")
        if self.phase:return self.old.law()
        q=tuple(self.probability(y)for y in range(STOP+1))
        if sum(q)!=1 or min(q)<0:raise ArithmeticError("actual proper source raw row")
        return q
    def observe(self,y):
        if not self.valid:raise ValueError("actual source reader fail-stop")
        try:
            if self.phase:
                p=self.old.observe(y)
                if y==STOP and not self.phase:
                    from causal_completed_span import Provider
                    self.P=Provider(self.G,2);self.frame+=1
                return p
            q=self.probability(y);p=self.old.observe(y);self.b=self.A.mul(self.b,self.A.number(p));self.prefix+=(y,);z=self.P.push(y)
            if z is not None:
                E=SimpleNamespace(body=z.body,final=z.final,delimiter=z.delimiter,reset=z.final,word=self.P.render(z),frame=self.frame,ordinal=self.E.ordinal)
                self.E.commit(E);self.prefix=();self.b=self.A.one
            return q
        except BaseException:self.valid=False;raise
    def close(self):
        self.valid=False;self.E.close()
        if self.owns_old:self.old.close()

