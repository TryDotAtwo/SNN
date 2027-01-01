"""Compact native relation program over an actual RTA1/RTA2 CP.
Reuse grammar/tokenizer, public value classifier, answer dictionary
and exact old stopped-answer law ONCE. No duplicated source shape
identifiers: native bindings derive from actual template schema and
capture identity incidence (shared across all legal alias patterns).
"""
from fractions import Fraction as F
from collections import defaultdict
from causal_native_package import u,blob,Reader as Code,finish,index
from leaf_role_policy import deltas,read_deltas,ref_codec,read_refs,pack,unpack
from typed_confidence_bank import mixed_index,mixed_decode,table_wire,table_read
from raw_typed_grammar import Scheme,REL
from raw_typed_answer import Model as OldModel,Bare,AnswerRow,Planner,compact_scheme_wire,compact_scheme_read,compact_types_wire,compact_types_read,compact_answer_wire,compact_answer_read
from typed_confidence_bank import LiteralTypes
from broad_categorical_roles import row_tickets
from raw_relation_hypergraph import Kernel,Binding,GraphBuilder,Numeric,DiagramRing,infer,fact_info,query_info,extent,integer_rows
from predictive_state_operations import Refused,ticks

def point(i,n):return tuple(int(i==j)for j in range(n))
def point_id(r):return r.index(1)if sum(r)==1 else None

def payload(K,default):
    """Actual compact typed table. Dimensions/output/default derived
    from the existing actual grammar/program ports where possible."""
    n=K.output;D=K.dims;d=point(default,n)
    if K.default!=d:
        return b"\3"+blob(K.wire()) # arbitrary proper row semantics
    ids=tuple(point_id(r)for k,r in K.rows)
    if all(i is not None for i in ids):
        A=tuple(mixed_index(k,D)for k,r in K.rows);B=b"\0"+u(len(A))+deltas(A)
        if n>2:B+=ref_codec(ids,n)
        elif n==1 and A:raise ValueError("actual one-valued row")
        w=(n-1).bit_length();m=extent(D)
        if w and 1+(m*w+7)//8<=len(B):
            I=dict(zip(A,ids));Q=b"\1"+pack((I.get(j,default)for j in range(m)),w)
            B=min((B,Q),key=lambda z:(len(z),z))
        return B
    return b"\2"+table_wire(K.rows,D)

def read_payload(w,D,out,default):
    R=Code(w);t=R.raw(1)[0];d=point(default,out)
    if t==0:
        A=read_deltas(R,R.uint());I=read_refs(R,len(A),out)if out>2 else (1-default,)*len(A)
        if out==1 and A:raise ValueError("actual one-valued sparse table")
        K=Kernel(D,out,d,tuple((mixed_decode(i,D),point(j,out))for i,j in zip(A,I)))
    elif t==1:
        z=(out-1).bit_length()
        if not z:raise ValueError("actual nontrivial dense bitplane")
        A=unpack(R,extent(D),z);K=Kernel(D,out,d,tuple((mixed_decode(i,D),point(index(j,out),out))for i,j in enumerate(A)if j!=default))
    elif t==2:K=Kernel(D,out,d,table_read(R,D,out))
    elif t==3:K=Kernel.read(R.blob())
    else:raise ValueError("actual native relation table layout")
    if K.dims!=D or K.output!=out:raise ValueError("actual derived relation table type")
    finish(R,payload(K,default));return K

def old_rows(B):
    return tuple(sorted({B.default,*[r for s,A in getattr(B,'readouts',())for a,r in A]},key=AnswerRow.wire))

def alt_wire(B,r):
    A=old_rows(B);p=b"\1"+compact_answer_wire(r,len(B.answers))
    if r in A:p=min((p,b"\0"+u(A.index(r))),key=lambda z:(len(z),z))
    return p

def alt_read(B,R):
    t=R.raw(1)[0]
    if t==0:
        A=old_rows(B);return A[index(R.uint(),len(A))]
    if t==1:return compact_answer_read(R,len(B.answers))
    raise ValueError("actual old/shared answer row reference")

def ports(S,values,dimensions,templates,lexical):
    P=[];D=[];j=0
    for t in templates:
        for ns in S.G.templates[index(t,len(S.G.templates))].namespaces:
            d=dimensions.get(ns,1)
            if d>1:P.append((4,j));D.append(d) # missing capture fixed visible state0
            if lexical and values.K>1:P.append((1,j));D.append(values.K)
            j+=1
    return tuple(P),tuple(D)

def dimensions_of(S,rows):
    D={};N={n for t in S.G.templates for n in t.namespaces if n is not None}
    for n,k in rows:
        if type(n)is not int or n not in N or n in D or type(k)is not int or k<1:raise ValueError("actual latent type widths")
        D[n]=k
    return {n:k for n,k in D.items()if k!=1}

class Overlay:
    """Actual old answer law is dynamic output ID0. All new static
    alternatives are proper AnswerRows on the SAME answer dictionary.
    Neutral head/fallback exactly old for every raw input."""
    def __init__(self,base,dimensions,mode,semiring,lexical,kernels,fact_rules,read_rules,alternatives,max_nodes=None,max_scope=None,*,schema=None,values=None,final=None):
        if type(base)is bytes:B=OldModel.read(base)
        else:
            B=base
            if isinstance(B,OldModel)and B.wire().startswith((b"RAB1",b"RAB2")):
                if schema is None:schema=B.scheme
                if values is None:values=B.value_types
                B=OldModel.read(B.wire())
        if not isinstance(B,(OldModel,Bare))or type(mode)is not int or not 0<=mode<=3 or type(semiring)is not int or semiring not in(0,1)or type(lexical)is not bool:raise ValueError("actual native relation overlay")
        self.base=B;self.old=B.wire()
        if isinstance(B,Bare):
            S=schema;V=LiteralTypes(1,0,())if values is None or not lexical else values
            if not isinstance(S,Scheme)or not isinstance(V,LiteralTypes):raise ValueError("actual compact bare overlay requires input Scheme")
        else:
            S=B.scheme;V=B.value_types
            def core_key(x):
                a=getattr(x,'core_map',None);return None if a is None else a.wire() if callable(getattr(a,'wire',None))else a
            if schema is not None and (schema.G.wire()!=S.G.wire()or schema.value_mode!=S.value_mode or core_key(schema)!=core_key(S))or values is not None and values.wire()!=V.wire():raise ValueError("actual same old reusable input grammar/classifier")
        core=getattr(S,'core_map',None);kw={}if core is None else {'core_map':core}
        self.scheme=Scheme(S.G,mode,S.max_nodes if max_nodes is None else max_nodes,S.max_scope if max_scope is None else max_scope,S.value_mode,**kw)
        self.mode=semiring;self.lexical=lexical and V.K>1;self.values=V;self.D=dimensions_of(self.scheme,dimensions);self.dimensions=tuple(sorted(self.D.items()))
        self.alternatives=tuple(alternatives);self.answers=B.answers;self.default=0
        if len(set(self.alternatives))!=len(self.alternatives)or any(not isinstance(r,AnswerRow)or any(i>=len(self.answers)for i,v in r.extra)for r in self.alternatives):raise ValueError("actual distinct proper output alternatives")
        self.answer_rows=(B.default,)+self.alternatives # ID0 replaced dynamically
        nout=len(self.answer_rows)
        if final is not None and (not isinstance(final,Kernel)or final.dims!=(2,)*nout or final.output!=nout):raise ValueError("actual complete support observer kernel")
        self.final=final
        F0=tuple(sorted(fact_rules));R0=tuple(sorted((tuple(t),i)for t,i in read_rules));K=tuple(kernels);order=[];I={};kind={};FB={};RB={}
        if len({t for t,i in F0})!=len(F0)or len({t for t,i in R0})!=len(R0)or any(not isinstance(x,Kernel)for x in K):raise ValueError("actual source schema rule bank")
        def bind(t,i,fact):
            if type(i)is not int:raise ValueError("actual kernel ID")
            Q=K[index(i,len(K))];P,D=ports(self.scheme,self.values,self.D,t,self.lexical)
            if Q.dims!=D or Q.output!=(2 if fact else len(self.answer_rows)):raise ValueError("actual schema derived operation interface")
            if i not in I:I[i]=len(order);order.append(Q);kind[i]=fact
            elif kind[i]!=fact:raise ValueError("actual fact and output row types distinct")
            return Binding(I[i],P)
        for t,i in F0:FB[t]=bind((t,),i,True)
        for t,i in R0:RB[t]=bind(t,i,False)
        self.kernels=tuple(order);self.FB=FB;self.RB=RB;self.fact_rules=tuple((t,b.op)for t,b in FB.items());self.read_rules=tuple((t,b.op)for t,b in RB.items())
    def dim(self,ns):return self.D.get(ns,1)
    def fact_binding(self,ctx):
        t,ns,p=fact_info(self.scheme,ctx);return self.FB.get(t)
    def read_binding(self,has,ctx):
        t,ns,p,_=query_info(self.scheme,ctx,has);return self.RB.get(t)
    def graph(self,source,query,W,records):
        return GraphBuilder(self,Planner.build(self.scheme,source,query,W),records,W).build()
    def shared(self):
        A=tuple(i for t,i in self.fact_rules)+tuple(i for t,i in self.read_rules)
        return len(A)!=len(set(A))
    def wire(self):
        shared=self.shared();S=self.scheme;bare=isinstance(self.base,Bare)
        flags=(0 if bare else S.mode)+4*self.mode+8*self.lexical+16*shared+32*(self.final is not None)
        z=b"RHO1"+blob(self.old)+bytes((flags,))
        if bare:
            z+=compact_scheme_wire(S)+u(self.values.K)+compact_types_wire(self.values,S.value_mode)
        else:
            B=self.base.scheme
            z+=u(0 if S.max_nodes==B.max_nodes else S.max_nodes+1)+u(0 if S.max_scope==B.max_scope else S.max_scope+1)
        z+=u(len(self.dimensions))+b"".join(u(n)+u(k)for n,k in self.dimensions)+u(len(self.alternatives))+b"".join(alt_wire(self.base,r)for r in self.alternatives)
        seen=set()
        def op(i,d):
            p=u(i)if shared else b""
            if i not in seen:seen.add(i);p+=blob(payload(self.kernels[i],d))
            return p
        z+=u(len(self.fact_rules))+b"".join(u(t)+op(i,1)for t,i in self.fact_rules)
        z+=u(len(self.read_rules))+b"".join(u(len(t))+b"".join(map(u,t))+op(i,0)for t,i in self.read_rules)
        return z+(blob(payload(self.final,0))if self.final is not None else b"")
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"RHO1":raise ValueError("actual compact native relation CP")
        B=OldModel.read(R.blob());f=R.raw(1)[0]
        if f>=64:raise ValueError("actual compact relation flags")
        mode=f&3;semi=(f>>2)&1;lex=bool(f&8);shared=bool(f&16)
        if isinstance(B,Bare):
            if mode:raise ValueError("actual bare mode from compact scheme")
            S=compact_scheme_read(R);V=compact_types_read(R,R.uint(),S.value_mode);mode=S.mode;n=s=0
        else:S=B.scheme;V=B.value_types;n,s=R.uint(),R.uint()
        D=tuple((R.uint(),R.uint())for _ in range(R.uint()));dims=dimensions_of(S,D)
        A=tuple(alt_read(B,R)for _ in range(R.uint()));K=[];F0=[];T=[]
        def op(t,fact):
            i=R.uint()if shared else len(K);P,Q=ports(S,V,dims,t,lex)
            if i>len(K):raise ValueError("actual canonical first-use kernel order")
            if i==len(K):K.append(read_payload(R.blob(),Q,2 if fact else len(A)+1,1 if fact else 0))
            return i
        for _ in range(R.uint()):
            t=R.uint();F0.append((t,op((t,),True)))
        for _ in range(R.uint()):
            t=tuple(R.uint()for _ in range(R.uint()));T.append((t,op(t,False)))
        final=read_payload(R.blob(),(2,)*(len(A)+1),len(A)+1,0)if f&32 else None
        X=cls(B,D,mode,semi,lex,K,F0,T,A,None if not n else n-1,None if not s else s-1,schema=S,values=V,final=final);finish(R,X.wire());return X
    def mixture(self,p,old,L=None):
        P=tuple(map(F,p))
        if len(P)!=len(self.answer_rows)or min(P)<0:raise ValueError("actual inferred proper output weights")
        if not any(P)or all(not x for x in P[1:]):
            if old is None:raise ValueError("actual dynamic old answer row required")
            return old
        if P[0] and old is None:raise ValueError("actual nonzero old answer branch")
        reserve=F(0);A=defaultdict(F)
        def add(x,y):return x+y if L is None else L.add(x,y)
        def mul(x,y):return x*y if L is None else L.mul(x,y)
        def div(x,y):return x/y if L is None else L.div(x,y)
        for x,r in zip(P,(old,)+self.alternatives):
            if x:
                a=div(x,r.total);reserve=add(reserve,mul(a,r.reserve))
                for i,v in r.extra:A[i]=add(A[i],mul(a,v))
        I=tuple(sorted(A));T=integer_rows((reserve,*(A[i]for i in I)),L)
        return AnswerRow(T[0],tuple((i,v)for i,v in zip(I,T[1:])if v))
    def output_weights(self,p):
        return p if self.final is None else self.final.row(tuple(int(x>0)for x in p))
    def from_graph(self,G,old,W,records,route="auto",L=None):
        if G.answer is None:return old
        p,_=infer(self,G,Numeric(self.mode,L),W,records,route)
        return self.mixture(self.output_weights(p),old,L)
    def row(self,source,query,W,records,route="auto",L=None):
        G=self.graph(source,query,W,records)
        if G.answer is None:return self.base.row(source,query,W)
        p,_=infer(self,G,Numeric(self.mode,L),W,records,route);p=self.output_weights(p)
        old=self.base.row(source,query,W)if p[0]or not any(p)else None
        return self.mixture(p,old,L)
    def probability(self,source,query,answer,W,records,route="auto",L=None):
        return self.row(source,query,W,records,route,L).prob(self.answers,answer)
    def map(self,source,query,W,records,route="auto",L=None):
        return self.row(source,query,W,records,route,L).map(self.answers)
    def prefix_law(self,source,query,prefix,W,records,route="auto",L=None):
        return self.row(source,query,W,records,route,L).prefix_law(self.answers,prefix)
    def symbolic_probability(self,G,old,D,resolve,answer,W,records,route="auto"):
        if G.answer is None:return D.leaf(old.prob(self.answers,answer))
        p,_=infer(self,G,DiagramRing(D,self.mode,resolve),W,records,route)
        if self.final is None:return D.lift(tuple(p),lambda a:D.leaf(self.mixture(a,old).prob(self.answers,answer)))
        def read(a):
            k=tuple(int(x>0)for x in a);r=resolve((-1,k),self.final.row(k))
            def law(z):
                q=row_tickets(z[0])
                if len(q)!=self.final.output:raise ValueError("actual final proper row type")
                return D.leaf(self.mixture(q,old).prob(self.answers,answer))
            return D.lift((r,),law)
        return D.lift(tuple(p),read)
    def changed(self,changes):
        A=defaultdict(dict);final=self.final
        for (i,k),r in changes.items():
            if i==-1:
                if final is None:raise ValueError("actual final support operation absent")
                final.row(k);A[i][tuple(k)]=r
            else:self.kernels[index(i,len(self.kernels))].row(k);A[i][tuple(k)]=r
        K=tuple(x.changed(A[i])if i in A else x for i,x in enumerate(self.kernels))
        if -1 in A:final=final.changed(A[-1])
        return Overlay(self.base,self.dimensions,self.scheme.mode,self.mode,self.lexical,K,self.fact_rules,self.read_rules,self.alternatives,self.scheme.max_nodes,self.scheme.max_scope,schema=self.scheme,values=self.values,final=final)
    def compact(self):
        """Remove globally silent operations and unreachable static
        output modes. Exact all-history probability law (future
        parameter IDs may be reallocated)."""
        def active(i,d):
            K=self.kernels[i];return bool(K.rows)or K.default!=point(d,K.output)
        A=tuple((t,i)for t,i in self.fact_rules if active(i,1));T=tuple((t,i)for t,i in self.read_rules if active(i,0))
        if self.final is not None:
            # Support-sensitive head may distinguish zero/positive
            # even when local readout is the old mode. Never drop it.
            T=self.read_rules
            if not self.final.rows and self.final.default==point(0,self.final.output):T=()
            return Overlay(self.base,self.dimensions,self.scheme.mode,self.mode,self.lexical,self.kernels,A,T,self.alternatives,self.scheme.max_nodes,self.scheme.max_scope,schema=self.scheme,values=self.values,final=self.final)
        use={0};read_ids={i for t,i in T}
        for i in read_ids:
            K=self.kernels[i]
            for r in (K.default,*(r for k,r in K.rows)):use.update(j for j,v in enumerate(r)if v)
        J=tuple(sorted(use));alts=tuple(self.alternatives[j-1]for j in J if j)
        K=[]
        for i,x in enumerate(self.kernels):
            if i in read_ids:
                def row(r):return tuple(r[j]for j in J)
                K.append(Kernel(x.dims,len(J),row(x.default),tuple((k,row(r))for k,r in x.rows)))
            else:K.append(x)
        ns={n for t in tuple(t for t,i in A)+tuple(t for q,i in T for t in q)for n in self.scheme.G.templates[t].namespaces}
        dims=tuple((n,d)for n,d in self.dimensions if n in ns)
        return Overlay(self.base,dims,self.scheme.mode,self.mode,self.lexical,K,A,T,alts,self.scheme.max_nodes,self.scheme.max_scope,schema=self.scheme,values=self.values)
    def compact_wire(self):
        A=self.compact();return A.wire()if A.read_rules else self.old
    def no_facts(self):
        return Overlay(self.base,self.dimensions,self.scheme.mode,self.mode,self.lexical,self.kernels,(),self.read_rules,self.alternatives,self.scheme.max_nodes,self.scheme.max_scope,schema=self.scheme,values=self.values,final=self.final)
    def query_only(self):
        """Identical schema head and physical rows, source graph absent.
        Refit this control separately as well for strongest comparator."""
        return Overlay(self.base,self.dimensions,0,self.mode,self.lexical,self.kernels,(),self.read_rules,self.alternatives,self.scheme.max_nodes,self.scheme.max_scope,schema=self.scheme,values=self.values,final=self.final)
    def plain_mixture(self):
        return Overlay(self.base,self.dimensions,self.scheme.mode,self.mode,self.lexical,self.kernels,self.fact_rules,self.read_rules,self.alternatives,self.scheme.max_nodes,self.scheme.max_scope,schema=self.scheme,values=self.values)

def birth(base,dimensions,mode,semiring,lexical,alternatives,plans,records,W=None,max_nodes=None,max_scope=None,*,schema=None,values=None,support_head=False):
    """Actual input-only Planner sequence for EXACT requested Scheme.
    Neutral proper head == old. Train joint fact/head cell edits.
    Source plans may be streamed; no duplicate raw parse required."""
    B=OldModel.read(base)if type(base)is bytes else base
    S=B.scheme if isinstance(B,OldModel)else schema;V=B.value_types if isinstance(B,OldModel)else (LiteralTypes(1,0,())if values is None else values)
    if not isinstance(S,Scheme)or not isinstance(V,LiteralTypes):raise ValueError("actual source schema inventory")
    D=dimensions_of(S,dimensions)
    if type(support_head)is not bool or type(records)is not int or records<1:raise ValueError("actual compact source inventory resources")
    F0=set();Q=set();A=tuple(alternatives)
    for P in plans:
        raw={i:w for i,s,w in P.P}
        for i,s,o,args,out in P.E:
            if s[0]==0:F0.add(fact_info(S,raw[o])[0])
        s,o,a=P.terminal;h=bool(s[1]and s[1][0]==REL);Q.add(query_info(S,raw[o],h)[0])
        n=len(F0)+sum(len(t)+1 for t in Q)
        if n>records:raise Refused("actual source template operation records")
        if W is not None:W.charge(len(P.E)+len(P.P),n,"actual source schema operation inventory")
    K=[];F1=[];Q1=[]
    for t in sorted(F0):
        _,D0=ports(S,V,D,(t,),lexical);F1.append((t,len(K)));K.append(Kernel(D0,2,(0,1)))
    for t in sorted(Q):
        _,D0=ports(S,V,D,t,lexical);Q1.append((t,len(K)));K.append(Kernel(D0,len(A)+1,point(0,len(A)+1)))
    final=Kernel((2,)*(len(A)+1),len(A)+1,point(0,len(A)+1))if support_head else None
    return Overlay(B,dimensions,mode,semiring,lexical,K,F1,Q1,A,max_nodes,max_scope,schema=S,values=V,final=final)

def verify(M,frames,bits,W,records,route="auto",L=None):
    """Decoded whole CP vs exact same old baseline. No answer/length
    enters provider or graph; all source frames and actual code."""
    cp=M.compact_wire();old=M.base
    if cp==M.old:X=None
    else:X=Overlay.read(cp)
    lo=hi=hits=N=0
    for source,query,answer in frames:
        b=old.row(source,query,W);r=b if X is None else X.from_graph(X.graph(source,query,W,records),b,W,records,route,L)
        p=r.prob(old.answers,answer);q=b.prob(old.answers,answer);a,c=ticks(p/q,bits);lo+=a;hi+=c
        hits+=r.map(old.answers)==answer;N+=1
        if W is not None:W.charge(1,kind="actual decoded compact relation source score")
    fee=8*(len(cp)-len(M.old))*(1<<bits)
    return dict(cp=cp,raw=(lo,hi),paid=(lo-fee,hi-fee),hits=hits,N=N,bytes=len(cp),old_bytes=len(M.old))

