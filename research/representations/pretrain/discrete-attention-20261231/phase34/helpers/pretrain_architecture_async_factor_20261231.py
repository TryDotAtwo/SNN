"""Finite causal archive compiler for arbitrary graphs of asynchronous
weighted finite-state relations sharing raw variable strings. Exact canonical
scheduling, lag buffers, output projection and tied additive moments.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import defaultdict
from itertools import product
from math import prod
from pretrain_architecture_variable_binding_20261231 import Bindings,Source,add,mul,scale,accum,combine_restrictions

@dataclass
class Relation:
    vars:tuple
    initial:dict
    final:dict
    E:dict
    # E[c]=list (next control, tuple[byte or None] per local tape, nonnegative weight, feature vector)
    def check(self,n,k):
        assert self.vars and len(set(self.vars))==len(self.vars) and all(0<=j<n for j in self.vars)
        assert all(w>=0 for w in (*self.initial.values(),*self.final.values()))
        assert None not in self.initial and None not in self.final and None not in self.E
        for ls in self.E.values():
            for c,L,w,m in ls:
                assert len(L)==len(self.vars) and any(x is not None for x in L)
                assert all(x is None or isinstance(x,int) and 0<=x<256 for x in L)
                assert c is not None and w>=0 and len(m)==k

class FactorCompiler:
    def __init__(self,C,relations,restrict=None,schedule='lag',representation='implicit'):
        self.C=C;self.R=tuple(relations);self.n=C.n;self.k=C.k
        self.zero=C.zero;self.one=C.one
        for r in self.R:r.check(self.n,self.k)
        self.readers=tuple(tuple(i for i,r in enumerate(self.R)if j in r.vars)for j in range(self.n))
        assert all(self.readers),'each variable needs an incident factor, add unit one-tape factor if needed'
        self.slot={(j,i):k for j,rs in enumerate(self.readers)for k,i in enumerate(rs)}
        self.fix=dict(restrict or {})
        assert all(0<=j<self.n for j in self.fix)
        self.schedule=schedule;assert schedule in ('lag','serial')
        self.representation=representation;assert representation in ('implicit','explicit')
        self.rep=[len(C.raw)+1]*len(C.A.l)
        for e,a in enumerate(C.A.pref[1:],1):self.rep[a]=min(self.rep[a],e)
        for a in reversed(C.order[1:]):
            b=C.A.link[a];self.rep[b]=min(self.rep[b],self.rep[a])
        self.stats={'successor_edges':0,'attempted_states':0,'peak_buffer_bytes':0,'peak_logical_buffer':0,'peak_total_lag':0,'stream_paths':0}
        self.graph=None
    def initial(self):
        cs=[list((c,F(w))for c,w in r.initial.items()if w)for r in self.R]
        qs=[list((q,F(w))for q,w in enumerate(s.v)if w)for s in self.C.src]
        d={}
        for c in product(*cs):
            for q in product(*qs):
                ts=tuple((0,x,None if self.representation=='implicit'else b'',(0,)*len(self.readers[j]),False,0)for j,(x,w)in enumerate(q))
                st=(tuple(x for x,w in c),ts)
                d[st]=scale(self.one,prod(w for x,w in c+q))
        return d
    def unread(self,t,slot):
        return t[3][slot] if self.representation=='implicit'else len(t[2])-t[3][slot]
    def metrics(self,st):
        cs,ts=st
        level=sum(self.C.A.l[t[0]]for t in ts)
        lag=sum(self.unread(t,g)for t in ts for g in range(len(t[3])))
        logical=sum(max(self.unread(t,g)for g in range(len(t[3])))for t in ts)
        physical=0 if self.representation=='implicit'else sum(len(t[2])for t in ts)
        done=sum(c is None for c in cs)
        self.stats['peak_buffer_bytes']=max(self.stats['peak_buffer_bytes'],physical)
        self.stats['peak_logical_buffer']=max(self.stats['peak_logical_buffer'],logical)
        self.stats['peak_total_lag']=max(self.stats['peak_total_lag'],lag)
        return level,-lag,done
    def end(self,st):
        cs,ts=st
        if any(c is not None for c in cs):return self.zero
        acc=F(1)
        for j,(a,q,b,off,cl,z)in enumerate(ts):
            if not a or j in self.fix and z<len(self.fix[j][0]):return self.zero
            s=self.C.src[j];acc*=F(self.C.count[s.cut][a])*F(s.u[q])
        return scale(self.one,acc)
    def trim(self,a,q,b,off,cl,z):
        m=min(off)
        return a,q,b[m:],tuple(x-m for x in off),cl,z
    def take(self,j,i,t,x):
        # Consume designated byte by reader i of tape j. Only first generation
        # updates SAM, weighted source, restriction cursor and visible label.
        if x is None:return [(t,self.one,None)]
        a,q,b,off,cl,z=t;slot=self.slot[j,i];u=list(off)
        if self.representation=='implicit':
            g=off[slot]
            if g:
                e=self.rep[a];assert g<=e<=self.C.src[j].cut
                if self.C.raw[e-g]!=x:return []
                u[slot]-=1
                return [((a,q,None,tuple(u),cl,z),self.one,None)]
            if cl:return []
            u=[g+int(l!=slot)for l,g in enumerate(off)]
        else:
            p=off[slot];u[slot]+=1
            if p<len(b):
                if b[p]!=x:return []
                return [(self.trim(a,q,b,u,cl,z),self.one,None)]
            assert p==len(b)
            if cl:return []
        c=self.C.A.to[a].get(x,-1)
        if c<0 or not self.C.count[self.C.src[j].cut][c]:return []
        if j in self.fix:
            r,e=self.fix[j]
            if z==len(r):
                if e:return []
            else:
                if r[z]!=x:return []
                z+=1
        return [((c,q2,None,tuple(u),cl,z) if self.representation=='implicit'else self.trim(c,q2,b+bytes([x]),u,cl,z),w,x)for q2,w in self.C.edge.get((j,x,False),{}).get(q,())]
    def successors(self,st):
        cs,ts=st
        active=[i for i,c in enumerate(cs)if c is not None]
        if not active:return
        def lag(i):
            return sum(self.unread(ts[j],self.slot[j,i])for j in self.R[i].vars)
        i=min(active,key=lambda i:(-lag(i),i)) if self.schedule=='lag'else active[0]
        f=self.R[i];c=cs[i]
        def csnew(q):return cs[:i]+(q,)+cs[i+1:]
        if f.final.get(c,0) and all(self.unread(ts[j],self.slot[j,i])==0 for j in f.vars):
            z=list(ts)
            for j in f.vars:
                a,q,b,off,cl,p=z[j];z[j]=a,q,b,off,True,p
            self.stats['successor_edges']+=1
            yield (csnew(None),tuple(z)),(),scale(self.one,F(f.final[c]))
        for d,L,w,m in f.E.get(c,()):
            if not w:continue
            A=[self.take(j,i,ts[j],x)for j,x in zip(f.vars,L)]
            for a in product(*A):
                z=list(ts);v=(F(w),)+tuple(F(w)*x for x in m);emit=[]
                for j,(t,q,x)in zip(f.vars,a):
                    z[j]=t;v=mul(v,q)
                    if x is not None:emit.append((j,x))
                self.stats['successor_edges']+=1
                yield (csnew(d),tuple(z)),tuple(sorted(emit)),v
    def build(self,max_states=None):
        # max_states is declared graph-node allowance, not physical byte cap.
        assert max_states is None or isinstance(max_states,int) and max_states>=0
        nodes=[];ids={};rank=[];I={};E=[];T=[]
        class Cap(Exception):pass
        def node(s):
            if s in ids:return ids[s]
            if max_states is not None and len(nodes)>=max_states:raise Cap
            i=len(nodes);ids[s]=i;nodes.append(s);rank.append(self.metrics(s));self.stats['attempted_states']+=1
            return i
        try:
            for s,v in self.initial().items():accum(I,node(s),v)
            i=0
            while i<len(nodes):
                s=nodes[i];T.append(self.end(s));a=[]
                for t,e,v in self.successors(s):
                    j=node(t);assert rank[i]<rank[j]
                    a.append((j,e,v))
                E.append(a);i+=1
        except Cap:
            self.graph=None;return False
        order=sorted(range(len(nodes)),key=rank.__getitem__)
        Z=[self.zero]*len(nodes)
        for i in reversed(order):
            v=T[i]
            for j,e,w in E[i]:v=add(v,mul(w,Z[j]))
            Z[i]=v
        self.graph=(I,E,T,Z,order)
        self.stats['compiled_states']=len(nodes);self.stats['compiled_edges']=sum(map(len,E))
        return True
    def stream(self):
        # Exact finite depth-first path fallback. Active stack/initial
        # product still consume resources, no claim fixed physical bound.
        v=self.zero
        stack=list(self.initial().items())
        while stack:
            s,w=stack.pop();self.metrics(s);self.stats['stream_paths']+=1
            v=add(v,mul(w,self.end(s)))
            for t,e,p in self.successors(s):stack.append((t,mul(w,p)))
        return v
    def mass(self):
        if self.graph is None:return self.stream()
        I,E,T,Z,O=self.graph
        return self.dot(I,Z)
    def dot(self,row,Z):
        v=self.zero
        for i,w in row.items():v=add(v,mul(w,Z[i]))
        return v
    def first(self):
        assert self.graph is not None
        return self.graph[0].copy()
    def step(self,j,row):
        # Before current visible output: row stops exactly after last
        # generated symbol (or initially). All subsequent hidden transitions
        # are traversed until STOP or next generation of j, once per path.
        assert self.graph is not None and 0<=j<self.n
        I,E,T,Z,O=self.graph
        d=row.copy();stop=self.zero;A={}
        for i in O:
            w=d.get(i)
            if w is None:continue
            stop=add(stop,mul(w,T[i]))
            for a,e,v in E[i]:
                u=mul(w,v);x=next((x for h,x in e if h==j),None)
                if x is None:accum(d,a,u)
                else:accum(A.setdefault(x,{}),a,u)
        M={x:self.dot(u,Z)for x,u in A.items()}
        total=stop
        for v in M.values():total=add(total,v)
        assert total==self.dot(row,Z)
        return stop,M,A
    def output(self,j,prefix=b''):
        if self.graph is None:
            # Full replay fallback. Existing constraint on j intersects the
            # new prefix/complete request exactly, not overwritten.
            def event(r,e):
                rr=combine_restrictions([self.fix[j],(r,e)]if j in self.fix else [(r,e)])
                if rr is None:return self.zero
                C=FactorCompiler(self.C,self.R,{**self.fix,j:rr},self.schedule,self.representation)
                val=C.stream()
                for k in ('successor_edges','stream_paths'):self.stats[k]+=C.stats[k]
                return val
            d=event(prefix,False)[0]
            if not d:return None
            a=self.C.A.walk(prefix);assert a>=0
            z={None:event(prefix,True)[0]/d}
            for x in self.C.A.to[a]:
                m=event(prefix+bytes([x]),False)[0]
                if m:z[x]=m/d
            assert sum(z.values())==1
            return z
        row=self.first()
        for x in prefix:
            s,m,a=self.step(j,row)
            row=a.get(x,{})
            if not row:return None
        s,m,a=self.step(j,row);d=s[0]+sum(v[0]for v in m.values())
        if not d:return None
        return {None:s[0]/d,**{x:v[0]/d for x,v in m.items()if v[0]}}

def concatfactor(A,k):
    one=(0,)*k
    # Relation z=x||y, unique phase switch on first y byte.
    E={0:[(1,(x,None,x),F(1),one)for x in A],
       1:[(1,(x,None,x),F(1),one)for x in A]+[(2,(None,x,x),F(1),one)for x in A],
       2:[(2,(None,x,x),F(1),one)for x in A]}
    return Relation((0,1,2),{0:1},{2:1},E)
def prefixfactor(A,k,i,j):
    one=(0,)*k
    E={0:[(1,(x,x),F(1),one)for x in A],
       1:[(1,(x,x),F(1),one)for x in A]+[(2,(None,x),F(1),one)for x in A],
       2:[(2,(None,x),F(1),one)for x in A]}
    return Relation((i,j),{0:1},{1:1,2:1},E)
def source_map(raw,s):
    D={};zero=(F(0),)*(s.M.k+1)
    for l in range(s.cut):
        row=tuple(F(w)for w in s.v);mom=[(F(0),)*s.M.n for _ in range(s.M.k)]
        for r in range(l+1,s.cut+1):
            x=raw[r-1];new=[F(0)]*s.M.n;mm=[[F(0)]*s.M.n for _ in mom]
            for a,b,w,ft in s.M.E.get(x,()):
                new[b]+=row[a]*w
                for j in range(s.M.k):mm[j][b]+=(mom[j][a]+row[a]*ft[j])*w
            row=tuple(new);mom=[tuple(v)for v in mm]
            y=raw[l:r];v=(sum(a*b for a,b in zip(row,s.u)),)+tuple(sum(a*b for a,b in zip(m,s.u))for m in mom)
            D[y]=add(D.get(y,zero),v)
    return D
def brute_concat(raw,src,restrict,second=False):
    W=[source_map(raw,s)for s in src]
    z=(F(0),)*(src[0].M.k+1)
    values=[]
    for word,v in W[2].items():
        for i in range(1,len(word)):
            x,y=word[:i],word[i:]
            if x not in W[0]or y not in W[1]or second and not word.startswith(y):continue
            t=(x,y,word)
            if not all(t[j]==r if e else t[j].startswith(r)for j,(r,e)in restrict.items()):continue
            w=mul(mul(W[0][x],W[1][y]),v)
            if w[0]:values.append((t,w));z=add(z,w)
    return z,values
def compare_laws(C,values,j,prefix):
    events={};total=0
    for vals,w in values:
        y=vals[j]
        if not y.startswith(prefix):continue
        x=None if len(y)==len(prefix)else y[len(prefix)]
        events[x]=events.get(x,F(0))+w[0];total+=w[0]
    P={None:F(0),**{x:w/total for x,w in events.items()}}if total else None
    assert C.output(j,prefix)==P,(j,prefix,C.output(j,prefix),P)
def factortest():
    import random,time,json
    from pretrain_architecture_allspan_snapshot_20261231 import Weighted
    R=random.Random(20261231);ncheck=0
    for a in range(8):
        raw=bytes(R.randrange(3)for _ in range(7));A=sorted(set(raw));src=[];k=2
        for i in range(3):
            E={x:[(s,t,F(R.randrange(1,3),2),tuple(R.randrange(2)for _ in range(k)))for s in range(2)for t in range(2)if R.randrange(3)>0]for x in A}
            src.append(Source(Weighted(E,2,[0,0]),(F(1),F(1)),(F(1),F(1)),len(raw)-i))
        B=Bindings(raw,src)
        for second in [False,True]:
            rs=[concatfactor(A,k)]+([prefixfactor(A,k,1,2)]if second else [])
            for fix in [{},{0:(raw[:1],True),2:(raw[:1],False)},{1:(raw[2:4],False)},{2:(b'\xff',True)}]:
                v,values=brute_concat(raw,src,fix,second)
                for schedule,representation in product(['lag','serial'],['implicit','explicit']):
                    C=FactorCompiler(B,rs,fix,schedule,representation);assert C.build()
                    assert C.mass()==v,(raw,second,fix,schedule,C.mass(),v)
                    ncheck+=1
                    for j in range(3):
                        for p in [b'',raw[:1],b'\xff']:
                            compare_laws(C,values,j,p);ncheck+=1
        if a<2:
            rs=[concatfactor(A,k),prefixfactor(A,k,1,2)]
            C=FactorCompiler(B,rs);assert not C.build(max_states=0)
            v,values=brute_concat(raw,src,{},True);assert C.mass()==v;ncheck+=1
            compare_laws(C,values,1,b'');ncheck+=1
    # Distinct accepting relation paths for same tuple are deliberately
    # latent alternatives, not set membership. Two paths mass1 and2.
    raw=b'aa';E={97:[(0,0,F(1),())]}
    s=Source(Weighted(E,1,[]),(F(1),),(F(1),),2);B=Bindings(raw,[s])
    r=Relation((0,),{0:1},{1:1,2:1},{0:[(1,(97,),1,()),(2,(97,),2,())]})
    C=FactorCompiler(B,[r]);C.build();assert C.mass()==(F(6),);ncheck+=1
    # Large difference in actual asynchronous lag cost, same exact law.
    raw=bytes(R.randrange(4)for _ in range(22));A=sorted(set(raw));src=[]
    for i in range(3):
        E={x:[(s,(s+x)%2,F(1),(x%2,))for s in range(2)]for x in A}
        src.append(Source(Weighted(E,2,[0]),(F(1),F(0)),(F(1),F(1)),len(raw)))
    B=Bindings(raw,src);out={}
    rs=[concatfactor(A,1),prefixfactor(A,1,1,2)]
    for sch,representation in product(['lag','serial'],['implicit','explicit']):
        C=FactorCompiler(B,rs,schedule=sch,representation=representation);st=time.perf_counter();C.build();v=C.mass();sec=time.perf_counter()-st
        if not out:ref=v
        else:assert v==ref
        out[sch+'_'+representation]={'seconds':sec,'stats':C.stats,'mass':str(v[0])}
    return {'exact_comparisons':ncheck,'schedule_control':out}
def factorbench():
    import random,time
    from pretrain_architecture_allspan_snapshot_20261231 import Weighted
    R=random.Random(20261231)
    raw=bytes(R.randrange(16)for _ in range(128));A=sorted(set(raw));src=[]
    for i in range(3):
        E={x:[(s,R.randrange(2),F(1<<R.randrange(2)),(R.randrange(2),))for s in range(2)]for x in A}
        src.append(Source(Weighted(E,2,[0]),(F(1),F(0)),(F(1),F(1)),len(raw)-i*7))
    st=time.perf_counter();B=Bindings(raw,src);C=FactorCompiler(B,[concatfactor(A,1)]);C.build();v=C.mass();t=time.perf_counter()-st
    st=time.perf_counter();P=[C.output(j,r)for j,r in [(2,b''),(0,raw[:2]),(1,raw[10:13])]];qt=time.perf_counter()-st
    st=time.perf_counter();q,vals=brute_concat(raw,src,{},False);dt=time.perf_counter()-st
    assert q==v
    st=time.perf_counter()
    for j,r in [(2,b''),(0,raw[:2]),(1,raw[10:13])]:compare_laws(C,vals,j,r)
    # This includes compiled law recomputes for check, so direct scan
    # upper timing only; no comparative query speed claim.
    dqt=time.perf_counter()-st
    return {'archive':len(raw),'distinct_literals':sum(B.paths[1:]),'actual_admissible_splits':len(vals),'compile_seconds':t,'query_seconds':qt,'strong_direct_split_seconds':dt,'joint_check_seconds':dqt,'stats':C.stats,'num_bits':v[0].numerator.bit_length()}
if __name__=='__main__':
    import json
    print(json.dumps({'tests':factortest(),'bench':factorbench()},sort_keys=True))
