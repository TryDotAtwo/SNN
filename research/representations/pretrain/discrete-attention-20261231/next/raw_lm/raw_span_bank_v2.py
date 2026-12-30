"""Trainable raw-span binding transducer for raw_latent_v2.
No delimiter, operation target, address, or relation label is supplied to the learner.
Dependency: corrected raw_relations.Content and Banks (earliest exact representative).
The unpruned latent frontier can be exponential. This is a bounded reference only.
"""
from raw_relations import Content,Banks

class RawSpanBank:
    def __init__(self,history=3,hops=2):
        if type(history)!=int or history<2 or type(hops)!=int or hops<0:
            raise ValueError("history>=2 and hops>=0 are declared architecture budgets")
        self.H=history;self.D=hops
        self.spec={'name':'raw-span-bank','version':1,'history':history,'hops':hops}
        self.C=Content();self.B=Banks()
    def fresh(self):return type(self)(self.H,self.D)
    def initial(self):return (0,(),0,0)
    def _select(self, role, vals, v):
        # Binary tree over available ordered native operands. If an operand is
        # missing, normalize over reachable selections instead. No gold roles.
        if not vals:return []
        def rec(a,b,node,tags):
            if b-a==1:return [(vals[a],tags)]
            m=(a+b)//2
            return rec(a,m,2*node+1,tags+((role+str(node),v,0),))+rec(m,b,2*node+2,tags+((role+str(node),v,1),))
        return rec(0,len(vals),0,())
    def transitions(self,state,x,ctx):
        r,h,start,t=state; C=self.C
        if t==len(C.raw):C.push(x)
        elif t>len(C.raw) or C.raw[t]!=x:raise ValueError("fresh kernel per document required")
        v=(x,ctx[0],ctx[1]); n=t+1; cut='boundary'
        edges=[((r,h,start,n),((cut,v,0),))]
        yes=((cut,v,1),)
        if start==t:
            edges.append(((r,h,n,n),yes));return edges
        key=C.key(start,t); old=h; hist=((key,)+old)[:self.H]
        held=(r,hist,n,n)
        if len(old)<2:
            edges.append((held,yes));return edges
        # Before commit the current captured span becomes value; choose two
        # distinct register POSITIONS (their run-time contents may coincide).
        fv=(x,ctx[0],ctx[1],int(key in old))
        edges.append((held,yes+(('write',fv,0),)))
        for i,it in self._select('write-source',list(range(len(old))),fv):
            for j,jt in self._select('write-relation',[u for u in range(len(old)) if u!=i],fv):
                nr=self.B.edit(r,old[j],old[i],key)
                edges.append(((nr,hist,n,n),yes+(('write',fv,1),)+it+jt))
        return edges
    def emissions(self,state,ctx):
        r,h,start,t=state;C=self.C;B=self.B
        if not h:return [(None,())]
        v=(ctx[0],ctx[1],int(start==t))
        out=[(None,(('read',v,0),))]
        def cont(src,d,tags):
            # A span POINTS to its canonical earlier content; raw prefix
            # alignment only uses [start,t), before current x becomes visible.
            if C.reps[src][1]>t:raise ValueError("future span")
            byte=C.continuation(src,start,t)
            if d==self.D or not r:
                out.append((byte,tags));return
            more='follow'+str(d)
            out.append((byte,tags+((more,v,0),)))
            for rel,rt in self._select('read-rel'+str(d)+'.',h,v):
                nxt=B.get(r,rel,src); tt=tags+((more,v,1),)+rt
                if nxt is None:out.append((None,tt))
                else:cont(nxt,d+1,tt)
        for src,st in self._select('read-source',h,v):
            cont(src,0,(('read',v,1),)+st)
        return out
