"""Positive scalar DAG, exact finite tied-weight revaluation and
reverse adjoints. Mark primitive weights before row normalization."""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import defaultdict
from heapq import heappush,heappop
from time import perf_counter
import pretrain_native_recursive_program_20261231 as R

class Limit(RuntimeError):pass
def width(x):return abs(x.numerator).bit_length()+x.denominator.bit_length()

@dataclass(frozen=True)
class Valuation:
    circuit:object
    data:tuple
    def __len__(self):return len(self.data)
    def __getitem__(self,i):return self.data[i]

class Circuit:
    def __init__(self,max_nodes=None):
        if max_nodes is not None and (type(max_nodes)is not int or max_nodes<2):raise ValueError('circuit node cap')
        self.max_nodes=max_nodes;self.nodes=[];self.parents=[];self.index={};self.vars={};self.hits=0;self.zero=self.const(F(0));self.one=self.const(F(1))
    def intern(self,k):
        if k in self.index:self.hits+=1;return self.index[k]
        if self.max_nodes is not None and len(self.nodes)>=self.max_nodes:raise Limit('positive circuit node cap')
        i=len(self.nodes);self.nodes.append(k);self.parents.append([]);self.index[k]=i
        if k[0] in ('+','*'):
            a,b=k[1:];self.parents[a].append(i)
            if a!=b:self.parents[b].append(i)
        return i
    def const(self,x):
        x=R.frac(x)
        if x<0:raise ValueError('nonnegative circuit constant')
        return self.intern(('c',x))
    def var(self,k):
        if k not in self.vars:self.vars[k]=self.intern(('v',k))
        return self.vars[k]
    def add(self,a,b):
        if a==self.zero:return b
        if b==self.zero:return a
        x,y=self.nodes[a],self.nodes[b]
        if x[0]==y[0]=='c':return self.const(x[1]+y[1])
        return self.intern(('+',min(a,b),max(a,b)))
    def mul(self,a,b):
        if a==self.zero or b==self.zero:return self.zero
        if a==self.one:return b
        if b==self.one:return a
        x,y=self.nodes[a],self.nodes[b]
        if x[0]==y[0]=='c':return self.const(x[1]*y[1])
        return self.intern(('*',min(a,b),max(a,b)))
    def sum(self,V):
        z=self.zero
        for x in V:z=self.add(z,x)
        return z
    def validate(self,weights):
        if set(weights)!=set(self.vars):raise ValueError('primitive union weight domain')
        V={k:R.frac(x) for k,x in weights.items()}
        if any(x<0 for x in V.values()):raise ValueError('nonnegative primitive weights')
        return V
    def values(self,weights):
        t=perf_counter();W=self.validate(weights);V=[];ops=0
        for k in self.nodes:
            a=k[0]
            if a=='c':z=k[1]
            elif a=='v':z=W[k[1]]
            elif a=='+':z=V[k[1]]+V[k[2]];ops+=1
            else:z=V[k[1]]*V[k[2]];ops+=1
            V.append(z)
        return Valuation(self,tuple(V)),dict(scalar_ops=ops,value_payload_bits=sum(map(width,V)),seconds=perf_counter()-t)
    def edit(self,base,weights,max_changed_records=None):
        """Exact sparse parent-cone replay; candidate support union kept
        even with zero baseline coefficient. Equal-value reconvergence
        halts propagation. No division by old weights."""
        t=perf_counter();W=self.validate(weights)
        if not isinstance(base,Valuation) or base.circuit is not self or len(base)!=len(self.nodes):raise ValueError('base circuit value identity')
        if max_changed_records is not None and (type(max_changed_records)is not int or max_changed_records<0):raise ValueError('overlay cap')
        O={};Q=[];pending=set();tests=0;ops=0;equal=0;edges=0
        def get(i):return O.get(i,base[i])
        def changed(i,v):
            nonlocal edges
            if max_changed_records is not None and len(O)>=max_changed_records:raise Limit('edit overlay cap')
            O[i]=v
            for j in self.parents[i]:
                edges+=1
                if j not in pending:pending.add(j);heappush(Q,j)
        for k,i in self.vars.items():
            if W[k]!=base[i]:changed(i,W[k])
        while Q:
            i=heappop(Q);pending.remove(i);a,b,c=self.nodes[i];tests+=1;ops+=1
            v=get(b)+get(c) if a=='+' else get(b)*get(c)
            if v!=base[i]:changed(i,v)
            else:equal+=1
        return O,dict(changed_records=len(O),recomputed_nodes=tests,scalar_ops=ops,reconvergence=equal,parent_edges=edges,
            overlay_payload_bits=sum(max(1,i.bit_length())+width(v) for i,v in O.items()),seconds=perf_counter()-t)
    def reverse(self,values,seeds):
        """Adjoint of finite arithmetic DAG. Positive seeds mark
        successful path occurrences; arbitrary signed seeds algebraic.
        Multiplication derivative exact without division/zero issue."""
        t=perf_counter();A=defaultdict(F);ops=0;touched=0
        for i,a in seeds.items():
            if not 0<=i<len(self.nodes):raise ValueError('adjoint output')
            A[i]+=R.frac(a)
        for i in range(len(self.nodes)-1,-1,-1):
            x=A.get(i)
            if not x:continue
            touched+=1;k=self.nodes[i];a=k[0]
            if a=='+':A[k[1]]+=x;A[k[2]]+=x;ops+=2
            elif a=='*':A[k[1]]+=x*values(k[2]);A[k[2]]+=x*values(k[1]);ops+=4
        out={k:A[i] for k,i in self.vars.items() if A.get(i)}
        return out,dict(touched=touched,scalar_ops=ops,adjoint_payload_bits=sum(max(1,i.bit_length())+width(v) for i,v in A.items()),seconds=perf_counter()-t)
    def restrict(self,roots):
        """Exact ancestor circuit of declared outputs, no numerical
        baseline-zero pruning. Unused successful-law primitive marks
        are globally zero across the declared topology."""
        t=perf_counter();live=set();todo=list(roots)
        while todo:
            i=todo.pop()
            if i in live:continue
            live.add(i);k=self.nodes[i]
            if k[0] in ('+','*'):todo.extend(k[1:])
        N=Circuit();at={}
        for i in sorted(live):
            k=self.nodes[i];a=k[0]
            if a=='c':j=N.const(k[1])
            elif a=='v':j=N.var(k[1])
            elif a=='+':j=N.add(at[k[1]],at[k[2]])
            else:j=N.mul(at[k[1]],at[k[2]])
            at[i]=j
        return N,tuple(at[i] for i in roots),dict(original_nodes=len(self.nodes),ancestor_nodes=len(live),retained_nodes=len(N.nodes),seconds=perf_counter()-t)
    def report(self):
        # Recipe/source topology numeric/index payload proxy, separately
        # actual coefficient values and adjoints, not Python RSS.
        p=sum(width(k[1]) if k[0]=='c' else sum(max(1,j.bit_length()) for j in k[1]) if k[0]=='v' else sum(max(1,j.bit_length()) for j in k[1:]) for k in self.nodes)
        edges=sum(len(v) for v in self.parents);idx=sum(max(1,i.bit_length()) for v in self.parents for i in v)
        return dict(nodes=len(self.nodes),variables=len(self.vars),constants=sum(k[0]=='c' for k in self.nodes),add_nodes=sum(k[0]=='+' for k in self.nodes),
          mul_nodes=sum(k[0]=='*' for k in self.nodes),hash_cons_hits=self.hits,parent_edges=edges,opcode_operand_numeric_bits_proxy=p,
          parent_index_bits_proxy=idx)
