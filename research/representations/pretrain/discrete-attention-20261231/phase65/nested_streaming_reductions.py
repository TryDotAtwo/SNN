"""Exact operation-dependent streaming summaries for a finite integer DSL.
No generator/data import. Domain/Program supplied by the independent raw
learner. Only semantic worker logical payload is counted, not Python
objects, input/parser/base history, arbitrary-integer limbs or wall time.
Unknown primitives use the reference full operand-list fallback.
"""
from fractions import Fraction as F
from math import gcd,lcm,floor,ceil
from dataclasses import dataclass

def signed_bits(x):
    return 1+abs(x).bit_length()

class Summary:
    """State spec selected from actual primitive semantics, independent of
    operator spelling, list length, nesting, training data and label map.
    Push receives actual integer value in the declared contiguous domain.
    """
    def __init__(self,D,k):
        self.D=D;self.k=k;self.name=D.names[k];self.C=D.C;self.lo=D.lo;self.hi=D.hi
        self.width=(self.C-1).bit_length()
        self.cap=max(1,abs(self.lo),abs(self.hi))
        n=self.name
        if n in ('minimum','maximum','first','last'):self.mode='atom'
        elif n in ('sum_mod','product_mod','xor_mod','difference_left_mod','count_mod','gcd_mod','lcm_mod'):self.mode=n
        elif n=='difference_right_mod':self.mode='alternating_mod'
        elif n=='distinct_count_mod':self.mode='bitset'
        elif n=='sum_clip':self.mode='sum'
        elif n=='product_clip':self.mode='saturated_product'
        elif n in ('range_mod','range_clip'):self.mode='range'
        elif n in ('mean_floor','mean_ceil','mean_nearest_even'):self.mode='sum_count'
        elif n in ('order_lower','order_upper','midpoint_floor','midpoint_ceil','midpoint_nearest_even','mode_smallest','mode_largest'):self.mode='histogram'
        elif n.startswith('constant:'):self.mode='constant'
        else:self.mode='reference'
    def frame(self):return Frame(self)
    def first(self,v):
        m=self.mode;r=v-self.lo
        if m=='atom':return v
        if m in ('sum_mod','product_mod','xor_mod','difference_left_mod','gcd_mod','lcm_mod'):return r
        if m=='count_mod':return 1%self.C
        if m=='alternating_mod':return (r,1)
        if m=='bitset':return 1<<r
        if m=='sum':return v
        if m=='saturated_product':return ((v>0)-(v<0),min(self.cap,abs(v)))
        if m=='range':return (v,v)
        if m=='sum_count':return (v,1)
        if m=='histogram':
            H=[0]*self.C;H[r]=1;return H
        if m=='constant':return None
        return [v]
    def more(self,x,v):
        n=self.name;m=self.mode;r=v-self.lo
        if m=='atom':
            if n=='minimum':return min(x,v)
            if n=='maximum':return max(x,v)
            return x if n=='first' else v
        if m=='sum_mod':return (x+r)%self.C
        if m=='product_mod':return (x*r)%self.C
        if m=='xor_mod':return x^r # do NOT reduce xor state modulo C
        if m=='difference_left_mod':return (x-r)%self.C
        if m=='count_mod':return (x+1)%self.C
        if m=='gcd_mod':return gcd(x,r)
        if m=='lcm_mod':return lcm(x,r) # finite-domain lcm, not an invalid modular update
        if m=='alternating_mod':
            y,odd=x;return ((y-r if odd else y+r)%self.C,1-odd)
        if m=='bitset':return x|(1<<r)
        if m=='sum':return x+v # clipping before possible cancellation is unsound
        if m=='saturated_product':
            s,a=x
            if not s or not v:return (0,0)
            return (s*((v>0)-(v<0)),min(self.cap,a*abs(v)))
        if m=='range':return (min(x[0],v),max(x[1],v))
        if m=='sum_count':return (x[0]+v,x[1]+1)
        if m=='histogram':x[r]+=1;return x
        if m=='constant':return None
        x.append(v);return x
    def finish(self,x):
        D=self.D;n=self.name;m=self.mode
        if m=='atom':return D.sid[x]
        if m in ('sum_mod','product_mod','xor_mod','difference_left_mod','count_mod','gcd_mod','lcm_mod'):return D.sid[self.lo+x%self.C]
        if m=='alternating_mod':return D.sid[self.lo+x[0]]
        if m=='bitset':return D.sid[self.lo+x.bit_count()%self.C]
        if m=='sum':return D.sid[D.clip(x)]
        if m=='saturated_product':return D.sid[D.clip(x[0]*x[1])]
        if m=='range':
            y=x[1]-x[0]
            return D.sid[self.lo+y%self.C if n=='range_mod' else D.clip(y)]
        if m=='sum_count':
            y=F(x[0],x[1]);q=floor(y)if n=='mean_floor' else ceil(y)if n=='mean_ceil' else round(y)
            return D.sid[D.clip(q)]
        if m=='histogram':
            if n.startswith('mode_'):
                peak=max(x);i=x.index(peak)if n=='mode_smallest' else self.C-1-x[::-1].index(peak)
                return D.sid[self.lo+i]
            total=sum(x)
            def kth(k):
                for i,c in enumerate(x):
                    if k<c:return self.lo+i
                    k-=c
                raise ArithmeticError('histogram rank')
            a=kth((total-1)//2);b=kth(total//2)
            if n=='order_lower':v=a
            elif n=='order_upper':v=b
            else:
                y=F(a+b,2);v=floor(y)if n=='midpoint_floor' else ceil(y)if n=='midpoint_ceil' else round(y)
            return D.sid[v]
        if m=='constant':return D.sid[int(n.split(':',1)[1])]
        return D.reduce(self.k,x)
    def logical_bits(self,x,seen):
        """Sufficient-statistic value bits, plus explicit nonempty flag.
        Variable integer field delimiters/capacity/host overhead are NOT
        included. Fixed-domain rank bit width may be zero for one atom.
        """
        if not seen:return 1
        m=self.mode;w=self.width
        if m in ('atom','sum_mod','product_mod','xor_mod','difference_left_mod','count_mod','gcd_mod'):return 1+w
        if m=='lcm_mod':return 1+max(1,x.bit_length())
        if m=='alternating_mod':return 2+w
        if m=='bitset':return 1+self.C
        if m=='sum':return 1+signed_bits(x)
        if m=='saturated_product':return 1+2+self.cap.bit_length()
        if m=='range':return 1+2*w
        if m=='sum_count':return 1+signed_bits(x[0])+max(1,x[1].bit_length())
        if m=='histogram':return 1+sum(max(1,v.bit_length())for v in x)
        if m=='constant':return 1
        return 1+len(x)*w+max(1,len(x).bit_length())

@dataclass
class Frame:
    spec:Summary
    value:object=None
    seen:bool=False
    def push(self,v):
        if v not in self.spec.D.sid:raise ValueError('operand outside declared domain')
        self.value=self.spec.more(self.value,v)if self.seen else self.spec.first(v)
        self.seen=True
    def finish(self):
        if not self.seen:raise ValueError('nonempty list')
        return self.spec.finish(self.value)
    def bits(self):return self.spec.logical_bits(self.value,self.seen)

class StreamingProgram:
    """Proper exact semantic worker over nested open(op), atom(raw), close.
    No list arity/depth cap in semantics. No parser/tokenizer is assumed.
    Caller supplies causally recognized structural events; unknown op/token
    must use its ordinary model reserve, not a guessed native semantic law.
    A reference evaluator adapter below accepts already-parsed trees.
    """
    def __init__(self,program,domain_cls,*,measure=True):
        self.P=program;self.D=domain_cls(program.atoms);self.oid={s:i for i,s in enumerate(program.operators)}
        self.sid={s:i for i,s in enumerate(program.atoms)}
        self.specs=tuple(Summary(self.D,k)for k in program.choice)
        if len(self.oid)!=len(self.specs):raise ValueError('operator map')
        self.stack=[];self.result=None;self.measure=measure
        self.peak_bits=0;self.peak_depth=0;self.frames=0;self.updates=0;self.fallback_frames=0
        self.op_bits=(len(self.specs)-1).bit_length()if self.specs else 0
    def stats(self):
        if self.measure:self.peak_bits=max(self.peak_bits,sum(f.bits()+self.op_bits for f in self.stack))
        self.peak_depth=max(self.peak_depth,len(self.stack))
    def open(self,op):
        f=self.specs[self.oid[op]].frame();self.stack.append(f);self.frames+=1
        self.fallback_frames+=f.spec.mode=='reference';self.stats()
    def value(self,j):
        if not 0<=j<self.D.C:raise ValueError('result atom')
        if self.stack:self.stack[-1].push(self.D.values[j]);self.updates+=1
        else:
            if self.result is not None:raise ValueError('multiple root expressions')
            self.result=j
        self.stats()
    def atom(self,raw):self.value(self.sid[raw])
    def close(self):
        if not self.stack:raise ValueError('unmatched close')
        j=self.stack[-1].finish();self.stack.pop();self.value(j)
    def finish(self):
        if self.stack or self.result is None:raise ValueError('incomplete expression')
        return self.result
    def inventory(self):
        return dict(peak_semantic_value_bits=self.peak_bits,peak_frames=self.peak_depth,frames=self.frames,summary_updates=self.updates,
                    fallback_frames=self.fallback_frames,scope='logical summary fields + op selector + seen flags; excludes stack/control metadata, parser, old raw/base, interpreter, host objects/limbs')
    def evaluate(self,tree):
        # Iterative adapter, does NOT turn an existing materialized input
        # tree into a whole-runtime low-memory source. Native streaming can
        # call open/atom/close directly instead.
        work=[(False,tree)]
        while work:
            done,z=work.pop()
            if done:self.close();continue
            if isinstance(z,bytes):self.atom(z);continue
            op,ch=z;self.open(op);work.append((True,None));work.extend((False,q)for q in reversed(ch))
        return self.finish()

def control():
    # New implementation requires one broad independent source-only
    # semantic parity control, not any benchmark/body reread.
    from nested_reduction_program import Domain,Program,DAG
    from itertools import product
    from random import Random
    r=Random(1729);checks=0
    for lo,hi in ((0,0),(-2,-2),(-3,3),(2,5),(0,9)):
        atoms=tuple(sorted(str(x).encode()for x in range(lo,hi+1)));D=Domain(atoms)
        # D.values order may be lexical, Summary uses integer rank and sid
        # for exact reference semantics.
        V=list(range(lo,hi+1));L=[tuple(x)for n in (1,2)for x in product(V,repeat=n)]
        L.extend(tuple(r.choice(V)for _ in range(n))for n in (3,4,9,10,31,100))
        for k in range(len(D.names)):
            sp=Summary(D,k)
            for x in L:
                f=sp.frame()
                for v in x:f.push(v)
                assert f.finish()==D.reduce(k,x),(D.names[k],x,f.finish(),D.reduce(k,x))
                checks+=1
        ops=tuple(str(i).encode()+b'!'for i in range(len(D.names)));ops=tuple(sorted(ops));P=Program(atoms,ops,tuple(range(len(ops))))
        def tree(depth):
            if not depth or r.randrange(3)==0:return r.choice(atoms)
            return (r.choice(ops),tuple(tree(depth-1)for _ in range(r.randrange(1,5))))
        T=[tree(4)for _ in range(5)]
        A=DAG(T,atoms,ops);Y=A.outputs(A.all(P.choice))
        for t,y in zip(T,Y):
            S=StreamingProgram(P,Domain);assert S.evaluate(t)==y;checks+=1
    print(dict(status='PASS',source_only_exact_checks=checks,scope='arbitrary declared DSL domains/arity/nested worker, no corpus'))

if __name__=='__main__':control()

