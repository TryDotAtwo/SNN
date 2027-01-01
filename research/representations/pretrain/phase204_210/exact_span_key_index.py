"""Exact compact substring identity for one fixed actual set of raw fields.

No source loader. Intended execution representation for typed equality-only
keys in actual event/semantic replay, never a new learned CP code. All
literal constants in that same type must use the SAME codec, and returned
raw values must be decoded. Arbitrary unknown transforms stay direct or
encode their actual completed value. No probabilistic hash equality.
"""
from array import array
from causal_native_package import u,Reader as Code
from joint_latent_parse import Refused

def geometry(fields):
    if any(type(w)is not bytes for w in fields):raise ValueError('actual immutable raw fields')
    n=sum(map(len,fields));m=max(map(len,fields),default=0);q=[];h=1
    while h<=m:q.append(sum(max(0,len(w)-h+1)for w in fields));h*=2
    # Logical named numeric cells, one array value per valid start;
    # at most one actual pair-intern record (3 cells) per position
    # during level construction. Hard AS / dict allocation separate.
    ret=sum(q)+len(q)*len(fields);temp=3*max(q[1:],default=0)
    return dict(raw_bytes=n,levels=len(q),rank_items=sum(q),
                retained_cells=ret,construction_extra_cells=temp,
                preparation_named_work=sum(q),rank_width=4 if n<1<<32 else 8)

class Direct:
    """Exact semantic fallback selected once per carrier/source."""
    def __init__(self,fields,L):
        self.fields=tuple(fields);self.L=L;self.closed=False
        if any(type(w)is not bytes for w in self.fields):raise ValueError('actual raw fields')
    def _span(self,f,i,j):
        if self.closed or type(f)is not int or not 0<=f<len(self.fields)or type(i)is not int or type(j)is not int or not 0<=i<=j<=len(self.fields[f]):
            raise ValueError('actual completed raw span')
        return self.fields[f]
    def span(self,f,i,j):
        w=self._span(f,i,j);self.L.charge(j-i+1);return b'\1'+w[i:j]
    def value(self,w):
        if self.closed or type(w)is not bytes:raise ValueError('actual completed raw value')
        self.L.charge(len(w)+1);return b'\1'+w
    def decode(self,k):
        if self.closed or type(k)is not bytes or k[:1]!=b'\1':raise ValueError('actual direct raw token')
        self.L.charge(len(k));return k[1:]
    def close(self):self.closed=True;self.fields=()
    def __enter__(self):return self
    def __exit__(self,*a):self.close()

class Rank(Direct):
    """First/last power-of-two blocks cover every substring.

    Shared ranks at each block length are interned by exact ordered
    child-rank pairs across all fields; no cross-boundary substrings.
    For length l>0 and h=2^floor(log2(l)), equality of (l,R_h[start],
    R_h[end-h]) iff exact byte equality. Rank IDs are internal, not
    portable checkpoint symbols. Source/field identity retained.
    """
    def __init__(self,fields,L):
        super().__init__(fields,L);G=geometry(self.fields);self.levels=[];self.owned=0
        self.code='I'if G['rank_width']==4 else'Q'
        if array(self.code).itemsize!=G['rank_width']:raise Refused('actual native unsigned rank ABI')
        if G['raw_bytes']>=1<<64:raise Refused('actual rank integer width')
        self.info=G
        try:
            L.take(G['retained_cells']);self.owned=G['retained_cells']
            if G['levels']:
                Z=[]
                for w in self.fields:
                    L.charge(len(w));Z.append(array(self.code,(b for b in w)))
                self.levels.append(tuple(Z));h=1
                for k in range(1,G['levels']):
                    old=self.levels[-1];extent=sum(max(0,len(v)-h)for v in old);hold=3*extent
                    L.take(hold)
                    try:
                        D={};out=[]
                        for v in old:
                            n=max(0,len(v)-h);L.charge(n);R=array(self.code)
                            for i in range(n):
                                p=(v[i],v[i+h]);q=D.get(p)
                                if q is None:q=len(D);D[p]=q
                                R.append(q)
                            out.append(R)
                        self.levels.append(tuple(out))
                    finally:L.release(hold)
                    h*=2
        except BaseException:self.close();raise
    def span(self,f,i,j):
        self._span(f,i,j);n=j-i;self.L.charge(1)
        if not n:return b'\0'+u(0)
        k=n.bit_length()-1;h=1<<k;R=self.levels[k][f]
        return b'\0'+u(n)+u(R[i])+u(R[j-h])
    def value(self,w):
        """Actual constants / arbitrary pure completed transform values.
        Need equality with existing raw spans, including values that do
        not appear in source. Exact direct substring finder fallback.
        No raw-word side table required; absent values encode literally.
        """
        if self.closed or type(w)is not bytes:raise ValueError('actual raw value')
        if not w:return b'\0'+u(0)
        L=self.L
        for f,z in enumerate(self.fields):
            # Conservative comparison quote, actual Python find need
            # not perform all these visits. This is NOT CPU-cycle gain.
            L.charge(1+max(0,len(z)-len(w)+1)*len(w));i=z.find(w)
            if i>=0:return self.span(f,i,i+len(w))
        L.charge(len(w)+1);return b'\1'+w
    def decode(self,k):
        """Reconstruct actual raw bytes on demand, no global substring
        dictionary or unbounded learned word table."""
        if self.closed or type(k)is not bytes or not k:raise ValueError('actual opaque raw rank key')
        L=self.L
        if k[:1]==b'\1':L.charge(len(k));return k[1:]
        if k[:1]!=b'\0':raise ValueError('actual rank tag')
        R=Code(k);R.raw(1);n=R.uint()
        if not n:
            if R.i!=len(k):raise ValueError('actual empty span key')
            return b''
        a,b=R.uint(),R.uint();q=n.bit_length()-1;h=1<<q
        if R.i!=len(k)or q>=len(self.levels):raise ValueError('actual rank extent')
        for f,w in enumerate(self.fields):
            V=self.levels[q][f]
            for i in range(max(0,len(w)-n+1)):
                L.charge()
                if V[i]==a and V[i+n-h]==b:L.charge(n);return w[i:i+n]
        raise ValueError('actual rank key must be generated on this source')
    def close(self):
        if not self.closed:
            if self.owned:self.L.release(self.owned);self.owned=0
            self.levels.clear();super().close()

def choose(fields,L,*,span_calls,span_bytes,value_lengths=(),decode_lengths=(),live_spans=None,force_rank=False):
    """No arbitrary length threshold. Actual caller-known future span
    count/char visits, literal/transform inputs and projected outputs
    give named-work/resource comparison. Default exact direct unless
    rank route is admitted and has lower conservative named quote.
    Unknown future demand should use direct or explicit offered route.
    Codec cannot change mid-state without exact all-key migration.
    """
    W=tuple(fields);G=geometry(W)
    if any(type(x)is not int or x<0 for x in (span_calls,span_bytes))or type(force_rank)is not bool:raise ValueError('actual key demand extent')
    V=tuple(value_lengths);D=tuple(decode_lengths)
    if any(type(x)is not int or x<0 for x in V+D):raise ValueError('actual value/decode extent')
    direct=span_bytes+span_calls+sum(x+1 for x in V+D)
    # Rank literal lookup may scan all fields, including absent words.
    # Output inversion conservative all legal starts then actual copy.
    ranked=G['preparation_named_work']+span_calls+sum(sum(1+max(0,len(w)-x+1)*x for w in W)+x+1 for x in V)+sum(sum(max(0,len(w)-x+1)for w in W)+x for x in D)
    ok=G['retained_cells']+G['construction_extra_cells']<=L.cells-L.live and ranked<=L.work-L.used
    # Optional actual known simultaneous retained token geometry.
    # One rank token <= tag + three varints (length, two ranks).
    # Incomparable work/retained memory does not assert dominance.
    memory_ok=True;memory=None
    if live_spans is not None:
        count,chars=live_spans
        if any(type(x)is not int or x<0 for x in (count,chars)):raise ValueError('actual retained span extent')
        def width(x):return max(1,(max(0,x).bit_length()+6)//7)
        bound=count*(1+width(max(map(len,W),default=0))+2*width(max(255,G['raw_bytes'])))
        memory=(chars+count,G['rank_items']*G['rank_width']+bound)
        memory_ok=memory[1]<=memory[0]
    if ok and (force_rank or ranked<direct and memory_ok):
        try:return Rank(W,L),dict(**G,route='exact rank',direct_named_work=direct,rank_named_work=ranked,retained_span_payload_comparison=memory)
        except (Refused,MemoryError):pass
    return Direct(W,L),dict(**G,route='exact direct',direct_named_work=direct,rank_named_work=ranked)

