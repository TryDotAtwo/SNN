"""Unsupervised causal lexical-edge proposals from full raw bytes. Dependency only for automatic delimiter discovery."""
from collections import Counter,deque
from math import comb
import heapq
def closed(raw, mask):
    D=frozenset(mask);lo=0
    for t,b in enumerate(raw):
        if b in D:
            if t>lo: yield t+1,raw[lo:t]
            lo=t+1
def sa_lcp(a):
    n=len(a)
    sa=sorted(range(n),key=a.__getitem__)
    r=[0]*n
    for j in range(1,n):r[sa[j]]=r[sa[j-1]]+(a[sa[j]]!=a[sa[j-1]])
    k=1
    while n and r[sa[-1]]<n-1:
        key=lambda i:(r[i],r[i+k] if i+k<n else -1)
        sa.sort(key=key);rr=[0]*n
        for j in range(1,n):rr[sa[j]]=rr[sa[j-1]]+(key(sa[j])!=key(sa[j-1]))
        r=rr;k*=2
    lcp=[0]*n;h=0
    for i in range(n):
        j=r[i]
        if j==0:h=0;continue
        p=sa[j-1]
        while p+h<n and i+h<n and a[p+h]==a[i+h]:h+=1
        lcp[j]=h;h=max(0,h-1)
    return sa,lcp
def ranges(lcp):
    stack=[(0,0)];n=len(lcp)
    for i in range(1,n+1):
        h=lcp[i] if i<n else 0;start=i-1
        while stack[-1][0]>h:
            d,l=stack.pop();yield d,l,i;start=l
        if stack[-1][0]<h:stack.append((h,start))
def lengths(count):
    h=[(n,i,i) for i,n in enumerate(count)]
    heapq.heapify(h);children={};z=len(h)
    if not h:return []
    while len(h)>1:
        n,_,a=heapq.heappop(h);m,_,b=heapq.heappop(h);children[z]=(a,b)
        heapq.heappush(h,(n+m,z,z));z+=1
    q=[(h[0][2],0)];l=[0]*len(count)
    while q:
        i,d=q.pop()
        if i<len(l):l[i]=d
        else:q.extend((x,d+1) for x in children[i])
    return l
def var(n):
    if n<0:raise ValueError('negative')
    out=bytearray()
    while n>=128:out.append((n&127)|128);n>>=7
    out.append(n);return bytes(out)
def pattern_wire(p,tied):
    return var(2*len(p)+bool(tied))+b''.join(var(len(x))+x for x in p)
def pack(model):
    mask=model['mask'];p=model['patterns']
    return b'RE1'+var(len(mask))+bytes(mask)+var(len(p))+b''.join(pattern_wire(tuple(bytes.fromhex(x) for x in v),tie) for v,tie in p)
def induce(docs,mask=None,budget=None,scan_cap=None,only_positive=True):
    docs=list(docs)
    if mask is None:
        from raw_orbit_pointer import selectmask
        try:mask=selectmask(docs)
        except ValueError:mask=() # no nontrivial observed byte class
    mask=tuple(sorted(set(mask)));v={};words=[];cnt=[];seq=[]
    for n,doc in enumerate(docs):
        for _,w in closed(doc,mask):
            if w not in v:v[w]=len(v);words.append(w);cnt.append(0)
            k=v[w];cnt[k]+=1;seq.append(k)
        seq.append(-1-n)
    ls=lengths(cnt);pref=[0]
    for x in seq:pref.append(pref[-1]+(ls[x] if x>=0 else 0))
    sa,lcp=sa_lcp(seq);N=sum(cnt);cands=[];work=nodes=0;complete=True;qualified=0
    for d,l,r in ranges(lcp):
        nodes+=1
        if scan_cap is not None and work+r-l>scan_cap:complete=False;break
        work+=r-l
        starts=[i for i in sa[l:r] if i and seq[i-1]>=0 and i+d<len(seq) and seq[i+d]>=0]
        if len(starts)<2:continue
        left={seq[i-1] for i in starts};right={seq[i+d] for i in starts}
        if len(left)<2 or len(right)<2:continue
        qualified+=1;starts.sort();s=starts[0];tied=all(seq[i-1]==seq[i+d] for i in starts)
        K=0;e=-1
        for i in starts:
            if i>=e:e=i+d;K+=1
        cost=pref[s+d]-pref[s];nprime=N-K*(d-1)
        # Conditional one-pattern substitution code; 1 bit marks alternative plus one bit for tied field in structural model (not needed in source code).
        net=(K-1)*cost-8*(len(var(d))+len(var(K)))-(comb(nprime,K)-1).bit_length()-1
        if only_positive and net<=0:continue
        p=tuple(words[x] for x in seq[s:s+d])
        cands.append((net,s,p,tied,len(starts),K))
    cands.sort(key=lambda z:(-z[0],z[1],len(z[2])))
    m={'mask':list(mask),'patterns':[]};h0=len(pack(m))-len(var(0));payload=0;stats=[]
    for gain,_,p,tie,f,k in cands:
        n=len(m['patterns'])+1;px=len(pattern_wire(p,tie))
        if budget is not None and h0+len(var(n))+payload+px>budget:continue
        payload+=px;m['patterns'].append(([x.hex() for x in p],int(tie)));stats.append([gain,f,k])
    if budget is not None and len(pack(m))>budget:raise ValueError('budget smaller than empty checkpoint; use no model')
    return m,dict(tokens=N,vocab=len(v),lcp_nodes_visited=nodes,occ_scans=work,complete=complete,qualifying=qualified,positive_or_allowed=len(cands),checkpoint_bytes=len(pack(m)),individual_stats=stats)
class Extractor:
    """Prefix-only streaming: push(byte) returns [(end_offset,left_bytes,frozen_id,right_bytes)]."""
    def __init__(self,m):
        self.d=set(m['mask']);self.trie={};maxd=0
        for label,(p,tied) in enumerate(m['patterns']):
            node=self.trie;maxd=max(maxd,len(p))
            for w in reversed(p):node=node.setdefault(bytes.fromhex(w),{})
            node[None]=(label,tied)
        self.hist=deque(maxlen=maxd+1);self.buf=bytearray();self.t=0
    def push(self,b):
        self.t+=1
        if b not in self.d:self.buf.append(b);return []
        if not self.buf:return []
        v=bytes(self.buf);self.buf.clear();out=[];node=self.trie
        # At the beginning of each pass w is the possible LEFT endpoint of an already matched anchor.
        for w in reversed(self.hist):
            hit=node.get(None)
            if hit is not None and (not hit[1] or w==v):out.append((self.t,w,hit[0],v))
            node=node.get(w)
            if node is None:break
        self.hist.append(v);return out
def edges(m,doc):
    e=Extractor(m)
    for b in doc:yield from e.push(b)

def unpack(buf):
    b=memoryview(buf);i=3
    if bytes(b[:3])!=b'RE1':raise ValueError('bad signature')
    def get():
        nonlocal i
        v=0;s=0
        while i<len(b):
            x=b[i];i+=1;v|=(x&127)<<s
            if x<128:return v
            s+=7
        raise ValueError('truncated varint')
    def take(k):
        nonlocal i
        if i+k>len(b):raise ValueError('truncated literal')
        v=bytes(b[i:i+k]);i+=k;return v
    mask=list(take(get()));p=[]
    for _ in range(get()):
        q=get();d=q//2
        if not d:raise ValueError('empty anchor')
        p.append(([take(get()).hex() for _ in range(d)],q%2))
    m={'mask':mask,'patterns':p}
    if i!=len(b) or mask!=sorted(set(mask)) or pack(m)!=bytes(b):raise ValueError('noncanonical wire')
    return m
