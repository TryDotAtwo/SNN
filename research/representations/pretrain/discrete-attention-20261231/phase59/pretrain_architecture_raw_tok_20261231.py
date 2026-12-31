"""Paid raw byte-pair proposal tokenizer; no whitespace/ontology.
Exact enumerative payload+dictionary/histogram price for every accepted
merge. Floating order only proposal ranking, no unsafe exclusion."""
from collections import Counter
from math import comb,lgamma,log
from pretrain_architecture_persistent_object_20261231 import put,get

class Tok:
    def __init__(self,merges=()):
        self.merges=tuple(tuple(p) for p in merges);self.words=[bytes([i]) for i in range(256)]
        for a,b in self.merges:
            assert 0<=a<len(self.words) and 0<=b<len(self.words);self.words.append(self.words[a]+self.words[b])
    def pack(self):return b'TOK1'+put(len(self.merges))+b''.join(put(a)+put(b) for a,b in self.merges)
    @classmethod
    def unpack(cls,cp):
        assert cp[:4]==b'TOK1';n,p=get(cp,4);a=[]
        for _ in range(n):x,p=get(cp,p);y,p=get(cp,p);a.append((x,y))
        t=cls(a);assert p==len(cp) and t.pack()==cp;return t
    def ids(self,w):
        a=list(w)
        for i,(x,y) in enumerate(self.merges):a=replace(a,x,y,256+i)
        return a
    def spans(self,w):
        p=0;out=[]
        for k in self.ids(w):
            q=p+len(self.words[k]);assert w[p:q]==self.words[k];out.append((p,q,k));p=q
        assert p==len(w);return tuple(out)

def replace(a,x,y,z):
    out=[];i=0
    while i<len(a):
        if i+1<len(a) and a[i]==x and a[i+1]==y:out.append(z);i+=2
        else:out.append(a[i]);i+=1
    return out
def pairs(D):
    count=Counter()
    for a in D:
        for x,y in zip(a,a[1:]):
            if x!=y:count[x,y]+=1
        i=0
        while i<len(a):
            j=i+1
            while j<len(a) and a[j]==a[i]:j+=1
            if j-i>=2:count[a[i],a[i]]+=(j-i)//2
            i=j
    return count
def multinomial(count,max_bits=None):
    z=1;m=0
    for n in count:
        z*=comb(m+n,n);m+=n
        if max_bits is not None and z.bit_length()>max_bits:raise OverflowError
    return z
def cost(tok,c,Z):
    # Original raw document byte lengths external/fixed; no merge crosses
    # doc boundary. Concatenated token stream decodes then splits raw.
    return len(tok.pack())+sum(len(put(v)) for v in c)+((Z-1).bit_length()+7)//8
def new_Z(Z,c,M,a,b,k):
    if a==b:num=comb(2*k,k)*comb(c[a],2*k)
    else:num=comb(c[a],k)*comb(c[b],k)
    den=comb(M,k);v,r=divmod(Z*num,den);assert r==0 and v>0;return v

def fit_tok(docs,max_trials=None,max_token_visits=None,max_bits=None,max_proposals=None):
    """First positive exact paid merge in cheap estimated best-first
    order; complete local no-improvement only if all pairs examined.
    Cap returns best already valid grammar, not global optimum."""
    D=[list(w) for w in docs];tok=Tok();V=256;c=[0]*V;visits=sum(map(len,D));trials=0;ranked=0
    for a in D:
        for x in a:c[x]+=1
    try:Z=multinomial(c,max_bits)
    except OverflowError:return dict(status='unresolved_cap',tokenizer=tok,reason='integer')
    init=cost(tok,c,Z);now=init
    while True:
        M=sum(c)
        if max_token_visits is not None and visits+M>max_token_visits:return dict(status='budgeted',tokenizer=tok,initial=init,wire_cost=now,token_visits=visits,trials=trials,ranked=ranked)
        count=pairs(D);visits+=M;opts=[]
        if max_proposals is not None and ranked+len(count)>max_proposals:return dict(status='budgeted',tokenizer=tok,initial=init,wire_cost=now,token_visits=visits,trials=trials,ranked=ranked)
        ranked+=len(count);hist=sum(len(put(x)) for x in c);g0=len(tok.pack());oldfee=g0+hist
        for (a,b),k in count.items():
            if a==b:hd=len(put(c[a]-2*k))-len(put(c[a]))
            else:hd=len(put(c[a]-k))+len(put(c[b]-k))-len(put(c[a]))-len(put(c[b]))
            fee=oldfee+len(put(len(tok.merges)+1))-len(put(len(tok.merges)))+len(put(a))+len(put(b))+hd+len(put(k))
            # Exact payload ratio computed only before acceptance.
            v=(lgamma(M-k+1)-lgamma(M+1)-lgamma(k+1))/log(2)
            if a==b:v+=(lgamma(c[a]+1)-lgamma(c[a]-2*k+1))/log(2)
            else:v+=(lgamma(c[a]+1)-lgamma(c[a]-k+1)+lgamma(c[b]+1)-lgamma(c[b]-k+1))/log(2)
            approx=v/8+fee-oldfee
            opts.append((approx,a,b,k))
        best=None
        for _,a,b,k in sorted(opts):
            if max_trials is not None and trials>=max_trials:return dict(status='budgeted',tokenizer=tok,initial=init,wire_cost=now,token_visits=visits,trials=trials)
            trials+=1;cc=list(c);cc[a]-=k;cc[b]-=k;cc.append(k);t=Tok(tok.merges+((a,b),))
            q=new_Z(Z,c,M,a,b,k)
            if max_bits is not None and q.bit_length()>max_bits:return dict(status='budgeted',tokenizer=tok,initial=init,wire_cost=now,token_visits=visits,trials=trials,ranked=ranked,reason='integer')
            p=cost(t,cc,q)
            if p<now:best=(a,b,k,cc,t,q,p);break
        if best is None:return dict(status='local_no_gain',tokenizer=tok,initial=init,wire_cost=now,token_visits=visits,trials=trials)
        a,b,k,cc,t,q,p=best
        if max_token_visits is not None and visits+M>max_token_visits:return dict(status='budgeted',tokenizer=tok,initial=init,wire_cost=now,token_visits=visits,trials=trials)
        D=[replace(v,a,b,len(c)) for v in D];visits+=M;assert sum(map(len,D))==M-k
        tok,c,Z,now=t,cc,q,p

