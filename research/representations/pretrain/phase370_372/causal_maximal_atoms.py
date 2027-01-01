"""Causal exact maximal-repeat atom registry over already completed bodies.

No future full-field dictionary. A repeat is a nonempty typed byte string
with >=2 actual occurrences (overlap allowed), with no common preceding
actual byte and no common following actual byte across ALL occurrences.
A body boundary prevents extension. Atom support is monotone under
append-only observed bodies; stable first-birth IDs are never relabeled.
Current completed span is extracted against PREVIOUS bank, then commit
discovers atoms for future spans. No retroactive reparse.

Exact suffix-array/LCP interval route or all-substring direct reference.
Algorithm choice uses actual observed geometry, no arbitrary length/mask.
"""
from collections import defaultdict
from contextlib import contextmanager
from soft_atom_code import Bank
from latent_rule_provenance import Arena
from joint_latent_parse import Refused

def _direct(words,L):
    D={};H=Arena(L);O=set()
    try:
        for w in words:
            n=len(w)
            for i in range(n):
                a=w[i-1]if i else -1
                for j in range(i+1,n+1):
                    L.charge(1+j-i);b=w[j]if j<n else -1;k=w[i:j];x=D.get(k)
                    if x is None:
                        H.add(6+len(k));D[k]=(1,a,b,a<0,b<0)
                    else:
                        c,l,r,lm,rm=x;D[k]=(c+1,l,r,lm or a<0 or a!=l,rm or b<0 or b!=r)
        for k,(n,l,r,lm,rm)in D.items():
            L.charge()
            if n>=2 and lm and rm:H.add(1);O.add(k)
        return frozenset(O)
    finally:H.close()

def _suffix(words,L):
    # Unique nonbyte separators make common prefixes of distinct
    # suffixes stop at a body boundary. They are never output atoms.
    N=sum(len(w)+1 for w in words);H=Arena(L)
    try:
        H.add(14*N+1);S=[]
        for i,w in enumerate(words):S.extend(w);S.append(256+i)
        if not N:return frozenset()
        sa=list(range(N));R=S[:];k=1
        while True:
            L.charge(N*max(1,N.bit_length()))
            sa.sort(key=lambda i:(R[i],R[i+k]if i+k<N else -1))
            Q=[0]*N;c=0;j=sa[0];old=(R[j],R[j+k]if j+k<N else -1)
            for i in sa[1:]:
                x=(R[i],R[i+k]if i+k<N else -1)
                if x!=old:c+=1;old=x
                Q[i]=c
            R=Q
            if c==N-1:break
            k*=2
        inv=[0]*N
        for i,j in enumerate(sa):inv[j]=i
        lcp=[0]*(N+1);h=0
        for i in range(N):
            L.charge();r=inv[i]
            if not r:h=0;continue
            j=sa[r-1]
            while i+h<N and j+h<N and S[i+h]==S[j+h]:L.charge();h+=1
            lcp[r]=h
            if h:h-=1
        left=[];run=[];c=-1;old=None
        for i in sa:
            a=S[i-1]if i and S[i-1]<256 else -1
            if a!=old:c+=1;old=a
            left.append(a);run.append(c)
        # Every positive-depth LCP interval is a right-maximal repeat.
        # Left context run query detects common preceding byte in O(1).
        stack=[(0,0)];O=set()
        for i in range(1,N+1):
            d=lcp[i];a=i-1;L.charge()
            while stack[-1][0]>d:
                m,a=stack.pop();L.charge()
                if left[a]<0 or run[a]!=run[i-1]:
                    j=sa[a];L.charge(m);w=bytes(S[j:j+m])
                    if w not in O:H.add(1+m);O.add(w)
            if stack[-1][0]<d:stack.append((d,a))
        return frozenset(O)
    finally:H.close()

def maximal_repeats(words,L,*,mode="auto",receipt=None):
    """Exact complete observed support; caller owns returned atom set.
    Quotes cover route preparation/priority geometry, not full retained output or wall prediction.
    Optional route refusal can fall back before any result publication.
    """
    W=tuple(words)
    if any(type(w)is not bytes for w in W)or mode not in("auto","direct","suffix"):raise ValueError("actual completed typed body bank")
    N=sum(len(w)+1 for w in W);dc=sum(n*(n+1)//2+n*(n+1)*(n+2)//6 for n in map(len,W));dcells=sum(6*n*(n+1)//2+n*(n+1)*(n+2)//6 for n in map(len,W));sc=N*(1+max(1,N.bit_length())**2);scells=14*N+1;cap=max(0,L.cells-L.live)
    first="suffix"if scells<=cap and (dcells>cap or sc<dc)else"direct"
    Q=(first,"direct"if first=="suffix"else"suffix")if mode=="auto"else(mode,)
    error=None
    for k in Q:
        try:
            z=(_suffix if k=="suffix"else _direct)(W,L)
            if receipt is not None:receipt.update(route=k,direct_work_quote=dc,suffix_work_quote=sc,direct_cells_quote=dcells,suffix_prep_cells=scells,atoms=len(z))
            return z
        except (Refused,MemoryError)as e:error=e
    raise error

class Registry:
    """One observed reset epoch, stable append-only physical atom IDs.
    Bank borrow spans ONLY complete observed path/form extraction;
    commit is forbidden while any old bank borrow is live.
    A reused Bank token identifies its actual dictionary generation,
    not necessarily the latest observed-prefix ordinal when no atoms
    are born. Registry.version separately counts all commits.
    All partial/resource failures poison the actual state, not a
    semantic empty dictionary. Named input bytes conservatively charged
    even if owner's old donor table shares the actual immutable objects.
    """
    def __init__(self,L,source_token,*,owner_certified=False):
        if owner_certified is not True or source_token is None:raise ValueError("actual causal source owner token")
        self.L=L;self.token=source_token;self.epoch=-1;self.H=None;self.B=None;self.borrows=0;self.valid=False;self.reset()
    def reset(self):
        if self.borrows:raise ValueError("actual atom snapshot still borrowed")
        self.close();self.epoch+=1;self.version=0;self.H=Arena(self.L);self.B=None;self.words=defaultdict(list);self.atoms=[];self.known=set();self.borrows=0;self.valid=True
    def close(self):
        if self.borrows:raise ValueError("actual atom snapshot still borrowed")
        self.valid=False
        if self.B is not None:self.B.close();self.B=None
        if self.H is not None:self.H.close();self.H=None
        if hasattr(self,"words"):self.words.clear();self.atoms.clear();self.known.clear()
    @contextmanager
    def bank(self):
        if not self.valid:raise ValueError("actual live causal atom registry")
        try:
            if self.B is None:self.B=Bank(tuple(self.atoms),self.L,(self.token,self.epoch,self.version),owner_certified=True)
        except BaseException:self.valid=False;raise
        self.borrows+=1
        try:yield self.B
        finally:self.borrows-=1
    def commit(self,ns,w,*,receipt=None,mode="auto"):
        if not self.valid or self.borrows or type(ns)is not int or ns<0 or type(w)is not bytes:raise ValueError("actual observed completed typed body commit")
        try:
            self.H.add(1+len(w));self.words[ns].append(w);self.version+=1
            O=maximal_repeats(self.words[ns],self.L,mode=mode,receipt=receipt);D=tuple(sorted(v for v in O if (ns,v)not in self.known))
            for v in D:
                self.L.charge(1+len(v));self.H.add(4+len(v));k=ns,v;self.known.add(k);self.atoms.append(k)
            if D and self.B is not None:self.B.close();self.B=None
            return len(D)
        except BaseException:self.valid=False;raise

