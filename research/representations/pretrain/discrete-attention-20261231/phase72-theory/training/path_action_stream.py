"""PAC1 memory-bounded streaming one/two-feature paid acquisition.

Frozen core action/pair modules are unchanged. Compact occupancy ABI:
key(S) exact hashable key; groups(key)->(Fraction e, observation bitmask);
payload_bytes(key)->actual logical encoded key bytes. Batches flush on
actual encoded key+actionwire payload, not dense observation tuples.
"""
from path_action_controller import *
from path_action_pair import Ledger,pair_join
from path_action_spike import spike_fit,tangent_upper,precision_bound
from operator_syntax_fit import ceil_log2
from collections import OrderedDict
from types import SimpleNamespace
import sys

def floor_log2(x):
    k=ceil_log2(x)
    return k if x==F(2)**k else k-1

class ObservedProfiles:
    """Exact sufficient target profile for fixed endpoint occupancy.
    Multiplicity weighted bitsets use integer bitplanes; direct sparse
    observation iteration fallback chosen by named digit/record counts.
    """
    def __init__(self,D,B):
        self.D=D;self.target={};self.planes=[];self.calls=Counter();self.words=0;self.scans=0
        for i,(p,y,I,n) in enumerate(D.obs):
            B.take();v=1<<i;k=y,p[y];self.target[k]=self.target.get(k,0)|v
            while len(self.planes)<n.bit_length():self.planes.append(0)
            x=n
            while x:
                q=x&-x;self.planes[q.bit_length()-1]|=v;x^=q
        self.width=sys.int_info.bits_per_digit
        self.record_payload=sum((m.bit_length()+7)//8 for m in self.target.values())+sum((m.bit_length()+7)//8 for m in self.planes)
    def profile(self,G,B):
        P=[Counter()for _ in range(self.D.C)]
        active=sum(m.bit_count()for e,m in G)
        # Named integer-digit traversal envelope, not a physical time
        # conversion or arbitrary weighted scalar.
        words=sum((m.bit_length()+self.width-1)//self.width for e,m in G)*max(1,len(self.target))*max(1,len(self.planes))
        if words<=active:
            self.calls['bitset']+=1;self.words+=words;B.take(words)
            for e,m in G:
                for(y,p),a in self.target.items():
                    x=m&a
                    if x:
                        n=sum((x&v).bit_count()<<j for j,v in enumerate(self.planes))
                        if n:P[y][p,e]+=n
        else:
            self.calls['sparse']+=1;self.scans+=active;B.take(active)
            for e,m in G:
                while m:
                    x=m&-m;i=x.bit_length()-1;m^=x;p,y,I,n=self.D.obs[i];P[y][p[y],e]+=n
        return P

def as_data(C,P):
    """Sufficient exact target-only profile for existing row solver.
    All non-target masses reconstructed proper but never consumed by
    its target-ratio objective. Actual decoded whole raw path replay
    still uses original Data, not these profile records.
    """
    O=[];E=[]
    for y,G in enumerate(P):
        for(p,e),n in G.items():
            q=(1-p)/(C-1);b=tuple(p if j==y else q for j in range(C));O.append((b,y,(),n));E.append(e)
    return SimpleNamespace(C=C,obs=O),tuple(E)

def onebit(P,D,A,base,B,incumbent):
    """Entire denominator2 row family: exactly one positive ticket.
    Shared negative factor, each label positive correction. No DP."""
    C=D.C;raw=F(1)
    for G in P:
        for(p,e),n in G.items():raw=B.powmul(raw,1-e/2,n)
    best=None;score=incumbent;checks=0
    for y,G in enumerate(P):
        if not G:continue # no observed active target cannot improve raw
        q=raw
        for(p,e),n in G.items():q=B.powmul(q,(1-e/2+e/(2*p))/(1-e/2),n)
        T=tuple(int(i==y)for i in range(C));M=Model(base,C,A,1,T);v=B.powmul(q,F(1,1<<(8*(len(M.wire())-len(base)))));checks+=1
        if v>score:best=M;score=v
    return best,score,dict(complete=True,onebit_classes=checks)

def priority_pairs(J,L):
    """Safe identical pair-generation set, ordered by certified
    per-feature remaining interaction slack (proposal order only)."""
    names=sorted(J.names,key=lambda k:(-(sum(J.W[i]for i in J.P[k])-J.T[k]),k));rank={k:i for i,k in enumerate(names)};W=set(J.wild)
    for i,f in enumerate(names):
        if J.mode=='direct' or f in W:G=names[i+1:]
        else:
            A={g for x in J.prefix[f]for g in J.idx[x]if rank[g]>i};A.update(g for g in W if rank[g]>i);G=sorted(A,key=rank.get)
        for g in G:yield (f,g)if f<g else(g,f)

def stream_fit(D,base,bits,compact,*,full=True,bank_bytes_cap=0,cache_bytes_cap=0,gen_work_cap=None,score_work_cap=None,record_cap=None,bit_cap=None,pair_cap=None,deadline=float('inf'),pairs_first=True,include_singles=True):
    """Complete exact paid <=2-key menu if generation and requested
    readout search complete. Compact batches may repeat a class; actual
    min-code dominance cache optional and eviction safe.
    """
    bits=tuple(sorted(set(bits)))
    if not bits or min(bits)<1 or bank_bytes_cap<0 or cache_bytes_cap<0:raise ValueError('declared streaming resource/width menu')
    t=perf_counter();G=Budget(gen_work_cap,record_cap,deadline,bit_cap);B=Budget(score_work_cap,record_cap,deadline,bit_cap)
    best=Model(base,D.C,{});score=F(1);complete=True;full_complete=True;reason=None;bank={};payload=0;cache=OrderedDict();cpayload=0;H=Counter();meta={};maxpayload=0;maxcache=0;pending=0
    def kc(key):return compact.payload_bytes(key)
    def cache_put(key,fee):
        nonlocal cpayload,maxcache
        if cache_bytes_cap<=0:return
        n=kc(key)+ul(fee)
        if n>cache_bytes_cap:return
        if key in cache:
            old=cache.pop(key);cpayload-=kc(key)+ul(old);fee=min(fee,old);n=kc(key)+ul(fee)
        while cache and cpayload+n>cache_bytes_cap:
            k,v=cache.popitem(last=False);cpayload-=kc(k)+ul(v);H['cache_evictions']+=1
        cache[key]=fee;cpayload+=n;maxcache=max(maxcache,cpayload)
    def do_score(key,w,u):
        nonlocal best,score,complete,full_complete
        if u<=floor_log2(score):H['incumbent_bound']+=1;cache_put(key,len(w));return
        H['profiles']+=1;P=profiles.profile(compact.groups(key),B);D0,e=as_data(D.C,P);A,p=actionread(w,0)
        if p!=len(w):raise AssertionError('actual action wire extent')
        v,g=occupancy_upper(D0,e,A,base,B)
        if v<=score:
            H['exact_ceiling_pruned']+=1;cache_put(key,len(w));return
        local_complete=True
        if bits==(1,):
            M,q,R=onebit(P,D0,A,base,B,score);H['onebit_solves']+=1
            if M is not None and q>score:
                X=Model.read(M.wire(),base,D.C);z=D.replay(X,B)
                if z!=q:raise AssertionError('actual decoded one-bit replay')
                best,score=X,z;H['accepted']+=1
        else:
            M,q,raw,R=spike_fit(D0,e,A,base,bits,B);H['spike_solves']+=1
            if not R['complete']:local_complete=False;complete=False;full_complete=False
            if M is not None and q>score:
                X=Model.read(M.wire(),base,D.C);z=D.replay(X,B)
                if z!=q:raise AssertionError('actual decoded spike replay')
                best,score=X,z;H['accepted']+=1
            certified=False
            if M is not None:
                U,d=tangent_upper(D0,e,M,raw,B);certified=min(v,U)<=score
                if certified:H['continuous_certified']+=1
            if not certified and full:
                X,q,R=best_readout(D0,e,A,base,bits,B,score);H['full_solves']+=1
                if not R['complete']:local_complete=False;full_complete=False;complete=False
                if X is not None and q>score:
                    X=Model.read(X.wire(),base,D.C);z=D.replay(X,B)
                    if z!=q:raise AssertionError('actual decoded full row replay')
                    best,score=X,z;H['accepted']+=1
            elif not certified:full_complete=False
        if local_complete:cache_put(key,len(w))
    def flush():
        nonlocal bank,payload,pending
        if not bank:return
        H['flushes']+=1;Q=sorted(bank.items(),key=lambda a:a[1][1],reverse=True);pending=len(Q)
        # Clear owning bank before scoring each class. Q is the charged
        # batch payload already admitted under cap.
        bank={};payload=0
        for key,(w,u) in Q:do_score(key,w,u);pending-=1
    def offer(S,A,grad=None):
        nonlocal payload,maxpayload,bank
        H['action_maps']+=1
        if not S:H['zero']+=1;return
        g=L.gain(S)if grad is None else grad;v=max(g)
        if v<=0:H['zero']+=1;return
        u=F(3,2)*v-8*min_fee(base,D.C,A)
        if u<=floor_log2(score):H['fee_bound']+=1;return
        G.take();key=compact.key(S);w=actionwire(A);n=kc(key)+len(w);H['compact_candidates']+=1
        if key in cache and cache[key]<=len(w):cache.move_to_end(key);H['cache_hits']+=1;return
        if key in bank:
            z,a=bank[key]
            if len(z)<=len(w):H['batch_aliases']+=1;return
            payload-=kc(key)+len(z);del bank[key];H['batch_reprices']+=1
        if bank_bytes_cap==0 or n>bank_bytes_cap:
            flush();do_score(key,w,u);return
        if payload+n>bank_bytes_cap:flush()
        bank[key]=(w,u);payload+=n;maxpayload=max(maxpayload,payload)
    try:
        L=Ledger(D,G);G.rec(L.prep_records+3*len(D.keys)*D.C);J=pair_join(D,base,L);profiles=ObservedProfiles(D,B);meta.update(join=None if J is None else J.metadata(),profile_payload_bytes=profiles.record_payload)
        if J is not None:
            index={k:i for i,k in enumerate(D.keys)}
            def singles():
                for i,k in enumerate(D.keys):
                    for a in(1,2,3):offer(L.single[i][a],{k:a},L.G[k,a]);H['single_maps']+=1
                flush()
            def pairs():
                for f,g in priority_pairs(J,L):
                    if perf_counter()>=deadline or(pair_cap is not None and H['pairs_generated']>=pair_cap):raise Refuse('pair frontier cap/deadline')
                    G.take();H['pairs_generated']+=1;I=J.intersect(f,g)
                    if not J.possible(f,g,I):continue
                    for(a,b),S in L.pair(index[f],index[g],I).items():offer(S,{f:a,g:b})
                flush()
            if pairs_first:
                pairs()
                if include_singles:singles()
            else:
                if include_singles:singles()
                pairs()
        flush()
    except Refuse as e:
        reason=str(e);complete=False;full_complete=False
        # If generation cap reached, retain remaining score reserve
        # to finish already admitted batch, no new candidate generation.
        if bank and perf_counter()<deadline and (B.cap is None or B.work<=B.cap):
            try:flush()
            except Refuse:pass
    if 'profiles'in locals():meta.update(profile_methods=dict(profiles.calls),profile_word_ops=profiles.words,profile_active_scans=profiles.scans)
    upper=None if complete and full_complete else sum(n*ceil_log2(1/p[y])for p,y,I,n in D.obs)
    return best,score,dict(complete=complete,full_complete=full_complete,universal_raw_gain_bits_upper=upper,reason=reason,actual_bytes=len(best.wire()),gain_floor=floor_log2(score),pending_batch=pending+len(bank),generation_work=G.work,score_work=B.work,peak_generation_named_records=G.peak,peak_score_named_records=B.peak,peak_batch_encoded_payload_bytes=maxpayload,peak_cache_encoded_payload_bytes=maxcache,seconds=perf_counter()-t,counts=dict(H),include_singles=include_singles,pairs_first=pairs_first,scope='exact paid optimum in completed declared pair menu (plus singles iff include_singles)/spike or full canonical row menu; caps partial universal raw upper; encoded payload plus separate Python/bitset/limb overhead',**meta)

