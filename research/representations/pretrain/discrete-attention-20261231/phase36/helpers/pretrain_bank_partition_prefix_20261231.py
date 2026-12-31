"""Exact prefix sharing over arbitrary finite bank-set candidates."""
from fractions import Fraction as F
from collections import Counter,defaultdict
from bank_partition import step
class Prefix:
    def __init__(self,bank):self.bank=bank
    def eval(self,sets):
        B=self.bank;E=B.E;prior=B.prior;D=B.D;S=[tuple(sorted(s))for s in sets];ans=[F(1)]*len(S);bydoc=defaultdict(list);prep=0
        for k,s in enumerate(S):
            I=sorted(i for q in s for i in B.post[q]);Z=defaultdict(list)
            for i in I:Z[B.events[i][0]].append(i)
            for doc,z in Z.items():bydoc[doc].append((tuple(z),k));prep+=len(z)
        transitions=0;maxdepth=0;nodes=0
        for doc,rows in bydoc.items():
            rows.sort();prev=();C=Counter();W=[prior];P=F(1);factors=[]
            for I,k in rows:
                j=0
                while j<min(len(prev),len(I))and prev[j]==I[j]:j+=1
                for p in reversed(prev[j:]):
                    y=B.events[p][2];C[y]-=1
                    if not C[y]:del C[y]
                    W.pop();P/=factors.pop()
                assert len(W)==j+1
                for i in I[j:]:
                    p,state=step(B.events[i],(len(W)-1,C,W[-1]),E,prior,D)
                    W.append(state[2]);P*=p;factors.append(p);transitions+=1
                ans[k]*=P;prev=I;maxdepth=max(maxdepth,len(I));nodes+=1
        return tuple(ans),dict(input_sequence_cells=prep,distinct_prefix_steps=transitions,max_depth=maxdepth,terminal_sequences=nodes)
