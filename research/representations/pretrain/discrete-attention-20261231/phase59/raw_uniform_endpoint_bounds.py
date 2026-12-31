"""Exact uniform independent raw query span endpoint event intervals.
No graph solver. Nontrivial paths require both endpoint literal names occur
in source; same-name identity always hits. All raw spans retained.
"""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import json,base64,sys
def main(i,o):
    R=[]
    for s in open(i):
        r=json.loads(s);assert set(r)=={'id','source','query'};x,q=(base64.b64decode(r[k],validate=True)for k in ('source','query'))
        P=Counter(q[a:b]for a in range(len(q))for b in range(a+1,len(q)+1));n=sum(P.values())
        if not n:h0=h1=F(0)
        else:
            sq=sum(c*c for c in P.values());Z=[c for w,c in P.items()if w in x];h0=F(sq,n*n);h1=F(sq+sum(Z)**2-sum(z*z for z in Z),n*n)
        assert 0<=h0<=h1<=1
        R.append((r['id'],str(h0),str(h1),'0'))
    Path(o).write_text(json.dumps(R))
if __name__=='__main__':main(*sys.argv[1:])
