"""Post-freeze independent PCFG semantic certificate. Only reads frozen CP."""
from pathlib import Path
import hashlib,string,sys
from nominal_grammar import read
path=Path(sys.argv[1] if len(sys.argv)>1 else 'pcfg_recovered_fit/nominal.ngp')
bits=path.read_bytes()
assert hashlib.sha256(bits).hexdigest()=='7b41586bf4e399d9937b7bbd51e896896ce665311c0e5fd30227d9273b419dcb'
v,g=read(bits); I={x:i for i,x in enumerate(v)}; b=g.O.base
UN=('copy','reverse','shift','echo','swap_first_last','repeat')
BI=('append','prepend','remove_first','remove_second')
u={I[x] for x in UN}; B={I[x] for x in BI}; comma=I[',']
assert {v[i] for i in g.O.mobile}=={a+str(j) for a in string.ascii_uppercase for j in range(1,21)}
assert set(range(len(v)))-set(g.O.mobile)==u|B|{comma}
assert len(v)==b==531 and g.copy
# Decode rule endpoints symbolically, including all precedence and no fixed
# output literals. S(i,a,k,c,l,rev): child i, endpoints start+k/end-k.
def S(i,a=0,k=0,c=1,l=0,rev=0):return (1,i,rev,a,k,c,l)
def pattern(*parts):
    return tuple((1,x) if isinstance(x,int) else (0,I[x]) for x in parts)
rules=(
 (pattern('repeat','prepend',0,',',1),(S(1),S(0),S(1),S(0))),
 (pattern('remove_first',0,1,',',2),(S(2),)),
 (pattern('swap_first_last',0),(S(0,1,1),S(0,0,1,1,1),S(0,0,0,0,1))),
 (pattern('reverse',0),(S(0,rev=1),)),
 (pattern('copy',0),(S(0),)),
 (pattern('shift',0),(S(0,0,1),S(0,0,0,0,1))),
 (pattern('echo',0),(S(0),S(0,1,1))),
 (pattern('repeat',0),(S(0),S(0))),
 (pattern('remove_first',0,',',1),(S(1),)),
 (pattern('remove_second',0,',',1),(S(0),)),
 (pattern('prepend',0,',',1),(S(1),S(0))),
 (pattern('append',0,',',1),(S(0),S(1))),
)
assert tuple((r.src,r.out) for r in g.R)==rules
assert all(r.encoding=='gamma' for r in g.R)
# Independent semantic parser: consume a maximal nonempty mobile run,
# or recursively consume a unary/binary operation and its exact child(ren).
def expr(x,i):
    if i>=len(x):raise ValueError('end')
    k=x[i]
    if k>=b:
        j=i+1
        while j<len(x) and x[j]>=b:j+=1
        return x[i:j],j,j-i
    if k in u:
        a,j,m=expr(x,i+1);op=v[k]
        out={'copy':lambda:a,'reverse':lambda:a[::-1],
             'shift':lambda:a[1:]+(a[0],),'echo':lambda:a+(a[-1],),
             'swap_first_last':lambda:(a[-1],)+a[1:-1]+(a[0],),
             'repeat':lambda:a+a}[op]()
        return out,j,m
    if k in B:
        a,j,m=expr(x,i+1)
        if j>=len(x) or x[j]!=comma:raise ValueError('comma')
        z,j,n=expr(x,j+1);op=v[k]
        out={'append':lambda:a+z,'prepend':lambda:z+a,
             'remove_first':lambda:z,'remove_second':lambda:a}[op]()
        return out,j,min(m,n)
    raise ValueError('fixed')
minimum_leaf=10**9
for x,y in g.L.items():
    q,j,m=expr(x,0);minimum_leaf=min(minimum_leaf,m)
    assert j==len(x) and q==y
    bal=0
    for t in x:
        bal+=(t in B)-(t==comma);assert bal>=0
    assert bal==0
assert len(g.L)==47369 and minimum_leaf==2
print({'checkpoint_sha256':hashlib.sha256(bits).hexdigest(),'rules_exact':len(rules),
       'literal_pairs_exact':len(g.L),'minimum_literal_leaf_length':minimum_leaf,
       'publisher_mobile_alphabet':len(g.O.mobile),'fixed_symbols':len(u|B|{comma})})