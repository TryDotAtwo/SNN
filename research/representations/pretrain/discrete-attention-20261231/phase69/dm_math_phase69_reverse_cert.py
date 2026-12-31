from pathlib import Path
from time import perf_counter
import json,sympy as sp
from dm_math_phase69_schema import Grammar,records,discover
from dm_math_phase69_representation import relation_rows,modular_basis,pos_row_poly,exact_map
raw=Path('dm_math_phase69_fit.raw').read_bytes();r=json.load(open('dm_math_phase69_representation_candidates.json'))['offers'][0];G=Grammar.read(bytes.fromhex(r['grammar']));T=next(T for g,T,j in discover(list(records(raw)))if g==G);key=tuple(bytes.fromhex(x)for x in r['template']);V=T[key];a,b=r['relation_coeff'];C=len(G.D);B=sp.Symbol('B');t=perf_counter();R=relation_rows(G,V,C,True,a,b);rank,I=modular_basis(R,C);J=dict(scope='corrected reversed integer orientation; same source learned homogeneous relation, not all possible operations',rank_mod_at_min_base=rank)
if rank==C:
 A=[pos_row_poly(G,*V[i][1:],a,b,True,B)for i in I];D=sp.polys.matrices.DomainMatrix.from_Matrix(sp.Matrix(A)).convert_to(sp.ZZ.poly_ring(B));p=sp.Poly(D.det().as_expr(),B,domain=sp.ZZ);assert not p.is_zero;roots=[int(x)for x,n in p.ground_roots().items()if x.q==1 and x>=C];J.update(degree=p.degree(),coefficients=[str(x)for x in p.all_coeffs()],radix_roots=[])
 for k in roots:
  m,s=exact_map(relation_rows(G,V,k,True,a,b),C,k);J['radix_roots'].append(dict(radix=k,map=list(m)if m else None,status=s['status']))
 J['status']='all integer radix roots of necessary minor checked'
else:J['status']='unresolved corrected reversal relation'
J['seconds']=perf_counter()-t;Path('dm_math_phase69_reverse_cert.json').write_text(json.dumps(J,indent=2));print(J)
