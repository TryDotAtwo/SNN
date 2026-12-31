
"""Connect arbitrary ordered endpoint law with exact all-byte-span graph."""
from fractions import Fraction as F
from collections import defaultdict
from pretrain_architecture_raw_relation_fit_20261231 import Cap,mm,inverse
from pretrain_architecture_joint_endpoint_20261231 import Boundary,EndpointLaw,scc_joint

def boundary_plan(g):
    m,n=g.m,g.n;p=min(m,n)
    # Same rational dense solve proxy as existing boundary compiler;
    # counts named matrix slots (not inversion scratch/limb capacity).
    return dict(work=g.Gwork+p*p*max(m,n)+p**3+2*m*n*p,cells=3*m*n+p*p,solve_cells=p*p)
def make_boundary(g,max_solve_proxy=None,max_cells=None):
    p=boundary_plan(g);m,n=g.m,g.n
    if (max_solve_proxy is not None and p['work']>max_solve_proxy) or (max_cells is not None and p['cells']>max_cells) or (g.max_join is not None and g.Gwork>g.max_join):raise Cap(('joint_active_boundary',p))
    G=[[F(0)]*m for _ in range(n)]
    for k,E in g.A.items():
        for j,s in g.B.get(k,()):
            for i,e in E:G[j][i]+=s*e
    G=tuple(map(tuple,G));K=tuple(tuple(g.sigma*g.W.get((i,j),0) for j in range(n)) for i in range(m))
    if m<=n:
        Q=mm(K,G);N=inverse(tuple(tuple(F(i==j)-x for j,x in enumerate(row)) for i,row in enumerate(Q)));T=mm(N,K)
    else:
        Q=mm(G,K);N=inverse(tuple(tuple(F(i==j)-x for j,x in enumerate(row)) for i,row in enumerate(Q)));T=mm(K,N)
    return Boundary(g.U,g.S,T),p
def make_sparse(g,max_edge_products=None):
    cap=g.max_edges if max_edge_products is None else (max_edge_products if g.max_edges is None else min(max_edge_products,g.max_edges))
    if cap is not None and g.J>cap:raise Cap(('joint_active_edges',g.J))
    names=tuple(dict.fromkeys((*g.d,*g.B)));ids={k:i for i,k in enumerate(names)}
    A=[defaultdict(F) for _ in names];d=[g.d.get(k,F(0)) for k in names]
    for (i,j),w in g.W.items():
        for x,a in g.U[i].items():
            for y,b in g.S[j].items():A[ids[x]][ids[y]]+=a*g.d[x]*w*b
    return names,tuple(map(dict,A)),tuple(d)

def solve(g,law,route='auto',max_solve_proxy=None,max_graph_cells=None,max_edge_products=None,max_role_cells=None,max_role_work=None):
    """Resource-selector, all exact routes if complete, explicit refusal.
    Separate named solve/graph/role caps. No implication of total memory,
    fraction limb/time or complete model training cost.
    """
    if not g.W or not g.sigma:return dict(hit=law.diagmass(),route='zero')
    pp=boundary_plan(g);N=len(g.d.keys()|g.B.keys());simple=g.J+N**3
    order=('scc','boundary') if simple<pp['work'] else ('boundary','scc')
    if route!='auto':order=(route,)
    why=[]
    for k in order:
        try:
            if k=='boundary':
                b,p=make_boundary(g,max_solve_proxy,max_graph_cells)
                out=law.hit(b,max_work=max_role_work,max_cells=max_role_cells) if not isinstance(law,EndpointLaw) else b.hit(law,max_work=max_role_work,max_cells=max_role_cells)
                return dict(hit=out['hit'],route='boundary',graph=p,role=out)
            assert k=='scc';J=law;pr=None
            if not isinstance(law,EndpointLaw):
                J,pr=law.as_factors(max_work=max_role_work,max_cells=max_role_cells)
            names,A,d=make_sparse(g,max_edge_products)
            # Source matrix generation and SCC solve separately named.
            rem=None if max_solve_proxy is None else max_solve_proxy-g.J
            if rem is not None and rem<0:raise Cap(('joint_active_sparse_proxy',g.J))
            out=scc_joint(names,A,d,J,g.sigma,max_work=rem,max_cells=max_graph_cells)
            return dict(hit=out['hit'],route='scc',graph=dict(edge_products=g.J,**out),role_projection=pr)
        except Cap as e:why.append((k,e.args))
    raise Cap(('joint_active_unresolved',why))

