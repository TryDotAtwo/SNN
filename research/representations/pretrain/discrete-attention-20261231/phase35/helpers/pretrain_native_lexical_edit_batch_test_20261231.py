"""Exact tied edit menu controls: all mixed moments, actual source wire,
complete fresh-name program event probabilities and global score."""
from fractions import Fraction as F
from collections import Counter
from time import perf_counter
from math import prod
import json
import pretrain_native_fresh_lexical_20261231 as L
import pretrain_native_fresh_program_20261231 as P
import pretrain_native_fresh_wire_20261231 as W
import pretrain_native_lexical_edit_batch_20261231 as B

S=L.Source((F(1),F(0)),(F(1,2),F(1,4)),(((97,0,F(1,4)),(98,1,F(1,4))),((97,0,F(1,2)),(98,1,F(1,4)))))
T=L.Source((F(1),),(F(1,2),),(((97,0,F(1,4)),(98,0,F(1,4))),))
opts,meta=B.ticket_rows(S,0,4,(None,(97,0),(98,1)),{None:2})
# Additional simultaneous multi-group, alpha edit, and shape birth.
Ta=L.Source(T.alpha,(F(1,4),),(((97,0,F(1,2)),(98,0,F(1,4))),))
Sa=L.Source((F(0),F(1)),S.stop,S.edges)
Sb=L.Source(S.alpha+(F(0),),S.stop+(F(1),),S.edges+((),))
menu=[(S,T)]+[(x,T) for x in opts]+[(opts[-1],Ta),(Sa,T),(Sb,T)]
pr=P.Program((0,0,1),((P.Edge(1,F(1,2),(0,b':',2)),P.Edge(2,F(1,4),(1,0,1))),(P.Edge(2,F(1),(b'/',0)),),()),(F(1,4),F(0),F(1)))
pr2=P.literal_program((0,1),(1,b'/',0,1))
obs=(B.Observation(pr,b'a','prefix',(b'',),F(1,16),F(3,4)),
     B.Observation(pr,b'a:b/a','exact',(b'',),F(1,100),F(1,2)),
     B.Observation(pr2,b'b/','prefix',(b'',b'a'),F(1,16),F(3,4)),
     B.Observation(pr,b'a','exact',(b'',b'aa'),F(1,32),F(1,4)))
rows=[]
for mode in ('independent','union_direct','union_boundary','auto'):
    z=B.score(menu,obs,mode);assert z['status']=='exact';rows.append(z)
assert all(z['records']==rows[0]['records'] and z['best']==rows[0]['best'] and z['wire']==rows[0]['wire'] for z in rows)
# Independent original full Bank, all per-use exact probabilities.
for j,Ss in enumerate(menu):
    mass=[];normal=[]
    for x in obs:
        o,_,_,_=L.next_observer(x.prefix);q=L.Bank(Ss,x.program.bounds(len(Ss)),o,x.forbidden);D,_=P.output(q,x.program)
        p=D.get(o.end,F(0))
        if x.kind=='prefix':p+=sum((D.get(o.base+k,F(0)) for k in range(256)),F(0))
        mass.append((1-x.gate)*x.base+x.gate*p);normal.append(q.Z)
    assert rows[0]['records'][j]['masses']==tuple(mass) and rows[0]['records'][j]['normalizers']==tuple(normal)
    assert rows[0]['records'][j]['likelihood']==prod(mass)
z=B.score(menu,obs,'auto',union_limits={'max_states':1});assert z['status']=='exact' and z['records']==rows[0]['records']
assert any(x['backend']=='independent_fallback' for x in z['moment_stats'])
ss,pp=W.unpack(rows[0]['wire']);assert ss==menu[rows[0]['best']] and pp.types==()
print(json.dumps(dict(all_use_candidates=len(menu),independent_event_checks=len(menu)*len(obs),shape_birth=True,global_exact_rank=True,
    code_winner=rows[0]['best'],code_bytes=[x['wire_bytes'] for x in rows[0]['records']],
    fallback_equal=True,auto_modes=dict(Counter(x['backend'] for x in rows[-1]['moment_stats'])))))

# Zero feasible all-different normalizer explicitly falls back.
Z=L.Source((F(1),),(F(1),),((),));p=P.literal_program((0,0),(0,1))
a=B.score(((Z,),),(B.Observation(p,b'','prefix',(),F(1),F(1,2)),))
assert a['records'][0]['normalizers']==(F(0),) and a['records'][0]['masses']==(F(1),)
b=B.score(((Z,),),(B.Observation(p,b'','prefix'),))
assert b['best'] is None and not b['records'][0]['valid']

# One sparse cyclic lexical source and complete 3-bit row allocation grid
# with fixed STOP mass, not a real dataset. All candidate scores/code exact.
n=10
S=L.Source((F(1),)+(F(0),)*(n-1),(F(1,4),)*n,tuple(((97,(i+1)%n,F(1,2)),(98,i,F(1,4))) for i in range(n)))
opts,meta=B.ticket_rows(S,0,8,(None,(97,1),(98,0)),{None:2})
menu=[(x,) for x in opts]
P0=P.literal_program((0,0),(0,b':',1,b':',0))
obs=(B.Observation(P0,b'a','prefix',(b'',),F(1,16),F(3,4)),
     B.Observation(P0,b'a:b:a','exact',(b'',),F(1,100),F(1,2)),
     B.Observation(P0,b'a:','prefix',(b'',b'aa'),F(1,32),F(3,4)))
out=[]
for mode in ('independent','union_direct','union_boundary','auto'):
    z=B.score(menu,obs,mode);assert z['status']=='exact';out.append(z)
    D=z['moment_stats'];U=[q for q in D if 'union_states' in q]
    o=dict(mode=mode,total_seconds=z['total_seconds'],moments=z['moment_seconds'],score=z['score_seconds'],
           backends=dict(Counter(x['backend'] for x in D)),states=sum(q['union_states'] for q in U),
           potential_affected=sum(q['potential_affected'] for q in U),
           actual_changed_rows=sum(sum(q['actual_changed_rows']) for q in U),
           base_generated_rows=sum(q['base_generated_rows'] for q in U),
           candidate_regenerated_rows=sum(sum(q['candidate_regenerated_rows']) for q in U),
           boundary_basis_records=sum((q['basis_G_records'] or 0) for q in U),
           fixed_factor_records=sum((q['fixed_LU_records'] or 0) for q in U),
           direct_work_upper=sum(q['direct_work_upper'] for q in U),
           boundary_work_upper=sum((q['boundary_work_upper'] or 0) for q in U),
           union_compile_seconds=sum(q['union_seconds']+q['row_generation_seconds'] for q in U),
           selection_seconds=sum(q['selection_seconds'] for q in U),basis_seconds=sum(q['basis_seconds'] for q in U),solve_seconds=sum(q['solve_seconds'] for q in U),
           exact_solver_ops=sum((q['prep_numeric']['factor_ops']+q['prep_numeric']['solve_ops'] if q['prep_numeric'] else 0)+sum(c['stats']['factor_ops']+c['stats']['solve_ops']+c.get('candidate_ops',0)+c.get('fixed_transpose_ops',0) for c in q['candidate_details']) for q in U),
           symbolic_seconds=sum(q['symbolic_seconds'] for q in U),
           planned_direct_exact_ops=sum(q['direct_exact_ops'] or 0 for q in U),
           planned_boundary_exact_ops=sum(q['boundary_exact_ops'] or 0 for q in U),
           planned_symbolic_updates=sum((q['direct_symbolic_updates'] or 0)+(q['boundary_symbolic_updates'] or 0) for q in U),
           best=z['best'],wire_bytes=[r['wire_bytes'] for r in z['records']])
    print(json.dumps({'structural_benchmark':o}))
assert all(x['records']==out[0]['records'] and x['best']==out[0]['best'] for x in out)
# Actual dense ambiguous occupied rows can make boundary expensive; auto
# still exact against strongest direct reference and chooses by proxy.
S=L.Source((F(1,3),F(1,3),F(1,3)),(F(1,2),F(3,4),F(1,4)),
    (((97,0,F(1,4)),(97,1,F(1,8)),(98,2,F(1,8))),
     ((97,0,F(1,8)),(98,1,F(1,8))),
     ((97,0,F(1,4)),(97,1,F(1,4)),(98,2,F(1,4)))))
opts,_=B.ticket_rows(S,0,8,(None,(97,0),(97,1),(98,2)),{None:4,(98,2):1})
P0=P.literal_program((0,0,0),(0,b'/',1,2,0))
obs=(B.Observation(P0,b'a','prefix',(b'',),F(1,16),F(1,2)),)
a=B.score(tuple((x,) for x in opts),obs);b=B.score(tuple((x,) for x in opts),obs,'independent')
assert a['records']==b['records'] and a['best']==b['best']
print(json.dumps(dict(dense_selector_control={'candidates':len(opts),'backend_counts':dict(Counter(q['backend'] for q in a['moment_stats'])),'auto_seconds':a['total_seconds'],'independent_seconds':b['total_seconds'],'all_exact':True})))
