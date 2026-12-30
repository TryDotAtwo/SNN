"""Certified one-productive-probe portfolio. Python stdlib. Discrete WORK UNITS in tests,
not measured CPU/GPU milliseconds. Native chunk correctness is tested separately.
"""
import itertools,json,time
from functools import lru_cache

def fee(last,arm,switch): return 0 if last==arm else switch
def fixed_num(costs,t,arm,last,switch):
    return (fee(last,arm,switch)+sum(row[arm] for row in costs[t:])) if t<len(costs) else 0

def plan(tapes,switch,hot,probe_charge=0):
    """Finite positive exact tolls; observe the actual billed duration of productive first block.
    Minimax over explicitly named possible full tapes; no fitted prior, no future-tape access.
    """
    assert tapes and tapes[0] and min(switch,probe_charge)>=0
    S=range(len(tapes)); A=range(len(tapes[0][0]))
    def best(choices): return min(choices,key=lambda x:(x[0],x[1]!=hot,x[1]))
    fixed,bf=best([(max(fixed_num(tapes[s],0,a,hot,switch) for s in S),a) for a in A])
    best_probe=None
    for b in A:
        groups={}
        for s in S:
            paid=fee(hot,b,switch)+tapes[s][0][b]
            groups.setdefault(paid,[]).append(s)
        continuation={};ww=0
        for observed,grp in groups.items():
            val,a=best([(max(observed+fixed_num(tapes[s],1,j,b,switch) for s in grp),j) for j in A])
            continuation[observed]=a;ww=max(ww,val)
        item=(ww+probe_charge,b,continuation)
        if best_probe is None or (item[0],b!=hot,b)<(best_probe[0],best_probe[1]!=hot,best_probe[1]):
            best_probe=item
    w,b,cc=best_probe
    if w<fixed:
        return dict(kind='probe',first=b,follow=cc,worst=w,stop_now_worst=fixed,
                    specific_hot_incumbent=max(fixed_num(t,0,hot,hot,switch) for t in tapes))
    return dict(kind='fixed',first=bf,follow={},worst=fixed,stop_now_worst=fixed,
                specific_hot_incumbent=max(fixed_num(t,0,hot,hot,switch) for t in tapes))

def start(v,n,dim,hot,policy,S):
    return dict(version=v,expected_n=n,dim=dim,at=0,counts=[0]*dim,last=hot,spent=0,
                first_seen=None,possible=list(range(S)),p=policy,charged=False)
def resume(state,version,tapes,switch,budget,observe,probe_charge=0):
    """budget is a total authorized cap (including prior consumed credit), not an extra allowance.
    observe(i,a,prev) returns actual (toll, canonical additive integer vector) for a committed item.
    A can-run cap only applies with guaranteed upper tolls covering reality. Atomic work integral.
    For model violation do not claim no overrun; in production validate externally before dispatch.
    """
    if state['version']!=version or budget<state['spent']:raise ValueError('incompatible version or budget')
    n=state['expected_n'];p=state['p'];actions=[]
    if state.get('fault'):return actions
    if not state['charged']:
        charge=probe_charge if p['kind']=='probe' else 0
        if state['spent']+charge>budget:return actions
        state['spent']+=charge;state['charged']=True
    while state['at']<n:
        i=state['at']
        a=(p['first'] if i==0 or p['kind']=='fixed' else p['follow'][str(state['first_seen'])]
           if str(state['first_seen']) in p['follow'] else p['follow'][state['first_seen']])
        last=state['last'];S=state['possible']
        price=lambda s:fee(last,a,switch)+tapes[s][i][a]
        if max(map(price,S))+state['spent']>budget:break # stop before unapproved irrevocable work
        paid,vec=observe(i,a,last)
        survivors=[s for s in S if price(s)==paid]
        state['spent']+=paid # even a failed or out-of-model dispatch consumed its reported service
        if vec is None or len(vec)!=state['dim']:
            state['fault']='invalid block; no progress credited';break
        if i==0:state['first_seen']=paid
        state['possible']=survivors
        state['counts']=[x+y for x,y in zip(state['counts'],vec)]
        state['at']+=1;state['last']=a;actions.append((i,a,paid))
        if not survivors:
            state['fault']='uncovered paid toll; valid block retained; new contract needed';break
    return actions

def clairvoyant(tape,last,switch):
    costs={last:0}
    for row in tape:
        costs={a:min(e+fee(u,a,switch)+v for u,e in costs.items()) for a,v in enumerate(row)}
    return min(costs.values())

def main():
    # Every permutation, no hand-picked winning backend. First window and remaining work count.
    perms=tuple(itertools.permutations((1,2,3)));groups=[]
    for h in range(1,5):  # the no-future case through one more stage than the number of arms
        groups.append(('stationary',h,[(p,)*h for p in perms]))
    groups.append(('independent',3,list(itertools.product(perms,repeat=3))))
    # Outside a stated toll world, charge reality even when it violates the prior promise.
    ts=[[(1,2,3)]*2];pp=plan(ts,0,0)
    bad=start('x',2,1,0,pp,1);resume(bad,'x',ts,0,1,lambda *_:(9,[3]))
    assert bad['spent']==9 and bad['at']==1 and bad['counts']==[3] and bad['fault']
    bad=start('x',2,1,0,pp,1);resume(bad,'x',ts,0,1,lambda *_:(1,None))
    assert bad['spent']==1 and bad['at']==0 and bad['fault']
    hist=[];checks=0
    for typ,h,tapes in groups:
        for sw in range(3*h+1):  # all integer switching tolls through maximal no-switch total
            for charge in (0,1):
                policy=plan(tapes,sw,0,charge);values=[];gaps=[]
                for s,tape in enumerate(tapes):
                    truth=lambda i:(i+1,(i+1)**2) # deterministic test fixture, not claimed CPU work
                    obs=lambda i,a,last:(fee(last,a,sw)+tape[i][a],truth(i))
                    st=start('generation-A',h,2,0,policy,len(tapes))
                    big=3*h+(h+1)*sw+charge
                    acts=resume(st,'generation-A',tapes,sw,big,obs,charge)
                    assert [x[0] for x in acts]==list(range(h))
                    assert st['counts']==list(map(sum,zip(*(truth(i) for i in range(h)))))
                    values.append(st['spent']);gaps.append(st['spent']-clairvoyant(tape,0,sw))
                    # Stop, serialize, restore, resume: every exact cap, including zero, crossing
                    # every point at which the prefix changes. No re-counted or re-billed work.
                    for budget in range(st['spent']+1):
                        sta=start('generation-A',h,2,0,policy,len(tapes))
                        before=resume(sta,'generation-A',tapes,sw,budget,obs,charge)
                        assert sta['spent']<=budget
                        sta=json.loads(json.dumps(sta)); after=resume(sta,'generation-A',tapes,sw,big,obs,charge)
                        assert before+after==acts and sta['counts']==st['counts'] and sta['spent']==st['spent']
                        checks+=1
                assert max(values)==policy['worst']<=policy['stop_now_worst']
                hist.append(dict(model=typ,h=h,switch=sw,probe_overhead=charge,action=policy['kind'],
                    stop=policy['stop_now_worst'],achieved_worst=max(values),worst_gap_to_clairvoyant=max(gaps)))
    print(json.dumps(dict(regime_policy_comparisons=len(hist),hard_budget_resume_checks=checks,
          adaptive_strict_wins=sum(x['action']=='probe' for x in hist),
          example_stationary=[x for x in hist if x['model']=='stationary' and x['h']==4 and x['switch'] in (0,1,3,12) and x['probe_overhead']==0],
          independent_zero_switch=[x for x in hist if x['model']=='independent' and x['switch']==0]),indent=2))
if __name__=='__main__':main()
