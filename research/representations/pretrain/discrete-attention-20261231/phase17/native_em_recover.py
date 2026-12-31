"""Recover the original frozen training decision from numeric log and saved CPs.
Only for original runner's np.bool_ JSON serialization error before DEV.
No refit, no checkpoint choice by DEV.
"""
import ast,re,json,hashlib,time,pathlib
from native_em import nested,load_docs,split,score,proposals
from mixed_native_deploy import unpack
p=pathlib.Path('native_em.log');s=p.read_text()
if 'Object of type bool is not JSON serializable' not in s:raise RuntimeError('original fit has not failed at freeze serialization')
assert not pathlib.Path('native_em_result.json').exists()
rows=[]
for x in s.splitlines():
    if x.startswith('step '):
        x=re.sub(r'np\.float64\(([^)]+)\)',r'\1',x[5:]).replace('np.True_','True').replace('np.False_','False')
        rows.append(ast.literal_eval(x))
assert rows
I=next(x for x in s.splitlines() if x.startswith('initial '))
i=ast.literal_eval(I[8:I.index('}')+1])
v=[x for x in rows if x['accepted']]
def cp(name):
    w=pathlib.Path(name+'.bin').read_bytes()
    return dict(wire=len(w),sha=hashlib.sha256(w).hexdigest(),name=name),w
u,wu=cp('EM_off');a,wa=cp('EM_initial');b,wb=cp('EM_trained')
assert a==i
if v:assert b['sha']==v[-1]['sha'] and b['wire']==v[-1]['wire']
else:assert b['sha']==a['sha']
frozen=dict(off=u,initial=a,trained=b,trail=rows,recovery='original JSON bool serialization failed before DEV; replay-free reconstruction of immutable saved CP + logged decision')
pathlib.Path('native_em_freeze.json').write_text(json.dumps(frozen,indent=2))
print('FROZEN',frozen,flush=True)
t=time.perf_counter()
B0=unpack(wa)[0][0];B,a,b,o,A,O=unpack(wb);B=B[0];S=tuple(O.delimiters)
V=[(s,d) for s,d in load_docs() if split(d)!=0 and nested(d)==0]
aw=pathlib.Path('gsm_joint.bin').read_bytes();cw=pathlib.Path('gsm_compose.bin').read_bytes();ow=pathlib.Path('record_offer.bin').read_bytes()
VE=[proposals(d,aw,cw,ow) for s,d in V]
result=dict(freeze=frozen,off=score(V,VE,B0,S,False),initial=score(V,VE,B0,S),trained=score(V,VE,B,S),eval_seconds=time.perf_counter()-t,fit_seconds=rows[-1]['time'])
pathlib.Path('native_em_result.json').write_text(json.dumps(result,indent=2))
print('RESULT',result,flush=True)
