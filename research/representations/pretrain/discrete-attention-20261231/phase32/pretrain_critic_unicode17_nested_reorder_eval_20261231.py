"""Independent one-shot nested Unicode17 reorder diagnostic.
Prior-FIT-only, no official source GET or reserve access.
All 10 immutable arms; aggregate-only results.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from functools import lru_cache
import json,hashlib,base64,math,time,resource,sys
from pathlib import Path
import critic_unicode17_nested_reorder_split as L
import pretrain_native_shared_normalizer_deploy_20261231 as D
import pretrain_native_learned_reorder_deploy_20261231 as S
from pretrain_native_shared_normalizer_cert_20261231 import exactcmp
from gsm_raw_arithmetic import basefit
from gsm_arithmetic_deploy import packbase,unpackbase

LN2=math.log(2)
H=lambda x:hashlib.sha256(x).hexdigest()
def fields(d):
    f=d.split(b';',5)
    assert len(f)==6 and len(f[0].split())>0
    return tuple(f[:5])
def logf(x):
    return math.log(x.numerator)-math.log(x.denominator)
class Base:
    def __init__(self,B,n):self.B=B;self.n=n
    def p(self,prefix,y):return self.p0(prefix[-self.n:],y)
    @lru_cache(maxsize=262144)
    def p0(self,h,y):
        n,z,C=self.B[0,0];p=F(2*C.get(y,0)+1,2*n+256)
        for k in range(1,len(h)+1):
            row=self.B.get((k,int.from_bytes(h[-k:],'big')))
            if row:
                n,z,c=row;p=(c.get(y,0)+z*p)/(n+z)
        return p
    @lru_cache(maxsize=65536)
    def best(self,h):
        n,z,C=self.B[0,0];num=[2*C.get(y,0)+1 for y in range(256)];den=2*n+256
        for k in range(1,len(h)+1):
            row=self.B.get((k,int.from_bytes(h[-k:],'big')))
            if row:
                n,z,c=row;num=[z*a+den*c.get(y,0) for y,a in enumerate(num)];den*=n+z
        i=max(range(256),key=num.__getitem__);assert sum(num)==den
        return i,F(num[i],den)

def factor(atom,target,q):
    if atom is None:return F(1)
    y,g=atom;g=F(g,256)
    return 1-g+g*(1/q if y==target else 0)

def greedy_field(model,closed,b):
    # Exact bytewise greedy for one field, with no target input.
    prefix=b';'.join(closed)+b';'
    offer=model.mode(closed)
    if offer is not None:
        atom,g=offer;atom+=b';';g=F(g,256)
        # Any matching prefix makes posterior of atom at least initial gate.
        if g>F(1,2):return atom[:-1],'majority_atom'
    else:atom=None
    q=F(1);s=bytearray();seen=set();steps=0
    while True:
        h=(prefix+bytes(s))[-b.n:]
        if atom is None:
            # Fixed base finite state, same within-field context repeats:
            # no delimiter in the intervening cycle => never terminates.
            if h in seen:return None,'base_cycle'
            seen.add(h)
        y,p=b.best(h)
        if atom is not None:
            a=atom[len(s)];a0=g/(g+(1-g)*q)
            pbest=(1-a0)*p
            pa=a0+(1-a0)*b.p0(h,a)
            if y==a or pa>pbest or (pa==pbest and a<y):y=a
            if y==a:q*=b.p0(h,y)
            else:atom=None
        steps+=1
        if y==59:return bytes(s),('exact_mixture' if offer else 'base')
        s.append(y)

def rollout(model,source,b):
    closed=(source,);status=[]
    for j in range(1,5):
        y,s=greedy_field(model,closed,b);status.append(s)
        if y is None:break
        closed=closed+(y,)
    return closed[1:],status

def lexical_stratum(f,vocab):
    return 'all_fit_tokens' if all(x in vocab for x in f[0].split()) else 'first_input_oov'
def size_stratum(n):return '1' if n==1 else '2' if n==2 else '3+'
def length_delta(a,b):
    return 'expand' if b>a else 'contract' if b<a else 'same'
def plain(c):
    return dict(c)
def reorder_stratum(model,f,j,vocab):
    p=model.P.get(j)
    if j not in model.sorters or p is None:return ('no_selected_sorter',)
    x=tuple(f[p.source].split())
    z=D.expand(x,model.M[p.map])[0] if p.map>=0 else x
    y=tuple(f[j].split())
    s='presort_identical' if z==y else 'presort_permutable_mismatch' if Counter(z)==Counter(y) else 'presort_incompatible'
    v='presort_all_fit_tokens' if all(a in vocab for a in z) else 'presort_oov'
    return s,v

def measure(M,B,docs,fitvocab,arm_bytes):
    N={k:defaultdict(Counter) for k in M};SA={k:Counter() for k in M}
    FL={k:defaultdict(Counter) for k in M};gains={k:[] for k in M}
    laws={k:{j:[] for j in range(1,5)} for k in M}
    base_losses=[];paired=defaultdict(Counter);base_field_nll=Counter();allb=0;full_obs=0
    for d in docs:
        f=fields(d);allb+=len(d);full_obs+=1
        p=[B.p(d[:i],y) for i,y in enumerate(d)]
        lp=[-logf(q) for q in p];base_losses.append(math.fsum(lp))
        first=lexical_stratum(f,fitvocab);n=size_stratum(len(f[0].split()))
        fprobs={};bp=len(f[0])+1
        C0={j:reorder_stratum(M['shared_rank'],f,j,fitvocab) for j in range(1,5)}
        for j in range(1,5):
            ep=bp+len(f[j])+1;assert d[bp:ep]==f[j]+b';'
            q=math.prod(p[bp:ep]);fprobs[j]=q;bp=ep;base_field_nll[j]+= -logf(q)
        ratios={}
        for k,model in M.items():
            z=F(1);T=SA[k];allhit=True
            for j in range(1,5):
                atom=model.mode(f[:j]);a=factor(atom,f[j],fprobs[j]);z*=a;laws[k][j].append(a)
                gl=logf(a);t=f[j].split();r=f[j-1].split()
                strata=('all',first,'first_length_'+n,'target_length_'+size_stratum(len(t)),
                  'adjacent_length_'+length_delta(len(r),len(t)),*C0[j])
                for s in strata:
                    C=N[k][str(j)+'/'+s];C['count']+=1;C['gain_nat']+=gl
                    if atom is not None:
                        C['active']+=1;hit=atom[0]==f[j];C['exact_raw']+=hit
                        C['exact_token_sequence']+=atom[0].split()==t
                        C['matched_position_tokens']+=sum(a==b for a,b in zip(atom[0].split(),t))
                    else:hit=False
                    C['target_tokens']+=len(t)
                allhit&=hit
            T['raw_rows']+=1;T['all_four_teacher_mode_exact']+=allhit
            ratios[k]=z;gains[k].append(logf(z))
        for k,model in M.items():
            gen,stat=rollout(model,f[0],B);nfin=len(gen);C=FL[k]
            keys=('all',first,'first_length_'+n)
            for key in keys:
                T=C[key];T['rows']+=1;T['completed_four']+=nfin==4
                T['all_four_exact_raw']+=nfin==4 and gen==f[1:]
                T['all_four_exact_tokens']+=nfin==4 and tuple(x.split() for x in gen)==tuple(x.split() for x in f[1:])
                for j in range(1,5):
                    t=C[key+'/role'+str(j)];t['rows']+=1;t['completed']+=j<=nfin
                    t['exact_raw']+=j<=nfin and gen[j-1]==f[j]
                    t['exact_tokens']+=j<=nfin and gen[j-1].split()==f[j].split()
                for s in stat:T['steps_'+s]+=1
        a=ratios['shared_rank']
        for k,z in ratios.items():
            if k=='shared_rank':continue
            paired[k]['rank_win' if a>z else 'control_win' if a<z else 'tie']+=1
    basenll=math.fsum(base_losses);A={}
    for k in M:
        g=math.fsum(gains[k]);cost=arm_bytes[k]*8*LN2
        A[k]=dict(full_nll_nat=basenll-g,bpb=(basenll-g)/(allb*LN2),raw_gain_nat=g,
          wire_bytes=arm_bytes[k],wire_price_nat=cost,standalone_net_nat=g-cost,
          teacher=dict(SA[k]),roles={j:dict(c) for j,c in N[k].items()},free={j:dict(c) for j,c in FL[k].items()})
    certs={}
    for k in M:
        if k=='shared_rank':continue
        yes,cert=exactcmp(laws['shared_rank'],laws[k],8*(arm_bytes['shared_rank']-arm_bytes[k]))
        certs[k]=dict(strict_rank_priced_better=bool(yes),certificate=cert)
    return dict(records=full_obs,bytes=allb,base_full_nll_nat=basenll,base_bpb=basenll/(allb*LN2),
      base_field_nll_nat={str(j):x for j,x in base_field_nll.items()},paired_rank_vs={k:dict(v) for k,v in paired.items()},arms=A,exact_priced_rank_vs=certs)

def main():
    t=time.perf_counter();root=Path(sys.argv[1]);fr=json.loads((root/'freeze.json').read_text())
    assert fr['selected']=='shared_rank' and fr['strongest_no_rank']=='shared_literal' and fr['matched_pair']=='shared_pair'
    manifest=json.loads(Path('unicode17_reorder_nested_manifest.json').read_text())
    assert fr['fit_sha_len8le']==manifest['fit']['sha_len8le'] and fr['mask_sha']==manifest['mask_sha']
    FIT=[base64.b64decode(s,validate=True) for s in json.loads(Path('unicode17_reorder_nested_fit.json').read_text())['docs_base64']]
    assert len(FIT)==fr['fit_records'] and L.digest(FIT)==fr['fit_sha_len8le']
    M={};arm_bytes={};shas={};wires=json.loads((root/'wires.json').read_text())
    assert set(fr['arms'])==set(wires)
    for key,a in fr['arms'].items():
        w=bytes.fromhex(wires[key]);assert len(w)==a['bytes'] and H(w)==a['sha']
        M[key]=S.Model(w);shas[key]=H(w);arm_bytes[key]=len(w)
    B0=basefit(FIT,4);w=packbase(B0,4);assert len(w)==fr['base_bytes'] and H(w)==fr['base_sha']
    B,order=unpackbase(w);assert B==B0 and order==4
    b=Base(B,order);fitvocab={x for d in FIT for f in fields(d) for x in f.split()}
    checks=0
    for d in FIT[:4]:
        f=fields(d)
        for model in M.values():
            z=F(1);p=len(f[0])+1
            for j in range(1,5):
                e=p+len(f[j])+1;z*=factor(model.mode(f[:j]),f[j],math.prod(b.p(d[:i],d[i]) for i in range(p,e)));p=e
            assert z==model.evidence(d,b.p);checks+=1
    print(json.dumps(dict(phase='verified_before_nested_diag',base_sha=H(w),arms=shas,FIT_checks=checks,
      wall_s=time.perf_counter()-t)),flush=True)
    if len(sys.argv)>2 and sys.argv[2]=='verify':return
    # One authorized nested diagnostic access; no external source or old reserve.
    parent=[base64.b64decode(s,validate=True) for s in json.loads(Path('unicode17_normalization_fit.json').read_text())['docs_base64']]
    FF,R,meta=L.split(parent);assert FF==FIT and meta==manifest
    assert len(R)==fr['diagnostic_records'] and L.digest(R)==fr['diagnostic_sha_len8le']
    result=measure(M,b,R,fitvocab,arm_bytes)
    result.update(parent_fit_sha_len8le=meta['parent_fit_sha_len8le'],mask_sha=meta['mask_sha'],
      diagnostic_sha_len8le=meta['diagnostic']['sha_len8le'],diagnostic_components=meta['diagnostic_components'],
      fit_sha_len8le=meta['fit']['sha_len8le'],base_sha=H(w),base_bytes=len(w),arm_shas=shas,fit_checks=checks,
      fit_unique_raw_tokens=len(fitvocab),evaluator_source_sha=H(Path(__file__).read_bytes()),
      freeze_note_sha=H((root/'freeze.json').read_bytes()),wall_s=time.perf_counter()-t,
      maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      numerical_scope='exact rational normalized factors and exact selected-price certificate; displayed logs are floating evaluations',
      free_scope='unrestricted deterministic bytewise greedy to four complete semicolon fields or provable base-context cycle; observed first field only',
      reorder_strata='fixed selected shared-rank pre-sort expanded-token multiset relative to observed target, evaluator only; all arms same cohort',
      source_scope='new nested conditional split of previously used FIT, no official reserve access and no source fetch')
    print(json.dumps(dict(phase='final',records=result['records'],bytes=result['bytes'],arms={k:{x:v[x] for x in ('bpb','raw_gain_nat','standalone_net_nat','teacher')}|{'free_all':v['free']['all']} for k,v in result['arms'].items()},paired=result['paired_rank_vs'],wall_s=result['wall_s']),sort_keys=True),flush=True)
    (root/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True))
if __name__=='__main__':main()
