"""One authorized DMath external authored-expression conditional composition evaluation.
No TEST content inspected before immutable checkpoint verification.
No gold answer or computed intermediate ever enters model input.
"""
import json,hashlib,urllib.request,math,re,time
from fractions import Fraction as F
from functools import lru_cache
from collections import Counter,defaultdict
from pathlib import Path
from learned_composition_deploy import Chain
from learned_composition import chains,Native,AI
from learned_composition_fit import modal
from mixed_native_deploy import unpack
from native_em import load_docs
TEST_URL='https://raw.githubusercontent.com/JiwooKimAR/dmath/149a7403619ac1bd6ed10f50694ad82699d5cc03/dataset/test.json'
BLOB='de4cefa486ff0bed6c89612e0e31d476c248c1a8'
EXPECTED={
 'modal0':(240,'5e0d68cd8fe03f80b3764f72dcf3a069a2e7cd12f6ceaccf4a8ae6fe12c5a37e'),
 'stoch0':(243,'031ef7573c29cf1188ba4eefcd37a21e2c01720927d4f1cec39d2248d591576d'),
 'last_pair':(243,'2053e9ba9e415d3a3d00893907407655ab281b017d2517719c94b81f3057f435'),
 'copy0':(18,'7542bf36b445248d7ef84ae1833d8582a44c550e821b7a2cb208dc1420fe8f73'),
 'copym1':(19,'c124d07e254d0bbcc014005460c5cd742502eb7aa0d26ea843d3ce66e467370b'),
 'base':(894435,'abb5b96ebca9ab1e9230779d6bb80b8256be70769d7693c69f22ea08086a7614')}
NUM=re.compile(r'[0-9]+(?:\.[0-9]+)?\Z')
PUB=re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]+)?|[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+/[0-9]+)\Z')
OPS={'[OP_ADD]','[OP_SUB]','[OP_MUL]','[OP_DIV]'}
ADD='[OP_ADD]'
def parse(s):
 if not isinstance(s,str):return None
 stack=[]
 for z in s.split():
  if z in OPS:
   if len(stack)<2:return None
   b=stack.pop();a=stack.pop();stack.append((z,a,b))
  elif z.startswith('[OP_'):return None
  else:stack.append(z)
 return stack[0] if len(stack)==1 else None
def pure(t):
 if isinstance(t,str):return (t.encode('ascii'),) if NUM.fullmatch(t) else None
 if t is None or t[0]!=ADD:return None
 a=pure(t[1]);b=pure(t[2]);return a+b if a is not None and b is not None else None
def maximal(t):
 # Maximal pure-add subtree with >=3 original numeric literal operands.
 w=pure(t)
 if w is not None and len(w)>=3:yield w;return
 if isinstance(t,tuple):
  yield from maximal(t[1]);yield from maximal(t[2])
def published(x):
 s=str(x).strip()
 if not PUB.fullmatch(s):return None
 try:return F(s.replace(',',''))
 except (ValueError,ZeroDivisionError):return None
def canonical(x):
 assert x>=0
 n=x.numerator;d=x.denominator;k=0;u=1
 while u%d:u*=10;k+=1
 s=str(n*u//d).rjust(k+1,'0')
 return (s if not k else (s[:-k]+'.'+s[-k:]).rstrip('0').rstrip('.')).encode('ascii')
def lq(x):return math.log(x.numerator)-math.log(x.denominator) if x else -math.inf
def load_models():
 W={}
 for k,(n,h) in EXPECTED.items():
  file='EM_initial.bin' if k=='base' else 'learned_composition_'+k+'.bin'
  w=Path(file).read_bytes();assert (len(w),hashlib.sha256(w).hexdigest())==(n,h),k;W[k]=w
 C={k:Chain(W[k]) for k in ('modal0','stoch0','last_pair')}
 assert C['modal0'].gate==218 and C['stoch0'].gate==190 and C['last_pair'].gate==2 and C['stoch0'].threshold==46656
 # Actual FIT-selected copy/literal controls zero gate -> identical OFF law.
 # Check result manifest and all frozen CP digests before data.
 R=json.load(open('learned_composition_result.json'));r={x['arm']:x for x in R['arms']}
 assert r['copy0']['gate']==r['copy-1']['gate']==r['literal']['gate']==r['off']['gate']==0
 assert R['winner']['sha']==EXPECTED['modal0'][1]
 return W,C,unpack(W['base'])[0][0]

def run():
 start=time.monotonic();W,C,B=load_models();model=C['modal0'].F;marker=bytes([model.marker])
 @lru_cache(maxsize=4096)
 def base(h):
  n,z,c=B[0,0];out=[F(2*c.get(y,0)+1,2*n+256) for y in range(256)]
  for m in range(1,min(4,len(h))+1):
   r=B.get((m,int.from_bytes(h[-m:],'big')))
   if r:
    a,b,c=r;out=[(c.get(y,0)+b*v)/(a+b) for y,v in enumerate(out)]
  assert sum(out)==1
  return tuple(out)
 def pbase(h,y):return base(h[-4:])[y]
 def base_word(h,w):
  p=F(1)
  for y in w:p*=pbase(h,y);h=(h+bytes([y]))[-4:]
  return p
 # Compare exact/canonical operand tuples to all original GSM TRAIN chains;
 # other training sources irrelevant to numeric interface. Not used for model.
 seen=set();seenval=set()
 for src,d in load_docs():
  if src!=0:continue
  for p,w in chains(model,d):
   seen.add(w);seenval.add(tuple(F(x.decode()) for x in w))
 print('CP_FREEZE_VERIFIED',json.dumps(EXPECTED),'GSM chain overlap sets',len(seen),len(seenval),flush=True)
 req=urllib.request.Request(TEST_URL,headers={'User-Agent':'Independent research evaluator'})
 with urllib.request.urlopen(req,timeout=60) as f:raw=f.read()
 assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==BLOB
 dig=hashlib.sha256(raw).hexdigest();D=json.loads(raw);rows=list(D.values()) if isinstance(D,dict) else D
 assert len(rows)==2079
 print('SOURCE_VERIFIED',len(raw),dig,'docs',len(rows),flush=True)
 arms=['off','last_pair','modal0','stoch0']
 cohorts=defaultdict(lambda:dict(cases=0,docs=set(),answer_bytes=0,exact_overlap=0,canonical_overlap=0,stoch_exact=0,modal_cycle=0,arms={k:Counter() for k in arms}))
 parsed=full=pubvalid=pubagree=0;secondary=0;seen_docs=set();fallbacks=Counter();casecache={}
 def evaluate(w):
  p=b'<<'+b'+'.join(w)+b'=';target=sum((F(x.decode()) for x in w),F(0));want=canonical(target)+marker
  assert all(c.source(p)==w for c in C.values())
  # Evaluation cap is generic input byte length+operand separators+marker,
  # no target quantity/length passed to predictor. Stop at first nonnumeric.
  cap=sum(map(len,w))+len(w)
  bp=base_word(p,want)
  native={};gs={'off':F(0)}
  for k,c in C.items():
   native[k]=lru_cache(None)(c.make(w));gs[k]=F(c.gate,256)
  native['off']=lambda r:F(0)
  support=tuple(y for y in AI if y<256)+(model.marker,)
  res={}
  for k in arms:
   g=gs[k];N=native[k];Q=(1-g)*bp+g*N(want);assert Q>0
   r=b'';Bprefix=F(1);terminated=False
   for _ in range(cap):
    v=base((p+r)[-4:])
    # Outside native support, all weights share identical zero native term.
    best0=max(range(256),key=lambda y:(v[y],-y));cand=sorted(set(support+(best0,)))
    y=max(cand,key=lambda y:((1-g)*Bprefix*v[y]+g*N(r+bytes([y])),-y))
    Bprefix*=v[y];r+=bytes([y])
    if y==model.marker:terminated=True;break
    if y not in AI:break
   scalar=None
   if terminated:
    s=r[:-1].decode('ascii',errors='ignore')
    if NUM.fullmatch(s):scalar=F(s)
   res[k]=dict(nll=-lq(Q),raw_exact=r==want,scalar_exact=scalar==target if scalar is not None else False,
     terminated=terminated,cap_reached=(len(r)==cap and not terminated),native_complete_probability=float(N(want)) if g else 0.)
  return dict(target=target,n=len(want),exact_overlap=w in seen,canonical_overlap=tuple(F(x.decode()) for x in w) in seenval,
    exact_stoch=C['stoch0'].eligible(w),modal_cycle=modal(model,w,False) is None,arms=res)
 def add(tag,di,w,R):
  c=cohorts[tag];c['cases']+=1;c['docs'].add(di);c['answer_bytes']+=R['n'];c['exact_overlap']+=R['exact_overlap'];c['canonical_overlap']+=R['canonical_overlap'];c['stoch_exact']+=R['exact_stoch'];c['modal_cycle']+=R['modal_cycle']
  for k,v in R['arms'].items():
   for z,a in v.items():c['arms'][k][z]+=a
 for di,row in enumerate(rows):
  t=parse(row.get('solution_abst_en'));parsed+=t is not None
  w=pure(t)
  if w is not None and len(w)>=3:
   full+=1;R=casecache.get(w)
   if R is None:R=evaluate(w);casecache[w]=R
   add('primary_all',di,w,R);add('primary_novel_canonical' if not R['canonical_overlap'] else 'primary_seen_canonical',di,w,R);add('primary_arity_'+str(len(w)),di,w,R)
   a=published(row.get('answer_en'));pubvalid+=a is not None;pubagree+=a is not None and a==R['target']
  # Secondary maximal pure-add subtrees in mixed expressions only, so
  # primary documents not duplicated in secondary headline.
  elif t is not None:
   for v in maximal(t):
    secondary+=1;seen_docs.add(di);R=casecache.get(v)
    if R is None:R=evaluate(v);casecache[v]=R
    add('secondary_all',di,v,R);add('secondary_novel_canonical' if not R['canonical_overlap'] else 'secondary_seen_canonical',di,v,R);add('secondary_arity_'+str(len(v)),di,v,R)
  if (di+1)%500==0:print('progress',di+1,'primary',full,'secondary',secondary,'unique case',len(casecache),'seconds',time.monotonic()-start,flush=True)
 out={}
 for k,v in cohorts.items():
  w=dict(v);w['docs']=len(v['docs'])
  for a,h in w['arms'].items():
   h['conditional_bpb']=h['nll']/(w['answer_bytes']*math.log(2))
   h['raw_gain_vs_off_nats']=w['arms']['off']['nll']-h['nll']
  out[k]=w
 return dict(source_url=TEST_URL,blob_sha1=BLOB,source_sha256=dig,source_bytes=len(raw),docs=len(rows),parseable_fourop_postfix=parsed,
  primary_eligible=full,primary_published_valid=pubvalid,primary_published_agrees=pubagree,secondary_eligible_subtrees=secondary,secondary_docs=len(seen_docs),
  unique_operand_tuples_scored=len(casecache),frozen=EXPECTED,cohorts=out,
  aliases={'copy0':'off (frozen gate0)','copy-1':'off (frozen gate0)','literal':'off (frozen gate0)','known_sum_oracle':'reference only, not a learned arm'},
  seconds=time.monotonic()-start,scope='external authored abstract expression provided, evaluator renders ordered literal pure-add chain; not Q-only or naturally authored raw trace distribution; model receives raw prefix only, no intermediate answers')
if __name__=='__main__':print('RESULT',json.dumps(run(),indent=2))
