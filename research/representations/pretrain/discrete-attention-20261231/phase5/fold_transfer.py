"""Prospectively fixed non-final transfer suite. No fitting or model revision here.
Fresh independent seeds and complete counterfactual orbit groups. See preregistration.
"""
import base64,collections,copy,hashlib,itertools,json,math,random,sys,time
from dataclasses import dataclass
import factorbench as f
def groups(split,n,cap):
    out=[];used=0;j=0
    while True:
        q=f.group(split,j,n);z=sum(len(e.raw) for e in q)
        if used+z>cap:return out
        out.append(q);j+=1;used+=z

def digest(qs):
    hh=hashlib.sha256()
    for q in qs:
        for e in q:hh.update(len(e.raw).to_bytes(8,'big'));hh.update(e.raw)
    return hh.hexdigest()


import record_fold_deploy as dep
@dataclass(frozen=True)
class Ex:
    p:bytes;y:bytes;aa:tuple
    @property
    def raw(self):return self.p+self.y
def fresh(L,group,n=3):
    rng=random.Random(int.from_bytes(hashlib.sha256(f'snn-fold-depth-external-v1:{group}:{n}:{L}'.encode()).digest(),'big'))
    pool=f.ids('development',2);s=rng.sample(pool,(L+1)*n+L);A=[s[i*n:(i+1)*n] for i in range(L+1)];R=s[(L+1)*n:]
    order=list(itertools.product(range(L),range(n)));rng.shuffle(order);qs=[]
    for flags in itertools.product(range(2),repeat=(1 if L==1 else 2)):
        def shift(j,i):
            b=(flags[0] if j==0 else flags[1] if j==L-1 and L>1 else 0)
            return 1-i if b and i<2 else i
        facts=''.join(' '.join((A[j][i],R[j],A[j+1][shift(j,i)]))+'\n' for j,i in order)
        p=facts+' '.join([A[0][0],*R,'?'])+'\n';opts=tuple((v+'\n').encode() for v in A[-1][:2]);q=Ex(p.encode(),opts[sum(flags)%2],opts);qs.append(q)
    assert len({tuple(sorted(collections.Counter(a.p).items())) for a in qs})==1 and len({a.p for a in qs})==len(qs)
    # Reference world answer checked by independent reading of raw facts after generation.
    for e in qs:
        *rows,query=e.p.decode().strip().split('\n');db={}
        for row in rows:
            k,r,v=row.split(' ');db[k,r]=v
        a,*rs,mark=query.split(' ');assert mark=='?'
        for r in rs:a=db[a,r]
        assert (a+'\n').encode()==e.y
    return qs
def fresh_groups(L,cap):
    g=[];used=0
    for j in itertools.count():
        q=fresh(L,j);b=sum(len(e.raw) for e in q)
        if used+b>cap:return g
        g.append(q);used+=b
def clone(d):
    v=copy.copy(d);v.hist=list(d.hist);v.mem=dict(d.mem);v.row=bytearray(d.row);return v
def run(bg,model,groups,cap,depthcap):
    bgvec={};bgmode={}
    def stats(d):
        key=tuple(d.hist)
        if key not in bgvec:
            law=tuple(dep.bgp(bg,d.hist,b) for b in range(256));bgvec[key]=math.fsum(law);bgmode[key]=max(range(256),key=law.__getitem__)
        a=bgmode[key];x=a
        if d.target is not None:
            b=d.target[d.offset]
            if d.prob(b)>d.prob(a) or (d.prob(b)==d.prob(a) and b<a):x=b
        if hasattr(d,"lc"): copy_prob,base_prob=math.exp(d.lc),math.exp(d.lb)
        else: copy_prob,base_prob=d.alpha,1-d.alpha
        mass=base_prob*bgvec[key]+(copy_prob if d.target is not None else 0)
        return x,mass
    cnt=collections.Counter();depths=collections.Counter();L=A=CE=sg=pt=pl=0.;mx=0.
    for group in groups:
        w=g=0
        for e in group:
            dec=dep.Decoder(bg,model,depth_cap=depthcap);lp=math.fsum(dec.observe(x) for x in e.p);d=dec.read_depth;depths[str(d)]+=1
            cnt['active_at_answer_start']+=dec.target is not None
            vals=[]
            for y in e.aa:
                tmp=clone(dec);vals.append(math.fsum(tmp.observe(x) for x in y))
            j=e.aa.index(e.y);t=vals[j]-vals[1-j];CE+=max(0.,-t)+math.log1p(math.exp(-abs(t)));sg+=t
            win=(e.aa[0] if vals[0]>vals[1] else e.aa[1] if vals[1]>vals[0] else min(e.aa));w+=win==e.y
            L-=lp+vals[j];A-=vals[j];pt+=math.exp(vals[j]);pl+=sum(map(math.exp,vals));cnt['raw_bytes']+=len(e.raw);cnt['answer_bytes']+=len(e.y);cnt['n']+=1
            tmp=clone(dec);pred=b''
            for _ in range(cap):
                x,total=stats(tmp);mx=max(mx,abs(total-1))
                if cnt['n']==1:
                    vec=tmp.vec();assert max(range(256),key=vec.__getitem__)==x and abs(math.fsum(vec)-total)<1e-12
                pred+=bytes([x]);tmp.observe(x)
                if x==10:break
            cnt['greedy_prefix_correct']+=pred.startswith(e.y[:-1]);cnt['greedy_complete']+=pred==e.y;cnt['greedy_LF']+=pred.endswith(b'\n');g+=pred==e.y
        cnt['rank_correct']+=w;cnt['rank_all_members_correct']+=w==len(group);cnt['greedy_all_members_correct']+=g==len(group);cnt['orbit_groups']+=1
    n=cnt['n'];return dict(counts=dict(cnt),depths_at_prompt_end=dict(depths),full_bpb=L/cnt['raw_bytes']/math.log(2),answer_bpb=A/cnt['answer_bytes']/math.log(2),binary_choice_bits=CE/n/math.log(2),mean_signed_logit=sg/n,mean_unconstrained_gold_string_prob=pt/n,mean_unconstrained_legal_string_prob=pl/n,normalization_max_abs_on_visited_greedy_states=mx)
def main(pack,name=None):
    start=time.perf_counter();blob=base64.b64decode(pack['checkpoint_base64']);bg,model=dep.unpack(blob);configs={name:(model,None)} if name else {'fold':(model,None),'disable_depth_gt1':(model,1),'background':(None,None)}
    tr=groups('train',2,65536);cap=max(len(line) for qq in tr for e in qq for line in e.raw.splitlines(True))
    G={f'used_n{n}_L2':groups('development',n,65536) for n in [2,4]}
    G.update({f'fresh_n3_L{L}':fresh_groups(L,65536) for L in [1,2,3]})
    out={}
    for group,qs in G.items():
        out[group]=dict(digest=digest(qs),metrics={k:run(bg,m,qs,cap,L) for k,(m,L) in configs.items()})
    print(json.dumps(dict(checkpoint_sha256=hashlib.sha256(blob).hexdigest(),greedy_cap=cap,results=out,wall_s=time.perf_counter()-start,final_opened=False,fresh_role_arity_depth_grid_fixed_before_open=True),indent=2))

if __name__=='__main__':
    p=json.load(open(sys.argv[1]))
    if len(sys.argv)>2:
        one=json.load(open(sys.argv[2]));old=base64.b64decode(p['checkpoint_base64']);bg,_=dep.unpack(old)
        p={'checkpoint_base64':base64.b64encode(dep.pack(bg,bytes.fromhex(one['wire_hex']))).decode()}
        main(p,'independently_trained_one_read')
    else:main(p)
