# Independent checks: direct byte ranges & ordinary Python dictionaries vs compiled operator.
from raw_relations import *
import json, random, itertools
def check():
    rng=random.Random(7299)
    C=Content();byval={};byid={};checks=0
    for _ in range(52):
        C.push(rng.randrange(3));t=len(C.raw)
        for i in range(t+1):
            for j in range(i,t+1):
                v=bytes(C.raw[i:j]);z=C.key(i,j)
                assert byval.setdefault(v,z)==z and byid.setdefault(z,v)==v;checks+=1
    # Past content can first be interned from a later run, then reencountered in an earlier replay.
    z=Content();[z.push(b) for b in b"Cat!!Cat"];old=z.key(5,8);assert z.key(0,3)==old and z.reps[old]==(0,3)
    B=Banks();known={};D={(0,()):0};stable=0
    refs=[(0,{})]
    def apply(r,d,edge,v):
        new=B.edit(r,*edge,v);dd=dict(d)
        if v is None:dd.pop(edge,None)
        else:dd[edge]=v
        ext=tuple(sorted(dd.items()));assert known.setdefault(ext,new)==new
        for (rel,src),vv in dd.items():assert B.get(new,rel,src)==vv
        return new,dd
    for _ in range(2000):
        r,d=rng.choice(refs);edge=(rng.randrange(5),rng.randrange(6));v=rng.choice([None,0,1,2])
        new,dd=apply(r,d,edge,v);refs.append((new,dd))
        sh=list(dd.items());rng.shuffle(sh);other=0
        for (rel,src),vv in sh:other=B.edit(other,rel,src,vv)
        assert other==new;stable+=1
    cfg=json.loads(json.dumps(SAMPLE_TWO_HOP))
    doc=b"A r B X B s Cat X s r A Cat";mk=RawRelations(cfg);s=mk.initial();pred=[]
    for x in doc: s,e=mk.step(s,x,(256,256));pred.append(e)
    assert [next(i for i,g in p if i is not None) for p in pred[-3:]]==list(b"Cat")
    # Direct fixture replays texts using byte strings as keys, not span code or trie oracle.
    def slow(doc,cfg):
        h=[];D={};partial=b'';out=[];W=cfg['writes'];R=cfg['read'];sep=bytes(cfg['delimiters'])
        def ev(e):
            if e[0]=='h':return h[e[1]] if e[1]<len(h) else None
            if e[0]=='t':return ('tag',e[1])
            rel,src=ev(e[1]),ev(e[2]);return D.get((rel,src))
        for x in doc:
            ref=ev(R);y=ref[len(partial)] if isinstance(ref,bytes) and len(partial)<len(ref) and ref.startswith(partial) else None
            out.append(y)
            if x not in sep:partial+=bytes([x]);continue
            if not partial:continue
            h.insert(0,partial);partial=b''
            edits=[tuple(map(ev,w)) for w in W]
            for src,rel,dst in edits:
                if src is not None and rel is not None and dst is not None:D[(rel,src)]=dst
        return out
    refs=[]
    tok=[b'A',b'B',b'C',b'r',b's',b'Cat',b'Cats',b'CCC',b'']
    for k in range(40):
        doc=b' '.join(rng.choice(tok) for _ in range(120))
        for cc in [cfg,dict(cfg,read=['g',['t',3],['h',0]],writes=[[['h',1],['t',3],['h',0]]]),
                dict(cfg,delimiters=[32,67],writes=[[['h',2],['h',1],['h',0]],[['h',0],['t',2],['g',['h',1],['h',2]]]])]:
            m=RawRelations(cc);s=m.initial();to=[];states=[];pr=r2=256;dslow=slow(doc,cc)
            for t,x in enumerate(doc):
                states.append((s,pr,r2));p=m.emissions(s,(pr,r2));y=next((v for v,g in p if v is not None),None)
                to.append(y);s=m.transitions(s,x,(pr,r2))[0][0];r2,pr=pr,x
            assert to==dslow
            for t in range(len(doc)-1,-1,-1):
                s,pr,r2=states[t]
                assert m.emission_byte(s)==dslow[t]
                assert m.transitions(s,doc[t],(pr,r2))[0][0]==(states[t+1][0] if t+1<len(doc) else m.transitions(s,doc[t],(pr,r2))[0][0])
            refs+=to
    return {'raw_spans':checks,'dictionary_persistent_rebuilds':stable,'raw_nexbyte_reference_checks':len(refs),
            'independent_full_documents':120,'copy_candidates':sum(y is not None for y in refs),'two_hop_copied':'Cat'}
if __name__=='__main__': print(json.dumps(check(),sort_keys=True))
