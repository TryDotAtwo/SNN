"""Private source-only witnessed competitors. No raw outputs in aggregates."""
from phase448_segment_map_certificate import *
from base64 import b64encode
def raw_hits(prior,w):
    for f,s in enumerate(prior):
        p=s.find(w)
        while p>=0:
            yield f,p
            if p==len(s): break
            p=s.find(w,p+1)
def seg_hits(prior,G,w):
    for f,(s,g) in enumerate(zip(prior,G)):
        ends={b:j for j,(a,b) in enumerate(g)}
        for j,(a,b) in enumerate(g):
            k=ends.get(a+len(w))
            if k is not None and k>=j and s[a:a+len(w)]==w:
                yield f,j,k-j
def main(sec):
    t=time.monotonic();deadline=t+sec;I=fields()
    raw=list(map(json.loads,Path('phase438_hazard_pointer.private.jsonl').read_text().splitlines()));H0=raw.pop(0)
    S=1<<H0['bits'];alpha=F(*H0['alpha']);hold=F(*H0['hazard'])
    hz=Hazard(Path('phase437_natural_joint_stop.cp.private.bin').read_bytes(),hold)
    M=Overlay.read(Path('phase440_joint.cp.private.bin').read_bytes())
    r=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert r.raw(4)==b'RSB1'
    d=r.uint();hseg=F(r.uint(),r.uint());theta=F(r.uint(),r.uint())
    Sg=list(map(json.loads,Path('phase446_segment_pointer.private.jsonl').read_text().splitlines()));head=Sg.pop(0)
    assert head['bits']==H0['bits'];Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A)
    P=SegmentOverlay.read(Path('phase447_joint.cp.private.bin').read_bytes());C=Counter()
    out=[]
    for i,(f,row,srow) in enumerate(zip(I,raw,Sg)):
        prior=f[:-1];G=[segments(s,d) for s in prior]
        rpos,L,H=weight_boxes(prior,row['anchors'],M,S)
        spos,SL,SH=weight_boxes(tuple(bytes(n-1)for n in map(len,G)),srow['anchors'],P,S)
        pred,lower,upper,cert,a,b=search(prior,G,rpos,L,H,spos,SL,SH,S,hz,hseg,alpha,theta,hold,deadline)
        if pred is None or time.monotonic()>deadline: break
        w=f[-1];P0,P1,_,_,_=Y[-1][i];ridx={p:j for j,p in enumerate(rpos)}
        def mass(word,box,hits):
            z=hz.survival(word);rate=hz.rate(word)
            return z*sum((F(box[ridx[f,p]],S)*(1 if p+len(word)==len(prior[f])else rate) for f,p in hits),F(0))
        yh=mass(w,H,row['hits']);vl=mass(pred,L,raw_hits(prior,pred))
        fixed=(1-alpha)*P1+alpha*(1-theta)*(yh-vl)
        comp=list(seg_hits(prior,G,pred));tar=list(seg_hits(prior,G,w))
        assert sorted((f,j) for f,j,k in tar)==sorted(map(tuple,srow['hits']))
        if tar: assert all(k==srow['target_len'] for f,j,k in tar)
        out.append(dict(index=i,same=pred==w,cert=cert,fixed=fixed,
                        pred=pred,seg_comp=comp,seg_target=tar))
        C['complete']+=1;C['same']+=pred==w;C['cert']+=cert
        if C['complete']%100==0:print(dict(C),round(time.monotonic()-t,2),flush=True)
    Path('phase456_source_competitors.private.bin').write_bytes(pickle.dumps(out))
    assert len(out)==len(I)
    print(dict(C),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':main(float(sys.argv[1]))
