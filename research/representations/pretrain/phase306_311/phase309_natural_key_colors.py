"""Reusable actual complete source color trajectories, not fitted heads.
All one-constructor births of selected unit LKP schedule, one shared replay.
"""
import json,time,hashlib,struct,resource,sys
from pathlib import Path
from latent_stack_keyed import Model
from latent_key_partition import Packet
from latent_free_terms import Algebra
from joint_latent_parse import Limits

def main(out):
    start=time.perf_counter();J=json.loads(Path('phase306_natural_key_geometry.json').read_text());a=min(J['offers'],key=lambda q:(q['price'],-q['geometry'].get('nonlocal_returns',0),q['geometry'].get('peak_keys',0)));i=a['id'];E=J['binding']['events'];S=bytes.fromhex(J['binding']['source_jsonl_sha256']);cp=Path(f'phase306_natural_key_geometry.{i}.cp.private.bin').read_bytes();z=Path(f'phase306_natural_key_geometry.{i}.schedule.private.bin').read_bytes();assert hashlib.sha256(cp).hexdigest()==a['cp_sha256'] and hashlib.sha256(z).hexdigest()==a['packet_sha256'];P=Packet.read(z,S,cp,expected_events=E);M=Model.read(cp);Q=Algebra.unit(M)
    L=Limits(E, E,60);Z=[('unit',Q)]
    for k,o in enumerate(M.ops):
        C,j=Q.birth(M,o.output,0,L,E);Z.extend(((f'op{k}_row',C.edit(k,(0,)*len(o.inputs),j)),(f'op{k}_default',C.edit(k,None,j))))
    B=[bytearray()for _ in Z];T=[M.initial];V=[[q.initial]for _,q in Z];counts=[{}for _ in Z];O=[tuple(sum(q.dims[:t])for t in range(len(q.dims)))for _,q in Z];maps=[tuple((r.default,dict(r.rows))for r in q.maps)for _,q in Z];n=0
    for ops,reset in P.programs():
        assert all(len(v)==len(T)for v in V);t=T[-1]
        for k,p in enumerate(V):
            j=O[k][t]+p[-1];B[k].extend(struct.pack('<I',j));counts[k][j]=counts[k].get(j,0)+1
        for h in ops:
            o=M.ops[h];k=len(o.inputs);assert tuple(T[-k:])==o.inputs
            for v,r in zip(V,maps):
                d,m=r[h];j=m.get(tuple(v[-k:]),d)
                if o.mode:v.append(j)
                else:v[-k:]=[j]
            if o.mode:T.append(o.output)
            else:T[-k:]=[o.output]
        if reset:T=[M.initial];V=[[q.initial]for _,q in Z]
        n+=1
    assert n==E and all(len(v)==4*E for v in B)
    rows=[]
    for k,((label,q),v) in enumerate(zip(Z,B)):
        p=q.materialize(M).wire();assert Model.read(p).wire()==p
        f=Path(out+f'.{k}.colors.private.bin');f.write_bytes(v);g=Path(out+f'.{k}.cp.private.bin');g.write_bytes(p)
        rows.append(dict(id=k,label=label,states=q.dims,colors=counts[k],offsets=O[k],bytes=len(v),sha256=hashlib.sha256(v).hexdigest(),path=str(f),neutral_cp_bytes=len(p),neutral_cp_sha256=hashlib.sha256(p).hexdigest(),neutral_cp_path=str(g)))
    R=dict(scope='actual same source deterministic state color panel, all one-constructor births under selected key route; no scoring or compared head',source_binding=J['binding'],source_packet_sha256=a['packet_sha256'],selected_offer=i,events=n,columns=rows,seconds=time.perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(out+'.private.json').write_text(json.dumps(R,indent=2));return R
if __name__=='__main__':print(json.dumps(main(sys.argv[1]),indent=2))
