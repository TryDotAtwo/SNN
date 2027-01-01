"""One actual natural TRAIN input-only packed key schedule acquisition.
Paired stored fields reset once per source record, no score selection or held-out access.
"""
import json,time,hashlib,resource,sys
from pathlib import Path
from natural_raw_graph_admission_driver import source
from raw_graph_admission import primitive_features
from latent_key_partition import full_feature_base,Tape,Catalog,materialize,packet,Packet
from joint_latent_parse import Limits
from raw_graph_language import STOP
from latent_stack_keyed import Model

def main(seconds,cells,out):
    start=time.perf_counter();A,_,_,meta=source();old=Path('phase299_natural_previous_observed_evidence.private.bin').read_bytes()
    bank,F=primitive_features(old,records=cells);E=meta['events'];N=meta['bytes'];D=max(sum(1+len(bank.G.tok.words[i])for i in q)for q in (bank.G.source_delims,bank.G.query_delims))
    # 2F clock/assignment visits, F+1 pack and geometry including pop amortization, exact matching budget.
    cap=E*(8*(len(F)+1)+len(F)+10)+N*(D+len(bank.G.templates)+5)
    L=Limits(cap,cells,seconds);token=bytes.fromhex(meta['source_jsonl_sha256']);B=full_feature_base(old,bank,F,reset=2,segment_limit=max(len(w)for ab in A for w in ab))
    T=Tape(B,L,token);C=None
    try:
        for ab in A:
            for w in ab:
                for y in w:T.add(y)
                T.add(STOP)
        T.seal(E);C=Catalog(T,record_cap=len(T.refs),price=lambda r:len(materialize(B,r).wire())).singletons()
        rows=[]
        for a in C.offers():
            cp=materialize(B,a.route).wire();assert Model.read(cp).wire()==cp
            # Exact RLE schedule owner binding. Private files never published.
            z=packet(T,a,token,cp).wire();assert Packet.read(z,token,cp,expected_events=E).wire()==z
            Path(out+f'.{a.id}.cp.private.bin').write_bytes(cp);Path(out+f'.{a.id}.schedule.private.bin').write_bytes(z)
            rows.append(dict(id=a.id,refs=a.refs,price=a.price,geometry=a.geometry,packet_bytes=len(z),packet_sha256=hashlib.sha256(z).hexdigest(),cp_sha256=hashlib.sha256(cp).hexdigest()))
        R=dict(scope='actual input-only natural TRAIN; all singletons, exact source schedule quotient; no performance claim',binding=dict(meta,old_sha256=hashlib.sha256(old).hexdigest()),reset=B.reset,segment_limit=B.segment_limit,features=[dict(tag=f.tag,args=f.args)for f in F],catalog=C.receipt(),offers=rows,limits=L.receipt(),named_work_cap=cap,seconds=time.perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        Path(out+'.json').write_text(json.dumps(R,indent=2));return R
    finally:
        if C is not None:C.close()
        T.close()
if __name__=='__main__':
    x=main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]);print(json.dumps({k:v for k,v in x.items()if k!='offers'},indent=2));print([(q['id'],q['refs'],q['price'],q['geometry'].get('nonlocal_returns'),q['geometry'].get('peak_keys'))for q in x['offers']])
