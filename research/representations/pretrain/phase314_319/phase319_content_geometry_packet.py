"""One immutable source geometry receipt and exact current content reference.
No fit and no new source scan beyond actual structural packet/y chronology.
"""
import json,hashlib,time,resource,sys
from pathlib import Path
from phase315_content_source import Geometry,read,colors,KeyModel,rebase_model,Schedule,bind,ContentModel,Limits,Work
from lcp_geometry_packet import write,restore,reference_receipt,bind_reference

def main(seconds,cells,out):
    t=time.perf_counter();J=Path('phase314_global_target_ledger.private.json');K=json.loads(Path('phase306_natural_key_geometry.json').read_text());P=json.loads(J.read_text());R=json.loads(Path('phase317_content_runtime.json').read_text());N=P['events'];s=bytes.fromhex(P['binding']['source_jsonl_sha256']);o=bytes.fromhex(P['binding']['old_sha256']);a=next(q for q in K['offers']if q['id']==0);k=bytes.fromhex(a['packet_sha256']);z=Path('phase306_natural_key_geometry.0.schedule.private.bin').read_bytes();cp=Path('phase306_natural_key_geometry.0.cp.private.bin').read_bytes();assert hashlib.sha256(z).digest()==k and hashlib.sha256(cp).hexdigest()==a['cp_sha256'];S=Schedule.read(z,s,cp,expected_events=N);old=Path('phase312_global_suffix.initial.private.bin').read_bytes();assert hashlib.sha256(old).digest()==o;M=rebase_model(KeyModel.read(cp),old);bind(M,cp,S,s,owner_certified=True,old_law_rebound=True,old_token=o);target=hashlib.sha256(J.read_bytes()).digest();Y=read(P['columns']['y']);import array;A=array.array('H');A.frombytes(Y);assert A.itemsize==2 and sys.byteorder=='little';L=Limits(N*(len(M.ops)+2)**4,cells,seconds);W=Work(N*(len(M.ops)+2)**4,cells,seconds)
    f=Path('phase316_content_birth_fit.proposal.private.bin').read_bytes();F=ContentModel.read(f);assert hashlib.sha256(f).hexdigest()==R['cp_sha256'];B=Path('phase317_content_runtime.colors.private.bin').read_bytes();assert hashlib.sha256(B).hexdigest()==R['colors_sha256'];raw=tuple(int(v*(1<<24))for v in R['actual_raw']);paid=tuple(int(v*(1<<24))for v in R['actual_paid']);assert all(v/(1<<24)==x for v,x in zip(raw,R['actual_raw']))and all(v/(1<<24)==x for v,x in zip(paid,R['actual_paid']))
    with Geometry(M,24,L,W,s,o,N,bins=False,retain_event_ids=True)as D:
        for y,(ops,r) in zip(A,S.programs(),strict=True):D.add_geometry(y,ops,r,owner_certified=True)
        D.seal();assert colors(D,F)==B # exact independent raw scheduler trajectory parity, not only score
        G=write(D,out+'.geometry.private.bin',schedule_token=k,target_token=target,owner_certified=True);X=reference_receipt(out+'.reference.private.json',D,G,f,B,raw,paid,owner_certified=True)
    Path(out+'.geometry.private.json').write_text(json.dumps(G,indent=2));L2=Limits(N*(len(M.ops)+2)**4,cells,seconds-(time.perf_counter()-t));W2=Work(N*(len(M.ops)+2)**4,cells,seconds-(time.perf_counter()-t))
    with restore(G['path'],M,L2,W2,G,source_token=s,old_token=o,schedule_token=k,target_token=target,owner_certified=True)as D:
        assert bind_reference(D,X,G,f,B,owner_certified=True)['paid']==paid;summary=D.summary();assert summary['events']==N
    H=dict(scope='actual private packed source geometry, exact term vs independent causal runtime color parity and current source point receipt; no new fit/heldout',complete=True,geometry={q:G[q]for q in ('bytes','events','terms','observed_terms','unique_public','argument_ids','widths','seconds')},restored_summary=summary,actual_runtime_color_parity=True,reference_paid=[v/(1<<24)for v in paid],seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(H,indent=2));return H
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2))
