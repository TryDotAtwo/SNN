"""Same actual natural source, changed proposal rule: same physical
constructor/typed input row, actual competing content groups.
Fit the two witnessed orientations and matched no-transport vs default
transport semantics for ONE residual-selected code split. No heldout.
"""
from pathlib import Path
import hashlib,json,time,resource,sys
from phase315_content_source import Geometry,read,colors,KeyModel,rebase_model,Schedule,bind,ContentModel,Code,PackedSource,Native,Tangent,Limits,Work,ColorPanel,decoded_color_score
from latent_content_terms import residual_offers,interpret
from latent_constructor_demands import constructor_demands
from latent_linked_content_birth import linked_births

def main(seconds,cells,out):
    start=time.perf_counter();J=json.loads(Path('phase314_global_target_ledger.private.json').read_text());K=json.loads(Path('phase306_natural_key_geometry.json').read_text());F0=json.loads(Path('phase315_content_source.json').read_text());N=J['events'];s=bytes.fromhex(J['binding']['source_jsonl_sha256']);o=bytes.fromhex(J['binding']['old_sha256']);assert J['binding']==F0['binding'] and all(J['binding'][k]==K['binding'][k]for k in ('source_jsonl_sha256','raw_sha256','events'))
    a=next(q for q in K['offers'] if q['id']==0);oldcp=Path('phase306_natural_key_geometry.0.cp.private.bin').read_bytes();packet=Path('phase306_natural_key_geometry.0.schedule.private.bin').read_bytes();assert hashlib.sha256(oldcp).hexdigest()==a['cp_sha256'] and hashlib.sha256(packet).hexdigest()==a['packet_sha256'];P=Schedule.read(packet,s,oldcp,expected_events=N);old=Path('phase312_global_suffix.initial.private.bin').read_bytes();assert hashlib.sha256(old).digest()==o
    k0=KeyModel.read(oldcp);k1=rebase_model(k0,old);bind(k1,oldcp,P,s,owner_certified=True,old_law_rebound=True,old_token=o);M=ContentModel(k1,Code());assert ContentModel.read(M.wire()).wire()==M.wire()
    K0=258;D0=1+3*N*K0//16;cap=N*(16*(D0.bit_length()+1)*(D0*K0).bit_length()+64*K0);L=Limits(cap,cells,seconds);W=Work(cap,cells,seconds);Y=read(J['columns']['y']);I=read(J['columns']['inverse']);Q=PackedSource(Y,I,N,24,L,W,s,o,owner_certified=True);V=Native('./libsparse_relative_heads_native.so');S=Q.S
    C0=json.loads(Path('phase309_natural_key_colors.private.json').read_text())['columns'][0];C=read(C0)
    F=ContentModel.read(Path('phase315_content_source.reference.private.bin').read_bytes());assert F.structural()==M.structural() and F.ops==M.ops and F.prior==M.prior and len(F.wire())==F0['reference']['cp_bytes'];ref=decoded_color_score(Q,F,C,owner_certified=True,native=V);assert all(abs(v/S-u)<1/S for v,u in zip(ref['paid'],F0['reference']['paid']))
    rows=[];best=ref['paid'][0];bestcp=None;selected=None
    with Geometry(k1,24,L,W,s,o,N,bins=False,retain_event_ids=True) as D:
        for y,(ops,r) in zip(Q.y,P.programs(),strict=True):D.add_geometry(int(y),ops,r,owner_certified=True)
        D.seal();G=D.summary();assert G==F0['geometry'];geo=time.perf_counter()
        with Tangent(Q,F,C,'./libsparse_relative_heads_native.so',owner_certified=True)as T:
            H=constructor_demands(T,D,F,C,mode='producer',owner_certified=True);dm=tuple((x.priority,x.term,x.opponent,x.literal)for x in H['demands']);maxbytes=max(len(__import__('causal_native_package').u(int(y)))for y in Q.y);record_cap=(1+16*maxbytes)*sum(1+len(x.inputs)for x in k1.ops)+len(k1.ops)
            A=residual_offers(D,M,dm,records=max(record_cap,1));dem=time.perf_counter()
            if A['offers']:
                a0=A['offers'][0];selected=dict(structural_op=a0.op,argument=a0.position,predicate=dict(kind=a0.test.kind,ref=a0.test.ref,args=a0.test.args),support_demands=a0.demands,priority_ticks=a0.weight)
                with ColorPanel(Q)as panel:
                    for B in linked_births(D,M,a0,record_cap):
                        Z=ContentModel.read(B.cp);J0=colors(D,Z);u=T.upper(J0,fee_floor=8*S*(len(B.cp)-len(old)),required=best,owner_certified=True);r=dict(transport=B.transport,code_key=B.key,physical_op=B.op,states=[t.dim for t in Z.types],neutral_bytes=len(B.cp),tangent_paid_upper=u['upper']/S,excluded_vs_best=u['excluded'],groups=u['groups'])
                        if not u['excluded']:
                            X=panel.fit(Z,J0,owner_certified=True,native=V);b=X['best'];r.update(fitted_paid_upper=X['paid_upper']/S,head_offers=len(X['offers']))
                            if b:
                                M2=ContentModel.read(b['cp']);assert M2.structural()==Z.structural() and M2.ops==Z.ops and M2.prior==Z.prior;q=decoded_color_score(Q,M2,J0,owner_certified=True,native=V);assert q['raw']==b['raw'] and q['paid']==b['paid'];r.update(raw=[v/S for v in q['raw']],paid=[v/S for v in q['paid']],cp_bytes=len(b['cp']),cp_sha256=hashlib.sha256(b['cp']).hexdigest())
                                if b['paid'][0]>best:best=b['paid'][0];bestcp=b['cp']
                        rows.append(r);print(json.dumps(r),flush=True)
                if bestcp:Path(out+'.proposal.private.bin').write_bytes(bestcp)
            result=dict(scope='actual same RSG natural TRAIN; source-born compatible row demand, one selected content predicate, match two key orientations and transport controls; no heldout/runtime',binding=J['binding'],geometry=G,reference_paid=[v/S for v in ref['paid']],constructor_groups=H['groups'],constructor_scopes=H['scopes'],constructor_demands=len(H['demands']),content_offers=len(A['offers']),residual_complete=A['reason'] is None,residual_visited=A['visited'],selected=selected,offers=rows,best_paid_lower=best/S,best_cp_bytes=len(bestcp)if bestcp else None,geometry_seconds=geo-start,proposal_seconds=dem-geo,seconds=time.perf_counter()-start,limits=L.receipt(),named_work=W.n,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(out+'.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2))
