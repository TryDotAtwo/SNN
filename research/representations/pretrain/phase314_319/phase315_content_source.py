"""Actual content-sensitive term geometry and one source-born linked state edit.
Same complete source and exact RSG1 target ledger, no heldout, no raw observer replay.
Only the input chronology/physical source schedule is used for geometry; actual
head reference gradients are used for a finite residual-derived proposal.
"""
from pathlib import Path
import hashlib,json,time,resource,sys,struct
from array import array
from itertools import zip_longest
from latent_stack_keyed import Model as KeyModel
from latent_stack_old import rebase_model
from latent_key_partition import Packet as Schedule
from latent_stack_schedule import bind
from latent_stack_content import Model as ContentModel
from latent_content_code import Code
from latent_content_terms import DAG,interpret,residual_offers,code_birth
from latent_axis_lift import lift,Clone
from latent_stack_language import Tickets
from sparse_relative_heads import PackedSource,ColorPanel,decoded_color_score
from sparse_relative_heads_native import Native
from sparse_relative_tangent import Packet as Tangent
from predictive_state_operations import Work
from joint_latent_parse import Limits

class Geometry(DAG):
    """Same immutable content-term construction, but no repeated loose
    per-term moment/log fit. Source gradient chart owns actual likelihood.
    Term incidence and explicit typed/reset operations are exact.
    """
    def add_geometry(self,y,operations,reset,*,owner_certified=False):
        if not self.valid or self.sealed or self.n>=self.expected or owner_certified is not True or type(reset)is not bool or len(self.meta)!=len(self.stack):raise ValueError('actual complete typed source geometry')
        try:
            self.current=self._content((),y);self.A.add(1);self.events.append(self.stack[-1]);self.W.charge(1,kind='actual content incidence')
            for o in operations:
                if type(o)is not int or not 0<=o<len(self.M.ops):raise ValueError('actual structural op ID')
                a=self.M.ops[o];k=len(a.inputs)
                if len(self.stack)<k or tuple(self.terms[j].type for j in self.stack[-k:])!=a.inputs:raise ValueError('actual typed source effect')
                z=self._term(a.output,o,tuple(self.stack[-k:]));self.W.charge(1+k,kind='actual content term')
                if a.mode:self.A.add(1);self.stack.append(z)
                else:
                    if k>1:self.A.drop(k-1)
                    self.stack[-k:]=[z]
            if reset:
                if len(self.stack)>1:self.A.drop(len(self.stack)-1);self.A.drop(len(self.meta)-1)
                self.stack=[self.root];self.meta=[0]
            assert len(self.meta)==len(self.stack);self.current=None;self.n+=1
        except BaseException:self.close();raise
    def profile(self,*a,**k):raise ValueError('geometry-only source uses actual directed native head panel')
    def summary(self):return dict(events=self.n,terms=len(self.terms),observed_terms=len(set(self.events)),unique_public=len(self.public)-1)

def read(row):
    x=Path(row['path']).read_bytes();assert len(x)==row['bytes'] and hashlib.sha256(x).hexdigest()==row['sha256'];return x

def colors(D,M):
    C=interpret(D,M).colors;O=tuple(sum(t.dim for t in M.types[:j])for j in range(len(M.types)));A=array('I',(O[D.terms[j].type]+C[j]for j in D.events));assert A.itemsize==4 and sys.byteorder=='little';return A.tobytes()

def main(seconds,cells,out):
    start=time.perf_counter();J=json.loads(Path('phase314_global_target_ledger.private.json').read_text());K=json.loads(Path('phase306_natural_key_geometry.json').read_text());N=J['events'];s=bytes.fromhex(J['binding']['source_jsonl_sha256']);o=bytes.fromhex(J['binding']['old_sha256']);assert all(J['binding'][k]==K['binding'][k]for k in ('source_jsonl_sha256','raw_sha256','events'))
    a=next(q for q in K['offers'] if q['id']==0);oldcp=Path('phase306_natural_key_geometry.0.cp.private.bin').read_bytes();packet=Path('phase306_natural_key_geometry.0.schedule.private.bin').read_bytes();assert hashlib.sha256(oldcp).hexdigest()==a['cp_sha256'] and hashlib.sha256(packet).hexdigest()==a['packet_sha256'];P=Schedule.read(packet,s,oldcp,expected_events=N);old=Path('phase312_global_suffix.initial.private.bin').read_bytes();assert hashlib.sha256(old).digest()==o
    k0=KeyModel.read(oldcp);k1=rebase_model(k0,old);bind(k1,oldcp,P,s,owner_certified=True,old_law_rebound=True,old_token=o);M=ContentModel(k1,Code());assert ContentModel.read(M.wire()).wire()==M.wire()
    K0=258;D0=1+3*N*K0//16;cap=N*(4*(D0.bit_length()+1)*(D0*K0).bit_length()+32*K0);L=Limits(cap,cells,seconds);W=Work(cap,cells,seconds);Y=read(J['columns']['y']);I=read(J['columns']['inverse']);Q=PackedSource(Y,I,N,24,L,W,s,o,owner_certified=True);V=Native('./libsparse_relative_heads_native.so');S=Q.S
    with Geometry(k1,24,L,W,s,o,N,bins=False,retain_event_ids=True)as D:
        for y,(ops,r) in zip(Q.y,P.programs(),strict=True):D.add_geometry(int(y),ops,r,owner_certified=True)
        D.seal();G=D.summary();C=colors(D,M);assert hashlib.sha256(C).hexdigest()==json.loads(Path('phase309_natural_key_colors.private.json').read_text())['columns'][0]['sha256'];geo=time.perf_counter()
        with ColorPanel(Q)as heads:
            R=heads.fit(M,C,owner_certified=True,native=V);B=R['best'];assert B is not None;F=ContentModel.read(B['cp']);fit=time.perf_counter();ref=dict(cp_bytes=len(B['cp']),paid=[x/S for x in B['paid']],raw=[x/S for x in B['raw']],upper=R['paid_upper']/S)
            Path(out+'.reference.private.bin').write_bytes(B['cp'])
            from latent_source_residual import demand_chart
            with Tangent(Q,F,C,'./libsparse_relative_heads_native.so',owner_certified=True)as T:
                H=demand_chart(T,D.events.tobytes(),C,owner_certified=True);dm=tuple((x.priority,x.term,x.opponent,x.literal)for x in H)
                # Actual public alphabet representation supports at most
                # one length test and 2*8*2 bit tests here; all current
                # structural op positions and private code labels are
                # admitted. Resource limit is a cap, not exclusion.
                maxbytes=max(len(__import__('causal_native_package').u(int(y)))for y in Q.y);record_cap=(1+16*maxbytes)*sum(1+len(x.inputs)for x in k1.ops)+len(k1.ops)
                A=residual_offers(D,M,dm,records=max(record_cap,1));cand=None;chosen=None
                if A['offers']:
                    a0=A['offers'][0];Z,new=code_birth(M,a0);r=Z.D[a0.op];assert new is not None and len(r.args)==1
                    Z,i=Z.clone(a0.op,r.args,(new+1,),L);t=Z.ops[i].output
                    # Minimal new binary coordinate exposes this actual
                    # content collision. Nonedited maps use exact copy
                    # of first carried coordinate (or zero if absent).
                    # Selected clone writes one. Joint all-use inference.
                    Z,liftstats=lift(Z,t,2,Tickets(((0,1),)),L,record_cap,clones=((i,Clone.constant(1)),));cp=Z.wire();Z=ContentModel.read(cp);J0=colors(D,Z);U=T.upper(J0,fee_floor=8*S*(len(cp)-len(old)),required=B['paid'][0],owner_certified=True)
                    chosen=dict(structural_op=a0.op,argument=a0.position,predicate=dict(kind=a0.test.kind,ref=a0.test.ref,args=a0.test.args),support_demands=a0.demands,priority_ticks=a0.weight,neutral_structural_bytes=len(cp),states=[t.dim for t in Z.types],lift=liftstats,upper=U)
                    # Fit one content-aware proposal if actual U can beat
                    # fitted reference; others remain deferred.
                    if U['upper']>B['paid'][0]:
                        X=heads.fit(Z,J0,owner_certified=True,native=V);b=X['best'];cand=dict(paid_upper=X['paid_upper']/S,offers=len(X['offers']))
                        if b:
                            X0=ContentModel.read(b['cp']);assert X0.structural()==Z.structural() and X0.ops==Z.ops and X0.prior==Z.prior;q=decoded_color_score(Q,X0,J0,owner_certified=True,native=V);assert q['raw']==b['raw'] and q['paid']==b['paid'];cand.update(paid=[u/S for u in q['paid']],raw=[u/S for u in q['raw']],cp_bytes=len(q['cp']),cp_sha256=hashlib.sha256(q['cp']).hexdigest());Path(out+'.proposal.private.bin').write_bytes(q['cp'])
                result=dict(scope='actual natural TRAIN content-aware deterministic source geometry and one source-born linked code/operator birth; no heldout or runtime',binding=J['binding'],geometry=G,reference=ref,residual_demands=len(H),content_offers=len(A['offers']),residual_complete=A['reason'] is None,residual_visited=A['visited'],chosen=chosen,candidate=cand,geometry_seconds=geo-start,reference_fit_seconds=fit-geo,seconds=time.perf_counter()-start,limits=L.receipt(),named_work=W.n,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(out+'.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2))
