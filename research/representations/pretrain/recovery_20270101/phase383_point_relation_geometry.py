"""Actual source-only geometry of one source-ranked two-hole point form.
No answer/semantic label. Prior opaque strings checked before current
record. Directed observed incidence and compositional witness availability
are proposals, not proof of meaning or actual prediction.
"""
from recovered_source_base import fields
from recovered_point_template_proposal import match
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as F
import json,time,resource,hashlib

def main(out):
    t=time.monotonic();A=tuple(bytes.fromhex(x)for x in json.loads(Path('phase382_point_template_proposal.proposal.private.json').read_text())['anchors']);assert len(A)==3;C=Counter();lengths=[0,0];n=0
    for s,q in fields():
        prior=[Counter(),Counter()];allkeys=Counter();edge=defaultdict(Counter);reverse=defaultdict(Counter);seen=set();link=0
        for w in s.split(b'.'):
            if not w:continue
            n+=1;z=match(A,w)
            if z is None:continue
            x,y=z;C['selected']+=1;C['prior_nonempty']+=bool(link);C['first_same_role_hit']+=bool(prior[0][x]);C['second_same_role_hit']+=bool(prior[1][y]);C['both_same_role_hit']+=bool(prior[0][x] and prior[1][y]);C['both_union_hit']+=bool(allkeys[x] and allkeys[y]);C['direct_pair_hit']+=(x,y)in seen
            # Observed ordered raw incidence composition, no semantic
            # transitivity claim. Count all exact source target support.
            C['two_edge_forward_hit']+=any(y in edge.get(z,{}) for z in edge.get(x,{}))
            C['two_edge_shared_source_hit']+=any(y in edge.get(z,{})for z in reverse.get(x,{}))
            C['two_edge_shared_target_hit']+=any(z in edge.get(y,{})for z in edge.get(x,{}))
            for j,v in enumerate((x,y)):prior[j][v]+=1;allkeys[v]+=1;lengths[j]+=len(v)
            edge[x][y]+=1;reverse[y][x]+=1;seen.add((x,y));link+=1
    S=C['selected'];R=dict(scope='actual raw source point-form prior opaque occurrence and ordered two-edge geometry, no semantic ontology or prediction/heldout',source_bodies=n,geometry=dict(C),actual_role_lengths=lengths,role_length_hazard_proposals=[[F(S,n).numerator,F(S,n).denominator]for n in lengths],template_sha256=hashlib.sha256(Path('phase382_point_template_proposal.proposal.private.bin').read_bytes()).hexdigest(),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(R,indent=2));return R
if __name__=='__main__':print(json.dumps(main('phase383_point_relation_geometry'),indent=2))
