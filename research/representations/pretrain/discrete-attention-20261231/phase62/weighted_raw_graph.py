"""WCA1 RGC1 consumer; source-only raw schema and OFF prior reused.
No new data or hidden role IDs. Layered DAG avoids Cartesian path expansion.
"""
from raw_graph_role_deploy import RawGraph
from raw_record_schema import readfield,field
from weighted_composition_chart import Weighted,WeightedRules
class WeightedRawGraph(RawGraph):
    def __init__(self,z):
        assert z[:4]==b'RGC1';p=4;r,p=readfield(z,p);o,p=readfield(z,p);h,p=readfield(z,p);assert p==len(z)
        W=Weighted.read(h)
        super().__init__(b'RGC1'+field(r)+field(o)+field(W.model.wire()))
        self.W=W;self.WR=WeightedRules(W);self.original=z
    def law(self,source,query,kind=None,cap=None):
        if kind is not None and kind!='compose':return super().law(source,query,kind,cap)
        z=self.role.parse(self.role.S.split(source),self.role.Q.split(query))
        if z is None:return None,dict(route='parse fallback',depth=None)
        e,s,t=z;e=tuple((u,v,self.sid.get(l,-1))for u,v,l in e)
        return self.WR.law(e,s,t,cap)
