"""One actual frozen graph CP-only downstream inference check.
No raw or repeated symbolic generation."""
from fractions import Fraction as F
from base64 import b64decode
from hashlib import sha256
from time import perf_counter
from latent_projective_graph import Graph
from latent_projective_numeric import Numeric
from latent_capture_factor import Work
import json,resource
CP="TFNHMQcCAgICAgICEQAAAQABAQABAgACAwEAAgMAAQMBAAIFAQECAwEBAgUBAwIDAQMCBQEEAgMBBAIFAQUCAwEFAgUBBgIDAQYCBQEBBwICAwMFBAYFBwYIBwkCAQEIAQECAAEBAQEBAgACAQICAQIEAAAEAAEGAQAGAQEEAgEDBAAABwABCAEACAEBBwIBBAQAAAkAAQoBAAoBAQkCAQUEAAALAAEMAQAMAQELAgEGBAAADQABDgEADgEBDQIBBwQAAA8AARABABABAQ8="
SHA="1d671dcd73bcbc87fa78951089946cb4327c2aaecc857ff99f52295cc3e96ea9"
def run():
    t=perf_counter();w=b64decode(CP);assert sha256(w).hexdigest()==SHA;G=Graph.load(w);d=(1,)*7;N=Numeric(G,d);W=Work()
    assert N.Z==1
    a=N.marginal((2,8),W);b=N.marginal((2,9),W)
    assert dict(a.rows)=={(0,0):F(5,18),(0,1):F(2,9),(1,0):F(2,9),(1,1):F(5,18)}
    assert dict(b.rows)=={(0,0):F(1,2),(1,1):F(1,2)}
    T=G.event_marginal((2,8),Work());assert dict(T.numeric(G.A,d,{}).rows)==dict(a.rows)
    print(json.dumps(dict(scope="SOURCE ONLY actual symbolic CP deployment",input_sha=SHA,symbolic_wire_bytes=len(w),actual_numeric_wire_bytes=len(N.wire()),private_component_factors=sum(len(A)for s,A in N.state.groups),
        query_pair_rows=a.rows,aliased_rows=b.rows,work=W.report(),seconds=perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),default=str))
