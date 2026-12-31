"""Necessary short control for new finite normalized namespace and
zero remaining reserve; reuse already independently checked masses
from the same source-only code bank as frozen expected values."""
from fractions import Fraction as F
from time import perf_counter
from itertools import product
import json
from latent_capture_factor import uv
from global_row_code import Book
from edge_interface_kernel import qrow
from prequential_birth import Reader,restore
from prequential_control import ALPH,BASE,base,factory,OPTIONS,N
EXPECTED={"canonical":"730750818665451459104318296455159014451599900687/645562469521727147413979793000752968582426448207305878207664839135161905504210298657411338320034457858975792993186873344","cold":"309485028268089142685990927/1291124939043454294827959586001505937164852896414611756415329678270323811008420597314822676640068915717951585986373746688","warm":"1461501637330902918208327107882049939760513810447/1291124939043454294827959586001505937164852896414611756415329678270323811008420597314822676640068915717951585986373746688","alive":"4722366482869645213711/4171849679533027504677776769862406473833407270227837441302815640277772901915313574263597826048","old_prefix":"3873374817130362884483878758004517811494558689243835269245989034810971433025261791944468029926086962285120082048544931795/42607122988433991729322666338049695926440145581682187961705879382920685763277879711389148329122274218692402337550333640704","old_dormant":"3873374817130362884483878758004517811494558689243835269245989034810971433025261791944468029919278292069050490531063267283/3873374817130362884483878758004517811494558689243835269245989034810971433025261791944468029926086962285120082048544931795"}
def run():
    t0=perf_counter();M=F(EXPECTED['canonical']);Cold=F(EXPECTED['cold']);Warm=F(EXPECTED['warm']);Live=F(EXPECTED['alive']);Q0=F(EXPECTED['old_prefix']);D0=F(EXPECTED['old_dormant']);s=ord('s')
    B=Book(b'LPC1'+uv(N),tuple(tuple(qrow(r)for r in V)for V in OPTIONS));D=tuple(tuple(range(2))for _ in OPTIONS);O=tuple((0,)if g==1 else v for g,v in enumerate(D));U=tuple((1,)if g==1 else v for g,v in enumerate(D))
    R=Reader(ALPH,base,factory,namespace=((B,D),));assert R.reserve==M==Cold+Warm;checks=1
    A=R.birth(B,O);assert A['certified'] and A['added']==Cold/M;checks+=1
    Q=R.observe(s);old_native=Q0*(1-D0);assert Q==(old_native+Warm*BASE[s])/M;checks+=1
    V=R.birth(B,U);assert V['certified'] and R.reserve==R.dormant==0 and V['added']==BASE[s]*Live/(Q*M) and R.baseonly==BASE[s]*(Warm-Live)/(Q*M);checks+=1
    # New descriptor outside frozen namespace is not allowed to
    # renormalize prior of the already issued historical law.
    X=Book(b'OTHER-PROGRAM',B.choices);w=R.wire()
    try:R.birth(X,O);raise RuntimeError("outside namespace accepted")
    except ValueError:pass
    assert R.wire()==w;checks+=1
    # New physical replay version preserves finite namespace, exhausted
    # reserve, exact old prefix and proper next law.
    S=restore(w,ALPH,base,factory);P=R.prepare();assert w[:4]==b'PXB2'and S.wire()==w and S.prefix==R.prefix and S.baseonly==R.baseonly and S.reserve==0 and S.prepare()==P;checks+=1
    print(json.dumps(dict(checks=checks,namespace_mass=M,prior_old=A['added'],p_s=Q,new_warm=V['added'],warm_dead_base=R.baseonly,post_birth_reserve=R.reserve,wire_bytes=len(w),full_next_check=len(P),peak_named_state_payload=max(R.state_payload(),S.state_payload()),seconds=perf_counter()-t0),default=str))
if __name__=='__main__':run()
