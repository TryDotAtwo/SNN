"""Actual complete source lexical state, independent decoded continuation.
Reuse verified RSG1 trained snapshot; all raw words and state private.
"""
import json,hashlib,struct,time,resource,sys
from pathlib import Path
from fractions import Fraction as F
from causal_completed_span import Provider,STOP
from stopped_span_lexical import Model,Table,Reader,state_wire,trained_wire
from phase315_content_source import read
from jmr_online import Limits

def main(sec,cap,bits,work,out):
    t=time.monotonic();J=json.loads(Path('phase314_global_target_ledger.private.json').read_text());Y=read(J['columns']['y']);O=Path('phase312_global_suffix.initial.private.bin').read_bytes();assert hashlib.sha256(O).hexdigest()==J['binding']['old_sha256'];P0=json.loads(Path('phase331_span_gate_fit.json').read_text())['rows'][0];M=Model(O,F(P0['lambda_num'],P0['lambda_den']),2);cp=M.wire();assert Model.read(cp).wire()==cp;P=Provider(M.G,M.reset);T=(Table(),Table());n=0
    for i,(y,)in enumerate(struct.iter_unpack('<H',Y)):
        if i%1024==0 and time.monotonic()-t>sec:raise TimeoutError('actual owner state acquisition')
        z=P.push(y)
        if z is not None:T[z.phase].add(P.render(z));n+=1
    assert n==P0['events'] and P.fields%M.reset==0 and not P.buf;old=Path('phase312_global_suffix.trained.private.bin').read_bytes();wire=trained_wire(M,old,T);p=Path(out+'.trained.private.bin');p.write_bytes(wire);Path(out+'.initial.private.bin').write_bytes(cp)
    L=Limits(cap,bits,work,sec-(time.monotonic()-t));R=Reader.restore(wire,L);assert R.snapshot()==wire;Q=R.law();assert sum(Q)==1;# independent old and trie normalized actual chosen byte
    y=max(range(256),key=lambda y:Q[y]);assert R.probability(y)==Q[y] and R.observe(y)==Q[y]
    Q=R.law();assert R.probability(STOP)==Q[STOP] and R.observe(STOP)==Q[STOP];Q=R.law();assert R.probability(STOP)==Q[STOP] and R.observe(STOP)==Q[STOP];w2=R.snapshot();R2=Reader.restore(w2,L);assert R2.law()==R.law();
    a,b=P0['raw_bits'];d=len(cp)-len(O);s=len(wire)-len(old);B=dict(scope='actual complete direct lexical source state and independent restored full next laws, initial and separately trained snapshot tariffs; not independent quality',events=J['events'],spans=n,initial_bytes=len(cp),old_initial_bytes=len(O),state_bytes=len(state_wire(T)),trained_bytes=len(wire),old_trained_bytes=len(old),table_words=[len(q.words)for q in T],table_nodes=[q.nodes for q in T],raw_bits=[a,b],initial_paid_bits=[a-8*d,b-8*d],trained_paid_bits=[a-8*s,b-8*s],restored_model_chosen_byte_two_stops_full_next_law=True,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limits=L.receipt());Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]),indent=2))
