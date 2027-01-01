"""Canonical committed TRAIN role model continuation; no likelihood rerun."""
import sys,json,base64,time
from pathlib import Path
from phase194_joint_local import read_jml
from role_capture_state import role_state_wire,role_state_read
out={}
for name,inp,cp in (
    ('structured','prontoqa_train_inputs.jsonl','phase192_structured_local_local.private.bin'),
    ('natural','phase183_wikitext_inputs.private.jsonl','phase192_natural_local_local.private.bin')):
    t=time.perf_counter();P,gate,M=read_jml(Path(cp).read_bytes());initial=M.initial_wire();n=0;nb=0
    for line in open(inp):
        q=json.loads(line)
        for j,k in enumerate(('source','query')):
            w=base64.b64decode(q[k],validate=True);M.update(w,j);n+=1;nb+=len(w)
    prior=json.load(open('phase192_'+name+'_local.json'))['ledger']
    assert n==prior['committed_fields'] and nb+n==prior['events'] and M.state_records()==prior['final_named_adaptive']
    z=role_state_wire(M);N=role_state_read(initial,z)
    assert role_state_wire(N)==z and N.state_records()==M.state_records()
    Path('phase196_'+name+'_role_state.private.bin').write_bytes(z)
    out[name]=dict(initial_role_bytes=len(initial),trained_role_state_bytes=len(z),initial_joint_input_bytes=Path(cp).stat().st_size,fields=n,raw_bytes=nb,final_named_records=M.state_records(),canonical_restore=True,seconds=time.perf_counter()-t)
Path('phase196_role_state.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
