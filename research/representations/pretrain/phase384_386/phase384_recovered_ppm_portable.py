"""Actual same recovered source first complete pair portable PPM-C validation.
Historical byte target intervals exact identity, no later missing checkpoint.
"""
from recovered_source_base import fields,descriptor,dy,SOURCE_SHA,PBI_SHA
from recovered_ppm_reader import Model,Reader,STOP
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,time,resource,struct

def main(out):
    t=time.monotonic();I=fields();cp,h=descriptor(I);B=Path('recovered_ppm_byte.private.bin').read_bytes();assert hashlib.sha256(B).hexdigest()==PBI_SHA;R=Reader(Model.read(cp));z=R.law();assert sum(z)==1;off=12;n=0
    for j,s in enumerate(I[0]):
        for y in s:
            a,b,c,d=struct.unpack_from('<QqQq',B,off);lo=(1-h[j])/dy(c,d);hi=min(F(1),(1-h[j])/dy(a,b));p=R.probability(y);assert lo<=p<=hi and R.observe(y)==p;off+=32;n+=1
        assert R.probability(STOP)==h[j] and R.observe(STOP)==h[j]
    assert R.reset_boundary() and R.fields==2;w=R.snapshot();R2=Reader.restore(w);A=R.law();assert R2.snapshot()==w and R2.law()==A and all(R.probability(y)==A[y]for y in range(257));Path(out+'.trained.private.bin').write_bytes(w);Path(out+'.initial.private.bin').write_bytes(cp);Q=dict(scope='actual recovered historical PPM-C base first full raw source/query pair PBI target interval parity, portable exact same future row at true boundary, not restored later CP',source_sha256=SOURCE_SHA,ppm_ledger_sha256=PBI_SHA,cp_bytes=len(cp),snapshot_bytes=len(w),observed_raw_bytes=n,STOP_events=2,all_target_parity=True,full_next_row_parity=True,contexts=len(R.C),named_native_records=R.used,dropped=R.dropped,max_context_count_bits=max(sum(C.values()).bit_length()for C in R.C.values()),native_record_count_bits=32,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(Q,indent=2));return Q
if __name__=='__main__':print(json.dumps(main('phase384_recovered_ppm_portable'),indent=2))
