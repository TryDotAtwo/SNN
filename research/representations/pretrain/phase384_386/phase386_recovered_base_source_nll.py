"""Historical recovered JPP1 exact source NLL on same span chronology.
Direct target ledger only; compare absolute held-in source scores with
historical Phase366 JML receipt, not deployable later checkpoint.
"""
from recovered_source_base import acquire
from directed_source_score import ticks
from fractions import Fraction as F
from pathlib import Path
import json,time,resource

def main(out):
    t=time.monotonic();O,P=acquire(120,historical=True);n=0;lo=hi=0
    for e in O.events():
        a,b=e.old_mass;lo+=ticks(1/b,24)[0];hi+=ticks(1/a,24)[1];n+=1
    assert n==O.expected;R=dict(scope='same recovered historical PPM-C JPP1 raw TRAIN SOURCE NLL, exact directed old per-span target probabilities; historical old JML score only comparator',events=n,source_token=O.source_token.hex(),source_nll_bits=[lo/(1<<24),hi/(1<<24)],historical_JML_source_nll_bits=[157227.0733999014,157227.10104572773],seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(R,indent=2));return R
if __name__=='__main__':print(json.dumps(main('phase386_recovered_base_source_nll'),indent=2))
