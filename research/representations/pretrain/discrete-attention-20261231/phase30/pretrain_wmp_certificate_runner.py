"""Run the certified WMP1 adapter on an explicitly approved derived matrix.
No raw corpus access. CLI: python wmp_runner.py MATRIX.json.gz SECONDS ETA_BITS
"""
from fractions import Fraction as F
from wmp_cert import run_file
import json,sys
if __name__=='__main__':
    assert len(sys.argv)==4
    # Derived complete finite tree and Dinkelbach crossing caps; real nominal
    # wall budget dominates. No active mask enumeration. Actual root linear
    # calls determine per-box endpoint Pareto budget.
    z=run_file(sys.argv[1],None,float(sys.argv[2]),0,None,F(sys.argv[3]),
               True,None,'winner')
    print(json.dumps(z,sort_keys=True),flush=True)
