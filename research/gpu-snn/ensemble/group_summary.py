# SPDX-License-Identifier: Apache-2.0
"""Aggregate already anonymous SHD fold reports without loading recordings."""
from pathlib import Path
import json,sys
from peer_summary import read

CV="42d16d758bd40df24c9d23a0a238f47d9f0332bf"

def main(snapshot,revision,folder):
    pieces=[read(snapshot,"held_groups_"+str(i),CV) for i in range(2)]
    first=pieces[0]
    for i,d in enumerate(pieces):
        if not (d["parts"]==len(pieces) and d["part"]==i and d["groups"]==d["planned"]
                and d["selected_epochs"]==first["selected_epochs"] and d["seed"]==first["seed"]):
            raise ValueError("incompatible partitions")
    groups=sum(d["groups"] for d in pieces);n=sum(d["n"] for d in pieces)
    out=dict(task="group_summary",revision=revision,status="complete",snapshot=snapshot,
             groups=groups,n=n,source=CV,epochs=first["selected_epochs"],last_epoch=first["last_epoch"])
    for schedule in ("fixed","equal"):
        rows={}
        for model,row in first[schedule].items():
            sums={k:sum(d[schedule][model][k] for d in pieces) for k in row}
            if "mean_sum" in sums:
                v=sums.pop("mean_sum")
                sums.update(macro=v/groups,micro=sums["correct"]/n)
            else:
                assert sums["win"]+sums["tie"]+sums["loss"]==groups
            rows[model]=sums
        out[schedule]=rows
        print(schedule,rows)
    out["train_s"]={k:sum(d["train_s"][k] for d in pieces) for k in first["train_s"]}
    print("totals",groups,n,out["train_s"])
    (Path(folder)/("group_summary-"+revision+".json")).write_text(json.dumps(out,sort_keys=True,allow_nan=False))

if __name__=="__main__":main(*sys.argv[1:])
