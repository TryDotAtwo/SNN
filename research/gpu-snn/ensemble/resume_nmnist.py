# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point for SpikingJelly 0.0.0.0.14 under NumPy 2."""
from pathlib import Path
import json,sys
import numpy as np
from threadpoolctl import threadpool_limits
from peer_run import execute,save
from peers import NAMES,WARP

PARENT="fa456c48a4f8ed488e083aba92ed6ee430116d3d"

def main(revision,folder,finish):
    root=Path(folder)
    task="nmnist"
    key=task+"-"+revision
    old_key=task+"-"+PARENT
    destination=root/(key+".json")
    if not destination.exists() and (root/(old_key+".json")).is_file():
        record=json.loads((root/(old_key+".json")).read_text())
        assert record["revision"]==PARENT and record["task"]==task and record["status"]=="training"
        assert [r["method"] for r in record["rows"]]==list(NAMES+WARP)
        assert not any("test" in r for r in record["rows"])
        prev=root/("private-"+old_key)
        target=root/("private-"+key)
        if not target.exists():target.symlink_to(prev.resolve(),target_is_directory=True)
        if not target.samefile(prev):raise ValueError("checkpoint directory")
        record.update(revision=revision,trained_parent=PARENT,
                      resumed_after="SpikingJelly requested the removed numpy.int alias")
        save(destination,record)
    # np.int referred to the Python builtin int before removal. This alias
    # applies only to this isolated process. Do not modify installed packages.
    missing="int" not in vars(np)
    if missing:setattr(np,"int",int)
    try:
        with threadpool_limits(limits=1):execute(task,revision,folder,float(finish))
    finally:
        if missing:delattr(np,"int")

if __name__=="__main__":main(*sys.argv[1:])
