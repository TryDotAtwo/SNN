# SPDX-License-Identifier: Apache-2.0
"""Fetch only source dependencies for the matrix from the public SNN repository."""
import concurrent.futures
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

rev=sys.argv[1]
if not re.fullmatch("[a-f0-9]{40}",rev): raise ValueError("require immutable revision")
base="research/gpu-snn/ensemble/"
paths={"region_snn.cu","region_relay.cu","research/gpu-snn/build.py"}
paths.update(base+p for p in """matrix.py auto.py learn.py device.py evaluate.py choice.py compact_panel.py
reference_panel.py service_panel.py physical.py address.py detection.py events.py signals.py
audio_tasks.py sources.py native_build.py heads.cu trajectory.cu native.cuh population.cu green.cuh
enter.inl leave.inl build2.py council.cuh routes2.py device2.py head2.py evolve2.py
study2.py run2.py summarize2.py identity2.py cross2.py deploy2.py contrast2.py review2.py""".split())


def read(path):
    url="https://raw.githubusercontent.com/TryDotAtwo/SNN/"+rev+"/"+path
    for i in range(4):
        try:
            with urllib.request.urlopen(url,timeout=45) as resp:
                source=resp.read()
            break
        except OSError:
            if i==3: raise
            time.sleep(2**i)
    dest=Path(path)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(source)
    if path.startswith("research/"): return set()
    return set(re.findall(r'^\s*#\s*include\s*"([a-zA-Z0-9_.-]+)"',source.decode("utf8"),re.M))


with concurrent.futures.ThreadPoolExecutor(min(len(paths),len(os.sched_getaffinity(0))+1)) as pool:
    done=set()
    while paths:
        done.update(paths)
        paths=set().union(*pool.map(read,sorted(paths)))-done
print("SOURCE",rev,len(done),flush=True)
