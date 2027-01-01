# SPDX-License-Identifier: Apache-2.0
"""Fetch only source dependencies for training replicated single warps from the public SNN repository."""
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
paths={"region_snn_device.cuh"}
paths.update(base+p for p in """qualify7.py bank7.cuh warp_body7.cuh bank7.py upper7.py world7.cu ensemble7.py joint7.py fit7.py device.py evaluate.py choice.py compact_panel.py
physical.py address.py detection.py events.py signals.py audio_tasks.py sources.py
coordinates.py axes_panel.py target_controls.py distill_groups.py lif_projection.cu lif_projection.py lif_student.py token_table.py ctc_loss.py ctc_loss.cu alignment.py blank_bias.py digit_edits.py cell_confirm.py checkpoint_bundle.py verify_checkpoint.py cell_api.py neuron_summary.py cell_pool.py cell_panel.py shape_panel.py shape_summary.py cell_speed.py cell_groups.py cells.py cell_policy.py cell_check.py neuron_laws.cuh tasks3.py warp3.cu oracle3.py engine3.py train3.py run3.py contacts3.py run_contacts3.py resident3.py replay.py replay_panel.py kinetic_panel.py resident3.cu bench_resident3.py static3.py review_contacts3.py api3.py currents.py api_current.py continue3.py review3.py
peer_summary.py group_summary.py held_groups.py adaptive_warp.py ingress.py exchange.py resume_nmnist.py decode_cost.py api_decode.py peer_run.py peers.py peers.cu peer_service.py native_events.py reference_snn.py""".split())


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
