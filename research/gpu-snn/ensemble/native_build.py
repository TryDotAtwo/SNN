# SPDX-License-Identifier: Apache-2.0
"""Build only in a disposable execution environment from an immutable SNN tree."""
from pathlib import Path
import concurrent.futures
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import time
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
spec = importlib.util.spec_from_file_location("original_build", here.parent / "build.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
sub = original.sub


def derive(out):
    original.derive(out)
    # The exact global-mailbox control and the application's update are both
    # descendants of the same source. Extract its MMA and local FMA operations.
    s = (out / "sync.cu").read_text()
    s = s[s.index("template<int Regions, bool Trace"):s.index("__global__ void execute")]
    s = s[s.index("    const float* slab"):]
    a = s.index("    const unsigned first_slot")
    b = s.index("    volatile unsigned* const cache")
    s = s[:a] + """
    const unsigned route_a = plan[4 + lane], route_b = plan[36 + lane];
    const unsigned multiplier_a = route_a & route_multiplier_mask;
    const unsigned multiplier_b = route_b & route_multiplier_mask;
""" + s[b:]
    a = s.index("    const bool send_global")
    b = s.index("        const auto recurrence", a)
    s = s[:a] + '#include "enter.inl"\n' + s[b:]
    s = sub(s, '!Relay && period == 0 ? 0 : __reduce_add_sync', '__reduce_add_sync')
    a = s.index("            if constexpr (Trace)")
    b = s.index("        __half2 old_extra", a)
    s = s[:a] + """        }
        if (j.input) {
            // Differential coding to two CUDA subpopulations within each ROI.
            // Each projection is common to all experts, with opposite half-lanes.
            #pragma unroll
            for (int r=0; r<Regions; ++r)
                current[r] = __hadd2(current[r], __floats2half2_rn(stimulus,-stimulus));
        }
""" + s[b:]
    a = s.index("    }\n    #pragma unroll\n    for (int m = 0; m < tiles; ++m) {",
                s.index("spikes[tile].b[p] = pack_half2(fired)"))
    s = s[:a] + '#include "leave.inl"\n    }\n    if (!j.voltage) return;\n' + s[s.index("    #pragma unroll", a):]
    # The original diagnostic final-store code closes the device function.
    (out / "body.inl").write_text(s)
    for part in ["enter", "leave"]:
        (out / (part + ".inl")).write_text((here / (part + ".inl")).read_text())


def build(out):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    derive(out)
    arch = subprocess.check_output(["nvidia-smi","--query-gpu=compute_cap","--format=csv,noheader"],
                                   text=True).splitlines()[0].strip().replace(".", "")
    flags = ["nvcc", "-std=c++17", "-O3", "-lineinfo", "-arch=sm_" + arch,
             "-Xcompiler=-fPIC", "-Xptxas=-v", "-I"+str(root), "-I"+str(here), "-I"+str(out),
             "-DHYBRID_REGION_RESIDENT_CTAS=46", "-DHYBRID_REGION_COMPUTE_WARPS=11"]
    units = [root/"region_relay.cu", out/"sync.cu", here/"population.cu", here/"heads.cu", here/"trajectory.cu"]
    version = subprocess.check_output(["nvcc","--version"])
    def compile(src):
        obj = out / (src.stem + ".o")
        log = out / (src.stem + ".log")
        # The cap is part of the historical build contract for the reference
        # relay. Let ptxas allocate the task kernels, then ask CUDA for capacity.
        options = flags + (["--maxrregcount=168"] if src.name=="region_relay.cu" else [])
        deps = subprocess.check_output(options+["-MM",str(src)], text=True)
        h = hashlib.sha256(version + repr(options).encode())
        for f in sorted(deps.replace("\\\n"," ").split(":",1)[1].split()):
            h.update(Path(f).read_bytes())
        key = obj.with_suffix(".key")
        if not obj.exists() or not key.exists() or key.read_text()!=h.hexdigest():
            p = subprocess.run(options+["-c",str(src),"-o",str(obj)],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            log.write_text(p.stdout)
            if p.returncode:
                print(src.name, p.stdout[:3200], file=sys.stderr, flush=True)
                raise RuntimeError(src.name)
            key.write_text(h.hexdigest())
        code = subprocess.check_output(["cuobjdump","--dump-sass",str(obj)],text=True)
        spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads",log.read_text())
        return str(obj), dict(hmma=len(re.findall(r"\bHMMA\b",code)),
                              hfma2=len(re.findall(r"\bHFMA2\b",code)),
                              max_spill_stores=max([int(a) for a,b in spills] or [0]),
                              max_spill_loads=max([int(b) for a,b in spills] or [0]))
    with concurrent.futures.ThreadPoolExecutor(min(len(units),len(os.sched_getaffinity(0)))) as pool:
        results = list(pool.map(compile, units))
    subprocess.run(flags+["--shared"]+[r[0] for r in results]+["-lcuda","-o",str(out/"native.so")],check=True)
    info = dict(arch=arch, build_seconds=time.monotonic()-start, compiler=version.decode().splitlines()[-1],
                objects={src.name: r[1] for src,r in zip(units,results)})
    (out/"build.json").write_text(json.dumps(info))
    print(json.dumps(info), flush=True)


if __name__=="__main__":
    build(Path(sys.argv[1] if len(sys.argv)>1 else "build").resolve())
