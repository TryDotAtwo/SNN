# SPDX-License-Identifier: Apache-2.0
"""Build only in the disposable working directory. Original sources stay intact."""
import concurrent.futures, hashlib, json, os, re, subprocess, sys, time
from pathlib import Path
from native_build import derive as first_derive, here, root, sub


def derive(out):
    first_derive(out)
    def read(p): return (here/p).read_text()
    def write(p,txt): (out/p).write_text(txt)
    code=read("native.cuh")
    code=code[:code.index("struct Neurons")] + read("council.cuh") + "\n" + code[code.index("__device__ inline void decode"):]
    write("native.cuh",code)
    for p in ("population.cu","heads.cu"):
        write(p,read(p))

    # The two trajectories (controller and decoder) have independent banks.
    # Run the controller on every emitted slot, even when returns are sparse.
    code=read("trajectory.cu")
    code=sub(code,"forecast.audit+=j.n*32*3;", "forecast.audit+=j.n*32*6;")
    code=sub(code,"(t+1)%j.interval==0", "(t+1)%j.emit==0")
    write("trajectory.cu",code)

    code=read("enter.inl")
    code=code[:code.index("    const unsigned channel")]+code[code.index("    #pragma unroll 1"):]
    a=code.index("            if(j.filters)")
    b=code.index("        unsigned my_mask",a)
    code=code[:a]+"""
            // The original shared current stays present on every warp. The
            // addressed command adds one leak quantum on the next interval.
            if(j.loop && tick>=unsigned(j.interval)){
                const unsigned prior=((tick/j.interval)*j.interval-1)/j.emit;
                const unsigned expert=warp/unsigned(j.query_tick);
                const unsigned groups=unsigned(j.w)/unsigned(j.query_tick);
                const unsigned sender=j.loop==3 ? (expert+groups-1)%groups : expert;
                const unsigned packet=j.commands[(size_t(r)*j.slots+prior)*32+(sender&31)];
                if((packet>>1)==expert && j.loop!=1)
                    stimulus+=(packet&1 ? 1.f : -1.f)*(1.f-FAST_LIF_LEAK);
            }
        }
""" + code[b:]
    write("enter.inl",code)
    code=sub(read("leave.inl"),"if(warp==0) upper(j,r,slot,control);","""if(warp==0){
                            const int first=int(tick/j.interval)*(j.interval/j.emit);
                            for(int s=first;s<=slot;++s) upper(j,r,s,control);
                        }""")
    write("leave.inl",code)

    # [warp, pair, {leak, threshold}] already packed in native half2 order.
    # Spikes remain unit impulses even for a changed voltage threshold.
    code=(out/"body.inl").read_text()
    code=sub(code,"const __half2 v = __hfma2(leak, extra_v[g], sum);", """
            const int a=2*(int(warp)*pairs+g);
            const __half2 decay=j.filters ? unpack_half2(__float_as_uint(j.filters[a])) : leak;
            const __half2 threshold=j.filters ? unpack_half2(__float_as_uint(j.filters[a+1])) : one;
            const __half2 v = __hfma2(decay, extra_v[g], sum);""")
    code=sub(code,"__hge2_mask(v, one)", "__hge2_mask(v, threshold)")
    write("body.inl",code)
    # Expose the literal training law used by this build, avoiding a second
    # host-side copy of the device defaults.
    with (out/"population.cu").open("a") as f:
        f.write('\nextern "C" float initial_decay(){ return FAST_LIF_LEAK; }\n')


def build(out):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    derive(out)
    arch = subprocess.check_output(["nvidia-smi","--query-gpu=compute_cap","--format=csv,noheader"],
                                   text=True).splitlines()[0].strip().replace(".", "")
    flags = ["nvcc", "-std=c++17", "-O3", "-lineinfo", "-arch=sm_" + arch,
             "-Xcompiler=-fPIC", "-Xptxas=-v", "-I"+str(root), "-I"+str(here), "-I"+str(out),
             "-DHYBRID_REGION_RESIDENT_CTAS=46", "-DHYBRID_REGION_COMPUTE_WARPS=11"]
    units = [root/"region_relay.cu", out/"sync.cu", out/"population.cu", out/"heads.cu", out/"trajectory.cu"]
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
    build(Path(sys.argv[1] if len(sys.argv)>1 else "build2").resolve())
