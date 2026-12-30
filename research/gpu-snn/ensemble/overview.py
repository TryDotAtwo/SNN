# SPDX-License-Identifier: Apache-2.0
"""Join only published aggregate archives. All choices use validation loss."""
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import time
from urllib.request import urlopen
from zipfile import ZipFile
from statistics import median

root="https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/"
tasks="image series forecast speech separation memory anomaly control symbol events".split()
versions={k:"e0434e94f9443886ec82de70c49052ab90bd47da" for k in tasks}
versions.update(control="c21bce975a711c522b0f815a061bbfc2762b691a",
                events="d10b01e44ba06aeff322f6e033ca1813044b2dcb")


def fetch(name,snapshot,revision=None):
    rev=revision or versions[name]
    path="research/gpu-snn/ensemble/"+name+"-"+rev+".zip"
    target=Path(path.split("/")[-1])
    if not target.exists():
        for attempt in range(4):
            try:
                with urlopen(root+snapshot+"/"+path,timeout=45) as f:
                    data=f.read()
                with ZipFile(io.BytesIO(data)) as z: z.read(name+".json")
                target.write_bytes(data)
                break
            except OSError:
                if attempt==3: raise
                time.sleep(2**attempt)
    with ZipFile(target) as z: x=json.loads(z.read(name+".json"))
    if x["revision"]!=rev or x["task"]!=name or x["status"]!="complete":
        raise ValueError(path)
    return x


def one(d):
    m={r["id"]:r for r in d["rows"]}
    if len(m)!=len(d["rows"]): raise ValueError("duplicate result")
    def select(cond):
        return min((r for k,r in m.items() if cond(k)),
                   key=lambda a:(a["val_loss"],a["latency_s"]))
    def brief(r):
        return [r["id"],r["val_loss"],r["test_loss"],r["latency_s"]*1000]
    conn=select(lambda k:k.startswith("connected/"))
    ensemble=select(lambda k:k.startswith(("warp","cta")) and "_deleted" not in k)
    spiking=select(lambda k:k.startswith(("warp","cta")) and k.endswith("/spiking") and "_deleted" not in k)
    full=select(lambda k:k.startswith(("warp","cta")) and not any(w in k for w in ("_deleted","_small")))
    matched=select(lambda k:k.startswith(("warp_fixed/","cta2_fixed/")))
    head=matched["id"].split("/")[1]
    contrast={}
    for g in ("warp","cta2"):
        pairs={kind:m[g+"_"+kind+"/spiking"]["test_loss"] for kind in
               ("fixed","independent","joint","views","open","return","replay","dynamic","small")}
        slower=g+"_return_sparse/spiking"
        if slower in m: pairs["slower"]=m[slower]["test_loss"]
        stream=d["stream"][g+"_fixed"]
        services={}
        for name in ("serial_event","ordinary","green"):
            s=stream[name]
            services[name]=dict(status=s["status"],observed=s.get("producer_sms_observed"),
                covered=s.get("completed"),lost=s.get("actual_lost"),
                prefix=s.get("before_fallback"),early=s.get("decisions_before_last_publication"),
                setup_ns=s["setup_ns"],partition=s.get("partition"),on_producer=s.get("primary_sm_seen_in_producer"),
                gpu_s=s.get("device_span_ns",0)/1e9,returned_s=s.get("resident_to_host_ns",0)/1e9,
                p95_ns=s.get("first_cta_to_decision_ns",{}).get("p95"),
                output_period=s.get("decision_period_ns"),modeled=s.get("modeled"))
        plan=d["architectures"][g+"_fixed"]["plan"]
        diversity={kind:d["architectures"][g+"_"+kind]["diversity"] for kind in
                   ("fixed","independent","views","joint","dynamic")}
        contrast[g]=dict(quality=pairs,plan=plan,services=services,diversity=diversity,
                         adaptation=d["adaptation"][g],
                         return_traffic=d["architectures"][g+"_return"]["plan"],
                         matched_nonspike=select(lambda k:k.startswith(g+"_fixed/") and
                                        not k.endswith("/spiking"))["test_loss"])
    ref=d["reference"]
    speed={k:round(v["ms"],6) for k,v in ref["rows"].items() if v["status"]=="ok"}
    gpu=d["device"]
    return dict(rows=len(m),gpu=gpu["gpu"],sms=gpu["sms"],ticks=ref["ticks"],
                exact=ref["bitwise_parity"],mode=ref["connected_mode"],speed_ms=speed,
                resource=gpu["capacity"][0],build=gpu["build"],
                compact=brief(m["compact"]),connected=brief(conn),ensemble=brief(ensemble),
                full=brief(full),spiking=brief(spiking),connected_spike=brief(m["connected/spiking"]),
                compact_test=m["compact"]["test"],ensemble_test=ensemble["test"],
                raw_upper=d["raw_upper"],fixed=brief(matched),same_head=brief(m["connected/"+head]),
                fixed_spike=brief(select(lambda k:k in ("warp_fixed/spiking","cta2_fixed/spiking"))),
                first_diff=max(r.get("first_max_abs_delta",0) for r in m.values()),
                rate_selected=d["selected_all"]["choice"],limited=d.get("limited"),
                contrast=contrast,restored=d.get("restored"),study_s=d["elapsed_s"]+
                           d.get("restored",{}).get("elapsed_s",0))


def run(snapshot):
    with ThreadPoolExecutor(len(tasks)) as pool:
        results=dict(zip(tasks,pool.map(lambda name:one(fetch(name,snapshot)),tasks)))
    for name,x in results.items():
        print(name,"n",x["rows"]," ".join("%s=%s:%.6g@%.3f"%(k,x[k][0],x[k][2],x[k][3])
              for k in ("compact","connected","ensemble","spiking","connected_spike")),flush=True)
    print("ROWS",sum(x["rows"] for x in results.values()))
    print("EXACT",[(k,v["exact"]) for k,v in results.items() if set(v["exact"].values())!={"equal"}])
    print("DIFF",[(k,x["first_diff"]) for k,x in results.items() if x["first_diff"]])
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("snapshot")
    parser.add_argument("--out",type=Path,default=Path("joined.json"))
    a=parser.parse_args()
    a.out.write_text(json.dumps(run(a.snapshot),sort_keys=True,allow_nan=False))
