# SPDX-License-Identifier: Apache-2.0
"""Read only the published aggregates and reconstruct the contact/latency contrasts."""
from pathlib import Path
import sys,json,io,time,re,zipfile,urllib.request,statistics as st
from concurrent.futures import ThreadPoolExecutor
import review3
from review3 import TASKS,shown
PANEL="d571e861f0e080dd61e220677f9f3a71e78042c2"
OVERVIEW="2215f92d17e81c14300d0256c21d867e5169bf1b"
CONTACT="903cc54652f38766710a24889ab02726d47c68bd"
SERVING="31e743e6217821bd6819e61204775c80f00edd48"
FIXED="c61747df10b11f2c959e57033d596540b23586d5"
UPDATED="f7195b3813c947f0cb07aa304f5b3cdbdf83223f"
ARMS="direct random_ring learn_ring gain factor combined warm_direct warm_combined synapses fold_synapses".split()

def load(ref,name,v):
    url=review3.ROOT+ref+review3.BASE+"contacts/"+name+"-"+v+".zip"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url,timeout=40) as f:
                with zipfile.ZipFile(io.BytesIO(f.read())) as z:
                    d=json.loads(z.read(name+".json"))
            break
        except OSError:
            if attempt==3:raise
            time.sleep(2**attempt)
    if (d["task"],d["revision"],d["status"])!=(name,v,"complete"):
        raise ValueError("bad report "+name)
    return d

def summarize(ref,record):
    task=record["task"]
    main=load(ref,task,CONTACT)
    service=load(ref,task,SERVING)
    fixed=load(ref,task,UPDATED if task in ("series","forecast") else FIXED)
    if service["parent"]!=CONTACT or fixed["parent"]!=CONTACT:raise ValueError("model version")
    if main["source"]!=record["source"]:raise ValueError("data version")
    raw=[main["initial"]]+main["rows"]+fixed["rows"]
    assert [r["method"] for r in raw]==ARMS
    def selection(rows):
        return min(rows,key=lambda r:r["val_loss"])["method"]
    assert selection(raw[:-2])==main["selection"]
    assert selection(raw[-2:])==fixed["selection"]
    measurements=[]
    for z in service["serve"]+fixed["serve"]:
        profile=z["build"]
        score=next(r for r in raw if r["method"]==z["method"])["test_loss"]
        costs={key:st.mean(q)*1e6 for key,q in z["device"].items()}
        measurements.append(dict(method=z["method"],bit_exact=z["bit_exact"],max_error=z["peak_error"],
            score_change=z["resident_loss"]-z["reference_loss"],reference_delta=z["reference_loss"]-score,
            different=z["differences"],total=z["decisions"],records=z["records"],layout=z["layout"],
            core=z["core"],batch_layout=z["batch_layout"],device_us=costs,device_burst=z["batch"],
            burst_period_us=1e6*st.mean(z["device_batch"]["batch"])/z["batch"],
            test_period_us=1e6*z["test_period_s"],generic_us=z["host"]["generic"]*1e6,
            resident_us=z["host"]["resident"]*1e6,host_ratio=z["host"]["generic"]/z["host"]["resident"],
            scratch_bytes=z["scratch_bytes"],packed_bytes=z["packed_bytes"],bridge_bytes=z["bridge_bytes"],
            compiled_s=profile["compile_s"],fresh=profile["fresh"],setup_s=z["setup_s"],
            breakeven_calls=z["amortization_calls"]))
    def strip(a):
        return {k:a[k] for k in ("val_loss","test_loss","best_step","best_train_s","train_s","search_s",
                 "changed_addresses","changed_amplitudes","generation_accepts","native_buffers_bytes",
                 "extra_proposal_records","changed","test","implementation") if k in a}
    return dict(task=task,gpu=main["device"]["gpu"],seed=main["seed"],initial_match=main["initial"]["matched"],
         mismatch_delta=main["initial"]["val_delta"],reconstruction_s=main["initial"]["replay_s"],
         methods={a["method"]:strip(a) for a in raw},selection=selection(raw),
         cold=main["cold"],warm=main["warm"],contact=main["selection"],fixed=fixed["selection"],
         joint_cost_s=sum(r["search_s"] for r in raw[1:]),compact=record["compact"]["test_loss"],
         first_panel=record["trained"]["test_loss"],frozen_control=record["control"]["test_loss"],
         ticks=record["plan"]["ticks"],inference=measurements,isolated=service.get("isolation"),
         public_fit=fixed.get("public_fit"))

def compare(rows,u,v):
    def score(d,k):
        if k in ("compact","first_panel","frozen_control"):return d[k]
        return d["methods"][k if k in ARMS else d[k]]["test_loss"]
    delta=[score(d,u)-score(d,v) for d in rows]
    return [sum(a<0 for a in delta),sum(a==0 for a in delta),sum(a>0 for a in delta)]

def render(data):
    rows=data["rows"]
    print("task matched",*ARMS,"choice previous compact")
    for d in rows:
        name=d["task"]
        print(name,int(d["initial_match"]),*(round(shown(name,d["methods"][k]["test_loss"]),5) for k in ARMS),
              d["selection"],round(shown(name,d["first_panel"]),5),round(shown(name,d["compact"]),5))
    print("method, update and training s | time for all additional training searches | single record host, CUDA response for direct/combined/static | static peak error")
    for d in rows:
        q=d["methods"][d["selection"]]
        indices=[d["inference"][i] for i in (0,1,-1)]
        print(d["task"],q["best_step"],round(q["best_train_s"],5),round(d["joint_cost_s"],3),
              *[(round(a["resident_us"],2),round(a["device_us"]["response"],2)) for a in indices],
              indices[-1]["max_error"])
        if d["isolated"]:
            for a in d["isolated"]:
                print("isolated",d["gpu"],a["batch"],a["ticks"],*[round(1e6*st.mean(a["cost"][k]),4)
                     for k in ("original","fixed","variable")])
    print(json.dumps(data["summary"]))

def main(ref,rev):
    if not all(re.fullmatch("[a-f0-9]{40}",a) for a in (ref,rev)):raise ValueError("immutable revisions")
    base=review3.read(PANEL,"overview",OVERVIEW)
    with ThreadPoolExecutor(len(TASKS)) as pool:
        rows=list(pool.map(lambda r:summarize(ref,r),base["rows"]))
    pairs=[(k,"direct") for k in ARMS[1:]]+[
        ("learn_ring","random_ring"),("warm_combined","warm_direct"),("fold_synapses","factor"),
        ("selection","direct"),("selection","compact"),("selection","first_panel"),
        ("selection","frozen_control"),("warm","direct"),("cold","direct")]
    report=dict(task="overview",revision=rev,source=ref,primary=PANEL,rows=rows,status="complete")
    summary=report["summary"]={"contrasts":{u+"_vs_"+v:compare(rows,u,v) for u,v in pairs}}
    points=[a for r in rows for a in r["inference"]]
    summary.update(matches=sum(d["initial_match"] for d in rows),profiles=len(points),
        exact=sum(t["bit_exact"] for t in points),decisions=sum(t["total"] for t in points),
        differences=sum(t["different"] for t in points),max_error=max(a["max_error"] for a in points),
        max_score_delta=max(abs(a["score_change"]) for a in points),
        max_generic_delta=max(abs(a["reference_delta"]) for a in points),
        reconstruction_s=sum(d["reconstruction_s"] for d in rows))
    for label,i in (("direct",0),("combined",1),("static",-1)):
        profile=[r["inference"][i] for r in rows]
        ratios=[q["host_ratio"] for q in profile]
        summary[label]=dict(min_speedup=min(ratios),median_speedup=st.median(ratios),max_speedup=max(ratios),
                  median_compile_s=st.median(a["compiled_s"] for a in profile),
                  response_relative=st.median(a["device_us"]["response"]/d["inference"][0]["device_us"]["response"]
                                                for a,d in zip(profile,rows)),
                  period_relative=st.median(a["burst_period_us"]/d["inference"][0]["burst_period_us"]
                                              for a,d in zip(profile,rows)))
    render(report)
    Path("overview-"+rev+".json").write_text(json.dumps(report,sort_keys=True,allow_nan=False))
if __name__=="__main__":main(*sys.argv[1:])
