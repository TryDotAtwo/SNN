# SPDX-License-Identifier: Apache-2.0
"""Recreate the single-warp comparison from public aggregate archives. No CUDA needed."""
import io,json,sys,time,re,urllib.request,zipfile
from pathlib import Path
from statistics import median
from concurrent.futures import ThreadPoolExecutor

MAIN="1f2566c17b178c9cc42e30ea55b55ad34a5c5ebb"
EXT="8b188da4d2f49f503224203759dbc4a00efb24c9"
TASKS="image series forecast speech separation memory anomaly control symbol events".split()
MODES="frozen input bptt checkpoint truncated eprop local evolution".split()
ROOT="https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/"
BASE="/research/gpu-snn/ensemble/generation3/"

def read(ref,task,rev):
    url=ROOT+ref+BASE+task+"-"+rev+".zip"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url,timeout=40) as stream:
                with zipfile.ZipFile(io.BytesIO(stream.read())) as z:
                    d=json.loads(z.read(task+".json"))
            break
        except OSError:
            if attempt==3:raise
            time.sleep(2**attempt)
    if (d["task"],d["status"],d["revision"])!=(task,"complete",rev):
        raise ValueError("invalid source "+task)
    return d

def shown(task,z):
    if task in ("image","series","memory","events","anomaly"):return 100*(1-z)
    if task=="separation":return -z
    return z

def pick(rows):
    return min(rows,key=lambda r:(r["val_loss"],r["search_s"],r["method"]))

def brief(a):
    return {k:a[k] for k in ("method","best_step","best_train_s","search_s","val_loss","test_loss","test","changed")}

def task_summary(ref,task):
    d=read(ref,task,MAIN)
    r={a["method"]:a for a in d["rows"]}
    if set(r)!=set(MODES) or any(a["status"]!="work_complete" for a in r.values()):
        raise RuntimeError("incomplete panel "+task)
    trained=[r[k] for k in MODES[2:]]
    control=[r[k] for k in MODES[:2]]
    winner=pick(trained)
    assert winner["method"]==d["selection"]["trained"]
    eligible=[p["method"] for p in (pick(control),winner) if p["best_step"]==p["steps"]]
    extra=read(ref,task,EXT) if eligible else {"rows":[],"candidates":[],"elapsed_s":0.}
    if eligible:assert extra["parent"]==MAIN
    assert eligible==extra["candidates"]==[a["method"] for a in extra["rows"]]
    later=dict(r)
    for a in extra["rows"]:
        k=a["method"]
        assert a["curve"][0]["prefix_loss_delta"]==a["curve"][0]["prefix_val_delta"]==0
        if a["val_loss"]<r[k]["val_loss"]:
            later[k]=dict(a,search_s=r[k]["search_s"]+a["search_s"])
    a=pick([later[k] for k in MODES[2:]])
    c=pick([later[k] for k in MODES[:2]])
    m=d["compact"]
    t=r["bptt"];b=r["checkpoint"]
    equality=all(t[k]==b[k] for k in ("changed","test_loss","val_loss","best_step")) and (
        [(u["step"],u["val_loss"],u["last_batch_loss"]) for u in t["curve"]]==
        [(u["step"],u["val_loss"],u["last_batch_loss"]) for u in b["curve"]])
    delta=max(x["inference"]["first_max_abs_delta"] for x in r.values())
    changed=sum(x["inference"].get("first_decision_differences",0) for x in r.values())
    compare=dict(full_replay_curve_equal=equality,replay_time_vs_full=b["train_s"]/t["train_s"],
                 replay_storage_vs_full=b["native_buffers_bytes"]/t["native_buffers_bytes"],
                 replay_pool_vs_full=b["pool_live_observed_bytes"]/t["pool_live_observed_bytes"],
                 first_max_abs_delta=delta,first_different_decisions=changed)
    dev=d["device"]
    return dict(task=task,plan=d["plan"],source=d["source"],gpu=dev["gpu"],layout=dev["layout"],
                validation_n=d["validation_n"],test_n=d["test_n"],batching=d["batching"],
                build_s=dev["build"]["seconds"],check=d["check"],check_s=d["check_s"],prepare_s=d["prepare_s"],
                data_s=d["data_s"],centre_s=d["center_fit_s"],total_s=d["elapsed_s"]+extra["elapsed_s"],
                search_s=sum(q["search_s"] for q in list(r.values())+extra["rows"]),
                compact=m,primary=brief(winner),primary_control=brief(pick(control)),trained=brief(a),
                control=brief(c),picked=pick([a,c])["method"],comparison=compare,
                primary_infer=r[winner["method"]]["inference"],
                continuation=[{k:q[k] for k in ("method","stop","best_step","replay_s","additional_train_s")} for q in extra["rows"]],
                methods={k:{z:q[z] for z in ("test_loss","val_loss","train_s","train_records_s","best_step",
                     "best_train_s","generation_accepts","native_buffers_bytes","pool_live_observed_bytes")} for k,q in r.items()})

def make(ref,revision):
    if not all(re.fullmatch("[0-9a-f]{40}",v) for v in (ref,revision)):raise ValueError("immutable revisions")
    with ThreadPoolExecutor(len(TASKS)) as pool:
        rows=list(pool.map(lambda t:task_summary(ref,t),TASKS))
    print("task | natural compact, primary trained, extended trained, extended control | picked | steps and training s | CPU fit | search | B, rate change | forward us, period")
    for d in rows:
        name=d["task"];a=d["trained"];base=d["control"];m=d["compact"];p=d["primary"]
        pack=d["batching"];infer=d["primary_infer"]
        print(name,*[round(shown(name,q["test_loss"]),6) for q in (m,p,a,base)],d["picked"],p["method"],a["method"],base["method"],
              a["best_step"],round(a["best_train_s"],5),round(m["cost"]["fit_s"],5),round(d["search_s"],3),
              pack["replicas"],round(pack["rate_ratio"],3),round(infer["one_s"]*1e6,2),round(infer["per_record_s"]*1e6,2))
    print("primary fixed panel",*MODES)
    for d in rows:
        print(d["task"],*(round(shown(d["task"],d["methods"][k]["test_loss"]),5) for k in MODES))
    summary={}
    for name in ("replay_storage_vs_full","replay_time_vs_full","replay_pool_vs_full","first_max_abs_delta","first_different_decisions"):
        z=[d["comparison"][name] for d in rows]
        summary[name]=dict(min=min(z),median=median(z),max=max(z))
    summary["curves_equal"]=sum(d["comparison"]["full_replay_curve_equal"] for d in rows)
    summary["rate_ratio"]=median(d["batching"]["rate_ratio"] for d in rows)
    summary["valid_replays"]=sum(len(d["continuation"]) for d in rows)
    summary["improved_updates"]=sum(c["best_step"]>d["plan"]["updates"] for d in rows for c in d["continuation"])
    summary["repeated_prefix_s"]=sum(c["replay_s"] for d in rows for c in d["continuation"])
    summary["paired"]={}
    for u,v in (("primary","primary_control"),("trained","control"),("trained","primary"),("trained","compact"),("control","compact")):
        z=[d[u]["test_loss"]-d[v]["test_loss"] for d in rows]
        summary["paired"][u+"_vs_"+v]=[sum(x<0 for x in z),sum(x==0 for x in z),sum(x>0 for x in z)]
    summary["relative_to_bptt"]={}
    for name in MODES:
        z=[d["methods"][name]["train_s"]/d["methods"]["bptt"]["train_s"] for d in rows]
        win=sum(d["methods"][name]["test_loss"]<d["methods"]["input"]["test_loss"] for d in rows)
        equal=sum(d["methods"][name]["test_loss"]==d["methods"]["input"]["test_loss"] for d in rows)
        summary["relative_to_bptt"][name]=dict(time=median(z),better_than_input=win,tied_input=equal)
    print(json.dumps(summary))
    doc=dict(task="overview",revision=revision,source=ref,status="complete",main=MAIN,extension=EXT,rows=rows,summary=summary)
    Path("overview-"+revision+".json").write_text(json.dumps(doc,sort_keys=True,allow_nan=False))

if __name__=="__main__":make(*sys.argv[1:])
