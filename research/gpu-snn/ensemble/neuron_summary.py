# SPDX-License-Identifier: Apache-2.0
"""Aggregate already-frozen decisions and matched counterfactuals. CPU only."""
import sys,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from statistics import median
import peer_summary as src

RUN="3a1cedec63df23fe953e8c072bca7689c63e2453"
POOL="471ce4c7fd7b7c66d5460c9917c0c0f098300dbb"
PREVIOUS="503140c68f8b43f1a946663547e1a63f3b3c36bf"
PREVIOUS_CODE="ddab5adbfbf5d5c37c7e3e3f6fb742fa8aba079d"
BASE="lif-0-fast-factor"
PRIOR="pre-0-fast-factor"
PCT={"image","series","memory","events","anomaly","shd","ssc","nmnist"}
FACTORS=["law","banks","slope","method"]
CONTRASTS=[("law",law,"lif") for law in ("spike","voltage","pre","post","soft","softpre")]
CONTRASTS+= [("law",x,y) for x,y in (("post","pre"),("softpre","pre"),("softpre","soft"),
                                     ("pre","voltage"),("pre","spike"),("voltage","spike"))]
CONTRASTS+= [("banks",n,0) for n in (1,4,62)]+[("banks",62,4),("banks",4,1)]
CONTRASTS+= [("slope","box","fast"),("method","factor","direct")]

def scale(t):return 100 if t in PCT else 1
def value(t,loss):return 100*(1-loss) if t in PCT else src.shown(t,loss)

def tally(x):
    return dict(n=len(x),win=sum(a>0 for a in x),tie=sum(a==0 for a in x),
        loss=sum(a<0 for a in x),median=median(x) if x else None,
        mean=sum(x)/len(x) if x else None)

def compare(rows,t):
    ix={tuple(r[k] for k in FACTORS):r for r in rows.values()}
    out={}
    for kind,x,y in CONTRASTS:
        idx=FACTORS.index(kind)
        pairs=[]
        for key,r in ix.items():
            if key[idx]!=x:continue
            other=ix.get(key[:idx]+(y,)+key[idx+1:])
            if other is not None:pairs.append((r,other))
        if not pairs:continue
        changes={s:tally([(b[s]-a[s])*scale(t) for a,b in pairs])
                 for s in ("test_loss","val_loss")}
        changes.update(same_binary=sum(a["path"]==b["path"] for a,b in pairs),
              median_train_ratio=median(a["train_s"]/b["train_s"] for a,b in pairs))
        out[f"{kind}:{x}/{y}"]=changes
    return out

def timing(s):
    return dict(us=s["one_us"],base_us=s["base_us"],batch=s["batch"],ratio=s["median_ratio"],
         orders=s["orders"],device_us=s["device_us"],calls=s["calls"],layout=s["layout"],
         setup_s=s["setup_s"],max_abs=s["max_abs"],changed=s["decisions_changed"],
         live_bytes=s["live_bytes"],actual_binary=s["code"])

def rank(r):return (r["val_loss"],r["inference_parameters"],r["train_s"],r["name"])

def collect(d,old):
    t=d["task"][len("cells_"):]
    rows={r["name"]:r for r in d["rows"] if r.get("status")=="work_complete"}
    assert BASE in rows and PRIOR in rows
    ref=rows[BASE]
    base_loss=ref["served_loss"]
    paths={k:dict(measured=v["plan"],one=timing(v["records"][0]),batch=timing(v["records"][-1]))
           for k,v in d["paths"].items()}
    def describe(name):
        if name is None:return None
        r=rows[name];p=paths[r["path"]];loss=r.get("served_loss",r["test_loss"])
        return dict(name=name,validation=value(t,r["val_loss"]),value=value(t,loss),
            loss=loss,served=("served_loss" in r),reference_value=value(t,r["test_loss"]),
            gain=(base_loss-loss)*scale(t),path=r["path"],params=r["inference_parameters"],
            train_s=r["train_s"],to_best_s=r["to_best_s"],best_step=r["best_step"],
            one=p["one"]["ratio"],batch=p["batch"]["ratio"])
    selected={k:describe(v) for k,v in d["selection"].items()}
    selected["base"]=describe(BASE);selected["prior"]=describe(PRIOR)
    same=[r for r in rows.values() if r["path"]==ref["path"]]
    selected["training"]=describe(min(same,key=rank)["name"])
    selected["training"]["paired_reference_gain"]=scale(t)*(ref["test_loss"]-
        rows[selected["training"]["name"]]["test_loss"])
    # A tighter joint contract is descriptive if that row was not exported.
    for mode in ("one","batch","joint"):
        keys=("one","batch") if mode=="joint" else (mode,)
        allowed={k for k,p in paths.items() if all(max(p[x]["orders"])<=1. for x in keys)}
        subset=[r for r in rows.values() if r["path"] in allowed]
        winner=min(subset,key=rank)
        name={"one":"single_both","batch":"batch_both","joint":"joint"}[mode]
        if name=="joint":selected[name]=describe(winner["name"])
        else:assert winner["name"]==selected[name]["name"]
        selected[name].update(eligible_paths=len(allowed),eligible_fits=len(subset))
    out=dict(task=t,revision=d["revision"],gpu=d["device"]["gpu"],plan=d["plan"],paths=paths,
        validation_n=d["validation_n"],test_n=d["test_n"],setup_s=d["setup_s"],elapsed_s=d["elapsed_s"],
        n=len(rows),attempted=len(d["rows"]),failed={r["name"]:r["status"] for r in d["rows"] if r["name"] not in rows},
        selected=selected,effects=compare(rows,t) if t!="ssc" else {},
        max_served_delta=max(abs(r.get("served_loss",r["test_loss"])-r["test_loss"]) for r in rows.values()),
        measured_representatives=sum(len(p["records"]) for p in d["paths"].values()),
        path_decisions_changed=sum(q.get("decisions_changed") or 0 for p in d["paths"].values() for q in p["records"]),
        peak_pool_observed=max(r["pool_observed"] for r in rows.values()))
    if t=="ssc":
        out["peers"]={k:dict(value=value(t,r["test_loss"]),validation=value(t,r["val_loss"]),
                       train_s=r["train_s"],params=r["params"]) for k,r in d["controls"].items()}
        out["peer_choice"]=min(d["controls"],key=lambda k:d["controls"][k]["val_loss"])
    elif old:
        assert old["test_n"]==d["test_n"] and old["fit"]==d["plan"]["fit"]
        out["earlier"]={k:dict(method=name,value=old["methods"][name]["value"],
            updates=old["updates"],gpu=old["device"]) for k,name in old["choice"].items()}
        out["peer_gain"]=scale(t)*(old["methods"][old["choice"]["peer"]]["test_loss"]-
                                    selected["single_both"]["loss"])
    if "overlap" in d:out["overlap"]=d["overlap"]
    return out


def transfer(parts):
    x=parts[0]
    assert {r["part"] for r in parts}==set(range(x["parts"]))
    assert all((r["names"],r["parts"],r["passes"])==(x["names"],len(parts),x["passes"]) for r in parts)
    groups=sum(r["groups"] for r in parts);n=sum(r["n"] for r in parts)
    models={};paired={}
    for name in x["names"]:
        correct=sum(r["models"][name]["correct"] for r in parts)
        models[name]=dict(correct=correct,accuracy=100*correct/n,
            balanced=100*sum(r["models"][name]["group_sum"] for r in parts)/groups,
            train_s=sum(r["train_s"][name] for r in parts))
    for pair,v in x["paired"].items():
        s={k:sum(r["paired"][pair][k] for r in parts) for k in v}
        a,b=pair.split(" vs ")
        if (s["only_a"]-s["only_b"]!=models[a]["correct"]-models[b]["correct"]
            or s["win"]+s["tie"]+s["loss"]!=groups):raise ValueError("inconsistent paired decisions")
        paired[pair]=s
    return dict(n=n,groups=groups,models=models,paired=paired,passes=x["passes"],devices=[p["gpu"] for p in parts])

def summary(tasks):
    a=list(tasks.values())
    def section(rows):
        # No averaging accuracy with dB, bit rate, RMSE or cost.
        def counts(x):
            return {k:v for k,v in tally(x).items() if k in ("n","win","tie","loss")}
        out={}
        for policy in ("training","prior","single_both","single","batch_both","batch","any","joint"):
            sel=[u["selected"][policy] for u in rows]
            out[policy]=dict(quality=counts([r["gain"] for r in sel]),
                    one_median=median(r["one"] for r in sel),batch_median=median(r["batch"] for r in sel),
                    changed_path=sum(r["path"]!=u["selected"]["base"]["path"] for u,r in zip(rows,sel)),
                    served=sum(r["served"] for r in sel))
            if all("confirmed" in r for r in sel):
                out[policy].update(confirmed=sum(r["confirmed"] for r in sel),
                   gains_confirmed=sum(r["confirmed"] and r["gain"]>0 for r in sel),
                   gains_unconfirmed=sum(not r["confirmed"] and r["gain"]>0 for r in sel),
                   unchanged=sum(r["name"]==BASE for r in sel))
        out["previous_peers"]=counts([u["peer_gain"] for u in rows])
        out["directions"]={}
        for key in rows[0]["effects"]:
            ef=[u["effects"][key] for u in rows if key in u["effects"]]
            out["directions"][key]={s:counts([e[s]["median"] for e in ef]) for s in ("test_loss","val_loss")}
        return out
    return dict(original_ten=section(a[:10]),all_twelve=section(a[:12]),
        policies=sum(r["attempted"] for r in a[:12]),successful=sum(r["n"] for r in a[:12]),
        paths=sum(len(r["paths"]) for r in a[:12]),checks=sum(r["measured_representatives"] for r in a[:12]),
        max_deployment_metric_shift=max(r["max_served_delta"] for r in a),
        changed_on_timing_input=sum(r["path_decisions_changed"] for r in a))

def tables(d):
    for t,u in d["tasks"].items():
        z=u["selected"]
        print(t,u["n"],u["gpu"],u["test_n"],round(u["elapsed_s"],1),
            "single",z["single_both"]["eligible_paths"],"batch",z["batch_both"]["eligible_paths"])
        for k in ("base","prior","training","single_both","batch_both","joint","any"):
            r=z[k]
            print(" ",k,r["name"],"%.6g"%(r["value"]),"ratio %.4g %.4g"%(r["one"],r["batch"]),
                  "served" if r["served"] else "reference")
    print("Transfer",d["folds"]["models"])
    print("SSC",d["tasks"]["ssc"]["peers"])
    print("Primary",d["summary"]["all_twelve"]["single_both"])

def verify_service(task,report):
    if report["parent"]!=task["revision"] or report["test_n"]!=task["test_n"]:
        raise ValueError("wrong held-out population")
    selected=task["selected"]
    base=selected["base"]
    t=task["task"]
    for policy,name in report["picks"].items():
        r=selected[policy]
        if r["name"]!=name:raise ValueError("post-hoc selection")
        which={"single_both":["one"],"batch_both":["batch"]}.get(policy,["one","batch"])
        if name==BASE:
            r.update(held={k:dict(identity=True,same_kernel=True,ratio=1.,observed_both=True)
                 for k in which},confirmed=True)
            continue
        m=report["results"][name]
        if r["served"] and r["loss"]!=m["served_loss"]:raise ValueError("deployed endpoint changed")
        loss=m["served_loss"]
        r.update(held={k:m["timing"][k] for k in which},confirmed=all(m["timing"][k]["observed_both"] for k in which),
                 gain=(base["loss"]-loss)*scale(t),loss=loss,value=value(t,loss),served=True)
        task["max_served_delta"]=max(task["max_served_delta"],abs(loss-m["test_loss"]))
    task["held_s"]=report["elapsed_s"]

def main(snapshot,revision,folder,overrides=None):
    changes={} if overrides is None else json.loads(overrides)
    older=src.read(PREVIOUS,"overview",PREVIOUS_CODE)
    old={x["task"]:x for x in older["rows"]}
    src.BASE="/research/gpu-snn/ensemble/generation5/"
    tasks=src.TASKS+["ssc"]
    codes={"cells_"+t:RUN for t in tasks}
    held="a5ff8786f8e31e936beccabb5304df10732d14f4"
    codes.update({"cells_anomaly":POOL,"cells_ssc":held,"transfer_0":held,"transfer_1":held,"transfer_2":held})
    codes.update({"confirm_"+t:held for t in tasks})
    if set(changes)-set(codes):raise ValueError("unknown override")
    codes.update(changes)
    def one(key):return src.read(snapshot,key,codes[key])
    with ThreadPoolExecutor(len(codes)) as pool:raw=dict(zip(codes,pool.map(one,codes)))
    results={t:collect(raw["cells_"+t],old.get(t)) for t in tasks}
    for t in tasks:verify_service(results[t],raw["confirm_"+t])
    folds=transfer([v for k,v in raw.items() if k.startswith("transfer_")])
    current=raw["cells_shd"]
    names={BASE,PRIOR,*current["selection"].values()}
    if (names!=set(raw["cells_ssc"]["policies"]) or names|{"adLIF","projected"}!=set(folds["models"])
            or current["plan"]["fit"]!=folds["n"]):raise ValueError("transfer set")
    report=dict(task="neuron_summary",status="complete",revision=revision,snapshot=snapshot,
        codes=codes,previous=PREVIOUS,tasks=results,summary=summary(results),folds=folds,
        adjoint=current["gradient_check"])
    tables(report)
    dest=Path(folder)/("neuron_summary-"+revision+".json")
    dest.write_text(json.dumps(report,allow_nan=False,sort_keys=True))

if __name__=="__main__":main(*sys.argv[1:])
