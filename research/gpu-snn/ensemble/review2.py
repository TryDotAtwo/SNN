# SPDX-License-Identifier: Apache-2.0
"""Reproduce paired tables from the public aggregate archives. Standard library."""
import argparse, collections, concurrent.futures, io, json, math, pathlib, re
import statistics, time, urllib.request, zipfile

BASE="https://huggingface.co/datasets/TryDotAtwo/snn-gpu-results/resolve/{}/research/gpu-snn/ensemble/generation2/"
PRIMARY="cf4ec5952be92c5f3cfdc264647cecfe3536561b"
IDENTITY="e6519f186960f39768cadc053f50cc78f8639ed5"
CROSS="9d8b02a83452322b0800687e801dc285c1cb60c8"
DEPLOY="2a876024b28558b7adfd6f7f61d175bd1f1f388c"
TASKS="image series forecast speech separation memory anomaly control symbol events".split()
PAIR=[
    ("local","baseline"),("marginal","local"),("evolution","marginal"),("evolution","local"),
    ("evolution","baseline"),("evolved_tree","evolution"),("upper","baseline"),
    ("hierarchy","upper"),("sparse","baseline"),("dense","sparse"),("learned","sparse"),
    ("combined","evolved_tree"),("combined","connected_transfer"),
    ("full","full_open"),("full","wrong_address"),("full","wrong_content"),
    ("full_sparse","full"),("readapt","full"),("full","baseline"),
    ("linear","fold_linear"),("direct_recurrent","upper"),("direct_recurrent","direct_lif"),
    ("direct_recurrent","linear"),("direct_lif","linear"),
    ("combined_skip","combined"),("skip_full","full"),("skip_full","skip_full_open"),
    ("skip_full","skip_wrong_address"),("skip_full","skip_wrong_content"),
    ("skip_readapt","skip_full"),("coupled_direct","evolved_direct"),
    ("combined_skip","coupled_direct"),("evolved_direct","direct_recurrent"),
    ("skip_full","evolved_direct")]


def fetch(request):
    task,source,revision,root=request
    file=task+"-"+source+".zip"
    path=root/file
    if not path.exists():
        url=BASE.format(revision)+file
        for retry in range(4):
            try:
                with urllib.request.urlopen(url,timeout=45) as f:
                    payload=f.read()
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    data=archive.read(task+".json")
                path.write_bytes(payload)
                break
            except (OSError,zipfile.BadZipFile) as exc:
                if retry==3: raise RuntimeError(file) from exc
                time.sleep(2**retry)
    else:
        with zipfile.ZipFile(path) as archive:
            data=archive.read(task+".json")
    r=json.loads(data)
    if r["revision"]!=source or r["task"]!=task or r["status"]!="complete":
        raise ValueError(file)
    return r


def choose(rows):
    return min(rows,key=lambda q:(q["val_loss"],q["latency_s"],q["id"]))


def short(row):
    return [row["id"],row["val_loss"],row["test_loss"],row["latency_s"]*1000]


def compare(tasks,report):
    out=dict(tasks={},comparison={},build={},execution={},stream={},n=0)
    paired=collections.defaultdict(list)
    times=collections.defaultdict(list)
    plans=collections.defaultdict(list)
    rate=collections.defaultdict(list)
    for task in tasks:
        a,b,c=[report[task,s] for s in (PRIMARY,IDENTITY,CROSS)]
        assert b["parent"]==c["parent"]==PRIMARY
        assert all(a[k]==b[k]==c[k] for k in ("shape","fit","source","emit","warps","cells"))
        assert a["widths"]==b["widths"] and c["selected_width"] in a["widths"]
        rows=a["rows"]+b["rows"]+c["rows"]
        out["n"]+=len(rows)
        by={(r["variant"],r["width"]):r for r in rows}
        assert len(by)==len(rows)
        main=[q for q in a["rows"] if q["deploy"] and q["variant"]!="compact"]
        live=[q for q in rows if q["deploy"] and q["variant"]!="compact"]
        variants=sorted({q["variant"] for q in rows if q["width"]})
        selected={k:short(choose(q for q in rows if q["variant"]==k and q["width"])) for k in variants}
        w=c["selected_width"]
        assert w==choose(q for q in a["rows"] if q["variant"]=="evolution")["width"]
        got={k:short(q) for (k,j),q in by.items() if j==w}
        def grouped(q):
            return bool(q["width"]) and q["variant"]!="connected_transfer"
        v=dict(n=[len(r["rows"]) for r in (a,b,c)],compact=short(by["compact",0]),
               connected=short(choose(q for q in live if not grouped(q))),
               main=short(choose(main)),main_ensemble=short(choose(q for q in main if grouped(q))),
               extended=short(choose(live)),ensemble=short(choose(q for q in live if grouped(q))),
               primary_spike=short(choose(q for q in main if grouped(q) and q["head"]!="linear")),
               spike=short(choose(q for q in live if grouped(q) and q["head"] not in ("linear","fold_linear"))),
               compact_test=by["compact",0]["test"],selected=selected,chosen_width=w,at_width=got,
               gene_counts_match=c["changed_gene_counts_match"],widths=a["widths"],
               time_s=[r["elapsed_s"] for r in (a,b,c)])
        out["tasks"][task]=v
        for t,k in PAIR:
            for width in a["widths"]:
                if (t,width) not in by or (k,width) not in by: continue
                p,q=by[t,width],by[k,width]
                delta=p["test_loss"]-q["test_loss"]
                paired[t+"/"+k].append([task,width,delta,p["latency_s"]/q["latency_s"]])
        for width in a["widths"]:
            plan=lambda k:a["architectures"][k+"/"+str(width)]["plan"]
            base=plan("baseline")
            full=plan("full")
            graph=plan("learned")
            assert base["incoming_contacts"]==full["incoming_contacts"]==graph["incoming_contacts"]
            assert plan("sparse")["external_contacts"]==graph["external_contacts"]
            assert base["scc_count"]==504//width
            assert by["full_open",width]["test_loss"]==by["combined",width]["test_loss"]
            g=a["genetics"][str(width)]
            plans["local_visible_sms"].append(base["sms_used"])
            plans["full_visible_sms"].append(full["sms_used"])
            plans["local_bytes"].append(base["job_live_bytes"])
            plans["return_bytes"].append(full["return_bytes_per_record"])
            plans["genetic_s"].append(g["seconds"])
            plans["sparse_slots"].append(plan("sparse")["bridge_slots"])
            plans["external_sparse"].append(plan("sparse")["external_contacts"])
            plans["external_dense"].append(plan("dense")["external_contacts"])
            for k in ("local","marginal","evolution"):
                plans["active_fraction_"+k].append(g["changes"][k]["threshold"]/(14*504))
            plans["learned_scc"].append(graph["scc_count"])
            plans["changed_fraction"].append(a["architectures"]["full/"+str(width)]["changed_fraction"])
            plans["address_count"].append(a["architectures"]["full/"+str(width)]["address_count"])
            plans["local_rate_T"].append(base["updates_s"]/1e12)
            plans["full_rate_T_"+str(full["mode"])].append(full["updates_s"]/1e12)
            plans["full_ratio_"+str(full["mode"])].append(full["forward_s"]/base["forward_s"])
            plans["full_to_open_latency"].append(by["full",width]["latency_s"]/by["full_open",width]["latency_s"])
            plans["graph_contacts"].append(base["incoming_contacts"])
            plans["distinct_w"+str(width)].append(base["distinct_pairs"])
            plans["live_bytes_"+str(full["mode"])].append(full.get("page_live",full["job_live_bytes"]))
            for k in ("baseline","full","linear","upper","direct_recurrent"):
                times[k].append(by[k,width]["latency_s"]*1000)
        plans["connected_pairs"].append(a["architectures"]["connected/0"]["plan"]["distinct_pairs"])
        plans["remapped"].append(a["architectures"]["connected/0"]["plan"]["remapped_slots"])
        plans["repairs"].append(a["architectures"]["connected/0"]["plan"]["repaired_slots"])
        for s in a["stream"].values():
            if "partition" in s["green"]:
                part=s["green"]["partition"]
                if part["allocated"]: rate["reserved_sms"].append(part["head_sms"])
            for k in ("green","ordinary"):
                if s[k].get("exact_match"):
                    rate[k+"_serial"].append(s[k]["resident_to_host_ns"]/s["serial_event"]["resident_to_host_ns"])
                    rate[k+"_drop"].append(s[k]["modeled"]["no_queue_drop_new"]/s["records"])
            if s["green"].get("exact_match") and s["ordinary"].get("exact_match"):
                rate["green_ordinary"].append(s["green"]["resident_to_host_ns"]/s["ordinary"]["resident_to_host_ns"])
        dev=a["device"]
        obj=dev["build"]["objects"]["population.cu"]
        out["build"][task]=[dev["gpu"],dev["sms"],dev["capacity"][0]["regs"],
           obj["max_spill_loads"],obj["max_spill_stores"],obj["hmma"],obj["hfma2"],
           c["device"]["capacity"][0]["regs"],c["device"]["build"]["objects"]["population.cu"]["max_spill_stores"],
           a["architectures"]["full/1"]["plan"]["mode"]]
    for k,values in paired.items():
        per_task={}
        for task in tasks:
            group=[d for n,w,d,t in values if n==task]
            per_task[task]=[sum(d<0 for d in group),sum(d==0 for d in group),
                            sum(d>0 for d in group),statistics.median(group)]
        out["comparison"][k]=dict(tasks=per_task,
            win_tie_loss=[sum(t[i] for t in per_task.values()) for i in range(3)],
            median_task_win_tie_loss=[sum((t[-1]>0)-(t[-1]<0)==s for t in per_task.values()) for s in (-1,0,1)],
            latency_ratio=statistics.median(t for _,_,_,t in values))
    def range3(d):return {k:[len(a),min(a),statistics.median(a),max(a)] for k,a in sorted(d.items())}
    out.update(execution=range3(plans),latency_ms=range3(times),stream=range3(rate))
    return out


def partial(panel):
    """The paged overlap is a cross-device contrast, not another task."""
    r=panel["events",PRIMARY]
    path="events-paged"
    root=panel["root"]
    file=root/(path+"-"+PRIMARY+".zip")
    if not file.exists():
        with urllib.request.urlopen(BASE.format(panel["revision"])+file.name,timeout=60) as f:
            file.write_bytes(f.read())
    with zipfile.ZipFile(file) as z: p=json.loads(z.read("events.json"))
    assert p["status"]=="partial" and p["source"]==r["source"]
    times=[]
    equal=0
    delta=[]
    full={q["id"]:q for q in r["rows"]}
    for q in p["rows"]:
        if not q["width"]: continue
        other=full[q["id"]]
        equal+=int(q["test_loss"]==other["test_loss"])
        delta.append(abs(q["test_loss"]-other["test_loss"]))
    for width in p["widths"]:
        for k in ("baseline","full","learned"):
            i=k+"/"+str(width)
            x,y=[rr["architectures"][i]["plan"] for rr in (p,r)]
            times.append([i,x["mode"],y["mode"],x["forward_s"],y["forward_s"],
                          x.get("page_live",x["job_live_bytes"]),y.get("page_live",y["job_live_bytes"])])
    return dict(n=len(p["rows"]),widths=p["widths"],matching=equal,compared=len(delta),
                max_abs_test_loss_delta=max(delta),execution=times)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("revision")
    parser.add_argument("--cache",type=pathlib.Path,default=pathlib.Path("public_results"))
    parser.add_argument("--out",type=pathlib.Path,default=pathlib.Path("summary.json"))
    parser.add_argument("--tasks",nargs="+",default=TASKS,choices=TASKS)
    args=parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}",args.revision): raise ValueError("require HF revision")
    args.cache.mkdir(exist_ok=True)
    requests=[(t,r,args.revision,args.cache) for t in args.tasks for r in (PRIMARY,IDENTITY,CROSS)]
    requests.append(("series",DEPLOY,args.revision,args.cache))
    with concurrent.futures.ThreadPoolExecutor(len(args.tasks)) as pool:
        data={(k[0],k[1]):v for k,v in zip(requests,pool.map(fetch,requests))}
    result=compare(args.tasks,data)
    result.update(revision=args.revision,deployment=data["series",DEPLOY])
    if "events" in args.tasks:
        result["paged"]=partial(dict(data,revision=args.revision,root=args.cache))
    args.out.write_text(json.dumps(result,sort_keys=True,allow_nan=False))
    print("N",result["n"])
    for task,v in result["tasks"].items():
        print(task,*(f"{v[p][0]}={v[p][2]:.6g}" for p in
                      ("compact","connected","main_ensemble","ensemble","spike")))
    for pair,v in result["comparison"].items():
        print(pair,v["win_tie_loss"],v["median_task_win_tie_loss"],round(v["latency_ratio"],3))


if __name__=="__main__":
    main()
