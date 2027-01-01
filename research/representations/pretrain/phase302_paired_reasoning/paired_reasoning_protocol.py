"""One-use root-owned paired contrast protocol, PRIVATE generation/evaluation.

Do NOT use new examples or predictions to fit/select any current or
subsequent candidate. Three explicit operations: freeze, generate, score.
No import-time data loading; model/source/exposure files verified against
the frozen manifest. Never print raw source, answers, or per-case outputs.
"""
from pathlib import Path
import argparse
import base64
import hashlib
import json
import secrets
import sys
from paired_reasoning_contrast import Case, Pair, collect, input_key
from paired_reasoning_eval import decode_frozen, evaluate

HERE=Path(__file__).resolve().parent
MODEL_FILES=(
 "phase234_causal_query_library.private.bin",
 "phase194_local_joint_direct.private.bin",
 "phase194_local_joint_baseline.private.bin",
 "phase194_local_joint_rta.private.bin",
)
# Complete previously exposed raw input sources including Phase270. The
# official files are all existing prior generator JSON; ONLY question/query
# keys are extracted. No previous or new answers used for admission.
EXPOSURE_JSONL=(
 "prontoqa_train_inputs.jsonl",
 "prontoqa_raw_query_validation_inputs.jsonl",
 "prontoqa_raw_query_gate_validation_inputs.jsonl",
 "phase195_transfer_inputs.private.jsonl",
 "phase252_transfer_inputs.private.jsonl",
)
EXPOSURE_OFFICIAL=('prontoqa_v1_source/1hop_random_seed344131100.json', 'prontoqa_v1_source/1hop_random_seed3615353133.json', 'prontoqa_v1_source/1hop_random_seed643115468.json', 'prontoqa_v1_source/1hop_random_seed738281082.json', 'prontoqa_v1_source/2hop_random_seed1696989303.json', 'prontoqa_v1_source/2hop_random_seed3257614208.json', 'prontoqa_v1_source/2hop_random_seed3261127494.json', 'prontoqa_v1_source/2hop_random_seed3664230358.json', 'prontoqa_v1_source/3hop_random_seed2945913170.json', 'prontoqa_v1_source/4hop_random_seed3681536935.json', 'prontoqa_v1_source/5hop_random_seed2981279729.json', 'prontoqa_v1_source/6hop_random_seed3853956693.json')
FREEZE="paired_reasoning_freeze.private.json"
DATA="paired_reasoning_source.private.json"
SEALED="paired_reasoning_source_receipt.private.json"
RESULT="paired_reasoning_result.json"


def p(name):return HERE/name

def info(name):
    q=p(name)
    z=q.read_bytes()
    return {"bytes":len(z),"sha256":hashlib.sha256(z).hexdigest()}

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode("ascii")

def exclusive(name,obj):
    with p(name).open("xb") as f:f.write(canonical(obj))

def load(name):
    return json.loads(p(name).read_bytes())

def source_files():
    # Actual imported local evaluator/generator/decoder dependency snapshot.
    # Include self explicitly. Python standard-library behavior version-bound.
    A={Path(__file__).resolve()}
    for m in tuple(sys.modules.values()):
        f=getattr(m,"__file__",None)
        if f:
            q=Path(f).resolve()
            if q.is_relative_to(HERE) and q.suffix==".py":A.add(q)
    return tuple(sorted(str(f.relative_to(HERE)) for f in A))

def unchanged(m):
    if m["python"]!=sys.version:raise ValueError("different Python environment")
    for key in ("models","sources","prior_inputs"):
        for name,expected in m[key].items():
            if info(name)!=expected:raise ValueError("frozen artifact changed: "+name)


def freeze(pairs_per_depth,max_attempts,bits,record_cap,seconds):
    """One actual seed sampled once BEFORE any new source generation.

    Default 250 pairs/depth comes from the existing 1000-case Phase270
    budget and two equal-size depth strata: 1000/(2*2). Caller may choose
    a different prespecified resource budget, never after source/score.
    """
    if any(p(n).exists() for n in (FREEZE,DATA,SEALED,RESULT)):
        raise ValueError("one-use protocol already started")
    if (type(pairs_per_depth)is not int or pairs_per_depth<=0 or pairs_per_depth % 2 or
        type(max_attempts)is not int or max_attempts<2*pairs_per_depth or
        type(bits)is not int or bits<2 or type(record_cap)is not int or record_cap<=0 or
        not 0<seconds<float("inf")):
        raise ValueError("explicit frozen acquisition/evaluation budget")
    m={"scope":"custom matched-unigram opposite entailment signed Horn contrast; no fit; one-use",
       "python":sys.version,
       "models":{n:info(n) for n in MODEL_FILES},
       "sources":{n:info(n) for n in source_files()},
       "prior_inputs":{n:info(n) for n in EXPOSURE_JSONL+EXPOSURE_OFFICIAL},
       "seed":secrets.randbits(256),
       "strata":[[1,pairs_per_depth],[2,pairs_per_depth]],
       "max_attempts":max_attempts,"bits":bits,"record_cap":record_cap,"seconds":seconds,
       "selection":"exactly balanced query sign and True-first presentation independently shuffled per stratum; both members new across prior exposed raw inputs and new pairs; whole pair rejected on duplicate; no gold/model score admission; grammar/oracle/equality failure aborts",
       "metrics":"full stopped raw target NLL summed over each pair, all-string MAP, per-case and both-correct, strict both probability directions, actual incremental answer CP bits relative same input",
       "scope_limits":"not official ID distribution or general reasoning proof, no reuse for fitting/selection"}
    exclusive(FREEZE,m)
    return {"frozen":True,"strata":m["strata"],"manifest_sha256":info(FREEZE)["sha256"]}


def prior_keys():
    K=set()
    for name in EXPOSURE_JSONL:
        with p(name).open("rb") as f:
            for line in f:
                z=json.loads(line)
                K.add(input_key(base64.b64decode(z["source"],validate=True),
                                base64.b64decode(z["query"],validate=True)))
    for name in EXPOSURE_OFFICIAL:
        for z in load(name).values():
            e=z["test_example"]
            K.add(input_key(e["question"].encode(),e["query"].encode()))
    return K


def wire_case(c):
    return [c.source.decode("ascii"),c.query.decode("ascii"),c.answer.decode("ascii"),c.depth]

def read_case(c):
    return Case(c[0].encode("ascii"),c[1].encode("ascii"),c[2].encode("ascii"),c[3])


def generate():
    if any(p(n).exists() for n in (DATA,SEALED,RESULT)):
        raise ValueError("new source already generated or scored")
    m=load(FREEZE);unchanged(m)
    # Dedup against only raw source/query. Entire pair accepted or excluded.
    old=prior_keys()
    pairs,stats=collect(m["seed"],m["strata"],m["max_attempts"],old)
    exclusive(DATA,[[wire_case(q.first),wire_case(q.second)] for q in pairs])
    z={"source":info(DATA),"freeze":info(FREEZE),**stats,"prior_unique_input_keys":len(old)}
    exclusive(SEALED,z)
    # No raw input, answer, per-example result in public/aggregate receipt.
    return z


def score():
    if p(RESULT).exists():raise ValueError("one-use fixed result already exists")
    m=load(FREEZE);unchanged(m);r=load(SEALED)
    if r["source"]!=info(DATA) or r["freeze"]!=info(FREEZE):
        raise ValueError("new sealed source or manifest changed")
    if not r["complete"]:
        z={"complete":False,"reason":"frozen source acquisition incomplete","source_receipt":r}
    else:
        pairs=tuple(Pair(read_case(a),read_case(b)) for a,b in load(DATA))
        # No model read prior to manifest verification and source seal.
        E=decode_frozen(*(p(n).read_bytes() for n in MODEL_FILES))
        z=evaluate(pairs,tuple(tuple(q) for q in m["strata"]),E,
                   bits=m["bits"],record_cap=m["record_cap"],seconds=m["seconds"])
        z["source_receipt"]=r
    exclusive(RESULT,z)
    return z


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cmd=cli.add_subparsers(dest="cmd",required=True)
    f=cmd.add_parser("freeze")
    f.add_argument("--pairs-per-depth",type=int,default=250)
    f.add_argument("--max-attempts",type=int,required=True)
    f.add_argument("--bits",type=int,required=True)
    f.add_argument("--record-cap",type=int,required=True)
    f.add_argument("--seconds",type=float,required=True)
    cmd.add_parser("generate")
    cmd.add_parser("score")
    a=cli.parse_args()
    if a.cmd=="freeze":z=freeze(a.pairs_per_depth,a.max_attempts,a.bits,a.record_cap,a.seconds)
    elif a.cmd=="generate":z=generate()
    else:z=score()
    print(json.dumps(z,indent=2))

