"""Pinned, document-disjoint head adaptation workloads. Run on the worker only."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time

import torch
from torch.nn.utils.rnn import pad_sequence

# These identify data, not planner settings.
CHECKPOINTS = {
    "EleutherAI/pythia-160m": "50f5173d932e8e61f858120bcb800b97af589f46",
    "HuggingFaceTB/SmolLM2-135M": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    "HuggingFaceTB/SmolLM2-360M": "f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
}
DATA = {
    "mbpp": ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c", "full", "code"),
    "sciq": ("allenai/sciq", "2c94ad3e1aafab77146f384e23536f97a4849815", "data", "support"),
    "wiki2": ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3", "wikitext-2-raw-v1", "text"),
}
SPLITS = ("train", "validation", "test")


def event(tag, **kw):
    print(json.dumps({"event": tag, **kw}, allow_nan=False), flush=True)


def sync_time():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def memory():
    if not torch.cuda.is_available():
        return {}
    free, total = torch.cuda.mem_get_info()
    return dict(peak_alloc=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
                used_device=total-free, total=total)


def device_report():
    if not torch.cuda.is_available():
        event("host", torch=torch.__version__, cpu=platform.processor())
        return
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    event("host", torch=torch.__version__, cuda=torch.version.cuda, device=p.name,
          sm=p.multi_processor_count, capability=[p.major,p.minor],
          python=platform.python_version(), disk_free=shutil.disk_usage(".").free,
          driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                         "--format=csv,noheader"], text=True).strip(), **memory())


def files(name):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    repo, rev, directory, field = DATA[name]
    seen = set()
    docs = {}
    for split in SPLITS:
        path = hf_hub_download(repo, f"{directory}/{split}-00000-of-00001.parquet",
                               repo_type="dataset", revision=rev)
        records = pq.read_table(path, columns=[field]).column(0).to_pylist()
        docs[split] = []
        for value in records:
            if not value or not value.strip() or value.strip() in seen:
                continue
            seen.add(value.strip())
            docs[split].append(value)
        if not docs[split]:
            raise ValueError(f"no documents in {name}/{split}")
        event("documents", name=name, split=split, before=len(records), retained=len(docs[split]))
    return docs


def examples(tokenizer, docs, length):
    """One context per document. Overlength blocks keep the previous token."""
    bos = tokenizer.bos_token_id
    if bos is None:
        bos = tokenizer.eos_token_id
    if bos is None:
        raise ValueError("specify a tokenizer with a start token")
    encoded = tokenizer(docs, add_special_tokens=False, return_attention_mask=False, verbose=False)["input_ids"]
    rows = []
    for idx, row in enumerate(encoded):
        for start in range(0, len(row), length):
            prev = bos if start == 0 else row[start-1]
            rows.append((idx, torch.tensor([prev] + row[start:start+length], dtype=torch.long)))
    return sorted(rows, key=lambda r: len(r[1]), reverse=True)


def by_tokens(rows, cap):
    i = 0
    while i < len(rows):
        size = max(1, cap // (len(rows[i][1])-1))
        yield rows[i:i+size]
        i += size


def pack(rows, device):
    joined = pad_sequence([x for _,x in rows], batch_first=True)
    lens = torch.tensor([len(x)-1 for _,x in rows])
    valid = torch.arange(joined.shape[1]-1) < lens[:,None]
    ids = torch.tensor([i for i,_ in rows]).repeat_interleave(lens)
    return joined[:,:-1].to(device), joined[:,1:][valid], valid.to(device), ids


def load_model(model, revision, quant, device):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kw = dict(torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
              device_map={"": str(device)}, use_safetensors=True, revision=revision)
    if quant:
        if device.type != "cuda":
            raise ValueError("this NF4 benchmark requires CUDA")
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(model, **kw)
    model.eval().requires_grad_(False)
    return model


@torch.inference_mode()
def prepare(model_name, revision, names, folder, nf4=False, token_cap=None):
    import transformers
    from transformers import AutoTokenizer
    from importlib.metadata import version
    folder.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_report()
    event("environment", transformer=transformers.__version__, bnb=version("bitsandbytes") if nf4 else None,
          model=model_name, revision=revision, nf4=nf4, pid=os.getpid())
    start = sync_time()
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = load_model(model_name, revision, nf4, device)
    head = model.get_output_embeddings()
    if head.bias is not None or getattr(model.config,"final_logit_softcapping",None):
        raise ValueError("this benchmark requires a bias-free plain linear output")
    weight = head.weight
    vocab, hidden = weight.shape
    length = model.config.max_position_embeddings
    tied = weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()
    # Cap by communication buffers for a full head and hidden state at this precision.
    # The decoder may have other workspaces. Retry OOM by bisecting batch size.
    free = torch.cuda.mem_get_info()[0] if device.type == "cuda" else 0
    capacity = max(1,free // ((vocab + hidden)*weight.element_size())) if free else length
    cap = min(capacity,token_cap) if token_cap else capacity
    if cap < 1:
        raise ValueError("empty batch")
    event("model", load_s=sync_time()-start, vocab=vocab, hidden=hidden, tied=tied,
          footprint=model.get_memory_footprint(), max_length=length, cap=cap, **memory())
    torch.save(weight.detach().cpu(), folder/"head.pt")
    for name in names:
        t = sync_time()
        raw = files(name)
        event("fetch", dataset=name, seconds=sync_time()-t)
        path = folder/name
        path.mkdir(exist_ok=True)
        for split in SPLITS:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t = sync_time()
            records = examples(tok, raw[split], length)
            tokenize = sync_time()-t
            n = sum(len(r[1])-1 for r in records)
            x = torch.empty((n, hidden), dtype=weight.dtype)
            y = torch.empty(n, dtype=torch.long)
            doc = torch.empty_like(y)
            off = 0
            pending = list(reversed(list(by_tokens(records,cap))))
            while pending:
                rows = pending.pop()
                a, b, valid, ids = pack(rows,device)
                retry = False
                try:
                    h = model.base_model(input_ids=a, use_cache=False, return_dict=True).last_hidden_state
                    hflat = h[valid]
                    if off == 0 and split == "train":
                        # Detect an output transform missing from the cache. Only
                        # the first causal position is needed for this comparison.
                        lp = model(input_ids=a[:1,:1], use_cache=False).logits[0,0].float()
                        ref = torch.mv(weight.float(),hflat[0].float())
                        event("first_logit", max_abs=(lp-ref).abs().max().item(),
                              rms=(lp-ref).square().mean().sqrt().item(),
                              argmax_equal=lp.argmax().item()==ref.argmax().item())
                    x[off:off+len(b)].copy_(hflat)
                    y[off:off+len(b)] = b
                    doc[off:off+len(b)] = ids
                    off += len(b)
                    del h,hflat
                except torch.cuda.OutOfMemoryError:
                    if len(rows) == 1:
                        raise
                    retry = True
                if retry:
                    h = hflat = None
                    gc.collect()
                    torch.cuda.empty_cache()
                    mid = len(rows)//2
                    pending.extend([rows[mid:],rows[:mid]])
                    event("bisect", batch=len(rows))
            work = sync_time()-t
            if off != n:
                raise RuntimeError("lost labels")
            torch.save(dict(x=x,y=y,doc=doc), path/f"{split}.pt")
            event("features", data=name, split=split, docs=len(raw[split]), tokens=n,
                  hidden_bytes=x.numel()*x.element_size(), tokenize_s=tokenize, feature_s=work,
                  save_s=sync_time()-t-work, **memory())
            del x,y,doc,records
        del raw


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    ap.add_argument("data",nargs="+",choices=tuple(DATA))
    ap.add_argument("--model",default=next(iter(CHECKPOINTS)))
    ap.add_argument("--revision")
    ap.add_argument("--nf4",action="store_true")
    ap.add_argument("--token-cap",type=int)
    opt = ap.parse_args()
    prepare(opt.model,opt.revision or CHECKPOINTS[opt.model],opt.data,opt.folder,opt.nf4,opt.token_cap)
