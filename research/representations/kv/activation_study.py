"""Activation study. Does a two-plane *post-hoc* code yield reusable addresses?
Runs on the worker only. Not a perplexity, user task or serving benchmark.
"""
import json
import math
import os
import sys
import time
from pathlib import Path
import requests
import torch
from kashin import TwoSigns, calibrated_transform, fit_metric, masks

MODEL = 'Qwen/Qwen3-0.6B-Base'
REV = 'da87bfb608c14b7cf20ba1ce41287e8de496c0cd'
CORPUS = 'b08601e04326c79dfdd32d625aee71d232d685c3'
# 2K calibration regime of KV-Kashin, 8K evaluation length of Transformer-FSQ.
LENGTHS = (2048, 8192)
# Last 128 queries: the recent-token count in KV-Kashin table 1.
# All keys (including sinks and recent) are coded to isolate the key representation.
ROWS = 128


def report(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


def fetch(url, to):
    if to.is_file():
        return
    to.parent.mkdir(parents=True, exist_ok=True)
    part = to.with_suffix(to.suffix + '.part')
    # One ordinary HTTP transfer. Reuse only complete files on worker retries.
    with requests.get(url, stream=True, timeout=(30, 180)) as response:
        if not response.ok:
            raise RuntimeError((to.name, response.status_code))
        with part.open('wb') as out:
            for block in response.iter_content(1 << 20):
                out.write(block)
    part.replace(to)


def inputs(device):
    import pyarrow.parquet as pq
    import transformers
    from transformers import AutoTokenizer, AutoModel
    root = Path(os.environ.get('KV_SCRATCH', '/tmp/kv-activation'))
    folder = root / REV
    for name in ('config.json', 'tokenizer_config.json', 'tokenizer.json',
                 'merges.txt', 'vocab.json', 'model.safetensors'):
        fetch(f'https://huggingface.co/{MODEL}/resolve/{REV}/{name}', folder / name)
    model = AutoModel.from_pretrained(str(folder), torch_dtype=torch.float16,
                                      attn_implementation='sdpa').eval().to(device)
    tok = AutoTokenizer.from_pretrained(str(folder))
    batches = []
    for part, n in zip(('train', 'validation', 'test'),
                       (min(LENGTHS), min(LENGTHS), max(LENGTHS))):
        path = root / CORPUS / (part + '.parquet')
        fetch(f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{CORPUS}/'
              f'wikitext-2-raw-v1/{part}-00000-of-00001.parquet', path)
        rows = pq.read_table(path, columns=['text']).column(0).to_pylist()
        ids = tok('\n\n'.join(rows), add_special_tokens=False, truncation=True,
                  max_length=n, return_tensors='pt').input_ids
        if ids.shape[-1] != n:
            raise ValueError((part, n, ids.shape))
        batches.append(ids.to(device))
    report('inputs', model=MODEL, revision=REV, corpus=CORPUS, transformers=transformers.__version__,
           lengths=[x.size(-1) for x in batches])
    return model, batches


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), -1) * sin


def activations(model, ids):
    # Capture actual projection inputs, including the model's own rotary tables.
    states = []
    def save(att, args, kwargs):
        x = kwargs['hidden_states'] if 'hidden_states' in kwargs else args[0]
        cos, sin = kwargs['position_embeddings']
        states.append((x.detach(), cos[0], sin[0]))
    hooks = [layer.self_attn.register_forward_pre_hook(save, with_kwargs=True)
             for layer in model.layers]
    try:
        model(input_ids=ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    if len(states) != len(model.layers):
        raise RuntimeError('some transformer layers were not visited')
    return states


def project(att, state, mu=None):
    x, cos, sin = state
    def split(z):
        return z[0].unflatten(-1, (-1, att.head_dim)).transpose(0, 1)
    q0 = att.q_norm(split(att.q_proj(x)))
    k0 = att.k_norm(split(att.k_proj(x)))
    v = split(att.v_proj(x)).float()
    q = rotate(q0, cos, sin).float().unflatten(0, (k0.size(0), -1))
    full_k = rotate(k0, cos, sin).float()
    if mu is None:
        mu = k0.double().mean(1, keepdim=True).float()
    center = rotate(mu, cos.float(), sin.float())
    # Use residual after the frozen model's own FP16 rotation/rounding.
    return q, full_k - center, center, v, mu


def with_fit(a, metric, mask, k, valid, refine):
    codec = TwoSigns(a, metric, mask)
    fit = codec.encode(k, fit=True, refine=refine)
    alt = codec.encode(valid, refine=refine)
    val = codec._cost(codec.residual_for_calibration(valid, alt)).mean((1, 2))
    return codec, fit, val


def candidates(k, q, valid, mask):
    m = fit_metric(q).float()
    eye = torch.eye(k.size(-1), device=k.device).expand_as(m)
    a0 = calibrated_transform(k, m)
    c0, f0, v0 = with_fit(a0, m, mask, k, valid, True)
    a1 = calibrated_transform(k, m, c0.measured_noise(k, f0))
    ci, _, vi = with_fit(eye, m, mask, k, valid, True)
    c1, _, v1 = with_fit(a1, m, mask, k, valid, True)
    select = torch.stack([vi, v0, v1]).argmin(0)
    best = torch.stack([eye.double(), a0, a1]).movedim(0, 1)
    chosen = best[torch.arange(k.size(0), device=k.device), select]
    c = TwoSigns(chosen, m, mask)
    c.ratio = torch.stack([ci.ratio, c0.ratio, c1.ratio]).movedim(0, 1)[
        torch.arange(k.size(0), device=k.device), select]
    cg = TwoSigns(a0, m, mask)
    cg.encode(k, fit=True, refine=False)
    return {'greedy_A0': (cg, False), 'refined_A0': (c0, True),
            'refined_selected': (c, True)}, select


def _stats(p, y, ref, out, rows, v):
    # p and ref refer to the SAME causal set. Masked logit differences are zeroed.
    top = p.argmax(-1)
    top2 = p.topk(2, -1)
    approx_top = y.argmax(-1)
    vref = out
    vhat = ref @ v
    ch = (vhat - vref).norm(dim=-1)
    diff = torch.where(rows, y - p, 0.0)
    width = diff.amax(-1) - diff.amin(-1)
    tv = (ref - p.softmax(-1)).abs().sum(-1) / 2
    gap = top2.values[..., 0] - top2.values[..., 1]
    return torch.stack([tv, ch, vref.norm(dim=-1), (top != approx_top).float(),
                        (gap > width).float(), width, torch.tanh(width / 4)], -1)


def evaluate(q, k, center, v, codecs, n):
    h, g, _, d = q.shape
    tq = q[:, :, n-ROWS:n].flatten(1, 2)
    indices = torch.arange(n, device=k.device)
    valid = indices[None, None, :] <= indices[-ROWS:].repeat(g)[None, :, None]
    mean_term = tq @ center[:, :n].mT
    base = (tq @ (k[:, :n] + center[:, :n]).mT) / math.sqrt(d)
    base.masked_fill_(~valid, -torch.inf)
    refout = base.softmax(-1) @ v[:, :n]
    rows = {}
    checks = []
    for tag, (codec, refine) in codecs.items():
        # Distinct lengths measure a new append sequence; no warm throughput claim.
        packed = codec.encode(k[:, :n], refine=refine)
        folded = codec.fold(tq)
        # Reuse the calibration length as the tile memory bound for this diagnostic.
        scores = torch.cat([codec.scores(folded, packed, t, min(n, t+min(LENGTHS)))
                            for t in range(0, n, min(LENGTHS))], -1)
        y = ((scores + mean_term) / math.sqrt(d)).masked_fill_(~valid, -torch.inf)
        rows[tag] = _stats(base, y, y.softmax(-1), refout, valid, v[:, :n])
        if tag == 'refined_selected':
            # Independent unpack/reconstruction at the scoring boundary, one token
            # per KV head. Never form an expanded key cache in the reader.
            word = packed.gains[:, -1].int() & 65535
            main = ((word >> 5) << 4).to(torch.int16).view(torch.float16).double()
            second = main * codec.ratio[:, 0].double() * (0.35 + (word & 31).double() * 1.4 / 31)
            key = torch.zeros((h, d), device=k.device, dtype=torch.float64)
            for j, scale in enumerate((main, second)):
                raw = packed.signs[:, -1, j]
                idx = torch.arange(d, device=k.device)
                signs = 2 * ((raw[:, idx//8].int() >> (idx%8)) & 1).double() - 1
                key += scale[:, None] * (codec.b[j].double() @ signs[..., None]).squeeze(-1)
            oracle = (tq.double() @ key[..., None]).squeeze(-1)
            replay = (oracle - scores[..., -1].double()).abs().amax() / math.sqrt(d)
            # Distinct sign patterns are a lower bound when gains are part of an address.
            uniques = [[torch.unique(packed.signs[i, :, j], dim=0).size(0)
                        for j in range(2)] for i in range(h)]
            source = torch.cat([w.sort(-1).values for w in folded], 0)
            distinct_floor = (source[..., 1:] != source[..., :-1]).sum(-1)
            checks = [packed.nbytes, replay.item(), uniques,
                      distinct_floor.min().item(), distinct_floor.double().mean().item()]
    return rows, checks


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required for this measurement')
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = False
    report('machine', torch=torch.__version__, cuda=torch.version.cuda,
           gpu=torch.cuda.get_device_name(), cc=torch.cuda.get_device_capability(),
           devices=torch.cuda.device_count())
    model, batches = inputs(device)
    train, val, test = [activations(model, x) for x in batches]
    # One deterministic independent realization, not a seed comparison.
    generator = torch.Generator(device=device).manual_seed(0)
    layers = {n: {} for n in LENGTHS}
    counts = {n: [] for n in LENGTHS}
    choices = []
    start = time.perf_counter()
    for layer, block in enumerate(model.layers):
        att = block.self_attn
        q, k, _, _, mu = project(att, train[layer])
        valid = project(att, val[layer], mu)[1]
        qt, kt, center, vt, _ = project(att, test[layer], mu)
        mask = masks(k.shape[0], k.shape[-1], device, generator)
        codecs, selection = candidates(k, q, valid, mask)
        choices.append(selection.cpu())
        for n in LENGTHS:
            stats, check = evaluate(qt, kt, center, vt, codecs, n)
            for name, value in stats.items():
                layers[n].setdefault(name, []).append(value.flatten(0, 1).cpu())
            counts[n].append(check)
        if layer == 0:
            report('first_layer', seconds=time.perf_counter()-start, checks=check)
    report('selection', counts_I_A0_A1=torch.cat(choices).bincount(minlength=3).tolist(),
           seconds_for_study=time.perf_counter()-start)
    for n in LENGTHS:
        rows = counts[n]
        ux = torch.tensor([r[2] for r in rows], dtype=torch.float64)
        report('addresses', length=n, payload_bytes_one_layer=rows[0][0],
               max_abs_replay_scaled_logit=max(r[1] for r in rows),
               distinct_signs_min=ux.amin((0,1)).tolist(),
               distinct_signs_mean=ux.mean((0,1)).tolist(),
               common_floor_min_active=min(r[3] for r in rows),
               common_floor_mean_active_lb=sum(r[4] for r in rows)/len(rows))
        for name, values in layers[n].items():
            metrics = torch.cat(values).double()
            tv, err, size, flip, fixed, width, tvub = metrics.T
            report('attention', length=n, path=name, rows=len(tv),
                   tv=tv.mean().item(), worst_tv=tv.max().item(),
                   rmse_ratio=(err.norm()/size.norm()).item(),
                   worst_l2=err.max().item(), top1_change=flip.mean().item(),
                   top1_certified=fixed.mean().item(), mean_spread=width.mean().item(),
                   mean_tv_upper=tvub.mean().item(),
                   max_tv_excess=(tv-tvub).max().item())
    report('done', peak_allocated=torch.cuda.max_memory_allocated())


if __name__ == '__main__':
    main()
