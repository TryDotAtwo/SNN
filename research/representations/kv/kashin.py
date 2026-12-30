"""Independent PyTorch reference for the J=2 key side of arXiv:2612.44913v1.

Shapes: K [H,N,D], transformed Q [H,G,Q,D], G query heads per KV head.
Callers supply rotated, centered K, adding q @ (R_t mu) to every logit.
The published schedule belongs to this comparator only. The authors'
server code was not linked in v1. This file is not a serving benchmark.
"""
import math
from dataclasses import dataclass
import torch


def _sgn(x):
    return (x >= 0).to(x.dtype).mul_(2).sub_(1)


def _sym(x):
    return (x + x.mT) / 2


def _rms(x):
    return (x.square().sum((-1, -2), keepdim=True) / x.size(-1)).sqrt()


def _spectrum(x, relative):
    ev, u = torch.linalg.eigh(_sym(x.double()))
    if relative:
        ev = torch.maximum(ev, (ev[..., -1:] * 1e-12).clamp_min(1e-300))
    else:
        ev = ev.clamp_min(1e-12)
    return ev, u


def _power(eig, exponent):
    ev, u = eig
    return (u * ev.pow(exponent).unsqueeze(-2)) @ u.mT


def calibrated_transform(k, metric, noise=None):
    """Appendix B.1 symmetric A0 or eq. 9 update; input is fit-split data."""
    c = k.double().mT @ k.double() / k.size(1)
    spec = _spectrum(metric, False)
    root, inv = _power(spec, 0.5), _power(spec, -0.5)
    g = _spectrum(root @ c @ root, True)
    if noise is None:
        a = _power(_spectrum(inv @ _power(g, 0.5) @ inv, False), 0.5)
    else:
        nu, w = _spectrum(noise, True)
        gamma, u = g
        gamma, u = gamma.flip(-1), u.flip(-1)
        a = inv @ (u * (gamma / nu).pow(0.25).unsqueeze(-2)) @ w.mT
    return a / _rms(a)


def masks(heads, width, device, generator):
    """Generate the two masks once per head, never adapt them to test keys."""
    return (torch.randint(2, (heads, 2, width), generator=generator,
                          device=device) * 2 - 1).to(torch.int8)


def _bases(mask):
    d = mask.size(-1)
    x = torch.arange(d, device=mask.device, dtype=torch.float64)
    D = ((math.pi / d) * x[:, None] * (x + 0.5)).cos() * math.sqrt(2.0 / d)
    D[0].mul_(1 / math.sqrt(2))
    return D.T @ (mask[..., None] * D)


def pack_signs(s):
    pad = (-s.size(-1)) % 8
    bits = torch.nn.functional.pad((s > 0).to(torch.int32), (0, pad))
    pos = torch.arange(8, device=s.device, dtype=torch.int32)
    return (bits.unflatten(-1, (-1, 8)) << pos).sum(-1).to(torch.uint8)


def unpack_signs(data, d, dtype):
    pos = torch.arange(8, device=data.device, dtype=torch.int32)
    bits = ((data[..., None].int() >> pos) & 1).flatten(-2)[..., :d]
    return bits.to(dtype).mul_(2).sub_(1)


def _unpack_gains(code, ratio):
    # Non-negative binary16, low four fraction bits zero. Ratios include endpoints.
    word = code.int() & 65535
    top = ((word >> 5) << 4).to(torch.int16).view(torch.float16).to(ratio.dtype)
    return torch.stack((top, top * ratio * (0.35 + (word & 31) * (1.4 / 31))), -1)


def _pack_gains(c, ratio):
    # §B.2 does not specify ties or the two exponent endpoints. Use ties-to-even,
    # saturated finite top, and zero for an underflowed top.
    raw = c[..., 0].clamp(1e-8, 65504).half().contiguous().view(torch.int16).int()
    high = ((raw + 7 + ((raw >> 4) & 1)) >> 4).clamp(0, 0x7bf)
    top = (high << 4).to(torch.int16).view(torch.float16).to(ratio.dtype)
    denom = top * ratio
    rel = torch.where(denom > 0, c[..., 1] / denom, 0.35)
    low = ((rel.clamp(0.35, 1.75) - 0.35) * (31 / 1.4)).round().int()
    return ((high << 5) | low).to(torch.int16)


@dataclass
class Packed:
    signs: torch.Tensor  # H,N,2,ceil(d/8)
    gains: torch.Tensor  # H,N signed int16 storing 16 opaque bits

    @property
    def nbytes(self):
        return self.signs.nbytes + self.gains.nbytes


class TwoSigns:
    def __init__(self, a, metric, mask):
        self.a = a.double()
        bb = self.a[:, None] @ _bases(mask)
        bb = bb / _rms(bb)
        self.b = list(bb.to(metric.dtype).unbind(1))
        self.w = list(torch.linalg.inv(bb).to(metric.dtype).unbind(1))
        self.m = metric
        self.mb = [metric @ b for b in self.b]
        self.gram = [[b.mT @ mb for mb in self.mb] for b in self.b]
        self.diag = [self.gram[j][j].diagonal(dim1=-2, dim2=-1)[:, None]
                     for j in range(2)]
        self.ratio = None

    def _cost(self, e):
        return ((e @ self.m) * e).sum(-1, keepdim=True)

    def _refit(self, k, s):
        a, b = (sj @ bj.mT for sj, bj in zip(s, self.b))
        m0, m1 = a @ self.m, b @ self.m
        aa = (m0 * a).sum(-1).clamp_min(1e-12)
        bb = (m1 * b).sum(-1).clamp_min(1e-12)
        ab = (m0 * b).sum(-1)
        y0, y1 = (m0 * k).sum(-1), (m1 * k).sum(-1)
        det = (aa * bb - ab.square()).clamp_min(1e-12)
        return torch.stack(((bb * y0 - ab * y1) / det,
                            (aa * y1 - ab * y0) / det), -1).clamp_min(1e-8)

    def _error(self, k, s, c):
        return k - sum(c[..., j:j+1] * (s[j] @ self.b[j].mT) for j in (0, 1))

    def continuous(self, k, refine=True):
        # Algorithm 3. The factor lengths, damping and counts are the paper's.
        s, c = [None, None], [None, None]
        e = k
        for sweep in range(1 + (6 if refine else 0)):
            for j in (0, 1):
                r = e if not sweep else e + c[j] * (s[j] @ self.b[j].mT)
                t = r @ self.w[j].mT
                s[j] = _sgn(t)
                c[j] = t.abs().mean(-1, keepdim=True).clamp_min(1e-8)
                e = r - c[j] * (s[j] @ self.b[j].mT)
        if not refine:
            return s, torch.cat(c, -1)
        for inertia in (2.8, 1.9, 1.3):
            for _ in range(3):
                for j in (0, 1):
                    r = e + c[j] * (s[j] @ self.b[j].mT)
                    t = _sgn(e @ self.mb[j] + inertia * c[j] * self.diag[j] * s[j])
                    direction = t @ self.b[j].mT
                    md = direction @ self.m
                    gain = (r * md).sum(-1, keepdim=True) / (
                        direction * md).sum(-1, keepdim=True).clamp_min(1e-12)
                    sign = _sgn(gain)
                    val = gain.abs().clamp_min(1e-8)
                    proposal = r - (sign * val) * direction
                    ok = self._cost(proposal) < self._cost(e)
                    s[j] = torch.where(ok, sign * t, s[j])
                    c[j] = torch.where(ok, val, c[j])
                    e = torch.where(ok, proposal, e)
        for block in range(2):
            field = [e @ self.mb[j] + c[j] * self.diag[j] * s[j] for j in (0, 1)]
            for _ in range(8):
                for j in (0, 1):
                    lowest, index = (s[j] * field[j]).min(-1, keepdim=True)
                    old = s[j].gather(-1, index)
                    delta = torch.where(lowest < 0, -2 * old, 0.0)
                    s[j].scatter_add_(-1, index, delta)
                    for t in (0, 1):
                        # Row i in H_jt is column i in H_tj under symmetry.
                        col = self.gram[j][t].gather(1, index.expand_as(field[t]))
                        if t == j:
                            col.scatter_(-1, index, 0.0)
                        field[t].sub_((c[j] * delta) * col)
            if block == 0:
                refitted = self._refit(k, s)
                c = list(refitted.split(1, dim=-1))
                e = self._error(k, s, refitted)
        return s, torch.cat(c, -1)

    def encode(self, k, *, fit=False, refine=True):
        s, c = self.continuous(k, refine)
        if fit:
            self.ratio = (c[..., 1] / c[..., 0]).mean(1, keepdim=True)
        if self.ratio is None:
            raise RuntimeError("fit gain ladder on independent keys first")
        bits = _pack_gains(c, self.ratio)
        if refine:
            alt = _pack_gains(self._refit(k, s), self.ratio)
            err = lambda code: self._cost(self._error(
                k, s, _unpack_gains(code, self.ratio))).squeeze(-1)
            bits = torch.where(err(alt) < err(bits), alt, bits)
        return Packed(pack_signs(torch.stack(s, dim=2)), bits)

    def residual_for_calibration(self, k, data):
        s = unpack_signs(data.signs, k.size(-1), k.dtype).unbind(2)
        return self._error(k, s, _unpack_gains(data.gains, self.ratio))

    def measured_noise(self, k, data):
        inv = torch.linalg.inv(self.a)
        y = k.double() @ inv.mT
        e = self.residual_for_calibration(k, data).double() @ inv.mT
        rms = y.square().mean(-1, keepdim=True).sqrt()
        eta = torch.where(rms > 0, e / rms, 0.0)
        noise = eta.mT @ eta / y.size(1)
        scale = noise.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
        return torch.where(scale > 0, noise / scale, torch.eye(
            y.size(-1), dtype=noise.dtype, device=y.device))

    def fold(self, query):
        # query [H,rows,D] after positional rotation; rows may combine GQA heads.
        return [query @ b for b in self.b]

    def scores(self, folded, data, start, stop):
        """Score one caller-sized tile without reconstructing K or all signs."""
        d = folded[0].size(-1)
        c = _unpack_gains(data.gains[:, start:stop], self.ratio)
        s = unpack_signs(data.signs[:, start:stop], d, folded[0].dtype)
        return sum((q @ s[:, :, j].mT) * c[:, None, :, j]
                   for j, q in enumerate(folded))


def fit_metric(q):
    q = q.double().flatten(1, -2)
    m = q.mT @ q
    tr = m.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]
    return torch.where(tr > 0, m * (q.size(-1) / tr), torch.eye(
        q.size(-1), dtype=m.dtype, device=m.device))
