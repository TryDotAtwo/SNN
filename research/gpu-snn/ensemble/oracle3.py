# SPDX-License-Identifier: Apache-2.0
"""Single-record NumPy adjoint for warp3.cu (45f9d28), no forward simulator.

Treat pre-reset voltages as a recorded operating point, not independent
variables. error contains the expanded per-tick partials with respect to
spikes. No batch averaging, optimizer, or derivative through an environment.
"""
import operator
import numpy as np


def _half(a):
    return np.asarray(a, dtype=np.float16).astype(np.float32)


def reference(w, portal, pre, error, *, cut=None, diagonal=False, ring=None, gain=None, adapt=None, trace=None, rule=0, box=False, banks=1):
    """Return (parameter gradient, projected-current gradient) for one warp.

    cut is the positive segment length from tick zero. The boundary stops
    adjoints only. diagonal removes recurrent spike Jacobians, retaining
    direct synaptic derivatives and the leak path through unfired cells.
    """
    tiles, groups, lanes, portal_lanes = 12, 14, 32, 30
    tensor = 4*tiles
    rows = tensor + groups
    cells = rows*lanes
    B = tiles*16*16
    W = B + tensor*lanes
    D = W + 2*groups*lanes
    R = D + groups*lanes
    L = R + groups*lanes
    U = L + cells
    weights = _half(w)
    v = _half(pre)
    err = np.asarray(error, dtype=np.float32)
    if weights.shape != (U+cells,) or v.ndim != 2 or v.shape[1] != cells or err.shape != v.shape:
        raise ValueError("expected w[10368], pre[T,1984] and expanded error[T,1984]")
    if cut is not None:
        cut = operator.index(cut)
        if cut <= 0:
            raise ValueError("cut must be a positive segment length")
    steps = len(v)
    v = v.reshape(steps, rows, lanes)
    err = err.reshape(steps, rows, lanes)
    mat = weights[:B].reshape(tiles, 16, 16)
    edges = weights[W:D].reshape(groups, 2, lanes)
    back = weights[R:L].reshape(groups, lanes)
    leak = weights[L:U].reshape(rows, lanes)
    th = weights[U:].reshape(rows, lanes)
    z = (v >= th).astype(np.float32)
    post = _half(v-z*th) if rule==2 else np.where(z == 0, v, np.float32(0))
    grad = np.zeros_like(weights)
    gm = grad[:B].reshape(mat.shape)
    ge = grad[W:D].reshape(edges.shape)
    gb = grad[R:L].reshape(back.shape)
    gl = grad[L:U].reshape(leak.shape)
    gt = grad[U:].reshape(th.shape)
    dx = np.zeros((steps, banks*lanes), dtype=np.float32)

    # Canonical tile output [r,c] occupies half-row 2*(r//8)+c%2
    # and lane 4*(r%8)+c//2. MMA operand B transposes each 8x8 half
    # of this tile, i.e. B[k,c] = output[8*(k//8)+c,k%8].
    r, c = np.indices((16, 8))
    dest = (2*(r//8)+c%2)*lanes + 4*(r%8)+c//2
    source = dest[8*(r//8)+c, r%8]
    offset = 128*np.arange(tiles)[:, None, None]
    out_idx = offset + dest
    selected = np.roll(offset, -1, axis=0) if ring is None else offset[np.asarray(ring)[:tiles]]
    in_idx = selected + source
    gain_grad = np.zeros(tensor * lanes, np.float32)
    if gain is not None:
        gain = _half(gain)
    sign = np.where(np.arange(rows) % 2, -1, 1).astype(np.float32)
    dv = np.zeros_like(th)
    ds = np.zeros_like(th)
    if adapt is not None:
        if diagonal or gain is not None or cut is not None:raise ValueError("full adaptive BPTT only")
        rho,ca,cb=_half(adapt).reshape(3,rows,lanes)
        history=_half(trace).reshape(steps,rows,lanes)
        dw=np.zeros_like(th)
        dg=np.zeros((3,rows,lanes),np.float32)
    for t in range(steps-1, -1, -1):
        if cut is not None and (t+1) % cut == 0:
            dv.fill(0)
            ds.fill(0)
        distance = th + np.abs(v[t]-th)
        phi = (np.float32(.5)*th) / (distance*distance)
        if box:phi=((v[t]>th*.5)&(v[t]<=th*1.5)).astype(np.float32)/th
        upstream=err[t]+ds
        through=dv.copy()
        if adapt is not None:
            upstream+=cb*dw
            if rule==1:through+=ca*dw
        if rule==2:
            upstream-=th*through
            gt-=z[t]*through
        else:
            through*=1.-z[t]
        firing=upstream*phi
        delta=firing+through
        if adapt is not None:
            dg[0]+=dw*history[t]
            dg[1]+=dw*(post[t] if rule==1 else v[t])
            dg[2]+=dw*z[t]
            if rule!=1:delta+=ca*dw
            dw=rho*dw-delta
        gt -= firing
        np.add.at(dx[t].reshape(banks,lanes),np.arange(rows)%banks,sign[:,None]*delta)
        grad[B:W] += delta[:tensor].ravel()
        grad[D:R] += delta[tensor:].ravel()
        if not t:
            break  # zero initial membrane and spikes
        gl += delta*post[t-1]
        prev = z[t-1]
        ge[:, 0] += delta[tensor:]*prev[:groups]
        ge[:, 1] += delta[tensor:]*prev[4:4+groups]
        gb += delta[:groups]*prev[tensor:]
        d = delta.ravel()[out_idx]
        # tensor_grad and reverse use FP16 MMA operands. The diagonal
        # traces kernel instead accumulates FP32 eligibility products.
        if not diagonal:
            d = _half(d)
        presyn = prev.ravel()[in_idx]
        if gain is not None:
            presyn = presyn * gain[in_idx]
        gm += d @ presyn.swapaxes(1, 2)
        dv = leak*delta
        if diagonal:
            continue
        # in_idx is a permutation of all tensor cells, so assign once
        # before adding the overlapping CUDA fan-in and portal terms.
        ds.reshape(-1)[in_idx] = mat.swapaxes(1, 2) @ d
        if gain is not None:
            gain_grad += ds[:tensor].ravel() * prev[:tensor].ravel()
            ds[:tensor] *= gain.reshape(tensor, lanes)
        ds[:groups] += edges[:, 0]*delta[tensor:]
        ds[4:4+groups] += edges[:, 1]*delta[tensor:]
        ds[tensor:] = back*delta[:groups]
        ds[tensor, :portal_lanes] += np.float32(portal)*delta.sum(dtype=np.float32)
    if gain is not None:
        return grad, dx, gain_grad
    if adapt is not None:return grad,dx,dg.reshape(3,cells)
    return grad, dx
