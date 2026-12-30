# SPDX-License-Identifier: Apache-2.0
"""State-sufficient forecasting and control. See physical.md for conventions."""
import numpy as np

T = 200
N = 100_000 // T
TRAIN = 4 * N // 5
CENTER = np.array([0., 0., 38.])
BETA = 8. / 3.
RADIUS = BETA * 38 / (2 * np.sqrt(BETA - 1))


def _rhs(s):
    x, y, z = s.T
    return np.column_stack((10 * (y-x), x*(28-z)-y, x*y-BETA*z))


def _truth(s):
    # Two RK4 steps per observation.
    h = 0.01
    for _ in range(2):
        a = _rhs(s)
        b = _rhs(s + h*a/2)
        c = _rhs(s + h*b/2)
        d = _rhs(s + h*c)
        s = s + h*(a + 2*b + 2*c + d)/6
    return s


def _plant():
    from scipy.linalg import solve_discrete_are
    dt = 0.05
    A = np.array([[1., dt], [0., 1.]])
    B = np.array([[dt**2 / 2], [dt]])
    P = solve_discrete_are(A, B, dt*np.eye(2), dt*np.eye(1))
    gain = np.linalg.solve(dt*np.eye(1) + B.T@P@B, B.T@P@A)
    limit = np.sqrt((gain @ np.linalg.solve(P, gain.T)).item())
    return dict(A=A, B=B, P=P, gain=gain, limit=limit, dt=dt)


def _energy(s, p):
    return ((s @ p["P"]) * s).sum(axis=-1)


def load(name, seed):
    rng = np.random.default_rng(seed)
    if name == "forecast":
        p = {}
        # Sample the box between the two nonzero equilibria and the origin.
        r = np.sqrt(BETA*27)
        state = rng.uniform([-r, -r, 0], [r, r, 27], (N, 3))
        for _ in range(T):
            state = _truth(state)
        k, dt = 3, .02
    elif name == "control":
        p = _plant()
        v = rng.normal(size=(N, 2))
        v *= np.sqrt(rng.random((N, 1))) / np.linalg.norm(v, axis=1, keepdims=True)
        state = v @ np.linalg.inv(np.linalg.cholesky(p["P"]))
        k, dt = 1, p["dt"]
    else:
        raise ValueError(name)
    x = np.empty((N, T, state.shape[1]), np.float32)
    y = np.empty((N, T, k), np.float32)
    for t in range(T):
        x[:, t] = state
        if name == "forecast":
            state = _truth(state)
            y[:, t] = state
            if np.any(np.linalg.norm(state-CENTER, axis=1) > RADIUS):
                raise ArithmeticError("reference left invariant ball")
        else:
            action = -state @ p["gain"].T
            y[:, t] = action
            state = state @ p["A"].T + action @ p["B"].T
    return dict(x=x, y=y, mask=np.ones((N, T), bool), ntrain=TRAIN,
                family="regression", private=p,
                meta=dict(dataset=name, seed=int(seed), dt=dt, N=N, T=T,
                          D=x.shape[2], K=k, ntrain=TRAIN))


def _step(name, task, x, u):
    x, u = np.asarray(x, np.float64), np.asarray(u, np.float64)
    p = task["private"]
    bad = ~np.isfinite(u).all(axis=1)
    u = np.where(bad[:, None], 0., u)
    if name == "forecast":
        delta = np.clip(u-CENTER, -RADIUS, RADIUS)
        length = np.linalg.norm(delta, axis=1)
        bad |= (length > RADIUS) | (np.abs(u-CENTER) > RADIUS).any(axis=1)
        nxt = CENTER + delta / np.maximum(1., length[:, None]/RADIUS)
    elif name == "control":
        clipped = np.clip(u, -p["limit"], p["limit"])
        bad |= (u != clipped).any(axis=1)
        nxt = x @ p["A"].T + clipped @ p["B"].T
        energy = _energy(nxt, p)
        bad |= energy > 1.
        nxt /= np.sqrt(np.maximum(1., energy[:, None]))
    else:
        raise ValueError(name)
    return nxt.astype(np.float32), bad


def advance(name, task, x, u):
    return _step(name, task, x, u)[0]


def _model(name, task):
    if name == "control":
        return lambda x: -x @ task["private"]["gain"].T
    if name != "forecast":
        raise ValueError(name)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    from sklearn.linear_model import LinearRegression
    n = task["ntrain"]
    x = task["x"][:n].reshape(-1, 3).astype(float)
    y = task["y"][:n].reshape(-1, 3).astype(float)
    fit = make_pipeline(StandardScaler(), PolynomialFeatures(3, include_bias=False),
                        LinearRegression()).fit(x, y-x)
    return lambda s: s + fit.predict(s.astype(float))


def compact(name, task):
    x = task["x"][task["ntrain"]:]
    model = _model(name, task)
    return model(x.reshape(-1, x.shape[2])).reshape(*x.shape[:2], -1).astype(np.float32)


def compact_rollout(name, task):
    n = task["ntrain"]
    x = task["x"][n:, 0]
    out = np.empty_like(task["y"][n:])
    model = _model(name, task)
    for t in range(out.shape[1]):
        out[:, t] = model(x)
        x = advance(name, task, x, out[:, t])
    return out


def metrics(name, task, pred):
    """Pass raw rollout predictions, including any invalid outputs."""
    n, p = task["ntrain"], task["private"]
    x, ref = task["x"][n:, 0], task["y"][n:]
    pred = np.asarray(pred, np.float64)
    if pred.shape != ref.shape:
        raise ValueError("expected test rollout shape " + str(ref.shape))
    failed = np.zeros(len(x), bool)
    valid = np.zeros(len(x), int)
    score = np.zeros(len(x))
    if name == "control":
        optimum = _energy(x, p)
        max_stage = p["dt"] * (1/np.linalg.eigvalsh(p["P"])[0] + p["limit"]**2)
    for t in range(ref.shape[1]):
        u = pred[:, t]
        nxt, bad = _step(name, task, x, u)
        failed |= bad
        valid += ~failed
        if name == "forecast":
            error = ((nxt.astype(float) - ref[:, t])**2).sum(axis=1)
            error[failed] = (2*RADIUS)**2
            score += error
        else:
            action = np.where(failed[:, None], 0., u)
            stage = p["dt"] * ((x.astype(float)**2).sum(1) + (action**2).sum(1))
            score += np.where(failed, max_stage, stage)
        x = nxt
    result = dict(failure_rate=float(failed.mean()), mean_valid_steps=float(valid.mean()))
    if name == "forecast":
        result.update(state_rmse=float(np.sqrt(score.mean()/ref.shape[1])),
                      final_state_rmse=float(np.sqrt(error.mean())))
    else:
        terminal = np.where(failed, 1., _energy(x, p))
        score += terminal
        result.update(cost=float(score.mean()), optimal_cost=float(optimum.mean()),
                      cost_ratio=float(score.sum()/optimum.sum()),
                      terminal_energy=float(terminal.mean()))
    return result
