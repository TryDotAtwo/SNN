"""NumPy float32 inference for the frozen recall/compact.py branch encoder."""
import numpy as np


EPS = np.float32(1e-5)


def _norm(state, name, affine):
    mean = state[name + '.running_mean'].astype(np.float32, copy=False)
    var = state[name + '.running_var'].astype(np.float32, copy=False)
    scale = np.float32(1) / np.sqrt(var + EPS)
    if affine:
        scale *= state[name + '.weight']
        offset = state[name + '.bias'].astype(np.float32, copy=False)
    else:
        offset = np.float32(0)
    return mean, scale, offset


def _normalize(x, params):
    mean, scale, offset = params
    x -= mean
    x *= scale
    x += offset
    return x


def _layer(x, weight, norm):
    # Conv1d is cross-correlation, with a zero outside each end of the
    # branch. Flatten in (input channel, kernel position) order to match
    # the checkpoint's [output channel, input channel, position] layout.
    n, ticks, channels = x.shape
    padded = np.pad(x, ((0, 0), (1, 1), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, 3, axis=1)
    rows = np.ascontiguousarray(windows).reshape(n * ticks, channels * 3)
    y = rows @ weight.T
    _normalize(y, norm)
    np.maximum(y, np.float32(0), out=y)
    return y.reshape(n, ticks, weight.shape[0])


class Front:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as state:
            self.layers = tuple(
                (state[f'encoder.{i}.weight'].astype(np.float32, copy=False).reshape(70, 210),
                 _norm(state, f'encoder.{i+1}', True))
                for i in (0, 3)
            )
            self.center = _norm(state, 'center', False)

    @staticmethod
    def parts(packet):
        """Raw views in reference, late-left, late-right order."""
        return packet[:, :40, ::2], packet[:, 60:, ::2], packet[:, 60:, 1::2]

    def encode(self, branch):
        """Map uint8 [N,40,70] to float32 [N,70] using fixed BN statistics."""
        x = np.log1p(branch, dtype=np.float32)
        for weight, norm in self.layers:
            x = _layer(x, weight, norm)
        return _normalize(x.mean(axis=1, dtype=np.float32), self.center)


def extract(front, packets):
    """Return independently encoded early, left and right branches."""
    return tuple(front.encode(x) for x in front.parts(packets))


def logits(e, l, r):
    """Negative mean squared distances, ordered left then right."""
    e = np.asarray(e, dtype=np.float32)
    return np.stack([-np.square(e - np.asarray(x, dtype=np.float32)).mean(axis=1)
                     for x in (l, r)], axis=1)
