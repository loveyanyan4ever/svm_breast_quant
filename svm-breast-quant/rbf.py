"""Binary RBF-SVM inference and a standalone packed parameter format."""
from dataclasses import dataclass
from pathlib import Path
from struct import Struct

import numpy as np


# magic+version, bits per parameter, number of features, number of centers
HEADER = Struct("<4sBBH")
WIDTHS = (32, 16, 8, 7, 6, 5, 4, 3, 2)


def name(bits):
    return ("FP" if bits >= 16 else "INT") + str(bits)


def quantize(a, bits):
    """One scale per feature for centers, one for the output weights."""
    k = (1 << (bits - 1)) - 1
    peak = np.max(np.abs(a), axis=0, keepdims=True)
    scale = np.where(peak > 0, peak / k, 1.0).astype("<f4")
    codes = np.clip(np.rint(a / scale), -k, k).astype(np.int16)
    return codes, scale


def pack(q, bits):
    # Shift [-k,k] into [0,2k]. All ones is reserved, not a valid code.
    k = (1 << (bits - 1)) - 1
    if np.any(np.abs(q.astype(np.int32)) > k):
        raise ValueError("quantized value out of range")
    u = q.ravel().astype(np.int16) + k
    bit_stream = (u[:, None] >> np.arange(bits)) & 1
    return np.packbits(bit_stream.astype(np.uint8), bitorder="little").tobytes()


def unpack(buf, count, bits):
    if len(buf) != (count * bits + 7) // 8:
        raise ValueError("incorrect packed length")
    stream = np.unpackbits(np.frombuffer(buf, np.uint8), bitorder="little")
    cells = stream[:count * bits].reshape(count, bits)
    u = (cells @ (1 << np.arange(bits))).astype(np.int16)
    if np.any(u == (1 << bits) - 1):
        raise ValueError("reserved code")
    return u - ((1 << (bits - 1)) - 1)


@dataclass
class RBFNetwork:
    mean: np.ndarray
    std: np.ndarray
    gamma: np.float32
    bias: np.float32
    centers: np.ndarray
    weights: np.ndarray

    @classmethod
    def from_svm(cls, pipeline):
        scaler, svc = pipeline["scaler"], pipeline["svc"]
        if svc.kernel != "rbf" or not np.array_equal(svc.classes_, [0, 1]):
            raise ValueError("expected a fitted binary RBF SVC, 0=malignant, 1=benign")
        # The original search uses an explicit numeric gamma for the winning model.
        if svc.gamma == "scale":
            gamma = svc._gamma
        elif svc.gamma == "auto":
            gamma = 1 / svc.n_features_in_
        else:
            gamma = svc.gamma
        return cls(scaler.mean_.astype(np.float32), scaler.scale_.astype(np.float32),
                   np.float32(gamma), np.float32(svc.intercept_[0]),
                   svc.support_vectors_.astype(np.float32),
                   svc.dual_coef_[0].astype(np.float32))

    def hidden(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.mean.size or not np.isfinite(x).all():
            raise ValueError("expected a finite 2-D array with the original feature order")
        z = (x - self.mean) / self.std
        delta = z[:, None, :] - self.centers[None, :, :]
        dist2 = np.sum(delta * delta, axis=2, dtype=np.float32)
        return np.exp(-self.gamma * dist2)

    def decision_function(self, x):
        # Positive margin means benign in the original scikit-learn model.
        return np.sum(self.hidden(x) * self.weights, axis=1, dtype=np.float32) + self.bias

    def encode(self, bits):
        if bits not in WIDTHS:
            raise ValueError("unsupported width")
        n, d = self.centers.shape
        common = np.concatenate((self.mean, self.std, [self.gamma, self.bias]))
        prefix = HEADER.pack(b"RBQ1", bits, d, n) + common.astype("<f4").tobytes()
        if bits in (16, 32):
            dtype = "<f2" if bits == 16 else "<f4"
            return prefix + self.centers.astype(dtype).tobytes() + self.weights.astype(dtype).tobytes()
        c, sc = quantize(self.centers, bits)
        w, sw = quantize(self.weights, bits)
        return prefix + sc.tobytes() + sw.tobytes() + pack(c, bits) + pack(w, bits)

    @classmethod
    def decode(cls, raw):
        if len(raw) < HEADER.size:
            raise ValueError("missing header")
        magic, bits, d, n = HEADER.unpack_from(raw)
        if magic != b"RBQ1" or bits not in WIDTHS or not d or not n:
            raise ValueError("invalid model header")
        offset = HEADER.size

        def take(size):
            nonlocal offset
            block = raw[offset:offset + size]
            if len(block) != size:
                raise ValueError("truncated model")
            offset += size
            return block

        common = np.frombuffer(take((2*d+2)*4), "<f4")
        if bits in (16, 32):
            arr = np.frombuffer(take(n*(d+1)*(bits//8)), "<f2" if bits == 16 else "<f4")
            arr = arr.astype(np.float32)
            centers, weights = arr[:n*d].reshape(n, d), arr[n*d:]
        else:
            scales = np.frombuffer(take((d+1)*4), "<f4")
            c = unpack(take((n*d*bits+7)//8), n*d, bits).reshape(n, d)
            w = unpack(take((n*bits+7)//8), n, bits)
            centers = c.astype(np.float32) * scales[:d]
            weights = w.astype(np.float32) * scales[d]
        if offset != len(raw):
            raise ValueError("unexpected trailing data")
        return cls(common[:d], common[d:2*d], common[-2], common[-1], centers, weights)

    @classmethod
    def load(cls, path):
        return cls.decode(Path(path).read_bytes())
