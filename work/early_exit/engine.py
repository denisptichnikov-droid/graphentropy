"""Frozen GPT-2 and an actual compacting 6/9/12 exit path. No logits over the vocabulary."""
import numpy as np
import torch
from torch.nn import functional as F

LAYERS = (6, 9, 12)
STATIC = {"D6": 6, "D9": 9, "Full": 12}
GATES = ("Margin", "KNN", "Green", "Permuted")
TIMED = ("D6", "D9", "Full", "Margin", "KNN", "Green")


class Engine:
    def __init__(self, weights, device, heads=12, dtype=torch.float32):
        self.device = torch.device(device)
        self.heads = heads
        self.w = {k: torch.as_tensor(a, device=self.device, dtype=dtype)
                  for k, a in weights.items() if not k.startswith("lm_head.")}
        self.width = self.w["wte.weight"].shape[1]
        assert self.width % heads == 0
        self.pos = torch.arange(self.w["wpe.weight"].shape[0], device=self.device)

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def norm(self, x, key):
        return F.layer_norm(x, (self.width,), self.w[key+".weight"], self.w[key+".bias"], 1e-5)

    def embed(self, ids):
        return self.w["wte.weight"][ids] + self.w["wpe.weight"][:ids.shape[1]]

    def block(self, x, j, last=None):
        """If the transformer stops here, compute attention and MLP only for EOS queries."""
        prefix = f"h.{j}."
        def linear(u, key):
            k = prefix + key
            # The checkpoint uses the Conv1D (input, output) convention.
            return F.linear(u, self.w[k+".weight"].T, self.w[k+".bias"])

        b, t, d = x.shape
        u = self.norm(x, prefix+"ln_1")
        qkv = linear(u, "attn.c_attn").view(b, t, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if last is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a = a.transpose(1, 2).reshape(b, t, d)
        else:
            r = torch.arange(b, device=x.device)
            q = q.transpose(1, 2)[r, last].unsqueeze(2)
            mask = (self.pos[:t][None, :] <= last[:, None])[:, None, None, :]
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).reshape(b, d)
            x = x[r, last]
        x = x + linear(a, "attn.c_proj")
        h = linear(self.norm(x, prefix+"ln_2"), "mlp.c_fc")
        return x + linear(F.gelu(h, approximate="tanh"), "mlp.c_proj")

    def read(self, x):
        return self.norm(x, "ln_f").float()

    def trace(self, ids, last):
        x = self.embed(ids)
        rows = torch.arange(len(ids), device=self.device)
        out = []
        for j in range(12):
            x = self.block(x, j, last if j == 11 else None)
            if j+1 in LAYERS:
                out.append(self.read(x if j == 11 else x[rows, last]))
        return torch.stack(out, dim=1)

    def route(self, ids, last, heads, mode, thresholds):
        """Called inside the timed interval. No use of test labels or cached features."""
        x = self.embed(ids)
        if mode in STATIC:
            stop = STATIC[mode]
            for j in range(stop):
                x = self.block(x, j, last if j+1 == stop else None)
            pred = heads[stop].predict(self.read(x))
            return pred, torch.full_like(pred, stop)

        if mode not in GATES:
            raise ValueError(mode)
        live = torch.arange(len(ids), device=self.device)
        pred, depth = torch.empty_like(live), torch.empty_like(live)
        for j in range(12):
            level = j+1
            x = self.block(x, j, last if level == 12 else None)
            if level not in LAYERS:
                continue
            if level == 12:
                pred[live] = heads[level].predict(self.read(x))
                depth[live] = level
                break
            rows = torch.arange(len(live), device=self.device)
            y, score = heads[level].score(self.read(x[rows, last]), mode)
            pred[live], depth[live] = y, level
            # A CUDA synchronization from dynamic nonzero is deliberately inside timing.
            keep = torch.nonzero(score < thresholds[level], as_tuple=True)[0]
            if keep.numel() == 0:
                break
            if keep.numel() != len(live):
                live = live.index_select(0, keep)
                last = last.index_select(0, keep)
                x = x.index_select(0, keep)
                # Retain the width on GPU to avoid a second host synchronization.
                if x.device.type == "cpu":
                    x = x[:, :int(last.max())+1, :].contiguous()
        return pred, depth


def batches(ids, lengths, size, device):
    order = np.argsort(lengths, kind="stable")
    for start in range(0, len(ids), size):
        ix = order[start:start+size]
        width = int(lengths[ix].max())
        yield (ix, torch.as_tensor(ids[ix, :width], device=device),
               torch.as_tensor(lengths[ix]-1, device=device))


def collect(net, ids, lengths):
    out = np.empty((len(ids), 3, net.width), dtype=np.float32)
    for ix, x, last in batches(ids, lengths, 32, net.device):
        out[ix] = net.trace(x, last).cpu().numpy()
    assert np.isfinite(out).all()
    return out


def predict(net, ids, lengths, size, heads, mode, cuts):
    out = np.empty((2, len(ids)), dtype=np.int64)
    for ix, x, last in batches(ids, lengths, size, net.device):
        y, depth = net.route(x, last, heads, mode, cuts)
        out[:, ix] = torch.stack((y, depth)).cpu().numpy()
    return out
