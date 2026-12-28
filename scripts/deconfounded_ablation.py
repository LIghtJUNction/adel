import math, time, json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tr_toks = torch.from_numpy(np.load("/home/lightjunction/adel-train/bin_v3/stage2_train_toks.npy").astype(np.int64))
va_toks = torch.from_numpy(np.load("/home/lightjunction/adel-train/bin_v3/stage2_val_toks.npy").astype(np.int64))
VOCAB = 8192

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d)); self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w

class SwiGLU(nn.Module):
    def __init__(self, d, h=384):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * h, bias=False); self.w3 = nn.Linear(h, d, bias=False)
    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1); return self.w3(F.silu(a) * b)

class CausalConv(nn.Module):
    def __init__(self, d, k=7, barker=False):
        super().__init__()
        self.conv = nn.Conv1d(d, d, k, groups=d, padding=k - 1)
        if barker and k == 7:
            bk = torch.tensor([-1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]) / math.sqrt(7.0)
            with torch.no_grad():
                self.conv.weight.zero_()
                self.conv.weight[:, 0, :] = 0.25 * bk.unsqueeze(0)
                self.conv.weight[:, 0, -1] += 0.75
                self.conv.bias.zero_()
    def forward(self, x):
        return self.conv(x.transpose(1, 2))[..., :x.size(1)].transpose(1, 2)

class CleanGatedDeltaMixer(nn.Module):
    def __init__(self, d=128, n_heads=8, conv_k=7, barker_init=False, head_mix="none"):
        super().__init__()
        self.H, self.dh = n_heads, d // n_heads
        self.head_mix = head_mix
        self.conv = CausalConv(d, k=conv_k, barker=barker_init)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        n_g = 2 + (1 if head_mix != "none" else 0)
        self.gates = nn.Linear(d, n_g * n_heads, bias=True)
        nn.init.constant_(self.gates.bias[:4], 2.0)
        nn.init.constant_(self.gates.bias[4:n_heads], 3.5)
        nn.init.constant_(self.gates.bias[n_heads:2*n_heads], 0.0)
        if head_mix != "none":
            nn.init.constant_(self.gates.bias[2*n_heads:3*n_heads], -3.5)
        self.o = nn.Linear(d, d, bias=False)
        self.register_buffer("nb1", torch.tensor([(h + 1) % 8 for h in range(8)], dtype=torch.long))
        self.register_buffer("nb2", torch.tensor([(h + 7) % 8 for h in range(8)], dtype=torch.long))
        self.register_buffer("nb3", torch.tensor([(h + 4) % 8 for h in range(8)], dtype=torch.long))

    def forward(self, x):
        B, L, D = x.shape
        xc = F.silu(self.conv(x))
        q, k, v = self.qkv(xc).chunk(3, dim=-1)
        q = F.normalize(q.view(B, L, self.H, self.dh), dim=-1)
        k = F.normalize(k.view(B, L, self.H, self.dh), dim=-1)
        v = v.view(B, L, self.H, self.dh)
        g = self.gates(xc)
        alpha = torch.sigmoid(g[..., :self.H])
        beta  = 2.0 * torch.sigmoid(g[..., self.H:2*self.H])
        lam = 0.25 * torch.sigmoid(g[..., 2*self.H:3*self.H]) if self.head_mix != "none" else None

        S = x.new_zeros(B, self.H, self.dh, self.dh)
        outs = []
        for t in range(L):
            kt, vt, qt = k[:, t], v[:, t], q[:, t]
            at = alpha[:, t].unsqueeze(-1).unsqueeze(-1)
            bt = beta[:, t].unsqueeze(-1)
            sk = (S * kt.unsqueeze(-2)).sum(-1)
            S = at * S + (bt * (vt - at.squeeze(-1) * sk)).unsqueeze(-1) * kt.unsqueeze(-2)
            if self.head_mix == "wagner8":
                lt = lam[:, t].unsqueeze(-1).unsqueeze(-1)
                S = (1.0 - lt) * S + lt * ((S[:, self.nb1] + S[:, self.nb2] + S[:, self.nb3]) * (1.0 / 3.0))
            elif self.head_mix == "mean":
                lt = lam[:, t].unsqueeze(-1).unsqueeze(-1)
                S = (1.0 - lt) * S + lt * S.mean(dim=1, keepdim=True)
            outs.append((S * qt.unsqueeze(-2)).sum(-1))
        return self.o(torch.stack(outs, dim=1).reshape(B, L, D))

class AblLM(nn.Module):
    def __init__(self, ffn_h=384, **kw):
        super().__init__()
        d = 128
        self.emb = nn.Embedding(VOCAB, d)
        self.layers = nn.ModuleList([
            nn.ModuleDict({"n1": RMSNorm(d), "mix": CleanGatedDeltaMixer(d, 8, **kw),
                           "n2": RMSNorm(d), "ffn": SwiGLU(d, ffn_h)}) for _ in range(4)
        ])
        self.nf = RMSNorm(d)
        self.head = nn.Linear(d, VOCAB, bias=False)
        self.head.weight = self.emb.weight
    def forward(self, idx):
        x = self.emb(idx)
        for blk in self.layers:
            x = x + blk["mix"](blk["n1"](x))
            x = x + blk["ffn"](blk["n2"](x))
        return self.head(self.nf(x))

def sample_batch(toks, B, L):
    starts = torch.randint(0, len(toks) - L - 1, (B,))
    chunk = toks[starts.unsqueeze(1) + torch.arange(L + 1).unsqueeze(0)].to(device, non_blocking=True)
    return chunk[:, :-1], chunk[:, 1:]

@torch.no_grad()
def eval_ppl(model, L, nb=16, B=16):
    model.eval()
    tl, tt, ll, lt = 0.0, 0, 0.0, 0
    stride = max(1, (len(va_toks) - L - 1) // (nb * B))
    pos = 0
    for _ in range(nb):
        xs, ys = [], []
        for _ in range(B):
            if pos + L + 1 >= len(va_toks): pos = 0
            xs.append(va_toks[pos:pos+L]); ys.append(va_toks[pos+1:pos+L+1]); pos += stride
        x, y = torch.stack(xs).to(device), torch.stack(ys).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x)
            ls = F.cross_entropy(lg.float().reshape(-1, VOCAB), y.reshape(-1), reduction="none").view(B, L)
        tl += ls.sum().item(); tt += ls.numel()
        if L >= 256:
            h = ls[:, L//2:]; ll += h.sum().item(); lt += h.numel()
    return math.exp(min(20.0, tl / tt)), (math.exp(min(20.0, ll / lt)) if lt > 0 else 0.0)

print("=== EXP 68: De-confounded Ablation (k=7 init vs Barker-7, Mean vs Wagner-8, No Crouzeix) ===", flush=True)
configs = [
    ("Conv-k7 (std init)",         dict(ffn_h=384, conv_k=7, barker_init=False, head_mix="none")),
    ("Conv-k7 (Barker) + MeanMix", dict(ffn_h=382, conv_k=7, barker_init=True,  head_mix="mean")),
    ("Conv-k7 (Barker) + Wagner8", dict(ffn_h=382, conv_k=7, barker_init=True,  head_mix="wagner8")),
    ("Conv-k7 (std) + Wagner8",    dict(ffn_h=382, conv_k=7, barker_init=False, head_mix="wagner8")),
]
res = {}
STEPS = 500
for name, cfg in configs:
    torch.manual_seed(42)
    m = AblLM(**cfg).to(device)
    non_emb = sum(p.numel() for p in m.parameters()) - m.emb.weight.numel()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=2e-4)
    t0 = time.perf_counter()
    m.train()
    for _ in range(STEPS):
        x, y = sample_batch(tr_toks, 48, 128)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m(x).float().reshape(-1, VOCAB), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
    dt = time.perf_counter() - t0
    p128, _ = eval_ppl(m, 128, 16, 16)
    p512, p512_l = eval_ppl(m, 512, 8, 8)
    p1024, p1024_l = eval_ppl(m, 1024, 4, 8)
    res[name] = {"non_emb": non_emb, "time_s": round(dt, 1), "p128": round(p128, 2), "p512_late": round(p512_l, 2), "p1024_late": round(p1024_l, 2)}
    print(f"  {name:26s} (nonEmb={non_emb:6d}p | {dt:5.1f}s) | ID@128={p128:6.2f} | OOD@512(late)={p512_l:6.2f} | OOD@1024(late)={p1024_l:6.2f}", flush=True)

with open(os.path.expanduser("/tmp/adel_deconfounded_results.json"), "w") as f:
    json.dump(res, f, indent=2)
print("EXP68_DONE", flush=True)
