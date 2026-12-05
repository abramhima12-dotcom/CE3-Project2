# p2_step5_cnn.py : small CNN channel estimator (input = LS pilots as a time-frequency image).
# Train on TDL-A and TDL-C, test on TDL-B and TDL-D (unseen). Compare with LS and LMMSE.
# Needs:  pip install torch   (CPU version is enough)       Run: python p2_step5_cnn.py
# Takes about 2-5 minutes on a laptop CPU. Needs ofdm_lib.py in the same folder.
import time, numpy as np, torch, torch.nn as nn
import matplotlib.pyplot as plt
from ofdm_lib import *

torch.manual_seed(0); rng = np.random.default_rng(5)
P = numerology(mu=0, nfft=512, nused=300)
bins = used_bins(P["nfft"], P["nused"]); NU = P["nused"]
FC = 3.5e9; SPB = 15; PIL_SYM = np.array([0, 7, 14]); PIL_SC = np.arange(0, NU, 4)
K = 2; M = 4; sym_len = P["nfft"] + P["cp"]

def gen_H(profile, ds, speed, nblocks):
    g, sdel = tdl_gains(profile, ds, P["fs"], speed, FC, nblocks, SPB, sym_len, rng)
    return true_H(g, sdel, P["nfft"], bins).reshape(nblocks, SPB, NU)

def interp_matrix(xp, n):
    return np.stack([np.interp(np.arange(n), xp, np.eye(len(xp))[i]) for i in range(len(xp))], axis=1)
Tf = interp_matrix(PIL_SC, NU)            # (300, 75)  frequency interpolation
Tt = interp_matrix(PIL_SYM, SPB)          # (15, 3)    time interpolation

def noisy_ls(H, sigma2):
    """LS estimate at pilots = H + noise (pilot has unit power).  sigma2: (nb,) noise variance per RE."""
    Hp = H[:, PIL_SYM][:, :, PIL_SC]
    n = np.sqrt(sigma2 / 2)[:, None, None] * (rng.standard_normal(Hp.shape) + 1j * rng.standard_normal(Hp.shape))
    return Hp + n

def ls_full(Hp_ls):
    return np.einsum("ts,bsk,fk->btf", Tt, Hp_ls, Tf)      # (nb, 15, 300)

def pilot_rows(Hp_ls):
    return np.einsum("bsk,fk->bsf", Hp_ls, Tf)             # (nb, 3, 300): LS at pilot symbols, interpolated in frequency

def make_input(Hp_ls, s2):
    r = pilot_rows(Hp_ls)                                   # (nb, 3, 300)
    nb = r.shape[0]
    sg = np.broadcast_to(np.log10(s2).reshape(-1, 1, 1), (nb, 1, NU))
    return torch.tensor(np.concatenate([r.real, r.imag, sg], 1), dtype=torch.float32), \
           torch.tensor(np.stack([ls_full(Hp_ls).real, ls_full(Hp_ls).imag], 1), dtype=torch.float32)

def sigma2_of(ebn0_db):
    return 1.0 / (K * 10 ** (np.asarray(ebn0_db) / 10))

# ---------------- dataset (train: TDL-A and TDL-C) ----------------
def make_set(profiles, nblocks_each):
    X, B, Y = [], [], []
    for pr in profiles:
        for ds in (100e-9, 300e-9):
            for sp in (3, 30, 60, 120):
                H = gen_H(pr, ds, sp, nblocks_each)
                e = rng.uniform(0, 30, nblocks_each)
                s2 = sigma2_of(e)
                xi, base = make_input(noisy_ls(H, s2), s2)
                X.append(xi); B.append(base)
                Y.append(torch.tensor(np.stack([H.real, H.imag], 1), dtype=torch.float32))
    return torch.cat(X), torch.cat(B), torch.cat(Y)

class Net(nn.Module):
    """1-D CNN along frequency. Input channels: Re/Im of the 3 pilot symbols (6) + noise level (1).
    Output: Re/Im correction for all 15 symbols (30 channels), added to the plain LS interpolation."""
    def __init__(s, ch=64):
        super().__init__()
        s.f = nn.Sequential(nn.Conv1d(7, ch, 5, padding=2), nn.ReLU(),
                            nn.Conv1d(ch, ch, 5, padding=2), nn.ReLU(),
                            nn.Conv1d(ch, ch, 5, padding=2), nn.ReLU(),
                            nn.Conv1d(ch, 2 * SPB, 5, padding=2))
    def forward(s, x, base):
        return base + s.f(x).reshape(-1, 2, SPB, NU).permute(0, 1, 2, 3)

t0 = time.time()
Xtr, Btr, Ytr = make_set(["A", "C"], 120)            # 2 profiles x 2 DS x 4 speeds x 120 = 1920 blocks
print("training set", tuple(Xtr.shape), f"({time.time()-t0:.0f}s)")
net = Net(); nparam = sum(p.numel() for p in net.parameters())
print("CNN parameters:", nparam)
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
EPOCHS = 20
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
for ep in range(EPOCHS):
    perm = torch.randperm(len(Xtr)); tot = 0
    for i in range(0, len(Xtr), 32):
        idx = perm[i:i+32]
        loss = ((net(Xtr[idx], Btr[idx]) - Ytr[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
    sched.step()
    if ep % 4 == 0 or ep == EPOCHS - 1: print(f"epoch {ep+1}/{EPOCHS}  train MSE {tot/len(Xtr):.4f}  ({time.time()-t0:.0f}s)")

# ---------------- LMMSE baseline (uses true PDP of the test profile = genie) ----------------
def lmmse_W(profile, ds, s2):
    prof = TDL[profile]
    sd = np.round(np.array(prof["d"]) * ds * P["fs"]).astype(int)
    pw = 10 ** (np.array(prof["p"]) / 10); pw /= pw.sum()
    def R(a, b):
        diff = bins[a][:, None] - bins[b][None, :]
        return (pw[None, None, :] * np.exp(-2j * np.pi * diff[:, :, None] * sd[None, None, :] / P["nfft"])).sum(axis=2)
    return R(np.arange(NU), PIL_SC) @ np.linalg.inv(R(PIL_SC, PIL_SC) + s2 * np.eye(len(PIL_SC)))

def ber_of(H, He, nb):
    """BER (QPSK, data REs only) when equalising with estimate He. Frequency-domain model, no ISI (CP is long enough)."""
    bits = rng.integers(0, 2, nb * SPB * NU * K)
    X = qam_mod(bits, M).reshape(nb, SPB, NU)
    return X, bits

def evaluate(profile, ds, sp, snrs, nb=60):
    res = {n: [] for n in ["LS", "LMMSE", "CNN"]}
    for e in snrs:
        s2 = float(sigma2_of(e))
        H = gen_H(profile, ds, sp, nb)
        Hp = noisy_ls(H, np.full(nb, s2))
        est = {}
        est["LS"] = ls_full(Hp)
        W = lmmse_W(profile, ds, s2)
        Hm = np.einsum("kp,bsp->bsk", W, Hp)
        est["LMMSE"] = np.einsum("ts,bsk->btk", Tt, Hm)
        xin, base = make_input(Hp, np.full(nb, s2))
        with torch.no_grad(): o = net(xin, base).numpy()
        est["CNN"] = o[:, 0] + 1j * o[:, 1]
        # data symbols through the channel, all-REs noise, then equalise with each estimate
        bits = rng.integers(0, 2, nb * SPB * NU * K)
        X = qam_mod(bits, M).reshape(nb, SPB, NU)
        nz = np.sqrt(s2 / 2) * (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape))
        Y = H * X + nz
        mask = np.ones((nb, SPB, NU), bool)
        for s_ in PIL_SYM: mask[:, s_, PIL_SC] = False
        for n, He in est.items():
            bh = qam_demod((Y / He)[mask], M).reshape(-1, K)
            b = bits.reshape(nb, SPB, NU, K)[mask]
            res[n].append((np.mean(np.abs(He - H) ** 2), np.mean(bh != b)))
    return res

snrs = np.arange(0, 31, 5)
tests = [("C", 300e-9, 120, "TDL-C (seen in training)"), ("B", 300e-9, 120, "TDL-B (unseen)"), ("D", 300e-9, 120, "TDL-D (unseen, LOS)")]
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for j, (pr, ds, sp, title) in enumerate(tests):
    r = evaluate(pr, ds, sp, snrs)
    for n, c in [("LS", "C1"), ("LMMSE", "C0"), ("CNN", "C2")]:
        ax[0, j].semilogy(snrs, [a[0] for a in r[n]], c + "-o", label=n)
        ax[1, j].semilogy(snrs, np.maximum([a[1] for a in r[n]], 1e-6), c + "-o", label=n)
    ax[0, j].set_title(title + ", 120 km/h: MSE"); ax[1, j].set_title("BER (QPSK)")
    i = 4
    print(f"{title:28s} @20 dB  MSE LS {r['LS'][i][0]:.2e} LMMSE {r['LMMSE'][i][0]:.2e} CNN {r['CNN'][i][0]:.2e} | "
          f"BER LS {r['LS'][i][1]:.2e} LMMSE {r['LMMSE'][i][1]:.2e} CNN {r['CNN'][i][1]:.2e}")
for a in ax.ravel(): a.grid(True, which="both"); a.set_xlabel("Eb/N0 (dB)"); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig("p2_fig8_cnn.png", dpi=130)
print("CNN parameters:", nparam, " | LMMSE needs a 75x75 matrix inverse per SNR + known PDP. Saved p2_fig8_cnn.png")
plt.show()
