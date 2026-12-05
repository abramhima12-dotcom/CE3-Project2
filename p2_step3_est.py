# p2_step3_est.py : pilots + LS (linear interpolation) + LMMSE channel estimation, BER and MSE vs SNR.
# Run: python p2_step3_est.py   (about 1-2 minutes). Needs ofdm_lib.py in the same folder.
import numpy as np
import matplotlib.pyplot as plt
from ofdm_lib import *

rng = np.random.default_rng(3)
P = numerology(mu=0, nfft=512, nused=300)
bins = used_bins(P["nfft"], P["nused"])
NU = P["nused"]
FC = 3.5e9
SPB = 15                                  # symbols per block (new random channel each block)
PIL_SYM = [0, 7, 14]                      # pilot every 7th symbol
PIL_SC = np.arange(0, NU, 4)              # pilot every 4th subcarrier
PILOT = (1 + 1j) / np.sqrt(2)
M = 4; K = 2

def lmmse_matrix(profile, ds, snr_noise_var):
    """W such that H_full = W @ H_LS_pilots (frequency-domain LMMSE, uses the channel's power-delay profile)."""
    prof = TDL[profile]
    sd = np.round(np.array(prof["d"]) * ds * P["fs"]).astype(int)
    pw = 10 ** (np.array(prof["p"]) / 10); pw /= pw.sum()
    k = np.arange(NU)
    def R(a, b):
        diff = (bins[a][:, None] - bins[b][None, :])
        return (pw[None, None, :] * np.exp(-2j * np.pi * diff[:, :, None] * sd[None, None, :] / P["nfft"])).sum(axis=2)
    Rpp = R(PIL_SC, PIL_SC)
    Rfp = R(k, PIL_SC)
    return Rfp @ np.linalg.inv(Rpp + snr_noise_var * np.eye(len(PIL_SC)))

def run(profile, ds, speed, ebn0, nblocks=60):
    nsym = nblocks * SPB
    bits = rng.integers(0, 2, nsym * NU * K)
    grid = qam_mod(bits, M).reshape(nsym, NU)
    pil_mask = np.zeros((nsym, NU), bool)
    for b in range(nblocks):
        for s in PIL_SYM:
            pil_mask[b * SPB + s, PIL_SC] = True
    grid[pil_mask] = PILOT
    x = ofdm_tx(grid, P["nfft"], P["cp"], bins)
    sym_len = P["nfft"] + P["cp"]
    g, sdel = tdl_gains(profile, ds, P["fs"], speed, FC, nblocks, SPB, sym_len, rng)
    y = apply_tdl(x, g, sdel, sym_len)
    snr_t = ebn0 + 10 * np.log10(K * NU / P["nfft"])
    n0 = np.mean(np.abs(x) ** 2) / 10 ** (snr_t / 10)
    y = y + np.sqrt(n0 / 2) * (rng.standard_normal(len(y)) + 1j * rng.standard_normal(len(y)))
    Y = ofdm_rx(y, nsym, P["nfft"], P["cp"], bins)
    H = true_H(g, sdel, P["nfft"], bins)
    # --- LS at pilots ---
    Hls_p = Y / np.where(pil_mask, grid, 1)           # valid only where pil_mask
    W = lmmse_matrix(profile, ds, n0)                 # noise variance per subcarrier = n0 (unit pilot power)
    H_ls = np.zeros_like(H); H_mm = np.zeros_like(H)
    for b in range(nblocks):
        est_ls, est_mm = [], []
        for s in PIL_SYM:
            r = b * SPB + s
            p = Hls_p[r, PIL_SC]
            # frequency interpolation (linear) for LS
            full = np.interp(np.arange(NU), PIL_SC, p.real) + 1j * np.interp(np.arange(NU), PIL_SC, p.imag)
            est_ls.append(full)
            est_mm.append(W @ p)
        est_ls = np.array(est_ls); est_mm = np.array(est_mm)
        t = np.arange(SPB)
        for k in range(NU):                           # linear interpolation in time
            H_ls[b*SPB:(b+1)*SPB, k] = np.interp(t, PIL_SYM, est_ls[:, k].real) + 1j*np.interp(t, PIL_SYM, est_ls[:, k].imag)
            H_mm[b*SPB:(b+1)*SPB, k] = np.interp(t, PIL_SYM, est_mm[:, k].real) + 1j*np.interp(t, PIL_SYM, est_mm[:, k].imag)
    out = {}
    data = ~pil_mask.reshape(-1)
    bits_r = bits.reshape(-1, K)[data]
    for name, He in [("Perfect", H), ("LS", H_ls), ("LMMSE", H_mm)]:
        bh = qam_demod((Y / He).reshape(-1)[data], M).reshape(-1, K)
        ber = np.mean(bh != bits_r)
        mse = np.mean(np.abs(He - H) ** 2)
        out[name] = (ber, mse)
    return out

snr = np.arange(0, 31, 5)
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for sp, ls_ in [(3, "-"), (120, "--")]:
    res = {n: [] for n in ["Perfect", "LS", "LMMSE"]}
    for e in snr:
        o = run("C", 300e-9, sp, e)
        for n in res: res[n].append(o[n])
    for n, c in [("Perfect", "k"), ("LS", "C1"), ("LMMSE", "C0")]:
        ax[0].semilogy(snr, np.maximum([r[0] for r in res[n]], 1e-6), c + ls_ + "o", label=f"{n}, {sp} km/h")
        if n != "Perfect":
            ax[1].semilogy(snr, [r[1] for r in res[n]], c + ls_ + "o", label=f"{n}, {sp} km/h")
    print(f"v={sp} km/h @ Eb/N0=20 dB: ", {n: (f"BER {res[n][4][0]:.2e}", f"MSE {res[n][4][1]:.2e}") for n in res})
ax[0].set_title("BER (QPSK, TDL-C 300 ns)"); ax[1].set_title("Channel estimation MSE")
for a in ax: a.grid(True, which="both"); a.set_xlabel("Eb/N0 (dB)"); a.legend(fontsize=8)
ax[0].set_ylabel("BER"); ax[1].set_ylabel("MSE")
plt.tight_layout(); plt.savefig("p2_fig4_estimation.png", dpi=150)
print("Saved p2_fig4_estimation.png"); plt.show()
