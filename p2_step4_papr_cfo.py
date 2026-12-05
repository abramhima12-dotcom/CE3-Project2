# p2_step4_papr_cfo.py : (1) PAPR CCDF of CP-OFDM vs DFT-s-OFDM  (2) carrier frequency offset (CFO) effect.
# Run: python p2_step4_papr_cfo.py   (about 30 s). Needs ofdm_lib.py in the same folder.
import numpy as np
import matplotlib.pyplot as plt
from ofdm_lib import *

rng = np.random.default_rng(4)

# ------------------------------------------------------------------ Part B1: PAPR
P = numerology(mu=0, nfft=2048, nused=300)       # N=2048 -> signal oversampled about 6.8x (smooth peaks)
bins = used_bins(P["nfft"], P["nused"])
nsym = 5000

def papr_db(x2d):
    p = np.abs(x2d) ** 2
    return 10 * np.log10(p.max(axis=1) / p.mean(axis=1))

plt.figure(figsize=(7, 5))
for M, col in [(4, "C0"), (16, "C1")]:
    k = int(np.log2(M))
    bits = rng.integers(0, 2, nsym * P["nused"] * k)
    grid = qam_mod(bits, M).reshape(nsym, P["nused"])
    # CP-OFDM: QAM symbols straight onto subcarriers
    x1 = ofdm_tx(grid, P["nfft"], 0, bins).reshape(nsym, P["nfft"])
    # DFT-s-OFDM: DFT-precode the 300 symbols first (then same subcarrier mapping)
    pre = np.fft.fft(grid, axis=1) / np.sqrt(P["nused"])
    x2 = ofdm_tx(pre, P["nfft"], 0, bins).reshape(nsym, P["nfft"])
    th = np.linspace(2, 13, 111)
    for x, name, ls in [(x1, "CP-OFDM", "-"), (x2, "DFT-s-OFDM", "--")]:
        pp = papr_db(x)
        plt.semilogy(th, [(pp > t).mean() + 1e-9 for t in th], col + ls, label=f"{name} {M}-QAM")
        print(f"{name:11s} {M:2d}-QAM: PAPR exceeded by 0.1% of symbols = {np.percentile(pp, 99.9):.2f} dB")
plt.ylim(1e-4, 1); plt.grid(True, which="both"); plt.xlabel("PAPR0 (dB)"); plt.ylabel("Pr(PAPR > PAPR0)  (CCDF)")
plt.title("PAPR CCDF, 300 subcarriers"); plt.legend()
plt.savefig("p2_fig5_papr.png", dpi=150)

# ------------------------------------------------------------------ Part B2: CFO (AWGN channel)
P = numerology(mu=0, nfft=512, nused=300)
bins = used_bins(P["nfft"], P["nused"])
sym_len = P["nfft"] + P["cp"]

def run_cfo(eps, ebn0, M, nsym=300, keep=False):
    k = int(np.log2(M))
    bits = rng.integers(0, 2, nsym * P["nused"] * k)
    grid = qam_mod(bits, M).reshape(nsym, P["nused"])
    x = ofdm_tx(grid, P["nfft"], P["cp"], bins)
    n = np.arange(len(x))
    y = x * np.exp(2j * np.pi * eps * n / P["nfft"])          # CFO = eps * subcarrier spacing
    snr_t = ebn0 + 10 * np.log10(k * P["nused"] / P["nfft"])
    y = awgn(y, snr_t, rng)
    Y = ofdm_rx(y, nsym, P["nfft"], P["cp"], bins)
    # remove the common phase rotation of each symbol (ideal CPE correction); what is left is ICI
    s = np.arange(nsym)
    cpe = np.exp(-2j * np.pi * eps * (s * sym_len + P["cp"] + (P["nfft"] - 1) / 2) / P["nfft"])
    Y = Y * cpe[:, None]
    bh = qam_demod(Y.reshape(-1), M)
    return np.mean(bh != bits), Y

snr = np.arange(0, 41, 4)
plt.figure(figsize=(7, 5))
for M, mk in [(4, "o"), (16, "s")]:
    for eps, c in [(0.0, "k"), (0.05, "C0"), (0.1, "C3")]:
        ber = [run_cfo(eps, e, M)[0] for e in snr]
        plt.semilogy(snr, np.maximum(ber, 1e-6), c + mk + "-", label=f"{M}-QAM, CFO={eps}")
        print(f"{M}-QAM CFO={eps}: BER at 40 dB = {ber[-1]:.2e}")
plt.ylim(1e-5, 1); plt.grid(True, which="both"); plt.xlabel("Eb/N0 (dB)"); plt.ylabel("BER")
plt.title("Effect of CFO (AWGN, CPE removed -> ICI only)"); plt.legend(fontsize=8)
plt.savefig("p2_fig6_cfo_ber.png", dpi=150)

fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, eps in zip(ax, [0.0, 0.05, 0.1]):
    _, Y = run_cfo(eps, 30, 16, nsym=40)
    a.plot(Y.real.ravel(), Y.imag.ravel(), ".", ms=1.5); a.set_title(f"16-QAM, CFO = {eps}, Eb/N0 = 30 dB")
    a.set_aspect("equal"); a.grid(True); a.set_xlim(-1.6, 1.6); a.set_ylim(-1.6, 1.6)
plt.tight_layout(); plt.savefig("p2_fig7_cfo_constellation.png", dpi=150)
print("Saved p2_fig5_papr.png, p2_fig6_cfo_ber.png, p2_fig7_cfo_constellation.png")
plt.show()
