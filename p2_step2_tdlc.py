# p2_step2_tdlc.py : OFDM over 3GPP TDL-C with PERFECT channel knowledge + cyclic-prefix experiment.
# Run: python p2_step2_tdlc.py      (takes about 1-3 minutes)
import numpy as np
import matplotlib.pyplot as plt
from ofdm_lib import *

rng = np.random.default_rng(2)
P = numerology(mu=0, nfft=512, nused=300)
bins = used_bins(P["nfft"], P["nused"])
FC = 3.5e9
SPB = 14                      # OFDM symbols per block (one slot); new random channel every block

def run(profile, ds, speed, ebn0, M=4, cp=None, nblocks=150):
    cp = P["cp"] if cp is None else cp
    k = int(np.log2(M)); nsym = nblocks * SPB
    bits = rng.integers(0, 2, nsym * P["nused"] * k)
    grid = qam_mod(bits, M).reshape(nsym, P["nused"])
    x = ofdm_tx(grid, P["nfft"], cp, bins)
    sym_len = P["nfft"] + cp
    g, sdel = tdl_gains(profile, ds, P["fs"], speed, FC, nblocks, SPB, sym_len, rng)
    y = apply_tdl(x, g, sdel, sym_len)
    snr_t = ebn0 + 10 * np.log10(k * P["nused"] / P["nfft"])
    # noise power is set from the *transmitted* power (channel has unit average gain)
    n0 = np.mean(np.abs(x) ** 2) / 10 ** (snr_t / 10)
    y = y + np.sqrt(n0 / 2) * (rng.standard_normal(len(y)) + 1j * rng.standard_normal(len(y)))
    Y = ofdm_rx(y, nsym, P["nfft"], cp, bins)
    H = true_H(g, sdel, P["nfft"], bins)          # PERFECT channel knowledge
    Xh = Y / H                                    # one-tap zero-forcing equaliser
    bhat = qam_demod(Xh.reshape(-1), M)
    return np.mean(bhat != bits)

snr = np.arange(0, 31, 3)
# ---- (a) TDL-C, perfect CSI, QPSK, vs flat Rayleigh theory ----
plt.figure(figsize=(7, 5))
for (ds, sp, st) in [(100e-9, 3, "o"), (300e-9, 3, "s"), (100e-9, 120, "^"), (300e-9, 120, "v")]:
    ber = np.array([run("C", ds, sp, e) for e in snr])
    plt.semilogy(snr, np.maximum(ber, 1e-6), st + "--", label=f"TDL-C DS={int(ds*1e9)}ns v={sp}km/h")
    print(f"TDL-C DS={int(ds*1e9)}ns v={sp}: BER@15dB = {ber[list(snr).index(15)]:.3e}   (theory Rayleigh {ber_rayleigh(15,4)[0]:.3e})")
plt.semilogy(snr, ber_rayleigh(snr, 4), "k-", lw=2, label="Rayleigh theory (QPSK)")
plt.semilogy(snr, ber_awgn(snr, 4), "k:", label="AWGN theory")
plt.ylim(1e-5, 1); plt.grid(True, which="both"); plt.xlabel("Eb/N0 (dB)"); plt.ylabel("BER")
plt.title("OFDM + TDL-C, perfect CSI, QPSK"); plt.legend(fontsize=8)
plt.savefig("p2_fig2_tdlc_perfect_csi.png", dpi=150)

# ---- (b) cyclic prefix experiment: delay spread 300 ns, longest tap ~ 2.6 us (about 20 samples) ----
plt.figure(figsize=(7, 5))
snr_b = np.arange(0, 41, 4)
for cp, st in [(36, "o-"), (8, "s-"), (2, "^-"), (0, "v-")]:
    ber = np.array([run("C", 300e-9, 3, e, cp=cp, nblocks=100) for e in snr_b])
    plt.semilogy(snr_b, np.maximum(ber, 1e-6), st, label=f"CP = {cp} samples ({cp/P['fs']*1e9:.0f} ns)")
    print(f"CP={cp}: BER@28dB = {ber[list(snr_b).index(28)]:.3e} (at 28 dB)")
plt.ylim(1e-5, 1); plt.grid(True, which="both"); plt.xlabel("Eb/N0 (dB)"); plt.ylabel("BER")
plt.title("ISI error floor when CP is shorter than the channel (TDL-C 300 ns)"); plt.legend()
plt.savefig("p2_fig3_cp_floor.png", dpi=150)
print("Saved p2_fig2_tdlc_perfect_csi.png and p2_fig3_cp_floor.png")
plt.show()
