# p2_step1_awgn.py : OFDM over AWGN, QPSK/16QAM/64QAM, vs theory.   Run: python p2_step1_awgn.py
import numpy as np, matplotlib
import matplotlib.pyplot as plt
from ofdm_lib import *

rng = np.random.default_rng(1)
P = numerology(mu=0, nfft=512, nused=300)
print("Numerology:", P)
bins = used_bins(P["nfft"], P["nused"])
nsym = 200
snr_list = np.arange(0, 31, 2)
plt.figure(figsize=(7, 5))
for M, col in [(4, "C0"), (16, "C1"), (64, "C2")]:
    k = int(np.log2(M))
    ber = []
    for ebn0 in snr_list:
        bits = rng.integers(0, 2, nsym * P["nused"] * k)
        grid = qam_mod(bits, M).reshape(nsym, P["nused"])
        x = ofdm_tx(grid, P["nfft"], P["cp"], bins)
        # noise per time-sample so that Eb/N0 is right: SNR_sample = Eb/N0 * k * (used/nfft)
        snr_t = ebn0 + 10 * np.log10(k * P["nused"] / P["nfft"])
        y = awgn(x, snr_t, rng)
        Y = ofdm_rx(y, nsym, P["nfft"], P["cp"], bins)
        bhat = qam_demod(Y.reshape(-1), M)
        ber.append(np.mean(bhat != bits))
    ber = np.array(ber)
    ber = np.maximum(ber, 1e-7)
    plt.semilogy(snr_list, ber, col + "o", label=f"{M}-QAM sim")
    plt.semilogy(snr_list, ber_awgn(snr_list, M), col + "-", label=f"{M}-QAM theory")
    i = list(snr_list).index(8)
    print(f"{M}-QAM  Eb/N0=8 dB  sim={ber[i]:.2e}  theory={ber_awgn(8, M):.2e}")
plt.ylim(1e-6, 1); plt.grid(True, which="both"); plt.xlabel("Eb/N0 (dB)"); plt.ylabel("BER")
plt.title("OFDM over AWGN (mu=0, N=512, 300 used subcarriers)"); plt.legend()
plt.savefig("p2_fig1_awgn.png", dpi=150)
print("Saved p2_fig1_awgn.png")
plt.show()
