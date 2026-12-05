# p2_step6_isac.py : Track D2 - ISAC. Range-Doppler map from an OFDM signal, point targets.
# Run: python p2_step6_isac.py   (about 5 s). Needs ofdm_lib.py in the same folder.
import numpy as np
import matplotlib.pyplot as plt
from ofdm_lib import *

rng = np.random.default_rng(6)
c = 3e8; fc = 28e9; lam = c / fc
P = numerology(mu=3, nfft=512, nused=512)       # 120 kHz spacing; every subcarrier used -> B = 512*120 kHz
df = P["scs"]; Nc = 512; B = Nc * df
Tsym = 1 / df + P["cp"] / P["fs"]               # OFDM symbol duration including the cyclic prefix
Ms = 256                                        # number of OFDM symbols in the burst
R_res = c / (2 * B)                             # theory: range resolution
R_max = c / (2 * df)                            # max unambiguous range
v_res = lam / (2 * Ms * Tsym)                   # theory: velocity resolution
v_max = lam / (4 * Tsym)
print(f"B = {B/1e6:.2f} MHz  range resolution c/2B = {R_res:.2f} m  max range = {R_max:.0f} m")
print(f"symbol time = {Tsym*1e6:.2f} us  velocity resolution = {v_res:.2f} m/s  max |v| = {v_max:.0f} m/s")

def radar(targets, snr_db=-10):
    """targets: list of (range m, velocity m/s, amplitude). Returns range-Doppler map (|.|^2 in dB)."""
    bits = rng.integers(0, 2, Ms * Nc * 2)
    X = qam_mod(bits, 4).reshape(Ms, Nc)            # transmitted data symbols (known at the radar Rx)
    k = np.arange(Nc)[None, :]; m = np.arange(Ms)[:, None]
    Hc = np.zeros((Ms, Nc), complex)                # radar channel on each resource element
    for R, v, a in targets:
        tau = 2 * R / c; fD = 2 * v * fc / c
        Hc += a * np.exp(-2j * np.pi * k * df * tau) * np.exp(2j * np.pi * fD * m * Tsym)
    n0 = 10 ** (-snr_db / 10)
    Y = X * Hc + np.sqrt(n0 / 2) * (rng.standard_normal(X.shape) + 1j * rng.standard_normal(X.shape))
    D = Y / X                                       # element-wise division: removes the data, leaves the channel
    D = D * np.hanning(Nc)[None, :] * np.hanning(Ms)[:, None]          # window against side lobes
    NR, ND = 4 * Nc, 4 * Ms                          # zero-padding for a smooth map
    rd = np.fft.fftshift(np.fft.fft(np.fft.ifft(D, NR, axis=1), ND, axis=0), axes=0)   # IFFT over subcarriers, FFT over symbols
    return 20 * np.log10(np.abs(rd) + 1e-12), NR, ND

def axes(NR, ND):
    rng_ax = np.arange(NR) * (c / (2 * df)) / NR
    vel_ax = np.fft.fftshift(np.fft.fftfreq(ND, Tsym)) * lam / 2
    return rng_ax, vel_ax

# ---------- (a) two targets ----------
tg = [(30.0, 15.0, 1.0), (60.0, -20.0, 0.6)]
rd, NR, ND = radar(tg)
ra, va = axes(NR, ND)
rd -= rd.max()
sub = rd[:, :NR // 8]                                 # show first 156 m
# find the 2 strongest peaks (simple: global max, then mask around it)
work = rd.copy()
for i in range(len(tg)):
    d, r = np.unravel_index(np.argmax(work), work.shape)
    print(f"peak {i+1}: range {ra[r]:.2f} m, velocity {va[d]:.2f} m/s   (true: {tg[np.argmin([abs(t[0]-ra[r]) for t in tg])][:2]})")
    work[max(0, d - 20):d + 20, max(0, r - 20):r + 20] = -300
plt.figure(figsize=(8, 5))
plt.imshow(sub, aspect="auto", origin="lower", extent=[ra[0], ra[NR // 8 - 1], va[0], va[-1]], vmin=-60, vmax=0, cmap="viridis")
plt.colorbar(label="dB"); plt.xlabel("range (m)"); plt.ylabel("velocity (m/s)")
plt.title("Range-Doppler map: targets at (30 m, +15 m/s) and (60 m, -20 m/s)")
plt.savefig("p2_fig9_range_doppler.png", dpi=150)

# ---------- (b) range resolution check: two targets, same speed, separated by 0.5 / 1.0 / 2.0 x c/2B ----------
plt.figure(figsize=(8, 5))
for fac, col in [(0.5, "C3"), (1.0, "C1"), (2.0, "C2")]:
    rd2, NR, ND = radar([(40.0, 0.0, 1.0), (40.0 + fac * R_res, 0.0, 1.0)], snr_db=10)
    prof = rd2[ND // 2]                                     # zero-Doppler row
    prof = prof - prof.max()
    plt.plot(ra[:NR // 16], prof[:NR // 16], col, label=f"separation = {fac} x c/2B = {fac*R_res:.2f} m")
plt.axvline(40, color="k", ls=":"); plt.ylim(-40, 3); plt.grid(True); plt.legend()
plt.xlabel("range (m)"); plt.ylabel("dB"); plt.title(f"Range resolution check, c/(2B) = {R_res:.2f} m")
plt.savefig("p2_fig10_range_resolution.png", dpi=150)
print("Saved p2_fig9_range_doppler.png and p2_fig10_range_resolution.png")
plt.show()
