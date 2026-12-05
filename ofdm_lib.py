# ofdm_lib.py  -  shared functions for CE3 Project 2 (OFDM link)
# Keep this file in the SAME folder as the other p2_*.py files.
import math
import numpy as np

# ---------------- 5G NR numerology ----------------
def numerology(mu=0, nfft=512, nused=300):
    """SCS = 15*2^mu kHz. Normal CP = 144/2048 of N (first-symbol extra CP ignored)."""
    scs = 15e3 * 2**mu
    fs = scs * nfft
    cp = int(round(144 * nfft / 2048))
    return dict(mu=mu, scs=scs, nfft=nfft, nused=nused, fs=fs, cp=cp)

def used_bins(nfft, nused):
    """Indices of used subcarriers (DC left empty), as in NR: half below, half above DC."""
    half = nused // 2
    return np.concatenate([np.arange(nfft - half, nfft), np.arange(1, half + 1)])

# ---------------- QAM mapping (Gray, unit average power) ----------------
def _gray_levels(k):
    # k bits -> PAM level via Gray code
    n = 2**k
    levels = np.arange(-(n - 1), n, 2)
    gray = np.arange(n) ^ (np.arange(n) >> 1)
    table = np.zeros(n)
    for i in range(n):
        table[gray[i]] = levels[i]
    return table

def qam_mod(bits, M):
    k = int(math.log2(M))
    bits = bits.reshape(-1, k)
    h = k // 2
    w = 2 ** np.arange(h - 1, -1, -1)
    ti = _gray_levels(h)
    I = ti[bits[:, :h] @ w]
    Q = ti[bits[:, h:] @ w]
    sym = I + 1j * Q
    return sym / np.sqrt(2 * (M - 1) / 3)

def qam_demod(sym, M):
    k = int(math.log2(M))
    h = k // 2
    scale = np.sqrt(2 * (M - 1) / 3)
    s = sym * scale
    ti = _gray_levels(h)
    n = 2**h
    levels = np.arange(-(n - 1), n, 2)
    idx_of_level = np.zeros(n, dtype=int)
    for g in range(n):
        idx_of_level[g] = g
    def pam_bits(x):
        lv = np.clip(np.round((x + (n - 1)) / 2), 0, n - 1).astype(int)  # level index
        # find gray code whose table value equals that level
        code = np.zeros(n, dtype=int)
        for g in range(n):
            code[int(round((ti[g] + (n - 1)) / 2))] = g
        g = code[lv]
        return ((g[:, None] >> np.arange(h - 1, -1, -1)) & 1)
    bi = pam_bits(s.real)
    bq = pam_bits(s.imag)
    return np.concatenate([bi, bq], axis=1).reshape(-1)

# ---------------- OFDM Tx / Rx ----------------
def ofdm_tx(grid, nfft, cp, bins):
    """grid: (nsym, nused) QAM symbols -> serial time signal with CP."""
    nsym = grid.shape[0]
    X = np.zeros((nsym, nfft), dtype=complex)
    X[:, bins] = grid
    x = np.fft.ifft(X, axis=1) * np.sqrt(nfft)
    x = np.concatenate([x[:, -cp:], x], axis=1) if cp > 0 else x
    return x.reshape(-1)

def ofdm_rx(y, nsym, nfft, cp, bins):
    """serial received signal -> (nsym, nused) frequency-domain symbols."""
    Y = y.reshape(nsym, nfft + cp)[:, cp:]
    Y = np.fft.fft(Y, axis=1) / np.sqrt(nfft)
    return Y[:, bins]

# ---------------- channels ----------------
def awgn(x, snr_db, rng):
    """Add complex AWGN so that (average signal power)/(noise power) = snr_db."""
    p = np.mean(np.abs(x) ** 2)
    n0 = p / 10 ** (snr_db / 10)
    n = np.sqrt(n0 / 2) * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
    return x + n

# 3GPP TR 38.901 Sec 7.7.2 (normalized delays in units of delay spread, powers in dB).
# Values checked against the Sionna JSON tables.
TDL = {
 "A": dict(
  d=[0.0000,0.3819,0.4025,0.5868,0.4610,0.5375,0.6708,0.5750,0.7618,1.5375,1.8978,2.2242,2.1718,2.4942,2.5119,3.0582,4.0810,4.4579,4.5695,4.7966,5.0066,5.3043,9.6586],
  p=[-13.4,0.0,-2.2,-4.0,-6.0,-8.2,-9.9,-10.5,-7.5,-15.9,-6.6,-16.7,-12.4,-15.2,-10.8,-11.3,-12.7,-16.2,-18.3,-18.9,-16.6,-19.9,-29.7], K=None),
 "B": dict(
  d=[0.0000,0.1072,0.2155,0.2095,0.2870,0.2986,0.3752,0.5055,0.3681,0.3697,0.5700,0.5283,1.1021,1.2756,1.5474,1.7842,2.0169,2.8294,3.0219,3.6187,4.1067,4.2790,4.7834],
  p=[0.0,-2.2,-4.0,-3.2,-9.8,-1.2,-3.4,-5.2,-7.6,-3.0,-8.9,-9.0,-4.8,-5.7,-7.5,-1.9,-7.6,-12.2,-9.8,-11.4,-14.9,-9.2,-11.3], K=None),
 "C": dict(
  d=[0.0000,0.2099,0.2219,0.2329,0.2176,0.6366,0.6448,0.6560,0.6584,0.7935,0.8213,0.9336,1.2285,1.3083,2.1704,2.7105,4.2589,4.6003,5.4902,5.6077,6.3065,6.6374,7.0427,8.6523],
  p=[-4.4,-1.2,-3.5,-5.2,-2.5,0.0,-2.2,-3.9,-7.4,-7.1,-10.7,-11.1,-5.1,-6.8,-8.7,-13.2,-13.9,-13.9,-15.8,-17.1,-16.0,-15.7,-21.6,-22.8], K=None),
 # TDL-D is LOS: first tap is Rician with K = 13.3 dB (tap 0 carries LOS + scatter)
 "D": dict(
  d=[0.0,0.035,0.612,1.363,1.405,1.804,2.596,1.775,4.042,7.937,9.424,9.708,12.525],
  p=[0.0,-18.8,-21.0,-22.8,-17.9,-20.1,-21.9,-22.9,-27.8,-23.6,-24.8,-30.0,-27.7], K=13.3),
}

def tdl_gains(profile, ds_s, fs, speed_kmh, fc, nblocks, sym_per_block, sym_len, rng, npaths=32):
    """Tap gains g[block, symbol, tap] (constant inside one OFDM symbol), integer sample delays.
    Every block gets an independent channel realisation (sum-of-sinusoids, Jakes-like),
    and the channel evolves from symbol to symbol inside a block according to the Doppler."""
    prof = TDL[profile]
    delays = np.array(prof["d"]) * ds_s
    pw = 10 ** (np.array(prof["p"]) / 10)
    # LOS profile: tap 0 = LOS + scatter with K ratio
    pw = pw / pw.sum()
    ntap = len(pw)
    fd = speed_kmh / 3.6 * fc / 3e8
    ts = sym_len / fs
    t = np.arange(sym_per_block) * ts                       # time of each symbol in the block
    alpha = rng.uniform(0, 2 * np.pi, (nblocks, ntap, npaths))
    phi = rng.uniform(0, 2 * np.pi, (nblocks, ntap, npaths))
    # g[b, s, l] = sqrt(1/npaths) * sum_m exp(j(2 pi fd t_s cos(alpha) + phi))
    arg = 2 * np.pi * fd * t[None, :, None, None] * np.cos(alpha)[:, None, :, :] + phi[:, None, :, :]
    g = np.exp(1j * arg).sum(axis=3) / np.sqrt(npaths)      # (nblocks, nsym, ntap), unit power
    if prof["K"] is not None:                               # Rician first tap
        K = 10 ** (prof["K"] / 10)
        los = np.exp(1j * (2 * np.pi * fd * t * np.cos(rng.uniform(0, 2*np.pi)) ))
        g[:, :, 0] = np.sqrt(K / (K + 1)) * los[None, :] + np.sqrt(1 / (K + 1)) * g[:, :, 0]
    g = g * np.sqrt(pw)[None, None, :]
    sdel = np.round(delays * fs).astype(int)               # delays in samples
    return g, sdel

def apply_tdl(x, g, sdel, sym_len):
    """Time-domain multipath: y[n] = sum_l g_l[symbol(n)] * x[n - d_l] (ISI included)."""
    nb, ns, nt = g.shape
    gs = g.reshape(nb * ns, nt)
    y = np.zeros(len(x), dtype=complex)
    for l in range(nt):
        gl = np.repeat(gs[:, l], sym_len)
        xd = np.zeros_like(x)
        d = sdel[l]
        xd[d:] = x[:len(x) - d] if d > 0 else x
        y += gl * xd
    return y

def true_H(g, sdel, nfft, bins):
    """Exact frequency response per symbol on used bins: H[s,k] = sum_l g_l[s] exp(-j2pi k d_l / N)."""
    nb, ns, nt = g.shape
    gs = g.reshape(nb * ns, nt)
    ph = np.exp(-2j * np.pi * np.outer(bins, sdel) / nfft)   # (nused, ntap)
    return gs @ ph.T

# ---------------- BER theory ----------------
def qfunc(x):
    return 0.5 * np.vectorize(math.erfc)(x / math.sqrt(2))

def ber_awgn(ebn0_db, M):
    k = int(math.log2(M))
    g = 10 ** (np.asarray(ebn0_db) / 10)
    if M == 4:
        return qfunc(np.sqrt(2 * g))
    return (4 / k) * (1 - 1 / np.sqrt(M)) * qfunc(np.sqrt(3 * k * g / (M - 1)))

def ber_rayleigh(ebn0_db, M):
    """Rayleigh flat fading, average over exponential Eb/N0 (numerical integration)."""
    k = int(math.log2(M))
    out = []
    for e in np.atleast_1d(ebn0_db):
        gbar = 10 ** (e / 10)
        u = np.linspace(0, 1, 40001) ** 3 * 40            # dense near 0 where the AWGN BER curve is steep
        x = gbar * u
        pdf = np.exp(-x / gbar) / gbar
        pb = ber_awgn(10 * np.log10(np.maximum(x, 1e-12)), M)
        out.append(np.trapz(pb * pdf, x) if hasattr(np, "trapz") else np.trapezoid(pb * pdf, x))
    return np.array(out)
