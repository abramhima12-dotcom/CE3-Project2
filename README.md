# CE3 Project 2 - 5G-NR-style OFDM link with AI channel estimation (Track D2: ISAC)

Team: Abram Ehab (52210064), Mohamed Hussein (522100182), Hanen Mohamed (52210046), Dina Tharwat (52110147).
Course: ECE402/502 Communications Engineering 3, Fall 2026. Python only (NumPy, Matplotlib, PyTorch).

## Setup
    pip install numpy matplotlib torch

Put all files in one folder. Run each script from that folder (about 1 minute each except step 5, about 2-5 minutes).

| Script | What it does | Figure(s) it writes |
|---|---|---|
| `ofdm_lib.py` | OFDM Tx/Rx, NR numerology, QAM mapper (Gray), TDL-A/B/C/D 3GPP tables, TDL channel, BER theory | none (library) |
| `p2_step1_awgn.py` | OFDM over AWGN, QPSK/16-QAM/64-QAM vs theory (Part A.1, A.2a) | `p2_fig1_awgn.png` |
| `p2_step2_tdlc.py` | TDL-C, delay spread 100/300 ns, 3/120 km/h, perfect CSI vs Rayleigh theory; cyclic-prefix (ISI floor) experiment (A.2c, A.3) | `p2_fig2_tdlc_perfect_csi.png`, `p2_fig3_cp_floor.png` |
| `p2_step3_est.py` | Comb pilots (every 4th subcarrier, every 7th symbol), LS + linear interpolation, LMMSE; BER and MSE vs SNR (A.4) | `p2_fig4_estimation.png` |
| `p2_step4_papr_cfo.py` | PAPR CCDF of CP-OFDM and DFT-s-OFDM; CFO of 0.05 and 0.1 subcarrier spacings (Part B) | `p2_fig5_papr.png`, `p2_fig6_cfo_ber.png`, `p2_fig7_cfo_constellation.png` |
| `p2_step5_cnn.py` | CNN channel estimator trained on TDL-A/C, tested on TDL-B/D, compared with LS and LMMSE (Part C) | `p2_fig8_cnn.png` |
| `p2_step6_isac.py` | Track D2: OFDM radar, range-Doppler map, range-resolution check (Part D2) | `p2_fig9_range_doppler.png`, `p2_fig10_range_resolution.png` |

## Notes
- Numerology: mu=0 (15 kHz), N=512, 300 used subcarriers, normal CP (36 samples) for Parts A-C; mu=3 (120 kHz), 512 subcarriers for D2; N=2048 for the PAPR plot.
- Channels are generated in `ofdm_lib.py` (sum-of-sinusoids Doppler, 32 paths per tap, 3GPP TR 38.901 Sec. 7.7.2 tap tables). A new random channel realisation is drawn every 15-symbol block.
- Random seeds are fixed, so figures reproduce up to Python/NumPy version differences.
- Not used: the Project 1 TDL emulator was replaced by the 3GPP TDL tables above.

## Tools used (AI disclosure)
An AI assistant (Instinct) helped write the Python code, generate the figures and draft the report. All team members reviewed the code and can explain it.
