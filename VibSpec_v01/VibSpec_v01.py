#!/usr/bin/env python3
"""
DREEM lineshape pipeline - v33
Changes over v32:
  - TDM weighting reintroduced correctly, following Tom Fay's recommendation:
      A(omega) = sum_j <|mu_{0j}|^2> * A_{0j}(omega)
    where <|mu_{0j}|^2> is the mean oscillator strength averaged over sampled
    geometries, loaded from a plain text file (one value per line).
  - New --osc-dir argument: directory containing oscillator strength files
    named osc_S{state}.dat (one float per line, matching trajectory length).
  - New --fallback-osc argument: fallback oscillator file if per-state file
    is missing (analogous to --fallback-freq/--fallback-K).
  - If no oscillator files are provided, the code falls back to unweighted
    plain sum (v32 behaviour), with a warning.
  - Passive state-swapping diagnostic: for each state, the code computes and
    prints std(<|mu|^2>) / mean(<|mu|^2>). A ratio > 0.5 triggers a warning
    suggesting possible state-character swapping along the trajectory.
  - Oscillator statistics (mean, std, CV) added to per-state summary.json.
  - All previous fixes retained.
"""
import numpy as np
import pandas as pd
import argparse
import json
import warnings
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.fft import fft, fftfreq
from scipy.interpolate import interp1d

# ---- Physical constants ----
C        = 299_792_458.0               # m/s
HBAR     = 1.054_571_817e-34           # J*s  (used only in S_from_K massweighted)
KB       = 1.380_649e-23               # J/K  (not used directly; kept for reference)
J_PER_EV = 1.602_176_634e-19           # J/eV (used only in S_from_K massweighted)
AMU_TO_KG= 1.660_539_066_60e-27        # kg
BOHR_TO_M= 0.529_177_210_903e-10       # m
CM_TO_EV = 1.0 / 8065.544
HBAR_eVs = 6.582119569e-16             # eV*s  (used everywhere else)
KB_eV    = 8.617_333_262e-5            # eV/K

# ---- IO helpers ----
def load_state_energies(csv_path, state):
    df = pd.read_csv(csv_path)
    if "State" in df.columns and "Energy_eV" in df.columns:
        vals = df.loc[df["State"] == state, "Energy_eV"].dropna().values
    else:
        arr = pd.read_csv(csv_path, header=None).values
        vals = arr[:, 1].astype(float) if arr.shape[1] >= 2 else arr[:, 0].astype(float)
    if len(vals) == 0:
        raise ValueError(f"No energies found for state {state} in {csv_path}")
    return vals

def load_freq_file(path):
    arr = np.loadtxt(path)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr[:, 1]

def load_k_file(path):
    arr = np.loadtxt(path)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr[:, 1]

# ---- Oscillator strength loader ----
def load_osc_file(path):
    """
    Load oscillator strengths from a plain text file (one float per line).
    Returns a 1-D numpy array of length N_geometries.
    """
    vals = np.loadtxt(path, dtype=float)
    if vals.ndim == 0:
        vals = vals[None]
    return vals.ravel()

def osc_statistics(osc):
    """
    Returns (mean, std, cv, single) for an oscillator strength array.
    cv     = std/mean (coefficient of variation); NaN if mean == 0 or N == 1.
    single = True if only one value was provided (fixed weight from optimised
             geometry, not a trajectory average).
    """
    single = len(osc) == 1
    mean   = float(np.mean(osc))
    std    = float(np.std(osc))
    cv     = (std / mean) if (mean > 0 and not single) else float("nan")
    return mean, std, cv, single
# ---- Broadening ----
def broadening_factor(t_s, broadening, tau_fs=None, hwhm_cm=None, fwhm_cm=None):
    """
    Returns real-valued broadening envelope B(t) in [0,1].
    Lorentzian: B(t) = exp(-t/tau)
    Gaussian:   B(t) = exp(-0.5 * sigma_omega^2 * t^2)
    """
    if broadening == "lorentz":
        if tau_fs is None:
            raise ValueError("tau_fs must be provided for lorentz broadening.")
        return np.exp(-np.abs(t_s) / (tau_fs * 1e-15))

    if broadening == "gaussian":
        if fwhm_cm is None:
            if hwhm_cm is None:
                raise ValueError("Provide --hwhm-cm or --fwhm-cm for gaussian broadening.")
            fwhm_cm = 2.0 * hwhm_cm
        sigma_E     = (fwhm_cm * CM_TO_EV) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        sigma_omega = sigma_E / HBAR_eVs
        return np.exp(-0.5 * (sigma_omega * t_s) ** 2)

    raise ValueError(f"Unknown broadening type: {broadening}")

# ---- Variance -> lambda ----
def pop_variance(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return np.nan
    return np.mean((x - np.mean(x))**2)

def lambdas_from_variances(var_gas, var_sol, T_K):
    """
    Reorganization energies from energy gap variances via
    linear response: lambda = sigma^2 / (2 kB T)   [eV]
    """
    lam_mol   = var_gas / (2.0 * KB_eV * T_K)
    lam_total = var_sol / (2.0 * KB_eV * T_K)
    lam_env   = max(lam_total - lam_mol, 0.0)
    return lam_mol, lam_env, lam_total

# ---- Vibronic (K -> S) ----
def S_from_K(K, freq_cm1, k_type="massweighted", k_scale=1.0):
    """
    Compute Huang-Rhys factors S_alpha from displacement vector K.

    massweighted branch:
      S = 0.5 * (omega / hbar) * dQ_SI^2
      dQ_SI = K * sqrt(amu) * bohr   [kg^0.5 * m]
      Uses HBAR in J*s because dQ_SI is in SI -- S is dimensionless.

    dimensionless branch:
      S = 0.5 * K^2   (K already dimensionless)
    """
    K        = np.asarray(K, dtype=float) * k_scale
    freq_cm1 = np.asarray(freq_cm1, dtype=float)
    mask     = freq_cm1 > 1.0           # remove translations/rotations
    K, freq_cm1 = K[mask], freq_cm1[mask]

    if k_type == "dimensionless":
        S = 0.5 * K**2
    else:
        omega = 2.0 * np.pi * C * (freq_cm1 * 100.0)   # rad/s
        dQ_SI = K * (AMU_TO_KG**0.5) * BOHR_TO_M        # kg^0.5 * m
        S     = 0.5 * (omega / HBAR) * dQ_SI**2         # dimensionless
    return freq_cm1, S

def lambda_mol_from_modes(freq_cm1, S):
    """
    lambda_mol = sum_alpha S_alpha * hbar * omega_alpha   [eV]
    HBAR_eVs [eV*s] * omega [rad/s] = eV
    """
    omega = 2.0 * np.pi * C * (np.asarray(freq_cm1) * 100.0)
    return float(np.sum(S * HBAR_eVs * omega))

# ---- g(t) pieces ----
def g_molecular(t, T_K, freq_cm1, S):
    """
    Molecular vibronic lineshape function (eq. 3):

      g_mol(t) = -sum_alpha S_alpha [
                   coth(hbar*omega_alpha / 2kT) * (1 - cos(omega_alpha*t))
                   + i * sin(omega_alpha*t) ]

    All in eV: HBAR_eVs [eV*s], KB_eV [eV/K].
    Argument of coth: (eV*s * rad/s) / eV = dimensionless.
    Result: dimensionless complex array of shape (len(t),).
    """
    t     = np.asarray(t, dtype=float)
    nu    = np.asarray(freq_cm1, dtype=float)
    S     = np.asarray(S, dtype=float)
    omega = 2.0 * np.pi * C * (nu * 100.0)                    # rad/s
    coth  = 1.0 / np.tanh(HBAR_eVs * omega / (2.0 * KB_eV * T_K))
    ot    = omega[:, None] * t[None, :]                        # (n_modes, nt)
    real  = np.sum(S[:, None] * coth[:, None] * (1.0 - np.cos(ot)), axis=0)
    imag  = np.sum(S[:, None] * np.sin(ot), axis=0)
    return -(real + 1j * imag)

def g_environment(t, T_K, lambda_env_eV):
    """
    Classical high-temperature Gaussian environment contribution (eq. 5):

      g_env(t) = -(lambda * kBT / hbar^2) * t^2
                 - i * (lambda / hbar) * t

    All in eV. Returns zeros if lambda_env_eV <= 0.
    Units: (eV * eV) / (eV^2*s^2) * s^2 = dimensionless.
    """
    t = np.asarray(t, dtype=float)
    if lambda_env_eV <= 0.0:
        return np.zeros(len(t), dtype=complex)
    kBT  = KB_eV * T_K
    real = -(lambda_env_eV * kBT / HBAR_eVs**2) * t**2
    imag = -(lambda_env_eV / HBAR_eVs) * t
    return real + 1j * imag

# ---- Spectrum from g(t) via SciPy FFT ----
def spectrum_from_g(t, gtot, E_min, E_max, nE,
                    broadening="lorentz", tau_fs=150.0,
                    hwhm_cm=None, fwhm_cm=None,
                    apodize=True, check_convergence=True):
    """
    Computes the absorption lineshape (eq. 1):

      A(omega) = Re integral_{-inf}^{+inf} dt exp(i*omega*t) * B(t) * exp(g(t))

    using the SciPy FFT. The integral is one-sided (t >= 0) as g(t) is
    defined for t >= 0, and the negative-time contribution is obtained by
    Hermitian symmetry.

    Overflow prevention:
      exp(g(t)) is split as exp(g_real) * exp(i*g_imag).
      g_real <= 0 always, so exp(g_real) decays safely.
      exp(i*g_imag) is a pure phase (magnitude = 1), merged with the FFT
      via the complex kernel: kernel(t) = exp(g_real) * B(t) * exp(i*g_imag)
      The FFT of this complex kernel gives A(omega) directly.

    Returns E_grid [eV] and I [arbitrary units, not normalized].
    """
    t  = np.asarray(t, dtype=float)
    nt = len(t)
    dt = t[1] - t[0]

    B_t      = broadening_factor(t_s=t, broadening=broadening,
                                 tau_fs=tau_fs, hwhm_cm=hwhm_cm, fwhm_cm=fwhm_cm)

    # Split g(t) to avoid overflow: exp(g) = exp(g_real) * exp(i*g_imag)
    # g_real <= 0 => exp(g_real) in [0,1], safe
    # exp(i*g_imag) is pure phase, magnitude = 1
    g_real   = gtot.real
    g_imag   = gtot.imag
    envelope = np.exp(g_real) * B_t        # real, decaying

    # Convergence check on real envelope
    if check_convergence:
        peak = envelope.max()
        if peak > 0:
            tail = envelope[-nt // 10:]
            if tail.max() > 0.01 * peak:
                warnings.warn(
                    f"Kernel envelope has not decayed to <1% at t_max. "
                    f"Consider increasing --t-max-ps. "
                    f"Tail/peak = {tail.max() / peak:.3f}",
                    RuntimeWarning, stacklevel=2
                )

    # Hann apodization on real envelope
    if apodize:
        hann     = np.hanning(nt)
        hann     = hann[nt // 2:]
        hann     = np.interp(np.linspace(0, 1, nt),
                             np.linspace(0, 1, len(hann)), hann)
        envelope = envelope * hann

    # Build complex kernel: envelope * exp(i*g_imag)
    # We need: A(omega) = Re integral_0^inf exp(+i*omega*t) * exp(g(t)) * B(t) dt
    # SciPy fft uses exp(-i*2*pi*k*n/N), i.e. exp(-i*omega*t) convention.
    # To get exp(+i*omega*t), we take the conjugate of the kernel before FFT,
    # which is equivalent to computing the FFT of kernel* and taking the real part.
    kernel = envelope * np.exp(1j * g_imag)

    # SciPy FFT (one-sided t >= 0, zero-padded for better freq resolution)
    # Zero-pad to next power of 2 for efficiency, at least 4x oversampling
    nfft   = max(4 * nt, 1 << (nt - 1).bit_length() + 2)
    ft     = fft(np.conj(kernel), n=nfft) * dt   # conj fixes exp(+i*omega*t) convention

    # Frequency axis: fftfreq gives cycles/s (Hz); convert to rad/s then eV
    freqs_hz = fftfreq(nfft, d=dt)           # Hz = cycles/s
    E_fft    = freqs_hz * (2.0 * np.pi * HBAR_eVs)   # eV

    # Take real part (physically A is real)
    A_fft = ft.real                           # arbitrary units

    # Interpolate onto the requested energy grid
    # Only use positive-frequency half (physical spectrum at positive energy)
    pos      = E_fft >= 0
    E_pos    = E_fft[pos]
    A_pos    = A_fft[pos]

    # Sort by energy (fftfreq output is not monotone after zero-pad wrap)
    idx      = np.argsort(E_pos)
    E_pos    = E_pos[idx]
    A_pos    = A_pos[idx]

    E_grid   = np.linspace(E_min, E_max, nE)
    interp   = interp1d(E_pos, A_pos, kind="linear",
                        bounds_error=False, fill_value=0.0)
    I        = interp(E_grid)

    return E_grid, I

# ---- Main pipeline per state ----
def run_state(state, gas_csv, sol_csv, vib_dir, fallback_freq, fallback_k,
              T_K, tau_fs, center_mode, k_type, k_scale,
              outdir, E_min, E_max, nE,
              broadening, hwhm_cm, fwhm_cm,
              center_eV=None, nmmin=None, nmmax=None,
              t_max_ps=2.0, nt=8000, apodize=True,
              osc_file=None):
    """
    Compute the lineshape spectrum for one electronic state j.

    Returns (summary_dict, E_grid, I_raw, osc_mean) where:
      I_raw    -- direct FFT output, no weights, no normalization.
      osc_mean -- mean oscillator strength <|mu_{0j}|^2> for this state,
                  or None if no oscillator file was provided.
    Normalization is applied only for individual per-state plots/CSVs.
    The raw I_raw and osc_mean are returned for correct combination across states.
    """

    # 1) Energy gap variances and reorganization energies
    Eg    = load_state_energies(gas_csv, state)
    Es    = load_state_energies(sol_csv, state)
    var_g = pop_variance(Eg)
    var_s = pop_variance(Es)
    lam_mol_var, _, lam_tot = lambdas_from_variances(var_g, var_s, T_K)

    # 2) Vibronic files
    freq_path = Path(vib_dir) / f"freq_S{state}.dat"
    k_path    = Path(vib_dir) / f"K_matrix_S{state}.dat"
    if not freq_path.exists():
        freq_path = Path(fallback_freq) if fallback_freq else None
    if not k_path.exists():
        k_path = Path(fallback_k) if fallback_k else None
    if not freq_path or not freq_path.exists() or not k_path or not k_path.exists():
        raise FileNotFoundError(
            f"Missing vibronic files for S{state}: {freq_path}, {k_path}")

    freq_cm1      = load_freq_file(freq_path)
    K             = load_k_file(k_path)
    freq_cm1, S   = S_from_K(K, freq_cm1, k_type=k_type, k_scale=k_scale)
    lam_mol_modes = lambda_mol_from_modes(freq_cm1, S)

    # lam_env uses lam_mol_modes (not lam_mol_var) to be consistent with
    # g_mol which already encodes exactly lam_mol_modes.
    lam_env = max(lam_tot - lam_mol_modes, 0.0)

    discrepancy = abs(lam_mol_modes - lam_mol_var)
    if discrepancy > 0.05 * max(lam_mol_var, 1e-9):
        warnings.warn(
            f"State {state}: lambda_mol from modes ({lam_mol_modes:.4f} eV) "
            f"differs from variance ({lam_mol_var:.4f} eV) "
            f"by {discrepancy:.4f} eV. Using modes value for lam_env.",
            UserWarning, stacklevel=2
        )

    # 3) Oscillator strengths
    osc_mean   = None
    osc_std    = None
    osc_cv     = None
    osc_single = None
    if osc_file is not None and Path(osc_file).exists():
        osc = load_osc_file(osc_file)
        osc_mean, osc_std, osc_cv, osc_single = osc_statistics(osc)
        if osc_single:
            print(f"State {state}: <|mu|^2> = {osc_mean:.6f} "
                  f"(fixed weight from optimised geometry, not a trajectory average)")
        else:
            print(f"State {state}: <|mu|^2> = {osc_mean:.6f} | "
                  f"std = {osc_std:.6f} | CV = {osc_cv:.3f}")
            if not np.isnan(osc_cv) and osc_cv > 0.5:
                warnings.warn(
                    f"State {state}: oscillator strength CV = {osc_cv:.3f} > 0.5. "
                    f"High variability may indicate state-character swapping along "
                    f"the trajectory. Consider verifying state assignment.",
                    UserWarning, stacklevel=2
                )
    else:
        if osc_file is not None:
            warnings.warn(
                f"State {state}: oscillator file '{osc_file}' not found. "
                f"TDM weighting disabled for this state.",
                UserWarning, stacklevel=2
            )

    # 4) Vertical energy and epsilon
    cmode = center_mode.lower()
    E_gas = np.mean(Eg)

    if cmode == "auto":
        E_vertical = np.mean(Es)
        center_eV  = E_vertical
    elif cmode == "manual":
        if center_eV is None:
            raise ValueError(
                f"State {state}: --centers-eV required for center-mode=manual")
        E_vertical = center_eV
    else:
        raise ValueError(
            f"Unknown center_mode '{center_mode}'. Use 'auto' or 'manual'.")

    # epsilon_j = E_vertical - lambda_total  [eV]
    # Enters eq.(2) as the pure electronic gap phase: -i*epsilon*t/hbar
    epsilon_j = E_vertical - (lam_mol_modes + lam_env)

    # 5) Build g(t) following eq. (2):
    #    g_j(t) = g_mol(t) + g_env(t) - i*epsilon_j*t/hbar
    t    = np.linspace(0.0, t_max_ps * 1e-12, nt)
    gmol = g_molecular(t, T_K, freq_cm1, S)
    genv = g_environment(t, T_K, lam_env)
    gtot = gmol + genv - 1j * (epsilon_j / HBAR_eVs) * t

    # Diagnostics
    shift_eV = center_eV - E_gas
    shift_nm = (1240.0 / center_eV - 1240.0 / E_gas
                if center_eV > 0 and E_gas > 0 else float("nan"))
    print(f"State {state}: E_vertical = {center_eV:.4f} eV | "
          f"epsilon = {epsilon_j:.4f} eV | "
          f"lam_mol = {lam_mol_modes:.4f} eV | "
          f"lam_env = {lam_env:.4f} eV | "
          f"Solvatochromic shift = {shift_eV:+.4f} eV ({shift_nm:+.1f} nm)")

    # 6) Spectrum via FFT -- direct FT output, no weights applied here
    E_grid, I_raw = spectrum_from_g(
        t, gtot, E_min, E_max, nE,
        broadening=broadening, tau_fs=tau_fs,
        hwhm_cm=hwhm_cm, fwhm_cm=fwhm_cm,
        apodize=apodize
    )

    # Normalize only for individual per-state output files
    I_plot = I_raw - I_raw.min()
    if I_plot.max() > 0:
        I_plot = I_plot / I_plot.max()

    # 6) Save outputs
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = f"S{state}"

    pd.DataFrame({"t_s": t,
                  "Re_gmol": gmol.real, "Im_gmol": gmol.imag
                  }).to_csv(outdir / f"g_mol_{tag}.csv", index=False)
    pd.DataFrame({"t_s": t,
                  "Re_gtot": gtot.real, "Im_gtot": gtot.imag
                  }).to_csv(outdir / f"g_total_{tag}.csv", index=False)

    omega_modes = 2.0 * np.pi * C * (freq_cm1 * 100.0)
    pd.DataFrame({
        "mode_index":  np.arange(1, len(freq_cm1) + 1),
        "freq_cm-1":   freq_cm1,
        "S_i":         S,
        "lambda_i_eV": S * HBAR_eVs * omega_modes,
    }).to_csv(outdir / f"modes_{tag}.csv", index=False)

    wl_nm    = 1239.841984 / E_grid
    spec_csv = outdir / f"spectrum_{tag}.csv"
    pd.DataFrame({"Energy_eV": E_grid, "Wavelength_nm": wl_nm,
                  "Intensity": I_plot}).to_csv(spec_csv, index=False)

    # nm-sorted/filtered output
    mask_nm = np.ones(len(wl_nm), dtype=bool)
    if nmmin is not None: mask_nm &= (wl_nm >= nmmin)
    if nmmax is not None: mask_nm &= (wl_nm <= nmmax)
    order  = np.argsort(wl_nm[mask_nm])
    wl_sel = wl_nm[mask_nm][order]
    I_sel  = I_plot[mask_nm][order]
    E_sel  = E_grid[mask_nm][order]
    spec_nm_csv = outdir / f"spectrum_{tag}_nm.csv"
    pd.DataFrame({"Wavelength_nm": wl_sel, "Energy_eV": E_sel,
                  "Intensity": I_sel}).to_csv(spec_nm_csv, index=False)

    plt.figure()
    plt.plot(E_grid, I_plot)
    plt.xlabel("Energy (eV)"); plt.ylabel("Relative Intensity")
    plt.title(f"Spectrum {tag}")
    plt.tight_layout()
    plt.savefig(outdir / f"spectrum_{tag}.png", dpi=200)
    plt.close()

    plt.figure()
    plt.plot(wl_sel, I_sel)
    plt.xlabel("Wavelength (nm)"); plt.ylabel("Relative Intensity")
    plt.title(f"Spectrum {tag} (nm)")
    plt.gca().invert_xaxis()
    plt.tight_layout()
    plt.savefig(outdir / f"spectrum_{tag}_nm.png", dpi=200)
    plt.close()

    summary = {
        "state":                   state,
        "var_gas_eV2":             float(var_g),
        "var_sol_eV2":             float(var_s),
        "lambda_mol_variance_eV":  float(lam_mol_var),
        "lambda_mol_modes_eV":     float(lam_mol_modes),
        "lambda_env_eV":           float(lam_env),
        "lambda_total_eV":         float(lam_tot),
        "center_mode":             center_mode,
        "E_vertical_eV":           float(center_eV),
        "epsilon_j_eV":            float(epsilon_j),
        "solvatochromic_shift_eV": float(shift_eV),
        "solvatochromic_shift_nm": float(shift_nm),
        "osc_mean":                osc_mean,
        "osc_std":                 osc_std,
        "osc_cv":                  osc_cv,
        "osc_single_value":        osc_single if osc_mean is not None else None,
        "outputs": {
            "gmol_csv":        str(outdir / f"g_mol_{tag}.csv"),
            "gtot_csv":        str(outdir / f"g_total_{tag}.csv"),
            "modes_csv":       str(outdir / f"modes_{tag}.csv"),
            "spectrum_csv":    str(spec_csv),
            "spectrum_png":    str(outdir / f"spectrum_{tag}.png"),
            "spectrum_nm_csv": str(spec_nm_csv),
            "spectrum_nm_png": str(outdir / f"spectrum_{tag}_nm.png"),
        }
    }
    return summary, E_grid, I_raw, osc_mean   # I_raw: unweighted, unnormalized

# ---- Argument parsers ----
def parse_centers_arg(arg_str, states, default_e=None):
    if arg_str is None:
        return {s: default_e for s in states}
    if ":" in arg_str:
        out = {s: default_e for s in states}
        for p in [x.strip() for x in arg_str.split(",") if x.strip()]:
            key, val = p.split(":")
            out[int(key.strip().upper().lstrip("S"))] = float(val)
        return out
    vals = [float(x) for x in arg_str.split(",")]
    if len(vals) == 1:
        return {s: vals[0] for s in states}
    if len(vals) == len(states):
        return {s: v for s, v in zip(states, vals)}
    raise ValueError("Cannot parse --centers-eV.")

# ---- Main ----
def main():
    ap = argparse.ArgumentParser(
        description="DREEM lineshape pipeline v33 -- TDM weighting + swapping diagnostic")

    ap.add_argument("--gas",           required=True)
    ap.add_argument("--sol",           required=True)
    ap.add_argument("--states",        default="1,2,3,4")
    ap.add_argument("--T",             type=float, default=298.0)
    ap.add_argument("--broadening",    choices=["lorentz", "gaussian"],
                    default="lorentz")
    ap.add_argument("--hwhm-cm",       type=float, default=None)
    ap.add_argument("--fwhm-cm",       type=float, default=None)
    ap.add_argument("--tau-fs",        type=float, default=150.0)
    ap.add_argument("--center-mode",   choices=["auto", "manual"], default="auto",
                    help="'auto': mean(sol) used as E_vertical. "
                         "'manual': supply --centers-eV.")
    ap.add_argument("--centers-eV",    default=None)
    ap.add_argument("--vib-dir",       default=".")
    ap.add_argument("--fallback-freq", default="FAO_VG-S1_freq.dat")
    ap.add_argument("--fallback-K",    default="FAO_VG-S1_K_matrix.dat")
    ap.add_argument("--k-type",        choices=["dimensionless", "massweighted"],
                    default="massweighted")
    ap.add_argument("--k-scale",       type=float, default=1e-2)
    ap.add_argument("--osc-dir",       default=None,
                    help="Directory containing oscillator strength files "
                         "named osc_S{state}.dat (one float per line). "
                         "If omitted, falls back to --fallback-osc or unweighted sum.")
    ap.add_argument("--fallback-osc",  default=None,
                    help="Fallback oscillator file used when per-state osc_S{n}.dat "
                         "is not found in --osc-dir.")
    ap.add_argument("--outdir",        default="dreem_out")
    ap.add_argument("--Emin",          type=float, default=None)
    ap.add_argument("--Emax",          type=float, default=None)
    ap.add_argument("--nE",            type=int,   default=2000)
    ap.add_argument("--t-max-ps",      type=float, default=2.0,
                    help="Integration time window (ps). Increase if "
                         "convergence warning appears.")
    ap.add_argument("--nt",            type=int,   default=8000,
                    help="Number of time grid points.")
    ap.add_argument("--no-apodize",    action="store_true",
                    help="Disable Hann apodization.")
    ap.add_argument("--combine",       action="store_true",
                    help="Save combined spectrum A = sum_j w_j * A_{0j}.")
    ap.add_argument("--combined-name", default="spectrum_TOTAL")
    ap.add_argument("--NMmin",         type=float, default=None)
    ap.add_argument("--NMmax",         type=float, default=None)

    args   = ap.parse_args()
    states = [int(s.strip()) for s in args.states.split(",") if s.strip()]

    if args.center_mode == "manual":
        centers_map = parse_centers_arg(args.centers_eV, states)
        if any(v is None for v in centers_map.values()):
            ap.error("--centers-eV required for all states with --center-mode manual")
    else:
        centers_map = {s: None for s in states}

    if args.Emin is None or args.Emax is None:
        sol_means = [np.mean(load_state_energies(args.sol, s)) for s in states]
        ewin = 2.0
        Emin = min(sol_means) - ewin
        Emax = max(sol_means) + ewin
    else:
        Emin, Emax = args.Emin, args.Emax

    # Build oscillator file map: per-state path (or fallback)
    def resolve_osc_file(state):
        if args.osc_dir is not None:
            p = Path(args.osc_dir) / f"osc_S{state}.dat"
            if p.exists():
                return str(p)
        if args.fallback_osc is not None:
            return args.fallback_osc
        return None

    summaries = []
    spectra   = {}   # state -> (E_grid, I_raw, osc_mean)

    for s in states:
        summary, E, I, osc_mean = run_state(
            state=s,
            gas_csv=args.gas, sol_csv=args.sol,
            vib_dir=args.vib_dir,
            fallback_freq=args.fallback_freq, fallback_k=args.fallback_K,
            T_K=args.T, tau_fs=args.tau_fs,
            center_mode=args.center_mode,
            center_eV=centers_map[s],
            k_type=args.k_type, k_scale=args.k_scale,
            outdir=args.outdir,
            E_min=Emin, E_max=Emax, nE=args.nE,
            broadening=args.broadening,
            hwhm_cm=args.hwhm_cm, fwhm_cm=args.fwhm_cm,
            nmmin=args.NMmin, nmmax=args.NMmax,
            t_max_ps=args.t_max_ps, nt=args.nt,
            apodize=not args.no_apodize,
            osc_file=resolve_osc_file(s),
        )
        summaries.append(summary)
        spectra[s] = (E, I, osc_mean)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "summary.json", "w") as f:
        json.dump(summaries, f, indent=2)

    if args.combine:
        E = next(iter(spectra.values()))[0]

        # Check if all states have oscillator weights
        all_have_osc = all(spectra[s][2] is not None for s in states)
        any_have_osc = any(spectra[s][2] is not None for s in states)

        if all_have_osc:
            # Weighted sum: A(omega) = sum_j <|mu_{0j}|^2> * A_{0j}(omega)
            I_tot = sum(spectra[s][2] * spectra[s][1] for s in states)
            weight_mode = "TDM-weighted"
            print("\nCombined spectrum: TDM-weighted sum A = sum_j <|mu|^2>_j * A_j")
            for s in states:
                print(f"  S{s}: weight = {spectra[s][2]:.6f}")
        else:
            # Fallback: plain sum
            if any_have_osc:
                warnings.warn(
                    "Some states are missing oscillator files. "
                    "Falling back to unweighted sum for combined spectrum.",
                    UserWarning
                )
            else:
                print("\nNo oscillator files provided. "
                      "Combined spectrum: plain sum A = sum_j A_j  (no TDM weights).")
            I_tot = sum(spectra[s][1] for s in states)
            weight_mode = "unweighted"

        # Normalize combined spectrum to [0, 1] for display
        I_tot = I_tot - I_tot.min()
        if I_tot.max() > 0:
            I_tot = I_tot / I_tot.max()

        wl_nm    = 1239.841984 / E
        base     = args.combined_name
        spec_csv = outdir / f"{base}.csv"
        pd.DataFrame({"Energy_eV": E, "Wavelength_nm": wl_nm,
                      "Intensity": I_tot}).to_csv(spec_csv, index=False)

        # nm-sorted/filtered combined output
        mask_nm = np.ones(len(wl_nm), dtype=bool)
        if args.NMmin is not None: mask_nm &= (wl_nm >= args.NMmin)
        if args.NMmax is not None: mask_nm &= (wl_nm <= args.NMmax)
        order  = np.argsort(wl_nm[mask_nm])
        wl_sel = wl_nm[mask_nm][order]
        I_sel  = I_tot[mask_nm][order]
        E_sel  = E[mask_nm][order]
        spec_nm_csv = outdir / f"{base}_nm.csv"
        pd.DataFrame({"Wavelength_nm": wl_sel, "Energy_eV": E_sel,
                      "Intensity": I_sel}).to_csv(spec_nm_csv, index=False)

        title_str = f"Combined Spectrum ({weight_mode})"

        plt.figure()
        plt.plot(E, I_tot)
        plt.xlabel("Energy (eV)"); plt.ylabel("Relative Intensity")
        plt.title(title_str)
        plt.tight_layout()
        plt.savefig(outdir / f"{base}.png", dpi=200)
        plt.close()

        plt.figure()
        plt.plot(wl_sel, I_sel)
        plt.xlabel("Wavelength (nm)"); plt.ylabel("Relative Intensity")
        plt.title(title_str)
        plt.tight_layout()
        plt.savefig(outdir / f"{base}_nm.png", dpi=200)
        plt.close()

        print(f"Combined spectrum saved to {spec_csv}")

    print(f"Done. Outputs in {outdir}. See summary.json for per-state details.")

if __name__ == "__main__":
    main()

