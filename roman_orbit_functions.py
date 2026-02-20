"""
roman_orbit_functions.py
========================
All functions for the Gaia rejection sampling + Roman detectability pipeline.

Steps:
  1. Gaia rejection sampling : constrains inc/LAN from RV posteriors
  2. Point cloud generation  : builds orbital parameter distributions
  3. Detectability           : flux contrast + detection probability
  4. Plotting & CSV output   : summaries and comparison plots
  
"""

import warnings
from requests.exceptions import RequestsDependencyWarning
warnings.filterwarnings("ignore", category=RequestsDependencyWarning)

import os
import io
import pickle
from contextlib import redirect_stdout
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy import units as u
from astropy.time import Time
from radvel.basis import Basis
from radvel.utils import Msini
from orbitize.basis import tp_to_tau
from orbitize.kepler import calc_orbit
from tqdm import tqdm


# ==============================================================================
# step 1 — GAIA REJECTION SAMPLING
# ==============================================================================

def estimate_gaia_along_scan_uncertainty(G_mag):
    """Interpolate Gaia along-scan uncertainty from G magnitude.
    Code borrowed from Kareem El-Badry's Gaia mock: https://github.com/kareemelbadry/gaiamock/blob/main/gaiamock.py """
    G_vals = np.array([4,5,6,7,8.2,8.4,10,11,12,13,14,15,16,17,18,19,20])
    sigma_per_ccd = np.array([0.4,0.35,0.15,0.17,0.23,0.13,0.13,0.135,
                               0.125,0.13,0.15,0.23,0.36,0.63,1.05,2.05,4.1])
    sigma_ccd = np.interp(G_mag, G_vals, sigma_per_ccd)
    sigma_per_transit = sigma_ccd / np.sqrt(8)
    if G_mag < 13:
        return np.sqrt(sigma_per_transit**2 + np.random.uniform(0, 0.04)**2)
    return sigma_per_transit


def read_gaia_gost_data(csv_path, target_name=None):
    """
    Read Gaia GOST scan file and return MJD times + scan angles,
    filtered to DR4 cutoff (2020-01-01).
    """
    df = pd.read_csv(csv_path)
    if target_name is not None:
        col = 'target' if 'target' in df.columns else 'source_id'
        if col in df.columns:
            df = df[df[col] == target_name]
    t_bjd       = pd.to_numeric(df[' ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]'], errors='coerce').values
    scan_angles = pd.to_numeric(df[' scanAngle[rad]'], errors='coerce').values
    t_mjd       = t_bjd - 2400000.5
    mask        = t_mjd <= Time("2020-01-01", format="iso").mjd
    return t_mjd[mask], scan_angles[mask]


def derive_planet_elements_from_rv(row, planet_num, m_star, parallax_mas,
                                    inc_rad, lan_rad, tau_ref_epoch=58849.0):
    
    """
    Convert RadVel posterior row to orbitize orbital elements.
    """
    per_day      = row[f"per{planet_num}"]
    ecc          = row[f"e{planet_num}"]
    omega_st_rad = row[f"w{planet_num}"]
    tp_mjd       = row[f"tp{planet_num}"] - 2400000.5
    K_ms         = row[f"k{planet_num}"]
    msini_Msun   = Msini(K_ms, per_day, m_star, ecc, Msini_units='jupiter') * (u.M_jup / u.M_sun).to('')
    m_p          = msini_Msun / np.sin(inc_rad)
    m_tot        = m_star + m_p
    period_yr    = per_day / 365.25
    sma_au       = (period_yr**2 * m_tot)**(1/3)
    omega_pl_rad = omega_st_rad + np.pi
    tau          = tp_to_tau(tp_mjd, tau_ref_epoch, period_yr)
    return sma_au, ecc, inc_rad, omega_pl_rad, lan_rad, tau, parallax_mas, m_tot, m_p


def simulate_gaia_astrometry_from_rv_row(row, planet_num, t_mjd, m_star, parallax_mas,
                                          inc_deg, lan_deg, noise_mas, scan_angles,
                                          tau_ref_epoch=58849.0, add_noise=True):
    """
    Simulate Gaia along scan astrometry for a single posterior row
    and geometry (inc, LAN). Uses residuals only i.e. reflex motion of star
    """
    inc_rad = np.deg2rad(inc_deg)
    lan_rad = np.deg2rad(lan_deg)
    sma, ecc, inc, omega_pl, lan, tau, plx, m_tot, m_p = derive_planet_elements_from_rv(
        row, planet_num, m_star, parallax_mas, inc_rad, lan_rad
    )
    ra_pl, de_pl, _ = calc_orbit(
        t_mjd,
        np.array([sma]), np.array([ecc]), np.array([inc]),
        np.array([omega_pl]), np.array([lan]), np.array([tau]),
        np.array([plx]), np.array([m_tot]),
        tau_ref_epoch=tau_ref_epoch
    )
    factor  = -(m_p / m_tot)
    al_true = factor * (ra_pl * np.sin(scan_angles) + de_pl * np.cos(scan_angles))
    al_obs  = al_true + np.random.normal(0, noise_mas, size=al_true.size) if add_noise else al_true.copy()
    al_err  = np.full_like(al_obs, noise_mas, dtype=float)
    return al_obs, al_err


def _compute_chi2_worker(args):
    """Parallel worker: draw geometry, simulate Gaia signal, return chi2."""
    import warnings
    from requests.exceptions import RequestsDependencyWarning
    warnings.filterwarnings("ignore", category=RequestsDependencyWarning)

    (idx, row_vals, columns, t_mjd, m_star, parallax_mas, noise_mas, scan_angles,
     planet_num, tau_ref_epoch, al_obs, al_err) = args

    rng     = np.random.default_rng(idx)
    #draw random config iso in i
    inc_deg = np.degrees(np.arccos(rng.uniform(-1, 1)))
    lan_deg = rng.uniform(0, 360)
    row     = pd.Series(row_vals, index=columns)

    al_model, _ = simulate_gaia_astrometry_from_rv_row(
        row, planet_num, t_mjd,
        m_star=m_star, parallax_mas=parallax_mas,
        inc_deg=inc_deg, lan_deg=lan_deg,
        noise_mas=noise_mas, scan_angles=scan_angles,
        tau_ref_epoch=tau_ref_epoch, add_noise=False
    )
    chi2 = np.sum(((al_obs - al_model) / al_err)**2)
    return chi2, inc_deg, lan_deg


def gaia_rejection_sample(df_synth, gaia_epochs, m_star, parallax_mas,
                           noise_mas, planet_num, scan_angles,
                           al_obs, al_err,
                           rng=None, n_draws_per_row=20,
                           target_accepts=5000, batch_size=5000, max_batches=1000,
                           tau_ref_epoch=58849.0, n_cpu=None):
    """
    Rejection sample RV posteriors against simulated Gaia DR4 data.

    Draws geometry (inc, LAN) uniformly, simulates the Gaia along-scan signal
    for each posterior draw, and accepts/rejects based on chi2 against the
    true orbit's simulated Gaia data.

    Done in batches.

    Returns:
        df_accept (pd.DataFrame): accepted posterior rows with inc_deg, lan_deg
        acc_rate (float): acceptance rate
    """
    if rng is None:
        rng = np.random.default_rng()
    if n_cpu is None:
        n_cpu = min(8, os.cpu_count())

    lnlike  = df_synth["lnprobability"].values
    weights = np.exp(lnlike - np.max(lnlike))
    weights = weights / weights.sum()
    columns = df_synth.columns.to_list()

    accepted_rows, accepted_incs, accepted_lans = [], [], []
    total_trials = 0

    pbar = tqdm(total=target_accepts, desc="Rejection sampling", dynamic_ncols=True)

    for b in range(max_batches):
        base_idxs = rng.choice(len(df_synth), size=batch_size, replace=True, p=weights)
        rep_idxs  = np.repeat(base_idxs, n_draws_per_row)

        args_iter = [
            (draw_id, df_synth.iloc[idx].values, columns, gaia_epochs,
             m_star, parallax_mas, noise_mas, scan_angles,
             planet_num, tau_ref_epoch, al_obs, al_err)
            for draw_id, idx in enumerate(rep_idxs)
        ]

        with ProcessPoolExecutor(max_workers=n_cpu) as executor:
            with redirect_stdout(io.StringIO()):
                results = list(executor.map(_compute_chi2_worker, args_iter, chunksize=40))

        chi2        = np.array([r[0] for r in results])
        incs        = np.array([r[1] for r in results])
        lans        = np.array([r[2] for r in results])

        n_dof=len(al_obs)
        chi2_reduced=chi2/n_dof
        lik=np.exp(-0.5*n_dof*(chi2_reduced-chi2_reduced.min()))
        accept_mask=rng.uniform(size=len(lik))<(lik/lik.max())
        n_accept    = accept_mask.sum()
        total_trials += len(rep_idxs)

        if n_accept > 0:
            accepted_rows.extend(df_synth.iloc[np.array(rep_idxs)[accept_mask]].values)
            accepted_incs.extend(incs[accept_mask])
            accepted_lans.extend(lans[accept_mask])

        pbar.update(n_accept)
        pbar.set_postfix(batch=f"{b+1}", accept=f"{n_accept}/{len(rep_idxs)}", total=len(accepted_rows))

        if len(accepted_rows) >= target_accepts:
            break

    pbar.close()
    df_accept            = pd.DataFrame(accepted_rows, columns=df_synth.columns)
    df_accept["inc_deg"] = accepted_incs[:len(df_accept)]
    df_accept["lan_deg"] = accepted_lans[:len(df_accept)]
    acc_rate             = len(df_accept) / total_trials
    print(f"Accepted {len(df_accept)} / {total_trials}  (rate={acc_rate:.2%})")
    return df_accept, acc_rate


def run_gaia_rejection_sampling(obj, params, df, base_path,
                                 truth_inc, truth_lan,
                                 gaia_factors, output_dir,
                                 n_draws_per_row=20, target_accepts=5000):
    """
    Full rejection sampling run for one object across all Gaia noise factors.

    Args:
        obj (str):        object name (e.g. 'ups_And_d')
        params (dict):    planet_config entry
        df (pd.DataFrame): raw RadVel posterior CSV
        base_path (Path): orbit_fits base directory
        truth_inc (float): true inclination in degrees
        truth_lan (float): true LAN in degrees
        gaia_factors (list): noise multiplication factors
        output_dir (Path): where to save accepted posteriors
        n_draws_per_row (int)
        target_accepts (int)

    Returns:
        results_by_factor (dict): per-factor outputs (accepted_df, seps, stats, etc.)
        df_synth (pd.DataFrame): synthesized posterior (for plotting)
    """
    star_dir = obj.rsplit('_', 1)[0]

    # Load GOST
    gost_path = base_path / "gaia_scans" / f"{star_dir}.csv"
    gaia_epochs, gaia_scan_angles = read_gaia_gost_data(gost_path)
    print(f"  {len(gaia_scan_angles)} Gaia DR4 observations from {gost_path.name}")

    # Synthesize posterior
    myBasis  = Basis(params["basis"], params["n_planets"])
    df_synth = myBasis.to_synth(df.copy())

    # MAP row for true-orbit simulation
    row_best   = df_synth.iloc[df_synth["lnprobability"].idxmax()]
    base_noise = estimate_gaia_along_scan_uncertainty(params["g_mag"])
    print(f"  G={params['g_mag']:.2f}  base noise = {base_noise:.4f} mas")

    results_by_factor = {}
    output_dir.mkdir(parents=True, exist_ok=True)

    for factor in gaia_factors:
        noise_mas = factor * base_noise
        print(f"\n  --- Factor ×{factor}  ({noise_mas:.4f} mas) ---")

        # Simulate true-orbit Gaia signal
        al_obs, al_err = simulate_gaia_astrometry_from_rv_row(
            row_best, params["pl_num"], gaia_epochs,
            m_star=params["m0"], parallax_mas=params["plx"],
            inc_deg=truth_inc, lan_deg=truth_lan,
            noise_mas=noise_mas, scan_angles=gaia_scan_angles,
            add_noise=True
        )

        # Rejection sample
        accepted_df, acc_rate = gaia_rejection_sample(
            df_synth, gaia_epochs,
            params["m0"], params["plx"],
            noise_mas=noise_mas,
            planet_num=params["pl_num"],
            scan_angles=gaia_scan_angles,
            al_obs=al_obs, al_err=al_err,
            rng=np.random.default_rng(),
            n_draws_per_row=n_draws_per_row,
            target_accepts=target_accepts,
        )

        # Save accepted posterior
        out_path = output_dir / f"{star_dir}_factor{factor}_accepted_posterior.csv.bz2"
        accepted_df.to_csv(out_path, index=False, compression='bz2')
        print(f"  Saved in {out_path.name}")

        results_by_factor[factor] = {
            'accepted_df': accepted_df,
            'acc_rate':    acc_rate,
            'noise_mas':   noise_mas,
        }

    return results_by_factor, df_synth


# ==============================================================================
# step 2 — SEPARATION & ORBITAL ELEMENT COMPUTATION
# ==============================================================================

def weighted_percentile(data, weights, percentile):
    """
    Weighted percentile along axis=1 (columns = posterior samples).
    data shape: (n_epochs, n_samples)
    weights shape: (n_samples,)
    """
    result = np.zeros(data.shape[0])
    for i in range(data.shape[0]):
        idx_s  = np.argsort(data[i])
        sd     = data[i, idx_s]
        sw     = weights[idx_s]
        cumsum = np.cumsum(sw)
        cumsum = cumsum / cumsum[-1]
        idx    = min(np.searchsorted(cumsum, percentile / 100.0), len(sd) - 1)
        result[i] = sd[idx]
    return result


def compute_sep_rv(df, epochs, basis, m0, m0_err, plx, plx_err, n_planets, pl_num):
    """Compute separation distribution from RV-only posterior (isotropic inc/LAN)."""
    myBasis   = Basis(basis, n_planets)
    df        = myBasis.to_synth(df)
    n         = len(df)
    tau_ref   = 58849
    m_st      = np.random.normal(m0, m0_err, size=n)
    per_day   = df[f'per{pl_num}'].values
    period_yr = per_day / 365.25
    ecc       = df[f'e{pl_num}'].values
    semiamp   = df[f'k{pl_num}'].values
    msini     = Msini(semiamp, per_day, m_st, ecc, Msini_units='Earth') * (u.M_earth / u.M_sun).to('')
    inc       = np.arccos(2 * np.random.random(n) - 1)
    m_pl      = msini / np.sin(inc)
    mtot      = m_st + m_pl
    sma       = (period_yr**2 * mtot)**(1/3)
    omega_pl  = df[f'w{pl_num}'].values + np.pi
    parallax  = np.random.normal(plx, plx_err, size=n)
    lan       = np.random.random(n) * 2 * np.pi
    tp_mjd    = df[f'tp{pl_num}'].values - 2400000.5
    tau       = tp_to_tau(tp_mjd, tau_ref, period_yr)
    raoff, deoff, _ = calc_orbit(
        epochs.mjd, sma, ecc, inc, omega_pl, lan, tau,
        parallax, mtot, tau_ref_epoch=tau_ref
    )
    return np.sqrt(raoff**2 + deoff**2)


def compute_full_orbit(df, epochs, basis, m0, m0_err, plx, plx_err,
                        n_planets, pl_num, use_gaia_geometry=False):
    """
    Compute full orbital parameter distributions including phase angle and z.

    If use_gaia_geometry=True, reads inc_deg and lan_deg from df columns
    (i.e. df is an accepted Gaia posterior). Otherwise draws isotropically.

    Returns dict with: seps, raoff, deoff, z_au, r_au, phase_angle_deg,
                       m_pl, inc, parallax, lnlike
    """
    myBasis   = Basis(basis, n_planets)
    df        = myBasis.to_synth(df)
    n         = len(df)
    tau_ref   = 58849
    m_st      = np.random.normal(m0, m0_err, size=n)
    parallax  = np.random.normal(plx, plx_err, size=n)
    per_day   = df[f'per{pl_num}'].values
    period_yr = per_day / 365.25
    ecc       = df[f'e{pl_num}'].values
    semiamp   = df[f'k{pl_num}'].values
    tp_mjd    = df[f'tp{pl_num}'].values - 2400000.5
    omega_pl  = df[f'w{pl_num}'].values + np.pi
    lnlike    = df['lnprobability'].values

    if use_gaia_geometry:
        inc = np.deg2rad(df['inc_deg'].values)
        lan = np.deg2rad(df['lan_deg'].values)
    else:
        inc = np.arccos(2 * np.random.random(n) - 1)
        lan = np.random.random(n) * 2 * np.pi

    msini  = Msini(semiamp, per_day, m_st, ecc, Msini_units='Earth') * (u.M_earth / u.M_sun).to('')
    m_pl   = msini / np.sin(inc)
    mtot   = m_st + m_pl
    sma    = (period_yr**2 * mtot)**(1/3)
    tau    = tp_to_tau(tp_mjd, tau_ref, period_yr)

    raoff, deoff, _ = calc_orbit(
        epochs.mjd, sma, ecc, inc, omega_pl, lan, tau,
        parallax, mtot, tau_ref_epoch=tau_ref
    )
    seps = np.sqrt(raoff**2 + deoff**2)

    # 3D position via Thiele-Innes
    A = sma * ( np.cos(omega_pl)*np.cos(lan) - np.sin(omega_pl)*np.sin(lan)*np.cos(inc))
    B = sma * ( np.cos(omega_pl)*np.sin(lan) + np.sin(omega_pl)*np.cos(lan)*np.cos(inc))
    C = sma *   np.sin(omega_pl)*np.sin(inc)
    H = sma *   np.cos(omega_pl)*np.sin(inc)

    n_epochs = len(epochs)
    z_mas    = np.zeros((n_epochs, n))
    n_motion = 2 * np.pi / per_day

    for i in range(n_epochs):
        M  = n_motion * (epochs.mjd[i] - tp_mjd)
        EA = M + ecc * np.sin(M) + ecc**2 * np.sin(2*M) / 2
        for _ in range(20):
            err = EA - ecc * np.sin(EA) - M
            if np.all(np.abs(err) < 1e-15):
                break
            EA -= err / (1 - ecc * np.cos(EA))
        X       = np.cos(EA) - ecc
        Y       = np.sqrt(1 - ecc**2) * np.sin(EA)
        z_mas[i] = (C * X + H * Y) * parallax  # mas

    z_au  = z_mas / parallax
    r_au  = np.sqrt((raoff / parallax)**2 + (deoff / parallax)**2 + z_au**2)

    # Phase angle: arccos(z / r)  — 0° = full phase (behind star)
    phase_angle_deg = np.degrees(np.arccos(np.clip(z_au / r_au, -1, 1)))

    return {
        'seps':            seps,
        'raoff':           raoff,
        'deoff':           deoff,
        'z_au':            z_au,
        'r_au':            r_au,
        'phase_angle_deg': phase_angle_deg,
        'm_pl':            m_pl,
        'inc':             inc,
        'parallax':        parallax,
        'lnlike':          lnlike,
    }


# ==============================================================================
# step 3 — DETECTABILITY
# ==============================================================================

def chen_kipping_radius(m_pl_mearth):
    """Chen & Kipping (2017) mass-radius relation, returns Radius for contrast calculation."""
    mass_intervals = np.array([0, 2.04, 95.16, 317.828407, 26635.6863, np.inf])
    C = np.array([ 0.00346053, -0.06613329,  0.48091861,  1.04956612, -2.84926757])
    S = np.array([ 0.279,       0.50376436,  0.22725968,  0.,          0.881     ])
    r = np.zeros_like(m_pl_mearth)
    for i in range(len(C)):
        mask = (m_pl_mearth >= mass_intervals[i]) & (m_pl_mearth < mass_intervals[i+1])
        if mask.any():
            r[mask] = 10**(C[i] + S[i] * np.log10(m_pl_mearth[mask]))
    return r


def lambert_phase_function(phase_angle_rad):
    """Lambert sphere phase function."""
    return (np.sin(phase_angle_rad) + (np.pi - phase_angle_rad) * np.cos(phase_angle_rad)) / np.pi


def compute_flux_contrast(orbit_dict, albedo_med=0.33, albedo_std=0.1):
    """
    Compute flux contrast using Lambert sphere model + Chen-Kipping radii.

    Adds 'flux_contrast' and 'lambert_phase' to orbit_dict in place.
    Returns updated dict.
    """
    m_pl_mearth  = orbit_dict['m_pl'] * (u.M_sun / u.M_earth).to('')
    r_pl_rearth  = chen_kipping_radius(m_pl_mearth)
    r_pl_au      = r_pl_rearth * (u.R_earth).to(u.AU)

    albedos      = np.random.normal(albedo_med, albedo_std, size=orbit_dict['seps'].shape)
    phase_rad    = np.deg2rad(orbit_dict['phase_angle_deg'])
    lambert      = lambert_phase_function(phase_rad)
    flux_contrast = lambert * albedos * (r_pl_au / orbit_dict['r_au'])**2

    orbit_dict['lambert_phase']  = lambert
    orbit_dict['flux_contrast']  = flux_contrast
    orbit_dict['r_pl_rearth']    = r_pl_rearth
    return orbit_dict


def compute_detection_probability(orbit_dict, concurve, iwa=155, owa=436):
    """
    Compute per-epoch detection probability.

    Detection requires:
      - IWA < separation < OWA
      - flux_contrast > contrast curve floor at that separation

    Args:
        orbit_dict (dict): must contain 'seps', 'flux_contrast', 'lnlike'
        concurve (np.ndarray): shape (2, N) — [sep_mas, contrast]
        iwa, owa (float): inner/outer working angles in mas

    Returns:
        det_prob (np.ndarray): shape (n_epochs,) detection probability per epoch
        is_det (np.ndarray): shape (n_epochs, n_samples) boolean detectability
    """
    seps          = orbit_dict['seps']       # (n_epochs, n_samples)
    flux_contrast = orbit_dict['flux_contrast']
    lnlike        = orbit_dict['lnlike']     # (n_samples,)

    # Interpolate contrast floor at each separation
    contrast_floor = np.interp(seps, concurve[0], concurve[1],
                                left=np.inf, right=np.inf)

    in_iwa_owa = (seps >= iwa) & (seps <= owa)
    above_floor = flux_contrast > contrast_floor
    is_det      = in_iwa_owa & above_floor

    # Weighted mean over posterior samples
    weights = np.exp(lnlike - np.max(lnlike))
    weights = weights / weights.sum()
    det_prob = np.average(is_det, axis=1, weights=weights)

    orbit_dict['is_detectable']       = is_det
    orbit_dict['detection_probability'] = det_prob
    return det_prob, is_det


def load_concurve(concurve_path, D=2.4):
    """
    Load Roman contrast curve CSV and return (2, N) array of [sep_mas, contrast].

    Args:
        concurve_path (Path): path to concurve CSV
        D (float): telescope diameter in meters (default 2.4 for Roman)
    """
    df = pd.read_csv(concurve_path)
    df['D']       = D
    df['sep_mas'] = df['loD'] * df['lambda'] * 1e-9 / D * u.radian.to(u.mas)
    return np.array([df['sep_mas'].values, df['contr'].values])


# ==============================================================================
# step 4 — CSV SUMMARY OUTPUT
# ==============================================================================

def build_summary_csv(orbit_dict, epochs, obj, label, output_dir):
    """
    Build and save a per-epoch summary CSV with weighted percentiles.
    Columns: decimal_year, separation_mas_{pct}, phase_angle_deg_{pct},
             flux_contrast_{pct}, det_probability (if available)

    Args:
        orbit_dict (dict): output of compute_full_orbit (+ flux/detectability)
        epochs (Time): astropy Time array
        obj (str): object name
        label (str): label string for filename (e.g. 'GaiaInc23_factor1')
        output_dir (Path): where to save

    Returns:
        pd.DataFrame
    """
    lnlike  = orbit_dict['lnlike']
    weights = np.exp(lnlike - np.max(lnlike))
    weights = weights / weights.sum()

    pcts = [2.5, 16, 50, 84, 97.5]
    pct_labels = ['2.5th', '16th', 'median', '84th', '97.5th']

    rows = {'decimal_year': epochs.decimalyear}

    for key, col_prefix in [('seps', 'separation_mas'),
                              ('phase_angle_deg', 'phase_angle_deg'),
                              ('flux_contrast', 'flux_contrast')]:
        if key not in orbit_dict:
            continue
        for p, pl in zip(pcts, pct_labels):
            rows[f'{col_prefix}_{pl}'] = weighted_percentile(orbit_dict[key], weights, p)

    if 'detection_probability' in orbit_dict:
        rows['det_probability'] = orbit_dict['detection_probability']

    df_out = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f'{obj}_{label}_summary.csv'
    df_out.to_csv(out_path, index=False)
    print(f"  Saved CSV in {out_path.name}")
    return df_out


# ==============================================================================
# step 5 — PLOTTING
# ==============================================================================

_PLASMA = plt.cm.plasma
_PLOT_STYLE = {
    "font.family":    "Times New Roman",
    "font.size":      14,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "xtick.labelsize":11,
    "ytick.labelsize":11,
    "legend.fontsize":10,
}

FACTOR_COLORS = {
    1: 'tab:red', 5: 'tab:orange', 10: 'tab:purple',
    0.1: 'tab:gray', 0.5: 'tab:green',
}


def _draw_sep_panel(ax, years, csv_data, color, ls='-', label='', iwa=155, owa=436):
    ax.fill_between(years, csv_data['separation_mas_2.5th'],  csv_data['separation_mas_97.5th'], color=color, alpha=0.20)
    ax.fill_between(years, csv_data['separation_mas_16th'],   csv_data['separation_mas_84th'],   color=color, alpha=0.40)
    ax.plot(years, csv_data['separation_mas_median'], ls, color=color, lw=2.5, marker='o', ms=3, label=label)


def _draw_phase_panel(ax, years, csv_data, color, ls='-', label=''):
    ax.fill_between(years, csv_data['phase_angle_deg_2.5th'], csv_data['phase_angle_deg_97.5th'], color=color, alpha=0.20)
    ax.fill_between(years, csv_data['phase_angle_deg_16th'],  csv_data['phase_angle_deg_84th'],   color=color, alpha=0.40)
    ax.plot(years, csv_data['phase_angle_deg_median'], ls, color=color, lw=2.5, marker='o', ms=3, label=label)


def _draw_contrast_panel(ax, years, csv_data, color, ls='-', label=''):
    ax.fill_between(years, csv_data['flux_contrast_2.5th'], csv_data['flux_contrast_97.5th'], color=color, alpha=0.20)
    ax.fill_between(years, csv_data['flux_contrast_16th'],  csv_data['flux_contrast_84th'],   color=color, alpha=0.40)
    ax.plot(years, csv_data['flux_contrast_median'], ls, color=color, lw=2.5, marker='o', ms=3, label=label)


def plot_single_object(obj, csv_data, output_dir, label='',
                        iwa=155, owa=436, show=False, fig_ext='png'):
    """
    Single-object orbital parameter time series plot.
    Includes: detection probability (if present), separation, phase angle, flux contrast.
    """
    plt.rcParams.update(_PLOT_STYLE)
    years    = csv_data['decimal_year'].values
    has_det  = 'det_probability' in csv_data.columns
    has_fc   = 'flux_contrast_median' in csv_data.columns
    n_plots  = 2 + has_det + has_fc

    fig, axes = plt.subplots(n_plots, 1, figsize=(12, 3.5 * n_plots), sharex=True)
    if n_plots == 1:
        axes = [axes]

    color = _PLASMA(0.6)
    c68   = _PLASMA(0.2)
    c95   = _PLASMA(0.15)
    ciwa  = _PLASMA(0.85)

    fig.suptitle(f"{obj.replace('_',' ')}  {label}  ({years[0]:.1f}→{years[-1]:.1f})",
                 fontsize=14, fontweight='bold', y=0.998)
    idx = 0

    if has_det:
        axes[idx].plot(years, csv_data['det_probability'], '-', color=color, lw=2.5, marker='o', ms=3)
        axes[idx].set_ylabel('Detection Probability', fontweight='bold')
        axes[idx].set_ylim(0, 1)
        axes[idx].grid(alpha=0.3, ls=':')
        idx += 1

    ax = axes[idx]
    ax.fill_between(years, csv_data['separation_mas_2.5th'], csv_data['separation_mas_97.5th'], color=c95, alpha=0.30, label='95% CI')
    ax.fill_between(years, csv_data['separation_mas_16th'],  csv_data['separation_mas_84th'],   color=c68, alpha=0.50, label='68% CI')
    ax.plot(years, csv_data['separation_mas_median'], '-', color=color, lw=2.5, marker='o', ms=3, label='Median')
    ax.axhline(iwa, color=ciwa, ls='--', lw=2, alpha=0.8, label='IWA/OWA')
    ax.axhline(owa, color=ciwa, ls='--', lw=2, alpha=0.8)
    ax.set_ylabel('Separation (mas)', fontweight='bold')
    ax.set_ylim(0, owa * 1.1)
    ax.legend(loc='best', framealpha=0.9)
    ax.grid(alpha=0.3, ls=':')
    idx += 1

    ax = axes[idx]
    ax.fill_between(years, csv_data['phase_angle_deg_2.5th'], csv_data['phase_angle_deg_97.5th'], color=c95, alpha=0.30)
    ax.fill_between(years, csv_data['phase_angle_deg_16th'],  csv_data['phase_angle_deg_84th'],   color=c68, alpha=0.50)
    ax.plot(years, csv_data['phase_angle_deg_median'], '-', color=color, lw=2.5, marker='o', ms=3)
    ax.set_ylabel('Phase Angle (°)', fontweight='bold')
    ax.set_ylim(0, 180)
    ax.grid(alpha=0.3, ls=':')
    idx += 1

    if has_fc:
        ax = axes[idx]
        ax.fill_between(years, csv_data['flux_contrast_2.5th'], csv_data['flux_contrast_97.5th'], color=c95, alpha=0.30)
        ax.fill_between(years, csv_data['flux_contrast_16th'],  csv_data['flux_contrast_84th'],   color=c68, alpha=0.50)
        ax.plot(years, csv_data['flux_contrast_median'], '-', color=color, lw=2.5, marker='o', ms=3)
        ax.semilogy()
        ax.set_ylabel('Flux Contrast', fontweight='bold')
        ax.grid(alpha=0.3, ls=':')

    axes[-1].set_xlabel('Year', fontweight='bold')
    for ax in axes:
        ax.set_xlim(years[0], years[-1])

    plt.tight_layout()
    out = Path(output_dir) / f"{obj}_{label}.{fig_ext}"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"  Saved in {out.name}")
    if show:
        plt.show()
    else:
        plt.close()


def plot_multi_inclination_comparison(obj, csv_data_dict, output_dir,
                                       label='MultiInc', iwa=155, owa=436,
                                       show=False, fig_ext='png'):
    """
    Compare separation/phase/contrast/detection across multiple inclination runs.

    Args:
        obj (str): object name
        csv_data_dict (dict): {inc_label -> csv_data DataFrame}
        output_dir (Path): output directory
        label (str): filename label
    """
    plt.rcParams.update(_PLOT_STYLE)

    INC_COLORS = {10:'#1f77b4', 23:'#ff7f0e', 45:'#2ca02c', 90:'#d62728'}
    INC_LS     = {10:'-', 23:'--', 45:':', 90:'-.'}

    first = list(csv_data_dict.values())[0]
    years = first['decimal_year'].values
    has_det = 'det_probability' in first.columns
    has_fc  = 'flux_contrast_median' in first.columns
    n_plots = 2 + has_det + has_fc

    fig, axes = plt.subplots(n_plots, 1, figsize=(12, 3.5 * n_plots), sharex=True)
    if n_plots == 1:
        axes = [axes]

    fig.suptitle(f"{obj.replace('_',' ')} — Multi-inclination comparison  ({years[0]:.1f}→{years[-1]:.1f})",
                 fontsize=14, fontweight='bold', y=0.998)
    idx = 0

    if has_det:
        for inc, csv_data in csv_data_dict.items():
            c  = INC_COLORS.get(inc, 'gray')
            ls = INC_LS.get(inc, '-')
            axes[idx].plot(years, csv_data['det_probability'], ls, color=c, lw=2.5, label=f"i={inc}°")
        axes[idx].set_ylabel('Detection Probability', fontweight='bold')
        axes[idx].set_ylim(0, 1)
        axes[idx].legend(loc='best')
        axes[idx].grid(alpha=0.3, ls=':')
        idx += 1

    ax = axes[idx]
    for inc, csv_data in csv_data_dict.items():
        c  = INC_COLORS.get(inc, 'gray')
        ls = INC_LS.get(inc, '-')
        _draw_sep_panel(ax, years, csv_data, c, ls, label=f"i={inc}°", iwa=iwa, owa=owa)
    ax.axhline(iwa, color='gray', ls='--', lw=2, alpha=0.6, label='IWA/OWA')
    ax.axhline(owa, color='gray', ls='--', lw=2, alpha=0.6)
    ax.set_ylabel('Separation (mas)', fontweight='bold')
    ax.set_ylim(0, owa * 1.1)
    ax.legend(loc='best', framealpha=0.9, ncol=2)
    ax.grid(alpha=0.3, ls=':')
    idx += 1

    ax = axes[idx]
    for inc, csv_data in csv_data_dict.items():
        c  = INC_COLORS.get(inc, 'gray')
        ls = INC_LS.get(inc, '-')
        _draw_phase_panel(ax, years, csv_data, c, ls, label=f"i={inc}°")
    ax.set_ylabel('Phase Angle (°)', fontweight='bold')
    ax.set_ylim(0, 180)
    ax.legend(loc='best')
    ax.grid(alpha=0.3, ls=':')
    idx += 1

    if has_fc:
        ax = axes[idx]
        for inc, csv_data in csv_data_dict.items():
            c  = INC_COLORS.get(inc, 'gray')
            ls = INC_LS.get(inc, '-')
            _draw_contrast_panel(ax, years, csv_data, c, ls, label=f"i={inc}°")
        ax.semilogy()
        ax.set_ylabel('Flux Contrast', fontweight='bold')
        ax.legend(loc='best')
        ax.grid(alpha=0.3, ls=':')

    axes[-1].set_xlabel('Year', fontweight='bold')
    for ax in axes:
        ax.set_xlim(years[0], years[-1])

    plt.tight_layout()
    out = Path(output_dir) / f"{obj}_{label}.{fig_ext}"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"  Saved in {out.name}")
    if show:
        plt.show()
    else:
        plt.close()


def make_rejection_sampling_plots(obj, params, df_synth, results_by_factor,
                                   factors, epochs, output_dirs, truth_inc, truth_lan):
    """
    Make corner plot, separation comparison, and improvement vs noise plot
    after rejection sampling.
    """
    import corner

    myBasis  = Basis(params["basis"], params["n_planets"])
    df_synth = myBasis.to_synth(df_synth.copy()) if 'lnprobability' not in df_synth.columns else df_synth

    lnlike  = df_synth["lnprobability"].values
    weights = np.exp(lnlike - np.max(lnlike))
    weights = weights / weights.sum()
    pl      = params["pl_num"]

    ecc_pre   = df_synth[f"e{pl}"].values
    per_pre   = df_synth[f"per{pl}"].values / 365.25
    omega_pre = (np.degrees(df_synth[f"w{pl}"].values) + 180) % 360
    rng_c     = np.random.default_rng(42)
    inc_pre   = np.degrees(np.arccos(rng_c.uniform(-1, 1, size=len(df_synth))))
    lan_pre   = rng_c.uniform(0, 360, size=len(df_synth))
    pre_arr   = np.column_stack([per_pre, ecc_pre, inc_pre, lan_pre, omega_pre])
    labels    = [r"$P$ [yr]", r"$e$", r"$i$ [°]", r"$\Omega$ [°]", r"$\omega$ [°]"]
    truths    = [None, None, truth_inc, truth_lan, None]

    fig = corner.corner(pre_arr, labels=labels, color="tab:blue",
                         hist_bin_factor=1, plot_contours=True, plot_datapoints=False,
                         fill_contours=False, smooth=1.0, show_titles=False,
                         hist_kwargs={"density": True})

    # Compute pre-Gaia sep for improvement comparison
    seps_rv  = compute_sep_rv(df_synth, epochs, params["basis"],
                               params["m0"], params["m0_err"],
                               params["plx"], params["plx_err"],
                               params["n_planets"], pl)
    med_sep  = weighted_percentile(seps_rv, weights, 50)
    low_sep  = weighted_percentile(seps_rv, weights, 16)
    high_sep = weighted_percentile(seps_rv, weights, 84)
    pre_unc  = high_sep - low_sep

    for factor in factors:
        r   = results_by_factor[factor]
        adf = r['accepted_df']
        post_arr = np.column_stack([
            adf[f"per{pl}"].values / 365.25,
            adf[f"e{pl}"].values,
            adf["inc_deg"].values,
            adf["lan_deg"].values,
            (np.degrees(adf[f"w{pl}"].values) + 180) % 360,
        ])
        ranges = [(per_pre.min(), per_pre.max()), (ecc_pre.min(), ecc_pre.max()),
                  (0, 180), (0, 360), (0, 360)]
        corner.corner(post_arr, labels=labels, color=FACTOR_COLORS[factor],
                      hist_bin_factor=2, plot_contours=True, plot_datapoints=False,
                      fill_contours=True, fig=fig,
                      show_titles=(factor == factors[-1]),
                      truths=truths if factor == factors[-1] else None,
                      truth_color="black",
                      hist_kwargs={"density": True, "alpha": 0.7},
                      range=ranges)

        # Compute post Gaia separations for this factor
        seps_g = compute_sep_rv.__wrapped__(adf, epochs, params["basis"],
                                             params["m0"], params["m0_err"],
                                             params["plx"], params["plx_err"],
                                             params["n_planets"], pl) \
                 if False else \
                 _compute_sep_gaia_for_plots(adf, epochs, params, pl)

        wg    = np.exp(adf['lnprobability'].values - adf['lnprobability'].max())
        wg   /= wg.sum()
        low_g = weighted_percentile(seps_g, wg, 16)
        high_g= weighted_percentile(seps_g, wg, 84)
        med_g = weighted_percentile(seps_g, wg, 50)
        impr  = np.nanmedian(pre_unc / (high_g - low_g))
        results_by_factor[factor].update({'med_gaia': med_g, 'low_gaia': low_g,
                                           'high_gaia': high_g, 'improvement': impr})

    legend_text = "Acceptance rates:\n" + "\n".join(
        [f"  ×{f}: {results_by_factor[f]['acc_rate']*100:.1f}%" for f in factors])
    fig.text(0.65, 0.93, legend_text, fontsize=10,
             bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='gray', alpha=0.8))
    fig.suptitle(f"{obj}: pre-Gaia (blue) vs post-Gaia rejection sample", fontsize=13)
    plt.tight_layout()
    p = output_dirs['corners'] / f"{obj}_corner_all_factors.png"
    plt.savefig(p, dpi=200); plt.close(); print(f"  Saved in {p.name}")

    # Separation plot
    times = epochs.decimalyear
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_title(f"{obj}: Separation Evolution (inc = {truth_inc}°)")
    ax.plot(times, med_sep, 'o-', color='tab:blue', lw=2, label='RV-only')
    ax.fill_between(times, low_sep, high_sep, color='tab:blue', alpha=0.3)
    for factor in factors:
        r = results_by_factor[factor]
        if 'med_gaia' not in r:
            continue
        ax.plot(times, r['med_gaia'], 'o-', color=FACTOR_COLORS[factor], lw=2,
                label=f"×{factor} ({r['noise_mas']:.3f} mas): {r.get('improvement',0):.1f}×")
        ax.fill_between(times, r['low_gaia'], r['high_gaia'], color=FACTOR_COLORS[factor], alpha=0.25)
    ax.axhline(155, color='lightpink', lw=3, ls='--', label='IWA/OWA')
    ax.axhline(436, color='lightpink', lw=3, ls='--')
    ax.set_ylim(50, 1500); ax.set_ylabel("Separation [mas]"); ax.set_xlabel("Year")
    ax.legend(loc='best')
    plt.tight_layout()
    p = output_dirs['seps'] / f"{obj}_separation_all_factors.png"
    plt.savefig(p, dpi=150); plt.close(); print(f"  Saved in {p.name}")


def _compute_sep_gaia_for_plots(df_accept, epochs, params, pl_num):
    """compute separations from Gaia-accepted posterior."""
    myBasis   = Basis(params["basis"], params["n_planets"])
    df        = myBasis.to_synth(df_accept.copy())
    n         = len(df)
    tau_ref   = 58849
    m_st      = np.random.normal(params["m0"], params["m0_err"], size=n)
    parallax  = np.random.normal(params["plx"], params["plx_err"], size=n)
    per_day   = df[f'per{pl_num}'].values
    period_yr = per_day / 365.25
    ecc       = df[f'e{pl_num}'].values
    semiamp   = df[f'k{pl_num}'].values
    tp_mjd    = df[f'tp{pl_num}'].values - 2400000.5
    omega_pl  = df[f'w{pl_num}'].values + np.pi
    inc       = np.deg2rad(df['inc_deg'].values)
    lan       = np.deg2rad(df['lan_deg'].values)
    msini     = Msini(semiamp, per_day, m_st, ecc, Msini_units='Earth') * (u.M_earth / u.M_sun).to('')
    m_pl      = msini / np.sin(inc)
    mtot      = m_st + m_pl
    sma       = (period_yr**2 * mtot)**(1/3)
    tau       = tp_to_tau(tp_mjd, tau_ref, period_yr)
    raoff, deoff, _ = calc_orbit(
        epochs.mjd, sma, ecc, inc, omega_pl, lan, tau,
        parallax, mtot, tau_ref_epoch=tau_ref
    )
    return np.sqrt(raoff**2 + deoff**2)