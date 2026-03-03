import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
import matplotlib.pyplot as plt
import pickle
import sys
import scanninglaw,scanninglaw.times
from astroquery.gaia import Gaia
from astroquery.simbad import Simbad
import gaiascanlaw
def find_obs(ra,dec):
    c=scanninglaw.source.Source(ra,dec,unit='deg')
    sl=dr3_sl(c, return_times=True, return_angles=True)
    ts=np.squeeze(np.hstack(sl['times'])).astype('double')
    angs = np.squeeze(np.hstack(sl['angles'])).astype('double')
    els = np.argsort(ts)
    ts = ts[els]/365.25+2010
    angs = angs[els]*jnp.pi/180
    return (ts,angs)

def gaia_query(name):
    #result_table = Simbad.query_object(name)
    result_table = Gaia.query_object(name,radius='10 arcsecond')
    el = 0
    ra = result_table['ra'].tolist()[el]
    dec = result_table['dec'].tolist()[el]
    all_keys = ['ra','dec','parallax','pmra','pmdec']
    nKeys = len(all_keys)
    for ii in range(nKeys):
        all_keys.append(all_keys[ii]+'_error')
    all_keys.append('ruwe')
    all_keys.append('phot_g_mean_mag')
    all_keys.extend(['ra_dec_corr','ra_parallax_corr','ra_pmra_corr','ra_pmdec_corr','dec_parallax_corr','dec_pmra_corr','dec_pmdec_corr','parallax_pmra_corr','parallax_pmdec_corr','pmra_pmdec_corr'])
    params = {}
    for key in all_keys:
        params[key] = float(result_table[key][el])
    (t_obs,scan_angle) = find_obs(params['ra'],params['dec'])
    return (params,t_obs,scan_angle)

def find_gaia_obs_params(name):
    (row,t_obs,scan_angle) = gaia_query(name)
    gaia_params = [row['ra'],row['dec'],row['parallax'],row['pmra'],row['pmdec']]
    gaia_errs = [row['ra_error'],row['dec_error'],row['parallax_error'],row['pmra_error'],row['pmdec_error']]
    ruwe_obs = row['ruwe']
    g_mag = row['phot_g_mean_mag']
    return (gaia_params,gaia_errs,ruwe_obs,g_mag)
# Orbital mechanics
def true_anomaly(t_rel,n,e,M0):
    M = n * t_rel + M0
    x = jnp.cos(M)
    y = jnp.sin(M)
    M = jnp.arctan2(y,x)
    E = kepler_eq(M, e)
    return 2 * jnp.arctan2(jnp.sqrt(1 + e) * jnp.sin(E / 2), jnp.sqrt(1 - e) * jnp.cos(E / 2))

def kepler_eq(M, e, max_iter=20):
    def body_fn(E, _):
        f = E - e * jnp.sin(E) - M
        f_prime = 1 - e * jnp.cos(E)
        E_new = E - f / f_prime
        return E_new, None

    E0 = M + e * jnp.sin(M)
    E_final, _ = jax.lax.scan(body_fn, E0, xs=None, length=max_iter)
    return E_final

# Sky-projected orbital position (scaled to 1 AU)
def projected_orbit(f, P, e, inc, Omega, omega):
    r = (1 - e**2) / (1 + e * jnp.cos(f))  # semi-major axis scaled to 1 AU

    # Sky projection
    x = r * (jnp.sin(Omega) * jnp.cos(omega + f) + jnp.cos(Omega) * jnp.sin(omega + f) * jnp.cos(inc))
    y = r * (jnp.cos(Omega) * jnp.cos(omega + f) - jnp.sin(Omega) * jnp.sin(omega + f) * jnp.cos(inc))
    return x, y

# Astrometric wobble model
def astrometric_model(f, P, e, q, inc, Omega, omega, M_star, distance):
    x, y = projected_orbit(f, P, e, inc, Omega, omega)
    P_year = P/365.25
    #Semi-major axis of the star's orbit in AU
    a_star_m = ((M_star * P_year**2)**(1 / 3)) * q / (1 + q)  # in AU
    au_to_mas = 1000.0 / distance # AU to mas conversion
    scale = a_star_m * au_to_mas

    return x * scale, y * scale

def gaia_position(t):
    """3D position of Gaia, with Sun at [0,0,0], in celestial coordinates"""
    T0 = 3./365.25
    Omega = 0
    inc = 23.4*jnp.pi/180
    e = 0.0167
    omega = 103.33284959908069*jnp.pi/180
    P = 1
    a = 1.01
    n = 2 * jnp.pi / P
    M0 = -n*T0
    f = true_anomaly(t,n,e,M0)
    r = a * (1 - e**2) / (1 + e * jnp.cos(f))
    x = r * (jnp.cos(Omega) * jnp.cos(omega + f) - jnp.sin(Omega) * jnp.sin(omega + f) * jnp.cos(inc))
    y = r * (jnp.sin(Omega) * jnp.cos(omega + f) + jnp.cos(Omega) * jnp.sin(omega + f) * jnp.cos(inc))
    z = r * (jnp.sin(omega + f) * jnp.sin(inc))
    return [x,y,z]
    
def star_model(t_year, ra, dec, dra, ddec, distance, pmra, pmdec,epoch):
    parallax = 1000./distance
    [xG,yG,zG] = gaia_position(t_year)
    ra_off = dra+(xG*jnp.sin(jnp.deg2rad(ra))-yG*jnp.cos(jnp.deg2rad(ra)))*parallax+pmra*(t_year-epoch)
    dec_off = ddec+(xG*jnp.cos(jnp.deg2rad(ra))*jnp.sin(jnp.deg2rad(dec))+yG*jnp.sin(jnp.deg2rad(ra))*jnp.sin(jnp.deg2rad(dec))-zG*jnp.cos(jnp.deg2rad(dec)))*parallax+pmdec*(t_year-epoch)
    return ra_off, dec_off

def gaia_matrix_AL(t, scan_angle, ra, dec, epoch):
    [xG,yG,zG] = gaia_position(t)
    nVar = 5
    A = jnp.column_stack((jnp.sin(scan_angle),
                    jnp.cos(scan_angle),
                    (xG*jnp.sin(jnp.deg2rad(ra))-yG*jnp.cos(jnp.deg2rad(ra)))*jnp.sin(scan_angle)+(xG*jnp.cos(jnp.deg2rad(ra))*jnp.sin(jnp.deg2rad(dec))+yG*jnp.sin(jnp.deg2rad(ra))*jnp.sin(jnp.deg2rad(dec))-zG*jnp.cos(jnp.deg2rad(dec)))*jnp.cos(scan_angle),
                    (t-epoch)*jnp.sin(scan_angle),
                    (t-epoch)*jnp.cos(scan_angle)))
    return A  

def gaia_params_iter(x_obs, A, al_err, n_iter=5):
    """AGIS-like robust iterative WLS with constant design matrix A."""
    
    # initial weights = 1 / sigma^2
    w0 = jnp.ones(len(x_obs)) / (al_err**2)

    def step(carry, _):
        w = carry
        # Weighted normal matrix
        Aw = A * w[:, None]         # weight each row
        AtAw = A.T @ Aw
        AtWx = A.T @ (w * x_obs)

        # Solve for params
        params = jnp.linalg.solve(AtAw, AtWx)

        # Compute residuals
        R = x_obs - A @ params

        # Update weights (Huber-like, Gaia uses similar scheme)
        sigma = jnp.median(jnp.abs(R)) * 1.4826 + 1e-12
        w_new = 1.0 / (sigma**2 + (R**2))   # simple robustifier

        return w_new, params

    w_final, params_last = jax.lax.scan(step, w0, None, length=n_iter)
    return params_last[-1]
    
def gaia_params(x_obs,gaia_mat):
    C = jnp.linalg.inv(gaia_mat.T @ gaia_mat)
    params = C @ gaia_mat.T @ x_obs
    return params
        
def ruwe_calc(t, ra, dec, scan_angle, al_err, x_AL, epoch):
    A = gaia_matrix_AL(t,scan_angle,ra,dec,epoch)
    params = gaia_params(x_AL,A)
    R = x_AL - A @ params
    ruwe = jnp.sqrt(jnp.sum((R/al_err)**2)/(len(t)-5))
    return ruwe
# Radial velocity model
def rv_model(f, P, e, q, omega, M_star, inc):
    P_year = P/365.25
    a = ((M_star*P_year**2))**(1./3)
    # RV semi-amplitude
    K = (1.496e11/24/3600) * ((2 * jnp.pi * a) / P) * q * jnp.sin(inc) / jnp.sqrt(1 - e ** 2)
    return K * (jnp.cos(omega + f) + e * jnp.cos(omega))

def calc_hg_signal(
    P, e, q, inc, Omega, omega, T0,
    M_star, distance,
    gaia_epoch, hip_epoch,
    # observing windows (years)
    tH1=1989.85, tH2=1993.21,
    tG1=2014.56, tG2=2017.83,
):
    """
    Returns (dpmRA*, dpmDec) in mas/yr
    using window-averaged Hipparcos and Gaia PMs.
    """

    # --------------------------------------------------
    # Mean motion and phase reference
    # --------------------------------------------------
    JD0 = 2457388.5  # Gaia DR3 reference epoch (2016.0)
    n = 2 * jnp.pi / P
    M0 = n * (JD0 - T0)
    # --------------------------------------------------
    # Helper: sky position at epoch (years)
    # --------------------------------------------------
    def sky_pos(t_year):
        t_days = (t_year - 2016.0) * 365.25
        f = true_anomaly(t_days, n, e, M0)
        x, y = astrometric_model(
            f, P, e, q, inc, Omega, omega, M_star, distance
        )
        return x, y  
    # --------------------------------------------------
    # Hipparcos window-averaged PM
    # --------------------------------------------------
    xH1, yH1 = sky_pos(tH1)
    xH2, yH2 = sky_pos(tH2)

    pmra_H  = (xH2 - xH1) / (tH2 - tH1)
    pmdec_H = (yH2 - yH1) / (tH2 - tH1)

    # --------------------------------------------------
    # Gaia window-averaged PM
    # --------------------------------------------------
    xG1, yG1 = sky_pos(tG1)
    xG2, yG2 = sky_pos(tG2)

    pmra_G  = (xG2 - xG1) / (tG2 - tG1)
    pmdec_G = (yG2 - yG1) / (tG2 - tG1)

    # --------------------------------------------------
    # HG long-baseline PM (mid-epochs)
    # --------------------------------------------------
    tH_bar = hip_epoch#0.5 * (tH1 + tH2)
    tG_bar = gaia_epoch#0.5 * (tG1 + tG2)

    xH_bar, yH_bar = sky_pos(tH_bar)
    xG_bar, yG_bar = sky_pos(tG_bar)

    pmra_HG  = (xG_bar - xH_bar) / (tG_bar - tH_bar)
    pmdec_HG = (yG_bar - yH_bar) / (tG_bar - tH_bar)

    # --------------------------------------------------
    # Proper-motion anomaly (Piccinini 2026)
    # --------------------------------------------------
    delta_pmra  = pmra_G  - pmra_HG
    delta_pmdec = pmdec_G - pmdec_HG
    return delta_pmra, delta_pmdec
  
def model_all(rv_obs, t_gaia, scan_gaia=None,xAL_obs=None,ruwe_obs=None,param_obs=None,hg_params=None,hg_dr4=None,M_star=1.0,epoch=2016.0,errs=None,al_err=0.2,t_dr4=None,scan_dr4=None):
    # --- Time conversions ---
    JD0 = 2457388.5
    if rv_obs is not None:
        t_rv = rv_obs[:,0]
        rv_data = rv_obs[:,1]
        rv_err = rv_obs[:,2]
    t_ref = 0#jnp.mean(t_rv-JD0)
    sec_per_day = 24.0 * 3600.0
    sec_per_year = 365.25 * sec_per_day

    t_gaia_day = (t_gaia - JD0)
    t_gaia_year = (t_gaia - JD0) / 365.25 + 2016.0
    epoch_day = (epoch - 2016.0) * 365.25

    # --- Gaia parameters ---
    ra_g, dec_g, plx_g, pmra_g, pmdec_g = param_obs

    # --- Hipparcos parameters (if available) ---
    if hg_params is not None:
        dpmra = hg_params['dpmra']
        dpmdec = hg_params['dpmdec']
        dpmra_err = hg_params['dpmra_error']
        dpmdec_err = hg_params['dpmdec_error']
        hip_ra_epoch = hg_params['epoch_ra_hip']
        hip_dec_epoch = hg_params['epoch_dec_hip']
        gaia_ra_epoch = hg_params['epoch_ra_gaia']
        gaia_dec_epoch = hg_params['epoch_dec_gaia']
    if hg_dr4 is not None:
        dpmra_dr4 = hg_dr4['dpmra']
        dpmdec_dr4 = hg_dr4['dpmdec']
        dpmra_err_dr4 = hg_dr4['dpmra_error']
        dpmdec_err_dr4 = hg_dr4['dpmdec_error']
        hip_ra_epoch_dr4 = hg_dr4['epoch_ra_hip']
        hip_dec_epoch_dr4 = hg_dr4['epoch_dec_hip']
        gaia_epoch = hg_dr4['epoch_gaia']
    # Sample logP and derive P
    logP = numpyro.sample("logP", dist.Uniform(jnp.log(100), jnp.log(20000)))  # days
    P = jnp.exp(logP)
    n = 2 * jnp.pi / P  # mean motion

    # Orbital parameters
    e = numpyro.sample("e", dist.Uniform(0.0, 0.9))
    logq = numpyro.sample("logq", dist.Uniform(jnp.log(1e-4), jnp.log(1e-1)))
    q = jnp.exp(logq)
    omega = numpyro.sample("omega", dist.Uniform(-9 * jnp.pi, 9 * jnp.pi))
    Omega_raw = numpyro.sample("Omega_raw", dist.Normal(0, 1))
    Omega = jnp.mod(Omega_raw, 2 * jnp.pi)
    #Omega = numpyro.sample("Omega", dist.Uniform(-9 * jnp.pi, 9 * jnp.pi))
    cos_i = numpyro.sample("cos_i", dist.Uniform(-1.0, 1.0))
    inc = jnp.arccos(cos_i)
    offset1 = numpyro.sample("offset1", dist.Uniform(-500,500))
    offset2 = numpyro.sample("offset2", dist.Uniform(-500,500))
    # Mean anomaly at global t_ref
    M0 = numpyro.sample("M0", dist.Uniform(-jnp.pi, jnp.pi))
    if rv_obs is not None:
        if np.min(t_rv)<2455500 and np.max(t_rv)>=2455500:
            els1 = np.where(t_rv<2455500)[0]
            els2 = np.where(t_rv>=2455500)[0]
            t_rv1 = t_rv[els1]
            t_rv2 = t_rv[els2]
            f1 = true_anomaly(t_rv1-JD0-t_ref,n,e,M0)
            f2 = true_anomaly(t_rv2-JD0-t_ref,n,e,M0)
        else:
            f = true_anomaly(t_rv-JD0-t_ref,n,e,M0)
    T0 = t_ref - M0 / n
    
    dra = numpyro.sample("dra", dist.Uniform(-10, 10))
    ddec = numpyro.sample("ddec", dist.Uniform(-10, 10))
    parallax = numpyro.sample("parallax", dist.Uniform(0.8 * plx_g, 1.2 * plx_g))
    distance = 1000.0 / parallax
    pmra = numpyro.sample("pmra", dist.Uniform(pmra_g - 10, pmra_g + 10))
    pmdec = numpyro.sample("pmdec", dist.Uniform(pmdec_g - 10, pmdec_g + 10))

    # --- Noise scales ---
    sigma_ast = numpyro.sample("sigma_ast", dist.HalfNormal(0.2))
    sigma_ruwe = 0.05
    f_gaia = true_anomaly(t_gaia_day-t_ref,n,e,M0)
    # --- Models ---
    # Astrometric orbit (in mas)
    x_orbit, y_orbit = astrometric_model(
        f_gaia, P, e, q, inc, Omega, omega, M_star, distance)
    if rv_obs is not None:
        # Noise scales
        sigma_rv = rv_err#2
        # Models
        if np.min(t_rv)<2455500 and np.max(t_rv)>=2455500:
            rv1 = rv_model(f1, P, e, q, omega, M_star, inc)+offset1
            rv2 = rv_model(f2, P, e, q, omega, M_star, inc)+offset2
        else:
            rv = rv_model(f, P, e, q, omega, M_star, inc)+offset1
     #Stellar linear motion and parallax
    x_star, y_star = star_model(t_gaia_year, ra_g, dec_g, dra, ddec, distance, pmra, pmdec, epoch)
    x = x_orbit + x_star
    y = y_orbit + y_star

    # Gaia along-scan coordinate
    x_AL = x * jnp.sin(scan_gaia) + y * jnp.cos(scan_gaia)
    if errs is not None:
        x_AL+=errs
    # RUWE residual
    ruwe = ruwe_calc(t_gaia_year, ra_g, dec_g, scan_gaia, al_err, x_AL, epoch)

    # Gaia linear astrometric fit
    A = gaia_matrix_AL(t_gaia_year, scan_gaia, ra_g, dec_g, epoch)
    params_fit = gaia_params(x_AL, A)
    #params_fit = gaia_params_iter(x_AL,A,al_err,n_iter=10)

    # --- Hipparcos-Gaia Delta mu constraint ---
    if hg_params is not None:
       # 1. Photocentre positions at Hipparcos epochs
        (delta_pmra_model,delta_pmdec_model) = calc_hg_signal(P, e, q, inc, Omega, omega, T0,M_star, distance, gaia_epoch=epoch, hip_epoch=1991.25, tG1=np.min(t_gaia_year),tG2=np.max(t_gaia_year))
        numpyro.sample(
            "delta_pmra",
            dist.Normal(delta_pmra_model, dpmra_err),
            obs=dpmra,
        )
        numpyro.sample(
            "delta_pmdec",
            dist.Normal(delta_pmdec_model, dpmdec_err),
            obs=dpmdec,
        )
        numpyro.deterministic("delta_pmra_model", delta_pmra_model)
        numpyro.deterministic("delta_pmdec_model", delta_pmdec_model)
    if hg_dr4 is not None:
       # 1. Photocentre positions at Hipparcos epochs
        (delta_pmra_model_dr4,delta_pmdec_model_dr4) = calc_hg_signal(P,e,q,inc,Omega,omega,T0+JD0,M_star,distance,gaia_epoch,gaia_epoch,hip_ra_epoch_dr4,hip_dec_epoch_dr4,t_dr4,scan_dr4,ra_g,dec_g,al_err,pmra,pmdec)
        numpyro.sample(
            "delta_pmra_dr4",
            dist.Normal(delta_pmra_model_dr4, dpmra_err_dr4),
            obs=dpmra_dr4,
        )
        numpyro.sample(
            "delta_pmdec_dr4",
            dist.Normal(delta_pmdec_model_dr4, dpmra_err_dr4),
            obs=dpmdec_dr4,
        )
        numpyro.deterministic("delta_pmra_model_dr4", delta_pmra_model_dr4)
        numpyro.deterministic("delta_pmdec_model_dr4", delta_pmdec_model_dr4)
    # --- Derived values ---
    numpyro.deterministic("RUWE", ruwe)
    numpyro.deterministic("parallax_model", parallax)
    numpyro.deterministic("T0", T0+JD0)
    numpyro.deterministic("Omega", Omega)
    if t_dr4 is not None:
        t_dr4_day = (t_dr4 - epoch)*365.25
        f_dr4 = true_anomaly(t_dr4_day-t_ref,n,e,M0)
        x_orbit_dr4, y_orbit_dr4 = astrometric_model(f_dr4, P, e, q, inc, Omega, omega, M_star, distance)
        x_star_dr4, y_star_dr4 = star_model(t_dr4, ra_g, dec_g, dra, ddec, distance, pmra, pmdec, 2017.5)
        x_dr4 = x_orbit_dr4 + x_star_dr4
        y_dr4 = y_orbit_dr4 + y_star_dr4
        x_AL_dr4 = x_dr4 * jnp.sin(scan_dr4) + y_dr4 * jnp.cos(scan_dr4)
        A = gaia_matrix_AL(t_dr4,scan_dr4,ra_g,dec_g,2017.5)
        params = gaia_params_iter(x_AL_dr4,A,al_err,n_iter=10)
        (x_model_dr4,y_model_dr4) = star_model(t_dr4, ra_g, dec_g, params[0],params[1],1000./params[2],params[3],params[4],2017.5)
        x_AL_model_dr4 = x_model_dr4*jnp.sin(scan_dr4)+y_model_dr4*jnp.cos(scan_dr4)
        numpyro.deterministic("x_diff_dr4", x_AL_dr4-x_AL_model_dr4)
        if xAL_obs is not None:
            numpyro.sample("xAL_diff", dist.Normal(x_AL_dr4-x_AL_model_dr4, al_err), obs=xAL_obs)

    # --- Likelihood terms ---
    # RUWE
    if ruwe_obs is not None:
        numpyro.sample("ruwe", dist.Normal(ruwe, sigma_ruwe), obs=ruwe_obs)

    # Gaia astrometric fit
    numpyro.sample("dra_true", dist.Normal(params_fit[0], 0.5), obs=0)
    numpyro.sample("ddec_true", dist.Normal(params_fit[1], 0.5), obs=0)
    numpyro.sample("parallax_true", dist.Normal(params_fit[2], 0.5), obs=plx_g)
    numpyro.sample("pmra_true", dist.Normal(params_fit[3], 0.5), obs=pmra_g)
    numpyro.sample("pmdec_true", dist.Normal(params_fit[4], 0.5), obs=pmdec_g)
    #print(dpmra,dpmdec)
    
    # Likelihoods
    if rv_obs is not None:
        if np.min(t_rv)<2455500 and np.max(t_rv)>=2455500:
            numpyro.sample("RV1", dist.Normal(rv1, sigma_rv[els1]), obs=rv_data[els1])
            numpyro.sample("RV2", dist.Normal(rv2, sigma_rv[els2]), obs=rv_data[els2])
        else:
            numpyro.sample("RV", dist.Normal(rv, sigma_rv), obs=rv_data)
    
    
def model_rv(t_rv, rv_obs, M_star=1.0):
    # --- Time conversions ---
    JD0 = 2457388.5
    t_ref = jnp.mean(t_rv-JD0)
    sec_per_day = 24.0 * 3600.0
    sec_per_year = 365.25 * sec_per_day
    # Sample logP and derive P
    logP = numpyro.sample("logP", dist.Uniform(jnp.log(100), jnp.log(10000)))  # days
    P = jnp.exp(logP)
    n = 2 * jnp.pi / P  # mean motion

    # Orbital parameters
    e = numpyro.sample("e", dist.Uniform(0.0, 0.9))
    logq = numpyro.sample("logq", dist.Uniform(jnp.log(1e-4), jnp.log(1e-1)))
    q = jnp.exp(logq)
    omega = numpyro.sample("omega", dist.Uniform(-2 * jnp.pi, 4 * jnp.pi))
    offset = numpyro.sample("offset", dist.Uniform(-50,50))
    # Mean anomaly at global t_ref
    M0 = numpyro.sample("M0", dist.Uniform(-jnp.pi, jnp.pi))
    f = true_anomaly(t_rv-JD0-t_ref,n,e,M0)
    T0 = t_ref - M0 / n
    # Noise scales
    sigma_rv = (np.max(rv_obs)-np.min(rv_obs))/20
    # Models
    rv = rv_model(f, P, e, q, omega, M_star, jnp.pi/2)+offset
    # Likelihoods
    numpyro.sample("RV", dist.Normal(rv, sigma_rv), obs=rv_obs)
    numpyro.deterministic("T0", T0+JD0)
    
    
# Inference
def run_full_inference(name, rv_obs, t_gaia, scan_gaia, ruwe, x_AL, params, p_init=1000, M_star=1.0, epoch=2016, plot_rv=False, hg_params=None,hg_dr4=None,errs=None,al_err=0.2,t_dr4=None,scan_dr4=None,fit_type=''):
    init_values = {"logP": jnp.log(p_init), "logq": jnp.log(2e-4), "M0": 0.01, "e": 0.01, "omega": 0, "Omega": 0,"offset":0}
    kernel = NUTS(model_all,init_strategy=init_to_value(values=init_values))
    mcmc = MCMC(kernel, num_warmup=1000, num_samples=10000)
    mcmc.run(jax.random.PRNGKey(1), rv_obs=rv_obs, t_gaia=t_gaia, scan_gaia=scan_gaia, xAL_obs=x_AL, ruwe_obs=ruwe, param_obs=params, M_star=M_star, epoch=epoch, hg_params=hg_params,hg_dr4=hg_dr4,errs=errs,al_err=al_err,t_dr4=t_dr4,scan_dr4=scan_dr4)

    samples = mcmc.get_samples()
    P_median = jnp.median(jnp.exp(samples["logP"]))
    q_median = jnp.median(jnp.exp(samples["logq"]))
    e_median = jnp.median(samples["e"])
    o_median = jnp.median(samples["omega"])
    O_median = jnp.median(samples["Omega"])
    i_median = jnp.median(jnp.arccos(samples["cos_i"]))
    print('Results for '+name+':'+fit_type)
    print(f"  M = {q_median*1000*M_star:.2f} MJ")
    print(f"  P     = {P_median:.2f} days")
    print(f"  e     = {e_median:.3f}")
    print(f"  omega     = {o_median*180/jnp.pi:.2f} deg")
    print(f"  Omega     = {O_median*180/jnp.pi:.2f} deg")
    print(f"  inclination     = {i_median*180/jnp.pi:.2f} deg")
    return mcmc