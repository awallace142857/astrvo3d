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
from astroquery.vizier import Vizier
import gaiascanlaw
import inference
import astromet,os
from astropy.timeseries import LombScargle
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
	
def hipparcos_query(name):
    """Query Hipparcos astrometry for the target, handling both Hip1 and Hip2 formats."""
    # Try Hipparcos-2 first (I/311/hip2, re-reduction)
    catalogs = ["I/311/hip2", "I/239/hip_main"]  # fallback to original Hipparcos if needed
    for cat in catalogs:
        v = Vizier(columns=["*", "+_r"])
        v.ROW_LIMIT = 1
        try:
            result = v.query_object(name, catalog=cat)
        except Exception as e:
            print(f"Query failed for {cat}: {e}")
            continue
        if len(result) == 0:
            continue
        r = result[0][0]
        break
    else:
        raise ValueError(f"No Hipparcos data found for {name}")

    # Handle possible column name differences
    if "RA_ICRS" in r.colnames:
        ra = float(r["RA_ICRS"])
        dec = float(r["DE_ICRS"])
        ra_err = float(r["e_RA_ICRS"]) if "e_RA_ICRS" in r.colnames else 0.05
        dec_err = float(r["e_DE_ICRS"]) if "e_DE_ICRS" in r.colnames else 0.05
    elif "RAdeg" in r.colnames:
        ra = float(r["RAdeg"])
        dec = float(r["DEdeg"])
        ra_err = float(r["e_RAdeg"]) if "e_RAdeg" in r.colnames else 0.05
        dec_err = float(r["e_DEdeg"]) if "e_DEdeg" in r.colnames else 0.05
    elif "RArad" in r.colnames:
        ra = float(r["RArad"])
        dec = float(r["DErad"])
        ra_err = float(r["e_RArad"]) if "e_RArad" in r.colnames else 0.05
        dec_err = float(r["e_DErad"]) if "e_DErad" in r.colnames else 0.05
    else:
        raise KeyError("RA/Dec columns not found in Hipparcos table")

    # Extract key parameters (check they exist before accessing)
    def safe_get(key, default=np.nan):
        return float(r[key]) if key in r.colnames else default
    hip_params = {
        "ra": ra,
        "dec": dec,
        "parallax": safe_get("Plx"),
        "pmra": safe_get("pmRA"),
        "pmdec": safe_get("pmDE"),
        "Hpmag": safe_get("Hpmag"),
        "ra_error": ra_err,
        "dec_error": dec_err,
        "parallax_error": safe_get("e_Plx"),
        "pmra_error": safe_get("e_pmRA",default=0.1),
        "pmdec_error": safe_get("e_pmDE",default=0.1),
        "epoch": 1991.25  # Hipparcos reference epoch
    }
    print(f"Hipparcos data for {name} loaded from {cat}")
    return hip_params

all_data = pickle.load(open('all_data.pkl','rb'))
use_names = []
for name in all_data.keys():
	t_rv = all_data[name]['rv_obs'][:,0]
	rv_obs = all_data[name]['rv_obs'][:,1]
	frequency, power = LombScargle(t_rv, rv_obs).autopower(samples_per_peak=10)
	period = 1./frequency[np.argmax(power)]
	if period>100 and period<10000 and len(t_rv)>5:
		use_names.append(name)
counter = 0
el = use_names.index('HD145825')
name = 'HD70642'
hg = all_data[name]['hg_obs']
M_star = all_data[name]['mass']
rv_obs = all_data[name]['rv_obs']
t_rv = rv_obs[:,0]
rv_data = rv_obs[:,1]
frequency, power = LombScargle(t_rv, rv_data).autopower(samples_per_peak=10)
p_init = 1./frequency[np.argmax(power)]
ruwe = all_data[name]['ruwe']
params = [all_data[name]['ra'],all_data[name]['dec'],all_data[name]['parallax'],all_data[name]['pmra'],all_data[name]['pmdec']]
t_gaia = (all_data[name]['gaia_obs'][:,0]-2016)*365.25+2457388.5
scan_gaia = all_data[name]['gaia_obs'][:,1]
t_dr4,scan_dr4=gaiascanlaw.scanlaw(params[0],params[1],tstart=gaiascanlaw.tstart,tend=gaiascanlaw.tdr4)
try:
	al_err = float(astromet.sigma_ast(all_data[name]['phot_g_mean_mag']))
	if np.isnan(al_err):
		al_err = 0.4
except:
	al_err = 0.2
errs = np.random.normal(0,al_err,len(t_gaia))
mcmc = inference.run_full_inference(name, rv_obs=rv_obs, t_gaia=t_gaia, scan_gaia=scan_gaia, x_AL=None, ruwe=ruwe, params=params, p_init=p_init, M_star=M_star, plot_rv=True, hg_params=hg,hg_dr4=None,errs=errs,al_err=al_err,t_dr4=t_dr4,scan_dr4=scan_dr4)
mcmc.print_summary()
samples = mcmc.get_samples()
pickle.dump(samples,open('samples_'+name+'.pkl','wb'))