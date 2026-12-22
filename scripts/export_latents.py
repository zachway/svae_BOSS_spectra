"""
Encode good BOSS M-dwarf spectra and export latent representations to CSV.

One row per spectrum (a star observed several times has several rows).
Columns:
    h5_row             row of the spectrum in the spectra HDF5 file
    spectrum_pk        unique spectrum identifier (use this to match spectra)
    spec_file          BOSS spec file name (also unique per spectrum)
    sdss_id, gaia_dr3_source_id, ra, dec, mjd, telescope
    z0..zN             latent vector (encoder mean, mu)
    lv0..lvN           log-variance of each latent dimension
Saved to: <output_direc>/<model_name>_latents.csv

Spectra are read and encoded in chunks, so memory use stays low.

Usage:
    python export_latents.py --model_direc ../models/BOSS_SWEEP_arch_A_d16
    python export_latents.py --model_direc ../models/BOSS_SWEEP_arch_A_d16 --output_direc /path/to/output
"""

import argparse
import pathlib
import sys

import h5py
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('--model_direc', type=str, required=True,
                    help='Path to model directory (uses best/ checkpoint if present)')
parser.add_argument('--output_direc', type=str, default='/home/way/mdwarf_VAC',
                    help='Directory to write the output CSV')
parser.add_argument('--batch_size', type=int, default=10000,
                    help='Number of spectra to read and encode at once')
parser.add_argument('--data_path', type=str,
                    default='/home/way/mdwarf_VAC/mdwarf-contin-standardization-1.0.0.h5',
                    help='BOSS M-dwarf spectra HDF5 file')
parser.add_argument('--good_idx_path', type=str,
                    default='/home/way/mdwarf_VAC/N_SPEC_SELECT_VAC_chi2_mask.csv',
                    help='Row indices of spectra that pass the wPCA chi2 cut')
args = parser.parse_args()

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
from xp_vae.boss import load_boss_model, standardize, encode

# ── Load model and norm stats ─────────────────────────────────────────────────
model_direc = pathlib.Path(args.model_direc)
model, stats = load_boss_model(str(model_direc))
latent_dim = model.latent_dim
print(f'Loaded {model_direc.name} (epoch {model.epoch}), latent dim {latent_dim}', flush=True)

# ── Good indices ──────────────────────────────────────────────────────────────
good_indices = np.sort(np.loadtxt(args.good_idx_path, dtype=int))
n = len(good_indices)
print(f'{n} good spectra selected', flush=True)

# ── Read, preprocess (matches training) and encode in chunks ──────────────────
META_COLS = ['spectrum_pk', 'spec_file', 'sdss_id', 'gaia_dr3_source_id', 'ra', 'dec', 'mjd', 'telescope']
meta = {k: [] for k in META_COLS}
all_mu, all_lv = [], []

with h5py.File(args.data_path, 'r') as f:
    for start in range(0, n, args.batch_size):
        rows = good_indices[start:start + args.batch_size]
        flux = f['spectra']['flux'][rows]
        continuum = f['spectra']['continuum_mdwarf'][rows]
        mu, log_var = encode(model, standardize(flux, continuum, stats))
        all_mu.append(mu)
        all_lv.append(log_var)
        for k in META_COLS:
            meta[k].append(f['meta'][k][rows])
        print(f'  {start + len(rows)}/{n}', flush=True)

mu_arr = np.concatenate(all_mu)   # (N, latent_dim)
lv_arr = np.concatenate(all_lv)   # (N, latent_dim)

# ── Build and save CSV ────────────────────────────────────────────────────────
df = pd.DataFrame({'h5_row': good_indices})
for k in META_COLS:
    col = np.concatenate(meta[k])
    if col.dtype.kind in 'OS':
        col = np.array([v.decode() if isinstance(v, bytes) else v for v in col])
    df[k] = col
for i in range(latent_dim):
    df[f'z{i}'] = mu_arr[:, i]
for i in range(latent_dim):
    df[f'lv{i}'] = lv_arr[:, i]

out_path = pathlib.Path(args.output_direc) / f'{model_direc.name}_latents.csv'
df.to_csv(out_path, index=False)
print(f'Saved {len(df)} rows → {out_path}', flush=True)
