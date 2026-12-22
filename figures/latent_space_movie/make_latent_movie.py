#!/usr/bin/env python
"""
make_latent_movie.py — 2×2 panel movie over VAE training checkpoints.

Layout each frame:
  ┌──────────────────────┬──────────────────────┐
  │  Corner plot (μ)     │  Spectra recon.      │
  ├──────────────────────┼──────────────────────┤
  │  Loss metrics (2×4)  │  RMS χ distribution  │
  └──────────────────────┴──────────────────────┘

Usage
-----
    python make_latent_movie.py [options]

    --model_dir  PATH   model root (default: ../../models/BOSS_MODEL_d8)
    --output     PATH   output filename        (default: latent_movie.mp4)
    --n_sample   INT    spectra for inference  (default: 5000)
    --n_spec     INT    spectra shown top-right (default: 6)
    --fps        INT    frames per second      (default: 5)
    --seed       INT    RNG seed               (default: 42)
    --keep_frames       keep per-epoch PNGs after stitching
"""

import io
import sys
import json
import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import h5py
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from corner import corner as corner_plot

# ── repo root ────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent   # figures/latent_space_movie/
REPO_ROOT  = SCRIPT_DIR.parents[1]             # svae_BOSS_spectra/
sys.path.insert(0, str(REPO_ROOT))
from xp_vae.model import ScatterVAE

# ── BOSS data paths ──────────────────────────────────────────────────────────
BOSS_NORM_PATH = '/home/way/mdwarf_VAC/mdwarf-contin-standardization-1.0.0.h5'
GOOD_IDX_PATH  = '/home/way/mdwarf_VAC/N_SPEC_SELECT_VAC_chi2_mask.csv'

N_LOSS_SKIP = 20   # omit first N epochs from loss plots (extreme early values)


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model_dir', default='../../models/BOSS_MODEL_d8')
    p.add_argument('--output',    default='latent_movie.mp4')
    p.add_argument('--n_sample',  type=int, default=5000)
    p.add_argument('--n_spec',    type=int, default=6,
                   help='Spectra shown top-right (2 columns)')
    p.add_argument('--fps',       type=int, default=5)
    p.add_argument('--seed',      type=int, default=42)
    p.add_argument('--keep_frames', action='store_true')
    return p.parse_args()


# ── data loading ─────────────────────────────────────────────────────────────

def load_data(model_dir: Path, n_sample: int, seed: int):
    """
    Load and preprocess BOSS spectra.
    Returns flux_s, ivar_s (float32 normalized), wvl (Å), fake_sig, mean.
    """
    with open(model_dir / 'norm_stats.json') as f:
        ns = json.load(f)
    fake_sig, mean = ns['fake_sig'], ns['mean']

    good_indices = np.sort(np.loadtxt(GOOD_IDX_PATH, dtype=int))
    rng          = np.random.default_rng(seed)
    chosen_pos   = np.sort(rng.choice(len(good_indices), size=n_sample, replace=False))
    load_indices = good_indices[chosen_pos]

    with h5py.File(BOSS_NORM_PATH, 'r') as fh:
        flux      = fh['spectra']['flux'][load_indices]
        ivar      = fh['spectra']['ivar'][load_indices]
        continuum = fh['spectra']['continuum_mdwarf'][load_indices]
        wvl       = 10 ** np.array(fh['spectra']['loglam'])

    # keep spectra with at least one valid pixel in each array
    nan_mask = (
        np.sum(~np.isnan(flux),      axis=-1).astype(bool) &
        np.sum(~np.isnan(ivar),      axis=-1).astype(bool) &
        np.sum(~np.isnan(continuum), axis=-1).astype(bool)
    )
    flux, ivar, continuum = flux[nan_mask], ivar[nan_mask], continuum[nan_mask]
    n_pix = flux.shape[1]
    ok    = ~(np.sum(ivar == 0, axis=-1) > n_pix / 4)
    flux, ivar, continuum = flux[ok], ivar[ok], continuum[ok]

    flux_n = (flux / continuum - mean) / fake_sig
    ivar_n =  ivar * continuum ** 2 * fake_sig ** 2

    ivar_n[np.abs(flux_n) > 10] = 0.
    ivar_n[ivar_n < 1e-3]       = 0.
    pos        = ivar_n[ivar_n > 0]
    ivar_upper = np.percentile(pos, 99) if len(pos) > 0 else 1.0
    ivar_n     = np.clip(ivar_n, 0, ivar_upper)
    bad = ~np.isfinite(flux_n) | ~np.isfinite(ivar_n)
    flux_n[bad] = 0.
    ivar_n[bad] = 0.

    return flux_n.astype(np.float32), ivar_n.astype(np.float32), wvl, fake_sig, mean


def load_train_metrics(model_dir: Path) -> pd.DataFrame:
    """Read train_metrics.csv; synthesise an 'epoch' column from row index."""
    df = pd.read_csv(model_dir / 'train_metrics.csv')
    df.insert(0, 'epoch', range(1, len(df) + 1))
    return df


# ── inference ────────────────────────────────────────────────────────────────

def run_inference(model, flux_s, ivar_s, device, batch_size=1024):
    """Return mu (N, latent_dim) and xhat (N, n_pix)."""
    mu_parts, xhat_parts = [], []
    with torch.inference_mode():
        for start in range(0, len(flux_s), batch_size):
            x  = torch.from_numpy(flux_s[start:start + batch_size]).to(device)
            iv = torch.from_numpy(ivar_s[start:start + batch_size]).to(device)
            _, _, mu, _, xhat = model.forward(x, iv)
            mu_parts.append(mu.cpu().numpy())
            xhat_parts.append(xhat.cpu().numpy())
    return np.concatenate(mu_parts), np.concatenate(xhat_parts)


# ── frame composer ────────────────────────────────────────────────────────────

def make_frame(mu, xhat, flux_s, ivar_s, wvl, fake_sig, mean,
               spec_indices, train_df, epoch, rms_xlim,
               out_path: Path) -> None:

    n_spec  = len(spec_indices)
    n_cols_spec = 2
    n_rows_spec = int(np.ceil(n_spec / n_cols_spec))

    fig = plt.figure(figsize=(26, 20))
    fig.suptitle(f'BOSS_MODEL_d8  —  Epoch {epoch:,}',
                 fontsize=14, fontweight='bold', y=0.99)

    # master 2×2 grid — tight margins, small gaps
    outer = fig.add_gridspec(
        2, 2,
        left=0.04, right=0.98,
        top=0.96, bottom=0.04,
        wspace=0.18, hspace=0.28,
    )

    # ── top-left: corner plot as image ───────────────────────────
    n_dim  = mu.shape[1]
    labels = [f'z[{i}]' for i in range(n_dim)]
    fig_c  = corner_plot(
        mu, labels=labels,
        range=0.99 * np.ones(n_dim),
        plot_datapoints=False, plot_density=True,
        fill_contours=True, bins=40, color='steelblue',
        label_kwargs={'fontsize': 8},
    )
    buf = io.BytesIO()
    fig_c.savefig(buf, format='png', dpi=80, bbox_inches='tight',
                  facecolor='white')
    plt.close(fig_c)
    buf.seek(0)
    corner_img = plt.imread(buf)

    ax_c = fig.add_subplot(outer[0, 0])
    ax_c.imshow(corner_img, aspect='auto')
    ax_c.set_axis_off()
    ax_c.set_title('Latent space (μ)', fontsize=11, pad=4)

    # ── top-right: spectra reconstructions ───────────────────────
    gs_spec = outer[0, 1].subgridspec(
        n_rows_spec, n_cols_spec,
        hspace=0.55, wspace=0.30,
    )
    for k, i in enumerate(spec_indices):
        ax    = fig.add_subplot(gs_spec[k // n_cols_spec, k % n_cols_spec])
        orig  = flux_s[i] * fake_sig + mean
        recon = xhat[i]   * fake_sig + mean
        iv    = ivar_s[i] / fake_sig ** 2
        sig   = np.where(iv > 0, 1.0 / np.sqrt(np.maximum(iv, 1e-12)), np.nan)
        chi   = np.where(iv > 0, (orig - recon) * np.sqrt(iv), np.nan)
        rms   = np.sqrt(np.nanmean(chi ** 2))

        ax.fill_between(wvl, orig - sig, orig + sig,
                        color='steelblue', alpha=0.25, lw=0)
        ax.plot(wvl, orig,  lw=0.5, c='steelblue', alpha=0.9)
        ax.plot(wvl, recon, lw=0.7, c='tomato',    alpha=0.9)
        ax.set_ylim(0.2, 1.8)
        ax.set_title(f'#{i}  RMS χ={rms:.2f}', fontsize=7)
        ax.tick_params(labelsize=6)
        if k // n_cols_spec == n_rows_spec - 1:
            ax.set_xlabel('Wavelength (Å)', fontsize=7)

    # invisible title axes for section label
    ax_spec_title = fig.add_subplot(outer[0, 1])
    ax_spec_title.set_axis_off()
    ax_spec_title.set_title('Reconstructions  (blue=input, red=recon)',
                             fontsize=11, pad=4)

    # ── bottom-left: loss metrics 2×4 (notebook style) ───────────
    metric_cols = [c for c in train_df.columns if c != 'epoch']  # 8 cols
    n_met_cols  = 4
    n_met_rows  = int(np.ceil(len(metric_cols) / n_met_cols))
    gs_loss = outer[1, 0].subgridspec(
        n_met_rows, n_met_cols,
        hspace=0.60, wspace=0.40,
    )
    df_skip = train_df[train_df['epoch'] > N_LOSS_SKIP]

    for idx, col in enumerate(metric_cols):
        ax = fig.add_subplot(gs_loss[idx // n_met_cols, idx % n_met_cols])

        # full curve faded
        ax.plot(df_skip['epoch'], df_skip[col],
                lw=0.8, c='steelblue', alpha=0.25)

        # solid up to current epoch
        df_now = df_skip[df_skip['epoch'] <= epoch]
        if len(df_now) > 1:
            ax.plot(df_now['epoch'], df_now[col],
                    lw=1.2, c='steelblue')

        ax.axvline(epoch, c='k', lw=0.7, ls=':')
        ax.set_xlabel('Epoch', fontsize=7)
        ax.set_ylabel(col, fontsize=7)
        ax.tick_params(labelsize=6)

    ax_loss_title = fig.add_subplot(outer[1, 0])
    ax_loss_title.set_axis_off()
    ax_loss_title.set_title('Training metrics', fontsize=11, pad=4)

    # ── bottom-right: per-spectrum RMS χ histogram ────────────────
    residuals = flux_s - xhat
    chi_all   = np.where(ivar_s > 0,
                         residuals * np.sqrt(np.maximum(ivar_s, 0.)), np.nan)
    rms_all   = np.sqrt(np.nanmean(chi_all ** 2, axis=1))
    med        = np.median(rms_all)

    ax_rms = fig.add_subplot(outer[1, 1])
    ax_rms.hist(rms_all, bins=80, range=(0, rms_xlim),
                color='steelblue', edgecolor='k', linewidth=0.3, alpha=0.85)
    ax_rms.axvline(med, c='tomato', ls='--', lw=1.5,
                   label=f'Median = {med:.3f}')
    ax_rms.set_xlim(0, rms_xlim)
    ax_rms.set_xlabel('Per-spectrum RMS χ', fontsize=10)
    ax_rms.set_ylabel('Count',              fontsize=10)
    ax_rms.set_title('Reconstruction quality distribution', fontsize=11, pad=4)
    ax_rms.legend(fontsize=9)
    ax_rms.tick_params(labelsize=9)

    fig.savefig(out_path, dpi=100)
    plt.close(fig)


# ── movie ─────────────────────────────────────────────────────────────────────

def build_movie(frame_paths: list, output: Path, fps: int) -> None:
    list_file = output.parent / '_frame_list.txt'
    duration  = 1.0 / fps
    with open(list_file, 'w') as f:
        for p in frame_paths:
            f.write(f"file '{p}'\n")
            f.write(f"duration {duration}\n")
        f.write(f"file '{frame_paths[-1]}'\n")
    subprocess.run(
        ['ffmpeg', '-y',
         '-f', 'concat', '-safe', '0', '-i', str(list_file),
         '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
         '-vcodec', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
         str(output)],
        check=True,
    )
    list_file.unlink()


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    args      = parse_args()
    model_dir = Path(args.model_dir).resolve()
    output    = Path(args.output)
    if not output.is_absolute():
        output = SCRIPT_DIR / output

    checkpoints = sorted(
        (model_dir / 'checkpoints').glob('epoch_*'),
        key=lambda p: int(p.name.split('_')[1]),
    )
    if not checkpoints:
        raise FileNotFoundError(f'No checkpoints in {model_dir}/checkpoints')
    print(f'Found {len(checkpoints)} checkpoints: {[c.name for c in checkpoints]}')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')

    print(f'Loading {args.n_sample} spectra ...')
    flux_s, ivar_s, wvl, fake_sig, mean = load_data(
        model_dir, args.n_sample, args.seed
    )
    print(f'{flux_s.shape[0]} spectra ready')

    rng          = np.random.default_rng(args.seed + 99)
    spec_indices = rng.choice(len(flux_s), size=args.n_spec, replace=False)

    train_df = load_train_metrics(model_dir)
    print(f'Loaded {len(train_df)} epochs of training metrics')

    frame_dir = SCRIPT_DIR / 'frames'
    frame_dir.mkdir(exist_ok=True)

    rms_xlim    = None
    frame_paths = []

    for ckpt in checkpoints:
        epoch = int(ckpt.name.split('_')[1])
        print(f'Epoch {epoch:>6d} ...', end=' ', flush=True)

        model = ScatterVAE.load(str(ckpt), device=device)
        model.eval()
        mu, xhat = run_inference(model, flux_s, ivar_s, device)
        del model

        if rms_xlim is None:
            residuals = flux_s - xhat
            chi_all   = np.where(ivar_s > 0,
                                 residuals * np.sqrt(np.maximum(ivar_s, 0.)), np.nan)
            rms_all   = np.sqrt(np.nanmean(chi_all ** 2, axis=1))
            rms_xlim  = float(np.percentile(rms_all, 95) * 1.3)
            print(f'rms_xlim={rms_xlim:.2f}', end='  ')

        path = frame_dir / f'frame_{epoch:08d}.png'
        make_frame(mu, xhat, flux_s, ivar_s, wvl, fake_sig, mean,
                   spec_indices, train_df, epoch, rms_xlim, path)
        frame_paths.append(path)
        print(f'→ {path.name}')

    print(f'\nBuilding movie → {output}')
    build_movie(frame_paths, output, args.fps)
    print('Movie saved.')

    if not args.keep_frames:
        for p in frame_paths:
            p.unlink(missing_ok=True)
        print('Frames removed  (--keep_frames to retain them).')


if __name__ == '__main__':
    main()
