"""
Helpers for using a trained BOSS M-dwarf ScatterVAE.

The model works on *standardized, continuum-normalized* spectra:

    flux_std = (flux / continuum - mean) / fake_sig

where ``mean`` and ``fake_sig`` are two scalars saved with every model in
``norm_stats.json``. Decoding a latent vector returns ``flux_std``; undo the
standardization (and optionally multiply by the continuum) to get a spectrum.

Typical use
-----------
>>> from xp_vae.boss import load_boss_model, latents_to_spectra
>>> model, stats = load_boss_model('models/BOSS_SWEEP_arch_A_d16')
>>> norm_flux = latents_to_spectra(model, stats, z)          # flux / continuum
>>> flux      = latents_to_spectra(model, stats, z, continuum)  # flux units
"""

import json
import pathlib
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from xp_vae.model import ScatterVAE


def load_boss_model(model_direc: str, device: str = 'cpu') -> Tuple[ScatterVAE, Dict[str, float]]:
    """
    Load a trained model and its normalization constants.

    ``model_direc`` is a model folder such as ``models/BOSS_SWEEP_arch_A_d16``.
    It must hold ``norm_stats.json``; the weights (``config.json`` and
    ``weight.pt``) are read from ``best/`` if that folder exists (the
    early-stopping checkpoint), otherwise from ``model_direc`` itself.

    The model is returned in eval mode, which is required: it uses BatchNorm,
    so train mode would give batch-dependent (and for one spectrum, invalid)
    outputs.
    """
    model_direc = pathlib.Path(model_direc)
    weights_direc = model_direc / 'best' if (model_direc / 'best' / 'weight.pt').exists() else model_direc

    model = ScatterVAE.load(str(weights_direc), device=device).to(device)
    model.device_type = device
    model.eval()

    with open(model_direc / 'norm_stats.json') as f:
        stats = json.load(f)
    return model, {'mean': float(stats['mean']), 'fake_sig': float(stats['fake_sig'])}


def standardize(flux: np.ndarray,
                continuum: np.ndarray,
                stats: Dict[str, float],
                ivar: Optional[np.ndarray] = None):
    """
    Turn observed flux (and optionally ivar) into the model's input space.

    Non-finite pixels are set to 0 in flux (and in ivar, if given), matching
    the training pipeline. Returns ``flux_std`` or ``(flux_std, ivar_std)``.
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        flux_std = (flux / continuum - stats['mean']) / stats['fake_sig']
    bad = ~np.isfinite(flux_std)
    flux_std[bad] = 0.0
    if ivar is None:
        return flux_std.astype(np.float32)

    ivar_std = ivar * continuum ** 2 * stats['fake_sig'] ** 2
    bad |= ~np.isfinite(ivar_std)
    flux_std[bad] = 0.0
    ivar_std[bad] = 0.0
    return flux_std.astype(np.float32), ivar_std.astype(np.float32)


def encode(model: ScatterVAE,
           flux_std: np.ndarray,
           batch_size: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Encode standardized spectra. Returns ``(mu, log_var)``, each (N, latent_dim).

    ``mu`` is the latent vector of a spectrum (the ``z*`` columns of the
    released catalog); ``exp(0.5 * log_var)`` is its per-dimension uncertainty.
    """
    flux_std = np.atleast_2d(flux_std)
    mus, log_vars = [], []
    with torch.inference_mode():
        for start in range(0, len(flux_std), batch_size):
            x = torch.from_numpy(np.ascontiguousarray(flux_std[start:start + batch_size], dtype=np.float32))
            mu, log_var = model.encode(x.to(model.device_type))
            mus.append(mu.cpu().numpy())
            log_vars.append(torch.clamp(log_var, max=15.0).cpu().numpy())
    return np.concatenate(mus), np.concatenate(log_vars)


def decode(model: ScatterVAE,
           z: np.ndarray,
           batch_size: int = 10000) -> np.ndarray:
    """Decode latent vectors (N, latent_dim) into standardized spectra (N, n_pixels)."""
    z = np.atleast_2d(z)
    if z.shape[1] != model.latent_dim:
        raise ValueError(f'z has {z.shape[1]} dimensions but the model expects {model.latent_dim}')
    out = []
    with torch.inference_mode():
        for start in range(0, len(z), batch_size):
            zt = torch.from_numpy(np.ascontiguousarray(z[start:start + batch_size], dtype=np.float32))
            out.append(model.decode(zt.to(model.device_type)).cpu().numpy())
    return np.concatenate(out)


def latents_to_spectra(model: ScatterVAE,
                       stats: Dict[str, float],
                       z: np.ndarray,
                       continuum: Optional[np.ndarray] = None,
                       batch_size: int = 10000) -> np.ndarray:
    """
    Reconstruct spectra from latent vectors.

    Without ``continuum``: returns the continuum-normalized spectrum
    (flux / continuum). With ``continuum`` (same shape as the output, or one
    row per spectrum): returns flux in the units of the input data.
    """
    norm_flux = decode(model, z, batch_size=batch_size) * stats['fake_sig'] + stats['mean']
    if continuum is None:
        return norm_flux
    return norm_flux * continuum


def latents_from_table(table, prefix: str = 'z') -> np.ndarray:
    """
    Pull the latent vectors out of a released latents table (a pandas
    DataFrame with columns z0, z1, ...). Use ``prefix='lv'`` for log-variances.
    """
    cols = sorted((c for c in table.columns if c.startswith(prefix) and c[len(prefix):].isdigit()),
                  key=lambda c: int(c[len(prefix):]))
    return table[cols].to_numpy(dtype=np.float32)
