# Tutorial: BOSS M-dwarf ScatterVAE

This tutorial covers how to install the code, load the trained models, turn the
released latent variables back into spectra, encode new spectra, and reproduce
the latent catalog and the training runs.

> **Before release:** replace every `<...>` placeholder below with the real
> download link.

## 1. What the model does

The model is a variational auto-encoder (VAE) trained on about 535,000 SDSS-V
BOSS spectra of M dwarfs. It compresses each spectrum to a short latent vector,
**z**, and its decoder turns **z** back into a spectrum.

| | |
|---|---|
| Input | continuum-normalized BOSS spectrum, 4648 pixels, 3567–10399 Å (log-uniform grid) |
| Latent | `latent_dim` numbers per spectrum (16 for the fiducial model) |
| Output | the reconstructed continuum-normalized spectrum on the same 4648-pixel grid |

The model never sees the absolute flux level or the continuum shape. Instead it
works on a *standardized, continuum-normalized* flux:

```
flux_std = (flux / continuum - mean) / fake_sig
```

`mean` and `fake_sig` are two numbers stored with each model in
`norm_stats.json`. To get a spectrum back from **z**, decode it, undo the
standardization, and (if you want flux units) multiply by the continuum:

```
flux / continuum = decoder(z) * fake_sig + mean
flux             = (decoder(z) * fake_sig + mean) * continuum
```

The helper module `xp_vae/boss.py` does all of this for you.

A note on the name: the original Gaia XP model of Laroche & Speagle (2024) also
predicted an intrinsic-scatter spectrum. That branch is switched off for the
BOSS model, which only produces the reconstruction. The class is still called
`ScatterVAE`.

## 2. Install

```bash
git clone https://github.com/zachway1996/svae_BOSS_spectra.git
cd svae_BOSS_spectra

conda create -n svae_boss python=3.11
conda activate svae_boss
pip install -r requirements.txt
```

The code runs on CPU, and a GPU is used if available. Decoding or encoding
tens of thousands of spectra takes seconds to minutes on a laptop CPU. There is
no package to install: run Python from the repository root, or add the
repository root to `sys.path`, so that `import xp_vae` works.

## 3. Download the files

| File | Size | Needed for | Where |
|---|---|---|---|
| Model weights (fiducial `BOSS_SWEEP_arch_A_d16`) | ~40 MB | everything | `<WEIGHTS_URL>` |
| Model weights (all 12 sweep models) | ~560 MB | comparing models | `<WEIGHTS_URL>` |
| Latent catalog `BOSS_SWEEP_arch_A_d16_latents.csv` | ~240 MB | §4 | `<LATENTS_URL>` |
| Spectra `mdwarf-contin-standardization-1.0.0.h5` | ~30 GB | §5–§7, and §4 for flux units | `<DATA_URL>` |
| Quality cut `N_SPEC_SELECT_VAC_chi2_mask.csv` | ~4 MB | §6–§7 | `<DATA_URL>` |

Put the model folders in `models/` and the data files in `data/`:

```
svae_BOSS_spectra/
├── models/
│   └── BOSS_SWEEP_arch_A_d16/
│       ├── norm_stats.json        # mean and fake_sig used for this model
│       └── best/
│           ├── config.json        # architecture
│           └── weight.pt          # weights at the best validation loss
└── data/
    ├── mdwarf-contin-standardization-1.0.0.h5
    ├── N_SPEC_SELECT_VAC_chi2_mask.csv
    └── BOSS_SWEEP_arch_A_d16_latents.csv
```

Git ignores both folders, so downloaded files are never committed by accident.

## 4. Turn latent variables into spectra

The latent catalog has one row per *spectrum*. Many stars were observed more
than once, so a star (`sdss_id`, `gaia_dr3_source_id`) can have several rows,
each with its own latent vector.

| Column | Meaning |
|---|---|
| `spectrum_pk` | unique ID of the spectrum. Use this, or `spec_file`, to match rows to spectra |
| `h5_row` | row of this spectrum in `mdwarf-contin-standardization-1.0.0.h5` |
| `spec_file` | BOSS spec file the spectrum came from |
| `sdss_id`, `gaia_dr3_source_id`, `ra`, `dec`, `mjd`, `telescope` | star identifiers, position and observation |
| `z0` … `z15` | latent vector **z** (the encoder's mean, μ) |
| `lv0` … `lv15` | log-variance of each latent dimension. The uncertainty on `zi` is `exp(0.5 * lvi)` |

### Continuum-normalized spectra (needs only the weights and the catalog)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xp_vae.boss import load_boss_model, latents_from_table, latents_to_spectra

model, stats = load_boss_model('models/BOSS_SWEEP_arch_A_d16')

cat = pd.read_csv('data/BOSS_SWEEP_arch_A_d16_latents.csv')
z = latents_from_table(cat)                     # (N, 16), columns z0..z15 in order

norm_flux = latents_to_spectra(model, stats, z[:100])   # (100, 4648), flux / continuum
```

The wavelength grid comes from the spectra file. It is the same for every
spectrum:

```python
import h5py
with h5py.File('data/mdwarf-contin-standardization-1.0.0.h5', 'r') as f:
    wave = 10 ** f['spectra/loglam'][:]          # Å, 4648 values
```

If you only have the catalog, the grid is 4648 pixels, log-uniform from
3566.97 Å to 10399.20 Å:

```python
wave = np.logspace(np.log10(3566.9744620973356), np.log10(10399.20165829058), 4648)
```

(Check this against `loglam` if you need sub-pixel accuracy.)

```python
plt.plot(wave, norm_flux[0])
plt.xlabel('Wavelength (Å)')
plt.ylabel('Flux / continuum')
plt.show()
```

### Spectra in flux units

To get flux back, multiply by that spectrum's continuum from the spectra file.
The `h5_row` column gives the row to read. Do not match by `sdss_id`, because
it is not unique:

```python
sub = cat.iloc[:100]
rows = sub['h5_row'].to_numpy()
order = np.argsort(rows)                         # h5py needs increasing indices
with h5py.File('data/mdwarf-contin-standardization-1.0.0.h5', 'r') as f:
    continuum = np.empty((len(rows), 4648))
    continuum[order] = f['spectra/continuum_mdwarf'][rows[order]]
    flux_obs = np.empty_like(continuum)
    flux_obs[order] = f['spectra/flux'][rows[order]]
    assert (f['meta/spectrum_pk'][np.sort(rows)] == sub['spectrum_pk'].to_numpy()[order]).all()

flux = latents_to_spectra(model, stats, latents_from_table(sub), continuum)  # same units as flux_obs
```

Some pixels have a NaN continuum, so the reconstructed flux is also NaN there.
The continuum-normalized reconstruction is defined at every pixel.

### Make new spectra

The decoder accepts any **z**, so you can walk through latent space. For
example, vary one dimension while holding the others at a real star's values:

```python
z0 = z[0].copy()
grid = np.repeat(z0[None, :], 7, axis=0)
grid[:, 3] = np.linspace(-2, 2, 7)              # sweep latent dimension 3
spectra = latents_to_spectra(model, stats, grid)
```

Most of the training set lies within a few units of the origin, since the VAE
prior is a unit Gaussian. Decoding far outside the region the data occupy gives
spectra the model was never trained on.

## 5. Encode your own spectra

Spectra must be on the same 4648-pixel grid and continuum-normalized the same
way as the training data (the `continuum_mdwarf` continuum).

```python
from xp_vae.boss import load_boss_model, standardize, encode, latents_to_spectra

model, stats = load_boss_model('models/BOSS_SWEEP_arch_A_d16')

flux_std = standardize(flux, continuum, stats)  # NaN / inf pixels become 0
mu, log_var = encode(model, flux_std)           # mu is z; sigma_z = exp(0.5 * log_var)
recon = latents_to_spectra(model, stats, mu)    # flux / continuum
```

To check a reconstruction against the noise:

```python
ivar_norm = ivar * continuum**2                 # ivar of flux / continuum
chi = (flux / continuum - recon) * np.sqrt(ivar_norm)
rms_chi = np.sqrt(np.nanmean(np.where(ivar_norm > 0, chi, np.nan)**2, axis=1))
```

For the fiducial model, the median RMS χ over the released spectra is about
0.86.

## 6. Reproduce the latent catalog

```bash
cd scripts
python export_latents.py \
    --model_direc   ../models/BOSS_SWEEP_arch_A_d16 \
    --data_path     ../data/mdwarf-contin-standardization-1.0.0.h5 \
    --good_idx_path ../data/N_SPEC_SELECT_VAC_chi2_mask.csv \
    --output_direc  ../data
```

The script encodes the 535,303 spectra that pass the quality cut and writes
`<model name>_latents.csv`. It reads and encodes the spectra in chunks of
`--batch_size` (default 10,000), so memory use stays at a few GB. Encoding is deterministic: it uses μ, never a random
sample. Your output should match the released catalog to float32 precision
(we see differences of order 1e-5).

## 7. Reproduce the training

`scripts/train_sweep.py` trains one model. The preprocessing is:

1. Keep the rows listed in `N_SPEC_SELECT_VAC_chi2_mask.csv` (a χ² cut from a
   weighted PCA fit).
2. Drop spectra with NaNs, and spectra where more than 1/4 of pixels have
   `ivar == 0`.
3. Compute `flux / continuum` and `ivar * continuum**2`, then standardize them
   with `mean` and `fake_sig`. `fake_sig` is the 16–84 percentile range of all
   normalized pixels, and both values are saved to `norm_stats.json`.
4. Set `ivar = 0` (that is, ignore the pixel) for pixels more than 10 from the
   mean, pixels with `ivar < 1e-3`, and non-finite pixels. Clip `ivar` at its
   99th percentile.

The loss is the noise-weighted squared error plus the KL divergence. Training
uses AdamW (learning rate 1e-4) with a single cosine decay to 1e-8 over 2000
epochs, batch size 512, and a 90/10 train/validation split
(`random_state=12345`). Training stops early after 300 epochs without
improvement in validation loss, and the best checkpoint is written to `best/`.

Single machine:

```bash
cd scripts
python train_sweep.py --latent_dim 16 --layers 1024,256,64 \
    --output_direc ../models/my_arch_A_d16 \
    --data_path ../data/mdwarf-contin-standardization-1.0.0.h5 \
    --good_idx_path ../data/N_SPEC_SELECT_VAC_chi2_mask.csv
```

On a SLURM cluster, `submit_sweep.sh` runs all 12 configurations as an array
job. Each job runs on 5 nodes using PyTorch DistributedDataParallel on CPU
(the `gloo` backend). Edit the partition, the conda environment and the data
paths at the top of the script first. With several ranks, each rank holds its
own slice of the data and its own 90/10 split.

Retrained weights will not be bit-identical to the released ones, because
weight initialization and batch order are not seeded. The losses and the
quality of the reconstructions should match closely. To rank finished runs:

```bash
python summarize_sweep.py --models_dir ../models
```

### Sweep results

Best validation loss for each run (lower is better):

| Architecture (hidden layers) | d = 4 | d = 8 | d = 16 | d = 32 |
|---|---|---|---|---|
| A `[1024, 256, 64]` | −5032 | −5205 | **−5299** | −5311 |
| B `[2048, 512, 64]` | −5042 | −5203 | −5300 | −5315 |
| C `[512, 64]` | −4971 | −5168 | −5265 | −5277 |

Going from 4 to 16 latent dimensions improves the loss a lot. Going from 16 to
32 improves it much less, and a wider network helps only slightly. We use
**A, d = 16** as the fiducial model.

An earlier run, `BOSS_MODEL_d8` (`train_normed_BOSS.py`), used cosine annealing
with warm restarts every 100 epochs for 10,000 epochs. Its validation loss
diverged after about epoch 1900 while its training loss kept improving. This is
why the sweep uses a single cosine decay plus early stopping. That run is not
part of the release.

## 8. Common pitfalls

- **Call `model.eval()`.** The network uses BatchNorm. In train mode its output
  depends on the other spectra in the batch, and a single spectrum fails.
  `load_boss_model` puts the model in eval mode for you.
- **Use μ, not a sample.** `model.forward` draws a random **z** from the
  posterior, so its reconstructions are noisy. Decode μ (the catalog's `z*`
  columns, or `encode(...)[0]`) for a deterministic reconstruction.
- **Use the right `norm_stats.json`.** Each model folder has its own. Do not mix
  models and statistics.
- **Latent dimensions are not physical parameters.** Individual `zi` are not
  aligned with T<sub>eff</sub>, [M/H] or anything else by construction, and
  their order and sign are arbitrary between models. Compare latents only within
  one model.

## Credit

This code builds on the scatter-VAE of Laroche & Speagle (2024), originally
written for Gaia XP spectra: <https://github.com/AlexLaroche7/xp_vae>. Please
cite that work as well if you use this code.
