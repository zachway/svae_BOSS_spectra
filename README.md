# ScatterVAE for SDSS-V BOSS M-dwarf spectra

A variational auto-encoder (VAE) that compresses about 535,000 continuum-normalized
SDSS-V BOSS M-dwarf spectra (4648 pixels, 3567–10399 Å) into a short latent
vector, and reconstructs each spectrum from that vector. We release the trained
weights, a latent-variable catalog for every spectrum, and the code to reproduce
both.

**Start here: [TUTORIAL.md](TUTORIAL.md).** It covers installation, downloads,
turning latent variables back into spectra, encoding new spectra, and
reproducing the catalog and the training.

```python
from xp_vae.boss import load_boss_model, latents_to_spectra
model, stats = load_boss_model('models/BOSS_SWEEP_arch_A_d16')
norm_flux = latents_to_spectra(model, stats, z)   # z: (N, 16) → flux / continuum, (N, 4648)
```

| Download | Link |
|---|---|
| Trained weights | `<WEIGHTS_URL>` |
| Latent catalog | `<LATENTS_URL>` |
| Spectra and quality cut | `<DATA_URL>` |

### Repository layout

| Path | Contents |
|---|---|
| `xp_vae/model.py` | the `ScatterVAE` model and its training loop |
| `xp_vae/boss.py` | load a trained model; standardize, encode and decode spectra |
| `scripts/train_sweep.py`, `scripts/submit_sweep.sh` | train one model, or the 12-model sweep on SLURM |
| `scripts/export_latents.py` | encode all spectra and write the latent catalog |
| `scripts/summarize_sweep.py` | rank finished training runs |
| `notebooks/inspect_*BOSS*.ipynb` | reconstruction and latent-space checks |

This project builds on the scatter-VAE code of Laroche & Speagle (2024) for
Gaia XP spectra. Their original README follows.

---

## Original work: Closing the stellar labels gap: Stellar label independent evidence for [$`\alpha`$/M] information in Gaia BP/RP spectra
Code for Laroche &amp; Speagle 2024

### Abstract

Data-driven models for stellar spectra which depend on stellar labels suffer from label systematics which decrease model performance: the “stellar labels gap”. To close the stellar labels gap, we present a stellar label independent model for *Gaia* BP/RP (XP) spectra. We develop a novel implementation of a variational auto-encoder; a *scatter* VAE, which learns to generate an XP spectrum and accompanying intrinsic scatter without any reliance on stellar labels. We demonstrate that our model achieves better XP spectra reconstructions than stellar label dependent models. We find that our model learns stellar properties directly from the data itself. We then apply our model to giant stars from an APOGEE/XP cross-match to study the [$`\alpha`$/M] information in *Gaia* XP. We provide unambiguous evidence that the XP spectra contain meaningful [$`\alpha`$/M] information by demonstrating that our model learns the $`\alpha`$-bimodality *without relying on stellar label correlations*. We publicly release our trained model and codebase. Importantly, our stellar label independent model can be implemented for any/all XP spectra because our model performance scales with training object density, not training label density.

![model arch](https://github.com/AlexLaroche7/xp_vae/blob/main/figures/svae_arch.png)

### Reproducing figures
All of the data to reproduce our results can be found [here](https://zenodo.org/records/10951393). These files should be placed in the data folder.
