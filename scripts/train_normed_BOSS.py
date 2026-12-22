#print("Importing packages...", flush=True)
import os
import argparse
import torch
import torch.distributed as dist
import numpy as np
import h5py
import sys

parser = argparse.ArgumentParser()
parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint directory to resume from')
args = parser.parse_args()

def get_allocated_thread_count():
    cpus_on_node = os.environ.get('SLURM_CPUS_ON_NODE', '')
    if cpus_on_node:
        cpus_on_node = cpus_on_node.split('(')[0]
        if cpus_on_node.isdigit():
            return int(cpus_on_node)
    return os.cpu_count() or 1

thread_count = get_allocated_thread_count()
print('Configured CPU threads:', thread_count, flush=True)

rank = int(os.environ.get('SLURM_PROCID', 0))
world_size = int(os.environ.get('SLURM_NTASKS', 1))

if world_size > 1:
    dist.init_process_group(backend='gloo', init_method='env://', rank=rank, world_size=world_size)

print("Checking CUDA...", flush=True)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if rank == 0:
    print('Using %s' % device)
print('Torch threads before set:', torch.get_num_threads(), flush=True)

torch.set_num_threads(thread_count)
print('Torch threads after set:', torch.get_num_threads(), flush=True)

lr = 1e-4
lr_min = 1e-10
batch_size = 512 #1024
epochs = 10000
cos_anneal_t0 = 100
check_every_n_epochs = 100
num_data = int(1e7)

if rank == 0: print("Importing model...", flush=True)
sys.path.append('..')
from xp_vae.model import ScatterVAE
model = ScatterVAE(device=device).to(device)
model.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

if rank == 0: print("Opening spectra...", flush=True)
BOSS_NORM_PATH = '/home/way/mdwarf_VAC/mdwarf-contin-standardization-1.0.0.h5'
f = h5py.File(BOSS_NORM_PATH,'r')

if rank == 0: print("Loading good indices from wPCA chi2 mask...", flush=True)
GOOD_IDX_PATH = '/home/way/mdwarf_VAC/N_SPEC_SELECT_VAC_chi2_mask.csv'
good_indices = np.sort(np.loadtxt(GOOD_IDX_PATH, dtype=int))
if rank == 0: print(f'{len(good_indices)} good spectra selected', flush=True)

if rank == 0: print("Defining flux, ivar, continuum...", flush=True)
n_good = len(good_indices)
chunk = n_good // world_size
start = rank * chunk
end = start + chunk if rank < world_size - 1 else n_good
rank_good = good_indices[start:end]
flux = f['spectra']['flux'][rank_good]
ivar = f['spectra']['ivar'][rank_good]
continuum = f['spectra']['continuum_mdwarf'][rank_good]

if rank == 0: print("Removing nans...", flush=True)
nan_mask = (np.sum(~np.isnan(flux),axis=-1).astype('bool'))*(np.sum(~np.isnan(ivar),axis=-1).astype('bool'))*(np.sum(~np.isnan(continuum),axis=-1).astype('bool'))
flux = flux[nan_mask]
ivar = ivar[nan_mask]
continuum = continuum[nan_mask]

if rank == 0: print("Remove spectra with crazy ivar...", flush=True)
n_pixels = flux.shape[1]
z_ivar_mask = ~(np.sum((ivar==0), axis=-1)>n_pixels/4)
flux = flux[z_ivar_mask]
ivar = ivar[z_ivar_mask]
continuum = continuum[z_ivar_mask]
if rank == 0: print((~z_ivar_mask).sum())


flux_n = flux/continuum
ivar_n = ivar*continuum**2

stats = torch.tensor([np.nanquantile(flux_n,0.84) - np.nanquantile(flux_n,0.16), np.nanmean(flux_n)], dtype=torch.float64)
if world_size > 1:
    dist.broadcast(stats, src=0)
fake_sig, mean = stats[0].item(), stats[1].item()

flux_n = (flux_n - mean)/fake_sig
ivar_n = ivar_n * fake_sig**2

if rank == 0:
    print(fake_sig, mean)
    import json, pathlib
    stats_path = '../models/BOSS_MODEL_d8/norm_stats.json'
    pathlib.Path('../models/BOSS_MODEL_d8').mkdir(parents=True, exist_ok=True)
    with open(stats_path, 'w') as _f:
        json.dump({'fake_sig': fake_sig, 'mean': mean}, _f, indent=4)
    print(f'Saved norm stats to {stats_path}')

if rank == 0: print("Infinite error on outlier flux...", flush=True)
outlier_mask = (flux_n - np.mean(flux_n) > 10) | \
                (flux_n - np.mean(flux_n) < -10) # np.quantile(flux_n - np.mean(flux_n), 0.01))
#outlier_mask = (flux_n - np.mean(flux_n) > np.quantile(flux_n - np.mean(flux_n), 0.99)) | \
#                (flux_n - np.mean(flux_n) < np.quantile(flux_n - np.mean(flux_n), 0.01)) | \
#                (ivar_n - np.mean(ivar_n) > np.quantile(ivar_n - np.mean(ivar_n), 0.99)) | \
#                (ivar_n - np.mean(ivar_n) < np.quantile(ivar_n - np.mean(ivar_n), 0.01))
ivar_n[outlier_mask] = 0.
if rank == 0: print(outlier_mask.sum())

if rank == 0: print("Setting low ivar to zero...", flush=True)
low_mask = (ivar_n<10**-3)
ivar_n[low_mask] = 0.

ivar_upper = np.percentile(ivar_n[ivar_n > 0], 99)
ivar_n = np.clip(ivar_n, 0, ivar_upper)
if rank == 0: print(f'ivar_n clipped at 99th percentile: {ivar_upper:.4f}')

if rank == 0: print("Zeroing non-finite pixels...", flush=True)
bad_pixel_mask = ~np.isfinite(flux_n) | ~np.isfinite(ivar_n)
ivar_n[bad_pixel_mask] = 0.
flux_n[bad_pixel_mask] = 0.
if rank == 0: print(bad_pixel_mask.sum(), "bad pixels zeroed")

print(f'Rank {rank}: {flux_n.shape[0]} spectra', flush=True)
if world_size > 1:
    dist.barrier()

resume_from_checkpoint = args.resume

if rank == 0: print("Starting scheduler...", flush=True)
lr_scheduler = lambda optimizer, last_epoch=-1: torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer,
                                                                                      T_0=cos_anneal_t0,
                                                                                      T_mult=1,
                                                                                      eta_min=lr_min,
                                                                                      last_epoch=last_epoch,
                                                                                    )

if rank == 0: print("Fitting model...", flush=True)
model.fit(flux_n, ivar_n, #continuum,
          epochs=epochs,
          lr_scheduler=lr_scheduler,
          batch_size=batch_size,
          val_batchsize_factor=1,
          checkpoint_every_n_epochs=check_every_n_epochs,
          output_direc='../models/BOSS_MODEL_d8',
          terminate_on_nan=True,
          rank=rank,
          world_size=world_size,
          resume_from_checkpoint=resume_from_checkpoint)

if rank == 0:
    model.save('../models/BOSS_MODEL_d8')

if world_size > 1:
    dist.destroy_process_group()
