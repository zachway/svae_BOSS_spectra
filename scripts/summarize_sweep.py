"""
Print a ranked summary of all sweep experiments.

Usage (from scripts/ or models/ parent):
    python scripts/summarize_sweep.py
    python scripts/summarize_sweep.py --models_dir ../models
"""
import csv
import json
import argparse
import pathlib

parser = argparse.ArgumentParser()
parser.add_argument('--models_dir', type=str, default='../models')
args = parser.parse_args()

models_dir = pathlib.Path(args.models_dir)

rows = []
for metrics_file in sorted(models_dir.glob('*/train_metrics.csv')):
    model_name = metrics_file.parent.name
    config_file = metrics_file.parent / 'best' / 'config.json'

    # read config
    layers, latent_dim = 'unknown', 'unknown'
    if config_file.exists():
        with open(config_file) as f:
            cfg = json.load(f)['nn_config']
            layers = cfg.get('intermediate_layers', 'unknown')
            latent_dim = cfg.get('latent_dim', 'unknown')

    # read metrics
    data = []
    with open(metrics_file) as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append(row)

    if not data:
        continue

    n_epochs = len(data)
    val_losses = [float(r['val_loss']) for r in data]
    best_val = min(val_losses)
    best_epoch = val_losses.index(best_val) + 1
    final_val = val_losses[-1]

    # smoothed best (50-epoch window) for a more stable estimate
    window = 25
    smoothed_best = best_val
    smoothed_best_epoch = best_epoch
    for i in range(window, n_epochs - window):
        avg = sum(val_losses[i - window:i + window]) / (2 * window)
        if avg < smoothed_best:
            smoothed_best = avg
            smoothed_best_epoch = i + 1

    # check whether best/ checkpoint exists (early stopping triggered)
    best_ckpt = metrics_file.parent / 'best' / 'weight.pt'

    rows.append({
        'name': model_name,
        'latent_dim': latent_dim,
        'layers': layers,
        'epochs_run': n_epochs,
        'best_val_loss': best_val,
        'best_epoch': best_epoch,
        'smoothed_best_val': smoothed_best,
        'smoothed_best_epoch': smoothed_best_epoch,
        'final_val_loss': final_val,
        'best_ckpt': 'yes' if best_ckpt.exists() else 'no',
    })

rows.sort(key=lambda r: r['smoothed_best_val'])

# print table
col_w = 30
print(f"\n{'Model':<{col_w}}  {'d':>4}  {'layers':<20}  {'epochs':>6}  {'best_val':>10}  {'@epoch':>7}  {'smoothed_best':>13}  {'@epoch':>7}  {'best_ckpt':>9}")
print('-' * (col_w + 4 + 21 + 7 + 11 + 8 + 14 + 8 + 10))
for r in rows:
    layers_str = str(r['layers']) if isinstance(r['layers'], list) else r['layers']
    print(f"{r['name']:<{col_w}}  {str(r['latent_dim']):>4}  {layers_str:<20}  "
          f"{r['epochs_run']:>6}  {r['best_val_loss']:>10.2f}  {r['best_epoch']:>7}  "
          f"{r['smoothed_best_val']:>13.2f}  {r['smoothed_best_epoch']:>7}  "
          f"{r['best_ckpt']:>9}")

print(f"\nRanked by smoothed best val_loss (50-epoch window). Lower is better.")
print(f"'best_ckpt' = early stopping saved a best/ checkpoint.")
