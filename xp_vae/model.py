import os
import json
import tqdm
import torch
import pathlib
import numpy as np
from torch import nn
from datetime import timedelta
from numpy.typing import NDArray
from typing import List, Dict, Any
from sklearn.model_selection import train_test_split

from xp_vae.utils import DataGenerator

class ScatterVAE(nn.Module):
    """
    A variational auto-encoder which generates both reconstructions and intrinsic scatter estimates for Gaia XP spectra
    """

    def __init__(self,
                 input_dim: int = 4648,
                 latent_dim: int = 8,
                 intermediate_layers: List = [1024, 128, 32],
                 device: str = 'cpu',
                 mixed_precision: bool = False
        ):
        super(ScatterVAE, self).__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.intermediate_layers = intermediate_layers
        self.device_type = device
        self.mixed_precision = mixed_precision

        ### MODEL ARCHITECTURE ###

        # encoder
        encoder_layers = []
        curr_input_dim = self.input_dim

        for output_dim in self.intermediate_layers:
            encoder_layers.append(
                nn.Sequential(
                    nn.Linear(curr_input_dim, output_dim),
                    nn.BatchNorm1d(output_dim),
                    nn.GELU()
                )
            )
            curr_input_dim = output_dim

        self.encoder = nn.Sequential(*encoder_layers)
        self.mu = nn.Linear(self.intermediate_layers[-1], self.latent_dim)
        self.log_var = nn.Linear(self.intermediate_layers[-1], self.latent_dim)
    
        # decoder
        decoder_layers = []
        decoder_in = nn.Linear(self.latent_dim, self.intermediate_layers[-1])
        flip_layers = self.intermediate_layers[::-1]

        for i in range(len(flip_layers)-1):
            decoder_layers.append(
                nn.Sequential(
                    nn.Linear(flip_layers[i], flip_layers[i+1]),
                    nn.BatchNorm1d(flip_layers[i+1]),
                    nn.GELU()
                )
            )
        decode_out = nn.Sequential(
                nn.Linear(flip_layers[-1], self.input_dim)
        )
        self.decoder = nn.Sequential(*([decoder_in]+decoder_layers+[decode_out]))
        
        # scatter
        #scatter_layers = []
        #scatter_in = nn.Linear(self.latent_dim, self.intermediate_layers[-1])

        #for i in range(len(flip_layers)-1):
        #    scatter_layers.append(
        #        nn.Sequential(
        #            nn.Linear(flip_layers[i], flip_layers[i+1]),
        #            nn.BatchNorm1d(flip_layers[i+1]),
        #            nn.GELU()
        #        )
        #    )

        #scatter_out = nn.Sequential(
        #    nn.Linear(flip_layers[-1], self.input_dim),
        #    nn.Sigmoid()
        #)
        #self.scatter = nn.Sequential(*([scatter_in]+scatter_layers+[scatter_out]))

    ### ANCILLARY FUNCTIONS ###

    def encode(self, input):
        encoding = self.encoder(input)
        return self.mu(encoding), self.log_var(encoding)
    
    def decode(self, latent):
        return self.decoder(latent)
    
    #def intrinsic_scatter(self, latent):
    #    return self.scatter(latent)
    
    def reparam(self, mu, log_var):
        sig = torch.exp(0.5*log_var)
        eps = torch.randn_like(sig)
        return eps*sig+mu

    def forward(self, x, x_ivar):
        mu, log_var = self.encode(x)
        log_var = torch.clamp(log_var, max = 15.0)
        latent = self.reparam(mu, log_var)
        xhat = self.decode(latent)
        #shat = self.intrinsic_scatter(latent)
        return x, x_ivar, mu, log_var, xhat#, shat

    ### LOSS FUNCTIONS ###

    def get_loss(self, *forward):
        x, x_ivar, mu, log_var, xhat = forward #, shat = forward
        wmse = self.get_weighted_mse_loss(x, x_ivar, xhat) #, shat)
        kld = self.get_kld(mu, log_var)
        loss = wmse+kld
        return loss, wmse, kld

    def get_weighted_mse_loss(self, x, x_ivar, xhat): #, shat):
        #weight = 1/x_ivar + shat**2.
        weight = 1/x_ivar        

        #sv1 = 0.5*(x-xhat)**2.*x_ivar + 0.5*torch.log(1/x_ivar)
        #sv2 = 0.5*(x-xhat)**2./shat**2 + 0.5*torch.log(shat**2)
        #sv1[~torch.isfinite(sv1)] = 0.
        #sv2[~torch.isfinite(sv2)] = 0.
        #print(torch.mean(torch.sum(sv1, dim=1), dim=0), torch.mean(torch.sum(sv2, dim=1), dim=0))
        sum_vectors = 0.5*(x-xhat)**2./weight + 0.5*torch.log(weight) 
        sum_vectors[~torch.isfinite(sum_vectors)] = 0.
        return torch.mean(torch.sum(sum_vectors, dim=1), dim=0)
    
    def get_kld(self, mu, log_var):
        sum_vectors = 1 + log_var - mu**2 - log_var.exp()
        #sum_vectors[~torch.isfinite(sum_vectors)] = 0.
        return torch.mean(-0.5*torch.sum(sum_vectors, dim=1), dim=0)
    
    ### TRAINING FUNCTION ###

    def fit(self,
            flux_n: NDArray,
            ivar_n: NDArray,
            #continuum: NDArray,
            batch_size: int = 512,
            val_batchsize_factor: int = 5,
            epochs: int = 64,
            validation_split: float = 0.1,
            lr_scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.ReduceLROnPlateau,
            checkpoint_every_n_epochs: int = 0, # no checkpoints if 0
            terminate_on_nan: bool = True,
            early_stopping_patience: int = 0, # 0 = disabled
            output_direc: str = '/home/way/auto_encoder/xp_vae',
            rank: int = 0,
            world_size: int = 1,
            resume_from_checkpoint: str = None,
        ) -> None:
        import torch.distributed as dist

        is_distributed = world_size > 1
        is_main = rank == 0

        if is_distributed:
            ddp_model = torch.nn.parallel.DistributedDataParallel(self, broadcast_buffers=False)
        else:
            ddp_model = self

        grad_scaler = torch.amp.GradScaler(self.device_type)
        self.epochs = epochs
        self.output_direc = output_direc

        start_epoch = 0
        if resume_from_checkpoint is not None:
            checkpoint = torch.load(f'{resume_from_checkpoint}/weight.pt', map_location=self.device_type, weights_only=True)
            self.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint.get('epoch', 0)
            if is_main:
                print(f'Resuming from epoch {start_epoch}', flush=True)

        if is_main:
            pathlib.Path(f'%s/checkpoints' % self.output_direc).mkdir(parents=True,exist_ok=True)
            file_mode = 'a' if resume_from_checkpoint else 'w'
            train_log = open(f'%s/train.log' % self.output_direc, file_mode)
            train_metrics = open(f'%s/train_metrics.csv' % self.output_direc, file_mode)
            if not resume_from_checkpoint:
                train_log.write(f'Batch Size: %s\n' % batch_size)
                train_log.write("====================================\n")
                train_metrics.write('time,loss,mse_loss,kld_loss,val_loss,val_mse_loss,val_kld_loss,lr\n')
        
        flux_n_train, flux_n_val, ivar_n_train, ivar_n_val = train_test_split(flux_n, ivar_n, #continuum,
                                                                                                      test_size=validation_split, 
                                                                                                      random_state=12345) # for reproducibility of train/test split

        train_gen = DataGenerator(batch_size=batch_size,flux_n=flux_n_train,ivar_n=ivar_n_train) #,continuum=continuum_train)
        val_gen = DataGenerator(batch_size=batch_size*val_batchsize_factor,flux_n=flux_n_val,ivar_n=ivar_n_val) #, continuum=continuum_val)
        print("Training size", train_gen.ivar_n.shape)
        print("Validation size", val_gen.ivar_n.shape)
        scheduler = lr_scheduler(self.optimizer, last_epoch=start_epoch if start_epoch > 0 else -1)

        ### TRAINING ###
        t=0
        best_val_loss = float('inf')
        epochs_no_improve = 0
        with tqdm.tqdm(range(start_epoch, epochs), unit='epoch', disable=not is_main) as pbar:
            for epoch in pbar:
                self.epoch = epoch+1
                if is_main:
                    train_log.write(f'Epoch %s/%s:' % (self.epoch,self.epochs))

                self.train()
                running_loss,running_mse,running_kld=0.,0.,0.

                for batch_num, (flux_n,ivar_n) in enumerate(train_gen):
                    self.optimizer.zero_grad()
                    with torch.autocast(device_type=self.device_type,enabled=self.mixed_precision):
                        forward = ddp_model(torch.from_numpy(flux_n.astype(np.float32)).to(self.device_type),torch.from_numpy(ivar_n.astype(np.float32)).to(self.device_type))
                        loss,mse,kld = self.get_loss(*forward)

                        grad_scaler.scale(loss).backward()
                        grad_scaler.step(self.optimizer)
                        grad_scaler.update()

                        running_loss += loss.item()
                        running_mse += mse.item()
                        running_kld += kld.item()

                last_loss = running_loss/(batch_num+1)
                last_mse = running_mse/(batch_num+1)
                last_kld = running_kld/(batch_num+1)
                train_gen.epoch_end()

                # epoch validation
                self.eval()
                running_val_loss,running_val_mse,running_val_kld=0.,0.,0.
                n_val_batches = 0
                with torch.inference_mode():
                    for val_batch_num, (flux_n,ivar_n) in enumerate(val_gen):
                        forward = self.forward(torch.from_numpy(flux_n.astype(np.float32)).to(self.device_type),torch.from_numpy(ivar_n.astype(np.float32)).to(self.device_type))
                        vloss,vmse,vkld = self.get_loss(*forward)
                        running_val_loss += vloss.item()
                        running_val_mse += vmse.item()
                        running_val_kld += vkld.item()
                        n_val_batches = val_batch_num + 1

                avg_val_loss = running_val_loss / max(n_val_batches, 1)
                avg_val_mse = running_val_mse / max(n_val_batches, 1)
                avg_val_kld = running_val_kld / max(n_val_batches, 1)

                # average metrics across all ranks for logging
                if is_distributed:
                    metrics = torch.tensor([last_loss, last_mse, last_kld, avg_val_loss, avg_val_mse, avg_val_kld], dtype=torch.float64)
                    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
                    metrics /= world_size
                    last_loss, last_mse, last_kld, avg_val_loss, avg_val_mse, avg_val_kld = metrics.tolist()

                self.loss = last_loss
                self.mse = last_mse
                self.kld = last_kld
                self.val_loss = avg_val_loss
                self.val_mse = avg_val_mse
                self.val_kld = avg_val_kld
                self.learning_rate = self.optimizer.param_groups[-1]['lr']
                val_gen.epoch_end()

                # end of epoch
                scheduler.step()

                if is_main:
                    lr_fmt = np.format_float_scientific(self.learning_rate, precision=4, unique=False)
                    curr_t = pbar.format_dict['elapsed'] - t
                    t = pbar.format_dict['elapsed']

                    train_log.write(f' elapsed: %s s - rate: %.2f s - loss: %.4f - mse: %.4f - kld: %.4f - val_loss: %.4f - val_mse: %.4f - val_kld: %.4f - lr: %s\n'
                                    % (str(timedelta(seconds=t)), curr_t, last_loss, last_mse, last_kld, avg_val_loss, avg_val_mse, avg_val_kld, lr_fmt))
                    train_log.flush()

                    train_metrics.write(f'%s,%s,%s,%s,%s,%s,%s,%s\n' % (curr_t, last_loss, last_mse, last_kld, avg_val_loss, avg_val_mse, avg_val_kld, lr_fmt))
                    train_metrics.flush()

                if terminate_on_nan and np.isnan(last_loss):
                    print(f'Rank {rank}: NaN loss at epoch {self.epoch}, training terminated!')
                    raise ValueError('Nan loss, training terminated!')

                if is_main and checkpoint_every_n_epochs > 0:
                    if self.epoch % checkpoint_every_n_epochs == 0 or self.epoch == 1:
                        self.save(model_direc=f'%s/checkpoints/epoch_%s' % (self.output_direc,self.epoch))

                # early stopping — checked on all ranks using the averaged val_loss
                if early_stopping_patience > 0:
                    if avg_val_loss < best_val_loss:
                        best_val_loss = avg_val_loss
                        epochs_no_improve = 0
                        if is_main:
                            pathlib.Path(f'{self.output_direc}/best').mkdir(parents=True, exist_ok=True)
                            with open(f'{self.output_direc}/best/config.json', 'w') as _f:
                                json.dump(self.get_config(), _f, indent=4)
                            self.save_model(model_direc=f'{self.output_direc}/best', save_optimizer=False)
                    else:
                        epochs_no_improve += 1
                    if epochs_no_improve >= early_stopping_patience:
                        if is_main:
                            train_log.write(f'Early stopping at epoch {self.epoch} (best val_loss {best_val_loss:.4f})\n')
                            print(f'Early stopping at epoch {self.epoch} (best val_loss {best_val_loss:.4f})', flush=True)
                        break

        if is_main:
            train_log.close()
            train_metrics.close()

    ### SAVING MODEL ###

    def save(self, model_direc: str = 'model') -> None:
        pathlib.Path(model_direc).mkdir(parents=True,exist_ok=True)
        json_path = f'%s/config.json' % model_direc
        with open(json_path,'w') as f:
            json.dump(self.get_config(), f, indent=4)
        self.save_model(model_direc=model_direc)
    
    def get_config(self) -> Dict[str, Any]:

        nn_config = {'latent_dim': self.latent_dim,
                     'input_dim': self.input_dim,
                     'intermediate_layers': self.intermediate_layers,
                     'device': self.device_type,
                     'mixed_precision':self.mixed_precision}
        
        return {'nn_config': nn_config}
    
    def save_model(self, model_direc: str, save_optimizer: bool = True):
        state = {'model_state_dict': self.state_dict(), 'epoch': self.epoch}
        if save_optimizer:
            state['optimizer_state_dict'] = self.optimizer.state_dict()
            state['optimizer'] = self.optimizer.__class__.__name__
        torch.save(state, f'%s/weight.pt' % model_direc)

    @classmethod
    def load(cls, model_direc: str, device: str = 'cpu') -> 'ScatterVAE':
        with open(f'{model_direc}/config.json', 'r') as f:
            config = json.load(f)
        model = cls(**config['nn_config'])
        checkpoint = torch.load(f'{model_direc}/weight.pt', map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.epoch = checkpoint.get('epoch', 0)
        return model
