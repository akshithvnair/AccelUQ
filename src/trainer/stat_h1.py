"""
stat_h1.py -- StaticTrainer_VX_H1: the variable-coordinate static trainer, but
trained with the H1 (gradient-aware) loss instead of plain MSE.

It reuses ALL of StaticTrainer_VX (data loading, graph building, model, optimizer,
fit/resume, checkpointing). The only change is the loss: before the parent's
train_step / validate calls self.loss_fn(pred, y), we stash the batch coordinates
so the H1 loss can estimate spatial gradients on the point cloud.

This relies on full_field training (offline graphs, no point subsampling) so that
`coord_batch` lines up node-for-node with `pred`/`y` -- which is the ellipse
default. neural_field (random point subsampling) would misalign them, so it is
rejected.
"""

import torch

from .stat import StaticTrainer_VX, move_to_device
from .h1_loss import h1_loss


class StaticTrainer_VX_H1(StaticTrainer_VX):
    def __init__(self, args, h1_k=8, h1_grad_weight=1.0):
        super().__init__(args)
        self.h1_k = h1_k
        self.h1_grad_weight = h1_grad_weight
        self._h1_coords = None
        strat = getattr(self.dataset_config, "training_strategy", "full_field")
        if strat == "neural_field":
            raise ValueError(
                "H1 trainer needs full_field training so coordinates align with "
                "the prediction; got training_strategy='neural_field'.")
        # swap MSE (set by TrainerBase.__init__) for the H1 loss
        self.loss_fn = self._h1_loss_fn

    def _h1_loss_fn(self, pred, y):
        return h1_loss(pred, y, self._h1_coords,
                       k=self.h1_k, grad_weight=self.h1_grad_weight)

    def train_step(self, batch):
        # stash this batch's coords for the H1 loss, then reuse the parent logic
        self._h1_coords = batch[2].to(self.device)
        return super().train_step(batch)

    def validate(self, loader):
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for x_b, y_b, coord_b, eg, dg in loader:
                x_b, y_b, coord_b = x_b.to(self.device), y_b.to(self.device), coord_b.to(self.device)
                ltc = self.latent_tokens_coord.to(self.device)
                if eg[0] is not None:
                    eg = move_to_device(eg, self.device)
                    dg = move_to_device(dg, self.device)
                    pred = self.model(latent_tokens_coord=ltc, xcoord=coord_b,
                                      pndata=x_b, encoder_nbrs=eg, decoder_nbrs=dg)
                else:
                    pred = self.model(latent_tokens_coord=ltc, xcoord=coord_b,
                                      pndata=x_b, encoder_nbrs=None, decoder_nbrs=None)
                self._h1_coords = coord_b
                total_loss += self._h1_loss_fn(pred, y_b).item()
        return total_loss / len(loader)
