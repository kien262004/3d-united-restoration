# Copyright 2020 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from utils import img2mse


def _load_vgg16_features():
    try:
        weights = torchvision.models.VGG16_Weights.IMAGENET1K_V1
        return torchvision.models.vgg16(weights=weights).features
    except AttributeError:
        return torchvision.models.vgg16(pretrained=True).features


class VGGPerceptualLoss(nn.Module):
    def __init__(self, resize=True, patch_size=None):
        super().__init__()
        vgg_features = _load_vgg16_features()
        slices = [(0, 4), (4, 9), (9, 16), (16, 23)]
        blocks = [vgg_features[start:end].eval() for start, end in slices]
        for block in blocks:
            for param in block.parameters():
                param.requires_grad = False
        self.blocks = nn.ModuleList(blocks)
        self.resize = resize
        self.patch_size = patch_size
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _reshape_to_patch(self, tensor):
        if tensor.dim() == 4:
            return tensor
        num_pixels = tensor.shape[0]
        patch = self.patch_size if self.patch_size is not None else math.isqrt(num_pixels)
        if patch * patch != num_pixels:
            raise ValueError(
                f"VGGPerceptualLoss requires a square number of rays (e.g. N_rand=324), got {num_pixels}."
            )
        return tensor.reshape(1, patch, patch, -1).permute(0, 3, 1, 2)

    def forward(self, pred, target, feature_layers=(0, 1, 2, 3), style_layers=()):
        if self.mean.device != pred.device:
            self.to(pred.device)

        x = self._reshape_to_patch(pred)
        y = self._reshape_to_patch(target)
        if x.shape[1] != 3:
            x = x.repeat(1, 3, 1, 1)
            y = y.repeat(1, 3, 1, 1)

        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std
        if self.resize:
            x = F.interpolate(x, mode="bilinear", size=(224, 224), align_corners=False)
            y = F.interpolate(y, mode="bilinear", size=(224, 224), align_corners=False)

        loss = pred.new_tensor(0.0)
        for i, block in enumerate(self.blocks):
            x = block(x)
            y = block(y)
            if i in feature_layers:
                loss = loss + F.l1_loss(x, y)
            if i in style_layers:
                act_x = x.reshape(x.shape[0], x.shape[1], -1)
                act_y = y.reshape(y.shape[0], y.shape[1], -1)
                gram_x = act_x @ act_x.permute(0, 2, 1)
                gram_y = act_y @ act_y.permute(0, 2, 1)
                loss = loss + F.l1_loss(gram_x, gram_y)
        return loss


class DistillLoss(nn.Module):
    def __init__(self, weights=(0.1, 1.0, 0.5)):
        super().__init__()
        self.weights = weights

    def forward(self, preds, gts, eps=1e-8):
        total_loss = 0.0
        for weight, pred, gt in zip(self.weights, preds, gts):
            pred = pred.flatten(1)
            gt = gt.flatten(1)
            pred = pred / (pred.norm(dim=1, keepdim=True) + eps)
            gt = gt / (gt.norm(dim=1, keepdim=True) + eps).detach()
            loss = 1.0 - (pred * gt).sum(dim=1)
            total_loss = total_loss + weight * loss.mean()
        return total_loss


class SWDLoss(nn.Module):
    def __init__(self, num_projections=324, p=2):
        """Sliced Wasserstein Distance loss over ray color/feature distributions."""
        super().__init__()
        self.num_projections = num_projections
        self.p = p

    def forward(self, pred, real):
        if pred.dim() > 2:
            pred = pred.reshape(-1, pred.size(-1))
            real = real.reshape(-1, real.size(-1))

        channels = pred.size(1)
        projections = torch.randn(channels, self.num_projections, device=pred.device)
        projections = projections / torch.norm(projections, p=2, dim=0, keepdim=True)

        proj_pred = torch.matmul(pred, projections)
        proj_real = torch.matmul(real, projections)

        sorted_pred, _ = torch.sort(proj_pred, dim=0)
        sorted_real, _ = torch.sort(proj_real, dim=0)

        if self.p == 2:
            return torch.mean((sorted_pred - sorted_real) ** 2)
        return torch.mean(torch.abs(sorted_pred - sorted_real))


class Criterion(nn.Module):
    def __init__(self, vgg_loss_weight=0.01):
        super().__init__()
        self.vgg_loss_weight = vgg_loss_weight
        self.vgg_loss = VGGPerceptualLoss(resize=True) if vgg_loss_weight > 0 else None

    def forward(
        self,
        outputs,
        ray_batch,
        reg_out=None,
        true_reg=None,
        scalars_to_log=None,
        embed_id1=None,
    ):
        if scalars_to_log is None:
            scalars_to_log = {}

        pred_rgb = outputs["rgb"]
        pred_mask = outputs["mask"].float() if "mask" in outputs else None
        gt_rgb = ray_batch["rgb"]

        mse_loss = img2mse(pred_rgb, gt_rgb, pred_mask)
        scalars_to_log["mseloss"] = mse_loss.item()

        total_loss = mse_loss
        if self.vgg_loss is not None and self.vgg_loss_weight > 0:
            vgg_loss = self.vgg_loss(pred_rgb, gt_rgb)
            scalars_to_log["vggloss"] = vgg_loss.item()
            total_loss = total_loss + self.vgg_loss_weight * vgg_loss

        return total_loss, scalars_to_log
