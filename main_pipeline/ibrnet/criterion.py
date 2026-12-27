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

import torch.nn as nn
from utils import img2mse
import torch
import torch.nn.functional as F
import torchvision


class VGGPerceptualLoss(torch.nn.Module):
    def __init__(self, resize=True):
        super(VGGPerceptualLoss, self).__init__()
        blocks = []
        blocks.append(torchvision.models.vgg16(pretrained=True).to("cuda").features[:4].eval())
        blocks.append(torchvision.models.vgg16(pretrained=True).to("cuda").features[4:9].eval())
        blocks.append(torchvision.models.vgg16(pretrained=True).to("cuda").features[9:16].eval())
        blocks.append(torchvision.models.vgg16(pretrained=True).to("cuda").features[16:23].eval())
        for bl in blocks:
            for p in bl.parameters():
                p.requires_grad = False
        self.blocks = torch.nn.ModuleList(blocks)
        self.transform = torch.nn.functional.interpolate
        self.resize = resize
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to("cuda"))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to("cuda"))
        self.patch = 18

    def forward(self, input, target, feature_layers=[0, 1, 2, 3], style_layers=[]):
        input = input.view(1, 3, self.patch, self.patch)
        target = target.view(1, 3, self.patch, self.patch)
        if input.shape[1] != 3:
            input = input.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)
        input = (input-self.mean) / self.std
        target = (target-self.mean) / self.std
        if self.resize:
            input = self.transform(input, mode='bilinear', size=(224, 224), align_corners=False)
            target = self.transform(target, mode='bilinear', size=(224, 224), align_corners=False)
        loss = 0.0
        x = input
        y = target
        for i, block in enumerate(self.blocks):
            x = block(x)
            y = block(y)
            # print(y.shape)
            if i in feature_layers:
                loss += torch.nn.functional.l1_loss(x, y)
            if i in style_layers:
                act_x = x.reshape(x.shape[0], x.shape[1], -1)
                act_y = y.reshape(y.shape[0], y.shape[1], -1)
                gram_x = act_x @ act_x.permute(0, 2, 1)
                gram_y = act_y @ act_y.permute(0, 2, 1)
                loss += torch.nn.functional.l1_loss(gram_x, gram_y)
        return loss


class DistillLoss(nn.Module):
    def __init__(self, weights=(0.1, 1., 0.5)):
        super().__init__()
        self.weights = weights
    def forward(self, preds, gts, eps=1e-8):
        total_loss = 0
        for (weight, pred, gt) in zip(self.weights, preds, gts):
            pred = pred.flatten(1)
            gt = gt.flatten(1)
            
            pred = pred / (pred.norm(dim=1, keepdim=True) + eps)
            gt = gt / (gt.norm(dim=1, keepdim=True) + eps).detach()

            loss = 1 - (pred * gt).sum(dim=1)
            total_loss += weight * loss.mean()

        return total_loss

class SWDLoss(nn.Module):
    def __init__(self, num_projections=324, p=2):
        """
        num_projections: Số lượng đường thẳng 1D ngẫu nhiên để chiếu dữ liệu lên. 
                         256 hoặc 512 là đủ tốt cho hệ RGB (3 channels).
        p: Chuẩn khoảng cách. p=2 tương đương MSE (khuyên dùng), p=1 tương đương L1.
        """
        super(SWDLoss, self).__init__()
        self.num_projections = num_projections
        self.p = p

    def forward(self, pred, real):
        """
        pred, real: Các tensor chứa màu sắc hoặc đặc trưng.
        Shape kỳ vọng: [Batch_size, N_rays, Channels] hoặc dẹt [Total_rays, Channels]
        """
        # 1. Định dạng lại Tensor: Trải phẳng tất cả các tia thành 1 list dài [Total_Pixels, Channels]
        if pred.dim() > 2:
            pred = pred.reshape(-1, pred.size(-1))
            real = real.reshape(-1, real.size(-1))

        C = pred.size(1) # Số kênh (thường là 3 đối với màu RGB)
        projections = torch.randn(C, self.num_projections, device=pred.device)
        projections = projections / torch.norm(projections, p=2, dim=0, keepdim=True)

        proj_pred = torch.matmul(pred, projections)
        proj_real = torch.matmul(real, projections)

        sorted_proj_pred, _ = torch.sort(proj_pred, dim=0)
        sorted_proj_real, _ = torch.sort(proj_real, dim=0)

        if self.p == 2:
            loss = torch.mean((sorted_proj_pred - sorted_proj_real) ** 2)
        else:
            loss = torch.mean(torch.abs(sorted_proj_pred - sorted_proj_real))

        return loss

class Criterion(nn.Module):
    def __init__(self):
        super().__init__()
        self.vgg_loss = VGGPerceptualLoss(resize=True)
        self.distill_loss = DistillLoss()
        self.label_loss = nn.NLLLoss()
        self.swd_loss = SWDLoss()
    def forward(self, outputs, ray_batch, reg_out, true_reg, scalars_to_log,  embed_id1=None):

        pred_rgb = outputs["rgb"]
        pred_feat = outputs['feats']
        teacher_feat = outputs.get('feats_clean', None)

        if "mask" in outputs:
            pred_mask = outputs["mask"].float()
        else:
            pred_mask = None
        gt_rgb = ray_batch["rgb"]
        loss = img2mse(pred_rgb, gt_rgb, pred_mask)
        vggloss = self.vgg_loss(pred_rgb, gt_rgb) #, style_layers=[1, 2, 3])
        # swdloss = self.swd_loss(pred_rgb, gt_rgb)
        # distillloss = self.distill_loss(pred_feat, teacher_feat) if teacher_feat is not None else 0
        

        # regloss = torch.mean((reg_out - true_reg) ** 2)
        
        scalars_to_log["mseloss"] = loss.item()
        # scalars_to_log["vggloss"] = vggloss.item()
        # scalars_to_log["swdloss"] = swdloss.item()
        # scalars_to_log["distillloss"] = distillloss
        loss = loss + 0.01*vggloss #+ 0.05 * swdloss # + 0.05*distillloss# + 0.001*regloss
        # if embed_id1 is not None and "gate" in outputs:
        #     if embed_id1.shape[-1] == 1:
        #         embed_id1 = F.one_hot(embed_id1[-1], num_classes=7)
        #     log_gate = torch.log(outputs["gate"] + 1e-8)
        #     # print(outputs["gate"])
        #     # print(embed_id1)
        #     # print('-'*10)
        #     label_loss = (-torch.sum(embed_id1 * log_gate)) / log_gate.size(0)
        #     scalars_to_log["labelloss"] = label_loss.item()
        #     loss +=  0.1 * label_loss

        return loss, scalars_to_log
