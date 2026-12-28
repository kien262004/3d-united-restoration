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

import logging
import os

from natsort import natsorted
import torch

from ibrnet.degrad_network import LinearClassifier
from ibrnet.feature_network import ResUNet
from ibrnet.mlp_network import IBRNet
from ibrnet.transformer_network import TransIBRNet

logger = logging.getLogger(__name__)


def de_parallel(model):
    return model.module if hasattr(model, "module") else model


def _parse_step_from_ckpt(ckpt_path):
    stem = os.path.splitext(os.path.basename(ckpt_path))[0]
    tail = stem.split("_")[-1]
    return int(tail) if tail.isdigit() else 0


class IBRNetModel:
    def __init__(self, args, load_opt=True, load_scheduler=True):
        self.args = args
        self.finetune = args.finetune
        self.pretrained_allweights = args.pretrained_allweights
        self.pretrained_onlyembeds = args.pretrained_onlyembeds
        self.device = (
            torch.device(f"cuda:{args.local_rank}")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self._degrad_frozen = False

        # Degradation-Aware Module (DAM)
        degrad_model_name = getattr(args, "degrad_model", "sfnet")
        self.degrad_net = LinearClassifier(name=degrad_model_name).to(self.device)
        degrad_ckpt = getattr(args, "degrad_ckpt", "sfnet_new_linear.pth")
        if degrad_ckpt:
            self.load_degrad_model(degrad_ckpt)
        if getattr(args, "freeze_degrad", False):
            self.freeze_degrad_net()

        # Coarse rendering network
        posenc_dim = 3 + 3 * 2 * 10
        if args.net == "mlp_ibr":
            self.net_coarse = IBRNet(
                args, in_feat_ch=self.args.coarse_feat_dim, n_samples=self.args.N_samples
            ).to(self.device)
        elif args.net == "trans_ibr":
            self.net_coarse = TransIBRNet(
                args,
                in_feat_ch=self.args.coarse_feat_dim,
                posenc_dim=posenc_dim,
                viewenc_dim=posenc_dim,
                ret_alpha=args.N_importance > 0,
            ).to(self.device)
        else:
            raise ValueError(f"Unsupported net type: {args.net}")

        # Optional fine rendering network
        if args.coarse_only:
            self.net_fine = None
        elif args.net == "mlp_ibr":
            self.net_fine = IBRNet(
                args,
                in_feat_ch=self.args.fine_feat_dim,
                n_samples=self.args.N_samples + self.args.N_importance,
            ).to(self.device)
        elif args.net == "trans_ibr":
            self.net_fine = TransIBRNet(
                args,
                in_feat_ch=self.args.fine_feat_dim,
                posenc_dim=posenc_dim,
                viewenc_dim=posenc_dim,
                ret_alpha=True,
            ).to(self.device)
        else:
            raise ValueError(f"Unsupported net type: {args.net}")

        # 2D feature extraction network
        self.feature_net = ResUNet(
            coarse_out_ch=self.args.coarse_feat_dim,
            fine_out_ch=self.args.fine_feat_dim,
            coarse_only=self.args.N_importance == 0,
        ).to(self.device)

        # Optimizer and learning rate scheduler
        param_groups = [{"params": self.net_coarse.parameters()}]
        if self.net_fine is not None:
            param_groups.append({"params": self.net_fine.parameters()})
        param_groups.append({"params": self.feature_net.parameters(), "lr": args.lrate_feature})
        if not self._degrad_frozen:
            param_groups.append(
                {
                    "params": self.degrad_net.parameters(),
                    "lr": getattr(args, "lrate_degrad", 1e-5),
                }
            )

        self.optimizer = torch.optim.Adam(param_groups, lr=args.lrate_mlp)
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, step_size=args.lrate_decay_steps, gamma=args.lrate_decay_factor
        )

        out_folder = os.path.join(args.rootdir, "out", args.expname)
        self.start_step = self.load_from_ckpt(
            out_folder, load_opt=load_opt, load_scheduler=load_scheduler
        )

        if args.distributed:
            ddp_kwargs = dict(device_ids=[args.local_rank], output_device=args.local_rank)
            self.net_coarse = torch.nn.parallel.DistributedDataParallel(
                self.net_coarse, **ddp_kwargs
            )
            self.feature_net = torch.nn.parallel.DistributedDataParallel(
                self.feature_net, **ddp_kwargs
            )
            if self.net_fine is not None:
                self.net_fine = torch.nn.parallel.DistributedDataParallel(
                    self.net_fine, **ddp_kwargs
                )

    def _resolve_degrad_path(self, filename):
        if os.path.isfile(filename):
            return filename
        pipeline_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        candidate = os.path.join(pipeline_dir, filename)
        if os.path.isfile(candidate):
            return candidate
        return filename

    def load_degrad_model(self, filename="sfnet_new_linear.pth"):
        resolved = self._resolve_degrad_path(filename)
        if not os.path.isfile(resolved):
            logger.warning(
                "DAM checkpoint '%s' not found; skipping initial degrad_net load "
                "(will rely on full pipeline checkpoint if present).",
                resolved,
            )
            return
        logger.info("Loading DAM checkpoint from %s", resolved)
        to_load = torch.load(resolved, map_location=self.device)
        state_dict = to_load["model"] if "model" in to_load else to_load
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        self.degrad_net.load_state_dict(state_dict, strict=False)

    def freeze_degrad_net(self):
        for param in self.degrad_net.parameters():
            param.requires_grad = False
        self.degrad_net.eval()
        self._degrad_frozen = True
        logger.info("degrad_net parameters have been frozen.")

    def switch_to_eval(self):
        self.net_coarse.eval()
        self.feature_net.eval()
        self.degrad_net.eval()
        if self.net_fine is not None:
            self.net_fine.eval()

    def switch_to_train(self):
        self.net_coarse.train()
        self.feature_net.train()
        if not self._degrad_frozen:
            self.degrad_net.train()
        if self.net_fine is not None:
            self.net_fine.train()

    def save_model(self, filename):
        to_save = {
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "net_coarse": de_parallel(self.net_coarse).state_dict(),
            "feature_net": de_parallel(self.feature_net).state_dict(),
            "degrad_net": de_parallel(self.degrad_net).state_dict(),
        }
        if self.net_fine is not None:
            to_save["net_fine"] = de_parallel(self.net_fine).state_dict()
        torch.save(to_save, filename)

    def load_model(self, filename, load_opt=True, load_scheduler=True):
        to_load = torch.load(filename, map_location=self.device)

        if self.finetune:
            self.net_coarse.load_state_dict(to_load["net_coarse"], strict=True)
            self.feature_net.load_state_dict(to_load["feature_net"], strict=True)
            if "degrad_net" in to_load:
                self.degrad_net.load_state_dict(to_load["degrad_net"], strict=True)
        elif self.pretrained_allweights or self.pretrained_onlyembeds:
            self.net_coarse.load_state_dict(to_load["net_coarse"], strict=False)
            self.feature_net.load_state_dict(to_load["feature_net"], strict=False)
            if "degrad_net" in to_load:
                self.degrad_net.load_state_dict(to_load["degrad_net"], strict=True)
        else:
            self.net_coarse.load_state_dict(to_load["net_coarse"], strict=True)
            self.feature_net.load_state_dict(to_load["feature_net"], strict=False)
            if "degrad_net" in to_load:
                self.degrad_net.load_state_dict(to_load["degrad_net"], strict=False)

        if self.finetune:
            for name, param in self.net_coarse.named_parameters():
                if "embeds" not in name:
                    param.requires_grad = False
            for name, param in self.feature_net.named_parameters():
                if "embeds" not in name:
                    param.requires_grad = False

        if self.args.typeofmodel == "mask" and self.args.mask_train == "onlymask":
            for name, param in self.net_coarse.named_parameters():
                if "embeds" not in name:
                    param.requires_grad = False
            for param in self.feature_net.parameters():
                param.requires_grad = False
        elif self.args.typeofmodel == "mask" and self.args.mask_train == "linearandmask":
            trainable_keys = ("embeds", "fc1", "fc2", "q_fc", "k_fc", "v_fc")
            for name, param in self.net_coarse.named_parameters():
                if "q_fcs" in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = any(k in name for k in trainable_keys)
            for param in self.feature_net.parameters():
                param.requires_grad = False

        if self.net_fine is not None and "net_fine" in to_load:
            self.net_fine.load_state_dict(to_load["net_fine"])

    def load_from_ckpt(
        self, out_folder, load_opt=True, load_scheduler=True, force_latest_ckpt=False
    ):
        """Load model from existing checkpoints and return the starting step."""
        ckpts = []
        if os.path.exists(out_folder):
            ckpts = [
                os.path.join(out_folder, f)
                for f in natsorted(os.listdir(out_folder))
                if f.endswith(".pth")
            ]

        if self.args.ckpt_path and not force_latest_ckpt and os.path.isfile(self.args.ckpt_path):
            ckpts = [self.args.ckpt_path]

        if ckpts and not self.args.no_reload:
            fpath = ckpts[-1]
            self.load_model(fpath, load_opt, load_scheduler)
            step = _parse_step_from_ckpt(fpath)
            logger.info("Reloading from %s, starting at step=%d", fpath, step)
            return step

        logger.info("No ckpts found, training from scratch...")
        return 0