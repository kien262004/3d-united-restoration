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


import torch
import os
from ibrnet.mlp_network import IBRNet
import ibrnet.transformer_network
from ibrnet.degrad_network import *
from natsort import natsorted
import math
import ibrnet.feature_network
def de_parallel(model):
    return model.module if hasattr(model, "module") else model

########################################################################################################################
# creation/saving/loading of nerf
########################################################################################################################


class IBRNetModel(object):
    def __init__(self, args, load_opt=True, load_scheduler=True):
        self.args = args
        self.finetune = args.finetune
        self.pretrained_allweights = args.pretrained_allweights
        self.pretrained_onlyembeds = args.pretrained_onlyembeds
        device = torch.device("cuda:{}".format(args.local_rank))
        
        self.degrad_net = LinearClassifier(name='sfnet')
        self.load_degrad_model()
        # self.freeze_degrad_net()
        self.degrad_net = self.degrad_net.to(device)
        # print(list(self.degrad_net.parameters())[0])
        # create coarse IBRNet
        if args.net == "mlp_ibr":
            self.net_coarse = IBRNet(
                args, in_feat_ch=self.args.coarse_feat_dim, n_samples=self.args.N_samples
            ).to(device)
        elif args.net == "trans_ibr":
            if args.typeofmodel == "vanilla":
                self.net_coarse = ibrnet.transformer_network_normal.TransIBRNet(
                    args,
                    in_feat_ch=self.args.coarse_feat_dim,
                    posenc_dim=3 + 3 * 2 * 10,
                    viewenc_dim=3 + 3 * 2 * 10,
                    ret_alpha=args.N_importance > 0,
                ).to(device)
            elif args.typeofmodel == "concat":
                self.net_coarse = ibrnet.transformer_network_concat.TransIBRNet(
                    args,
                    in_feat_ch=self.args.coarse_feat_dim,
                    posenc_dim=3 + 3 * 2 * 10,
                    viewenc_dim=3 + 3 * 2 * 10,
                    ret_alpha=args.N_importance > 0,
                ).to(device)
            elif args.typeofmodel == "gnt":
                self.net_coarse = ibrnet.transformer_network_gnt.TransIBRNet(
                    args,
                    in_feat_ch=self.args.coarse_feat_dim,
                    posenc_dim=3 + 3 * 2 * 10,
                    viewenc_dim=3 + 3 * 2 * 10,
                    ret_alpha=args.N_importance > 0,
                ).to(device)
            elif args.typeofmodel == "embed":
                self.net_coarse = ibrnet.transformer_network.TransIBRNet(
                    args,
                    in_feat_ch=self.args.coarse_feat_dim,
                    posenc_dim=3 + 3 * 2 * 10,
                    viewenc_dim=3 + 3 * 2 * 10,
                    ret_alpha=args.N_importance > 0,
                ).to(device)
            elif args.typeofmodel == "final":
                self.net_coarse = ibrnet.transformer_network_final.TransIBRNet(
                    args,
                    in_feat_ch=self.args.coarse_feat_dim,
                    posenc_dim=3 + 3 * 2 * 10,
                    viewenc_dim=3 + 3 * 2 * 10,
                    ret_alpha=args.N_importance > 0,
                ).to(device)
            elif args.typeofmodel == "finetune_final":
                self.net_coarse = ibrnet.transformer_network_finetune_final.TransIBRNet(
                    args,
                    in_feat_ch=self.args.coarse_feat_dim,
                    posenc_dim=3 + 3 * 2 * 10,
                    viewenc_dim=3 + 3 * 2 * 10,
                    ret_alpha=args.N_importance > 0,
                ).to(device)
            elif args.typeofmodel == "mask":
                self.net_coarse = ibrnet.transformer_network_normal_mask.TransIBRNet(
                    args,
                    in_feat_ch=self.args.coarse_feat_dim,
                    posenc_dim=3 + 3 * 2 * 10,
                    viewenc_dim=3 + 3 * 2 * 10,
                    ret_alpha=args.N_importance > 0,
                ).to(device)
            elif args.typeofmodel == "nostrgth_dyndeg":
                self.net_coarse = ibrnet.transformer_network_nostrgth_dyndeg.TransIBRNet(
                    args,
                    in_feat_ch=self.args.coarse_feat_dim,
                    posenc_dim=3 + 3 * 2 * 10,
                    viewenc_dim=3 + 3 * 2 * 10,
                    ret_alpha=args.N_importance > 0,
                ).to(device)
            elif args.typeofmodel == "nostrgth_dyndeg_emb_wgt":
                self.net_coarse = ibrnet.transformer_network_nostrgth_dyndeg_emb_wgt.TransIBRNet(
                    args,
                    in_feat_ch=self.args.coarse_feat_dim,
                    posenc_dim=3 + 3 * 2 * 10,
                    viewenc_dim=3 + 3 * 2 * 10,
                    ret_alpha=args.N_importance > 0,
                ).to(device)
            elif args.typeofmodel == "yesstrgth_dyndeg_emb_wgt":
                self.net_coarse = ibrnet.transformer_network_yesstrgth_dyndeg_emb_wgt.TransIBRNet(
                    args,
                    in_feat_ch=self.args.coarse_feat_dim,
                    posenc_dim=3 + 3 * 2 * 10,
                    viewenc_dim=3 + 3 * 2 * 10,
                    ret_alpha=args.N_importance > 0,
                ).to(device)
            elif args.typeofmodel == "nostrgth_dyndeg_emb_wgt_skipcon":
                self.net_coarse = ibrnet.transformer_network_nostrgth_dyndeg_emb_wgt_skipcon.TransIBRNet(
                    args,
                    in_feat_ch=self.args.coarse_feat_dim,
                    posenc_dim=3 + 3 * 2 * 10,
                    viewenc_dim=3 + 3 * 2 * 10,
                    ret_alpha=args.N_importance > 0,
                ).to(device)
            elif args.typeofmodel == "nostrgth_dyndeg_emb_wgt_multi":
                self.net_coarse = ibrnet.transformer_network_nostrgth_dyndeg_emb_wgt_multi.TransIBRNet(
                    args,
                    in_feat_ch=self.args.coarse_feat_dim,
                    posenc_dim=3 + 3 * 2 * 10,
                    viewenc_dim=3 + 3 * 2 * 10,
                    ret_alpha=args.N_importance > 0,
                ).to(device)
            elif args.typeofmodel == "yesstrgth_dyndeg_emb_wgt_strenc":
                self.net_coarse = ibrnet.transformer_network.TransIBRNet(
                    args,
                    in_feat_ch=self.args.coarse_feat_dim,
                    posenc_dim=3 + 3 * 2 * 10,
                    viewenc_dim=3 + 3 * 2 * 10,
                    ret_alpha=args.N_importance > 0,
                ).to(device)
        if args.coarse_only:
            self.net_fine = None
        else:
            # create coarse IBRNet
            if args.net == "mlp_ibr":
                self.net_fine = IBRNet(
                    args,
                    in_feat_ch=self.args.fine_feat_dim,
                    n_samples=self.args.N_samples + self.args.N_importance,
                ).to(device)
            elif args.net == "trans_ibr":
                self.net_fine = TransIBRNet(
                    args,
                    in_feat_ch=self.args.fine_feat_dim,
                    posenc_dim=3 + 3 * 2 * 10,
                    viewenc_dim=3 + 3 * 2 * 10,
                    ret_alpha=True,
                ).to(device)
        
        # create feature extraction network
        if args.typeofmodel == "vanilla":
            self.feature_net = ibrnet.feature_network_normal.ResUNet(
                coarse_out_ch=self.args.coarse_feat_dim,
                fine_out_ch=self.args.fine_feat_dim,
                coarse_only=self.args.N_importance == 0,
            ).cuda()
        elif args.typeofmodel == "final" or args.typeofmodel == "finetune_final":
            self.feature_net = ibrnet.feature_network_final.ResUNet(
                coarse_out_ch=self.args.coarse_feat_dim,
                fine_out_ch=self.args.fine_feat_dim,
                coarse_only=self.args.N_importance == 0,
            ).cuda()
        elif args.typeofmodel == "mask":
            self.feature_net = ibrnet.feature_network_normal_mask.ResUNet(
                coarse_out_ch=self.args.coarse_feat_dim,
                fine_out_ch=self.args.fine_feat_dim,
                coarse_only=self.args.N_importance == 0,
            ).cuda()
        elif args.typeofmodel == "gnt":
            self.feature_net = ibrnet.feature_network_gnt.ResUNet(
                coarse_out_ch=self.args.coarse_feat_dim,
                fine_out_ch=self.args.fine_feat_dim,
                coarse_only=self.args.N_importance == 0,
            ).cuda()
        elif args.typeofmodel == "nostrgth_dyndeg":
            self.feature_net = ibrnet.feature_network_nostrgth_dyndeg.ResUNet(
                coarse_out_ch=self.args.coarse_feat_dim,
                fine_out_ch=self.args.fine_feat_dim,
                coarse_only=self.args.N_importance == 0,
            ).cuda()
        elif args.typeofmodel == "nostrgth_dyndeg_emb_wgt":
            self.feature_net = ibrnet.feature_network_nostrgth_dyndeg_emb_wgt.ResUNet(
                coarse_out_ch=self.args.coarse_feat_dim,
                fine_out_ch=self.args.fine_feat_dim,
                coarse_only=self.args.N_importance == 0,
            ).cuda()
        elif args.typeofmodel == "yesstrgth_dyndeg_emb_wgt":
            self.feature_net = ibrnet.feature_network_yesstrgth_dyndeg_emb_wgt.ResUNet(
                coarse_out_ch=self.args.coarse_feat_dim,
                fine_out_ch=self.args.fine_feat_dim,
                coarse_only=self.args.N_importance == 0,
            ).cuda()
        elif args.typeofmodel == "nostrgth_dyndeg_emb_wgt_skipcon":
            self.feature_net = ibrnet.feature_network_nostrgth_dyndeg_emb_wgt_skipcon.ResUNet(
                coarse_out_ch=self.args.coarse_feat_dim,
                fine_out_ch=self.args.fine_feat_dim,
                coarse_only=self.args.N_importance == 0,
            ).cuda()
        elif args.typeofmodel == "nostrgth_dyndeg_emb_wgt_multi":
            self.feature_net = ibrnet.feature_network_nostrgth_dyndeg_emb_wgt_multi.ResUNet(
                coarse_out_ch=self.args.coarse_feat_dim,
                fine_out_ch=self.args.fine_feat_dim,
                coarse_only=self.args.N_importance == 0,
            ).cuda()
        elif args.typeofmodel == "yesstrgth_dyndeg_emb_wgt_strenc":
            self.feature_net = ibrnet.feature_network.ResUNet(
                coarse_out_ch=self.args.coarse_feat_dim,
                fine_out_ch=self.args.fine_feat_dim,
                coarse_only=self.args.N_importance == 0,
            ).cuda()

        # optimizer and learning rate scheduler
        learnable_params = list(self.net_coarse.parameters())
        learnable_params += list(self.feature_net.parameters())



        
        if self.net_fine is not None:
            learnable_params += list(self.net_fine.parameters())

        if self.net_fine is not None:
            
            self.optimizer = torch.optim.Adam(
                [
                    {"params": self.net_coarse.parameters()},
                    {"params": self.net_fine.parameters()},
                    {"params": self.feature_net.parameters(), "lr": args.lrate_feature},
                    {"params": self.degrad_net.parameters(), "lr": 1e-5}, # , 
                ],
                lr=args.lrate_mlp,
            )

        else:
            self.optimizer = torch.optim.Adam(
                [
                    {"params": self.net_coarse.parameters()},
                    {"params": self.feature_net.parameters(), "lr": args.lrate_feature},
                    {"params": self.degrad_net.parameters(), "lr": 1e-5}, # 
                ],
                lr=args.lrate_mlp,
            )

        # for param in self.net_coarse.parameters():
        #     param.requires_grad = False
        # for param in self.feature_net.parameters():
        #     param.requires_grad = False

        # self.freeze_degrad_net()

        # router_params = []
        # for name, param in self.net_coarse.named_parameters():
        #     if "router" in name: # or "fusion_strength" in name:
        #         # print(name)
        #         param.requires_grad = True
        #         router_params.append(param)

        # self.optimizer = torch.optim.Adam(
        #     [
        #         {"params": router_params, "lr": 1e-3}, # Hoặc dùng lr khác nếu muốn
        #     ],
        #     lr=args.lrate_mlp,
        # )

        router_params = []
        backbone_coarse_params = []
        
        # Tách tham số trong net_coarse
        # for name, param in self.net_coarse.named_parameters():
        #     if "router" in name:
        #         print(name)
        #         router_params.append(param)
        #     else:
        #         backbone_coarse_params.append(param)

        # # Phân phối vào Optimizer với LR khác nhau
        # self.optimizer = torch.optim.Adam(
        #     [
        #         # Các module Router học với LR lớn (chuẩn)
        #         {"params": router_params, "lr": 1e-3}, 
                
        #         # Backbone coarse giữ LR rất nhỏ
        #         {"params": backbone_coarse_params, "lr": 1e-4},
                
        #         # Feature net cũng giữ LR rất nhỏ
        #         {"params": self.feature_net.parameters(), "lr": 1e-4},
                
        #         {"params": self.degrad_net.parameters(), "lr": 1e-6},
        #     ],
        #     lr=args.lrate_mlp, # Default fallback
        # )

        

        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, step_size=args.lrate_decay_steps, gamma=args.lrate_decay_factor
        )

        # floor_ratio = 0.01  # Đổi thành 0.005 nếu muốn hạ sàn 0.5%

        # cosine_lambda = lambda step: floor_ratio + 0.5 * (1 - floor_ratio) * (
        #     1 + math.cos(math.pi * step / args.n_iters)
        # )
        
        # Sử dụng LambdaLR thay thế hoàn toàn cho CosineAnnealingLR
        # self.scheduler = torch.optim.lr_scheduler.LambdaLR(
        #     self.optimizer, 
        #     lr_lambda=cosine_lambda
        # )

        out_folder = os.path.join(args.rootdir, "out", args.expname)
        self.start_step = self.load_from_ckpt(
            out_folder, load_opt=load_opt, load_scheduler=load_scheduler
        )

        if args.distributed:
            self.net_coarse = torch.nn.parallel.DistributedDataParallel(
                self.net_coarse, device_ids=[args.local_rank], output_device=args.local_rank
            )

            self.feature_net = torch.nn.parallel.DistributedDataParallel(
                self.feature_net, device_ids=[args.local_rank], output_device=args.local_rank
            )

            if self.net_fine is not None:
                self.net_fine = torch.nn.parallel.DistributedDataParallel(
                    self.net_fine, device_ids=[args.local_rank], output_device=args.local_rank
                )

    def load_degrad_model(self, filename='sfnet_new_linear.pth'):
        print('load_degrad!!')
        to_load = torch.load(filename)
        state_dict = to_load["model"] if "model" in to_load else to_load
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        self.degrad_net.load_state_dict(state_dict, strict=False)

    def freeze_degrad_net(self):
        for param in self.degrad_net.parameters():
            param.requires_grad = False
        self.degrad_net.eval()
        print("Model degrad_net has been frozen.")

    def switch_to_eval(self):
        self.net_coarse.eval()
        self.feature_net.eval()
        
        if self.net_fine is not None:
            self.net_fine.eval()

    def switch_to_train(self):
        self.net_coarse.train()
        self.feature_net.train()
        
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
        if self.args.distributed:
            to_load = torch.load(filename, map_location="cuda:{}".format(self.args.local_rank))
        else:
            to_load = torch.load(filename)

        # if self.pretrained_allweights:
        #     try:
        #         if load_opt:
        #             self.optimizer.load_state_dict(to_load["optimizer"])
        #         if load_scheduler:
        #             self.scheduler.load_state_dict(to_load["scheduler"])
        #     except:   
        #         pass
        # elif self.finetune:
        #     try:
        #         if load_opt:
        #             self.optimizer.load_state_dict(to_load["optimizer"])
        #         if load_scheduler:
        #             self.scheduler.load_state_dict(to_load["scheduler"])
        #     except:   
        #         pass
        # else:
        #     try:
        #         if load_opt:
        #             self.optimizer.load_state_dict(to_load["optimizer"])
        #         if load_scheduler:
        #             self.scheduler.load_state_dict(to_load["scheduler"])
        #     except:   
        #         pass
        if self.finetune:
            self.net_coarse.load_state_dict(to_load["net_coarse"], strict=True)
            self.feature_net.load_state_dict(to_load["feature_net"], strict=True)
            if "degrad_net" in to_load:
                self.degrad_net.load_state_dict(to_load["degrad_net"], strict=True)

        elif self.pretrained_allweights or self.pretrained_onlyembeds:
            self.net_coarse.load_state_dict(to_load["net_coarse"], strict=False)
            self.feature_net.load_state_dict(to_load["feature_net"], strict=False)
            if "degrad_net" in to_load:
                print("load degrad")
                self.degrad_net.load_state_dict(to_load["degrad_net"], strict=True)
        else:
            self.net_coarse.load_state_dict(to_load["net_coarse"], strict=True)
            self.feature_net.load_state_dict(to_load["feature_net"], strict=False)
            if "degrad_net" in to_load:
                print("load degrad")
                self.degrad_net.load_state_dict(to_load["degrad_net"], strict=False)
                # print(list(self.degrad_net.parameters())[0])
            # self.degrad_net.load_state_dict(to_load["degrad_net"], strict=True)

        if self.finetune:
            for name, param in self.net_coarse.named_parameters():
                if not 'embeds' in name:
                    param.requires_grad = False
            for name, param in self.feature_net.named_parameters():
                if not 'embeds' in name:
                    param.requires_grad = False
        if self.args.typeofmodel == "mask" and self.args.mask_train == "onlymask":
            for name, param in self.net_coarse.named_parameters():
                if not 'embeds' in name:
                    param.requires_grad = False
            for name, param in self.feature_net.named_parameters():
                param.requires_grad = False
        elif self.args.typeofmodel == "mask" and self.args.mask_train == "linearandmask":
            for name, param in self.net_coarse.named_parameters():
                if ("q_fcs" in name):
                    param.requires_grad = False
                elif ('embeds' in name) or ('fc1' in name) or ('fc2' in name) or ('q_fc' in name) or ('k_fc' in name) or ('v_fc' in name) :
                    param.requires_grad = True
                else:
                    param.requires_grad = False
            for name, param in self.feature_net.named_parameters():
                param.requires_grad = False
        
        if self.net_fine is not None and "net_fine" in to_load.keys():
            self.net_fine.load_state_dict(to_load["net_fine"])

    def load_from_ckpt(
        self, out_folder, load_opt=True, load_scheduler=True, force_latest_ckpt=False
    ):
        """
        load model from existing checkpoints and return the current step
        :param out_folder: the directory that stores ckpts
        :return: the current starting step
        """

        # all existing ckpts
        ckpts = []
        if os.path.exists(out_folder):
            ckpts = [
                os.path.join(out_folder, f)
                for f in natsorted(os.listdir(out_folder))
                if f.endswith(".pth")
            ]

        if self.args.ckpt_path is not None and not force_latest_ckpt:
            if os.path.isfile(self.args.ckpt_path):  # load the specified ckpt
                ckpts = [self.args.ckpt_path]

        if len(ckpts) > 0 and not self.args.no_reload:
            fpath = ckpts[-1]
            self.load_model(fpath, load_opt, load_scheduler)
            step = int(fpath.split("/")[-1].split(".")[0].split("_")[-1])
            print("Reloading from {}, starting at step={}".format(fpath, step))
        else:
            print("No ckpts found, training from scratch...")
            step = 0

        return step