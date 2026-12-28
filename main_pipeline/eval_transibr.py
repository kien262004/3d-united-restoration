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

import os

import numpy as np
import torch
from torch.utils.data import DataLoader

import config
from ibrnet.data_loaders import dataset_dict
from ibrnet.data_loaders.create_training_dataset import create_training_dataset
from ibrnet.model import IBRNetModel
from ibrnet.projection import Projector
from ibrnet.runtime_utils import (
    build_embedders,
    get_device,
    render_and_save_view,
    save_run_config,
    synchronize,
    worker_init_fn,
)
from ibrnet.sample_ray import RaySamplerSingleImage


@torch.no_grad()
def evaluate(args):
    device = get_device(args.local_rank)
    if args.eval_scenes:
        out_folder = os.path.join(args.rootdir, "out", args.expname, args.folder_name, args.eval_scenes[0])
    else:
        out_folder = os.path.join(args.rootdir, "out", args.expname, args.folder_name)

    print(f"Outputs will be saved to {out_folder}")
    save_run_config(args, out_folder)

    if not args.run_val:
        dataset, sampler = create_training_dataset(args)
        loader = DataLoader(
            dataset,
            batch_size=1,
            worker_init_fn=worker_init_fn,
            num_workers=args.workers,
            pin_memory=True,
            sampler=sampler,
            shuffle=sampler is None,
        )
    else:
        dataset = dataset_dict[args.eval_dataset](args, "validation", scenes=args.eval_scenes)
        loader = DataLoader(dataset, batch_size=1)

    pos_enc, view_enc = build_embedders(args)
    model = IBRNetModel(
        args, load_opt=not args.no_load_opt, load_scheduler=not args.no_load_scheduler
    )
    projector = Projector(device=device)

    prefix = "val/" if args.run_val else "train/"
    psnr_mets, lpips_mets, ssim_mets = [], [], []

    for indx, data in enumerate(loader):
        if args.local_rank != 0:
            continue
        ray_sampler = RaySamplerSingleImage(data, device, render_stride=args.render_stride)
        gt_img = ray_sampler.rgb.reshape(ray_sampler.H, ray_sampler.W, 3)
        metrics = render_and_save_view(
            global_step=indx,
            args=args,
            model=model,
            ray_sampler=ray_sampler,
            projector=projector,
            gt_img=gt_img,
            render_stride=args.render_stride,
            prefix=prefix,
            out_folder=out_folder,
            net=args.net,
            pos_enc=pos_enc,
            view_enc=view_enc,
            transret_alpha=args.N_importance > 0,
            transsep_fine=args.transsep_fine,
            embed_id1=data["embed_id1"].to(device),
            save_collage=False,
            compute_full_metrics=True,
            restore_train_mode=False,
        )
        print(f"{prefix}psnr_image: {metrics['psnr']:.4f}")
        print(f"{prefix}lpips_image: {metrics['lpips']:.4f}")
        print(f"{prefix}ssim_image: {metrics['ssim']:.4f}")
        psnr_mets.append(metrics["psnr"])
        lpips_mets.append(metrics["lpips"])
        ssim_mets.append(metrics["ssim"])
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if psnr_mets:
        print(f"Mean PSNR:  {np.mean(psnr_mets):.2f}")
        print(f"Mean SSIM:  {np.mean(ssim_mets):.3f}")
        print(f"Mean LPIPS: {np.mean(lpips_mets):.3f}")
    else:
        print("No views were evaluated.")


if __name__ == "__main__":
    parser = config.config_parser()
    parser.add_argument("--run_val", action="store_true", help="run on val set")
    args = parser.parse_args()

    if args.distributed:
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
        synchronize()

    evaluate(args)
