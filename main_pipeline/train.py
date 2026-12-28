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
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import config
from ibrnet.criterion import Criterion
from ibrnet.data_loaders import dataset_dict
from ibrnet.data_loaders.create_training_dataset import create_training_dataset
from ibrnet.model import IBRNetModel
from ibrnet.projection import Projector
from ibrnet.render_ray import render_rays
from ibrnet.runtime_utils import (
    extract_features,
    get_device,
    render_and_save_view,
    save_run_config,
    setup_logging,
    synchronize,
    worker_init_fn,
)
from ibrnet.sample_ray import RaySamplerSingleImage
from utils import cycle, img2mse, mse2psnr


def train(args):
    device = get_device(args.local_rank)
    out_folder = os.path.join(args.rootdir, "out", args.expname)
    os.makedirs(out_folder, exist_ok=True)

    setup_logging(out_folder, local_rank=args.local_rank, log_filename="train.log")
    tb_writer = None
    if args.local_rank == 0:
        tb_dir = os.path.join(out_folder, "tensorboard")
        os.makedirs(tb_dir, exist_ok=True)
        tb_writer = SummaryWriter(tb_dir)
        save_run_config(args, out_folder)

    # Create training and validation loaders
    train_dataset, train_sampler = create_training_dataset(args)
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        worker_init_fn=worker_init_fn,
        num_workers=args.workers,
        pin_memory=True,
        sampler=train_sampler,
        shuffle=train_sampler is None,
    )

    val_dataset = dataset_dict[args.eval_dataset](args, "validation", scenes=args.eval_scenes)
    val_loader = DataLoader(val_dataset, batch_size=1)
    val_loader_iterator = iter(cycle(val_loader))

    # Create model, projector, and loss
    pos_enc = None
    view_enc = None
    model = IBRNetModel(
        args, load_opt=not args.no_load_opt, load_scheduler=not args.no_load_scheduler
    )
    projector = Projector(device=device)
    criterion = Criterion(vgg_loss_weight=getattr(args, "vgg_loss_weight", 0.01)).to(device)

    scalars_to_log = {}
    global_step = model.start_step + 1
    max_step = model.start_step + args.n_iters
    epoch = 0

    try:
        while global_step <= max_step:
            np.random.seed()
            for train_data in train_loader:
                time0 = time.time()

                if args.distributed and train_sampler is not None:
                    train_sampler.set_epoch(epoch)

                ray_sampler = RaySamplerSingleImage(train_data, device)
                if args.sample_mode == "center":
                    n_rand = args.N_rand
                else:
                    n_rand = int(
                        1.0 * args.N_rand * args.num_source_views / train_data["src_rgbs"][0].shape[0]
                    )
                ray_batch = ray_sampler.random_sample(
                    n_rand,
                    sample_mode=args.sample_mode,
                    center_ratio=args.center_ratio,
                )

                embed_id1 = train_data["embed_id1"].to(device)
                target_reg = train_data["target"].to(device)
                featmaps = extract_features(model, ray_batch["src_rgbs"], embed_id=embed_id1)

                ret = render_rays(
                    ray_batch=ray_batch,
                    model=model,
                    projector=projector,
                    featmaps=featmaps,
                    N_samples=args.N_samples,
                    inv_uniform=args.inv_uniform,
                    N_importance=args.N_importance,
                    det=args.det,
                    white_bkgd=args.white_bkgd,
                    net=args.net,
                    pos_enc=pos_enc,
                    view_enc=view_enc,
                    transret_alpha=args.N_importance > 0,
                    transsep_fine=args.transsep_fine,
                    embed_id1=embed_id1,
                )

                model.optimizer.zero_grad()
                loss, scalars_to_log = criterion(
                    ret["outputs_coarse"],
                    ray_batch,
                    reg_out=featmaps[-1],
                    true_reg=target_reg,
                    scalars_to_log=scalars_to_log,
                    embed_id1=embed_id1,
                )

                if ret["outputs_fine"] is not None:
                    fine_loss, scalars_to_log = criterion(
                        ret["outputs_fine"],
                        ray_batch,
                        scalars_to_log=scalars_to_log,
                        embed_id1=embed_id1,
                    )
                    loss = loss + fine_loss

                loss.backward()
                scalars_to_log["loss"] = loss.item()
                model.optimizer.step()
                model.scheduler.step()

                scalars_to_log["lr"] = model.scheduler.get_last_lr()[0]
                dt = time.time() - time0

                if args.local_rank == 0:
                    if global_step % args.i_print == 0 or global_step < 10:
                        mse_error = img2mse(ret["outputs_coarse"]["rgb"], ray_batch["rgb"]).item()
                        scalars_to_log["train/coarse-loss"] = mse_error
                        scalars_to_log["train/coarse-psnr-training-batch"] = mse2psnr(mse_error)
                        if ret["outputs_fine"] is not None:
                            fine_mse = img2mse(ret["outputs_fine"]["rgb"], ray_batch["rgb"]).item()
                            scalars_to_log["train/fine-loss"] = fine_mse
                            scalars_to_log["train/fine-psnr-training-batch"] = mse2psnr(fine_mse)

                        logstr = f"{args.expname} Epoch: {epoch}  step: {global_step} "
                        for k, v in scalars_to_log.items():
                            logstr += f" {k}: {v:.6f}"
                            tb_writer.add_scalar(k, v, global_step)

                        logging.info(logstr)
                        logging.info("each iter time %.5f seconds", dt)

                    if global_step % args.i_weights == 0:
                        logging.info("Saving checkpoints at %d to %s...", global_step, out_folder)
                        fpath = os.path.join(out_folder, f"model_{global_step:06d}.pth")
                        model.save_model(fpath)

                    if global_step % args.i_img == 0:
                        logging.info("Logging a random validation view...")
                        val_data = next(val_loader_iterator)
                        val_sampler = RaySamplerSingleImage(
                            val_data, device, render_stride=args.render_stride
                        )
                        val_gt = val_sampler.rgb.reshape(val_sampler.H, val_sampler.W, 3)
                        val_metrics = render_and_save_view(
                            global_step=global_step,
                            args=args,
                            model=model,
                            ray_sampler=val_sampler,
                            projector=projector,
                            gt_img=val_gt,
                            render_stride=args.render_stride,
                            prefix="val/",
                            out_folder=out_folder,
                            net=args.net,
                            pos_enc=pos_enc,
                            view_enc=view_enc,
                            transret_alpha=args.N_importance > 0,
                            transsep_fine=args.transsep_fine,
                            embed_id1=val_data["embed_id1"].to(device),
                            save_collage=True,
                        )
                        psnr_val = val_metrics["psnr"]
                        tb_writer.add_scalar("val/psnr_image", psnr_val, global_step)
                        logging.info("val/psnr_image: %.4f", psnr_val)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                        logging.info("Logging current training view...")
                        train_view_sampler = RaySamplerSingleImage(
                            train_data, device, render_stride=1
                        )
                        train_gt = train_view_sampler.rgb.reshape(
                            train_view_sampler.H, train_view_sampler.W, 3
                        )
                        train_metrics = render_and_save_view(
                            global_step=global_step,
                            args=args,
                            model=model,
                            ray_sampler=train_view_sampler,
                            projector=projector,
                            gt_img=train_gt,
                            render_stride=1,
                            prefix="train/",
                            out_folder=out_folder,
                            net=args.net,
                            pos_enc=pos_enc,
                            view_enc=view_enc,
                            transret_alpha=args.N_importance > 0,
                            transsep_fine=args.transsep_fine,
                            embed_id1=embed_id1,
                            save_collage=True,
                        )
                        psnr_train = train_metrics["psnr"]
                        tb_writer.add_scalar("train/psnr_image", psnr_train, global_step)
                        logging.info("train/psnr_image: %.4f", psnr_train)

                global_step += 1
                if global_step > max_step:
                    break
            epoch += 1
    finally:
        if tb_writer is not None:
            tb_writer.close()


def init_distributed(args):
    if args.distributed:
        cv2.setNumThreads(1)
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
        args.local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
        torch.cuda.set_device(args.local_rank)
        synchronize()


if __name__ == "__main__":
    parser = config.config_parser()
    args = parser.parse_args()
    init_distributed(args)
    train(args)