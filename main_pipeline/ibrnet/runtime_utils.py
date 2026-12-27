import logging
import os
import shutil

import imageio
import numpy as np
import torch
import torch.distributed as dist

from ibrnet.render_image import render_single_image
from ibrnet.transformer_network import Embedder
from utils import colorize, img2psnr, img_HWC2CHW, lpips, ssim


def worker_init_fn(worker_id):
    np.random.seed(np.random.get_state()[1][0] + worker_id)


def get_device(local_rank=0):
    if torch.cuda.is_available():
        return torch.device(f"cuda:{local_rank}")
    return torch.device("cpu")


def get_data_root(args):
    """Resolve the dataset root directory from args.data_root or <args.rootdir>/data."""
    data_root = getattr(args, "data_root", "")
    if data_root:
        return data_root
    return os.path.join(args.rootdir, "data")


def synchronize():
    """Synchronize (barrier) among all processes when using distributed training."""
    if not dist.is_available() or not dist.is_initialized():
        return
    if dist.get_world_size() == 1:
        return
    dist.barrier()


def setup_logging(out_folder, local_rank=0, log_filename="train.log"):
    """Configure file + console logging on rank 0; silence verbose logs on other ranks."""
    if local_rank == 0:
        log_file = os.path.join(out_folder, log_filename)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(),
            ],
            force=True,
        )
        logging.info("Outputs will be saved to %s", out_folder)
    else:
        logging.getLogger().setLevel(logging.WARNING)


def save_run_config(args, out_folder):
    """Persist parsed CLI arguments and config file into the experiment output folder."""
    os.makedirs(out_folder, exist_ok=True)
    args_path = os.path.join(out_folder, "args.txt")
    with open(args_path, "w", encoding="utf-8") as f:
        for arg in sorted(vars(args)):
            f.write(f"{arg} = {getattr(args, arg)}\n")

    if getattr(args, "config", None) is not None and os.path.isfile(args.config):
        cfg_dest = os.path.join(out_folder, "config.txt")
        if not os.path.isfile(cfg_dest):
            shutil.copy(args.config, cfg_dest)


def build_embedders(args):
    """Build positional and view-direction embedders for trans_ibr."""
    if args.net != "trans_ibr":
        return None, None
    embedder_kwargs = dict(
        input_dims=3,
        include_input=True,
        max_freq_log2=9,
        num_freqs=10,
        log_sampling=True,
        periodic_fns=[torch.sin, torch.cos],
    )
    return Embedder(**embedder_kwargs), Embedder(**embedder_kwargs)


def extract_features(model, src_rgbs, embed_id=None):
    """Run degrad_net and feature_net on source views [1, N, H, W, 3] or [N, H, W, 3]."""
    if model.feature_net is None:
        return [None, None]
    views = src_rgbs.squeeze(0).permute(0, 3, 1, 2)
    degrad_feat, regressed = None, None
    if getattr(model, "degrad_net", None) is not None:
        degrad_feat, regressed = model.degrad_net(views)
    return model.feature_net(
        views,
        embed_id=embed_id,
        degrad_feat=degrad_feat,
        regressed=regressed,
    )


@torch.no_grad()
def render_and_save_view(
    global_step,
    args,
    model,
    ray_sampler,
    projector,
    gt_img=None,
    render_stride=1,
    prefix="val/",
    out_folder="",
    net="mlp_ibr",
    pos_enc=None,
    view_enc=None,
    transret_alpha=False,
    transsep_fine=False,
    embed_id1=None,
    save_collage=True,
    compute_full_metrics=False,
    use_feature_embed_id=False,
    restore_train_mode=True,
):
    """Render a full view, save RGB/depth outputs, and optionally compute quality metrics."""
    model.switch_to_eval()
    try:
        ray_batch = ray_sampler.get_all()
        featmaps = extract_features(model, ray_batch["src_rgbs"], embed_id=embed_id1)
        render_embed_id = (
            featmaps[-1]
            if (use_feature_embed_id and featmaps is not None and featmaps[-1] is not None)
            else embed_id1
        )
        ret = render_single_image(
            ray_sampler=ray_sampler,
            ray_batch=ray_batch,
            model=model,
            projector=projector,
            chunk_size=args.chunk_size,
            N_samples=args.N_samples,
            inv_uniform=args.inv_uniform,
            det=True,
            N_importance=args.N_importance,
            white_bkgd=args.white_bkgd,
            render_stride=render_stride,
            featmaps=featmaps,
            net=net,
            pos_enc=pos_enc,
            view_enc=view_enc,
            transret_alpha=transret_alpha,
            transsep_fine=transsep_fine,
            embed_id1=render_embed_id,
        )
    finally:
        if restore_train_mode:
            model.switch_to_train()

    pred_rgb = (
        ret["outputs_fine"]["rgb"]
        if ret["outputs_fine"] is not None
        else ret["outputs_coarse"]["rgb"]
    )
    pred_rgb_cpu = pred_rgb.detach().cpu()

    if gt_img is not None and render_stride != 1:
        gt_img = gt_img[::render_stride, ::render_stride]

    tag = prefix[:-1] if prefix.endswith("/") else prefix
    if save_collage and gt_img is not None:
        average_im = ray_sampler.src_rgbs.cpu()[0][0]
        if render_stride != 1:
            average_im = average_im[::render_stride, ::render_stride]
        rgb_gt = img_HWC2CHW(gt_img)
        average_chw = img_HWC2CHW(average_im)
        rgb_coarse = img_HWC2CHW(ret["outputs_coarse"]["rgb"].detach().cpu())

        h_max = max(rgb_gt.shape[-2], rgb_coarse.shape[-2], average_chw.shape[-2])
        w_max = max(rgb_gt.shape[-1], rgb_coarse.shape[-1], average_chw.shape[-1])
        rgb_canvas = torch.zeros(3, h_max, 3 * w_max)
        rgb_canvas[:, : average_chw.shape[-2], : average_chw.shape[-1]] = average_chw
        rgb_canvas[:, : rgb_gt.shape[-2], w_max : w_max + rgb_gt.shape[-1]] = rgb_gt
        rgb_canvas[:, : rgb_coarse.shape[-2], 2 * w_max : 2 * w_max + rgb_coarse.shape[-1]] = rgb_coarse

        if ret["outputs_fine"] is not None:
            rgb_fine = img_HWC2CHW(ret["outputs_fine"]["rgb"].detach().cpu())
            rgb_fine_pad = torch.zeros(3, h_max, w_max)
            rgb_fine_pad[:, : rgb_fine.shape[-2], : rgb_fine.shape[-1]] = rgb_fine
            rgb_canvas = torch.cat((rgb_canvas, rgb_fine_pad), dim=-1)

        out_rgb = rgb_canvas.permute(1, 2, 0).numpy()
    else:
        out_rgb = pred_rgb_cpu.numpy()

    rgb_filename = os.path.join(out_folder, f"{tag}_{global_step:03d}.png")
    imageio.imwrite(rgb_filename, (np.clip(out_rgb, 0.0, 1.0) * 255).astype(np.uint8))

    if "depth" in ret["outputs_coarse"]:
        depth_pred = ret["outputs_coarse"]["depth"].detach().cpu()
        if ret["outputs_fine"] is not None and "depth" in ret["outputs_fine"]:
            depth_pred = torch.cat((depth_pred, ret["outputs_fine"]["depth"].detach().cpu()), dim=-1)
        depth_im = colorize(depth_pred, cmap_name="jet").detach().cpu().numpy()
        depth_filename = os.path.join(out_folder, f"{tag}depth_{global_step:03d}.png")
        imageio.imwrite(depth_filename, depth_im)

    if gt_img is None:
        return {}

    pred_clipped = torch.clamp(pred_rgb_cpu, 0.0, 1.0)
    metrics = {"psnr": float(img2psnr(pred_clipped, gt_img))}
    if compute_full_metrics:
        metrics["lpips"] = float(lpips(pred_clipped, gt_img, format="HWC").item())
        metrics["ssim"] = float(ssim(pred_clipped, gt_img, format="HWC").item())
    return metrics
