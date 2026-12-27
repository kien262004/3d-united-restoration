import argparse
import ast
import math
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from PIL import ImageFile
from sklearn.manifold import TSNE
import torch
import torch.backends.cudnn as cudnn
from torchvision import datasets, transforms

from losses import SupConLoss
from networks.dwt_no_merge_new import SupConResNet
from util import (
    AverageMeter,
    TwoCropTransform,
    adjust_learning_rate,
    save_model,
    set_optimizer,
    warmup_learning_rate,
)

ImageFile.LOAD_TRUNCATED_IMAGES = True

try:
    import apex
except ImportError:
    apex = None


def parse_option():
    parser = argparse.ArgumentParser("argument for training")

    parser.add_argument("--print_freq", type=int, default=10, help="print frequency")
    parser.add_argument("--save_freq", type=int, default=50, help="save frequency")
    parser.add_argument("--batch_size", type=int, default=256, help="batch_size")
    parser.add_argument("--num_workers", type=int, default=16, help="num of workers to use")
    parser.add_argument("--epochs", type=int, default=100, help="number of training epochs")

    # optimization
    parser.add_argument("--learning_rate", type=float, default=0.05, help="learning rate")
    parser.add_argument(
        "--lr_decay_epochs", type=str, default="50,70,80,90", help="where to decay lr, comma-separated"
    )
    parser.add_argument("--lr_decay_rate", type=float, default=0.1, help="decay rate for learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="weight decay")
    parser.add_argument("--momentum", type=float, default=0.9, help="momentum")

    # model & dataset
    parser.add_argument("--model", type=str, default="sfnet")
    parser.add_argument(
        "--dataset", type=str, default="cifar10", choices=["cifar10", "cifar100", "path"], help="dataset"
    )
    parser.add_argument("--mean", type=str, help="mean of dataset in path in form of str tuple")
    parser.add_argument("--std", type=str, help="std of dataset in path in form of str tuple")
    parser.add_argument("--data_folder", type=str, default=None, help="path to custom train dataset")
    parser.add_argument("--val_folder", type=str, default=None, help="path to custom validation dataset")
    parser.add_argument("--size", type=int, default=32, help="parameter for RandomResizedCrop")

    # method & loss
    parser.add_argument(
        "--method",
        type=str,
        default="SupCon",
        choices=["SupCon", "SimCLR", "SupConEfficientNet"],
        help="choose method",
    )
    parser.add_argument("--temp", type=float, default=0.07, help="temperature for loss function")

    # other settings
    parser.add_argument("--cosine", action="store_true", help="using cosine annealing")
    parser.add_argument("--syncBN", action="store_true", help="using synchronized batch normalization")
    parser.add_argument("--warm", action="store_true", help="warm-up for large batch training")
    parser.add_argument("--trial", type=str, default="0", help="id for recording multiple runs")
    parser.add_argument("--pretrain", type=str, default=None, help="pretrain checkpoint path (.pth)")

    opt = parser.parse_args()

    if opt.dataset == "path":
        if opt.data_folder is None or opt.mean is None or opt.std is None:
            raise ValueError("--data_folder, --mean, and --std are required when --dataset path")

    if opt.data_folder is None:
        opt.data_folder = "./datasets/"
    opt.model_path = f"./save/SupCon/{opt.dataset}_models"
    opt.tb_path = f"./save/SupCon/{opt.dataset}_tensorboard"

    opt.lr_decay_epochs = [int(it) for it in opt.lr_decay_epochs.split(",") if it.strip()]

    opt.model_name = (
        f"{opt.method}_{opt.dataset}_{opt.model}_lr_{opt.learning_rate}"
        f"_decay_{opt.weight_decay}_bsz_{opt.batch_size}_temp_{opt.temp}_trial_{opt.trial}"
    )
    if opt.cosine:
        opt.model_name = f"{opt.model_name}_cosine"

    if opt.batch_size > 256:
        opt.warm = True
    if opt.warm:
        opt.model_name = f"{opt.model_name}_warm"
        opt.warmup_from = 0.01
        opt.warm_epochs = 10
        if opt.cosine:
            eta_min = opt.learning_rate * (opt.lr_decay_rate ** 3)
            opt.warmup_to = (
                eta_min
                + (opt.learning_rate - eta_min)
                * (1 + math.cos(math.pi * opt.warm_epochs / opt.epochs))
                / 2
            )
        else:
            opt.warmup_to = opt.learning_rate

    opt.tb_folder = os.path.join(opt.tb_path, opt.model_name)
    opt.save_folder = os.path.join(opt.model_path, opt.model_name)
    opt.save_tsne = os.path.join(opt.model_path, f"{opt.model_name}_tsne")
    os.makedirs(opt.tb_folder, exist_ok=True)
    os.makedirs(opt.save_folder, exist_ok=True)
    os.makedirs(opt.save_tsne, exist_ok=True)

    return opt


def plot_tsne(model, val_loader, device, save_path, epoch):
    model.eval()
    features_list = []
    labels_list = []

    print(f"==> Generating t-SNE for epoch {epoch} using validation set...")
    with torch.no_grad():
        for images, labels in val_loader:
            feat = model.encoder(images.to(device))
            features_list.append(feat.cpu().numpy())
            labels_list.append(labels.numpy())

    features = np.concatenate(features_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)

    perplexity = max(1, min(30, (features.shape[0] - 1) // 3))
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    features_2d = tsne.fit_transform(features)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=labels, cmap="tab10", s=10)
    plt.legend(*scatter.legend_elements(), title="Classes")
    plt.title(f"t-SNE Visualization at Epoch {epoch} (Validation)")
    plt.savefig(save_path)
    plt.close()
    print(f"==> t-SNE plot saved to {save_path}")


def set_loader(opt):
    if opt.dataset == "cifar10":
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2023, 0.1994, 0.2010)
    elif opt.dataset == "cifar100":
        mean = (0.5071, 0.4867, 0.4408)
        std = (0.2675, 0.2565, 0.2761)
    elif opt.dataset == "path":
        mean = ast.literal_eval(opt.mean)
        std = ast.literal_eval(opt.std)
    else:
        raise ValueError(f"dataset not supported: {opt.dataset}")

    normalize = transforms.Normalize(mean=mean, std=std)

    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(size=opt.size, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            normalize,
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((opt.size, opt.size)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    if opt.dataset == "cifar10":
        train_dataset = datasets.CIFAR10(
            root=opt.data_folder, transform=TwoCropTransform(train_transform), download=True
        )
        val_dataset = datasets.CIFAR10(
            root=opt.data_folder, train=False, transform=val_transform, download=True
        )
    elif opt.dataset == "cifar100":
        train_dataset = datasets.CIFAR100(
            root=opt.data_folder, transform=TwoCropTransform(train_transform), download=True
        )
        val_dataset = datasets.CIFAR100(
            root=opt.data_folder, train=False, transform=val_transform, download=True
        )
    elif opt.dataset == "path":
        train_dataset = datasets.ImageFolder(
            root=opt.data_folder, transform=TwoCropTransform(train_transform)
        )
        val_dir = opt.val_folder if opt.val_folder else opt.data_folder.replace("train", "val")
        val_dataset = datasets.ImageFolder(root=val_dir, transform=val_transform)
    else:
        raise ValueError(opt.dataset)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=opt.num_workers,
        pin_memory=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=opt.batch_size,
        shuffle=False,
        num_workers=opt.num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader


def set_model(opt):
    model = SupConResNet(name=opt.model)
    criterion = SupConLoss(temperature=opt.temp)

    if opt.syncBN:
        if apex is None:
            raise ImportError("--syncBN requires nvidia apex")
        model = apex.parallel.convert_syncbn_model(model)

    if torch.cuda.is_available():
        if torch.cuda.device_count() > 1:
            model.encoder = torch.nn.DataParallel(model.encoder)
        model = model.cuda()
        criterion = criterion.cuda()
        cudnn.benchmark = True

    return model, criterion


def train(train_loader, model, criterion, optimizer, epoch, opt):
    """One epoch training."""
    model.train()

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()

    end = time.time()
    for idx, (images, labels) in enumerate(train_loader):
        data_time.update(time.time() - end)

        images = torch.cat([images[0], images[1]], dim=0)
        if torch.cuda.is_available():
            images = images.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)
        bsz = labels.shape[0]

        warmup_learning_rate(opt, epoch, idx, len(train_loader), optimizer)

        features = model(images)
        f1, f2 = torch.split(features, [bsz, bsz], dim=0)
        features = torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1)

        if opt.method == "SupCon":
            loss = criterion(features, labels)
        elif opt.method == "SimCLR":
            loss = criterion(features)
        else:
            raise ValueError(f"contrastive method not supported: {opt.method}")

        losses.update(loss.item(), bsz)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if (idx + 1) % opt.print_freq == 0:
            print(
                f"Train: [{epoch}][{idx + 1}/{len(train_loader)}]\t"
                f"BT {batch_time.val:.3f} ({batch_time.avg:.3f})\t"
                f"DT {data_time.val:.3f} ({data_time.avg:.3f})\t"
                f"loss {losses.val:.3f} ({losses.avg:.3f})"
            )
            sys.stdout.flush()

    return losses.avg


def load_checkpoint(model, optimizer, save_file, device):
    print("==> Loading checkpoint...")
    checkpoint = torch.load(save_file, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    start_epoch = checkpoint["epoch"] + 1
    opt = checkpoint["opt"]
    print(f"==> Resumed from epoch {checkpoint['epoch']}")
    return model, optimizer, start_epoch, opt


def main():
    opt = parse_option()
    train_loader, val_loader = set_loader(opt)
    model, criterion = set_model(opt)
    optimizer = set_optimizer(opt, model)

    start_epoch = 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if opt.pretrain is not None:
        model, optimizer, start_epoch, _ = load_checkpoint(model, optimizer, opt.pretrain, device)

    for epoch in range(start_epoch, opt.epochs + 1):
        adjust_learning_rate(opt, optimizer, epoch)

        time1 = time.time()
        train(train_loader, model, criterion, optimizer, epoch, opt)
        time2 = time.time()
        print(f"epoch {epoch}, total time {time2 - time1:.2f}")

        if epoch % opt.save_freq == 0:
            save_file = os.path.join(opt.save_folder, f"ckpt_epoch_{epoch}.pth")
            save_model(model, optimizer, opt, epoch, save_file)
            tsne_save_path = os.path.join(opt.save_tsne, f"tsne_epoch_{epoch}.png")
            plot_tsne(model, val_loader, device, tsne_save_path, epoch)

    save_file = os.path.join(opt.save_folder, "last.pth")
    save_model(model, optimizer, opt, opt.epochs, save_file)


if __name__ == "__main__":
    main()