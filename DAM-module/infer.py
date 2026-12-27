import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
import torch
import torch.backends.cudnn as cudnn
from torchvision import datasets, transforms

from networks.dwt_no_merge_new import SupConResNet


def parse_option():
    parser = argparse.ArgumentParser("t-SNE inference for DAM encoder")
    parser.add_argument("--ckpt", type=str, required=True, help="path to checkpoint")
    parser.add_argument("--dataset", type=str, default="path", choices=["cifar10", "cifar100", "path"])
    parser.add_argument("--data_folder", type=str, default="./datasets/")
    parser.add_argument("--output_dir", type=str, default="visualize", help="directory to save t-SNE plots")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--model", type=str, default="sfnet")
    parser.add_argument("--size", type=int, default=112)
    return parser.parse_args()


def set_loader(opt):
    if opt.dataset == "cifar10":
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2023, 0.1994, 0.2010)
    elif opt.dataset == "cifar100":
        mean = (0.5071, 0.4867, 0.4408)
        std = (0.2675, 0.2565, 0.2761)
    else:
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2675, 0.2565, 0.2761)

    transform = transforms.Compose(
        [
            transforms.Resize((opt.size, opt.size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    if opt.dataset == "cifar10":
        dataset = datasets.CIFAR10(root=opt.data_folder, train=False, transform=transform, download=True)
    elif opt.dataset == "cifar100":
        dataset = datasets.CIFAR100(root=opt.data_folder, train=False, transform=transform, download=True)
    else:
        dataset = datasets.ImageFolder(root=opt.data_folder, transform=transform)

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=opt.batch_size,
        shuffle=False,
        num_workers=opt.num_workers,
    )


def set_model(opt):
    model = SupConResNet(name=opt.model)
    ckpt = torch.load(opt.ckpt, map_location="cpu", weights_only=False)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    clean_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state_dict, strict=False)

    encoder = model.encoder
    if torch.cuda.is_available():
        encoder = encoder.cuda()
        cudnn.benchmark = True
    encoder.eval()
    return encoder


def extract_features(loader, model):
    features = []
    labels = []

    print("Extracting features...")
    with torch.no_grad():
        for images, target in loader:
            if torch.cuda.is_available():
                images = images.cuda()
            output = model(images)
            features.append(output.cpu().numpy())
            labels.append(target.numpy())

    return np.concatenate(features, axis=0), np.concatenate(labels, axis=0)


def plot_tsne(features, labels, dataset_name, output_dir="visualize"):
    n_samples = features.shape[0]
    print(f"Running t-SNE on {n_samples} samples...")
    perplexity = max(1, min(30, (n_samples - 1) // 3))

    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    tsne_results = tsne.fit_transform(features)

    unique_labels = np.unique(labels)
    cmap = plt.get_cmap("tab10") if len(unique_labels) <= 10 else plt.get_cmap("tab20")

    per_label_dir = os.path.join(output_dir, "per_label")
    os.makedirs(per_label_dir, exist_ok=True)

    plt.figure(figsize=(12, 10))
    for i, label in enumerate(unique_labels):
        indices = labels == label
        plt.scatter(
            tsne_results[indices, 0],
            tsne_results[indices, 1],
            label=f"Class {label}",
            color=cmap(i),
            s=15,
            alpha=0.7,
        )
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5), markerscale=2)
    plt.title(f"t-SNE Visualization - {dataset_name}")
    plt.tight_layout()
    full_path = os.path.join(output_dir, "tsne_full.png")
    plt.savefig(full_path, dpi=300)
    plt.close()
    print(f"Saved combined plot to {full_path}")

    for i, target_label in enumerate(unique_labels):
        plt.figure(figsize=(10, 8))
        plt.scatter(
            tsne_results[labels != target_label, 0],
            tsne_results[labels != target_label, 1],
            c="lightgrey",
            s=5,
            alpha=0.2,
            label="Others",
        )
        idx = labels == target_label
        plt.scatter(
            tsne_results[idx, 0],
            tsne_results[idx, 1],
            color=cmap(i),
            s=20,
            alpha=0.8,
            label=f"Class {target_label}",
        )
        plt.title(f"Feature Distribution: Class {target_label}")
        plt.legend()
        plt.savefig(os.path.join(per_label_dir, f"class_{target_label}.png"), dpi=200)
        plt.close()

    print(f"Saved per-class plots to {per_label_dir}")


def main():
    opt = parse_option()
    loader = set_loader(opt)
    model = set_model(opt)
    features, labels = extract_features(loader, model)
    plot_tsne(features, labels, opt.dataset, output_dir=opt.output_dir)


if __name__ == "__main__":
    main()