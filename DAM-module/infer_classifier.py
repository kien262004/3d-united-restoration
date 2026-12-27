import os
import argparse
import torch
import torch.nn as nn
from torchvision import transforms, datasets
import numpy as np
import matplotlib.pyplot as plt

# Thay đổi ở đây: Thêm ConfusionMatrixDisplay, bỏ seaborn
from sklearn.metrics import classification_report, confusion_matrix, f1_score, ConfusionMatrixDisplay

from networks.dwt_no_merge_new import model_dict 

# --- 1. Model Definition ---
class LinearClassifier(nn.Module):
    def __init__(self, name='resnet50', num_classes=7):
        super(LinearClassifier, self).__init__()
        model_fun, feat_dim = model_dict[name]
        self.encoder = model_fun()
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        features = self.encoder(x)
        return self.fc(features)

def parse_option():
    parser = argparse.ArgumentParser('Inference & Evaluation')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--model', type=str, default='resnet50')
    parser.add_argument('--data_folder', type=str, required=True, help='Đường dẫn tới thư mục chứa val data')
    parser.add_argument('--n_cls', type=int, default=7, help='Số lượng class')
    parser.add_argument('--ckpt', type=str, required=True, help='Đường dẫn file .pth')
    parser.add_argument('--save_dir', type=str, default='./eval_results')
    
    return parser.parse_args()

def get_val_loader(opt):
    normalize = transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2675, 0.2565, 0.2761))
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])

    val_dir = os.path.join(opt.data_folder) 
    val_dataset = datasets.ImageFolder(root=val_dir, transform=val_transform)
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=opt.batch_size, shuffle=False, 
        num_workers=4, pin_memory=True)
    
    return val_loader, val_dataset.classes

def main():
    opt = parse_option()
    os.makedirs(opt.save_dir, exist_ok=True)

    val_loader, class_names = get_val_loader(opt)
    print(f"==> Đã tải tập Validation với {len(val_loader.dataset)} ảnh. Classes: {class_names}")

    model = LinearClassifier(name=opt.model, num_classes=opt.n_cls)
    print(f"==> Loading model weights từ: {opt.ckpt}")
    
    checkpoint = torch.load(opt.ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint, strict=True)
    
    model = model.cuda()
    model.eval() 

    all_preds = []
    all_labels = []

    print("==> Bắt đầu chạy Inference...")
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # --- ĐÁNH GIÁ ---
    print("\n" + "="*50)
    print("CLASSIFICATION REPORT")
    print("="*50)
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    print(report)

    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    print(f"==> Macro F1-Score: {macro_f1:.4f}")

    # --- VẼ CONFUSION MATRIX CHỈ BẰNG MATPLOTLIB & SKLEARN ---
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    
    # Tạo figure lớn để chữ không bị đè lên nhau
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # values_format='d' để hiển thị số nguyên, không bị nhảy sang số khoa học (1e1)
    disp.plot(cmap=plt.cm.Blues, ax=ax, xticks_rotation=45, values_format='d')
    
    plt.title('Confusion Matrix', fontsize=15)
    plt.tight_layout()

    save_path = os.path.join(opt.save_dir, 'confusion_matrix.png')
    plt.savefig(save_path, dpi=300)
    print(f"\n==> Đã lưu biểu đồ Confusion Matrix tại: {save_path}")

if __name__ == '__main__':
    main()