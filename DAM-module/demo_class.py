import os
import argparse
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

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
        # print(features)

        b, _ = features.shape
        # features = features.mean(0).unsqueeze(0)
        # print(self.fc(features).expand(b, -1))
        # print(self.fc(features))
        return self.fc(features) #.expand(b, -1)

# --- 2. Custom Dataset đọc thư mục ảnh thô ---
class RawImageFolder(torch.utils.data.Dataset):
    def __init__(self, folder_path, transform=None):
        self.folder_path = folder_path
        # Chỉ quét các file có định dạng ảnh phổ biến
        valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff')
        self.image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(valid_extensions)]
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.folder_path, img_name)
        
        # Mở ảnh và chuyển về RGB đề phòng ảnh dạng Grayscale hoặc RGBA
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, img_name

def parse_option():
    parser = argparse.ArgumentParser('Inference on Raw Folder')
    parser.add_argument('--batch_size', type=int, default=32, help='Giảm batch_size xuống một chút để dễ theo dõi')
    parser.add_argument('--model', type=str, default='resnet50')
    parser.add_argument('--data_folder', type=str, required=True, help='Đường dẫn tới thư mục chứa ảnh thô')
    parser.add_argument('--n_cls', type=int, default=7, help='Số lượng class')
    parser.add_argument('--ckpt', type=str, required=True, help='Đường dẫn file trọng số .pth')
    
    return parser.parse_args()

def main():
    opt = parse_option()

    # !!! LƯU Ý QUAN TRỌNG !!!
    # Vì thư mục ảnh thô không tự suy ra được tên class như ImageFolder, 
    # bạn cần điền chính xác thứ tự tên của 7 class tương ứng với lúc bạn train model ở đây:
    class_names = ['dark', 'haze', 'rain', 'motion', 'defocus' , 'sharp']

    # --- Chuẩn bị Transform ---
    normalize = transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2675, 0.2565, 0.2761))
    val_transform = transforms.Compose([
        # transforms.Resize(256),
        # transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])

    # --- Khởi tạo Dataset & DataLoader mới ---
    dataset = RawImageFolder(opt.data_folder, transform=val_transform)
    if len(dataset) == 0:
        print(f"⚠️ Không tìm thấy file ảnh hợp lệ nào trong thư mục: {opt.data_folder}")
        return
        
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=opt.batch_size, shuffle=False, 
        num_workers=4, pin_memory=True
    )
    print(f"==> Đã tìm thấy {len(dataset)} ảnh để tiến hành dự đoán.")

    # --- Load Model ---
    model = LinearClassifier(name=opt.model, num_classes=opt.n_cls)
    print(f"==> Loading model weights từ: {opt.ckpt}")
    checkpoint = torch.load(opt.ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint, strict=True)
    
    model = model.cuda()
    model.eval() 

    # --- Chạy dự đoán và in kết quả ---
    print("\n" + "="*60)
    print(f"{'TÊN FILE MÁY ẢNH':<40} | {'NHÃN DỰ ĐOÁN'}")
    print("="*60)

    with torch.no_grad():
        for images, filenames in loader:
            images = images.cuda(non_blocking=True)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            # Chuyển kết quả sang CPU để đọc
            preds = preds.cpu().numpy()

            # In ra màn hình kết quả của từng ảnh trong batch hiện tại
            for fname, pred_idx in zip(filenames, preds):
                # Phòng trường hợp mảng class_names bị thiếu phần tử
                pred_label = class_names[pred_idx] if pred_idx < len(class_names) else f"Index_{pred_idx}"
                print(f"{fname:<40} | {pred_label}")

    print("-"*60)
    print("==> Hoàn thành dự đoán toàn bộ thư mục!")

if __name__ == '__main__':
    main()