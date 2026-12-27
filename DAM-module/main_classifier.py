from __future__ import print_function

import os
import sys
import argparse
import time
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torchvision import transforms, datasets

from util import AverageMeter, accuracy
from util import adjust_learning_rate, set_optimizer
from networks.dwt_no_merge_new import model_dict 

# --- Model Definition ---
class LinearClassifier(nn.Module):
    def __init__(self, name='resnet50', num_classes=7):
        super(LinearClassifier, self).__init__()
        model_fun, feat_dim = model_dict[name]
        self.encoder = model_fun()
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        # Đóng băng encoder ở mức forward để tiết kiệm bộ nhớ
        with torch.no_grad():
            features = self.encoder(x)
        
        return self.fc(features)

def parse_option():
    parser = argparse.ArgumentParser('Downstream Linear Probing')

    parser.add_argument('--print_freq', type=int, default=10)
    parser.add_argument('--save_freq', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=100)
    
    # Optimization
    parser.add_argument('--learning_rate', type=float, default=0.1)
    parser.add_argument('--lr_decay_epochs', type=str, default='60,75,90')
    parser.add_argument('--lr_decay_rate', type=float, default=0.2)
    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--cosine', action='store_true', help='Sử dụng cosine annealing')

    # Model/Dataset
    parser.add_argument('--model', type=str, default='resnet50')
    parser.add_argument('--dataset', type=str, default='path', choices=['cifar10', 'cifar100', 'path'])
    parser.add_argument('--data_folder', type=str, default=None, help='Đường dẫn gốc chứa dataset')
    parser.add_argument('--n_cls', type=int, default=7, help='Số lượng lớp downstream')
    
    # Checkpoint
    parser.add_argument('--ckpt', type=str, required=True, help='Đường dẫn file .pth của SupCon')

    opt = parser.parse_args()
    opt.lr_decay_epochs = [int(it) for it in opt.lr_decay_epochs.split(',')]
    opt.model_name = f'Linear_{opt.dataset}_{opt.model}_lr_{opt.learning_rate}'
    opt.save_folder = os.path.join('./save/Linear', opt.model_name)
    
    if not os.path.isdir(opt.save_folder):
        os.makedirs(opt.save_folder)
    return opt

def set_loader(opt):
    normalize = transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2675, 0.2565, 0.2761))
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(size=224, scale=(0.2, 1.)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])

    if opt.dataset == 'path':
        # Sửa lại logic đường dẫn: giả sử cấu trúc là data_folder/train và data_folder/val
        train_set = os.path.join(opt.data_folder, 'train')
        val_set = os.path.join(opt.data_folder, 'small_val')
        
        train_dataset = datasets.ImageFolder(root=train_set, transform=train_transform)
        val_dataset = datasets.ImageFolder(root=val_set, transform=val_transform)
    else:
        # Giữ nguyên cho CIFAR nếu cần
        pass

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=opt.batch_size, shuffle=True, 
        num_workers=4, pin_memory=True)
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=64, shuffle=False, 
        num_workers=4, pin_memory=True)
        
    return train_loader, val_loader

def set_model(opt):
    model = LinearClassifier(name=opt.model, num_classes=opt.n_cls)
    criterion = nn.CrossEntropyLoss()

    print(f"==> Loading SupCon weights từ: {opt.ckpt}")
    ckpt = torch.load(opt.ckpt, map_location='cpu')
    state_dict = ckpt['model']
    
    # Lọc trọng số encoder và xử lý module. từ DataParallel
    encoder_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('encoder.') or k.startswith('module.encoder.'):
            k = k.replace('module.', '')
            encoder_state_dict[k] = v
            
    # Load vào model (strict=False vì model mới có thêm lớp fc)
    model.load_state_dict(encoder_state_dict, strict=False)
    
    # Khóa Encoder hoàn toàn
    for param in model.encoder.parameters():
        param.requires_grad = False

    if torch.cuda.is_available():
        print("Load to cuda!")
        model = model.cuda()
        criterion = criterion.cuda()
        cudnn.benchmark = True

    return model, criterion

def train(train_loader, model, criterion, optimizer, epoch, opt):
    # Đảm bảo Encoder luôn ở eval mode (quan trọng cho BatchNorm)
    model.eval()
    model.fc.train() 

    losses = AverageMeter()
    top1 = AverageMeter()

    for idx, (images, labels) in enumerate(train_loader):
        images = images.cuda(non_blocking=True)
        labels = labels.cuda(non_blocking=True)

        output = model(images)
        loss = criterion(output, labels)

        acc1, _ = accuracy(output, labels, topk=(1, 5 if opt.n_cls >= 5 else (1,)))
        losses.update(loss.item(), labels.size(0))
        top1.update(acc1[0], labels.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (idx + 1) % opt.print_freq == 0:
            print(f'Train: [{epoch}][{idx + 1}/{len(train_loader)}]\t'
                  f'Loss {losses.val:.3f} ({losses.avg:.3f})\t'
                  f'Acc@1 {top1.val:.3f} ({top1.avg:.3f})')
            sys.stdout.flush()

    return losses.avg, top1.avg

def validate(val_loader, model, criterion, opt):
    model.eval()
    top1 = AverageMeter()

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)
            output = model(images)
            acc1, _ = accuracy(output, labels, topk=(1, 5 if opt.n_cls >= 5 else (1,)))
            top1.update(acc1[0], labels.size(0))

    return top1.avg

def main():
    opt = parse_option()
    train_loader, val_loader = set_loader(opt)
    model, criterion = set_model(opt)
    
    # Chỉ truyền model.fc vào optimizer để tối ưu duy nhất lớp Linear cuối
    optimizer = set_optimizer(opt, model.fc)

    print("==> Bắt đầu huấn luyện Downstream...")
    for epoch in range(1, opt.epochs + 1):
        adjust_learning_rate(opt, optimizer, epoch)

        time1 = time.time()
        loss, acc = train(train_loader, model, criterion, optimizer, epoch, opt)
        time2 = time.time()
        print(f'Epoch {epoch}, Time {time2 - time1:.2f}s, Loss {loss:.3f}, Train Acc {acc:.2f}')

        if epoch % 5 == 0:
            val_acc = validate(val_loader, model, criterion, opt)
            print(f'==> [VAL] Epoch {epoch} - Acc@1: {val_acc:.2f}')

    # Lưu kết quả
    save_file = os.path.join(opt.save_folder, 'last.pth')
    torch.save(model.state_dict(), save_file)

if __name__ == '__main__':
    main()