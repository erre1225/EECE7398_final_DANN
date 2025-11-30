"""
Strict Paper Reproduction: Domain-Adversarial Training of Neural Networks (JMLR 2016)

This script follows the paper's specifications exactly:
- LeNet-like CNN architecture (NO Batch Normalization)
- SGD optimizer with lr=0.01, momentum=0.9, weight_decay=5e-4
- Learning Rate Decay: Inverse policy (lr = lr0 / (1 + alpha * p)^beta)
- λ (alpha) schedule: 2/(1+exp(-10*p)) - 1
- 100 epochs for full convergence
- Fixed random seed for reproducibility
"""

import random
import os
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data
from torchvision import datasets
from torchvision import transforms
import numpy as np
import sys
import argparse
import torch
import torch.nn as nn

# Adjust path to import from project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset.data_loader import GetLoader
# Import our modified model (No BN, Optional CBAM)
from models.model import CNNModel 

def optimizer_scheduler(optimizer, p):
    """
    Adjust the learning rate of optimizer
    :param p: progress ratio (0 to 1)
    """
    # Paper hyperparameters for LR decay
    lr_0 = 0.01
    alpha = 10
    beta = 0.75
    
    lr = lr_0 / (1 + alpha * p) ** beta
    
    # Update optimizer learning rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    
    return lr

def test_model(model, dataloader, device, dataset_name):
    """Evaluate model accuracy on a dataset."""
    model.eval()
    n_correct = 0
    n_total = 0
    
    with torch.no_grad():
        for data in dataloader:
            img, label = data
            img = img.to(device)
            label = label.to(device)
            
            if img.shape[1] == 1:
                img = img.expand(img.shape[0], 3, 28, 28)
            
            class_output, _, _ = model(img, alpha=0)
            pred = class_output.argmax(dim=1)
            n_correct += (pred == label).sum().item()
            n_total += img.size(0)
    
    accuracy = n_correct / n_total
    print(f'  {dataset_name} Accuracy: {accuracy:.4f} ({n_correct}/{n_total})')
    return accuracy


def main():
    parser = argparse.ArgumentParser(description='DANN Paper Reproduction')
    parser.add_argument('--n_epoch', type=int, default=100, help='Number of epochs')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--use_cbam', action='store_true', help='Enable CBAM (Innovation)')
    args = parser.parse_args()
    
    # Enable unbuffered output
    sys.stdout.reconfigure(line_buffering=True)
    
    print("=" * 60)
    print("  DANN Final Project Experiment")
    print("=" * 60)
    print(f"  Epochs: {args.n_epoch}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Random Seed: {args.seed}")
    print(f"  Mode: {'INNOVATION (CBAM)' if args.use_cbam else 'BASELINE (Strict Reproduction)'}")
    print("=" * 60)
    
    # Fixed seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_prefix = os.path.join(base_dir, 'dataset')
    checkpoint_prefix = os.path.join(base_dir, 'checkpoints')
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        cudnn.deterministic = True
        cudnn.benchmark = False
    
    # Hyperparameters
    batch_size = args.batch_size
    image_size = 28
    n_epoch = args.n_epoch
    
    # Data Transforms
    img_transform_source = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,), std=(0.5,))
    ])
    
    img_transform_target = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    ])
    
    # Datasets
    dataset_source_train = datasets.MNIST(
        root=data_prefix,
        train=True,
        transform=img_transform_source,
        download=True
    )
    
    dataset_source_test = datasets.MNIST(
        root=data_prefix,
        train=False,
        transform=img_transform_source,
        download=True
    )
    
    dataloader_source_train = torch.utils.data.DataLoader(
        dataset=dataset_source_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True
    )
    
    dataloader_source_test = torch.utils.data.DataLoader(
        dataset=dataset_source_test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # Target: MNIST-M
    target_image_root = os.path.join(data_prefix, 'MNIST-M')
    train_list = os.path.join(target_image_root, 'mnist_m_train_labels.txt')
    test_list = os.path.join(target_image_root, 'mnist_m_test_labels.txt')
    m_train_root = os.path.join(target_image_root, 'mnist_m_train')
    m_test_root = os.path.join(target_image_root, 'mnist_m_test')
    
    if os.path.exists(train_list):
        dataset_target_train = GetLoader(
            data_root=m_train_root,
            data_list=train_list,
            transform=img_transform_target,
            train=True
        )
    else:
        raise FileNotFoundError(f"MNIST-M train labels not found")
    
    if os.path.exists(test_list):
        dataset_target_test = GetLoader(
            data_root=m_test_root,
            data_list=test_list,
            transform=img_transform_target,
            train=False
        )
    else:
        print("Warning: MNIST-M test set not found")
        dataset_target_test = dataset_target_train
    
    dataloader_target_train = torch.utils.data.DataLoader(
        dataset=dataset_target_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True
    )
    
    dataloader_target_test = torch.utils.data.DataLoader(
        dataset=dataset_target_test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # ========== Model ==========
    # Use our modified CNNModel (with/without CBAM)
    model = CNNModel(use_cbam=args.use_cbam).to(device)
    print(f"\nModel Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # ========== Optimizer ==========
    # SGD with momentum and weight decay
    optimizer = optim.SGD(
        model.parameters(),
        lr=0.01, # Will be updated by scheduler
        momentum=0.9,
        weight_decay=5e-4
    )
    
    # Loss Functions
    loss_class = nn.NLLLoss()
    loss_domain = nn.NLLLoss()
    
    # ========== Training Loop ==========
    print("\n" + "=" * 60)
    print("  Starting Training...")
    print("=" * 60)
    
    best_target_acc = 0.0
    
    for epoch in range(n_epoch):
        model.train()
        
        len_dataloader = min(len(dataloader_source_train), len(dataloader_target_train))
        data_source_iter = iter(dataloader_source_train)
        data_target_iter = iter(dataloader_target_train)
        
        epoch_loss_class = 0.0
        epoch_loss_domain_s = 0.0
        epoch_loss_domain_t = 0.0
        
        for i in range(len_dataloader):
            # Calculate progress ratio p (0 to 1)
            p = float(i + epoch * len_dataloader) / (n_epoch * len_dataloader)
            
            # 1. Adjust Learning Rate (Inverse Decay)
            lr = optimizer_scheduler(optimizer, p)
            
            # 2. Adjust Lambda (alpha)
            alpha = 2. / (1. + np.exp(-10 * p)) - 1
            
            # Get data
            try:
                s_img, s_label = next(data_source_iter)
            except StopIteration:
                data_source_iter = iter(dataloader_source_train)
                s_img, s_label = next(data_source_iter)
            
            try:
                t_img, _ = next(data_target_iter)
            except StopIteration:
                data_target_iter = iter(dataloader_target_train)
                t_img, _ = next(data_target_iter)
            
            s_img = s_img.to(device)
            s_label = s_label.to(device)
            t_img = t_img.to(device)
            
            current_batch_size = s_img.size(0)
            
            # Domain labels
            domain_label_s = torch.zeros(current_batch_size).long().to(device)
            domain_label_t = torch.ones(t_img.size(0)).long().to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass - Source
            class_output, domain_output_s, _ = model(s_img, alpha=alpha)
            err_s_label = loss_class(class_output, s_label)
            err_s_domain = loss_domain(domain_output_s, domain_label_s)
            
            # Forward pass - Target
            _, domain_output_t, _ = model(t_img, alpha=alpha)
            err_t_domain = loss_domain(domain_output_t, domain_label_t)
            
            # Total loss
            total_loss = err_s_label + err_s_domain + err_t_domain
            
            # Backward
            total_loss.backward()
            optimizer.step()
            
            # Accumulate losses
            epoch_loss_class += err_s_label.item()
            epoch_loss_domain_s += err_s_domain.item()
            epoch_loss_domain_t += err_t_domain.item()
            
            if i % 100 == 0:
                print(f'Epoch [{epoch+1}/{n_epoch}] Iter [{i}/{len_dataloader}] '
                      f'lr={lr:.6f} alpha={alpha:.3f} '
                      f'L_cls={err_s_label.item():.4f} '
                      f'L_dom_s={err_s_domain.item():.4f} '
                      f'L_dom_t={err_t_domain.item():.4f}')
        
        # ========== Epoch Evaluation ==========
        avg_loss_class = epoch_loss_class / len_dataloader
        avg_loss_domain = (epoch_loss_domain_s + epoch_loss_domain_t) / len_dataloader
        
        print(f'\n--- Epoch {epoch+1}/{n_epoch} Summary ---')
        print(f'  Avg Class Loss: {avg_loss_class:.4f}')
        print(f'  Avg Domain Loss: {avg_loss_domain:.4f}')
        
        # Test
        source_acc = test_model(model, dataloader_source_test, device, 'Source (MNIST)')
        target_acc = test_model(model, dataloader_target_test, device, 'Target (MNIST-M)')
        
        # Save best model
        if target_acc > best_target_acc:
            best_target_acc = target_acc
            
            if not os.path.exists(checkpoint_prefix):
                os.makedirs(checkpoint_prefix)
                
            mode_name = 'cbam' if args.use_cbam else 'baseline'
            torch.save(model.state_dict(), os.path.join(checkpoint_prefix, f'dann_{mode_name}_best.pth'))
            print(f'  ★ New best target accuracy: {best_target_acc:.4f}')
        
        print()
    
    # ========== Final Results ==========
    print("=" * 60)
    print("  Training Complete!")
    print("=" * 60)
    print(f"  Mode: {'INNOVATION (CBAM)' if args.use_cbam else 'BASELINE (Strict Reproduction)'}")
    print(f"  Best Target (MNIST-M) Accuracy: {best_target_acc:.4f}")
    print("=" * 60)


if __name__ == '__main__':
    main()
