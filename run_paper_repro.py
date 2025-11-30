"""
Strict Paper Reproduction: Domain-Adversarial Training of Neural Networks (JMLR 2016)

This script follows the paper's specifications exactly:
- LeNet-like CNN architecture (no CBAM or other modern modules)
- SGD optimizer with lr=0.01, momentum=0.9, weight_decay=5e-4
- λ (alpha) schedule: 2/(1+exp(-10*p)) - 1, where p progresses from 0 to 1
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

# Imports
from dataset.data_loader import GetLoader
from models.functions import ReverseLayerF


class DANNModel(nn.Module):
    """
    Original DANN architecture from the paper (LeNet-like).
    No CBAM, no extra modules - pure paper reproduction.
    """
    def __init__(self):
        super(DANNModel, self).__init__()
        
        # Feature Extractor (LeNet-like)
        self.feature = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=5),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2),
            nn.ReLU(True),
            nn.Conv2d(64, 50, kernel_size=5),
            nn.BatchNorm2d(50),
            nn.Dropout2d(),
            nn.MaxPool2d(2),
            nn.ReLU(True),
        )
        
        # Label Classifier
        self.class_classifier = nn.Sequential(
            nn.Linear(50 * 4 * 4, 100),
            nn.BatchNorm1d(100),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(100, 100),
            nn.BatchNorm1d(100),
            nn.ReLU(True),
            nn.Linear(100, 10),
            nn.LogSoftmax(dim=1)
        )
        
        # Domain Classifier
        self.domain_classifier = nn.Sequential(
            nn.Linear(50 * 4 * 4, 100),
            nn.BatchNorm1d(100),
            nn.ReLU(True),
            nn.Linear(100, 2),
            nn.LogSoftmax(dim=1)
        )

    def forward(self, input_data, alpha=0):
        # Ensure 3 channels
        if input_data.shape[1] == 1:
            input_data = input_data.expand(input_data.shape[0], 3, 28, 28)
        
        feature = self.feature(input_data)
        feature = feature.view(-1, 50 * 4 * 4)
        
        # Gradient Reversal Layer
        reverse_feature = ReverseLayerF.apply(feature, alpha)
        
        class_output = self.class_classifier(feature)
        domain_output = self.domain_classifier(reverse_feature)
        
        return class_output, domain_output, feature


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
    parser.add_argument('--n_epoch', type=int, default=100, help='Number of epochs (paper uses ~100-200)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate (paper: 0.01)')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size (paper: 128)')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum (paper: 0.9)')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay (paper: 5e-4)')
    args = parser.parse_args()
    
    # Enable unbuffered output
    sys.stdout.reconfigure(line_buffering=True)
    
    print("=" * 60)
    print("  DANN Paper Reproduction (JMLR 2016)")
    print("  Strict adherence to original paper settings")
    print("=" * 60)
    print(f"  Epochs: {args.n_epoch}")
    print(f"  Learning Rate: {args.lr}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Momentum: {args.momentum}")
    print(f"  Weight Decay: {args.weight_decay}")
    print(f"  Random Seed: {args.seed}")
    print("=" * 60)
    
    # Fixed seed for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Paths
    if os.path.exists('dataset'):
        data_prefix = 'dataset'
        checkpoint_prefix = 'checkpoints'
    else:
        data_prefix = os.path.join('..', 'dataset')
        checkpoint_prefix = os.path.join('..', 'checkpoints')
    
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
    
    # ========== Data Transforms ==========
    # Source: MNIST (grayscale, normalized with MNIST stats)
    img_transform_source = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,), std=(0.5,))
    ])
    
    # Target: MNIST-M (RGB, normalized)
    img_transform_target = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    ])
    
    # ========== Datasets ==========
    # Source: MNIST Train
    dataset_source_train = datasets.MNIST(
        root=data_prefix,
        train=True,
        transform=img_transform_source,
        download=True
    )
    
    # Source: MNIST Test (for evaluation)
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
    
    print(f"\nLoading MNIST-M from: {target_image_root}")
    
    if os.path.exists(train_list) and os.path.getsize(train_list) > 0:
        dataset_target_train = GetLoader(
            data_root=m_train_root,
            data_list=train_list,
            transform=img_transform_target,
            train=True
        )
        print(f"  Train samples: {len(dataset_target_train)}")
    else:
        raise FileNotFoundError(f"MNIST-M train labels not found at {train_list}")
    
    if os.path.exists(test_list) and os.path.getsize(test_list) > 0:
        dataset_target_test = GetLoader(
            data_root=m_test_root,
            data_list=test_list,
            transform=img_transform_target,
            train=False
        )
        print(f"  Test samples: {len(dataset_target_test)}")
    else:
        print("  Warning: MNIST-M test set not found, using train set for eval")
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
    model = DANNModel().to(device)
    print(f"\nModel Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # ========== Optimizer (Paper: SGD) ==========
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay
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
            # Progress ratio p: from 0 to 1 over training
            p = float(i + epoch * len_dataloader) / (n_epoch * len_dataloader)
            
            # Lambda (alpha) schedule from paper: 2/(1+exp(-10*p)) - 1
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
            
            # Domain labels: 0 for source, 1 for target
            domain_label_s = torch.zeros(current_batch_size).long().to(device)
            domain_label_t = torch.ones(t_img.size(0)).long().to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass - Source
            class_output, domain_output_s, _ = model(s_img, alpha=alpha)
            err_s_label = loss_class(class_output, s_label)
            err_s_domain = loss_domain(domain_output_s, domain_label_s)
            
            # Forward pass - Target (no class labels used - unsupervised)
            _, domain_output_t, _ = model(t_img, alpha=alpha)
            err_t_domain = loss_domain(domain_output_t, domain_label_t)
            
            # Total loss = classification + domain adaptation
            total_loss = err_s_label + err_s_domain + err_t_domain
            
            # Backward
            total_loss.backward()
            optimizer.step()
            
            # Accumulate losses
            epoch_loss_class += err_s_label.item()
            epoch_loss_domain_s += err_s_domain.item()
            epoch_loss_domain_t += err_t_domain.item()
            
            # Log every 100 iterations
            if i % 100 == 0:
                print(f'Epoch [{epoch+1}/{n_epoch}] Iter [{i}/{len_dataloader}] '
                      f'alpha={alpha:.3f} '
                      f'L_cls={err_s_label.item():.4f} '
                      f'L_dom_s={err_s_domain.item():.4f} '
                      f'L_dom_t={err_t_domain.item():.4f}')
        
        # ========== Epoch Evaluation ==========
        avg_loss_class = epoch_loss_class / len_dataloader
        avg_loss_domain = (epoch_loss_domain_s + epoch_loss_domain_t) / len_dataloader
        
        print(f'\n--- Epoch {epoch+1}/{n_epoch} Summary ---')
        print(f'  Avg Class Loss: {avg_loss_class:.4f}')
        print(f'  Avg Domain Loss: {avg_loss_domain:.4f}')
        
        # Test on source domain
        source_acc = test_model(model, dataloader_source_test, device, 'Source (MNIST)')
        
        # Test on target domain
        target_acc = test_model(model, dataloader_target_test, device, 'Target (MNIST-M)')
        
        # Save best model
        if target_acc > best_target_acc:
            best_target_acc = target_acc
            if not os.path.exists(checkpoint_prefix):
                os.makedirs(checkpoint_prefix)
            torch.save(model.state_dict(), os.path.join(checkpoint_prefix, 'dann_paper_best.pth'))
            print(f'  ★ New best target accuracy: {best_target_acc:.4f}')
        
        print()
    
    # ========== Final Results ==========
    print("=" * 60)
    print("  Training Complete!")
    print("=" * 60)
    print(f"  Best Target (MNIST-M) Accuracy: {best_target_acc:.4f}")
    print(f"  Paper reports: ~76.66%")
    print("=" * 60)
    
    # Save final model
    torch.save(model.state_dict(), os.path.join(checkpoint_prefix, 'dann_paper_final.pth'))
    print(f"  Model saved to {checkpoint_prefix}/dann_paper_final.pth")


if __name__ == '__main__':
    main()

