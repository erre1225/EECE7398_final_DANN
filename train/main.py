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
import torch.nn.functional as F

# Adjust path to import from project root
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from dataset.data_loader import GetLoader
from models.model import CNNModel
from test import test

# Define Entropy Loss Function
def entropy_loss(logits):
    # logits: [Batch, C]
    p = F.softmax(logits, dim=1)
    # epsilon to avoid log(0)
    epsilon = 1e-5
    return -(p * torch.log(p + epsilon)).sum(dim=1).mean()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--use_entropy', action='store_true', help='Enable Entropy Minimization Loss')
    args = parser.parse_args()
    
    if args.use_entropy:
        print("🔥 FEATURE ENABLED: Entropy Minimization (Novel Contribution)")
    
    source_dataset_name = 'MNIST'
    target_dataset_name = 'MNIST-M'
    source_image_root = os.path.join('..', 'dataset', source_dataset_name)
    target_image_root = os.path.join('..', 'dataset', target_dataset_name)
    model_root = os.path.join('..', 'checkpoints')
    
    # Environment
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    print(f"Using device: {device}")
    
    cudnn.benchmark = True
    lr = 1e-3
    batch_size = 128
    image_size = 28
    n_epoch = 10 # Increased slightly for better convergence
    
    manual_seed = random.randint(1, 10000)
    random.seed(manual_seed)
    torch.manual_seed(manual_seed)
    if cuda:
        torch.cuda.manual_seed(manual_seed)

    # Transform
    img_transform_source = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.1307,), std=(0.3081,))
    ])

    img_transform_target = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    ])

    # Dataset: Source (MNIST)
    dataset_source = datasets.MNIST(
        root='../dataset',
        train=True,
        transform=img_transform_source,
        download=True
    )

    dataloader_source = torch.utils.data.DataLoader(
        dataset=dataset_source,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0) # 0 for stability in this env

    # Dataset: Target (MNIST-M)
    # Check if MNIST-M exists, otherwise warn
    train_list = os.path.join(target_image_root, 'mnist_m_train_labels.txt')
    m_train_root = os.path.join(target_image_root, 'mnist_m_train')
    
    # Check if test labels exist, otherwise use train set split or fallback
    test_list = os.path.join(target_image_root, 'mnist_m_test_labels.txt')
    m_test_root = os.path.join(target_image_root, 'mnist_m_test')
    
    if os.path.exists(train_list) and os.path.getsize(train_list) > 0:
        print(f"Loading MNIST-M Train from {train_list}")
        dataset_target = GetLoader(
            data_root=m_train_root,
            data_list=train_list,
            transform=img_transform_target,
            train=True
        )
    else:
        print("⚠️  MNIST-M dataset not found! Please download it.")
        print("   FALLBACK: Using MNIST Test set as Target (FOR DEBUGGING ONLY).")
        # Fallback to MNIST test set but with 3 channels to simulate domain shift structurally
        dataset_target = datasets.MNIST(
            root='../dataset',
            train=False,
            transform=transforms.Compose([
                transforms.Resize(image_size),
                transforms.Grayscale(num_output_channels=3), # Make it 3 channels
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
            ]),
            download=True
        )

    dataloader_target = torch.utils.data.DataLoader(
        dataset=dataset_target,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0) # 0 for stability in this env

    # Load Model
    my_net = CNNModel().to(device)

    # Optimizer
    optimizer = optim.Adam(my_net.parameters(), lr=lr)

    loss_class = torch.nn.NLLLoss().to(device)
    loss_domain = torch.nn.NLLLoss().to(device)

    # Training
    best_acc = 0.0
    
    for epoch in range(n_epoch):
        len_dataloader = min(len(dataloader_source), len(dataloader_target))
        data_source_iter = iter(dataloader_source)
        data_target_iter = iter(dataloader_target)

        my_net.train()
        
        for i in range(len_dataloader):
            p = float(i + epoch * len_dataloader) / n_epoch / len_dataloader
            alpha = 2. / (1. + np.exp(-10 * p)) - 1

            # Source Data
            try:
                data_source = next(data_source_iter)
            except StopIteration:
                data_source_iter = iter(dataloader_source)
                data_source = next(data_source_iter)
                
            s_img, s_label = data_source
            
            # Target Data
            try:
                data_target = next(data_target_iter)
            except StopIteration:
                data_target_iter = iter(dataloader_target)
                data_target = next(data_target_iter)
                
            t_img, _ = data_target

            # Setup Batch
            my_net.zero_grad()
            batch_size = len(s_label)

            s_img = s_img.to(device)
            s_label = s_label.to(device)
            t_img = t_img.to(device)
            
            # Domain Labels
            domain_label = torch.zeros(batch_size).long().to(device)
            
            # Forward Source
            # MNIST is 1 channel, need to expand to 3 for the model
            if s_img.shape[1] == 1:
                s_img = s_img.expand(batch_size, 3, image_size, image_size)
                
            class_output, domain_output, _ = my_net(input_data=s_img, alpha=alpha)
            err_s_label = loss_class(class_output, s_label)
            err_s_domain = loss_domain(domain_output, domain_label)

            # Forward Target
            domain_label = torch.ones(len(t_img)).long().to(device)
            
            # Ensure target is 3 channels
            if t_img.shape[1] == 1:
                t_img = t_img.expand(len(t_img), 3, image_size, image_size)
                
            # For Target, we might need class_output for Entropy!
            # Original DANN only uses domain_output for target
            class_output_target, domain_output, _ = my_net(input_data=t_img, alpha=alpha)
            err_t_domain = loss_domain(domain_output, domain_label)
            
            # --- Contribution: Entropy Minimization ---
            err_entropy = 0
            if args.use_entropy:
                # Weight for entropy loss (lambda)
                gamma = 0.1
                err_entropy = gamma * entropy_loss(class_output_target)

            # Backprop
            err = err_t_domain + err_s_domain + err_s_label + err_entropy
            err.backward()
            optimizer.step()

            if i % 100 == 0:
                log_msg = (f'Epoch: {epoch} [{i}/{len_dataloader}] '
                           f'Loss Class: {err_s_label.item():.4f} '
                           f'Loss Domain S: {err_s_domain.item():.4f} '
                           f'Loss Domain T: {err_t_domain.item():.4f}')
                if args.use_entropy:
                     log_msg += f' Entropy: {err_entropy.item():.4f}'
                print(log_msg)

        # Save and Test
        if not os.path.exists(model_root):
            os.makedirs(model_root)
        
        # Save current epoch
        torch.save(my_net, os.path.join(model_root, 'mnist_mnistm_model_epoch_current.pth'))
        
        print(f"\nEvaluating Epoch {epoch}...")
        test(source_dataset_name, epoch, model=my_net)
        test(target_dataset_name, epoch, model=my_net)

    print('Training Done!')

if __name__ == '__main__':
    main()
