import random
import os
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data
from torchvision import datasets
from torchvision import transforms
import numpy as np
import sys
import torch

# Adjust path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from dataset.data_loader import GetLoader
from models.model import CNNModel
from test import test

def main():
    print("🚀 Starting CPU Debug Training (Small Subset)...")
    
    source_dataset_name = 'MNIST'
    target_dataset_name = 'MNIST-M'
    # Use abspath relative to this script file to be robust
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_image_abs = os.path.join(base_dir, 'dataset', target_dataset_name)
    train_list_abs = os.path.join(target_image_abs, 'mnist_m_train_labels.txt')
    m_train_root_abs = os.path.join(target_image_abs, 'mnist_m_train')
    
    # Force CPU for this debug run
    device = torch.device("cpu")
    print(f"Using device: {device}")
    
    cudnn.benchmark = True
    lr = 1e-3
    batch_size = 32 # Smaller batch size for debug
    image_size = 28
    n_epoch = 10 
    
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

    # 1. Load Full Datasets
    full_dataset_source = datasets.MNIST(
        root=os.path.join(base_dir, 'dataset'),
        train=True,
        transform=img_transform_source,
        download=True
    )
    
    # Define paths
    target_image_abs = os.path.join(base_dir, 'dataset', target_dataset_name)
    train_list_abs = os.path.join(target_image_abs, 'mnist_m_train_labels.txt')
    m_train_root_abs = os.path.join(target_image_abs, 'mnist_m_train')

    full_dataset_target = GetLoader(
        data_root=m_train_root_abs,
        data_list=train_list_abs,
        transform=img_transform_target,
        train=True
    )
    
    # 2. Create Tiny Subsets (e.g., only 500 images each)
    # Using 500 images allows for fast CPU training to verify logic
    subset_indices = list(range(500))
    dataset_source = torch.utils.data.Subset(full_dataset_source, subset_indices)
    dataset_target = torch.utils.data.Subset(full_dataset_target, subset_indices)
    
    print(f"Dataset Size (Debug): Source={len(dataset_source)}, Target={len(dataset_target)}")

    dataloader_source = torch.utils.data.DataLoader(
        dataset=dataset_source,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0)

    dataloader_target = torch.utils.data.DataLoader(
        dataset=dataset_target,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0)

    # Load Model
    my_net = CNNModel().to(device)
    optimizer = optim.Adam(my_net.parameters(), lr=lr)
    loss_class = torch.nn.NLLLoss().to(device)
    loss_domain = torch.nn.NLLLoss().to(device)

    # Training Loop
    for epoch in range(n_epoch):
        len_dataloader = min(len(dataloader_source), len(dataloader_target))
        data_source_iter = iter(dataloader_source)
        data_target_iter = iter(dataloader_target)

        my_net.train()
        
        last_loss = 0
        for i in range(len_dataloader):
            p = float(i + epoch * len_dataloader) / n_epoch / len_dataloader
            alpha = 2. / (1. + np.exp(-10 * p)) - 1

            # Source
            try:
                s_img, s_label = next(data_source_iter)
            except StopIteration:
                data_source_iter = iter(dataloader_source)
                s_img, s_label = next(data_source_iter)
            
            # Target
            try:
                t_img, _ = next(data_target_iter)
            except StopIteration:
                data_target_iter = iter(dataloader_target)
                t_img, _ = next(data_target_iter)

            my_net.zero_grad()
            batch_size = len(s_label)

            s_img = s_img.to(device)
            s_label = s_label.to(device)
            t_img = t_img.to(device)
            domain_label = torch.zeros(batch_size).long().to(device)
            
            if s_img.shape[1] == 1:
                s_img = s_img.expand(batch_size, 3, image_size, image_size)
                
            class_output, domain_output, _ = my_net(input_data=s_img, alpha=alpha)
            err_s_label = loss_class(class_output, s_label)
            err_s_domain = loss_domain(domain_output, domain_label)

            domain_label = torch.ones(len(t_img)).long().to(device)
            if t_img.shape[1] == 1:
                t_img = t_img.expand(len(t_img), 3, image_size, image_size)
                
            _, domain_output, _ = my_net(input_data=t_img, alpha=alpha)
            err_t_domain = loss_domain(domain_output, domain_label)

            err = err_t_domain + err_s_domain + err_s_label
            err.backward()
            optimizer.step()
            last_loss = err.item()

        print(f'Epoch: {epoch} | Loss: {last_loss:.4f}')
        
    print("✅ Debug Training Finished!")

if __name__ == '__main__':
    main()

