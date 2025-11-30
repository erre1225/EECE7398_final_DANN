import os
import torch
import torch.backends.cudnn as cudnn
from torchvision import transforms
from torchvision import datasets
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import sys

# Adjust path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from dataset.data_loader import GetLoader

def visualize():
    model_root = os.path.join(os.path.dirname(__file__), '..', 'checkpoints')
    dataset_root = os.path.join(os.path.dirname(__file__), '..', 'dataset')
    
    # Load Model
    model_path = os.path.join(model_root, 'mnist_mnistm_model_epoch_current.pth')
    if not os.path.exists(model_path):
        print("Model not found! Please run main.py first.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    my_net = torch.load(model_path, map_location=device)
    my_net.eval()
    
    # Prepare Data
    batch_size = 200 # Take a subset for visualization
    image_size = 28
    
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

    # Source: MNIST Test
    source_set = datasets.MNIST(root=dataset_root, train=False, transform=img_transform_source, download=True)
    source_loader = DataLoader(source_set, batch_size=batch_size, shuffle=True)
    
    # Target: MNIST-M Test
    test_list = os.path.join(dataset_root, 'MNIST-M', 'mnist_m_test_labels.txt')
    m_test_root = os.path.join(dataset_root, 'MNIST-M', 'mnist_m_test')
    
    if os.path.exists(test_list):
        target_set = GetLoader(data_root=m_test_root, data_list=test_list, transform=img_transform_target, train=False)
    else:
        print("Using fake target data for visualization (MNIST Test as 3-channel)")
        target_set = datasets.MNIST(root=dataset_root, train=False, transform=transforms.Compose([
            transforms.Resize(image_size),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ]))
        
    target_loader = DataLoader(target_set, batch_size=batch_size, shuffle=True)
    
    # Extract Features
    print("Extracting features...")
    
    # Get one batch from each
    s_img, s_label = next(iter(source_loader))
    t_img, t_label = next(iter(target_loader))
    
    s_img = s_img.to(device)
    t_img = t_img.to(device)
    
    if s_img.shape[1] == 1:
        s_img = s_img.expand(s_img.shape[0], 3, image_size, image_size)
    if t_img.shape[1] == 1:
        t_img = t_img.expand(t_img.shape[0], 3, image_size, image_size)
        
    with torch.no_grad():
        _, _, s_feature = my_net(s_img, alpha=0)
        _, _, t_feature = my_net(t_img, alpha=0)
        
    s_feature = s_feature.cpu().numpy()
    t_feature = t_feature.cpu().numpy()
    
    # Combine
    combined_feature = np.concatenate((s_feature, t_feature), axis=0)
    # Labels: 0 for Source, 1 for Target
    domain_labels = np.concatenate((np.zeros(len(s_feature)), np.ones(len(t_feature))), axis=0)
    
    # t-SNE
    print("Running t-SNE...")
    tsne = TSNE(n_components=2, init='pca', learning_rate='auto', random_state=42)
    embedded = tsne.fit_transform(combined_feature)
    
    # Plot
    plt.figure(figsize=(10, 10))
    plt.scatter(embedded[domain_labels==0, 0], embedded[domain_labels==0, 1], c='r', label='Source (MNIST)', alpha=0.5)
    plt.scatter(embedded[domain_labels==1, 0], embedded[domain_labels==1, 1], c='b', label='Target (MNIST-M)', alpha=0.5)
    plt.legend()
    plt.title("t-SNE Visualization of Domain Adaptation Features")
    
    save_path = os.path.join(os.path.dirname(__file__), 'tsne_result.png')
    plt.savefig(save_path)
    print(f"Visualization saved to {save_path}")

if __name__ == '__main__':
    visualize()

