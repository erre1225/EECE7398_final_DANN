import torch
import torch.utils.data as data
from PIL import Image
import os

class GetLoader(data.Dataset):
    def __init__(self, data_root, data_list, transform=None, train=True):
        self.root = data_root
        self.transform = transform
        self.img_paths = []
        self.img_labels = []
        self.preloaded_data = None
        self.preloaded_labels = None

        # Check for pre-processed data first
        # Usually data_list is like ".../mnist_m_train_labels.txt"
        # processed path would be ".../dataset/processed/mnist_m_train.pt"
        
        dataset_dir = os.path.dirname(data_list) # should be dataset/mnist_m/
        split_name = 'train' if train else 'test'
        pt_path = os.path.join(os.path.dirname(dataset_dir), 'processed', f'mnist_m_{split_name}.pt')
        
        if os.path.exists(pt_path):
            print(f"⚡ Loading pre-processed data from {pt_path}...")
            self.preloaded_data, self.preloaded_labels = torch.load(pt_path)
            self.n_data = len(self.preloaded_data)
            return

        # Fallback to loading from disk
        if not os.path.exists(data_list):
            print(f"⚠️  Warning: Label file not found at {data_list}")
            self.n_data = 0
            return

        with open(data_list, 'r') as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                self.img_paths.append(parts[0])
                self.img_labels.append(int(parts[1]))
            
        self.n_data = len(self.img_paths)

    def __getitem__(self, item):
        # If preloaded
        if self.preloaded_data is not None:
            return self.preloaded_data[item], self.preloaded_labels[item]

        # If loading from disk
        img_path, label = self.img_paths[item], self.img_labels[item]
        full_path = os.path.join(self.root, img_path)
        
        try:
            imgs = Image.open(full_path).convert('RGB')
        except OSError:
            return self.__getitem__((item + 1) % self.n_data)

        if self.transform is not None:
            imgs = self.transform(imgs)

        return imgs, label

    def __len__(self):
        return self.n_data
