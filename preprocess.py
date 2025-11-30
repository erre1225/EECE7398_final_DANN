import os
import torch
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

DATA_ROOT = os.path.join(os.path.dirname(__file__), 'dataset', 'MNIST-M')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'dataset', 'processed')

def preprocess_mnist_m():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    image_size = 28
    # Using the same transform logic as in main.py
    # Note: We apply Normalize here, so when loading processed data, we should NOT apply it again.
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    ])

    splits = ['train', 'test']
    
    for split in splits:
        label_file = os.path.join(DATA_ROOT, f'mnist_m_{split}_labels.txt')
        img_dir = os.path.join(DATA_ROOT, f'mnist_m_{split}')
        
        if not os.path.exists(label_file):
            print(f"⚠️  Skipping {split}: Label file {label_file} not found.")
            continue
            
        print(f"🚀 Processing {split} set from {img_dir}...")
        
        with open(label_file, 'r') as f:
            lines = f.readlines()
            
        images = []
        labels = []
        
        for line in tqdm(lines, desc=f"Loading {split}"):
            line = line.strip()
            if not line: continue
            
            parts = line.split()
            img_name = parts[0]
            label = int(parts[1])
            
            img_path = os.path.join(img_dir, img_name)
            try:
                # Use context manager to ensure file is closed
                with Image.open(img_path) as img:
                    img = img.convert('RGB')
                    tensor = transform(img) # [3, 28, 28]
                    images.append(tensor)
                    labels.append(label)
            except Exception as e:
                # print(f"Error reading {img_name}: {e}")
                pass

        if images:
            print("📦 Stacking tensors...")
            images_tensor = torch.stack(images)
            labels_tensor = torch.LongTensor(labels)
            
            output_path = os.path.join(OUTPUT_DIR, f'mnist_m_{split}.pt')
            print(f"💾 Saving to {output_path}...")
            torch.save((images_tensor, labels_tensor), output_path)
            print(f"✅ Saved {split} data! Shape: {images_tensor.shape}")
        else:
            print(f"❌ No images found for {split}.")

if __name__ == '__main__':
    preprocess_mnist_m()








