import os
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

def save_dataset(hf_dataset, split_name, output_dir, label_file):
    print(f"🚀 Processing {split_name}...")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    lines = []
    
    for idx, item in tqdm(enumerate(hf_dataset), total=len(hf_dataset)):
        image = item['image']
        label = item['label']
        
        img_name = f"{idx}.jpg"
        image.convert('RGB').save(os.path.join(output_dir, img_name))
        
        lines.append(f"{img_name} {label}")
        
    with open(label_file, 'w') as f:
        f.write('\n'.join(lines))
    print(f"✅ Saved {len(lines)} images to {output_dir}")

# Load from Hugging Face (will use mirror if env var set)
try:
    print("⏳ Loading dataset from Hugging Face (this may take a while)...")
    ds = load_dataset("Mike0307/MNIST-M")
    
    print("Dataset keys:", ds.keys())
    
    # Train set
    if 'train' in ds:
        save_dataset(ds['train'], 'train', 'dataset/MNIST-M/mnist_m_train', 'dataset/MNIST-M/mnist_m_train_labels.txt')
    
    # Test set
    if 'test' in ds:
        save_dataset(ds['test'], 'test', 'dataset/MNIST-M/mnist_m_test', 'dataset/MNIST-M/mnist_m_test_labels.txt')
        
except Exception as e:
    print(f"❌ Failed to load dataset: {e}")

