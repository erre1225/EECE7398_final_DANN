import os
import requests
from tqdm import tqdm

def download_file(url, filename):
    print(f"⬇️ Downloading {filename} from {url}...")
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        total_size = int(response.headers.get('content-length', 0))
        
        with open(filename, 'wb') as f, tqdm(
            desc=filename,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for data in response.iter_content(chunk_size=1024):
                size = f.write(data)
                bar.update(size)
        print(f"✅ Downloaded {filename}")
    except Exception as e:
        print(f"❌ Failed to download {filename}: {e}")

# Use hf-mirror.com for reliable access in China
base_url = "https://hf-mirror.com/datasets/Mike0307/MNIST-M/resolve/main"
files = [
    "train-00000-of-00001-571b6b1e2c195186.parquet",
    "test-00000-of-00001-ba3ad971b105ff65.parquet"
]

output_dir = "dataset"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

for file in files:
    url = f"{base_url}/{file}?download=true"
    save_path = os.path.join(output_dir, file)
    
    if os.path.exists(save_path) and os.path.getsize(save_path) > 0:
        print(f"ℹ️ {file} already exists, checking if it needs redownload...")
        # Optional: check size, but for now assuming if user asks, we might want to overwrite or keep
        # Let's overwrite to be safe since previous downloads were corrupted
        os.remove(save_path)
    
    download_file(url, save_path)

