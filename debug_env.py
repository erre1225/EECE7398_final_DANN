import os
print(f"Current dir: {os.getcwd()}")
print(f"Files: {os.listdir('.')}")
if os.path.exists('dataset'):
    print(f"Dataset content: {os.listdir('dataset')}")

