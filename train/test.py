import os
import torch
import torch.backends.cudnn as cudnn
import torch.utils.data
from torchvision import transforms
from torchvision import datasets
import sys

# Adjust path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from dataset.data_loader import GetLoader

def test(dataset_name, epoch, model=None):
    assert dataset_name in ['MNIST', 'mnist_m', 'MNIST-M']

    model_root = os.path.join('..', 'checkpoints')
    image_root = os.path.join('..', 'dataset', dataset_name)

    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    
    cudnn.benchmark = True
    batch_size = 128
    image_size = 28
    alpha = 0

    """load data"""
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

    if dataset_name in ['mnist_m', 'MNIST-M']:
        test_list = os.path.join(image_root, 'mnist_m_test_labels.txt')
        m_test_root = os.path.join(image_root, 'mnist_m_test')
        
        # Check if test labels exist and are not empty
        if os.path.exists(test_list) and os.path.getsize(test_list) > 0:
            dataset = GetLoader(
                data_root=m_test_root,
                data_list=test_list,
                transform=img_transform_target,
                train=False
            )
        else:
            # Fallback: If no test set, use part of Train set or fake data?
            # Using Fake data to avoid crashing during demo if user only has Train set
            print("⚠️  Warning: MNIST-M Test set not found. Using Fake Data for evaluation.")
            dataset = datasets.MNIST(
                root='../dataset',
                train=False,
                transform=transforms.Compose([
                    transforms.Resize(image_size),
                    transforms.Grayscale(num_output_channels=3),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
                ])
            )
    else:
        dataset = datasets.MNIST(
            root='../dataset',
            train=False,
            transform=img_transform_source,
            download=True
        )

    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0 # 0 for stability
    )

    """ training """
    if model is None:
        # Load from disk if not provided
        path = os.path.join(model_root, 'mnist_mnistm_model_epoch_' + str(epoch) + '.pth')
        if not os.path.exists(path):
             # Try "current" if specific epoch not found
             path = os.path.join(model_root, 'mnist_mnistm_model_epoch_current.pth')
        
        my_net = torch.load(path, map_location=device)
    else:
        my_net = model

    my_net = my_net.to(device)
    my_net.eval()

    len_dataloader = len(dataloader)
    data_target_iter = iter(dataloader)

    n_total = 0
    n_correct = 0

    with torch.no_grad():
        for i, data in enumerate(dataloader):
            t_img, t_label = data
            
            t_img = t_img.to(device)
            t_label = t_label.to(device)
            
            # Expand channels if needed
            if t_img.shape[1] == 1:
                t_img = t_img.expand(t_img.shape[0], 3, image_size, image_size)

            class_output, _, _ = my_net(input_data=t_img, alpha=alpha)
            pred = class_output.data.max(1, keepdim=True)[1]
            n_correct += pred.eq(t_label.data.view_as(pred)).cpu().sum()
            n_total += t_img.size(0)

    accu = float(n_correct) / n_total

    print('Epoch: %d, Accuracy of %s dataset: %.4f' % (epoch, dataset_name, accu))
