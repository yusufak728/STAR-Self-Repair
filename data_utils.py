"""Datasets, logging and plotting helpers."""

import math
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torchvision
import torchvision.transforms as T


# per-channel mean and std of each dataset
STATS = {
    'CIFAR10': ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    'CIFAR100': ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}
NUM_CLASSES = {'MNIST': 10, 'CIFAR10': 10, 'CIFAR100': 100}


def get_datasets(task, data_aug=False, norm_scale=3.0, root='.'):
    """Return (train_set, test_set). CIFAR inputs are normalized by
    norm_scale * std, so norm_scale = 3 gives the 3*std scaling of Laborieux et al."""
    if task == 'MNIST':
        transform = T.Compose([T.ToTensor(), T.Normalize(mean=(0.0,), std=(1.0,))])
        train = torchvision.datasets.MNIST(f'{root}/mnist_pytorch', train=True, transform=transform, download=True)
        test = torchvision.datasets.MNIST(f'{root}/mnist_pytorch', train=False, transform=transform, download=True)
        return train, test

    mean, std = STATS[task]
    normalize = T.Normalize(mean=mean, std=tuple(norm_scale * s for s in std))
    print(f'[NORM] task={task} norm_scale={norm_scale}')
    augment = [T.RandomHorizontalFlip(0.5),
               T.RandomCrop(size=[32, 32], padding=4, padding_mode='edge')] if data_aug else []
    transform_train = T.Compose(augment + [T.ToTensor(), normalize])
    transform_test = T.Compose([T.ToTensor(), normalize])

    dataset = torchvision.datasets.CIFAR10 if task == 'CIFAR10' else torchvision.datasets.CIFAR100
    folder = f"{root}/{task.lower()}_pytorch"
    train = dataset(folder, train=True, transform=transform_train, download=True)
    test = dataset(folder, train=False, transform=transform_test, download=True)
    return train, test


def asMinutes(s):
    m = math.floor(s / 60)
    s -= m * 60
    return '%dm %ds' % (m, s)


def timeSince(since, percent):
    s = time.time() - since
    rs = s / percent - s
    return 'elapsed time : %s \t (will finish in %s)' % (asMinutes(s), asMinutes(rs))


def plot_acc(train_acc, test_acc, path):
    fig = plt.figure(figsize=(8, 5))
    epochs = range(len(train_acc))
    plt.plot(epochs, train_acc, label='train')
    plt.plot(epochs, test_acc, label='test')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(alpha=0.3)
    fig.savefig(path + '/train-test_acc.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def createHyperparametersFile(path, args, model, command_line):
    """Write the full command line, all arguments and the model summary."""
    with open(path + '/hyperparameters.txt', 'w') as f:
        print(command_line, '\n', file=f)
        for key, value in sorted(vars(args).items()):
            print(f'- {key}: {value}', file=f)
        if hasattr(model, 'pools'):
            print('\nPoolings :', model.pools, '\n', file=f)
        print(model, file=f)
