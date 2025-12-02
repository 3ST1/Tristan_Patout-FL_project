import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split, Subset
from torchvision.datasets import CIFAR10


def load_datasets(num_clients: int, dataset, data_split):
    # Download and transform CIFAR-10 (train and test)
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )
    if dataset == "CIFAR10":
        trainset = CIFAR10("./dataset", train=True, download=True, transform=transform)
        testset = CIFAR10("./dataset", train=False, download=True, transform=transform)

        print(f"Total training samples: {len(trainset)}")
        print(f"Total test samples: {len(testset)}")
    else:
        raise NotImplementedError(
           "The dataset is not implemented"
        )

    if data_split == "iid":
        # Split training set into `num_clients` partitions to simulate different local datasets (iid)
        props = [1/num_clients]*num_clients
        datasets = random_split(trainset, props, torch.Generator().manual_seed(42))
    elif data_split == "non_iid_number":
        # Split training set into unequal partitions to simulate different local datasets (non-iid)
        # Generate random proportions for each client
        generator = torch.Generator().manual_seed(42)
        props = torch.rand(num_clients, generator=generator) + 0.1  # +0.1 to ensure no client has no data
        props = props / props.sum()  # normalize to sum to 1
        
        # convert to sample counts (ints)
        total_samples = len(trainset)
        samples_per_client = [int(p * total_samples) for p in props]
        
        # Fix rounding errors by adjust last client to get exactly total_samples
        samples_per_client[-1] = total_samples - sum(samples_per_client[:-1])
        
        # print(f"non-IID nb distib:")
        # for i, n in enumerate(samples_per_client):
        #     print(f"client {i}: {n} ({n/total_samples*100})")
        
        # seems like random_split does not accept list of lengths but 
        # only list of proportions and then we do not end with exactly the number of samples we want
        # so we do it manually in the following
        indices = torch.randperm(total_samples, generator=generator) # shuffle indices
        datasets = []
        start = 0
        for n_samples in samples_per_client:
            end = start + n_samples
            datasets.append(Subset(trainset, indices[start:end].tolist()))
            start = end
    elif data_split == "non_iid_class":
        # Split training set by class labels then each client gets specific classes (non-iid)
        num_classes = len(trainset.classes)
        class_per_client = num_classes/num_clients
        data_indices_each_client = {client: [] for client in range(num_clients)}
        for c in range(num_classes):
            indices = (torch.tensor(trainset.targets)[..., None] == c).any(-1).nonzero(as_tuple=True)[0]
            client_belong = int(c/class_per_client)
            data_indices_each_client[client_belong].extend(list(indices))
        datasets = []
        for i in range(num_clients):
            datasets.append(Subset(trainset, data_indices_each_client[i]))
    else:
        raise NotImplementedError(
           "The data split is not implemented"
        )

    # Split each partition into train/val and create DataLoader
    trainloaders = []
    valloaders = []
    for ds in datasets:
        len_val = len(ds) // 10  # 10 % validation set
        len_train = len(ds) - len_val
        lengths = [len_train, len_val]
        ds_train, ds_val = random_split(ds, lengths, torch.Generator().manual_seed(42))
        trainloaders.append(DataLoader(ds_train, batch_size=32, shuffle=True))
        valloaders.append(DataLoader(ds_val, batch_size=32))
    testloader = DataLoader(testset, batch_size=32)
    return trainloaders, valloaders, testloader


def get_data_loader(num_clients: int, cid: int, dataset = "CIFAR10", data_split = "iid"):
    trainloaders, valloaders, testloader = load_datasets(num_clients, dataset, data_split)
    return trainloaders[cid], valloaders[cid], testloader