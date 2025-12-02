import argparse
import warnings
from collections import OrderedDict
import flwr as fl
import torch
from tqdm import tqdm
import prepare_dataset
from cnn import Net
from my_attack_sesame import sesame_train

# #############################################################################
# 1. Regular PyTorch pipeline: nn.Module, train, test, and DataLoader
# #############################################################################

warnings.filterwarnings("ignore", category=UserWarning)
# DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# Device selection: CUDA > MPS (bc I am a Mac user) > CPU
if torch.cuda.is_available():
    DEVICE = torch.device("cuda:0")
    print("Using CUDA GPU")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    print("Using MPS GPU")
else:
    DEVICE = torch.device("cpu")
    print("Using CPU")


def train(net, trainloader, epochs, attack_type):  
    if attack_type == "label_flipping":
        # raise NotImplementedError("Label flipping - Binôme I.")

        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
        do_attack = torch.rand(1).item() < 0.5

        for _ in range(epochs):
            for images, labels in tqdm(trainloader, "Label Flipping"):
                # Flip cifar10 dataset labels: 0->1, 1->2, ..., 9->0
                flipped_labels = (labels + 1) % 10
                optimizer.zero_grad()
                if do_attack:
                    criterion(net(images.to(DEVICE)), flipped_labels.to(DEVICE)).backward()
                else:
                    criterion(net(images.to(DEVICE)), labels.to(DEVICE)).backward()
                optimizer.step()

    if attack_type == "model_poisoning": # <-- I AM BINÔME 2
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
        do_attack = torch.rand(1).item() < 0.5
        
        for _ in range(epochs):
            for images, labels in tqdm(trainloader, "Model Poisoning"):
                # Perform gradient ascent instead of descent 
                optimizer.zero_grad()
                criterion(net(images.to(DEVICE)), labels.to(DEVICE)).backward()
                if do_attack:
                    for param in net.parameters():
                        param.grad = -param.grad
                optimizer.step()
   
    if attack_type == "my_attack":
        sesame_train(net, trainloader, epochs)


def test(net, valloader):
    """Validate the model on the validation set."""
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for images, labels in tqdm(valloader, "Testing"):
            outputs = net(images.to(DEVICE))
            labels = labels.to(DEVICE)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
    accuracy = correct / len(valloader.dataset)
    return loss, accuracy


# #############################################################################
# 2. Federation of the pipeline with Flower
# #############################################################################

# Get node id
parser = argparse.ArgumentParser(description="Flower")
parser.add_argument(
    "--node_id",
    # choices=[0, 1, 2], # I removed this bc we are working with more than 3 clients and this is limiting we cannot have the client 4 being malicious for example
    required=True,
    type=int,
    help="Client id",
)
parser.add_argument(
    "--n",
    type=int,
    default=2,
    help="The number of clients in total",
)
parser.add_argument(
    "--dataset",
    type=str,
    default="CIFAR10",
    help="Dataset: [CIFAR10]",
)
parser.add_argument(
    "--data_split",
    type=str,
    default="iid",
    help="iid",
)
parser.add_argument(
    "--local_epochs",
    type=int,
    default=1,
    help="époques",
)
parser.add_argument(
    "--attack_type",
    type=str,
    default="model_poisoning",
    help="Types des attaques: [label_flipping, model_poisoning, my_attack]"
)
cid = parser.parse_args().node_id
n = parser.parse_args().n
data_split = parser.parse_args().data_split
dataset = parser.parse_args().dataset
local_epochs = parser.parse_args().local_epochs
attack_type = parser.parse_args().attack_type

# Define Flower client
class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid):
        self.cid = cid
        self.net = Net().to(DEVICE)
        self.trainloader, self.valloader, _ = prepare_dataset.get_data_loader(n, cid, data_split=data_split, dataset=dataset)

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.net.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(self.net.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.net.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        # Read values from config
        server_round = config["server_round"]
        # Use values provided by the config
        print(f"[Client {self.cid}, round {server_round}] fit")
        self.set_parameters(parameters)
        train(self.net, self.trainloader, epochs=local_epochs, attack_type=attack_type)
        return self.get_parameters(config={}), len(self.trainloader.dataset), {}


# Start Flower client
fl.client.start_client(
    server_address="127.0.0.1:8080",
    client=FlowerClient(cid).to_client(),
)
