import flwr as fl
from typing import List, Tuple
from flwr.common import Metrics
import argparse
import torch
from collections import OrderedDict
from tqdm import tqdm
import prepare_dataset
from cnn import Net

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
    
parser = argparse.ArgumentParser(description="Flower")
parser.add_argument(
    "--round",
    type=int,
    default=10,
    help="Number of roundss",
)
parser.add_argument(
    "--defense",
    type=str,
    default="fedavg",
    choices=['fedavg', 'fedmedian', 'fedtrimmedavg'],
    help="Defense strategy"
)
parser.add_argument(
    "--trim_ratio",
    type=float,
    default=0.2,
    help="Proportion to trim for FedTrimmedAvg (beta parameter)"
)
args = parser.parse_args()
rounds = args.round
defense = args.defense
trim_ratio = args.trim_ratio   

def test(net, testloader):
    """Validate the model on the validation set."""
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for images, labels in tqdm(testloader, "Testing"):
            outputs = net(images.to(DEVICE))
            labels = labels.to(DEVICE)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
    accuracy = correct / len(testloader.dataset)
    return loss, accuracy


# The `evaluate` function will be by Flower called after every round
def evaluate_function():
    def evaluate(server_round, parameters, config):
        net = Net().to(DEVICE)
        params_dict = zip(net.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        net.load_state_dict(state_dict, strict=True)
        _ ,_ , testloader = prepare_dataset.load_datasets(2, "CIFAR10", "iid")
        loss, accuracy = test(net, testloader)
        print(f"Round {server_round}: Server-side evaluation loss {loss} / accuracy {accuracy}")
        return loss, {"accuracy": accuracy}
    return evaluate


# Define metric aggregation function
def weighted_average(metrics: List[Tuple[int, Metrics]]):
    # Multiply accuracy of each client by number of examples used
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    round = metrics[0][1]["round"]
    examples = [num_examples for num_examples, _ in metrics]
    accuracy = sum(accuracies) / sum(examples)
    print(f"Round {round} Global model test accuracy: {accuracy}")
    # Aggregate and return custom metric (weighted average)
    try:
        with open('log.txt', 'a') as f:
            if round == 1:
                f.write("\n-------------------------------------\n")
            f.write(str(accuracy)+" ")
    except FileNotFoundError:
        with open('log.txt', 'w') as f:
            if round == 1:
                f.write("\n-------------------------------------\n")
            f.write(str(accuracy)+" ")

    return {"accuracy": {accuracy}}


def fit_config(server_round:int):
    config = {
        "server_round": server_round,
    }
    return config

## Défense du serveur (voir Flower doc : https://flower.ai/docs/framework/ref-api/flwr.serverapp.strategy.html)
### Your work below ### 
if defense == "fedavg":
    strategy = fl.server.strategy.FedAvg(
    on_fit_config_fn=fit_config,
    on_evaluate_config_fn=fit_config,
    evaluate_fn=evaluate_function(),
    evaluate_metrics_aggregation_fn=weighted_average, 
)
elif defense == "fedmedian":
    strategy = fl.server.strategy.FedMedian(
        on_fit_config_fn=fit_config,
        on_evaluate_config_fn=fit_config,
        evaluate_fn=evaluate_function(),
        evaluate_metrics_aggregation_fn=weighted_average, 
    )
elif defense == "fedtrimmedavg":
    strategy = fl.server.strategy.FedTrimmedAvg(
        beta=trim_ratio,
        on_fit_config_fn=fit_config,
        on_evaluate_config_fn=fit_config,
        evaluate_fn=evaluate_function(), 
        evaluate_metrics_aggregation_fn=weighted_average,
    )
else:
    raise NotImplementedError("The defense strategy is not implemented")

### Your work above ### 

fl.server.start_server(
    server_address="0.0.0.0:8080",
    config=fl.server.ServerConfig(num_rounds=rounds),
    strategy=strategy
)