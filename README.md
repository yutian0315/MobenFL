# Code Implementation of Benchmark Evaluation for Federated Learning on Multi-organ Images
The core part of the code will be released after the paper is accepted.

## Document Description

main.py: The core code of the main program includes hyperparameter definition, training loop, and result storage.

dataloders.py: Dataset processing and reading files, including preprocessing for different datasets, division of client datasets, and dataset definition, among others.

utils.py: Commonly used utility functions in the main code

model/ClientModle.py: Core logic code for the client, including client creation, client training, and evaluation.

model/ServerModle.py: Core logic code for the server side, including server creation and model weight aggregation.

model/stratrgy.py: Core strategy code for different methods

## Training script

### Basic Command
```
python main.py --method {method_name} --dataset {dataset_name}  --client_lr {learning_rate} --client_wd {weight_decay} \ 
  --epoch {total_epochs} --num_client {client_number} --local_ep {local_epochs} --MaxEpoch {max_epochs} \
  --num_class {class_number} --batch_size {batch_size} --optimizer {optimizer_name} --client_model {model_name} \
  --noiid {noiid_flag}  --secure {privacy_method}
```

### Example 1: Basic Configuration
```
python main.py --method FedAvg --dataset HAM10000 --client_lr 0.001 --batch_size 64
```

### Example 2: Non-IID with Privacy
```
python main.py --method FedProx --dataset HAM10000 --noiid True --secure dp
```