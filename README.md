
## Framework
Topology Guided Incomplete Multi-view Clustering
## Requirements

torch==1.12.0  

tensorflow==2.10.0  

numpy>=1.21.0  

scikit-learn>=0.22.0  

munkres>=1.1.4

## Hyperparameter Settings
In the code, we have provided hyperparameter settings for the Caltech256, 100Leaves, and Cifar10 datasets. Below, we additionally include the hyperparameter configurations for the Cifar10 and 100leaves datasets.

Caltech256, 100Leaves, and Cifar10 datasets:

lambda1 = [0.001,0.01,0.1,1 10]
lambda2 = [0.001,0.01,0.1,1 10]



## Usage
The code includes example implementations for multi-view settings, which can be run `run.py`  to train.

You can adjust the missing rate for the dataset by using the `--missing_rate` argument. For example, `--missing_rate 0.5` sets 50% of the data as missing. This allows you to run experiments under different levels of missing data.
