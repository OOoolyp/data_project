"""CIFAR-10 image classification (当代人工智能 作业三).

Modules
-------
utils     : seeding, config I/O, logging, meters, environment info
data      : dataset loading, stratified split, transforms, dataloaders
models    : model registry (currently `cifar_vgg`)
evaluate  : metrics (accuracy / per-class / confusion matrix)
viz       : all figures (curves, confusion matrix, error grids)
train     : training loop + artifact generation
analyze   : post-hoc misclassification analysis from predictions.npz
"""

__version__ = "0.1.0"
