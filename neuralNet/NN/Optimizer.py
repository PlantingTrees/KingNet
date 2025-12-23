"""Optimizers are used to adjust parameters generated from backprogation"""

from NeuralNet import NeuralNet

class Optimizer:
    def step(self, net: NeuralNet) -> None:
        raise NotImplementedError
    
class SGD(Optimizer):
    def __init__(self, lr: float = 0.01):
        self.learningRate = lr
    
    def step(self, net: NeuralNet) -> None:
        for param, grad in net.params_and_grads():
            param -= self.learningRate * grad