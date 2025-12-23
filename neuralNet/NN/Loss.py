"""Loss functions tells the neural net how good its predictions are."""
from abc import ABC, abstractmethod
import numpy as np
from Tensors import Tensor

class Loss(ABC):
    @abstractmethod
    def loss(self, predicted: Tensor, actual: Tensor) -> float:
        pass
    
    @abstractmethod
    def gradient(self, predicted: Tensor, actual: Tensor) -> Tensor:
        pass

class NeuralNetError(Loss):
    """implements the total squared loss function"""
    def loss(self, predicted, actual):
        return np.sum((predicted - actual) ** 2)

    def gradient(self, predicted, actual):
        return 2 * (predicted - actual)
    
