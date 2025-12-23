"""Here's a function that trains a neural Net"""

from Tensors import Tensor
from NeuralNet import NeuralNet
from Loss import Loss, NeuralNetError
from Optimizer import Optimizer, SGD
from Data import DataIterator, BatchIterator


def train(net: NeuralNet,
          inputs: Tensor,
          targets: Tensor,
          num_epochs: int = 50000,
          iterator: DataIterator = BatchIterator(),
          loss: Loss = NeuralNetError(),
          optimizer: Optimizer = SGD(),
          ) -> None:
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for batch in iterator(inputs, targets):
            predicted = net.forward(batch.inputs)
            epoch_loss = loss.loss(predicted, batch.targets)
            grad =  loss.gradient(predicted, batch.targets)
            net.backward(grad)
            optimizer.step(net)
        print(epoch, epoch_loss)

