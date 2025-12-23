"""Testing popular fizzBuzz created using NeuralNetwork """


import numpy as np

from typing import List

from train import train
from NeuralNet import NeuralNet
from Layers import Tanh, Linear
from Optimizer import SGD

def fizz_buzz_encode(x: int) -> List[int]:
    if x % 15 == 0:
        return [0,0,0,1]
    elif x % 5 == 0:
        return [0,0,1,0]
    elif x % 3 == 0:
        return [0,1,0,0]
    else:
        return [1,0,0,0]
    
def binary_encoding(x: int) -> List[int]:
    return [x >> i & 1 for i in range(10)]

inputs = np.array([
    binary_encoding(x)
    for x in range(101, 1024)
])

targets = np.array([
    fizz_buzz_encode(x)
    for x in range(101, 1024)
])

net = NeuralNet([
    Linear(input_size=10, output_size=50),
    Tanh(),
    Linear(input_size=50, output_size=4)
]) 

train(net,
      inputs,
      targets,
      num_epochs=50000,
      optimizer=SGD(lr=0.001)
      )

for x in range(1, 101):
    predicted = net.forward(binary_encoding(x))
    predicted_idx = np.argmax(predicted)
    actual_idx = np.argmax(fizz_buzz_encode(x))
    labels = [str(x), "Fizz", "Buzz", "FizzBuzz"]
    print(x, labels[predicted_idx], labels[actual_idx])

