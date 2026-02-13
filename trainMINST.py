from sys import version_info
import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import torch
import torchvision
from jaxtyping import Array, Float, Int, PyTree
import EquinoxUtils as LNNL

BATCH_SIZE = 64
LEARNING_RATE = 3e-4
STEPS = 600
PRINT_EVERY = 5
SEED = 5678
version = open("version.txt", "r").read()

key = jax.random.PRNGKey(SEED)
nnGraph = LNNL.NNGraph(True, True, True, LNNL.ModelData())

print("Loading dataset ...")

trainloader, testloader = LNNL.getTrainTestLoader(torchvision.datasets.MNIST, [torchvision.transforms.ToTensor(),torchvision.transforms.Normalize((0.5,), (0.5,)),],"MNIST",BATCH_SIZE)

print("Dataset Loaded!")

class CNN(eqx.Module):
    layers: list

    def __init__(self, key):
        key1, key2, key3, key4, key5, key6 = jax.random.split(key, 6)
        # Standard CNN setup: convolutional layer, followed by flattening,
        # with a small MLP on top.
        self.layers = [
            eqx.nn.Conv2d(1,3, kernel_size=4, key=key1),
            eqx.nn.MaxPool2d(kernel_size=2),
            jax.nn.relu,
            jnp.ravel,
            eqx.nn.Linear(1728, 512, key=key2),
            jax.nn.sigmoid,
            eqx.nn.Linear(512, 64, key=key3),
            jax.nn.relu,
            eqx.nn.Linear(64, 10, key=key6),
            jax.nn.softmax,
        ]

    def __call__(self, x: Float[Array, "1 28 28"]) -> Float[Array, "10"]:
        for layer in self.layers:
            x = layer(x)
        return x

key, subkey = jax.random.split(key, 2)
model = CNN(subkey)
try:
    model = eqx.tree_deserialise_leaves(f"models/MINST_{input('load model version: ')}.eqx", model)
except FileNotFoundError:
    print("No model found, moving on.")

@eqx.filter_jit
def loss(model, x, y):
    pred_y = jax.vmap(model)(x)
    return -jnp.sum(jax.vmap(lambda m, n:jnp.sum(m * jnp.log(n)))(jax.nn.one_hot(y, 10), pred_y))

@eqx.filter_jit
def compute_accuracy(model, x, y):
    pred_y = jax.vmap(model)(x)
    pred_y = jnp.argmax(pred_y, axis=1)
    return jnp.mean(y == pred_y)

optim = optax.adabelief(LEARNING_RATE)

model = LNNL.train(model, trainloader, testloader, optim, STEPS, PRINT_EVERY, loss, compute_accuracy, nnGraph)
eqx.tree_serialise_leaves(f"models/MINST_{version}.eqx", model)
open("version.txt", "w").write(LNNL.increaseVersion(version))
nnGraph.drawGraph()