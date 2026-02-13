import equinox as eqx
import jax
import jax.numpy as jnp
import torchvision
import EquinoxUtils as LNNL
from matplotlib import pyplot
key = jax.random.PRNGKey(5678)

print("Loading dataset ...")

trainloader, testloader = LNNL.getTrainTestLoader(torchvision.datasets.MNIST, [torchvision.transforms.ToTensor(),torchvision.transforms.Normalize((0.5,), (0.5,)),],"MNIST",64)

print("Dataset Loaded!")
dummy_x, dummy_y = next(iter(trainloader))
dummy_x = dummy_x.numpy()
dummy_y = dummy_y.numpy()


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

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

key, subkey = jax.random.split(key, 2)
model = CNN(subkey)
model = eqx.tree_deserialise_leaves("./mnist image database/MINST_1.3.eqx", model)
pred_y = jax.vmap(model)(dummy_x)
test_pred_y = jnp.take_along_axis(pred_y, jnp.expand_dims(dummy_y, axis=1), axis=1)
print(dummy_y)
print(jax.vmap(jnp.argmax)(pred_y))
for i in range(64):
    pyplot.subplot(8, 8, i + 1)
    pyplot.axis("off")
    pyplot.rcParams.update({'axes.titlesize': 'x-small'})
    pyplot.title(f"{dummy_y[i]} - {jnp.argmax(pred_y[i])}", y=0.9)
    pyplot.imshow(dummy_x[i][0], cmap=pyplot.get_cmap('gray'))
pyplot.show()