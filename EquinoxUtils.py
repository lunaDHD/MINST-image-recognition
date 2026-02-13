import matplotlib.pyplot as plt
import equinox as eqx
import optax
import jax
import jax.numpy as jnp
import threading
def getTrainTestLoader(dataset, transforms, name, Batch_Size):
    from torchvision import transforms as torchTransforms
    from torch.utils.data import DataLoader
    normalise_data = torchTransforms.Compose(
        transforms
    )
    train_dataset = dataset(
        name,
        train=True,
        download=True,
        transform=normalise_data,
    )
    test_dataset = dataset(
        name,
        train=False,
        download=True,
        transform=normalise_data,
    )
    trainloader = DataLoader(
        train_dataset, batch_size=Batch_Size, shuffle=True
    )
    testloader = DataLoader(
        test_dataset, batch_size=Batch_Size, shuffle=True
    )
    return trainloader, testloader
class ModelData:
    trainloss = []
    testloss = []
    normtrainloss = []
    gencount = []
    testcount = []
    def __init__(self):
        pass
    def trainIter(self, idx, result):
        self.gencount.append(idx)
        self.trainloss.append(result)
    def testIter(self, idx, result):
        self.testcount.append(idx)
        self.testloss.append(result)
        self.normtrainloss.append(self.backAverage(result, self.testcount[0]))
    def backAverage(self, lst, count):
        cursum = 0
        trueCount = 0
        for i in range(1, count, 1):
            try:
                cursum += lst[-i]
                trueCount += 1
            except IndexError:
                break
        if trueCount == 0:
            return 0
        return cursum / trueCount
    def getData(self, num):
        return [self.trainloss, self.testloss, self.normtrainloss][num], [self.gencount, self.testcount, self.testcount][num]

class NNGraph:
    graphs = []
    modelData = None
    high = 0
    def __init__(self, wantTrainGraph, wantTestGraph, wantNormTrainGraph, modelData):
        self.modelData = modelData
        if (wantTrainGraph):
            self.graphs.append(plt.plot(self.modelData.gencount, self.modelData.trainloss)[0])
        if (wantTestGraph):
            self.graphs.append(plt.plot(self.modelData.testcount, self.modelData.testloss)[0])
        if (wantNormTrainGraph):
            self.graphs.append(plt.plot(self.modelData.testcount, self.modelData.normtrainloss)[0])
    def trainIter(self, idx, result):
        if result > self.high:
            self.high = result
        self.modelData.trainIter(idx, result)
    def update(self, idx, result):
        if result > self.high:
            self.high = result
        self.modelData.testIter(idx, result)
    def drawGraph(self):
        n = 0
        for graph in self.graphs:
            ylist, xlist = self.modelData.getData(n)
            colors = ['r', 'g', 'b']
            graph = plt.plot(xlist, ylist,color = colors[n])[0]
            n += 1
        plt.ylim(0, self.high)
        plt.xlim(0, self.modelData.gencount[-1])
        plt.show()

def evaluate(model, testloader, loss, compute_accuracy):
    avg_loss = 0
    avg_acc = 0
    for x, y in testloader:
        x, y = (x.numpy(), y.numpy())
        avg_loss += loss(model, x, y)
        avg_acc += compute_accuracy(model, x, y)
    return avg_loss / len(testloader), avg_acc / len(testloader)

def infinite_trainloader(trainloader):
        while True:
            yield from trainloader

@eqx.filter_jit
def make_step(model, opt_state, x, y, loss, optim):
    loss_value, grads = eqx.filter_value_and_grad(loss)(model, x, y)
    updates, opt_state = optim.update(grads, opt_state, eqx.filter(model, eqx.is_array))
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss_value

def train(model, trainloader, testloader, optim, steps, print_every, loss, compute_accuracy, nnGraph):
    opt_state = optim.init(eqx.filter(model, eqx.is_array))

    for step, (x,y) in zip(range(steps), infinite_trainloader(trainloader)):
        x = x.numpy()
        y = y.numpy()
        model, opt_state, train_loss = make_step(model, opt_state, x, y, loss, optim)
        nnGraph.trainIter(step, float(str(train_loss.item())))
        if (step % print_every) == 0 or (step == steps - 1):
            test_loss, test_accuracy = evaluate(model, testloader, loss, compute_accuracy)
            nnGraph.update(step, float(str(test_loss.item())))

            print(f"{step=}, train_loss={train_loss.item()}, ", f"test_loss={test_loss.item()}, test_accuracy={test_accuracy.item()}")
        step += 1
    return model
def increaseVersion(version):
    major, minor = version.split(".")
    return major + "." + str(int(minor) + 1)