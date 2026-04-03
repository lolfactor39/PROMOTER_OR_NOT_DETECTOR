import numpy as np
import random
import matplotlib.pyplot as plt
import argparse

sequence = []
promoter = []
not_promoter = []
train = []
val = []


def parseData(path):
    with open(path, "r") as f:
        splitArr = f.read().replace(" ", "").replace("\t", "").strip().split("\n")
        for i in splitArr:
            if i[0] == "+":
                sequence.append((i.split(",")[2], 1))
            elif i[0] == "-":
                sequence.append((i.split(",")[2], 0))

        random.shuffle(sequence)


def splitData():
    global promoter, not_promoter, train, val
    promoter = [s for s in sequence if s[1] == 1]
    not_promoter = [s for s in sequence if s[1] == 0]
    # 80 / 20 split cuz i like
    psplit = int(len(promoter)*0.8)
    npsplit = int(len(not_promoter)*0.8)
    train.extend(promoter[:psplit])
    train.extend(not_promoter[:npsplit])
    random.shuffle(train)
    val.extend(promoter[psplit:])
    val.extend(not_promoter[npsplit:])
    random.shuffle(val)

    print(f"SAMPLE IS PROMOTER: {promoter[0]}")
    print(f"SAMPLE NOT PROMOTER: {not_promoter[0]}")


def encode(input):
    data = []
    for i in input:
        if i == "a":
            data.extend([1, 0, 0, 0])
        elif i == "t":
            data.extend([0, 1, 0, 0])
        elif i == "g":
            data.extend([0, 0, 1, 0])
        elif i == "c":
            data.extend([0, 0, 0, 1])
    encoded = np.array(data)
    return encoded


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def trainModel(no_epoch, lr):
    # he initialization b/c relu
    w1 = np.random.randn(228, 64) * np.sqrt(2/228)
    w2 = np.random.randn(64, 32) * np.sqrt(2/64)
    # xavier initialization for w3 b/c sigmoid activation
    w3 = np.random.randn(32, 1) * np.sqrt(1/33)
    # set biases to 0 because weights are enough
    b1 = np.repeat(0, 64)
    b2 = np.repeat(0, 32)
    b3 = np.repeat(0, 1)
    layer1 = np.array([encode(s[0]) for s in train])
    print(layer1.shape)
    # have to reshape because numpy is weird
    actualoutput = np.array([s[1] for s in train]).reshape(-1, 1)
    layer4error = 0
    layer3error = 0
    layer2error = 0
    loss_arr = []
    for i in range(no_epoch):
        z2 = np.add(layer1 @ w1, b1)
        layer2 = np.maximum(0, z2)
        z3 = np.add(layer2 @ w2, b2)
        layer3 = np.maximum(0, z3)
        z4 = np.add(layer3 @ w3, b3)
        layer4 = sigmoid(z4)
        prediction = np.clip(layer4, 1e-7, 1 - 1e-7)

        loss = -np.mean(actualoutput * np.log(prediction) +(1 - actualoutput) * np.log(1 - prediction))
        loss_arr.append(loss) # for plotting

        layer4error = np.subtract(layer4, actualoutput) # binary cross entropy
        layer3error = ( layer4error @ w3.T) * (z3 > 0)
        layer2error = ( layer3error @ w2.T) * (z2 > 0)

        gradientw3 = (1/layer1.shape[0]) * (layer3.T @ layer4error)
        gradientw2 = (1/layer1.shape[0]) * (layer2.T @ layer3error)
        gradientw1 = (1/layer1.shape[0]) * (layer1.T @ layer2error)

        gradientb3 = (1/layer1.shape[0]) * sum(layer4error)
        gradientb2 = (1/layer1.shape[0]) * sum(layer3error)
        gradientb1 = (1/layer1.shape[0]) * sum(layer2error)

        # update weights

        w3 = np.subtract(w3, lr * gradientw3)
        w2 = np.subtract(w2, lr * gradientw2)
        w1 = np.subtract(w1, lr * gradientw1)

        b3 = np.subtract(b3, lr * gradientb3)
        b2 = np.subtract(b2, lr * gradientb2)
        b1 = np.subtract(b1, lr * gradientb1)
        
        print(f"Loss for epoch {i}: {loss}")

    # plot stuff
    plt.plot(range(no_epoch), loss_arr, color="blue", label="line")
    plt.title("PROMOTER OR NOT LOSS GRAPH")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.savefig("loss_graph.png")
    plt.show()

    np.savez("model_weights.npz",w1=w1, w2=w2, w3=w3,b1=b1, b2=b2, b3=b3)

def runModel(path, input):
    data = np.load(path)

    w1 = data["w1"]
    w2 = data["w2"]
    w3 = data["w3"]
    b1 = data["b1"]
    b2 = data["b2"]
    b3 = data["b3"]

    layer1 = encode(input)

    z2 = np.add(layer1 @ w1, b1)
    layer2 = np.maximum(0, z2)
    z3 = np.add(layer2 @ w2, b2)
    layer3 = np.maximum(0, z3)
    z4 = np.add(layer3 @ w3, b3)
    layer4 = sigmoid(z4)

    isPromoter = True if layer4 >= 0.5 else False

    return isPromoter

if __name__ == "__main__":
    parseData("molecular+biology+promoter+gene+sequences/promoters.data")
    splitData()
    parser = argparse.ArgumentParser(description="Train or test the model")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--epochs", type=int, default=1000, help="Number of epochs to train")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate for training")
    args = parser.parse_args()
    if args.train:
        trainModel(args.epochs, args.lr)
    if not args.train:
        # run one validation sample
        value = runModel("model_weights.npz", val[1][0])
        print(f"predicted value for {val[0][0]}: \n{value}")
        print(f"actual output: {True if val[0][1] == 1 else False}")
        # calculate accuracy
        """correct = 0
        for i in range(len(val)):
            value = runModel("model_weights.npz", val[i][0])
            if value == val[i][1]:
                correct += 1
        print(f"accuracy: {correct/len(val)}")"""

