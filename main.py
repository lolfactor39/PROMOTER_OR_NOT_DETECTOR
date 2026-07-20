import numpy as np
import random
import matplotlib.pyplot as plt
import argparse
import plotly.graph_objects as go

sequence = []
promoter = []
not_promoter = []
train = []
val = []

HESSIAN_PARAMS = 300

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

def flatten_weights(w1,w2,w3):

    return np.concatenate([
        w1.flatten(),
        w2.flatten(),
        w3.flatten()
    ])



def unflatten_weights(theta, shapes):

    w1_size = np.prod(shapes[0])
    w2_size = np.prod(shapes[1])

    w1 = theta[:w1_size].reshape(shapes[0])

    w2 = theta[
        w1_size:w1_size+w2_size
    ].reshape(shapes[1])

    w3 = theta[
        w1_size+w2_size:
    ].reshape(shapes[2])

    return w1,w2,w3



def loss_from_weights(theta, shapes, x, y):

    w1,w2,w3 = unflatten_weights(
        theta,
        shapes
    )


    z2 = x @ w1
    layer2 = np.maximum(0,z2)


    z3 = layer2 @ w2
    layer3 = np.maximum(0,z3)


    z4 = layer3 @ w3
    prediction = sigmoid(z4)


    prediction=np.clip(
        prediction,
        1e-7,
        1-1e-7
    )


    return -np.mean(
        y*np.log(prediction)
        +(1-y)*np.log(1-prediction)
    )



def numerical_gradient(theta,shapes,x,y,indices,eps=1e-4):

    gradient=np.zeros(len(indices))


    for count,i in enumerate(indices):

        change=np.zeros_like(theta)

        change[i]=eps


        plus=loss_from_weights(
            theta+change,
            shapes,
            x,
            y
        )


        minus=loss_from_weights(
            theta-change,
            shapes,
            x,
            y
        )


        gradient[count]=(plus-minus)/(2*eps)


    return gradient


def hessian_vector_product(
        theta,
        vector,
        indices,
        shapes,
        x,
        y):


    eps=1e-3


    theta_plus=theta.copy()
    theta_minus=theta.copy()


    theta_plus[indices]+=eps*vector
    theta_minus[indices]-=eps*vector



    return (
        numerical_gradient(
            theta_plus,
            shapes,
            x,
            y,
            indices
        )
        -
        numerical_gradient(
            theta_minus,
            shapes,
            x,
            y,
            indices
        )
    )/(2*eps)


def find_hessian_axes(theta,shapes,x,y):


    # choose small parameter space
    indices=np.random.choice(
        len(theta),
        HESSIAN_PARAMS,
        replace=False
    )


    print(
        f"Hessian calculated on {HESSIAN_PARAMS} parameters"
    )


    n=len(indices)


    v1=np.random.randn(n)
    v1/=np.linalg.norm(v1)



    for _ in range(5):

        Hv=hessian_vector_product(
            theta,
            v1,
            indices,
            shapes,
            x,
            y
        )


        v1=Hv/np.linalg.norm(Hv)



    v2=np.random.randn(n)

    v2-=np.dot(v2,v1)*v1

    v2/=np.linalg.norm(v2)



    for _ in range(5):

        Hv=hessian_vector_product(
            theta,
            v2,
            indices,
            shapes,
            x,
            y
        )


        Hv-=np.dot(Hv,v1)*v1

        v2=Hv/np.linalg.norm(Hv)



    # expand back to full parameter size

    full_v1=np.zeros(len(theta))
    full_v2=np.zeros(len(theta))


    full_v1[indices]=v1
    full_v2[indices]=v2


    return full_v1,full_v2


def create_loss_landscape(theta,v1,v2,shapes,x,y):


    grid=np.linspace(
        -0.5,
        0.5,
        30
    )


    X,Y=np.meshgrid(
        grid,
        grid
    )


    Z=np.zeros_like(X)


    for i in range(len(grid)):

        for j in range(len(grid)):


            new_theta=(
                theta
                +
                X[i,j]*v1
                +
                Y[i,j]*v2
            )


            Z[i,j]=loss_from_weights(
                new_theta,
                shapes,
                x,
                y
            )


    return X,Y,Z



def display_loss_landscape(X,Y,Z,epoch,loss):


    fig=go.Figure()


    fig.add_trace(
        go.Surface(
            x=X,
            y=Y,
            z=Z,
            colorscale="Viridis"
        )
    )


    center=len(Z)//2


    fig.add_trace(
        go.Scatter3d(
            x=[0],
            y=[0],
            z=[Z[center,center]],
            mode="markers",
            marker=dict(
                size=8,
                color="red"
            ),
            name="Current weights"
        )
    )


    fig.update_layout(
        title=
        f"Hessian Loss Landscape | Epoch {epoch} | Loss {loss:.6f}",

        scene=dict(
            xaxis_title="Hessian Direction 1",
            yaxis_title="Hessian Direction 2",
            zaxis_title="Loss"
        )
    )


    fig.show()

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

        layer4error = (np.subtract(layer4, actualoutput)) # binary cross entropy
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

        b3 = np.subtract(b3,  lr * gradientb3)
        print(b3)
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

    print("\nGenerating Hessian loss landscape...")


    theta=flatten_weights(
        w1,
        w2,
        w3
    )


    shapes=[
        w1.shape,
        w2.shape,
        w3.shape
    ]


    v1,v2=find_hessian_axes(
        theta,
        shapes,
        layer1,
        actualoutput
    )


    X,Y,Z=create_loss_landscape(
        theta,
        v1,
        v2,
        shapes,
        layer1,
        actualoutput
    )


    display_loss_landscape(
        X,
        Y,
        Z,
        no_epoch,
        loss
    )

    np.savez("model_weights.npz",w1=w1, w2=w2, w3=w3,b1=b1, b2=b2, b3=b3)
    # run whole validation set
    correct = 0
    for i in range(len(val)):
        pred = runModel("model_weights.npz", val[i][0])
        if pred >= 0.5:
            isPromoter = True
        else:
            isPromoter = False
        if isPromoter == (True if val[i][1] == 1 else False):
            print(f"Prediction: {pred}, Actual: {val[i][1]}")
            correct += 1
    print(f"Validation accuracy: {correct}/{len(val)} = {correct/len(val) if len(val)>0 else 0}")
    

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


    return layer4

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
        # run whole validation set
        correct = 0
        for i in range(len(val)):
            pred = runModel("model_weights.npz", val[i][0])
            if pred == (True if val[i][1] == 1 else False):
                correct += 1
        print(f"Validation accuracy: {correct}/{len(val)} = {correct/len(val) if len(val)>0 else 0}")

