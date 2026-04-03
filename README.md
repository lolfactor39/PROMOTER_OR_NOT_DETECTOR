# DNA Promoter Classifier — Built From Scratch

A neural network implementation in pure NumPy that classifies DNA sequences as promoter regions or non-promoters. No frameworks, no black boxes — just the math.

## What Are Promoters?

Promoters are regulatory DNA sequences that signal where gene transcription should begin. Identifying them computationally is fundamental to understanding gene expression and regulation. This classifier learns to recognize the sequence patterns that distinguish promoters from regular DNA.

## Why Build This?

I wanted to understand backpropagation from first principles. Five days of working through the biology, the linear algebra, and the chain rule across three layers taught me more about neural networks than any tutorial ever could.

## Architecture

**Input → Hidden(64) → Hidden(32) → Output**

- **Input layer**: 228 features (57 nucleotides × 4 one-hot encoded positions)
- **Hidden layer 1**: 64 neurons, ReLU activation, He initialization
- **Hidden layer 2**: 32 neurons, ReLU activation, He initialization  
- **Output layer**: 1 neuron, Sigmoid activation, Xavier initialization
- **Loss function**: Binary cross-entropy
- **Optimizer**: Batch gradient descent

### One-Hot Encoding

Each DNA nucleotide is encoded as a 4-dimensional vector:
- `A → [1,0,0,0]`
- `T → [0,1,0,0]`
- `G → [0,0,1,0]`
- `C → [0,0,0,1]`

A 57-nucleotide sequence becomes a 228-dimensional input vector.

## What I Learned

**1. Initialization matters for gradient flow**

Using He initialization for ReLU layers and Xavier for sigmoid prevented vanishing/exploding gradients. Without proper initialization, the network wouldn't train.

**2. The chain rule is just matrix multiplication**

Backpropagation felt mysterious until I realized it's just derivatives flowing backward. Each layer's error is the next layer's error times the transposed weights, masked by activation derivatives.

**3. Numerical stability isn't optional**

Raw `log(prediction)` caused NaN losses when predictions hit exactly 0 or 1. Clipping predictions to `[1e-7, 1-1e-7]` fixed it — a tiny detail that's critical for real training.

## Results

**Training:**
- Dataset: 106 DNA sequences (promoters and non-promoters)
- Train/val split: 80/20
- Loss decreases steadily across epochs (see loss curve below)
- <img src = "loss_graph.png" width = "300px">

**Current limitations:**
- No validation accuracy reporting yet (next step)
- Full-batch gradient descent (will implement mini-batching)
- Hardcoded file paths (needs cleanup for distribution)

## Running the Code

For inference, the model will use the exported numpy weights exported at model_weights.npz.

```bash
python main.py
```

For training, this command should be used where you can change the number of epochs and learning rate:

```bash
python .\main.py --train --epochs 3000 --lr 0.001
```


**Requirements:**
- NumPy
- Matplotlib

**Dataset:** UCI ML Repository - Promoter Gene Sequences (The dataset is in the file structure as `molecular+biology+promoter+gene+sequences/promoters.data`)

## Implementation Details

**Forward pass:**
```
z2 = layer1 @ w1 + b1
layer2 = ReLU(z2)
z3 = layer2 @ w2 + b2
layer3 = ReLU(z3)
z4 = layer3 @ w3 + b3
layer4 = sigmoid(z4)
```

**Backward pass:**
```
∂L/∂layer4 = prediction - actual
∂L/∂layer3 = (∂L/∂layer4 @ w3.T) * ReLU'(z3)
∂L/∂layer2 = (∂L/∂layer3 @ w2.T) * ReLU'(z2)
```

Weight updates use batch-averaged gradients with learning rate α.

## Next Steps

- Add validation accuracy tracking
- Implement mini-batch gradient descent (batch size 32)
- Hyperparameter tuning (learning rate, layer sizes)
- Visualize learned weight patterns

## Why This Matters

Most ML projects use high-level libraries where backpropagation is abstracted away. Building this from scratch proved I understand what's happening under the hood — the gradient flow, the numerical considerations, the architectural choices.

---

*Built over five days of working through the math, the biology, and every gradient by hand.*
