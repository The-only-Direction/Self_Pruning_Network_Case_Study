# Self-Pruning Neural Network

## 1. Introduction

Nueral Networks are inefficient at times, due to the presence of redundant parameters. To overcome this, pruning is a technique that is used to remove redundant weights to reduce model size.

This project demonstrates a self-pruning network, where the model learns to suppress unecessary connections during training using a sparsity constraint.

---

## 2. Methodology

### Prunable Layer

A custom Prunable Layer was implemented. Each weight in the layer is associated with a learnable gate parameter.

The gate values are obtained using a sigmoid function:

gates = sigmoid(gate_scores)

The effective weights are:

pruned_weights = weight × gates

If a gate value is close to 0, the respective weight is effectively removed.

---

### Loss Function

The total loss used is:

Total Loss = Classification Loss + λ × Sparsity Loss

* Lambda describes how much importance is given to pruning. Smaller the lambda, higher the focus is on accuracy. Bigger the lambda, accuracy importance reduces and the importance of pruning increases.

* Classification Loss: CrossEntropyLoss for prediction accuracy.

* Sparsity Loss: Sum of all gate values.

The sparsity term ensures that the model reduces unnecessary connections.

---

### Dataset

The model was trained on the CIFAR-10 dataset. It contains 60,000 32×32 color images across 10 classes. It contains 50,000 training images and 10,000 test images.

---

## 3. Experimental Setup

* Model: Fully connected neural network
* Layers: Input → 128 → 10
* Optimizer: Adam
* Learning rate: 0.001
* λ (sparsity coefficient): 0.2
* Epochs: 5
* Batch size: 64

---

## 4. Results

| Model     | Accuracy | Sparsity |
| --------- | -------- | -------- |
| SimpleNet | ~10.17    | 0%      |
| PruneNet  | ~35.57    | ~1.7%   |

---

## 5. Observations

* The Simple NEtwork model achieved low accuracy (~10.17%), indicating that a fully connected network struggles with raw image data.
* The Prune Network model achieved significantly higher accuracy (~35.57%) while also introducing sparsity (~1.7%).
* The sparsity term successfully encouraged some weights to be suppressed.
* Increasing λ promotes pruning but may reduce accuracy, showing a trade-off between model performance and sparsity.
* I also observed that using a lambda of smaller value led to almost no pruning.

---

## 6. Visualization

![Prune Network Graph](image.png)

The above histogram shows the distribution of the gate values learned by the prunable network. Most gates values are concentrated around 0. This indicates that the model's weights have been suppressed and contribute minimally to the output. 

A smaller portion of the gate values remain higher. This represents important connections that are retained for accurate predictions.

This represents that the model can differentiate between important and unimportant weights. It also achieves partial sparsity while maintaining the performance.

---

## 7. Conclusion

The project demonstrates that the nueral networks can be trained to prune unimportant weights to ensure better efficiency and accuracy using a sparsity constraint.

Although the ahchieved sparsity is somewhat moderate, the model successfuly balanaces accuracy and pruning. The results highlight the trade-off between model complexity and performance.

---

## 8. Future Work

* Experiment with different λ values
* Train for more epochs
* Use convolutional architectures for better accuracy
