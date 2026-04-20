# %%
pip install torch torchvision matplotlib

# %%
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# %%
transform=transforms.ToTensor()
train_data=datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
test_data=datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

from torch.utils.data import DataLoader
train_loader=DataLoader(train_data, batch_size=64, shuffle=True)
test_loader=DataLoader(test_data, batch_size=64, shuffle=False)

print("Dataset Loaded.")

# %%
class SimpleNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=nn.Linear(3*32*32, 128)
        self.fc2=nn.Linear(128, 10)

    def forward(self,x):
        x=x.view(x.size(0),-1)
        x=torch.relu(self.fc1(x))
        x=self.fc2(x)
        return x

# %%
simple_model=SimpleNetwork()
criterion=nn.CrossEntropyLoss()
optimizer=optim.Adam(model.parameters(),lr=0.001)
for epoch in range(5):
    for images, label in train_loader:
        optimizer.zero_grad()
        loss=criterion(model(images),label)
        loss.backward()
        optimizer.step()
print("Training Completed.")

# %%
class PrunableLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.randn(out_features, in_features))

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return x @ pruned_weights.t() + self.bias

# %%
class PruneNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=PrunableLayer(3*32*32, 128)
        self.fc2=PrunableLayer(128, 10)

    def forward(self,x):
        x=x.view(x.size(0),-1)
        x=torch.relu(self.fc1(x))
        x=self.fc2(x)
        return x

# %%
model=PruneNetwork()
optimizer=optim.Adam(model.parameters(),lr=0.001)   
criterion=nn.CrossEntropyLoss()
lambda_=0.2
for epoch in range(5):
    for images, label in train_loader:
        outputs=model(images)
        classification_loss=criterion(outputs,label)

        sparsity_loss=0
        for layer in model.modules():
            if isinstance(layer, PrunableLayer):
                gates = torch.sigmoid(layer.gate_scores)
                sparsity_loss += gates.sum()

        loss=classification_loss+lambda_*sparsity_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
print("Pruning Training Completed.")

# %%
threshold = 1e-2
total = 0
pruned = 0

for layer in model.modules():
    if isinstance(layer, PrunableLayer):
        gates = torch.sigmoid(layer.gate_scores)
        total += gates.numel()
        pruned += (gates < threshold).sum().item()

sparsity = (pruned / total) * 100
print("Sparsity (%):", sparsity)

# %%
import matplotlib.pyplot as plt

all_gates = []

for layer in model.modules():
    if isinstance(layer, PrunableLayer):
        gates = torch.sigmoid(layer.gate_scores).detach().cpu().numpy().flatten()
        all_gates.extend(gates)

plt.hist(all_gates, bins=50)
plt.title("Gate Distribution")
plt.xlabel("Gate Values")
plt.ylabel("Frequency")
plt.show()

# %%
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print("Prune Network Accuracy:", 100 * correct / total)

# %%
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        outputs = simple_model(images)  
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print("SimpleNet Accuracy:", 100 * correct / total)

# %%



