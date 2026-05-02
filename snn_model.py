import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate, spikegen
from dataclasses import dataclass


NUM_STEPS = 25
HIDDEN_SIZE = 256
BETA = 0.9


@dataclass
class InferenceResult:
    predicted_class: int
    class_name: str
    confidence: float
    spike_record: torch.Tensor  # shape: (num_steps, hidden_size)
    sparsity: float             # fraction of neurons that did NOT spike


FASHION_MNIST_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


class SNN(nn.Module):
    def __init__(self, input_size: int = 784, hidden_size: int = HIDDEN_SIZE, num_classes: int = 10):
        super().__init__()
        spike_grad = surrogate.fast_sigmoid(slope=25)

        self.fc1 = nn.Linear(input_size, hidden_size)
        self.lif1 = snn.Leaky(beta=BETA, spike_grad=spike_grad)

        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.lif2 = snn.Leaky(beta=BETA, spike_grad=spike_grad)

    def forward(self, x: torch.Tensor):
        """
        x: rate-coded spike train, shape (num_steps, batch, 784)
        Returns: (output spikes, hidden spike record)
        """
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        spike_record = []
        out_spikes = []

        for step in range(x.shape[0]):
            cur1 = self.fc1(x[step])
            spk1, mem1 = self.lif1(cur1, mem1)
            spike_record.append(spk1)

            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            out_spikes.append(spk2)

        return torch.stack(out_spikes), torch.stack(spike_record)


def train(model: SNN, device: torch.device, num_epochs: int = 3, subset_size: int = 2000):
    """Quick training on a small FashionMNIST subset."""
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader, Subset

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    full_dataset = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
    dataset = Subset(full_dataset, range(subset_size))
    loader = DataLoader(dataset, batch_size=128, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(num_epochs):
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            imgs = imgs.view(imgs.size(0), -1)

            spike_train = spikegen.rate(imgs, num_steps=NUM_STEPS)  # (steps, batch, 784)

            optimizer.zero_grad()
            out_spikes, _ = model(spike_train)
            # sum spikes over time → vote
            logits = out_spikes.sum(dim=0)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

    model.eval()
    return model


@torch.no_grad()
def run_inference(model: SNN, img_tensor: torch.Tensor, device: torch.device) -> InferenceResult:
    """
    img_tensor: single image, shape (1, 28, 28) or (784,), values in [0,1].
    Returns InferenceResult with prediction + spike data.
    """
    model.eval()
    flat = img_tensor.view(1, -1).to(device)

    spike_train = spikegen.rate(flat, num_steps=NUM_STEPS)  # (steps, 1, 784)

    out_spikes, hidden_spikes = model(spike_train)
    # out_spikes: (steps, 1, 10), hidden_spikes: (steps, 1, 256)

    logits = out_spikes.sum(dim=0).squeeze(0)  # (10,)
    probs = torch.softmax(logits.float(), dim=0)
    pred = int(probs.argmax().item())
    confidence = float(probs[pred].item())

    spike_record = hidden_spikes.squeeze(1).cpu()  # (steps, hidden_size)

    total_slots = spike_record.numel()
    fired = spike_record.sum().item()
    sparsity = 1.0 - (fired / total_slots) if total_slots > 0 else 1.0

    return InferenceResult(
        predicted_class=pred,
        class_name=FASHION_MNIST_CLASSES[pred],
        confidence=confidence,
        spike_record=spike_record,
        sparsity=sparsity,
    )
