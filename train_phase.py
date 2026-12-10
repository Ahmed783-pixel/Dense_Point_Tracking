import torch
from torch import nn


def train_model(model, train_loader, optimizer, epochs=5):
    """Train the phase classifier in place and return metrics for each epoch."""
    device = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss()
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_clips = 0

        for features, valid, labels in train_loader:
            features = features.to(device, dtype=torch.float32)
            valid = valid.to(device, dtype=torch.bool)
            labels = labels.to(device, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            logits = model(features, valid)
            loss = criterion(logits, labels)

            if not torch.isfinite(loss).item():
                raise ValueError("Training loss is non-finite. Check the motion features.")

            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            total_clips += batch_size
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()

        if total_clips == 0:
            raise ValueError("The training loader yielded no clips.")

        mean_loss = total_loss / total_clips
        accuracy = total_correct / total_clips
        history.append({"epoch": epoch, "loss": mean_loss, "accuracy": accuracy})
        print(f"Epoch {epoch}/{epochs} | loss {mean_loss:.4f} | accuracy {accuracy:.1%}")

    return history