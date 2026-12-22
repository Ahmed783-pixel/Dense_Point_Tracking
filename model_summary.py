"""Keras-style layer table for the motion phase classifier."""
from copy import deepcopy

import matplotlib.pyplot as plt
import torch


def classifier_summary(model):
    """Trace a CPU copy so the live model's weights, mode and hooks stay untouched."""
    net = deepcopy(model).cpu().eval()
    # Keep encoder outputs dense so their shapes are available to hooks.
    net.encoder.use_nested_tensor = False
    n = net.row_embedding.num_embeddings * net.col_embedding.num_embeddings
    width = net.tokenizer.projection[0].in_features
    rows = []

    def add(name, shape, module=None):
        count = 0 if module is None else sum(p.numel() for p in module.parameters())
        rows.append((name, str(tuple(shape)), count))

    def trace(name):
        def record(module, inputs, output):
            add(f"{name} ({type(module).__name__})", (None, *output.shape[1:]), module)
        return record

    add("motion_features (Input)", (None, n, width))
    add("valid_mask (Input)", (None, n))
    for i, layer in enumerate(net.tokenizer.projection):
        layer.register_forward_hook(trace(f"projection_{i}"))

    # The classifier uses embedding weights directly, not Embedding.forward.
    def positions(module, inputs, tokens):
        for name in ("row_embedding", "col_embedding"):
            embedding = getattr(net, name)
            add(f"{name} (Embedding)", embedding.weight.shape, embedding)
        add("position_sum (Add)", (None, *tokens.shape[1:]))

    net.tokenizer.register_forward_hook(positions)
    for i, layer in enumerate(net.encoder.layers):
        layer.register_forward_hook(trace(f"encoder_{i}"))

    def pooling(module, inputs):
        add("masked_mean (Pooling)", (None, *inputs[0].shape[1:]))

    net.phase_head.register_forward_pre_hook(pooling)
    net.phase_head.register_forward_hook(trace("phase_head"))
    with torch.inference_mode():
        net(torch.zeros(1, n, width), torch.ones(1, n, dtype=torch.bool))

    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    if sum(row[2] for row in rows) != total:
        raise ValueError("Layer counts do not match the classifier's parameter total.")
    fmt = "{:<40}  {:<19}  {:>9}"
    header = fmt.format("Layer (type)", "Output Shape", "Param #")
    rule = "_" * len(header)
    double = "=" * len(header)
    lines = [f'Model: "{type(model).__name__}"', rule, header, double]
    for name, shape, count in rows:
        lines.extend([fmt.format(name, shape, f"{count:,}"), rule])
    lines[-1] = double
    lines.extend([f"Total params: {total:,}", f"Trainable params: {trainable:,}",
                  f"Non-trainable params: {total - trainable:,}"])
    return "\n".join(lines)


def plot_model_summary(model):
    text = classifier_summary(model)
    fig = plt.figure(figsize=(10, 0.26 * len(text.splitlines()) + 0.6), facecolor="white")
    fig.text(0.5, 0.5, text, ha="center", va="center", multialignment="left",
             family="DejaVu Sans Mono", fontsize=14, linespacing=1.25, color="#171717")
    return fig
