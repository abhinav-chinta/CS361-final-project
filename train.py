import argparse
import json
import time

import torch
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from model import Model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_int_list(raw_value):
    if raw_value is None or raw_value == "":
        return None
    return [int(part.strip()) for part in raw_value.split(",") if part.strip()]


def build_optimizer(model, optimizer_name, lr, optimizer_params):
    optimizer_name = optimizer_name.lower()
    optimizer_params = dict(optimizer_params or {})

    if optimizer_name == "adam":
        beta1 = float(optimizer_params.get("beta1", 0.9))
        beta2 = float(optimizer_params.get("beta2", 0.999))
        weight_decay = float(optimizer_params.get("weight_decay", 0.0))
        return optim.Adam(model.parameters(), lr=lr, betas=(beta1, beta2), weight_decay=weight_decay)

    if optimizer_name == "adamw":
        beta1 = float(optimizer_params.get("beta1", 0.9))
        beta2 = float(optimizer_params.get("beta2", 0.999))
        weight_decay = float(optimizer_params.get("weight_decay", 1e-2))
        return optim.AdamW(model.parameters(), lr=lr, betas=(beta1, beta2), weight_decay=weight_decay)

    if optimizer_name == "sgd":
        momentum = float(optimizer_params.get("momentum", 0.0))
        weight_decay = float(optimizer_params.get("weight_decay", 0.0))
        nesterov = bool(optimizer_params.get("nesterov", False))
        return optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )

    if optimizer_name == "rmsprop":
        momentum = float(optimizer_params.get("momentum", 0.0))
        alpha = float(optimizer_params.get("alpha", 0.99))
        weight_decay = float(optimizer_params.get("weight_decay", 0.0))
        return optim.RMSprop(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            alpha=alpha,
            weight_decay=weight_decay,
        )

    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def build_scheduler(optimizer, scheduler_name, scheduler_params, epochs):
    scheduler_name = (scheduler_name or "none").lower()
    scheduler_params = dict(scheduler_params or {})

    if scheduler_name == "none":
        return None
    if scheduler_name == "step":
        step_size = int(scheduler_params.get("step_size", max(1, epochs // 3)))
        gamma = float(scheduler_params.get("gamma", 0.5))
        return optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    if scheduler_name == "exp":
        gamma = float(scheduler_params.get("gamma", 0.95))
        return optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    if scheduler_name == "cosine":
        eta_min = float(scheduler_params.get("eta_min", 0.0))
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=eta_min)

    raise ValueError(f"Unsupported scheduler: {scheduler_name}")


def evaluate_metrics(model, data_loader):
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():
        for x_batch, y_batch in data_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            outputs = model(x_batch)
            loss = F.cross_entropy(outputs, y_batch)
            preds = outputs.argmax(dim=1)

            correct += (preds == y_batch).sum().item()
            total += y_batch.size(0)
            total_loss += loss.item() * y_batch.size(0)

    return {
        "loss": float(total_loss / max(1, total)),
        "accuracy": float(correct / max(1, total)),
        "count": int(total),
    }


def estimate_model_macs(model, input_shape=(1, 1, 28, 28)):
    conv_linear_macs = {"value": 0}
    hooks = []

    def conv_hook(module, inputs, outputs):
        x = inputs[0]
        batch_size = x.shape[0]
        out_channels, out_h, out_w = outputs.shape[1], outputs.shape[2], outputs.shape[3]
        kernel_h, kernel_w = module.kernel_size
        in_channels = module.in_channels
        groups = module.groups
        macs = batch_size * out_channels * out_h * out_w * (in_channels // groups) * kernel_h * kernel_w
        conv_linear_macs["value"] += int(macs)

    def linear_hook(module, inputs, outputs):
        x = inputs[0]
        batch_size = x.shape[0]
        macs = batch_size * module.in_features * module.out_features
        conv_linear_macs["value"] += int(macs)

    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, torch.nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))

    with torch.no_grad():
        dummy = torch.zeros(*input_shape, device=device)
        model(dummy)

    for hook in hooks:
        hook.remove()

    return int(conv_linear_macs["value"])


def train_with_metrics(model, train_loader, val_loader, optimizer, scheduler, epochs):
    train_losses = []
    epoch_metrics = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = F.cross_entropy(logits, y_batch)
            loss.backward()
            optimizer.step()

            preds = logits.argmax(dim=1)
            batch_size = y_batch.size(0)
            running_loss += loss.item() * batch_size
            running_correct += (preds == y_batch).sum().item()
            running_total += batch_size
            train_losses.append(float(loss.item()))

        if scheduler is not None:
            scheduler.step()

        train_loss = float(running_loss / max(1, running_total))
        train_acc = float(running_correct / max(1, running_total))
        val_stats = evaluate_metrics(model, val_loader)
        epoch_metrics.append(
            {
                "epoch": int(epoch + 1),
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": float(val_stats["loss"]),
                "val_accuracy": float(val_stats["accuracy"]),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

    return train_losses, epoch_metrics


def main(
    lr=1e-3,
    epochs=10,
    hidden_list=None,
    channels_list=None,
    dropout_prob=0.0,
    optimizer_name="adam",
    optimizer_params=None,
    scheduler_name="none",
    scheduler_params=None,
    val_fraction=0.1,
    seed=0,
    train_subset_size=None,
    test_subset_size=None,
    batch_size=64,
):
    print(f"Using device: {device}")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    trainset = torchvision.datasets.FashionMNIST(
        root="./data", train=True, download=True, transform=transforms.ToTensor()
    )
    testset = torchvision.datasets.FashionMNIST(
        root="./data", train=False, download=True, transform=transforms.ToTensor()
    )

    subset_generator = torch.Generator().manual_seed(seed)
    if train_subset_size is not None and int(train_subset_size) > 0 and int(train_subset_size) < len(trainset):
        train_indices = torch.randperm(len(trainset), generator=subset_generator)[: int(train_subset_size)]
        trainset = torch.utils.data.Subset(trainset, train_indices.tolist())

    if test_subset_size is not None and int(test_subset_size) > 0 and int(test_subset_size) < len(testset):
        test_indices = torch.randperm(len(testset), generator=subset_generator)[: int(test_subset_size)]
        testset = torch.utils.data.Subset(testset, test_indices.tolist())

    train_size = int(len(trainset) * (1.0 - val_fraction))
    val_size = len(trainset) - train_size
    split_generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = torch.utils.data.random_split(
        trainset,
        [train_size, val_size],
        generator=split_generator,
    )

    train_loader = torch.utils.data.DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_subset, batch_size=batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False)

    hidden_list = hidden_list or [128]
    channels_list = channels_list or [1, 32, 64]

    model = Model(hidden_list, channels_list, dropout_prob=dropout_prob)
    if torch.cuda.is_available():
        model.cuda()

    optimizer = build_optimizer(model, optimizer_name=optimizer_name, lr=lr, optimizer_params=optimizer_params)
    scheduler = build_scheduler(
        optimizer,
        scheduler_name=scheduler_name,
        scheduler_params=scheduler_params,
        epochs=epochs,
    )

    model_macs_per_forward = estimate_model_macs(model)
    model_params = int(sum(param.numel() for param in model.parameters()))

    start_time = time.perf_counter()
    train_losses, epoch_metrics = train_with_metrics(
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=epochs,
    )
    wall_clock_sec = float(time.perf_counter() - start_time)

    val_stats = evaluate_metrics(model, val_loader)
    test_stats = evaluate_metrics(model, test_loader)

    train_samples_seen = int(len(train_subset) * epochs)
    # Rough approximation: backward+updates make training ~3x a forward pass MAC count.
    est_train_flops = float(2.0 * 3.0 * model_macs_per_forward * train_samples_seen)

    return {
        "lr": float(lr),
        "epochs": int(epochs),
        "accuracy": float(val_stats["accuracy"]),
        "val_accuracy": float(val_stats["accuracy"]),
        "val_loss": float(val_stats["loss"]),
        "test_accuracy": float(test_stats["accuracy"]),
        "test_loss": float(test_stats["loss"]),
        "optimizer_name": optimizer_name,
        "optimizer_params": dict(optimizer_params or {}),
        "scheduler_name": scheduler_name,
        "scheduler_params": dict(scheduler_params or {}),
        "hidden_list": [int(width) for width in hidden_list],
        "channels_list": [int(width) for width in channels_list],
        "dropout_prob": float(dropout_prob),
        "losses": [float(loss) for loss in train_losses],
        "epoch_metrics": epoch_metrics,
        "wall_clock_sec": wall_clock_sec,
        "param_count": model_params,
        "estimated_train_flops": est_train_flops,
        "estimated_macs_per_forward": float(model_macs_per_forward),
        "train_subset_size": int(len(trainset)),
        "test_subset_size": int(len(testset)),
        "batch_size": int(batch_size),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--hidden-list", type=str, default="128")
    parser.add_argument("--channels-list", type=str, default="1,32,64")
    parser.add_argument("--dropout-prob", type=float, default=0.0)
    parser.add_argument("--optimizer", type=str, default="adam")
    parser.add_argument("--optimizer-params", type=str, default="{}")
    parser.add_argument("--scheduler", type=str, default="none")
    parser.add_argument("--scheduler-params", type=str, default="{}")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-subset-size", type=int, default=None)
    parser.add_argument("--test-subset-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    result = main(
        lr=args.lr,
        epochs=args.epochs,
        hidden_list=parse_int_list(args.hidden_list),
        channels_list=parse_int_list(args.channels_list),
        dropout_prob=args.dropout_prob,
        optimizer_name=args.optimizer,
        optimizer_params=json.loads(args.optimizer_params),
        scheduler_name=args.scheduler,
        scheduler_params=json.loads(args.scheduler_params),
        val_fraction=args.val_fraction,
        seed=args.seed,
        train_subset_size=args.train_subset_size,
        test_subset_size=args.test_subset_size,
        batch_size=args.batch_size,
    )
    print(f"FINAL_ACCURACY={result['accuracy']:.6f}")
