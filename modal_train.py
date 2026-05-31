import modal

app = modal.App("fashion-mnist-train")

image = (
    modal.Image.debian_slim()
    .pip_install("torch", "torchvision", "matplotlib", "numpy")
    .add_local_python_source("model", "train")
)


@app.function(image=image, gpu="H100", timeout=60 * 60)
def run_training(
    lr: float = 1e-3,
    epochs: int = 1,
    hidden_list: list[int] | None = None,
    channels_list: list[int] | None = None,
    dropout_prob: float = 0.0,
    optimizer_name: str = "adam",
    optimizer_params: dict | None = None,
    scheduler_name: str = "none",
    scheduler_params: dict | None = None,
    val_fraction: float = 0.1,
    seed: int = 0,
    train_subset_size: int | None = None,
    test_subset_size: int | None = None,
    batch_size: int = 64,
) -> dict:
    from train import main

    return dict(
        main(
            lr=lr,
            epochs=epochs,
            hidden_list=hidden_list,
            channels_list=channels_list,
            dropout_prob=dropout_prob,
            optimizer_name=optimizer_name,
            optimizer_params=optimizer_params,
            scheduler_name=scheduler_name,
            scheduler_params=scheduler_params,
            val_fraction=val_fraction,
            seed=seed,
            train_subset_size=train_subset_size,
            test_subset_size=test_subset_size,
            batch_size=batch_size,
        )
    )


@app.local_entrypoint()
def entrypoint(
    lr: float = 1e-3,
    epochs: int = 1,
    hidden_list: list[int] | None = None,
    channels_list: list[int] | None = None,
    dropout_prob: float = 0.0,
    optimizer_name: str = "adam",
    optimizer_params: dict | None = None,
    scheduler_name: str = "none",
    scheduler_params: dict | None = None,
    val_fraction: float = 0.1,
    seed: int = 0,
    train_subset_size: int | None = None,
    test_subset_size: int | None = None,
    batch_size: int = 64,
):
    result = run_training.remote(
        lr=lr,
        epochs=epochs,
        hidden_list=hidden_list,
        channels_list=channels_list,
        dropout_prob=dropout_prob,
        optimizer_name=optimizer_name,
        optimizer_params=optimizer_params,
        scheduler_name=scheduler_name,
        scheduler_params=scheduler_params,
        val_fraction=val_fraction,
        seed=seed,
        train_subset_size=train_subset_size,
        test_subset_size=test_subset_size,
        batch_size=batch_size,
    )
    print(f"FINAL_ACCURACY={result['accuracy']:.6f}")
