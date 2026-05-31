import modal

app = modal.App("meta-bo-optimizer")
results_volume = modal.Volume.from_name("meta-bo-results", create_if_missing=True)

image = (
    modal.Image.debian_slim()
    .pip_install("torch", "torchvision", "matplotlib", "numpy", "wandb")
    .add_local_dir(".", remote_path="/root/meta_opt")
)


@app.function(
    image=image,
    gpu="H100",
    timeout=60 * 60 * 24,
    cpu=8,
    memory=32768,
    volumes={"/root/persistent_results": results_volume},
)
def run_bo_detached(
    n_init: int = 8,
    n_iters: int = 72,
    min_log_lr: float = -5.5,
    max_log_lr: float = -1.5,
    num_lr_candidates: int = 14,
    epoch_choices: str = "2,4,6,8",
    dropout_choices: str = "0.0,0.1,0.2,0.3",
    width_scales: str = "0.75,1.0,1.25",
    weight_decay_choices: str = "0.0,1e-5,1e-4,1e-3",
    lr_decay_gamma_choices: str = "0.95,0.9",
    surrogate_slice_count: int = 10,
    output_dir: str = "results/bo_modal_detached_run",
    use_wandb: bool = True,
    wandb_project: str = "meta-opt-bo",
    wandb_entity: str = "",
    wandb_run_name: str = "bo-modal-detached",
    wandb_group: str = "modal-detached",
    wandb_tags: str = "bo,modal,detached",
    seed: int = 0,
    val_fraction: float = 0.1,
    acquisition_mode: str = "ei",
    constraint_metric: str = "none",
    constraint_max: float | None = None,
    init_feasible_only: bool = False,
    cost_power: float = 1.0,
):
    import os
    import shlex
    import subprocess

    cmd = [
        "python",
        "BO_meta_opt/bo_meta_opt.py",
        "--n-init",
        str(n_init),
        "--n-iters",
        str(n_iters),
        "--min-log-lr",
        str(min_log_lr),
        "--max-log-lr",
        str(max_log_lr),
        "--num-lr-candidates",
        str(num_lr_candidates),
        "--epoch-choices",
        epoch_choices,
        "--dropout-choices",
        dropout_choices,
        "--width-scales",
        width_scales,
        "--weight-decay-choices",
        weight_decay_choices,
        "--lr-decay-gamma-choices",
        lr_decay_gamma_choices,
        "--surrogate-slice-count",
        str(surrogate_slice_count),
        "--output-dir",
        output_dir,
        "--seed",
        str(seed),
        "--val-fraction",
        str(val_fraction),
        "--acquisition-mode",
        acquisition_mode,
        "--constraint-metric",
        constraint_metric,
        "--cost-power",
        str(cost_power),
    ]

    if constraint_max is not None:
        cmd.extend(["--constraint-max", str(constraint_max)])
    if init_feasible_only:
        cmd.append("--init-feasible-only")

    if use_wandb:
        cmd.extend(
            [
                "--use-wandb",
                "--wandb-project",
                wandb_project,
                "--wandb-tags",
                wandb_tags,
            ]
        )
        if wandb_entity:
            cmd.extend(["--wandb-entity", wandb_entity])
        if wandb_run_name:
            cmd.extend(["--wandb-run-name", wandb_run_name])
        if wandb_group:
            cmd.extend(["--wandb-group", wandb_group])

    os.chdir("/root/meta_opt")
    if output_dir.startswith("results/"):
        output_dir = output_dir[len("results/") :]
    output_dir = f"/root/persistent_results/{output_dir}"
    cmd[cmd.index("--output-dir") + 1] = output_dir
    print("Running command:")
    print(" ".join(shlex.quote(part) for part in cmd))

    completed = subprocess.run(cmd, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"Detached BO run failed with code {completed.returncode}")
    results_volume.commit()


@app.local_entrypoint()
def launch_detached(
    n_init: int = 8,
    n_iters: int = 72,
    output_dir: str = "results/bo_modal_detached_run",
    wandb_run_name: str = "bo-modal-detached",
    acquisition_mode: str = "ei",
    constraint_metric: str = "none",
    constraint_max: float | None = None,
    init_feasible_only: bool = False,
):
    call = run_bo_detached.spawn(
        n_init=n_init,
        n_iters=n_iters,
        output_dir=output_dir,
        wandb_run_name=wandb_run_name,
        acquisition_mode=acquisition_mode,
        constraint_metric=constraint_metric,
        constraint_max=constraint_max,
        init_feasible_only=init_feasible_only,
    )
    print(f"Spawned Modal BO run. function_call_id={call.object_id}")
