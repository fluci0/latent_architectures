#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gradient diagnostics
"""

import csv
import json
import random
import numpy as np
import torch
import torch.nn.functional as F
import config as cfg

from datetime import datetime
from itertools import islice
from torch.utils.data import DataLoader

from src.dataset import (VideoWindowDataset, list_episodes, split_episodes)
from src.models import TemporalJEPA
from src.regularization import (variance_loss, covariance_loss)
from src.gradient_metrics import (get_gradients,
                                  flatten_gradients,
                                  gradient_norm,
                                  gradient_rms,
                                  gradient_cosine,
                                  gradient_ratio,
                                  gradient_cancellation)

# Initial Configuration
def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():

    if cfg.DEVICE == "auto":

        if torch.cuda.is_available():
            return torch.device("cuda")

        return torch.device("cpu")

    return torch.device(cfg.DEVICE)


# Datast and DataLoader
def build_dataloader(seed):

    episodes = list_episodes(cfg.DATASET_DIR, cfg.MAX_EPISODES)

    if len(episodes) < cfg.MIN_EPISODES:
        raise ValueError("Insufficient episodes.")

    train_episodes, _, _ = split_episodes(episodes,
                                          cfg.SPLIT_SEED,
                                          cfg.TRAIN_FRAC,
                                          cfg.VAL_FRAC,
                                          cfg.TEST_FRAC)

    dataset = VideoWindowDataset(episodes = train_episodes,
                                 context = cfg.CONTEXT_FRAMES,
                                 future = cfg.FUTURE_FRAMES,
                                 stride = cfg.FRAME_STRIDE,
                                 window_step = cfg.WINDOW_STEP,
                                 image_size = cfg.IMAGE_SIZE,
                                 max_windows = cfg.MAX_WINDOWS_PER_EPISODE)

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(dataset,
                        batch_size = cfg.BATCH_SIZE,
                        shuffle = True, # using different trajectories, not sequential
                        drop_last = True, # ensuring same number of observations
                        num_workers = cfg.NUM_WORKERS,
                        generator = generator)

    print("Total episodes:", len(episodes))
    print("Training episodes:", len(train_episodes))
    print("Training windows:", len(dataset))
    print("Available batches:", len(loader))

    if len(loader) < cfg.DIAGNOSTIC_BATCHES:
        raise ValueError("Insufficient diagnostic batches.")

    return loader


# Global gradient metrics - Receive the three gradient vectors
def global_gradient_metrics(g_pred, g_var, g_cov):

    norm_pred = gradient_norm(g_pred)
    norm_var = gradient_norm(g_var)
    norm_cov = gradient_norm(g_cov)

    weighted_pred = cfg.LAMBDA_PRED * norm_pred
    weighted_var = cfg.MU_VAR * norm_var
    weighted_cov = cfg.NU_COV * norm_cov

    total_gradient = (cfg.LAMBDA_PRED * g_pred 
                      + cfg.MU_VAR * g_var
                      + cfg.NU_COV * g_cov)

    return {
        "norm_pred": norm_pred,
        "norm_var": norm_var,
        "norm_cov": norm_cov,

        "weighted_pred": weighted_pred,
        "weighted_var": weighted_var,
        "weighted_cov": weighted_cov,

        "ratio_var_pred": gradient_ratio(weighted_var, weighted_pred),
        "ratio_cov_pred": gradient_ratio(weighted_cov, weighted_pred),
        "cos_pred_var": gradient_cosine(g_pred, g_var),
        "cos_pred_cov": gradient_cosine(g_pred, g_cov),
        "cos_var_cov": gradient_cosine(g_var, g_cov),

        "total_gradient_norm": gradient_norm(total_gradient),

        "cancellation_ratio": gradient_cancellation(g_pred,
                                                    g_var,
                                                    g_cov,
                                                    cfg.LAMBDA_PRED,
                                                    cfg.MU_VAR,
                                                    cfg.NU_COV)}


# Parameter gradient metrics - Calculating individual gradients magnitude
def parameter_gradient_metrics(parameter_names,
                               grad_pred,
                               grad_var,
                               grad_cov):

    rows = []

    for name, gp, gv, gc in zip(parameter_names,
                                grad_pred,
                                grad_var,
                                grad_cov):

        rows.append({"parameter": name,
                     "num_parameters": gp.numel(),

                    "norm_pred": gradient_norm(gp),
                    "norm_var": gradient_norm(gv),
                    "norm_cov": gradient_norm(gc),
    
                    "rms_pred": gradient_rms(gp),
                    "rms_var": gradient_rms(gv),
                    "rms_cov": gradient_rms(gc),
    
                    "cos_pred_var": gradient_cosine(gp.reshape(-1),
                                                    gv.reshape(-1)),
    
                    "cos_pred_cov": gradient_cosine(gp.reshape(-1),
                                                    gc.reshape(-1)),
    
                    "cos_var_cov": gradient_cosine(gv.reshape(-1),
                                                   gc.reshape(-1))})

    return rows


# Anaysis
def analyze_batch(model,
                  context,
                  future,
                  batch_id):

    # Context representation
    z_context = model.context(context)

    # Predicted representation
    z_prediction = model.predictor(z_context)

    # Target representation
    with torch.no_grad():

        z_target = model.target(future)

    # Select context encoder parameters
    named_parameters = [(name, parameter)
                        for name, parameter
                        in model.context.named_parameters()
                        if parameter.requires_grad]

    parameter_names = [name for name, parameter in named_parameters]

    parameters = [parameter for name, parameter in named_parameters]

    # Prediction and covariance losses
    loss_pred = F.mse_loss(z_prediction, z_target)

    loss_cov = covariance_loss(z_context)

    # Prediction gradients
    grad_pred = get_gradients(loss_pred,
                              parameters,
                              retain_graph = True)

    # Covariance gradients
    grad_cov = get_gradients(loss_cov,
                             parameters,
                             retain_graph = True)

    g_pred = flatten_gradients(grad_pred)
    g_cov = flatten_gradients(grad_cov)

    # Latent statistics
    with torch.no_grad():

        latent_std = z_context.std(dim = 0, correction = 1)

    global_rows = []
    parameter_rows = []

    # Epsilon ablation
    for epsilon_id, epsilon in enumerate(cfg.EPSILON_VALUES):

        loss_var = variance_loss(z_context,
                                 cfg.GAMMA,
                                 epsilon)

        # Release graph after the last calculation
        retain_graph = (epsilon_id < len(cfg.EPSILON_VALUES) - 1)

        grad_var = get_gradients(loss_var,
                                 parameters,
                                 retain_graph = retain_graph)

        g_var = flatten_gradients(grad_var)

        # Global metrics
        metrics = global_gradient_metrics(g_pred, g_var, g_cov)

        global_rows.append({"batch_id": batch_id,
                            "batch_size": context.shape[0],
                            "epsilon": epsilon,
                
                            "loss_pred": loss_pred.item(),
                            "loss_var": loss_var.item(),
                            "loss_cov": loss_cov.item(),
                
                            "latent_std_mean": latent_std.mean().item(),
                            "latent_std_min": latent_std.min().item(),
                            "latent_std_max": latent_std.max().item(),
                
                            **metrics})

        # Individual parameter metrics
        layer_metrics = parameter_gradient_metrics(parameter_names,
                                                   grad_pred,
                                                   grad_var,
                                                   grad_cov)

        for row in layer_metrics:

            parameter_rows.append({"batch_id": batch_id,
                                   "epsilon": epsilon,
                                   **row})

    return global_rows, parameter_rows


# Saving results
def save_csv(path, rows):

    if not rows:
        raise ValueError("No results to save.")

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(file, fieldnames = list(rows[0].keys()))

        writer.writeheader()
        writer.writerows(rows)


def save_config(path, seed, device, processed_batches):

    configuration = {key: value
                     for key, value in vars(cfg).items()
                     if key.isupper()}

    configuration.update({"EXPERIMENT": "E1.4a",
                        "SEED": seed,
                        "RESOLVED_DEVICE": str(device),
                        "PROCESSED_BATCHES": processed_batches,
                        "TORCH_VERSION": str(torch.__version__),
                        "OPTIMIZER_UPDATES": 0,
                        "EMA_UPDATES": 0,
                        "MODEL_MODE": "eval",
                        "SHUFFLE": True,
                        "DROP_LAST": True})

    with path.open("w") as file:

        json.dump(configuration,
                  file,
                  indent = 2,
                  default = str)


# Main
def run_experiment(seed):

    set_seed(seed)

    device = get_device()

    print("Device:", device)
    print("Seed:", seed)

    loader = build_dataloader(seed)

    model = TemporalJEPA(frames = cfg.CONTEXT_FRAMES,
                         embed_dim = cfg.EMBED_DIM,
                         latent_dim = cfg.LATENT_DIM,
                         pool_size = cfg.POOL_SIZE).to(device)

    model.eval()

    # Store initial parameters for verification
    initial_parameters = {name: parameter.detach().cpu().clone()
                          for name, parameter
                          in model.named_parameters()}

    global_history = []
    parameter_history = []

    diagnostic_loader = islice(loader, cfg.DIAGNOSTIC_BATCHES)

    for batch_id, batch in enumerate(diagnostic_loader,
                                     start = 1):

        context, future, _ = batch

        context = context.to(device)
        future = future.to(device)

        global_rows, parameter_rows = analyze_batch(model,
                                                    context,
                                                    future,
                                                    batch_id)

        global_history.extend(global_rows)
        parameter_history.extend(parameter_rows)

        print(f"Batch {batch_id}/"
              f"{cfg.DIAGNOSTIC_BATCHES} completed")

    # Verify that no model parameters changed
    for name, parameter in model.named_parameters():

        unchanged = torch.equal(
            parameter.detach().cpu(),
            initial_parameters[name]
        )

        if not unchanged:
            raise RuntimeError(f"Parameter changed: {name}")

        if parameter.grad is not None:
            raise RuntimeError(f"Unexpected accumulated gradient: {name}")

    print("Parameter integrity: PASS")
    print("Gradient accumulation check: PASS")

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")

    output_dir = (cfg.DIAGNOSTICS_DIR / f"seed_{seed}_{timestamp}")
    output_dir.mkdir(parents = True, exist_ok = False)
    save_csv(output_dir / "gradient_history.csv", global_history)
    save_csv(output_dir / "layer_gradients.csv", parameter_history)
    save_config(output_dir / "config.json", seed, device, cfg.DIAGNOSTIC_BATCHES)

    print("Results saved:", output_dir)


if __name__ == "__main__":

    for seed in cfg.SEEDS:

        run_experiment(seed)
