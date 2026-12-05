from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

#Parameters
seeds = [30, 31, 32, 33, 34]
hidden_dim = 64
latent_dim = 2
epochs = 100
batch_size = 512
learning_rate = 0.001
ema = 0.996 #momentum
rank_variance_floor = 1e-10

device = 'cuda' if torch.cuda.is_available() else 'cpu'

DATASET_DIR = Path(__file__).parent / 'dataset'
RESULTS_DIR = Path(__file__).parent / 'results'
output_dir = RESULTS_DIR / 'experiment_A' 

#M1: no_ema, M2: ema, M3: ema_vicreg
MODES = ['no_ema', 'ema']
FEATURES = ['sin_theta','cos_theta','omega_rad_s']


def run(seeds, epochs):
    histories, finals = [], []
    for seed in seeds:
        for mode in MODES:
            h, f = train_jepa(mode, seed, epochs) #h:history, f:final
            histories.append({"mode": mode,
                              "seed": seed,
                              "history": h})
            finals.append(f)
    print("Running complete")
    return histories, finals
        

def train_jepa(mode, seed, epochs):
    
    #Reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    #Data loading and normalization
    df_train = pd.read_csv(DATASET_DIR / 'train.csv')
    mean = df_train[FEATURES].mean().to_numpy(dtype = 'float32')
    std = df_train[FEATURES].std(ddof = 0).to_numpy(dtype = 'float32')
    std = np.maximum(std, 1e-8)
    xtr, ytr, _ = load_split("train", mean, std)
    xva, yva, _ = load_split("val", mean, std)
    xte, yte, _ = load_split("test", mean, std)
    
    #Information flow
    #x_t (context)   --> Context Encoder --> Predictor     -->
    #                                                          --> MSE
    #x_(t+1) (Target) --> Target Encoder --> Stop Gradient -->
    
    #Component      | Element          | M1 (w/o EMA)  | M2 (EMA)          | M3 (EMA + VICReg)
    #Context Encoder| Gradients        | ON            | ON                | ON
    #Predictor      | Gradients        | ON            | ON                | ON
    #Target Encoder | Shared           | ON (no grads) | OFF (no shared)   | OFF (no shared)
    #M1 note: shared context weights update via context branch, not target branch
    #Target Update  | Shared weights   | ON            | EMA               | EMA
    
    #Models
    context = mlp(len(FEATURES), latent_dim).to(device)
    target = mlp(len(FEATURES), latent_dim).to(device)
    predictor = mlp(latent_dim, latent_dim).to(device)
    use_ema = mode != 'no_ema'
    
    #M2 & M3: Initialize target with context weights
    if use_ema:
        target.load_state_dict(context.state_dict())
        for p in target.parameters():
            p.requires_grad_(False)
    
    #M1: uses context encoder for both branches
    #The separate target instance is unused in M1.
    
    #Optimizer
    params = list(context.parameters()) + list(predictor.parameters())
    optimizer = torch.optim.Adam(params, lr = learning_rate)
    
    #Parameters Information - Not needed for running
    #print("params tensor:", len(params))
    #print("Total parameters:", sum(p.numel() for p in params))
    #for i, p in enumerate(params):
    #    print(f"Tensor {i}: shape={tuple(p.shape)}, numel={p.numel()}")
    #print("optimizer" , optimizer)
    
    #Data loaders
    train_dataset = TensorDataset(xtr, ytr)
    val_dataset = TensorDataset(xva, yva)
    
    train_loader = DataLoader(train_dataset,
                              batch_size = batch_size,
                              shuffle = True)
    
    val_loader = DataLoader(val_dataset,
                            batch_size = batch_size,
                            shuffle = False)
    
    history = {"epoch": [],
               "train_loss": [],
               "val_loss": [],
               "total_variance": [],
               "effective_rank": [],
               "eigenvalue_1": [],
               "eigenvalue_2": []}
    
    #Training Loop
    for epoch in range(epochs):
        context.train()
        predictor.train()
        
        if use_ema:
            #Target is not trained using backpropagation
            target.eval()
        
        train_loss_sum = 0.0
        train_samples = 0
        
        #Training
        for x, y in train_loader:
            #Data to GPU/CPU
            x = x.to(device)
            y = y.to(device)
            
            #Context Encoder
            #Gradients: ON
            z_context = context(x) #Latent Representation of current state
            
            #Predictor
            #Gradients: ON
            z_pred = predictor(z_context) #Future state prediction in latent space
            
            #Target branch
            #Gradients: OFF
            with torch.no_grad():
                if use_ema:
                    #M2/M3: EMA target Encoder
                    z_target = target(y) #Independent parameters, updated using EMA
                else:
                    #M1: shared context encoder
                    z_target = context(y)
            
            #Predictive Loss (M1, M2, M3)
            loss = torch.nn.functional.mse_loss(z_pred, z_target)      

            #Update of Context encoder and predictor
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            #EMA update
            if use_ema:
                with torch.no_grad():
                    for p_context, p_target in zip(context.parameters(), target.parameters()):
                        p_target.mul_(ema).add_(p_context, alpha = 1 - ema)
                        
            train_loss_sum += loss.item() * len(x)
            train_samples += len(x)
            
        train_loss = train_loss_sum / train_samples
       
        #Validation
        context.eval()
        predictor.eval()
        target.eval()
       
        val_loss_sum = 0.0
        val_samples = 0
        
        latent_batches = [] #to store latent representations
        
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)

                z_context = context(x)
                z_pred = predictor(z_context)

                if use_ema:
                    z_target = target(y)
                else:
                    z_target = context(y)

                loss_val = torch.nn.functional.mse_loss(z_pred, z_target)

                val_loss_sum += loss_val.item() * len(x)
                val_samples += len(x)

                latent_batches.append(z_context.cpu())

        val_loss = val_loss_sum / val_samples
    
        #Latent metrics
        z_val = torch.cat(latent_batches, dim=0)
    
        metrics = latent_metrics(z_val)
    
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["total_variance"].append(metrics["total_variance"])
        history["effective_rank"].append(metrics["effective_rank"])
        history["eigenvalue_1"].append(metrics["eigenvalues"][0])
        history["eigenvalue_2"].append(metrics["eigenvalues"][1])
    
        print(f"Epoch {epoch+1:03d} | "
              f"Train: {train_loss:.6f} | "
              f"Val: {val_loss:.6f} | "
              f"Rank: {metrics['effective_rank']:.3f} | "
              f"Variance: {metrics['total_variance']:.4f} | "
              f"Seed: {seed} | "
              f"Mode: {mode} | ")    

        context.eval()

    with torch.no_grad():
        z_final = context(xva.to(device)).cpu()

    final_metrics = latent_metrics(z_final)

    #Linear Probe: freeze the trained context encoder and recover physical state
    #Train the probe on train only; evaluate once on the held-out test split
    probe_metrics = linear_probe(context, xtr, xte, mean, std)

    final = {"mode": mode,
             "seed": seed,
             "epochs": epochs,
             "train_loss": history["train_loss"][-1],
             "val_loss": history["val_loss"][-1],
             "total_variance": final_metrics["total_variance"],
             "effective_rank": final_metrics["effective_rank"],
             "eigenvalues": final_metrics["eigenvalues"],
             "linear_probe": probe_metrics,
             "latent": z_final.numpy()}

    print("training complete")
    return history, final


def load_split(split, mean, std):
    path = DATASET_DIR / f'{split}.csv'
    df = pd.read_csv(path)
    #Sorting
    df = df.sort_values(['trajectory_id', 'time_s']).reset_index(drop = True) 
    #Physical states
    states = df[FEATURES].to_numpy(dtype = 'float32')
    #Normalization (using Training statistics only)
    states = (states - mean) / std
    #Mask to avoid trajectory overlapping
    trajectory = df['trajectory_id'].to_numpy()
    valid = trajectory[:-1] == trajectory[1:]
    #Temporal pairs
    x = torch.from_numpy(states[:-1][valid].copy()) #Current context x_t
    y = torch.from_numpy(states[1:][valid].copy()) #Target x_(t+1)
    future = df[FEATURES].to_numpy(dtype = 'float32')[1:][valid].copy() #Future state without normalizing
    future = torch.from_numpy(future)
    print("Data loading complete")
    return x, y, future


def mlp(input_dim, output_dim):
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), 
                         nn.ReLU(),
                         nn.Linear(hidden_dim, hidden_dim), 
                         nn.ReLU(),
                         nn.Linear(hidden_dim, output_dim))


def latent_metrics(z):
    #z: tensor [N, latent_dim]
    z = z.detach().cpu().numpy().astype(np.float64)
    #Center representations
    z_centered = z - z.mean(axis = 0)
    #Covariance matrix
    covariance = np.cov(z_centered, rowvar = False)
    # Eigenvalues (descending order: eigenvalue_1 is the largest)
    eigenvalues = np.linalg.eigvalsh(covariance)[::-1]
    eigenvalues = np.maximum(eigenvalues, 0.0)
    #Total variance
    total_variance = eigenvalues.sum()
    #Effective rank
    if total_variance > rank_variance_floor:
        p = eigenvalues / total_variance
        p = p[p > 0]
        effective_rank = np.exp(-np.sum(p * np.log(p)))
    else:
        effective_rank = 0.0

    return {"total_variance": float(total_variance),
            "effective_rank": float(effective_rank),
            "eigenvalues": eigenvalues.tolist()}



def linear_probe(context, x_train, x_test, mean, std):
    #Context Encoder is frozen: no backpropagation or optimizer updates
    context.eval()
    with torch.no_grad():
        z_train = context(x_train.to(device)).cpu().numpy()
        z_test = context(x_test.to(device)).cpu().numpy()

    #Recover current physical state x_t (NOT future x_(t+1))
    #Reverse training normalization to obtain physical units
    physical_train = x_train.numpy() * std + mean
    physical_test = x_test.numpy() * std + mean

    #Linear regression has no extra regularization hyperparameter
    probe = LinearRegression()
    probe.fit(z_train, physical_train)
    prediction = probe.predict(z_test)

    r2 = r2_score(physical_test, prediction, multioutput="raw_values")
    mse = mean_squared_error(physical_test, prediction, multioutput="raw_values")
    return {"features": FEATURES,
            "r2_per_variable": dict(zip(FEATURES, r2.tolist())),
            "mse_per_variable": dict(zip(FEATURES, mse.tolist())),
            "r2_mean": float(np.mean(r2)),
            "train_samples": len(x_train),
            "test_samples": len(x_test)}


def plot_eigenvalues(history, mode, seed, save_dir):
    #Covariance eigenvalues across epochs; values use the same validation split
    fig, ax = plt.subplots(figsize = (8, 5))
    ax.plot(history["epoch"], history["eigenvalue_1"], label = "Lambda 1 (largest)")
    ax.plot(history["epoch"], history["eigenvalue_2"], label = "Lambda 2 (smallest)")
    ax.set_yscale("symlog", linthresh = 1e-6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Covariance eigenvalue")
    ax.set_title(f"Covariance eigenvalues | {mode} | Seed {seed}")
    ax.grid(alpha = 0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_dir / f"eigenvalues_{mode}_seed_{seed}.png", dpi = 200)
    plt.close(fig)


def plot_latent(final, save_dir):
    z = final["latent"]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(z[:, 0], z[:, 1], s = 5, alpha = 0.4)
    ax.set_xlabel("Latent dimension 1")
    ax.set_ylabel("Latent dimension 2")

    ax.set_title(f"{final['mode']} | Seed {final['seed']}\n"
                 f"Rank = {final['effective_rank']:.3f} | "
                 f"Variance = {final['total_variance']:.4f}")
    
    ax.set_aspect("equal", adjustable = "datalim")
    ax.grid(alpha = 0.2)
    fig.tight_layout()
    filename = (save_dir / f"latent_{final['mode']}_seed_{final['seed']}.png")
    fig.savefig(filename, dpi = 200)
    plt.close(fig)


def plot_history(history, mode, seed, save_dir):
    #Training and validation losses, and latent collapse diagnostics
    fig, axes = plt.subplots(1, 3, figsize = (15, 4))
    epoch_values = history["epoch"]

    axes[0].plot(epoch_values, history["train_loss"], label = "Train")
    axes[0].plot(epoch_values, history["val_loss"], label = "Validation")
    axes[0].set_yscale("log")
    axes[0].set_title("JEPA MSE")
    axes[0].legend()

    axes[1].plot(epoch_values, history["total_variance"])
    axes[1].set_title("Total latent variance")

    axes[2].plot(epoch_values, history["effective_rank"])
    axes[2].set_ylim(0, latent_dim + 0.1)
    axes[2].set_title("Effective rank")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha = 0.2)

    fig.suptitle(f"{mode} | Seed {seed}")
    fig.tight_layout()
    fig.savefig(save_dir / f"history_{mode}_seed_{seed}.png", dpi = 200)
    plt.close(fig)


def save_results(histories, finals, save_dir):
    #Save numeric metrics independently of the plots
    for item in histories:
        mode, seed = item["mode"], item["seed"]
        pd.DataFrame(item["history"]).to_csv(
            save_dir / f"history_{mode}_seed_{seed}.csv", index=False
        )

    for final in finals:
        mode, seed = final["mode"], final["seed"]
        #Latent coordinates remain available for later analysis
        np.save(save_dir / f"latent_{mode}_seed_{seed}.npy", final["latent"])
        #JSON cannot serialize NumPy arrays directly
        metrics = {k: v for k, v in final.items() if k != "latent"}
        with open(save_dir / f"final_{mode}_seed_{seed}.json", "w", encoding = "utf-8") as f:
            json.dump(metrics, f, indent = 2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type = int, default = epochs)
    parser.add_argument('--seeds', nargs = '+', type = int, default = seeds)
    args = parser.parse_args()
    output_dir.mkdir(parents = True, exist_ok = True)
    histories, finals = run(args.seeds, args.epochs)
    for final in finals:
        plot_latent(final, output_dir)
    for item in histories:
        plot_history(item["history"],
                     item["mode"],
                     item["seed"],
                     output_dir)
    for item in histories:
        plot_eigenvalues(item["history"],
                         item["mode"],
                         item["seed"],
                         output_dir)
    # Save metrics and latent representations
    save_results(histories, finals, output_dir)
        
        
        