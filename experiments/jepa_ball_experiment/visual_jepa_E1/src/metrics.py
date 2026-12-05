import numpy as np

def latent_stats(z):
    z = np.asarray(z, dtype = np.float64)
    std = z.std(axis = 0)
    eig = np.linalg.eigvalsh(np.cov(z, rowvar = False)).clip(min = 0)[::-1]
    positive = eig[eig > 0]
    p = positive / positive.sum() if positive.size else positive
    rank = float(np.exp(-(p * np.log(p)).sum())) if p.size else 0.0
    return {'std_per_dim':std.tolist(), 'eigenvalues':eig.tolist(),
            'effective_rank':rank, 'mean_std':float(std.mean()), 'min_std':float(std.min())}

def probe_fit(z, y, alpha):
    # Standardize features and labels using TRAIN only; fit ridge with unpenalized intercept.
    zm = z.mean(0); zs = z.std(0).clip(min = 1e-6)
    ym = y.mean(0); ys = y.std(0).clip(min = 1e-6)
    x = (z - zm) / zs; t = (y - ym) / ys
    xa = np.column_stack([x, np.ones(len(x))])
    penalty = np.eye(xa.shape[1])
    penalty[-1, -1] = 0
    weights = np.linalg.solve(xa.T@xa + alpha * penalty, xa.T@t)
    return (zm, zs, ym, ys, weights)

def probe_predict(model, z):
    zm, zs, ym, ys,w = model
    return (np.column_stack([(z - zm) / zs, np.ones(len(z))])@w) * ys + ym

def regression_metrics(y, pred):
    err = pred - y
    mse = (err ** 2).mean(0); mae = np.abs(err).mean(0)
    r2 = 1 - (err ** 2).sum(0) / np.maximum(((y - y.mean(0)) ** 2).sum(0), 1e-12)
    return {'mse':mse.tolist(), 'mae':mae.tolist(), 'r2':r2.tolist(), 'mean_r2':float(r2.mean())}
