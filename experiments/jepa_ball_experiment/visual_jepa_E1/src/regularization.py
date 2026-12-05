#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Regularization
"""

import torch
import torch.nn.functional as F


def variance_loss(z, gamma, epsilon):
    """
    Penalize insufficient latent dispersion.
    z: [batch_size, latent_dim]
    """

    if z.shape[0] < 2:
        raise ValueError("Variance requires at least two samples.")

    variance = z.var(dim = 0, correction = 1)
    std = torch.sqrt(variance + epsilon)
    loss = F.relu(gamma - std).mean()

    return loss


def covariance_loss(z):
    """
    Penalize off-diagonal covariance elements.
    z: [batch_size, latent_dim]
    """

    batch_size, latent_dim = z.shape

    if batch_size < 2:
        raise ValueError("Covariance requires at least two samples.")

    z_centered = z - z.mean(dim = 0)
    covariance = (z_centered.T @ z_centered) / (batch_size - 1)
    diagonal = torch.diag(torch.diag(covariance))
    off_diagonal = covariance - diagonal
    loss = off_diagonal.square().sum() / latent_dim

    return loss
