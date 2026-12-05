#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gradient Metrics
"""

import torch

def get_gradients(loss, parameters, retain_graph):
    """
    Calculate gradients without accumulating
    them in parameter.grad.
    """

    return torch.autograd.grad(outputs = loss,
                               inputs = parameters,
                               retain_graph = retain_graph,
                               create_graph = False)


def flatten_gradients(gradients):
    """
    Convert parameter gradients into
    a single vector.
    """

    flattened = []

    for gradient in gradients:
        flattened.append(gradient.detach().reshape(-1))

    return torch.cat(flattened)


def gradient_norm(gradient):

    return torch.linalg.vector_norm(gradient, ord = 2).item()


def gradient_rms(gradient):

    return gradient_norm(gradient) / (gradient.numel() ** 0.5)


def gradient_cosine(gradient_a, gradient_b):

    norm_a = torch.linalg.vector_norm(gradient_a)
    norm_b = torch.linalg.vector_norm(gradient_b)

    if norm_a.item() == 0 or norm_b.item() == 0:
        return float("nan")

    # Normalize before computing dot product.
    unit_a = gradient_a / norm_a
    unit_b = gradient_b / norm_b

    cosine = torch.dot(unit_a, unit_b)

    return cosine.clamp(-1, 1).item()


def gradient_ratio(numerator, denominator):

    if denominator == 0:
        return float("nan")

    return numerator / denominator


def gradient_cancellation(grad_pred,
                          grad_var,
                          grad_cov,
                          lambda_pred,
                          mu_var,
                          nu_cov):

    weighted_pred = lambda_pred * grad_pred
    weighted_var = mu_var * grad_var
    weighted_cov = nu_cov * grad_cov

    total_gradient = (weighted_pred + weighted_var + weighted_cov)

    individual_norms = (gradient_norm(weighted_pred)
                        + gradient_norm(weighted_var)
                        + gradient_norm(weighted_cov))

    return gradient_ratio(gradient_norm(total_gradient), individual_norms)


