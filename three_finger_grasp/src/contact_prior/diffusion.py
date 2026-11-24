"""Diffusion schedule construction kept separate from model loading."""

import torch


def build_diffusion_schedule(config: dict, device: torch.device) -> dict:
    steps = int(config["T"])
    beta = torch.linspace(
        float(config["beta_0"]), float(config["beta_T"]), steps, device=device
    )
    alpha = 1.0 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    beta_tilde = beta.clone()
    beta_tilde[1:] *= (1.0 - alpha_bar[:-1]) / (1.0 - alpha_bar[1:])
    return {
        "T": steps,
        "Beta": beta,
        "Alpha": alpha,
        "Alpha_bar": alpha_bar,
        "Sigma": torch.sqrt(beta_tilde),
    }
