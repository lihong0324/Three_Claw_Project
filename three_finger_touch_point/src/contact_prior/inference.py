"""Dense contact-map inference, independent from region extraction."""

import numpy as np
import torch

from contact_gen.cmtdiffusion.common.sampling import ddim_sample, ddim_sample_prior

from .model_loader import LoadedContactModel


@torch.inference_mode()
def predict_contact_scores(
    model: LoadedContactModel,
    points: np.ndarray | torch.Tensor,
    *,
    action_text: str = "use",
    object_name: str = "query",
    guidance: float = 2.0,
    steps: int = 50,
    seed: int | None = None,
) -> np.ndarray:
    xyz = torch.as_tensor(points, dtype=torch.float32, device=model.device)
    if xyz.ndim == 2:
        xyz = xyz.unsqueeze(0)
    if xyz.ndim != 3 or xyz.shape[0] != 1 or xyz.shape[-1] != 3:
        raise ValueError(f"Expected points [N,3] or [1,N,3], got {tuple(xyz.shape)}")
    if xyz.shape[1] != 2048:
        raise ValueError(
            f"This checkpoint was trained with 2048 points; got {xyz.shape[1]}"
        )
    if seed is not None:
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    common = dict(
        net=model.network,
        obj_verts=xyz,
        action_texts=[action_text],
        obj_names=[object_name],
        diffusion_hyperparams=model.diffusion,
        guidance_w=float(guidance),
        n_ddim_steps=int(steps),
        contact_mean=model.contact_mean,
        contact_std=model.contact_std,
    )
    if model.prior_input:
        prediction = ddim_sample_prior(
            **common,
            prior_align=model.prior_align,
            prior_knn=model.prior_knn,
            prior_temperature=model.prior_temperature,
        )
    else:
        prediction = ddim_sample(**common)
    return prediction[0, :, 0].clamp(0.0, 1.0).cpu().numpy()
