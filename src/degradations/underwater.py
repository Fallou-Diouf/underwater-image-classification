import cv2
import numpy as np
import torch

# Coefficients officiels de la consigne (ordre RGB)
BETA_COLOR_ATTENUATION = np.array([0.6, 0.2, 0.05], dtype=np.float32)
B_HAZE_BACKGROUND = np.array([0.1, 0.5, 0.6], dtype=np.float32)
GAMMA_HAZE = 0.3

# Grille expérimentale officielle : 4 dégradations x 5 niveaux = 20 configurations
DEGRADATION_CONFIGS = {
    "color_attenuation": {
        "display_name": "Color Attenuation",
        "param_name": "d",
        "levels": [1, 2, 4, 6, 8],
    },
    "haze": {
        "display_name": "Haze",
        "param_name": "d",
        "levels": [1, 2, 4, 6, 8],
    },
    "blur": {
        "display_name": "Gaussian Blur",
        "param_name": "sigma",
        "levels": [1, 2, 3, 4, 5],
    },
    "noise": {
        "display_name": "Gaussian Noise",
        "param_name": "sigma",
        "levels": [0.02, 0.05, 0.1, 0.15, 0.2],
    },
}


def apply_color_attenuation(img_tensor: torch.Tensor, d: float) -> torch.Tensor:
    """
    Applique l'atténuation chromatique selon Beer-Lambert :
        I' = I * exp(-beta * d), avec beta = (0.6, 0.2, 0.05) en RGB.
    Entrée/Sortie : Tensor float32 (C, H, W) dans [0.0, 1.0].
    """
    beta = torch.tensor(BETA_COLOR_ATTENUATION, dtype=img_tensor.dtype, device=img_tensor.device).view(3, 1, 1)
    attenuation_factor = torch.exp(-beta * float(d))
    degraded = img_tensor * attenuation_factor
    return torch.clamp(degraded, 0.0, 1.0)


def apply_haze(img_tensor: torch.Tensor, d: float) -> torch.Tensor:
    """
    Applique le modèle de voile sous-marin (diffusion) :
        I' = I * t + B * (1 - t), avec t = exp(-0.3 * d) et B = (0.1, 0.5, 0.6) en RGB.
    Entrée/Sortie : Tensor float32 (C, H, W) dans [0.0, 1.0].
    """
    t = float(np.exp(-GAMMA_HAZE * float(d)))
    bg = torch.tensor(B_HAZE_BACKGROUND, dtype=img_tensor.dtype, device=img_tensor.device).view(3, 1, 1)
    degraded = img_tensor * t + bg * (1.0 - t)
    return torch.clamp(degraded, 0.0, 1.0)


def apply_blur(img_tensor: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    Applique un flou gaussien isotrope via cv2.GaussianBlur.
    ksize=(0, 0) laisse OpenCV calculer automatiquement la taille impaire optimale selon sigma.
    Entrée/Sortie : Tensor float32 (C, H, W) dans [0.0, 1.0].
    """
    # Conversion (C, H, W) -> (H, W, C) NumPy float32
    img_np = img_tensor.detach().cpu().numpy().transpose(1, 2, 0).astype(np.float32)
    blurred_np = cv2.GaussianBlur(img_np, ksize=(0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
    blurred_np = np.clip(blurred_np, 0.0, 1.0)
    # Retour en Tensor (C, H, W)
    return torch.from_numpy(blurred_np.transpose(2, 0, 1)).to(dtype=img_tensor.dtype, device=img_tensor.device)


def apply_noise(img_tensor: torch.Tensor, sigma: float, rng: np.random.Generator | None = None) -> torch.Tensor:
    """
    Applique un bruit gaussien additif blanc :
        I' = I + N(0, sigma^2)
    Entrée/Sortie : Tensor float32 (C, H, W) dans [0.0, 1.0].
    """
    if rng is None:
        rng = np.random.default_rng(42)
    noise_np = rng.normal(loc=0.0, scale=float(sigma), size=tuple(img_tensor.shape)).astype(np.float32)
    noise_tensor = torch.from_numpy(noise_np).to(dtype=img_tensor.dtype, device=img_tensor.device)
    degraded = img_tensor + noise_tensor
    return torch.clamp(degraded, 0.0, 1.0)


def get_degradation_callable(degradation_name: str, level: float, seed: int = 42):
    """
    Retourne une fonction callable(img_tensor) -> img_tensor prête à être injectée dans FishDataset.
    Pour le bruit, réinitialise le générateur aléatoire à chaque appel de dataset ou utilise un rng dédié
    afin d'assurer une reproductibilité stricte.
    """
    if degradation_name == "color_attenuation":
        return lambda x: apply_color_attenuation(x, d=level)
    elif degradation_name == "haze":
        return lambda x: apply_haze(x, d=level)
    elif degradation_name == "blur":
        return lambda x: apply_blur(x, sigma=level)
    elif degradation_name == "noise":
        rng = np.random.default_rng(seed)
        return lambda x: apply_noise(x, sigma=level, rng=rng)
    else:
        raise ValueError(f"Dégradation inconnue : {degradation_name}")
