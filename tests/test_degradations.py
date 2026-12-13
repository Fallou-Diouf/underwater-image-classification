import numpy as np
import torch
from src.degradations.underwater import (
    apply_color_attenuation,
    apply_haze,
    apply_blur,
    apply_noise,
)


def test_all_degradations() -> None:
    # Image synthétique constante RGB = (0.8, 0.8, 0.8) de dimension (3, 224, 224)
    img = torch.full((3, 224, 224), 0.8, dtype=torch.float32)

    # 1. Vérification numérique exacte : Color Attenuation (d = 4)
    out_ca = apply_color_attenuation(img, d=4)
    assert out_ca.shape == (3, 224, 224)
    assert out_ca.min() >= 0.0 and out_ca.max() <= 1.0
    expected_r = 0.8 * np.exp(-0.6 * 4)
    expected_g = 0.8 * np.exp(-0.2 * 4)
    expected_b = 0.8 * np.exp(-0.05 * 4)
    assert np.isclose(out_ca[0, 0, 0].item(), expected_r, atol=1e-5)
    assert np.isclose(out_ca[1, 0, 0].item(), expected_g, atol=1e-5)
    assert np.isclose(out_ca[2, 0, 0].item(), expected_b, atol=1e-5)

    # 2. Vérification numérique exacte : Haze (d = 4)
    img_dark = torch.full((3, 224, 224), 0.05, dtype=torch.float32)
    out_haze = apply_haze(img_dark, d=4)
    t = np.exp(-0.3 * 4)
    expected_haze_r = 0.05 * t + 0.1 * (1 - t)
    expected_haze_g = 0.05 * t + 0.5 * (1 - t)
    expected_haze_b = 0.05 * t + 0.6 * (1 - t)
    assert np.isclose(out_haze[0, 0, 0].item(), expected_haze_r, atol=1e-5)
    assert np.isclose(out_haze[1, 0, 0].item(), expected_haze_g, atol=1e-5)
    assert np.isclose(out_haze[2, 0, 0].item(), expected_haze_b, atol=1e-5)

    # 3. Vérification Blur (sigma = 5) : un champ constant doit rester constant
    out_blur = apply_blur(img, sigma=5)
    assert out_blur.shape == (3, 224, 224)
    assert np.isclose(out_blur.mean().item(), 0.8, atol=1e-5)

    # 4. Vérification Noise (sigma = 0.2) : bornes [0, 1] et écart-type cohérent
    rng = np.random.default_rng(42)
    img_mid = torch.full((3, 224, 224), 0.5, dtype=torch.float32)
    out_noise = apply_noise(img_mid, sigma=0.2, rng=rng)
    assert out_noise.min() >= 0.0 and out_noise.max() <= 1.0
    measured_std = (out_noise - img_mid).std().item()
    assert 0.18 < measured_std < 0.22

    print("[SUCCÈS] Tous les tests unitaires des 4 dégradations sont validés !")


if __name__ == "__main__":
    test_all_degradations()
