#mohamed ait brahim
#D136152996

"""
TP Convolution - ML2 IAILS6 2025-2026
Application des filtres de convolution sur les images

Auteur: Étudiant Master ML/IA
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
import time


# ─────────────────────────────────────────────
#  1. Chargement de l'image
# ─────────────────────────────────────────────

def image_load(image_path, channel=None):
    """
    Charge une image depuis le disque.

    Parameters
    ----------
    image_path : str
        Chemin vers l'image.
    channel : int or None
        1 pour forcer grayscale, 3 pour forcer RGB.
        Si None, détection automatique.

    Returns
    -------
    image : np.ndarray
        Image chargée (2D si gray, 3D si RGB).
    mode : str
        'gray' ou 'rgb'
    """
    assert os.path.exists(image_path), f"Fichier introuvable : {image_path}"

    if channel == 1:
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        assert image is not None, "Erreur : impossible de charger l'image en niveaux de gris"
        assert len(image.shape) == 2, "L'image chargée n'est pas en niveaux de gris"
        return image, 'gray'

    elif channel == 3:
        image = cv2.imread(image_path)
        assert image is not None, "Erreur : impossible de charger l'image RGB"
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        assert len(image.shape) == 3 and image.shape[2] == 3, "L'image chargée n'a pas 3 canaux"
        return image, 'rgb'

    else:
        # Détection automatique
        raw = cv2.imread(image_path)
        assert raw is not None, f"Impossible de lire l'image : {image_path}"

        # si les 3 canaux sont identiques -> image grayscale déguisée en RGB
        if len(raw.shape) == 3:
            b, g, r = raw[:, :, 0], raw[:, :, 1], raw[:, :, 2]
            if np.array_equal(b, g) and np.array_equal(b, r):
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                return image, 'gray'
            else:
                image = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
                return image, 'rgb'
        else:
            # déjà en 2D
            return raw, 'gray'


# ─────────────────────────────────────────────
#  2. Convolution canal unique
# ─────────────────────────────────────────────

def convolve_channel(image, kernel, pad_mode='constant'):
    """
    Applique une convolution 2D sur un canal unique.

    Parameters
    ----------
    image  : np.ndarray (H, W)
    kernel : np.ndarray (kH, kW)
    pad_mode : str  — 'constant', 'reflect', 'edge'

    Returns
    -------
    output : np.ndarray (H, W) float32
    """
    # -- validations --
    assert isinstance(image, np.ndarray), "image doit être un ndarray"
    assert isinstance(kernel, np.ndarray), "kernel doit être un ndarray"
    assert len(image.shape) == 2, "convolve_channel attend une image 2D"
    assert image.shape[0] >= kernel.shape[0], "Image trop petite (hauteur) pour ce kernel"
    assert image.shape[1] >= kernel.shape[1], "Image trop petite (largeur) pour ce kernel"
    assert pad_mode in ('constant', 'reflect', 'edge'), \
        f"pad_mode inconnu : {pad_mode}. Choisir parmi constant/reflect/edge"

    img_h, img_w = image.shape
    k_h, k_w = kernel.shape
    pad_h, pad_w = k_h // 2, k_w // 2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode=pad_mode)
    output = np.zeros_like(image, dtype=np.float32)

    for i in range(img_h):
        for j in range(img_w):
            region = padded[i:i + k_h, j:j + k_w]
            output[i, j] = np.sum(region * kernel)

    # -- assertion sortie --
    assert output.shape == image.shape, \
        f"Taille sortie {output.shape} != taille image {image.shape}"

    return output


# ─────────────────────────────────────────────
#  3. Convolution générale (gray ou RGB)
# ─────────────────────────────────────────────

def apply_convolution(image, kernel, pad_mode='constant'):
    """
    Applique un filtre de convolution sur une image gray ou RGB.

    Parameters
    ----------
    image    : np.ndarray  (H,W) ou (H,W,3)
    kernel   : np.ndarray  (kH, kW) — doit être carré et de taille impaire
    pad_mode : str

    Returns
    -------
    output : np.ndarray uint8, même shape que image
    """
    # -- assertions d'entrée --
    assert isinstance(image, np.ndarray), "L'image doit être un tableau NumPy"
    assert isinstance(kernel, np.ndarray), "Le noyau doit être un tableau NumPy"
    assert len(kernel.shape) == 2, "Le noyau doit être une matrice 2D"
    assert kernel.shape[0] == kernel.shape[1], "Le noyau doit être carré"
    assert kernel.shape[0] % 2 == 1, "Le noyau doit avoir une taille impaire"
    assert len(image.shape) in [2, 3], "L'image doit être 2D (gray) ou 3D (RGB)"

    if len(image.shape) == 3:
        assert image.shape[2] == 3, "L'image RGB doit avoir exactement 3 canaux"
        h, w, c = image.shape
        output = np.zeros_like(image, dtype=np.float32)
        for ch in range(c):
            output[:, :, ch] = convolve_channel(image[:, :, ch], kernel, pad_mode)
        # -- assertion sortie RGB --
        assert output.shape == (h, w, 3), "Taille sortie RGB incorrecte"
    else:
        h, w = image.shape
        output = convolve_channel(image, kernel, pad_mode)
        # -- assertion sortie gray --
        assert output.shape == (h, w), "Taille sortie gray incorrecte"

    output = np.clip(output, 0, 255).astype(np.uint8)
    return output


# ─────────────────────────────────────────────
#  4. Affichage
# ─────────────────────────────────────────────

def display_images(original, filtered_images, titles, main_title="Résultats des filtres"):
    """
    Affiche l'image originale + toutes les images filtrées dans une seule figure.

    Parameters
    ----------
    original        : np.ndarray  image originale
    filtered_images : list[np.ndarray]
    titles          : list[str]   (même longueur que filtered_images)
    main_title      : str
    """
    n = len(filtered_images) + 1
    cols = min(4, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    fig.suptitle(main_title, fontsize=16, fontweight='bold')

    axes = np.array(axes).flatten()

    # Image originale
    axes[0].imshow(original, cmap='gray' if original.ndim == 2 else None)
    axes[0].set_title("Image Originale", fontsize=10)
    axes[0].axis('off')

    for idx, (img, title) in enumerate(zip(filtered_images, titles), start=1):
        axes[idx].imshow(img, cmap='gray' if img.ndim == 2 else None)
        axes[idx].set_title(title, fontsize=9)
        axes[idx].axis('off')

    # Cacher les axes inutilisés
    for ax in axes[n:]:
        ax.set_visible(False)

    plt.tight_layout()
    plt.show()


def display_histograms(original, filtered_image, title="Histogramme avant/après"):
    """Affiche les histogrammes avant et après filtrage."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(title)

    def _hist(ax, img, label):
        if img.ndim == 2:
            ax.hist(img.ravel(), bins=256, range=(0, 255), color='gray', alpha=0.7)
        else:
            colors = ['red', 'green', 'blue']
            for c, col in enumerate(colors):
                ax.hist(img[:, :, c].ravel(), bins=256, range=(0, 255),
                        color=col, alpha=0.5, label=col)
            ax.legend()
        ax.set_title(label)
        ax.set_xlabel("Valeur pixel")
        ax.set_ylabel("Fréquence")

    _hist(axes[0], original, "Original")
    _hist(axes[1], filtered_image, "Filtré")
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────
#  5. Sauvegarde
# ─────────────────────────────────────────────

def save_results(image, filename, output_dir, is_rgb=False):
    """
    Sauvegarde une image dans le dossier de résultats.

    Parameters
    ----------
    image      : np.ndarray
    filename   : str   (ex: 'blur_gray.jpg')
    output_dir : str   (ex: 'results/gray')
    is_rgb     : bool  — si True, convertit RGB→BGR avant sauvegarde
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    if is_rgb and image.ndim == 3:
        cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    else:
        cv2.imwrite(path, image)
    print(f"  ✓ Sauvegardé : {path}")


# ─────────────────────────────────────────────
#  6. Définition des noyaux
# ─────────────────────────────────────────────

def get_kernels():
    """
    Retourne un dictionnaire contenant tous les noyaux de convolution.
    Les noyaux sont organisés par taille.
    """
    kernels = {}

    # --- 3x3 ---

    # Identité
    kernels['identity_3x3'] = np.array([
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0]
    ], dtype=np.float32)

    # Flou (moyenne)
    kernels['blur_3x3'] = np.ones((3, 3), dtype=np.float32) / 9.0

    # Flou boîte (box blur)
    kernels['box_blur_3x3'] = np.ones((3, 3), dtype=np.float32) / 9.0

    # Flou gaussien 3x3 (approximation)
    kernels['gaussian_blur_3x3'] = np.array([
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]
    ], dtype=np.float32) / 16.0

    # Netteté (sharpen)
    kernels['sharpen_3x3'] = np.array([
        [ 0, -1,  0],
        [-1,  5, -1],
        [ 0, -1,  0]
    ], dtype=np.float32)

    # Netteté forte
    kernels['strong_sharpen_3x3'] = np.array([
        [-1, -1, -1],
        [-1,  9, -1],
        [-1, -1, -1]
    ], dtype=np.float32)

    # Sobel horizontal
    kernels['sobel_h_3x3'] = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float32)

    # Sobel vertical
    kernels['sobel_v_3x3'] = np.array([
        [-1, -2, -1],
        [ 0,  0,  0],
        [ 1,  2,  1]
    ], dtype=np.float32)

    # Laplacien
    kernels['laplacian_3x3'] = np.array([
        [ 0,  1,  0],
        [ 1, -4,  1],
        [ 0,  1,  0]
    ], dtype=np.float32)

    # Laplacien étendu (diagonales incluses)
    kernels['laplacian_full_3x3'] = np.array([
        [1,  1, 1],
        [1, -8, 1],
        [1,  1, 1]
    ], dtype=np.float32)

    # Emboss (relief)
    kernels['emboss_3x3'] = np.array([
        [-2, -1,  0],
        [-1,  1,  1],
        [ 0,  1,  2]
    ], dtype=np.float32)

    # Détection de contours (Prewitt horizontal)
    kernels['prewitt_h_3x3'] = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]
    ], dtype=np.float32)

    # Détection de contours (Prewitt vertical)
    kernels['prewitt_v_3x3'] = np.array([
        [-1, -1, -1],
        [ 0,  0,  0],
        [ 1,  1,  1]
    ], dtype=np.float32)

    # Motion blur horizontal 3x3
    kernels['motion_blur_3x3'] = np.array([
        [1/3, 0, 0],
        [0, 1/3, 0],
        [0, 0, 1/3]
    ], dtype=np.float32)

    # --- 5x5 ---

    # Flou gaussien 5x5
    kernels['gaussian_blur_5x5'] = np.array([
        [1,  4,  6,  4, 1],
        [4, 16, 24, 16, 4],
        [6, 24, 36, 24, 6],
        [4, 16, 24, 16, 4],
        [1,  4,  6,  4, 1]
    ], dtype=np.float32) / 256.0

    # Flou moyen 5x5
    kernels['blur_5x5'] = np.ones((5, 5), dtype=np.float32) / 25.0

    # Sharpen 5x5
    k_sharpen_5 = -1 * np.ones((5, 5), dtype=np.float32)
    k_sharpen_5[2, 2] = 25
    k_sharpen_5 /= k_sharpen_5.sum() if k_sharpen_5.sum() != 0 else 1
    kernels['sharpen_5x5'] = np.array([
        [-1, -1, -1, -1, -1],
        [-1,  2,  2,  2, -1],
        [-1,  2,  9,  2, -1],
        [-1,  2,  2,  2, -1],
        [-1, -1, -1, -1, -1]
    ], dtype=np.float32)

    # Motion blur diagonal 5x5
    kernels['motion_blur_5x5'] = np.eye(5, dtype=np.float32) / 5.0

    # --- 7x7 ---

    # Flou gaussien 7x7 (sigma ~1.5)
    def gaussian_kernel(size, sigma):
        k = size // 2
        x, y = np.mgrid[-k:k+1, -k:k+1]
        g = np.exp(-(x**2 + y**2) / (2 * sigma**2))
        return g / g.sum()

    kernels['gaussian_blur_7x7'] = gaussian_kernel(7, 1.5).astype(np.float32)

    # Flou moyen 7x7
    kernels['blur_7x7'] = np.ones((7, 7), dtype=np.float32) / 49.0

    # Motion blur horizontal 7x7
    mb7 = np.zeros((7, 7), dtype=np.float32)
    mb7[3, :] = 1.0 / 7.0
    kernels['motion_blur_h_7x7'] = mb7

    return kernels


def get_random_kernels(seed=42):
    """
    Génère des noyaux aléatoires de tailles 3x3, 5x5, 7x7.
    Le seed est fixé pour la reproductibilité.
    """
    np.random.seed(seed)
    random_kernels = {}

    for size in [3, 5, 7]:
        k = np.random.randn(size, size).astype(np.float32)
        # on normalise pour éviter des valeurs explosives
        k = k / (np.abs(k).sum() + 1e-8)
        random_kernels[f'random_{size}x{size}_seed{seed}'] = k

    return random_kernels


# ─────────────────────────────────────────────
#  7. Comparaison padding modes
# ─────────────────────────────────────────────

def compare_padding_modes(image, kernel, title="Comparaison des modes de padding"):
    """Compare les trois modes de padding sur une même image/kernel."""
    modes = ['constant', 'reflect', 'edge']
    filtered = [apply_convolution(image, kernel, pad_mode=m) for m in modes]
    display_images(image, filtered, modes, main_title=title)


def compare_kernel_sizes(image, kernel_name_prefix, kernels_dict,
                         title="Comparaison des tailles de noyaux"):
    """Compare les résultats d'un même type de filtre pour différentes tailles."""
    matching = {k: v for k, v in kernels_dict.items() if k.startswith(kernel_name_prefix)}
    filtered = []
    titles = []
    for name, k in matching.items():
        filtered.append(apply_convolution(image, k))
        titles.append(name)
    if filtered:
        display_images(image, filtered, titles, main_title=title)


# ─────────────────────────────────────────────
#  8. Pipeline principal
# ─────────────────────────────────────────────

def run_pipeline(gray_path, rgb_path, results_dir="results"):
    """
    Lance tout le pipeline : charge les images, applique tous les filtres,
    affiche et sauvegarde les résultats.
    """
    print("=" * 60)
    print("   TP Convolution - ML2 IAILS6")
    print("=" * 60)

    # Chargement
    gray_img, _ = image_load(gray_path, channel=1)
    rgb_img, _  = image_load(rgb_path,  channel=3)
    print(f"\nImage gray : {gray_img.shape}")
    print(f"Image RGB  : {rgb_img.shape}")

    all_kernels = get_kernels()
    rand_kernels = get_random_kernels(seed=42)
    all_kernels.update(rand_kernels)

    # ---- Filtres sur gray ----
    print("\n[1/4] Application des filtres sur l'image GRAYSCALE...")
    t0 = time.time()
    gray_results = {}
    for name, k in all_kernels.items():
        gray_results[name] = apply_convolution(gray_img, k)
    print(f"  → Terminé en {time.time()-t0:.2f}s")

    # ---- Filtres sur RGB ----
    print("[2/4] Application des filtres sur l'image RGB...")
    t0 = time.time()
    rgb_results = {}
    for name, k in all_kernels.items():
        rgb_results[name] = apply_convolution(rgb_img, k)
    print(f"  → Terminé en {time.time()-t0:.2f}s")

    # ---- Affichage ----
    print("[3/4] Affichage des résultats...")

    # Sélection d'un sous-ensemble lisible pour l'affichage
    display_keys = [
        'blur_3x3', 'gaussian_blur_3x3', 'sharpen_3x3',
        'sobel_h_3x3', 'sobel_v_3x3', 'laplacian_3x3',
        'emboss_3x3', 'motion_blur_3x3',
        'random_3x3_seed42', 'random_5x5_seed42'
    ]

    display_images(
        gray_img,
        [gray_results[k] for k in display_keys],
        display_keys,
        main_title="Filtres de convolution — Image Grayscale"
    )

    display_images(
        rgb_img,
        [rgb_results[k] for k in display_keys],
        display_keys,
        main_title="Filtres de convolution — Image RGB"
    )

    # Histogrammes
    display_histograms(gray_img, gray_results['gaussian_blur_3x3'],
                       "Histogramme — Gaussian Blur (Gray)")

    # Comparaison padding
    compare_padding_modes(gray_img, all_kernels['sobel_h_3x3'],
                          "Padding modes — Sobel H (Gray)")

    # Comparaison tailles kernel
    compare_kernel_sizes(gray_img, 'blur', all_kernels,
                         "Comparaison taille kernel — Flou (Gray)")

    # ---- Sauvegarde ----
    print("[4/4] Sauvegarde des résultats...")
    for name, img in gray_results.items():
        save_results(img, f"{name}.jpg", os.path.join(results_dir, "gray"))
    for name, img in rgb_results.items():
        save_results(img, f"{name}.jpg", os.path.join(results_dir, "rgb"), is_rgb=True)

    print("\n✅ Pipeline terminé.")


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    # Utilise les chemins passés en arguments ou des chemins par défaut
    gray_path = sys.argv[1] if len(sys.argv) > 1 else "data/grayscale/test_gray.png"
    rgb_path  = sys.argv[2] if len(sys.argv) > 2 else "data/rgb/test_rgb.png"

    run_pipeline(gray_path, rgb_path)
