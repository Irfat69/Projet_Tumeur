"""Lecture et prétraitement des images, communs à l'entraînement, à l'évaluation et à l'app.

Le redimensionnement est bilinéaire (TensorFlow) et rien n'est appris sur le dataset.
Les images Figshare sont normalisées avec leur propre min et max.
"""

from pathlib import Path
import h5py
import numpy as np
from PIL import Image


def read_array(path):
    path = Path(path)
    if path.suffix.lower() == ".mat":
        with h5py.File(path, "r") as f:
            image = np.asarray(f["cjdata/image"], dtype=np.float32)
        if image.ndim != 2 or not np.isfinite(image).all():
            raise ValueError("Expected a finite 2D Figshare image")
        low, high = float(image.min()), float(image.max())
        image = (image - low) / (high - low) if high > low else np.zeros_like(image)
        return np.repeat(image[..., None], 3, axis=-1)
    with Image.open(path) as image:
        return validate_image(image)


HEAD_THRESHOLD = 0.08  # en fraction du 99e percentile d'intensité
INTENSITY_PERCENTILES = (1.0, 99.0)


def normalize_mri(array):
    return normalize_mri_with_box(array)[0]


def normalize_mri_with_box(array):
    """Enlève les différences qui ne viennent pas de l'anatomie : cadrage, bords, contraste.

    1. passage en niveaux de gris ; 2. recadrage carré autour de la tête ;
    3. normalisation de l'intensité par percentiles dans la tête.
    Chaque image est traitée seule, rien n'est appris sur le dataset.
    Renvoie aussi la position du recadrage, pour replacer le Grad-CAM ensuite.
    """
    array = np.asarray(array, dtype=np.float32)
    gray = array.mean(axis=-1) if array.ndim == 3 else array
    if gray.ndim != 2 or not np.isfinite(gray).all():
        raise ValueError("Expected a finite 2D or RGB image")
    # Percentile plutôt que max : un seul pixel très brillant ne fausse pas le seuil.
    reference = float(np.percentile(gray, 99))
    head = gray > HEAD_THRESHOLD * reference if reference > 0 else np.zeros_like(gray, bool)
    if head.sum() < 0.01 * head.size:
        head = np.ones_like(gray, dtype=bool)  # rien de détecté : on garde l'image entière
    rows, cols = np.flatnonzero(head.any(1)), np.flatnonzero(head.any(0))
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    patch, mask = gray[r0:r1, c0:c1], head[r0:r1, c0:c1]
    low, high = np.percentile(patch[mask], INTENSITY_PERCENTILES)
    scaled = np.clip((patch - low) / (high - low), 0, 1) if high > low else np.zeros_like(patch)
    scaled[~mask] = 0.0
    side = max(scaled.shape)
    canvas = np.zeros((side, side), dtype=np.float32)
    top, left = (side - scaled.shape[0]) // 2, (side - scaled.shape[1]) // 2
    canvas[top : top + scaled.shape[0], left : left + scaled.shape[1]] = scaled
    box = (int(r0), int(c0), int(r1 - r0), int(c1 - c0), int(top), int(left))
    return np.repeat(canvas[..., None], 3, axis=-1), box


def validate_image(image):
    if not isinstance(image, Image.Image):
        raise ValueError("Upload a valid MRI image (PNG or JPEG).")
    if min(image.size) < 16 or image.width * image.height > 25_000_000:
        raise ValueError("Image dimensions must be at least 16 px and at most 25 megapixels.")
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    if not np.isfinite(array).all():
        raise ValueError("Image contains non-finite pixels.")
    return array


def resize_array(array, size=224):
    import tensorflow as tf

    return tf.image.resize(
        np.asarray(array, dtype=np.float32), (size, size), method="bilinear"
    ).numpy()


def prepare_image(image, size=224, normalize=False):
    array = validate_image(image)
    return resize_array(normalize_mri(array) if normalize else array, size)[None, ...]


def legacy_batch(paths, task, size=224):
    """Reproduit exactement la lecture des images de mes premiers scripts (pour réévaluer les anciens modèles)."""
    import tensorflow as tf

    arrays = []
    for path in paths:
        if task == "binary":
            image = tf.image.decode_image(
                tf.io.read_file(str(path)), channels=3, expand_animations=False
            )
            array = tf.image.resize(tf.cast(image, tf.float32), (size, size)) / 255.0
        else:
            array = tf.image.resize(read_array(path), (size, size))
        arrays.append(np.asarray(array, dtype=np.float32))
    return np.stack(arrays)
