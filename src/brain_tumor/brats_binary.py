"""Construction du jeu binaire à partir de BraTS 2020 (correction du biais de source).

Problème de départ : dans les datasets Kaggle, les tumeurs et les images saines
ne viennent pas des mêmes collections, donc le modèle pouvait reconnaître la
source au lieu de la tumeur. Ici, les deux classes viennent de BraTS (même
séquence T1ce, même prétraitement) :

* coupes avec tumeur : au moins MIN_TUMOR_AREA voxels dans le masque ;
* coupes sans tumeur : masque vide et au moins GAP_SLICES coupes d'écart avec la tumeur ;
* dans chaque split et chaque tranche de hauteur du cerveau (0 = bas, 1 = haut),
  on prend autant de coupes avec que sans tumeur, en général chez des patients
  différents. Ma première version appariait les coupes chez le même patient,
  mais les coupes saines étaient alors toujours loin de la tumeur (sommet du
  crâne contre cervelet) : le modèle aurait appris l'anatomie, pas la lésion.

Les patients sont répartis en train/validation/test AVANT d'extraire les coupes.
Toutes les règles sont fixées avant l'entraînement, sans regarder le test.

Limites : les coupes saines viennent de patients malades (pas de sujets sains),
les images BraTS sont sans crâne, et il n'y a que des gliomes.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CACHE = (
    Path.home() / ".cache/kagglehub/datasets/awsaf49/brats20-dataset-training-validation/versions/1"
)
OUT = ROOT / "outputs/brats_binary"

SEED = 42
SPLIT_FRACTIONS = (0.6, 0.2, 0.2)
MIN_TUMOR_AREA = 300  # en voxels (~3 cm² à 1 mm) : en dessous, la lésion est souvent invisible
GAP_SLICES = 5  # écart minimum (en coupes) entre une coupe saine et la tumeur la plus proche
MIN_BRAIN_FRACTION = 0.35  # par rapport à la plus grande surface de cerveau du patient
MAX_PER_PATIENT_CLASS = 5
LEVEL_BINS = 20
SIZE = 224


def _patients(cache):
    folders = sorted(p for p in cache.rglob("BraTS20_Training_*") if p.is_dir())
    return [f for f in folders if any(f.glob("*_t1ce.nii*"))]


def _segmentation(folder):
    # Un patient de BraTS 2020 a un masque mal nommé ("W39_1998.09.19_Segm.nii"), d'où la recherche large.
    found = sorted(p for p in folder.iterdir() if "seg" in p.name.lower() and ".nii" in p.name)
    if len(found) != 1:
        raise ValueError(f"Expected one segmentation in {folder.name}, found {len(found)}")
    return found[0]


def split_patients(keys, seed=SEED, fractions=SPLIT_FRACTIONS):
    """Répartit les patients en train/validation/test (toujours la même répartition)."""
    keys = sorted(keys)
    order = np.random.default_rng(seed).permutation(len(keys))
    n_train = round(fractions[0] * len(keys))
    n_val = round(fractions[1] * len(keys))
    names = ["train"] * n_train + ["validation"] * n_val
    names += ["test"] * (len(keys) - len(names))
    return {keys[i]: names[rank] for rank, i in enumerate(order)}


def normalize_volume(volume, brain):
    """Normalise l'intensité de chaque volume dans le cerveau (rien n'est appris sur le dataset)."""
    low, high = np.percentile(volume[brain], (0.5, 99.5))
    if not high > low:
        raise ValueError("Constant brain intensities")
    scaled = np.clip((volume - low) / (high - low), 0.0, 1.0)
    scaled[~brain] = 0.0
    return scaled


def candidate_slices(tumor_area, brain_area):
    """Renvoie les coupes saines possibles, les coupes tumorales possibles et le niveau de chaque coupe."""
    tumor_area, brain_area = np.asarray(tumor_area), np.asarray(brain_area)
    fraction = brain_area / max(float(brain_area.max()), 1.0)
    level_ok = fraction >= MIN_BRAIN_FRACTION
    z = np.arange(len(tumor_area))
    with_brain = np.flatnonzero(brain_area > 0)
    low, high = (with_brain[0], with_brain[-1]) if len(with_brain) else (0, 1)
    level = (z - low) / max(high - low, 1)
    tumor_z = np.flatnonzero(tumor_area > 0)
    if not len(tumor_z):
        return np.array([], int), np.array([], int), level
    # Pour chaque coupe : distance (en coupes) à la tumeur la plus proche.
    distance = np.min(np.abs(z[:, None] - tumor_z[None, :]), axis=1)
    negatives = np.flatnonzero(level_ok & (tumor_area == 0) & (distance >= GAP_SLICES))
    positives = np.flatnonzero(level_ok & (tumor_area >= MIN_TUMOR_AREA))
    return negatives, positives, level


def match_levels(candidates, seed=SEED, bins=LEVEL_BINS, cap=MAX_PER_PATIENT_CLASS, per_band=1):
    """Tire autant de coupes avec que sans tumeur dans chaque tranche de niveau.

    candidates : liste de (patient, z, label, niveau), toutes du même split.
    Au plus `per_band` coupes par patient, classe et tranche, et `cap` par patient et classe.
    """
    rng = np.random.default_rng(seed)
    by_band = {}
    for key, z, label, level in candidates:
        band = min(int(level * bins), bins - 1)
        by_band.setdefault(band, {0: [], 1: []})[label].append((key, int(z)))
    used = Counter()
    chosen = []
    for band in rng.permutation(sorted(by_band)):
        picks = {}
        for label in (0, 1):
            pool = by_band[band][label]
            seen, unique = Counter(), []
            for i in rng.permutation(len(pool)):
                key, z = pool[i]
                if seen[key] < per_band and used[(key, label)] + seen[key] < cap:
                    seen[key] += 1
                    unique.append((key, z))
            picks[label] = unique
        n = min(len(picks[0]), len(picks[1]))
        for label in (0, 1):
            for key, z in picks[label][:n]:
                used[(key, label)] += 1
                chosen.append((key, z, label))
    return sorted(chosen)


def crop_to_brain(slice_2d, brain_2d, size=SIZE):
    """Recadre en carré autour du cerveau puis redimensionne (enlève les indices de cadrage)."""
    rows, cols = np.flatnonzero(brain_2d.any(1)), np.flatnonzero(brain_2d.any(0))
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    side = max(r1 - r0, c1 - c0)
    canvas = np.zeros((side, side), dtype=np.float32)
    patch = slice_2d[r0:r1, c0:c1]
    top, left = (side - patch.shape[0]) // 2, (side - patch.shape[1]) // 2
    canvas[top : top + patch.shape[0], left : left + patch.shape[1]] = patch
    image = Image.fromarray(np.uint8(np.round(canvas * 255))).resize(
        (size, size), Image.Resampling.BILINEAR
    )
    return image.convert("RGB"), int(side)


def build(cache=CACHE, out=OUT, cap=MAX_PER_PATIENT_CLASS, per_band=1):
    import nibabel as nib

    if not cache.is_dir():
        raise FileNotFoundError(f"BraTS cache absent: {cache}")
    out = Path(out)
    if (out / "manifest.json").exists():
        raise FileExistsError(f"Refusing to overwrite {out}; choose a new directory")
    (out / "images").mkdir(parents=True, exist_ok=True)
    folders = _patients(cache)
    keys = {f: hashlib.sha256(f.name.encode()).hexdigest()[:16] for f in folders}
    split = split_patients(keys.values())

    def load(folder):
        scan = nib.as_closest_canonical(nib.load(next(folder.glob("*_t1ce.nii*"))))
        seg = nib.as_closest_canonical(nib.load(_segmentation(folder)))
        if scan.shape != seg.shape or not np.allclose(scan.affine, seg.affine):
            raise ValueError("Incompatible image/mask grids")
        volume = np.asarray(scan.dataobj, dtype=np.float32)
        if not np.isfinite(volume).all():
            raise ValueError("Non-finite intensities")
        return volume, np.asarray(seg.dataobj) > 0, volume > 0

    # 1er passage : pour chaque patient, on liste les coupes candidates et leur niveau.
    candidates, info, rejected = {name: [] for name in set(split.values())}, {}, []
    for index, folder in enumerate(folders):
        key = keys[folder]
        try:
            _, mask, brain = load(folder)
            tumor_area, brain_area = mask.sum(axis=(0, 1)), brain.sum(axis=(0, 1))
            negatives, positives, level = candidate_slices(tumor_area, brain_area)
            if not len(negatives) and not len(positives):
                raise ValueError("No eligible slice")
            for label, zs in ((0, negatives), (1, positives)):
                candidates[split[key]] += [(key, z, label, level[z]) for z in zs]
            info[key] = (folder, tumor_area, brain_area, level)
        except (
            Exception
        ) as error:  # on note l'erreur et on continue, les exclusions sont dans le manifest
            rejected.append({"group": key, "split": split[key], "reason": str(error)})
        if (index + 1) % 50 == 0:
            print(f"BraTS candidates: {index + 1}/{len(folders)} patients", flush=True)

    # Appariement par niveau dans chaque split, puis 2e passage : on n'écrit que les coupes retenues.
    chosen = [
        c
        for name in sorted(candidates)
        for c in match_levels(candidates[name], cap=cap, per_band=per_band)
    ]
    per_patient = {}
    for key, z, label in chosen:
        per_patient.setdefault(key, []).append((z, label))
    items = []
    for index, (key, slices) in enumerate(sorted(per_patient.items())):
        folder, tumor_area, brain_area, level = info[key]
        volume, _, brain = load(folder)
        volume = normalize_volume(volume, brain)
        for z, label in slices:
            image, side = crop_to_brain(np.rot90(volume[:, :, z]), np.rot90(brain[:, :, z]))
            path = out / "images" / f"{key}_z{z:03d}_{label}.png"
            image.save(path)
            items.append(
                {
                    "path": str(path),
                    "label": label,
                    "group": key,
                    "split": split[key],
                    "slice": int(z),
                    "relative_level": float(level[z]),
                    "tumor_area": int(tumor_area[z]),
                    "brain_fraction": float(brain_area[z] / brain_area.max()),
                    "crop_side": side,
                }
            )
        if (index + 1) % 50 == 0:
            print(f"BraTS slices written: {index + 1}/{len(per_patient)} patients", flush=True)
    summary = {
        "patients": len(folders),
        "patients_used": len({x["group"] for x in items}),
        "rejected": dict(Counter(r["reason"] for r in rejected)),
        "images": dict(
            Counter(f"{x['split']}/{'tumor' if x['label'] else 'no_tumor'}" for x in items)
        ),
        "rules": {
            "seed": SEED,
            "split_fractions": SPLIT_FRACTIONS,
            "min_tumor_area_voxels": MIN_TUMOR_AREA,
            "gap_slices": GAP_SLICES,
            "min_brain_fraction": MIN_BRAIN_FRACTION,
            "max_per_patient_and_class": cap,
            "max_per_patient_class_and_band": per_band,
            "level_bins": LEVEL_BINS,
            "matching": "equal class counts per relative axial level band, within each split",
            "modality": "T1ce",
            "normalization": "per-volume 0.5-99.5 percentile clip inside brain",
            "crop": "square brain bounding box, zero padded, bilinear 224",
        },
    }
    (out / "manifest.json").write_text(
        json.dumps({"summary": summary, "items": items, "rejected": rejected}, indent=2)
    )
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the source-matched BraTS binary dataset")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cap", type=int, default=MAX_PER_PATIENT_CLASS)
    parser.add_argument("--per-band", type=int, default=1)
    args = parser.parse_args()
    build(args.cache, args.out, args.cap, args.per_band)
