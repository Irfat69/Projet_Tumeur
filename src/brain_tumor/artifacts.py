"""Téléchargement et vérification des modèles de la démo.

Rien n'est téléchargé à l'import. La release v4 contient les modèles corrigés
du biais de source (détection BraTS, type de tumeur Figshare) et leurs métriques.
"""

import hashlib
from pathlib import Path
import tempfile
import urllib.error
import urllib.request

RELEASE_URL = "https://github.com/Irfat69/Projet_Tumeur/releases/download/gradio-demo-v4"
ARTIFACTS = {
    "binary": {
        "model_sha256": "a6d7eba24019891251fab86c6e5ac7050681fe64cfce7be7a187f9e1bc08c36f",
        "metrics_sha256": "1661ba536d6b33b02d3c115b897ecacf123ae871200a40c9cd7909939c6d1811",
        # Le modèle BraTS a été entraîné avec --normalize : l'app doit faire pareil.
        "normalize": True,
    },
    "multiclass": {
        "model_sha256": "c0f8d99ca9f63719275dea1c8e949b0c05fac08eb60119792cd423d7fc9d06a6",
        "metrics_sha256": "4a013972ba8cc93c197b6f2ceb802f007b4a0a068462136b0e982551e3f6867b",
        "normalize": False,
    },
}


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def demo_registry(root):
    """Chemins locaux et adresses de téléchargement des modèles de la release."""
    registry = {}
    for task, hashes in ARTIFACTS.items():
        model = Path(f"models/gradio-demo-v4/{task}.keras")
        metrics = Path(f"models/gradio-demo-v4/{task}_metrics.json")
        registry[task] = {
            **hashes,
            "model_file": model.as_posix(),
            "metrics_file": metrics.as_posix(),
            "model_url": f"{RELEASE_URL}/{task}.keras",
            "metrics_url": f"{RELEASE_URL}/{task}_metrics.json",
        }
    return registry


def ensure_artifact(url, destination, expected_sha256):
    """Télécharge dans un fichier temporaire et ne le garde que si le SHA-256 est bon."""
    destination = Path(destination)
    if destination.exists():
        if sha256(destination) != expected_sha256:
            raise ValueError(f"Artifact integrity check failed; preserve and inspect {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        print(f"Downloading verified demo artifact: {destination.name}", flush=True)
        request = urllib.request.Request(url, headers={"User-Agent": "BrainTumorResearchDemo/0.1"})
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=destination.name + ".", suffix=".partial", delete=False
        ) as file:
            temporary = Path(file.name)
            with urllib.request.urlopen(request, timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    file.write(chunk)
        if sha256(temporary) != expected_sha256:
            raise ValueError(f"Downloaded artifact checksum mismatch: {destination.name}")
        temporary.replace(destination)
        return destination
    except urllib.error.URLError as error:
        raise RuntimeError(
            "Cannot download the demo models. Check the network connection and retry python app.py."
        ) from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def ensure_demo_models(root, registry, tasks=("binary", "multiclass")):
    for task in tasks:
        record = registry[task]
        for kind in ("metrics", "model"):
            ensure_artifact(
                record[f"{kind}_url"],
                Path(root) / record[f"{kind}_file"],
                record[f"{kind}_sha256"],
            )
