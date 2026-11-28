<div align="center">

# 🧠 Détection et classification de tumeurs cérébrales sur IRM

**Projet personnel d'étudiant, réalisé seul sur mon temps libre**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-interface-F97316)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)

[Fiche projet](#fiche-projet) · [Lancer l'app](#lancer-lapplication) · [Démarche et résultats](#démarche-et-résultats) · [Limites](#5-limites)

</div>

## Fiche projet

| | |
|---|---|
| 🎯 **Objectif** | Détecter une tumeur sur une coupe d'IRM, puis en prédire le type (gliome, méningiome, hypophysaire) |
| 🗂️ **Données** | Datasets Kaggle (SARTAJ, Nickparvar, Praneet), Figshare (Jun Cheng), BraTS 2020 |
| 🧩 **Modèle** | Transfer learning avec MobileNetV2 (ImageNet) + Grad-CAM pour l'explicabilité |
| 🖥️ **Démo** | Interface Gradio : import d'une IRM, prédiction et carte Grad-CAM |
| 🔍 **Point clé** | Mon premier 97 % venait surtout d'un biais de source ; je l'ai mesuré puis corrigé |
| 📊 **Résultats corrigés** | Détection : **AUC 0,78** (BraTS) · Type de tumeur : **86,6 %** balanced accuracy (Figshare) |
| 🛠️ **Outils** | Python, TensorFlow/Keras, scikit-learn, NumPy, Gradio, pytest |

## Présentation

L'objectif de départ était simple : à partir d'une coupe d'IRM cérébrale, prédire s'il y a une tumeur, puis de quel type il s'agit (gliome, méningiome ou tumeur hypophysaire). J'ai utilisé du transfer learning avec **MobileNetV2** et j'ai ajouté **Grad-CAM** pour voir quelles zones de l'image influencent la prédiction. Le tout est présenté dans une petite interface **Gradio**.

Au fil du projet, la partie la plus intéressante n'a pas été d'obtenir un bon score, mais de comprendre **pourquoi mon premier score (97 %) était trop beau pour être vrai** et de corriger le problème. C'est ce que je raconte plus bas.

> ⚠️ C'est un projet d'apprentissage personnel. Les modèles n'ont aucune validation clinique et ne doivent pas servir à un diagnostic.

## Lancer l'application

Après l'installation (voir plus bas) :

```bash
python app.py
```

Puis ouvrir l'adresse affichée dans le terminal (en général **http://127.0.0.1:7860**), importer une image et cliquer sur **Analyser l'image**. L'interface est pensée pour un écran de PC (au moins 1280 px de large).

Au premier lancement, l'app télécharge environ 42 Mo de modèles (les modèles corrigés, release `gradio-demo-v4`) et vérifie leur empreinte SHA-256. Pas besoin de GPU ni de dataset. Si tu as réentraîné les modèles en local (`outputs/runs/brats_binary_v2` et `outputs/runs/figshare_multiclass`), l'app les utilise à la place.

Le modèle de détection attend une **coupe axiale T1 avec produit de contraste, crâne retiré** (comme dans BraTS 2020) ; la page le précise.

<details>
<summary><strong>Installation (Python 3.12)</strong></summary>

```bash
git clone https://github.com/Irfat69/Projet_Tumeur.git
cd Projet_Tumeur
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

Les commandes sont pour Linux/WSL. Sous Windows, on active l'environnement avec `venv\Scripts\activate`.

</details>

## Aperçu

![Analyse d'une IRM avec Grad-CAM dans l'interface](https://github.com/Irfat69/Projet_Tumeur/releases/download/gradio-demo-v4/gradio_demo_desktop.png)

L'image est une coupe du jeu de test BraTS 2020 : la première (dans l'ordre des fichiers) avec une tumeur de plus de 3 000 voxels, choisie sans regarder la prédiction. La tumeur est bien détectée (99,9 %), mais le type prédit est **méningiome** alors que BraTS ne contient que des **gliomes** : c'est la limite du modèle 3 classes, entraîné sur Figshare (images avec crâne), quand on lui donne une image BraTS. Données BraTS 2020 : Menze et al., *IEEE TMI* 2015 ; Bakas et al., *Scientific Data* 2017.

<details>
<summary><strong>Voir l'écran d'import</strong></summary>

![Interface avant l'import d'une image](https://github.com/Irfat69/Projet_Tumeur/releases/download/gradio-demo-v4/gradio_demo_upload.png)

</details>

## Démarche et résultats

### 1. Premier modèle : 97 % d'accuracy… mais trop beau

Ma première version (v3) utilisait plusieurs datasets Kaggle (SARTAJ, Nickparvar, Praneet) et Figshare. J'avais déjà fait attention aux fuites de données : les doublons et quasi-doublons entre datasets sont regroupés avant le découpage train/validation/test, et le test n'est utilisé qu'une fois. J'obtenais **97,3 % d'accuracy** en détection et **83,2 %** pour le type de tumeur.

Mais en testant sur des IRM d'une autre source (336 gliomes de BraTS 2020), la détection ne reconnaissait plus que **48,8 %** des tumeurs. Il y avait donc un problème.

### 2. Le problème : le modèle reconnaissait la source, pas la tumeur

En regardant les données de plus près, j'ai vu que dans **chaque** dataset Kaggle, les images avec tumeur et les images saines ne viennent pas des mêmes collections :

- les tumeurs sont presque toutes des coupes 512×512 en T1 avec contraste (issues de Figshare) ;
- les images saines viennent d'autres collections trouvées sur le web, avec des tailles et des séquences IRM variées.

Sur le test v3, 1 116 tumeurs sur 1 186 sont en 512×512, contre seulement 2 images saines sur 346. La règle *« si l'image fait 512×512, c'est une tumeur »* donne à elle seule **95,3 %**, et une régression logistique sur 6 statistiques simples (taille, luminosité, bords…) donne **94,9 %**. Mon réseau n'apportait donc qu'environ 2 points par rapport à un raccourci.

J'ai d'abord essayé de **normaliser les images** (recadrage sur la tête, normalisation du contraste). Ça aide un peu, mais pas assez : 4 statistiques simples devinent encore la classe dans 76 % des cas (en balanced accuracy), et le rappel sur BraTS passe seulement de 48,8 % à 53,0 %. La normalisation ne peut pas effacer une différence de séquence IRM.

### 3. La correction

L'idée : il faut que les deux classes viennent **de la même source**, pour que la source ne permette plus de deviner la classe.

- **Détection (binaire)** : j'ai construit un nouveau jeu à partir de **BraTS 2020** (séquence T1ce). Les patients sont répartis en train/validation/test (60/20/20) avant d'extraire les coupes. Les coupes « tumeur » ont au moins 300 voxels de tumeur, les coupes « saines » sont à au moins 5 coupes de la tumeur.
  - **Erreur que j'ai faite au début** : je prenais les coupes saines et tumorales chez le même patient. En regardant les images, je me suis rendu compte que les coupes saines étaient toujours en haut du crâne et les tumorales souvent au niveau du cervelet. Le modèle aurait appris l'anatomie au lieu de la tumeur, et ma baseline statistique ne l'avait pas détecté. Leçon : **toujours regarder les images**.
  - **Version finale** : dans chaque tranche de hauteur du cerveau, je prends autant de coupes saines que tumorales, chez des patients différents. Sur ce jeu, 7 statistiques simples ne font plus que **53 %** (le hasard est à 50 %).
- **Type de tumeur (3 classes)** : entraînement sur **Figshare seul** (une seule source, une seule séquence), avec un découpage par patient grâce aux 233 identifiants fournis.
- Les seuils sont choisis sur la validation (indice de Youden pour BraTS). Entre deux versions du modèle BraTS, j'ai choisi sur l'AUC de validation (0,832 contre 0,786), et je n'ai regardé le test qu'une seule fois, à la fin.

### 4. Résultats

| Modèle | Jeu de test | Résultat | Baseline simple | Gliomes BraTS externes |
|---|---|---|---|---|
| v3 binaire (Kaggle, sources mélangées) | 1 532 images | 97,3 %, AUC 0,995 | 94,9 % | rappel 48,8 % |
| Binaire normalisé (Kaggle) | 1 532 images | 97,7 % | 76 % (balanced, 4 stats) | rappel 53,0 % |
| **Binaire BraTS v2** | 1 230 coupes, 74 patients | **72,9 %, AUC 0,782** [0,727 – 0,828] | 53,4 % | *(même cohorte, pas externe)* |
| v3 trois classes | 1 785 images | 83,2 % | 71,2 % | rappel gliome 3,0 % |
| **Figshare trois classes** | 613 images, 46 patients | **87,4 %, 86,6 % balanced** [79,4 – 93,1] | 70,1 % (balanced) | rappel gliome 31,5 % |

Les crochets sont des intervalles de confiance à 95 % obtenus par bootstrap sur les patients.

Le modèle BraTS a une spécificité de 85,7 % et une sensibilité de 60,0 %. Son AUC augmente avec la taille de la tumeur : 0,69 pour les petites (300 à 1 000 voxels), 0,83 pour les moyennes et 0,95 pour les grandes. C'est plutôt rassurant : il réagit bien à la lésion elle-même.

**Ce que j'en retiens** : les scores corrigés sont plus bas, mais ils mesurent vraiment la détection de tumeurs, et plus la reconnaissance du dataset d'origine. Un 97 % ne veut rien dire tant qu'on ne l'a pas comparé à une baseline simple.

### 5. Limites

- Les coupes « saines » de BraTS viennent de patients atteints de gliome, pas de personnes en bonne santé.
- BraTS ne contient que des gliomes, et les images sont sans crâne : une IRM importée avec le crâne sort du domaine du modèle de détection.
- Le modèle 3 classes généralise encore mal sur BraTS (31,5 % de rappel gliome).
- Les scores ne sont pas calibrés, et Grad-CAM n'est pas une vraie localisation de la tumeur.
- Les datasets Kaggle se recoupent entre eux : ce ne sont pas quatre cohortes indépendantes.

[Modèles corrigés (release v4)](https://github.com/Irfat69/Projet_Tumeur/releases/tag/gradio-demo-v4) · [Anciens modèles v3, fiche modèle et audit](https://github.com/Irfat69/Projet_Tumeur/releases/tag/gradio-demo-v3)

<details>
<summary><strong>Entraînement et développement</strong></summary>

Le code est dans `src/brain_tumor/`. Pour télécharger les datasets Kaggle et entraîner les modèles de la première version :

```bash
python -m brain_tumor.data_audit --download
python train.py --task binary --run-dir outputs/runs/my_binary
python train.py --task multiclass --run-dir outputs/runs/my_multiclass
```

Pour refaire les modèles corrigés (BraTS 2020 est téléchargé depuis le miroir Kaggle `awsaf49/brats20-dataset-training-validation`, il faut respecter les conditions d'utilisation de BraTS) :

```bash
python -c "import kagglehub; kagglehub.dataset_download('awsaf49/brats20-dataset-training-validation')"
python -m brain_tumor.brats_binary --out outputs/brats_binary_v2 --cap 10 --per-band 3
python train.py --task binary --normalize --split-manifest outputs/brats_binary_v2/manifest.json \
  --run-dir outputs/runs/brats_binary_v2 --epochs-head 30 --epochs-finetune 15 --threshold-rule youden
python train.py --task multiclass --sources figshare --run-dir outputs/runs/figshare_multiclass
```

Ensuite, `python app.py` utilise ces deux modèles automatiquement. Tous les résultats restent en local. Pour tester d'autres runs :

```bash
MRI_BINARY_RUN=outputs/runs/my_binary \
MRI_MULTICLASS_RUN=outputs/runs/my_multiclass \
python app.py
```

Pour utiliser un GPU NVIDIA sous Linux/WSL : installer `requirements/gpu.txt` puis lancer `python -m brain_tumor.gpu`. Les tests tournent sur CPU, sans télécharger de modèle ni de dataset :

```bash
python -m pip install -r requirements/dev.txt
python -m pytest -q
ruff check .
ruff format --check .
```

Sources des données : SARTAJ, Nickparvar, Praneet et Cheng/Figshare (Kaggle), et BraTS 2020. Il faut respecter les conditions d'utilisation de chaque dataset. Ce dépôt ne donne pas de licence générale sur le code ou les données.

</details>

**Irfat Fejzullahu** — projet personnel.
