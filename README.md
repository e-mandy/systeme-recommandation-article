# README.md

## PROJET : SYSTÈME DE RÉCOMMANDATION D'ARTICLE EN FONCTION DES IMAGES D'ACHATS PRÉCÉDENTS

On donne l'image d'un produit, le système renvoie un produit proche du catalogue, qui peut servir de substitut.

Dataset : [E-commerce Product Images 18K](https://www.kaggle.com/datasets/fatihkgg/ecommerce-product-images-18k) (Kaggle, licence Apache 2.0), soit 18 175 images de 224 × 224 pixels réparties en 9 catégories.

**État : baseline.** Les étapes 1 et 2 tournent sur tout le dataset, les étapes 3 à 6 sont à brancher.

| Étape | Qui | État |
|---|---|---|
| 1. Lire les données | Dibito | fait |
| 2. Transformations | Dibito | fait |
| 3. Modélisation et feature engineering | Andy | à faire |
| 4. Machine learning | Bryan | à faire |
| 5. Écrire les résultats | Ibrahim | à faire |
| 6. Dashboard Streamlit | Ibrahim | à faire |

## Lancer le pipeline

Il faut Python 3.12 ou plus et Java 17. Sous Windows, Java s'installe avec :

```powershell
winget install EclipseAdoptium.Temurin.17.JRE
```

Ensuite, dans un nouveau terminal ouvert dans ce dossier, une seule fois :

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Puis, à chaque lancement :

```powershell
.venv\Scripts\python pipeline.py
```

Sous macOS ou Linux, remplacer `.venv\Scripts\python` par `.venv/bin/python`.

Le premier lancement télécharge les images (150 Mo, sans compte Kaggle). Les suivants prennent environ une minute. Sous Windows, le message `Did not find winutils.exe` est normal et sans conséquence.

## Ce que font les étapes 1 et 2

Pour une explication illustrée, pas à pas, ouvrir `docs/explication_etapes_1_et_2.html` dans un navigateur.

1. Lire toutes les images avec `spark.read.format("binaryFile")` : une ligne par fichier. Spark crée lui-même quatre colonnes : `path` (le chemin), `modificationTime` (la date de modification), `length` (la taille en octets) et `content` (la photo elle-même). La suite n'utilise que `path` et `content`.
2. Extraire du chemin l'id, le split et la catégorie (`withColumn`).
3. Retirer les copies exactes (`filter`) : 427 images sur 18 175, dont une partie se trouvait à la fois dans `train` et dans `val` ou `check`.
4. Réduire chaque image à 32 × 32 pixels avec une UDF, soit 3 072 nombres entre 0 et 1.
5. Écrire le résultat en Parquet, puis compter les produits par catégorie (`groupBy`).

## Ce que reçoivent les étapes 3 à 6

`data/produits.parquet` contient 17 748 produits, un par ligne. Le dossier `data/` (173 Mo) n'est pas sur GitHub : chacun le recrée en lançant le pipeline.

| Colonne | Type | Contenu |
|---|---|---|
| `id` | entier | identifiant unique du produit |
| `split` | texte | `train` (13 714), `val` (3 501) ou `check` (533) |
| `categorie` | texte | une des 9 catégories, par exemple `GROCERY` |
| `fichier` | texte | nom du fichier d'origine |
| `pixels` | tableau de 3 072 réels | l'image en 32 × 32 × 3, valeurs entre 0 et 1 |
| `image` | binaire | le JPEG d'origine en 224 × 224 |

**Andy (étape 3).** MLlib attend un vecteur, pas un tableau. La conversion :

```python
from pyspark.ml.functions import array_to_vector

produits = produits.withColumn("vecteur", array_to_vector("pixels"))
```

`vecteur` peut ensuite entrer dans un `VectorAssembler`, et `categorie` dans un `StringIndexer`.

**Bryan (étape 4).** `train` peut servir de catalogue, `val` et `check` de requêtes. Premier score à battre : en comparant simplement les `pixels` (similarité cosinus, après avoir soustrait l'image moyenne de `train`), 39 % des 5 plus proches voisins sont de la bonne catégorie, contre 15 % au hasard. Ce calcul ignore les copies ré-encodées décrites plus bas.

**Ibrahim (étapes 5 et 6).** La colonne `image` contient directement le JPEG à afficher. Pour l'image envoyée par l'utilisateur, `from pipeline import image_en_pixels` applique la même conversion que pour le catalogue.

## Limites connues

- **Copies ré-encodées.** 15 % des images de `val` et `check` ont la même photo dans `train`, mais dans un fichier légèrement différent. L'étape 2 ne retire que les copies exactes. À l'étape 4, ignorer les voisins dont la similarité (calculée comme ci-dessus) dépasse 0,999, sinon le produit recommandé sera le même article.
- **Pixels bruts.** Ils comparent surtout la couleur et la forme générale. L'amélioration la plus utile serait de les remplacer par les features d'un réseau pré-entraîné, calculées à partir de `image`.
- **Catégories déséquilibrées.** `GROCERY` représente 28 % des produits.
