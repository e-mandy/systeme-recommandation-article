"""
Recommandation de produits similaires à partir d'une image, avec PySpark.

Baseline du projet de groupe. Tout se lance en une commande :

    python pipeline.py
"""

import io
import os
import sys

import kagglehub
import numpy as np
from PIL import Image
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, FloatType

DATASET = "fatihkgg/ecommerce-product-images-18k"
SORTIE = "data/produits.parquet"
COTE = 32  # chaque image est réduite à 32 x 32 pixels


def creer_session():
    # Les UDFs doivent tourner avec le même Python que ce script.
    os.environ["PYSPARK_PYTHON"] = sys.executable

    session = (
        SparkSession.builder.master("local[*]")
        .appName("reco-produits")
        .config("spark.driver.memory", "4g")  # 1 Go par défaut : trop juste pour des images
        # Par défaut, Spark découpe le travail pour un cluster : 200 partitions, 32 images par
        # tâche. Sur un PC, il passe alors son temps à écrire de petits fichiers temporaires.
        # Avec ces deux réglages, le pipeline passe de 2 min 15 à moins d'une minute.
        .config("spark.sql.shuffle.partitions", "12")
        .config("spark.sql.files.openCostInBytes", "65536")
    )
    if os.name == "nt":
        # Sous Windows, Spark ne peut pas écrire de fichiers sans winutils.exe.
        # Ce petit jar (Maven Central, licence Apache 2.0) évite d'avoir à l'installer.
        session = session.config(
            "spark.driver.extraClassPath", "jars/hadoop-bare-naked-local-fs-0.1.0.jar"
        ).config(
            "spark.hadoop.fs.file.impl", "com.globalmentor.apache.hadoop.fs.BareLocalFileSystem"
        )
    return session.getOrCreate()


# ---------------------------------------------------------------------------
# Étape 1 (Dibito) : lire les données
# ---------------------------------------------------------------------------


def etape1_lire_donnees(spark):
    """Lit le dataset : une ligne par image, avec son chemin et son contenu binaire."""
    dossier = kagglehub.dataset_download(DATASET)  # téléchargé au premier lancement seulement
    return (
        spark.read.format("binaryFile")
        .option("recursiveFileLookup", "true")
        .option("pathGlobFilter", "*.jpeg")
        .load(dossier)
    )


# ---------------------------------------------------------------------------
# Étape 2 (Dibito) : transformations
# ---------------------------------------------------------------------------


def image_en_pixels(contenu):
    """Réduit une image à 32 x 32 pixels RGB, soit 3 072 nombres entre 0 et 1.

    À réutiliser telle quelle sur l'image envoyée par l'utilisateur, pour que les deux
    soient comparables.
    """
    image = Image.open(io.BytesIO(contenu)).convert("RGB").resize((COTE, COTE))
    return (np.asarray(image) / 255).ravel().tolist()


image_en_pixels_udf = F.udf(image_en_pixels, ArrayType(FloatType()))


def etape2_transformations(images):
    """Nettoie les images et les convertit en nombres : une ligne par produit."""
    # Le chemin se termine par : train/GROCERY/8450_GROCER_train.jpeg
    morceaux = F.split("path", "/")

    # Certaines images existent en plusieurs exemplaires identiques. On garde celle qui a
    # le plus petit id, sinon le « produit similaire » recommandé serait la même image.
    copies = Window.partitionBy("empreinte").orderBy("id")

    return (
        images.withColumn("split", F.element_at(morceaux, -3))
        .withColumn("categorie", F.element_at(morceaux, -2))
        .withColumn("fichier", F.element_at(morceaux, -1))
        .withColumn("id", F.split("fichier", "_")[0].cast("int"))
        .withColumn("empreinte", F.sha2("content", 256))
        .withColumn("numero_copie", F.row_number().over(copies))
        .filter(F.col("numero_copie") == 1)
        .withColumn("pixels", image_en_pixels_udf("content"))
        .select("id", "split", "categorie", "fichier", "pixels", F.col("content").alias("image"))
    )


# ---------------------------------------------------------------------------


def main():
    spark = creer_session()

    images = etape1_lire_donnees(spark)
    produits = etape2_transformations(images)
    produits.write.mode("overwrite").parquet(SORTIE)

    # On repart du fichier écrit, pour que la suite ne refasse pas les transformations.
    produits = spark.read.parquet(SORTIE)
    produits.groupBy("categorie").pivot("split").count().orderBy("categorie").show(truncate=False)

    # À brancher ici, à partir de `produits` :
    #   Étape 3 (Andy)    : créer les features
    #   Étape 4 (Bryan)   : trouver les produits les plus proches
    #   Étape 5 (Ibrahim) : écrire les recommandations, que le dashboard (étape 6) lira

    spark.stop()


if __name__ == "__main__":
    main()
