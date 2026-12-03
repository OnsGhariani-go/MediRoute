# MediRoute

**Orientation intelligente des documents médicaux au sein de MediLink**

MediRoute est le module d'intelligence artificielle et de traitement documentaire conçu pour analyser un compte rendu médical, une ordonnance ou un résultat d'examens, en extraire le texte utile, prédire la spécialité médicale correspondante et proposer une orientation claire vers le bon spécialiste du réseau **MediLink**[cite: 2].

---

## Clin d'œil à MediLink

Dans **MediLink**, le patient ou l'utilisateur dépose un document médical (photo, PDF ou texte collé)[cite: 2]. **MediRoute** prend le relais en aval de la lecture du document pour :

* Classer automatiquement le document dans le dossier médical du patient.
* Estimer la spécialité médicale la plus pertinente (avec un score de confiance / probabilités par spécialité)[cite: 2].
* Aider l'utilisateur à s'orienter vers le spécialiste adapté au sein de son réseau de soins, tout en conservant une vigilance sur les signes nécessitant une prise en charge urgente[cite: 2].

---

## Fonctionnalités clés

* **Préparation et filtrage des données** : nettoyage des textes bruts, suppression des entrées vides et sélection d'un périmètre de spécialités cliniques (incluant les spécialités minoritaires nécessaires au besoin métier)[cite: 8].
* **Vectorisation textuelle TF-IDF** : représentation numérique des transcriptions médicales (unigrammes et bigrammes, filtrage de fréquence, `sublinear_tf`, `stop_words="english"`, apprentissage uniquement sur l'ensemble d'entraînement pour éviter toute fuite de données)[cite: 16].
* **Classification multiclasse interprétable** : entraînement d'un modèle `LogisticRegression` avec `class_weight="balanced"` et réglage de l'hyperparamètre de régularisation `C` afin de limiter le surapprentissage et d'obtenir des probabilités par classe (`predict_proba`).
* **Évaluation rigoureuse** : suivi de l'écart Train / Test, `F1-score` (macro et pondéré), rapport détaillé par spécialité, matrice de confusion et validation croisée stratifiée (`StratifiedKFold`).
* **Sauvegarde et intégration** : sérialisation du modèle avec `joblib` et exposition via API (ex. FastAPI) couplée à l'extraction de texte (ex. RapidOCR) pour l'intégration dans **MediLink**.

---

## Architecture & Pipeline

1. **Entrée** : texte d'un compte rendu ou d'un document médical (issu d'un import, d'un copier-coller ou d'une reconnaissance optique de caractères)[cite: 2].
2. **Vectorisation (`TF-IDF`)** : transformation du texte en vecteurs pondérés sur l'espace d'entraînement[cite: 16].
3. **Modèle (`LogisticRegression`)** : prédiction multiclasse pondérée et calcul des scores de probabilité par spécialité.
4. **Sortie** : spécialité recommandée + distribution de scores pour guider l'orientation dans **MediLink**[cite: 2].

---

## Stack technique

* **Langage & environnement** : Python, Kaggle Notebook
* **Traitement des données** : `pandas`, `NumPy`
* **Machine Learning & NLP** : `scikit-learn` (`TfidfVectorizer`, `LogisticRegression`, métriques, validation croisée)
* **Visualisation** : `matplotlib` (`ConfusionMatrixDisplay`)
* **Persistance & service** : `joblib`, `FastAPI`, `RapidOCR`

---

## Démarche d'expérimentation & amélioration

Le développement suit un cycle itératif structuré :
* Analyse des écarts de performance entre entraînement et test pour ajuster la régularisation `C`.
* Inspection des spécialités les plus sensibles aux confusions inter-classes (ex. `Radiology`, `Neurology`) à l'aide de la matrice de confusion et des métriques par classe.
* Validation de la stabilité du pipeline par validation croisée stratifiée avant l'intégration applicative.

---

## Éthique et confidentialité

Les documents médicaux touchent à des données de santé sensibles : l'architecture **MediLink / MediRoute** intègre la confidentialité, la sécurité des données et la prudence clinique comme principes directeurs, sans se substituer à un avis médical ni à un appel aux services d'urgence en cas de signes critiques[cite: 2].
