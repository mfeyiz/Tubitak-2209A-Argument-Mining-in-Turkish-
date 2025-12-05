# AI-based Detection of Argument Structures and Relations in Turkish

This repository will contain the resources and models developed as part of the TÜBİTAK 2209-A research project titled: **"Yapay Zeka ile Türkçedeki Argüman Yapılarının ve Aralarındaki İlişkilerin Tespiti" (AI-based Detection of Argument Structures and Relations in Turkish).**

Now it is only included the Project Proposal File for TÜBİTAK-2209A Research Program

The main goal of this project is to address a significant gap in the Turkish Natural Language Processing (NLP) literature by creating a high-resolution, high-quality **"Gold Standard" dataset** for Argument Mining in Turkish.

---

##  Core Contributions

This project delivers the fundamental methodological and computational infrastructure for Turkish Argument Mining, focusing on:

* **Gold Standard Dataset:** A manually annotated, open-licensed dataset consisting of 300-400 paragraphs from Turkish news, opinion columns, and technical reviews. This dataset is double-blind annotated and reconciled for high reliability (IAA).
* **High-Resolution Analysis:** Annotation is performed at the **Elementary Discourse Unit (EDU)** level, allowing for a more sensitive capture of rhetorical and logical boundaries than traditional sentence-level analysis.
* **Dialectical Relations:** The dataset and models explicitly model the directional relationships between argument components, including both **Support (Destekleme)** and **Attack (Çürütme)** relations.
* **Annotation Guideline:** A comprehensive, open-access **Labeling Guideline (Etiketleme Kılavuzu)** tailored to the grammatical and discursive features of Turkish, aligned with RST (Rhetorical Structure Theory) and TDB (Turkish Discourse Bank) principles.
* **Pipeline Model:** Development of a two-stage pipeline for automatic analysis:
    1.  **Component Classification:** BERTurk-based model to classify EDUs as **Claim (İddia), Evidence (Kanıt), or Other (Diğer)**.
    2.  **Relation Prediction:** **Cross-Encoder** BERTurk-based model for identifying **Support/Attack/Neutral (Destekleme/Çürütme/Tarafsız)** relations between components.

---

##  Expected Output

The project outputs (Annotation Guideline, Gold Standard Dataset, trained model weights, and code) will be released under an **open license**.

##  Technology Stack

* [cite_start]**Model Training:** Python, PyTorch.
* [cite_start]**Pre-trained Model:** BERTurk.
* [cite_start]**Model Integration:** HuggingFace Transformers.
* [cite_start]**Annotation Tool:** Label Studio and/or BRAT (for span + relation configuration).
* [cite_start]**Compute:** Google Colab Pro Plus (for GPU access).

---

##  Project Goals (H1-H5)

The project aims to meet the following quantitative performance targets:

| Goal | Description | Target Metric |
| :--- | :--- | :--- |
| **H1** | Stabilize Annotation Guideline | Boundary-$F1\ge0.75$ (for EDU segmentation) |
| **H2** | Component Classification Performance | Macro-$F1\ge0.70$ (for Iddia/Kanıt classes) |
| **H3** | Relation Classification Performance | Macro-$F1\ge0.65$ (for D/Ç/T classes) |
| **H4** | Baseline Superiority | $\Delta F1\ge10$ points over proximity baselines |
| **H5** | IAA Sustainability | $K\ge0.70$ (Component) and Edge-$F1\ge0.65$ (Relation) sustained during production |
