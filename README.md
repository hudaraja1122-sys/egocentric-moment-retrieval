# Egocentric Moment Retrieval Using Pretrained Vision-Language Models

**A small experimental study on text-to-moment retrieval in first-person videos using OpenCLIP.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)](https://pytorch.org)
[![OpenCLIP](https://img.shields.io/badge/Model-OpenCLIP-green)](https://github.com/mlfoundations/open_clip)

## Overview

Egocentric videos capture everyday activities from a first-person perspective. Retrieving specific actions or moments from these videos using natural-language queries is an important challenge in video understanding.

This project explores a simple text-to-moment retrieval baseline using a pretrained vision-language model. Given a video and a text query, the system samples video frames, computes image-text similarity scores, and ranks frames according to their semantic relevance to the query.

The goal is to investigate how well pretrained vision-language representations support action retrieval and to examine their limitations in distinguishing closely related activities.

## Research Question

**Can a pretrained vision-language model retrieve relevant moments in egocentric videos using natural-language descriptions, and how well can it distinguish similar object-action combinations?**

## Methodology

The retrieval pipeline consists of the following steps:

1. **Video sampling:** Extract frames from the input video at regular temporal intervals.
2. **Visual encoding:** Encode sampled frames using a pretrained OpenCLIP image encoder.
3. **Text encoding:** Convert natural-language queries into embeddings using the corresponding text encoder.
4. **Similarity computation:** Calculate cosine similarity between frame and text embeddings.
5. **Moment retrieval:** Rank sampled frames by similarity and return the highest-scoring timestamps.
6. **Experimental analysis:** Compare retrieval scores across correct, related, and unrelated action descriptions.

## Model

- Architecture: OpenCLIP ViT-B/32
- Pretrained weights: LAION-2B
- Framework: PyTorch
- Inference: Zero-shot, without task-specific fine-tuning

## Preliminary Experiment

The initial experiment used a 6-second egocentric kitchen video depicting a person washing a knife with a sponge, with a plate and spoon in the sink.

The model was evaluated using eight natural-language queries describing correct, related, and incorrect actions.

### Results

| Query | Top Similarity |
|---|---:|
| Washing a knife with a sponge | 0.355864 |
| Washing dishes in a kitchen sink | 0.354992 |
| Washing a spoon | 0.353278 |
| Cleaning a plate with a sponge | 0.339720 |
| Drying dishes | 0.328425 |
| Washing hands | 0.288854 |
| Picking up a knife | 0.220262 |
| Cutting vegetables with a knife | 0.210728 |

### Preliminary Observations

- The model ranked the correct action description highest among the tested queries.
- General descriptions of dishwashing and related utensil-cleaning activities also received high similarity scores.
- Incorrect actions involving the same object received lower scores than the correct action.
- The results suggest that pretrained image-text representations capture broad activity and scene semantics, but may have difficulty distinguishing closely related object-action combinations.

These findings are preliminary and are based on a single short video. They do not establish general retrieval performance.

## Limitations

- The current system operates on sampled individual frames rather than complete temporal video representations.
- It may confuse visually or semantically related actions.
- Similarity scores are not calibrated probabilities.
- The initial evaluation uses a small number of manually selected queries and a single video.
- The system does not yet perform continuous temporal segment localization or action boundary detection.

## Future Work

- Evaluate retrieval on multiple egocentric videos from EPIC-Kitchens.
- Investigate sensitivity to natural-language query phrasing.
- Compare object-level matching with action-level retrieval.
- Measure retrieval accuracy using manually annotated temporal intervals.
- Explore pretrained video-text models that incorporate temporal information.
- Investigate improvements in temporal sampling and moment localization.

## Technologies

Python · PyTorch · OpenCLIP · OpenCV · NumPy · Pandas · Google Colab

## Dataset

EPIC-Kitchens-100

Official website: https://epic-kitchens.github.io/

Dataset access and usage are subject to the original dataset license.

## Repository Contents

- `moment_retrieval.ipynb` — implementation and experimental notebook
- `retrieval_results (1).csv` — recorded similarity scores and retrieval results
- `README.md` — project overview and experimental documentation
- `LICENSE` — repository license

## Research Scope

This repository presents an exploratory research prototype and preliminary baseline for egocentric text-to-moment retrieval. It does not introduce a new model or claim state-of-the-art performance.

The project is intended to support further investigation into pretrained vision-language representations, action understanding, and temporal localization in first-person videos.
