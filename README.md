# Egocentric Moment Retrieval Using Pretrained Vision-Language Models

## Overview

This project explores text-to-moment retrieval in egocentric videos using a pretrained vision-language model.

Given a natural-language query, the system ranks sampled video frames by their semantic similarity to the query and returns the most relevant timestamps.

The project serves as a small experimental baseline for exploring language-guided video understanding.

## Motivation

Egocentric videos capture everyday activities from a first-person perspective. Searching these videos for specific actions or events is an important problem in video understanding.

This project investigates whether pretrained vision-language representations can support simple natural-language moment retrieval without task-specific training.

## Methodology

1. Sample video frames at regular time intervals.
2. Encode the frames using pretrained OpenCLIP.
3. Encode natural-language queries in the same embedding space.
4. Compute cosine similarity between text and frame embeddings.
5. Rank timestamps and retrieve the most similar frames.
6. Evaluate retrieval quality using manually annotated temporal intervals.

## Model

OpenCLIP ViT-B/32 with pretrained LAION weights.

The model is used without fine-tuning.

## Experimental Analysis

The experiment investigates:

- Retrieval quality across different text queries.
- Sensitivity to query phrasing.
- Object-level versus action-level matching.
- Limitations of frame-based retrieval for temporal understanding.

## Limitations

The current implementation samples individual frames rather than modeling complete video sequences. It may retrieve objects without correctly understanding the associated action or temporal context.

The experiment uses a small video and manually annotated queries, so its results are preliminary and not representative of general egocentric video retrieval performance.

## Future Work

- Evaluate on a larger EPIC-Kitchens subset.
- Compare frame-based CLIP retrieval with pretrained video-text models.
- Investigate temporal aggregation and moment localization.
- Improve evaluation using annotated action intervals.

## Technologies

Python, PyTorch, OpenCLIP, OpenCV, Google Colab, Pandas.

## Dataset

EPIC-Kitchens-100: https://epic-kitchens.github.io/

Dataset access and usage are subject to the original dataset license.

## Research Scope

This is an exploratory research prototype and baseline, not a new model or a state-of-the-art system.
