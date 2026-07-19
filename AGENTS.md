# Repository instructions

## Project context
- This repository contains a machine-learning project for the HealthHack dataset.
- The workspace is focused on generating the best possible predictions for the HealthHack dataset.

## Scoring
Ground_Truth Label	Guess Normal	Guess Warning	Guess Crisis
Normal 0	0	-2	-2
Warning 1	-3	+2	-1
Crisis 2	-10	-3	+3

## Working guidelines
- Keep changes small, focused, and easy to review.
- Prefer clear, documented code and minimal dependencies.
- Prfer light model architectures and avoid overfitting. Training should be able to easily run on a Intel Ultra 5.
- Preserve the existing data layout under the data/ directory.

## Data and experimentation
- Treat the dataset files in data/ as input assets; do not modify them unless explicitly requested.
- Create new folders for outputs, and ensure they are clearly named.
- Trained models should be saved in a models/ directory, and any prediction results should be stored in an outputs/ directory.

## Quality expectations
- Keep answer and comments succinct.
- Avoid introducing unnecessary dependencies or configuration changes.

## extra context
- Website: www.kaggle.com/competitions/health-hack-sydney/overview/description
- Weights: www.kaggle.com/competitions/health-hack-sydney/overview/evaluation
