# CSC580 CTA 3.1

TensorFlow 1.x linear regression with gradient descent.

## Contents

- `CSC580_CTA_3_1_Muessemeyer_Elijah.py`: generates noisy linear data, fits a regression line with TensorFlow 1.x compatibility mode, and visualizes the result.

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the script with Python 3:

```bash
python3 CSC580_CTA_3_1_Muessemeyer_Elijah.py
```

## Notes

- This project uses `tensorflow.compat.v1` and disables TensorFlow 2 behavior.
- Demonstrates low-level TensorFlow mechanics: sessions, placeholders, variables, and gradient descent optimization.
