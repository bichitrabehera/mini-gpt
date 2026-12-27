# Mini-GPT

A small GPT-style language model built from scratch with PyTorch for learning and understanding how a decoder-only transformer works.

This project is intentionally simple. It trains a word-level model on a local text file and generates new text one word at a time.

## What I Learned

- Character and word-level tokenization
- Building a vocabulary with `stoi` and `itos`
- Converting text to PyTorch tensors
- Creating input-target pairs with a fixed context window
- Token and positional embeddings
- Query, key, and value projections
- Multi-head scaled dot-product attention
- Causal masking
- Residual connections and layer normalization
- A feed-forward network with GELU
- Cross-entropy loss and text generation

## Model Overview

The model uses:

- Word-level tokenization
- 4-word context window
- 64-dimensional embeddings
- 8 attention heads
- 8-dimensional size per head
- 256-dimensional feed-forward layer
- AdamW optimization
- 1000 training steps

During text generation, the model starts with `"The cat"` and repeatedly predicts and samples the next word.

## Project Structure

```text
mini-gpt/
├── gpt.py
├── data/
│   └── input.txt
└── README.md
```

## Requirements

- Python 3.10 or newer
- PyTorch

## Setup

Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install PyTorch:

```powershell
pip install -r requirements.txt
```

## Training and Generation

Run the project with:

```powershell
python gpt.py
```

The script:

1. Reads `data/input.txt`
2. Splits the text into words
3. Builds a vocabulary
4. Trains the transformer for 1000 steps
5. Prints the training loss
6. Generates 200 words of new text

> The dataset path is currently hardcoded for a Windows environment. Update `dataset_location` in `gpt.py` if the project is moved or run on another machine.

## Notes

This is an educational implementation rather than a production-ready language model. Its output quality depends on the size and variety of `data/input.txt`.
