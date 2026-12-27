# Tamil Sarcasm Detection

An NLP application that translates English news headlines into Tamil and detects sarcasm using transformer-based models.

## Live Demo

**[Try the Tamil Sarcasm Detection Application](https://tamil-sarcasm-detection.streamlit.app/)**

The application accepts an English headline, translates it into Tamil using IndicTrans2, and classifies the translated headline as sarcastic or non-sarcastic using a fine-tuned IndicBERT model.

## Application Screenshot

The following screenshot shows the deployed Tamil Sarcasm Detection application.

![Tamil Sarcasm Detection Application](screenshots/screenshot1.jpg)

## Features

- English-to-Tamil headline translation.
- Transformer-based Tamil sarcasm classification.
- Probability scores for sarcastic and non-sarcastic predictions.
- Sample sarcastic and non-sarcastic headlines for interactive testing.
- Interactive web interface built using Streamlit.

## Workflow

English Headline → IndicTrans2 Translation → Tamil Text → Fine-tuned IndicBERT → Sarcasm Prediction

## Models

**1. Translation Model**

- Model: [AI4Bharat IndicTrans2](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M)
- Task: English-to-Tamil translation.

**2. Sarcasm Classification Model**

- Model: [RamyaL/IndicBERT-Tamil-Sarcasm](https://huggingface.co/RamyaL/IndicBERT-Tamil-Sarcasm)
- Base model: [AI4Bharat IndicBERTv2](https://huggingface.co/ai4bharat/IndicBERTv2-MLM-only)
- Task: Binary Tamil sarcasm classification.

## Dataset

**News Headlines Dataset for Sarcasm Detection**

- Original dataset author: Rishabh Misra.
- Source: [Kaggle – News Headlines Dataset for Sarcasm Detection](https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection)
- Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The English news headlines were translated into Tamil using IndicTrans2 and used for preprocessing, model fine-tuning and evaluation.

**Citation:**

Misra, R., & Arora, P. (2023). Sarcasm Detection using News Headlines Dataset. *AI Open, 4*, 13–18. https://doi.org/10.1016/j.aiopen.2023.01.001

## Model Evaluation

The fine-tuned IndicBERT model was evaluated on a held-out test set.

| Metric | Score |
|---|---:|
| Accuracy | 88.25% |
| Macro Precision | 88.38% |
| Macro Recall | 88.10% |
| Macro F1-score | 88.19% |

These results represent the model's evaluation on the held-out test dataset, not the accuracy of every individual live prediction.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- IndicBERTv2
- IndicTrans2
- Streamlit

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/ramyanlp/tamil-sarcasm-detection.git
cd tamil-sarcasm-detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Hugging Face access

Create `.streamlit/secrets.toml`:

```toml
HF_TOKEN = "your_hugging_face_token"
```

### 4. Run the application

```bash
streamlit run app.py
```

## Acknowledgements

- AI4Bharat for IndicTrans2 and IndicBERTv2.
- Rishabh Misra for the News Headlines Dataset for Sarcasm Detection.
- Hugging Face for the Transformers ecosystem.
- Streamlit for application deployment.

## Future Work

- Investigating clause-level sentiment features for Tamil sarcasm detection.
- Exploring improved clause segmentation approaches.
- Evaluating sentiment-enhanced classification architectures.
- Extending evaluation to additional Tamil text domains.
