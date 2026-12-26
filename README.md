
# Tamil Sarcasm Detection

An NLP application that translates English headlines into Tamil and detects sarcasm using transformer-based models.

## Workflow

English Headline → IndicTrans2 Translation → Tamil Text → IndicBERT Classification → Prediction

## Models

- **Translation:** AI4Bharat IndicTrans2
- **Classification:** Fine-tuned AI4Bharat IndicBERTv2

## Dataset and Model Attribution

### Dataset

**News Headlines Dataset for Sarcasm Detection**

- Author: Rishabh Misra
- Source: [Kaggle – News Headlines Dataset for Sarcasm Detection](https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection)
- Licence: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- Citation:
  - Misra, R., & Arora, P. (2023). Sarcasm Detection using News Headlines Dataset. *AI Open, 4*, 13–18. https://doi.org/10.1016/j.aiopen.2023.01.001
  - Misra, R., & Grover, J. (2021). *Sculpting Data for ML: The First Act of Machine Learning*.

The dataset was used for English-to-Tamil translation, preprocessing and sarcasm classification experiments.

### Pretrained Models

**1. IndicTrans2 – English to Tamil Translation**

- Developed by: AI4Bharat
- Model: [ai4bharat/indictrans2-en-indic-dist-200M](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M)
- Licence: MIT
- Citation: Gala, J., et al. (2023). IndicTrans2: Towards High-Quality and Accessible Machine Translation Models for all 22 Scheduled Indian Languages. *Transactions on Machine Learning Research*.

**2. IndicBERTv2 – Tamil Sarcasm Classification**

- Developed by: AI4Bharat
- Model: [ai4bharat/IndicBERTv2-MLM-only](https://huggingface.co/ai4bharat/IndicBERTv2-MLM-only)
- Licence: MIT
- Citation: Doddapaneni, S., et al. (2023). Towards Leaving No Indic Language Behind: Building Monolingual Corpora, Benchmark and Models for Indic Languages. *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics*, 12402–12426. https://doi.org/10.18653/v1/2023.acl-long.693

The pretrained IndicBERTv2 model was fine-tuned for the Tamil sarcasm classification task.
The original IndicTrans2 and IndicBERTv2 models are used under their respective MIT Licences. Please refer to their original model repositories for the complete licence terms and attribution requirements.

## Initial Results

Test accuracy: Approximately 88%

## Technologies

Python, PyTorch, Hugging Face Transformers, IndicTrans2, IndicBERT and Streamlit.

## Run Locally

Install dependencies:

pip install -r requirements.txt

Add your Hugging Face token to `.streamlit/secrets.toml`:

HF_TOKEN = "your_token"

Run:

streamlit run app.py
