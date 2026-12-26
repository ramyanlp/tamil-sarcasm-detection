
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification
from IndicTransToolkit import IndicProcessor

st.set_page_config(page_title="Tamil Sarcasm Detection", page_icon="🔍")
st.title("Tamil Sarcasm Detection")
st.write("Translate an English headline into Tamil and detect sarcasm.")

HF_TOKEN = st.secrets["HF_TOKEN"]
CLASSIFIER = "RamyaL/IndicBERT-Tamil-Sarcasm"
TRANSLATOR = "ai4bharat/indictrans2-en-indic-dist-200M"

@st.cache_resource
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    trans_tokenizer = AutoTokenizer.from_pretrained(
        TRANSLATOR, trust_remote_code=True, token=HF_TOKEN
    )
    trans_model = AutoModelForSeq2SeqLM.from_pretrained(
        TRANSLATOR, trust_remote_code=True, token=HF_TOKEN
    ).to(device)

    classifier_tokenizer = AutoTokenizer.from_pretrained(
    "ai4bharat/IndicBERTv2-MLM-only"
    )
    classifier = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER).to(device)

    return trans_tokenizer, trans_model, classifier_tokenizer, classifier, device

def translate(text, tokenizer, model, device):
    processor = IndicProcessor(inference=True)
    batch = processor.preprocess_batch(
        [text], src_lang="eng_Latn", tgt_lang="tam_Taml"
    )
    inputs = tokenizer(batch, return_tensors="pt", padding=True,
                       truncation=True).to(device)

    with torch.inference_mode():
        outputs = model.generate(**inputs, num_beams=5, max_length=256, use_cache=False)

    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return processor.postprocess_batch(decoded, lang="tam_Taml")[0]

def predict(text, tokenizer, model, device):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    ).to(device)

    with torch.inference_mode():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=1)[0]

    return {
        "label": int(probabilities.argmax()),
        "non_sarcastic": float(probabilities[0]) * 100,
        "sarcastic": float(probabilities[1]) * 100
    }

headline = st.text_area("Enter an English headline")

if st.button("Translate and Detect Sarcasm"):
    if not headline.strip():
        st.warning("Please enter a headline.")
    else:
        with st.spinner("Loading models and analysing..."):
            try:
                tt, tm, ct, cm, device = load_models()
                tamil = translate(headline, tt, tm, device)
                result = predict(headline, ct, cm, device)
                #result = predict(tamil, ct, cm, device)

                st.subheader("Sarcasm Prediction")
                st.write("Sarcastic" if result["label"] == 1 else "Non-sarcastic")
                st.write(f"Non-sarcastic: {result['non_sarcastic']:.2f}%")
                st.write(f"Sarcastic: {result['sarcastic']:.2f}%")

                st.subheader("Tamil Translation")
                st.write(tamil)
                
                st.subheader("Sarcasm Prediction")
                st.write(
                    "Sarcastic" if result["label"] == 1 else "Non-sarcastic"
                )
                
                st.write(f"Non-sarcastic: {result['non_sarcastic']:.2f}%")
                st.write(f"Sarcastic: {result['sarcastic']:.2f}%")

            except Exception as e:
                st.error(f"Error:{e}")
                st.exception(e)
