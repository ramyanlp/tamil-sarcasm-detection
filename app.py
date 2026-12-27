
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

# ============================================================
# SAMPLE HEADLINES
# ============================================================

st.subheader("Try Sample Headlines")
st.caption(
    "Choose a sample headline to explore the Tamil sarcasm detection system."
)

SAMPLE_HEADLINES = {
    "Sarcastic": [
        "Government promises to reduce taxes and introduces three new taxes.",
        "Company celebrates employee welfare while announcing mass layoffs.",
        "Minister promises corruption-free governance amid another corruption scandal.",
        "City launches a traffic reduction plan that creates even more traffic.",
        "School announces improved education facilities despite having no classrooms.",
        "Government promises uninterrupted water supply as residents wait for water tankers.",
        "Hospital celebrates its new healthcare initiative while patients wait for hours.",
        "Company promises work-life balance and introduces mandatory weekend shifts.",
        "A school without a campus wants children to play."
    ],

    "Non-sarcastic": [
        "Government announces financial assistance for farmers.",
        "Scientists develop a new method for detecting early-stage cancer.",
        "Heavy rainfall is expected in several districts over the next two days.",
        "University introduces scholarships for economically disadvantaged students.",
        "Researchers publish a new study on artificial intelligence applications.",
        "Indian athletes win medals at an international sporting event.",
        "Public transport services are expanded to connect remote villages.",
        "Government announces new healthcare facilities in rural areas.",
        "Students achieve outstanding results in the national examinations."
    ]
}

if "headline_input" not in st.session_state:
    st.session_state.headline_input = ""

def select_sample():
    category = st.session_state.sample_category
    selected = st.session_state.sample_headline

    if selected != "Choose a headline":
        st.session_state.headline_input = selected

st.selectbox(
    "Select headline category",
    ["Sarcastic", "Non-sarcastic"],
    key="sample_category"
)

selected_category = st.session_state.sample_category

st.selectbox(
    "Choose a sample headline",
    ["Choose a headline"] + SAMPLE_HEADLINES[selected_category],
    key="sample_headline",
    on_change=select_sample
)

headline = st.text_area(
    "Enter an English headline",
    key="headline_input"
)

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
