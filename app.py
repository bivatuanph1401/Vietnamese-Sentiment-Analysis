
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# =========================
# CONFIGURATION
# =========================

st.set_page_config(
    page_title="Phân tích cảm xúc tiếng Việt",
    page_icon="💬",
    layout="centered"
)

MODEL_DIR = "models/phobert/final_youtube_weighted_065"
MAX_LENGTH = 128
NEUTRAL_BIAS = 0.0

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


# =========================
# LOAD MODEL
# =========================

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR
    )
    print("ID2LABEL:", model.config.id2label)
    print("LABEL2ID:", model.config.label2id)
    print("NUM_LABELS:", model.config.num_labels)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()
    print("\n===== MODEL LABEL CONFIG =====")
    print("id2label:", model.config.id2label)
    print("label2id:", model.config.label2id)
    print("num_labels:", model.config.num_labels)
    print("==============================\n")   

    return tokenizer, model, device


tokenizer, model, device = load_model()


# =========================
# USER INTERFACE
# =========================

st.title("Phân tích cảm xúc bình luận tiếng Việt")

st.write(
    "Hệ thống sử dụng mô hình **PhoBERT** "
    "để phân loại cảm xúc của bình luận thành "
    "**Negative, Neutral hoặc Positive**."
)

st.divider()


# =========================
# INPUT COMMENT
# =========================

text = st.text_area(
    "Nhập bình luận:",
    placeholder="Ví dụ: Sản phẩm rất tốt, tôi rất hài lòng!",
    height=120
)


# =========================
# SENTIMENT PREDICTION
# =========================

if st.button("Phân tích", use_container_width=True):

    if text.strip() == "":
        st.warning("Vui lòng nhập một bình luận.")

    else:

        with st.spinner("Đang phân tích..."):

            encoding = tokenizer(
                text,
                truncation=True,
                padding="max_length",
                max_length=MAX_LENGTH,
                return_tensors="pt"
            )

            encoding = {
                key: value.to(device)
                for key, value in encoding.items()
            }

            with torch.no_grad():

                outputs = model(**encoding)

                # Original probabilities
                original_probabilities = torch.softmax(
                    outputs.logits,
                    dim=1
                )[0]

                # Apply Neutral Bias
                adjusted_logits = outputs.logits.clone()
                adjusted_logits[:, 1] += NEUTRAL_BIAS

                # Adjusted probabilities
                probabilities = torch.softmax(
                    adjusted_logits,
                    dim=1
                )[0]

                prediction = torch.argmax(
                    probabilities
                ).item()

                confidence = probabilities[
                    prediction
                ].item()


        # =========================
        # DEBUG OUTPUT - TERMINAL
        # =========================

        print("\n===== DEBUG SENTIMENT =====")
        print("Comment:", text)

        print("\nOriginal probabilities:")

        for i, label in LABELS.items():
            print(
                f"{label}: "
                f"{original_probabilities[i].item() * 100:.2f}%"
            )

        print("\nAdjusted probabilities:")

        for i, label in LABELS.items():
            print(
                f"{label}: "
                f"{probabilities[i].item() * 100:.2f}%"
            )

        print("\nPrediction:", LABELS[prediction])
        print("===========================\n")


        # =========================
        # DISPLAY RESULT
        # =========================

        label = LABELS[prediction]

        st.subheader("Kết quả")

        if label == "Positive":
            st.success(
                f"😊 Positive — {confidence * 100:.2f}%"
            )

        elif label == "Negative":
            st.error(
                f"😠 Negative — {confidence * 100:.2f}%"
            )

        else:
            st.info(
                f"😐 Neutral — {confidence * 100:.2f}%"
            )


        # =========================
        # DISPLAY PROBABILITIES
        # =========================

        st.write("### Xác suất dự đoán")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Negative",
                f"{probabilities[0].item() * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Neutral",
                f"{probabilities[1].item() * 100:.2f}%"
            )

        with col3:
            st.metric(
                "Positive",
                f"{probabilities[2].item() * 100:.2f}%"
            )

        st.caption(
            "Xác suất đã được điều chỉnh với "
            f"Neutral Bias = {NEUTRAL_BIAS}."
        )
