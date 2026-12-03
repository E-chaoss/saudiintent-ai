"""Task 6: SaudiIntent AI web demo (Gradio).

Run from the repo root:
    python app/app.py
then open http://127.0.0.1:7860

Choose the model from the list in the page. At start-up the list is set to the first model that
loads: DEMO_MODEL in .env first (marbert or tfidf), then marbert, tfidf.
"""
import os
import sys
import time
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backends import BACKENDS, BackendError, classify, pick_backend  # noqa: E402

# Arabic names for the 8 intents (display only; the labels themselves come from src/labels.py)
INTENT_AR = {
    "track_order": "تتبع الطلب",
    "cancel_order": "إلغاء الطلب",
    "change_order": "تعديل الطلب",
    "get_refund": "طلب استرداد المبلغ",
    "track_refund": "متابعة حالة الاسترداد",
    "payment_issue": "مشكلة في الدفع",
    "complaint": "شكوى",
    "contact_human_agent": "التحدث مع موظف",
}

MODEL_CHOICES = [("MARBERTv2 (fine-tuned)", "marbert"),
                 ("TF-IDF + Logistic Regression", "tfidf")]

MODEL_KEY, SKIPPED = pick_backend()
print(f"Demo model: {BACKENDS[MODEL_KEY].name}")
for note in SKIPPED:
    print(f"  skipped {note}")

# Display-only hint: the confidence fallback in src/marbert/README.md is still "proposed".
LOW_CONFIDENCE = float(os.getenv("LOW_CONFIDENCE", "0.5"))

EXAMPLES = [
    ["وين وصل طلبي؟"],
    ["ابي الغي الطلب لو سمحت"],
    ["ابي اضيف غرض للطلب"],
    ["ابي فلوسي ترجع"],
    ["وش صار على الrefund حقي؟"],
    ["البطاقة ما قبلت وانا ادفع"],
    ["خدمتكم سيئه ابي اشتكي"],
    ["ابي اكلم موظف please"],
]


def predict(message, model_key):
    start = time.perf_counter()
    try:
        result = classify(message, model_key)
    except BackendError as exc:
        return f"⚠️ {exc}", None
    except Exception as exc:  # never show a crash to the audience
        return f"⚠️ Unexpected error: {type(exc).__name__}: {exc}", None
    ms = (time.perf_counter() - start) * 1000

    intent = result["intent"]
    lines = [f"## {INTENT_AR[intent]}", f"**Intent:** `{intent}`"]
    if result["confidence"] is not None:
        lines.append(f"**Confidence:** {result['confidence']:.0%}")
        if result["confidence"] < LOW_CONFIDENCE:
            lines.append("🟡 Low confidence: a real system could hand this message to a human agent.")
    lines.append(f"<small>Model: {BACKENDS[model_key].name} · {ms:.0f} ms</small>")

    scores = None
    if result["scores"]:
        scores = {f"{INTENT_AR[k]} ({k})": v for k, v in result["scores"].items()}
    return "\n\n".join(lines), scores


with gr.Blocks(title="SaudiIntent AI") as demo:
    gr.Markdown("# SaudiIntent AI\nتصنيف نية رسائل خدمة العملاء: فصحى، لهجة سعودية، أخطاء إملائية، "
                "وخلط عربي-إنجليزي.  \nTeam Tech Minds · Samsung Innovation Campus × Misk")
    with gr.Row():
        with gr.Column():
            message = gr.Textbox(label="رسالة العميل", lines=4, rtl=True,
                                 placeholder="اكتب رسالة العميل هنا...")
            model = gr.Dropdown(MODEL_CHOICES, value=MODEL_KEY, label="Model")
            with gr.Row():
                clear = gr.ClearButton(value="مسح")
                submit = gr.Button("صنّف الرسالة", variant="primary")
            gr.Examples(EXAMPLES, inputs=message)
        with gr.Column():
            answer = gr.Markdown()
            scores = gr.Label(label="All 8 intents", num_top_classes=3)

    clear.add([message, answer, scores])
    submit.click(predict, [message, model], [answer, scores])
    message.submit(predict, [message, model], [answer, scores])


if __name__ == "__main__":
    demo.launch()
