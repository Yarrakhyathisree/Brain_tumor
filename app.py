import gradio as gr
import torch
import numpy as np
import time

from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image, ImageOps
from scipy.stats import skew
from skimage.measure import shannon_entropy

# ==========================================
# 1. CONFIGURATION
# ==========================================

# Swin Base (Microsoft) fine-tuned on Brain Tumors
MODEL_ID = "Devarshi/Brain_Tumor_Classification_using_swin"

print("\n" + "=" * 50)
print("🚀 INITIALIZING VISTA PRO SYSTEM")
print("=" * 50)

try:
    print(f"⬇️ Loading Model: {MODEL_ID}...")
    start_load = time.time()

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    labels = model.config.id2label

    print(f"✅ Model Loaded in {time.time() - start_load:.2f}s")
    print(f"✅ Classes Detected: {list(labels.values())}")

except Exception as e:
    print(f"❌ CRITICAL ERROR: {e}")
    raise RuntimeError(f"Failed to load model: {e}")

# ==========================================
# 2. PROCESSING & LOGIC
# ==========================================

def extract_radiomics(image):
    """Calculates texture/intensity metrics."""
    gray_img = image.convert("L")
    img_array = np.array(gray_img)

    val_skew = skew(img_array.flatten())
    val_entropy = shannon_entropy(img_array)

    return val_skew, val_entropy


def preprocess_image(image):
    """
    Standardizes image for Swin-Base.
    NOTE: Swin-Base is trained on 224x224.
    """
    img = image.convert("RGB")
    img = ImageOps.autocontrast(img)

    # Crop 8% border artifacts
    w, h = img.size
    img = img.crop((w * 0.08, h * 0.08, w * 0.92, h * 0.92))

    # Resize to model resolution
    return img.resize((224, 224), Image.Resampling.LANCZOS)


def analyze_scan(image):
    if image is None:
        return None, None

    print("\n[INFO] New Image Uploaded for Analysis...")
    start_time = time.time()

    # A. Preprocessing
    processed_img = preprocess_image(image)
    print(" └── Preprocessing complete (Crop + Resize)")

    # B. AI Inference
    inputs = processor(images=processed_img, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    # C. Probabilities
    probs = torch.nn.functional.softmax(outputs.logits, dim=1)[0]
    top_id = probs.argmax().item()
    top_label = labels[top_id]
    top_conf = probs[top_id].item()

    print(f" └── Inference complete. Prediction: {top_label.upper()} ({top_conf:.2%})")

    # D. Radiomics & Embeddings
    skew_val, entropy_val = extract_radiomics(processed_img)
    last_hidden = outputs.hidden_states[-1].mean(dim=1).squeeze().tolist()

    feature_snippet = f"[{', '.join([f'{x:.2f}' for x in last_hidden[:6]])}, ...]"
    elapsed = time.time() - start_time

    print(f"✅ Analysis finished in {elapsed:.4f} seconds.\n")

    # E. HTML Report
    html_report = f"""
    <div style='background:#1f2937;padding:20px;border-radius:10px;color:white'>
        <h2 style='text-align:center;color:#38bdf8'>🧠 VISTA PRO DIAGNOSIS</h2>

        <div style='text-align:center;margin-bottom:15px'>
            <span style='font-size:2.2em;font-weight:bold'>{top_label.upper()}</span><br>
            <span>Confidence: <b style='color:#34d399'>{top_conf:.1%}</b></span>
        </div>

        <h3>📊 Radiomics</h3>
        <p>Entropy: {entropy_val:.2f}</p>
        <p>Skewness: {skew_val:.2f}</p>

        <h3>🧠 Feature Vector</h3>
        <code>{feature_snippet}</code>
    </div>
    """

    class_probs = {labels[i]: float(probs[i]) for i in range(len(labels))}
    return class_probs, html_report


# ==========================================
# 3. INTERFACE
# ==========================================

with gr.Blocks(title="VISTA Pro") as demo:
    gr.Markdown("## 🧠 VISTA PRO – Brain Tumor Analysis")

    with gr.Row():
        input_image = gr.Image(type="pil", label="Upload MRI Scan")
        output_probs = gr.Label(num_top_classes = 4, label="Prediction Probabilities")

    analyze_btn = gr.Button("🔍 Run Analysis")
    output_report = gr.HTML()

    analyze_btn.click(
        fn=analyze_scan,
        inputs=input_image,
        outputs=[output_probs, output_report]
    )

if __name__ == "__main__":
    demo.launch(share=True)