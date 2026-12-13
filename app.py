from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import timm
import torch
from torchvision import transforms

THRESHOLD = 0.4  # chosen on the validation set in 04_errors
ROOT = Path(__file__).parent

device = "mps" if torch.backends.mps.is_available() else "cpu"

# same feature extractor and preprocessing as in the notebooks
net = timm.create_model("vit_small_patch14_dinov2.lvd142m",
                        pretrained=True, num_classes=0, img_size=224)
net.eval().to(device)
prep = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

model = joblib.load(ROOT / "models" / "fouling_logreg.joblib")


def predict(image):
    if image is None:
        return None, "Please upload a photo."
    x = prep(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        features = net(x).cpu().numpy()
    score = float(model.predict_proba(features)[0, 1])
    verdict = ("Macrofouling likely: worth a human check."
               if score >= THRESHOLD
               else "No macrofouling detected.")
    scores = {"Macrofouling": score, "No macrofouling": 1 - score}
    return scores, f"{verdict} (score {score:.2f}, threshold {THRESHOLD})"


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Underwater hull photo"),
    outputs=[gr.Label(label="Model score"), gr.Textbox(label="Result")],
    title="Hull fouling screening (learning project)",
    description=("Flags whether a hull photo shows macrofouling (SLoF 1 or 2). "
                 "Screening aid only: it does not grade severity, predict fuel use "
                 "or replace an inspector. Trained on the Mannix et al. dataset "
                 "(CC BY 4.0)."),
)

if __name__ == "__main__":
    demo.launch()