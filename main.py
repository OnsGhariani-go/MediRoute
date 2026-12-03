import io
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
import joblib
from pydantic import BaseModel, Field
from pypdf import PdfReader

app = FastAPI(
    title="MediRoute API",
    description=(
        "Classification NLP de documents médicaux (Texte & PDF) pour MediLink"
    ),
    version="2.0.0",
)

# Chargement du modèle entraîné
pipeline = joblib.load("MedirouteMachineLearning.joblib")


class MedicalTextRequest(BaseModel):
  text: str = Field(..., min_length=1)


class PredictionResponse(BaseModel):
  filename: str | None = None
  extracted_preview: str | None = None
  specialty: str
  confidence: float
  top_specialties: dict[str, float]


def classify_text(raw_text: str, filename: str | None = None) -> PredictionResponse:
  cleaned = " ".join(raw_text.split()).strip()
  if len(cleaned) < 10:
    raise HTTPException(
        status_code=400,
        detail=(
            "Texte trop court ou illisible (vérifiez que le PDF contient du"
            " texte sélectionnable)."
        ),
    )

  prediction = str(pipeline.predict([cleaned])[0])

  if hasattr(pipeline, "predict_proba"):
    probs = pipeline.predict_proba([cleaned])[0]
    classes = pipeline.classes_
    sorted_items = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
    confidence = round(float(sorted_items[0][1]), 4)
    top_dict = {str(cls): round(float(prob), 4) for cls, prob in sorted_items[:5]}
  else:
    confidence = 1.0
    top_dict = {prediction: 1.0}

  preview = cleaned[:250] + ("..." if len(cleaned) > 250 else "")
  return PredictionResponse(
      filename=filename,
      extracted_preview=preview,
      specialty=prediction,
      confidence=confidence,
      top_specialties=top_dict,
  )


@app.get("/health")
def health_check():
  return {"status": "ok", "service": "MediRoute"}


@app.post("/predict", response_model=PredictionResponse)
def predict_from_text(payload: MedicalTextRequest):
  return classify_text(payload.text)


@app.post("/predict-pdf", response_model=PredictionResponse)
async def predict_from_pdf(file: UploadFile = File(...)):
  if not file.filename.lower().endswith(".pdf"):
    raise HTTPException(
        status_code=400, detail="Veuillez envoyer un fichier .pdf"
    )

  content = await file.read()
  try:
    reader = PdfReader(io.BytesIO(content))
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
  except Exception as e:
    raise HTTPException(status_code=400, detail=f"Erreur lecture PDF : {e}")

  return classify_text(full_text, filename=file.filename)


@app.get("/ui", response_class=HTMLResponse)
def web_interface():
  return """
    <!DOCTYPE html>
    <html lang="fr">
    <head>
      <meta charset="UTF-8" />
      <title>MediRoute — Test PDF</title>
      <style>
        body { font-family: Arial, sans-serif; background: #f1f5f9; margin: 0; padding: 40px 16px; }
        .box { max-width: 720px; margin: auto; background: #fff; padding: 28px; border-radius: 12px; box-shadow: 0 6px 20px rgba(0,0,0,0.07); }
        h1 { margin-top: 0; color: #0f766e; }
        button { background: #0f766e; color: #fff; border: none; padding: 10px 18px; border-radius: 8px; cursor: pointer; font-weight: bold; }
        .res { display: none; margin-top: 20px; padding: 16px; background: #f0fdfa; border-radius: 8px; border: 1px solid #99f6e4; }
        .err { color: #b91c1c; margin-top: 12px; font-weight: bold; }
      </style>
    </head>
    <body>
      <div class="box">
        <h1>MediRoute — Classification d'un PDF médical</h1>
        <p>Choisissez un fichier <strong>.pdf</strong> contenant du texte médical :</p>
        <input type="file" id="pdfFile" accept="application/pdf" />
        <button onclick="sendPDF()">Classifier</button>
        <div id="errBox" class="err"></div>
        <div id="resBox" class="res">
          <div><strong>Spécialité :</strong> <span id="spec"></span></div>
          <div style="margin-top:6px;"><strong>Confiance :</strong> <span id="conf"></span></div>
          <div id="topList" style="margin-top:10px;"></div>
          <p style="font-size:13px; color:#475569;"><strong>Extrait :</strong> <span id="prev"></span></p>
        </div>
      </div>
      <script>
        async function sendPDF() {
          const fileInput = document.getElementById("pdfFile");
          const errBox = document.getElementById("errBox");
          const resBox = document.getElementById("resBox");
          errBox.textContent = "";
          resBox.style.display = "none";

          if (!fileInput.files.length) {
            errBox.textContent = "Sélectionnez un fichier PDF d'abord.";
            return;
          }

          const formData = new FormData();
          formData.append("file", fileInput.files[0]);

          const r = await fetch("/predict-pdf", { method: "POST", body: formData });
          const data = await r.json();
          if (!r.ok) {
            errBox.textContent = data.detail || "Erreur lors de l'analyse.";
            return;
          }

          document.getElementById("spec").textContent = data.specialty;
          document.getElementById("conf").textContent = (data.confidence * 100).toFixed(1) + " %";
          document.getElementById("prev").textContent = data.extracted_preview || "";

          let html = "<strong>Top spécialités :</strong><ul>";
          for (const [k, v] of Object.entries(data.top_specialties)) {
            html += `<li>${k} : ${(v * 100).toFixed(1)}%</li>`;
          }
          html += "</ul>";
          document.getElementById("topList").innerHTML = html;
          resBox.style.display = "block";
        }
      </script>
    </body>
    </html>
    """