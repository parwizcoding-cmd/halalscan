import io
import os
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from google import genai
from PIL import Image

app = FastAPI(title="HalalScan API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_frontend():
    return FileResponse("index.html")


@app.post("/api/analyze")
async def analyze_product(
    prompt: str = Form(...),
    image: UploadFile | None = File(None),
):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {"error": "GEMINI_API_KEY is not configured on the server."}

    client = genai.Client(api_key=api_key)
    contents = []

    if image is not None:
        raw_bytes = await image.read()
        pil_img = Image.open(io.BytesIO(raw_bytes))
        contents.append(pil_img)

    contents.append(prompt)

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
    )
    return {"text": response.text or ""}
