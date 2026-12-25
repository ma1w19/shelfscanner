import io
import os
import streamlit as st
from google import genai
from google.genai import types
from PIL import Image, ImageOps
from pydantic import BaseModel

MODELS = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.1-flash-lite"]

class Book(BaseModel):
    title: str
    author: str
    genre: str

class Pick(BaseModel):
    title: str
    author: str
    reason: str

class Result(BaseModel):
    detected: list[Book]
    recommendations: list[Pick]

@st.cache_data(show_spinner=False)
def analyse(data, mood):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    prompt = (
        "Read every book spine in this photo. List only books you can actually read; "
        "do not guess unreadable ones. If only a series or author is visible, say so in the title. "
        "Then recommend 5 real books not in the photo, based only on the detected books, "
        "and explain which detected books led to each pick. "
        f"Reader's mood (optional): {mood}"
    )
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    last_error = "empty response"
    for model in MODELS:
        try:
            response = client.models.generate_content(
                model=model,
                contents=[img, prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=Result,
                ),
            )
            if response.parsed is not None:
                return response.parsed
        except Exception as e:
            if getattr(e, "code", None) not in (404, 429, 500, 503):
                raise
            last_error = str(e)
    raise RuntimeError(f"All models failed. Wait a minute and try again. Last error: {last_error}")

st.title("ShelfScanner")
photo = st.file_uploader("Photo of your shelf", type=["jpg", "jpeg", "png"])
mood = st.text_input("Mood (optional)", placeholder="comedy")

if photo:
    st.image(photo)
    if "GEMINI_API_KEY" not in os.environ:
        st.error("API key not set. Set GEMINI_API_KEY in the terminal and restart the app.")
        st.stop()
    try:
        with st.spinner("Analysing your shelf..."):
            result = analyse(photo.getvalue(), mood)
    except Exception as e:
        st.error(f"Analysis failed: {e}")
        st.stop()
    st.subheader(f"Books found: {len(result.detected)}")
    st.dataframe([b.model_dump() for b in result.detected])
    st.subheader("Recommended for you")
    for p in result.recommendations:
        st.markdown(f"**{p.title}** by {p.author}")
        st.write(p.reason)