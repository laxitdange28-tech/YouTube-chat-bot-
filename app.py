from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pathlib import Path
import os
import re
import time
import logging
import requests

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chat_models import init_chat_model
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
logger = logging.getLogger(__name__)
app = FastAPI(title="TubeMind")
allowed_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv("FRONTEND_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)
BASE = Path(__file__).parent
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

class AskRequest(BaseModel):
    video_id: str
    question: str

@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")

@app.post("/api/ask")
def ask(req: AskRequest):
    raw_video_id = req.video_id.strip()
    match = re.search(r"(?:youtu\.be/|youtube\.com/(?:watch\?.*?v=|embed/|shorts/))([\w-]{11})", raw_video_id)
    video_id = match.group(1) if match else raw_video_id
    if not video_id or not req.question.strip():
        raise HTTPException(400, "Video ID and question are required.")
    if not re.fullmatch(r"[\w-]{11}", video_id):
        raise HTTPException(400, "Enter a valid YouTube video URL or 11-character video ID.")
    try:
        transcript_api_key = os.getenv("TRANSCRIPT_API_KEY", "").strip()
        if not transcript_api_key:
            raise HTTPException(
                503,
                "Transcript API key is not configured. Add TRANSCRIPT_API_KEY to the Render backend Environment settings.",
            )
        transcript_url = f"https://api.fetchtranscript.com/v1/transcripts/{video_id}"
        request_headers = {"Authorization": f"Bearer {transcript_api_key}"}
        transcript_response = None
        for attempt, retry_delay in enumerate((0, 1, 2, 4)):
            if retry_delay:
                time.sleep(retry_delay)
            transcript_response = requests.get(
                transcript_url,
                params={"format": "text"},
                headers=request_headers,
                timeout=30,
            )
            if transcript_response.status_code != 503 or attempt == 3:
                break
        if transcript_response.status_code in (401, 403):
            raise HTTPException(502, "Transcript API rejected its key. Check TRANSCRIPT_API_KEY in Render.")
        if transcript_response.status_code == 404:
            raise HTTPException(422, "No captions are available for this video.")
        if transcript_response.status_code == 402:
            raise HTTPException(429, "Transcript API free credits are used up. Try again after the monthly reset.")
        if transcript_response.status_code == 429:
            raise HTTPException(429, "Transcript API rate limit reached. Please wait and try again.")
        if transcript_response.status_code == 503:
            raise HTTPException(
                503,
                "Transcript provider is still unavailable after retries. Please try again in a few minutes.",
            )
        transcript_response.raise_for_status()
        try:
            payload = transcript_response.json()
        except requests.exceptions.JSONDecodeError as exc:
            raise HTTPException(502, "Transcript service returned an invalid response.") from exc
        if not isinstance(payload, dict):
            raise HTTPException(502, "Transcript service returned an unexpected response.")
        transcript = payload.get("text", "")
        if not transcript and isinstance(payload.get("segments"), list):
            transcript = " ".join(segment.get("text", "") for segment in payload["segments"])
        if not isinstance(transcript, str) or not transcript.strip():
            raise HTTPException(422, "The transcript is empty or unavailable for this video.")
        chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).create_documents([transcript])
        if not chunks:
            raise HTTPException(422, "The transcript is empty.")
        try:
            embeddings = MistralAIEmbeddings(model="mistral-embed")
            vector_store = FAISS.from_documents(chunks, embeddings)
        except Exception as exc:
            logger.exception("Mistral embeddings request failed")
            raise HTTPException(
                502,
                "Mistral embeddings connection failed. Check MISTRAL_API_KEY and the Mistral service status, then retry.",
            ) from exc
        base_retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
        llm = init_chat_model("groq:openai/gpt-oss-20b")
        retriever = MultiQueryRetriever.from_llm(retriever=base_retriever, llm=llm)
        prompt = PromptTemplate(
            template="""You are a YouTube video question answering assistant. Answer only from the provided transcript context. Do not use outside knowledge. If the answer is missing, say exactly: Sorry, I don't know based on this video. Do not answer unrelated questions. Keep the answer simple.\n\nContext:\n{context}\n\nQuestion: {question}""",
            input_variables=["context", "question"],
        )
        format_docs = lambda docs: "\n\n".join(doc.page_content for doc in docs)
        chain = RunnableParallel({"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}) | prompt | llm | StrOutputParser()
        try:
            answer = chain.invoke(req.question.strip())
        except Exception as exc:
            logger.exception("Groq chat request failed")
            raise HTTPException(
                502,
                "Groq chat connection failed. Check GROQ_API_KEY and the Groq service status, then retry.",
            ) from exc
        return {"answer": answer, "video_id": video_id}
    except HTTPException:
        raise
    except requests.exceptions.Timeout as exc:
        raise HTTPException(504, "Transcript service took too long to respond. Please try again.") from exc
    except requests.exceptions.RequestException as exc:
        raise HTTPException(502, "Could not connect to the transcript service. Please try again shortly.") from exc
    except Exception as exc:
        message = str(exc)
        if "API_KEY" in message.upper() or "api key" in message.lower():
            message = "API credentials missing. Add GROQ_API_KEY and MISTRAL_API_KEY to your .env file."
        raise HTTPException(500, message[:400])
