from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pathlib import Path
import os

from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from youtube_transcript_api._errors import IpBlocked, RequestBlocked
from youtube_transcript_api.proxies import GenericProxyConfig
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chat_models import init_chat_model
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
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
    video_id = req.video_id.strip().split("v=")[-1].split("&")[0]
    if not video_id or not req.question.strip():
        raise HTTPException(400, "Video ID and question are required.")
    try:
        proxy_url = os.getenv("TRANSCRIPT_PROXY_URL", "").strip()
        proxy_config = GenericProxyConfig(http_url=proxy_url, https_url=proxy_url) if proxy_url else None
        transcript_list = YouTubeTranscriptApi(proxy_config=proxy_config).fetch(
            video_id, languages=["hi", "en", "fr", "es"]
        )
        transcript = " ".join(chunk.text for chunk in transcript_list)
        chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).create_documents([transcript])
        if not chunks:
            raise HTTPException(422, "The transcript is empty.")
        embeddings = MistralAIEmbeddings(model="mistral-embed")
        vector_store = FAISS.from_documents(chunks, embeddings)
        base_retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
        llm = init_chat_model("groq:openai/gpt-oss-20b")
        retriever = MultiQueryRetriever.from_llm(retriever=base_retriever, llm=llm)
        prompt = PromptTemplate(
            template="""You are a YouTube video question answering assistant. Answer only from the provided transcript context. Do not use outside knowledge. If the answer is missing, say exactly: Sorry, I don't know based on this video. Do not answer unrelated questions. Keep the answer simple.\n\nContext:\n{context}\n\nQuestion: {question}""",
            input_variables=["context", "question"],
        )
        format_docs = lambda docs: "\n\n".join(doc.page_content for doc in docs)
        chain = RunnableParallel({"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}) | prompt | llm | StrOutputParser()
        answer = chain.invoke(req.question.strip())
        return {"answer": answer, "video_id": video_id}
    except (TranscriptsDisabled, NoTranscriptFound):
        raise HTTPException(422, "No captions are available for this video in the selected languages.")
    except (IpBlocked, RequestBlocked):
        raise HTTPException(
            503,
            "YouTube blocked transcript requests from this server. Configure a residential or rotating proxy with the TRANSCRIPT_PROXY_URL environment variable, then redeploy."
        )
    except HTTPException:
        raise
    except Exception as exc:
        message = str(exc)
        if "API_KEY" in message.upper() or "api key" in message.lower():
            message = "API credentials missing. Add GROQ_API_KEY and MISTRAL_API_KEY to your .env file."
        raise HTTPException(500, message[:400])
