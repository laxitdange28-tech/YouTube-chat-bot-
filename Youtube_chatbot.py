from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chat_models import init_chat_model
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

from langchain_classic.retrievers import MultiQueryRetriever


from rich import print
from dotenv import load_dotenv

load_dotenv()


# video_id = "Gfr50f6ZBvo" # only the ID, not full URL
video_id = "        "
ytt_api = YouTubeTranscriptApi()

try:
    # If you don’t care which language, this returns the “best” one
    transcript_list = ytt_api.fetch(video_id, languages=["hi", "en", "fr", "es"])

    # Flatten it to plain text
    transcript = " ".join(chunk.text for chunk in transcript_list)
    # print(transcript)

except TranscriptsDisabled:
    print("No captions available for this video.")



splitter = RecursiveCharacterTextSplitter(chunk_size = 1000 , chunk_overlap = 200)
chunks = splitter.create_documents([transcript])

# print(len(chunks))

embedding = MistralAIEmbeddings(model="mistral-embed")
vector_store = FAISS.from_documents(chunks,embedding)

# print(vector_store.index_to_docstore_id)

base_retriver = vector_store.as_retriever(search_type = "similarity" , search_kwargs={'k':4})
# print(retriver)

# print(retriver.invoke('What is deepmind'))




llm = init_chat_model("groq:openai/gpt-oss-20b")



retriever = MultiQueryRetriever.from_llm(
    retriever= base_retriver,
    llm= llm
)

prompt = PromptTemplate(
    template="""
    You are a YouTube Video Question Answering Assistant.

    Follow these rules strictly:

    1. Answer only from the provided transcript context.
    2. Do not use external knowledge.
    3. If the answer is not available in the context,
       say "Sorry, I don't know based on this video."
    4. Do not answer unrelated questions.
    5. Do not generate fake or imaginary information.
    6. Keep answers simple and understandable.

    Context:{context}Question:{question}""",

    input_variables=['context', 'question']
)





from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

def format_docs(retrieved_docs):
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text


parallel_chain = RunnableParallel({
    'context'  : retriever | RunnableLambda(format_docs),
    'question' : RunnablePassthrough()
})

parser = StrOutputParser()

main_chain = parallel_chain | prompt | llm | parser


# print(main_chain.invoke('Can you summarize the video'))
query = "what is RAG explain in deatil "
# query  = "tell me about ipl teams"
results = main_chain.invoke(query)

print(results)
