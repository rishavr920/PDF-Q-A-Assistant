from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter  # FIX: Changed import path
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document  # FIX: Changed import path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM



def load_pdf(file_path):
    loader = UnstructuredPDFLoader(file_path, strategy="hi_res", mode="elements")
    return loader.load()

def combine_docs(docs):
    filtered_docs = [
        d for d in docs if d.metadata.get("category") not in ["Header", "Footer", "ListItem"]
    ]
    combined_docs = []
    for page_num in sorted(set(d.metadata["page_number"] for d in filtered_docs)):
        page_text = " ".join(
            d.page_content.strip()
            for d in filtered_docs
            if d.metadata["page_number"] == page_num
        )
        if page_text.strip():
            combined_docs.append(Document(page_content=page_text, metadata={"page_number": page_num}))
    return combined_docs

def create_vector_store(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
    chunks = splitter.split_documents(docs)
    
    # FIX: Change SentenceTransformerEmbeddings to HuggingFaceEmbeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2") 
    
    return FAISS.from_documents(chunks, embeddings)

# def create_chain(retriever):
    prompt = PromptTemplate(
        template="""
        You are a helpful research assistant. 
        Answer ONLY from the provided PDF context. 
        If the answer is not in the context, reply with "don't know".

        Context:
        {context}

        Question:
        {question}

        Answer:
        """,
        input_variables=["context", "question"],
    )

    # def format_docs(retrieved_docs):
    #     return "\n\n".join(doc.page_content for doc in retrieved_docs)

    # parallel_chain = RunnableParallel({
    #     "context": retriever | RunnableLambda(format_docs),
    #     "question": RunnablePassthrough()
    # })

    llm = Ollama(model="mistral", temperature=0.2)
    # parser = StrOutputParser()
    # return parallel_chain | prompt | llm | parser
    return retriever | prompt | llm

def create_chain(retriever):
    prompt = PromptTemplate(
        template="""
        You are a helpful research assistant. 
        Answer ONLY from the provided PDF context. 
        If the answer is not in the context, reply with "don't know".

        Context:
        {context}

        Question:
        {question}

        Answer:
        """,
        input_variables=["context", "question"],
    )

    llm = OllamaLLM(model="mistral", temperature=0.2)

    def ask(question):
        docs = retriever.invoke(question)
        context = "\n\n".join(doc.page_content for doc in docs)
        formatted_prompt = prompt.format(
            context=context,
            question=question
        )
        return llm.invoke(formatted_prompt)  # ✅ FIX HERE

    return ask
