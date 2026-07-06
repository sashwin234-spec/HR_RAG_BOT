#!/usr/bin/env python
# coding: utf-8

# In[2]:


import os
from tqdm import tqdm
from langchain_community.document_loaders import PyPDFLoader
def load_all_pdfs():
    num_docs=0
    all_docs = []
    folder_path = "DATA/pdfs"
    for filename in tqdm(os.listdir(folder_path),desc="Loading PDF"):
        if filename.lower().endswith(".pdf"):
            pdf_path = os.path.join(folder_path,filename)
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()
            all_docs.extend(documents)
            num_docs+=1
    print(len(all_docs))
    print(num_docs)
    return all_docs







# In[3]:


documents = load_all_pdfs()


# In[5]:


documents


# In[6]:


from langchain_text_splitters import RecursiveCharacterTextSplitter
def text_splitter(documents,chunk_size=500,chunk_overlap=50):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_documents(documents)
    return chunks



# In[7]:


chunked_docs = text_splitter(documents)


# In[8]:


print(len(chunked_docs))


# In[9]:


chunked_docs[0]


# EMBEDDINGS

# In[10]:


from sentence_transformers import SentenceTransformer

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

def generate_embeddings(chunked_docs):
    texts = []

    for document in chunked_docs:
        texts.append(document.page_content)

    embeddings = embedding_model.encode(texts)

    return texts, embeddings


# In[11]:


texts, embeddings = generate_embeddings(chunked_docs)


# In[13]:


import os
import chromadb
class VectorStoreManager:
    def __init__(self, persist_directory="DATA/vector_store", collection_name="pdf_documents"):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self):
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

    def add_documents(self, documents, embeddings):

        ids = []
        metadatas = []
        documents_content = []
        embeddings_list = []


        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            ids.append(f"id_{i}")
            documents_content.append(doc.page_content)
            metadatas.append(doc.metadata)

            # Convert numpy array to list
            embeddings_list.append(embedding.tolist())

        # ✅ THIS MUST BE INSIDE THE METHOD
        self.collection.add(
            ids=ids,
            documents=documents_content,
            metadatas=metadatas,
            embeddings=embeddings_list
        )

        print(f"Successfully stored {len(documents)} document chunks.")






# In[16]:


vector_store = VectorStoreManager()
vector_store.add_documents(chunked_docs, embeddings)


# In[17]:


class RAGRetriever:
    def __init__(self,embedding_model,vector_store):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
    def retrieve(self,query,top_k=5,score_threshold=0.0):
        query_embedding = self.embedding_model.encode([query])[0]
        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results = top_k
        )
        retrived_documents = results["documents"][0]
        context = "/n/n".join(retrived_documents)
        return context



# In[18]:


retriever = RAGRetriever(embedding_model,vector_store)
retriever.retrieve("what is leave policy")


# In[19]:


API_key_Groq = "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"


# In[21]:


from langchain_groq import ChatGroq
llm = ChatGroq(
    model= "llama-3.3-70b-versatile",
    max_tokens=1024,
    api_key = API_key_Groq,
    temperature = 0
)


# In[22]:


print(API_key_Groq)


# In[23]:


class RAGGenerator:
    def __init__(self,llm):
        self.llm = llm
    def generate_output(self,context,query):
        prompt = f"""
        You are an HR assistant.

        Use only the given context to answer the user's question.

        If the answer is not present in the context, say:
        "I don't have enough information to answer that."

        Context:
        {context}

        Question:
        {query}

        Answer:
        """
        response = self.llm.invoke(prompt)
        return response.content




# In[30]:


retriever = RAGRetriever(embedding_model, vector_store)

generator = RAGGenerator(llm)


def chat(query):
    print("Received:", query)

    context = retriever.retrive(query)
    print("Context loaded")

    answer = generator.generate_output(
        context=context,
        query=query
    )


    return answer


# In[31]:


context = retriever.retrieve("what is leave policy")


# In[32]:


chat("what is leave policy")


# In[ ]:




