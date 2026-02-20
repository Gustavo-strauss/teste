import streamlit as st
import google.generativeai as genai
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Configuração da página
st.set_page_config(page_title="Tutor IA Acadêmico", layout="wide")

# Barra Lateral
with st.sidebar:
    st.title("🛡️ Painel do Tutor")
    chave = st.text_input("Cole sua Gemini API Key:", type="password")
    arquivo_pdf = st.file_uploader("Suba o material de estudo (PDF)", type="pdf")

# Função para ler o PDF e preparar a "memória" da IA
def processar_pdf(pdf, api_key):
    leitor = PdfReader(pdf)
    texto = ""
    for pagina in leitor.pages:
        texto += pagina.extract_text()
    
    # Divide o texto em pedaços menores para a IA ler melhor
    divisor = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    pedacos = divisor.split_text(texto)
    
    # Modelo de embedding com definição de tarefa (Correção para erro 404)
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004", 
        google_api_key=api_key,
        task_type="retrieval_document"
    )
    
    banco_dados = FAISS.from_texts(pedacos, embeddings)
    return banco_dados

# Interface Principal
st.title("🎓 Assistente Acadêmico Inteligente")
st.markdown("Suba um PDF e tire dúvidas com citações automáticas.")

if arquivo_pdf and chave:
    if "banco_vetorial" not in st.session_state:
        with st.spinner("Lendo material..."):
            try:
                st.session_state.banco_vetorial = processar_pdf(arquivo_pdf, chave)
                st.success("Pronto! Já li o material.")
            except Exception as e:
                st.error(f"Erro ao processar: {e}")

# Chat
if pergunta := st.chat_input("O que você quer saber sobre este material?"):
    if "banco_vetorial" in st.session_state:
        documentos = st.session_state.banco_vetorial.similarity_search(pergunta, k=3)
        contexto = "\n".join([doc.page_content for doc in documentos])
        
        genai.configure(api_key=chave)
        modelo = genai.GenerativeModel('gemini-1.5-flash')
        
        prompt = f"""
        Você é um tutor acadêmico. Use o contexto abaixo para responder a pergunta.
        Contexto: {contexto}
        Pergunta: {pergunta}
        Responda de forma didática e sempre cite o trecho do texto em ABNT.
        """
        
        resposta = modelo.generate_content(prompt)
        st.markdown(resposta.text)