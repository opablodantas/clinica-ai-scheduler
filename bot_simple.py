# main.py
import json
import os
import time
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
import ollama

class ClinicaBot:
    def __init__(self):
        self.chroma_client = None
        self.collection = None
        self.embedding_fn = None
        self.json_files = [
            "convenios.json",
            "especialidade.json",
            "funcionamento.json",
            "profissionais.json"
        ]
        self.init_chromadb()
        self.load_and_index_data()
        
    def init_chromadb(self):
        """Initialize ChromaDB client with persistence"""
        chroma_path = "./chroma_db"
        os.makedirs(chroma_path, exist_ok=True)
        
        self.chroma_client = chromadb.PersistentClient(path=chroma_path)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        
        # Delete existing collection if it exists to refresh data
        try:
            self.chroma_client.delete_collection("clinica_knowledge")
            print("✓ Coleção antiga removida")
        except:
            pass
            
        self.collection = self.chroma_client.create_collection(
            name="clinica_knowledge",
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )
        print("✓ ChromaDB initialized")
        
    def load_json_files(self):
        """Load and parse all JSON files into documents"""
        documents = []
        metadatas = []
        ids = []
        doc_id = 0
        
        for json_file in self.json_files:
            if not Path(json_file).exists():
                print(f"⚠ Warning: {json_file} not found, skipping...")
                continue
                
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            print(f"📄 Processando {json_file}...")
            
            # Convert JSON to text chunks based on structure
            if json_file == "convenios.json":
                text = self._format_convenios(data)
                # Não dividir, manter completo
                documents.append(text)
                metadatas.append({"source": json_file, "type": "convenios", "content": "lista_completa"})
                ids.append(f"doc_{doc_id}")
                doc_id += 1
                print(f"   → 1 documento completo de convênios ({len(text)} caracteres)")
                
            elif json_file == "especialidade.json":
                total_especialidades = len(data["especialidades"])
                print(f"   → Encontradas {total_especialidades} especialidades")
                for esp in data["especialidades"]:
                    # Criar um documento RICO e COMPLETO para cada especialidade
                    text = self._format_especialidade_completa(esp)
                    # Não dividir - manter cada especialidade como um documento completo
                    documents.append(text)
                    metadatas.append({
                        "source": json_file, 
                        "type": "especialidade", 
                        "id": esp["id"],
                        "nome": esp["nome"]
                    })
                    ids.append(f"doc_{doc_id}")
                    doc_id += 1
                    print(f"   → Especialidade {esp['id']}: {esp['nome'][:50]}... ({len(text)} caracteres, documento único)")
                    
            elif json_file == "funcionamento.json":
                text = self._format_funcionamento_completo(data)
                documents.append(text)
                metadatas.append({"source": json_file, "type": "funcionamento", "content": "completo"})
                ids.append(f"doc_{doc_id}")
                doc_id += 1
                print(f"   → 1 documento completo de funcionamento ({len(text)} caracteres)")
                
            elif json_file == "profissionais.json":
                for prof in data["profissionais"]:
                    text = self._format_profissional_completo(prof)
                    documents.append(text)
                    metadatas.append({
                        "source": json_file, 
                        "type": "profissional", 
                        "id": prof["id"],
                        "nome": prof["nome"]
                    })
                    ids.append(f"doc_{doc_id}")
                    doc_id += 1
                    print(f"   → Profissional {prof['id']}: {prof['nome']} ({len(text)} caracteres, documento único)")
                    
        return documents, metadatas, ids
    
    def _format_convenios(self, data):
        """Format convenios data as text - completo"""
        convenios_ativos = [c["nome"] for c in data["convenios"] if c["ativo"]]
        convenios_inativos = [c["nome"] for c in data["convenios"] if not c["ativo"]]
        
        text = f"""=== CONVÊNIOS ACEITOS PELA CLÍNICA ===

A clínica aceita os seguintes convênios:

{chr(10).join([f'• {c}' for c in convenios_ativos])}

Total de convênios ativos: {len(convenios_ativos)}

"""
        if convenios_inativos:
            text += f"Convênios não aceitos no momento: {', '.join(convenios_inativos)}"
        
        return text
    
    def _format_especialidade_completa(self, esp):
        """Format especialidade as COMPLETE text - sem divisão"""
        keywords = ", ".join(esp["palavras_chave"])
        text = f"""=== ESPECIALIDADE {esp['id']}: {esp['nome'].upper()} ===

DESCRIÇÃO COMPLETA:
{esp['descricao']}

PRINCIPAIS INDICAÇÕES E SINTOMAS TRATADOS:
{keywords}

DETALHAMENTO:
Esta especialidade da fisioterapia é indicada para pacientes que apresentam: {keywords}.

OBJETIVOS DO TRATAMENTO:
O tratamento visa aliviar sintomas, recuperar função e melhorar a qualidade de vida do paciente.

PALAVRAS-CHAVE PARA BUSCA: {keywords}

---
"""
        return text
    
    def _format_funcionamento_completo(self, data):
        """Format funcionamento as COMPLETE text"""
        clinica = data["clinica"]
        todos_horarios = data["horarios_consultas"]
        horarios_str = ", ".join(todos_horarios)
        
        text = f"""=== HORÁRIO DE FUNCIONAMENTO DA CLÍNICA ===

DIAS DE FUNCIONAMENTO:
{', '.join(clinica['dias_funcionamento']).upper()}

HORÁRIO DE ABERTURA: {clinica['horario_abertura']}
HORÁRIO DE FECHAMENTO: {clinica['horario_fechamento']}

INTERVALO ENTRE CONSULTAS: {clinica['intervalo_consultas_minutos']} minutos

HORÁRIOS DISPONÍVEIS PARA CONSULTAS:
{horarios_str}

TOTAL DE HORÁRIOS POR DIA: {len(todos_horarios)} horários

PRIMEIRO HORÁRIO: {todos_horarios[0]}
ÚLTIMO HORÁRIO: {todos_horarios[-1]}

---
"""
        return text
    
    def _format_profissional_completo(self, prof):
        """Format profissional as COMPLETE text"""
        especialidades_lista = "\n".join([f"  • {esp}" for esp in prof["especialidades_nomes"]])
        
        text = f"""=== PROFISSIONAL: {prof['nome'].upper()} (ID {prof['id']}) ===

ESPECIALIDADES QUE ATENDE:
{especialidades_lista}

QUANTIDADE DE ESPECIALIDADES: {len(prof['especialidades_ids'])}

IDS DAS ESPECIALIDADES: {', '.join(map(str, prof['especialidades_ids']))}

DISPONIBILIDADE:
Este profissional está disponível para atender pacientes nas especialidades listadas acima.

---
"""
        return text
    
    def load_and_index_data(self):
        """Load JSON data and index into ChromaDB"""
        print("\n📚 Loading knowledge base...")
        documents, metadatas, ids = self.load_json_files()
        
        if not documents:
            print("❌ No documents loaded!")
            return
        
        print(f"\n📊 Total de documentos para indexar: {len(documents)}")
        
        # Add to ChromaDB
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"✓ Indexados {len(documents)} documentos completos")
        
        # Verificar o que foi indexado
        collection_count = self.collection.count()
        print(f"\n✓ TOTAL INDEXADO: {collection_count} documentos no ChromaDB")
        
        # Listar tipos de conteúdo indexados
        tipos = {}
        for meta in metadatas:
            tipo = meta.get('type', 'unknown')
            tipos[tipo] = tipos.get(tipo, 0) + 1
        
        print(f"✓ Distribuição por tipo:")
        for tipo, count in tipos.items():
            print(f"  → {tipo}: {count} documentos")
    
    def retrieve_context(self, query, n_results=10):
        """Retrieve relevant context from ChromaDB - buscar mais resultados"""
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results
            )
            
            if results['documents'] and results['documents'][0]:
                # Juntar todos os contextos relevantes
                context_parts = []
                for i, doc in enumerate(results['documents'][0]):
                    metadata = results['metadatas'][0][i] if results['metadatas'] else {}
                    source_type = metadata.get('type', 'desconhecido')
                    context_parts.append(f"[FONTE: {source_type}]\n{doc}")
                
                context = "\n\n" + "="*50 + "\n\n".join(context_parts)
                return context
            return ""
        except Exception as e:
            print(f"Error retrieving context: {e}")
            return ""
    
    def generate_response(self, user_query):
        """Generate response using Ollama with RAG context"""
        # Retrieve relevant context - buscar mais documentos
        context = self.retrieve_context(user_query, n_results=10)
        
        # Prepare prompt with context
        system_prompt = """Você é um assistente virtual especialista em atendimento de uma clínica de fisioterapia. 

BASE DE CONHECIMENTO:
Você tem acesso a documentos completos sobre a clínica. Use APENAS as informações fornecidas no CONTEXTO abaixo.

INFORMAÇÕES IMPORTANTES:
- A clínica tem 6 especialidades listadas COMPLETAMENTE no contexto
- Quando perguntarem sobre especialidades, você DEVE listar TODAS as 6 especialidades encontradas no contexto
- Não omita nenhuma especialidade
- Não invente informações que não estão no contexto

REGRAS:
1. Responda APENAS com base no contexto fornecido
2. Se não encontrar a informação no contexto, diga "Não encontrei essa informação na minha base de conhecimento"
3. Seja educado, claro e objetivo
4. Use português correto
5. Para agendamento, diga que é necessário contato com a recepção

CONTEXTO DA CLÍNICA:
{context}

PERGUNTA DO PACIENTE: {query}

RESPOSTA:"""
        
        prompt = system_prompt.format(context=context, query=user_query)
        
        try:
            # Call Ollama with llama3.1
            response = ollama.chat(
                model='llama3.1',
                messages=[
                    {
                        'role': 'system',
                        'content': 'Você é um assistente especialista em clínica de fisioterapia. Responda apenas com base no contexto fornecido. Se não souber, diga que não sabe. Quando listar especialidades, liste TODAS que encontrar no contexto.'
                    },
                    {
                        'role': 'user',
                        'content': prompt
                    }
                ],
                options={
                    'temperature': 0.1,  # Mais baixo para respostas mais consistentes
                    'num_predict': 1000
                }
            )
            
            return response['message']['content']
        except Exception as e:
            return f"❌ Erro ao gerar resposta: {e}\nVerifique se o Ollama está rodando com o modelo llama3.1 instalado."
    
    def run_terminal_chat(self):
        """Run interactive terminal chat"""
        print("\n" + "="*60)
        print("🏥 CLÍNICA DE FISIOTERAPIA - BOT DE ATENDIMENTO")
        print("="*60)
        print("Bot inicializado! Faça suas perguntas sobre:")
        print("• Horários de funcionamento")
        print("• Especialidades (TODAS as 6)")
        print("• Profissionais")
        print("• Convênios aceitos")
        print("\nDigite 'sair', 'exit' ou 'quit' para encerrar")
        print("-"*60 + "\n")
        
        while True:
            try:
                user_input = input("🧑 Paciente: ").strip()
                
                if user_input.lower() in ['sair', 'exit', 'quit']:
                    print("\n🤖 Bot: Obrigado pelo contato! A Clínica de Fisioterapia agradece. Até logo!")
                    break
                
                if not user_input:
                    continue
                
                print("\n🤖 Bot: ", end="", flush=True)
                response = self.generate_response(user_input)
                print(response + "\n")
                print("-" * 60 + "\n")
                
            except KeyboardInterrupt:
                print("\n\n🤖 Bot: Atendimento encerrado. Volte sempre!")
                break
            except Exception as e:
                print(f"\n❌ Erro: {e}\n")

def check_ollama():
    """Check if Ollama is available and pull model if needed"""
    try:
        # Check if Ollama is running
        response = ollama.list()
        models = [m['model'] for m in response.get('models', [])]
        
        if 'llama3.1:latest' not in models:
            print("📦 Modelo llama3.1 não encontrado. Baixando...")
            ollama.pull('llama3.1')
            print("✓ Modelo baixado com sucesso!")
        else:
            print("✓ Ollama conectado e modelo llama3.1 disponível")
        return True
    except Exception as e:
        print(f"❌ Erro ao conectar com Ollama: {e}")
        print("Certifique-se de que o Ollama está rodando:")
        print("  ollama serve")
        return False

if __name__ == "__main__":
    print("🚀 Inicializando Bot da Clínica de Fisioterapia...")
    
    # Check Ollama
    if not check_ollama():
        print("\nPor favor, inicie o Ollama primeiro:")
        print("  ollama serve")
        print("Em outro terminal, execute:")
        print("  ollama pull llama3.1")
        exit(1)
    
    # Initialize bot
    bot = ClinicaBot()
    
    # Start chat
    bot.run_terminal_chat()