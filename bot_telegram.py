# bot_telegram.py
import json
import os
import asyncio
import logging
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
import ollama
from telegram import Update
from telegram.ext import Application, MessageHandler, filters, ContextTypes, CommandHandler
from dotenv import load_dotenv

# Configuração de logging
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

load_dotenv()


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
            logger.info("✓ Coleção antiga removida")
        except:
            pass
            
        self.collection = self.chroma_client.create_collection(
            name="clinica_knowledge",
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info("✓ ChromaDB initialized")
        
    def load_json_files(self):
        """Load and parse all JSON files into documents"""
        documents = []
        metadatas = []
        ids = []
        doc_id = 0
        
        for json_file in self.json_files:
            if not Path(json_file).exists():
                logger.warning(f"⚠ Warning: {json_file} not found, skipping...")
                continue
                
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            logger.info(f"📄 Processando {json_file}...")
            
            # Convert JSON to text chunks based on structure
            if json_file == "convenios.json":
                text = self._format_convenios(data)
                documents.append(text)
                metadatas.append({"source": json_file, "type": "convenios", "content": "lista_completa"})
                ids.append(f"doc_{doc_id}")
                doc_id += 1
                logger.info(f"   → 1 documento completo de convênios ({len(text)} caracteres)")
                
            elif json_file == "especialidade.json":
                total_especialidades = len(data["especialidades"])
                logger.info(f"   → Encontradas {total_especialidades} especialidades")
                for esp in data["especialidades"]:
                    text = self._format_especialidade_completa(esp)
                    documents.append(text)
                    metadatas.append({
                        "source": json_file, 
                        "type": "especialidade", 
                        "id": esp["id"],
                        "nome": esp["nome"]
                    })
                    ids.append(f"doc_{doc_id}")
                    doc_id += 1
                    logger.info(f"   → Especialidade {esp['id']}: {esp['nome'][:50]}... ({len(text)} caracteres)")
                    
            elif json_file == "funcionamento.json":
                text = self._format_funcionamento_completo(data)
                documents.append(text)
                metadatas.append({"source": json_file, "type": "funcionamento", "content": "completo"})
                ids.append(f"doc_{doc_id}")
                doc_id += 1
                logger.info(f"   → 1 documento completo de funcionamento ({len(text)} caracteres)")
                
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
                    logger.info(f"   → Profissional {prof['id']}: {prof['nome']} ({len(text)} caracteres)")
                    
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
        logger.info("📚 Loading knowledge base...")
        documents, metadatas, ids = self.load_json_files()
        
        if not documents:
            logger.error("❌ No documents loaded!")
            return
        
        logger.info(f"📊 Total de documentos para indexar: {len(documents)}")
        
        # Add to ChromaDB
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        logger.info(f"✓ Indexados {len(documents)} documentos completos")
        
        # Verificar o que foi indexado
        collection_count = self.collection.count()
        logger.info(f"✓ TOTAL INDEXADO: {collection_count} documentos no ChromaDB")
        
        # Listar tipos de conteúdo indexados
        tipos = {}
        for meta in metadatas:
            tipo = meta.get('type', 'unknown')
            tipos[tipo] = tipos.get(tipo, 0) + 1
        
        logger.info(f"✓ Distribuição por tipo:")
        for tipo, count in tipos.items():
            logger.info(f"  → {tipo}: {count} documentos")
    
    def retrieve_context(self, query, n_results=10):
        """Retrieve relevant context from ChromaDB"""
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results
            )
            
            if results['documents'] and results['documents'][0]:
                context_parts = []
                for i, doc in enumerate(results['documents'][0]):
                    metadata = results['metadatas'][0][i] if results['metadatas'] else {}
                    source_type = metadata.get('type', 'desconhecido')
                    context_parts.append(f"[FONTE: {source_type}]\n{doc}")
                
                context = "\n\n" + "="*50 + "\n\n".join(context_parts)
                return context
            return ""
        except Exception as e:
            logger.error(f"Error retrieving context: {e}")
            return ""
    
    def generate_response(self, user_query):
        """Generate response using Ollama with RAG context"""
        context = self.retrieve_context(user_query, n_results=10)
        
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
5. Para agendamento, diga que é necessário contato com a recepção pelo telefone (11) 98612-3596

CONTEXTO DA CLÍNICA:
{context}

PERGUNTA DO PACIENTE: {query}

RESPOSTA:"""
        
        prompt = system_prompt.format(context=context, query=user_query)
        
        try:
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
                    'temperature': 0.1,
                    'num_predict': 1000
                }
            )
            
            return response['message']['content']
        except Exception as e:
            logger.error(f"Erro ao gerar resposta: {e}")
            return f"❌ Desculpe, estou com problemas técnicos no momento. Por favor, tente novamente mais tarde ou entre em contato pelo telefone (11) 98612-3596."


class TelegramClinicaBot:
    def __init__(self, token: str):
        self.token = token
        self.clinica_bot = ClinicaBot()
        self.application = None
        self.bot_username = None
        
    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Processa mensagens recebidas no Telegram"""
        message = update.message
        user = update.effective_user
        
        if not message or not message.text:
            return
        
        user_query = message.text.strip()
        user_name = user.full_name
        user_id = user.id
        
        logger.info(f"📨 Mensagem de {user_name} (ID: {user_id}): {user_query[:100]}")
        
        # Enviar indicador de digitação
        await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")
        
        # Gerar resposta
        try:
            # Executar em thread separada para não bloquear
            response = await asyncio.to_thread(self.clinica_bot.generate_response, user_query)
            
            # Limitar tamanho da mensagem (Telegram tem limite de 4096 caracteres)
            if len(response) > 4000:
                response = response[:4000] + "...\n\n(Resposta truncada devido ao limite do Telegram)"
            
            await message.reply_text(response, parse_mode=None)
            logger.info(f"✅ Resposta enviada para {user_name}")
            
        except Exception as e:
            logger.error(f"❌ Erro ao processar mensagem: {e}")
            await message.reply_text(
                "❌ Desculpe, ocorreu um erro ao processar sua mensagem. "
                "Por favor, tente novamente ou entre em contato pelo telefone (11) 98612-3596."
            )
    
    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Mensagem de boas-vindas"""
        user = update.effective_user
        welcome_message = (
            f"🏥 *Bem-vindo à Clínica de Fisioterapia!*\n\n"
            f"Olá {user.first_name}! Sou o assistente virtual da clínica.\n\n"
            f"*Posso ajudar você com:*\n"
            f"• 📋 Informações sobre especialidades\n"
            f"• 🏥 Convênios aceitos\n"
            f"• 🕐 Horários de funcionamento\n"
            f"• 👨‍⚕️ Profissionais disponíveis\n\n"
            f"*Exemplos de perguntas:*\n"
            f"• 'Quais especialidades vocês atendem?'\n"
            f"• 'Aceita convênio Unimed?'\n"
            f"• 'Qual o horário de funcionamento?'\n"
            f"• 'Quem trata dor no joelho?'\n\n"
            f"💡 *Agendamentos:* Para marcar consultas, entre em contato pelo telefone (11) 98612-3596\n\n"
            f"Como posso ajudá-lo hoje?"
        )
        await update.message.reply_text(welcome_message, parse_mode='Markdown')
    
    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Comando de ajuda"""
        help_text = (
            f"📚 *Como usar o atendente virtual*\n\n"
            f"*Perguntas que posso responder:*\n\n"
            f"🏥 *Convênios:*\n"
            f"• 'Quais convênios vocês aceitam?'\n"
            f"• 'Aceita Unimed?'\n\n"
            f"🩺 *Especialidades:*\n"
            f"• 'Quais especialidades vocês têm?'\n"
            f"• 'O que é fisioterapia respiratória?'\n"
            f"• 'Tratam dores na coluna?'\n\n"
            f"👨‍⚕️ *Profissionais:*\n"
            f"• 'Quem são os profissionais?'\n"
            f"• 'Emily Esteves atende quais áreas?'\n\n"
            f"🕐 *Horários:*\n"
            f"• 'Qual o horário de funcionamento?'\n"
            f"• 'Tem horário às 14h?'\n\n"
            f"📞 *Agendamentos:* (11) 98612-3596\n\n"
            f"⚡ Basta digitar sua pergunta! Estou aqui para ajudar."
        )
        await update.message.reply_text(help_text, parse_mode='Markdown')
    
    async def post_init(self, application: Application):
        """Callback após inicialização do bot"""
        self.bot_username = application.bot.username
        logger.info(f"✅ Bot inicializado: @{self.bot_username}")
    
    def run(self):
        """Inicia o bot do Telegram"""
        # Criar aplicação
        self.application = Application.builder().token(self.token).post_init(self.post_init).build()
        
        # Adicionar handlers
        self.application.add_handler(CommandHandler("start", self.start))
        self.application.add_handler(CommandHandler("help", self.help_command))
        self.application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_message))
        
        logger.info("🚀 Bot do Telegram iniciado!")
        
        print(f"\n{'='*60}")
        print(f"🏥 CLÍNICA DE FISIOTERAPIA - BOT TELEGRAM")
        print(f"{'='*60}")
        print(f"✅ Status: Rodando...")
        print(f"💬 Respondendo perguntas sobre:")
        print(f"   • Especialidades (6 disponíveis)")
        print(f"   • Convênios (11 aceitos)")
        print(f"   • Horários de funcionamento")
        print(f"   • Profissionais (4 disponíveis)")
        print(f"{'='*60}\n")
        print(f"🤖 Bot aguardando mensagens...")
        print(f"📱 Para parar: Ctrl+C\n")
        
        # Iniciar polling
        self.application.run_polling(allowed_updates=Update.ALL_TYPES)


def check_ollama():
    """Check if Ollama is available and pull model if needed"""
    try:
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


def main():
    """Função principal"""
    print("🚀 Inicializando Bot da Clínica de Fisioterapia...")
    
    # Carregar token do .env
    token = os.getenv('TELEGRAM_BOT_TOKEN')
    
    if not token:
        print("❌ TELEGRAM_BOT_TOKEN não encontrado no arquivo .env")
        print("\nCrie um arquivo .env com:")
        print("TELEGRAM_BOT_TOKEN=seu_token_aqui")
        return
    
    # Verificar Ollama
    if not check_ollama():
        print("\n❌ Ollama não está rodando!")
        print("Para iniciar o Ollama:")
        print("  ollama serve")
        print("\nEm outro terminal:")
        print("  ollama pull llama3.1")
        return
    
    # Inicializar e rodar bot
    bot = TelegramClinicaBot(token)
    bot.run()


if __name__ == "__main__":
    main()