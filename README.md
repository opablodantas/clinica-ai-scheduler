
# Assistente Inteligente para Atendimento em Clínica de Fisioterapia

## Visão Geral

Este projeto tem como objetivo a construção de um **assistente inteligente baseado em LLM e RAG** para automatizar grande parte do atendimento de uma clínica de fisioterapia. O assistente será capaz de:

- Responder dúvidas frequentes de pacientes e potenciais pacientes
- Informar sobre valores, funcionamento, horários e serviços
- Realizar o agendamento automático de consultas
- Integrar-se ao Google Agenda para criação e gestão de eventos
- Construir e manter um histórico básico de interações e atendimentos dos pacientes

O foco principal é **reduzir carga operacional**, **padronizar o atendimento** e **melhorar a experiência do paciente**, mantendo rastreabilidade e controle.

---

## Objetivos do Projeto

- Automatizar o atendimento inicial e recorrente
- Minimizar a necessidade de intervenção humana no agendamento
- Centralizar informações da clínica em uma base consultável (RAG)
- Garantir respostas consistentes e alinhadas às políticas da clínica
- Criar uma base evolutiva para histórico de pacientes e atendimentos

---

## Escopo Funcional

### Funcionalidades previstas

- Atendimento via linguagem natural
- Recuperação de informações institucionais via RAG
- Criação de eventos no Google Agenda
- Confirmação de horários disponíveis
- Registro de interações do paciente
- Orquestração de múltiplos agentes especializados

---

## Arquitetura Conceitual

O sistema será composto pelos seguintes blocos principais:

1. **Interface de Atendimento (Flask)**

   - Endpoint para receber mensagens
   - Exposição de API para consumo

2. **Orquestração de Agentes (CrewAI)**

   - Agente de atendimento
   - Agente de agendamento
   - Agente de recuperação de conhecimento (RAG)
   - Agente de validação de contexto e regras da clínica

3. **LLM (Gemini via API)**

   - Interpretação de intenção
   - Geração de respostas
   - Extração de entidades (datas, horários, serviços)

4. **RAG (Retrieval-Augmented Generation)**

   - Recuperação de informações a partir de dados estruturados
   - Baseado em arquivos JSON institucionais da clínica
   - Possibilidade de evolução para bases vetoriais

5. **Integrações Externas**

   - Google Agenda API para criação e gestão de eventos

---

## Base de Dados Inicial

A base de conhecimento da clínica será composta, inicialmente, por uma **pasta chamada `infos/`**, contendo múltiplos arquivos no formato **JSON**.

Esses arquivos representarão informações estruturadas, como:

- Dados institucionais da clínica
- Horários de funcionamento
- Valores e formas de pagamento
- Tipos de atendimento e especialidades
- Regras de agendamento e cancelamento
- Perguntas frequentes

Essa abordagem permite:

- Simplicidade na manutenção
- Versionamento via Git
- Fácil ingestão pelo pipeline de RAG
- Evolução futura para banco de dados ou base vetorial

---

## Estrutura Inicial do Projeto

```text
.
├── app/
│   ├── main.py
│   ├── routes.py
│   ├── config.py
│   └── services/
│       ├── gemini_service.py
│       ├── calendar_service.py
│       └── rag_service.py
│
├── agents/
│   ├── atendimento_agent.py
│   ├── agendamento_agent.py
│   └── supervisor_agent.py
│
├── infos/
│   ├── clinica.json
│   ├── horarios.json
│   ├── valores.json
│   ├── servicos.json
│   └── faq.json
│
├── data/
│   └── knowledge_base/
│
├── requirements.txt
├── .env.example
└── README.md
```

---

## Fluxo Básico de Funcionamento

1. Usuário envia uma mensagem
2. O agente supervisor identifica a intenção
3. O agente de RAG consulta os arquivos JSON na pasta `infos/`
4. O LLM gera a resposta adequada com base no contexto recuperado
5. Caso seja um agendamento:

   - Horários são validados
   - Evento é criado no Google Agenda
   - Confirmação é retornada ao usuário
6. A interação é registrada para histórico

---

## Segurança e Privacidade

- Dados sensíveis devem ser minimizados
- Histórico de pacientes será armazenado de forma estruturada e controlada
- **O sistema não substitui atendimento profissional**
- Nenhuma informação clínica sensível será gerada ou inferida pelo LLM

---

## Estado Atual do Projeto

- Fase inicial
- Arquitetura sendo definida
- Integrações ainda em desenvolvimento
- Base de dados inicial em JSON
- Sem uso em produção no momento

---

## Próximos Passos

- Definir o schema dos arquivos JSON em `infos/`
- Implementar o carregamento e validação dos dados
- Criar os agentes do CrewAI
- Implementar o pipeline de RAG
- Integrar com Google Agenda
- Criar logs e histórico de interações
- Documentar fluxos e regras da clínica

---

## Considerações Iniciais

Este projeto busca um equilíbrio entre automação, segurança e utilidade real para clínicas de fisioterapia. O assistente não tem como objetivo substituir profissionais de saúde, mas sim **otimizar processos administrativos e informativos**, permitindo que a equipe foque no atendimento clínico de qualidade.

