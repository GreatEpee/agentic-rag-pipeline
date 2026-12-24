# Agentic-rag-pipeline
**[Live Interactive Demo on Hugging Face](https://huggingface.co/spaces/ugabooga/agentic-rag-pipeline)**

## Overview
This repository contains the source code for an Agentic Retrieval-Augmented Generation (RAG) application. The agent is designed to answer questions based on the **Valve Employee Handbook** while maintaining the ability to query the live internet for external information. The system uses LangGraph to dynamically route user queries to the appropriate tool based on the context of the prompt.
<div align="center">
  <img width="700" alt="Agentic UI Demo" src="https://github.com/user-attachments/assets/eb7c2f30-ee59-40a7-9343-98f10152601f" />
</div>



## Architecture
The system operates on a ReAct (Reasoning and Acting) agent architecture.
* **Internal Knowledge:** Queries related to Valve policies, management, and internal structure are routed to a Pinecone vector database. This database contains chunked and embedded representations of the employee handbook.
* **External Knowledge:** Queries requiring current events, live weather, or general internet knowledge are routed to the Tavily Search API.
* **Memory:** The Streamlit frontend captures the session state and passes the complete conversation history to the LangChain message objects, enabling multi-turn contextual awareness.

## Technical Stack
* **LLM:** OpenAI GPT-OSS 20B (`openai/gpt-oss-20b`, hosted via Groq for high-speed inference)
* **Orchestration:** LangChain and LangGraph
* **Vector Database:** Pinecone
* **Embedding Model:** HuggingFace all-MiniLM-L6-v2
* **Web Search:** Tavily API
* **Frontend:** Streamlit
* **Deployment:** Docker, Hugging Face Spaces
* **Evaluation:** Ragas framework

## Installation and Local Setup

1. Clone the repository:
   ```
   git clone https://github.com/GreatEpee/agentic-rag-pipeline.git
   cd agentic-rag-pipeline
   ```

2. Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```

3. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

4. Set up environment variables. Create a .env file in the root directory and add the following keys:
   ```
   GROQ_API_KEY=your_groq_key
   PINECONE_API_KEY=your_pinecone_key
   TAVILY_API_KEY=your_tavily_key
   GOOGLE_API_KEY=your_google_key
   ```

## Deployment
This application is containerized using Docker and deployed on Hugging Face Spaces. The deployment process involves uploading the source code (app.py, agent.py, requirements.txt, and the Dockerfile) to the Hugging Face repository, which automatically triggers a cloud build. Environment variables are managed securely within the Space settings.

## Evaluation
`evaluate.py` asks the real agent 25 questions about the handbook, saves each answer with the text it retrieved, and scores them with RAGAS.

```
python evaluate.py
```

It needs all four keys from the `.env` file. If a rate limit stops it, run it again and it carries on. After changing the agent, use `python evaluate.py --fresh`.

It reports:
* **Routing:** how many of the 25 questions made the agent search the handbook, and how many it answered without searching at all.
* **Faithfulness:** whether each answer is supported by the text the agent retrieved.
* **Answer relevancy:** whether each answer addresses the question.

The judge is Gemini 3.5 Flash-Lite. Set `JUDGE_MODEL` to use another. Results are written to `eval_results.json`, and every answer to `eval_answers.jsonl`.

**About earlier scores:** previous versions of this README listed faithfulness and relevancy scores for Llama 3.1 8B and GPT-OSS 20B. Those came from sample answers written into the script, not from the agent, so they have been removed.

Tests for the evaluation logic need no keys: `python -m unittest test_eval_logic`
