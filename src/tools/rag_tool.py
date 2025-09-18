"""
Vertex AI RAG tool for retrieving relevant passages from configured corpus.
"""
import os
import json
import yaml
from typing import Optional, Any

import vertexai
from vertexai.preview import rag
from google.auth import default as google_auth_default
from google.oauth2 import service_account
from langchain_core.tools import tool


class AgentTool:
    """Wrapper for RAG agent functionality."""
    def __init__(self, agent: Any):
        self.agent = agent


class RetrievalAgent:
    """Simple retrieval agent that uses RAG tool."""
    def __init__(self, name: str, instruction: str, tools: list):
        self.name = name
        self.instruction = instruction
        self.tools = tools

    def run(self, query: str):
        """Run retrieval using the first tool."""
        if not self.tools:
            return "No retrieval tools available"
        retrieval_tool = self.tools[0]
        return retrieval_tool.retrieve(query)


INSTRUCTION_V1 = """
You are Q&A expert. Give concise, straightforward answers.

Process:
1. Always use RAG retrieval first
2. Provide direct, actionable responses
3. Keep it brief and clear

Response Format:
Short, direct paragraphs with a brief overview, key requirements/steps, deadlines/applicability, and cite sources.

Guidelines:
- Be direct and concise
- No unnecessary details
- Focus on what users need to do
- Include specific deadlines/contacts when relevant
- Paragraphs, not lists
"""


def _load_yaml(path: str) -> dict:
    """Load YAML configuration file."""
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _credentials_from_env_or_yaml(config: dict):
    """Load Google Cloud credentials from environment or config."""
    google_json_env = os.getenv("GOOGLE_JSON") or os.getenv("google_json")
    if google_json_env:
        try:
            info = json.loads(google_json_env)
            return service_account.Credentials.from_service_account_info(info)
        except Exception:
            pass
    google_json = config.get("google_json")
    if google_json:
        try:
            info = json.loads(google_json) if isinstance(google_json, str) else google_json
            return service_account.Credentials.from_service_account_info(info)
        except Exception:
            pass
    creds, _ = google_auth_default()
    return creds


def _init_vertex_ai_for_tool(creds, project: Optional[str], location: Optional[str] = None):
    """Initialize Vertex AI for tool usage."""
    project = project or os.getenv("GOOGLE_CLOUD_PROJECT", "emerging-tech-genai-801758")
    location = location or os.getenv("VERTEX_AI_LOCATION", "us-central1")
    vertexai.init(project=project, location=location, credentials=creds)


class RagRetrievalTool:
    """Vertex AI RAG retrieval tool."""
    def __init__(self, corpus_resource_name: str, similarity_top_k: int = 12):
        self.corpus_resource_name = corpus_resource_name
        self.similarity_top_k = similarity_top_k

    def retrieve(self, query: str):
        """Retrieve relevant passages from RAG corpus."""
        try:
            return rag.retrieval_query(
                rag_resources=[
                    rag.RagResource(
                        rag_corpus=self.corpus_resource_name
                    )
                ],
                text=query,
                rag_retrieval_config=rag.RagRetrievalConfig(
                    top_k=self.similarity_top_k
                )
            )
        except Exception as e:
            return f"RAG retrieval error: {str(e)}"


def create_rag_agent_tool(config_dir: str, project_id: Optional[str] = None, location: Optional[str] = None) -> Optional[AgentTool]:
    """
    Build a retrieval agent using Vertex AI RAG with corpus from rag_tool.yaml.

    config_dir should contain rag_tool.yaml with keys:
      - corpus_name: <RAG corpus resource name>
      - google_json: <optional, service account json object or string>
    """
    # Primary path
    rag_tool_path = os.path.join(config_dir, "rag_tool.yaml")

    cfg = _load_yaml(rag_tool_path)

    # Fallback: look relative to this file if not found
    if not cfg.get("corpus_name"):
        alt_path = os.path.join(os.path.dirname(__file__), "..", "api", "config", "rag_tool.yaml")
        alt_path = os.path.abspath(alt_path)
        if os.path.exists(alt_path):
            cfg = _load_yaml(alt_path)

    corpus_resource_name = cfg.get("corpus_name")
    if not corpus_resource_name:
        # Silent return if not configured yet
        return None

    try:
        creds = _credentials_from_env_or_yaml(cfg)
        _init_vertex_ai_for_tool(creds, project_id, location)

        retrieval_tool = RagRetrievalTool(corpus_resource_name=corpus_resource_name, similarity_top_k=12)
        agent = RetrievalAgent(
            name="knowledge_retrieval_tool",
            instruction=INSTRUCTION_V1,
            tools=[retrieval_tool]
        )
        return AgentTool(agent=agent)
    except Exception as e:
        print(f"Failed to initialize RAG tool: {e}")
        return None


def _create_rag_tool_function():
    """Create the RAG tool function for the tool registry."""
    @tool
    def rag_retrieval(query: str) -> str:
        """Retrieve relevant passages from Vertex AI RAG corpus to answer questions from knowledge base."""
        # Input validation
        if not query or not isinstance(query, str):
            return "Error: Query must be a non-empty string"

        query = query.strip()
        if not query:
            return "Error: Query cannot be empty or only whitespace"

        if len(query) > 2000:
            return "Error: Query too long (maximum 2000 characters)"

        try:
            # Get config directory
            config_dir = os.path.join(os.path.dirname(__file__), "..", "api", "config")
            config_dir = os.path.abspath(config_dir)

            # Create RAG agent tool
            rag_tool = create_rag_agent_tool(config_dir=config_dir)
            if rag_tool is None:
                return "RAG is not initialized. Ensure rag_tool.yaml has corpus_name and valid credentials."

            # Run retrieval
            results = rag_tool.agent.run(query)

            # Format results
            if not results:
                return "No relevant passages found for your query."

            # Handle different result formats
            try:
                formatted_results = []
                if hasattr(results, '__iter__') and not isinstance(results, str):
                    for i, chunk in enumerate(results):
                        # Extract text content from chunk
                        if hasattr(chunk, 'text'):
                            text = chunk.text
                        elif hasattr(chunk, 'content'):
                            text = chunk.content
                        elif hasattr(chunk, 'chunk'):
                            text = chunk.chunk
                        else:
                            text = str(chunk)

                        # Add source information if available
                        source_info = ""
                        if hasattr(chunk, 'source') and chunk.source:
                            source_info = f" (Source: {chunk.source})"
                        elif hasattr(chunk, 'metadata') and chunk.metadata:
                            source_info = f" (Metadata: {chunk.metadata})"

                        formatted_results.append(f"[{i+1}] {text}{source_info}")
                else:
                    formatted_results.append(str(results))

                if formatted_results:
                    return f"Retrieved information for '{query}':\n\n" + "\n\n".join(formatted_results)
                else:
                    return "No relevant information found."

            except Exception as format_error:
                # Fallback to simple string representation
                return f"Retrieved information: {str(results)}"

        except Exception as e:
            return f"RAG retrieval error: {str(e)}"

    return rag_retrieval


# Create the tool function
rag_retrieval = _create_rag_tool_function()