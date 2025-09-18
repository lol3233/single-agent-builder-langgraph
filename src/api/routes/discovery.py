"""
Discovery API endpoints for listing available tools, providers, models, and configuration options.
Helps users understand what's available and how to configure their agents.
"""
from typing import Dict, List, Any
from fastapi import APIRouter, HTTPException
from src.api.models.responses import DiscoveryResponse

router = APIRouter(prefix="/api/discovery", tags=["Discovery"])


@router.get("/providers", response_model=DiscoveryResponse)
async def get_providers():
    """Get list of available LLM providers with configuration examples."""

    providers = {
        "openai": {
            "name": "OpenAI",
            "description": "OpenAI GPT models",
            "models": ["gpt-4", "gpt-4-turbo", "gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"],
            "required_env": ["OPENAI_API_KEY"],
            "optional_env": [],
            "example_config": {
                "provider": "openai",
                "model": "gpt-4o",
                "temperature": 0.7,
                "max_tokens": 2000
            }
        },
        "anthropic": {
            "name": "Anthropic",
            "description": "Claude models by Anthropic",
            "models": ["claude-3-5-sonnet-20241022", "claude-3-5-haiku-20241022", "claude-3-opus-20240229"],
            "required_env": ["ANTHROPIC_API_KEY"],
            "optional_env": [],
            "example_config": {
                "provider": "anthropic",
                "model": "claude-3-5-sonnet-20241022",
                "temperature": 0.7,
                "max_tokens": 4000
            }
        },
        "google": {
            "name": "Google",
            "description": "Google Gemini models (Vertex AI and GenAI)",
            "models": ["gemini-1.5-pro", "gemini-1.5-flash", "gemini-pro"],
            "required_env": ["GOOGLE_API_KEY"],
            "optional_env": ["GOOGLE_APPLICATION_CREDENTIALS"],
            "example_config": {
                "provider": "google",
                "model": "gemini-1.5-pro",
                "temperature": 0.7,
                "max_tokens": 2000,
                "project": "your-gcp-project-id",
                "location": "us-central1"
            }
        },
        "groq": {
            "name": "Groq",
            "description": "Fast inference for Llama and other models",
            "models": ["llama-3.1-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"],
            "required_env": ["GROQ_API_KEY"],
            "optional_env": [],
            "example_config": {
                "provider": "groq",
                "model": "llama-3.1-70b-versatile",
                "temperature": 0.7,
                "max_tokens": 2000
            }
        },
        "azure_openai": {
            "name": "Azure OpenAI",
            "description": "OpenAI models hosted on Microsoft Azure",
            "models": ["gpt-4", "gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"],
            "required_env": ["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"],
            "optional_env": ["AZURE_OPENAI_API_VERSION"],
            "example_config": {
                "provider": "azure_openai",
                "model": "gpt-4o",
                "temperature": 0.7,
                "max_tokens": 2000,
                "azure_endpoint": "https://your-resource.openai.azure.com/",
                "azure_api_version": "2024-08-01-preview",
                "azure_deployment_name": "gpt-4o"
            }
        },
        "bedrock": {
            "name": "AWS Bedrock",
            "description": "AWS Bedrock foundation models",
            "models": [
                "anthropic.claude-3-5-sonnet-20241022-v2:0",
                "anthropic.claude-3-haiku-20240307-v1:0",
                "amazon.titan-text-express-v1",
                "meta.llama2-70b-chat-v1"
            ],
            "required_env": ["AWS_DEFAULT_REGION"],
            "optional_env": ["AWS_BEDROCK_BEARER_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"],
            "example_config": {
                "provider": "bedrock",
                "model": "anthropic.claude-3-5-sonnet-20241022-v2:0",
                "temperature": 0.7,
                "max_tokens": 4000,
                "aws_region": "us-east-1"
            }
        }
    }

    return DiscoveryResponse(
        status="success",
        message="Available LLM providers retrieved successfully",
        data=providers
    )


@router.get("/tools", response_model=DiscoveryResponse)
async def get_tools():
    """Get list of available tools with configuration examples."""

    tools = {
        "built_in": {
            "web_search": {
                "name": "Web Search",
                "description": "Search the internet using Serper API",
                "required_env": ["SERPER_API_KEY"],
                "example_usage": "web_search",
                "parameters": {
                    "query": "string - search query",
                    "num_results": "integer - number of results (default: 5)"
                }
            },
            "calculator": {
                "name": "Calculator",
                "description": "Perform mathematical calculations",
                "required_env": [],
                "example_usage": "calculator",
                "parameters": {
                    "expression": "string - mathematical expression to evaluate"
                }
            },
            "file_reader": {
                "name": "File Reader",
                "description": "Read contents of files",
                "required_env": [],
                "example_usage": "file_reader",
                "parameters": {
                    "file_path": "string - path to file to read"
                }
            },
            "file_writer": {
                "name": "File Writer",
                "description": "Write content to files",
                "required_env": [],
                "example_usage": "file_writer",
                "parameters": {
                    "file_path": "string - path to file to write",
                    "content": "string - content to write"
                }
            },
            "code_executor": {
                "name": "Code Executor",
                "description": "Execute Python code safely",
                "required_env": [],
                "example_usage": "code_executor",
                "parameters": {
                    "code": "string - Python code to execute"
                }
            },
            "rag_retrieval": {
                "name": "RAG Retrieval",
                "description": "Retrieve relevant passages from Vertex AI RAG corpus to answer questions from knowledge base",
                "required_env": ["GOOGLE_CLOUD_PROJECT"],
                "optional_env": ["GOOGLE_JSON", "VERTEX_AI_LOCATION"],
                "example_usage": "rag_retrieval",
                "parameters": {
                    "query": "string - search query to find relevant documents"
                },
                "setup_required": {
                    "config_file": "src/api/config/rag_tool.yaml",
                    "corpus_setup": "Use /api/rag/initialize and /api/rag/corpora endpoints",
                    "credentials": "Google Cloud service account JSON in config file or GOOGLE_JSON env"
                }
            }
        },
        "custom_tools": {
            "description": "You can define custom tools by providing a tool configuration",
            "example_config": {
                "name": "custom_api_call",
                "description": "Make API calls to external services",
                "parameters": {
                    "url": {
                        "type": "string",
                        "description": "API endpoint URL"
                    },
                    "method": {
                        "type": "string",
                        "description": "HTTP method (GET, POST, etc.)",
                        "enum": ["GET", "POST", "PUT", "DELETE"]
                    },
                    "headers": {
                        "type": "object",
                        "description": "HTTP headers"
                    }
                }
            }
        }
    }

    return DiscoveryResponse(
        status="success",
        message="Available tools retrieved successfully",
        data=tools
    )


@router.get("/memory-types", response_model=DiscoveryResponse)
async def get_memory_types():
    """Get list of available memory types with configuration examples."""

    memory_types = {
        "semantic": {
            "name": "Semantic Memory",
            "description": "Stores and retrieves semantically similar information",
            "example_config": {
                "type": "semantic",
                "enabled": True,
                "parameters": {
                    "max_memory_size": 5000,
                    "similarity_threshold": 0.7,
                    "embedding_model": "text-embedding-ada-002"
                }
            }
        },
        "episodic": {
            "name": "Episodic Memory",
            "description": "Stores conversation episodes and context",
            "example_config": {
                "type": "episodic",
                "enabled": True,
                "parameters": {
                    "max_episodes": 100,
                    "episode_length": 10,
                    "retention_policy": "fifo"
                }
            }
        },
        "procedural": {
            "name": "Procedural Memory",
            "description": "Stores learned procedures and workflows",
            "example_config": {
                "type": "procedural",
                "enabled": True,
                "parameters": {
                    "max_procedures": 50,
                    "procedure_timeout": 3600
                }
            }
        }
    }

    return DiscoveryResponse(
        status="success",
        message="Available memory types retrieved successfully",
        data=memory_types
    )


@router.get("/evaluators", response_model=DiscoveryResponse)
async def get_evaluators():
    """Get list of available evaluators with configuration examples."""

    evaluators = {
        "llm_as_judge": {
            "name": "LLM as Judge",
            "description": "Use an LLM to evaluate agent responses",
            "example_config": {
                "name": "response_quality",
                "type": "llm_as_judge",
                "parameters": {
                    "judge_model": "gpt-4",
                    "criteria": ["accuracy", "helpfulness", "clarity"],
                    "scale": "1-10"
                }
            }
        },
        "heuristic": {
            "name": "Heuristic Evaluator",
            "description": "Rule-based evaluation using predefined heuristics",
            "example_config": {
                "name": "response_length",
                "type": "heuristic",
                "parameters": {
                    "min_length": 50,
                    "max_length": 2000,
                    "check_completeness": True
                }
            }
        }
    }

    return DiscoveryResponse(
        status="success",
        message="Available evaluators retrieved successfully",
        data=evaluators
    )


@router.get("/template", response_model=DiscoveryResponse)
async def get_agent_template():
    """Get a complete agent configuration template with default values."""

    template = {
        "name": "My Agent",
        "description": "A helpful AI agent",
        "version": "1.0.0",
        "llm": {
            "provider": "openai",
            "model": "gpt-4o",
            "temperature": 0.7,
            "max_tokens": 2000
        },
        "prompts": {
            "system_prompt": "You are a helpful AI assistant. Be concise and accurate in your responses.",
            "variables": {}
        },
        "tools": ["web_search", "calculator"],
        "memory": [],
        "evaluation": {
            "enabled": False,
            "evaluators": [],
            "metrics": ["correctness", "helpfulness", "response_time"],
            "auto_evaluate": False
        },
        "react": {
            "max_iterations": 10,
            "recursion_limit": 25
        },
        "debug_mode": False,
        "tags": ["general", "assistant"]
    }

    return DiscoveryResponse(
        status="success",
        message="Agent configuration template retrieved successfully",
        data=template
    )


@router.get("/examples", response_model=DiscoveryResponse)
async def get_configuration_examples():
    """Get complete configuration examples for different use cases."""

    examples = {
        "research_agent": {
            "name": "Research Assistant",
            "description": "AI agent specialized in research and analysis",
            "use_case": "Research, fact-checking, and information gathering",
            "config": {
                "name": "Research Assistant",
                "description": "AI agent specialized in research and analysis",
                "version": "1.0.0",
                "llm": {
                    "provider": "openai",
                    "model": "gpt-4o",
                    "temperature": 0.3,
                    "max_tokens": 3000
                },
                "prompts": {
                    "system_prompt": "You are a research assistant. Provide accurate, well-sourced information. Always cite your sources and be thorough in your analysis.",
                    "variables": {}
                },
                "tools": ["web_search", "calculator", "file_reader"],
                "memory": [
                    {
                        "type": "semantic",
                        "enabled": True,
                        "parameters": {
                            "max_memory_size": 10000
                        }
                    }
                ],
                "evaluation": {
                    "enabled": True,
                    "evaluators": [
                        {
                            "name": "accuracy_check",
                            "type": "llm_as_judge",
                            "parameters": {
                                "criteria": ["accuracy", "completeness", "source_quality"]
                            }
                        }
                    ],
                    "auto_evaluate": True
                },
                "react": {
                    "max_iterations": 15,
                    "recursion_limit": 30
                },
                "tags": ["research", "analysis", "fact-checking"]
            }
        },
        "coding_assistant": {
            "name": "Coding Assistant",
            "description": "AI agent specialized in software development",
            "use_case": "Code generation, debugging, and technical guidance",
            "config": {
                "name": "Coding Assistant",
                "description": "AI agent specialized in software development",
                "version": "1.0.0",
                "llm": {
                    "provider": "anthropic",
                    "model": "claude-3-5-sonnet-20241022",
                    "temperature": 0.1,
                    "max_tokens": 4000
                },
                "prompts": {
                    "system_prompt": "You are a coding assistant. Write clean, efficient, and well-documented code. Explain your reasoning and provide best practices.",
                    "variables": {}
                },
                "tools": ["code_executor", "file_reader", "file_writer"],
                "memory": [
                    {
                        "type": "procedural",
                        "enabled": True,
                        "parameters": {
                            "max_procedures": 100
                        }
                    }
                ],
                "evaluation": {
                    "enabled": True,
                    "evaluators": [
                        {
                            "name": "code_quality",
                            "type": "heuristic",
                            "parameters": {
                                "check_syntax": True,
                                "check_best_practices": True
                            }
                        }
                    ]
                },
                "react": {
                    "max_iterations": 12,
                    "recursion_limit": 25
                },
                "tags": ["coding", "development", "technical"]
            }
        },
        "creative_agent": {
            "name": "Creative Writing Assistant",
            "description": "AI agent for creative writing and content generation",
            "use_case": "Creative writing, storytelling, and content creation",
            "config": {
                "name": "Creative Writing Assistant",
                "description": "AI agent for creative writing and content generation",
                "version": "1.0.0",
                "llm": {
                    "provider": "openai",
                    "model": "gpt-4o",
                    "temperature": 0.9,
                    "max_tokens": 2000
                },
                "prompts": {
                    "system_prompt": "You are a creative writing assistant. Help with storytelling, character development, and creative content. Be imaginative and engaging.",
                    "variables": {
                        "genre": "fantasy",
                        "tone": "adventurous"
                    }
                },
                "tools": ["file_writer"],
                "memory": [
                    {
                        "type": "episodic",
                        "enabled": True,
                        "parameters": {
                            "max_episodes": 50
                        }
                    }
                ],
                "evaluation": {
                    "enabled": False
                },
                "react": {
                    "max_iterations": 8,
                    "recursion_limit": 20
                },
                "tags": ["creative", "writing", "content"]
            }
        }
    }

    return DiscoveryResponse(
        status="success",
        message="Configuration examples retrieved successfully",
        data=examples
    )