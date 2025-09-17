# Azure OpenAI Testing Guide

This guide provides step-by-step instructions for testing the Azure OpenAI integration in the Single Agent Builder system on a new machine.

## 🚀 Quick Start

### Prerequisites
- Azure subscription with Azure OpenAI Service access
- Azure OpenAI resource deployed
- Model deployment (GPT-4, GPT-3.5-turbo, etc.) created in Azure OpenAI Studio
- Python 3.8+ installed on your machine

### 1-Minute Test Setup
```bash
# Clone the repository
git clone https://github.com/lol3233/single-agent-builder-langgraph.git
cd single-agent-builder-langgraph

# Install dependencies
pip install -r requirements.txt

# Copy environment template
cp env.example .env

# Edit .env with your Azure OpenAI credentials (see detailed setup below)
```

## 📋 Detailed Setup Instructions

### Step 1: Azure OpenAI Resource Setup

#### 1.1 Create Azure OpenAI Resource
1. Go to [Azure Portal](https://portal.azure.com/)
2. Create a new **Azure OpenAI** resource
3. Choose your subscription, resource group, and region
4. Wait for deployment to complete

#### 1.2 Deploy a Model
1. Open your Azure OpenAI resource
2. Go to **Azure OpenAI Studio**
3. Navigate to **Deployments** → **Create new deployment**
4. Choose a model (e.g., `gpt-4`, `gpt-35-turbo`)
5. Give it a deployment name (e.g., `gpt-4-deployment`)
6. Deploy the model

#### 1.3 Get Your Credentials
From your Azure OpenAI resource:
- **API Key**: Go to "Keys and Endpoint" → Copy "Key 1"
- **Endpoint**: Copy the "Endpoint" URL
- **Deployment Name**: Note the name you used in step 1.2
- **API Version**: Use `2024-02-01` (latest stable)

### Step 2: Machine Setup

#### 2.1 Clone Repository
```bash
git clone https://github.com/lol3233/single-agent-builder-langgraph.git
cd single-agent-builder-langgraph
```

#### 2.2 Install Dependencies
```bash
# Install all required packages
pip install -r requirements.txt

# Verify critical packages are installed
python -c "import langchain_openai, langchain_core, langgraph; print('✅ Core packages installed')"
```

#### 2.3 Environment Configuration
```bash
# Copy the environment template
cp env.example .env
```

Edit the `.env` file with your Azure OpenAI credentials:
```bash
# Azure OpenAI Configuration
AZURE_OPENAI_API_KEY=your-actual-api-key-here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-02-01

# Optional: Add Serper API key for web search functionality
SERPER_API_KEY=your-serper-api-key-here
```

#### 2.4 Configure Test Agent
Create a test configuration file:
```bash
cp configs/examples/azure_openai_agent.yml configs/test_azure_agent.yml
```

Edit `configs/test_azure_agent.yml` to match your deployment:
```yaml
# LLM Configuration for Azure OpenAI
llm:
  provider: "azure_openai"
  model: "gpt-4-deployment"  # Replace with your actual deployment name
  temperature: 0.7
  max_tokens: 2000
  api_key_env: "AZURE_OPENAI_API_KEY"
  azure_endpoint: "https://your-resource.openai.azure.com/"  # Replace with your endpoint
  azure_api_version: "2024-02-01"
  azure_deployment_name: "gpt-4-deployment"  # Replace with your deployment name
```

## 🧪 Testing Procedures

### Test 1: Basic Configuration Validation

Create `test_azure_basic.py`:
```python
#!/usr/bin/env python3
"""
Basic Azure OpenAI configuration test
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.'))

from src.core.configurable_agent import ConfigurableAgent

def test_configuration():
    """Test if Azure OpenAI configuration loads correctly"""
    print("🔧 Testing Azure OpenAI Configuration...")

    try:
        agent = ConfigurableAgent("configs/test_azure_agent.yml")
        print("✅ Agent configuration loaded successfully")
        print(f"   Agent Name: {agent.config.agent.name}")
        print(f"   Provider: {agent.config.llm.provider}")
        print(f"   Model: {agent.config.llm.model}")
        print(f"   Endpoint: {agent.config.llm.azure_endpoint}")
        print(f"   API Version: {agent.config.llm.azure_api_version}")
        return agent
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return None

if __name__ == "__main__":
    agent = test_configuration()
    if agent:
        print("\n🎉 Configuration test passed!")
    else:
        print("\n💥 Configuration test failed!")
        sys.exit(1)
```

Run the test:
```bash
python test_azure_basic.py
```

### Test 2: Simple Query Test

Add this to `test_azure_basic.py` or create `test_azure_simple.py`:
```python
def test_simple_query(agent):
    """Test a simple query to Azure OpenAI"""
    print("\n💬 Testing Simple Query...")

    try:
        query = "Hello! Can you tell me what Azure OpenAI is in one sentence?"
        print(f"Query: {query}")

        response = agent.run(query)

        print("✅ Query successful!")
        print(f"Response: {response['response']}")
        print(f"Response time: {response['response_time']:.2f}s")
        print(f"Messages exchanged: {len(response['messages'])}")

        return True
    except Exception as e:
        print(f"❌ Query failed: {e}")
        return False

# Add to main section
if __name__ == "__main__":
    agent = test_configuration()
    if agent:
        if test_simple_query(agent):
            print("\n🎉 Simple query test passed!")
        else:
            print("\n💥 Simple query test failed!")
```

### Test 3: Complex Query with Reasoning

Create `test_azure_advanced.py`:
```python
#!/usr/bin/env python3
"""
Advanced Azure OpenAI testing with complex queries
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.'))

from src.core.configurable_agent import ConfigurableAgent

def test_complex_reasoning():
    """Test complex reasoning capabilities"""
    print("🧠 Testing Complex Reasoning...")

    agent = ConfigurableAgent("configs/test_azure_agent.yml")

    query = """
    I'm planning a small web application that will help students track their study habits.
    Can you suggest a simple architecture using Python and provide a basic implementation
    structure with 3-4 main components?
    """

    try:
        response = agent.run(query)
        print("✅ Complex reasoning test successful!")
        print(f"Response length: {len(response['response'])} characters")
        print(f"Response time: {response['response_time']:.2f}s")
        print("\n--- Response Preview ---")
        print(response['response'][:500] + "..." if len(response['response']) > 500 else response['response'])
        return True
    except Exception as e:
        print(f"❌ Complex reasoning test failed: {e}")
        return False

def test_memory_functionality():
    """Test conversation memory"""
    print("\n🧠 Testing Memory Functionality...")

    agent = ConfigurableAgent("configs/test_azure_agent.yml")

    try:
        # First interaction - set context
        response1 = agent.run("My name is Sarah and I'm a data scientist working on machine learning projects.")
        print("✅ First interaction completed")

        # Second interaction - test memory
        response2 = agent.run("What do you remember about my profession?")
        print("✅ Memory test completed")

        if "data scientist" in response2['response'].lower() or "machine learning" in response2['response'].lower():
            print("✅ Memory functionality working correctly!")
            print(f"Memory response: {response2['response']}")
            return True
        else:
            print("⚠️ Memory might not be working as expected")
            print(f"Memory response: {response2['response']}")
            return False

    except Exception as e:
        print(f"❌ Memory test failed: {e}")
        return False

if __name__ == "__main__":
    success = True

    if not test_complex_reasoning():
        success = False

    if not test_memory_functionality():
        success = False

    if success:
        print("\n🎉 All advanced tests passed!")
    else:
        print("\n💥 Some advanced tests failed!")
```

### Test 4: Tools Integration Test

Create `test_azure_tools.py`:
```python
#!/usr/bin/env python3
"""
Test Azure OpenAI with tools integration
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.'))

from src.core.configurable_agent import ConfigurableAgent

def test_calculator_tool():
    """Test calculator tool integration"""
    print("🔢 Testing Calculator Tool...")

    agent = ConfigurableAgent("configs/test_azure_agent.yml")

    query = "What is 15% of 2847 plus 124?"

    try:
        response = agent.run(query)
        print("✅ Calculator tool test successful!")
        print(f"Query: {query}")
        print(f"Response: {response['response']}")
        print(f"Tool results: {response.get('tool_results', {})}")
        return True
    except Exception as e:
        print(f"❌ Calculator tool test failed: {e}")
        return False

def test_web_search_tool():
    """Test web search tool (requires Serper API key)"""
    print("\n🔍 Testing Web Search Tool...")

    if not os.getenv('SERPER_API_KEY'):
        print("⚠️ Skipping web search test - SERPER_API_KEY not found in environment")
        return True

    agent = ConfigurableAgent("configs/test_azure_agent.yml")

    query = "What are the latest developments in AI in 2024?"

    try:
        response = agent.run(query)
        print("✅ Web search tool test successful!")
        print(f"Response length: {len(response['response'])}")
        print(f"Tool calls made: {len(response.get('tool_results', {}))}")
        return True
    except Exception as e:
        print(f"❌ Web search tool test failed: {e}")
        return False

if __name__ == "__main__":
    success = True

    if not test_calculator_tool():
        success = False

    if not test_web_search_tool():
        success = False

    if success:
        print("\n🎉 All tool tests passed!")
    else:
        print("\n💥 Some tool tests failed!")
```

### Test 5: API Server Test

Start the API server:
```bash
# Terminal 1: Start the API server
python run_api.py
```

Test the API in another terminal:
```bash
# Terminal 2: Test API endpoints

# Test 1: Health check
curl http://localhost:8000/health

# Test 2: Create agent via API
curl -X POST "http://localhost:8000/api/v1/agents" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Azure Test Agent API",
    "description": "Test agent via API",
    "llm": {
      "provider": "azure_openai",
      "model": "gpt-4-deployment",
      "api_key_env": "AZURE_OPENAI_API_KEY",
      "azure_endpoint": "https://your-resource.openai.azure.com/",
      "azure_api_version": "2024-02-01"
    },
    "prompts": {
      "system_prompt": {
        "template": "You are a helpful AI assistant.",
        "variables": []
      },
      "user_prompt": {
        "template": "{user_input}",
        "variables": ["user_input"]
      }
    }
  }'

# Test 3: Run agent query
curl -X POST "http://localhost:8000/api/v1/agents/{agent_id}/run" \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello from API!"}'
```

## 🔧 Troubleshooting

### Common Issues and Solutions

#### Issue 1: Authentication Errors
**Symptoms:**
- `API key not found in environment variable`
- `401 Unauthorized`
- `Invalid API key`

**Solutions:**
1. Verify `.env` file exists and contains correct API key
2. Check API key format (should start with your Azure key pattern)
3. Ensure Azure OpenAI resource is active and accessible
4. Verify you have proper permissions on the Azure resource

#### Issue 2: Model/Deployment Not Found
**Symptoms:**
- `Deployment not found`
- `404 Not Found`
- `Model is not available`

**Solutions:**
1. Verify deployment name in configuration matches Azure OpenAI Studio exactly
2. Check that model deployment is active and not stopped
3. Ensure the model is fully deployed (not in "Creating" state)
4. Verify region consistency between resource and model availability

#### Issue 3: Endpoint Configuration Issues
**Symptoms:**
- Connection timeouts
- `Invalid endpoint`
- DNS resolution errors

**Solutions:**
1. Ensure endpoint URL format: `https://your-resource.openai.azure.com/`
2. Check for trailing slash in endpoint URL
3. Verify resource name in endpoint matches your Azure resource exactly
4. Test endpoint connectivity: `curl https://your-endpoint/openai/deployments?api-version=2024-02-01`

#### Issue 4: Dependencies and Import Errors
**Symptoms:**
- `ModuleNotFoundError`
- Import errors for `langchain_openai` or related packages

**Solutions:**
1. Reinstall requirements: `pip install -r requirements.txt --force-reinstall`
2. Check Python version compatibility (3.8+)
3. Create a fresh virtual environment:
   ```bash
   python -m venv azure_test_env
   source azure_test_env/bin/activate  # Linux/Mac
   # or
   azure_test_env\Scripts\activate  # Windows
   pip install -r requirements.txt
   ```

#### Issue 5: Rate Limiting
**Symptoms:**
- `Rate limit exceeded`
- `429 Too Many Requests`

**Solutions:**
1. Check your Azure OpenAI quota and usage
2. Implement retry logic with exponential backoff
3. Reduce request frequency in tests
4. Upgrade your Azure OpenAI pricing tier if needed

## ✅ Verification Checklist

Use this checklist to ensure everything is working correctly:

### Environment Setup
- [ ] Repository cloned successfully
- [ ] Python 3.8+ installed and accessible
- [ ] Dependencies installed without errors (`pip install -r requirements.txt`)
- [ ] `.env` file created with Azure OpenAI credentials
- [ ] Test configuration file created and customized

### Azure OpenAI Setup
- [ ] Azure OpenAI resource created and active
- [ ] Model deployed successfully in Azure OpenAI Studio
- [ ] API key obtained and added to `.env`
- [ ] Endpoint URL correct and accessible
- [ ] Deployment name matches configuration exactly

### Basic Functionality
- [ ] Agent configuration loads without errors
- [ ] Simple query returns valid response
- [ ] Response time is reasonable (< 30 seconds)
- [ ] No authentication errors in logs

### Advanced Features
- [ ] Memory functionality working (remembers context)
- [ ] Calculator tool integration working
- [ ] Web search tool working (if Serper API key provided)
- [ ] Complex reasoning queries handled properly

### API Integration
- [ ] API server starts without errors
- [ ] Health endpoint responds correctly
- [ ] Agent creation via API works
- [ ] Query execution via API works

## 🚀 Advanced Testing Scenarios

### Performance Testing
Create `test_azure_performance.py`:
```python
import time
from src.core.configurable_agent import ConfigurableAgent

def performance_test():
    """Test response times and performance"""
    agent = ConfigurableAgent("configs/test_azure_agent.yml")

    queries = [
        "What is AI?",
        "Explain quantum computing in simple terms.",
        "Write a short Python function to calculate fibonacci numbers.",
        "What are the benefits of cloud computing?"
    ]

    total_time = 0
    for i, query in enumerate(queries, 1):
        start = time.time()
        response = agent.run(query)
        end = time.time()

        duration = end - start
        total_time += duration

        print(f"Query {i}: {duration:.2f}s")

    avg_time = total_time / len(queries)
    print(f"\nAverage response time: {avg_time:.2f}s")
    print(f"Total test time: {total_time:.2f}s")

if __name__ == "__main__":
    performance_test()
```

### Temperature Testing
Test different creativity levels:
```python
def test_temperature_variations():
    """Test different temperature settings"""
    temperatures = [0.1, 0.5, 0.9]
    query = "Write a creative story about a robot learning to paint."

    for temp in temperatures:
        # Modify config for different temperatures
        print(f"\n--- Temperature: {temp} ---")
        # Implementation depends on your config modification approach
```

### Error Handling Testing
```python
def test_error_scenarios():
    """Test various error scenarios"""
    # Test with invalid deployment name
    # Test with expired keys
    # Test with network issues
    # Test with malformed queries
    pass
```

## 📞 Support

If you encounter issues not covered in this guide:

1. **Check the main README.md** for general setup instructions
2. **Review Azure OpenAI documentation** at [Microsoft Learn](https://learn.microsoft.com/en-us/azure/cognitive-services/openai/)
3. **Check the project's GitHub issues** for similar problems
4. **Create a new issue** with detailed error messages and environment information

## 🔗 Useful Links

- [Azure OpenAI Service Documentation](https://learn.microsoft.com/en-us/azure/cognitive-services/openai/)
- [Azure OpenAI Studio](https://oai.azure.com/)
- [Azure Portal](https://portal.azure.com/)
- [LangChain Azure OpenAI Documentation](https://python.langchain.com/docs/integrations/chat/azure_chat_openai)
- [Project Repository](https://github.com/lol3233/single-agent-builder-langgraph)

---

**Happy Testing! 🎉**

If everything works correctly, you should have a fully functional Azure OpenAI integration ready for production use.