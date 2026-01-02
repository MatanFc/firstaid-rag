# FirstAidQA RAG Service

A Retrieval-Augmented Generation (RAG) system for providing accurate first aid guidance based on the FirstAidQA dataset. This service combines vector search with LLM generation to deliver reliable, context-aware first aid responses.

## Features

- **Vector-based Knowledge Retrieval**: Uses BGE embeddings and Qdrant vector database for semantic search
- **LLM Integration**: Supports Claude for generating natural language responses
- **Safety-First Approach**: Designed with medical safety guardrails and emergency service recommendations
- **CLI Interface**: Easy-to-use command-line tools for indexing and querying
- **Modular Architecture**: Clean separation of concerns for maintainability

## Architecture

```
firstaid-qa-rag/
├── src/
│   └── firstaid_rag/
│       ├── config.py          # Configuration settings
│       ├── models.py          # Data models
│       ├── services/          # Core services
│       │   ├── embedding.py   # Text embedding service
│       │   └── vector_store.py # Vector database service
│       ├── pipelines/         # Processing pipelines
│       │   ├── indexing.py    # Dataset indexing
│       │   └── rag.py         # RAG query pipeline
│       ├── llm/              # LLM integrations
│       │   └── claude.py      # Claude API wrapper
│       └── cli.py            # Command-line interface
├── requirements.txt          # Dependencies
├── main.py                   # Entry point
└── README.md                # This file
```

## Installation

### Prerequisites

- Python 3.8+
- Qdrant vector database running locally (default: localhost:6333)

### Setup

1. **Clone the repository**

   ```bash
   git clone <repository-url>
   cd firstaid-qa-rag
   ```

2. **Create a virtual environment**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Start Qdrant**
   ```bash
   docker run -p 6333:6333 qdrant/qdrant
   ```
   Or install Qdrant locally following their documentation.

## Quick Start

### 1. Index the Dataset

Index the FirstAidQA dataset from HuggingFace:

```bash
python main.py index --recreate
```

This will:

- Download the FirstAidQA dataset
- Generate embeddings using the BGE model
- Store vectors in Qdrant
- Create a searchable index of ~1000 first aid Q&A pairs

### 2. Query the System

**Basic query (retrieves context only):**

```bash
python main.py query "How to treat a minor burn?"
```

**Full RAG query (with Claude LLM):**

```bash
python main.py query "What should I do for someone choking?" --with-llm
```

**Full RAG query (with Groq LLM):**

```bash
python main.py query "What should I do for someone choking?" --with-groq
```

**Groq with specific model:**

```bash
python main.py query "CPR steps" --with-groq --groq-model llama-3.1-70b-versatile
```

**Streaming response with Groq:**

```bash
python main.py query "How to treat a sprain?" --with-groq --stream
```

**Customize number of contexts:**

```bash
python main.py query "CPR steps" --top-k 3
```

### 3. Check Collection Info

```bash
python main.py info
```

## Logging

The service includes comprehensive logging to help with debugging and monitoring:

**Log Levels:**

- `DEBUG`: Detailed information for debugging (embeddings stats, batch progress)
- `INFO`: General operational information (service status, progress updates)
- `WARNING`: Unexpected situations that don't prevent operation
- `ERROR`: Serious errors that may cause failures

**Using Log Levels:**

```bash
# Use debug logging for detailed troubleshooting
python main.py --log-level DEBUG query "test question"

# Use error logging for production
python main.py --log-level ERROR index
```

**What Gets Logged:**

- Service initialization and connection status
- Dataset loading and processing progress
- Embedding generation statistics
- Vector database operations
- Search results and score distributions
- LLM interactions
- Error details with stack traces

## Usage Examples

### Python API

```python
from src.firstaid_rag import FirstAidRAG, EmbeddingService, VectorStoreService

# Initialize services
rag = FirstAidRAG()

# Query for relevant contexts
result = rag.query("How to stop nose bleeding?")

# Access retrieved contexts
for ctx in result["contexts"]:
    print(f"Score: {ctx['score']:.3f}")
    print(f"Q: {ctx['question']}")
    print(f"A: {ctx['answer']}")

# Get formatted prompt for LLM
prompt = result["prompt"]
system_prompt = result["system_prompt"]
```

### Using with Claude

```python
from src.firstaid_rag import FirstAidRAG
from src.firstaid_rag.llm.claude import query_with_claude

rag = FirstAidRAG()
response = query_with_claude(rag, "What are the signs of a heart attack?")
print(response)
```

### Using with Groq

```python
from src.firstaid_rag import FirstAidRAG
from src.firstaid_rag.llm.groq import query_with_groq, GroqIntegration

# Simple function call
rag = FirstAidRAG()
response = query_with_groq(rag, "How to treat a burn?")
print(response)

# Using the class with streaming
groq_client = GroqIntegration(model="llama-3.1-70b-versatile")
response = groq_client.query(rag, "CPR steps", stream=True)
```

## Troubleshooting

### Common Issues

1. **Qdrant connection failed**

   - Ensure Qdrant is running on the correct host/port
   - Check firewall settings
   - Look for connection error logs

2. **Embedding model download slow**

   - The BGE model (~400MB) downloads on first run
   - Consider caching the model for production
   - Monitor progress with `--log-level DEBUG`

3. **No results found**
   - Try lowering the `SCORE_THRESHOLD` in config.py
   - Increase `TOP_K` to retrieve more contexts
   - Check if the dataset was indexed properly
   - Use debug logging to see search scores

### Debugging with Logs

**Enable detailed logging:**

```bash
python main.py --log-level DEBUG query "your question"
```

**Common log patterns to watch for:**

- `Connection failed` - Database/network issues
- `No contexts found` - Search threshold too high
- `Embedding stats` - Model performance metrics
- `Score range` - Search result quality

### Performance Tips

- Use batch processing for large datasets
- Consider GPU acceleration for embeddings
- Monitor Qdrant memory usage for large collections

## Configuration

Key settings in `src/firstaid_rag/config.py`:

- `EMBEDDING_MODEL`: BGE model for embeddings (default: "BAAI/bge-base-en-v1.5")
- `EMBEDDING_DIM`: Vector dimension (default: 768)
- `QDRANT_HOST`: Qdrant server host (default: "localhost")
- `QDRANT_PORT`: Qdrant server port (default: 6333)
- `TOP_K`: Number of contexts to retrieve (default: 5)
- `SCORE_THRESHOLD`: Minimum similarity score (default: 0.45)

### Environment Variables

Create a `.env` file in the project root:

```bash
# For Claude API
ANTHROPIC_API_KEY=your_anthropic_api_key_here

# For Groq API
GROQ_API_KEY=your_groq_api_key_here
```

### Available Groq Models

- `llama-3.1-8b-instant` (default, fast)
- `llama-3.1-70b-versatile` (more capable)
- `mixtral-8x7b-32768`
- `gemma2-9b-it`

Check Groq documentation for the latest available models.

## Safety Features

The system includes built-in safety guardrails:

- **Context-only responses**: Only uses information from the verified FirstAidQA dataset
- **Emergency service recommendations**: Automatically suggests calling emergency services for serious conditions
- **Limitation awareness**: Clearly states when information is not available
- **Medical disclaimer**: Does not attempt to diagnose or replace professional medical advice

## Development

### Running Tests

```bash
python -m pytest tests/
```

### Code Style

The project follows PEP 8 guidelines. Use:

```bash
black src/
isort src/
flake8 src/
```

### Adding New LLM Providers

1. Create a new file in `src/firstaid_rag/llm/`
2. Follow the pattern in `claude.py`
3. Export the function in `__init__.py`

Example:

```python
def query_with_new_llm(rag: FirstAidRAG, question: str) -> str:
    result = rag.query(question)
    # Your LLM integration here
    return response
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

[Specify your license here]

## Acknowledgments

- FirstAidQA dataset from HuggingFace
- BGE embedding model from BAAI
- Qdrant vector database
- Sentence Transformers library

## Disclaimer

This system provides first aid information for educational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of qualified medical professionals for medical emergencies.
