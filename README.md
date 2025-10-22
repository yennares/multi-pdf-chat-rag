# MultiPDF Chat

A conversational AI application that enables intelligent conversations with multiple PDF documents using Retrieval-Augmented Generation (RAG). Upload PDFs and ask natural language questions to get AI-powered answers based on document content.

## Features

- **Multi-PDF Processing**: Upload and chat with multiple PDF documents simultaneously
- **Conversational AI**: Ask natural language questions with context-aware responses
- **Chat History**: Maintains conversation context for follow-up questions
- **Modern UI**: Clean Streamlit interface with real-time processing feedback
- **Session Management**: Conversation state preserved throughout your session

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit |
| LLM | OpenAI GPT-4o-mini |
| Embeddings | OpenAI Embeddings |
| Vector Database | FAISS |
| PDF Processing | PyPDF2 |
| Framework | LangChain (LCEL) |

## How It Works

The application uses RAG (Retrieval-Augmented Generation) architecture:

1. **Document Ingestion**: PDFs → Text Extraction → Chunking → Embeddings → FAISS Vector Store
2. **Query Processing**: User Question → Similarity Search → Context Retrieval → GPT-4o-mini Response

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yennares/multi-pdf-chat-rag.git
   cd multi-pdf-chat-rag
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv

   # Windows
   .\venv\Scripts\activate

   # Mac/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure API key**

   Copy `.env.example` to `.env` and add your OpenAI API key:
   ```bash
   cp .env.example .env
   # Then edit .env and replace 'your-api-key-here' with your actual OpenAI API key
   ```

## Usage

1. **Run the application**
   ```bash
   streamlit run app.py
   ```

2. **Upload PDFs**
   - Click "Browse files" in the sidebar
   - Select one or more PDF files
   - Click "Process" button

3. **Ask questions**
   - Wait for the success confirmation
   - Type your question in the chat input at the bottom
   - Get AI-powered answers based on your documents

4. **Continue conversation**
   - Ask follow-up questions with maintained context
   - Upload new documents anytime (resets chat history)

## Configuration

### Model Settings
Edit `app.py:66` to change the LLM:
```python
llm = ChatOpenAI(model="gpt-4o-mini")  # Options: gpt-4o, gpt-3.5-turbo, etc.
```

### Text Chunking
Adjust chunk parameters in `app.py:48-52`:
```python
text_splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=1000,      # Characters per chunk
    chunk_overlap=200,    # Overlap for context preservation
    length_function=len
)
```

## Project Structure

```
MultiPDFChat/
├── app.py              # Main application
├── requirements.txt    # Python dependencies
├── .env.example        # Example environment variables
├── .env               # Your API keys (create from .env.example)
├── .gitignore         # Git ignore rules
└── venv/              # Virtual environment (excluded from git)
```

## Key Functions

- `get_pdf_text(pdf_docs)` - Extracts text from uploaded PDFs
- `get_text_chunks(text)` - Splits text into 1000-char chunks with 200-char overlap
- `get_vectorstore(text_chunks)` - Creates FAISS vector embeddings
- `get_conversation_chain(vectorstore)` - Sets up LCEL conversation chain
- `handle_userinput(user_question)` - Processes queries and manages chat history
- `main()` - Streamlit app entry point

## Troubleshooting

**ModuleNotFoundError**
```bash
# Recreate virtual environment
rmdir /s venv  # Windows
rm -rf venv    # Mac/Linux
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

**OpenAI API Error**
- Verify `.env` file exists with valid `OPENAI_API_KEY`

**Chat Not Working**
- Ensure PDFs are processed before asking questions

**Slow Processing**
- Reduce PDF file sizes
- Decrease `chunk_size` in `app.py:50`
- Process fewer PDFs simultaneously

## Performance

- **Processing Time**: 5-10 seconds per PDF (varies by size)
- **Query Response**: 2-4 seconds
- **Cost**: ~$0.01-$0.10 per session (OpenAI API usage)

## Limitations

- No persistence (chat history lost on refresh)
- No citation of source pages
- No document management (can't remove individual PDFs)
- In-memory vector storage only
- Single session per browser instance

## Future Enhancements

- Document management with individual removal
- Citation showing source PDF/page
- Export chat history
- Multi-session support with persistence
- Streaming responses
- Document preview within app

## Requirements

- Python 3.8+
- OpenAI API key
- Internet connection (for API calls)

## License

[MIT License](https://opensource.org/licenses/MIT)

## Contributing

This project is for educational purposes. Feel free to fork and enhance based on your requirements.

---

**Built with**: LangChain Expression Language (LCEL), Streamlit, and OpenAI GPT-4o-mini