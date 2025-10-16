# Contextual MindForge Assistant

A sophisticated AI-powered personal assistant that helps you organize and manage your thoughts, notes, and tasks through intelligent categorization and contextual insights.

## 🚀 Features

- **Intelligent Note Processing**: Transform free-form text into structured cards
- **Smart Categorization**: Automatically group related notes into envelopes using semantic similarity
- **Contextual Insights**: AI-powered thinking agent provides enhanced rule-based insights
- **User Context Management**: Persistent SQLite database for storing user data
- **Modern Web Interface**: Beautiful Streamlit-based UI for easy interaction
- **REST API**: FastAPI-based backend with comprehensive endpoints

## 🏗️ Architecture

The application consists of two main components:

### Backend (`backend/`)
- **Core Engine**: `main.py` - FastAPI web service with REST endpoints
- **Database**: SQLite for persistent storage
- **AI Models**: 
  - Sentence Transformers for semantic embeddings
  - spaCy for natural language processing
  - Date parsing for temporal understanding

### Frontend (`frontend/`)
- **Web UI**: `streamlit_ui.py` - Interactive web interface

## 📦 Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Shifaurrahman/contextual-mindforge-assistant.git
   cd contextual-mindforge-assistant
   ```

2. **Set up Python environment**:
   ```bash
   cd backend
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

   **Dependencies included:**
   - `typer[all]==0.7.0` - CLI framework
   - `sentence-transformers==2.7.0` - Semantic embeddings
   - `spacy==3.7.5` - Natural language processing
   - `dateparser==1.2.0` - Intelligent date parsing
   - `numpy==1.26.4` - Numerical computing
   - `fastapi` - Web framework (auto-installed with typer)
   - `streamlit` - Web UI (for frontend)
   - `uvicorn` - ASGI server (for FastAPI)

4. **Initialize the database**:
   ```bash
    uvicorn main:app --reload
   ```
   The database will be automatically initialized when the FastAPI server starts.

## 🎯 Usage

### Web Interface (Recommended)

1. **Start the backend API server**:
   ```bash
   cd backend
   uvicorn main:app --reload
   ```
   The server will start on `http://127.0.0.1:8000`

2. **Start the Streamlit frontend** (in a new terminal):
   ```bash
   cd frontend
   streamlit run streamlit_ui.py
   ```

3. **Open your browser** and navigate to `http://localhost:8501`

### API Endpoints

The FastAPI backend provides the following REST endpoints:

- `POST /add` - Add a new note and process it into a card
- `GET /cards` - List all cards (optionally filtered by envelope)
- `GET /envelopes` - List all envelopes with their cards
- `GET /context` - Show current user context
- `GET /think` - Run the thinking agent for insights
- `POST /init` - Initialize the database

Visit `http://127.0.0.1:8000/docs` for interactive API documentation.

## 🔧 Configuration

Key configuration parameters in `backend/main.py`:

- `DB_PATH`: SQLite database file path (default: "assistant.db")
- `EMBEDDING_MODEL_NAME`: Sentence transformer model for embeddings (default: "all-MiniLM-L6-v2")
- `ENVELOPE_SIMILARITY_THRESHOLD`: Similarity threshold for grouping notes (default: 0.50)

## 📊 How It Works

1. **Note Ingestion**: Free-form text is processed and structured into cards with metadata
2. **Entity Extraction**: Advanced NLP extracts dates, times, assignees, and keywords using spaCy
3. **Card Classification**: Intelligent classification into Task, Reminder, or Idea/Note based on content analysis
4. **Embedding Generation**: Each card is converted to a vector embedding using sentence transformers
5. **Envelope Classification**: Similar cards are automatically grouped into envelopes based on semantic similarity
6. **Context Management**: User context and relationships are maintained in SQLite
7. **Insight Generation**: Enhanced thinking agent provides contextual insights and recommendations

## 🧠 Advanced Features

### Smart Card Classification
- **Task Detection**: Identifies action verbs and creates actionable tasks
- **Reminder Recognition**: Detects temporal information and explicit reminder keywords
- **Date/Time Parsing**: Advanced date parsing with relative date support (tomorrow, next week, etc.)

### Intelligent Envelope Management
- **Semantic Grouping**: Uses both embedding similarity and keyword overlap
- **Dynamic Naming**: Generates meaningful envelope names from extracted keywords
- **Threshold-based Creation**: Creates new envelopes when similarity is below threshold

### Enhanced Thinking Agent
- **Conflict Detection**: Identifies scheduling conflicts for same assignee/date
- **Merge Suggestions**: Recommends envelope merges based on keyword overlap
- **Overdue Tracking**: Detects and reports overdue tasks
- **Priority Management**: Highlights upcoming deadlines
- **Duplicate Detection**: Identifies potentially duplicate tasks
- **Orphaned Contact Tracking**: Monitors contacts without recent activity

## 🛠️ Technology Stack

- **Python 3.8+**
- **FastAPI**: Modern web framework for building APIs
- **Streamlit**: Rapid web app development
- **SQLite**: Lightweight database
- **Sentence Transformers**: Semantic embeddings
- **spaCy**: Natural language processing
- **Dateparser**: Intelligent date parsing
- **NumPy**: Numerical computing
- **Pydantic**: Data validation

## 📁 Project Structure

```
contextual-mindforge-assistant/
├── backend/
│   ├── main.py              # FastAPI web service with REST endpoints
│   ├── requirements.txt     # Python dependencies
│   ├── assistant.db         # SQLite database (created on startup)
│   └── venv/                # Virtual environment
├── frontend/
│   └── streamlit_ui.py      # Streamlit web interface
├── .gitignore               # Git ignore rules
└── README.md                # This file
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 👨‍💻 Author

**Shifaur Rahman**
- GitHub: [@Shifaurrahman](https://github.com/Shifaurrahman)

## 🙏 Acknowledgments

- Built with modern Python frameworks and AI libraries
- Inspired by the need for intelligent personal information management
- Special thanks to the open-source community for the amazing tools and libraries

---

⭐ If you found this project helpful, please give it a star on GitHub!
