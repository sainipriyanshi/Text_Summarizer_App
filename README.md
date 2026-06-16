# Text Summarization Web App 🚀

An end-to-end Machine Learning web application that automatically shrinks long dialogues, paragraphs, or articles into concise, high-quality summaries. The project utilizes a fine-tuned **T5 (Text-to-Text Transfer Transformer)** model deployed via a high-performance **FastAPI** backend and an intuitive frontend interface.

---

## 🌟 Key Features

* **Advanced AI Summarization**: Powered by the T5 Transformer model using beam-search generation (`num_beams=4`) for high-quality semantic outputs.
* **Smart Data Preprocessing**: Robust built-in regex cleaning layer to strip raw text of line breaks, HTML tags, and excessive spaces before processing.
* **Asynchronous API Architecture**: Built using FastAPI's async endpoints to process incoming generation tasks concurrently without locking up the server threads.
* **Hardware Accelerated**: Dynamically detects your local hardware to optimize inference speeds using **CUDA** (NVIDIA GPUs), **MPS** (Apple Silicon), or falling back to standard **CPU**.
* **Clean Interactive UI**: Features a sleek, responsive interface served directly via `Jinja2Templates`.

---

## 🛠️ Technology Stack

* **Backend Framework:** FastAPI (Python)
* **ML Library & Framework:** PyTorch, Hugging Face Transformers
* **Tokenization & Model:** T5 (Loaded locally via `/manual_save`)
* **Templating Engine:** Jinja2 Templates
* **Text Preprocessing:** Regular Expressions (`re`)

---

## 📁 Project Directory Layout

```text
Text Summarizer App/
├── app.py                # Main FastAPI backend server application
├── index.html            # Frontend UI template containing HTML/CSS/JS
├── manual_save/          # Folder storing local T5 model weights & tokenizers (Git ignored)
├── .gitignore            # Tells Git which heavy/cache files to ignore
└── README.md             # Project documentation and guide

🚀 Getting Started
1. Prerequisites
Ensure you have an active Python environment (Python 3.10+ or an Anaconda environment) configured on your machine.

2. Install Required Dependencies
Before firing up the server, install the core machine learning and backend packages:

Bash
pip install fastapi uvicorn pydantic transformers torch sentencepiece jinja2
3. Run the Application
Launch the FastAPI development environment by executing the main script file:

Bash
python app.py
Note: The script runs on Uvicorn behind the scenes. Keep this terminal window open to keep the backend live!

4. Access the App
Once started, open your web browser and navigate to:

Plaintext
[http://127.0.0.1:8000](http://127.0.0.1:8000)
📡 Core API Reference
1. Serve Frontend UI
Endpoint: /

Method: GET

Response: Renders the static interactive index.html file using Jinja2.

2. Generate Summary
Endpoint: /summarize/

Method: POST

Request Body (JSON):

JSON
{
  "dialogue": "Paste your long paragraph or dialogue text right here..."
}
Success Response (JSON):

JSON
{
  "summary": "The generated concise text summary output."
}
🧼 Internal Pipeline Mechanics
Text Sanitization: Input raw text is stripped of \r\n line brakes, regular HTML tags (e.g., <p>), lowered, and stripped of leading/trailing space padding.

Tokenization: Text is mapped into PyTorch tensors clamped tightly to a max_length restriction of 512 tokens.

Beam Search Generation: The T5 transformer builds 4 alternative predictive output paths simultaneously (num_beams=4), selecting the sequence with the highest probability score up to a maximum limit of 150 target summary tokens.

Decoding: Special structural tokens (like EOS or SEP) are dynamically dropped, rendering the final raw string sent back directly to the user interface.