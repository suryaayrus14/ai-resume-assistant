# AI Resume Assistant – LLM-Powered Resume Management System

Ask questions about resume files in plain English. A language model (GPT-4o-mini through
OpenRouter) decides which filesystem tool to call. The Python code validates the request, runs
the tool safely and sends the result back so the model can write the answer.

**Demo video:** https://drive.google.com/file/d/1n3qZPF2Y6b7DACBnGA-C_x6k_TZEoq4S/view?usp=drive_link

## Features

- Reads resumes in **PDF, DOCX and TXT** format and extracts their text
- Lists files with size and last-modified date, optionally filtered by extension
- Case-insensitive keyword search with surrounding context
- Creates summary files automatically
- The LLM chooses and chains tools from natural-language questions (several tool calls per round, several rounds per question)
- Every tool call is validated with Pydantic before it runs
- File access is restricted to the project folder; writing is restricted to `summaries/`
- Clear error messages for a missing key, no credits, rate limits and network problems

## Technology stack

Python 3.10+ (tested with 3.12), OpenRouter (`openai/gpt-4o-mini`), OpenAI Python SDK
(Chat Completions with tool calling), Pydantic v2, PyMuPDF, python-docx, pytest.

## How it works

```text
User question
   -> ask_resume_assistant()          (llm_file_assistant.py)
   -> GPT-4o-mini answers directly, or requests one or more tool_calls
   -> execute_tool(): registry lookup -> Pydantic validation -> Python function (fs_tools.py)
   -> JSON result goes back to the model as a "tool" message
   -> repeat until the model writes the final answer (at most 8 rounds)
```

The model never touches your files. It only asks for a tool call; your code decides whether and
how to run it.

## Project structure

```text
ai-resume-assistant/
├── fs_tools.py              # read_file, list_files, write_file, search_in_file
├── llm_file_assistant.py    # models, tool schemas, registry, executor, tool-calling loop, CLI
├── requirements.txt
├── README.md
├── AI_Resume_Assistant.ipynb  # Google Colab walkthrough of the same code
├── resumes/                 # sample resumes (fictional people): 3 PDF, 3 DOCX, 2 TXT
├── summaries/               # summaries written by the assistant
└── tests/                   # offline pytest tests (no API key needed)
```

## Setup

### Option A – run locally (Windows, macOS, Linux)

Use Python 3.10 or newer (3.11 or 3.12 recommended). Very new Python releases may not have wheels
for every dependency yet.

```bash
git clone https://github.com/suryaayrus14/ai-resume-assistant.git
cd ai-resume-assistant
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

python -m pip install -r requirements.txt
```

Create an OpenRouter key at https://openrouter.ai/keys and set it as an environment variable.
**Never write the key into a file or commit it.**

```bash
# Windows (PowerShell)
$env:OPENROUTER_API_KEY = "your-key-here"
# macOS / Linux
export OPENROUTER_API_KEY="your-key-here"
```

### Option B – Google Colab

Open `AI_Resume_Assistant.ipynb` in Colab and run the cells from the top. The notebook mounts
Google Drive, installs the dependencies and asks for the key with `getpass` (or reads it from
Colab Secrets).

## Usage

```bash
python llm_file_assistant.py "Find all resumes mentioning Python experience."
python llm_file_assistant.py            # interactive mode, type 'quit' to leave
```

From Python:

```python
from llm_file_assistant import ask_resume_assistant
print(ask_resume_assistant("List the PDF resumes."))
```

Example queries:

- "Read all resumes in the resumes folder and provide a brief overview of each candidate."
- "Find all resumes mentioning Python experience."
- "Create a summary file for resume_john_doe.pdf."
- "Which resumes mention both Python and Docker?"
- "List only the PDF resumes and tell me their file sizes."

## Available tools

| Tool | Arguments | Description |
|---|---|---|
| `read_file` | `filepath` | Extract text and metadata from a PDF, DOCX or TXT file |
| `list_files` | `directory`, `extension` (optional) | List files with name, size and last-modified date |
| `write_file` | `filepath`, `content` | Write a .txt or .md file inside `summaries/`; creates parent folders |
| `search_in_file` | `filepath`, `keyword` | Case-insensitive search with context snippets |

## Security design

- Every path is resolved and must stay inside the project folder (`../../etc/passwd` is refused).
- `write_file` only writes `.txt` and `.md` files inside `summaries/`, so the model cannot overwrite
  source code, this README, `requirements.txt` or the resumes.
- Tool names are allow-listed and tool arguments are validated (unknown fields are rejected).
- Tool errors are returned to the model as data instead of crashing the program.
- Resume text is treated as data: the system prompt tells the model to ignore instructions found inside resumes.

## Tests

```bash
python -m pip install pytest
python -m pytest -q tests
```

The tests run offline. The model is replaced by a scripted fake, so no API key or internet is needed.

## Limitations

- Scanned (image-only) PDFs contain no text and would need OCR.
- Keyword search is a substring match (searching "Java" also matches "JavaScript").
- `read_file` returns at most 15,000 characters per file.
- `list_files` is not recursive.
- `write_file` overwrites an existing file in `summaries/` without asking.
- LLM output can vary between runs and can occasionally be wrong; verify important results.
- Resume text is sent to OpenRouter/OpenAI. The sample resumes are fictional; real resumes need consent.
