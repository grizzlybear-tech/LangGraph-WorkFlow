# LangGraph Workflow with Validation and Retry Logic

This project implements a LangGraph workflow that generates answers to user questions with automatic validation and retry logic.

## Overview

The workflow ensures answer quality by:
1. Generating an answer using an LLM
2. Validating the answer (must not be empty and must exceed 50 characters)
3. Retrying generation once if validation fails
4. Returning the best available answer if retries are exhausted

## Project Structure

```
langgraph_project/
├── main.py           # Main LangGraph workflow implementation
├── requirements.txt  # Python dependencies
├── .env             # Environment variables (API keys)
└── README.md        # This file
```

## State Design

The graph maintains a shared state object:

```python
class GraphState(TypedDict):
    question: str      # The user's original input question
    answer: str        # The most recent generated answer
    is_valid: bool     # Result of the validation step
    retries: int       # Number of retries attempted (0 = no retries, 1 = one retry done)
```

## Nodes

### 1. Answer Generator Node
- **Input**: `question`, `retries`, `answer`
- **Output**: `answer`, updated `retries`
- **Responsibilities**:
  - Generate an answer using Google Gemini LLM
  - Increment `retries` only when retrying (second attempt), not on first generation
  - First generation: `retries` remains 0
  - Retry generation: `retries` increments to 1
  - Focus only on generation logic

### 2. Answer Validator Node
- **Input**: `answer`
- **Output**: `is_valid`
- **Responsibilities**:
  - Check whether the answer is usable
  - Validation rules:
    - Answer must not be empty
    - Answer length must exceed 50 characters
  - Update only the `is_valid` field

### 3. Conditional Routing Logic
The routing logic determines the next step based on the current state:
- If `is_valid == True`: Terminate the graph and return the answer
- If `is_valid == False`:
  - If `retries < 1`: Route back to the Answer Generator (allow one retry)
  - If `retries >= 1`: Terminate the graph and return the best-effort answer

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Set up environment variables:
   - Create a `.env` file in the project root
   - Add your Google Gemini API key:
   ```
   GOOGLE_API_KEY=your_api_key_here
   ```

## Usage

Run the workflow:

```bash
python main.py
```

The workflow will:
1. Prompt you to enter a question
2. Generate an answer using the LLM (retries = 0)
3. Validate the answer
4. Retry once if validation fails (retries = 1)
5. Print the final result

## Custom Usage

When you run the program, it will prompt you to enter a question. Type your question and press Enter. The program will automatically:
- Generate an answer to your question
- Validate the answer quality
- Retry once if the answer is invalid
- Display the final result

## Key Features

- ✅ Conditional routing using `add_conditional_edges`
- ✅ Retry behavior controlled entirely through state
- ✅ No while-loops or recursive calls outside the graph
- ✅ Maximum retries capped at one
- ✅ Graph always terminates cleanly
- ✅ Clear separation of concerns between nodes

## Example Execution Flow

1. **User Input**: Question provided via prompt
2. **First Generation**: LLM generates answer (retries = 0, no retry yet)
3. **Validation**: Answer checked (e.g., too short → is_valid = False)
4. **Conditional Routing**: Since retries < 1 and is_valid = False → route to generator for retry
5. **Second Generation (Retry)**: LLM generates new answer (retries = 1, one retry done)
6. **Validation**: Answer checked (e.g., passes → is_valid = True)
7. **Termination**: Return valid answer

**Note**: If the first generation is valid, retries remains 0 and the workflow terminates immediately.

## Requirements

- Python 3.8+
- Google Gemini API key
- LangGraph and LangChain libraries
