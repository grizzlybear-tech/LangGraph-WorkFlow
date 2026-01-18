import os
from typing import TypedDict, Literal
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

load_dotenv()

# State Design
class GraphState(TypedDict):
    question: str
    answer: str
    is_valid: bool
    retries: int

# Initialize LLM (Real Google Gemini)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# Node 1: Answer Generator
def answer_generator(state: GraphState):
    # Determine attempt number
    attempt_num = state['retries'] + 1
    print(f"\n--- GENERATING (Attempt {attempt_num}) ---")
    
    response = llm.invoke(state["question"])
    
    # Only increment retries if this is a retry (i.e., answer already exists from previous attempt)
    # First generation: retries stays 0
    # Second generation (retry): increment retries to 1
    if state["answer"]:  # If answer exists, this is a retry
        new_retries = state["retries"] + 1
    else:  # First generation, keep retries at 0
        new_retries = state["retries"]
    
    return {
        "answer": response.content, 
        "retries": new_retries
    }

# Node 2: Answer Validator
def answer_validator(state: GraphState):
    print("\n--- VALIDATING ---")
    answer = state["answer"].strip()
    # Validation rules: Answer must not be empty and must exceed 50 characters
    is_valid = len(answer) > 0 and len(answer) > 50
    
    if not is_valid:
        reason = "Answer too short" if len(answer) <= 50 else "Answer is empty"
        print(f"Validation result: Invalid")
        print(f"Reason: {reason}")
    else:
        print(f"Validation result: Valid")
    
    return {"is_valid": is_valid}

# Conditional Routing Logic
def decide_next_step(state: GraphState) -> Literal["retry", "finish"]:
    # If valid, terminate the graph and return the answer
    if state["is_valid"]:
        return "finish"
    
    # If invalid and retries < 1: route back to Answer Generator
    # retries tracks number of retries (0 = no retries yet, 1 = one retry done)
    # First generation: retries = 0, so we can retry (retries < 1 is true)
    # After retry: retries = 1, so we cannot retry again (retries < 1 is false)
    if not state["is_valid"] and state["retries"] < 1:
        print(f"Retries so far: {state['retries']}")
        print("Action: Retry generation")
        return "retry"
    
    # If retries >= 1: terminate and return best-effort answer
    print(f"Retries so far: {state['retries']}")
    print("Action: Accept answer and terminate (retries exhausted)")
    return "finish"

# Building the Graph
workflow = StateGraph(GraphState)

workflow.add_node("generator", answer_generator)
workflow.add_node("validator", answer_validator)

workflow.add_edge(START, "generator")
workflow.add_edge("generator", "validator")

workflow.add_conditional_edges(
    "validator",
    decide_next_step,
    {"retry": "generator", "finish": END}
)

app = workflow.compile()

# Run the project
if __name__ == "__main__":
    print("=" * 60)
    print("LangGraph Q&A System with Validation and Retry Logic")
    print("=" * 60)
    
    # Get user input
    user_question = input("\nEnter your question: ").strip()
    
    if not user_question:
        print("Error: Question cannot be empty!")
        exit(1)
    
    # Initialize state
    initial_input = {
        "question": user_question,
        "retries": 0,
        "answer": "",
        "is_valid": False
    }
    
    print(f"\nQuestion: {user_question}")
    print("-" * 60)
    
    # Run the workflow
    result = app.invoke(initial_input)
    
    # Display final output
    print("\n" + "=" * 60)
    print("FINAL RESULT:")
    print("=" * 60)
    print(f"Question: {result['question']}")
    print(f"Answer: {result['answer']}")
    print(f"Retries: {result['retries']}")
    print(f"Valid: {result['is_valid']}")
    print("=" * 60)
