#!/usr/bin/env python
import sys
import warnings
from pathlib import Path
from datetime import datetime
from pypdf import PdfReader
from job_hunter_crew.crew import JobHunterCrew, should_retry_with_codex
from job_hunter_crew.models.candidate_profile import CandidateProfile

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text from all pages of a PDF file.
    """
    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"CV PDF not found: {pdf_path}")

    reader = PdfReader(path)
    extracted_pages = []

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            extracted_pages.append(page_text)

    cv_text = "\n".join(extracted_pages).strip()

    if not cv_text:
        raise ValueError(
            "PDF se text extract nahi hua. Ho sakta hai PDF scanned image ho."
        )

    return cv_text



def run():
    """
    Run the crew.
    """
    try:
        cv_text = extract_text_from_pdf("input/fardeel_resume_updated.pdf")
        inputs = {
            "cv_text": cv_text
        }

        try:
            return JobHunterCrew(llm_provider="auto").crew().kickoff(inputs=inputs)
        except Exception as openrouter_error:
            if not should_retry_with_codex(openrouter_error):
                raise

            print("OpenRouter failed or is unavailable. Retrying with Codex auth...")
            return JobHunterCrew(llm_provider="codex").crew().kickoff(inputs=inputs)
    except Exception as e:
        raise Exception(f"An error occurred while running the crew: {e}")


def train():
    """
    Train the crew for a given number of iterations.
    """
    inputs = {
        "topic": "AI LLMs",
        'current_year': str(datetime.now().year)
    }
    try:
        JobHunterCrew().crew().train(n_iterations=int(sys.argv[1]), filename=sys.argv[2], inputs=inputs)

    except Exception as e:
        raise Exception(f"An error occurred while training the crew: {e}")

def replay():
    """
    Replay the crew execution from a specific task.
    """
    try:
        JobHunterCrew().crew().replay(task_id=sys.argv[1])

    except Exception as e:
        raise Exception(f"An error occurred while replaying the crew: {e}")

def test():
    """
    Test the crew execution and returns the results.
    """
    inputs = {
        "topic": "AI LLMs",
        "current_year": str(datetime.now().year)
    }

    try:
        JobHunterCrew().crew().test(n_iterations=int(sys.argv[1]), eval_llm=sys.argv[2], inputs=inputs)

    except Exception as e:
        raise Exception(f"An error occurred while testing the crew: {e}")

def run_with_trigger():
    """
    Run the crew with trigger payload.
    """
    import json

    if len(sys.argv) < 2:
        raise Exception("No trigger payload provided. Please provide JSON payload as argument.")

    try:
        trigger_payload = json.loads(sys.argv[1])
    except json.JSONDecodeError:
        raise Exception("Invalid JSON payload provided as argument")

    inputs = {
        "crewai_trigger_payload": trigger_payload,
        "topic": "",
        "current_year": ""
    }

    try:
        result = JobHunterCrew().crew().kickoff(inputs=inputs)
        return result
    except Exception as e:
        raise Exception(f"An error occurred while running the crew with trigger: {e}")
