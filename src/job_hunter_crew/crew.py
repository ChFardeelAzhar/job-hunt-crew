import json
import os
from pathlib import Path

from crewai import Agent, Crew, LLM, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from dotenv import load_dotenv
from job_hunter_crew.models.candidate_profile import CandidateProfile


load_dotenv(override=True)


OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_MODEL",
    "openrouter/poolside/laguna-xs-2.1:free",
)
CODEX_MODEL = os.getenv("CODEX_MODEL", "openai/gpt-5-mini")
CODEX_AUTH_PATH = Path(
    os.getenv("CODEX_AUTH_PATH", Path.home() / ".codex" / "auth.json")
).expanduser()


def get_codex_auth_token() -> str | None:
    env_token = (
        os.getenv("CODEX_AUTH_TOKEN")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("CODEX_API_KEY")
    )

    if env_token:
        return env_token

    if not CODEX_AUTH_PATH.exists():
        return None

    try:
        auth_data = json.loads(CODEX_AUTH_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return None

    for key in ("OPENAI_API_KEY", "api_key", "access_token", "id_token"):
        token = auth_data.get(key)
        if isinstance(token, str) and token.strip():
            return token

    tokens = auth_data.get("tokens")
    if isinstance(tokens, dict):
        for key in ("access_token", "id_token"):
            token = tokens.get(key)
            if isinstance(token, str) and token.strip():
                return token

    return None


def build_openrouter_llm() -> LLM | None:
    api_key = os.getenv("OPEN_ROUTER_API_KEY") or os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        return None

    return LLM(
        model=OPENROUTER_MODEL,
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        temperature=0.2,
    )


def build_codex_llm() -> LLM | None:
    api_key = get_codex_auth_token()

    if not api_key:
        return None

    llm_kwargs = {
        "model": CODEX_MODEL,
        "api_key": api_key,
        "temperature": 0.2,
    }
    base_url = os.getenv("CODEX_BASE_URL") or os.getenv("OPENAI_BASE_URL")

    if base_url:
        llm_kwargs["base_url"] = base_url

    return LLM(**llm_kwargs)


def build_llm(provider: str = "auto") -> LLM:
    if provider == "openrouter":
        llm = build_openrouter_llm()
        if llm:
            return llm
        raise RuntimeError("OPEN_ROUTER_API_KEY is not available.")

    if provider == "codex":
        llm = build_codex_llm()
        if llm:
            return llm
        raise RuntimeError(
            "Codex auth token is not available. Set CODEX_AUTH_TOKEN or keep "
            f"your local Codex auth file at {CODEX_AUTH_PATH}."
        )

    llm = build_openrouter_llm() or build_codex_llm()
    if llm:
        return llm

    raise RuntimeError(
        "No LLM credentials are available. Set OPEN_ROUTER_API_KEY, "
        "CODEX_AUTH_TOKEN, OPENAI_API_KEY, or keep your local Codex auth file "
        f"at {CODEX_AUTH_PATH}."
    )


def should_retry_with_codex(error: Exception) -> bool:
    message = str(error).lower()

    retry_markers = (
        "quota",
        "rate limit",
        "rate_limit",
        "insufficient",
        "billing",
        "credits",
        "limit",
        "unauthorized",
        "authentication",
        "invalid api key",
        "401",
        "402",
        "403",
        "429",
    )

    return any(marker in message for marker in retry_markers)


@CrewBase
class JobHunterCrew:
    """Job Hunter Crew"""

    agents: list[BaseAgent]
    tasks: list[Task]

    def __init__(self, llm_provider: str = "auto"):
        self.llm_provider = llm_provider
        self.selected_llm = build_llm(llm_provider)

    @agent
    def cv_analyzer(self) -> Agent:
        return Agent(
            config=self.agents_config["cv_analyzer"],  # type: ignore[index]
            llm=self.selected_llm,
            verbose=True,
            output_pydantic=CandidateProfile,
        )

    @task
    def analyze_cv_task(self) -> Task:
        return Task(
            config=self.tasks_config["analyze_cv_task"],  # type: ignore[index]
            output_file="output/candidate_profile.json",
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )
