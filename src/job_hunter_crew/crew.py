from crewai import Agent, Crew, Process, Task, LLM, llm
from crewai.project import CrewBase, agent, crew, output_pydantic, task
from crewai.agents.agent_builder.base_agent import BaseAgent
import os
from dotenv import load_dotenv
from job_hunter_crew.models.candidate_profile import CandidateProfile


load_dotenv(override=True)

openrouter_llm = LLM(
    model="openrouter/poolside/laguna-xs-2.1:free",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPEN_ROUTER_API_KEY"),
    temperature=0.2
)

@CrewBase
class JobHunterCrew:
    """Job Hunter Crew"""

    agents: list[BaseAgent]
    tasks: list[Task]

    @agent
    def cv_analyzer(self) -> Agent:
        return Agent(
            config=self.agents_config["cv_analyzer"],  # type: ignore[index]
            llm = openrouter_llm,
            verbose=True,
            output_pydantic = CandidateProfile
        )

    @task
    def analyze_cv_task(self) -> Task:
        return Task(
            config=self.tasks_config["analyze_cv_task"],  # type: ignore[index]
            output_file="output/candidate_profile.json"
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True
        )