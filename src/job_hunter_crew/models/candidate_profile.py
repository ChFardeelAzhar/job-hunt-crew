from pydantic import BaseModel, Field


class WorkExperience(BaseModel):
    company: str
    role: str
    start_date: str | None = None
    end_date: str | None = None
    responsibilities: list[str] = Field(default_factory=list)


class Project(BaseModel):
    name: str
    description: str
    technologies: list[str] = Field(default_factory=list)
    link: str | None = None


class CandidateProfile(BaseModel):
    name: str
    professional_title: str
    location: str | None = None
    email: str | None = None
    phone: str | None = None
    linkedin: str | None = None
    github: str | None = None

    total_experience: str | None = None

    education: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)

    technical_skills: list[str] = Field(default_factory=list)
    soft_skills: list[str] = Field(default_factory=list)

    work_experience: list[WorkExperience] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)

    strongest_areas: list[str] = Field(default_factory=list)
    suitable_job_titles: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)