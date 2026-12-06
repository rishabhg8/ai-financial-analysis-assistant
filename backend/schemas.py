from pydantic import BaseModel, Field

from backend.config import ModuleName, ProviderChoice, ProviderName


class ProviderInfoSchema(BaseModel):
    label: str
    has_key: bool
    default_model: str
    models: list[str]
    key_url: str


class HealthResponse(BaseModel):
    status: str = "ok"
    default_provider: ProviderChoice
    model: str
    has_default_api_key: bool
    module_routing: dict[ModuleName, str]
    providers: dict[ProviderName, ProviderInfoSchema]


class AgentRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Financial prompt for the agent")
    provider: ProviderChoice | None = Field(
        default="auto",
        description="LLM provider: auto (smart per-module routing), groq, openrouter, gemini, openai",
    )
    model: str | None = Field(default=None, max_length=120, description="Optional model ID override")


class AgentResponse(BaseModel):
    result: str
    provider: ProviderName
    model: str


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    num_pages: int
    num_chunks: int
    cached: bool = False


class SourceExcerptSchema(BaseModel):
    page: int
    score: float
    snippet: str


class RagAskRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=64, description="Identifier returned by /api/rag/upload")
    question: str = Field(..., min_length=1, max_length=2000, description="Question about the uploaded report")
    top_k: int = Field(default=5, ge=1, le=20)
    provider: ProviderChoice | None = Field(
        default="auto",
        description="LLM provider: auto (smart per-module routing), groq, openrouter, gemini, openai",
    )
    model: str | None = Field(default=None, max_length=120, description="Optional model ID override")


class RagAskResponse(BaseModel):
    answer: str
    doc_id: str
    chunks_used: int
    provider: ProviderName
    model_used: str = ""
    sources: list[SourceExcerptSchema] = []
