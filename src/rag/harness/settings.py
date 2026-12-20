from pydantic import BaseModel, ConfigDict, Field


class SandboxSettings(BaseModel):
    """Local limits. Requests and MCP arguments cannot override these."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    max_workers: int = Field(4, ge=1, le=64)
    cpu_seconds: int = Field(60, ge=1, le=3600)
    memory_mb: int = Field(1536, ge=128, le=65536)
    max_payload_mb: int = Field(16, ge=1, le=128)
    run_timeout_s: float = Field(300, gt=0, le=7200)
    cancel_grace_s: float = Field(3, ge=0.1, le=15)
    allowed_endpoints: frozenset[str] | None = None
    tagged_query_cancel: bool = True
    checkpoint_ttl_s: int = Field(0, ge=0, le=604800)


class HarnessSettings(BaseModel):
    """Limits shared by the host and the server. Each enforces its own configuration."""

    model_config = ConfigDict(extra="forbid")

    sandbox: SandboxSettings = Field(default_factory=SandboxSettings)
    allowed_databases: frozenset[str] = frozenset({"project"})
    allowed_vertices: frozenset[str] | None = None
    allowed_edges: frozenset[str] | None = None
    max_depth: int = Field(5, ge=1, le=5)
    max_rows: int = Field(100, ge=1, le=100)
    max_steps: int = Field(8, ge=1, le=32)
    route_attempts: int = Field(2, ge=1, le=4)
    tool_retries: int = Field(1, ge=0, le=3)
    max_replans: int = Field(1, ge=0, le=2)
    db_timeout_s: float = Field(15, gt=0, le=300)
    llm_timeout_s: float = Field(45, gt=0, le=600)
    tool_timeout_s: float = Field(90, gt=0, le=600)
    trace_content: bool = False
    langfuse: bool = False

    def check_database(self, database: str) -> None:
        if not database or database not in self.allowed_databases:
            raise ValueError("图库不在 Harness.allowed_databases 中")
