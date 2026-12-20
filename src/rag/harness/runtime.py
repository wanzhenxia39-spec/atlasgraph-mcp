import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx

from rag.harness.checkpoint import valid_id
from rag.harness.guard import ToolCall
from rag.harness.settings import HarnessSettings
from rag.mcp.client import MCPClient
from rag.model import AtlasLLM
from rag.utils.log import rag_logger as log


def elapsed(start: float) -> int:
    return round((perf_counter() - start) * 1000)


class RunTrace:
    def __init__(
        self,
        question: str,
        settings: HarnessSettings,
        log_dir: Path,
        resume: str | None = None,
    ):
        self.run_id = valid_id(resume) if resume is not None else uuid4().hex
        self.started = perf_counter()
        self.timestamp = datetime.now(UTC).isoformat()
        suffix = f"-resume-{uuid4().hex}" if resume else ""
        self.path = log_dir / "harness" / f"{self.run_id}{suffix}.json"
        self.trace_content = settings.trace_content
        self.events = []
        self.metrics = {
            "tool_calls": 0,
            "retries": 0,
            "llm_calls": 0,
            "tokens": 0,
            "replans": 0,
        }
        self.span = None
        if settings.langfuse:
            try:
                from langfuse import get_client

                self.span = get_client().start_observation(
                    name="GraphRAG MCP",
                    as_type="span",
                    trace_context={"trace_id": self.run_id},
                )
            except (ImportError, OSError, RuntimeError, ValueError, TypeError):
                log.warning("Langfuse 初始化失败，将使用本地追踪")
        self.record("start", content=question)

    def record(self, stage: str, *, content=None, **fields) -> None:
        event = {"stage": stage, "at_ms": elapsed(self.started), **fields}
        if content is not None and self.trace_content:
            event["content"] = content
        self.events.append(event)
        if self.span is not None:
            try:
                self.span.create_event(name=stage, metadata=event)
            except (OSError, RuntimeError, ValueError, TypeError):
                log.warning("Langfuse 事件写入失败")

    def model_call(
        self, stage: str, model: str, duration_ms: int, token_counts: int = 0, **usage
    ) -> None:
        self.metrics["llm_calls"] += 1
        self.metrics["tokens"] += token_counts
        self.record(
            "llm",
            operation=stage,
            model=model,
            duration_ms=duration_ms,
            tokens=token_counts,
            **usage,
        )

    def finish(self, status: str, answer: str, evidence_count: int) -> None:
        self.metrics["duration_ms"] = elapsed(self.started)
        self.record(
            "final", content=answer, status=status, evidence_count=evidence_count
        )
        document = {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "status": status,
            "metrics": self.metrics,
            "events": self.events,
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except (OSError, TypeError):
            log.warning("无法保存本地追踪 %s", self.run_id)
        if self.span is not None:
            try:
                self.span.update(output=status, metadata=self.metrics).end()
            except (OSError, RuntimeError, ValueError, TypeError):
                log.warning("Langfuse 追踪结束失败")
        log.info(
            "Harness run=%s status=%s metrics=%s", self.run_id, status, self.metrics
        )


class Execution:
    """One run's model and bounded, read-only tool calls."""

    def __init__(
        self,
        client: MCPClient,
        llm: AtlasLLM,
        settings: HarnessSettings,
        trace: RunTrace,
    ):
        self.client = client
        self.llm = llm
        self.settings = settings
        self.trace = trace

    async def complete(self, stage: str, prompt: str) -> str:
        start = perf_counter()
        try:
            response = await self.llm.acomplete_once(
                prompt, self.settings.llm_timeout_s
            )
        except Exception as exc:
            self.trace.model_call(
                stage, self.llm.model, elapsed(start), error=type(exc).__name__
            )
            raise
        self.trace.model_call(
            stage, self.llm.model, elapsed(start), **response.additional_kwargs
        )
        return str(response)

    async def call(self, call: ToolCall, step: int) -> dict:
        for attempt in range(self.settings.tool_retries + 1):
            start = perf_counter()
            self.trace.metrics["tool_calls"] += 1
            fields = {"tool": call.name, "step": step, "attempt": attempt + 1}
            try:
                async with asyncio.timeout(self.settings.tool_timeout_s):
                    result = await self.client.call_tool(call.name, call.arguments)
                if (
                    result.get("success") is not True
                    or result.get("database") != call.arguments["database"]
                ):
                    raise ValueError("工具未成功返回当前图库的结果")
            except Exception as exc:
                self.trace.record(
                    "execution",
                    **fields,
                    duration_ms=elapsed(start),
                    error=type(exc).__name__,
                )
                transient = isinstance(
                    exc, (TimeoutError, ConnectionError, httpx.TransportError)
                )
                if not transient or attempt == self.settings.tool_retries:
                    raise
                self.trace.metrics["retries"] += 1
                await asyncio.sleep(0.1 * 2**attempt)
                continue

            self.trace.record(
                "execution",
                **fields,
                duration_ms=elapsed(start),
                rows=len(result.get("rows", [])),
                content=result,
            )
            if call.name == "text2cypher":
                for metric in result.get("llm_calls", []):
                    self.trace.model_call(**metric)
            return result
