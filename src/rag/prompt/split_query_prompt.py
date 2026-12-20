import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from rag.prompt.base_prompt import BasePrompt


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=4096)
    depends_on: list[StrictInt] = Field(default_factory=list)
    expected: Literal["schema", "cypher", "rows", "auto"] = "auto"


class SplitQueryPrompt(BasePrompt):
    """The list order is the execution order. Dependencies refer to earlier steps."""

    def build_prompt(self, **kwargs) -> str:
        return json.dumps(
            {
                "instruction": (
                    "把用户查询按执行顺序拆成可由一个工具完成的步骤，明确图库名。只输出非空 JSON 数组。"
                    "每步含 query、depends_on（依赖的步骤序号，从 1 开始）、expected（schema、cypher 或 rows）。"
                    "只有用户只想查看结构或生成语句时，最后一步才可以是 schema 或 cypher。"
                    "查数据应包含执行步骤，多跳查询可用一个 rows 步骤。历史仅作参考。"
                ),
                "example": [
                    {"query": "获取 project 图库结构", "depends_on": [], "expected": "schema"},
                    {
                        "query": "生成 project 中查询 Entity 的语句",
                        "depends_on": [1],
                        "expected": "cypher",
                    },
                    {"query": "在 project 执行上一步的语句", "depends_on": [2], "expected": "rows"},
                ],
                **kwargs,
            },
            ensure_ascii=False,
        )

    def parse_response(self, response) -> list[PlanStep]:
        items = json.loads(str(response))
        if not isinstance(items, list) or not items:
            raise ValueError("计划必须是非空数组")
        steps = []
        for index, item in enumerate(items, 1):
            # The original splitter returned strings in strict serial order.
            if isinstance(item, str):
                item = {"query": item, "depends_on": [index - 1] if index > 1 else []}
            step = PlanStep.model_validate(item)
            if any(dep < 1 or dep >= index for dep in step.depends_on):
                raise ValueError("计划只能依赖已完成的步骤")
            steps.append(step)
        return steps
