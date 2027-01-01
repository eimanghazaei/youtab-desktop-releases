from typing import Literal

from app.youtab_chat.context_budget import group_tool_history
from app.youtab_chat.executors.protocol import ResponseFormat, ToolChoice, ToolDefinition, validate_tool_choice
from app.youtab_chat.limits import MAX_MESSAGE_CONTENT_LENGTH
from app.youtab_chat.schemas import ChatMessageOut, ContentPart, ImageContentPart, TextContentPart, ToolCall
from app.youtab_chat.limits import MAX_FILES_PER_MESSAGE
from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator


class InferenceRequest(BaseModel):
    org_id: str = "org_youtab"
    product_id: str = "youtab_ai_os"
    message: str
    user_id: str = "default"


class ChatCompletionMessage(BaseModel):
    """Accepted OpenAI message subset; tool calls remain proposals only."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[ContentPart] | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def validate_history_shape(self) -> "ChatCompletionMessage":
        if isinstance(self.content, str) and len(self.content) > MAX_MESSAGE_CONTENT_LENGTH:
            raise ValueError("message exceeds text limit")
        if isinstance(self.content, list):
            images = [part for part in self.content if isinstance(part, ImageContentPart)]
            if not self.content or len(images) > MAX_FILES_PER_MESSAGE:
                raise ValueError("invalid native content parts")
            if images and self.role != "user":
                raise ValueError("inline images require user role")
            if sum(len(p.text) for p in self.content if isinstance(p, TextContentPart)) > MAX_MESSAGE_CONTENT_LENGTH:
                raise ValueError("message exceeds text limit")
        if self.role == "tool":
            if self.content is None or self.tool_call_id is None or self.tool_calls:
                raise ValueError("tool result requires content and tool_call_id only")
        elif self.tool_call_id is not None:
            raise ValueError("tool_call_id is valid only on tool results")
        if self.tool_calls and self.role != "assistant":
            raise ValueError("only assistant messages may propose tool calls")
        if self.content is None and not self.tool_calls:
            raise ValueError("message requires content or tool calls")
        return self


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include_usage: StrictBool = False


class ChatCompletionsRequest(BaseModel):
    """Strict stateless compatibility input for the existing governed executor."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(..., min_length=1, max_length=255)
    messages: list[ChatCompletionMessage] = Field(..., min_length=1)
    code_first_only: StrictBool = False
    explain_verified_calculation: StrictBool = False
    explanation_engine_id: str | None = Field(
        default=None, min_length=1, max_length=255, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]*$",
    )
    simorgh_export_formats: list[Literal["xlsx", "pdf"]] = Field(default_factory=list, max_length=2)
    tools: list[ToolDefinition] = Field(default_factory=list)
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: StrictBool | None = None
    response_format: ResponseFormat | None = None
    stream: StrictBool = False
    stream_options: StreamOptions | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_tools(self) -> "ChatCompletionsRequest":
        if self.explanation_engine_id is not None and (
            self.model != "simorgh" or not self.explain_verified_calculation
        ):
            raise ValueError("explanation_engine_requires_verified_calculation")
        if self.simorgh_export_formats:
            from app.youtab_chat.schemas import StructuredBusinessRead

            if (self.model != "simorgh" or len(self.messages) != 1 or self.tools
                or self.messages[0].role != "user" or not isinstance(self.messages[0].content, str)
                or StructuredBusinessRead.from_text(self.messages[0].content) is None
                or self.tool_choice not in (None, "auto", "none")
                or self.response_format is not None and self.response_format.type != "text"):
                raise ValueError("exports_require_exact_registered_read")
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options requires stream=true")
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            raise ValueError("supply only one output-token limit")
        if self.max_completion_tokens is not None:
            self.max_tokens = self.max_completion_tokens
        validate_tool_choice(self.tools, self.tool_choice)
        seen_calls: set[str] = set()
        for message in self.messages:
            for call in message.tool_calls:
                if call.id in seen_calls:
                    raise ValueError("tool-call IDs must be unique across history")
                seen_calls.add(call.id)
            if message.role == "tool" and message.tool_call_id not in seen_calls:
                raise ValueError("tool result has no preceding proposal")
        # Use the same complete-exchange rule as executor context budgeting.
        # Reject malformed history before admission or provider preparation,
        # while preserving parallel results in either order and all roles.
        group_tool_history(self.to_chat_messages())
        return self

    def to_chat_messages(self) -> list[ChatMessageOut]:
        """Project wire history into the existing executor's message contract."""
        return [
            ChatMessageOut(
                id=f"wire-{index}",
                thread_id="stateless-inference",
                sequence=index,
                role=message.role,
                content=("".join(p.text for p in message.content if isinstance(p, TextContentPart))
                         if isinstance(message.content, list) else message.content),
                content_parts=message.content if isinstance(message.content, list) else [],
                tool_calls=message.tool_calls,
                tool_call_id=message.tool_call_id,
            )
            for index, message in enumerate(self.messages)
        ]
