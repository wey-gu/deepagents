"""Agent Client Protocol (ACP) support for deepagents-cli.

This module provides ACP server functionality that allows deepagents-cli
to be used with ACP-compatible clients like Zed editor.

ACP Protocol Reference: https://agentclientprotocol.com/
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from deepagents_cli.config import SessionState, create_model, settings
from deepagents_cli.tools import fetch_url, http_request, web_search

if TYPE_CHECKING:
    from langgraph.pregel import Pregel

logger = logging.getLogger(__name__)


class ACPNotAvailable(ImportError):
    """Raised when the ACP library is not installed."""

    def __init__(self) -> None:
        super().__init__(
            "ACP support requires the 'agent-client-protocol' package. "
            "Install it with: pip install agent-client-protocol"
        )


def _import_acp():
    """Import ACP module with graceful error handling."""
    try:
        import acp

        return acp
    except ImportError as e:
        raise ACPNotAvailable from e


class _ToolCallState:
    """Manages the state of a single tool call for streaming updates."""

    def __init__(self, tool_id: str, tool_name: str, args: dict | None = None):
        # Generate unique ACP-side ID to avoid conflicts
        self.acp_tool_call_id = str(uuid.uuid4())
        self.original_id = tool_id
        self.name = tool_name
        self.args = args or {}
        self.status = "in_progress"

    def get_title(self) -> str:
        """Get a human-readable title for the tool call."""
        # Format common tool calls nicely
        if self.name == "shell":
            cmd = self.args.get("command", "")
            if len(cmd) > 60:
                cmd = cmd[:57] + "..."
            return f"shell: {cmd}"
        elif self.name == "write_file":
            path = self.args.get("file_path", "")
            return f"write: {Path(path).name}"
        elif self.name == "edit_file":
            path = self.args.get("file_path", "")
            return f"edit: {Path(path).name}"
        elif self.name == "read_file":
            path = self.args.get("file_path", "")
            return f"read: {Path(path).name}"
        elif self.name == "web_search":
            query = self.args.get("query", "")
            if len(query) > 50:
                query = query[:47] + "..."
            return f"search: {query}"
        elif self.name == "fetch_url":
            url = self.args.get("url", "")
            if len(url) > 50:
                url = url[:47] + "..."
            return f"fetch: {url}"
        else:
            return self.name


class _RunState:
    """Tracks state for a single prompt run."""

    def __init__(self):
        self.tool_calls: dict[str, _ToolCallState] = {}
        self.cancel_event = asyncio.Event()
        self.displayed_tool_ids: set[str] = set()


class ACPAgent:
    """ACP Agent implementation wrapping deepagents-cli functionality.

    This class implements the ACP Agent protocol, translating between
    ACP messages and the internal deepagents agent.
    """

    def __init__(self, connection: Any) -> None:
        """Initialize the ACP agent.

        Args:
            connection: The ACP AgentSideConnection
        """
        self.acp = _import_acp()
        self._conn = connection
        self._session_id: str | None = None
        self._agent: Pregel | None = None
        self._backend: Any = None
        self._run_state: _RunState | None = None
        self._assistant_id = "acp-agent"
        self._working_dir: str = os.getcwd()

    async def initialize(self, params: Any) -> Any:
        """Handle ACP initialize request."""
        logger.info(
            "ACP server initialized with protocol version: %s",
            params.protocolVersion,
        )

        return self.acp.InitializeResponse(
            protocolVersion=params.protocolVersion,
            agentCapabilities=self.acp.schema.AgentCapabilities(
                loadSession=False,
                promptCapabilities=self.acp.schema.PromptCapabilities(
                    embeddedContext=True,  # Support embedded file context
                    image=False,
                    audio=False,
                ),
            ),
            agentInfo=self.acp.schema.Implementation(
                name="deepagents",
                title="DeepAgents CLI",
                version="0.0.10",
            ),
            authMethods=[],
        )

    async def authenticate(self, params: Any) -> Any | None:
        """Handle ACP authenticate request."""
        logger.info("Authenticate with method: %s", params.methodId)
        return self.acp.AuthenticateResponse()

    async def newSession(self, params: Any) -> Any:
        """Handle ACP new session request."""
        self._session_id = f"sess_{uuid.uuid4().hex[:16]}"
        self._working_dir = params.cwd
        logger.info("Created session %s with cwd: %s", self._session_id, params.cwd)

        # Create the agent now that we have a working directory
        await self._ensure_agent()

        return self.acp.NewSessionResponse(sessionId=self._session_id, modes=None)

    async def loadSession(self, params: Any) -> Any | None:
        """Handle ACP load session request."""
        self._session_id = params.sessionId
        self._working_dir = params.cwd
        logger.info("Loaded session: %s", self._session_id)

        # Ensure agent is created
        await self._ensure_agent()

        return self.acp.LoadSessionResponse()

    async def setSessionMode(self, params: Any) -> Any | None:
        """Handle ACP set session mode request."""
        logger.info("Set session mode: %s", params.modeId)
        return self.acp.SetSessionModeResponse()

    async def setSessionModel(self, params: Any) -> Any | None:
        """Handle ACP set session model request."""
        logger.info("Set session model: %s", params.modelId)
        return self.acp.SetSessionModelResponse()

    async def prompt(self, params: Any) -> Any:
        """Handle ACP prompt request with streaming support."""
        # Extract text from prompt content blocks
        prompt_parts = []
        for block in params.prompt:
            if isinstance(block, self.acp.schema.TextContentBlock):
                prompt_parts.append(block.text)
            elif isinstance(block, self.acp.schema.EmbeddedResourceContentBlock):
                # Handle embedded context (file contents)
                resource = block.resource
                if isinstance(resource, self.acp.schema.TextResourceContents):
                    prompt_parts.append(f"\n### {resource.uri}\n```\n{resource.text}\n```\n")

        prompt_text = "\n".join(prompt_parts)

        if not prompt_text.strip():
            raise self.acp.RequestError.invalid_params({"reason": "No text in prompt"})

        logger.info("Processing prompt: %s", prompt_text[:100])

        # Ensure agent exists
        await self._ensure_agent()

        if self._agent is None:
            raise self.acp.RequestError.internal_error({"error": "Agent not initialized"})

        self._run_state = _RunState()

        try:
            await self._execute_prompt(prompt_text)
            return self.acp.PromptResponse(stopReason="end_turn")
        except asyncio.CancelledError:
            logger.info("Prompt cancelled")
            return self.acp.PromptResponse(stopReason="cancelled")
        except Exception as e:
            logger.exception("Error processing prompt:")
            raise self.acp.RequestError.internal_error({"error": str(e)}) from e
        finally:
            self._run_state = None

    async def cancel(self, params: Any) -> None:
        """Handle ACP cancel notification."""
        logger.info("Cancel for session: %s", params.sessionId)
        if self._run_state and not self._run_state.cancel_event.is_set():
            logger.info("Cancelling running prompt")
            self._run_state.cancel_event.set()

    async def extMethod(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Handle ACP extension method."""
        logger.warning("Unsupported extension method: %s", method)
        return {}

    async def extNotification(self, method: str, params: dict[str, Any]) -> None:
        """Handle ACP extension notification."""
        logger.warning("Unsupported extension notification: %s", method)

    async def _ensure_agent(self) -> None:
        """Ensure the agent is created and ready."""
        if self._agent is not None:
            return

        from deepagents_cli.agent import create_agent_with_config

        model = create_model()

        # Create tools list
        tools = [http_request, fetch_url]
        if settings.has_tavily:
            tools.append(web_search)

        # Create agent without sandbox (local execution)
        self._agent, self._backend = create_agent_with_config(
            model,
            self._assistant_id,
            tools,
            sandbox=None,
            sandbox_type=None,
        )

    async def _execute_prompt(self, prompt_text: str) -> None:
        """Execute a prompt and stream results via ACP."""
        if self._agent is None or self._run_state is None or self._session_id is None:
            return

        from langchain.agents.middleware.human_in_the_loop import (
            ApproveDecision,
            RejectDecision,
        )
        from langchain_core.messages import HumanMessage, ToolMessage
        from langgraph.types import Command, Interrupt
        from pydantic import TypeAdapter

        from deepagents_cli.execution import _HITL_REQUEST_ADAPTER

        config = {
            "configurable": {"thread_id": f"acp-{self._session_id}"},
            "metadata": {"assistant_id": self._assistant_id},
        }

        stream_input: dict | Command = {"messages": [{"role": "user", "content": prompt_text}]}
        pending_text = ""

        # Tool call buffer for streaming chunks
        tool_call_buffers: dict[str | int, dict] = {}

        while True:
            interrupt_occurred = False
            hitl_response: dict[str, Any] = {}
            pending_interrupts: dict[str, Any] = {}

            async for chunk in self._agent.astream(
                stream_input,
                stream_mode=["messages", "updates"],
                subgraphs=True,
                config=config,
            ):
                # Check for cancellation
                if self._run_state.cancel_event.is_set():
                    raise asyncio.CancelledError()

                if not isinstance(chunk, tuple) or len(chunk) != 3:
                    continue

                _namespace, stream_mode, data = chunk

                # Handle UPDATES stream - for interrupts
                if stream_mode == "updates":
                    if not isinstance(data, dict):
                        continue

                    if "__interrupt__" in data:
                        interrupts: list[Interrupt] = data["__interrupt__"]
                        for interrupt_obj in interrupts:
                            try:
                                validated_request = _HITL_REQUEST_ADAPTER.validate_python(
                                    interrupt_obj.value
                                )
                                pending_interrupts[interrupt_obj.id] = validated_request
                                interrupt_occurred = True
                            except Exception:
                                logger.exception("Invalid HITL request:")

                # Handle MESSAGES stream - for content
                elif stream_mode == "messages":
                    if not isinstance(data, tuple) or len(data) != 2:
                        continue

                    message, _metadata = data

                    if isinstance(message, ToolMessage):
                        # Handle tool result
                        await self._handle_tool_result(message)
                        continue

                    if not hasattr(message, "content_blocks"):
                        continue

                    # Process content blocks
                    for block in message.content_blocks:
                        block_type = block.get("type")

                        if block_type == "text":
                            text = block.get("text", "")
                            if text:
                                pending_text += text
                                # Stream text immediately
                                await self._send_text(text)

                        elif block_type == "reasoning":
                            reasoning = block.get("reasoning", "")
                            if reasoning:
                                await self._send_thinking(reasoning)

                        elif block_type in ("tool_call_chunk", "tool_call"):
                            await self._handle_tool_call_block(block, tool_call_buffers)

            # Handle interrupts (HITL)
            if interrupt_occurred and pending_interrupts:
                for interrupt_id, hitl_request in pending_interrupts.items():
                    decisions = []
                    for action_request in hitl_request["action_requests"]:
                        decision = await self._request_permission(action_request)
                        decisions.append(decision)
                    hitl_response[interrupt_id] = {"decisions": decisions}

                # Resume with decisions
                stream_input = Command(resume=hitl_response)
            else:
                break

    async def _send_text(self, text: str) -> None:
        """Send text chunk to client."""
        if not self._session_id:
            return

        await self._conn.sessionUpdate(
            self.acp.SessionNotification(
                sessionId=self._session_id,
                update=self.acp.schema.AgentMessageChunk(
                    content=self.acp.schema.TextContentBlock(type="text", text=text),
                    sessionUpdate="agent_message_chunk",
                ),
            )
        )

    async def _send_thinking(self, text: str) -> None:
        """Send thinking/reasoning content to client."""
        if not self._session_id:
            return

        await self._conn.sessionUpdate(
            self.acp.SessionNotification(
                sessionId=self._session_id,
                update=self.acp.schema.AgentThoughtChunk(
                    content=self.acp.schema.TextContentBlock(type="text", text=text),
                    sessionUpdate="agent_thought_chunk",
                ),
            )
        )

    async def _handle_tool_call_block(
        self, block: dict, buffers: dict[str | int, dict]
    ) -> None:
        """Handle a tool call or tool call chunk from the stream."""
        if not self._run_state or not self._session_id:
            return

        chunk_name = block.get("name")
        chunk_args = block.get("args")
        chunk_id = block.get("id")
        chunk_index = block.get("index")

        # Determine buffer key
        buffer_key: str | int
        if chunk_index is not None:
            buffer_key = chunk_index
        elif chunk_id is not None:
            buffer_key = chunk_id
        else:
            buffer_key = f"unknown-{len(buffers)}"

        buffer = buffers.setdefault(
            buffer_key,
            {"name": None, "id": None, "args": None, "args_parts": []},
        )

        if chunk_name:
            buffer["name"] = chunk_name
        if chunk_id:
            buffer["id"] = chunk_id

        if isinstance(chunk_args, dict):
            buffer["args"] = chunk_args
            buffer["args_parts"] = []
        elif isinstance(chunk_args, str):
            if chunk_args:
                parts: list[str] = buffer.setdefault("args_parts", [])
                if not parts or chunk_args != parts[-1]:
                    parts.append(chunk_args)
                buffer["args"] = "".join(parts)

        buffer_name = buffer.get("name")
        buffer_id = buffer.get("id")
        if buffer_name is None:
            return

        # Try to parse args
        parsed_args = buffer.get("args")
        if isinstance(parsed_args, str):
            if not parsed_args:
                return
            try:
                parsed_args = json.loads(parsed_args)
            except json.JSONDecodeError:
                return
        elif parsed_args is None:
            return

        if not isinstance(parsed_args, dict):
            parsed_args = {"value": parsed_args}

        # Check if we've already sent this tool call
        if buffer_id and buffer_id in self._run_state.displayed_tool_ids:
            return

        if buffer_id:
            self._run_state.displayed_tool_ids.add(buffer_id)
            state = _ToolCallState(buffer_id, buffer_name, parsed_args)
            self._run_state.tool_calls[buffer_id] = state

            # Send tool call start
            await self._conn.sessionUpdate(
                self.acp.SessionNotification(
                    sessionId=self._session_id,
                    update=self.acp.schema.ToolCallStart(
                        sessionUpdate="tool_call",
                        toolCallId=state.acp_tool_call_id,
                        title=state.get_title(),
                        status="in_progress",
                        kind=self._get_tool_kind(buffer_name),
                        content=[
                            self.acp.schema.ContentToolCallContent(
                                type="content",
                                content=self.acp.schema.TextContentBlock(
                                    type="text",
                                    text=json.dumps(parsed_args, indent=2),
                                ),
                            )
                        ],
                    ),
                )
            )

        buffers.pop(buffer_key, None)

    def _get_tool_kind(self, tool_name: str) -> str:
        """Map tool name to ACP tool kind."""
        kind_map = {
            "read_file": "read",
            "write_file": "edit",
            "edit_file": "edit",
            "ls": "read",
            "glob": "search",
            "grep": "search",
            "shell": "execute",
            "execute": "execute",
            "web_search": "fetch",
            "fetch_url": "fetch",
            "http_request": "fetch",
            "task": "other",
            "write_todos": "other",
        }
        return kind_map.get(tool_name, "other")

    async def _handle_tool_result(self, message: Any) -> None:
        """Handle a tool result message."""
        if not self._run_state or not self._session_id:
            return

        tool_call_id = getattr(message, "tool_call_id", None)
        if not tool_call_id:
            return

        state = self._run_state.tool_calls.pop(tool_call_id, None)
        if not state:
            return

        tool_status = getattr(message, "status", "success")
        is_error = tool_status != "success"

        await self._conn.sessionUpdate(
            self.acp.SessionNotification(
                sessionId=self._session_id,
                update=self.acp.schema.ToolCallProgress(
                    sessionUpdate="tool_call_update",
                    toolCallId=state.acp_tool_call_id,
                    status="failed" if is_error else "completed",
                ),
            )
        )

    async def _request_permission(self, action_request: dict) -> dict:
        """Request permission from the client for a tool action."""
        if not self._session_id:
            return {"type": "reject", "message": "No session"}

        tool_name = action_request.get("name", "unknown")
        description = action_request.get("description", "Tool action requires approval")

        # Create a unique tool call ID for this permission request
        tool_call_id = str(uuid.uuid4())

        permission_request = self.acp.RequestPermissionRequest(
            sessionId=self._session_id,
            toolCall=self.acp.schema.ToolCall(
                toolCallId=tool_call_id,
                title=f"Approve {tool_name}",
                content=[
                    self.acp.schema.ContentToolCallContent(
                        type="content",
                        content=self.acp.schema.TextContentBlock(
                            type="text",
                            text=description,
                        ),
                    ),
                ],
            ),
            options=[
                self.acp.schema.PermissionOption(
                    optionId="approve",
                    name="Approve",
                    kind="allow_once",
                ),
                self.acp.schema.PermissionOption(
                    optionId="reject",
                    name="Reject",
                    kind="reject_once",
                ),
            ],
        )

        try:
            response = await self._conn.requestPermission(permission_request)

            if isinstance(response.outcome, self.acp.schema.AllowedOutcome):
                if response.outcome.optionId == "approve":
                    return {"type": "approve"}
                return {"type": "reject", "message": "User rejected"}
            return {"type": "reject", "message": "User cancelled"}
        except Exception:
            logger.exception("Error requesting permission:")
            return {"type": "reject", "message": "Permission request failed"}


class ACPServer:
    """ACP server that runs deepagents-cli over stdio.

    This server implements the ACP protocol and can be used with
    ACP-compatible clients like Zed editor.
    """

    def __init__(self, assistant_id: str = "acp-agent") -> None:
        """Initialize the ACP server.

        Args:
            assistant_id: Agent identifier for memory storage
        """
        self.acp = _import_acp()
        self.assistant_id = assistant_id

    async def run(self) -> bool:
        """Run the ACP server on stdio.

        Returns:
            True if server ran successfully
        """
        logger.info("Starting ACP server on stdio")

        # Get stdio streams
        reader, writer = await self.acp.stdio_streams()

        # Create connection with agent factory
        _ = self.acp.AgentSideConnection(
            lambda conn: ACPAgent(conn),
            writer,
            reader,
        )

        logger.info("ACP server ready")

        # Keep running - connection handles everything
        await asyncio.Event().wait()

        return True


async def run_acp_server(assistant_id: str = "acp-agent") -> None:
    """Run the ACP server.

    This is the main entry point for running deepagents-cli in ACP mode.

    Args:
        assistant_id: Agent identifier for memory storage
    """
    # Configure logging to stderr (stdout is for ACP protocol)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler()],
    )
    # Redirect handler to stderr explicitly
    for handler in logging.root.handlers:
        handler.stream = __import__("sys").stderr

    server = ACPServer(assistant_id=assistant_id)
    await server.run()


__all__ = ["ACPAgent", "ACPServer", "ACPNotAvailable", "run_acp_server"]
