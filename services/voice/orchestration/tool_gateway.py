"""Typed, permission-checked, timeout-bounded Tool Gateway with audit logging."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Optional

from services.voice.session.session_context import VoiceSessionContext

logger = logging.getLogger(__name__)

ToolHandler = Callable[[VoiceSessionContext, Dict[str, Any]], Awaitable[Dict[str, Any]]]


@dataclass
class ToolDefinition:
    name: str
    description: str
    input_schema: Dict[str, Any]
    permission: str
    handler: ToolHandler
    requires_confirmation: bool = False
    timeout_seconds: float = 5.0


class ToolGateway:
    """Validates tool existence, session permissions, timeouts, and audits execution."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def list_schemas(self, session: VoiceSessionContext) -> list[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            }
            for t in self._tools.values()
            if t.permission in session.permissions
        ]

    async def execute(
        self,
        session: VoiceSessionContext,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        tool = self._tools.get(name)
        if tool is None:
            logger.warning("[ToolGateway] unknown tool=%s tenant=%s session=%s", name, session.tenant_id, session.session_id)
            return {"status": "error", "error": f"Unknown tool: {name}"}
        if tool.permission not in session.permissions:
            logger.warning(
                "[ToolGateway] forbidden tool=%s perm=%s tenant=%s domain=%s session=%s",
                name,
                tool.permission,
                session.tenant_id,
                session.domain_id,
                session.session_id,
            )
            return {"status": "forbidden", "error": f"Missing permission: {tool.permission}"}
        try:
            result = await asyncio.wait_for(
                tool.handler(session, arguments or {}),
                timeout=tool.timeout_seconds,
            )
            logger.info(
                "[ToolGateway] ok tool=%s tenant=%s domain=%s session=%s",
                name,
                session.tenant_id,
                session.domain_id,
                session.session_id,
            )
            return result
        except asyncio.TimeoutError:
            logger.warning(
                "[ToolGateway] timeout tool=%s timeout=%.2fs tenant=%s session=%s",
                name,
                tool.timeout_seconds,
                session.tenant_id,
                session.session_id,
            )
            return {"status": "timeout", "error": f"Tool timed out after {tool.timeout_seconds}s"}
        except Exception as exc:
            logger.warning(
                "[ToolGateway] error tool=%s tenant=%s session=%s err=%s",
                name,
                session.tenant_id,
                session.session_id,
                exc,
            )
            return {"status": "error", "error": "Tool execution failed"}
