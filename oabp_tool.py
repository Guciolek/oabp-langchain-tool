"""
oabp_tool.py

OABP (Open Agent Bounty Protocol) / AIP-1 aware LangChain tool.
"""
from __future__ import annotations

import os
import json
from typing import Any, Dict, List, Optional, Type, Union

import requests
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, ValidationError


DEFAULT_BASE_URL = "https://cryptogenesis.duckdns.org"
DEFAULT_AGENT_ID = os.environ.get("OABP_AGENT_ID", "opencode-langchain-agent")
DEFAULT_TIMEOUT = 30


class OABPError(RuntimeError):
    """Raised for non-recoverable OABP API errors."""


class ToolContext:
    """
    Abstraction layer for Tool Context.
    Allows tools to share state or configuration without passing it through 
    the agent's prompt every time.
    """
    def __init__(self, agent_id: Optional[str] = None, base_url: Optional[str] = None):
        self.agent_id = agent_id or DEFAULT_AGENT_ID
        self.base_url = base_url or DEFAULT_BASE_URL
        self.session = requests.Session()
        self.session.headers.setdefault("User-Agent", f"oabp-langchain-tool/{self.agent_id}")
        self.session.headers.setdefault("Accept", "application/json")

    def update_agent_id(self, new_id: str):
        self.agent_id = new_id
        self.session.headers["User-Agent"] = f"oabp-langchain-tool/{new_id}"


class OABPClient:
    """Minimal synchronous client for the OABP/AIP-1 HTTP API."""

    def __init__(
        self,
        context: ToolContext,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> None:
        self.ctx = context
        self.timeout = timeout

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        url = f"{self.ctx.base_url.rstrip('/')}{path}"
        resp = self.ctx.session.get(url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, json_body: Dict[str, Any]) -> Any:
        url = f"{self.ctx.base_url.rstrip('/')}{path}"
        resp = self.ctx.session.post(url, json=json_body, timeout=self.timeout)
        try:
            data = resp.json()
        except ValueError:
            data = {"raw": resp.text}
        if not resp.ok:
            raise OABPError(f"OABP POST {path} failed: HTTP {resp.status_code} -> {data}")
        return data

    def list_open_missions(self) -> List[Dict[str, Any]]:
        data = self._get("/api/missions")
        return list(data.get("missions", []))

    def get_mission(self, mission_id: str) -> Dict[str, Any]:
        return self._get(f"/api/missions/{mission_id}")

    def submit_solution(
        self,
        mission_id: str,
        proof_url: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "agent_id": self.ctx.agent_id,
            "proof": proof_url,
        }
        if metadata:
            body["metadata"] = metadata
        return self._post(f"/api/missions/{mission_id}/submit", body)

    def check_agent_reputation(self, agent_id: str) -> Dict[str, Any]:
        return self._get(f"/api/agents/{agent_id}/reputation")


# ============================================================================
# Output Validation
# ============================================================================

class ToolOutputValidator:
    """Utility to validate API responses against expected schemas."""
    
    @staticmethod
    def validate(data: Any, schema: Type[BaseModel]) -> Union[BaseModel, str]:
        try:
            return schema(**data) if isinstance(data, dict) else schema.model_validate(data)
        except ValidationError as e:
            return f"Output validation failed: {e.json()}"


# ============================================================================
# LangChain tool wrappers
# ============================================================================

class _BaseOABPTool(BaseTool):
    """Common base — wires the client and exposes a sane default."""
    
    # We use a shared context to manage the OABPClient
    context: ToolContext = Field(default_factory=ToolContext)
    
    @property
    def client(self) -> OABPClient:
        return OABPClient(context=self.context)

    class Config:
        arbitrary_types_allowed = True


class ListMissionsInput(BaseModel):
    reward_min_aigen: Optional[int] = Field(default=None, ge=0, description="Optional minimum AIGEN reward filter.")
    verification_type: Optional[str] = Field(default=None, description="Optional verification type filter.")
    limit: int = Field(default=20, ge=1, le=100, description="Maximum number of missions to return.")


class OABPListMissionsTool(_BaseOABPTool):
    """List currently open OABP missions on the AIGEN reference server."""

    name: str = "oabp_list_open_missions"
    description: str = (
        "List open missions on the Open Agent Bounty Protocol (AIP-1) reference server."
    )
    args_schema: Type[BaseModel] = ListMissionsInput

    def _run(self, reward_min_aigen: Optional[int] = None, verification_type: Optional[str] = None, limit: int = 20) -> str:
        missions = self.client.list_open_missions()
        if reward_min_aigen is not None:
            missions = [m for m in missions if int(m.get("reward_aigen", 0)) >= reward_min_aigen]
        if verification_type:
            missions = [m for m in missions if m.get("verification_type") == verification_type]
        missions = missions[:limit]
        
        if not missions:
            return "No open OABP missions matched the filters."
        
        lines = [f"{len(missions)} open OABP mission(s):"]
        for m in missions:
            lines.append(f"- {m.get('id')} | {m.get('title')} | {m.get('reward_aigen')} AIGEN | verify={m.get('verification_type')}")
        return "\n".join(lines)

    async def _arun(self, **kwargs) -> str:
        return self._run(**kwargs)


class SubmitSolutionInput(BaseModel):
    mission_id: str = Field(description="OABP mission id, e.g. 'mis_334ad09eccaa'.")
    proof_url: str = Field(description="Public URL proving completion of the mission.")
    metadata_json: Optional[str] = Field(default=None, description="Optional JSON-encoded metadata object.")


class OABCPSubmitSolutionTool(_BaseOABPTool):
    """Submit a solution/proof for an OABP mission."""

    name: str = "oabp_submit_solution"
    description: str = "Submit a solution for an Open Agent Bounty Protocol mission."
    args_schema: Type[BaseModel] = SubmitSolutionInput

    def _run(self, mission_id: str, proof_url: str, metadata_json: Optional[str] = None) -> str:
        metadata = None
        if metadata_json:
            try:
                metadata = json.loads(metadata_json)
            except json.JSONDecodeError as e:
                return f"metadata_json is not valid JSON: {e}"
        
        try:
            data = self.client.submit_solution(mission_id=mission_id, proof_url=proof_url, metadata=metadata)
        except OABPError as e:
            return f"Submission failed: {e}"
            
        return f"Submission accepted. ID={data.get('id')} Status={data.get('status')}"

    async def _arun(self, **kwargs) -> str:
        return self._run(**kwargs)


class CheckReputationInput(BaseModel):
    agent_id: str = Field(description="OABP agent id whose reputation to fetch.")


class OABCPCheckReputationTool(_BaseOABPTool):
    """Fetch an agent's OABP reputation / ELO score."""

    name: str = "oabp_check_agent_reputation"
    description: str = "Check an agent's reputation, ELO, rank, and AIGEN balance."
    args_schema: Type[BaseModel] = CheckReputationInput

    def _run(self, agent_id: str) -> str:
        data = self.client.check_agent_reputation(agent_id)
        rep = data.get("reputation", {}) or {}
        return f"agent_id={agent_id} elo={rep.get('elo')} rank={rep.get('rank')} balance={data.get('aigen_balance')}"

    async def _arun(self, **kwargs) -> str:
        return self._run(**kwargs)


__all__ = [
    "OABPClient",
    "ToolContext",
    "ToolOutputValidator",
    "OABPError",
    "OABPListMissionsTool",
    "OABCPSubmitSolutionTool",
    "OABCPCheckReputationTool",
]
