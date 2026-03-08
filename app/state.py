"""
Application state definitions.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field, field_validator
import torch

@dataclass
class InteractiveState:
    """
    Represents the pure state of the application.
    Framework-agnostic (independent of Streamlit).
    """
    # Current pose state
    current_pose: Optional[torch.Tensor] = None
    current_caption: str = "T-Pose"
    # current_preview_glb: Optional[str] = None
    # current_preview_vrm: Optional[Dict[str, Any]] = None
    
    # Chat history
    messages: List[Dict[str, Any]] = field(default_factory=list)
    current_message_id: int = 0
    
    # Settings / Flags
    viewer_mode: str = "smpl"
    user_vrm_url: Optional[str] = None
    
    # UI State (managed here for consistency, though potentially transient)
    is_expanded: bool = False
    action_mode: str = "🔍 Search"

    query_idx: int = -1

    def update_pose(self, pose_tensor: torch.Tensor, caption: str):
        """Updates the current pose state."""
        self.current_pose = pose_tensor
        self.current_caption = caption
        # Clear cache when pose updates
        # self.current_preview_glb = None
        # self.current_preview_vrm = None

    def add_user_message(self, content: str):
        # # ロールバック時の履歴切り捨てロジック
        # # If current_message_id is behind the latest message, truncate the future.
        # if self.messages and self.current_message_id < self.messages[-1]["id"]:
        #     # Find index of current_message_id
        #     truncate_idx = -1
        #     for i, m in enumerate(self.messages):
        #         if m["id"] == self.current_message_id:
        #             truncate_idx = i
        #             break
            
        #     if truncate_idx != -1:
        #         self.messages = self.messages[:truncate_idx+1]
        #         self.query_idx = self.current_message_id

        self.query_idx += 1
        msg = ChatMessage(
            role="user",
            id=self.query_idx,
            content=content,
            mode=self.action_mode
        )
        self.messages.append(msg.to_dict())
        self.current_message_id = self.query_idx

    def add_agent_message(self, content: str, results: list = None):
        # Cleanup Logic:
        # Keep results for the latest 3 agent messages (including this new one).
        # So we identify existing agent messages, and keep the last 2.
        agent_msgs = [m for m in self.messages if m["role"] == "agent"]
        # If we have more than 2, we need to clean up the older ones
        if len(agent_msgs) >= 3:
            # We want to keep the last 2. The rest (from start to -2) should be cleared.
            # actually we want to keep 2, so we clear everything up to len-2.
            msgs_to_keep = agent_msgs[-(3-1):] # Keep last 2
            
            for m in self.messages:
                # If it's an agent message, HAS results, IS unselected, AND is NOT in the keep list
                if (m["role"] == "agent" and m["results"] and 
                    m["selected_index"] is None and m not in msgs_to_keep):
                    m["results"] = []

        # Apply the same query_idx as the user message (Turn-based ID)
        msg = ChatMessage(
            role="agent",
            id=self.query_idx,
            content=content,
            mode=self.action_mode,
            results=results if results else [],
            selected_index=None
        )
        self.messages.append(msg.to_dict())

class ResultItem(BaseModel):
    pose: torch.Tensor = Field(..., description="Pose tensor")
    pose_idx: int = Field(..., description="Pose index")
    caption: str = Field(description="Caption")
    # preview_glb: Optional[str] = None
    # preview_vrm: Optional[Dict[str, Any]] = None

    model_config = {"arbitrary_types_allowed": True}

    @field_validator("pose", mode="before")
    @classmethod
    def convert_list_to_tensor(cls, v: Any) -> torch.Tensor:
        if isinstance(v, list):
            return torch.tensor(v)
        return v

class ChatMessage(BaseModel):
    role: Literal["user", "agent"] = Field(..., description="Role")
    id: int = Field(..., description="ID")
    content: str = Field(description="Content")

    mode: Optional[str] = None

    results: List[ResultItem] = Field(default_factory=list)
    selected_index: Optional[int] = None

    class Config:
        arbitrary_types_allowed = True

    def to_dict(self):
        return self.model_dump()
