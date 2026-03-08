"""
History management service.
"""
import json
import os
import torch
from .state import InteractiveState, ResultItem

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(BASE_DIR, "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

HISTORY_FILE = os.path.join(CACHE_DIR, "history.json")
VRM_FILE = os.path.join(CACHE_DIR, "avatar.vrm")

class HistoryService:
    """
    Service for persisting history using pure Python logic.
    """
    def __init__(self, device):
        self.device = device

    def _tensor_to_list(self, data):
        if isinstance(data, torch.Tensor):
            return data.detach().cpu().tolist()
        return data

    def _list_to_tensor(self, data):
        if data is None: return None
        return torch.tensor(data).float().view(1, -1).to(self.device)

    def save(self, state: InteractiveState):
        """Persists the InteractiveState object to JSON."""
        
        # 1. Serialize messages
        serializable_messages = []
        for msg in state.messages:
            msg_copy = msg.copy()
            if "results" in msg_copy and msg_copy["results"]:
                # Serialize results (Convert Tensors to Lists)
                # The "cleanup" (deleting old unselected results) is already handled in state.py
                new_results = []
                for res in msg_copy["results"]:
                    # res is a dict here (because stored as dict in state)
                    if isinstance(res, dict):
                        # Ensure we don't mutate the original dict in the shallow copy
                        r_copy = res.copy()
                        if "pose" in r_copy:
                            r_copy["pose"] = self._tensor_to_list(r_copy["pose"])
                        new_results.append(r_copy)
                    # If it happens to be an object (legacy), handle it? Unlikely.
                
                msg_copy["results"] = new_results
                
            serializable_messages.append(msg_copy)

        # 2. Construct save data
        save_data = {
            "config": {
                "viewer_mode": state.viewer_mode,
                "has_custom_avatar": os.path.exists(VRM_FILE)
            },
            "current_state": {
                "pose": self._tensor_to_list(state.current_pose),
                "caption": state.current_caption
            },
            "messages": serializable_messages
        }

        try:
            with open(HISTORY_FILE, "w", encoding='utf-8') as f:
                json.dump(save_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"History Save Error: {e}")

    def load(self) -> InteractiveState:
        """Restores and returns InteractiveState from JSON."""
        state = InteractiveState()
        
        # Default initialization if needed
        # state.current_pose = default_pose
        
        if not os.path.exists(HISTORY_FILE):
            # Return default state if file doesn't exist
            return state
            
        try:
            with open(HISTORY_FILE, "r", encoding='utf-8') as f:
                data = json.load(f)
            
            # Compatibility check
            if isinstance(data, list): return state 

            config = data.get("config", {})
            current = data.get("current_state", {})
            messages = data.get("messages", [])

            # Restore state
            if current and current.get("pose"):
                state.current_pose = self._list_to_tensor(current["pose"])
                state.current_caption = current.get("caption", "Loaded Pose")
            
            state.viewer_mode = config.get("viewer_mode", "smpl")
            
            # Note: VRM binary loading is handled in the Front layer.
            # Here we only check path existence for config consistency.

            # Restore messages
            for msg in messages:
                if "results" in msg and msg["results"]:
                    for res in msg["results"]:
                        res["pose"] = self._list_to_tensor(res["pose"])
            state.messages = messages

        except Exception as e:
            print(f"History Load Error: {e}")
        
        return state

    def clear(self):
        """Removes the history file."""
        if os.path.exists(VRM_FILE):
            try: os.remove(VRM_FILE)
            except: pass
        
        # Create empty dictionary file
        try:
            with open(HISTORY_FILE, "w", encoding='utf-8') as f:
                json.dump({}, f)
        except: pass
