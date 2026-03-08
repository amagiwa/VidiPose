"""
Session management for Streamlit application.
"""
import streamlit as st
import base64
import os
from app.state import InteractiveState, ChatMessage
from app.history import HistoryService, VRM_FILE

class StreamlitSession:
    """
    Wrapper mapping the pure Python InteractiveState to Streamlit's session_state.
    The UI layer (main.py) manipulates state through this class.
    """
    def __init__(self, t_pose, device):
        self.history_service = HistoryService(device)
        self.t_pose = t_pose
        
        # Initialization
        if 'app_state' not in st.session_state:
            # Load from history, or create default
            print("Initializing Session...")
            loaded_state = self.history_service.load()
            if loaded_state.current_pose == None:
                loaded_state.current_pose = t_pose
            
            # Base64 encode VRM file (Responsibility of the Front layer)
            if os.path.exists(VRM_FILE):
                try:
                    with open(VRM_FILE, "rb") as f:
                        b64 = base64.b64encode(f.read()).decode('utf-8')
                        loaded_state.user_vrm_url = f"data:application/octet-stream;base64,{b64}"
                except: pass
            
            # If no initial message
            if not loaded_state.messages:
                loaded_state.messages = [ChatMessage(
                    role="agent", 
                    id=0,
                    content="How can I help you?", 
                    results=[], 
                    selected_index=None
                ).to_dict()]

            st.session_state.app_state = loaded_state

    @property
    def state(self) -> InteractiveState:
        """Returns the current pure state object."""
        return st.session_state.app_state

    def save(self):
        """Persists the current state."""
        self.history_service.save(self.state)

    def clear(self):
        """Reset process."""
        self.history_service.clear()
        # Initialize and reassign state
        new_state = InteractiveState(current_pose=self.t_pose, current_caption="T-Pose")
        new_state.messages = [ChatMessage(
            role="agent", 
            id=0,
            content="History cleared.", 
            results=[], 
            selected_index=None
        ).to_dict()]
        # [{"role": "agent", "content": "History cleared.", "results": []}]
        st.session_state.app_state = new_state
    
    def save_vrm(self, uploaded_file):
        """Saves VRM file and updates State."""
        bytes_data = uploaded_file.getvalue()
        with open(VRM_FILE, "wb") as f:
            f.write(bytes_data)
        
        b64 = base64.b64encode(bytes_data).decode('utf-8')
        self.state.user_vrm_url = f"data:application/octet-stream;base64,{b64}"
        self.save()
