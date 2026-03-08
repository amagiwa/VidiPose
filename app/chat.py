"""
Chat Service for handling user interactions and LLM responses.
"""
import os
from agent import GeminiAgent
from .state import InteractiveState, ResultItem
import torch

class ChatService:
    """
    Service to bridge UI events and the Gemini Agent.
    """
    def __init__(self, state: InteractiveState, core, args):
        # Initialize agent only if API key is available
        self.agent = None
        self.state = state
        self.core = core
        self.args = args
        try:
            self.agent = GeminiAgent()
        except ValueError:
            print("Warning: Gemini Agent not initialized (API Key missing).")
        self.caption = ""

    def get_response(self, current_state: InteractiveState) -> object:
        """
        Get response from Agent.
        Returns PoseRequest object or similar structure with 'reply' and 'converted' fields.
        """
        current_message_id = current_state.current_message_id
        messages = current_state.messages

        # Find the latest Search query
        if not self.agent:
            # Mock object for fallback
            class FallbackResponse:
                def __init__(self, msg):
                    self.reply = msg
                    self.converted = ""
            return FallbackResponse("Gemini API Key is not configured.")

        try:
            # for msg in reversed(messages):
            #     if msg["role"] == "user" and msg["mode"] == "🔍 検索 (Search)":
            #         idx = msg["id"]
            #         messages = messages[idx:current_message_id+1]
            #         break
            # res = self.agent.generate_response(messages)
            # Context Building
            chat_history = self._build_history(messages, current_message_id, current_state)
            
            res = self.agent.generate_response(chat_history)
            print(res)
            self.caption = res.caption
            return res
        except Exception as e:
            class ErrorResponse:
                def __init__(self, msg):
                    self.reply = msg
                    self.converted = ""
            return ErrorResponse(f"Error communicating with Gemini: {str(e)}")

    def _build_history(self, messages: list, current_id: int, state: InteractiveState) -> list:
        """
        Constructs the conversation history for the agent.
        - Filters relevant messages based on mode continuity.
        - Injects system context (Current Caption, Mode).
        """
        relevant_msgs = []
        
        # 1. Reverse traversal to collect relevant history
        # We start from the current message (User's latest input)
        # Assuming messages are sorted by ID, but let's be safe and use current_id
        
        # Determine the slice ending at current_id
        history_slice = []
        for msg in messages:
            if msg["id"] <= current_id:
                history_slice.append(msg)
            else:
                break # Future messages (if any) are ignored
        
        # Filter logic
        # - If in Generate Mode: We want continuity from the last Search or Generate.
        # - If in Search Mode: This usually starts a fresh context, BUT user might reference previous.
        #   Let's keep it simple: Look back until we hit a "Search" query that isn't the current one?
        #   Actually, simplicity is key. Let's precise:
        
        current_mode = state.action_mode
        collected = []
        
        for msg in reversed(history_slice):
            collected.insert(0, msg)
            # Stop condition example: 
            # If we are in Search mode, maybe we don't need previous generation talk?
            # For now, let's keep all history to allow "Refine the previous result" even in search?
            # The User Request was: "Pass history from the point of Search"
            if msg["role"] == "user" and msg.get("mode") == "🔍 Search" and len(collected) > 1:
                # If we found a *previous* search query (not the one we just added if we are currently searching),
                # maybe stop there?
                # User's logic in previous code was: "Find the latest Search and start there".
                # Let's respect that "Anchor" concept.
                break

        # 2. State Injection
        # Improve the latest user message with Context info
        if collected and collected[-1]["role"] == "user":
            last_msg = collected[-1].copy() # Shallow copy to not mutate state
            
            context_str = f"\n\n[System Context]\nCurrent Mode: {current_mode}\nCurrent Pose Caption: '{state.current_caption}'\nViewer: {state.viewer_mode}"
            last_msg["content"] += context_str
            
            collected[-1] = last_msg
            
        return collected

    def process_prompt(self, prompt):
        results = []
        if self.state.action_mode == "🔍 Search":
            with torch.no_grad():
                tf = self.core.retrieval_model.encode_raw_text(prompt)
                scores = tf.view(1, -1).mm(self.core.poses_features.t())[0]
                _, idxs = scores.sort(descending=True)
                top_ids = [self.core.pose_dataIDs[i] for i in idxs[:self.args.n_retrieve]]
                for pid in top_ids:
                    info = self.core.dataID_2_pose_info[str(pid)]
                    import text2pose.utils as utils # Allow local import here
                    loaded = utils.get_pose_data_from_file(info)
                    pt = loaded.float().view(1, -1).to(self.core.body_model.f.device)
                    # desc = self.core.captions.get(pid, ["No desc"])[0]
                    # print(self.core.captions)
                    res = ResultItem(
                        pose=pt,
                        pose_idx=pid,
                        caption=self.caption
                    )
                    results.append(res)
        else:
            base = self.state.current_pose
            with torch.no_grad():
                out = self.core.generative_model.sample_str_nposes(base, prompt, n=self.args.n_generate)
                for i in range(self.args.n_generate):
                    pd = out['pose_body'][0, i].view(1, -1)
                    res = ResultItem(
                        pose=pd,
                        pose_idx=i,
                        caption=self.caption,
                    )
                    results.append(res)
        return results


    # Legacy function
    def process_user_message(self, state: InteractiveState, user_input: str):
        """
        Process a user message: update state, call agent, update state with response.
        """
        if not user_input.strip():
            return

        # 1. Update state with user message
        state.add_user_message(user_input)

        # 2. Call agent if available
        if self.agent:
            try:
                # Prepare history for the agent (all messages including the new one)
                # The agent expects a list of dicts with 'role' and 'content'
                # Our state.messages already matches this structure mostly, 
                # but we might need to filter out 'results' or other metadata if the agent wrapper is strict.
                # However, our GeminiAgent._convert_history handles basic keys.
                
                # We need to pass the FULL conversation including the latest user message
                # state.messages includes the latest user message now.
                response_text = self.agent.generate_response(state.messages)
                print(response_text)
                
                # 3. Add agent response to state
                # Check if it's a structured response (PoseRequest) or a fallback string
                message_content = ""
                if hasattr(response_text, 'reply'):
                    message_content = response_text.reply
                    # Optional: Store the technical prompt in metadata if needed
                    # state.last_technical_prompt = response_text.converted 
                else:
                    message_content = str(response_text)

                state.add_agent_message(message_content)
                
            except Exception as e:
                error_msg = f"Error communicating with Gemini: {str(e)}"
                state.add_agent_message(error_msg)
        else:
            state.add_agent_message("Gemini API Key is not configured. Please set GOOGLE_API_KEY environment variable.")
