"""
Chat UI component for Text2Pose interaction.
"""
import streamlit as st
import torch
import time
from core.converters import get_glb_url
from .components import render_3d_viewer
from app.chat import ChatService

class ChatUI:
    def __init__(self, session, core, args):
        self.session = session
        self.state = session.state
        self.core = core
        self.args = args
        
        # Initialize Agent Service
        self.chat_service = ChatService(self.state, self.core, self.args)

    def render(self):
        # Prioritize expanded view if active
        if self.state.is_expanded:
            self._render_expanded()
            return

        st.title("Chat Workspace")
        self._render_history()
        self._render_input()

    def _render_expanded(self):
        st.title("🔍 Expanded View")
        if st.button("🔙 もどる", type="primary"):
            self.state.is_expanded = False
            st.rerun()
        
        # Prepare data
        current_url = None
        pose_json = None
        if self.state.viewer_mode == "smpl":
            # if not self.state.current_preview_glb:
            #     glb_bytes = self.core.converter.to_glb(self.state.current_pose)
            #     self.state.current_preview_glb = get_glb_url(glb_bytes)
            # current_url = self.state.current_preview_glb
            current_glb = self.core.converter.to_glb(self.state.current_pose)
            current_url = get_glb_url(current_glb)
        else:
            # if not self.state.current_preview_vrm:
            #     self.state.current_preview_vrm = self.core.converter.to_vrm_rotations(self.state.current_pose)
            # pose_json = self.state.current_preview_vrm
            pose_json = self.core.converter.to_vrm_rotations(self.state.current_pose)

        render_3d_viewer(
            mode=self.state.viewer_mode,
            data_url=current_url,
            pose_json=pose_json,
            vrm_url=self.state.user_vrm_url,
            height="700px",
            key_suffix="expanded"
        )

    # msg_idxはmessagesから取得に変更したい
    def _render_history(self):
        for msg_idx, msg in enumerate(self.state.messages):
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                
                if msg.get("results"):
                    self._render_results(msg, msg_idx)

    def _render_results(self, msg, msg_idx):
        sel_idx = msg.get("selected_index")
        
        # If selected
        if sel_idx is not None:
            if 0 <= sel_idx < len(msg["results"]):
                res = msg["results"][0] if len(msg["results"])==1 else msg["results"][sel_idx]
                st.success(f"✅ {res['caption']}")
                if st.button("↩️ ロールバック", key=f"rb_{msg_idx}"):
                    # self.state.update_pose(res['pose'], f"Rollback: {msg['content']}")
                    self.state.update_pose(res['pose'], f"{res['caption']}")
                    # self.state.current_message_id = msg["id"]
                    # Linear History: We do NOT rewind current_message_id. 
                    # The next message will simply append to the end.
                    self.session.save()
                    st.toast(f"State rolled back to: {msg['content']}")
                    st.rerun()
            return

        # If not selected (List view)
        cols = st.columns(len(msg["results"]))
        for i, res in enumerate(msg["results"]):
            with cols[i]:
                self._render_preview(res, msg_idx, i)

    def _render_preview(self, res, msg_idx, i):
        # Render preview
        if self.state.viewer_mode == "smpl":
            # Cache check
            # if not res.get("preview_glb"):
            #     res["preview_glb"] = get_glb_url(self.core.converter.to_glb(res['pose']))
            
            # m_url = res["preview_glb"]
            m_url = get_glb_url(self.core.converter.to_glb(res['pose']))
            render_3d_viewer(self.state.viewer_mode, m_url, None, None, height="200px", key_suffix=f"hist_{msg_idx}_{i}")
        else:
            # Cache check
            # if not res.get("preview_vrm"):
            #     res["preview_vrm"] = self.core.converter.to_vrm_rotations(res['pose'])
            
            # p_json = res["preview_vrm"]
            # Use default VRM for history preview
            p_json = self.core.converter.to_vrm_rotations(res['pose'])
            render_3d_viewer(self.state.viewer_mode, None, p_json, self.state.user_vrm_url, height="200px", key_suffix=f"hist_{msg_idx}_{i}")

        if st.button("選択", key=f"ap_{msg_idx}_{i}"):
            # self.state.update_pose(res['pose'], f"{self.state.messages[msg_idx]['content']} ({res['caption']})")
            self.state.update_pose(res['pose'], f"{res['caption']}")
            
            # Prune results: Keep only the selected one, discard others to save history space
            self.state.messages[msg_idx]["results"] = [res]
            self.state.messages[msg_idx]["selected_index"] = 0
            
            self.session.save()
            st.rerun()

    def _render_input(self):
        ph = "どのようなポーズを探しますか？"if self.state.action_mode=="🔍 Search" else "ポーズを修正します"
        
        if prompt := st.chat_input(ph):
            # 1. State update & User UI
            self.state.add_user_message(prompt)
            # self.session.save()
            
            # results = self._process_prompt(prompt)

            # resp_text = f"結果: '{prompt}'"
            # self.state.add_assistant_message(resp_text, results)

            # ここが追加部分
            ##########################################
            with st.chat_message("user"):
                st.write(prompt)
            
            # 2. Agent Interaction
            reply = ""
            converted_prompt = prompt # Fallback
            
            with st.chat_message("agent"):
                placeholder = st.empty()
                placeholder.markdown("Thinking...")
                
                # Call Gemini via ChatService
                response_obj = self.chat_service.get_response(self.state)
                
                reply = response_obj.reply
                converted_prompt = getattr(response_obj, 'converted', prompt)
                if not converted_prompt: converted_prompt = prompt

                # Simulate Streaming
                disp_text = ""
                for char in reply:
                    disp_text += char
                    placeholder.markdown(disp_text + "▌")
                    time.sleep(0.01) # fast typing
                placeholder.markdown(reply)

            # 3. Search / Generation Logic (using technical prompt)
            results = self.chat_service.process_prompt(converted_prompt)
            
            # 4. Save to State
            self.state.add_agent_message(reply, results)
            ##########################################

            self.session.save()
            st.rerun()
