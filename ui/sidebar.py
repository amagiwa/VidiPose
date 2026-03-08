"""
Sidebar UI component handling viewer controls and download options.
"""
import streamlit as st
import base64
import time
from core.converters import get_glb_url
from app.history import VRM_FILE
from .components import render_3d_viewer

class SidebarUI:
    def __init__(self, session, core):
        self.session = session
        self.state = session.state
        self.core = core

    def render(self):
        with st.sidebar:
            st.header("**Vidi**")
            st.subheader("Settings")
            self._render_mode_switch()
            self._render_settings()
            self._render_viewer()
            self._render_info()
            self._render_downloads()
            
            # st.divider()
            # self._render_settings()

    def _render_mode_switch(self):
        new_mode = st.radio(
            "View Mode:", 
            ["smpl", "vrm"], 
            horizontal=True,
            index=0 if self.state.viewer_mode == "smpl" else 1,
            key="vm_radio"
        )
        if new_mode != self.state.viewer_mode:
            self.state.viewer_mode = new_mode
            self.session.save()
            st.rerun()

    def _render_viewer(self):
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
            # VRM Upload logic
            uploaded_vrm = st.file_uploader("Upload Avatar (.vrm)", type=["vrm"])
            if uploaded_vrm:
                self.session.save_vrm(uploaded_vrm)
                st.rerun()
            # if not self.state.current_preview_vrm:
            #     self.state.current_preview_vrm = self.core.converter.to_vrm_rotations(self.state.current_pose)
            # pose_json = self.state.current_preview_vrm
            pose_json = self.core.converter.to_vrm_rotations(self.state.current_pose)

        # Render
        render_3d_viewer(
            mode=self.state.viewer_mode,
            data_url=current_url,
            pose_json=pose_json,
            vrm_url=self.state.user_vrm_url,
            height="300px",
            key_suffix="sidebar"
        )

        # 拡大ボタン
        if st.button("🔍 Expand View", use_container_width=True):
            self.state.is_expanded = True
            st.rerun()

    def _render_info(self):
        st.info(f"**Statement:** {self.state.current_caption}")

    def _render_downloads(self):
        c1, c2 = st.columns(2)
        with c1:
            glb_dl = self.core.converter.to_glb(self.state.current_pose)
            if glb_dl: 
                st.download_button("💾 .glb", glb_dl, "pose.glb", "model/gltf-binary", use_container_width=True)
        with c2:
            bvh_dl = self.core.converter.to_bvh(self.state.current_pose)
            if bvh_dl: 
                st.download_button("🏃 .bvh", bvh_dl, "pose.bvh", "text/plain", use_container_width=True)
        st.write("")
        st.divider()
        if st.button("🗑️ Clear History", type="secondary", use_container_width=True):
            self.session.clear()
            st.rerun()

    def _render_settings(self):
        self.state.action_mode = st.radio(
            "Interact Mode:", 
            ["🔍 Search", "✨ Generate"], 
            index=0 if self.state.action_mode == "🔍 Search" else 1, 
            key="am_radio"
        )
