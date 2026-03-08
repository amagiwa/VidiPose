"""
Streamlit component wrappers for 3D viewers.
"""
import streamlit as st
import streamlit.components.v1 as components
import os
import time

# Resolve component paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_path_glb = os.path.join(BASE_DIR, "viewer/glb")
_path_vrm = os.path.join(BASE_DIR, "viewer/vrm")

# Declare components
_glb_viewer = components.declare_component("glb_viewer", path=_path_glb)
_vrm_viewer = components.declare_component("vrm_viewer", path=_path_vrm)

def render_3d_viewer(mode, data_url, pose_json, vrm_url, height="300px", width="100%", key_suffix=""):
    """
    Wrapper to display appropriate viewer based on mode (SMPL/VRM).
    """
    # Generate unique key
    # unique_key = f"viewer_{time.time_ns()}_{key_suffix}"
    # Generate unique key (Deterministic based on content)
    # Prevents reloading on UI events, but allows reloading on Data change
    # ★ Optimization for VRM: Do NOT include pose_json in the key.
    # VRM viewer handles dynamic pose updates via props. Changing key forces full model reload (slow).
    # content_hash = hash(data_url) if data_url else hash(str(pose_json))
    if data_url:
        content_hash = hash(data_url) # GLB mode: Model itself changes
    else:
        content_hash = hash(vrm_url) # VRM mode: Model stays, only pose changes props
        
    unique_key = f"viewer_{key_suffix}_{content_hash}"
    
    # ensure unique_key is a valid string key (hash can be negative int)
    unique_key = unique_key.replace("-", "n")

    if mode == "smpl":
        if data_url:
            return _glb_viewer(
                model=data_url,
                height=height,
                width=width,
                points=[],
                key=unique_key
            )
        else:
            st.error("GLB Data Error")
            return None
            
    else: # VRM (Web)
        return _vrm_viewer(
            pose_data=pose_json,
            vrm_url=vrm_url,
            height=height,
            width=width,
            key=unique_key
        )
