##############################################################
## text2pose - Application Entry Point
##
## Architecture: Main -> UI -> App -> Core
##############################################################

import streamlit as st
import argparse
import sys
import os 
import torch

# パス設定
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# --- HF_HOME ---
try:
    import text2pose.config as config
    os.environ["HF_HOME"] = "tools/huggingface_models"
except ImportError: pass

# --- Modules ---
from core.loader import ModelLoader
from front.session import StreamlitSession
from ui.sidebar import SidebarUI
from ui.chat import ChatUI

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Args ---
parser = argparse.ArgumentParser()
parser.add_argument('--retrieval_model', type=str, required=True)
parser.add_argument('--generative_model', type=str, required=True)
parser.add_argument('--checkpoint', default='best')
parser.add_argument('--n_retrieve', type=int, default=5)
parser.add_argument('--n_generate', type=int, default=5) 
try: args = parser.parse_args(sys.argv[1:])
except SystemExit: args = parser.parse_args()

def main():
    st.set_page_config(layout="wide", page_title="Text2Pose Chat")

    # 1. Core: システムリソースのロード
    @st.cache_resource
    def get_core_system(retrieval_path, generative_path, checkpoint):
        loader = ModelLoader(retrieval_path, generative_path, checkpoint, DEVICE)
        return loader.load()

    core = get_core_system(args.retrieval_model, args.generative_model, args.checkpoint)
    if not core.generative_model: st.stop()

    # 2. App: セッション初期化
    session = StreamlitSession(core.t_pose, DEVICE)
    # session.initialize()

    # 3. UI: 描画
    # Sidebar
    sidebar = SidebarUI(session, core)
    sidebar.render()

    # Main Chat Area
    chat_ui = ChatUI(session, core, args)
    chat_ui.render()

if __name__ == "__main__":
    main()
