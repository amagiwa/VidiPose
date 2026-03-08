"""
Model and data loading utilities.
"""
import torch
import os
import sys
import nltk

# Text2Pose imports
import text2pose.demo as demo
import text2pose.utils as utils
import text2pose.data as data
from text2pose.retrieval.evaluate_retrieval import load_model as load_retrieval_model
from text2pose.generative_B.evaluate_generative_B import load_model as load_generative_model
from transformers import AutoModel

# Converter imports
from .converters import SMPLConverter

# Config imports (try-except for sys.path hack if needed)
try:
    import text2pose.config as config
except ImportError:
    pass # Assumes path is set in main.py


class ModelLoader:
    """
    Loads and manages models and data for the entire application.
    Encapsulates complex initialization steps (BERT check, BodyModel sharing, index creation).
    """
    def __init__(self, retrieval_path, generative_path, checkpoint, device):
        self.retrieval_path = retrieval_path
        self.generative_path = generative_path
        self.checkpoint = checkpoint
        self.device = device
        
        self.retrieval_model = None
        self.generative_model = None
        self.body_model = None
        self.t_pose = None
        self.pose_dataIDs = None
        self.poses_features = None
        self.dataID_2_pose_info = None
        self.captions = None
        
        # ★ Field to hold converter
        self.converter = None

    def load(self):
        try: nltk.data.find('tokenizers/punkt')
        except LookupError: 
            nltk.download('punkt')
        try: AutoModel.from_pretrained(
            "distilbert-base-uncased", 
            cache_dir=os.path.join(config.TRANSFORMER_CACHE_DIR, "hub"), 
            force_download=False
            )
        except Exception as e:
            print(f"Warning: BERT download check failed: {e}")

        # ... (Model loading process) ...
        print("Loading Models...")
        self.retrieval_model, _, self.body_model = demo.setup_models(
            [self.retrieval_path], self.checkpoint, load_retrieval_model
        )
        self.retrieval_model = self.retrieval_model[0]
        
        self.generative_model, _, _ = demo.setup_models(
            [self.generative_path], self.checkpoint, load_generative_model
        )
        self.generative_model = self.generative_model[0]
        
        # ... (Search data loading process) ...
        data_version_annotations = "posescript-H2"
        data_version_poses_collection = "posescript-A2"
        self.dataID_2_pose_info, self.captions = demo.setup_posescript_data(data_version_annotations)
        self.pose_dataIDs, self.poses_features = demo.precompute_posescript_pose_features(
            data_version_poses_collection, 'test', self.retrieval_model
        )

        model_device = self.body_model.f.device
        self.t_pose = data.T_POSE.view(1, -1).to(model_device)

        # ★ Initialize Converter (Dependency Injection)
        # Deciding here that this system uses SMPL
        self.converter = SMPLConverter(self.body_model, self.device)

        return self
