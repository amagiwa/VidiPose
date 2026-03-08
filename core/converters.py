"""
Pose conversion logic (SMPL, BVH, VRM).
"""
import torch
import numpy as np
import trimesh
import base64
from scipy.spatial.transform import Rotation as R
from .abstract import PoseConverter
from .bvh_to_vrma import bvh_to_vrma


# Helper functions
def get_glb_url(glb_bytes):
    if glb_bytes is None: return None
    b64_string = base64.b64encode(glb_bytes).decode('utf-8')
    return f"data:model/gltf-binary;base64,{b64_string}"


class SMPLConverter(PoseConverter):
    """
    Converts SMPL (16-beta SMPL-H) data to various formats.
    Encapsulates all dependencies on SMPL/BodyModel.
    """
    def __init__(self, body_model, device):
        self.body_model = body_model
        self.device = device
        
        # Constants (SMPL specific)
        self.parents = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
        self.joint_names = ["Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee", "Spine2",
                            "L_Ankle", "R_Ankle", "Spine3", "L_Foot", "R_Foot", "Neck", 
                            "L_Collar", "R_Collar", "Head", "L_Shoulder", "R_Shoulder", 
                            "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist", "L_Hand", "R_Hand"]
        self.n_joints = len(self.parents)
        
        # Coordinate transformation: Z-up -> Y-up (-90 degrees around X-axis)
        self.r_fix = R.from_euler('x', -90, degrees=True)
        self.r_fix_inv = self.r_fix.inv()

        self.finger_map_l = [
            "leftIndexProximal", "leftIndexIntermediate", "leftIndexDistal",
            "leftMiddleProximal", "leftMiddleIntermediate", "leftMiddleDistal",
            "leftLittleProximal", "leftLittleIntermediate", "leftLittleDistal",
            "leftRingProximal", "leftRingIntermediate", "leftRingDistal",
            "leftThumbProximal", "leftThumbIntermediate", "leftThumbDistal",
        ]
        self.finger_map_r = [
            "rightIndexProximal", "rightIndexIntermediate", "rightIndexDistal",
            "rightMiddleProximal", "rightMiddleIntermediate", "rightMiddleDistal",
            "rightLittleProximal", "rightLittleIntermediate", "rightLittleDistal",
            "rightRingProximal", "rightRingIntermediate", "rightRingDistal",
            "rightThumbProximal", "rightThumbIntermediate", "rightThumbDistal",
        ]


    @torch.no_grad()
    def _get_body_out(self, pose_data):
        """
        Shared model execution logic (SMPL-H 16-beta).
        Handles padding if input is 72 params instead of 156.
        """
        pose_data = pose_data.to(self.device)
        pose_data = pose_data.to(self.device)
        # Flatten
        if pose_data.dim() == 2:
            pose_data = pose_data.squeeze(0)
        # Parameter split (SMPL-H requires pose_hand)
        # If input is 72 (SMPL), pad the rest with 0 to treat as 156 (SMPL-H)
        n_params = pose_data.shape[0]
        # Prepare base zero tensor
        full_pose = torch.zeros(156).to(self.device)
        if n_params >= 156:
            full_pose = pose_data[:156]
        else:
            # For 72 params, fill only the beginning
            full_pose[:n_params] = pose_data

        # Prepare arguments (add batch dim view(1, -1))
        root_orient = full_pose[:3].view(1, -1)
        pose_body = full_pose[3:66].view(1, -1)
        pose_hand = full_pose[66:156].view(1, -1)
        betas = torch.zeros(1, 16).to(self.device) # 16-beta
        return self.body_model(
            root_orient=root_orient, 
            pose_body=pose_body, 
            pose_hand=pose_hand, 
            betas=betas
        )

    def _local_rotations(self, pose_data):
        """
        Extracts local rotations (scipy Rotation) for each joint from pose data.
        """
        pose_np = pose_data.detach().cpu().numpy().flatten()
        # Shape adjustment (156 -> 72 equivalent processing)
        if pose_np.size >= 156:
            pose_body_np = pose_np[:66] # root(3) + body(63)
        elif pose_np.size >= 72:
            pose_body_np = pose_np[:72]
        else:
            required = 72
            pose_body_np = np.pad(pose_np, (0, required - pose_np.size), 'constant')

        local_rots = []
        for i in range(self.n_joints):
            if i < 22:
                aa = pose_body_np[i*3:(i+1)*3]
            else:
                # Hand root rotation (processing for 156 dims)
                if pose_np.size >= 156:
                    hand_idx = i - 22
                    hand_offset = 66 + hand_idx * 45
                    if hand_offset + 3 <= pose_np.size:
                        aa = pose_np[hand_offset:hand_offset+3]
                    else:
                        aa = np.zeros(3)
                else:
                    aa = pose_body_np[i*3:(i+1)*3]
            if np.linalg.norm(aa) < 1e-9:
                local_rots.append(R.from_quat([0, 0, 0, 1]))
            else:
                local_rots.append(R.from_rotvec(aa))
        return local_rots

    def _global_rotations(self, local_rots):
        """
        Calculates global rotations from local rotations (SMPL coordinate system).
        """
        global_rots = [None] * self.n_joints
        for i in range(self.n_joints):
            p = self.parents[i]
            if p == -1:
                global_rots[i] = local_rots[i]
            else:
                global_rots[i] = global_rots[p] * local_rots[i]
        return global_rots

    def _local_rotations_yup(self, global_rots):
        """
        Converts SMPL (Z-up) global rotations to BVH/VRM (Y-up) local rotations.
        """
        # 1. Coordinate transformation for all global rotations
        global_rots_yup = [self.r_fix * g * self.r_fix_inv for g in global_rots]
        # 2. Convert back to local rotations
        local_rots_yup = [None] * self.n_joints
        for i in range(self.n_joints):
            p = self.parents[i]
            if p == -1:
                local_rots_yup[i] = global_rots_yup[i]
            else:
                # local = parent_inv * child
                local_rots_yup[i] = global_rots_yup[p].inv() * global_rots_yup[i]
        return local_rots_yup

    def _finger_rotations(self, pose_data):
        """Extracts finger rotations (90 dims) and converts to Y-up local rotations (Quat)."""
        pose_np = pose_data.detach().cpu().numpy().flatten()
        
        # Check if pose_hand exists (after 66)
        if pose_np.size < 156:
            return {} # Empty if no finger data

        # 66 to 156 are fingers (90 parameters)
        # 66~111 (45 params) : Left Hand
        # 111~156 (45 params) : Right Hand
        hand_data = pose_np[66:156]
        
        finger_rots = {}
        
        # 30個の関節 (左15 + 右15)
        for i in range(30):
            # 回転ベクトル抽出
            aa = hand_data[i*3 : (i+1)*3]
            
            # Generate Rotation
            if np.linalg.norm(aa) < 1e-9:
                r_local = R.from_quat([0, 0, 0, 1])
            else:
                r_local = R.from_rotvec(aa)

            # Coordinate transformation: Z-up -> Y-up
            # For fingers, relative rotation from parent bone (wrist) matches simple axis conversion
            # R_new = R_fix * R_old * R_fix_inv
            # r_yup = self.r_fix * r_local * self.r_fix_inv
            r_yup = r_local.inv()

            # マッピングキーの決定
            if i < 15:
                key = self.finger_map_l[i]
            else:
                key = self.finger_map_r[i-15]
            
            finger_rots[key] = r_yup.as_quat().tolist()
            
        return finger_rots

    def to_glb(self, pose_data) -> bytes:
        if pose_data is None: return None
        try:
            body_out = self._get_body_out(pose_data)
            vertices = body_out.v[0].detach().cpu().numpy()
            faces = self.body_model.f.cpu().numpy()

            mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
            mesh.apply_translation(-mesh.bounds.mean(axis=0))
            
            # Y-up correction
            angle_radians = -np.pi / 2
            rotation_x = trimesh.transformations.rotation_matrix(angle_radians, [1, 0, 0])
            mesh.apply_transform(rotation_x)

            return trimesh.exchange.gltf.export_glb(mesh)
        except Exception as e:
            print(f"GLB Conversion Error: {e}")
            return None

    def to_bvh(self, pose_data) -> str:
        if pose_data is None: return None

        # 1. Calculation of rotation data (using shared logic)
        local_rots = self._local_rotations(pose_data)
        global_rots = self._global_rotations(local_rots)
        local_rots_yup = self._local_rotations_yup(global_rots)

        # 2. Calculation of T-Pose (Offset)
        with torch.no_grad():
            zero_pose = torch.zeros(1, 156).to(self.device)
            body_out = self._get_body_out(zero_pose)
            J = body_out.Jtr[0].detach().cpu().numpy()[:self.n_joints]

        offsets = np.zeros((self.n_joints, 3))
        offsets[0] = self.r_fix.apply(J[0])
        for i in range(1, self.n_joints):
            offsets[i] = self.r_fix.apply(J[i] - J[self.parents[i]])
        
        # Fix R_Hand Offset (Force Symmetry with L_Hand)
        # J[23] seems to be incorrect in the model, causing huge offset (1.5m)
        if self.n_joints > 23:
            offsets[23] = np.array([-offsets[22][0], offsets[22][1], offsets[22][2]])
        # 3. String generation
        rotations_euler = []
        for r in local_rots_yup:
            euler = r.as_euler('ZXY', degrees=True)
            eular = [0.0 if abs(a) < 1e-6 else float(a) for a in euler]
            rotations_euler.append(eular)

        bvh_lines = ["HIERARCHY"]
        dfs_order = [] # Capture Hierarchy Traversal Order

        def write_joint(idx, indent):
            dfs_order.append(idx) # Record order
            
            tab = "  " * indent
            name = "ROOT" if idx == 0 else "JOINT"
            bvh_lines.append(f"{tab}{name} {self.joint_names[idx]}")
            bvh_lines.append(f"{tab}{{")
            bvh_lines.append(f"{tab}  OFFSET {offsets[idx][0]:.6f} {offsets[idx][1]:.6f} {offsets[idx][2]:.6f}")
            
            if idx == 0: bvh_lines.append(f"{tab}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation")
            else: bvh_lines.append(f"{tab}  CHANNELS 3 Zrotation Xrotation Yrotation")
            
            children = [i for i, p in enumerate(self.parents) if p == idx]
            if children:
                for c in children: write_joint(c, indent + 1)
            else:
                if self.parents[idx] >= 0:
                    # End Site: extend parent bone vector slightly
                    # Use corrected offsets[idx] instead of J (which might be broken)
                    vec = offsets[idx]
                    end_off = vec * 0.25
                else: 
                    end_off = np.array([0.0, 0.1, 0.0])
                bvh_lines.append(f"{tab}  End Site\n{tab}  {{\n{tab}    OFFSET {end_off[0]:.6f} {end_off[1]:.6f} {end_off[2]:.6f}\n{tab}  }}")
            bvh_lines.append(f"{tab}}}")

        write_joint(0, 0)
        bvh_lines.append("MOTION\nFrames: 1\nFrame Time: 0.033333")

        motion_vals = []
        # MUST iterate in the exact order of Hierarchy definition (DFS)
        for idx in dfs_order:
            if idx == 0:
                # Root: Pos + Rot
                motion_vals.extend([0.0, 0.0, 0.0]) # Simplified Root Pos to 0
                motion_vals.extend(rotations_euler[idx])
            else:
                motion_vals.extend(rotations_euler[idx])
            
        bvh_lines.append(" ".join(f"{v:.6f}" for v in motion_vals))
        return "\n".join(bvh_lines)

    def to_vrm_rotations00(self, pose_data) -> dict:
        if pose_data is None: return None
        bvh_content = self.to_bvh(pose_data)
        rotations = bvh_to_vrma(bvh_content)
        finger_rotations = self._finger_rotations(pose_data)
        rotations.update(finger_rotations)
        return rotations

    def to_vrm_rotations(self, pose_data) -> dict:
        if pose_data is None: return None
        # 1. Calculation of rotation data (Apply Y-up conversion using same logic as BVH)
        local_rots = self._local_rotations(pose_data)
        global_rots = self._global_rotations(local_rots)
        local_rots_yup = self._local_rotations_yup(global_rots)

        # elbow_joints = [18, 19] # 18:L_Elbow, 19:R_Elbow
        # for idx in elbow_joints:
        #      local_rots_yup[idx] = local_rots_yup[idx].inv()

        # 2. Fixed offset correction (Correction of 90 degree misalignment etc.)
        # Format: { JointIndex: [x, y, z] (degrees) }
        # x: Twist, y: Bend, z: Swing
        
        offsets = {
            # --- Shoulder ---
            # If arms are drooping, try z=90. If twisted, try x=90.
            16: [90, 0, 0],   # L_Shoulder 90,0,0
            17: [90, 0, 0],   # R_Shoulder 90,0,0
            18: [-180, 0, 0], # L_Elbow -180,0,0
            19: [-180, 0, 0], # R_Elbow -180,0,0
            # --- Wrist ---
            # If palms are flipped, try x=90 or x=180
            20: [0, 0, 0],   # L_Wrist
            21: [0, 0, 0],   # R_Wrist
        }

        # ★ Test values here (Example)
        # Shoulder down 90 deg: 16: [0, 0, 90], 17: [0, 0, -90]
        # Wrist twisted 90 deg: 20: [90, 0, 0], 21: [-90, 0, 0]
        
        for idx, euler_deg in offsets.items():
            if idx < len(local_rots_yup):
                # Create correction rotation matrix
                correction = R.from_euler('xyz', euler_deg, degrees=True)
                
                # Compose rotation (Local * Correction or Correction * Local)
                # Multiply correction to the original rotation according to VRM axis definition
                local_rots_yup[idx] = local_rots_yup[idx] * correction

        # 3. Output as quaternion dict
        rotations = {}
        for i, r in enumerate(local_rots_yup):
            rotations[i] = r.as_quat().tolist() # [x, y, z, w]
        finger_rotations = self._finger_rotations(pose_data)
        rotations.update(finger_rotations)

        return rotations

    def to_vrm_rotations99(self, pose_data) -> dict:
        if pose_data is None:
            return None

        # 1. Local rotations (SMPL local)
        local_rots = self._local_rotations(pose_data)

        # 2. Convert to Y-up (LOCAL!)
        # local_rots_yup = self._convert_local_rots_to_yup(local_rots)

        global_rots = self._global_rotations(local_rots)
        local_rots_yup = self._local_rotations_yup(global_rots)

        # 3. Fixed offsets (SMPL -> VRM)
        offsets = {
            16: [0, 0, 0],     # L_Shoulder 0,0,90
            17: [0, 0, 0],    # R_Shoulder 0,0,-90
            18: [0, 0, 0],    # L_Elbow 180,0,0
            19: [0, 0, 0],    # R_Elbow 180,0,0
            20: [0, 0, 0],
            21: [0, 0, 0],
        }

        for idx, euler_deg in offsets.items():
            if idx < len(local_rots_yup):
                correction = R.from_euler('xyz', euler_deg, degrees=True)
                local_rots_yup[idx] = correction * local_rots_yup[idx]

        # 4. Output (Humanoid only)
        rotations = {}
        for idx in VRM_TO_SMPL.values():
            if idx < len(local_rots_yup):
                rotations[idx] = local_rots_yup[idx].as_quat().tolist()

        # Fingers
        rotations.update(self._finger_rotations(pose_data))

        return rotations

    def to_vrm_rotations99(self, pose_data) -> dict:
        if pose_data is None: return None
        
        # Use classic logic (to_vrm_rotations0) for robust SMPL->VRM mapping
        # 1. Basic Rotation Calculation
        local_rots = self._local_rotations(pose_data)
        global_rots = self._global_rotations(local_rots)
        local_rots_yup = self._local_rotations_yup(global_rots)

        # 2. Arm/Wrist T-Pose Correction (SMPL A-Pose -> VRM T-Pose)
        # Standard corrections for 16 (L_Shoulder) and 17 (R_Shoulder)
        
        adjusted_rots = {}
        for i, r in enumerate(local_rots_yup):
            # --- Neck/Head Damping ---
            if i in [12, 15]: # 12: Neck, 15: Head
                # Damping rotation using Slerp
                identity = R.from_quat([0, 0, 0, 1])
                from scipy.spatial.transform import Slerp
                times = [0, 1]
                rots = R.from_quat([identity.as_quat(), r.as_quat()])
                slerp = Slerp(times, rots)
                r = slerp([0.7])[0] # 0.7 strength

            # --- Shoulder Correction ---
            if i == 16: # L_Shoulder
                # r = r * R.from_euler('x', -90, degrees=True)
                r = r * R.from_euler('x', -60, degrees=True)
                r = r * R.from_euler('z', 30, degrees=True)
            elif i == 17: # R_Shoulder
                # r = r * R.from_euler('x', -90, degrees=True)
                r = r * R.from_euler('x', -180, degrees=True)
                r = r * R.from_euler('z', 30, degrees=True)
            
            adjusted_rots[i] = r.as_quat().tolist()

        # 3. Add Finger Rotations
        finger_rotations = self._finger_rotations(pose_data)
        adjusted_rots.update(finger_rotations)
        
        return adjusted_rots

    def _finger_rotations2(self, pose_data):
        """指の回転（90 dims）を抽出し、VRM形式に変換"""
        pose_np = pose_data.detach().cpu().numpy().flatten()
        if pose_np.size < 156:
            return {}

        hand_data = pose_np[66:156]
        finger_rots = {}
        
        for i in range(30):
            aa = hand_data[i*3 : (i+1)*3]
            if np.linalg.norm(aa) < 1e-9:
                r_local = R.from_quat([0, 0, 0, 1])
            else:
                r_local = R.from_rotvec(aa)

            # 指の補正: SMPLの指の軸とVRM（Unity）の軸を合わせる
            # 単純な inv() ではなく、座標変換を適用
            r_yup = self.r_fix * r_local * self.r_fix_inv
            
            if i < 15:
                key = self.finger_map_l[i]
            else:
                key = self.finger_map_r[i-15]
            
            finger_rots[key] = r_yup.as_quat().tolist()
            
        return finger_rots
