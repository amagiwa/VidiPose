
import struct
import json
import base64
import numpy as np
from scipy.spatial.transform import Rotation as R

# -----------------------------------------------------------------------------
# BVH Parsing Logic (Standalone)
# -----------------------------------------------------------------------------

class BVHNode:
    def __init__(self, name, offset, channels, parent=None):
        self.name = name
        self.offset = np.array(offset)
        self.channels = channels
        self.parent = parent
        self.children = []
        self.world_position = np.zeros(3)

    def update_world_positions(self, parent_pos=None):
        if parent_pos is None:
            self.world_position = self.offset
        else:
            self.world_position = parent_pos + self.offset
        for child in self.children:
            child.update_world_positions(self.world_position)

def parse_bvh_hierarchy(lines):
    nodes = []
    stack = []
    current_node = None
    iterator = iter(lines)
    
    for line in iterator:
        parts = line.strip().split()
        if not parts: continue
        token = parts[0]
        
        if token in ["ROOT", "JOINT", "End"]:
            name = parts[1] if len(parts) > 1 else "End Site"
            next(iterator) # '{'
            offset_line = next(iterator).strip().split()
            offset = [float(offset_line[1]), float(offset_line[2]), float(offset_line[3])]
            
            channels = []
            if token != "End":
                chan_line = next(iterator).strip().split()
                channels = chan_line[2:]
            
            node = BVHNode(name, offset, channels, parent=current_node)
            nodes.append(node)
            if current_node:
                current_node.children.append(node)
            current_node = node
            stack.append(node)
            
        elif token == "}":
            stack.pop()
            if stack:
                current_node = stack[-1]
            else:
                current_node = None
        
        if token == "MOTION":
            break
            
    return nodes[0] if nodes else None

def pick_by_probability(objects, scorers):
    if not objects: return None
    scores = np.zeros(len(objects))
    for scorer in scorers:
        func = scorer['func']
        weight = scorer['weight']
        for i, obj in enumerate(objects):
            scores[i] += func(obj) * weight
    best_idx = np.argmax(scores)
    return objects[best_idx]

def map_skeleton_to_vrm(root: BVHNode):
    root.update_world_positions()
    vrm_map = {}
    
    def eval_name(obj, sub): return 1.0 if sub in obj.name.lower() else 0.0
    def eval_pos_x(obj): return obj.world_position[0]

    def bfs(start_node, condition):
        queue = [start_node]
        while queue:
            node = queue.pop(0)
            if condition(node): return node
            queue.extend(node.children)
        return None

    hips = bfs(root, lambda n: len(n.children) >= 3)
    if not hips: hips = root
    vrm_map['hips'] = hips
    
    chest_cands = []
    def collect_chest(node):
        if node != hips and len(node.children) >= 3:
            chest_cands.append(node)
        for c in node.children: collect_chest(c)
    collect_chest(hips)
    
    chest_cand = pick_by_probability(chest_cands, [
        {'func': lambda n: eval_name(n, 'upperchest'), 'weight': 1.0},
        {'func': lambda n: eval_name(n, 'chest'), 'weight': 1.0}
    ])
    if not chest_cand and hips.children: chest_cand = hips.children[0]

    spine_bones = []
    curr = chest_cand
    while curr and curr != hips:
        spine_bones.insert(0, curr)
        curr = curr.parent
    
    vrm_map['spine'] = spine_bones[0] if len(spine_bones) > 0 else hips
    if len(spine_bones) >= 2: vrm_map['chest'] = spine_bones[1]
    if len(spine_bones) >= 3: vrm_map['upperChest'] = spine_bones[2]
    
    def is_leg_root(n): return n not in spine_bones and n != chest_cand
    leg_candidates = [c for c in hips.children if is_leg_root(c)]
    
    left_leg_root = pick_by_probability(leg_candidates, [
        {'func': lambda n: eval_name(n, 'leftupperleg'), 'weight': 10.0},
        {'func': lambda n: eval_name(n, 'l_upperleg'), 'weight': 10.0},
        {'func': lambda n: eval_name(n, 'l_hip'), 'weight': 10.0},
        {'func': lambda n: eval_name(n, 'leg'), 'weight': 1.0},
        {'func': lambda n: eval_pos_x(n), 'weight': 1.0}
    ])
    
    if left_leg_root:
        right_leg_root = pick_by_probability([c for c in leg_candidates if c != left_leg_root], [
            {'func': lambda n: eval_name(n, 'rightupperleg'), 'weight': 10.0},
            {'func': lambda n: eval_name(n, 'r_upperleg'), 'weight': 10.0},
            {'func': lambda n: eval_name(n, 'r_hip'), 'weight': 10.0},
            {'func': lambda n: -eval_pos_x(n), 'weight': 1.0}
        ])
    else: right_leg_root = None
    
    def map_limb(name_prefix, root_bone):
        if not root_bone: return
        chain = []
        curr = root_bone
        while curr:
            chain.append(curr)
            if not curr.children: break
            curr = curr.children[0]
        if len(chain) >= 1: vrm_map[f'{name_prefix}UpperLeg'] = chain[0]
        if len(chain) >= 2: vrm_map[f'{name_prefix}LowerLeg'] = chain[1]
        if len(chain) >= 3: vrm_map[f'{name_prefix}Foot'] = chain[2]
        if len(chain) >= 4: vrm_map[f'{name_prefix}Toes'] = chain[3]

    map_limb('left', left_leg_root)
    map_limb('right', right_leg_root)
    
    upper_candidates = chest_cand.children if chest_cand else []
    left_arm_root = pick_by_probability(upper_candidates, [
        {'func': lambda n: eval_name(n, 'leftshoulder'), 'weight': 10.0},
        {'func': lambda n: eval_name(n, 'l_shoulder'), 'weight': 10.0},
        {'func': lambda n: eval_name(n, 'l_collar'), 'weight': 10.0},
        {'func': lambda n: eval_name(n, 'leftupperarm'), 'weight': 10.0},
        {'func': lambda n: eval_pos_x(n), 'weight': 1.0}
    ])
    right_arm_root = pick_by_probability([c for c in upper_candidates if c != left_arm_root], [
        {'func': lambda n: eval_name(n, 'rightshoulder'), 'weight': 10.0},
        {'func': lambda n: eval_name(n, 'l_shoulder'), 'weight': -100.0},
        {'func': lambda n: eval_name(n, 'r_shoulder'), 'weight': 10.0},
        {'func': lambda n: eval_name(n, 'r_collar'), 'weight': 10.0},
        {'func': lambda n: -eval_pos_x(n), 'weight': 1.0}
    ])
    head_root = pick_by_probability([c for c in upper_candidates if c not in [left_arm_root, right_arm_root]], [
        {'func': lambda n: eval_name(n, 'neck'), 'weight': 10.0},
        {'func': lambda n: eval_name(n, 'head'), 'weight': 1.0},
        {'func': lambda n: -abs(eval_pos_x(n)), 'weight': 1.0}
    ])
    
    def map_arm(name_prefix, root_bone):
        if not root_bone: return
        is_shoulder = 'shoulder' in root_bone.name.lower() or 'collar' in root_bone.name.lower()
        chain = []
        curr = root_bone
        while curr:
            chain.append(curr)
            if not curr.children: break
            curr = curr.children[0]
        idx = 0
        if is_shoulder:
            vrm_map[f'{name_prefix}Shoulder'] = chain[idx]
            idx += 1
        if idx < len(chain): vrm_map[f'{name_prefix}UpperArm'] = chain[idx]
        if idx+1 < len(chain): vrm_map[f'{name_prefix}LowerArm'] = chain[idx+1]
        if idx+2 < len(chain): vrm_map[f'{name_prefix}Hand'] = chain[idx+2]
            
    map_arm('left', left_arm_root)
    map_arm('right', right_arm_root)
    
    if head_root:
        chain = []
        curr = head_root
        while curr:
            chain.append(curr)
            if not curr.children: break
            curr = curr.children[0]
        if len(chain) >= 1:
            if len(chain) >= 2:
                vrm_map['neck'] = chain[0]
                vrm_map['head'] = chain[1]
            else:
                vrm_map['head'] = chain[0]

    return vrm_map


# -----------------------------------------------------------------------------
# GLB Generation Logic
# -----------------------------------------------------------------------------

VRM_TO_SMPL = {
    'hips': 0,
    'leftUpperLeg': 1,
    'rightUpperLeg': 2,
    'spine': 3,
    'leftLowerLeg': 4,
    'rightLowerLeg': 5,
    'chest': 6,
    'leftFoot': 7,
    'rightFoot': 8,
    'upperChest': 9,
    'leftToes': 10,
    'rightToes': 11,
    'neck': 12,
    'leftShoulder': 13,
    'rightShoulder': 14,
    'head': 15,
    'leftUpperArm': 16,
    'rightUpperArm': 17,
    'leftLowerArm': 18,
    'rightLowerArm': 19,
    'leftHand': 20,
    'rightHand': 21,
}

OFFSETS = {
    # --- Shoulder ---
    # Lift arms (A-Pose -> T-Pose)
    # L: +40 deg Z. 
    # R: Twist 180 + Lift 40 deg Z.
    16: [0, 0, 0],   # L_Shoulder
    17: [0, 0, 0],   # R_Shoulder
    18: [0, 0, 0], # L_Elbow
    19: [0, 0, 0], # R_Elbow
    # --- Wrist ---
    20: [0, 0, 0],   # L_Wrist
    21: [0, 0, 0],   # R_Wrist
}

def convert_to_glb_chunk(data, chunk_type):
    padding = (4 - (len(data) % 4)) % 4
    data += b'\x00' * padding
    return struct.pack('<I', len(data)) + chunk_type + data

def bvh_to_vrma(bvh_src: str, output_path: str = None, scale=0.01) -> dict:
    content = ""
    # Check if input is file path or content
    try:
        # Simple heuristic: if it contains newlines and "HIERARCHY", it's content
        if "HIERARCHY" in bvh_src[:100]:
             content = bvh_src
        else:
             with open(bvh_src, 'r') as f:
                 content = f.read()
    except Exception as e:
        # Fallback: Maybe it's a content string that was mistaken for a path or vice versa?
        # If open failed, maybe it IS content?
        if "HIERARCHY" in bvh_src:
            content = bvh_src
        else:
            print(f"Error reading BVH source: {e}")
            return {}

    lines = content.split('\n')
    root = parse_bvh_hierarchy(lines)
    if not root:
        print("Failed to parse BVH HIERARCHY")
        return {}

    vrm_map = map_skeleton_to_vrm(root)
    
    try:
        motion_idx = lines.index("MOTION")
    except ValueError:
        print("Invalid BVH: No MOTION section")
        return {}

    data_start = motion_idx + 3
    if data_start >= len(lines):
        # Depending on format, sometimes data starts immediately?
        # Standard: MOTION \n Frames: N \n Frame Time: T \n DATA
        print("No motion data found")
        return {}

    data_line = lines[data_start].strip()
    if not data_line: # Handle trailing newlines
         if data_start + 1 < len(lines):
             data_line = lines[data_start+1].strip()
         else:
             return {}
             
    data_values = [float(x) for x in data_line.split()]

    final_rotations = {}

    # Flatten nodes
    nodes_list = []
    nodes_map = {} 

    def build_node_hierarchy(node):
        idx = len(nodes_list)
        nodes_map[node] = idx
        pos = node.offset * scale
        gltf_node = {
            "name": node.name,
            "translation": pos.tolist(),
            "rotation": [0, 0, 0, 1],
            "children": []
        }
        nodes_list.append(gltf_node)
        for c in node.children:
            child_idx = build_node_hierarchy(c)
            gltf_node["children"].append(child_idx)
        return idx

    build_node_hierarchy(root)
    
    human_bones = {}
    for vrm_name, bvh_node in vrm_map.items():
        if bvh_node in nodes_map:
            human_bones[vrm_name] = {"node": nodes_map[bvh_node]}

    # Prepare for GLB export
    bin_data = bytearray()
    time_bytes = struct.pack('<f', 0.0)
    bin_data.extend(time_bytes)
    while len(bin_data) % 4 != 0: bin_data.append(0)
    
    channels = []
    samplers = []
    accessors = []
    
    accessors.append({
        "bufferView": 0, "byteOffset": 0, "componentType": 5126, 
        "count": 1, "type": "SCALAR", "min": [0.0], "max": [0.0]
    })
    
    rot_byte_offset = 0
    
    # -------------------------------------------------------------
    # 1. Parse All Rotations First
    # -------------------------------------------------------------
    
    parsed_rotations = {} # map: bvh_node -> R object
    
    def get_dfs_flat(node):
        res = [node]
        for c in node.children: res.extend(get_dfs_flat(c))
        return res
    flat_nodes = get_dfs_flat(root)
    
    val_idx = 0
    for node in flat_nodes:
        num_channels = len(node.channels)
        if len(data_values) < val_idx + num_channels:
             break # Safety check for truncated data
             
        node_vals = data_values[val_idx : val_idx + num_channels]
        val_idx += num_channels
        
        rot_channels = [ch for ch in node.channels if 'rotation' in ch.lower()]
        if len(rot_channels) == 3:
            zs = [i for i, c in enumerate(node.channels) if 'Zrotation' in c]
            xs = [i for i, c in enumerate(node.channels) if 'Xrotation' in c]
            ys = [i for i, c in enumerate(node.channels) if 'Yrotation' in c]
            
            base = 3 if (node == root and len(node.channels)==6) else 0
            
            z = node_vals[zs[0]-base] if zs else 0
            x = node_vals[xs[0]-base] if xs else 0
            y = node_vals[ys[0]-base] if ys else 0
            
            r = R.from_euler('ZXY', [z, x, y], degrees=True)
            parsed_rotations[node] = r
            
    # -------------------------------------------------------------
    # 2. Apply Corrections (No Mirroring)
    # -------------------------------------------------------------

    # Helper to get SMPL index for a node
    def get_smpl_idx(node):
        for k, v in vrm_map.items():
            if v == node and k in VRM_TO_SMPL:
                return VRM_TO_SMPL[k]
        return None
    
    # Populate a dict keyed by SMPL index for easier access
    smpl_rotations = {} # smpl_idx -> R
    node_to_smpl = {} 
    
    for node, r in parsed_rotations.items():
        idx = get_smpl_idx(node)
        if idx is not None:
            smpl_rotations[idx] = r
            node_to_smpl[node] = idx
            
    # Apply Offsets
    for idx, euler_deg in OFFSETS.items():
        if idx in smpl_rotations:
            correction = R.from_euler('XYZ', euler_deg, degrees=True)
            smpl_rotations[idx] = smpl_rotations[idx] * correction
            
    # Normalize Axes/Damping (e.g. Neck) if needed
    # (Matches to_vrm_rotations0 logic)
    for idx, r in smpl_rotations.items():
         if idx in [12, 15]: # Neck, Head
            from scipy.spatial.transform import Slerp
            identity = R.from_quat([0, 0, 0, 1])
            slerp = Slerp([0, 1], R.from_quat([identity.as_quat(), r.as_quat()]))
            smpl_rotations[idx] = slerp([0.7])[0]
            
    # REMOVED Mirroring L_Wrist (20) -> R_Wrist (21)
        
    # Validating/Syncing back to parsed_rotations/final output
    # Need to update parsed_rotations for GLB export
    # And populate final_rotations dict
    
    for node, r_orig in parsed_rotations.items():
        r_final = r_orig
        
        # If it was a SMPL bone, take the modified version
        if node in node_to_smpl:
            idx = node_to_smpl[node]
            if idx in smpl_rotations:
                r_final = smpl_rotations[idx]
                # Also check if it's mirrored 21 that wasn't originally in parsed_rotations?
                # No, if bvh has R_Wrist, it's in parsed_rotations.
                
        # Special case: If R_Wrist (21) was mirrored but NOT in BVH (unlikely but possible)
        # We can't easily add it to GLB if there's no node. 
        # But we can add it to final_rotations result.
        
        quat = r_final.as_quat().tolist()
        
        # Add to result dict
        idx = node_to_smpl.get(node)
        if idx is not None:
             final_rotations[idx] = quat
        else:
             # Find vrm name
             for k, v in vrm_map.items():
                 if v == node:
                     final_rotations[k] = quat
                     break
        
        # Add to GLB
        # Only if mapped bone? No, usually anime file includes all rotations found in BVH if we want full fidelity,
        # but for VRMA only Humanoid bones matter.
        # Let's write only Mapped bones to GLB animation channels to keep it clean.
        
        vrm_name = None
        for k, v in vrm_map.items():
            if v == node: vrm_name = k; break
            
        if vrm_name:
            q_bytes = struct.pack('<ffff', *quat)
            bin_data.extend(q_bytes)
            
            acc_idx = len(accessors)
            accessors.append({
                "bufferView": 1, "byteOffset": rot_byte_offset, 
                "componentType": 5126, "count": 1, "type": "VEC4"
            })
            rot_byte_offset += 16
            
            samplers.append({"input": 0, "output": acc_idx, "interpolation": "LINEAR"})
            channels.append({
                "sampler": len(samplers)-1, 
                "target": {"node": nodes_map[node], "path": "rotation"}
            })

    # GLB Export
    if output_path:
        buffer_views = [
            {"buffer": 0, "byteOffset": 0, "byteLength": 4},
            {"buffer": 0, "byteOffset": 4, "byteLength": rot_byte_offset}
        ]
        
        while len(bin_data) % 4 != 0: bin_data.append(0)
        
        gltf = {
            "asset": {"version": "2.0"},
            "extensionsUsed": ["VRMC_vrm_animation"],
            "nodes": nodes_list,
            "animations": [{"samplers": samplers, "channels": channels}],
            "extensions": {
                "VRMC_vrm_animation": {
                    "specVersion": "1.0",
                    "humanoid": {"humanBones": human_bones}
                }
            },
            "buffers": [{"byteLength": len(bin_data)}],
            "accessors": accessors,
            "bufferViews": buffer_views
        }
        
        json_bytes = json.dumps(gltf).encode('utf-8')
        json_chunk = convert_to_glb_chunk(json_bytes, b'JSON')
        bin_chunk = convert_to_glb_chunk(bin_data, b'BIN\x00')
        
        header = struct.pack('<III', 0x46546C67, 2, 12 + len(json_chunk) + len(bin_chunk))
        
        with open(output_path, 'wb') as f:
            f.write(header)
            f.write(json_chunk)
            f.write(bin_chunk)
        print(f"Exported VRMA to {output_path}")

    return final_rotations

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python bvh_to_vrma.py input.bvh output.vrma")
    else:
        bvh_to_vrma(sys.argv[1], sys.argv[2])
