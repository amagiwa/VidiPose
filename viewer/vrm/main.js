import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';

// --- Basic Setup ---
const scene = new THREE.Scene();
scene.background = null; // Transparent background

const camera = new THREE.PerspectiveCamera(30, window.innerWidth / window.innerHeight, 0.1, 20.0);
camera.position.set(0.0, 1.0, 5.0); // Initial position

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(window.devicePixelRatio);
document.body.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.dampingFactor = 0.05;
controls.target.set(0.0, 1.0, 0.0);
controls.update();

const light = new THREE.DirectionalLight(0xffffff, 3.0);
light.position.set(1.0, 1.0, 1.0).normalize();
scene.add(light);

const ambientLight = new THREE.AmbientLight(0xffffff, 0.4);
scene.add(ambientLight);

// --- VRM Logic ---
let currentVrm = null;
let currentVrmUrl = null;
const loader = new GLTFLoader();
loader.register((parser) => new VRMLoaderPlugin(parser));

const DEFAULT_VRM_URL = "https://raw.githubusercontent.com/pixiv/three-vrm/master/packages/three-vrm/examples/models/VRM1_Constraint_Twist_Sample.vrm";

function autoAlignVRM(vrm) {
  // 1. Get necessary bones (VRM has Humanoid definition so retrieval is easy)
  const humanoid = vrm.humanoid;
  const hips = humanoid.getNormalizedBoneNode('hips');
  const leftFoot = humanoid.getNormalizedBoneNode('leftFoot');
  const rightFoot = humanoid.getNormalizedBoneNode('rightFoot');

  if (!hips || !leftFoot || !rightFoot) {
    console.warn("Cannot align VRM: Missing bones");
    return;
  }

  // 2. Get World Position
  // (Update Matrix to calculate even before adding to scene)
  vrm.scene.updateMatrixWorld(true);
  const hipsPos = new THREE.Vector3();
  hips.getWorldPosition(hipsPos);
  const lPos = new THREE.Vector3();
  leftFoot.getWorldPosition(lPos);
  const rPos = new THREE.Vector3();
  rightFoot.getWorldPosition(rPos);

  // 3. Calculate middle point of feet
  const feetCenter = new THREE.Vector3().addVectors(lPos, rPos).multiplyScalar(0.5);
  // 4. Calculate "Hips -> Feet" vector (Current frontal direction)
  const actualForward = new THREE.Vector3().subVectors(feetCenter, hipsPos);
  actualForward.y = 0; // Ignore height (XZ plane)
  actualForward.normalize();
  // 5. Ideal frontal direction (Commonly +Z is front in Three.js, or -Z depending on convention. Here -Z)
  const targetForward = new THREE.Vector3(0, 0, -1);
  // 6. Calculate rotation angle (Around Y axis)
  // Create rotation difference from "current" to "ideal" using quaternion
  const quaternion = new THREE.Quaternion().setFromUnitVectors(actualForward, targetForward);
  // 7. Apply rotation to the entire model
  // (Multiply as there might be existing rotation)
  vrm.scene.quaternion.premultiply(quaternion);
  // 念のためUpdate
  vrm.scene.updateMatrixWorld(true);
}

// ★ Added: Missing function definition
function updateModelTransform() {
  // Placeholders for future rotation/position sliders
  if (currentVrm) {
    currentVrm.scene.updateMatrixWorld(true);
  }
}

function loadVRM(url) {
  const loaderElement = document.getElementById("loader");
  if (loaderElement) loaderElement.innerText = "Loading...";

  loader.load(
    url,
    (gltf) => {
      const vrm = gltf.userData.vrm;

      // Dispose existing model
      if (currentVrm) {
        scene.remove(currentVrm.scene);
        VRMUtils.deepDispose(currentVrm.scene);
      }

      // Optimization
      VRMUtils.removeUnnecessaryVertices(gltf.scene);
      VRMUtils.removeUnnecessaryJoints(gltf.scene);
      vrm.scene.traverse((obj) => {
        obj.frustumCulled = false;
      });

      currentVrm = vrm;
      // scene.add(vrm.scene);

      // 0. Rotate VRM 90 degrees around X-axis
      vrm.scene.rotation.set(0, 0, 0);
      vrm.scene.position.set(0, 0, 0);
      vrm.scene.scale.set(1, 1, 1);

      autoAlignVRM(vrm);

      vrm.scene.rotation.x = Math.PI / 2;
      // vrm.scene.rotation.x = Math.PI;

      vrm.scene.updateMatrixWorld(true);

      // 1. Calculate bounding box and center
      const box = new THREE.Box3().setFromObject(vrm.scene);
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      // const distance = size.y * 15;

      // カメラを配置
      // X: 正面(0)
      // Y: 体の中心の高さ (size.y / 2)
      // Z: 計算した距離 (distance)
      // camera.position.set(0, size.y / 2, distance);

      // X,Z センタリング
      // vrm.scene.position.x -= center.x;
      // vrm.scene.position.z -= center.z;

      // Y (Height) correction -> Align feet (box.min.y) to 0
      vrm.scene.position.x += (vrm.scene.position.x - center.x);
      vrm.scene.position.z += (vrm.scene.position.z - center.z);
      vrm.scene.position.y -= box.min.y;

      // Based on model height (Y)
      const objectSize = size.y;
      const objectCenterY = size.y / 2;

      // Calculate distance to fit object based on Camera FOV
      // distance = (height / 2) / tan(fov / 2)
      const fovRad = (camera.fov * Math.PI) / 180;
      let distance = (objectSize / 2) / Math.tan(fovRad / 2);

      // Add some margin (1.2x ~ 1.5x)
      distance *= 6;

      // Camera placement: Front (0), Height Center, Calculated Distance
      camera.position.set(0, objectCenterY, distance);

      // (Look at half the model height)
      if (controls) {
        controls.target.set(0, objectCenterY, 0);
        controls.update();
      }

      scene.add(vrm.scene);

      // A-Pose correction etc. can be added here
      console.log("VRM Loaded");
      if (loaderElement) loaderElement.innerText = "";

      applyPose(); // Apply pose after load completion
    },
    (progress) => {
      if (loaderElement) {
        loaderElement.innerText = `Loading: ${Math.round(100.0 * progress.loaded / progress.total)}%`;
      }
    },
    (error) => {
      console.error(error);
      if (loaderElement) loaderElement.innerText = "Load Error";
    }
  );
}

// --- Pose Application Logic ---
let pendingPoseData = null;

const BONE_MAP = {
  0: "hips",
  1: "leftUpperLeg",
  2: "rightUpperLeg",
  3: "spine",
  4: "leftLowerLeg",
  5: "rightLowerLeg",
  6: "chest",
  7: "leftFoot",
  8: "rightFoot",
  9: "upperChest",
  10: "leftToes",
  11: "rightToes",
  12: "neck",
  13: "leftShoulder",
  14: "rightShoulder",
  15: "head",
  16: "leftUpperArm",
  17: "rightUpperArm",
  18: "leftLowerArm",
  19: "rightLowerArm",
  20: "leftHand",
  21: "rightHand"
};

function applyPose() {
  if (!currentVrm || !pendingPoseData) return;

  const humanoid = currentVrm.humanoid;
  const pose = pendingPoseData;

  Object.keys(pose).forEach((key) => {
    const quaternionArray = pose[key];
    if (!quaternionArray) return;

    let vrmBoneName = null;

    // --- Key Type Branching ---
    if (!isNaN(key)) {
      // 1. Numeric: Torso (SMPL Index -> BONE_MAP -> VRM Bone Name)
      const index = parseInt(key);
      vrmBoneName = BONE_MAP[index];
    } else {
      // 2. String: Fingers (e.g. "leftIndexProximal" from Python)
      vrmBoneName = key;
    }

    // Apply if bone name is identified
    if (vrmBoneName) {
      // getNormalizedBoneNode recommended for VRM1.0 / 0.x compatibility
      const node = humanoid.getNormalizedBoneNode(vrmBoneName);

      if (node) {
        const q = quaternionArray; // [x, y, z, w]

        // ★ Coordinate System Conversion (Match Y-up from Python)
        // Basically invert X component for Right-handed (Scipy) -> Left-handed (Three.js/Unity) conversion
        const targetQ = new THREE.Quaternion(-q[0], q[1], q[2], q[3]);

        node.quaternion.copy(targetQ);
      }
    }
  });

  // For immediate update
  currentVrm.update(0.0);
}

// --- Streamlit Communication ---
function onRender(event) {
  const { pose_data, vrm_url, width, height } = event.detail.args;

  let w = window.innerWidth;
  let h = window.innerHeight;

  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();

  // Adjust iframe height
  if (height) {
    const targetHeight = parseInt(height);
    if (!isNaN(targetHeight)) {
      Streamlit.setFrameHeight(targetHeight);
    }
  }

  // Receive data
  if (pose_data) {
    pendingPoseData = pose_data;
    applyPose();
  }

  // VRM Load check
  const targetUrl = vrm_url || DEFAULT_VRM_URL;
  if (!currentVrm || targetUrl !== currentVrmUrl) {
    currentVrmUrl = targetUrl;
    loadVRM(targetUrl);
  } else {
    updateModelTransform();
  }
}

// Resize handling
window.addEventListener('resize', onWindowResize, false);
function onWindowResize() {
  const w = window.innerWidth;
  const h = window.innerHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}

Streamlit.events.addEventListener(Streamlit.RENDER_EVENT, onRender);
Streamlit.setComponentReady();

// --- Animation Loop ---
const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const delta = clock.getDelta();
  if (currentVrm) currentVrm.update(delta);
  renderer.render(scene, camera);
}
animate();