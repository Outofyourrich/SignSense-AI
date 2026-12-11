import {
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const API_BASE = "http://localhost:8000";
const WS_URL = "ws://localhost:8000/ws/practice";

const video = document.getElementById("webcam");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");

let handLandmarker = null;
let poseLandmarker = null;
let socket = null;
let running = false;
let currentSignId = "hello";
let currentMode = "practice"; // "practice" | "test"
let showGhost = true;
let voiceEnabled = false;
let lastSpokenHint = "";
let lastSpokenAt = 0;

let latestJointColors = {
  left_hand: "good",
  right_hand: "good",
  shoulders: "good",
  elbows: "good"
};
let latestGhostTarget = null;

let recordingCustom = false;
let customBuffer = [];


const STATUS_COLOR_MAP = {
  good: "#22c55e",
  warn: "#f59e0b",
  bad: "#ef4444"
};
const toggleDemoPic = document.getElementById("toggleDemoPic");
const demoPicContainer = document.getElementById("demoPicContainer");
const demoPicImg = document.getElementById("demoPicImg");
const demoPicCaption = document.getElementById("demoPicCaption");

function updateDemoPicture(currentSign) {
  const isEnabled = Boolean(toggleDemoPic && toggleDemoPic.checked);
  if (!demoPicContainer) return;

  if (!isEnabled) {
    demoPicContainer.classList.add("hidden");
    demoPicContainer.style.display = "none";
    return;
  }

  const activeLabel =
    currentSign ||
    window.activeSign ||
    document.querySelector("#signTitle, .sign-title, h1, h2")?.textContent?.trim() ||
    "Hello";

  window.activeSign = activeLabel;
  const signKey = String(activeLabel).toLowerCase().trim().replace(/[^a-z0-9]+/g, "_");

  const signGuides = {
    hello: "Open hand near temple/forehead, palm slightly out, gentle wave.",
    thank_you: "Flat fingers near chin/lips, move forward and slightly down.",
    please: "Flat open hand on center of chest, rub in a smooth circle.",
    help: "Closed thumbs-up fist resting on open palm, lift smoothly upward.",
    learn: "Open upward palm; bring other fingertips up into the palm."
  };
  const guideText = signGuides[signKey] || "Keep shoulders relaxed, handshape clear, and motion inside chest/shoulder frame.";

  let fallbackEl = document.getElementById("demoGuideBox");
  if (!fallbackEl) {
    fallbackEl = document.createElement("div");
    fallbackEl.id = "demoGuideBox";
    fallbackEl.style.cssText =
      "margin-top:8px;padding:12px;border-radius:8px;background:rgba(30,41,59,0.9);border:1px solid rgba(148,163,184,0.3);color:#e2e8f0;font-size:0.9rem;line-height:1.45;";
    demoPicContainer.appendChild(fallbackEl);
  }

  fallbackEl.innerHTML = `
    <div style="display:flex;align-items:center;gap:12px;">
      <svg width="56" height="56" viewBox="0 0 64 64" style="flex-shrink:0;background:rgba(15,23,42,0.8);border-radius:8px;padding:6px;border:1px solid rgba(56,189,248,0.35);">
        <circle cx="32" cy="14" r="6" fill="none" stroke="#38bdf8" stroke-width="2"/>
        <path d="M20 52 L28 32 L38 24" fill="none" stroke="#22c55e" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
        <circle cx="38" cy="24" r="4" fill="#38bdf8"/>
      </svg>
      <div>
        <div style="font-weight:600;color:#f8fafc;">${activeLabel} — Visual Form Guide</div>
        <div style="margin-top:4px;color:#cbd5e1;">${guideText}</div>
        <div style="margin-top:4px;font-size:0.78rem;color:#94a3b8;">Drop an image at <code>frontend/assets/demos/${signKey}.jpg</code> to show a custom photo.</div>
      </div>
    </div>
  `;

  if (demoPicCaption) {
    demoPicCaption.textContent = `Demo reference: ${activeLabel}`;
  }

  demoPicContainer.classList.remove("hidden");
  demoPicContainer.style.display = "block";

  if (demoPicImg) {
    demoPicImg.style.display = "none";
    demoPicImg.onload = () => {
      demoPicImg.style.display = "block";
      fallbackEl.style.display = "none";
    };
    demoPicImg.onerror = () => {
      demoPicImg.style.display = "none";
      fallbackEl.style.display = "block";
    };
    demoPicImg.src = `assets/demos/${signKey}.jpg`;
  }
}

if (toggleDemoPic) {
  toggleDemoPic.addEventListener("change", () => {
    updateDemoPicture(window.activeSign);
  });
}

document.addEventListener("click", (event) => {
  const card = event.target.closest("[data-sign], .curriculum-item, .sign-item, .sign-card, button");
  if (!card) return;
  const label = card.dataset?.sign || card.querySelector("strong, .sign-title, h3, h4")?.textContent?.trim();
  if (label && ["hello", "thank you", "please", "help", "learn"].includes(label.toLowerCase())) {
    window.activeSign = label;
    if (toggleDemoPic && toggleDemoPic.checked) {
      updateDemoPicture(label);
    }
  }
});

function speakHint(text) {
  if (!voiceEnabled || !("speechSynthesis" in window) || !text) return;
  const now = Date.now();
  if (text === lastSpokenHint && now - lastSpokenAt < 5000) return;
  if (now - lastSpokenAt < 3000) return;
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text);
  utter.rate = 1.05;
  window.speechSynthesis.speak(utter);
  lastSpokenHint = text;
  lastSpokenAt = now;
}

async function initMediaPipe() {
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );

  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU"
    },
    runningMode: "VIDEO",
    numHands: 2
  });

  poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
      delegate: "GPU"
    },
    runningMode: "VIDEO",
    numPoses: 1
  });
}

async function loadSigns() {
  const res = await fetch(`${API_BASE}/api/v1/signs`);
  const data = await res.json();
  const listEl = document.getElementById("signList");
  listEl.innerHTML = "";

  data.signs.forEach((sign) => {
    const div = document.createElement("div");
    div.className = `sign-item ${sign.id === currentSignId ? "active" : ""} ${
      sign.progress.mastered ? "mastered" : ""
    }`;
    div.innerHTML = `
      <div>
        <strong>${sign.title}</strong>
        <div class="meta">${sign.difficulty} • Best: ${sign.progress.best_score}%</div>
      </div>
      <span>${sign.progress.mastered ? "✓" : "→"}</span>
    `;
    div.onclick = () => selectSign(sign);
    listEl.appendChild(div);
  });

  const statsRes = await fetch(`${API_BASE}/api/v1/analytics`);
  const stats = await statsRes.json();
  document.getElementById(
    "globalStats"
  ).textContent = `Mastered: ${stats.mastered_signs} / ${stats.total_signs} • Avg Best: ${stats.average_best_score}%`;
}

function selectSign(sign) {
  currentSignId = sign.id;
  document.getElementById("currentSignTitle").textContent = sign.title;
  document.getElementById("signDifficulty").textContent = sign.difficulty;
  document.getElementById("signTip").textContent = sign.tip;
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ action: "reset" }));
  }
  loadSigns();
}

function connectSocket() {
  socket = new WebSocket(WS_URL);
  socket.onopen = () => {
    document.getElementById("hudStatus").textContent = "Live Tracking Active";
  };
  socket.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.status === "buffering") {
      document.getElementById("hudStatus").textContent = `Capturing (${msg.frames_collected}/${msg.target_frames})`;
    } else if (msg.status === "evaluated") {
      const scoreEl = document.getElementById("scoreDisplay");
      scoreEl.textContent = `${msg.score}%`;
      scoreEl.style.color = msg.passed ? "#22c55e" : "#38bdf8";
      document.getElementById("hudStatus").textContent = msg.passed
        ? `Passed (${currentMode.toUpperCase()})!`
        : "Adjust Posture / Form";

      if (msg.joint_colors) latestJointColors = msg.joint_colors;
      if (msg.ghost_target) latestGhostTarget = msg.ghost_target;

      if (msg.metrics) {
        document.getElementById("mPosture").textContent = `${msg.metrics.posture}%`;
        document.getElementById("mZone").textContent = `${msg.metrics.signing_zone}%`;
        document.getElementById("mHand").textContent = `${msg.metrics.hand_clarity}%`;
        document.getElementById("mSmooth").textContent = `${msg.metrics.smoothness}%`;
      }

      const fbList = document.getElementById("feedbackList");
      fbList.innerHTML = msg.hints.map((h) => `<li>${h}</li>`).join("");
      if (msg.hints && msg.hints.length > 0 && !msg.passed) {
        speakHint(msg.hints[0]);
      }
      if (msg.passed) loadSigns();
    }
  };
}

function buildFeatureVector(handRes, poseRes) {
  const leftHand = new Array(63).fill(0);
  const rightHand = new Array(63).fill(0);
  const upperBody = new Array(12).fill(0);

  if (handRes.landmarks && handRes.handednesses) {
    handRes.landmarks.forEach((lmList, idx) => {
      const label = handRes.handednesses[idx][0].categoryName;
      const flat = lmList.flatMap((p) => [p.x, p.y, p.z]);
      if (label === "Left") leftHand.splice(0, 63, ...flat);
      else rightHand.splice(0, 63, ...flat);
    });
  }

  if (poseRes.landmarks && poseRes.landmarks[0]) {
    const pose = poseRes.landmarks[0];
    [11, 12, 13, 14].forEach((jointIdx, i) => {
      const p = pose[jointIdx];
      upperBody[i * 3] = p.x;
      upperBody[i * 3 + 1] = p.y;
      upperBody[i * 3 + 2] = p.z;
    });
  }

  return [...leftHand, ...rightHand, ...upperBody];
}

function drawGhostTarget() {
  if (!showGhost || currentMode === "test" || !latestGhostTarget) return;
  const cx = latestGhostTarget.x * canvas.width;
  const cy = latestGhostTarget.y * canvas.height;
  const r = latestGhostTarget.radius * canvas.width;

  ctx.save();
  ctx.setLineDash([7, 6]);
  ctx.strokeStyle = "rgba(56, 189, 248, 0.75)";
  ctx.fillStyle = "rgba(56, 189, 248, 0.10)";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Inner reference dot
  ctx.setLineDash([]);
  ctx.fillStyle = "rgba(56, 189, 248, 0.85)";
  ctx.beginPath();
  ctx.arc(cx, cy, 5, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function drawSkeleton(handRes, poseRes) {
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  drawGhostTarget();

  if (handRes.landmarks && handRes.handednesses) {
    handRes.landmarks.forEach((lmList, idx) => {
      const label = handRes.handednesses[idx][0].categoryName;
      const status =
        label === "Left" ? latestJointColors.left_hand : latestJointColors.right_hand;
      ctx.fillStyle = STATUS_COLOR_MAP[status] || "#38bdf8";

      lmList.forEach((pt) => {
        ctx.beginPath();
        ctx.arc(pt.x * canvas.width, pt.y * canvas.height, 4.5, 0, 2 * Math.PI);
        ctx.fill();
      });
    });
  }

  if (poseRes.landmarks && poseRes.landmarks[0]) {
    const pose = poseRes.landmarks[0];

    // Draw shoulder line
    const ls = pose[11];
    const rs = pose[12];
    ctx.strokeStyle = STATUS_COLOR_MAP[latestJointColors.shoulders] || "#22c55e";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(ls.x * canvas.width, ls.y * canvas.height);
    ctx.lineTo(rs.x * canvas.width, rs.y * canvas.height);
    ctx.stroke();

    // Shoulders (11, 12)
    ctx.fillStyle = STATUS_COLOR_MAP[latestJointColors.shoulders] || "#22c55e";
    [11, 12].forEach((idx) => {
      const pt = pose[idx];
      ctx.beginPath();
      ctx.arc(pt.x * canvas.width, pt.y * canvas.height, 6.5, 0, 2 * Math.PI);
      ctx.fill();
    });

    // Elbows (13, 14)
    ctx.fillStyle = STATUS_COLOR_MAP[latestJointColors.elbows] || "#38bdf8";
    [13, 14].forEach((idx) => {
      const pt = pose[idx];
      ctx.beginPath();
      ctx.arc(pt.x * canvas.width, pt.y * canvas.height, 5.5, 0, 2 * Math.PI);
      ctx.fill();
    });
  }
}

let lastVideoTime = -1;
function predictLoop() {
  if (!running) return;

  if (video.currentTime !== lastVideoTime && handLandmarker && poseLandmarker) {
    lastVideoTime = video.currentTime;
    const now = performance.now();
    const handRes = handLandmarker.detectForVideo(video, now);
    const poseRes = poseLandmarker.detectForVideo(video, now);

    drawSkeleton(handRes, poseRes);
    const vector = buildFeatureVector(handRes, poseRes);

    if (recordingCustom) {
      customBuffer.push(vector);
      document.getElementById("customStatus").textContent = `Recording: ${customBuffer.length}/30 frames`;
      if (customBuffer.length >= 30) {
        finishCustomRecording();
      }
    } else if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(
        JSON.stringify({
          sign_id: currentSignId,
          mode: currentMode,
          landmarks: vector
        })
      );
    }
  }
  requestAnimationFrame(predictLoop);
}

// Mode & Toggle Controls
document.getElementById("practiceModeBtn").onclick = () => {
  currentMode = "practice";
  document.getElementById("practiceModeBtn").classList.add("active");
  document.getElementById("testModeBtn").classList.remove("active");
};

document.getElementById("testModeBtn").onclick = () => {
  currentMode = "test";
  document.getElementById("testModeBtn").classList.add("active");
  document.getElementById("practiceModeBtn").classList.remove("active");
};

document.getElementById("ghostToggleBtn").onclick = (e) => {
  showGhost = !showGhost;
  e.target.textContent = `Ghost Target: ${showGhost ? "ON" : "OFF"}`;
  e.target.classList.toggle("active-toggle", showGhost);
};

document.getElementById("voiceToggleBtn").onclick = (e) => {
  voiceEnabled = !voiceEnabled;
  e.target.textContent = `Voice Coach: ${voiceEnabled ? "ON" : "OFF"}`;
  e.target.classList.toggle("active-toggle", voiceEnabled);
};

// Custom Sign Recorder
document.getElementById("recordCustomBtn").onclick = () => {
  const name = document.getElementById("customSignName").value.trim();
  if (!name) return alert("Enter a name for your custom sign first.");
  if (!running) return alert("Start the camera first!");
  customBuffer = [];
  recordingCustom = true;
};

async function finishCustomRecording() {
  recordingCustom = false;
  const name = document.getElementById("customSignName").value.trim();
  await fetch(`${API_BASE}/api/v1/custom-signs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, frames: customBuffer })
  });
  document.getElementById("customStatus").textContent = `Saved "${name}"!`;
  document.getElementById("customSignName").value = "";
  loadSigns();
}

document.getElementById("toggleCamBtn").onclick = async () => {
  if (running) {
    running = false;
    video.srcObject?.getTracks().forEach((t) => t.stop());
    document.getElementById("toggleCamBtn").textContent = "Start Camera";
    document.getElementById("hudStatus").textContent = "Camera Offline";
    return;
  }

  document.getElementById("hudStatus").textContent = "Loading AI Vision Models...";
  if (!handLandmarker) await initMediaPipe();

  const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
  video.srcObject = stream;
  await video.play();

  connectSocket();
  running = true;
  document.getElementById("toggleCamBtn").textContent = "Stop Camera";
  predictLoop();
};

document.getElementById("resetBufferBtn").onclick = () => {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ action: "reset" }));
  }
  document.getElementById("scoreDisplay").textContent = "--%";
};

loadSigns();