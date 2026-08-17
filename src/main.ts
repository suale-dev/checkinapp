import './styles.css';
import { FaceEngine, cosineSimilarity, type FaceObservation } from './face-engine';

type Person = { id: string; name: string; embeddings: Float32Array[] };
type Match = { name: string; score: number; known: boolean };

const app = document.querySelector<HTMLDivElement>('#app')!;
app.innerHTML = `
  <main class="app-shell">
    <header class="topbar">
      <div>
        <p class="eyebrow">ON-DEVICE POC</p>
        <h1>Face Pass</h1>
      </div>
      <button class="icon-button" id="settings-button" aria-label="Recognition settings">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 15.4a3.4 3.4 0 1 0 0-6.8 3.4 3.4 0 0 0 0 6.8Z"/><path d="M19.4 15a1.7 1.7 0 0 0 .34 1.88l.06.06-2.83 2.83-.06-.06a1.7 1.7 0 0 0-1.88-.34 1.7 1.7 0 0 0-1.03 1.56V21h-4v-.08A1.7 1.7 0 0 0 8.94 19.4a1.7 1.7 0 0 0-1.88.34l-.06.06-2.83-2.83.06-.06A1.7 1.7 0 0 0 4.6 15a1.7 1.7 0 0 0-1.53-1H3v-4h.08A1.7 1.7 0 0 0 4.6 8.94a1.7 1.7 0 0 0-.34-1.88L4.2 7l2.83-2.83.06.06A1.7 1.7 0 0 0 9 4.6a1.7 1.7 0 0 0 1-1.53V3h4v.08a1.7 1.7 0 0 0 1.06 1.53 1.7 1.7 0 0 0 1.88-.34L17 4.2 19.8 7l-.06.06a1.7 1.7 0 0 0-.34 1.88A1.7 1.7 0 0 0 20.93 10H21v4h-.08A1.7 1.7 0 0 0 19.4 15Z"/></svg>
      </button>
    </header>

    <div class="privacy-strip"><span class="pulse-dot"></span> Private session <span>•</span> Nothing leaves this phone</div>

    <nav class="tabs" aria-label="App mode">
      <button class="tab active" data-tab="enroll">Enroll</button>
      <button class="tab" data-tab="checkin">Check-in</button>
    </nav>

    <section class="camera-card">
      <video id="camera" autoplay muted playsinline></video>
      <canvas id="overlay"></canvas>
      <div class="camera-empty" id="camera-empty">
        <div class="face-glyph"><span></span></div>
        <strong>Rear camera is off</strong>
        <small>It starts only when you ask</small>
      </div>
      <div class="scan-line" id="scan-line"></div>
      <div class="camera-badge" id="camera-badge">Camera off</div>
      <button class="camera-switch" id="camera-switch" aria-label="Use front camera" title="Use front camera" hidden>
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M8.5 6.5 10 4h4l1.5 2.5H18A2.5 2.5 0 0 1 20.5 9v7A2.5 2.5 0 0 1 18 18.5H6A2.5 2.5 0 0 1 3.5 16V9A2.5 2.5 0 0 1 6 6.5h2.5Z"/>
          <circle cx="12" cy="12.5" r="3"/>
          <path class="switch-arrows" d="m7 2-2 2 2 2M17 22l2-2-2-2"/>
        </svg>
      </button>
    </section>

    <section id="enroll-panel" class="panel active">
      <div class="status-card" id="enroll-status">
        <span class="status-number">1</span>
        <div><strong>Add someone</strong><small>Enter a name, then hold one face in the frame.</small></div>
      </div>
      <label class="field-label" for="person-name">Person's name</label>
      <input id="person-name" class="text-input" maxlength="48" autocomplete="off" placeholder="e.g. Minh Nguyen" />
      <button class="primary-button" id="enroll-button"><span>Scan face</span><span aria-hidden="true">→</span></button>
      <div class="section-heading"><h2>Enrolled people</h2><span id="people-count">0</span></div>
      <div id="people-list" class="people-list"></div>
    </section>

    <section id="checkin-panel" class="panel">
      <div class="recognition-card idle" id="recognition-card">
        <div class="avatar-mark" id="match-avatar">?</div>
        <div><small id="match-kicker">READY TO SCAN</small><strong id="match-name">Waiting for a face</strong><span id="match-score">Enroll someone first</span></div>
      </div>
      <button class="primary-button" id="checkin-button"><span>Start check-in</span><span class="live-dot"></span></button>
      <div class="section-heading"><h2>This session</h2><button class="text-button" id="clear-history">Clear</button></div>
      <div id="history-list" class="history-list"><p class="empty-copy">Successful check-ins will appear here.</p></div>
    </section>
  </main>

  <dialog id="settings-dialog">
    <form method="dialog" class="settings-sheet">
      <div class="sheet-handle"></div>
      <div class="sheet-heading"><h2>Matching settings</h2><button class="icon-button" value="cancel" aria-label="Close">×</button></div>
      <label class="range-row"><span><strong>Similarity threshold</strong><small>Higher is stricter</small></span><output id="threshold-value">0.42</output></label>
      <input id="threshold" type="range" min="0.25" max="0.70" step="0.01" value="0.42" />
      <div class="range-labels"><span>More matches</span><span>Fewer false matches</span></div>
      <label class="field-label" for="cooldown">Duplicate cooldown</label>
      <select id="cooldown" class="text-input"><option value="5">5 seconds</option><option value="10" selected>10 seconds</option><option value="20">20 seconds</option><option value="30">30 seconds</option></select>
      <p class="model-note"><strong>SFace / MobileFaceNet</strong><br />128-d embeddings · ONNX Runtime WASM · stored in memory only</p>
      <button class="primary-button" value="default">Done</button>
    </form>
  </dialog>

  <div class="toast" id="toast" role="status" aria-live="polite"></div>
`;

const engine = new FaceEngine();
const video = document.querySelector<HTMLVideoElement>('#camera')!;
const overlay = document.querySelector<HTMLCanvasElement>('#overlay')!;
const overlayContext = overlay.getContext('2d')!;
const cameraEmpty = document.querySelector<HTMLDivElement>('#camera-empty')!;
const cameraBadge = document.querySelector<HTMLDivElement>('#camera-badge')!;
const cameraSwitchButton = document.querySelector<HTMLButtonElement>('#camera-switch')!;
const scanLine = document.querySelector<HTMLDivElement>('#scan-line')!;
const nameInput = document.querySelector<HTMLInputElement>('#person-name')!;
const enrollButton = document.querySelector<HTMLButtonElement>('#enroll-button')!;
const checkinButton = document.querySelector<HTMLButtonElement>('#checkin-button')!;
const peopleList = document.querySelector<HTMLDivElement>('#people-list')!;
const historyList = document.querySelector<HTMLDivElement>('#history-list')!;
const peopleCount = document.querySelector<HTMLSpanElement>('#people-count')!;
const toast = document.querySelector<HTMLDivElement>('#toast')!;
const thresholdInput = document.querySelector<HTMLInputElement>('#threshold')!;
const thresholdValue = document.querySelector<HTMLOutputElement>('#threshold-value')!;
const cooldownInput = document.querySelector<HTMLSelectElement>('#cooldown')!;

let people: Person[] = [];
let stream: MediaStream | undefined;
let modelsReady = false;
let modelsPromise: Promise<void> | undefined;
let mode: 'enroll' | 'checkin' = 'enroll';
let checkinActive = false;
let inferenceBusy = false;
let cameraSwitching = false;
let loopHandle = 0;
let lastInference = 0;
let cameraFacingMode: 'environment' | 'user' = 'environment';
const lastCheckins = new Map<string, number>();

function showToast(message: string, isError = false) {
  toast.textContent = message;
  toast.classList.toggle('error', isError);
  toast.classList.add('show');
  window.setTimeout(() => toast.classList.remove('show'), 2800);
}

function initials(name: string) {
  return name.split(/\s+/).slice(0, 2).map((part) => part[0]).join('').toUpperCase();
}

async function ensureModels() {
  if (modelsReady) return;
  if (!modelsPromise) {
    cameraBadge.textContent = 'Loading models…';
    cameraBadge.classList.add('loading');
    modelsPromise = engine.initialize().then(() => {
      modelsReady = true;
      cameraBadge.classList.remove('loading');
    }).catch((error) => {
      modelsPromise = undefined;
      throw error;
    });
  }
  await modelsPromise;
}

async function ensureCamera() {
  if (stream) return;
  if (!window.isSecureContext) throw new Error('Camera access needs HTTPS on a phone. See the README setup.');
  const videoSize = { width: { ideal: 1280 }, height: { ideal: 720 } };
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { ...videoSize, facingMode: { exact: cameraFacingMode } },
    });
  } catch (error) {
    if (!(error instanceof DOMException) || error.name !== 'OverconstrainedError') throw error;
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { ...videoSize, facingMode: { ideal: cameraFacingMode } },
    });
  }
  video.srcObject = stream;
  await video.play();
  cameraEmpty.hidden = true;
  const isFrontCamera = cameraFacingMode === 'user';
  cameraBadge.textContent = isFrontCamera ? 'Front camera' : 'Rear camera';
  cameraBadge.classList.add('live');
  cameraSwitchButton.hidden = false;
  cameraSwitchButton.setAttribute('aria-label', isFrontCamera ? 'Use rear camera' : 'Use front camera');
  cameraSwitchButton.title = isFrontCamera ? 'Use rear camera' : 'Use front camera';
  resizeOverlay();
}

function releaseCamera() {
  stream?.getTracks().forEach((track) => track.stop());
  stream = undefined;
  video.srcObject = null;
}

function stopCamera() {
  cancelAnimationFrame(loopHandle);
  checkinActive = false;
  releaseCamera();
  cameraEmpty.hidden = false;
  cameraBadge.textContent = 'Camera off';
  cameraBadge.classList.remove('live');
  cameraSwitchButton.hidden = true;
  overlayContext.clearRect(0, 0, overlay.width, overlay.height);
}

async function switchCamera() {
  if (!stream || cameraSwitching || enrollButton.disabled) return;
  cameraSwitching = true;
  cameraSwitchButton.disabled = true;
  const previousFacingMode = cameraFacingMode;
  releaseCamera();
  cameraFacingMode = previousFacingMode === 'environment' ? 'user' : 'environment';
  try {
    await ensureCamera();
    showToast(cameraFacingMode === 'user' ? 'Using front camera.' : 'Using rear camera.');
  } catch {
    releaseCamera();
    cameraFacingMode = previousFacingMode;
    try {
      await ensureCamera();
    } catch {
      stopCamera();
    }
    showToast('Could not switch camera on this device.', true);
  } finally {
    cameraSwitching = false;
    cameraSwitchButton.disabled = false;
  }
}

function resizeOverlay() {
  const rect = video.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  overlay.width = rect.width * scale;
  overlay.height = rect.height * scale;
  overlay.style.width = `${rect.width}px`;
  overlay.style.height = `${rect.height}px`;
}

function videoPointToOverlay(x: number, y: number) {
  const sourceRatio = video.videoWidth / video.videoHeight;
  const targetRatio = overlay.width / overlay.height;
  let displayedWidth = overlay.width;
  let displayedHeight = overlay.height;
  let offsetX = 0;
  let offsetY = 0;
  if (sourceRatio > targetRatio) {
    displayedWidth = overlay.height * sourceRatio;
    offsetX = (overlay.width - displayedWidth) / 2;
  } else {
    displayedHeight = overlay.width / sourceRatio;
    offsetY = (overlay.height - displayedHeight) / 2;
  }
  return { x: offsetX + x * displayedWidth, y: offsetY + y * displayedHeight };
}

function drawFaces(faces: FaceObservation[], matches: Match[] = []) {
  overlayContext.clearRect(0, 0, overlay.width, overlay.height);
  faces.forEach((face, index) => {
    const start = videoPointToOverlay(face.box.x, face.box.y);
    const end = videoPointToOverlay(face.box.x + face.box.width, face.box.y + face.box.height);
    const match = matches[index];
    const color = match?.known ? '#b9f34a' : '#ffdf72';
    overlayContext.strokeStyle = color;
    overlayContext.lineWidth = 3 * devicePixelRatio;
    overlayContext.strokeRect(start.x, start.y, end.x - start.x, end.y - start.y);
    if (match) {
      const label = `${match.name}  ${match.score.toFixed(2)}`;
      overlayContext.font = `600 ${13 * devicePixelRatio}px system-ui`;
      const padding = 7 * devicePixelRatio;
      const width = overlayContext.measureText(label).width + padding * 2;
      const height = 27 * devicePixelRatio;
      overlayContext.fillStyle = color;
      overlayContext.fillRect(start.x, Math.max(0, start.y - height), width, height);
      overlayContext.fillStyle = '#10130e';
      overlayContext.fillText(label, start.x + padding, Math.max(height - padding, start.y - padding));
    }
  });
}

function matchEmbedding(embedding: Float32Array): Match {
  let winner = { name: 'Unknown', score: -1, known: false };
  people.forEach((person) => {
    const scores = person.embeddings.map((candidate) => cosineSimilarity(embedding, candidate)).sort((a, b) => b - a);
    const score = scores.slice(0, Math.min(2, scores.length)).reduce((sum, value) => sum + value, 0) / Math.min(2, scores.length);
    if (score > winner.score) winner = { name: person.name, score, known: false };
  });
  winner.known = winner.score >= Number(thresholdInput.value);
  if (!winner.known) winner.name = 'Unknown';
  return winner;
}

function renderPeople() {
  peopleCount.textContent = String(people.length);
  peopleList.innerHTML = people.length ? people.map((person) => `
    <article class="person-row">
      <span class="person-avatar">${initials(person.name)}</span>
      <span><strong>${escapeHtml(person.name)}</strong><small>${person.embeddings.length} face samples</small></span>
      <button class="delete-button" data-delete="${person.id}" aria-label="Delete ${escapeHtml(person.name)}">×</button>
    </article>`).join('') : '<p class="empty-copy">No one enrolled yet. Add your first person above.</p>';
}

function escapeHtml(value: string) {
  const element = document.createElement('span');
  element.textContent = value;
  return element.innerHTML;
}

function setRecognition(match?: Match) {
  const card = document.querySelector<HTMLDivElement>('#recognition-card')!;
  const avatar = document.querySelector<HTMLDivElement>('#match-avatar')!;
  const kicker = document.querySelector<HTMLElement>('#match-kicker')!;
  const name = document.querySelector<HTMLElement>('#match-name')!;
  const score = document.querySelector<HTMLElement>('#match-score')!;
  card.className = `recognition-card ${match ? (match.known ? 'known' : 'unknown') : 'idle'}`;
  avatar.textContent = match?.known ? initials(match.name) : '?';
  kicker.textContent = match ? (match.known ? 'MATCH FOUND' : 'NO MATCH') : 'READY TO SCAN';
  name.textContent = match?.name ?? 'Waiting for a face';
  score.textContent = match ? `Similarity ${match.score.toFixed(3)} · threshold ${Number(thresholdInput.value).toFixed(2)}` : (people.length ? 'Point the rear camera at a face' : 'Enroll someone first');
}

function appendCheckin(match: Match) {
  const now = Date.now();
  const previous = lastCheckins.get(match.name) ?? 0;
  if (now - previous < Number(cooldownInput.value) * 1000) return;
  lastCheckins.set(match.name, now);
  historyList.querySelector('.empty-copy')?.remove();
  const item = document.createElement('article');
  item.className = 'history-row';
  item.innerHTML = `<span class="success-mark">✓</span><span><strong>${escapeHtml(match.name)}</strong><small>${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })} · ${match.score.toFixed(3)}</small></span><span>Checked in</span>`;
  historyList.prepend(item);
}

async function runEnrollment() {
  const personName = nameInput.value.trim();
  if (!personName) {
    nameInput.focus();
    showToast('Enter a name first.', true);
    return;
  }
  if (people.some((person) => person.name.toLocaleLowerCase() === personName.toLocaleLowerCase())) {
    showToast('That name is already enrolled.', true);
    return;
  }
  enrollButton.disabled = true;
  enrollButton.firstElementChild!.textContent = 'Preparing…';
  try {
    await Promise.all([ensureModels(), ensureCamera()]);
    const embeddings: Float32Array[] = [];
    const started = performance.now();
    scanLine.classList.add('active');
    while (performance.now() - started < 2000 && embeddings.length < 6) {
      const faces = engine.detect(video, performance.now());
      drawFaces(faces);
      if (faces.length === 1 && engine.isGoodEnrollmentFace(faces[0], video)) {
        embeddings.push(await engine.embed(video, faces[0]));
        enrollButton.firstElementChild!.textContent = `Capturing ${embeddings.length}/6`;
      } else {
        enrollButton.firstElementChild!.textContent = faces.length > 1 ? 'One face only' : 'Center your face';
      }
      await new Promise((resolve) => window.setTimeout(resolve, 120));
    }
    if (embeddings.length < 3) throw new Error('Not enough clear frames. Move closer, face the camera, and try again.');
    people.push({ id: crypto.randomUUID(), name: personName, embeddings });
    nameInput.value = '';
    renderPeople();
    showToast(`${personName} enrolled with ${embeddings.length} samples.`);
  } catch (error) {
    showToast(error instanceof Error ? error.message : 'Enrollment failed.', true);
  } finally {
    scanLine.classList.remove('active');
    enrollButton.disabled = false;
    enrollButton.firstElementChild!.textContent = 'Scan face';
  }
}

async function checkinLoop(timestamp: number) {
  if (!checkinActive) return;
  loopHandle = requestAnimationFrame(checkinLoop);
  if (inferenceBusy || cameraSwitching || timestamp - lastInference < 360 || video.readyState < 2) return;
  inferenceBusy = true;
  lastInference = timestamp;
  try {
    const faces = engine.detect(video, timestamp);
    const matches: Match[] = [];
    for (const face of faces) matches.push(matchEmbedding(await engine.embed(video, face)));
    drawFaces(faces, matches);
    if (matches.length) {
      const best = [...matches].sort((a, b) => b.score - a.score)[0];
      setRecognition(best);
      matches.filter((match) => match.known).forEach(appendCheckin);
    } else {
      setRecognition();
    }
  } catch (error) {
    console.error(error);
  } finally {
    inferenceBusy = false;
  }
}

async function toggleCheckin() {
  if (checkinActive) {
    stopCamera();
    checkinButton.firstElementChild!.textContent = 'Start check-in';
    setRecognition();
    return;
  }
  if (!people.length) {
    showToast('Enroll at least one person first.', true);
    return;
  }
  checkinButton.disabled = true;
  checkinButton.firstElementChild!.textContent = 'Preparing…';
  try {
    await Promise.all([ensureModels(), ensureCamera()]);
    checkinActive = true;
    checkinButton.firstElementChild!.textContent = 'Stop check-in';
    loopHandle = requestAnimationFrame(checkinLoop);
  } catch (error) {
    showToast(error instanceof Error ? error.message : 'Could not start the camera.', true);
    checkinButton.firstElementChild!.textContent = 'Start check-in';
  } finally {
    checkinButton.disabled = false;
  }
}

document.querySelectorAll<HTMLButtonElement>('.tab').forEach((tab) => tab.addEventListener('click', () => {
  mode = tab.dataset.tab as typeof mode;
  document.querySelectorAll('.tab').forEach((item) => item.classList.toggle('active', item === tab));
  document.querySelector('#enroll-panel')?.classList.toggle('active', mode === 'enroll');
  document.querySelector('#checkin-panel')?.classList.toggle('active', mode === 'checkin');
  if (mode === 'enroll' && checkinActive) toggleCheckin();
}));

enrollButton.addEventListener('click', runEnrollment);
checkinButton.addEventListener('click', toggleCheckin);
cameraSwitchButton.addEventListener('click', switchCamera);
peopleList.addEventListener('click', (event) => {
  const button = (event.target as HTMLElement).closest<HTMLButtonElement>('[data-delete]');
  if (!button) return;
  people = people.filter((person) => person.id !== button.dataset.delete);
  renderPeople();
  setRecognition();
});
document.querySelector('#clear-history')?.addEventListener('click', () => {
  historyList.innerHTML = '<p class="empty-copy">Successful check-ins will appear here.</p>';
  lastCheckins.clear();
});
document.querySelector('#settings-button')?.addEventListener('click', () => (document.querySelector<HTMLDialogElement>('#settings-dialog'))?.showModal());
thresholdInput.addEventListener('input', () => thresholdValue.value = Number(thresholdInput.value).toFixed(2));
window.addEventListener('resize', resizeOverlay);
window.addEventListener('pagehide', stopCamera);
renderPeople();
