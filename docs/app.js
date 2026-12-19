import * as THREE from './vendor/three.module.js';
import { startScrollMotion } from './scroll-motion.js';

const $ = (id) => document.getElementById(id);
const fileInput = $('video-file');
const dropZone = $('drop-zone');
const video = $('preview-video');
const analyzeButton = $('analyze-button');
const modelStatus = $('model-status');
const resultValue = $('result-value');
const resultMessage = $('result-message');
const errorBanner = $('error-banner');
let selectedFile = null;
let objectUrl = null;
let session = null;
let metadata = null;
let processing = false;
let loadingSample = false;
const sampleButton = $('try-sample');

function setError(message) {
  errorBanner.textContent = message;
  errorBanner.hidden = !message;
}

function setProgress(fraction, label) {
  $('progress-wrap').hidden = false;
  $('progress-bar').style.width = `${Math.round(fraction * 100)}%`;
  $('progress-label').textContent = label;
}

function setReady() {
  const busy = processing || loadingSample;
  analyzeButton.disabled = !selectedFile || !session || busy;
  sampleButton.disabled = busy;
  fileInput.disabled = busy;
  $('change-video').disabled = busy;
}

async function loadModel() {
  try {
    if (!window.ort) throw new Error('Browser inference runtime could not load.');
    window.ort.env.wasm.numThreads = 1;
    window.ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
    const [modelResponse, loadedSession] = await Promise.all([
      fetch('./model/model.json'),
      window.ort.InferenceSession.create('./model/camus_cpu.onnx', { executionProviders: ['wasm'] }),
    ]);
    if (!modelResponse.ok) throw new Error('Model metadata could not load.');
    metadata = await modelResponse.json();
    session = loadedSession;
    modelStatus.classList.add('ready');
    modelStatus.innerHTML = '<span class="status-light"></span> Model ready';
    setReady();
  } catch (error) {
    modelStatus.innerHTML = '<span class="status-light"></span> Model unavailable';
    setError(`The model could not load in this browser: ${error.message}`);
  }
}

function releaseVideo() {
  video.pause();
  video.removeAttribute('src');
  video.load();
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
}

function waitForVideoEvent(target, success, failures = ['error'], timeout = 20000) {
  return new Promise((resolve, reject) => {
    let timer;
    const cleanup = () => {
      target.removeEventListener(success, done);
      failures.forEach((event) => target.removeEventListener(event, failed));
      clearTimeout(timer);
    };
    const done = () => { cleanup(); resolve(); };
    const failed = () => { cleanup(); reject(new Error('This video cannot be decoded by your browser. Try an MP4 or WebM clip.')); };
    target.addEventListener(success, done, { once: true });
    failures.forEach((event) => target.addEventListener(event, failed, { once: true }));
    timer = setTimeout(() => { cleanup(); reject(new Error('Video decoding timed out. Try a shorter MP4 or WebM clip.')); }, timeout);
  });
}

async function selectFile(file, isSample = false) {
  setError('');
  if (!file) return;
  if (file.size > 100 * 1024 * 1024) {
    setError('Choose a video smaller than 100 MB for this browser prototype.');
    return;
  }
  if (!file.type.startsWith('video/') && !/\.(mp4|webm|avi|ogg)$/i.test(file.name)) {
    setError('Choose a video file, preferably MP4 or WebM.');
    return;
  }
  releaseVideo();
  selectedFile = null;
  $('sample-info').hidden = true;
  resultValue.innerHTML = '—<span>%</span>';
  $('progress-wrap').hidden = true;
  setReady();
  objectUrl = URL.createObjectURL(file);
  video.src = objectUrl;
  video.load();
  try {
    if (video.readyState < 1) await waitForVideoEvent(video, 'loadedmetadata');
    if (!Number.isFinite(video.duration) || video.duration <= 0) throw new Error('This video has no usable duration.');
    selectedFile = file;
    $('sample-info').hidden = !isSample;
    $('file-name').textContent = file.name;
    $('upload-empty').hidden = true;
    $('upload-preview').hidden = false;
    resultValue.innerHTML = '—<span>%</span>';
    resultMessage.textContent = 'Video ready. Run analysis to estimate EF.';
    $('progress-wrap').hidden = true;
    setReady();
    return true;
  } catch (error) {
    releaseVideo();
    $('upload-empty').hidden = false;
    $('upload-preview').hidden = true;
    resultMessage.textContent = 'Choose another video or try the sample.';
    setError(error.message);
    return false;
  }
}

async function trySample() {
  if (processing || loadingSample) return;
  loadingSample = true;
  sampleButton.textContent = 'Loading sample…';
  setReady();
  setError('');
  try {
    const response = await fetch(new URL('./samples/camus-demo.webm', import.meta.url));
    if (!response.ok) throw new Error('The sample could not load. Please try again.');
    const blob = await response.blob();
    const loaded = await selectFile(new File([blob], 'CAMUS sample.webm', { type: 'video/webm' }), true);
    if (!loaded) return;
    resultMessage.textContent = 'Preparing the sample analysis…';
    await modelReady;
    if (!session) throw new Error('The model is unavailable. Reload the page to try again.');
    await analyze();
  } catch (error) {
    setError(error.message || 'The sample could not load. Please try again.');
  } finally {
    loadingSample = false;
    sampleButton.textContent = 'Try sample video';
    setReady();
  }
}

async function seekTo(time) {
  if (Math.abs(video.currentTime - time) < 0.004 && video.readyState >= 2) return;
  const event = waitForVideoEvent(video, 'seeked');
  video.currentTime = time;
  await event;
}

async function preprocessVideo() {
  const frameCount = metadata.input_shape[2];
  const size = metadata.input_shape[3];
  const tensor = new Float32Array(frameCount * size * size);
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) throw new Error('Canvas processing is unavailable.');
  video.pause();
  if (video.readyState < 2) await waitForVideoEvent(video, 'loadeddata');
  for (let frame = 0; frame < frameCount; frame++) {
    const time = Math.min(video.duration - 0.001, video.duration * frame / (frameCount - 1));
    await seekTo(Math.max(0, time));
    context.drawImage(video, 0, 0, size, size);
    const pixels = context.getImageData(0, 0, size, size).data;
    for (let pixel = 0; pixel < size * size; pixel++) {
      const offset = pixel * 4;
      const gray = (0.299 * pixels[offset] + 0.587 * pixels[offset + 1] + 0.114 * pixels[offset + 2]) / 255;
      tensor[frame * size * size + pixel] = (gray - metadata.pixel_mean) / metadata.pixel_std;
    }
    setProgress((frame + 1) / (frameCount + 1), `Sampling frame ${frame + 1} of ${frameCount}`);
  }
  return tensor;
}

async function analyze() {
  if (!session || !metadata || !selectedFile || processing) return;
  processing = true;
  setReady();
  setError('');
  resultMessage.textContent = 'Reading motion from your video…';
  setProgress(0, 'Preparing frames');
  try {
    const values = await preprocessVideo();
    setProgress(0.95, 'Running the model locally');
    const input = new window.ort.Tensor('float32', values, metadata.input_shape);
    const outputs = await session.run({ [metadata.input_name]: input });
    const scaled = outputs[metadata.output_name].data[0];
    const ef = scaled * metadata.target_std + metadata.target_mean;
    if (!Number.isFinite(ef)) throw new Error('The model produced an invalid result.');
    resultValue.innerHTML = `${ef.toFixed(1)}<span>%</span>`;
    resultMessage.textContent = 'Experimental estimate. CAMUS test MAE: 8.80 percentage points.';
    setProgress(1, 'Analysis complete');
  } catch (error) {
    setError(error.message || 'Analysis failed. Try a shorter MP4 or WebM video.');
    resultMessage.textContent = 'Analysis could not be completed.';
    $('progress-wrap').hidden = true;
  } finally {
    processing = false;
    setReady();
  }
}

fileInput.addEventListener('change', () => {
  if (!processing && !loadingSample) selectFile(fileInput.files?.[0]);
});
sampleButton.addEventListener('click', trySample);
$('change-video').addEventListener('click', () => fileInput.click());
analyzeButton.addEventListener('click', analyze);
for (const event of ['dragenter', 'dragover']) {
  dropZone.addEventListener(event, (e) => { e.preventDefault(); dropZone.classList.add('dragging'); });
}
for (const event of ['dragleave', 'drop']) {
  dropZone.addEventListener(event, (e) => { e.preventDefault(); dropZone.classList.remove('dragging'); });
}
dropZone.addEventListener('drop', (e) => {
  if (!processing && !loadingSample) selectFile(e.dataTransfer?.files?.[0]);
});
window.addEventListener('beforeunload', releaseVideo);
const modelReady = loadModel();

function startViewerScene(motion) {
  const canvas = $('heart-scene');
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
  } catch {
    canvas.hidden = true;
    return;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 50);
  camera.position.z = 9;
  const ringMaterial = new THREE.MeshBasicMaterial({ color: 0x8ec4b8, transparent: true, opacity: 0.18, depthWrite: false });
  const rings = [];
  for (let i = 0; i < 3; i++) {
    const ring = new THREE.Mesh(new THREE.TorusGeometry(2.75 + i * 0.43, 0.008, 4, 160), ringMaterial.clone());
    ring.rotation.set(0.4 + i * 0.17, 0.3 + i * 0.46, i * 0.4);
    ring.material.opacity = 0.2 - i * 0.045;
    scene.add(ring);
    rings.push(ring);
  }
  const points = [];
  for (let i = 0; i < 90; i++) {
    const radius = 2.8 + Math.random() * 2;
    const theta = Math.random() * Math.PI * 2;
    const phi = Math.acos(2 * Math.random() - 1);
    points.push(radius * Math.sin(phi) * Math.cos(theta), radius * Math.cos(phi), radius * Math.sin(phi) * Math.sin(theta));
  }
  const pointGeometry = new THREE.BufferGeometry();
  pointGeometry.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
  const particles = new THREE.Points(pointGeometry, new THREE.PointsMaterial({ color: 0x9bc9bb, size: 0.025, transparent: true, opacity: 0.4 }));
  scene.add(particles);

  function resize() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.render(scene, camera);
  }
  new ResizeObserver(resize).observe(canvas);
  resize();
  let visible = true;
  let animationFrame = 0;
  let previousTime = 0;
  let elapsed = 0;
  const preference = window.matchMedia('(prefers-reduced-motion: reduce)');
  function renderMotion() {
    const progress = motion.reduced ? 0 : motion.progress;
    rings[0].rotation.z = elapsed * 0.021 + progress * 0.5;
    rings[1].rotation.y = 0.76 - elapsed * 0.017 - progress * 0.4;
    rings[2].rotation.x = 0.74 + elapsed * 0.014 + progress * 0.3;
    particles.rotation.y = elapsed * 0.007 + progress * 0.12;
    camera.position.z = 9 - progress * 0.5;
    renderer.render(scene, camera);
  }
  function animate(time) {
    animationFrame = 0;
    if (!visible || document.hidden || preference.matches) return;
    if (previousTime) elapsed += Math.min((time - previousTime) / 1000, 0.05);
    previousTime = time;
    renderMotion();
    animationFrame = requestAnimationFrame(animate);
  }
  function syncAnimation() {
    cancelAnimationFrame(animationFrame);
    animationFrame = 0;
    previousTime = 0;
    if (preference.matches) {
      elapsed = 0;
      renderMotion();
    } else if (visible && !document.hidden) {
      animationFrame = requestAnimationFrame(animate);
    }
  }
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      syncAnimation();
    }).observe(canvas);
  }
  preference.addEventListener('change', syncAnimation);
  document.addEventListener('visibilitychange', syncAnimation);
  syncAnimation();
}

startViewerScene(startScrollMotion());
