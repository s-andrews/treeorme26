const video = document.querySelector('#preview');
const frame = document.querySelector('#frame');
const placeholder = document.querySelector('#placeholder');
const start = document.querySelector('#start');
const capture = document.querySelector('#capture');
const switchCamera = document.querySelector('#switch-camera');
const stop = document.querySelector('#stop');
const status = document.querySelector('#status');
const result = document.querySelector('#result');
const gauge = document.querySelector('.score-gauge');
const predictUrl = document.querySelector('main').dataset.predictUrl;
const modelMessage = document.querySelector('#model-message');
const modelDots = document.querySelector('#model-dots');
const modelDotSlots = [...modelDots.children];
const modelAnnouncement = document.querySelector('#model-announcement');
const narrowScreen = window.matchMedia('(max-width: 42rem)');
const tabList = document.querySelector('.panel-tabs');
const tabs = [...tabList.querySelectorAll('[role="tab"]')];
const panels = tabs.map(tab => document.getElementById(tab.getAttribute('aria-controls')));
const aboutToggle = document.querySelector('#about-toggle');
const aboutPanel = document.querySelector('#about-panel');

aboutToggle.addEventListener('click', () => {
  const expanded = aboutToggle.getAttribute('aria-expanded') === 'true';
  aboutToggle.setAttribute('aria-expanded', String(!expanded));
  aboutPanel.inert = expanded;
});

let stream;
let cameraDevices = [];
let cameraAttempt;
let request;
let activePanel = 0;
let messageTyping;

function selectPanel(index, focus = false) {
  activePanel = index;
  if (!narrowScreen.matches) return;

  tabs.forEach((tab, position) => {
    const selected = position === index;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
    panels[position].hidden = !selected;
  });
  if (focus) tabs[index].focus();
}

function updatePanelLayout() {
  tabList.hidden = !narrowScreen.matches;
  panels.forEach((panel, index) => {
    if (narrowScreen.matches) {
      panel.setAttribute('role', 'tabpanel');
      panel.setAttribute('aria-labelledby', tabs[index].id);
    } else {
      panel.removeAttribute('role');
      panel.removeAttribute('aria-labelledby');
      panel.hidden = false;
    }
  });
  selectPanel(activePanel);
}

tabs.forEach((tab, index) => {
  tab.addEventListener('click', () => selectPanel(index));
  tab.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 : 1 - index;
    selectPanel(next, true);
  });
});
narrowScreen.addEventListener('change', updatePanelLayout);
updatePanelLayout();

function setScore(score) {
  gauge.style.setProperty('--score', score);
}

function setModelMessage(message, onTyped) {
  clearInterval(messageTyping);
  const testing = message === 'Testing';
  const fullMessage = testing ? 'Testing...' : message;
  modelAnnouncement.textContent = fullMessage;
  modelDots.hidden = true;
  modelMessage.textContent = '';
  let step = 0;
  messageTyping = setInterval(() => {
    step += 1;
    if (step <= fullMessage.length) {
      modelMessage.textContent = fullMessage.slice(0, step);
      if (!testing && step === fullMessage.length) {
        clearInterval(messageTyping);
        onTyped?.();
      }
    }
    const loopStart = fullMessage.length + 6;
    if (testing && step >= loopStart) {
      // Switch from the complete centered line to fixed dot slots on the first clear.
      const dots = Math.min(3, (step - loopStart) % 9);
      modelDotSlots.forEach((dot, index) => {
        dot.style.visibility = index < dots ? 'visible' : 'hidden';
      });
      if (modelDots.hidden) {
        modelMessage.textContent = message;
        modelDots.hidden = false;
      }
    }
  }, 110);
}

setModelMessage('Model Ready');

function settlingScore(target, elapsed, sweep) {
  if (target === 0) return 0;

  // Follow the regular sweep through the first half of the distance.
  const halfway = target / 2;
  const angle = Math.acos(1 - halfway / 50);
  const halfwayTime = angle * sweep / Math.PI;
  if (elapsed <= halfwayTime) {
    return 50 - 50 * Math.cos(elapsed * Math.PI / sweep);
  }

  // Match the speed at halfway and reduce it to zero at the target.
  const speed = 50 * Math.PI / sweep * Math.sin(angle);
  const brakeTime = 3 * halfway / speed;
  const progress = Math.min(1, (elapsed - halfwayTime) / brakeTime);
  return target - halfway * (1 - progress) ** 3;
}

function sweepPointer(signal, getTarget) {
  const sweep = 2500;
  const leadIn = sweep / 2;
  const cycle = sweep * 2;

  return new Promise(resolve => {
    let frameId;
    let previousTime;
    let elapsed = 0;
    let completedCycles = 0;
    let settleStart;
    let target;

    function finish() {
      cancelAnimationFrame(frameId);
      signal.removeEventListener('abort', finish);
      resolve();
    }

    function tick(now) {
      // Count visible animation time so a background tab cannot skip the sweeps.
      elapsed += Math.min(50, now - (previousTime ?? now));
      previousTime = now;
      const sweepTime = elapsed - leadIn;
      const phase = sweepTime % cycle;
      const cycles = Math.floor(sweepTime / cycle);

      // Start the final leg at the left endpoint after at least two round trips.
      if (settleStart === undefined && cycles >= 2 && cycles > completedCycles) {
        target = getTarget();
        if (target !== undefined) settleStart = leadIn + cycles * cycle;
      }
      completedCycles = cycles;

      if (settleStart !== undefined) {
        const score = settlingScore(target, elapsed - settleStart, sweep);
        setScore(score);
        if (score === target) {
          finish();
          return;
        }
      } else if (sweepTime < 0) {
        setScore(50 - 50 * Math.sin(elapsed / leadIn * Math.PI / 2));
      } else {
        setScore(50 - 50 * Math.cos(phase / cycle * 2 * Math.PI));
      }
      frameId = requestAnimationFrame(tick);
    }

    signal.addEventListener('abort', finish, { once: true });
    frameId = requestAnimationFrame(tick);
  });
}

function closeCamera() {
  cameraAttempt = undefined;
  request?.abort();
  request = undefined;
  setScore(50);
  setModelMessage('Model Ready');
  stream?.getTracks().forEach(track => track.stop());
  stream = undefined;
  cameraDevices = [];
  video.srcObject = null;
  video.hidden = frame.hidden = capture.hidden = switchCamera.hidden = stop.hidden = result.hidden = true;
  resultSharing.reset();
  placeholder.hidden = start.hidden = false;
  start.disabled = false;
  capture.disabled = false;
  capture.textContent = 'Test Photo';
  status.textContent = '';
}

async function openCamera(constraints, attempt) {
  const openedStream = await navigator.mediaDevices.getUserMedia({
    video: { ...constraints, width: { ideal: 1280 } },
    audio: false,
  });
  if (cameraAttempt !== attempt) {
    openedStream.getTracks().forEach(track => track.stop());
    return;
  }

  stream = openedStream;
  stream.getVideoTracks().forEach(track =>
    track.addEventListener('ended', () => {
      if (stream !== openedStream) return;
      closeCamera();
      status.textContent = 'The camera disconnected.';
      selectPanel(0);
    }),
  );
  video.srcObject = stream;
  await video.play();
}

async function activateCamera(constraints, previousCamera) {
  start.disabled = true;
  capture.disabled = switchCamera.disabled = true;
  const attempt = Symbol();
  cameraAttempt = attempt;
  stream?.getTracks().forEach(track => track.stop());
  stream = undefined;
  video.srcObject = null;
  status.textContent = previousCamera ? 'Switching Camera...' : 'Waiting for Camera...';

  try {
    let message = '';
    try {
      await openCamera(constraints, attempt);
    } catch (error) {
      if (cameraAttempt !== attempt) return;
      if (!previousCamera) throw error;
      stream?.getTracks().forEach(track => track.stop());
      stream = undefined;
      await openCamera(previousCamera, attempt);
      message = 'Could not switch cameras. The previous camera is active.';
    }
    if (cameraAttempt !== attempt) return;
    // Device labels and IDs may only be available after permission is granted.
    const devices = await navigator.mediaDevices.enumerateDevices?.().catch(() => []);
    if (cameraAttempt !== attempt) return;
    cameraDevices = (devices ?? []).filter(device => device.kind === 'videoinput');
    video.hidden = capture.hidden = stop.hidden = false;
    switchCamera.hidden = cameraDevices.length < 2;
    start.hidden = placeholder.hidden = true;
    status.textContent = message;
  } catch (error) {
    if (cameraAttempt !== attempt) return;
    closeCamera();
    status.textContent = error.name === 'NotAllowedError'
      ? 'Camera access was denied. Allow access in your browser and try again.'
      : 'The camera could not be started. Check that a camera is connected and available.';
  } finally {
    if (cameraAttempt === attempt) start.disabled = capture.disabled = switchCamera.disabled = false;
  }
}

start.addEventListener('click', () => {
  if (!navigator.mediaDevices?.getUserMedia) {
    status.textContent = 'Camera access requires a supported browser on localhost or HTTPS.';
    return;
  }
  return activateCamera({ facingMode: 'user' });
});

switchCamera.addEventListener('click', () => {
  const track = stream?.getVideoTracks()[0];
  if (!track || cameraDevices.length < 2 || !frame.hidden) return;

  const { facingMode, deviceId } = track.getSettings();
  const activeIndex = cameraDevices.findIndex(device => device.deviceId === deviceId);
  const nextDevice = cameraDevices[(activeIndex + 1) % cameraDevices.length];
  const previousCamera = deviceId ? { deviceId: { exact: deviceId } } : { facingMode };
  if (facingMode === 'user' || facingMode === 'environment') {
    const opposite = facingMode === 'user' ? 'environment' : 'user';
    return activateCamera({ facingMode: { exact: opposite } }, previousCamera);
  }
  if (nextDevice.deviceId) {
    return activateCamera({ deviceId: { exact: nextDevice.deviceId } }, previousCamera);
  }
});

capture.addEventListener('click', async () => {
  if (!frame.hidden) {
    frame.hidden = result.hidden = true;
    resultSharing.reset();
    video.hidden = false;
    switchCamera.hidden = cameraDevices.length < 2;
    capture.textContent = 'Test Photo';
    status.textContent = '';
    setScore(50);
    setModelMessage('Model Ready');
    return;
  }
  if (!video.videoWidth || !stream) return;

  capture.disabled = true;
  result.hidden = true;
  const controller = new AbortController();
  request = controller;
  setModelMessage('Testing');
  let targetScore;
  const pointerFinished = sweepPointer(controller.signal, () => targetScore);

  try {
    const scale = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
    frame.width = Math.round(video.videoWidth * scale);
    frame.height = Math.round(video.videoHeight * scale);
    frame.getContext('2d').drawImage(video, 0, 0, frame.width, frame.height);
    video.hidden = true;
    frame.hidden = false;
    switchCamera.hidden = true;
    selectPanel(1, true);

    const blob = await new Promise(resolve => frame.toBlob(resolve, 'image/jpeg', 0.9));
    if (!blob) throw new Error('The photo could not be captured.');
    const data = new FormData();
    data.append('image', blob, 'webcam.jpg');
    const response = await fetch(predictUrl, {
      method: 'POST', body: data, signal: controller.signal,
    });
    const prediction = await response.json();
    if (!response.ok) throw new Error(prediction.error || 'The photo could not be classified.');
    if (request !== controller) return;
    targetScore = prediction.label === 'Person' ? prediction.confidence : 100 - prediction.confidence;
    await pointerFinished;
    if (request !== controller) return;
    const displayedConfidence = ((prediction.confidence - 50) * 2).toFixed(1);
    document.querySelector('#result-confidence').textContent = `${displayedConfidence}%`;
    const displayedLabel = prediction.label === 'Christmas tree' ? 'Christmas Tree' : prediction.label;
    document.querySelector('#result-prediction').textContent = displayedLabel;
    setModelMessage('Finished!', () => {
      result.hidden = false;
      resultSharing.prepare(frame, targetScore, displayedConfidence, displayedLabel);
    });
    status.textContent = '';
  } catch (error) {
    if (request === controller) {
      controller.abort();
      setScore(50);
      setModelMessage('Model Ready');
      selectPanel(0, true);
      status.textContent = error instanceof TypeError
        ? 'Could not reach the classifier. Check that TreeOrMe is running and try again.'
        : error.message;
    }
  } finally {
    if (request === controller) {
      request = undefined;
      capture.disabled = false;
      capture.textContent = 'Try Again';
    }
  }
});

stop.addEventListener('click', closeCamera);
window.addEventListener('pagehide', closeCamera);

