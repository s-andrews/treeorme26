const video = document.querySelector('#preview');
const frame = document.querySelector('#frame');
const placeholder = document.querySelector('#placeholder');
const start = document.querySelector('#start');
const capture = document.querySelector('#capture');
const stop = document.querySelector('#stop');
const status = document.querySelector('#status');
const result = document.querySelector('#result');
const gauge = document.querySelector('.score-gauge');

let stream;
let cameraAttempt;
let request;

function setScore(score) {
  gauge.style.setProperty('--score', score);
}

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
  stream?.getTracks().forEach(track => track.stop());
  stream = undefined;
  video.srcObject = null;
  video.hidden = frame.hidden = capture.hidden = stop.hidden = result.hidden = true;
  placeholder.hidden = start.hidden = false;
  start.disabled = false;
  capture.disabled = false;
  capture.textContent = 'Take photo';
  status.textContent = '';
}

start.addEventListener('click', async () => {
  if (!navigator.mediaDevices?.getUserMedia) {
    status.textContent = 'Camera access requires a supported browser on localhost or HTTPS.';
    return;
  }

  start.disabled = true;
  const attempt = Symbol();
  cameraAttempt = attempt;
  status.textContent = 'Waiting for camera access…';
  try {
    const openedStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 1280 } },
      audio: false,
    });
    if (cameraAttempt !== attempt) {
      openedStream.getTracks().forEach(track => track.stop());
      return;
    }
    stream = openedStream;
    stream.getVideoTracks().forEach(track =>
      track.addEventListener('ended', () => {
        closeCamera();
        status.textContent = 'The camera disconnected.';
      }),
    );
    video.srcObject = stream;
    await video.play();
    if (cameraAttempt !== attempt) return;
    video.hidden = capture.hidden = stop.hidden = false;
    start.hidden = placeholder.hidden = true;
    status.textContent = '';
  } catch (error) {
    if (cameraAttempt !== attempt) return;
    closeCamera();
    status.textContent = error.name === 'NotAllowedError'
      ? 'Camera access was denied. Allow access in your browser and try again.'
      : 'The camera could not be started. Check that a camera is connected and available.';
  } finally {
    if (cameraAttempt === attempt) start.disabled = false;
  }
});

capture.addEventListener('click', async () => {
  if (!frame.hidden) {
    frame.hidden = result.hidden = true;
    video.hidden = false;
    capture.textContent = 'Take photo';
    status.textContent = '';
    setScore(50);
    return;
  }
  if (!video.videoWidth || !stream) return;

  capture.disabled = true;
  result.hidden = true;
  status.textContent = 'Classifying photo…';
  const controller = new AbortController();
  request = controller;
  let targetScore;
  const pointerFinished = sweepPointer(controller.signal, () => targetScore);

  try {
    const scale = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
    frame.width = Math.round(video.videoWidth * scale);
    frame.height = Math.round(video.videoHeight * scale);
    frame.getContext('2d').drawImage(video, 0, 0, frame.width, frame.height);
    video.hidden = true;
    frame.hidden = false;

    const blob = await new Promise(resolve => frame.toBlob(resolve, 'image/jpeg', 0.9));
    if (!blob) throw new Error('The photo could not be captured.');
    const data = new FormData();
    data.append('image', blob, 'webcam.jpg');
    const response = await fetch('/predict', {
      method: 'POST', body: data, signal: controller.signal,
    });
    const prediction = await response.json();
    if (!response.ok) throw new Error(prediction.error || 'The photo could not be classified.');
    if (request !== controller) return;
    targetScore = prediction.label === 'Person' ? prediction.confidence : 100 - prediction.confidence;
    await pointerFinished;
    if (request !== controller) return;
    document.querySelector('#result-confidence').textContent = `${prediction.confidence}%`;
    document.querySelector('#result-prediction').textContent = prediction.label.toLowerCase();
    result.hidden = false;
    status.textContent = '';
  } catch (error) {
    if (request === controller) {
      controller.abort();
      setScore(50);
      status.textContent = error instanceof TypeError
        ? 'Could not reach the classifier. Check that TreeOrMe is running and try again.'
        : error.message;
    }
  } finally {
    if (request === controller) {
      request = undefined;
      capture.disabled = false;
      capture.textContent = 'Retake photo';
    }
  }
});

stop.addEventListener('click', closeCamera);
window.addEventListener('pagehide', closeCamera);

