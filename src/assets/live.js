// Live monitor, timeline, overlays, and warm-history maps.

const liveView = document.getElementById('live-view');
const detailVideo = document.getElementById('detail-video');
const detailLoading = document.getElementById('detail-loading');
const detailCameraName = document.getElementById('detail-camera-name');
const backBtn = document.getElementById('back-btn');
const muteToggleBtn = document.getElementById('mute-toggle-btn');
const maskToggleBtn = document.getElementById('mask-toggle-btn');
const bgToggleBtn = document.getElementById('bg-toggle-btn');
const tlTrack = document.getElementById('tl-track');
const tlCanvas = document.getElementById('tl-canvas');
const tlCtx = tlCanvas.getContext('2d');
const tlMarkers = document.getElementById('tl-markers');
const tlPlayhead = document.getElementById('tl-playhead');
const tlWindowLabel = document.getElementById('tl-window-label');
const tlOffset = document.getElementById('tl-offset');
const tlTicks = document.getElementById('tl-ticks');
const historyPanel = document.getElementById('history-panel');
const historyDays = document.getElementById('history-days');
const stabilityOverlay = document.getElementById('stability-overlay');
const stabilityCtx = stabilityOverlay.getContext('2d');
const bgOverlay = document.getElementById('bg-overlay');
const bgCtx = bgOverlay.getContext('2d');
const tunerOverlay = document.getElementById('tuner-overlay');
const tunerCtx = tunerOverlay.getContext('2d');
const tunerToggleBtn = document.getElementById('tuner-toggle-btn');
const tunerReadout = document.getElementById('tuner-readout');
const tunerLegend = document.getElementById('tuner-legend');
const tunerLegendCeiling = document.getElementById('tuner-legend-ceiling');
const tunerLegendGlobalEvents = document.getElementById('tuner-legend-global-events');
const liveBtn = document.getElementById('live-btn');
const motionFilterBtn = document.getElementById('motion-filter-btn');
const historyMotionHint = document.getElementById('history-motion-hint');

// Whether the live view shows motion (timeline bars, Movement cards) next to
// object detections. Off by default; remembered per browser across cameras.
const SHOW_MOTION_STORAGE_KEY = 'camon.liveShowMotion';
let showLiveMotion = false;
try {
    showLiveMotion = localStorage.getItem(SHOW_MOTION_STORAGE_KEY) === '1';
} catch (_) { /* storage blocked: keep the default */ }

// Timeline timestamps are wall-clock anchored because hot-buffer offsets slide on eviction.
let currentDetections = []; // {id, t, object_class, confidence}
let motionSegs = [];        // {tStart, tEnd, intensity}
let lastDetIds = null;
let openMarker = null;
let tlPointerId = null;
let lastTimelineDraw = 0;
let lastTickKey = null;
const hoverCapable = window.matchMedia('(hover: hover)').matches;
let bufferDuration = 0;
let motionPoller = null;
let detectionPoller = null;
let stabilityPoller = null;
let stabilityOverlayEnabled = false;
let stabilityDrawPending = false;
let stabilityImage = null;
let rawMog2Image = null;
let morphImage = null;
let bgOverlayEnabled = false;
let bgImage = null;
let tunerEnabled = false;
let tunerSnapshot = null;
let tunerPoller = null;
let tunerHoverCell = -1;
let overlayAnimationId = null;
let isLiveScrubbing = false;
let isAtLiveEdge = true;
let detailHls = null;
let detailNative = false;
let detailPlayingHandler = null;
let detailMetadataHandler = null;
let detailSuspended = false;
let detailStatusPoller = null;
let detailStreamStatus = null;
let detailStatusMessage = null;
let detailBrowserError = null;
let detailHasPlayed = false;

function trackFraction(e) {
    const rect = tlTrack.getBoundingClientRect();
    if (rect.width === 0) return 1;
    return Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
}

function scrubPreview(e) {
    const frac = trackFraction(e);
    tlPlayhead.style.left = (frac * 100) + '%';
    const r = timelineRange();
    if (r) {
        const behind = (1 - frac) * r.range;
        tlOffset.textContent = behind < 3 ? '' : '-' + formatTimeShort(behind);
    }
}

function setLiveEdge(atEdge) {
    isAtLiveEdge = atEdge;
    liveBtn.classList.toggle('active', atEdge);
}

function wireLiveView() {
    detailVideo.addEventListener('error', () => {
        if (currentDetailCameraId && !liveView.hidden) {
            detailBrowserError = 'Cannot play stream; retrying';
            renderDetailLoading();
        }
    });
    backBtn.addEventListener('click', () => {
        window.location.hash = '/';
    });

    muteToggleBtn.addEventListener('click', () => {
        detailVideo.muted = !detailVideo.muted;
        updateMuteIcon(muteToggleBtn, detailVideo);
    });

    syncMotionFilterButton();
    motionFilterBtn.addEventListener('click', () => setShowLiveMotion(!showLiveMotion));
    historyMotionHint.addEventListener('click', () => setShowLiveMotion(!showLiveMotion));

    maskToggleBtn.addEventListener('click', () => {
        stabilityOverlayEnabled = !stabilityOverlayEnabled;
        maskToggleBtn.classList.toggle('active', stabilityOverlayEnabled);
        stabilityOverlay.hidden = !stabilityOverlayEnabled;
        if (!stabilityOverlayEnabled) {
            stabilityCtx.clearRect(0, 0, stabilityOverlay.width, stabilityOverlay.height);
            stabilityImage = null;
            rawMog2Image = null;
            morphImage = null;
        } else {
            fetchStabilityMap();
        }
    });

    bgToggleBtn.addEventListener('click', () => {
        bgOverlayEnabled = !bgOverlayEnabled;
        bgToggleBtn.classList.toggle('active', bgOverlayEnabled);
        bgOverlay.hidden = !bgOverlayEnabled;
        if (!bgOverlayEnabled) {
            bgCtx.clearRect(0, 0, bgOverlay.width, bgOverlay.height);
            bgImage = null;
        } else {
            fetchBackgroundMap();
        }
    });

    tunerToggleBtn.addEventListener('click', () => {
        tunerEnabled = !tunerEnabled;
        tunerToggleBtn.classList.toggle('active', tunerEnabled);
        tunerOverlay.hidden = !tunerEnabled;
        tunerLegend.hidden = !tunerEnabled;
        updateTunerPointerEvents();
        if (tunerEnabled) {
            fetchTunerSnapshot();
        } else {
            clearTunerOverlay();
            tunerSnapshot = null;
            tunerHoverCell = -1;
            tunerReadout.hidden = true;
        }
    });

    tunerOverlay.addEventListener('pointermove', (e) => {
        if (!tunerEnabled || maskEditEnabled) return;
        const idx = tunerCellFromEvent(e);
        if (idx < 0) {
            tunerHoverCell = -1;
            tunerReadout.hidden = true;
            return;
        }
        tunerHoverCell = idx;
        updateTunerReadout(idx);
    });
    tunerOverlay.addEventListener('pointerleave', () => {
        tunerHoverCell = -1;
        tunerReadout.hidden = true;
    });

    tlTrack.addEventListener('pointerdown', (e) => {
        if (e.target.closest('.tl-marker')) return;
        closeMarkerCard();
        tlPointerId = e.pointerId;
        isLiveScrubbing = true;
        tlTrack.setPointerCapture(e.pointerId);
        scrubPreview(e);
        e.preventDefault();
    });
    tlTrack.addEventListener('pointermove', (e) => {
        if (tlPointerId !== e.pointerId || !isLiveScrubbing) return;
        scrubPreview(e);
    });
    tlTrack.addEventListener('pointerup', (e) => {
        if (tlPointerId !== e.pointerId || !isLiveScrubbing) return;
        tlPointerId = null;
        isLiveScrubbing = false;
        const frac = trackFraction(e);
        const r = timelineRange();
        if (r) {
            detailVideo.currentTime = r.start + frac * r.range;
            setLiveEdge(frac > 0.98);
        }
    });
    tlTrack.addEventListener('pointercancel', (e) => {
        if (tlPointerId === e.pointerId) {
            tlPointerId = null;
            isLiveScrubbing = false;
        }
    });

    document.addEventListener('click', (e) => {
        if (openMarker && !e.target.closest('.tl-marker')) closeMarkerCard();
    });

    liveBtn.addEventListener('click', () => {
        if (detailHls && !seekTowardLive(detailVideo, detailHls.liveSyncPosition)) {
            try {
                if (detailVideo.buffered.length > 0) {
                    detailVideo.currentTime =
                        detailVideo.buffered.end(detailVideo.buffered.length - 1) - 0.5;
                }
            } catch (_) {
                // Detached media elements can reject buffered access.
            }
        }
        setLiveEdge(true);
    });

    // ResizeObserver covers window changes, rotation, and initial stream sizing.
    new ResizeObserver(() => {
        drawBackground();
        scheduleStabilityDraw();
        drawTunerHeatmap();
        drawMask();
    }).observe(detailVideo);
}

function showLiveView(cameraId) {
    cleanupPlaybackView();
    cleanupDebugView();

    if (currentDetailCameraId !== cameraId) {
        cleanupLiveView();
    }

    hideAllViews();
    liveView.hidden = false;
    syncDetailCameraVisibility();
    detailCameraName.textContent = cameraId;
    currentDetailCameraId = cameraId;

    if (!detailHls && !detailNative) {
        detailLoading.querySelector('p').textContent = 'Loading...';
        detailLoading.hidden = false;
        stabilityOverlay.hidden = !stabilityOverlayEnabled;
        bgOverlay.hidden = !bgOverlayEnabled;
        tunerOverlay.hidden = !tunerEnabled;
        tunerLegend.hidden = !tunerEnabled;

        if (stabilityOverlayEnabled) fetchStabilityMap();
        if (bgOverlayEnabled) fetchBackgroundMap();
        fetchMotionSettings(cameraId);

        loadDetailCamera(cameraId);
    } else {
        renderHistoryPanel();
    }
    fetchWarmEvents(cameraId, { depth: 'inline' });
}

function cleanupLiveView() {
    if (detailStatusPoller) { detailStatusPoller.stop(); detailStatusPoller = null; }
    if (overlayAnimationId) {
        cancelAnimationFrame(overlayAnimationId);
        overlayAnimationId = null;
    }
    if (motionPoller) { motionPoller.stop(); motionPoller = null; }
    if (detectionPoller) { detectionPoller.stop(); detectionPoller = null; }
    if (warmEventPoller) { warmEventPoller.stop(); warmEventPoller = null; }
    if (stabilityPoller) { stabilityPoller.stop(); stabilityPoller = null; }
    if (tunerPoller) { tunerPoller.stop(); tunerPoller = null; }
    if (detailPlayingHandler) {
        detailVideo.removeEventListener('playing', detailPlayingHandler);
        detailPlayingHandler = null;
    }
    if (detailMetadataHandler) {
        detailVideo.removeEventListener('loadedmetadata', detailMetadataHandler);
        detailMetadataHandler = null;
    }
    if (detailHls) { detailHls.destroy(); detailHls = null; }
    detailNative = false;
    detailSuspended = false;
    detailStreamStatus = null;
    detailStatusMessage = null;
    detailBrowserError = null;
    detailHasPlayed = false;
    detailVideo.src = '';
    detailVideo.removeAttribute('poster');
    currentDetections = [];
    motionSegs = [];
    lastDetIds = null;
    currentDetailCameraId = null;
    bufferDuration = 0;
    warmEvents = [];
    eventChains = new Map();
    warmEventsMayHaveMore = false;

    stabilityImage = null;
    rawMog2Image = null;
    morphImage = null;
    stabilityOverlay.hidden = true;
    stabilityOverlayEnabled = false;
    maskToggleBtn.classList.remove('active');
    stabilityCtx.clearRect(0, 0, stabilityOverlay.width, stabilityOverlay.height);

    bgImage = null;
    bgOverlay.hidden = true;
    bgOverlayEnabled = false;
    bgToggleBtn.classList.remove('active');
    bgCtx.clearRect(0, 0, bgOverlay.width, bgOverlay.height);

    tunerEnabled = false;
    tunerSnapshot = null;
    tunerHoverCell = -1;
    tunerOverlay.hidden = true;
    tunerOverlay.classList.remove('active');
    tunerToggleBtn.classList.remove('active');
    tunerReadout.hidden = true;
    tunerReadout.textContent = '';
    tunerLegend.hidden = true;
    tunerLegendCeiling.textContent = '2000';
    tunerLegendGlobalEvents.textContent = '0';
    clearTunerOverlay();

    setMaskEditEnabled(false);
    setActiveMaskLayer('movement');
    maskCtx.clearRect(0, 0, maskOverlay.width, maskOverlay.height);
    motionSettings = null;
    maskCells = [];
    detectionCells = [];
    sizeCells = [];
    currentMinContourArea = 0;
    currentCellContourAreaCeiling = 2000;
    tunerMode.value = 'off';
    settingsPanel.hidden = true;
    settingsBtn.classList.remove('active');
    clearSettingsError();

    isLiveScrubbing = false;
    tlPointerId = null;
    setLiveEdge(true);
    closeMarkerCard();
    tlMarkers.innerHTML = '';
    tlCtx.clearRect(0, 0, tlCanvas.width, tlCanvas.height);
    tlPlayhead.style.left = '100%';
    tlOffset.textContent = '';
    tlWindowLabel.textContent = '';
    tlTicks.innerHTML = '';
    lastTickKey = null;
    historyPanel.hidden = true;
    historyMotionHint.hidden = true;
    disposeEventCards(historyDays);
    historyDays.innerHTML = '';
}

function renderDetailLoading() {
    if (!currentDetailCameraId || liveView.hidden || document.hidden) return;
    if (detailStreamStatus === 'unavailable') {
        detailLoading.querySelector('p').textContent = detailStatusMessage;
        detailLoading.hidden = false;
    } else if (streamHasFailed(detailStreamStatus)) {
        showStreamFailure(detailLoading, detailStreamStatus);
    } else if (detailBrowserError) {
        detailLoading.querySelector('p').textContent = detailBrowserError;
        detailLoading.hidden = false;
    } else if (detailHasPlayed) {
        detailLoading.hidden = true;
    } else {
        detailLoading.querySelector('p').textContent = 'Loading...';
        detailLoading.hidden = false;
    }
}

function startDetailStatusPoller() {
    if (detailStatusPoller || detailSuspended || !currentDetailCameraId ||
        liveView.hidden || document.hidden) return;
    const cameraId = currentDetailCameraId;
    detailStatusPoller = startPoller(`stream status for ${cameraId}`, 5000,
        async (signal) => {
            const result = await fetchStreamStatus(cameraId, null, signal);
            if (currentDetailCameraId !== cameraId || detailSuspended ||
                liveView.hidden || document.hidden) return;
            if (streamHasFailed(result.status) && !streamHasFailed(detailStreamStatus)) {
                detailHasPlayed = false;
            }
            detailStreamStatus = result.status;
            detailStatusMessage = result.message || null;
            renderDetailLoading();
        });
}

function loadDetailCamera(cameraId) {
    const src = `api/stream/${encodeURIComponent(cameraId)}/playlist.m3u8`;
    // The hot buffer's newest keyframe as poster: the browser keeps it up until
    // the first real frame renders, so the HLS spin-up shows the scene, not black.
    // Sized to the element so a phone gets a small, fast decode instead of the
    // camera's full frame; the server never upscales past the source.
    const posterWidth = Math.ceil(
        (detailVideo.clientWidth || window.innerWidth) * (window.devicePixelRatio || 1));
    detailVideo.poster = authUrl(
        `api/cameras/${encodeURIComponent(cameraId)}/snapshot?w=${posterWidth}&t=${Date.now()}`);
    if (detailPlayingHandler) {
        detailVideo.removeEventListener('playing', detailPlayingHandler);
    }
    detailPlayingHandler = () => {
        detailHasPlayed = true;
        detailBrowserError = null;
        renderDetailLoading();
    };
    detailVideo.addEventListener('playing', detailPlayingHandler);

    if (typeof Hls !== 'undefined' && Hls.isSupported()) {
        detailHls = new Hls({
            enableWorker: true,
            autoStartLoad: false,
            liveBackBufferLength: 600,
            backBufferLength: 600,
            liveDurationInfinity: false,
            ...hlsAuthConfig(),
        });
        detailHls.loadSource(src);
        detailHls.attachMedia(detailVideo);

        detailHls.on(Hls.Events.MANIFEST_PARSED, () => {
            if (!document.hidden && !liveView.hidden) {
                detailHls.startLoad(-1);
                detailVideo.play().catch(e => console.error(`Play failed for ${cameraId}:`, e));
            }
            startOverlayUpdates();
            fetchMotionSegments(cameraId);
            fetchDetections(cameraId);
        });

        detailHls.on(Hls.Events.ERROR, (event, data) => {
            console.error(`HLS error for ${cameraId}:`, data.type, data.details);
            if (data.fatal && !detailSuspended && !document.hidden && !liveView.hidden) {
                switch (data.type) {
                    case Hls.ErrorTypes.NETWORK_ERROR:
                        detailBrowserError = 'Cannot load stream; retrying';
                        detailHls.startLoad();
                        break;
                    case Hls.ErrorTypes.MEDIA_ERROR:
                        detailBrowserError = 'Cannot play stream; retrying';
                        detailHls.recoverMediaError();
                        break;
                    default:
                        detailBrowserError = 'Stream error';
                }
                renderDetailLoading();
            }
        });
    } else if (detailVideo.canPlayType('application/vnd.apple.mpegurl')) {
        detailNative = true;
        detailVideo.src = authUrl(src);
        detailMetadataHandler = () => {
            detailMetadataHandler = null;
            if (!detailNative || currentDetailCameraId !== cameraId) return;
            if (!document.hidden && !liveView.hidden) {
                detailVideo.play().catch(e => console.error(`Play failed for ${cameraId}:`, e));
            }
            startOverlayUpdates();
            fetchMotionSegments(cameraId);
            fetchDetections(cameraId);
        };
        detailVideo.addEventListener('loadedmetadata', detailMetadataHandler, { once: true });
    } else {
        detailBrowserError = 'HLS not supported';
        renderDetailLoading();
    }
    if (document.hidden) syncDetailCameraVisibility();
    else if (detailHls || detailNative) startDetailStatusPoller();
}

function syncDetailCameraVisibility() {
    if (!detailHls && !detailNative) return;
    const suspend = document.hidden || liveView.hidden;
    if (suspend && !detailSuspended) {
        detailSuspended = true;
        detailHasPlayed = false;
        if (detailStatusPoller) { detailStatusPoller.stop(); detailStatusPoller = null; }
        detailVideo.pause();
        if (detailHls) detailHls.stopLoad();
    } else if (!suspend && detailSuspended) {
        detailSuspended = false;
        if (detailHls) {
            detailHls.startLoad(-1);
            if (isAtLiveEdge) seekTowardLive(detailVideo, detailHls.liveSyncPosition);
        }
        if (detailHls || detailVideo.readyState >= 2) {
            detailVideo.play().catch(e => console.error('Play failed after resume:', e));
        }
        renderDetailLoading();
        startDetailStatusPoller();
    }
}

// Only playback-following elements redraw per frame; polled overlays redraw on arrival or resize.
function startOverlayUpdates() {
    if (overlayAnimationId) cancelAnimationFrame(overlayAnimationId);
    function update() {
        updateTimeline();
        overlayAnimationId = requestAnimationFrame(update);
    }
    update();
}

function timelineRange() {
    const seekable = detailVideo.seekable;
    if (seekable.length === 0) return null;
    const start = seekable.start(0);
    const end = seekable.end(seekable.length - 1);
    if (end - start <= 0) return null;
    // hls.js can retain media older than the server window, where no overlay data exists.
    let range = end - start;
    if (bufferDuration > 0 && bufferDuration < range) range = bufferDuration;
    return { start: end - range, end, range };
}

function timeToFrac(t, r, nowS) {
    return 1 - (nowS - t) / r.range;
}

function updateTimeline() {
    const r = timelineRange();
    if (!r) return;

    tlWindowLabel.textContent = 'Buffer · ' + formatTimeShort(r.range);

    if (!isLiveScrubbing) {
        const current = detailVideo.currentTime;
        const frac = Math.max(0, Math.min(1, (current - r.start) / r.range));
        tlPlayhead.style.left = (frac * 100) + '%';
        const timeToLive = r.end - current;
        if (isAtLiveEdge) {
            tlOffset.textContent = '';
            if (detailHls) seekTowardLive(detailVideo, detailHls.liveSyncPosition);
        } else if (timeToLive < 3) {
            tlOffset.textContent = '';
            setLiveEdge(true);
        } else {
            tlOffset.textContent = '-' + formatTimeShort(timeToLive);
        }
    }

    const nowS = Date.now() / 1000;
    if (nowS - lastTimelineDraw >= 1) {
        lastTimelineDraw = nowS;
        drawTimelineBars(r, nowS);
        positionMarkers(r, nowS);
        renderTicks(r);
    }
}

function drawTimelineBars(r, nowS) {
    const w = tlTrack.clientWidth;
    const h = tlTrack.clientHeight;
    if (w === 0 || h === 0) return;
    const dpr = window.devicePixelRatio || 1;
    if (tlCanvas.width !== Math.round(w * dpr) || tlCanvas.height !== Math.round(h * dpr)) {
        tlCanvas.width = Math.round(w * dpr);
        tlCanvas.height = Math.round(h * dpr);
    }
    tlCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    tlCtx.clearRect(0, 0, w, h);

    const tickH = 13;
    const y = (h - tickH) / 2;
    if (showLiveMotion && motionSegs.length > 0) {
        // Motion scores have no fixed scale; normalize within the visible window.
        let maxScore = 0;
        motionSegs.forEach(s => { maxScore = Math.max(maxScore, s.intensity); });
        if (maxScore <= 0) maxScore = 1;

        tlCtx.fillStyle = '#d8d78f';
        motionSegs.forEach(s => {
            const f0 = timeToFrac(s.tStart, r, nowS);
            const f1 = timeToFrac(s.tEnd, r, nowS);
            if (f1 <= 0 || f0 >= 1) return;
            const x0 = Math.max(0, f0) * w;
            const x1 = Math.min(1, f1) * w;
            const norm = Math.min(1, s.intensity / maxScore);
            tlCtx.globalAlpha = 0.55 + 0.45 * norm;
            tlCtx.fillRect(x0, y, Math.max(2, x1 - x0 - 1), tickH);
        });
    }

    tlCtx.globalAlpha = 1;
    tlCtx.fillStyle = '#aa5042';
    currentDetections.forEach(det => {
        const frac = timeToFrac(det.t, r, nowS);
        tlCtx.fillRect(frac * w - 1.5, y, 3, tickH);
    });
    tlCtx.globalAlpha = 1;
}

function renderTicks(r) {
    const key = Math.round(r.range / 10);
    if (key === lastTickKey) return;
    lastTickKey = key;
    const parts = [];
    for (let i = 0; i <= 4; i++) {
        const behind = r.range * (1 - i / 4);
        parts.push(`<span>${behind < 3 ? 'now' : '-' + formatTimeShort(behind)}</span>`);
    }
    tlTicks.innerHTML = parts.join('');
}

function seekToTime(t) {
    const seekable = detailVideo.seekable;
    if (seekable.length === 0) return;
    const end = seekable.end(seekable.length - 1);
    const behind = Date.now() / 1000 - t;
    detailVideo.currentTime = Math.max(seekable.start(0), end - behind);
    setLiveEdge(false);
}

// <img> cannot set auth headers, so overlay URLs carry the token. Bound stalled image loads so
// one request cannot stop the poller indefinitely.
const OVERLAY_IMAGE_TIMEOUT_MS = 15000;

function loadOverlayImage(url) {
    return new Promise(resolve => {
        const owner = createImagePreloadOwner();
        let settled = false;
        const done = (value) => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            resolve(value);
        };
        const timer = setTimeout(() => {
            cancelImagePreloads(owner);
            done(null);
        }, OVERLAY_IMAGE_TIMEOUT_MS);
        enqueueImagePreload(owner, authUrl(url), done, () => done(null));
    });
}

// Swap all stages together so layers from different detector frames are never mixed.
async function fetchStabilityMap() {
    if (!stabilityOverlayEnabled || !currentDetailCameraId) return;
    const cameraId = currentDetailCameraId;
    const cam = encodeURIComponent(cameraId);
    const t = Date.now();

    const [raw, morph, filtered] = await Promise.all([
        loadOverlayImage(`api/cameras/${cam}/motion/maps/raw?t=${t}`),
        loadOverlayImage(`api/cameras/${cam}/motion/maps/morph?t=${t}`),
        loadOverlayImage(`api/cameras/${cam}/motion/maps/stability?t=${t}`),
    ]);
    if (!stabilityOverlayEnabled || currentDetailCameraId !== cameraId) return;

    rawMog2Image = raw;
    morphImage = morph;
    stabilityImage = filtered;
    scheduleStabilityDraw();
}

// Coalesce triggers because recolouring four video-sized layers is expensive.
function scheduleStabilityDraw() {
    if (stabilityDrawPending) return;
    stabilityDrawPending = true;
    requestAnimationFrame(() => {
        stabilityDrawPending = false;
        drawStability();
    });
}

function drawStability() {
    const w = detailVideo.clientWidth;
    const h = detailVideo.clientHeight;
    if (w === 0 || h === 0) return;
    if (stabilityOverlay.width !== w || stabilityOverlay.height !== h) {
        stabilityOverlay.width = w;
        stabilityOverlay.height = h;
    }
    stabilityCtx.clearRect(0, 0, w, h);

    // Paint the progressively smaller masks bottom-to-top.
    if (rawMog2Image) {
        recolorMask(rawMog2Image, w, h, 180, 60, 60, 150, 50);
    }
    if (morphImage) {
        recolorMask(morphImage, w, h, 240, 240, 0, 170, 128);
    }
    if (stabilityImage) {
        recolorMask(stabilityImage, w, h, 0, 255, 0, 180, 128);
    }
}

function recolorMask(img, w, h, r, g, b, a, threshold) {
    const tmp = document.createElement('canvas');
    tmp.width = w;
    tmp.height = h;
    const ctx = tmp.getContext('2d');
    ctx.drawImage(img, 0, 0, w, h);
    const imageData = ctx.getImageData(0, 0, w, h);
    const px = imageData.data;
    for (let i = 0; i < px.length; i += 4) {
        if (px[i] > threshold) {
            px[i]     = r;
            px[i + 1] = g;
            px[i + 2] = b;
            px[i + 3] = a;
        } else {
            px[i + 3] = 0;
        }
    }
    ctx.putImageData(imageData, 0, 0);
    stabilityCtx.drawImage(tmp, 0, 0);
}

// Failed loads clear the overlay; stale detector output would look like a quiet scene.
async function fetchBackgroundMap() {
    if (!bgOverlayEnabled || !currentDetailCameraId) return;
    const cameraId = currentDetailCameraId;
    const img = await loadOverlayImage(
        `api/cameras/${encodeURIComponent(cameraId)}/motion/maps/background?t=${Date.now()}`);
    if (!bgOverlayEnabled || currentDetailCameraId !== cameraId) return;
    bgImage = img;
    drawBackground();
}

function drawBackground() {
    const w = detailVideo.clientWidth;
    const h = detailVideo.clientHeight;
    if (w === 0 || h === 0) return;
    if (bgOverlay.width !== w || bgOverlay.height !== h) {
        bgOverlay.width = w;
        bgOverlay.height = h;
    }
    bgCtx.clearRect(0, 0, w, h);
    if (bgImage) bgCtx.drawImage(bgImage, 0, 0, w, h);
}

function clearTunerOverlay() {
    tunerCtx.setTransform(1, 0, 0, 1, 0, 0);
    tunerCtx.clearRect(0, 0, tunerOverlay.width, tunerOverlay.height);
}

function updateTunerPointerEvents() {
    const interactive = tunerEnabled && !maskEditEnabled;
    tunerOverlay.classList.toggle('active', interactive);
    if (!interactive) {
        tunerHoverCell = -1;
        tunerReadout.hidden = true;
    }
}

async function fetchTunerSnapshot(signal) {
    if (!tunerEnabled || !currentDetailCameraId) return;
    const cameraId = currentDetailCameraId;
    const response = await apiFetch(
        `api/cameras/${encodeURIComponent(cameraId)}/motion/tuner`, { signal });
    if (!tunerEnabled || currentDetailCameraId !== cameraId || !response.ok) return;
    tunerSnapshot = await response.json();
    drawTunerHeatmap();
}

function drawTunerHeatmap() {
    if (!tunerEnabled || !tunerSnapshot) return;
    const w = detailVideo.clientWidth;
    const h = detailVideo.clientHeight;
    if (w === 0 || h === 0) return;

    const dpr = window.devicePixelRatio || 1;
    const pixelW = Math.round(w * dpr);
    const pixelH = Math.round(h * dpr);
    if (tunerOverlay.width !== pixelW || tunerOverlay.height !== pixelH) {
        tunerOverlay.width = pixelW;
        tunerOverlay.height = pixelH;
    }
    tunerCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    tunerCtx.clearRect(0, 0, w, h);

    const cols = Number(tunerSnapshot.cols) || maskCols;
    const rows = Number(tunerSnapshot.rows) || maskRows;
    if (cols <= 0 || rows <= 0) return;
    const cellW = w / cols;
    const cellH = h / rows;
    const globalValue = Number(currentMinContourArea) ||
        Number(motionSettings && motionSettings.min_contour_area_min) || 0;
    const ceiling = Number(currentCellContourAreaCeiling) || 2000;
    const colorFloor = globalValue;
    const colorRange = Math.max(1, ceiling - colorFloor);
    const shadow = tunerSnapshot.mode === 'shadow';
    const cellCount = cols * rows;

    for (let i = 0; i < cellCount; i++) {
        const col = i % cols;
        const row = Math.floor(i / cols);
        const x = col * cellW;
        const y = row * cellH;
        const rawEffective = Number(tunerSnapshot.effective && tunerSnapshot.effective[i]) || 0;
        const isGlobal = rawEffective === 0;
        const effective = isGlobal ? globalValue : rawEffective;
        const t = Math.max(0, Math.min(1, (effective - colorFloor) / colorRange));
        const red = t < 0.5 ? Math.round(52 + t * 2 * 203) : 255;
        const green = t < 0.5 ? Math.round(184 + t * 2 * 31) : Math.round(215 - (t - 0.5) * 2 * 155);
        const alpha = isGlobal ? 0.12 : 0.35 + t * 0.1;
        tunerCtx.fillStyle = `rgba(${red}, ${green}, 55, ${alpha})`;
        tunerCtx.fillRect(x, y, cellW, cellH);

        const proposed = Number(tunerSnapshot.proposed && tunerSnapshot.proposed[i]) || 0;
        if (shadow && proposed > 0) {
            tunerCtx.save();
            tunerCtx.setLineDash([5, 3]);
            tunerCtx.strokeStyle = '#4de8ff';
            tunerCtx.lineWidth = 2;
            tunerCtx.strokeRect(x + 1, y + 1, Math.max(0, cellW - 2), Math.max(0, cellH - 2));
            tunerCtx.restore();
        }

        const learned = Number(tunerSnapshot.learned && tunerSnapshot.learned[i]) || 0;
        if (learned > 0) {
            const marker = Math.min(10, cellW * 0.25, cellH * 0.25);
            tunerCtx.fillStyle = '#fff';
            tunerCtx.beginPath();
            tunerCtx.moveTo(x + cellW, y);
            tunerCtx.lineTo(x + cellW - marker, y);
            tunerCtx.lineTo(x + cellW, y + marker);
            tunerCtx.closePath();
            tunerCtx.fill();
        }
    }

    const fontSize = Math.min(cellH * 0.35, cellW * 0.3, 14);
    if (fontSize >= 8) {
        tunerCtx.font = `${fontSize}px monospace`;
        tunerCtx.textAlign = 'center';
        tunerCtx.textBaseline = 'middle';
        for (let i = 0; i < cellCount; i++) {
            const col = i % cols;
            const row = Math.floor(i / cols);
            const rawEffective = Number(tunerSnapshot.effective && tunerSnapshot.effective[i]) || 0;
            const proposed = Number(tunerSnapshot.proposed && tunerSnapshot.proposed[i]) || 0;
            const useProposal = shadow && proposed > 0;
            const value = useProposal ? proposed : (rawEffective || globalValue);
            const label = `${Math.round(value)}${useProposal ? '?' : ''}`;
            const cx = col * cellW + cellW / 2;
            const cy = row * cellH + cellH / 2;
            const textW = tunerCtx.measureText(label).width;
            tunerCtx.fillStyle = 'rgba(0, 0, 0, 0.6)';
            tunerCtx.fillRect(cx - textW / 2 - 2, cy - fontSize / 2 - 1, textW + 4, fontSize + 2);
            tunerCtx.fillStyle = '#fff';
            tunerCtx.fillText(label, cx, cy);
        }
    }

    tunerCtx.setLineDash([]);
    tunerCtx.strokeStyle = 'rgba(255, 255, 255, 0.25)';
    tunerCtx.lineWidth = 1;
    for (let c = 1; c < cols; c++) {
        const x = Math.round(c * cellW) + 0.5;
        tunerCtx.beginPath();
        tunerCtx.moveTo(x, 0);
        tunerCtx.lineTo(x, h);
        tunerCtx.stroke();
    }
    for (let r = 1; r < rows; r++) {
        const y = Math.round(r * cellH) + 0.5;
        tunerCtx.beginPath();
        tunerCtx.moveTo(0, y);
        tunerCtx.lineTo(w, y);
        tunerCtx.stroke();
    }

    tunerLegendCeiling.textContent = String(Math.round(ceiling));
    tunerLegendGlobalEvents.textContent = String(Number(tunerSnapshot.global_events_in_window) || 0);
    if (tunerHoverCell >= 0) updateTunerReadout(tunerHoverCell);
}

function tunerCellFromEvent(e) {
    const rect = tunerOverlay.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0 || !tunerSnapshot) return -1;
    const cols = Number(tunerSnapshot.cols) || maskCols;
    const rows = Number(tunerSnapshot.rows) || maskRows;
    const col = Math.floor((e.clientX - rect.left) / rect.width * cols);
    const row = Math.floor((e.clientY - rect.top) / rect.height * rows);
    if (col < 0 || col >= cols || row < 0 || row >= rows) return -1;
    return row * cols + col;
}

function formatTunerNumber(value) {
    const number = Number(value) || 0;
    return String(Math.round(number));
}

function tunerAdaptationReason(status) {
    const reasons = {
        off: 'not adapting: tuner is off',
        insufficient_coverage: 'not adapting: insufficient coverage',
        below_threshold: 'not adapting: below threshold',
        cooldown: 'not adapting: cooldown or quiet dwell',
        ceiling: 'not adapting: cell ceiling reached',
        ready: 'ready to adapt',
    };
    return reasons[status] || 'adaptation status unavailable';
}

function updateTunerReadout(idx) {
    if (!tunerSnapshot || idx < 0) {
        tunerReadout.hidden = true;
        return;
    }
    const cols = Number(tunerSnapshot.cols) || maskCols;
    const row = Math.floor(idx / cols);
    const col = idx % cols;
    const base = Number(tunerSnapshot.base && tunerSnapshot.base[idx]) || 0;
    const learned = Number(tunerSnapshot.learned && tunerSnapshot.learned[idx]) || 0;
    const proposed = Number(tunerSnapshot.proposed && tunerSnapshot.proposed[idx]) || 0;
    const rawEffective = Number(tunerSnapshot.effective && tunerSnapshot.effective[idx]) || 0;
    const effective = rawEffective || Number(currentMinContourArea) || 0;
    const effectiveLabel = `${formatTunerNumber(effective)}${rawEffective === 0 ? ' (global)' : ''}`;
    const triggerFraction = Number(tunerSnapshot.trigger_fraction && tunerSnapshot.trigger_fraction[idx]) || 0;
    const percent = (triggerFraction * 100).toFixed(1).replace(/\.0$/, '');
    const adaptationStatus = tunerSnapshot.adaptation_status && tunerSnapshot.adaptation_status[idx];
    const windowMinutes = (Number(tunerSnapshot.window_secs) / 60).toFixed(1).replace(/\.0$/, '');
    const change = tunerSnapshot.last_change && tunerSnapshot.last_change[idx];
    const last = change
        ? `${change.reason} (${formatAgo(Math.max(0, (Date.now() - Number(change.wall_unix_ms)) / 1000))})`
        : 'no changes';
    tunerReadout.textContent = [
        `cell ${row + 1},${col + 1} · base ${formatTunerNumber(base)} · learned ${formatTunerNumber(learned)} · proposed ${formatTunerNumber(proposed)} · effective ${effectiveLabel}`,
        `activity: ${percent}% of analyzed segments in the last ${windowMinutes} min`,
        tunerAdaptationReason(adaptationStatus),
        `last: ${last}`,
        `mode: ${tunerSnapshot.mode} · window ${tunerSnapshot.window_full ? 'full' : 'filling'}`,
        `whole-frame events: ${Number(tunerSnapshot.global_events_in_window) || 0} in window`,
    ].join('\n');
    tunerReadout.hidden = false;
}

function fetchMotionSegments(cameraId) {
    if (motionPoller) motionPoller.stop();
    motionPoller = startPoller('motion data', 5000, async (signal) => {
        const response = await apiFetch(`api/cameras/${encodeURIComponent(cameraId)}/motion`, { signal });
        if (currentDetailCameraId !== cameraId || !response.ok) return;
        const data = await response.json();
        if (data.total_duration > 0) {
            bufferDuration = data.total_duration;
        }
        const nowS = Date.now() / 1000;
        motionSegs = (data.segments || []).map(s => ({
            tStart: nowS - (data.total_duration - s.start),
            tEnd: nowS - (data.total_duration - s.end),
            intensity: s.intensity,
        }));
        lastTimelineDraw = 0;
    });

    if (stabilityPoller) stabilityPoller.stop();
    stabilityPoller = startPoller('motion overlays', 5000, () =>
        Promise.all([fetchStabilityMap(), fetchBackgroundMap()]));

    if (tunerPoller) tunerPoller.stop();
    tunerPoller = startPoller('tuner', 5000, fetchTunerSnapshot);
}

function fetchDetections(cameraId) {
    if (detectionPoller) detectionPoller.stop();
    detectionPoller = startPoller('detection data', 5000, async (signal) => {
        const response = await apiFetch(`api/cameras/${encodeURIComponent(cameraId)}/detections`, { signal });
        if (currentDetailCameraId !== cameraId || !response.ok) return;
        const data = await response.json();
        if (data.total_duration > 0) {
            bufferDuration = data.total_duration;
        }
        const nowS = Date.now() / 1000;
        currentDetections = (data.detections || []).map(d => ({
            id: d.id,
            t: nowS - (data.total_duration - d.timestamp),
            object_class: d.object_class,
            confidence: d.confidence,
        }));
        const ids = currentDetections.map(d => d.id).join(',');
        // Rebuilding closes the open card.
        if (ids !== lastDetIds && !openMarker) {
            rebuildMarkers();
        }
    });
}

// Detections closer than this fraction of the track collapse into one
// marker with a count badge.
const CLUSTER_FRAC = 0.03;

function rebuildMarkers() {
    const r = timelineRange();
    if (!r) return;
    lastDetIds = currentDetections.map(d => d.id).join(',');
    closeMarkerCard();
    tlMarkers.innerHTML = '';
    const nowS = Date.now() / 1000;

    const sorted = [...currentDetections].sort((a, b) => b.t - a.t);
    const clusters = [];
    sorted.forEach(det => {
        const frac = timeToFrac(det.t, r, nowS);
        const near = clusters.find(c => Math.abs(c.frac - frac) < CLUSTER_FRAC);
        if (near) {
            near.dets.push(det);
        } else {
            clusters.push({ frac, dets: [det] });
        }
    });

    clusters.forEach(cluster => {
        const marker = document.createElement('div');
        marker.className = 'tl-marker';
        marker._cluster = cluster;

        const rows = cluster.dets.slice(0, 3).map(det => {
            const conf = Math.round(det.confidence * 100);
            const src = authUrl(`api/cameras/${encodeURIComponent(currentDetailCameraId)}/detections/${det.id}/frame`);
            return `<div class="tl-card-row" data-t="${det.t}">
                <img src="${esc(src)}" loading="lazy" alt="${esc(det.object_class)}">
                <div class="tl-card-text">
                    <span class="tl-card-class">${esc(det.object_class)}</span>
                    <span class="tl-card-conf">${conf}%</span>
                    <span class="tl-card-ago"></span>
                </div>
            </div>`;
        }).join('');
        const more = cluster.dets.length > 3
            ? `<div class="tl-card-more">+${cluster.dets.length - 3} more</div>`
            : '';

        marker.innerHTML = `
            <div class="tl-card">${rows}${more}</div>
            <div class="tl-dot"></div>
        `;

        marker.querySelectorAll('.tl-card-row').forEach(row => {
            row.addEventListener('click', (e) => {
                e.stopPropagation();
                seekToTime(Number(row.dataset.t));
                closeMarkerCard();
            });
        });

        // Touch needs one tap to open the hover-equivalent card before seeking.
        marker.querySelector('.tl-dot').addEventListener('click', (e) => {
            e.stopPropagation();
            if (hoverCapable || openMarker === marker) {
                seekToTime(cluster.dets[0].t);
                closeMarkerCard();
            } else {
                closeMarkerCard();
                openMarker = marker;
                marker.classList.add('open');
            }
        });

        tlMarkers.appendChild(marker);
    });

    positionMarkers(r, nowS);
}

function positionMarkers(r, nowS) {
    tlMarkers.querySelectorAll('.tl-marker').forEach(marker => {
        const cluster = marker._cluster;
        const frac = timeToFrac(cluster.dets[0].t, r, nowS);
        if (frac < 0) {
            if (openMarker === marker) closeMarkerCard();
            marker.remove();
            return;
        }
        marker.style.left = (Math.min(1, frac) * 100) + '%';
        marker.classList.toggle('edge-l', frac < 0.12);
        marker.classList.toggle('edge-r', frac > 0.88);
        marker.querySelectorAll('.tl-card-ago').forEach((el, i) => {
            const det = cluster.dets[i];
            if (det) el.textContent = formatAgo(nowS - det.t);
        });
    });
}

function closeMarkerCard() {
    if (openMarker) {
        openMarker.classList.remove('open');
        openMarker = null;
    }
}

function formatAgo(secs) {
    if (secs < 60) return `${Math.round(secs)}s ago`;
    if (secs < 3600) return `${Math.round(secs / 60)}m ago`;
    return `${Math.round(secs / 3600)}h ago`;
}

function syncMotionFilterButton() {
    motionFilterBtn.setAttribute('aria-pressed', String(showLiveMotion));
}

// Whether a collapsed event run belongs in the live view's Events panel. Only
// pure-motion runs hide: a run with any detection is an object event, and
// continuous recording is not motion.
function liveHistoryShows(run) {
    return showLiveMotion || run.eventType !== 'movement';
}

function setShowLiveMotion(show) {
    showLiveMotion = show;
    try {
        localStorage.setItem(SHOW_MOTION_STORAGE_KEY, show ? '1' : '0');
    } catch (_) { /* storage blocked: the choice lasts until reload */ }
    syncMotionFilterButton();
    lastTimelineDraw = 0;
    if (liveView.hidden || !currentDetailCameraId) return;
    renderHistoryPanel();
    // The inline fetch stops paging at a card count that depends on this
    // choice, so fetch again for the cards that are now shown.
    if (warmEventPoller && warmEventPoller.depth === 'inline') {
        warmEventPoller.stop();
        warmEventPoller = null;
        fetchWarmEvents(currentDetailCameraId, { depth: 'inline' });
    }
}

function renderHistoryPanel() {
    disposeEventCards(historyDays);
    if (warmEvents.length === 0) {
        historyPanel.hidden = true;
        historyMotionHint.hidden = true;
        historyDays.innerHTML = '';
        return;
    }
    historyPanel.hidden = false;

    const collapsed = collapseEventChains(warmEvents);
    const visible = collapsed.filter(liveHistoryShows);
    const sorted = [...visible]
        .sort((a, b) => b.event.start_ms - a.event.start_ms)
        .slice(0, 8);

    // Count the motion the shown cards span, not everything fetched: the fetch
    // can reach far past the oldest card shown.
    const oldestShownMs = sorted.length > 0 ? sorted[sorted.length - 1].event.start_ms : -Infinity;
    const motionCount = collapsed.filter(run =>
        run.eventType === 'movement' && run.event.start_ms >= oldestShownMs).length;
    if (showLiveMotion) {
        historyMotionHint.textContent = 'Hide motion';
        historyMotionHint.hidden = motionCount === 0;
    } else {
        historyMotionHint.innerHTML = '<span class="filter-dot movement"></span>' +
            `${motionCount} motion event${motionCount === 1 ? '' : 's'} hidden · <b>Show</b>`;
        historyMotionHint.hidden = motionCount === 0;
    }
    const groups = new Map();
    sorted.forEach(run => {
        const label = formatDateLabel(new Date(run.event.start_ms));
        if (!groups.has(label)) groups.set(label, []);
        groups.get(label).push(run);
    });

    historyDays.innerHTML = '';
    groups.forEach((events, label) => {
        const groupEl = document.createElement('div');
        groupEl.className = 'event-day-group';
        groupEl.dataset.day = label;

        const dayLabel = document.createElement('div');
        dayLabel.className = 'event-day-label';
        dayLabel.textContent = label;
        groupEl.appendChild(dayLabel);

        appendEventCards(groupEl, events, false);

        historyDays.appendChild(groupEl);
    });

    if (visible.length === 0) {
        const empty = document.createElement('div');
        empty.className = 'history-empty';
        empty.textContent = 'No objects detected recently';
        historyDays.appendChild(empty);
    }

    // Continuous recording can collapse hundreds of chunks into a handful of
    // cards, so the raw count must also keep the browser entry point alive.
    if (collapsed.length > 8 || warmEvents.length > 8 || warmEventsMayHaveMore) {
        const seeAll = document.createElement('div');
        seeAll.className = 'history-see-all';
        seeAll.textContent = 'Show all events ›';
        seeAll.addEventListener('click', () => {
            window.location.hash = `/camera/${encodeURIComponent(currentDetailCameraId)}/events`;
        });
        historyDays.appendChild(seeAll);
    }
}
