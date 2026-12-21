const playbackView = document.getElementById('playback-view');
const playbackBackBtn = document.getElementById('playback-back-btn');
const playbackBackLabel = document.getElementById('playback-back-label');
const playbackEventInfo = document.getElementById('playback-event-info');
const playbackNav = document.querySelector('.playback-nav');
const playbackVideo = document.getElementById('playback-video');
const playbackLoading = document.getElementById('playback-loading');
const playbackScrubber = document.getElementById('playback-scrubber');
const playbackProgressFill = document.getElementById('playback-progress-fill');
const playbackCurrentTime = document.getElementById('playback-current-time');
const playbackDuration = document.getElementById('playback-duration');
const playbackMuteBtn = document.getElementById('playback-mute-btn');
const prevEventBtn = document.getElementById('prev-event-btn');
const nextEventBtn = document.getElementById('next-event-btn');
const prevEventThumb = document.getElementById('prev-event-thumb');
const nextEventThumb = document.getElementById('next-event-thumb');
const prevEventText = document.getElementById('prev-event-text');
const nextEventText = document.getElementById('next-event-text');

// The widest the prev/next buttons ever show their event's thumbnail, in CSS pixels.
const NAV_THUMB_WIDTH = 64;
// A neighbour lookup that failed is asked again after this, doubling to the cap.
const NEIGHBOUR_RETRY_MS = 2000;
const NEIGHBOUR_RETRY_MAX_MS = 30000;

let playbackHls = null;
let currentPlaybackKey = null;
// Where playback was entered from: 'strip' or 'detections' step Previous/Next
// through every camera's detections; null keeps to this camera's events.
let playbackFrom = null;
// The playing run and its neighbours in the cross-camera list, when stepping it.
let playbackNeighbours = null;
// Numbers the neighbour lookups: leaving an event bumps it, dropping answers
// that arrive for an event no longer playing.
let playbackLookup = 0;
let playbackAnimationId = null;
let isScrubbing = false;

function wirePlaybackView() {
    playbackBackBtn.addEventListener('click', () => {
        if (playbackFrom === 'strip') {
            window.location.hash = '/';
        } else if (playbackFrom === 'detections') {
            window.location.hash = '/detections';
        } else if (currentDetailCameraId) {
            window.location.hash = `/camera/${encodeURIComponent(currentDetailCameraId)}/events`;
        }
    });

    playbackScrubber.addEventListener('input', () => {
        isScrubbing = true;
        const duration = playbackVideo.duration;
        if (duration && isFinite(duration)) {
            const progress = playbackScrubber.value / 1000;
            playbackProgressFill.style.width = (progress * 100) + '%';
            playbackCurrentTime.textContent = formatTimeShort(progress * duration);
        }
    });

    playbackScrubber.addEventListener('change', () => {
        const duration = playbackVideo.duration;
        if (duration && isFinite(duration)) {
            playbackVideo.currentTime = (playbackScrubber.value / 1000) * duration;
        }
        isScrubbing = false;
    });

    playbackMuteBtn.addEventListener('click', () => {
        playbackVideo.muted = !playbackVideo.muted;
        updateMuteIcon(playbackMuteBtn, playbackVideo);
    });

    prevEventBtn.addEventListener('click', () => {
        const nav = getAdjacentEvents(currentPlaybackKey);
        if (nav.prev) window.location.hash = playbackHash(nav.prev);
    });

    nextEventBtn.addEventListener('click', () => {
        const nav = getAdjacentEvents(currentPlaybackKey);
        if (nav.next) window.location.hash = playbackHash(nav.next);
    });
}

// Stepping keeps the context playback was entered from, so a reload or Back
// lands in the same list.
function playbackHash(ev) {
    const hash = `/camera/${encodeURIComponent(ev.camera)}/events/${ev.key}`;
    return playbackFrom ? `${hash}?from=${playbackFrom}` : hash;
}

function showPlaybackView(cameraId, key, from = null) {
    cleanupDebugView();

    currentDetailCameraId = cameraId;
    playbackFrom = from;
    playbackNav.classList.toggle('cross-camera', Boolean(from));
    playbackBackLabel.textContent = { strip: 'Cameras', detections: 'Detections' }[from] || 'Events';
    const lookup = ++playbackLookup;
    if (playbackFrom) {
        // What the loaded list already knows shows at once; the server's answer
        // replaces it.
        playbackNeighbours = adjacentObjectEvents(cameraId, key);
        settlePlaybackNeighbours(cameraId, key, lookup, NEIGHBOUR_RETRY_MS);
    } else {
        playbackNeighbours = null;
        fetchWarmEvents(cameraId, { depth: 'full' }).then(() => {
            updatePlaybackNav();
        });
    }

    hideAllViews();
    playbackView.hidden = false;
    currentPlaybackKey = key;

    loadPlaybackVideo(cameraId, key);
    updatePlaybackNav();
}

function updatePlaybackInfo() {
    const timeOf = ev => new Date(ev.start_ms)
        .toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    if (playbackFrom) {
        // Stepping across cameras, so the camera is part of what is playing.
        const ev = playbackNeighbours && playbackNeighbours.current;
        playbackEventInfo.textContent = ev
            ? `${ev.camera} \u00b7 ${objectEventLabel(ev)} \u00b7 ${timeOf(ev)}`
            : currentDetailCameraId;
        return;
    }
    const ev = warmEvents.find(e => e.key === currentPlaybackKey);
    playbackEventInfo.textContent = ev
        ? `${eventTypeLabel(ev)}${chainPartLabel(ev)} \u00b7 ${timeOf(ev)}`
        : 'Event';
}

// Until the server answers, Previous/Next keep what the loaded list knew; a
// failure is retried rather than leaving a side missing for the whole visit.
async function settlePlaybackNeighbours(cameraId, key, lookup, retryMs) {
    try {
        const neighbours = await lookupObjectEventNeighbours(cameraId, key);
        if (lookup !== playbackLookup) return;
        playbackNeighbours = neighbours;
        updatePlaybackNav();
    } catch (err) {
        if (lookup !== playbackLookup) return;
        console.error('Failed to fetch neighbouring detections:', err);
        setTimeout(() => {
            if (lookup === playbackLookup) {
                settlePlaybackNeighbours(cameraId, key, lookup, Math.min(retryMs * 2, NEIGHBOUR_RETRY_MAX_MS));
            }
        }, retryMs);
    }
}

function cleanupPlaybackView() {
    if (playbackAnimationId) {
        cancelAnimationFrame(playbackAnimationId);
        playbackAnimationId = null;
    }
    if (playbackHls) { playbackHls.destroy(); playbackHls = null; }
    playbackVideo.src = '';
    currentPlaybackKey = null;
    playbackFrom = null;
    playbackNeighbours = null;
    playbackLookup++;
    isScrubbing = false;
    playbackScrubber.value = 0;
    playbackProgressFill.style.width = '0%';
}

function loadPlaybackVideo(cameraId, key) {
    const src = `api/cameras/${encodeURIComponent(cameraId)}/events/${key}/playlist.m3u8`;

    if (playbackHls) { playbackHls.destroy(); playbackHls = null; }
    playbackLoading.hidden = false;

    if (typeof Hls !== 'undefined' && Hls.isSupported()) {
        playbackHls = new Hls({ enableWorker: false, ...hlsAuthConfig() });
        playbackHls.loadSource(src);
        playbackHls.attachMedia(playbackVideo);

        playbackHls.on(Hls.Events.MANIFEST_PARSED, () => {
            playbackLoading.hidden = true;
            playbackVideo.play().catch(e => console.error('Playback failed:', e));
            startPlaybackUpdate();
        });

        playbackHls.on(Hls.Events.ERROR, (event, data) => {
            console.error('Playback HLS error:', data.type, data.details);
            if (data.fatal) {
                playbackLoading.querySelector('p').textContent = 'Playback error';
                playbackLoading.hidden = false;
            }
        });
    } else if (playbackVideo.canPlayType('application/vnd.apple.mpegurl')) {
        playbackVideo.src = authUrl(src);
        playbackVideo.addEventListener('loadedmetadata', () => {
            playbackLoading.hidden = true;
            playbackVideo.play().catch(e => console.error('Playback failed:', e));
            startPlaybackUpdate();
        }, { once: true });
    }
}

function startPlaybackUpdate() {
    if (playbackAnimationId) cancelAnimationFrame(playbackAnimationId);

    function update() {
        const duration = playbackVideo.duration;
        if (duration && isFinite(duration)) {
            if (!isScrubbing) {
                const progress = playbackVideo.currentTime / duration;
                playbackScrubber.value = Math.round(progress * 1000);
                playbackProgressFill.style.width = (progress * 100) + '%';
                playbackCurrentTime.textContent = formatTimeShort(playbackVideo.currentTime);
            }
            playbackDuration.textContent = formatTimeShort(duration);
        }
        playbackAnimationId = requestAnimationFrame(update);
    }
    update();
}

// Newer and older neighbours of the playing event, each with its camera.
function getAdjacentEvents(key) {
    if (playbackFrom) {
        return {
            prev: playbackNeighbours ? playbackNeighbours.prev : null,
            next: playbackNeighbours ? playbackNeighbours.next : null,
        };
    }
    const camera = currentDetailCameraId;
    const sorted = [...warmEvents].sort((a, b) => b.start_ms - a.start_ms);
    const idx = sorted.findIndex(e => e.key === key);
    return {
        prev: idx > 0 ? { ...sorted[idx - 1], camera } : null,
        next: idx >= 0 && idx < sorted.length - 1 ? { ...sorted[idx + 1], camera } : null,
    };
}

function updatePlaybackNav() {
    updatePlaybackInfo();
    const nav = getAdjacentEvents(currentPlaybackKey);
    const show = (btn, text, thumb, ev) => {
        btn.hidden = !ev;
        if (!ev) return;
        const time = new Date(ev.start_ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        if (playbackFrom) {
            // Across cameras the time alone does not say where the step goes. A
            // long camera name gives way before the time does.
            const camera = document.createElement('span');
            camera.className = 'nav-camera';
            camera.textContent = ev.camera;
            const at = document.createElement('span');
            at.className = 'nav-time';
            at.textContent = time;
            text.replaceChildren(camera, at);
        } else {
            text.textContent = time;
        }
        thumb.src = authUrl(`api/cameras/${encodeURIComponent(ev.camera)}/events/${ev.key}/thumbnail?${frameSizeQuery(NAV_THUMB_WIDTH)}`);
    };
    show(prevEventBtn, prevEventText, prevEventThumb, nav.prev);
    show(nextEventBtn, nextEventText, nextEventThumb, nav.next);
}
