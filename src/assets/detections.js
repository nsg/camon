// Object detections across every camera: the front page's strip, the Detections
// screen, and the list Previous/Next steps through in playback entered from either.

const detectionStrip = document.getElementById('detection-strip');
const detectionStripRow = document.getElementById('detection-strip-row');
const detectionsView = document.getElementById('detections-view');
const detectionsBackBtn = document.getElementById('detections-back-btn');
const detectionsList = document.getElementById('detections-list');
const detectionsSentinel = document.getElementById('detections-sentinel');

const OBJECT_EVENTS_PAGE = 100;
const OBJECT_EVENTS_POLL_MS = 15000;
// Strip layout, in CSS pixels; style.css sizes .det-strip-more and the gap the same.
const STRIP_FRAME_MIN_WIDTH = 120;
const STRIP_MORE_WIDTH = 76;
const STRIP_GAP = 8;
const DETECTION_TILE_MIN_WIDTH = 150;

let objectEvents = [];          // newest first, as /api/object-events serves them
let objectEventsDone = false;   // the oldest stored run is loaded
let objectEventsLoaded = false; // at least one head page has answered
let objectEventsPoller = null;
let objectEventsOlder = null;   // the in-flight older-page load, shared by callers
// Bumped by every head refresh, so only the latest refresh's answer lands.
let objectEventsGeneration = 0;
let stripSignature = null;
let detectionsSignature = null;
let detectionsObserver = null;

function mapObjectEvent(ev) {
    return {
        ...ev,
        key: eventKey(ev),
        start_ms: Number(BigInt(ev.start_pts_ns) / 1_000_000n),
    };
}

// Runs are matched by identity, never by comparing positions: the client
// cannot order camera names exactly as the server does.
function objectEventId(ev) {
    return `${ev.camera}\n${ev.key}`;
}

// Resolves to null when storage is disabled (404): there is nothing to show.
// Any other failure throws, so callers keep what they already have rather than
// mistaking a passing 503 for an empty history.
async function fetchObjectEvents(params, signal) {
    const query = new URLSearchParams({ limit: OBJECT_EVENTS_PAGE, ...params });
    const response = await apiFetch(`api/object-events?${query}`, { signal });
    if (response.status === 404) return null;
    if (!response.ok) throw new Error(`object events: HTTP ${response.status}`);
    return (await response.json()).map(mapObjectEvent);
}

function objectEventsTailId() {
    const tail = objectEvents[objectEvents.length - 1];
    return tail ? objectEventId(tail) : null;
}

// A fresh head page replaces the runs it covers. The loaded tail is kept only
// when the page reaches into it — the page's oldest run is one already loaded —
// since otherwise runs between the two were never fetched; then paging starts
// over from the page.
function mergeObjectEventHead(fresh) {
    objectEventsLoaded = true;
    if (fresh.length < OBJECT_EVENTS_PAGE) {
        objectEvents = fresh;
        objectEventsDone = true;
        return;
    }
    const oldestId = objectEventId(fresh[fresh.length - 1]);
    const at = objectEvents.findIndex(ev => objectEventId(ev) === oldestId);
    if (at < 0) {
        objectEvents = fresh;
        objectEventsDone = false;
        return;
    }
    const fresher = new Set(fresh.map(objectEventId));
    objectEvents = fresh.concat(objectEvents.slice(at + 1).filter(ev => !fresher.has(objectEventId(ev))));
}

async function refreshObjectEvents(signal) {
    const generation = ++objectEventsGeneration;
    // A failure throws past here, leaving the list as it was until the next poll.
    const fresh = await fetchObjectEvents({}, signal);
    if (generation !== objectEventsGeneration) return;
    if (!fresh) {
        objectEventsLoaded = true;
        objectEvents = [];
        objectEventsDone = true;
    } else {
        mergeObjectEventHead(fresh);
    }
    renderObjectEventViews();
    // The screen may have stopped paging on a failed or dropped page; a refresh
    // that answered is the cue to look again.
    if (!detectionsView.hidden) fillDetections();
}

function loadOlderObjectEvents() {
    if (objectEventsOlder) return objectEventsOlder;
    const after = objectEvents[objectEvents.length - 1];
    // Nothing to page from until a head page has answered.
    if (objectEventsDone || !after) return Promise.resolve();
    const afterId = objectEventId(after);
    const load = (async () => {
        try {
            const page = await fetchObjectEvents({ before: after.key, before_camera: after.camera });
            // A head refresh may have moved the tail meanwhile; this page only
            // continues a list that still ends where it was asked from. A
            // refresh that only re-fetched the same runs leaves the tail where
            // it was, though not the same object.
            if (!page || objectEventsTailId() !== afterId) return;
            const known = new Set(objectEvents.map(objectEventId));
            objectEvents = objectEvents.concat(page.filter(ev => !known.has(objectEventId(ev))));
            if (page.length < OBJECT_EVENTS_PAGE) objectEventsDone = true;
        } catch (err) {
            console.error('Failed to fetch older detections:', err);
        }
        renderObjectEventViews();
    })();
    // Cleared once settled, and only if still the load in flight — set after the
    // body has started, so the guard holds however quickly the body finishes.
    objectEventsOlder = load;
    const clear = () => { if (objectEventsOlder === load) objectEventsOlder = null; };
    load.then(clear, clear);
    return load;
}

function startObjectEventPolling() {
    if (objectEventsPoller) return;
    objectEventsPoller = startPoller('detections', OBJECT_EVENTS_POLL_MS, refreshObjectEvents);
}

function stopObjectEventPolling() {
    if (objectEventsPoller) { objectEventsPoller.stop(); objectEventsPoller = null; }
}

function renderObjectEventViews() {
    if (!gridView.hidden) renderDetectionStrip();
    if (!detectionsView.hidden) renderDetectionsList();
}

// Everything a rendering shows: a run gains classes as later chunks see more,
// and day labels shift at midnight, so both count as a change.
function renderSignature(events) {
    const today = new Date().toDateString();
    return `${today}|${events.map(ev =>
        `${objectEventId(ev)}\n${(ev.object_classes || []).join(',')}\n${ev.recovered ? 1 : 0}`).join('|')}`;
}

// Runs are grouped by local calendar day, year included, so the same date a
// year apart stays two days.
function localDayKey(ms) {
    const d = new Date(ms);
    return `${d.getFullYear()}-${d.getMonth() + 1}-${d.getDate()}`;
}

function detectionDayLabel(ms) {
    const date = new Date(ms);
    if (date.getFullYear() === new Date().getFullYear()) return formatDateLabel(date);
    return date.toLocaleDateString([], { weekday: 'short', year: 'numeric', month: 'short', day: 'numeric' });
}

function objectEventLabel(ev) {
    const classes = ev.object_classes || [];
    if (classes.length === 0) return 'Object';
    return classes.map(name => {
        const value = String(name);
        return value.charAt(0).toUpperCase() + value.slice(1);
    }).join(', ');
}

function objectEventHref(ev, from) {
    return `#/camera/${encodeURIComponent(ev.camera)}/events/${ev.key}?from=${from}`;
}

function objectEventThumbnail(ev, cssWidth) {
    return authUrl(`api/cameras/${encodeURIComponent(ev.camera)}/events/${encodeURIComponent(ev.key)}/thumbnail?${frameSizeQuery(cssWidth)}`);
}

function detectionFrame(ev, from, cssWidth) {
    const label = objectEventLabel(ev);
    const time = formatEventClock(ev.start_ms, false);
    const recovered = ev.recovered
        ? ' <span class="event-recovered-badge" title="Recovered after an interruption — footage may be truncated">⚠</span>'
        : '';
    return `<a class="det-frame" href="${esc(objectEventHref(ev, from))}"
            title="${esc(`${label} · ${ev.camera} · ${time}`)}">
        <img class="det-frame-image" src="${esc(objectEventThumbnail(ev, cssWidth))}" alt="" loading="lazy" draggable="false">
        <span class="event-card-badge object">${eventObjectIcon(ev.object_classes || [])}<span class="event-card-badge-label">${esc(label)}${recovered}</span></span>
        <span class="det-frame-meta"><span class="det-frame-camera">${esc(ev.camera)}</span><span class="det-frame-time">${esc(time)}</span></span>
    </a>`;
}

// A thumbnail that will not load leaves the frame black instead of a broken image.
function hideBrokenFrames(container) {
    container.querySelectorAll('.det-frame-image').forEach(img => {
        img.addEventListener('error', () => { img.hidden = true; }, { once: true });
    });
}

// The strip never scrolls: it holds as many frames as fit beside the More tile.
function renderDetectionStrip() {
    if (objectEvents.length === 0) {
        detectionStrip.hidden = true;
        stripSignature = null;
        return;
    }
    detectionStrip.hidden = false;
    const width = detectionStripRow.clientWidth || window.innerWidth;
    const count = Math.max(1, Math.floor(
        (width - STRIP_MORE_WIDTH) / (STRIP_FRAME_MIN_WIDTH + STRIP_GAP)));
    const shown = objectEvents.slice(0, count);
    const frameWidth = (width - STRIP_MORE_WIDTH - STRIP_GAP * count) / count;
    const signature = `${count}|${frameSizeQuery(frameWidth)}|${renderSignature(shown)}`;
    if (signature === stripSignature) return;
    stripSignature = signature;

    let html = '';
    let day = localDayKey(shown[0].start_ms);
    shown.forEach(ev => {
        const evDay = localDayKey(ev.start_ms);
        if (evDay !== day) {
            html += `<span class="det-strip-day">${esc(detectionDayLabel(ev.start_ms))}</span>`;
            day = evDay;
        }
        html += detectionFrame(ev, 'strip', frameWidth);
    });
    html += `<a class="det-strip-more" href="#/detections">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8.59 16.59 13.17 12 8.59 7.41 10 6l6 6-6 6z"/></svg>More</a>`;
    detectionStripRow.innerHTML = html;
    hideBrokenFrames(detectionStripRow);
}

function startDetectionStrip() {
    stripSignature = null;
    renderDetectionStrip();
    startObjectEventPolling();
}

function wireDetections() {
    detectionsBackBtn.addEventListener('click', () => { window.location.hash = '/'; });
    if (typeof ResizeObserver !== 'undefined') {
        new ResizeObserver(() => { if (!gridView.hidden) renderDetectionStrip(); })
            .observe(detectionStripRow);
    } else {
        window.addEventListener('resize', () => { if (!gridView.hidden) renderDetectionStrip(); });
    }
}

function showDetectionsView() {
    cleanupLiveView();
    cleanupPlaybackView();
    cleanupDebugView();
    hideAllViews();
    detectionsView.hidden = false;
    detectionsSignature = null;
    renderDetectionsList();
    startObjectEventPolling();
    if (typeof IntersectionObserver !== 'undefined') {
        detectionsObserver = new IntersectionObserver(entries => {
            if (entries.some(entry => entry.isIntersecting)) fillDetections();
        }, { rootMargin: '600px 0px' });
        detectionsObserver.observe(detectionsSentinel);
    }
}

function hideDetectionsView() {
    detectionsView.hidden = true;
    if (detectionsObserver) { detectionsObserver.disconnect(); detectionsObserver = null; }
}

// Load older pages while the end of the list is in or near view: the observer
// only fires on a change, and a tall screen can still show the end after a page.
// A page dropped because a head refresh moved the tail is asked again from the
// new tail; one that failed waits for the next refresh or scroll to try again.
async function fillDetections() {
    while (!detectionsView.hidden && !objectEventsDone) {
        const rect = detectionsSentinel.getBoundingClientRect();
        if (rect.top > window.innerHeight + 600) return;
        const before = objectEvents.length;
        const tail = objectEventsTailId();
        await loadOlderObjectEvents();
        if (objectEvents.length === before && objectEventsTailId() === tail) return;
    }
}

function renderDetectionsList() {
    const signature = `${objectEventsLoaded}|${objectEventsDone}|${renderSignature(objectEvents)}`;
    if (signature === detectionsSignature) return;
    detectionsSignature = signature;

    if (objectEvents.length === 0) {
        detectionsList.innerHTML = objectEventsLoaded
            ? '<div class="event-list-empty">No detections stored</div>'
            : '';
        return;
    }

    const width = detectionsList.clientWidth || window.innerWidth;
    const columns = Math.max(1, Math.floor((width + STRIP_GAP) / (DETECTION_TILE_MIN_WIDTH + STRIP_GAP)));
    const tileWidth = (width - STRIP_GAP * (columns - 1)) / columns;

    const groups = new Map();
    objectEvents.forEach(ev => {
        const day = localDayKey(ev.start_ms);
        if (!groups.has(day)) groups.set(day, []);
        groups.get(day).push(ev);
    });
    const days = [...groups.values()];
    detectionsList.innerHTML = days.map((events, i) => {
        const label = detectionDayLabel(events[0].start_ms);
        // The oldest day shown may continue on a page not loaded yet.
        const partial = i === days.length - 1 && !objectEventsDone;
        const count = `${events.length}${partial ? '+' : ''} detection${events.length === 1 && !partial ? '' : 's'}`;
        return `<div class="event-day-group">
            <div class="event-day-header">
                <div class="event-day-label">${esc(label)}</div>
                <div class="event-day-summary">${esc(count)}</div>
            </div>
            <div class="det-grid">${events.map(ev => detectionFrame(ev, 'detections', tileWidth)).join('')}</div>
        </div>`;
    }).join('');
    hideBrokenFrames(detectionsList);
    fillDetections();
}

// Playback entered from the strip or the Detections screen steps to the runs
// beside the one playing. They are asked of the server by position, so a link
// deep in the list finds them without walking down from the newest, and the
// shared list the strip and screen show is left alone.
async function lookupObjectEventNeighbours(cameraId, key) {
    const at = { camera: cameraId, key };
    const [newer] = await fetchObjectEvents({ after: key, after_camera: cameraId, limit: 1 }) || [];
    // The run itself and the one older: the two below its newer neighbour, or the newest two.
    const below = await fetchObjectEvents(newer
        ? { before: newer.key, before_camera: newer.camera, limit: 2 }
        : { limit: 2 }) || [];
    if (below[0] && objectEventId(below[0]) === objectEventId(at)) {
        return { current: below[0], prev: newer || null, next: below[1] || null };
    }
    // No longer a run of its own — deleted, or now part of an earlier chunk's
    // run — but what lies on either side of its place still does.
    const [older] = await fetchObjectEvents({ before: key, before_camera: cameraId, limit: 1 }) || [];
    return { current: null, prev: newer || null, next: older || null };
}

function adjacentObjectEvents(cameraId, key) {
    const idx = objectEvents.findIndex(ev => ev.camera === cameraId && ev.key === key);
    return {
        current: idx >= 0 ? objectEvents[idx] : null,
        prev: idx > 0 ? objectEvents[idx - 1] : null,
        next: idx >= 0 && idx < objectEvents.length - 1 ? objectEvents[idx + 1] : null,
    };
}
