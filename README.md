<div align="center">
  <img src="logo.svg" alt="Camon" width="80">
  <h1>Camon</h1>
  <p>Multi-camera video surveillance with real-time analytics and tiered storage.</p>
  <a href="https://nsg.github.io/aibadge/#vibe"><img src="https://nsg.github.io/aibadge/vibe.svg" alt="AI usage: vibe"></a>
</div>

---

## About

Camon is a self-hosted video surveillance system that ingests RTSP streams from IP cameras, runs real-time motion and object detection, and stores event footage to disk. It serves a web UI and REST API for live viewing, event browsing, and recorded playback — all from a single binary.

This is a personal project built for my own cameras, hardware, and use case. It is not designed to be general-purpose or easily adaptable to other setups. That said, if you find it useful and want to discuss making it work for your situation, feel free to open an issue — no promises, but happy to talk.

## Pipeline

We keep each camera's main RTSP stream, remux it into MPEG-TS, segment at keyframe boundaries, and hold the last 10 minutes in a RAM buffer. We do that to avoid re-encoding to keep it lightweight on CPU usage, and we save it in RAM to spare disk wear.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/01-capture-dark.svg">
  <img alt="Camera streams RTSP into the keyframe segmenter, which fills the 10-minute in-RAM hot buffer" src="docs/diagrams/01-capture-light.svg">
</picture>

Each camera runs its own independent pipeline with its own buffer. From the buffer we feed clients (browsers watching the live stream) and the motion analyzer. When a motion event ends, the analyzer pulls the complete event from the buffer and hands it to the warm writer, which persists it to disk right away. Segments aging out of the buffer are simply freed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/02-fanout-dark.svg">
  <img alt="The hot buffer serves HLS to clients and keyframes to the motion analyzer, which feeds the motion store, sends crop jobs to the detection worker (which fills the detection store and post-hoc-upgrades events), and hands finished events to the warm writer" src="docs/diagrams/02-fanout-light.svg">
</picture>

Clients can stream the raw segments from the buffer directly, the only thing we need to do is to serve a playlist.m3u8 which is a simple text file to the player. When a camera has an optional low-resolution `sub_url`, a second short in-memory buffer serves only the multi-camera grid. This keeps the grid responsive on constrained links without changing the main stream used by the single-camera view, recording, or analytics. Object Detection is heavy on the CPU (or GPU) so most "detections" are filtered in the Motion Analyzer stage.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/03-analyzer-dark.svg">
  <img alt="Keyframes are decoded to 320 by 240 grayscale and pass through the motion analyzer stages — MOG2 background subtraction, morphological opening, component filtering — into the motion store" src="docs/diagrams/03-analyzer-light.svg">
</picture>

To make decoding as lightweight as possible, we only extract keyframes because they are self-contained and do not depend on surrounding frames. With a 1-second GOP this means the analyzer effectively samples one frame per second. A segment carries its own answer for how many frames it owes — one per keyframe it holds — so a decode ends as soon as they arrive rather than when a timer runs out, and the timeout is left as the safety net it was meant to be. A segment whose frames never came produces no verdict at all rather than a quiet one: scoring unseen footage as motionless would both discard it and split a motion event across it. If the analyzer falls behind and segments age out of the hot buffer before it reaches them, the footage that went unanalyzed is reported rather than disappearing quietly.

The Motion Analyzer uses a built-in pure-Rust implementation of the Zivkovic MOG2 (Mixture of Gaussians) background subtractor — validated bit-exact against OpenCV's — to detect foreground motion, followed by morphological opening to eliminate noise and connected-component filtering to discard small blobs. The background model spans about 5 minutes at the 1 fps analysis rate, so persistent motion like tree sway gets absorbed into the background.

Motion detection is governed by deterministic, per-camera controls persisted to `{data_dir}/{camera}/motion_settings.json`:

- **Sensitivity** — the MOG2 `var_threshold` (range 4–96, default 16; higher = less sensitive).
- **Min object size** — the minimum connected-component area in foreground pixels (range 50–2000, default 200), which discards small blobs like blowing leaves.
- **Per-cell min object size** — a 16×12 grid that can override the global minimum in individual cells while leaving zero-valued cells on the global setting.
- **Movement mask** — a 16×12 grid of cells painted over the camera view; masked cells are zeroed in the MOG2 foreground mask before morphology and connected-component labeling, so they are excluded from detection deterministically. Read it as "nothing ever moves here": paint a busy road or a swaying tree to keep it from producing motion events.

An optional per-cell tuner watches a cadence-aware 20-minute rolling window and raises only cells with sustained local motion, then lowers them again after continuous quiet. A segment counts for the one cell containing the midpoint of a baseline-qualified component, matching the cell used by filtering; broad component coverage is considered separately when excluding whole-frame events. The baseline is the higher of **Min object size** and the cell's manual override, so automatic changes never replace a manual value and relax back toward the current baseline. The tuner is off by default. Shadow exposes proposals without applying them; use it to validate the 5% tighten and 1% relax starting defaults before enabling Auto. The web UI persists the bars, observation window, +150/−100 pixel steps, 20-minute minimum adjustment interval, and 40-minute quiet dwell per camera. Auto is capped at 2000 foreground pixels, and learned state is persisted separately in `{data_dir}/{camera}/motion_tuner.json`. Values under `[analytics.motion]` seed new and upgraded per-camera settings files.

That file is written like an event: staged, fsynced, renamed into place, and the directory fsynced after — a truncated one loads as defaults, which would quietly un-paint a privacy mask — and saves are serialised per camera so two edits at once cannot share a staging file. A save that fails is reported rather than acknowledged: the API answers with the error and the web UI shows it above the settings panel. The change stays applied to the running detector either way, because a mask exists to stop something being seen and has to take effect even when the disk will not take it; what is lost is only that it survives a restart.

A fourth per-camera control, the **detection mask**, is painted on the same 16×12 grid but works one stage later and independently of motion detection. Its cells read as "the vision model never sees these pixels": every cell painted here is blacked out of every frame handed to the object detector (the Ollama vision model or the tpue service) before JPEG encoding, in the crop's own coordinate space (the cell rectangle is intersected with each crop and translated, so masked pixels are removed no matter how the frame was cropped — including the full-frame crop a lighting change can force). The mask's edge is softened rather than cut square, with small boxes a twelfth of a cell wide and a ninth of a cell tall. Inside the painted cells the black shades into dark-grey boxes over the last three boxes, which still show nothing of the picture; outside them the boxes dim the picture over the same distance, so a strip around a painted area — a quarter of a cell wide at its sides, a third of a cell tall above and below — is partly hidden as well. Motion detection is untouched; only classification is suppressed. Use it for a stationary nuisance object — a parked car that would otherwise be reported as "car" whenever a full-frame crop briefly includes it. The web UI's mask editor paints both layers on one grid, switching between the movement mask (red) and detection mask (orange) with a layer toggle. The detection mask defaults to all-off and is persisted alongside the other settings in `motion_settings.json`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/04-detection-dark.svg">
  <img alt="A motion event is subsampled to four frames, cropped using motion bounding boxes, JPEG-encoded, and queued to the single global serial detection worker, which talks to the detection backend (Ollama or tpue) one request at a time, records verdicts in the detection store, and upgrades events via the warm writer" src="docs/diagrams/04-detection-light.svg">
</picture>

The Motion Store keeps track of motion events. If there are several segments in sequence that have movements, they are considered a single motion event. We sample four frames from each event at 0/3, 1/3, 2/3 and 3/3 — one from each of four segments spread across the run, each carrying the motion bounding boxes measured on that segment. Only four ever reach the model, and only a handful are ever held: frames are thinned as they are decoded rather than collected and then reduced, so what a run costs in memory follows the four it keeps rather than the length of the run or the `sample_fps` it was decoded at. At the model's input resolution one raw frame is 6 MB, and collecting a run's worth first put hundreds of megabytes live at once. The few segments preceding the run are still fed to the decoder — ffmpeg emits nothing until it has probed that much input — but their footage predates the motion, so it is decoded and dropped, and the pipe is drained before the run's own segments are read so that late-arriving probe frames are not taken for the run's. That drain reaches what has arrived, not what is still inside ffmpeg, so each segment also keeps a spare frame: a decoder running a beat behind its segments costs the strip a frame rather than the whole strip. Using bounding boxes from the motion event, we crop the image to "zoom in" to the action — padded and held to a minimum size, or skipped in favour of the full frame, as `[analytics.object_detection.framing]` says — JPEG-encode the crops, and enqueue them as a job for a single global detection worker shared by all cameras. Filmstrip frames are stored as they were encoded and scaled only when a page asks for one: most are never looked at, so the event list names the size it shows them at and the server shrinks the frame to that on the way out, keeping nothing. Normally the event filmstrip remains these clean run-wide samples. With `detection_boxes` enabled, an object event instead shows the model-input frames whose verdict classified it, with green detection boxes; its live timeline thumbnail and MQTT snapshots use the same frames, including red motion boxes when `motion_boxes` is also enabled. `motion_boxes` on its own changes only the model input. The worker is strictly serial — at most one in-flight detector request at any time — so a modest GPU or Edge TPU is never hit with parallel load, and the analyzer never waits for the model: if the small queue is full the job is simply dropped with a warning (the motion event still records; only the object classification is lost).

With `backend = "tpue"`, the crops go to a [tpue](https://github.com/nsg/tpue) Coral Edge TPU service as raw JPEG bodies instead, and the configured class list is passed as the request allowlist. tpue answers in tens of milliseconds rather than tens of seconds and applies its own per-class confidence thresholds, tuned for its quantized models, so camon's `confidence_threshold` is not applied to its results; the same validation of classes and boxes is.

With `backend = "imgid"`, the crops go to an imgid service, which runs ONNX detectors on the CPU. The request names the configured `model`, carries the class list as its allowlist and the camera name as its `source`, and that model's result is the verdict. imgid's score floors apply unless `threshold` is set; `confidence_threshold` does not. imgid can also sit beside another backend: with `compare = true` under `[analytics.object_detection.imgid]`, every frame the backend is shown is also sent to imgid, tagged with its camera, so imgid's comparison page can score its models against the same frames. These requests go out from their own small queue, alongside the backend's requests. A full queue skips frames, and an outage is warned about once. imgid's answers are only logged at debug level and never become verdicts.

With the Ollama backend the model is asked for structured output: the request carries a JSON schema (via Ollama's `format` field) with the configured class list as an enum, so the response is machine-parseable JSON with per-detection class, confidence, and a normalized bounding box. Responses are validated — out-of-range confidences, garbage boxes, and unknown classes are dropped. Every valid detection is recorded — there is no learned suppression that could silently drop a real detection. To stop a persistently busy area (a tree, a road) from generating events, paint it into the per-camera movement mask; to stop a stationary object (a parked car) from being classified without suppressing motion there, paint it into the per-camera detection mask, which blacks those cells out of every frame sent to the vision model.

We are still running in RAM, our 10 minute video buffer and some metadata stored in the motion and detection stores. At this stage we should have enough information to only save events that we care about on disk!

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/05-storage-dark.svg">
  <img alt="At event end the motion analyzer assembles segments plus motion and detection metadata and hands the event to the warm writer, which persists movements, objects, metadata, and thumbnails into warm storage (local disk or stathost); clients stream from storage via HLS and pruning removes old events" src="docs/diagrams/05-storage-light.svg">
</picture>

The moment a motion run ends (post-padding elapsed), the analyzer assembles the complete event — pre-padding, motion, and post-padding pulled straight from the hot buffer, plus metadata from the motion and detection stores — and hands it to the warm writer, which persists it to disk immediately. This way an event only stays at risk in RAM for seconds after it ends, not until its segments age out of the buffer. The writer also saves metadata and thumbnails that is used by the web UI. User can stream saved video events via HLS.

Event writes never wait for the vision model. If a verdict arrives while the run is still open, it is picked up during assembly as before; if it arrives after the event is already on disk, the detection worker asks the warm writer to upgrade it post-hoc — the sidecar is rewritten with the detections and the files move from `movements/` to `objects/`, which switches the event to the longer object retention. All file mutations go through the warm writer, so writes and upgrades can never race. If a verdict lands in the tiny window while the event is being assembled, worst case the event simply stays movement-classified with the detections still visible in the detection store and API.

### Recording modes

The `storage` and `analytics` flags together select what gets recorded:

- **Event recording** (`storage.enabled = true`, `analytics.enabled = true`) — the default. Only motion and object events are saved, into `movements/` and `objects/`. Storage is proportional to activity.
- **Continuous recording** (`storage.enabled = true`, `analytics.enabled = false`) — "dumb NVR" mode. With no analyzer to gate on motion, a per-camera recorder rolls every segment from the hot buffer to disk in fixed-length chunks (each `max_event_duration_secs` long) under `continuous/`. Every chunk is a whole-GOP `.ts` that decodes on its own, and successive chunks carry a `"continues"` flag so the timeline stitches seamlessly: the web UI reads that flag back and, where a chunk really does start where the one before it ended, rails them together in the event list as one recording rather than listing them as unrelated events. It counts a chunk's position ("part 3") only while the start of that recording is still on disk; once retention has taken it, a chunk says only that it is "continued", because no number the UI could show would be its real place in a recording that is partly gone. This is heavy — roughly **43 GB/day/camera at 4 Mbps** — so `continuous_retention_days` defaults to 1.
- **No recording** (`storage.enabled = false`) — live view only; nothing hits disk. camon says which of the two storage-off states it is in at startup: with analytics still on it **warns**, because motion is detected and published to MQTT and then thrown away, which is a deliberate setup for a motion sensor and an expensive surprise if recording was the point.

Both modes share the same warm writer, retention pruning, and HLS playback path; only the trigger differs.

### Durability

Event files are written atomically — staged as `.tmp`, fsynced, renamed into place, and the containing directory fsynced after — so a crash or power cut never leaves a half-indexed event, and an event camon has reported as written stays written. That last fsync is what makes the rename count: renaming is atomic but not durable on its own, so without it a power cut can lose the directory entry naming the file while the bytes sit intact and unreachable on the disk. The sidecar and thumbnails, written before the commit, are covered by the same directory fsync; their *contents* are deliberately left unsynced, because a lost detection can be recovered from the detection store and the footage cannot. A movement→object upgrade is committed the same way, on both directories it moves the event between — destination first, so a failure there stops the sequence rather than making the old name's removal durable while the new one is not. When a directory fsync does fail, the event is still on disk, indexed and playable, but the write is **reported as failed**: nothing is re-written and nothing is dropped by saying so, and a camera whose commits are all failing to sync must not go on looking healthy to the recording-silence watchdog. On the next startup camon **recovers** interrupted writes instead of discarding them: an orphaned `.ts.tmp` (which may hold the footage of exactly the incident that cut the power) is trimmed to its last intact packet, its real duration recomputed from the stream timestamps, and indexed like any other event with a `"recovered": true` flag. If the disk runs low, a `min_free_bytes` guard emergency-prunes the oldest recordings (continuous first, then movements, then objects) so the writer keeps recording instead of failing.

Retention belongs to one task for the whole store rather than to each camera's writer — a sweep covers every camera, so one task does it however many cameras are configured, instead of a sweep per camera racing all the others — and it runs hourly; on shutdown it stops between events, never part-way through deleting one. An event leaves the index only once its video is actually gone — a delete that fails leaves the event listed and playable and the next sweep retries it, instead of unindexing a recording that is still occupying disk with nothing left to describe it. Within one event the files go in a fixed order, sidecar and thumbnails first and the `.ts` last, because unlinks are no more durable than a rename is: what a power cut mid-delete leaves behind is then an event the next startup scan still finds and the next sweep deletes again, whereas the other order strands a sidecar and a few thumbnails that nothing looks for — retention is driven off `.ts` files and startup recovery sweeps only `.tmp` — and that nothing therefore ever collects. The emergency low-space pass skips events it has already failed to delete, so they cannot stand in front of events that would free space, and space it failed to reclaim is never counted as reclaimed.

A scheduled sweep also deletes at most a quarter of a camera's events (at least four, so a small archive still drains). An event's age is measured against the wall clock, and a box without a battery-backed clock resumes at its last shutdown time and is then corrected forward by however long it was switched off — which makes the whole archive look expired at once. The cap turns that into a loud warning and a trickle rather than an empty archive; the held-back events follow on later sweeps, and ordinary expiry is a few percent of an archive per sweep and never reaches the limit. It bounds the scheduled sweep only: a disk genuinely running out still prunes as much as it needs, as does the stathost `max_stored_bytes` budget.

A shutdown — from SIGTERM or from an installed update — flushes what is in flight, and nothing in it waits out a retry: a camera parked in its reconnect backoff and an analyzer waiting to respawn its decoder both wake the moment the shutdown is requested, so stopping camon never costs a minute of waiting for work that has already been abandoned.

A camera can also end up recording nothing without anything crashing — an ignore mask painted over the whole frame, a sensitivity slider at its least sensitive, a stream that never reaches camon, or writes that keep failing. Each of those looks identical from the outside: an empty event list. camon therefore **watches each camera for silence** and warns when one has written no event for too long. The limit depends on what the camera is supposed to produce: a continuous recorder rolls a chunk every `max_event_duration_secs` whatever the scene does, so ten missed chunks in a row (20 minutes at the default) is already a fault, while in event mode an empty garden legitimately scores no motion all night and the limit is 24 hours — half the default `movement_retention_days`, so the warning arrives while there is still footage to save. The silence is measured from the newest event **on disk**, not from process start, so it survives restarts, and each warning states the whole silence rather than the time since the last one. Cameras that are not expected to record (storage disabled) are not watched at all.

One fault deliberately falls outside that watch, because nothing about it is silent: `data_dir` being unmounted while camon runs. The mountpoint is still a directory, so writes land on whatever filesystem is behind it — usually the root one — and report success, which keeps resetting the silence watchdog and points the `min_free_bytes` guard at a disk the footage is not on. camon therefore **marks the storage directory at startup** with a small `.camon-volume` file and re-checks it once a minute, in a single `stat`: the file being gone means the tree being written into is not the tree that was initialised — which is how a vanished *bind* mount is caught, since that need not change the device id at all — and the file turning up on a different device means the volume was swapped or something was mounted over the path. Either is reported at error level, repeated hourly while it lasts, and reported again when the volume comes back. It is never fatal: refusing to record would turn footage in the wrong place into no footage at all, and footage in the wrong place can still be moved. What does stop is the emergency prune, because deleting the archive to free space on a filesystem the archive is not on is the one step with no way back. The comparison is only ever against this process's own startup reading, and that reading is never written down, so a first run that creates the directory, a relative `data_dir`, a bind mount, and an operator moving storage to another volume between runs all stay quiet. A stored-event directory that exists but cannot be read is warned about too, rather than scanned past as an empty tier — that is what let an unreadable archive look identical to a fresh install.

Knowing a camera is silent is not the same as knowing why, so each connection also reports what camon actually saw on it: whether bytes arrived at all, whether they were a transport stream, whether a program map named an H.264 stream, whether packets reached that stream, and whether any of them flagged a random access point. That last one is the quiet killer — camon cuts a segment only on that flag, and a camera that never sets it produces a stream that looks perfectly alive and yields no footage, which without the report would show up as nothing but an endless reconnect loop. Each report says what was observed and over how long and offers the causes that fit rather than naming one, a connection too short to judge says so instead of blaming the camera, and repeated failures escalate on a widening schedule instead of repeating every minute. The count clears only when a connection actually records something.

### Storage backends

The warm event store sits behind a backend seam, so *where* events live is a config choice — analytics, motion settings, and the in-RAM hot buffer always stay local regardless.

- **Local disk** (default) — the `data_dir` on the machine running camon, with the atomic write ladder, crash recovery, `min_free_bytes` free-space guard, and startup volume marker described above.
- **Remote stathost** — a [stathost](https://github.com/nsg/stathost) static file host, selected by adding a `[storage.stathost]` section. Each event becomes three sibling objects under `{camera}/` on the host — the `.ts` video, a `.json` sidecar (which here also carries the event **type**, since there are no `movements/`/`objects/`/`continuous/` directories), and eager `{stem}_thumb_{i}.jpg` filmstrip frames. Time-based retention still applies via `DELETE`; because the client can't see the server's disk, retention-by-space becomes a client-side **budget** (`max_stored_bytes`) that prunes the oldest events (continuous → movements → objects) when tracked usage exceeds it. That eviction follows the local low-space pass where the two backends fail alike and diverges where they don't: an event whose deletion the store has already refused goes to the back of its tier instead of ahead of events that would actually free space, but it is never excluded outright — a pass here stops at the first failure (a refusal is a network answer, not one poisoned file, and each attempt can hold a warm writer for a minute), and excluding as well as stopping would leave an outage's flagged events unreclaimable and the budget permanently over its limit, since the hourly sweep only ever retries events that are already age-expired. Space that was never reclaimed (an object that had already vanished) is counted apart from space that was. Within one event, thumbnails go first, then the video, then the sidecar — the reverse of local disk's order after the video, because the sidecar is the only record of the event's type here: a refused video delete keeps it, so the retry still measures the event against its own retention rather than against whatever a type-less `.ts` would be read as (which is not reliably shorter — `continuous_retention_days` defaults to 1 day against movement's 2, and the three retentions can be configured in any order). Post-hoc movement→object upgrades just rewrite the sidecar in place — no object is ever renamed or moved. An upload to a key that already exists is an *update*, so re-writing an event's stem rewrites that one event: the index replaces its entry rather than gaining a second one for objects that don't exist, and thumbnails the new version has no frame for are deleted.

  The sidecar-only upgrade is the case with no boxed detector strip. When `detection_boxes` supplies one, the upgrade also uploads those model-input frames and trims the old filmstrip; the video object still never moves.

  Every request to the host is bounded, because the warm writer awaits them inline and an unbounded one would wedge that camera's recording and its shutdown: 10s to connect, 60s in total for a delete, a sidecar or thumbnail read, or the startup listing, and 300s for an upload, which has to allow tens of megabytes on a slow uplink. Ranged playback is the deliberate exception — a total ceiling would cut off a player that drains the body at its own pace, so it is bounded by a 30s idle budget instead.

  Requires stathost **0.2.0 or later** — camon relies on its atomic uploads (readers never see a partially uploaded object), its detailed listing (`?detail=true`) for accurate storage accounting, and its HTTP Range support; there is no fallback for older servers. Because the sidecar is the only record of an event's **type**, it is uploaded *before* the video, which commits the event — an event whose sidecar cannot be stored is failed rather than written as a video that would scan back as a plain movement and expire on the wrong retention. The one exception is a plain movement event, which is exactly what a sidecar-less `.ts` scans back as anyway. Nothing is rolled back on a failed upload (a failure can still have committed server-side): the leftovers are an orphan sidecar, which indexes nothing, or a video that its sidecar still types correctly. Orphaned metadata is collected by the next startup scan, which already has the full listing — nothing else ever could, since the index is built from `.ts` objects and an event's siblings are only deleted along with it, so on a flaky uplink they would otherwise accumulate for the life of the bucket. The sweep runs before any camera starts recording, never queues a retry, touches only the cameras and object names this camon owns, and re-checks each candidate against the host immediately before deleting it — the listing is a snapshot, and a video can land after it was taken. Deleting only on a *confirmed* absence narrows the race to a single request round-trip; it cannot be closed entirely, because stathost has no conditional delete, and losing it would cost one video its type record (the same state a sidecar that could not be stored already produces), not any footage. Because that scan has to finish before the first camera starts recording, it issues its requests **16 at a time** rather than one after another: it needs a sidecar read per stored event, and awaiting each in turn made startup a function of how much the bucket already holds — thousands of round trips, minutes of them, before anything was being recorded. The width is sized for what stathost is (a small static file host, one HTTP/1.1 connection per request in flight), and only affects when requests go out: the index is still built in listing order, and each read still decides on its own whether it saw a confirmed absence or a failure to find out. Warm-event playback **streams** rather than buffering the whole event in RAM: the playback handler forwards a single `Range` header to stathost and relays the `206`/`Content-Range` response, so seeking fetches only the requested bytes.

  ```toml
  [storage.stathost]
  url = "https://files.example.com"
  bucket = "camon"
  token = "s3cr3t-token"
  max_stored_bytes = 0   # 0 = unlimited; rely on time-based retention
  # enabled = true       # set false to keep this section but use local disk
  ```

## Quick Start

Camon is a single self-contained binary — the only runtime dependency is FFmpeg. Install it and download the latest binary from [GitHub Releases](https://github.com/nsg/camon/releases):

```bash
sudo apt install ffmpeg

curl -fLO https://github.com/nsg/camon/releases/latest/download/camon-linux-glibc
chmod +x camon-linux-glibc
./camon-linux-glibc
```

Camon loads `config.toml` from the current working directory. `camon version` — or `--version` / `-V`, recognised as the **first** argument, since anywhere else they are unknown flags and ignored — prints the release version and the exact build it came from, and does nothing else: it answers before the config is even read, because the self-updater uses it to ask a freshly downloaded binary what it really is.

> **Note:** Pre-built binaries are linked against glibc. musl-based systems are not supported.

### Building from Source

Building needs nothing beyond a stable Rust toolchain (no OpenCV, no C++ toolchain — the vision code is pure Rust); ffmpeg is only needed at runtime:

```bash
sudo apt install ffmpeg
cargo build --release
./target/release/camon
```

## Configuration

Create a `config.toml` in the working directory. Point Camon at a config anywhere with `--config <path>`, and override individual values at startup with one or more `--set <dotted.path>=<value>` flags (overrides win over the file). The value is typed from the setting it names rather than from how it looks, so a numeric-looking string stays a string — `--set http.port=8080` sets a number, `--set mqtt.password=8080` sets text:

```bash
camon --config /etc/camon/config.toml --set http.port=9090 --set update.enabled=true
```

The whole configuration is validated before anything starts, and camon exits with the problem rather than running on defaults it silently fell back to — an unknown key included, since a typo is otherwise indistinguishable from an omission (keys camon itself shipped and later removed are dropped with advice instead, so a config that booted before keeps booting).

All sections are optional — defaults are shown below:

```toml
[update]
# Auto-update from GitHub Releases on startup and every 12 hours
# (default: false — opt in by setting this to true).
# A downloaded binary must be a valid ELF and must match the release's
# sha256sums.txt; a release that publishes no sha256sums.txt is refused rather
# than installed unverified. That is corruption protection, not a security
# guarantee — whoever can swap the asset can swap the checksums — and since the
# installed service runs as root and nothing is signed, updating is off unless
# you ask for it.
# Because the restart is what completes an update, a bad release must not be
# able to turn it into a loop, so two things bound it. First, the download is
# asked what version it is — run as `camon version` while still staged beside
# the binary it would replace, with its output, runtime and process group all
# bounded — and it must report exactly the version its release is tagged with.
# A release whose tag does not match its asset is refused, since installing it
# would leave the tag looking newer and camon would fetch it again after every
# restart. A binary that cannot answer is refused too. Refusals are recorded,
# so the asset is not re-downloaded every 12 hours to reach the same verdict.
# Second, camon counts installs in a `camon.update-guard` file beside the
# binary and stops after three of the same version. That covers the case the
# version check cannot see: an install that works but never comes back, because
# the service starts a different binary than the updater replaces. Both
# refusals are logged loudly with what to fix; deleting the guard file retries,
# and any newer release resets it, so nothing can hold a genuine update back.
# One updater at a time touches an installation (a lock file beside the
# binary), and the release tag must equal the version in the binary's
# Cargo.toml — the release workflow checks this.
# The swap itself is made durable like every other file camon has to find
# again: the download is fsynced, and made executable, before it is renamed
# over the running binary, and the directory holding the name is fsynced after.
# A rename is atomic but not durable on its own, so without that a power cut
# moments after an update could leave a truncated or empty `camon` under the
# live name — an installation that no longer starts at all.
# An update installed while camon is running triggers the same
# graceful shutdown as SIGTERM — recordings in flight are flushed — and the
# service manager starts the new binary: `camon install service` writes a
# systemd unit with Restart=always, or an OpenRC script supervised by
# supervise-daemon. Started any other way, camon just exits after an update and
# stays down. A drain still unfinished six minutes after the update is
# abandoned: that guarantees the restart eventually happens even if the drain
# has wedged, at the cost of losing what was left to write — which against a
# very slow remote warm-storage server can be a drain that was still making
# progress.
enabled = false

[buffer]
# Hot buffer duration in seconds (default: 600 = 10 minutes). At least 1 — a
# zero-length buffer evicts every segment as it arrives — and capped at 10
# years so the nanosecond arithmetic downstream cannot wrap a huge setting into
# a tiny one. pre_padding_secs and max_event_duration_secs are capped the same
# way, each while the code that multiplies it out is switched on.
hot_duration_secs = 600

[http]
# HTTP server port for web UI and API (default: 8080)
port = 8080
# Address to bind to (default: "0.0.0.0" = every interface, reachable from the
# LAN). "127.0.0.1" keeps the server on this machine only.
bind = "0.0.0.0"
# Access token for the API. When set, every request under /api must present it
# as an "Authorization: Bearer <token>" header — reading footage included; GET
# and HEAD may instead use a "?token=<token>" query parameter, which is how
# image and video URLs that cannot set headers authenticate. That query form
# puts the token in URLs, where proxies log it and browsers cache it, so treat
# a token that has been used this way as exposed to anything on the path. The
# web UI prompts for it once and keeps it in the browser's local storage; the
# UI shell itself stays unauthenticated so that prompt can load.
#
# Unset does not mean open: on any bind that is not loopback (127.0.0.0/8 or
# ::1) camon generates a token on first start, writes it to an "api-token" file
# beside config.toml (mode 0600), and requires it for everything that changes
# state — motion settings and ignore masks. Reading stays open in that case;
# setting a token here is what closes reading too.
# token = "s3cr3t-token"
# Declare that something in front of camon authenticates (default: false).
# Camon then asks for nothing itself — no generated token, no warning. The Home
# Assistant add-on forces this on, because ingress does the authenticating.
allow_open = false

[analytics]
# Enable MOG2 motion detection (default: false)
enabled = true
# Frame rate ffmpeg decodes at when extracting frames from a motion run for
# object detection (default: 5). Motion analysis itself is keyframe-driven —
# roughly one frame per second at a 1-second GOP — and ignores this. Four
# frames per run reach the vision model whatever this is set to: a higher
# rate only widens what they are chosen from, it does not make the run hold
# more of them. At least 1: 0 becomes an "fps=0" filter that passes no frame
# through — thumbnails and detection frames stop, recording carries on, and
# nothing else reports it, so camon refuses to start on it.
sample_fps = 5

# Default motion-detection settings, seeding each camera's motion_settings.json
# the first time it is seen; the per-camera file (edited live in the web UI)
# wins after that. A number outside its range is clamped into it at startup
# with a warning; a value that is not a number at all (TOML's nan/inf) is
# refused, since no comparison against it is ever true and motion detection
# would silently stop.
[analytics.motion]
# MOG2 var_threshold. Higher = less sensitive. Range 4-96 (default: 16).
var_threshold = 16
# Minimum object size in foreground pixels. Range 50-2000 (default: 200).
min_contour_area = 200

# Object detection via Ollama, a tpue Edge TPU service or an imgid CPU service
# (requires analytics enabled).
# One global worker serves all cameras, strictly serially (max one in-flight
# request); events never wait for the detector.
[analytics.object_detection]
# Enable object detection on motion segments (default: false)
enabled = true
# Backend to use: "ollama" (default), "tpue" or "imgid".
# backend = "ollama"
# Minimum confidence threshold for the Ollama backend only (default: 0.5).
# Between 0.0 and 1.0; outside that it is clamped with a warning. TOML's nan is
# refused at startup — it filters nothing rather than everything, silently.
confidence_threshold = 0.5
# Object classes to detect. Omit the key for the defaults (person, car,
# truck, dog, cat). While detection is enabled the list may not be empty and
# no entry may be blank — "detect nothing" is what enabled = false says.
# Constrains Ollama's structured JSON output and is sent to tpue as its request
# allowlist. Trimmed, lower-cased and deduplicated at load, and while [mqtt] is
# enabled a class may not contain "+" or "#" — it reaches the occupancy topic
# verbatim.
classes = ["person", "car", "truck", "dog", "cat"]

# What the detector is shown, and what is drawn on the frames camon keeps.
[analytics.object_detection.framing]
# "motion" (default) crops to the motion boxes; "full" sends the whole frame —
# more context, but distant objects shrink to a few pixels.
crop = "motion"
# Motion crops only. padding: fraction of the box added on each side, 0.0-1.0
# (default: 0.2). min_fraction: smallest box side before padding, as a fraction
# of the frame's, 0.05-1.0 (default: 0.15). Out of range is clamped with a
# warning; nan or inf is refused at startup.
padding = 0.2
min_fraction = 0.15
# Motion crops only: widen the crop to the frame's aspect ratio (default: false).
preserve_aspect = false
# Draw motion boxes on the model's input (default: false); may bias it toward
# finding something there. On its own this changes only the model input.
motion_boxes = false
# Draw detection boxes on an object event's model-input filmstrip, live timeline
# thumbnail and MQTT snapshots (default: false). With motion_boxes enabled these
# frames carry both overlays.
detection_boxes = false

[analytics.object_detection.ollama]
# Ollama server URL (default: http://localhost:11434)
url = "http://localhost:11434"
# Vision model to use (default: gemma4:e4b)
model = "gemma4:e4b"
# Per-request timeout in seconds (default: 90). A timeout costs only that
# event's object upgrade, never the footage. 0 is not "no timeout" here but a
# deadline every request misses, so camon warns and uses 90.
timeout_secs = 90

# Optional fallback server if primary fails
# [analytics.object_detection.ollama.fallback]
# url = "http://backup:11434"
# model = "gemma3:4b"

# [analytics.object_detection.tpue]
# url = "http://localhost:8700"
# model = "yolov9s-512" # Omit to use the server default.
# timeout_secs = 10
# threshold = 0.2 # Only set deliberately: quantized models' per-class
#                 # thresholds are tuned server-side.
# max_detections = 15

# imgid: a CPU service that runs several detectors on each frame and keeps the
# frames for its own comparison web UI.
# [analytics.object_detection.imgid]
# url = "http://localhost:8710"
# With backend = "imgid": the model whose result is the verdict. Only that
# model runs. Omit it to run imgid's default models and use the first result.
# model = "rfdetr-small"
# timeout_secs = 30
# threshold = 0.5 # Omit to use imgid's configured score floors.
# max_detections = 15
# With another backend: also send imgid every frame that backend is shown,
# tagged with the camera name, so imgid's models can be compared with it.
# imgid runs its default models on them, and its answers change nothing in
# camon. A separate queue sends them, so a slow or absent imgid only means
# skipped comparisons, never a delayed verdict. Ignored when imgid is the backend.
# compare = true

[storage]
# Enable warm storage — write video to disk (default: true).
# With analytics enabled this is EVENT recording (motion/object events only).
# With analytics DISABLED it becomes CONTINUOUS recording ("dumb NVR"): every
# segment is saved — roughly 43 GB/day/camera at 4 Mbps.
enabled = true
# Directory for event files (default: /var/camon/storage). Mount a dedicated
# volume here before starting camon: camon marks this directory at startup and
# re-checks the mark once a minute, so losing the volume under a running camon
# is reported rather than silently redirecting writes to the root filesystem.
data_dir = "/var/camon/storage"
# Seconds of context before first motion in an event (default: 5)
pre_padding_secs = 5
# Seconds of context after last motion in an event (default: 10). This is what
# closes a motion run, so keep it well under buffer.hot_duration_secs: at or
# above it camon warns and keeps recording, and the cost depends on the cap,
# since a chunk closes on whichever comes first. No cap: the run's own segments
# are always evicted first — every event. A cap under hot_duration_secs: the
# cap wins every race, so nothing is lost to the quiet window, and the cost is
# the tail — a run keeps the quiet only up to its chunk's next cap boundary,
# and the rest is recorded nowhere. A cap at or above it (legal here): every
# chunk is a whole buffer old when it closes, so it loses its oldest footage,
# and since no chunk opens on padding that footage is always motion. Any event
# that loses its head is still written, and logged as "the event's head was
# already evicted".
post_padding_secs = 10
# Cap on a single event's length in seconds (default: 120). Longer runs are
# split into chained, independently playable chunks (follow-ons flagged
# "continues"), and a chunk never opens on padding: if the cap falls in a run's
# quiet tail, the chunk closes there and the next one waits for motion to come
# back. In continuous mode this is the length of each chunk. A recording
# must fit inside buffer.hot_duration_secs: cap + pre_padding_secs with analytics
# on (a warning), the cap alone in continuous mode (an error). 0 disables
# chunking — fine with analytics on, rejected in continuous mode.
# Timing is monotonic, immune to camera PTS jumps.
max_event_duration_secs = 120
# Retention for movement-only events in days (default: 2). All three retentions
# are whole days from 1 to 3650; 0 is rejected, as it would expire every event
# the moment it is written. One task sweeps every camera hourly, and a sweep
# deletes at most a quarter of a camera's events, so a clock corrected forward
# cannot empty the archive in one pass — see "Durability" above.
movement_retention_days = 2
# Retention for object detection events in days (default: 14)
object_retention_days = 14
# Retention for continuous-recording chunks in days (default: 1). Short because
# continuous recording is ~43 GB/day/camera at 4 Mbps.
continuous_retention_days = 1
# Minimum free space (bytes) on the storage filesystem (default: 2 GiB).
# Below this, the oldest recordings are emergency-pruned (continuous →
# movements → objects) before each write. 0 disables the guard. This pass skips
# events it has already failed to delete and is not bound by the sweep's cap.
min_free_bytes = 2147483648

# Optional: send warm events to a remote stathost host instead of data_dir.
# See "Storage backends" above. When present and enabled, min_free_bytes is
# ignored in favour of the max_stored_bytes budget.
# [storage.stathost]
# url = "https://files.example.com"
# bucket = "camon"
# token = "s3cr3t-token"
# max_stored_bytes = 0

[mqtt]
# MQTT bridge to Home Assistant (default: false). When enabled, camon
# publishes MQTT discovery messages creating one HA device per camera: a
# snapshot camera entity (updated only while motion is detected — idle
# cameras stay quiet), a motion binary_sensor, and per
# analytics.object_detection.classes entry both an occupancy binary_sensor
# that clears occupancy_hold_secs after the last sighting and a snapshot
# camera showing the cropped frame from the last sighting of that class
# (retained, so it persists across restarts). In the Home Assistant add-on
# this section is auto-configured from the Mosquitto add-on via the
# Supervisor and normally needs no manual settings. On every (re)connect camon
# restates every configured entity explicitly, on or off, and flips
# availability to "online" last, so a retained ON left behind by a camon that
# died mid-motion is always contradicted. Entities the config no longer
# describes — a renamed or removed camera, a dropped class — are cleared from
# the broker before that flip, using the set camon last announced, which it
# remembers in {data_dir}/mqtt_entities.json together with the broker it
# announced to; a record naming a different broker is never acted on.
# Snapshots are not queued while
# the broker is unreachable — an image would be long superseded by the time it
# could be delivered — and each snapshot decode gives up after 15 seconds.
# While enabled, camera ids must not contain "+" or "#" (MQTT wildcards) and
# must stay unique once lowercased with non-alphanumerics folded to "_"; the
# same wildcard rule applies to the object detection class names, since they
# reach the topic verbatim. camon refuses to start otherwise.
enabled = false
# Broker hostname and port (defaults: "localhost", 1883)
host = "localhost"
port = 1883
# Broker credentials (optional, default: none)
# username = "camon"
# password = "s3cr3t"
# Prefix for camon's own state topics (default: "camon")
topic_prefix = "camon"
# Prefix the HA MQTT integration watches for discovery (default: "homeassistant")
discovery_prefix = "homeassistant"
# Snapshot cadence while motion is active, in seconds (default: 5)
snapshot_interval_secs = 5
# Seconds an occupancy sensor stays "on" after the last sighting (default: 60)
occupancy_hold_secs = 60

# Add one [[cameras]] block per camera. Each id must be unique and is used
# verbatim as a directory name under storage.data_dir, so it must be a single
# path component: no "/", "\" or NUL, not "." or "..", not blank, no
# leading/trailing whitespace. Accents and punctuation are fine ("Trädgård").
[[cameras]]
id = "front-door"
url = "rtsp://admin:password@192.168.1.100:554/stream1"
# Optional low-resolution H.264 stream used only by the multi-camera grid.
# Recording and analytics always use url.
# sub_url = "rtsp://admin:password@192.168.1.100:554/stream2"
# Optional position in the UI's camera list, lower first. Cameras without an
# order follow those with one, in config file order.
# order = 1
```

### Camera Requirements

- RTSP H.264 stream at 1080p 30fps
- GOP (keyframe interval) of 1–2 seconds
- Bitrate ~6 Mbps (CBR or capped VBR)

If the camera exposes a low-resolution H.264 substream, configure it as `sub_url` with the same 1–2 second GOP. Camon uses it only for the multi-camera grid and ingests it without audio, since the grid is muted and a camera's audio clock can drift far enough from its video over a long session to stall playback. Recording, analytics, and the single-camera live view always use the main `url`.

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/cameras` | List configured cameras |
| `GET` | `/api/stream/{id}/playlist.m3u8` | Live HLS playlist; add `?stream=sub` for the configured grid substream |
| `GET` | `/api/stream/{id}/segment/{n}` | Live HLS segment; add `?stream=sub` for the configured grid substream |
| `GET` | `/api/cameras/{id}/motion` | Motion segments with timestamps |
| `GET` | `/api/cameras/{id}/motion/{seq}/mask` | JPEG motion mask for a segment |
| `GET` | `/api/cameras/{id}/motion/maps/{stage}` | JPEG view of one detector stage (see below) |
| `GET` | `/api/cameras/{id}/motion/settings` | Motion settings: sensitivity, min object size, masks, and per-camera tuner controls (JSON) |
| `PUT` | `/api/cameras/{id}/motion/settings` | Update motion settings (partial JSON, including the manual size grid and tuner controls) |
| `GET` | `/api/cameras/{id}/motion/tuner` | Current tuner mode, grids, trigger fractions, parameters, and recent cell changes |
| `POST` | `/api/cameras/{id}/motion/tuner/reset` | Clear learned/proposed tuner values and rolling statistics |
| `GET` | `/api/cameras/{id}/detections` | Detected objects with confidence |
| `GET` | `/api/cameras/{id}/detections/{id}/frame` | JPEG frame of detection |
| `GET` | `/api/cameras/{id}/hot-events` | Hot buffer motion events |
| `GET` | `/api/cameras/{id}/events` | Warm events overlapping a time range (`from`, `to`) |
| `GET` | `/api/cameras/{id}/events/{event}/playlist.m3u8` | Warm event HLS playlist |
| `GET` | `/api/cameras/{id}/events/{event}/segment` | Warm event HLS segment |
| `GET` | `/api/cameras/{id}/events/{event}/thumbnail` | Warm event thumbnail JPEG (`w`, `h`: scale down to cover that box) |
| `GET` | `/api/cameras/{id}/events/{event}/filmstrip/{index}` | Filmstrip frame JPEG (`w`, `h`: scale down to cover that box) |
| `GET` | `/api/cameras/{id}/detection-debug` | Detection debug entries |
| `GET` | `/api/cameras/{id}/detection-debug/{id}/frame/{index}` | Detection debug frame JPEG |
| `GET` | `/api/cameras/{id}/detection-debug/{id}/full-frame` | Detection debug full frame JPEG |

Every route above sits behind `[http] token` when one is set: a request without it answers `401` with `WWW-Authenticate: Bearer`. Only `/api` is covered — the UI shell (`/`) and its assets stay open so the token prompt can load. A GET may carry the token as `?token=` instead of the header; a `PUT` may not.

With no token set, what the API asks for depends on where it is bound, and the default `0.0.0.0` is not open. On any bind that is not loopback (`127.0.0.0/8` or `::1`), camon generates a token on first start, writes it to `api-token` beside `config.toml` (mode 0600), and requires it for every request that is not a GET or HEAD — today the single `PUT`, and by construction anything added later. That is the route that matters: an all-blocking ignore mask stops a camera recording, and the resulting silence looks like nothing at all afterwards. The web UI needs no setup for this — the first refused save raises its usual token prompt; paste in the contents of `api-token` and it is stored and **the page reloads**, so that one refused change has to be made again, and nothing after it asks. **Reads are deliberately left open in this mode**, so an unattended self-update never comes back with the live view behind a secret nobody has yet; setting `[http] token` is what closes reading as well, and camon says so on every start until it is set. On a loopback bind, or with `[http] allow_open = true` (the Home Assistant add-on, where ingress authenticates), camon asks for nothing.

Reads being open is a wider hole than "somebody on the LAN". A page on a domain an attacker controls can re-point that name at camon's address after the browser has loaded it (DNS rebinding); the browser then treats that page and camon as the *same origin* — an origin is scheme, host and port, and which address the name resolved to is no part of it — so the page can read the API, footage included. It cannot write: the token lives in local storage under the origin the operator actually browses camon at, which the attacker's origin cannot read, and a 192-bit random token is not guessed. Camon does not check the `Host` header, because a default-on allowlist would break both supported deployments (an operator reaching camon at `http://nvr.lan:8080`, and the add-on, which is proxied with Home Assistant's own `Host`) and a default-off one protects nobody. `[http] token` closes reads and rebinding together, and is the only thing that does.

`{stage}` on the motion-map route names one of the detector's pipeline stages: `stability` (the final motion mask, after component filtering), `raw` (the raw MOG2 foreground mask), `no-shadow` (an alias of the raw mask, kept from when a shadow stage existed), `morph` (after morphological opening) and `background` (the learned background model). A stage that has not been published yet, or a name that is not one of these, answers `404`. Each stage costs a JPEG encode per camera on every analysis pass, so they are only produced while they are being asked for: a stage that has not been requested for half a minute stops being encoded, and the view left behind expires with it rather than being served as if it were live. The first request after such a pause therefore answers `404`, and is also what starts production again — polling, which the debug UI does every five seconds, fills the view in on the next pass.

`{event}` on the four warm-event routes is one event's key: `{start_pts_ns}_{duration_ms}_{event_type}`, e.g. `81234000000_5200_movement`, with the three fields spelled exactly as the event listing sends them. All three are needed because a start PTS on its own names more than one recording — a motion event and the continuous chunk covering it begin on the same keyframe — and picking one of them for the caller would serve the wrong footage under the right link. A segment that is not a key answers `400`; a key nothing is stored under answers `404`. The local-disk backend matches all three fields; the remote (stathost) backend matches the start and duration and ignores the type, because there an event keeps its objects when it is reclassified, so a link taken before an upgrade still plays afterwards.

`from` and `to` on the event query are wall-clock nanoseconds, and either may be left out (an omitted `from` reaches back to the start of the archive, an omitted `to` runs to the end). The range is matched by **overlap**, so an event that started before `from` and is still running inside it is returned; that is how a long continuous chunk shows up in a window it merely spans. A range with `from` greater than `to` answers `400` rather than guessing at what was meant.

`PUT /api/cameras/{id}/motion/settings` answers `500` when the new settings could not be written to disk. The change is still applied to the running detector — a mask exists to stop something being seen, so it has to take effect even when the disk will not take it — and the body says so; what is lost is only that it survives a restart.

## Storage Tiers

| Tier | Medium | Retention | Quality | Purpose |
|---|---|---|---|---|
| Hot | RAM | ~10 minutes | 1080p @ 30fps | Live playback and real-time analysis |
| Warm | Disk | 2 days (movement) / 14 days (objects) / 1 day (continuous) | Original quality | Motion-triggered events, or gapless continuous recording when analytics is off |

## Home Assistant

Camon can be installed as an ingress add-on from the separate [NSG Home Assistant repository](https://github.com/nsg/ha-repo), with its web UI embedded in the Home Assistant sidebar.

[![Add repository to my Home Assistant](https://my.home-assistant.io/badges/supervisor_add_addon_repository.svg)](https://my.home-assistant.io/redirect/supervisor_add_addon_repository/?repository_url=https%3A%2F%2Fgithub.com%2Fnsg%2Fha-repo)

See the [add-on documentation](https://github.com/nsg/ha-repo/blob/main/camon/DOCS.md) for install steps, ingress notes, the `camon.toml` configuration, and the amd64-only caveat.

With the `[mqtt]` section enabled (automatic in the add-on when the Mosquitto broker add-on is installed), each camera also appears as native Home Assistant entities via MQTT discovery: a motion-gated snapshot camera, a motion sensor, per-class occupancy sensors, and a per-class snapshot camera showing the cropped frame from the last sighting of that class (retained, so it persists across restarts) — no custom integration required. Both snapshot cameras carry the time the frame was captured, as local `HH:MM:SS` in the top-left corner; the time zone is the process's (`TZ`, which the add-on gets from Home Assistant).

Because every state is published retained, a connection that drops mid-motion would otherwise leave Home Assistant showing movement that never ends. Every reconnect therefore restates *every* configured entity — the ones that are off just as loudly as the ones that are on — and only then marks the device available again, so nothing is trusted while the broker still holds a stale value.

An entity the config *stops* describing is the same problem one step removed: rename or remove a camera, or drop an object class, and its retained discovery document and state stay in the broker, ready to be made available again by the very next "online". Camon remembers the entity set it announced (in `{data_dir}/mqtt_entities.json`, together with the broker it announced to — a record from a different broker is never acted on) and clears what the current set no longer explains — discovery document and state alike — ahead of the availability flip. Cameras are read from the config outright; classes are carried forward when a run has none, so object detection being off, or its vision server unreachable, keeps the occupancy entities and their history, restated for what they are rather than deleted. Because queueing a message is not sending it, the clears stay recorded as owed until a clean disconnect proves they went out: an unclean stop costs one redundant round of clears next start, which is a no-op on a topic that no longer holds anything.

## License

MIT — see [LICENSE.md](LICENSE.md).
