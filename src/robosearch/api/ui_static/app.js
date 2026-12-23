// RoboSearch local inspection UI. Plain browser JavaScript: no build step, no dependency, no
// request to any other origin. Every string from the server or the user is put on the page as
// text (textContent); no markup is ever built from data (the CSP enforces Trusted Types).
"use strict";

(function () {
  const API_ROOT = new URL("../v1/", document.baseURI);

  // Columns of canonical_50hz (robosearch.schemas.raw.CANONICAL_CHANNELS).
  const CHANNEL = Object.freeze({
    ee_lin_vel_x: 0,
    ee_lin_vel_y: 1,
    ee_lin_vel_z: 2,
    total_normal_force_n: 9,
    max_slip_vel_mps: 11,
    max_torque_load_ratio: 12,
  });
  const CAMERAS = Object.freeze([
    { uriField: "video_wrist_uri", name: "wrist_cam", label: "wrist" },
    { uriField: "video_third_person_uri", name: "third_person_cam", label: "third person" },
  ]);
  const PANELS = Object.freeze([
    {
      label: "Total contact force [N]",
      color: "#1f6feb",
      value: (row) => numberAt(row, CHANNEL.total_normal_force_n),
    },
    {
      label: "Max slip velocity [m/s]",
      color: "#d1481f",
      value: (row) => numberAt(row, CHANNEL.max_slip_vel_mps),
    },
    {
      label: "Max torque load ratio [-]",
      color: "#7a3fb5",
      value: (row) => numberAt(row, CHANNEL.max_torque_load_ratio),
    },
    {
      label: "End-effector speed [m/s]",
      color: "#1a7f37",
      value: (row) =>
        Math.hypot(
          numberAt(row, CHANNEL.ee_lin_vel_x),
          numberAt(row, CHANNEL.ee_lin_vel_y),
          numberAt(row, CHANNEL.ee_lin_vel_z),
        ),
    },
  ]);

  const PLAY_THRESHOLD_SEC = 2.0; // a "play" is at least this long (ADR-0008 grade map)
  const MAX_WATCHED_SEC = 3600;
  const TICK_MS = 100;
  const MAX_STEP_SEC = 1.0; // a larger jump between two ticks is not playback
  const EDGE_SEC = 0.25; // how far past the segment end still counts as "at the end"
  const SEEK_LAG_SEC = 0.5; // playback that may pass before the end of a seek is reported
  const DETAIL_CONCURRENCY = 6;
  const MAX_UI_TOP_K = 50;
  // The upload limits of configs/search/media_query.yaml, only to refuse an oversize file before it
  // is sent; the server's answer (422 media_too_large and the other media_* codes) decides.
  const MAX_MEDIA_IMAGE_BYTES = 10 * 1024 * 1024;
  const MAX_MEDIA_VIDEO_BYTES = 20 * 1024 * 1024;
  const RETRY_DELAYS_MS = Object.freeze([500, 1500]);
  const FEEDBACK_TIMEOUT_MS = 15000;
  const EXPORT_TIMEOUT_MS = 600000; // the server builds the archive before it answers
  const ACTION_LABELS = Object.freeze({
    play: "play",
    bookmark: "bookmark",
    export: "export mark",
  });
  const REFUSED_OUTCOMES = Object.freeze({
    conflict: "the event id was already used with other content",
    unknown_query: "the server has no record of this result list; search again",
    not_displayed: "this segment is not part of the recorded result list",
    query_limit: "the event limit of this query is reached",
  });

  const state = {
    searchSeq: 0,
    viewSeq: 0,
    entries: [],
    view: null, // the segment in the viewer
    plot: null, // the telemetry of the segment in the viewer
    feedbackEnabled: true, // false once the server says feedback is off
    feedbackNote: "",
    refusal: "",
    usecases: new Map(), // preset name -> the preset of GET /v1/usecases
    // the Results value before a preset wrote its top_k (restored on "none") and the value the
    // preset wrote (a user edit after it is kept); both null while no preset value is shown
    savedTopK: null,
    presetTopK: null,
  };

  // ------------------------------------------------------------------------------- helpers
  function byId(id) {
    return document.getElementById(id);
  }

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function button(label, action) {
    const node = element("button", "", label);
    node.type = "button";
    node.dataset.action = action;
    return node;
  }

  function setStatus(node, text, isError) {
    node.textContent = text;
    if (isError) {
      node.dataset.state = "error";
    } else {
      delete node.dataset.state;
    }
  }

  function apiUrl(path, params) {
    const url = new URL(path, API_ROOT);
    for (const [key, value] of Object.entries(params || {})) {
      url.searchParams.set(key, String(value));
    }
    return url;
  }

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function numberAt(row, column) {
    const value = Array.isArray(row) ? row[column] : null;
    return typeof value === "number" ? value : Number.NaN; // the API sends null for non-finite
  }

  function formatSec(value) {
    return Number(value).toFixed(2);
  }

  function formatValue(value) {
    return typeof value === "number" ? Number(value.toPrecision(4)).toString() : String(value);
  }

  async function requestJson(url, options) {
    let response;
    try {
      response = await fetch(url, { credentials: "omit", cache: "no-store", ...(options || {}) });
    } catch (error) {
      return { ok: false, status: 0, problem: { code: "network_error" } };
    }
    let body = null;
    try {
      body = await response.json();
    } catch (error) {
      body = null;
    }
    const isObject = body !== null && typeof body === "object";
    if (!response.ok) {
      return { ok: false, status: response.status, problem: isObject ? body : {} };
    }
    if (!isObject) {
      return { ok: false, status: 0, problem: { code: "invalid_response" } };
    }
    return { ok: true, status: response.status, body };
  }

  function describeProblem(result) {
    if (result.status === 0) {
      return result.problem.code === "invalid_response"
        ? "the server's answer could not be read"
        : "cannot reach the server";
    }
    const problem = result.problem;
    let text = `${result.status} ${problem.code || "error"}`;
    if (problem.detail) {
      text += `: ${problem.detail}`;
    }
    if (Array.isArray(problem.errors)) {
      const shown = problem.errors
        .slice(0, 3)
        .map((item) => `${(item.loc || []).join(".")}: ${item.msg}`);
      text += ` [${shown.join("; ")}]`;
    }
    return text;
  }

  function isLoopbackPage() {
    const host = window.location.hostname;
    return host === "localhost" || host === "[::1]" || /^127(\.\d{1,3}){3}$/.test(host);
  }

  // ------------------------------------------------------------------------------- health
  function renderFeedbackBanner() {
    const messages = [];
    if (state.feedbackNote) {
      messages.push(state.feedbackNote);
    }
    if (state.refusal) {
      messages.push(state.refusal);
    } else if (!isLoopbackPage()) {
      messages.push(
        "The server only accepts feedback when this page is opened via localhost, 127.0.0.1 " +
          "or [::1]; from this address it answers 403.",
      );
    }
    const banner = byId("feedback-banner");
    banner.textContent = messages.join(" ");
    banner.hidden = messages.length === 0;
  }

  async function refreshHealth() {
    const result = await requestJson(apiUrl("health"));
    const banner = byId("server-banner");
    if (!result.ok) {
      const problem = result.problem;
      banner.textContent =
        result.status === 503 && problem.error_code
          ? `Search is unavailable: the server runs degraded (${problem.error_code}` +
            `${problem.error_detail ? `: ${problem.error_detail}` : ""}).`
          : `Server status unknown: ${describeProblem(result)}.`;
      banner.hidden = false;
      return;
    }
    banner.hidden = true;
    const feedback = result.body.serving ? result.body.serving.feedback : null;
    if (!feedback) {
      return;
    }
    state.feedbackEnabled = feedback.enabled === true;
    if (!state.feedbackEnabled) {
      state.feedbackNote =
        "Feedback is off on this server: plays, bookmarks and export marks are not recorded" +
        `${feedback.note ? ` (${feedback.note})` : ""}.`;
    } else if (!feedback.usable_for_training && feedback.note) {
      state.feedbackNote = `Feedback is recorded, but: ${feedback.note}.`;
    } else {
      state.feedbackNote = "";
    }
    renderFeedbackBanner();
    state.entries.forEach(updateFeedbackButtons);
  }

  // ------------------------------------------------------------------------------- use cases
  // The preset selector (ADR-0021 D-10). "none" sends no `usecase`: today's search. Choosing a
  // preset puts its top_k into the Results field (the field is always sent and, being given,
  // wins over the preset); everything else the preset sets is applied by the server. Back on
  // "none" the Results value from before the first preset returns, unless the user has edited
  // the field since a preset wrote it.
  async function loadUseCases() {
    const select = byId("usecase");
    const result = await requestJson(apiUrl("usecases"));
    if (!result.ok || !Array.isArray(result.body.usecases)) {
      select.title = "No presets: the server did not list any.";
      return;
    }
    const options = [];
    for (const preset of result.body.usecases) {
      if (!preset || typeof preset.name !== "string") {
        continue;
      }
      state.usecases.set(preset.name, preset);
      const option = element("option", "", preset.name);
      option.value = preset.name;
      option.title = String(preset.description || "");
      options.push(option);
    }
    select.append(...options);
  }

  function onUseCaseChange() {
    const preset = state.usecases.get(byId("usecase").value);
    const description = byId("usecase-description");
    const field = byId("top-k");
    if (state.presetTopK !== null && field.value !== state.presetTopK) {
      state.savedTopK = null; // edited since the preset wrote it: the user's value stays
      state.presetTopK = null;
    }
    if (!preset) {
      description.textContent = "";
      if (state.savedTopK !== null) {
        field.value = state.savedTopK;
      }
      state.savedTopK = null;
      state.presetTopK = null;
      return;
    }
    description.textContent = String(preset.description || "");
    const topK = Number(preset.top_k);
    if (Number.isInteger(topK) && topK >= 1) {
      if (state.savedTopK === null) {
        state.savedTopK = field.value;
      }
      field.value = String(Math.min(topK, MAX_UI_TOP_K));
      state.presetTopK = field.value;
    }
  }

  // ------------------------------------------------------------------------------- search
  function readFilters() {
    const ranges = new Map();
    const filters = [];
    for (const input of document.querySelectorAll("#filters [data-filter]")) {
      const field = input.dataset.filter;
      const bound = input.dataset.bound;
      if (input.validity && input.validity.badInput) {
        return { error: `The filter value of ${field} is not a number.` };
      }
      const raw = input.value.trim();
      if (raw === "") {
        continue;
      }
      if (bound === "eq") {
        filters.push({ field, eq: input.dataset.kind === "boolean" ? raw === "true" : raw });
        continue;
      }
      const value = Number(raw);
      if (!Number.isFinite(value)) {
        return { error: `The filter value of ${field} is not a number.` };
      }
      const range = ranges.get(field) || { field };
      range[bound] = value;
      ranges.set(field, range);
    }
    for (const range of ranges.values()) {
      if (range.gte !== undefined && range.lte !== undefined && range.gte > range.lte) {
        return { error: `Filter ${range.field}: min is larger than max.` };
      }
      filters.push(range);
    }
    return { filters };
  }

  function readSearch() {
    const query = byId("query").value.trim();
    const profile = byId("profile").value;
    const topK = Number(byId("top-k").value);
    if (!Number.isInteger(topK) || topK < 1 || topK > MAX_UI_TOP_K) {
      return { error: `Results must be a whole number from 1 to ${MAX_UI_TOP_K}.` };
    }
    const read = readFilters();
    if (read.error) {
      return { error: read.error };
    }
    if (!query && read.filters.length === 0) {
      return { error: "Enter a query or set at least one filter." };
    }
    const body = { top_k: topK };
    if (query) {
      body.query = query;
    }
    if (profile) {
      body.profile = profile;
    }
    const usecase = byId("usecase").value;
    if (usecase) {
      body.usecase = usecase;
    }
    if (read.filters.length > 0) {
      body.filters = read.filters;
    }
    return { body };
  }

  // A video by its type, or by its extension when the browser reports an empty or generic type
  // (a valid MP4 is often reported as "" or "application/octet-stream"); the server sniffs the
  // bytes and has the last word. An image type is never overridden by the name.
  function isVideoFile(file) {
    if (file.type === "video/mp4") {
      return true;
    }
    return !file.type.startsWith("image/") && /\.(mp4|m4v|mov)$/i.test(file.name);
  }

  // A media search (POST /v1/search/media): the file, the optional query text as `text`, the use
  // case, the ranking profile (the same select as the text search: a chosen profile is forced,
  // precedence profile > use case > router), Results and the camera. The server reads the image or
  // clip itself; parameter filters do not apply.
  function readMediaSearch(file) {
    const isVideo = isVideoFile(file);
    const limit = isVideo ? MAX_MEDIA_VIDEO_BYTES : MAX_MEDIA_IMAGE_BYTES;
    if (file.size > limit) {
      return { error: `The ${isVideo ? "video" : "image"} is larger than ${limit / 1048576} MiB.` };
    }
    const topK = Number(byId("top-k").value);
    if (!Number.isInteger(topK) || topK < 1 || topK > MAX_UI_TOP_K) {
      return { error: `Results must be a whole number from 1 to ${MAX_UI_TOP_K}.` };
    }
    const read = readFilters();
    if (read.error) {
      return { error: read.error };
    }
    if (read.filters.length > 0) {
      return { error: "Parameter filters do not apply to a media search." };
    }
    const form = new FormData();
    form.append(isVideo ? "video" : "image", file);
    const query = byId("query").value.trim();
    if (query) {
      form.append("text", query);
    }
    const usecase = byId("usecase").value;
    if (usecase) {
      form.append("usecase", usecase);
    }
    const profile = byId("profile").value;
    if (profile) {
      form.append("profile", profile);
    }
    form.append("top_k", String(topK));
    form.append("camera", byId("media-camera").value);
    return { form };
  }

  function summarizeMedia(media) {
    const info = media.media || {};
    const parse = media.parse || {};
    const parts = [`media: ${info.kind} (${info.n_frames} frame${info.n_frames === 1 ? "" : "s"})`];
    if (parse.status === "ok") {
      const seen = parse.parse || {};
      const found = [seen.robot_model, seen.task_type, seen.outcome === "unknown" ? null : seen.outcome]
        .filter((value) => value)
        .join(", ");
      parts.push(found ? `parsed: ${found}` : "parsed");
    } else {
      parts.push(`parse unavailable (${parse.fallback_reason}): safe plan`);
    }
    const mapped = (parse.decisions || []).filter(
      (item) => item.route === "hard_filter" || item.route === "soft_boost",
    );
    if (mapped.length > 0) {
      parts.push(`applied: ${mapped.map((item) => `${item.element}=${item.value} (${item.route})`).join(", ")}`);
    }
    parts.push("not recorded for feedback");
    return parts.join(" | ");
  }

  function onMediaChange() {
    const chosen = byId("media-file").files.length > 0;
    byId("media-clear").hidden = !chosen;
  }

  function clearMedia() {
    byId("media-file").value = "";
    onMediaChange();
  }

  function describeFilter(filter) {
    const parts = [];
    if (filter.gte !== null && filter.gte !== undefined) {
      parts.push(`${filter.field} >= ${formatValue(filter.gte)}`);
    }
    if (filter.lte !== null && filter.lte !== undefined) {
      parts.push(`${filter.field} <= ${formatValue(filter.lte)}`);
    }
    if (filter.eq !== null && filter.eq !== undefined) {
      parts.push(`${filter.field} = ${formatValue(filter.eq)}`);
    }
    if (Array.isArray(filter.in)) {
      parts.push(`${filter.field} in ${filter.in.map(formatValue).join(", ")}`);
    }
    return parts.join(", ");
  }

  function summarize(body) {
    const parts = [
      `profile ${body.ranking_profile}`,
      body.model_version ? `model ${body.model_version}` : "RRF order (no model)",
      `query id ${body.query_id}`,
    ];
    const plan = body.plan;
    if (plan && Array.isArray(plan.hard_filters) && plan.hard_filters.length > 0) {
      parts.push(`filters: ${plan.hard_filters.map(describeFilter).join("; ")}`);
    }
    if (plan && plan.event_query) {
      parts.push(`events: ${plan.event_query.tokens.join(" then ")}`);
    }
    const diagnostics = body.diagnostics || {};
    const applied = (diagnostics.notes || []).find(
      (note) => typeof note === "string" && note.startsWith("usecase applied: "),
    );
    if (applied) {
      parts.push(applied);
    }
    const failed = (diagnostics.legs || []).filter((leg) => leg.status === "failed");
    if (failed.length > 0) {
      parts.push(`failed recall legs: ${failed.map((leg) => leg.leg_id).join(", ")}`);
    }
    return parts.join(" | ");
  }

  async function runSearch(event) {
    event.preventDefault();
    const status = byId("status");
    const file = byId("media-file").files[0] || null;
    const request = file ? readMediaSearch(file) : readSearch();
    if (request.error) {
      setStatus(status, request.error, true);
      return;
    }
    state.searchSeq += 1;
    const seq = state.searchSeq;
    closeViewer();
    state.entries = [];
    byId("results").replaceChildren();
    byId("summary").textContent = "";
    setStatus(status, "Searching...", false);
    refreshHealth();
    // the browser sets the multipart Content-Type (with its boundary) for a FormData body
    const result = file
      ? await requestJson(apiUrl("search/media"), { method: "POST", body: request.form })
      : await requestJson(apiUrl("search"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(request.body),
        });
    if (seq !== state.searchSeq) {
      return; // a newer search replaced this one
    }
    if (!result.ok) {
      setStatus(status, `Search failed: ${describeProblem(result)}`, true);
      return;
    }
    const body = result.body;
    const hits = body.hits || [];
    byId("summary").textContent = body.media
      ? `${summarize(body)} | ${summarizeMedia(body.media)}`
      : summarize(body);
    setStatus(status, hits.length === 0 ? "No results." : `${hits.length} results.`, false);
    state.entries = hits.map((hit) => createEntry(body.query_id, hit));
    byId("results").replaceChildren(...state.entries.map((entry) => entry.nodes.root));
    loadDetails(state.entries.slice(), seq);
  }

  // ------------------------------------------------------------------------------- results
  function createEntry(queryId, hit) {
    const root = element("li", "result");
    root.dataset.segmentId = hit.segment_id;
    root.dataset.queryId = queryId;

    const head = element("div", "result-head");
    head.append(
      element("span", "rank", `#${hit.rank}`),
      element("span", "identifier", hit.segment_id),
      element("span", "meta", `score ${Number(hit.score).toFixed(4)}`),
    );
    let where =
      `episode ${hit.episode_id} | ${formatSec(hit.start_sec)} to ` +
      `${formatSec(hit.end_sec)} s`;
    if (hit.matched_interval) {
      where +=
        ` | waveform match ${formatSec(hit.matched_interval.start_sec)} to ` +
        `${formatSec(hit.matched_interval.end_sec)} s`;
    }
    const channels = Object.keys(hit.channel_ranks || {});
    if (channels.length > 0) {
      where += ` | found by ${channels.join(", ")}`;
    }
    const details = element("div", "details", "Loading segment details...");

    const actions = element("div", "row");
    const videos = element("span", "videos");
    const telemetry = button("Telemetry", "telemetry");
    const bookmark = button("Bookmark", "bookmark");
    const exportMark = button("Mark for export", "export");
    exportMark.title = "Records an export event. It does not download a dataset.";
    const downloader = button("Download dataset", "download");
    downloader.title =
      "Builds an archive of this segment in the selected format and records an export event.";
    actions.append(videos, telemetry, bookmark, exportMark, downloader);

    const download = element("div", "download");
    download.setAttribute("aria-live", "polite");
    const feedback = element("div", "feedback");
    feedback.setAttribute("aria-live", "polite");
    root.append(head, element("div", "meta", where), details, actions, download, feedback);

    const entry = {
      queryId,
      hit,
      watched: 0,
      records: new Map(), // action -> the one feedback event of this (query, segment, action)
      nodes: { root, details, videos, bookmark, export: exportMark, downloader, download, feedback },
    };
    telemetry.addEventListener("click", () => viewSegment(entry, null, false));
    bookmark.addEventListener("click", () => recordFeedback(entry, "bookmark", null));
    exportMark.addEventListener("click", () => recordFeedback(entry, "export", null));
    downloader.addEventListener("click", () => downloadDataset(entry));
    updateFeedbackButtons(entry);
    return entry;
  }

  async function loadDetails(queue, seq) {
    async function worker() {
      while (queue.length > 0 && seq === state.searchSeq) {
        const entry = queue.shift();
        const id = encodeURIComponent(entry.hit.segment_id);
        const result = await requestJson(apiUrl(`segments/${id}`));
        if (seq !== state.searchSeq) {
          return;
        }
        if (result.ok) {
          renderDetails(entry, result.body);
        } else {
          setStatus(
            entry.nodes.details,
            `Segment details unavailable: ${describeProblem(result)}`,
            true,
          );
        }
      }
    }
    const workers = [];
    for (let i = 0; i < DETAIL_CONCURRENCY; i += 1) {
      workers.push(worker());
    }
    await Promise.all(workers);
  }

  function renderDetails(entry, doc) {
    const nodes = [];
    const kind = doc.phase_label ? `${doc.segment_type} (${doc.phase_label})` : doc.segment_type;
    nodes.push(element("div", "meta", `${kind} | caption source: ${doc.caption_source}`));
    nodes.push(element("p", "caption", doc.auto_caption_en));
    const japanese = element("p", "caption", doc.auto_caption_ja);
    japanese.lang = "ja";
    nodes.push(japanese);

    const params = doc.params || {};
    const stats = doc.sensor_stats || {};
    const facts = element("dl", "facts");
    const rows = [
      ["events", doc.event_sequence_tokens || "none"],
      ["robot / task", `${params.robot_model} / ${params.task_type}`],
      [
        "object",
        `mass ${formatValue(params.object_mass_kg)} kg, ` +
          `friction ${formatValue(params.surface_friction)}`,
      ],
      [
        "control",
        `${params.ctrl_mode}, disturbance ${formatValue(params.disturbance_force_n)} N`,
      ],
      [
        "outcome",
        `${params.task_success ? "success" : "failure"} (${params.failure_mode}), ` +
          `stability ${formatValue(params.physics_stability_score)}`,
      ],
      [
        "signals",
        `peak force ${formatValue(stats.peak_contact_force_n)} N, ` +
          `peak slip ${formatValue(stats.peak_slip_velocity_mps)} m/s, ` +
          `torque ratio ${formatValue(stats.max_joint_torque_ratio)}`,
      ],
    ];
    for (const [name, value] of rows) {
      facts.append(element("dt", "", name), element("dd", "", value));
    }
    nodes.push(facts);
    entry.nodes.details.replaceChildren(...nodes);

    const uris = doc.uris || {};
    const videos = CAMERAS.filter((camera) => Boolean(uris[camera.uriField])).map((camera) => {
      const play = button(`Play (${camera.label})`, "play");
      play.dataset.camera = camera.name;
      play.addEventListener("click", () => viewSegment(entry, camera.name, true));
      return play;
    });
    if (videos.length === 0) {
      videos.push(element("span", "meta", "No video: this segment was not rendered."));
    }
    entry.nodes.videos.replaceChildren(...videos);
  }

  // ------------------------------------------------------------------------------- feedback
  function newEventId() {
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    return Array.from(bytes, (value) => value.toString(16).padStart(2, "0")).join("");
  }

  function updateFeedbackButtons(entry) {
    const labels = {
      bookmark: ["Bookmark", "Bookmarked"],
      export: ["Mark for export", "Marked for export"],
    };
    for (const [action, [idle, done]] of Object.entries(labels)) {
      const node = entry.nodes[action];
      const record = entry.records.get(action);
      node.disabled = !state.feedbackEnabled || record !== undefined;
      node.textContent = record && record.state === "done" ? done : idle;
    }
  }

  function renderFeedback(entry) {
    const lines = [];
    for (const [action, record] of entry.records) {
      const line = element("div", "feedback-line");
      line.dataset.action = action;
      line.dataset.state = record.state;
      line.append(element("span", "", `${ACTION_LABELS[action]}: ${record.message}`));
      if (record.state === "failed") {
        const retry = button("Retry", "retry");
        retry.addEventListener("click", () => sendFeedback(entry, record));
        line.append(retry);
      }
      lines.push(line);
    }
    entry.nodes.feedback.replaceChildren(...lines);
    updateFeedbackButtons(entry);
  }

  function recordFeedback(entry, action, watchedSec) {
    if (entry.records.has(action)) {
      return;
    }
    // Built once: a retry sends exactly these fields again, so the server sees a duplicate of the
    // same event, never a second event.
    const record = {
      event: Object.freeze({
        event_id: newEventId(),
        query_id: entry.queryId,
        segment_id: entry.hit.segment_id,
        action,
        watched_sec: watchedSec,
        client_timestamp: new Date().toISOString(),
      }),
      state: "new",
      message: "",
    };
    entry.records.set(action, record);
    if (!state.feedbackEnabled) {
      record.state = "rejected";
      record.message = "not recorded: feedback is off on this server";
      renderFeedback(entry);
      return;
    }
    sendFeedback(entry, record);
  }

  function isRetryable(result) {
    if (result.status === 0) {
      return true;
    }
    return result.status >= 500 && result.problem.code !== "feedback_unavailable";
  }

  async function sendFeedback(entry, record) {
    if (record.state === "sending" || record.state === "done") {
      return;
    }
    record.state = "sending";
    record.message = "sending...";
    renderFeedback(entry);
    const payload = JSON.stringify({ events: [record.event] });
    let result;
    for (let attempt = 0; ; attempt += 1) {
      result = await requestJson(apiUrl("feedback"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: payload,
        keepalive: true,
        signal: AbortSignal.timeout(FEEDBACK_TIMEOUT_MS),
      });
      if (result.ok || !isRetryable(result) || attempt >= RETRY_DELAYS_MS.length) {
        break;
      }
      await sleep(RETRY_DELAYS_MS[attempt]);
    }
    settleFeedback(record, result);
    renderFeedback(entry);
    state.entries.forEach(updateFeedbackButtons);
  }

  function settleFeedback(record, result) {
    if (result.ok) {
      const outcome = (result.body.outcomes || []).find(
        (item) => item.event_id === record.event.event_id,
      );
      if (!outcome) {
        record.state = "failed";
        record.message = "not confirmed: the server answered without an outcome";
      } else if (outcome.status === "accepted" || outcome.status === "duplicate") {
        record.state = "done";
        record.message = outcome.status === "accepted" ? "recorded" : "already recorded";
      } else {
        record.state = "rejected";
        const reason = REFUSED_OUTCOMES[outcome.status] || "refused by the server";
        record.message = `not recorded (${outcome.status}): ${reason}`;
      }
      return;
    }
    const code = result.problem.code;
    if (result.status === 503 && code === "feedback_unavailable") {
      record.state = "rejected";
      record.message = "not recorded: feedback is off on this server (503 feedback_unavailable)";
      state.feedbackEnabled = false;
      state.feedbackNote =
        "Feedback is off on this server: plays, bookmarks and export marks are not recorded.";
      renderFeedbackBanner();
    } else if (result.status === 403) {
      record.state = "rejected";
      record.message = `not recorded: the server refused this page (403 ${code || "forbidden"})`;
      state.refusal =
        `The server refused feedback (403 ${code || "forbidden"}). Open this page via ` +
        "http://127.0.0.1 or http://localhost on the machine that runs the server.";
      renderFeedbackBanner();
    } else if (isRetryable(result)) {
      record.state = "failed";
      record.message =
        `not stored (${describeProblem(result)}). ` + "Retry sends the same event again.";
    } else {
      record.state = "rejected";
      record.message = `not recorded: ${describeProblem(result)}`;
    }
  }

  // ------------------------------------------------------------------------------- download
  function showDownload(entry, status, ...content) {
    const line = element("div", "download-line");
    line.dataset.state = status;
    line.append(...content);
    entry.nodes.download.replaceChildren(line);
  }

  // The archive is built by POST /v1/export (which records nothing). A successful build is the
  // user's export of this segment, so it is then reported like every other action.
  async function downloadDataset(entry) {
    const format = byId("export-format").value;
    const trigger = entry.nodes.downloader;
    trigger.disabled = true;
    showDownload(entry, "building", element("span", "", `Building the ${format} archive...`));
    const result = await requestJson(apiUrl("export"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ format, segment_ids: [entry.hit.segment_id] }),
      signal: AbortSignal.timeout(EXPORT_TIMEOUT_MS),
    });
    trigger.disabled = false;
    if (!result.ok) {
      const reason = `Download failed: ${describeProblem(result)}`;
      showDownload(entry, "failed", element("span", "", reason));
      return;
    }
    const id = encodeURIComponent(result.body.export_id);
    const link = element("a", "", "Save the archive");
    link.href = apiUrl(`export/${id}/download`).href;
    link.setAttribute("download", "");
    const notes = result.body.notes || [];
    const text =
      `${result.body.format}, ${result.body.n_frames} frames, ` +
      `${formatValue(result.body.archive_bytes / 1e6)} MB` +
      `${notes.length > 0 ? ` (${notes.join("; ")})` : ""}: `;
    showDownload(entry, "ready", element("span", "", text), link);
    if (state.feedbackEnabled) {
      recordFeedback(entry, "export", null);
    }
  }

  // ------------------------------------------------------------------------------- viewer
  function closeViewer() {
    const video = byId("video");
    state.viewSeq += 1;
    state.view = null;
    state.plot = null;
    video.pause();
    video.removeAttribute("src");
    video.load();
    byId("viewer").hidden = true;
  }

  function viewSegment(entry, camera, autoplay) {
    const video = byId("video");
    const status = byId("video-status");
    video.pause();
    state.viewSeq += 1;
    state.view = {
      entry,
      camera,
      autoplay,
      start: entry.hit.start_sec,
      end: entry.hit.end_sec,
      lastTime: null, // media time of the last dwell measurement; null: not measuring
      resumeFrom: null, // target of a seek the page made itself
    };
    state.plot = null;
    for (const other of state.entries) {
      other.nodes.root.dataset.selected = String(other === entry);
    }
    byId("viewer").hidden = false;
    byId("viewer-title").textContent = entry.hit.segment_id;
    video.dataset.watchedSec = entry.watched.toFixed(3);
    if (camera) {
      const episode = encodeURIComponent(entry.hit.episode_id);
      video.hidden = false;
      video.dataset.camera = camera;
      video.src = apiUrl(`media/episodes/${episode}/video/${encodeURIComponent(camera)}`).href;
      setStatus(status, "Loading video...", false);
    } else {
      video.removeAttribute("src");
      video.hidden = true;
      setStatus(status, "Telemetry only.", false);
    }
    video.load();
    loadTelemetry(entry, state.viewSeq);
  }

  function onLoadedMetadata() {
    const view = state.view;
    if (!view || !view.camera) {
      return;
    }
    const video = byId("video");
    seekTo(view, video, view.start);
    setStatus(
      byId("video-status"),
      `Segment ${formatSec(view.start)} to ${formatSec(view.end)} s (${view.camera}).`,
      false,
    );
    if (view.autoplay) {
      video.play().catch(() => {
        if (state.view === view) {
          setStatus(byId("video-status"), "Press play to start the video.", false);
        }
      });
    }
  }

  function onVideoError() {
    if (state.view && state.view.camera) {
      setStatus(
        byId("video-status"),
        "The video cannot be played: the file is missing or this browser cannot decode it.",
        true,
      );
    }
  }

  // A seek of the page itself: the dwell measurement resumes exactly at its target.
  function seekTo(view, video, time) {
    view.resumeFrom = time;
    view.lastTime = null;
    video.currentTime = time;
  }

  // Dwell: media time that actually played inside the segment, converted to viewing time.
  function measureDwell() {
    const view = state.view;
    if (!view || !view.camera || view.lastTime === null) {
      return;
    }
    const video = byId("video");
    const now = video.currentTime;
    const rate = video.playbackRate > 0 ? video.playbackRate : 1;
    const step = now - view.lastTime;
    const inside = Math.min(now, view.end) - Math.max(view.lastTime, view.start);
    view.lastTime = now;
    if (document.visibilityState !== "visible" || step <= 0 || step / rate > MAX_STEP_SEC) {
      return;
    }
    if (inside <= 0) {
      return;
    }
    const entry = view.entry;
    entry.watched = Math.min(entry.watched + inside / rate, MAX_WATCHED_SEC);
    byId("video").dataset.watchedSec = entry.watched.toFixed(3);
    const watched = Math.round(entry.watched * 1000) / 1000;
    if (watched >= PLAY_THRESHOLD_SEC && !entry.records.has("play")) {
      recordFeedback(entry, "play", watched);
    }
  }

  function tick() {
    const view = state.view;
    if (!view || !view.camera) {
      return;
    }
    const video = byId("video");
    const previous = view.lastTime;
    measureDwell();
    const now = video.currentTime;
    if (!video.paused && previous !== null && previous < view.end && now >= view.end) {
      if (byId("loop").checked) {
        seekTo(view, video, view.start);
      } else {
        video.pause();
      }
    }
    drawPlot();
  }

  function bindVideo() {
    const video = byId("video");
    video.addEventListener("loadedmetadata", onLoadedMetadata);
    video.addEventListener("error", onVideoError);
    video.addEventListener("play", () => {
      const view = state.view;
      const now = video.currentTime;
      if (view && now >= view.end - 0.05 && now <= view.end + EDGE_SEC) {
        seekTo(view, video, view.start); // play again from the start of the segment
      }
    });
    const stopMeasuring = () => {
      measureDwell();
      if (state.view) {
        state.view.lastTime = null;
      }
    };
    video.addEventListener("playing", () => {
      const view = state.view;
      if (view && view.lastTime === null && !video.seeking) {
        view.lastTime = video.currentTime;
      }
    });
    video.addEventListener("seeked", () => {
      const view = state.view;
      if (!view) {
        return;
      }
      const now = video.currentTime;
      const own =
        view.resumeFrom !== null &&
        now >= view.resumeFrom &&
        now - view.resumeFrom <= SEEK_LAG_SEC;
      view.lastTime = own ? view.resumeFrom : now;
      view.resumeFrom = null;
    });
    video.addEventListener("pause", stopMeasuring);
    video.addEventListener("seeking", () => {
      if (state.view) {
        state.view.lastTime = null;
      }
    });
    video.addEventListener("ended", () => {
      stopMeasuring();
      if (state.view && byId("loop").checked) {
        seekTo(state.view, video, state.view.start);
        video.play().catch(() => {});
      }
    });
  }

  // ------------------------------------------------------------------------------- telemetry
  async function loadTelemetry(entry, viewSeq) {
    const status = byId("plot-status");
    const canvas = byId("plot");
    canvas.dataset.state = "loading";
    delete canvas.dataset.samples;
    drawPlot();
    setStatus(status, "Loading telemetry...", false);
    const episode = encodeURIComponent(entry.hit.episode_id);
    const result = await requestJson(
      apiUrl(`media/episodes/${episode}/telemetry`, {
        arrays: "canonical_50hz",
        start_sec: entry.hit.start_sec,
        end_sec: entry.hit.end_sec,
      }),
    );
    if (viewSeq !== state.viewSeq) {
      return; // another segment is shown now
    }
    if (!result.ok) {
      canvas.dataset.state = "error";
      setStatus(status, `Telemetry unavailable: ${describeProblem(result)}`, true);
      return;
    }
    const times = (result.body.time || {})["50hz"] || [];
    const array = (result.body.arrays || {}).canonical_50hz;
    const rows = array ? array.values : [];
    if (times.length === 0 || rows.length !== times.length) {
      canvas.dataset.state = "error";
      setStatus(status, "No telemetry samples in this window.", true);
      return;
    }
    state.plot = {
      times,
      series: PANELS.map((panel) => rows.map(panel.value)),
      start: entry.hit.start_sec,
      end: entry.hit.end_sec,
      matched: entry.hit.matched_interval || null,
    };
    canvas.dataset.state = "ready";
    canvas.dataset.samples = String(times.length);
    setStatus(status, `${times.length} samples at 50 Hz.`, false);
    drawPlot();
  }

  function drawPlot() {
    const canvas = byId("plot");
    const context = canvas.getContext("2d");
    context.clearRect(0, 0, canvas.width, canvas.height);
    const plot = state.plot;
    if (!plot) {
      return;
    }
    const ink = getComputedStyle(canvas).color;
    const left = 8;
    const width = canvas.width - 2 * left;
    const height = canvas.height / PANELS.length;
    const span = plot.end - plot.start;
    const x = (time) => left + ((time - plot.start) / span) * width;
    context.font = "12px system-ui, sans-serif";
    context.textBaseline = "top";
    PANELS.forEach((panel, index) => {
      const top = index * height;
      const values = plot.series[index];
      const finite = values.filter((value) => Number.isFinite(value));
      let low = finite.reduce((a, b) => Math.min(a, b), Number.POSITIVE_INFINITY);
      let high = finite.reduce((a, b) => Math.max(a, b), Number.NEGATIVE_INFINITY);
      const range =
        finite.length === 0 ? "no data" : `min ${formatValue(low)}  max ${formatValue(high)}`;
      if (finite.length === 0) {
        low = 0;
        high = 1;
      } else if (high - low < 1e-9) {
        low -= 0.5;
        high += 0.5;
      }
      const base = top + height - 8;
      const scale = (height - 30) / (high - low);
      if (plot.matched) {
        context.globalAlpha = 0.15;
        context.fillStyle = panel.color;
        const from = x(plot.matched.start_sec);
        context.fillRect(from, top + 20, x(plot.matched.end_sec) - from, height - 28);
        context.globalAlpha = 1;
      }
      context.fillStyle = ink;
      context.fillText(`${panel.label}    ${range}`, left, top + 4);
      context.strokeStyle = panel.color;
      context.lineWidth = 1.5;
      context.beginPath();
      let drawing = false;
      values.forEach((value, i) => {
        if (!Number.isFinite(value)) {
          drawing = false;
          return;
        }
        const px = x(plot.times[i]);
        const py = base - (value - low) * scale;
        if (drawing) {
          context.lineTo(px, py);
        } else {
          context.moveTo(px, py);
          drawing = true;
        }
      });
      context.stroke();
    });
    const video = byId("video");
    if (state.view && state.view.camera) {
      const now = video.currentTime; // episode time in seconds, the same axis as `time`
      if (now >= plot.start && now <= plot.end) {
        context.strokeStyle = ink;
        context.lineWidth = 1;
        context.beginPath();
        context.moveTo(x(now), 0);
        context.lineTo(x(now), canvas.height);
        context.stroke();
      }
    }
  }

  // ------------------------------------------------------------------------------- start
  byId("search-form").addEventListener("submit", runSearch);
  byId("usecase").addEventListener("change", onUseCaseChange);
  byId("media-file").addEventListener("change", onMediaChange);
  byId("media-clear").addEventListener("click", clearMedia);
  bindVideo();
  setInterval(tick, TICK_MS);
  renderFeedbackBanner();
  refreshHealth();
  loadUseCases();
})();
