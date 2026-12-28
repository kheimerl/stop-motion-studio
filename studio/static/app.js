"use strict";
const $ = id => document.getElementById(id);

let movie = null;     // the open movie, as the server describes it
let sceneId = null;   // the scene new pictures go into
let mode = "shoot";   // shoot | empty | drawing | play | look
let looking = null;   // the picture being looked at; null when showing off a new place
let busy = false;
let playing = 0;
let from = null;      // choosing a place from this picture on; null means where we are now
let painting = false;

// ---------------------------------------------------------------- helpers
async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST", body: JSON.stringify(body),
    headers: { "X-Studio": "1", "Content-Type": "application/json" },
  };
  const reply = await fetch("/api/" + path, options);
  const data = await reply.json();
  if (!reply.ok) throw new Error(data.error);
  return data;
}

function el(tag, props = {}, ...kids) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
}
const icon = text => el("i", { textContent: text });

function say(emoji, text, small = "") {
  $("message-text").replaceChildren(icon(emoji), text, el("small", { textContent: small }));
  if (!$("message").open) $("message").showModal();
}

const TROUBLE = {
  camera: ["📷", "The camera isn't ready. Is it plugged in?"],
  mic: ["🎤", "I can't find a microphone."],
  paint: ["🎨", "That didn't work. Let's try again!"],
  refused: ["🙅", "Meshy didn't want to make that one. Try other words!"],
  "meshy-key": ["🔑", "Meshy doesn't know us. Ask a grown-up!", "The Meshy API key is missing or was refused. See the README."],
  "meshy-credits": ["🪙", "Meshy can't make more right now. Ask a grown-up!", "The Meshy account is out of credits, or its plan does not include the API (Pro or higher)."],
};

// One job at a time, so an excited finger can't start two.
async function job(work) {
  if (busy) return;
  busy = true;
  refresh();
  try {
    await work();
  } catch (e) {
    say(...(TROUBLE[e.message] || ["🙈", "Oops! Something went wrong. Try again."]));
  } finally {
    busy = false;
    refresh();
  }
}

let audio;
function click() {
  try {
    audio ||= new AudioContext();
    const gain = audio.createGain(), osc = audio.createOscillator();
    osc.type = "square";
    osc.frequency.setValueAtTime(1300, audio.currentTime);
    osc.frequency.exponentialRampToValueAtTime(180, audio.currentTime + .07);
    gain.gain.setValueAtTime(.12, audio.currentTime);
    gain.gain.exponentialRampToValueAtTime(.001, audio.currentTime + .09);
    osc.connect(gain).connect(audio.destination);
    osc.start();
    osc.stop(audio.currentTime + .1);
  } catch { /* no sound, no problem */ }
}

function waiting(emoji, text) {
  $("wait").hidden = !text;
  if (text) $("wait").replaceChildren(icon(emoji), text);
}

const scene = () => movie.scenes.find(s => s.id === sceneId);
const allFrames = m => m.scenes.flatMap(s => s.frames);

// ------------------------------------------------------------------- home
async function showHome() {
  stopPlaying();
  movie = null;
  live = "";
  $("live").removeAttribute("src");   // lets go of the camera
  $("studio").hidden = true;
  $("home").hidden = false;
  const start = el("button", { className: "new", onclick: () => job(async () => open(await api("movies", {}))) },
    icon("➕"), "New movie");
  const cards = (await api("movies")).map(m => {
    const last = allFrames(m).at(-1);
    const cover = last ? el("img", { src: last.url + "&small", alt: "" }) : el("div", { className: "blank" });
    return el("div", { className: "card" },
      el("button", { className: "open", onclick: () => open(m) }, cover, m.name),
      el("button", { className: "bin", ariaLabel: `Throw away ${m.name}`, onclick: () => askToBin(m, last) }, "🗑️"));
  });
  $("movies").replaceChildren(start, ...cards);
}

function askToBin(m, last) {
  $("bin-cover").hidden = !last;
  if (last) $("bin-cover").src = last.url + "&small";
  $("bin-name").textContent = m.name;
  $("bin-yes").onclick = () => {
    $("bin").close();
    job(async () => { await api(`movies/${m.id}/delete`, {}); await showHome(); });
  };
  $("bin").showModal();
}

function open(m) {
  movie = m;
  sceneId = m.scenes.at(-1).id;
  mode = "shoot";
  $("home").hidden = true;
  $("studio").hidden = false;
  live = "";
  refresh();
  $("strip").scrollLeft = 1e6;
}

// ----------------------------------------------------------------- studio
const HINTS = {
  empty: "Take all the toys off the stage, then press 📷",
  drawing: "Hold up your drawing so it fills the screen, then press 📷",
};

// The camera view: already in its new place while shooting, plain otherwise.
let live = "";
function showLive() {
  const now = scene();
  const placed = movie.livePlaces && now.placed && mode !== "empty" && mode !== "drawing";
  const want = placed ? "/live?place=" + now.background : "/live?plain";
  if (want === live) return;
  live = want;
  $("live").classList.toggle("placed", placed);
  $("live").src = want + "&t=" + Date.now();
}

function refresh() {
  if (!movie) return;
  showLive();
  const now = scene(), last = now.frames.at(-1), onStage = mode === "empty" || mode === "drawing";
  $("title").textContent = movie.name + " ✏️";
  $("tools").hidden = onStage || mode === "look";
  $("stage-tools").hidden = !onStage;
  $("look-tools").hidden = mode !== "look";
  $("player").hidden = mode !== "play";
  $("look").hidden = mode !== "look";
  // A new scene carries on from the end of the one before it.
  const before = allFrames({ scenes: movie.scenes.slice(0, movie.scenes.indexOf(now)) }).at(-1);
  const ghost = last || before;
  $("ghost").hidden = mode !== "shoot" || !ghost;
  $("throw").hidden = !looking;
  $("change").hidden = !!looking;
  $("from-here").hidden = !looking;
  if (ghost) {
    // Match the live view: the finished picture if that shows the place too.
    const placed = $("live").classList.contains("placed");
    const src = placed && last ? ghost.url : `/raw/${movie.id}/${ghost.id}`;
    $("ghost").classList.toggle("placed", placed && !!last);
    if ($("ghost").getAttribute("src") !== src) $("ghost").src = src;
  }
  $("hint").hidden = !onStage;
  $("hint").textContent = HINTS[mode] || "";
  $("play").replaceChildren(icon(mode === "play" ? "⏹️" : "▶️"), mode === "play" ? "Stop" : "Play");

  const empty = !allFrames(movie).length;
  for (const mic of document.querySelectorAll(".mic")) mic.hidden = !movie.voice;
  $("snap").disabled = $("stage-snap").disabled = busy;
  $("place").disabled = busy || mode === "play";
  $("oops").disabled = busy || !last || mode === "play";
  $("play").disabled = mode !== "play" && (busy || empty);
  $("save").disabled = busy || empty;
  $("add").disabled = busy || mode === "play";
  drawThings();
  drawStrip();
}

let drawn = "";
function drawStrip() {
  const key = JSON.stringify([movie.scenes, sceneId]);
  if (key === drawn) return;
  drawn = key;
  const strip = $("strip"), left = strip.scrollLeft;
  const groups = movie.scenes.map((s, i) => {
    const box = el("div", { className: "scene" + (s.id === sceneId ? " now" : "") },
      el("b", { textContent: i + 1 }));
    box.onclick = () => { if (!busy) { sceneId = s.id; held = null; if (mode !== "play") mode = "shoot"; refresh(); } };
    for (const f of s.frames) {
      box.append(el("button", {
        ariaLabel: "Look at this picture",
        onclick: e => { e.stopPropagation(); lookAt(s, f); },
      }, el("img", { src: f.url + "&small", alt: "", loading: "lazy" })));
    }
    return box;
  });
  const add = el("button", {
    className: "add-scene", disabled: !movie.scenes.at(-1).frames.length,
    onclick: () => job(async () => {
      stopPlaying();
      movie = await api(`movies/${movie.id}/scene`, {});
      sceneId = movie.scenes.at(-1).id;
      mode = "shoot";
      setTimeout(() => { strip.scrollLeft = 1e6; });
    }),
  }, icon("➕"), "New scene");
  strip.replaceChildren(...groups, add);
  strip.scrollLeft = left;
}

function snap() {
  if (mode === "play") stopPlaying();
  if (mode === "look") mode = "shoot";
  return job(async () => {
    const kind = mode, path = `movies/${movie.id}/`;
    if (kind === "drawing") {
      const { background } = await api("backgrounds/photo", {});
      movie = await api(path + "background", { scene: sceneId, background, from });
    } else {
      movie = await api(path + (kind === "empty" ? "stage" : "snap"), { scene: sceneId, things: scene().things });
      held = null;
    }
    click();
    $("flash").classList.remove("on");
    void $("flash").offsetWidth;
    $("flash").classList.add("on");
    if (kind === "shoot") {
      refresh();
      const now = document.querySelector(".scene.now");
      now?.lastElementChild.scrollIntoView({ inline: "center", block: "nearest" });
    } else {
      mode = "shoot";
      if (kind === "empty") choosePlace(); else showPlace();
    }
  });
}

function lookAt(s, f) {
  if (busy) return;
  stopPlaying();
  sceneId = s.id;
  looking = f.id;
  mode = "look";
  $("look").src = f.url;
  refresh();
}

// Show the new place on the last picture, without offering to throw it away.
function showPlace() {
  const last = scene().frames.find(f => f.id === from) || scene().frames.at(-1);
  if (!last) return;
  mode = "look";
  looking = null;
  $("look").src = last.url;
}

const remove = fid => job(async () => {
  movie = await api(`movies/${movie.id}/remove`, { scene: sceneId, frame: fid });
  mode = "shoot";
});

// ---------------------------------------------------------------- playing
function stopPlaying() {
  playing++;
  waiting();
  if (mode === "play") mode = "shoot";
}

async function play() {
  if (mode === "play") { stopPlaying(); return refresh(); }
  const mine = ++playing, frames = allFrames(movie), wait = 1000 / movie.fps;
  mode = "play";
  refresh();
  const pen = $("player").getContext("2d");
  pen.fillRect(0, 0, 1280, 720);
  const load = f => { const i = new Image(); i.src = f.url; return i.decode().then(() => i); };
  const images = frames.map(() => null);
  try {
    let next = 0, done = 0;
    const slow = setTimeout(() => tell(), 400);
    const tell = () => { if (mine === playing) waiting("🍿", `Getting your movie ready… ${done} of ${frames.length}`); };
    const helper = async () => {
      while (next < frames.length && mine === playing) {
        const i = next++;
        images[i] = await load(frames[i]);
        done++;
        if (!$("wait").hidden) tell();
      }
    };
    try { await Promise.all([helper(), helper(), helper(), helper()]); } finally { clearTimeout(slow); }
    if (mine === playing) waiting();
    for (let i = 0; i < frames.length && mine === playing; i++) {
      pen.drawImage(images[i], 0, 0, 1280, 720);
      await new Promise(r => setTimeout(r, i === frames.length - 1 ? 900 : wait));
    }
  } catch {
    if (mine === playing) say("🙈", "Oops! The movie won't play. Try again.");
  }
  if (mine === playing) { stopPlaying(); refresh(); }
}

// ----------------------------------------------------------------- places
async function choosePlace() {
  stopPlaying();
  if (!movie.clever && !scene().stage) { mode = "empty"; return refresh(); }
  refresh();
  const now = from ? scene().frames.find(f => f.id === from).background : scene().background;
  $("place-title").textContent = from ? "Where are the toys from here on?" : "Where are the toys now?";
  const pick = background => job(async () => {
    $("places").close();
    movie = await api(`movies/${movie.id}/background`, { scene: sceneId, background, from });
    showPlace();
  });
  const list = (await api("backgrounds")).map(b =>
    el("button", { className: b === now ? "now" : "", ariaLabel: b, onclick: () => pick(b) },
      el("img", { src: `/background/${b}?small`, alt: "" })));
  $("place-list").replaceChildren(
    el("button", { className: "make", onclick: () => { $("places").close(); mode = "drawing"; refresh(); } },
      icon("🖍️"), "My drawing"),
    ...makers("place", $("places")),
    el("button", { className: now ? "" : "now", onclick: () => pick(null) }, icon("🚫"), "Just my stage"),
    ...list);
  if (!$("places").open) $("places").showModal();
}

// ------------------------------------------------- having something made up
let wanted = { kind: "place", maker: "claude" };
const MAKER = { claude: "Claude", meshy: "Meshy" };

function wishView() {
  const { kind, maker } = wanted;
  $("wish-title").textContent = kind === "place" ? `✨ What place should ${MAKER[maker]} make?` : `✨ What thing should ${MAKER[maker]} make?`;
  $("wish-text").placeholder = kind === "place" ? "a castle in the clouds" : "a red dragon";
  $("painting-title").textContent = `${MAKER[maker]} is making it… it takes up to a minute`;
  $("painting").hidden = !painting;
  $("wish-form").hidden = painting;
}

function askFor(kind, maker) {
  if (!painting) wanted = { kind, maker };
  wishView();
  $("wish").showModal();
  $("wish-text").focus();
}

// The yellow tiles that lead to it.
const makers = (kind, box) => ["claude", ...(movie.meshy ? ["meshy"] : [])].map(maker =>
  el("button", { className: "make", onclick: () => { box.close(); askFor(kind, maker); } },
    icon(maker === "claude" ? "✨" : "🪄"), "Ask " + MAKER[maker]));

$("wish-form").onsubmit = async e => {
  e.preventDefault();
  const wish = $("wish-text").value.trim(), forMovie = movie.id, forScene = sceneId, start = from;
  if (!wish || painting) return;
  const { kind, maker } = wanted;
  painting = true;
  wishView();
  let made, error;
  try {
    ({ made } = await api(kind === "place" ? "backgrounds/paint" : "things/make", { wish, maker }));
  } catch (e) { error = e; }
  painting = false;
  // If the window was closed meanwhile, it just waits in its list.
  if (!$("wish").open) return;
  if (error) { wishView(); return say(...(TROUBLE[error.message] || TROUBLE.paint)); }
  $("wish").close();
  $("wish-text").value = "";
  if (kind === "thing") return addThing(made);
  job(async () => {
    movie = await api(`movies/${forMovie}/background`, { scene: forScene, background: made, from: start });
    if (scene().frames.length) showPlace(); else say("🎨", "Your new place is ready!");
  });
};

// ----------------------------------------------------------------- things
// They lie on top of the camera view. Every picture keeps them where they were,
// so moving one a little between pictures makes it move in the movie.
let held = null;  // which one the buttons are for

function drawThings() {
  const box = $("things"), list = scene().things;
  box.hidden = mode !== "shoot";
  if (box.hidden || held >= list.length) held = null;
  if (box.hidden) return;
  box.replaceChildren(...list.map((t, i) => {
    const node = el("div", { className: "thing" + (t.flip ? " flip" : "") + (i === held ? " held" : "") },
      el("img", { src: "/thing/" + t.thing, alt: "", draggable: false }));
    const put = () => { node.style.left = t.x * 100 + "%"; node.style.top = t.y * 100 + "%"; node.style.width = t.size * 100 + "%"; };
    put();
    node.onpointerdown = e => {
      if (busy) return;
      e.preventDefault();
      const area = box.getBoundingClientRect(), dx = t.x * area.width - e.clientX, dy = t.y * area.height - e.clientY;
      held = i;
      for (const other of box.querySelectorAll(".thing")) other.classList.toggle("held", other === node);
      node.setPointerCapture(e.pointerId);
      node.onpointermove = e => {
        t.x = Math.min(1, Math.max(0, (e.clientX + dx) / area.width));
        t.y = Math.min(1, Math.max(0, (e.clientY + dy) / area.height));
        put();
      };
      node.onpointerup = node.onpointercancel = () => { node.onpointermove = null; keepThings(); };
    };
    return node;
  }));
  if (held === null) return;
  const change = (text, label, work) => el("button", { textContent: text, ariaLabel: label, onclick: () => { work(list[held]); keepThings(); } });
  box.append(el("div", { id: "thing-tools" },
    change("➖", "Smaller", t => { t.size = Math.max(.03, t.size / 1.15); }),
    change("➕", "Bigger", t => { t.size = Math.min(1.5, t.size * 1.15); }),
    change("↔️", "Turn around", t => { t.flip = !t.flip; }),
    change("🗑️", "Take it away", () => { list.splice(held, 1); held = null; }),
    el("button", { textContent: "👍", ariaLabel: "Done", onclick: () => { held = null; drawThings(); } })));
}

function keepThings() {
  drawThings();
  api(`movies/${movie.id}/things`, { scene: sceneId, things: scene().things }).catch(() => {});  // sent again with the next picture
}

function addThing(thing) {
  mode = "shoot";
  scene().things.push({ thing, x: .5, y: .6, size: .25, flip: false });
  held = scene().things.length - 1;
  refresh();
  keepThings();
}

async function chooseThing() {
  stopPlaying();
  refresh();
  if (scene().things.length >= 12) return say("🧸", "This picture is full of things already!");
  const list = (await api("things")).map(t =>
    el("button", { ariaLabel: "Add this", onclick: () => { $("thing-box").close(); addThing(t); } },
      el("img", { src: "/thing/" + t, alt: "" })));
  $("thing-list").replaceChildren(...makers("thing", $("thing-box")), ...list);
  $("thing-box").showModal();
}

// ---------------------------------------------------------------- talking
// Each 🎤 fills in the box next to it. Pressing it again means "I'm done".
for (const mic of document.querySelectorAll(".mic")) {
  const dialog = mic.closest("dialog"), box = mic.parentElement.querySelector("input");
  const heard = dialog.querySelector(".heard"), go = dialog.querySelector(".go");
  let turn = 0, on = false;
  const show = state => {
    mic.className = "mic" + (state === "listening" ? " on" : state === "thinking" ? " thinking" : "");
    mic.textContent = state === "thinking" ? "💭" : "🎤";
    heard.textContent = { listening: "I'm listening…", thinking: "Hmm, let me think…" }[state] || "";
    go.disabled = !!state;
  };
  mic.onclick = async () => {
    if (on) return api("listen/stop", {});
    const mine = ++turn;
    on = true;
    show("listening");
    const watch = setInterval(async () => {
      const { state } = await api("listen").catch(() => ({}));
      if (on && mine === turn && state === "thinking") show(state);
    }, 250);
    let text, error;
    try { ({ text } = await api("listen", {})); } catch (e) { error = e; }
    clearInterval(watch);
    if (mine !== turn) return;  // the box was closed meanwhile
    on = false;
    show();
    if (error) return say(...(TROUBLE[error.message] || TROUBLE.mic));
    if (text) box.value = text.slice(0, box.maxLength);
    else heard.textContent = "I didn't hear anything. Try again!";
  };
  dialog.addEventListener("close", () => {
    if (on) api("listen/stop", { cancel: true }).catch(() => {});
    turn++;
    on = false;
    show();
  });
}

// ---------------------------------------------------------------- buttons
$("go-home").onclick = () => { if (!busy) showHome(); };
$("snap").onclick = $("stage-snap").onclick = snap;
$("play").onclick = play;
$("oops").onclick = () => { const last = scene().frames.at(-1); if (last) remove(last.id); };
$("place").onclick = () => { if (!busy) { from = null; choosePlace(); } };
$("add").onclick = () => { if (!busy) chooseThing(); };
$("from-here").onclick = () => { if (!busy) { from = looking; mode = "shoot"; choosePlace(); } };
$("cancel").onclick = $("keep").onclick = () => { mode = "shoot"; refresh(); };
$("throw").onclick = () => { if (looking) remove(looking); };
$("change").onclick = () => { mode = "shoot"; choosePlace(); };
$("new-stage").onclick = () => { $("places").close(); mode = "empty"; refresh(); };
$("title").onclick = () => { $("rename-text").value = movie.name; $("rename").showModal(); $("rename-text").select(); };
$("rename-form").onsubmit = e => {
  e.preventDefault();
  $("rename").close();
  job(async () => { movie = await api(`movies/${movie.id}/name`, { name: $("rename-text").value }); });
};
$("save").onclick = () => {
  stopPlaying();
  job(async () => {
    waiting("🎁", "Saving your movie…");
    try {
      const { file } = await api(`movies/${movie.id}/save`, {});
      say("🎉", "Your movie is saved!", file);
    } finally { waiting(); }
  });
};
$("bin-no").onclick = () => $("bin").close();
$("message").querySelector(".go").onclick = () => $("message").close();
for (const b of document.querySelectorAll("dialog .close")) b.onclick = () => b.closest("dialog").close();

// Space takes a picture, whichever button was pressed last.
addEventListener("keydown", e => {
  if (e.code !== "Space" || e.target.tagName === "INPUT" || document.querySelector("dialog[open]")) return;
  if (!movie) return;
  e.preventDefault();
  if (!e.repeat) snap();
});
addEventListener("keyup", e => {
  if (e.code === "Space" && movie && e.target.tagName === "BUTTON" && !document.querySelector("dialog[open]")) e.preventDefault();
});

// Watch the camera, and tell the server that this window is still open.
const SICK = {
  missing: ["🔌", "Plug in the camera, please!"],
  busy: ["😴", "Another program is using the camera. Close it and I'll wake up!"],
};
setInterval(async () => {
  let sick = null;
  try {
    const { status } = await api("camera");
    sick = SICK[status];
    if (status === "off" && movie) { live = ""; showLive(); }  // the view dropped
  } catch {
    sick = ["😴", "The studio went to sleep. Close this window and open it again."];
  }
  const show = sick && movie && !["play", "look"].includes(mode);
  $("trouble").hidden = !show;
  if (show) $("trouble").replaceChildren(icon(sick[0]), sick[1]);
}, 1500);

showHome();
