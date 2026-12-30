const $ = id => document.getElementById(id);
let scan = null;

function meshTrace(m, name, color, opacity) {
  const col = (a, i) => a.map(p => p[i]);
  return {
    type: "mesh3d",
    name,
    x: col(m.v, 0),
    y: col(m.v, 1),
    z: col(m.v, 2),
    i: col(m.f, 0),
    j: col(m.f, 1),
    k: col(m.f, 2),
    color,
    opacity,
    lighting: { ambient: 0.65, diffuse: 0.75, specular: 0.15 },
    hoverinfo: "name",
  };
}

function updateSliceLabel() {
  if (!scan) {
    $("slice-label").textContent = "—";
    return;
  }
  const z = Number($("z").value);
  $("slice-label").textContent = `Slice ${z + 1} / ${scan.slices} (z=${z})`;
}

function showSlice() {
  if (!scan) return;
  const z = Number($("z").value);
  updateSliceLabel();
  $("slice").src = `/api/scans/${scan.id}/slice/${z}?overlay=${$("overlay").checked}`;
  $("slice").hidden = false;
  $("slice-empty").hidden = true;
}

function stepSlice(delta) {
  if (!scan) return;
  const next = Math.max(0, Math.min(scan.slices - 1, Number($("z").value) + delta));
  if (next !== Number($("z").value)) {
    $("z").value = next;
    showSlice();
  }
}

function render3D() {
  if (!scan) return;
  if (typeof Plotly === "undefined") {
    $("view3d-empty").textContent = "3D viewer requires Plotly from CDN (2D slices still work).";
    $("view3d-empty").hidden = false;
    return;
  }
  const showFlag = $("show-mesh-flag").checked && scan.flag;
  const traces = [];
  if (scan.body) {
    traces.push(meshTrace(scan.body, scan.modality === "ct" ? "Bone" : "Brain surface", "#9fc3d1", showFlag ? 0.22 : 0.85));
  }
  if (showFlag) {
    traces.push(meshTrace(scan.flag, "Segmented region", "#e04832", 0.95));
  }
  $("view3d-empty").hidden = traces.length > 0;
  if (traces.length === 0) {
    $("view3d-empty").textContent = "No 3D isosurface could be extracted from this volume.";
  }
  Plotly.react(
    "view3d",
    traces,
    {
      paper_bgcolor: "#0d1b24",
      margin: { l: 0, r: 0, t: 0, b: 0 },
      showlegend: traces.length > 1,
      legend: { x: 0.02, y: 0.98, font: { color: "#dce6eb" }, bgcolor: "rgba(13,27,36,0.65)" },
      scene: {
        aspectmode: "data",
        xaxis: { visible: false },
        yaxis: { visible: false },
        zaxis: { visible: false },
      },
    },
    { responsive: true, displaylogo: false }
  );
  $("reset-cam").hidden = traces.length === 0;
}

function setBusy(busy, message) {
  $("analyze-btn").disabled = busy;
  $("sample-btn").disabled = busy;
  if (message) $("status").textContent = message;
}

const CLASS_LABELS = {
  glioma: "Glioma",
  meningioma: "Meningioma",
  pituitary: "Pituitary Tumor",
  notumor: "No Tumor",
};

function renderDiagnosis(diag, modality) {
  const card = $("diagnosis-card");
  if (modality === "ct") {
    card.innerHTML = '<p class="empty-hint left">CT mode shows bone 3D view only (MRI classifier inactive).</p>';
    return;
  }
  if (!diag) {
    card.innerHTML = '<p class="empty-hint left">No classification output returned.</p>';
    return;
  }
  const isClean = diag.label === "notumor";
  const pct = Math.round(diag.confidence * 1000) / 10;

  const head = document.createElement("div");
  head.className = "diag-head";
  const title = document.createElement("span");
  title.className = "diag-title";
  title.textContent = diag.display_name;
  const pill = document.createElement("span");
  pill.className = `diag-pill${isClean ? " clean" : ""}`;
  pill.textContent = `${pct}% conf`;
  head.append(title, pill);

  const desc = document.createElement("p");
  desc.className = "diag-desc";
  desc.textContent = `${diag.description} · ${diag.slices_evaluated.length} slice(s) evaluated`;

  const bars = Object.entries(diag.probabilities)
    .sort((a, b) => b[1] - a[1])
    .map(([cls, prob]) => {
      const row = document.createElement("div");
      row.className = "prob-row";
      const lbl = document.createElement("span");
      lbl.textContent = CLASS_LABELS[cls] || cls;
      const track = document.createElement("div");
      track.className = "prob-track";
      const fill = document.createElement("div");
      const isTop = cls === diag.label;
      fill.className = `prob-fill${isTop ? " top" : ""}${isTop && isClean ? " clean" : ""}`;
      fill.style.width = `${Math.round(prob * 1000) / 10}%`;
      track.append(fill);
      const val = document.createElement("span");
      val.textContent = `${Math.round(prob * 1000) / 10}%`;
      row.append(lbl, track, val);
      return row;
    });

  card.replaceChildren(head, desc, ...bars);
}

function applyScanResult(json) {
  scan = json;
  $("z").disabled = false;
  $("prev-slice").disabled = false;
  $("next-slice").disabled = false;
  $("z").max = Math.max(0, scan.slices - 1);
  $("z").value = scan.regions[0]?.center[2] ?? Math.floor(scan.slices / 2);
  showSlice();

  const metaParts = [
    `File: ${scan.filename || "scan"}`,
    `Shape: ${scan.shape.join(" × ")}`,
    `Spacing: ${scan.spacing.join(" × ")} mm`,
  ];
  if (scan.modality !== "ct") {
    if (scan.diagnosis) {
      metaParts.push(`Type: ${scan.diagnosis.display_name} (${Math.round(scan.diagnosis.confidence * 100)}%)`);
    }
    metaParts.push(`Flagged: ${scan.total_voxels.toLocaleString()} vox (${scan.total_volume_cm3} cm³)`);
  }
  renderDiagnosis(scan.diagnosis, scan.modality);
  $("meta").replaceChildren(...metaParts.map(text => {
    const s = document.createElement("span");
    s.textContent = text;
    return s;
  }));
  $("meta").hidden = false;

  if (scan.regions.length) {
    $("regions").replaceChildren(...scan.regions.map((r, n) => {
      const li = document.createElement("li");
      const b = document.createElement("button");
      b.type = "button";
      const conf = r.confidence != null ? ` · ${Math.round(r.confidence * 100)}% conf` : "";
      const cm3 = r.volume_cm3 != null ? ` (${r.volume_cm3} cm³)` : "";
      b.textContent = `Region ${n + 1}: slice ${r.center[2]} · ${r.voxels.toLocaleString()} vox${cm3}${conf}`;
      b.onclick = () => { $("z").value = r.center[2]; showSlice(); };
      li.append(b);
      return li;
    }));
  } else {
    const li = document.createElement("li");
    li.className = "none";
    li.textContent = scan.modality === "ct" ? "CT mode shows bone 3D surface only." : "No regions above 50 voxels segmented.";
    $("regions").replaceChildren(li);
  }

  $("status").textContent = scan.modality === "ct"
    ? "3D CT bone view ready."
    : scan.regions.length
      ? `${scan.diagnosis?.display_name || "Tumor"} predicted (${Math.round((scan.diagnosis?.confidence ?? 0) * 100)}%) · ${scan.regions.length} region(s) segmented by 3D UNet.`
      : `${scan.diagnosis?.display_name || "No tumor"} (${Math.round((scan.diagnosis?.confidence ?? 0) * 100)}%) · No regions >50 voxels segmented.`;

  render3D();
}

async function runAnalysis(endpoint, body) {
  setBusy(true, "Running 3D UNet segmentation… this usually takes a few seconds.");
  try {
    const res = await fetch(endpoint, { method: "POST", body });
    const json = await res.json().catch(() => ({ detail: "The server failed to process the scan." }));
    if (!res.ok) throw new Error(json.detail || "Scan analysis failed.");
    applyScanResult(json);
  } catch (err) {
    $("status").textContent = err.message;
  } finally {
    setBusy(false);
  }
}

$("form").onsubmit = e => {
  e.preventDefault();
  const file = $("file").files[0];
  if (!file) return;
  const data = new FormData();
  data.append("file", file);
  data.append("modality", $("modality").value);
  runAnalysis("/api/scans", data);
};

$("sample-btn").onclick = () => {
  const data = new FormData();
  data.append("modality", $("modality").value);
  runAnalysis("/api/scans/sample", data);
};

$("z").oninput = $("overlay").onchange = () => showSlice();
$("show-mesh-flag").onchange = () => render3D();
$("prev-slice").onclick = () => stepSlice(-1);
$("next-slice").onclick = () => stepSlice(1);
$("reset-cam").onclick = () => {
  if (typeof Plotly !== "undefined" && scan) {
    Plotly.relayout("view3d", { "scene.camera": { eye: { x: 1.25, y: 1.25, z: 1.25 } } });
  }
};
$("slice").addEventListener("wheel", e => {
  if (!scan) return;
  e.preventDefault();
  stepSlice(e.deltaY > 0 ? 1 : -1);
}, { passive: false });
document.addEventListener("keydown", e => {
  if (!scan) return;
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName) && document.activeElement !== $("z")) return;
  if (e.key === "ArrowLeft") stepSlice(-1);
  if (e.key === "ArrowRight") stepSlice(1);
});

fetch("/api/health")
  .then(r => r.json())
  .then(h => {
    $("model-badge").textContent = h.model_loaded
      ? `${h.detector} + ${h.classifier || "Classifier"} ready`
      : "Model unavailable";
  })
  .catch(() => { $("model-badge").textContent = "Server offline"; });
