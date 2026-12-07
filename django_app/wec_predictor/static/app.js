(() => {
  "use strict";

  const body = document.body;
  const urls = {
    health: body.dataset.healthUrl,
    validate: body.dataset.validateUrl,
    predict: body.dataset.predictUrl,
    template: { 49: body.dataset.template49Url, 100: body.dataset.template100Url },
  };
  const state = { modelId: 100, file: null, validation: null, results: [] };
  const el = (id) => document.getElementById(id);
  const cards = [...document.querySelectorAll(".model-card")];
  const fileInput = el("csvFile");
  const uploadZone = el("uploadZone");
  const form = el("predictionForm");
  const notice = el("notice");
  const predictButton = el("predictButton");
  const csrfToken = document.querySelector("[name=csrfmiddlewaretoken]").value;

  const setText = (id, value) => { el(id).textContent = value; };
  const number = (value, digits = 0) => new Intl.NumberFormat("en-IN", { maximumFractionDigits: digits }).format(Number(value || 0));
  const power = (value) => {
    const watts = Number(value || 0);
    if (Math.abs(watts) >= 1000000) return `${number(watts / 1000000, 3)} MW`;
    if (Math.abs(watts) >= 1000) return `${number(watts / 1000, 2)} kW`;
    return `${number(watts, 2)} W`;
  };

  function setNotice(message = "", type = "error") {
    notice.textContent = message;
    notice.className = `notice${message ? ` is-${type}` : " is-hidden"}`;
  }

  function errorMessage(payload, fallback) {
    if (typeof payload?.detail === "string") return payload.detail;
    if (typeof payload?.message === "string") return payload.message;
    if (Array.isArray(payload?.detail)) return payload.detail.map((item) => item.msg || String(item)).join(". ");
    return fallback;
  }

  async function request(url, options = {}) {
    const response = await fetch(url, { credentials: "same-origin", ...options });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(errorMessage(payload, "The request could not be completed."));
    return payload;
  }

  function updateTemplate() {
    const featureCount = state.modelId === 49 ? 109 : 211;
    el("templateLink").href = urls.template[state.modelId];
    setText("templateLink", `Download ${state.modelId}-WEC template`);
    setText("uploadHelp", `Use the ${state.modelId}-WEC template. Multiple layout rows are supported.`);
    setText("validatedFeatures", featureCount);
  }

  function resetValidation() {
    state.validation = null;
    setText("validatedRows", "—");
    setText("validatedLocations", "—");
    setText("validationStatus", "Awaiting file");
    predictButton.disabled = true;
    setText("predictButtonText", "Validate a CSV to continue");
    setNotice();
    if (state.file) setText("fileStatus", "Ready to validate");
  }

  function selectModel(modelId) {
    state.modelId = Number(modelId);
    cards.forEach((card) => {
      const selected = Number(card.dataset.model) === state.modelId;
      card.classList.toggle("is-selected", selected);
      card.setAttribute("aria-checked", String(selected));
    });
    updateTemplate();
    resetValidation();
  }

  function selectFile(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setNotice("Please choose a CSV file.");
      return;
    }
    state.file = file;
    el("fileRow").classList.remove("is-hidden");
    setText("fileName", file.name);
    setText("fileStatus", `${number(file.size / 1024, 1)} KB · Ready to validate`);
    setText("uploadTitle", "CSV selected");
    resetValidation();
    validateFile();
  }

  async function validateFile() {
    if (!state.file) return;
    setText("validationStatus", "Checking…");
    setText("fileStatus", "Checking columns and values…");
    setNotice();
    const data = new FormData();
    data.append("model_id", state.modelId);
    data.append("file", state.file);
    try {
      const result = await request(urls.validate, {
        method: "POST", headers: { "X-CSRFToken": csrfToken }, body: data,
      });
      state.validation = result;
      const summary = result.summary || {};
      const rows = result.row_count ?? result.total_rows ?? result.valid_rows ?? summary.row_count ?? 0;
      const locations = result.locations ?? result.location_values ?? summary.detected_locations ?? [];
      setText("validatedRows", number(rows));
      setText("validatedLocations", Array.isArray(locations) && locations.length ? locations.join(", ") : "Checked");
      setText("validationStatus", "Valid");
      setText("fileStatus", "Validated successfully");
      predictButton.disabled = false;
      setText("predictButtonText", `Predict with ${state.modelId}-WEC model`);
      setNotice(result.message || "Your file matches the selected model.", "success");
    } catch (error) {
      resetValidation();
      setText("validationStatus", "Needs changes");
      setText("fileStatus", "Validation failed");
      setNotice(error.message);
    }
  }

  function predictionItems(payload) {
    return payload.predictions || payload.results || payload.data || [];
  }

  function renderResults(payload) {
    state.results = predictionItems(payload);
    if (!state.results.length) throw new Error("The model returned no predictions.");
    el("emptyResult").classList.add("is-hidden");
    el("resultContent").classList.remove("is-hidden");
    setText("resultTitle", "Prediction complete");
    setText("resultState", "SAVED");
    const first = state.results[0];
    setText("heroPower", power(first.predicted_total_power));
    setText("heroPowerUnit", "Estimated total layout power");
    setText("resultCount", number(state.results.length));
    const average = state.results.reduce((sum, item) => sum + Number(item.predicted_total_power || 0), 0) / state.results.length;
    setText("averagePower", power(average));
    const r2 = payload.metrics?.r2 ?? payload.model_metrics?.r2 ?? payload.model_guidance?.holdout_r2 ?? "—";
    setText("modelR2", typeof r2 === "number" ? r2.toFixed(3) : r2);
    setText("modelNote", `${state.modelId}-WEC Random Forest · ${payload.batch_id ? `Batch #${payload.batch_id} stored in Django` : "Prediction ready"}`);
    renderTable();
    showLayout(first, 0);
  }

  function renderTable() {
    const tbody = el("resultsTableBody");
    tbody.replaceChildren();
    state.results.forEach((item, index) => {
      const row = document.createElement("tr");
      row.tabIndex = 0;
      row.innerHTML = `<td>${item.layout_id ?? item.row_number ?? index + 1}</td><td>${item.location ?? "—"}</td><td>${item.qW ?? "—"}</td><td>${power(item.predicted_total_power)}</td>`;
      row.addEventListener("click", () => showLayout(item, index));
      row.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") showLayout(item, index); });
      tbody.append(row);
    });
  }

  function showLayout(item, activeIndex) {
    [...el("resultsTableBody").rows].forEach((row, index) => row.classList.toggle("is-active", index === activeIndex));
    setText("heroPower", power(item.predicted_total_power));
    setText("locationPill", item.location || "Location not supplied");
    setText("plotCaption", `Layout ${item.layout_id ?? item.row_number ?? activeIndex + 1} · ${state.modelId} WEC devices`);
    drawLayout(item.coordinates || []);
  }

  function drawLayout(coordinates) {
    const canvas = el("layoutCanvas");
    const context = canvas.getContext("2d");
    const width = canvas.width, height = canvas.height, pad = 30;
    context.clearRect(0, 0, width, height);
    context.fillStyle = "#f6fbfc";
    context.fillRect(0, 0, width, height);
    const points = coordinates.map((point) => Array.isArray(point)
      ? { x: Number(point[0]), y: Number(point[1]) }
      : { x: Number(point.x), y: Number(point.y) })
      .filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y));
    if (!points.length) {
      context.fillStyle = "#537080"; context.font = "16px DM Sans"; context.textAlign = "center";
      context.fillText("Coordinates are not available for this result.", width / 2, height / 2);
      return;
    }
    const xs = points.map((point) => point.x), ys = points.map((point) => point.y);
    const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
    const x = (value) => pad + ((value - minX) / (maxX - minX || 1)) * (width - pad * 2);
    const y = (value) => height - pad - ((value - minY) / (maxY - minY || 1)) * (height - pad * 2);
    context.strokeStyle = "#d8e6ea"; context.lineWidth = 1;
    for (let i = 1; i < 5; i += 1) {
      const gridX = pad + i * (width - pad * 2) / 5, gridY = pad + i * (height - pad * 2) / 5;
      context.beginPath(); context.moveTo(gridX, pad); context.lineTo(gridX, height - pad); context.moveTo(pad, gridY); context.lineTo(width - pad, gridY); context.stroke();
    }
    points.forEach((point) => {
      context.beginPath(); context.fillStyle = "#147ca5"; context.arc(x(point.x), y(point.y), 4, 0, Math.PI * 2); context.fill();
      context.strokeStyle = "#ffffff"; context.stroke();
    });
  }

  function downloadResults() {
    if (!state.results.length) return;
    const header = ["layout_id", "location", "qW", "predicted_total_power"];
    const rows = state.results.map((item, index) => [
      item.layout_id ?? item.row_number ?? index + 1, item.location ?? "", item.qW ?? "", item.predicted_total_power ?? "",
    ].map((value) => `"${String(value).replaceAll('"', '""')}"`).join(","));
    const href = URL.createObjectURL(new Blob([[header.join(","), ...rows].join("\n")], { type: "text/csv" }));
    const link = document.createElement("a");
    link.href = href; link.download = `wec_${state.modelId}_predictions.csv`; link.click();
    URL.revokeObjectURL(href);
  }

  async function submit(event) {
    event.preventDefault();
    if (!state.file || !state.validation) return validateFile();
    predictButton.disabled = true;
    setText("predictButtonText", "Predicting layouts…");
    setNotice();
    const data = new FormData();
    data.append("model_id", state.modelId);
    data.append("file", state.file);
    try {
      const result = await request(urls.predict, {
        method: "POST", headers: { "X-CSRFToken": csrfToken }, body: data,
      });
      renderResults(result);
      setNotice("Predictions completed and saved successfully.", "success");
    } catch (error) {
      setNotice(error.message);
      setText("resultState", "FAILED");
    } finally {
      predictButton.disabled = !state.validation;
      setText("predictButtonText", `Predict with ${state.modelId}-WEC model`);
    }
  }

  async function checkHealth() {
    try {
      await request(urls.health);
      el("serviceIndicator").classList.add("is-online");
      el("serviceIndicator").lastElementChild.textContent = "Prediction service online";
    } catch (_) {
      el("serviceIndicator").classList.add("is-offline");
      el("serviceIndicator").lastElementChild.textContent = "Prediction service offline";
    }
  }

  cards.forEach((card) => card.addEventListener("click", () => selectModel(card.dataset.model)));
  el("browseButton").addEventListener("click", () => fileInput.click());
  el("replaceButton").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));
  ["dragenter", "dragover"].forEach((event) => uploadZone.addEventListener(event, (e) => { e.preventDefault(); uploadZone.classList.add("is-dragging"); }));
  ["dragleave", "drop"].forEach((event) => uploadZone.addEventListener(event, (e) => { e.preventDefault(); uploadZone.classList.remove("is-dragging"); }));
  uploadZone.addEventListener("drop", (event) => selectFile(event.dataTransfer.files[0]));
  uploadZone.addEventListener("click", (event) => { if (!event.target.closest("button")) fileInput.click(); });
  uploadZone.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") fileInput.click(); });
  form.addEventListener("submit", submit);
  el("downloadResults").addEventListener("click", downloadResults);
  updateTemplate();
  checkHealth();
})();
