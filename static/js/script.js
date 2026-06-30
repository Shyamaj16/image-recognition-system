// ============================================================
// Lumen — Image Recognition System frontend logic
// ============================================================

(function () {
  "use strict";

  /* ---------- Theme toggle ---------- */
  const root = document.documentElement;
  const themeToggle = document.getElementById("themeToggle");
  const iconSun = document.getElementById("iconSun");
  const iconMoon = document.getElementById("iconMoon");

  function applyTheme(theme) {
    root.setAttribute("data-theme", theme);
    localStorage.setItem("lumen-theme", theme);
    iconSun.style.display = theme === "dark" ? "block" : "none";
    iconMoon.style.display = theme === "dark" ? "none" : "block";
  }

  const savedTheme = localStorage.getItem("lumen-theme") || "dark";
  applyTheme(savedTheme);

  themeToggle.addEventListener("click", () => {
    const current = root.getAttribute("data-theme");
    applyTheme(current === "dark" ? "light" : "dark");
  });

  /* ---------- Upload / dropzone ---------- */
  const dropzone = document.getElementById("dropzone");
  const dropzoneInner = document.getElementById("dropzoneInner");
  const fileInput = document.getElementById("fileInput");
  const previewImg = document.getElementById("previewImg");
  const recognizeBtn = document.getElementById("recognizeBtn");
  const uploadStatus = document.getElementById("uploadStatus");

  let selectedFile = null;

  const ALLOWED_TYPES = ["image/jpeg", "image/jpg", "image/png"];
  const MAX_SIZE_MB = 8;

  function setStatus(message, isError) {
    uploadStatus.textContent = message || "";
    uploadStatus.classList.toggle("error", !!isError);
  }

  function handleFile(file) {
    if (!file) return;

    if (!ALLOWED_TYPES.includes(file.type)) {
      setStatus("Unsupported file type. Please upload a JPG or PNG.", true);
      return;
    }
    if (file.size > MAX_SIZE_MB * 1024 * 1024) {
      setStatus(`File too large. Maximum size is ${MAX_SIZE_MB}MB.`, true);
      return;
    }

    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      previewImg.hidden = false;
      dropzoneInner.style.display = "none";
    };
    reader.readAsDataURL(file);

    recognizeBtn.disabled = false;
    setStatus(`Selected: ${file.name}`, false);
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") fileInput.click();
  });

  fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files[0];
    handleFile(file);
  });

  /* ---------- Predict ---------- */
  const resultsSection = document.getElementById("results");
  const resultImg = document.getElementById("resultImg");
  const resultClass = document.getElementById("resultClass");
  const resultConfidence = document.getElementById("resultConfidence");
  const rankList = document.getElementById("rankList");
  const downloadReportBtn = document.getElementById("downloadReportBtn");

  let currentPredictionId = null;

  function parsePercent(str) {
    return parseFloat(str.replace("%", "")) || 0;
  }

  function renderResults(data) {
    resultImg.src = data.image_url;
    resultClass.textContent = data.prediction;
    resultConfidence.textContent = `Confidence: ${data.confidence}`;
    currentPredictionId = data.prediction_id;

    rankList.innerHTML = "";
    data.top_predictions.forEach((item) => {
      const li = document.createElement("li");
      li.className = "rank-item";
      const pct = parsePercent(item.confidence);
      li.innerHTML = `
        <div class="rank-row">
          <span class="rank-name">${item.class}</span>
          <span class="rank-pct">${item.confidence}</span>
        </div>
        <div class="rank-bar-track">
          <div class="rank-bar-fill" style="width:${pct}%"></div>
        </div>
      `;
      rankList.appendChild(li);
    });

    resultsSection.hidden = false;
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
    loadHistory();
  }

  recognizeBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    recognizeBtn.disabled = true;
    setStatus("Analyzing image…", false);

    const formData = new FormData();
    formData.append("image", selectedFile);

    try {
      const response = await fetch("/predict", { method: "POST", body: formData });
      const data = await response.json();

      if (!response.ok) {
        setStatus(data.error || "Something went wrong. Please try again.", true);
        recognizeBtn.disabled = false;
        return;
      }

      setStatus("Done.", false);
      recognizeBtn.disabled = false;
      renderResults(data);
    } catch (err) {
      setStatus("Network error — could not reach the server.", true);
      recognizeBtn.disabled = false;
    }
  });

  downloadReportBtn.addEventListener("click", () => {
    if (!currentPredictionId) return;
    window.open(`/report/${currentPredictionId}`, "_blank");
  });

  /* ---------- History ---------- */
  const historyBody = document.getElementById("historyBody");

  async function loadHistory() {
    try {
      const response = await fetch("/history");
      const history = await response.json();

      if (!history || history.length === 0) {
        historyBody.innerHTML = `<tr><td colspan="4" class="empty-row">No predictions yet — recognize an image to populate this log.</td></tr>`;
        return;
      }

      historyBody.innerHTML = history
        .map(
          (item) => `
        <tr>
          <td>${item.file_name}</td>
          <td>${item.prediction}</td>
          <td>${item.confidence}</td>
          <td>${item.timestamp}</td>
        </tr>
      `
        )
        .join("");
    } catch (err) {
      // silent fail — history is non-critical
    }
  }

  loadHistory();
})();
