$(function () {
  const API_BASE = "";
  let webcamStream = null;
  let webcamTimer = null;
  let webcamFrameIdx = 0;
  let webcamBusy = false;
  let videoTimeline = [];
  let videoOrigWidth = 0;
  let videoOrigHeight = 0;

  function showAlert(message, type = "info") {
    const html = `
      <div class="alert alert-${type} alert-dismissible fade show" role="alert">
        ${escapeHtml(message)}
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
      </div>`;
    $("#alertContainer").html(html);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function getThreshold() {
    return parseFloat($("#globalThreshold").val());
  }

  function checkServerHealth() {
    $.get(`${API_BASE}/api/health`)
      .done(function (res) {
        const badge = $("#serverStatusBadge");
        if (res.model_loaded) {
          badge
            .removeClass("text-bg-secondary text-bg-danger")
            .addClass("text-bg-success")
            .html('<i class="bi bi-circle-fill me-1"></i>Model Ready (' + res.device + ")");
          if (res.threshold) {
            $("#globalThreshold").val(res.threshold);
            $("#thresholdValue").text(Number(res.threshold).toFixed(2));
          }
          $("#galleryCountBadge").text(res.gallery_count || 0);
        }
      })
      .fail(function () {
        $("#serverStatusBadge")
          .removeClass("text-bg-secondary text-bg-success")
          .addClass("text-bg-danger")
          .html('<i class="bi bi-exclamation-triangle-fill me-1"></i>Server Offline');
        showAlert("Backend server is not reachable. Start FastAPI with uvicorn backend.app:app.", "danger");
      });
  }

  $("#globalThreshold").on("input", function () {
    $("#thresholdValue").text(Number($(this).val()).toFixed(2));
  });

  $("#globalThreshold").on("change", function () {
    const fd = new FormData();
    fd.append("threshold", $(this).val());
    $.ajax({
      url: `${API_BASE}/api/config/threshold`,
      method: "POST",
      data: fd,
      processData: false,
      contentType: false,
    });
  });

  function drawFacesOnCanvas(canvasEl, faces, srcW, srcH) {
    const rect = canvasEl.getBoundingClientRect();
    canvasEl.width = rect.width || srcW;
    canvasEl.height = rect.height || srcH;
    const ctx = canvasEl.getContext("2d");
    ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
    if (!faces || !faces.length || !srcW || !srcH) return;

    const scaleX = canvasEl.width / srcW;
    const scaleY = canvasEl.height / srcH;

    faces.forEach((f) => {
      const [x, y, w, h] = f.box;
      const sx = x * scaleX;
      const sy = y * scaleY;
      const sw = w * scaleX;
      const sh = h * scaleY;

      const isKnown = f.name !== "Unknown";
      const color = isKnown ? "#10b981" : "#ef4444";

      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.strokeRect(sx, sy, sw, sh);

      const glassesTag = f.glasses ? " | Glasses" : "";
      const label = `${f.name} (${Math.round(f.confidence * 100)}%, d=${f.distance})${glassesTag}`;
      ctx.font = "600 13px system-ui, sans-serif";
      const textWidth = ctx.measureText(label).width;
      const boxY = Math.max(0, sy - 24);

      ctx.fillStyle = color;
      ctx.fillRect(sx, boxY, textWidth + 12, 22);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, sx + 6, boxY + 15);
    });
  }

  function renderDetectionCards(containerSel, faces) {
    const el = $(containerSel);
    if (!faces || !faces.length) {
      el.html('<div class="text-warning small">No faces detected.</div>');
      return;
    }
    const items = faces
      .map((f) => {
        const badge = f.name === "Unknown" ? "bg-danger" : "bg-success";
        const glasses = f.glasses ? '<span class="badge bg-info text-dark ms-1">Glasses</span>' : "";
        return `
          <div class="p-2 mb-2 rounded border border-secondary bg-dark small">
            <div class="d-flex justify-content-between align-items-center">
              <span class="badge ${badge}">${escapeHtml(f.name)}</span>${glasses}
              <span class="text-secondary">d = ${f.distance}</span>
            </div>
            <div class="text-secondary mt-1">Confidence: <strong class="text-light">${Math.round(f.confidence * 100)}%</strong></div>
          </div>`;
      })
      .join("");
    el.html(items);
  }

  // --- 1. IMAGE RECOGNITION ---
  $("#imageInput").on("change", function () {
    const file = this.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    $("#imagePreview").attr("src", url).removeClass("d-none");
    $("#imagePlaceholder").addClass("d-none");
    $("#recognizeImageBtn").prop("disabled", false);
    const canvas = document.getElementById("imageCanvas");
    canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  });

  $("#recognizeImageBtn").on("click", function () {
    const file = $("#imageInput")[0].files[0];
    if (!file) return;

    const fd = new FormData();
    fd.append("file", file);
    fd.append("threshold", getThreshold());

    $("#imageSpinner").removeClass("d-none");
    $(this).prop("disabled", true);

    $.ajax({
      url: `${API_BASE}/api/recognize/image`,
      method: "POST",
      data: fd,
      processData: false,
      contentType: false,
    })
      .done(function (res) {
        $("#imgLatency").text(`${res.latency_ms} ms`);
        $("#imgFps").text(`${res.fps} FPS`);
        $("#imgFaceCount").text(res.faces.length);
        drawFacesOnCanvas(
          document.getElementById("imageCanvas"),
          res.faces,
          res.image_width,
          res.image_height
        );
        renderDetectionCards("#imageDetectionsList", res.faces);
        if (res.message) showAlert(res.message, "warning");
      })
      .fail(function (xhr) {
        const msg = xhr.responseJSON?.detail || "Image recognition failed.";
        showAlert(msg, "danger");
      })
      .always(function () {
        $("#imageSpinner").addClass("d-none");
        $("#recognizeImageBtn").prop("disabled", false);
      });
  });

  // --- 2. VIDEO RECOGNITION ---
  $("#videoFrameSkip").on("input", function () {
    $("#videoSkipVal").text($(this).val());
  });

  $("#videoInput").on("change", function () {
    const file = this.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    $("#videoPlayer").attr("src", url).removeClass("d-none");
    $("#videoPlaceholder").addClass("d-none");
    $("#recognizeVideoBtn").prop("disabled", false);
    videoTimeline = [];
  });

  $("#recognizeVideoBtn").on("click", function () {
    const file = $("#videoInput")[0].files[0];
    if (!file) return;

    const fd = new FormData();
    fd.append("file", file);
    fd.append("frame_skip", $("#videoFrameSkip").val());
    fd.append("threshold", getThreshold());

    $("#videoSpinner").removeClass("d-none");
    $(this).prop("disabled", true);

    $.ajax({
      url: `${API_BASE}/api/recognize/video`,
      method: "POST",
      data: fd,
      processData: false,
      contentType: false,
    })
      .done(function (res) {
        videoTimeline = res.timeline || [];
        videoOrigWidth = res.image_width;
        videoOrigHeight = res.image_height;

        $("#vidTotalFrames").text(res.total_frames);
        $("#vidProcessedFrames").text(res.processed_frames);
        $("#vidProcFps").text(`${res.processing_fps} FPS`);
        $("#vidLatency").text(`${res.latency_ms} ms`);
        $("#vidIdentities").text(res.identities_seen.length ? res.identities_seen.join(", ") : "None");
        showAlert("Video analyzed! Press play to view synchronized face overlays.", "success");
      })
      .fail(function (xhr) {
        const msg = xhr.responseJSON?.detail || "Video analysis failed.";
        showAlert(msg, "danger");
      })
      .always(function () {
        $("#videoSpinner").addClass("d-none");
        $("#recognizeVideoBtn").prop("disabled", false);
      });
  });

  $("#videoPlayer").on("timeupdate", function () {
    if (!videoTimeline.length) return;
    const t = this.currentTime;
    // Find nearest timeline entry
    let best = videoTimeline[0];
    for (let i = 0; i < videoTimeline.length; i++) {
      if (videoTimeline[i].time_sec <= t) best = videoTimeline[i];
      else break;
    }
    drawFacesOnCanvas(
      document.getElementById("videoCanvas"),
      best.faces,
      videoOrigWidth,
      videoOrigHeight
    );
  });

  // --- 3. LIVE WEBCAM RECOGNITION ---
  $("#webcamFrameSkip").on("input", function () {
    $("#webcamSkipVal").text($(this).val());
  });

  $("#startWebcamBtn").on("click", async function () {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showAlert("Webcam API is not supported in this browser.", "danger");
      return;
    }
    try {
      webcamStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      const videoEl = document.getElementById("webcamVideo");
      videoEl.srcObject = webcamStream;
      $("#webcamVideo").removeClass("d-none");
      $("#webcamPlaceholder").addClass("d-none");
      $("#startWebcamBtn").prop("disabled", true);
      $("#stopWebcamBtn").prop("disabled", false);

      webcamFrameIdx = 0;
      const offscreen = document.createElement("canvas");

      webcamTimer = setInterval(function () {
        if (webcamBusy || !videoEl.videoWidth) return;
        webcamBusy = true;

        offscreen.width = videoEl.videoWidth;
        offscreen.height = videoEl.videoHeight;
        offscreen.getContext("2d").drawImage(videoEl, 0, 0);

        offscreen.toBlob(function (blob) {
          if (!blob) {
            webcamBusy = false;
            return;
          }
          const fd = new FormData();
          fd.append("file", blob, "frame.jpg");
          fd.append("frame_index", webcamFrameIdx++);
          fd.append("frame_skip", $("#webcamFrameSkip").val());
          fd.append("session_id", "browser_webcam");
          fd.append("threshold", getThreshold());

          $.ajax({
            url: `${API_BASE}/api/recognize/frame`,
            method: "POST",
            data: fd,
            processData: false,
            contentType: false,
          })
            .done(function (res) {
              $("#camFps").text(`${res.fps} FPS`);
              $("#camLatency").text(`${res.latency_ms} ms`);
              $("#camFaceCount").text(res.faces.length);
              drawFacesOnCanvas(
                document.getElementById("webcamCanvas"),
                res.faces,
                res.image_width,
                res.image_height
              );
              renderDetectionCards("#webcamDetectionsList", res.faces);
            })
            .fail(function () {
              showAlert("Lost connection to backend during webcam stream.", "danger");
              stopWebcam();
            })
            .always(function () {
              webcamBusy = false;
            });
        }, "image/jpeg", 0.8);
      }, 140);
    } catch (err) {
      showAlert("Camera access blocked or unavailable: " + err.message, "danger");
    }
  });

  function stopWebcam() {
    if (webcamTimer) {
      clearInterval(webcamTimer);
      webcamTimer = null;
    }
    if (webcamStream) {
      webcamStream.getTracks().forEach((t) => t.stop());
      webcamStream = null;
    }
    $("#webcamVideo").addClass("d-none");
    $("#webcamPlaceholder").removeClass("d-none");
    $("#startWebcamBtn").prop("disabled", false);
    $("#stopWebcamBtn").prop("disabled", true);
    const canvas = document.getElementById("webcamCanvas");
    canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  }

  $("#stopWebcamBtn").on("click", stopWebcam);

  // --- 4. PERSON ENROLMENT ---
  $("#enrollFiles").on("change", function () {
    const grid = $("#enrollPreviewGrid").empty();
    Array.from(this.files).forEach((f) => {
      const url = URL.createObjectURL(f);
      grid.append(`<img src="${url}" class="enroll-thumb" alt="preview" />`);
    });
  });

  $("#enrollForm").on("submit", function (e) {
    e.preventDefault();
    const name = $("#enrollName").val().trim();
    const files = $("#enrollFiles")[0].files;
    if (!name || !files.length) {
      showAlert("Please provide a name and at least one photo.", "warning");
      return;
    }

    const fd = new FormData();
    fd.append("name", name);
    Array.from(files).forEach((f) => fd.append("files", f));

    $("#enrollSpinner").removeClass("d-none");
    $("#enrollSubmitBtn").prop("disabled", true);

    $.ajax({
      url: `${API_BASE}/api/gallery/enroll`,
      method: "POST",
      data: fd,
      processData: false,
      contentType: false,
    })
      .done(function (res) {
        showAlert(`Successfully enrolled '${res.person.name}' (${res.person.num_samples} sample(s)).`, "success");
        $("#enrollForm")[0].reset();
        $("#enrollPreviewGrid").empty();
        loadGallery();
      })
      .fail(function (xhr) {
        const msg = xhr.responseJSON?.detail || "Enrolment failed.";
        showAlert(msg, "danger");
      })
      .always(function () {
        $("#enrollSpinner").addClass("d-none");
        $("#enrollSubmitBtn").prop("disabled", false);
      });
  });

  // --- 5. PEOPLE GALLERY ---
  function loadGallery() {
    $.get(`${API_BASE}/api/gallery`)
      .done(function (res) {
        const people = res.people || [];
        $("#galleryCountBadge").text(people.length);
        const grid = $("#galleryGrid").empty();

        if (!people.length) {
          $("#galleryEmpty").removeClass("d-none");
          return;
        }
        $("#galleryEmpty").addClass("d-none");

        people.forEach((p) => {
          const avatar = p.thumbnail
            ? `<img src="${p.thumbnail}" class="gallery-avatar" alt="${escapeHtml(p.name)}" />`
            : `<div class="gallery-avatar d-flex align-items-center justify-content-center bg-secondary text-white fw-bold">${escapeHtml(p.name[0].toUpperCase())}</div>`;

          grid.append(`
            <div class="col-md-4 col-lg-3">
              <div class="card bg-panel border-secondary h-100">
                <div class="card-body d-flex align-items-center gap-3">
                  ${avatar}
                  <div class="flex-grow-1 overflow-hidden">
                    <h6 class="mb-1 text-truncate">${escapeHtml(p.name)}</h6>
                    <div class="small text-secondary">${p.num_samples} sample(s)</div>
                  </div>
                  <button class="btn btn-outline-danger btn-sm delete-person-btn" data-name="${escapeHtml(p.name)}" title="Remove">
                    <i class="bi bi-trash"></i>
                  </button>
                </div>
              </div>
            </div>`);
        });
      })
      .fail(function () {
        showAlert("Could not load gallery from server.", "danger");
      });
  }

  $(document).on("click", ".delete-person-btn", function () {
    const name = $(this).data("name");
    $.ajax({
      url: `${API_BASE}/api/gallery/${encodeURIComponent(name)}`,
      method: "DELETE",
    })
      .done(function () {
        showAlert(`Removed '${name}' from gallery.`, "info");
        loadGallery();
      })
      .fail(function () {
        showAlert(`Failed to remove '${name}'.`, "danger");
      });
  });

  $("#refreshGalleryBtn, #galleryTabBtn").on("click", loadGallery);

  checkServerHealth();
  loadGallery();
});
