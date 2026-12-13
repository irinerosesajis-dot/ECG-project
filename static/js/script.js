/* ==========================================================================
   ECG Arrhythmia Detection System - Frontend Interactive Script
   ========================================================================== */

document.addEventListener("DOMContentLoaded", function () {
    const fileInput = document.getElementById("id_ecg_file");
    const fileNameDisplay = document.getElementById("fileNameDisplay");
    const dragDropZone = document.getElementById("dragDropZone");
    const uploadForm = document.getElementById("ecgUploadForm");
    const loadingOverlay = document.getElementById("loadingOverlay");

    if (fileInput && fileNameDisplay) {
        fileInput.addEventListener("change", function () {
            if (fileInput.files.length > 0) {
                const file = fileInput.files[0];
                fileNameDisplay.innerHTML = `<i class="fa-solid fa-file-csv"></i> Selected File: <strong>${file.name}</strong> (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
            } else {
                fileNameDisplay.textContent = "No file selected";
            }
        });
    }

    if (dragDropZone) {
        ["dragenter", "dragover"].forEach(eventName => {
            dragDropZone.addEventListener(eventName, function (e) {
                e.preventDefault();
                e.stopPropagation();
                dragDropZone.classList.add("dragover");
            }, false);
        });

        ["dragleave", "drop"].forEach(eventName => {
            dragDropZone.addEventListener(eventName, function (e) {
                e.preventDefault();
                e.stopPropagation();
                dragDropZone.classList.remove("dragover");
            }, false);
        });

        dragDropZone.addEventListener("drop", function (e) {
            const dt = e.dataTransfer;
            const files = dt.files;

            if (files.length > 0) {
                fileInput.files = files;
                const file = files[0];
                fileNameDisplay.innerHTML = `<i class="fa-solid fa-file-csv"></i> Selected File: <strong>${file.name}</strong> (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
            }
        });
    }

    if (uploadForm && loadingOverlay) {
        uploadForm.addEventListener("submit", function () {
            if (fileInput && fileInput.files.length > 0) {
                loadingOverlay.style.display = "flex";
            }
        });
    }
});
