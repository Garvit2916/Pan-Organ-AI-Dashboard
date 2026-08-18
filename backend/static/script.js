document.addEventListener('DOMContentLoaded', () => {
    const uploadZone = document.getElementById('uploadZone');
    const fileInput = document.getElementById('fileInput');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const emptyState = document.getElementById('emptyState');
    const resultsDisplay = document.getElementById('resultsDisplay');
    
    const originalImg = document.getElementById('originalImg');
    const maskImg = document.getElementById('maskImg');
    const maskBgImg = document.getElementById('maskBgImg');
    const maskOverlayImg = document.getElementById('maskOverlayImg');
    const loadingOverlay = document.getElementById('loadingOverlay');
    const opacitySlider = document.getElementById('opacitySlider');
    const opacityValue = document.getElementById('opacityValue');
    const opacityControl = document.getElementById('opacityControl');
    
    const resOrgan = document.getElementById('resOrgan');
    const resOrganSub = document.getElementById('resOrganSub');
    const resStatus = document.getElementById('resStatus');
    const statusFooter = document.getElementById('statusFooter');
    const resTumorArea = document.getElementById('resTumorArea');
    const resPixelCount = document.getElementById('resPixelCount');
    const resUrgency = document.getElementById('resUrgency');
    const urgencyFooter = document.getElementById('urgencyFooter');
    
    const reportCaseId = document.getElementById('reportCaseId');
    const reportTimestamp = document.getElementById('reportTimestamp');
    const diagnosticSummaryText = document.getElementById('diagnosticSummaryText');
    const pathologyBadge = document.getElementById('pathologyBadge');
    const clinicalDisclaimerText = document.getElementById('clinicalDisclaimerText');
    
    const medicationsContainer = document.getElementById('medicationsContainer');
    const specialistsContainer = document.getElementById('specialistsContainer');
    const nextStepsContainer = document.getElementById('nextStepsContainer');
    const printReportBtn = document.getElementById('printReportBtn');
    const organSelect = document.getElementById('organSelect');

    let currentFile = null;

    // --- Real-time Mask Opacity Slider ---

    if (opacitySlider) {
        opacitySlider.addEventListener('input', (e) => {
            const val = e.target.value;
            if (opacityValue) opacityValue.innerText = `${val}%`;
            if (maskOverlayImg) {
                maskOverlayImg.style.opacity = (val / 100).toString();
            }
        });
    }

    // --- Drag and Drop Logic ---
    uploadZone.addEventListener('click', () => fileInput.click());

    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('dragover');
    });

    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('dragover');
    });

    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    function handleFile(file) {
        if (!file.type.startsWith('image/') && !file.name.endsWith('.nii') && !file.name.endsWith('.nii.gz')) {
            alert('Please upload an image file (.png, .jpg) or a NIfTI volume (.nii, .nii.gz)');
            return;
        }
        currentFile = file;
        
        // Clear previous results
        maskImg.src = '';
        if (maskBgImg) maskBgImg.src = '';
        if (maskOverlayImg) maskOverlayImg.src = '';
        resOrgan.innerText = '--';
        resStatus.innerText = '--';
        
        if (file.name.endsWith('.nii') || file.name.endsWith('.nii.gz')) {
            // Preview placeholder for NIfTI
            originalImg.src = 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="100%" viewBox="0 0 100 100"><rect width="100" height="100" fill="%23334155"/><text x="50" y="50" font-family="Arial" font-size="8" fill="%2394a3b8" text-anchor="middle" dominant-baseline="middle">NIfTI Volume Selected</text><text x="50" y="60" font-family="Arial" font-size="6" fill="%2394a3b8" text-anchor="middle" dominant-baseline="middle">Click Analyze to Extract Slice</text></svg>';
            emptyState.style.display = 'none';
            resultsDisplay.style.display = 'block';
            analyzeBtn.disabled = false;
        } else {
            // Preview standard image
            const reader = new FileReader();
            reader.onload = (e) => {
                originalImg.src = e.target.result;
                if (maskBgImg) maskBgImg.src = e.target.result;
                emptyState.style.display = 'none';
                resultsDisplay.style.display = 'block';
                analyzeBtn.disabled = false;
            };
            reader.readAsDataURL(file);
        }
    }

    // --- API Request Logic ---
    analyzeBtn.addEventListener('click', async () => {
        if (!currentFile) return;

        const formData = new FormData();
        formData.append('file', currentFile);
        if (organSelect.value && organSelect.value !== 'auto') {
            formData.append('organ_hint', organSelect.value);
        }

        analyzeBtn.disabled = true;
        loadingOverlay.style.display = 'flex';

        try {
            const response = await fetch('/analyze', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const data = await response.json();
            
            // If the backend sent back an original slice (e.g. from NIfTI extraction), update it
            if (data.original_base64) {
                originalImg.src = `data:image/png;base64,${data.original_base64}`;
                if (maskBgImg) maskBgImg.src = `data:image/png;base64,${data.original_base64}`;
            } else if (originalImg.src && maskBgImg) {
                maskBgImg.src = originalImg.src;
            }

            // Update Mask & Real-Time Opacity Layer
            if (data.raw_overlay_base64 && maskOverlayImg) {
                maskOverlayImg.src = `data:image/png;base64,${data.raw_overlay_base64}`;
                const opacityVal = opacitySlider ? opacitySlider.value : 60;
                maskOverlayImg.style.opacity = (opacityVal / 100).toString();
                if (opacityControl) opacityControl.style.display = data.has_tumor ? 'flex' : 'none';
            } else if (data.mask_base64) {
                maskImg.src = `data:image/png;base64,${data.mask_base64}`;
                maskImg.style.display = 'block';
            }

            // Render Metrics & Status
            renderResults(data);

        } catch (error) {
            console.error('Error analyzing image:', error);
            alert('Error analyzing image. Please try again.');
        } finally {
            analyzeBtn.disabled = false;
            loadingOverlay.style.display = 'none';
        }
    });

    // --- Render Simplified Care Plan & Summary ---
    function renderResults(data) {
        const adv = data.clinical_advisory || {};
        
        // 0. Hospital Report Header
        if (reportCaseId && data.case_id) reportCaseId.innerText = data.case_id;
        if (reportTimestamp && data.scan_timestamp) reportTimestamp.innerText = data.scan_timestamp;

        // 1. Organ & Tumor Stats
        resOrgan.innerText = data.organ || 'Unknown';
        if (resOrganSub) {
            resOrganSub.innerText = adv.organ_display ? `${adv.organ_display} Scan` : 'AI Scan';
        }
        
        if (data.has_tumor) {
            resStatus.innerText = `Growth Found (${(data.tumor_confidence * 100).toFixed(0)}%)`;
            resStatus.className = 'card-title text-danger';
            statusFooter.innerHTML = '<i class="fa-solid fa-triangle-exclamation text-danger"></i> Needs Doctor Check';
        } else {
            resStatus.innerText = 'Clear / Normal';
            resStatus.className = 'card-title text-success';
            statusFooter.innerHTML = '<i class="fa-solid fa-circle-check text-success"></i> No Tumors Found';
        }

        // 2. Quantitative Metrics
        if (data.metrics && data.has_tumor) {
            resTumorArea.innerText = `${data.metrics.tumor_area_percentage}% of slice`;
            resPixelCount.innerText = `${data.metrics.tumor_pixel_count.toLocaleString()} pixels marked`;
        } else {
            resTumorArea.innerText = '0.0%';
            resPixelCount.innerText = '0 pixels';
        }

        // 3. Priority / Urgency
        if (adv.urgency_level) {
            resUrgency.innerText = adv.urgency_level;
            resUrgency.style.color = adv.urgency_color || '#e53935';
            urgencyFooter.innerHTML = `<i class="fa-solid fa-circle" style="color: ${adv.urgency_color || '#e53935'}; font-size: 10px;"></i> ${data.has_tumor ? 'Specialist Consultation' : 'Healthy Routine'}`;
        }

        // 4. Diagnostic Summary & Pathology
        if (diagnosticSummaryText) {
            const summaryHtml = `
                <div style="font-size: 15px; line-height: 1.7; color: #1e293b; margin-bottom: 12px;">
                    ${escapeHtml(adv.diagnostic_summary || '')}
                </div>
                ${adv.what_this_means ? `
                <div style="background: #f1f5f9; padding: 12px 16px; border-radius: 6px; font-size: 13px; color: #475569; line-height: 1.5; border-left: 3px solid #00bcd4;">
                    <strong>💡 In Simple Words:</strong> ${escapeHtml(adv.what_this_means)}
                </div>` : ''}
            `;
            diagnosticSummaryText.innerHTML = summaryHtml;
        }
        
        if (pathologyBadge) {
            pathologyBadge.innerText = adv.simple_title || adv.typical_pathology || 'Normal';
        }
        
        if (clinicalDisclaimerText) {
            clinicalDisclaimerText.innerText = adv.friendly_disclaimer || adv.clinical_disclaimer || '';
        }

        // 5. Doctors List (Who to visit)
        if (specialistsContainer) {
            specialistsContainer.innerHTML = '';
            const doctorsList = adv.doctors || adv.specialists || [];
            if (doctorsList.length > 0) {
                doctorsList.forEach(doc => {
                    const card = document.createElement('div');
                    card.className = 'spec-card';
                    card.innerHTML = `
                        <div class="spec-header">
                            <div class="spec-title"><i class="fa-solid fa-user-doctor" style="color: #8e24aa; margin-right: 6px;"></i> ${escapeHtml(doc.name || doc.title)}</div>
                            <div class="spec-dept"><i class="fa-solid fa-hospital" style="margin-right: 4px;"></i> ${escapeHtml(doc.department)}</div>
                        </div>
                        <div class="spec-focus">
                            <i class="fa-solid fa-circle-question"></i>
                            <span><strong>Why visit them:</strong> ${escapeHtml(doc.why_visit || doc.role || doc.focus)}</span>
                        </div>
                    `;
                    specialistsContainer.appendChild(card);
                });
            } else {
                specialistsContainer.innerHTML = '<p style="color: #64748b; font-size: 13px; padding: 10px;">Consult a family doctor or general physician for your regular health checkup.</p>';
            }
        }

        // 6. Medications List (Simple treatments)
        if (medicationsContainer) {
            medicationsContainer.innerHTML = '';
            const medsList = adv.medications || [];
            if (medsList.length > 0) {
                medsList.forEach(med => {
                    const card = document.createElement('div');
                    card.className = 'med-card';
                    card.innerHTML = `
                        <div class="med-header">
                            <span class="med-name"><i class="fa-solid fa-pills" style="color: #00bcd4; margin-right: 6px;"></i> ${escapeHtml(med.name)}</span>
                            <span class="badge badge-blue">${escapeHtml(med.type || med.class || 'Treatment')}</span>
                        </div>
                        <p class="med-purpose"><strong>What it does:</strong> ${escapeHtml(med.what_it_does || med.purpose)}</p>
                        ${med.simple_tip ? `
                        <div class="med-precaution" style="background: #f0fdf4; color: #166534; border-left-color: #22c55e;">
                            <i class="fa-solid fa-lightbulb" style="color: #22c55e;"></i>
                            <span><strong>Good to know:</strong> ${escapeHtml(med.simple_tip)}</span>
                        </div>` : ''}
                    `;
                    medicationsContainer.appendChild(card);
                });
            } else {
                medicationsContainer.innerHTML = '<p style="color: #64748b; font-size: 13px; padding: 10px;">No special cancer medicines needed for a normal scan.</p>';
            }
        }

        // 7. Simple Next Steps (1, 2, 3...)
        if (nextStepsContainer) {
            nextStepsContainer.innerHTML = '';
            const stepsList = adv.simple_steps || adv.next_steps || [];
            if (stepsList.length > 0) {
                stepsList.forEach((step, idx) => {
                    const li = document.createElement('li');
                    li.className = 'step-item';
                    li.innerHTML = `
                        <div style="background: #e0f2fe; color: #0284c7; width: 26px; height: 26px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 12px; flex-shrink: 0;">
                            ${idx + 1}
                        </div>
                        <span style="font-size: 14px; line-height: 1.5; color: #334155;">${escapeHtml(step)}</span>
                    `;
                    nextStepsContainer.appendChild(li);
                });
            }
        }
    }

    // Helper to sanitize HTML strings
    function escapeHtml(str) {
        if (!str) return '';
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }

    // Print / Export Report Handler
    if (printReportBtn) {
        printReportBtn.addEventListener('click', () => {
            window.print();
        });
    }
});


