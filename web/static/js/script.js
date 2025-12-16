// Chest X-ray Disease Detection System - JavaScript

// ========== GLOBAL VARIABLES ==========
let currentFilePath = null;
let uploadedImage = null;

// ========== UTILITY FUNCTIONS ==========
function showLoading(text = 'Processing...') {
    const overlay = document.getElementById('loading-overlay');
    const loadingText = document.getElementById('loading-text');
    loadingText.textContent = text;
    overlay.classList.add('active');
}

function hideLoading() {
    const overlay = document.getElementById('loading-overlay');
    overlay.classList.remove('active');
}

function showError(message) {
    alert('Error: ' + message);
}

function showSuccess(message) {
    alert('Success: ' + message);
}

function formatPercentage(value) {
    return (value * 100).toFixed(2) + '%';
}

async function loadAvailableModels() {
    try {
        const response = await fetch('/api/models/available');
        const data = await response.json();

        if (data.success) {
            // Populate classical model selectors
            const classicalSelect = document.getElementById('classical-model-select');
            const classicalTabSelect = document.getElementById('classical-tab-model-select');

            if (classicalSelect) classicalSelect.innerHTML = '';
            if (classicalTabSelect) classicalTabSelect.innerHTML = '';

            // Add classical models
            if (data.classical_models && data.classical_models.length > 0) {
                data.classical_models.forEach(modelType => {
                    const option = document.createElement('option');
                    option.value = modelType;
                    option.textContent = modelType.toUpperCase().replace('_', ' ');

                    if (classicalSelect) {
                        classicalSelect.appendChild(option.cloneNode(true));
                    }
                    if (classicalTabSelect) {
                        classicalTabSelect.appendChild(option.cloneNode(true));
                    }
                });
            }

            // Populate deep learning model selector
            const deepSelect = document.getElementById('deep-model-select');
            if (deepSelect) {
                deepSelect.innerHTML = '';

                if (data.deep_learning_models && data.deep_learning_models.length > 0) {
                    data.deep_learning_models.forEach(modelName => {
                        const option = document.createElement('option');
                        option.value = modelName;

                        // Format name nicely
                        let displayName = modelName
                            .replace('_', ' ')
                            .split(' ')
                            .map(word => word.charAt(0).toUpperCase() + word.slice(1))
                            .join(' ');

                        option.textContent = displayName;
                        deepSelect.appendChild(option);
                    });
                }
            }

            console.log('Loaded models - Classical:', data.classical_models, 'Deep:', data.deep_learning_models);
        }
    } catch (error) {
        console.error('Failed to load models:', error);
    }
}

// ========== TAB NAVIGATION ==========
document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        // Remove active class from all tabs and contents
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));

        // Add active class to clicked tab
        btn.classList.add('active');

        // Show corresponding content
        const tabName = btn.dataset.tab;
        document.getElementById(tabName + '-tab').classList.add('active');
    });
});

// ========== FILE UPLOAD ==========
const uploadArea = document.getElementById('upload-area');
const fileInput = document.getElementById('file-input');
const imagePreview = document.getElementById('image-preview');
const previewImg = document.getElementById('preview-img');
const imageInfo = document.getElementById('image-info');
const actionButtons = document.getElementById('action-buttons');

// Drag and drop
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('drag-over');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('drag-over');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) handleFileUpload(file);
});

// Click to upload
uploadArea.addEventListener('click', (e) => {
    // Only trigger if clicking the upload area itself, not the label
    if (e.target === uploadArea || (!e.target.closest('label') && uploadArea.contains(e.target))) {
        fileInput.click();
    }
});

fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) handleFileUpload(file);
});

async function handleFileUpload(file) {
    if (!file.type.match('image.*')) {
        showError('Please upload an image file');
        return;
    }

    showLoading('Uploading image...');

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            currentFilePath = data.filepath;
            uploadedImage = data;

            // Show preview
            const reader = new FileReader();
            reader.onload = (e) => {
                previewImg.src = e.target.result;
                imagePreview.style.display = 'block';
                actionButtons.style.display = 'flex';

                imageInfo.innerHTML = `
                    <div><strong>Filename:</strong> ${data.filename}</div>
                    <div><strong>Dimensions:</strong> ${data.width} x ${data.height}</div>
                `;

                // Enable buttons in other tabs
                enableButtons();
            };
            reader.readAsDataURL(file);
        } else {
            showError(data.error);
        }
    } catch (error) {
        showError('Upload failed: ' + error.message);
    } finally {
        hideLoading();
    }
}

function enableButtons() {
    document.getElementById('preprocess-btn').disabled = false;
    document.getElementById('classical-predict-btn').disabled = false;
    document.getElementById('deep-predict-btn').disabled = false;
    document.getElementById('gradcam-btn').disabled = false;
    document.getElementById('saliency-btn').disabled = false;
    document.getElementById('compare-models-btn').disabled = false;

    // Enable filter preset buttons
    document.getElementById('preset-medical').disabled = false;
    document.getElementById('preset-edge').disabled = false;
    document.getElementById('preset-denoise').disabled = false;
    document.getElementById('preset-minimal').disabled = false;
    document.getElementById('apply-custom-filters-btn').disabled = selectedFiltersList.length === 0;
}

// ========== PREDICTIONS ==========
document.getElementById('predict-btn').addEventListener('click', async () => {
    if (!currentFilePath) {
        showError('Please upload an image first');
        return;
    }

    showLoading('Running deep learning prediction...');

    try {
        const response = await fetch('/api/predict/deep', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filepath: currentFilePath })
        });

        const data = await response.json();

        if (data.success) {
            displayPredictionResults(data.results, 'Deep Learning');
            // Automatically generate Grad-CAM to show infected areas
            await generateGradCAMVisualization(data.results.predicted_class);
        } else {
            showError(data.error);
        }
    } catch (error) {
        showError('Prediction failed: ' + error.message);
    } finally {
        hideLoading();
    }
});

document.getElementById('predict-classical-btn').addEventListener('click', async () => {
    if (!currentFilePath) {
        showError('Please upload an image first');
        return;
    }

    // Get selected model type
    const modelType = document.getElementById('classical-model-select').value;

    showLoading(`Running ${modelType.toUpperCase()} prediction...`);

    try {
        const response = await fetch('/api/predict/classical', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                filepath: currentFilePath,
                model_type: modelType
            })
        });

        const data = await response.json();

        if (data.success) {
            displayPredictionResults(data.results, `Classical ML (${data.results.model_type.toUpperCase()})`);
        } else {
            showError(data.error);
        }
    } catch (error) {
        showError('Prediction failed: ' + error.message);
    } finally {
        hideLoading();
    }
});

function displayPredictionResults(results, modelName) {
    const resultsDiv = document.getElementById('prediction-results');
    const resultsContent = document.getElementById('results-content');

    const medicalInfo = results.medical_info || {};
    const severityColor = medicalInfo.color || '#6b7280';

    let html = `
        <div class="prediction-card">
            <h4><i class="fas fa-brain"></i> ${modelName} Prediction</h4>
            <div class="predicted-class" style="color: ${severityColor};">
                <i class="fas fa-check-circle"></i> ${results.predicted_class}
            </div>
            <div class="confidence">
                Confidence: <strong>${formatPercentage(results.confidence)}</strong>
            </div>
    `;

    // Add medical information if available
    if (medicalInfo.description) {
        html += `
            <div class="medical-details">
                <div class="medical-section">
                    <h5><i class="fas fa-info-circle"></i> Clinical Description</h5>
                    <p>${medicalInfo.description}</p>
                </div>
        `;

        if (medicalInfo.characteristics && medicalInfo.characteristics.length > 0) {
            html += `
                <div class="medical-section">
                    <h5><i class="fas fa-clipboard-list"></i> Key Characteristics</h5>
                    <ul class="characteristics-list">
            `;
            medicalInfo.characteristics.forEach(char => {
                html += `<li><i class="fas fa-check"></i> ${char}</li>`;
            });
            html += `
                    </ul>
                </div>
            `;
        }

        if (medicalInfo.severity) {
            html += `
                <div class="medical-section">
                    <h5><i class="fas fa-exclamation-triangle"></i> Severity Level</h5>
                    <p class="severity-badge" style="background-color: ${severityColor}20; color: ${severityColor};">
                        ${medicalInfo.severity}
                    </p>
                </div>
            `;
        }

        if (medicalInfo.treatment) {
            html += `
                <div class="medical-section">
                    <h5><i class="fas fa-pills"></i> Typical Treatment</h5>
                    <p>${medicalInfo.treatment}</p>
                </div>
            `;
        }

        if (medicalInfo.recommendation) {
            html += `
                <div class="medical-section recommendation">
                    <h5><i class="fas fa-user-md"></i> Medical Recommendation</h5>
                    <p><strong>${medicalInfo.recommendation}</strong></p>
                </div>
            `;
        }

        html += `</div>`; // Close medical-details
    }

    html += `
            <div id="gradcam-visualization" style="margin: 20px 0;"></div>
            <div class="probabilities">
                <h5>Class Probabilities:</h5>
    `;

    for (const [className, prob] of Object.entries(results.probabilities)) {
        html += `
            <div class="prob-item">
                <div class="prob-label">
                    <span>${className}</span>
                    <span>${formatPercentage(prob)}</span>
                </div>
                <div class="prob-bar">
                    <div class="prob-fill" style="width: ${prob * 100}%"></div>
                </div>
            </div>
        `;
    }

    html += `
            </div>
        </div>
    `;

    resultsContent.innerHTML = html;
    resultsDiv.style.display = 'block';
}

async function generateGradCAMVisualization(predictedClass) {
    if (!currentFilePath) return;

    try {
        const response = await fetch('/api/explain/gradcam', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                filepath: currentFilePath,
                target_class: predictedClass
            })
        });

        const data = await response.json();

        if (data.success) {
            const gradcamDiv = document.getElementById('gradcam-visualization');
            if (gradcamDiv) {
                gradcamDiv.innerHTML = `
                    <div class="gradcam-container">
                        <h5><i class="fas fa-map-marked-alt"></i> Infected Area Detection (Grad-CAM)</h5>
                        <p class="gradcam-description">Red areas indicate where the AI detected abnormalities:</p>
                        <img src="data:image/png;base64,${data.gradcam}" alt="Grad-CAM Visualization" style="max-width: 100%; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
                    </div>
                `;
            }
        }
    } catch (error) {
        console.error('Grad-CAM generation failed:', error);
        // Don't show error to user, just skip visualization
    }
}

async function generateGradCAMForContainer(predictedClass, containerId) {
    if (!currentFilePath) return;

    try {
        const response = await fetch('/api/explain/gradcam', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                filepath: currentFilePath,
                target_class: predictedClass
            })
        });

        const data = await response.json();

        if (data.success) {
            const container = document.getElementById(containerId);
            if (container) {
                // Find the prediction card and add Grad-CAM after confidence
                const predictionCard = container.querySelector('.prediction-card');
                if (predictionCard) {
                    const confidenceDiv = predictionCard.querySelector('.confidence');
                    if (confidenceDiv) {
                        const gradcamHtml = `
                            <div class="gradcam-container" style="margin: 1.5rem 0;">
                                <h5><i class="fas fa-map-marked-alt"></i> Infected Area Detection (Grad-CAM)</h5>
                                <p class="gradcam-description">Red areas indicate where the AI detected abnormalities:</p>
                                <img src="data:image/png;base64,${data.gradcam}" alt="Grad-CAM Visualization" style="max-width: 100%; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
                            </div>
                        `;
                        confidenceDiv.insertAdjacentHTML('afterend', gradcamHtml);
                    }
                }
            }
        }
    } catch (error) {
        console.error('Grad-CAM generation failed:', error);
        // Don't show error to user, just skip visualization
    }
}

// ========== PREPROCESSING ==========
document.getElementById('preprocess-btn').addEventListener('click', async () => {
    if (!currentFilePath) {
        showError('Please upload an image first');
        return;
    }

    const pipelineType = document.getElementById('pipeline-select').value;
    const saveResults = document.getElementById('save-pipeline-results').checked;

    showLoading(`Running ${pipelineType} pipeline...`);

    try {
        const response = await fetch('/api/preprocess', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                filepath: currentFilePath,
                pipeline: pipelineType,
                save: saveResults
            })
        });

        const data = await response.json();

        if (data.success) {
            displayPreprocessingResults(data.results, data.saved_paths);
            if (saveResults && data.saved_paths) {
                showSuccess(`Results saved! ${Object.keys(data.saved_paths).length} images saved to results folder.`);
            }
        } else {
            showError(data.error);
        }
    } catch (error) {
        showError('Preprocessing failed: ' + error.message);
    } finally {
        hideLoading();
    }
});

function displayPreprocessingResults(results, savedPaths) {
    const resultsDiv = document.getElementById('preprocessing-results');

    // Dynamic title mapping based on available results
    const titleMap = {
        'original': 'Original Image',
        'denoised': 'Denoised (Bilateral Filter)',
        'clahe': 'CLAHE Enhancement',
        'normalized': 'Intensity Normalized',
        'edges': 'Edge Detection',
        'lung_mask': 'Lung Segmentation',
        'median': 'Median Filter',
        'bilateral': 'Bilateral Filter',
        'nlm': 'Non-Local Means',
        'histogram_eq': 'Histogram Equalization',
        'gamma': 'Gamma Correction',
        'sobel': 'Sobel Edge Detection',
        'canny': 'Canny Edge Detection',
        'laplacian': 'Laplacian Edge Detection',
        'prewitt': 'Prewitt Edge Detection'
    };

    let html = '';
    for (const [key, value] of Object.entries(results)) {
        const title = titleMap[key] || key.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
        html += `
            <div class="result-item">
                <h4>${title}</h4>
                <img src="${value}" alt="${title}">
            </div>
        `;
    }

    resultsDiv.innerHTML = html;
}

// ========== CLASSICAL ML ==========
document.getElementById('classical-predict-btn').addEventListener('click', async () => {
    if (!currentFilePath) {
        showError('Please upload an image first');
        return;
    }

    // Get selected model from the classical tab
    const modelType = document.getElementById('classical-tab-model-select').value;

    showLoading(`Classifying with ${modelType.toUpperCase()}...`);

    try {
        const response = await fetch('/api/predict/classical', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                filepath: currentFilePath,
                model_type: modelType
            })
        });

        const data = await response.json();

        if (data.success) {
            displayDetailedResults(data.results, 'classical-results');
        } else {
            showError(data.error);
        }
    } catch (error) {
        showError('Classification failed: ' + error.message);
    } finally {
        hideLoading();
    }
});

// ========== DEEP LEARNING ==========
document.getElementById('deep-predict-btn').addEventListener('click', async () => {
    if (!currentFilePath) {
        showError('Please upload an image first');
        return;
    }

    const selectedModel = document.getElementById('deep-model-select').value;
    showLoading(`Classifying with ${selectedModel}...`);

    try {
        const response = await fetch('/api/predict/deep', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                filepath: currentFilePath,
                model_name: selectedModel
            })
        });

        const data = await response.json();

        if (data.success) {
            displayDetailedResults(data.results, 'deep-results');
            // Also generate Grad-CAM for deep learning tab
            await generateGradCAMForContainer(data.results.predicted_class, 'deep-results');
        } else {
            showError(data.error);
        }
    } catch (error) {
        showError('Classification failed: ' + error.message);
    } finally {
        hideLoading();
    }
});

function displayDetailedResults(results, containerId) {
    const container = document.getElementById(containerId);
    const medicalInfo = results.medical_info || {};
    const severityColor = medicalInfo.color || '#6b7280';

    let html = `
        <div class="prediction-card">
            <div class="predicted-class" style="color: ${severityColor};">
                <i class="fas fa-check-circle"></i> ${results.predicted_class}
            </div>
            <div class="confidence">
                Confidence: <strong>${formatPercentage(results.confidence)}</strong>
            </div>
    `;

    // Add medical information if available
    if (medicalInfo.description) {
        html += `
            <div class="medical-details">
                <div class="medical-section">
                    <h5><i class="fas fa-info-circle"></i> Clinical Description</h5>
                    <p>${medicalInfo.description}</p>
                </div>
        `;

        if (medicalInfo.characteristics && medicalInfo.characteristics.length > 0) {
            html += `
                <div class="medical-section">
                    <h5><i class="fas fa-clipboard-list"></i> Key Characteristics</h5>
                    <ul class="characteristics-list">
            `;
            medicalInfo.characteristics.forEach(char => {
                html += `<li><i class="fas fa-check"></i> ${char}</li>`;
            });
            html += `
                    </ul>
                </div>
            `;
        }

        if (medicalInfo.severity) {
            html += `
                <div class="medical-section">
                    <h5><i class="fas fa-exclamation-triangle"></i> Severity Level</h5>
                    <p class="severity-badge" style="background-color: ${severityColor}20; color: ${severityColor};">
                        ${medicalInfo.severity}
                    </p>
                </div>
            `;
        }

        if (medicalInfo.treatment) {
            html += `
                <div class="medical-section">
                    <h5><i class="fas fa-pills"></i> Typical Treatment</h5>
                    <p>${medicalInfo.treatment}</p>
                </div>
            `;
        }

        if (medicalInfo.recommendation) {
            html += `
                <div class="medical-section recommendation">
                    <h5><i class="fas fa-user-md"></i> Medical Recommendation</h5>
                    <p><strong>${medicalInfo.recommendation}</strong></p>
                </div>
            `;
        }

        html += `</div>`; // Close medical-details
    }

    html += `
            <div class="probabilities">
                <h5>Class Probabilities:</h5>
    `;

    for (const [className, prob] of Object.entries(results.probabilities)) {
        html += `
            <div class="prob-item">
                <div class="prob-label">
                    <span>${className}</span>
                    <span>${formatPercentage(prob)}</span>
                </div>
                <div class="prob-bar">
                    <div class="prob-fill" style="width: ${prob * 100}%"></div>
                </div>
            </div>
        `;
    }

    html += `
            </div>
        </div>
    `;

    container.innerHTML = html;
}

// ========== EXPLAINABILITY ==========
document.getElementById('gradcam-btn').addEventListener('click', async () => {
    if (!currentFilePath) {
        showError('Please upload an image first');
        return;
    }

    showLoading('Generating Grad-CAM visualization...');

    try {
        const response = await fetch('/api/explain/gradcam', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filepath: currentFilePath })
        });

        const data = await response.json();

        if (data.success) {
            const title = data.target_class ?
                `Grad-CAM Heatmap - Target: ${data.target_class}` :
                'Grad-CAM Heatmap';
            const description = 'Red/hot areas show regions the model focused on for its prediction';
            displayExplainabilityWithDesc(title, data.gradcam, description);
        } else {
            showError(data.error);
        }
    } catch (error) {
        showError('Grad-CAM generation failed: ' + error.message);
    } finally {
        hideLoading();
    }
});

document.getElementById('saliency-btn').addEventListener('click', async () => {
    if (!currentFilePath) {
        showError('Please upload an image first');
        return;
    }

    showLoading('Generating saliency map...');

    try {
        const response = await fetch('/api/explain/saliency', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filepath: currentFilePath })
        });

        const data = await response.json();

        if (data.success) {
            const title = data.target_class ?
                `Saliency Map - Target: ${data.target_class}` :
                'Saliency Map';
            const description = 'Brighter areas indicate regions that strongly influence the model\'s prediction';
            displayExplainabilityWithDesc(title, data.saliency, description);
        } else {
            showError(data.error);
        }
    } catch (error) {
        showError('Saliency map generation failed: ' + error.message);
    } finally {
        hideLoading();
    }
});

function displayExplainability(title, imageData) {
    const resultsDiv = document.getElementById('explainability-results');

    const html = `
        <div class="result-item">
            <h4>${title}</h4>
            <p style="color: #64748b; margin: 0.5rem 0;">Brighter areas indicate regions that strongly influence the model's prediction</p>
            <img src="${imageData}" alt="${title}" style="max-width: 100%; border-radius: 8px;">
        </div>
    `;

    resultsDiv.innerHTML = html;
}

function displayExplainabilityWithDesc(title, imageData, description) {
    const resultsDiv = document.getElementById('explainability-results');

    const html = `
        <div class="result-item">
            <h4>${title}</h4>
            <p style="color: #64748b; margin: 0.5rem 0;">${description}</p>
            <img src="${imageData}" alt="${title}" style="max-width: 100%; border-radius: 8px;">
        </div>
    `;

    resultsDiv.innerHTML = html;
}

// ========== MODEL COMPARISON ==========
document.getElementById('compare-btn').addEventListener('click', compareModels);
document.getElementById('compare-models-btn').addEventListener('click', compareModels);

async function compareModels() {
    if (!currentFilePath) {
        showError('Please upload an image first');
        return;
    }

    showLoading('Comparing models...');

    try {
        const response = await fetch('/api/compare', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filepath: currentFilePath })
        });

        const data = await response.json();

        if (data.success) {
            displayComparison(data.results);
        } else {
            showError(data.error);
        }
    } catch (error) {
        showError('Comparison failed: ' + error.message);
    } finally {
        hideLoading();
    }
}

function displayComparison(results) {
    const compareResults = document.getElementById('compare-results');

    let html = '';

    if (results.classical && !results.classical.error) {
        html += `
            <div class="model-result">
                <h3><i class="fas fa-chart-bar"></i> Classical ML</h3>
                <div class="predicted-class">${results.classical.predicted_class}</div>
                <div class="confidence">Confidence: ${formatPercentage(results.classical.confidence)}</div>
                <div class="probabilities">
        `;
        for (const [className, prob] of Object.entries(results.classical.probabilities)) {
            html += `
                <div class="prob-item">
                    <div class="prob-label">
                        <span>${className}</span>
                        <span>${formatPercentage(prob)}</span>
                    </div>
                    <div class="prob-bar">
                        <div class="prob-fill" style="width: ${prob * 100}%"></div>
                    </div>
                </div>
            `;
        }
        html += `</div></div>`;
    }

    if (results.deep && !results.deep.error) {
        html += `
            <div class="model-result">
                <h3><i class="fas fa-brain"></i> Deep Learning</h3>
                <div class="predicted-class">${results.deep.predicted_class}</div>
                <div class="confidence">Confidence: ${formatPercentage(results.deep.confidence)}</div>
                <div class="probabilities">
        `;
        for (const [className, prob] of Object.entries(results.deep.probabilities)) {
            html += `
                <div class="prob-item">
                    <div class="prob-label">
                        <span>${className}</span>
                        <span>${formatPercentage(prob)}</span>
                    </div>
                    <div class="prob-bar">
                        <div class="prob-fill" style="width: ${prob * 100}%"></div>
                    </div>
                </div>
            `;
        }
        html += `</div></div>`;
    }

    compareResults.innerHTML = html;
}

// ========== DATASET STATISTICS ==========
async function loadDatasetStats() {
    try {
        const response = await fetch('/api/dataset/stats');
        const data = await response.json();

        if (data.success) {
            const statsDiv = document.getElementById('dataset-stats');

            let html = '<h4>Dataset Distribution:</h4>';
            html += '<table style="width: 100%; margin-top: 1rem; border-collapse: collapse;">';
            html += '<tr><th style="text-align: left; padding: 0.5rem; border-bottom: 2px solid #e5e7eb;">Class</th>';
            html += '<th style="text-align: center; padding: 0.5rem; border-bottom: 2px solid #e5e7eb;">Train</th>';
            html += '<th style="text-align: center; padding: 0.5rem; border-bottom: 2px solid #e5e7eb;">Test</th></tr>';

            for (const className in data.statistics.train) {
                const trainCount = data.statistics.train[className] || 0;
                const testCount = data.statistics.test[className] || 0;
                html += `<tr>
                    <td style="padding: 0.5rem; border-bottom: 1px solid #e5e7eb;">${className}</td>
                    <td style="text-align: center; padding: 0.5rem; border-bottom: 1px solid #e5e7eb;">${trainCount}</td>
                    <td style="text-align: center; padding: 0.5rem; border-bottom: 1px solid #e5e7eb;">${testCount}</td>
                </tr>`;
            }

            html += '</table>';
            statsDiv.innerHTML = html;
        }
    } catch (error) {
        console.error('Failed to load dataset stats:', error);
    }
}

// ========== CUSTOM FILTERS ==========
let availableFilters = {};
let selectedFiltersList = [];

// Load available filters
async function loadAvailableFilters() {
    try {
        const response = await fetch('/api/filters/available');
        const data = await response.json();

        if (data.success) {
            availableFilters = data.filters;

            // Populate filter select dropdown
            const filterSelect = document.getElementById('filter-select');
            filterSelect.innerHTML = '<option value="">-- Select a filter --</option>';

            for (const filterType in availableFilters) {
                const filter = availableFilters[filterType];
                const option = document.createElement('option');
                option.value = filterType;
                option.textContent = filter.name;
                filterSelect.appendChild(option);
            }
        }
    } catch (error) {
        console.error('Failed to load filters:', error);
    }
}

// Add filter to pipeline
document.getElementById('add-filter-btn')?.addEventListener('click', () => {
    const filterSelect = document.getElementById('filter-select');
    const filterType = filterSelect.value;

    if (!filterType) {
        return;
    }

    const filter = availableFilters[filterType];

    // Build parameter inputs
    const params = {};
    const paramInputs = [];

    for (const paramName in filter.parameters) {
        const param = filter.parameters[paramName];

        // Use default value
        if (param.default !== undefined) {
            params[paramName] = param.default;
        }
    }

    // Add to selected filters
    selectedFiltersList.push({
        type: filterType,
        params: params
    });

    updateFilterList();
    filterSelect.value = '';
});

// Update filter list display
function updateFilterList() {
    const filterList = document.getElementById('filter-list');

    if (selectedFiltersList.length === 0) {
        filterList.innerHTML = '<p class="empty-message">No filters selected. Add filters to build your pipeline.</p>';
        document.getElementById('apply-custom-filters-btn').disabled = !currentFilePath;
        return;
    }

    let html = '<div class="filter-pipeline">';

    selectedFiltersList.forEach((filter, index) => {
        const filterInfo = availableFilters[filter.type];
        const paramStr = Object.keys(filter.params).length > 0
            ? Object.entries(filter.params).map(([k, v]) => `${k}=${v}`).join(', ')
            : 'defaults';

        html += `
            <div class="filter-item">
                <div class="filter-info">
                    <strong>${index + 1}. ${filterInfo.name}</strong>
                    <small>${paramStr}</small>
                </div>
                <button class="btn-remove" onclick="removeFilter(${index})">
                    <i class="fas fa-times"></i>
                </button>
            </div>
        `;

        if (index < selectedFiltersList.length - 1) {
            html += '<div class="filter-arrow">→</div>';
        }
    });

    html += '</div>';
    filterList.innerHTML = html;

    document.getElementById('apply-custom-filters-btn').disabled = !currentFilePath;
}

// Remove filter from pipeline
function removeFilter(index) {
    selectedFiltersList.splice(index, 1);
    updateFilterList();
}

// Clear all filters
document.getElementById('clear-filters-btn')?.addEventListener('click', () => {
    selectedFiltersList = [];
    updateFilterList();
});

// Apply custom filters
document.getElementById('apply-custom-filters-btn')?.addEventListener('click', async () => {
    if (!currentFilePath || selectedFiltersList.length === 0) {
        showError('Please upload an image and add filters');
        return;
    }

    showLoading('Applying custom filter pipeline...');

    try {
        const response = await fetch('/api/filters/apply', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                filepath: currentFilePath,
                filters: selectedFiltersList
            })
        });

        const data = await response.json();

        if (data.success) {
            displayFilterResults(data);
        } else {
            showError(data.error || 'Failed to apply filters');
        }
    } catch (error) {
        showError('Error applying filters: ' + error.message);
    } finally {
        hideLoading();
    }
});

// Apply preset filters
async function applyPreset(presetName) {
    if (!currentFilePath) {
        showError('Please upload an image first');
        return;
    }

    showLoading(`Applying ${presetName} preset...`);

    try {
        const response = await fetch(`/api/filters/preset/${presetName}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filepath: currentFilePath })
        });

        const data = await response.json();

        if (data.success) {
            displayFilterResults(data);
        } else {
            showError(data.error || 'Failed to apply preset');
        }
    } catch (error) {
        showError('Error applying preset: ' + error.message);
    } finally {
        hideLoading();
    }
}

// Display filter results
function displayFilterResults(data) {
    const resultsDiv = document.getElementById('filter-results');

    let html = '<div class="results-card">';
    html += '<h3><i class="fas fa-check-circle"></i> Filter Results</h3>';

    // Show comparison
    if (data.comparison) {
        html += `<img src="${data.comparison}" alt="Comparison" style="width: 100%; max-width: 800px; margin: 1rem 0;">`;
    }

    // Show metrics
    if (data.metrics) {
        html += '<div class="metrics-grid">';
        if (data.metrics.psnr) {
            html += `<div class="metric-card"><strong>PSNR:</strong> ${data.metrics.psnr.toFixed(2)} dB</div>`;
        }
        if (data.metrics.ssim) {
            html += `<div class="metric-card"><strong>SSIM:</strong> ${data.metrics.ssim.toFixed(4)}</div>`;
        }
        html += '</div>';
    }

    // Show pipeline info
    if (data.pipeline) {
        html += `<p><strong>Pipeline:</strong> ${data.pipeline}</p>`;
    } else if (data.preset) {
        html += `<p><strong>Preset:</strong> ${data.preset}</p>`;
    }

    html += '</div>';
    resultsDiv.innerHTML = html;
}

// Preset button event listeners
document.getElementById('preset-medical')?.addEventListener('click', () => applyPreset('medical'));
document.getElementById('preset-edge')?.addEventListener('click', () => applyPreset('edge'));
document.getElementById('preset-denoise')?.addEventListener('click', () => applyPreset('denoise'));
document.getElementById('preset-minimal')?.addEventListener('click', () => applyPreset('minimal'));

// ========== RESULTS GALLERY ==========
let allGalleryImages = [];

async function loadGallery() {
    try {
        const response = await fetch('/api/results/images');
        const data = await response.json();

        if (data.success) {
            allGalleryImages = data.images;
            displayGallery(allGalleryImages);
        } else {
            document.getElementById('gallery-grid').innerHTML =
                `<p style="text-align: center; color: #ef4444;">Failed to load images: ${data.error}</p>`;
        }
    } catch (error) {
        document.getElementById('gallery-grid').innerHTML =
            `<p style="text-align: center; color: #ef4444;">Error loading gallery: ${error.message}</p>`;
    }
}

function displayGallery(images) {
    const grid = document.getElementById('gallery-grid');

    if (images.length === 0) {
        grid.innerHTML = '<p style="text-align: center; color: #6b7280; padding: 2rem;">No images found in results folder.</p>';
        return;
    }

    grid.innerHTML = images.map(img => `
        <div class="gallery-item" onclick="openGalleryModal('${img.path}')">
            <img src="${img.url}" alt="${img.name}" loading="lazy">
            <div class="gallery-item-info">
                <div class="gallery-item-name">${img.name}</div>
                <div class="gallery-item-meta">
                    <i class="fas fa-calendar"></i> ${img.date || 'N/A'}
                </div>
            </div>
        </div>
    `).join('');
}

function filterGallery() {
    const filter = document.getElementById('gallery-filter').value;

    if (filter === 'all') {
        displayGallery(allGalleryImages);
        return;
    }

    const filtered = allGalleryImages.filter(img => {
        const name = img.name.toLowerCase();
        switch (filter) {
            case 'confusion': return name.includes('confusion');
            case 'roc': return name.includes('roc');
            case 'comparison': return name.includes('comparison');
            case 'gradcam': return name.includes('gradcam') || name.includes('grad_cam');
            default: return !name.includes('confusion') && !name.includes('roc') &&
                !name.includes('comparison') && !name.includes('gradcam');
        }
    });

    displayGallery(filtered);
}

function openGalleryModal(imagePath) {
    const modal = document.getElementById('gallery-modal');
    const modalImg = document.getElementById('gallery-modal-img');
    modal.classList.add('active');
    modalImg.src = imagePath;
}

function closeGalleryModal() {
    document.getElementById('gallery-modal').classList.remove('active');
}

// Gallery event listeners
document.getElementById('refresh-gallery-btn')?.addEventListener('click', loadGallery);
document.getElementById('gallery-filter')?.addEventListener('change', filterGallery);

// ========== INITIALIZATION ==========
document.addEventListener('DOMContentLoaded', () => {
    console.log('Chest X-ray Disease Detection System initialized');

    // Load dataset statistics
    loadDatasetStats();

    // Load available filters
    loadAvailableFilters();

    // Load available models and populate dropdown
    loadAvailableModels();

    // Load gallery when tab is opened
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            if (btn.dataset.tab === 'results-gallery') {
                loadGallery();
            }
        });
    });

    // Check health
    fetch('/api/health')
        .then(res => res.json())
        .then(data => {
            console.log('System health:', data);
        })
        .catch(err => {
            console.error('Health check failed:', err);
        });
});
