/**
 * TextLens — Interactive Client Engine
 * Dark-First Theme System, Live History Search, Filter & Multi-Sort,
 * AJAX Clear History & Deletion, Accessible Modals, 7 User Preferences,
 * Synthesized Audio Alerts, and Interactive Accordion Engine.
 */

document.addEventListener('DOMContentLoaded', () => {
    initThemeAndPreferences();
    initMobileNav();
    initTextCounters();
    initPasteButton();
    initDragAndDrop();
    initPassageFilters();
    initCustomModals();
    initClearHistoryHandlers();
    initHistorySearchAndFilters();
    initSettingsForm();
    initFaqAccordion();
});

// -------------------------------------------------------------
// 1. Theme & Personalization Controller (Verso Design System)
// -------------------------------------------------------------
function switchThemeWithTransition(nextTheme) {
    document.documentElement.classList.add('theme-transition');
    applyTheme(nextTheme);
    localStorage.setItem('textlens_theme', nextTheme);
    setTimeout(() => {
        document.documentElement.classList.remove('theme-transition');
    }, 300);
}

function initThemeAndPreferences() {
    // Inject Dynamic High Contrast & Focus Styles if not present
    ensureDynamicPreferenceStyles();

    // 1. Theme
    const savedTheme = localStorage.getItem('textlens_theme');
    applyTheme(savedTheme);

    // 2. Font Size
    const savedFontSize = localStorage.getItem('textlens_font_size') || 'standard';
    document.documentElement.setAttribute('data-font-size', savedFontSize);

    // 3. Layout Density
    const savedLayout = localStorage.getItem('textlens_layout') || 'comfortable';
    document.documentElement.setAttribute('data-layout', savedLayout);

    // 4. Reduced Motion
    const savedReducedMotion = localStorage.getItem('textlens_reduced_motion') || 'false';
    document.documentElement.setAttribute('data-reduced-motion', savedReducedMotion);

    // 5. High Contrast
    const savedHighContrast = localStorage.getItem('textlens_high_contrast') || 'false';
    document.documentElement.setAttribute('data-contrast', savedHighContrast === 'true' ? 'high' : 'normal');

    // 6. Keyboard Focus Rings
    const savedFocusRings = localStorage.getItem('textlens_focus_rings') || 'true';
    document.documentElement.setAttribute('data-focus-rings', savedFocusRings);

    // Global theme toggle button in navbar
    const toggleBtn = document.getElementById('global-theme-toggle');
    if (toggleBtn) {
        toggleBtn.addEventListener('click', () => {
            const current = document.documentElement.getAttribute('data-theme') || 'dark';
            const next = current === 'dark' ? 'light' : 'dark';
            switchThemeWithTransition(next);
            showToast(`Switched to ${next === 'dark' ? 'Dark' : 'Light'} theme`, 'info', 2500);

            // Also update theme select if user is on settings page
            const themeSelect = document.getElementById('setting-theme');
            if (themeSelect) themeSelect.value = next;
        });
    }

    // System theme listener only if user explicitly selected 'system'
    if (window.matchMedia) {
        window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
            const current = localStorage.getItem('textlens_theme');
            if (current === 'system') {
                applyTheme('system');
            }
        });
    }
}

function applyTheme(theme) {
    let effectiveTheme = theme || 'dark';
    if (effectiveTheme === 'system') {
        effectiveTheme = (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) ? 'dark' : 'light';
    } else if (effectiveTheme !== 'dark' && effectiveTheme !== 'light') {
        effectiveTheme = 'dark';
    }
    document.documentElement.setAttribute('data-theme', effectiveTheme);
    document.documentElement.style.backgroundColor = effectiveTheme === 'dark' ? '#07060A' : '#F8FAFC';
    document.documentElement.style.color = effectiveTheme === 'dark' ? '#F8FAFC' : '#0F172A';

    const iconSpan = document.getElementById('theme-toggle-icon');
    const textSpan = document.getElementById('theme-toggle-text');
    if (iconSpan && textSpan) {
        if (effectiveTheme === 'dark') {
            iconSpan.innerHTML = '🌙';
            textSpan.textContent = 'Dark';
        } else {
            iconSpan.innerHTML = '☀️';
            textSpan.textContent = 'Light';
        }
    }

    // Synchronize settings select dropdown if present
    const themeSelect = document.getElementById('setting-theme');
    if (themeSelect && themeSelect.value !== theme && (theme === 'light' || theme === 'dark' || theme === 'system')) {
        themeSelect.value = theme;
    }
}

function ensureDynamicPreferenceStyles() {
    if (document.getElementById('textlens-dynamic-pref-styles')) return;

    const styleEl = document.createElement('style');
    styleEl.id = 'textlens-dynamic-pref-styles';
    styleEl.textContent = `
        /* High Contrast Enhancements */
        [data-contrast="high"] {
            --border-subtle: #777777 !important;
            --border-strong: #010101 !important;
            --text-secondary: #222222 !important;
            --text-muted: #444444 !important;
        }
        [data-theme="dark"][data-contrast="high"] {
            --border-subtle: #888888 !important;
            --border-strong: #FFFFFF !important;
            --text-secondary: #DDDDDD !important;
            --text-muted: #BBBBBB !important;
        }
        [data-contrast="high"] .card,
        [data-contrast="high"] .data-table,
        [data-contrast="high"] .stat-box {
            border-width: 2px !important;
        }
        /* Enhanced Focus Rings */
        [data-focus-rings="true"] a:focus-visible,
        [data-focus-rings="true"] button:focus-visible,
        [data-focus-rings="true"] input:focus-visible,
        [data-focus-rings="true"] select:focus-visible,
        [data-focus-rings="true"] textarea:focus-visible {
            outline: 3px solid var(--brand-navy) !important;
            outline-offset: 2px !important;
        }
        /* Reduced Motion */
        [data-reduced-motion="true"] *,
        [data-reduced-motion="true"] *::before,
        [data-reduced-motion="true"] *::after {
            animation-duration: 0.001ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: 0.001ms !important;
        }
    `;
    document.head.appendChild(styleEl);
}

// -------------------------------------------------------------
// 2. Synthesized Web Audio Tone Engine (Zero Audio File Deps)
// -------------------------------------------------------------
function playAudioTone(type = 'success') {
    try {
        const AudioContext = window.AudioContext || window.webkitAudioContext;
        if (!AudioContext) return;
        const ctx = new AudioContext();
        if (ctx.state === 'suspended') {
            ctx.resume();
        }

        if (type === 'success' || type === 'complete') {
            // Pleasant harmonic rising arpeggio (C5 -> E5 -> G5)
            const freqs = [523.25, 659.25, 783.99];
            freqs.forEach((freq, idx) => {
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.type = 'sine';
                osc.frequency.value = freq;
                gain.gain.setValueAtTime(0.06, ctx.currentTime + idx * 0.07);
                gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + idx * 0.07 + 0.32);
                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start(ctx.currentTime + idx * 0.07);
                osc.stop(ctx.currentTime + idx * 0.07 + 0.35);
            });
        } else if (type === 'warning' || type === 'error') {
            // Gentle two-tone warning
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = 'triangle';
            osc.frequency.setValueAtTime(440, ctx.currentTime);
            osc.frequency.setValueAtTime(349.23, ctx.currentTime + 0.12);
            gain.gain.setValueAtTime(0.1, ctx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.3);
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start(ctx.currentTime);
            osc.stop(ctx.currentTime + 0.32);
        }
    } catch (e) {
        // AudioContext not permitted or unsupported; silently ignore
    }
}

// -------------------------------------------------------------
// 3. Mobile Navigation Toggle
// -------------------------------------------------------------
function initMobileNav() {
    const toggleBtn = document.querySelector('.mobile-menu-toggle');
    const navMenu = document.querySelector('.nav-menu');
    if (toggleBtn && navMenu) {
        toggleBtn.addEventListener('click', () => {
            navMenu.classList.toggle('open');
        });
    }
}

// -------------------------------------------------------------
// 4. Custom Toast Notification Engine
// -------------------------------------------------------------
function showToast(message, type = 'info', duration = null) {
    if (duration === null) {
        const userDur = parseInt(localStorage.getItem('textlens_toast_duration'), 10);
        duration = (!isNaN(userDur) && userDur > 0) ? userDur : 3500;
    }

    // Play audio alert if enabled
    if (localStorage.getItem('textlens_audio_alerts') === 'true') {
        if (type === 'success') playAudioTone('success');
        else if (type === 'error' || type === 'danger' || type === 'warning') playAudioTone('warning');
    }

    let container = document.getElementById('toast-container');
    if (!container) {
        container = document.createElement('div');
        container.id = 'toast-container';
        document.body.appendChild(container);
    }

    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    
    let icon = 'ℹ️';
    if (type === 'success') icon = '✓';
    else if (type === 'error' || type === 'danger') icon = '✕';
    else if (type === 'warning') icon = '⚠️';

    toast.innerHTML = `
        <div style="display: flex; align-items: center; gap: 10px;">
            <span style="font-weight: 800; font-size: 15px;">${icon}</span>
            <span style="font-size: 14px; line-height: 1.4;">${message}</span>
        </div>
        <button type="button" aria-label="Close" style="background: none; border: none; color: inherit; cursor: pointer; font-size: 18px; opacity: 0.6; padding: 0 4px;">&times;</button>
    `;

    const closeBtn = toast.querySelector('button');
    closeBtn.addEventListener('click', () => toast.remove());

    container.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transition = 'opacity 0.25s ease';
        setTimeout(() => toast.remove(), 250);
    }, duration);
}

// -------------------------------------------------------------
// 5. Custom Confirmation Modal Engine
// -------------------------------------------------------------
let pendingConfirmCallback = null;

function initCustomModals() {
    let backdrop = document.getElementById('custom-confirm-modal');
    if (!backdrop) {
        backdrop = document.createElement('div');
        backdrop.id = 'custom-confirm-modal';
        backdrop.className = 'modal-backdrop';
        backdrop.innerHTML = `
            <div class="modal-dialog">
                <h3 id="modal-title" style="font-size: 20px; font-weight: 700; margin-bottom: 12px; color: var(--text-primary);">Confirmation</h3>
                <p id="modal-message" style="font-size: 15px; color: var(--text-secondary); margin-bottom: 24px; line-height: 1.6;">Are you sure you want to proceed?</p>
                <div style="display: flex; justify-content: flex-end; gap: 12px;">
                    <button type="button" id="modal-cancel-btn" class="btn btn-secondary" style="padding: 9px 20px;">Cancel</button>
                    <button type="button" id="modal-confirm-btn" class="btn btn-danger" style="padding: 9px 20px;">Confirm</button>
                </div>
            </div>
        `;
        document.body.appendChild(backdrop);
    }

    const cancelBtn = document.getElementById('modal-cancel-btn');
    const confirmBtn = document.getElementById('modal-confirm-btn');

    const closeModal = () => {
        backdrop.style.display = 'none';
        pendingConfirmCallback = null;
    };

    if (cancelBtn) cancelBtn.addEventListener('click', closeModal);

    if (confirmBtn) {
        confirmBtn.addEventListener('click', () => {
            backdrop.style.display = 'none';
            if (typeof pendingConfirmCallback === 'function') {
                pendingConfirmCallback();
            }
            pendingConfirmCallback = null;
        });
    }

    // Close on backdrop click outside modal-dialog
    backdrop.addEventListener('click', (e) => {
        if (e.target === backdrop) closeModal();
    });

    // Keyboard accessibility: Escape to cancel, Enter to confirm
    document.addEventListener('keydown', (e) => {
        if (backdrop.style.display === 'flex') {
            if (e.key === 'Escape') closeModal();
            else if (e.key === 'Enter') {
                e.preventDefault();
                confirmBtn.click();
            }
        }
    });

    // Generic [data-confirm] handler
    document.querySelectorAll('[data-confirm]').forEach(el => {
        el.addEventListener('click', (e) => {
            if (el.id === 'clear-history-btn' || el.classList.contains('clear-history-action')) {
                return;
            }
            e.preventDefault();
            const message = el.getAttribute('data-confirm') || 'Are you sure you want to proceed?';
            const title = el.getAttribute('data-confirm-title') || 'Confirm Action';
            const confirmBtnText = el.getAttribute('data-confirm-text') || 'Confirm';

            showConfirmModal({
                title: title,
                message: message,
                confirmText: confirmBtnText,
                onConfirm: () => {
                    if (el.tagName === 'FORM') {
                        el.submit();
                    } else if (el.closest('form')) {
                        el.closest('form').submit();
                    } else if (el.href) {
                        window.location.href = el.href;
                    }
                }
            });
        });
    });
}

function showConfirmModal({ title, message, confirmText = 'Confirm', cancelText = 'Cancel', onConfirm }) {
    const backdrop = document.getElementById('custom-confirm-modal');
    if (backdrop) {
        const titleEl = document.getElementById('modal-title');
        const msgEl = document.getElementById('modal-message');
        const confirmBtn = document.getElementById('modal-confirm-btn');
        const cancelBtn = document.getElementById('modal-cancel-btn');

        if (titleEl) titleEl.textContent = title || 'Confirmation Required';
        if (msgEl) msgEl.textContent = message || 'Are you sure you want to proceed?';
        if (confirmBtn) confirmBtn.textContent = confirmText;
        if (cancelBtn) cancelBtn.textContent = cancelText;

        pendingConfirmCallback = onConfirm;
        backdrop.style.display = 'flex';
        confirmBtn.focus();
    }
}

// -------------------------------------------------------------
// 6. Clear History & Record Deletion Handlers (In-Place AJAX)
// -------------------------------------------------------------
function initClearHistoryHandlers() {
    const clearButtons = document.querySelectorAll('#clear-history-btn, .clear-history-action');
    
    clearButtons.forEach(btn => {
        btn.addEventListener('click', (e) => {
            e.preventDefault();

            showConfirmModal({
                title: 'Clear Analysis History',
                message: 'Are you sure you want to clear your entire analysis audit history? All logged records and temporary report artifacts will be permanently purged.',
                confirmText: 'Clear All History',
                cancelText: 'Cancel',
                onConfirm: async () => {
                    btn.disabled = true;
                    const originalText = btn.innerHTML;
                    btn.innerHTML = 'Clearing records...';

                    try {
                        const response = await fetch('/history/clear', {
                            method: 'POST',
                            headers: {
                                'Accept': 'application/json',
                                'X-Requested-With': 'XMLHttpRequest'
                            }
                        });

                        const data = await response.json().catch(() => ({}));

                        if (response.ok && (data.success || response.redirected || response.status === 200)) {
                            showToast('Analysis history cleared successfully.', 'success', 3500);

                            // Update History table in-place
                            const tableContainer = document.getElementById('history-table-container');
                            const emptyState = document.getElementById('history-empty-state');
                            const searchBar = document.getElementById('history-search-bar');

                            if (tableContainer) tableContainer.style.display = 'none';
                            if (searchBar) searchBar.style.display = 'none';
                            if (emptyState) emptyState.style.display = 'block';

                            // Hide the clear button itself
                            btn.style.display = 'none';

                            // If on Settings page, update the database count text
                            const dbRecordsText = document.getElementById('settings-db-records');
                            if (dbRecordsText) dbRecordsText.textContent = '0 historical analyses';

                            // If on Dashboard, reset stats
                            const totalAnalysesStat = document.getElementById('dashboard-total-analyses');
                            if (totalAnalysesStat) totalAnalysesStat.textContent = '0';
                        } else {
                            throw new Error(data.message || 'Server error occurred');
                        }
                    } catch (err) {
                        showToast(`Failed to clear history: ${err.message}`, 'error', 4500);
                        btn.disabled = false;
                        btn.innerHTML = originalText;
                    }
                }
            });
        });
    });

    // Individual Delete Record Handlers (AJAX in-place removal)
    document.querySelectorAll('.delete-record-btn').forEach(delBtn => {
        delBtn.addEventListener('click', (e) => {
            e.preventDefault();
            const analysisId = delBtn.getAttribute('data-id');
            const row = document.getElementById(`row-${analysisId}`) || delBtn.closest('tr');
            const isDetailedView = !row && window.location.pathname.includes('/history/view/');

            showConfirmModal({
                title: 'Delete Analysis Record',
                message: `Are you sure you want to permanently delete analysis record ${analysisId}?`,
                confirmText: 'Delete Record',
                cancelText: 'Cancel',
                onConfirm: async () => {
                    delBtn.disabled = true;
                    try {
                        const res = await fetch(`/history/delete/${analysisId}`, {
                            method: 'POST',
                            headers: {
                                'Accept': 'application/json',
                                'X-Requested-With': 'XMLHttpRequest'
                            }
                        });
                        const data = await res.json().catch(() => ({}));

                        if (res.ok && data.success) {
                            showToast('Analysis record deleted successfully.', 'success', 3000);

                            if (isDetailedView) {
                                // Redirect back to history list
                                window.location.href = '/history';
                                return;
                            }

                            if (row) {
                                row.style.transition = 'opacity 0.25s ease, transform 0.25s ease';
                                row.style.opacity = '0';
                                row.style.transform = 'translateX(20px)';
                                setTimeout(() => {
                                    row.remove();
                                    
                                    // Update count display
                                    const tbody = document.querySelector('.data-table tbody');
                                    const remaining = tbody ? tbody.children.length : 0;
                                    const countSpan = document.getElementById('filtered-count-display');
                                    if (countSpan) countSpan.textContent = `Showing ${remaining} record${remaining === 1 ? '' : 's'}`;

                                    if (remaining === 0) {
                                        const tableContainer = document.getElementById('history-table-container');
                                        const emptyState = document.getElementById('history-empty-state');
                                        const searchBar = document.getElementById('history-search-bar');
                                        const clearAllBtn = document.getElementById('clear-history-btn');

                                        if (tableContainer) tableContainer.style.display = 'none';
                                        if (searchBar) searchBar.style.display = 'none';
                                        if (clearAllBtn) clearAllBtn.style.display = 'none';
                                        if (emptyState) emptyState.style.display = 'block';
                                    }
                                }, 250);
                            }
                        } else {
                            throw new Error(data.message || 'Deletion failed');
                        }
                    } catch (err) {
                        showToast(`Could not delete record: ${err.message}`, 'error');
                        delBtn.disabled = false;
                    }
                }
            });
        });
    });
}

// -------------------------------------------------------------
// 7. Live History Search & Multi-Filter Engine
// -------------------------------------------------------------
function initHistorySearchAndFilters() {
    const searchInput = document.getElementById('history-search-input');
    const typeFilter = document.getElementById('history-type-filter');
    const predictionFilter = document.getElementById('history-prediction-filter');
    const sortSelect = document.getElementById('history-sort-select');
    const tableBody = document.querySelector('.data-table tbody');

    if (!tableBody) return;

    function applyFilters() {
        const query = searchInput ? searchInput.value.toLowerCase().trim() : '';
        const selectedType = typeFilter ? typeFilter.value.toLowerCase() : 'all';
        const selectedPred = predictionFilter ? predictionFilter.value.toLowerCase() : 'all';

        const rows = Array.from(tableBody.querySelectorAll('tr'));
        let visibleCount = 0;
        const totalCount = rows.length;

        rows.forEach(row => {
            const docName = (row.getAttribute('data-name') || '').toLowerCase();
            const analysisId = (row.getAttribute('data-id') || '').toLowerCase();
            const inputType = (row.getAttribute('data-type') || '').toLowerCase();
            const prediction = (row.getAttribute('data-prediction') || '').toLowerCase();

            const matchesQuery = !query || docName.includes(query) || analysisId.includes(query);
            const matchesType = selectedType === 'all' || inputType === selectedType;
            const matchesPred = selectedPred === 'all' || prediction === selectedPred;

            if (matchesQuery && matchesType && matchesPred) {
                row.style.display = '';
                visibleCount++;
            } else {
                row.style.display = 'none';
            }
        });

        // Update count tag
        const countSpan = document.getElementById('filtered-count-display');
        if (countSpan) {
            countSpan.textContent = `Showing ${visibleCount} of ${totalCount} record${totalCount === 1 ? '' : 's'}`;
        }
    }

    if (searchInput) searchInput.addEventListener('input', applyFilters);
    if (typeFilter) typeFilter.addEventListener('change', applyFilters);
    if (predictionFilter) predictionFilter.addEventListener('change', applyFilters);

    if (sortSelect) {
        sortSelect.addEventListener('change', () => {
            const rows = Array.from(tableBody.querySelectorAll('tr'));
            const order = sortSelect.value;

            rows.sort((a, b) => {
                const dateA = a.getAttribute('data-date') || '';
                const dateB = b.getAttribute('data-date') || '';
                const aiA = parseFloat(a.getAttribute('data-ai')) || 0;
                const aiB = parseFloat(b.getAttribute('data-ai')) || 0;
                const wordsA = parseInt(a.getAttribute('data-words'), 10) || 0;
                const wordsB = parseInt(b.getAttribute('data-words'), 10) || 0;

                if (order === 'newest') return dateB.localeCompare(dateA);
                if (order === 'oldest') return dateA.localeCompare(dateB);
                if (order === 'highest-ai') return aiB - aiA;
                if (order === 'lowest-ai') return aiA - aiB;
                if (order === 'words-desc') return wordsB - wordsA;
                return 0;
            });

            rows.forEach(r => tableBody.appendChild(r));
        });
    }
}

// -------------------------------------------------------------
// 8. Real-Time Text Counter & Paste Feature
// -------------------------------------------------------------
function initTextCounters() {
    const editor = document.getElementById('text-input-editor');
    const wordCounter = document.getElementById('word-count-display');
    const charCounter = document.getElementById('char-count-display');
    const clearBtn = document.getElementById('clear-text-btn');

    if (editor) {
        const update = () => {
            const val = editor.value.trim();
            const words = val.length > 0 ? val.split(/\s+/).length : 0;
            const chars = editor.value.length;
            if (wordCounter) wordCounter.textContent = words.toLocaleString();
            if (charCounter) charCounter.textContent = chars.toLocaleString();
        };

        editor.addEventListener('input', update);
        update();

        if (clearBtn) {
            clearBtn.addEventListener('click', () => {
                editor.value = '';
                update();
                editor.focus();
                showToast('Text input cleared', 'info', 2000);
            });
        }
    }
}

function initPasteButton() {
    const pasteBtn = document.getElementById('paste-text-btn');
    const editor = document.getElementById('text-input-editor');

    if (pasteBtn && editor) {
        pasteBtn.addEventListener('click', async () => {
            try {
                if (navigator.clipboard && navigator.clipboard.readText) {
                    const text = await navigator.clipboard.readText();
                    if (text) {
                        editor.value = text;
                        editor.dispatchEvent(new Event('input'));
                        editor.focus();
                        showToast('Text pasted from clipboard', 'success', 2500);
                    } else {
                        showToast('Clipboard is empty', 'warning', 2500);
                    }
                } else {
                    editor.focus();
                    showToast('Please press Ctrl+V to paste', 'info', 3000);
                }
            } catch (err) {
                editor.focus();
                showToast('Clipboard permission denied. Please use Ctrl+V.', 'warning', 3000);
            }
        });
    }
}

// -------------------------------------------------------------
// 9. Strict File Upload Validation (PDF & DOCX Only)
// -------------------------------------------------------------
function initDragAndDrop() {
    const dropZone = document.getElementById('file-drop-zone');
    const fileInput = document.getElementById('document-file-input');
    const fileDisplay = document.getElementById('selected-file-info');
    const fileNameSpan = document.getElementById('selected-file-name');
    const uploadForm = document.getElementById('document-upload-form');
    const analyzeBtn = document.getElementById('analyze-doc-btn');
    const progressBanner = document.getElementById('analysis-progress-indicator');

    const UNSUPPORTED_MSG = 'File format not supported. Please upload a PDF or DOCX file.';

    function isValidDocumentFile(file) {
        if (!file || !file.name) return false;
        const name = file.name.trim().toLowerCase();
        const hasValidExt = name.endsWith('.pdf') || name.endsWith('.docx');
        if (!hasValidExt) return false;

        if (file.type) {
            const mime = file.type.toLowerCase();
            if (mime.startsWith('image/') || mime.startsWith('video/') || mime.startsWith('audio/') ||
                mime === 'text/plain' || mime === 'application/zip' || mime === 'application/x-zip-compressed' ||
                mime === 'application/msword' || mime.includes('spreadsheet') || mime.includes('presentation')) {
                return false;
            }
        }
        return true;
    }

    function resetUploadState() {
        if (fileInput) fileInput.value = '';
        if (fileNameSpan) fileNameSpan.textContent = '';
        if (fileDisplay) fileDisplay.style.display = 'none';
        if (progressBanner) progressBanner.style.display = 'none';
        if (analyzeBtn) {
            analyzeBtn.disabled = false;
            analyzeBtn.textContent = 'Extract & Analyze Document';
        }
    }

    function handleFileSelect(file) {
        if (!file) return;

        if (!isValidDocumentFile(file)) {
            resetUploadState();
            showToast(UNSUPPORTED_MSG, 'error', 4500);
            return;
        }

        if (fileNameSpan && fileDisplay) {
            const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
            fileNameSpan.textContent = `${file.name} (${sizeMb} MB)`;
            fileDisplay.style.display = 'block';
            showToast(`Document loaded: ${file.name}`, 'success');
        }
    }

    if (dropZone && fileInput) {
        ['dragenter', 'dragover'].forEach(evt => {
            dropZone.addEventListener(evt, (e) => {
                e.preventDefault();
                dropZone.classList.add('dragover');
            });
        });

        ['dragleave', 'drop'].forEach(evt => {
            dropZone.addEventListener(evt, (e) => {
                e.preventDefault();
                dropZone.classList.remove('dragover');
            });
        });

        dropZone.addEventListener('drop', (e) => {
            if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                const droppedFile = e.dataTransfer.files[0];
                if (!isValidDocumentFile(droppedFile)) {
                    resetUploadState();
                    showToast(UNSUPPORTED_MSG, 'error', 4500);
                    return;
                }
                fileInput.files = e.dataTransfer.files;
                handleFileSelect(droppedFile);
            }
        });

        dropZone.addEventListener('click', () => {
            fileInput.click();
        });

        fileInput.addEventListener('change', () => {
            if (fileInput.files && fileInput.files.length > 0) {
                const selectedFile = fileInput.files[0];
                if (!isValidDocumentFile(selectedFile)) {
                    resetUploadState();
                    showToast(UNSUPPORTED_MSG, 'error', 4500);
                    return;
                }
                handleFileSelect(selectedFile);
            }
        });
    }

    if (uploadForm) {
        uploadForm.addEventListener('submit', (e) => {
            if (!fileInput.files || fileInput.files.length === 0) {
                e.preventDefault();
                showToast('Please select a PDF or DOCX file to analyze.', 'warning');
                return;
            }

            const file = fileInput.files[0];
            if (!isValidDocumentFile(file)) {
                e.preventDefault();
                resetUploadState();
                showToast(UNSUPPORTED_MSG, 'error', 4500);
                return;
            }

            if (progressBanner) progressBanner.style.display = 'block';
            if (analyzeBtn) {
                analyzeBtn.disabled = true;
                analyzeBtn.textContent = 'Extracting & Analyzing...';
            }
        });
    }
}

// -------------------------------------------------------------
// 10. Passage Filtering Tabs
// -------------------------------------------------------------
function initPassageFilters() {
    const filterBtns = document.querySelectorAll('.passage-filter-btn');
    const passageCards = document.querySelectorAll('.passage-card');

    if (filterBtns.length > 0 && passageCards.length > 0) {
        filterBtns.forEach(btn => {
            btn.addEventListener('click', () => {
                filterBtns.forEach(b => b.classList.remove('active'));
                btn.classList.add('active');

                const filter = btn.getAttribute('data-filter');

                passageCards.forEach(card => {
                    if (filter === 'all') {
                        card.style.display = 'block';
                    } else if (card.classList.contains(filter)) {
                        card.style.display = 'block';
                    } else {
                        card.style.display = 'none';
                    }
                });
            });
        });
    }
}

// -------------------------------------------------------------
// 11. Settings Form Persistence & 7 Preference Engine
// -------------------------------------------------------------
function initSettingsForm() {
    // 1. Theme Select
    const themeSelect = document.getElementById('setting-theme');
    if (themeSelect) {
        const savedTheme = localStorage.getItem('textlens_theme');
        themeSelect.value = (savedTheme === 'dark' || savedTheme === 'light' || savedTheme === 'system') ? savedTheme : 'dark';
        themeSelect.addEventListener('change', (e) => {
            const val = e.target.value;
            switchThemeWithTransition(val);
            showToast(`Theme updated to ${val}`, 'info', 2500);
        });
    }

    // 2. Font Size Select
    const fontSelect = document.getElementById('setting-font-size');
    if (fontSelect) {
        fontSelect.value = localStorage.getItem('textlens_font_size') || 'standard';
        fontSelect.addEventListener('change', (e) => {
            const val = e.target.value;
            document.documentElement.setAttribute('data-font-size', val);
            localStorage.setItem('textlens_font_size', val);
            showToast(`Font scaling set to ${val}`, 'info', 2500);
        });
    }

    // 3. Layout Density Select
    const layoutSelect = document.getElementById('setting-layout');
    if (layoutSelect) {
        layoutSelect.value = localStorage.getItem('textlens_layout') || 'comfortable';
        layoutSelect.addEventListener('change', (e) => {
            const val = e.target.value;
            document.documentElement.setAttribute('data-layout', val);
            localStorage.setItem('textlens_layout', val);
            showToast(`Layout density set to ${val}`, 'info', 2500);
        });
    }

    // 4. Sensitivity Threshold
    const sensSelect = document.getElementById('setting-sensitivity');
    if (sensSelect) {
        sensSelect.value = localStorage.getItem('textlens_sensitivity') || 'standard';
        sensSelect.addEventListener('change', (e) => {
            localStorage.setItem('textlens_sensitivity', e.target.value);
            showToast(`Analysis sensitivity set to ${e.target.value}`, 'info', 2000);
        });
    }

    // 5. Passage Size
    const passageSizeSelect = document.getElementById('setting-passage-size');
    if (passageSizeSelect) {
        passageSizeSelect.value = localStorage.getItem('textlens_passage_size') || 'standard';
        passageSizeSelect.addEventListener('change', (e) => {
            localStorage.setItem('textlens_passage_size', e.target.value);
            showToast(`Passage granularity set to ${e.target.value}`, 'info', 2000);
        });
    }

    // 6. Toast Duration
    const toastDurationSelect = document.getElementById('setting-toast-duration');
    if (toastDurationSelect) {
        toastDurationSelect.value = localStorage.getItem('textlens_toast_duration') || '3500';
        toastDurationSelect.addEventListener('change', (e) => {
            localStorage.setItem('textlens_toast_duration', e.target.value);
            showToast(`Toast duration set to ${e.target.value}ms`, 'info', 2000);
        });
    }

    // 7. Test Audio Chime Button
    const testAudioBtn = document.getElementById('test-audio-chime-btn');
    if (testAudioBtn) {
        testAudioBtn.addEventListener('click', () => {
            playAudioTone('success');
            showToast('Played synthesized test chime', 'info', 2000);
        });
    }

    // 8. High Contrast Toggle
    const contrastToggle = document.getElementById('setting-high-contrast');
    if (contrastToggle) {
        contrastToggle.checked = localStorage.getItem('textlens_high_contrast') === 'true';
        contrastToggle.addEventListener('change', (e) => {
            const isHigh = e.target.checked;
            document.documentElement.setAttribute('data-contrast', isHigh ? 'high' : 'normal');
            localStorage.setItem('textlens_high_contrast', isHigh ? 'true' : 'false');
            showToast(`High contrast ${isHigh ? 'enabled' : 'disabled'}`, 'info', 2500);
        });
    }

    // 9. Reduced Motion Toggle
    const motionToggle = document.getElementById('setting-reduced-motion');
    if (motionToggle) {
        motionToggle.checked = localStorage.getItem('textlens_reduced_motion') === 'true';
        motionToggle.addEventListener('change', (e) => {
            const val = e.target.checked ? 'true' : 'false';
            document.documentElement.setAttribute('data-reduced-motion', val);
            localStorage.setItem('textlens_reduced_motion', val);
            showToast(`Reduced motion ${e.target.checked ? 'enabled' : 'disabled'}`, 'info', 2500);
        });
    }

    // 10. Focus Rings Toggle
    const focusToggle = document.getElementById('setting-focus-rings');
    if (focusToggle) {
        focusToggle.checked = localStorage.getItem('textlens_focus_rings') !== 'false';
        focusToggle.addEventListener('change', (e) => {
            const val = e.target.checked ? 'true' : 'false';
            document.documentElement.setAttribute('data-focus-rings', val);
            localStorage.setItem('textlens_focus_rings', val);
            showToast(`Enhanced focus rings ${e.target.checked ? 'enabled' : 'disabled'}`, 'info', 2000);
        });
    }

    // 11. Generic Checkbox & Input Storage
    const genericSettingIds = [
        'passage-highlighting',
        'default-doc-view',
        'show-uncertain',
        'show-explanations',
        'default-report-format',
        'report-author',
        'report-include-passages',
        'report-include-disclaimer',
        'notification-complete',
        'audio-alerts',
        'notification-report',
        'notification-error'
    ];

    genericSettingIds.forEach(id => {
        const el = document.getElementById(`setting-${id}`);
        if (el) {
            const saved = localStorage.getItem(`textlens_${id}`);
            if (saved !== null) {
                if (el.type === 'checkbox') el.checked = saved === 'true';
                else el.value = saved;
            }
            el.addEventListener('change', () => {
                const val = el.type === 'checkbox' ? (el.checked ? 'true' : 'false') : el.value;
                localStorage.setItem(`textlens_${id}`, val);
            });
        }
    });

    // 12. Settings Form Submission (AJAX + Storage)
    const settingsForm = document.getElementById('settings-form');
    if (settingsForm) {
        settingsForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const submitBtn = settingsForm.querySelector('button[type="submit"]');
            if (submitBtn) submitBtn.disabled = true;

            const formData = new FormData(settingsForm);
            const settingsObj = {};
            formData.forEach((value, key) => {
                settingsObj[key] = value;
            });

            try {
                const res = await fetch('/settings', {
                    method: 'POST',
                    headers: {
                        'Accept': 'application/json',
                        'Content-Type': 'application/json',
                        'X-Requested-With': 'XMLHttpRequest'
                    },
                    body: JSON.stringify(settingsObj)
                });

                if (res.ok) {
                    showToast('Settings & preferences saved successfully.', 'success', 3000);
                } else {
                    showToast('Settings saved locally in browser.', 'info', 3000);
                }
            } catch (err) {
                showToast('Settings saved locally in browser.', 'info', 3000);
            } finally {
                if (submitBtn) submitBtn.disabled = false;
            }
        });
    }

    // 13. Reset Defaults Button
    const resetBtn = document.getElementById('reset-defaults-btn');
    if (resetBtn) {
        resetBtn.addEventListener('click', () => {
            showConfirmModal({
                title: 'Reset Preferences',
                message: 'Are you sure you want to restore all settings and appearance preferences to their factory defaults?',
                confirmText: 'Reset to Defaults',
                cancelText: 'Cancel',
                onConfirm: () => {
                    const keys = [
                        'textlens_theme',
                        'textlens_font_size',
                        'textlens_layout',
                        'textlens_reduced_motion',
                        'textlens_high_contrast',
                        'textlens_focus_rings',
                        'textlens_sensitivity',
                        'textlens_passage_size',
                        'textlens_toast_duration',
                        'textlens_audio_alerts',
                        'textlens_passage-highlighting',
                        'textlens_default-doc-view',
                        'textlens_show-uncertain',
                        'textlens_show-explanations',
                        'textlens_default-report-format',
                        'textlens_report-author',
                        'textlens_report-include-passages',
                        'textlens_report-include-disclaimer',
                        'textlens_notification-complete',
                        'textlens_notification-report',
                        'textlens_notification-error'
                    ];
                    keys.forEach(k => localStorage.removeItem(k));

                    // Re-apply dark-first defaults
                    switchThemeWithTransition('dark');
                    document.documentElement.setAttribute('data-font-size', 'standard');
                    document.documentElement.setAttribute('data-layout', 'comfortable');
                    document.documentElement.setAttribute('data-reduced-motion', 'false');
                    document.documentElement.setAttribute('data-contrast', 'normal');
                    document.documentElement.setAttribute('data-focus-rings', 'true');

                    if (themeSelect) themeSelect.value = 'dark';
                    if (fontSelect) fontSelect.value = 'standard';
                    if (layoutSelect) layoutSelect.value = 'comfortable';
                    if (sensSelect) sensSelect.value = 'standard';
                    if (passageSizeSelect) passageSizeSelect.value = 'standard';
                    if (toastDurationSelect) toastDurationSelect.value = '3500';
                    if (contrastToggle) contrastToggle.checked = false;
                    if (motionToggle) motionToggle.checked = false;
                    if (focusToggle) focusToggle.checked = true;

                    showToast('Settings restored to defaults', 'info', 3000);
                }
            });
        });
    }
}

// -------------------------------------------------------------
// 12. Interactive FAQ Accordion Engine
// -------------------------------------------------------------
function initFaqAccordion() {
    const accordionItems = document.querySelectorAll('.accordion-item');
    if (!accordionItems.length) return;

    accordionItems.forEach(item => {
        const header = item.querySelector('.accordion-header');
        const content = item.querySelector('.accordion-content');

        if (header && content) {
            // Guard against duplicate event bindings
            if (header._faqBound) return;
            header._faqBound = true;

            // Remove any inline transition styling interference on transitionend
            content.addEventListener('transitionend', () => {
                if (item.classList.contains('open')) {
                    content.style.maxHeight = 'none';
                }
            });

            header.addEventListener('click', (e) => {
                e.preventDefault();
                const isOpen = item.classList.contains('open');

                if (isOpen) {
                    // Smooth collapse: first set to current pixel height to trigger transition
                    content.style.maxHeight = content.scrollHeight + 'px';
                    // Force DOM reflow
                    void content.offsetHeight;
                    item.classList.remove('open');
                    header.setAttribute('aria-expanded', 'false');
                    content.style.maxHeight = '0px';
                } else {
                    // Smooth expand
                    item.classList.add('open');
                    header.setAttribute('aria-expanded', 'true');
                    content.style.maxHeight = (content.scrollHeight + 40) + 'px';
                }
            });

            // Initial state sync based on .open class
            if (item.classList.contains('open')) {
                header.setAttribute('aria-expanded', 'true');
                content.style.maxHeight = 'none';
            } else {
                header.setAttribute('aria-expanded', 'false');
                content.style.maxHeight = '0px';
            }
        }
    });

    // Handle responsive window resize for open items
    window.addEventListener('resize', () => {
        document.querySelectorAll('.accordion-item.open .accordion-content').forEach(c => {
            c.style.maxHeight = 'none';
        });
    });
}
