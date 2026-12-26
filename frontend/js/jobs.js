// Jobs Module - Job management and monitoring

import { MerlinaAPI, WebSocketManager, ErrorType } from './api.js';
import { Toast, Modal, ProgressBar, JobCardRenderer, MetricsDisplay, LossChart } from './ui.js';
import { JobIndicator } from './job_indicator.js';

const BACKGROUND_REFRESH_MS = 5000;

/**
 * Job Manager - handles job lifecycle and monitoring
 */
class JobManager {
    constructor() {
        this.activeJobs = {};
        this.currentJobId = null;
        this.pollInterval = null;
        this.wsManager = new WebSocketManager();
        this.useWebSocket = true; // Try WebSocket first, fall back to polling

        this.toast = new Toast();
        this.modal = new Modal('job-modal');
        this.progressBar = new ProgressBar('job-modal');
        this.lossChart = new LossChart('loss-chart');
        this.indicator = new JobIndicator(jobId => this._isViewingJob(jobId));
        this._lastJobLoad = 0;
        this._jobLoadsInFlight = 0;

        this.setupEventListeners();
    }

    /**
     * Setup event listeners
     */
    setupEventListeners() {
        // Stop button
        const stopBtn = document.getElementById('stop-button');
        if (stopBtn) {
            stopBtn.addEventListener('click', () => this.stopCurrentJob());
        }

        // Clear all jobs button
        const clearAllBtn = document.getElementById('clear-all-jobs-btn');
        if (clearAllBtn) {
            clearAllBtn.addEventListener('click', () => this.clearAllJobs());
        }

        // Retry button
        const retryBtn = document.getElementById('retry-button');
        if (retryBtn) {
            retryBtn.addEventListener('click', () => this.retryCurrentJob());
        }

        // Upload to Hub button
        const uploadHubBtn = document.getElementById('upload-hub-button');
        if (uploadHubBtn) {
            uploadHubBtn.addEventListener('click', () => this.showUploadModal());
        }

        // Upload confirm button
        const uploadConfirmBtn = document.getElementById('upload-hub-confirm');
        if (uploadConfirmBtn) {
            uploadConfirmBtn.addEventListener('click', () => this.uploadCurrentJob());
        }

        // Event delegation for job cards
        const jobsContainer = document.getElementById('jobs-container');
        if (jobsContainer) {
            jobsContainer.addEventListener('click', (e) => {
                const card = e.target.closest('.job-card');
                if (!card) return;

                const jobId = card.dataset.jobId;
                const action = e.target.closest('[data-action]')?.dataset.action;

                if (action === 'delete-job') {
                    e.stopPropagation();
                    this.deleteJob(jobId);
                } else if (action === 'view-job' || !action) {
                    this.showJobDetails(jobId);
                }
            });
        }
    }

    /**
     * Whether the user currently has this job's outcome on screen, either in
     * the Jobs list or in the open job modal.
     */
    _isViewingJob(jobId) {
        if (document.hidden) return false;
        // The modal can close without clearing currentJobId, so check both.
        if (this.currentJobId === jobId && this.modal.isVisible()) return true;
        return document.querySelector('.section-nav-btn[data-section="jobs-section"]')
            ?.getAttribute('aria-current') === 'page';
    }

    /**
     * Keep the job list and sidebar indicator current while the page is visible
     */
    startBackgroundRefresh() {
        const refresh = () => {
            if (!document.hidden) this.loadJobs({ background: true });
        };
        setInterval(refresh, BACKGROUND_REFRESH_MS);
        document.addEventListener('visibilitychange', refresh);
    }

    /**
     * The Jobs workspace was opened
     */
    onJobsShown() {
        this.indicator.render();
        this.loadJobs({ background: true });
    }

    /**
     * Load all jobs from server. Background loads stay quiet on errors and
     * yield to any load already in flight.
     */
    async loadJobs({ background = false } = {}) {
        if (background && this._jobLoadsInFlight > 0) return;
        const loadId = ++this._lastJobLoad;
        this._jobLoadsInFlight++;
        try {
            const jobs = await MerlinaAPI.getJobs();
            // A newer load started meanwhile (e.g. after a delete); let it win.
            if (loadId !== this._lastJobLoad) return;
            this._renderJobs(jobs);
            this.indicator.setJobs(jobs);
        } catch (error) {
            if (background) {
                console.debug('Background job refresh failed:', error.message);
                return;
            }
            console.error('Failed to load jobs:', error);
            this.toast.error('Failed to load jobs');
        } finally {
            this._jobLoadsInFlight--;
        }
    }

    /**
     * Render the job list, updating cards in place when the set of jobs is
     * unchanged so refreshes don't drop focus or interrupt a click.
     */
    _renderJobs(jobs) {
        const jobsContainer = document.getElementById('jobs-container');
        const jobIds = Object.keys(jobs);

        for (const [jobId, job] of Object.entries(jobs)) {
            // Update or create local tracking, preserving name from API
            if (!this.activeJobs[jobId]) {
                this.activeJobs[jobId] = { name: job.name || jobId };
            } else if (job.name && this.activeJobs[jobId].name === jobId) {
                // Update name if we only had the job_id as fallback
                this.activeJobs[jobId].name = job.name;
            }
            this.activeJobs[jobId].status = job.status;
            this.activeJobs[jobId].progress = job.progress;
        }

        if (jobIds.length === 0) {
            if (document.getElementById('jobs-empty-state')) return;
            jobsContainer.innerHTML = `<div class="empty-state" id="jobs-empty-state">
                    <img src="merlina.png" alt="" width="81" height="90">
                    <h3>Your next creation starts here</h3>
                    <p>When you start a training run, its progress and results will appear here. Let’s put your first recipe together.</p>
                    <button type="button" class="action-button primary-button" data-go-section="model-section">Create a training run <span aria-hidden="true">→</span></button>
                </div>`;
            return;
        }

        const shownIds = Array.from(jobsContainer.querySelectorAll('.job-card'), card => card.dataset.jobId);
        if (shownIds.length === jobIds.length && shownIds.every((id, index) => id === jobIds[index])) {
            for (const jobId of jobIds) JobCardRenderer.update(jobId, jobs[jobId]);
            return;
        }

        jobsContainer.replaceChildren(...jobIds.map(jobId =>
            JobCardRenderer.create(jobId, jobs[jobId], this.activeJobs[jobId].name)));
    }

    /**
     * Submit new training job
     */
    async submitJob(config) {
        // Snapshot the server's job ids first: if the /train response is lost
        // (timeout, dropped connection, empty body) the job may still have
        // been created server-side, and we can find it by diffing.
        let knownJobIds = null;
        try {
            knownJobIds = new Set(Object.keys(await MerlinaAPI.getJobs()));
        } catch {
            // Server unreachable for the snapshot — reconciliation disabled.
        }

        try {
            const data = await MerlinaAPI.submitTraining(config);

            this.toast.success(`Training spell cast! Job ID: ${data.job_id}`);

            return this._trackSubmittedJob(data.job_id, config);
        } catch (error) {
            const recoveredJobId = await this._findJobCreatedDespiteError(error, knownJobIds);
            if (recoveredJobId) {
                console.warn(`/train response was lost (${error.message}), but job ${recoveredJobId} was created — recovering`);
                this.toast.success(`Training spell cast! Job ID: ${recoveredJobId} (confirmed after a dropped response)`);
                return this._trackSubmittedJob(recoveredJobId, config);
            }

            console.error('Failed to submit job:', error);
            this.toast.error(`Failed to cast spell: ${error.message}`);
            throw error;
        }
    }

    /**
     * Track a freshly submitted job, refresh the list, and open monitoring.
     */
    async _trackSubmittedJob(jobId, config) {
        this.activeJobs[jobId] = {
            name: config.output_name,
            status: 'started',
            config: config
        };

        // Reload jobs list
        await this.loadJobs();

        // Open monitoring modal
        this.showJobDetails(jobId);

        return jobId;
    }

    /**
     * After a failed /train request, check whether the server actually
     * created the job anyway (response lost in transit). Only runs for
     * errors where the request may have reached the server — a definitive
     * HTTP rejection (validation, auth) means no job was created.
     *
     * Returns the recovered job_id, or null.
     */
    async _findJobCreatedDespiteError(error, knownJobIds) {
        const responseLost =
            error?.type === ErrorType.TIMEOUT ||
            error?.type === ErrorType.NETWORK ||
            error?.details?.emptyResponse === true;
        if (!responseLost || knownJobIds === null) return null;

        try {
            const jobs = await MerlinaAPI.getJobs();
            const newIds = Object.keys(jobs).filter(id => !knownJobIds.has(id));
            // Only claim the job when exactly one new job appeared — with
            // several new jobs we can't tell which one is ours.
            return newIds.length === 1 ? newIds[0] : null;
        } catch {
            return null;
        }
    }

    _isMerge(jobId) {
        return typeof jobId === 'string' && jobId.startsWith('merge-');
    }

    _kind(jobId) {
        return this._isMerge(jobId) ? 'Merge' : 'Training';
    }

    _stopLabel(jobId) {
        return this._isMerge(jobId) ? '🛑 Stop merge' : '🛑 Stop Training';
    }

    /**
     * Show job details modal with real-time monitoring
     */
    showJobDetails(jobId) {
        this.currentJobId = jobId;
        this.modal.show();

        // Merge jobs (Merge page) share this modal: no loss curve, and their stop/retry/upload differ
        const isMerge = this._isMerge(jobId);
        document.getElementById('job-modal-title').textContent = isMerge ? 'Merge progress' : 'Training progress';
        document.getElementById('loss-chart-section').hidden = isMerge;
        document.getElementById('loss-value')?.closest('.metric-card')?.toggleAttribute('hidden', isMerge);
        const stop = document.getElementById('stop-button');
        if (stop && !stop.disabled) stop.textContent = this._stopLabel(jobId);

        // Reset chart for new job view
        this.lossChart.reset();

        // Update modal header
        const jobName = this.activeJobs[jobId]?.name || jobId;
        document.getElementById('job-name').textContent = jobName;
        document.getElementById('job-id').textContent = jobId;

        // Load job config for upload modal pre-fill (if not already cached)
        if (!this.activeJobs[jobId]?.config) {
            MerlinaAPI.getJobConfig(jobId).then(data => {
                if (data && data.config) {
                    if (!this.activeJobs[jobId]) this.activeJobs[jobId] = {};
                    this.activeJobs[jobId].config = data.config;
                }
            }).catch(() => {});
        }

        // Load historical metrics for the chart
        this.loadJobMetrics(jobId);

        // Render diffusion sample gallery (no-op for text/VLM runs and
        // for diffusion runs that haven't finished training yet).
        if (window.merlinaRenderJobSamples) {
            window.merlinaRenderJobSamples(jobId).catch(() => {});
        }

        // Try WebSocket first
        if (this.useWebSocket) {
            this.startWebSocketMonitoring(jobId);
        } else {
            this.startPollingMonitoring(jobId);
        }
    }

    /**
     * Load historical metrics for chart display
     */
    async loadJobMetrics(jobId) {
        try {
            const data = await MerlinaAPI.getJobMetrics(jobId);
            if (data && data.metrics && data.metrics.length > 0) {
                this.lossChart.loadHistory(data.metrics);
            }
        } catch (error) {
            // Non-critical - chart will populate from real-time updates
            console.debug('Could not load historical metrics:', error.message);
        }
    }

    /**
     * Start WebSocket monitoring for job
     */
    startWebSocketMonitoring(jobId) {
        console.log('🔌 Starting WebSocket monitoring for job:', jobId);

        this.wsManager.connect(jobId, {
            onStatus: (data) => {
                this.updateJobUI(data);
                // Update the job card in the sidebar from WebSocket data
                this.updateJobCard(data.job_id || jobId, data);
            },
            onMetrics: (data) => {
                this.updateMetrics(data);
            },
            onCompleted: (data) => {
                this.handleJobCompleted(data);
            },
            onError: (message) => {
                console.warn('WebSocket error, falling back to polling:', message);
                this.useWebSocket = false;
                this.startPollingMonitoring(jobId);
            },
            onGgufProgress: (data) => {
                this.handleGgufProgress(data);
            }
        });

        // Do a single initial status fetch (no polling)
        this.fetchInitialStatus();
    }

    /**
     * Fetch initial job status once (no repeated polling)
     */
    async fetchInitialStatus() {
        if (!this.currentJobId) return;

        try {
            const status = await MerlinaAPI.getJobStatus(this.currentJobId);
            this.updateJobUI(status);

            // If job is already in a terminal state, stop monitoring
            if (['completed', 'failed', 'stopped'].includes(status.status)) {
                this.stopMonitoring();
            }
        } catch (error) {
            console.error('Failed to fetch initial job status:', error);
        }
    }

    /**
     * Start polling monitoring for job
     */
    startPollingMonitoring(jobId) {
        console.log('📊 Starting polling monitoring for job:', jobId);

        // Clear any existing interval
        if (this.pollInterval) {
            clearInterval(this.pollInterval);
        }

        // Initial update
        this.updateJobStatus();

        // Poll every 3 seconds
        this.pollInterval = setInterval(() => {
            this.updateJobStatus();
        }, 3000);
    }

    /**
     * Update job status from API (used only during polling fallback)
     */
    async updateJobStatus() {
        if (!this.currentJobId) return;

        try {
            const status = await MerlinaAPI.getJobStatus(this.currentJobId);
            this.updateJobUI(status);

            // Update the job card in the sidebar
            this.updateJobCard(this.currentJobId, status);

            // If job is complete, stop monitoring
            if (['completed', 'failed', 'stopped'].includes(status.status)) {
                this.stopMonitoring();
                // Refresh full job list on terminal state
                await this.loadJobs();
            }
        } catch (error) {
            console.error('Failed to update job status:', error);
        }
    }

    /**
     * Update a single job card in the sidebar without fetching /jobs
     */
    updateJobCard(jobId, data) {
        // Use the existing JobCardRenderer.update utility
        JobCardRenderer.update(jobId, {
            status: data.status,
            progress: data.progress
        });

        // Update local tracking
        if (this.activeJobs[jobId]) {
            if (data.status) this.activeJobs[jobId].status = data.status;
            if (data.progress !== undefined) this.activeJobs[jobId].progress = data.progress;
        }
    }

    /**
     * Update job UI elements
     */
    updateJobUI(status) {
        this.indicator.updateJob(status.job_id || this.currentJobId, status);

        // Update progress bar
        const progressPercent = Math.round((status.progress || 0) * 100);
        this.progressBar.update(progressPercent);

        // Update status text
        const statusText = document.getElementById('status-text');
        if (statusText) {
            statusText.textContent = `Status: ${status.status}`;
        }

        // Update metrics
        MetricsDisplay.update(status);

        // Feed data to loss chart
        if (status.current_step && status.loss) {
            this.lossChart.addPoint(
                status.current_step,
                status.loss,
                status.eval_loss || null,
                status.learning_rate || null,
                status.gpu_memory || null,
                status.extra_metrics || null
            );
        } else if (status.current_step && (status.eval_loss || status.extra_metrics)) {
            // Evaluation results arrive without a training loss.
            this.lossChart.mergeEval(
                status.current_step,
                status.eval_loss ?? null,
                status.extra_metrics || null
            );
        }

        // Update W&B link - only change visibility when wandb_url is explicitly present
        // WebSocket updates don't include wandb_url, so skip hiding on those
        const wandbLink = document.getElementById('wandb-link');
        if (wandbLink && 'wandb_url' in status) {
            if (status.wandb_url) {
                wandbLink.style.display = 'block';
                wandbLink.href = status.wandb_url;
            } else {
                wandbLink.style.display = 'none';
            }
        }

        // Handle stop button state
        const stopButton = document.getElementById('stop-button');
        const retryButton = document.getElementById('retry-button');
        if (stopButton) {
            if (status.status === 'completed') {
                stopButton.disabled = true;
                this.toast.success(`${this._kind(this.currentJobId)} completed successfully!`);
                // Re-fetch the diffusion sample gallery — samples are
                // emitted after training finishes, so the initial render
                // on modal open may have missed them.
                if (window.merlinaRenderJobSamples) {
                    window.merlinaRenderJobSamples(status.job_id || this.currentJobId)
                        .catch(() => {});
                }
            } else if (status.status === 'samples_ready' && window.merlinaRenderJobSamples) {
                // Mid-training samples just landed — refresh the gallery
                // so the new step bucket renders without modal reopen.
                window.merlinaRenderJobSamples(status.job_id || this.currentJobId)
                    .catch(() => {});
            } else if (status.status === 'failed') {
                stopButton.disabled = true;
                this.toast.error(`${this._kind(this.currentJobId)} failed: ${status.error || 'Unknown error'}`);
            } else if (status.status === 'stopped') {
                stopButton.disabled = true;
                this.toast.warning(`${this._kind(this.currentJobId)} stopped at step ${status.current_step || '?'}`);
            } else if (status.status === 'stopping') {
                stopButton.disabled = true;
                stopButton.textContent = '⏸️ Stopping...';
            } else if (['training', 'merging', 'initializing', 'loading_model', 'loading_dataset'].includes(status.status)) {
                stopButton.disabled = false;
                stopButton.textContent = this._stopLabel(this.currentJobId);
            }
        }

        // Show retry button for failed or stopped jobs
        if (retryButton) {
            // A merge is resubmitted from the Merge page, not retried with a training config
            retryButton.style.display = ['failed', 'stopped'].includes(status.status) && !this._isMerge(this.currentJobId) ? '' : 'none';
        }

        // Show upload button for completed or stopped jobs (not during active upload)
        const uploadHubButton = document.getElementById('upload-hub-button');
        if (uploadHubButton) {
            // Merged models upload from Export & publish, like any model in models/
            uploadHubButton.style.display = ['completed', 'stopped'].includes(status.status) && !this._isMerge(this.currentJobId) ? '' : 'none';
        }

        // Show upload error warning if present
        const uploadErrorEl = document.getElementById('upload-error-message');
        // WebSocket updates don't carry upload_error; keep what's shown while uploading.
        const uploadErrorUnknown = status.upload_error === undefined && status.status === 'uploading';
        if (uploadErrorEl && !uploadErrorUnknown) {
            if (status.upload_error) {
                uploadErrorEl.textContent = `Upload failed: ${status.upload_error}`;
                uploadErrorEl.style.display = 'block';
            } else {
                uploadErrorEl.style.display = 'none';
            }
        }

        // Show GGUF export warning if present (non-fatal — training still succeeded)
        const ggufErrorEl = document.getElementById('gguf-error-message');
        if (ggufErrorEl) {
            if (status.gguf_error && status.status === 'completed') {
                ggufErrorEl.textContent = `GGUF export: ${status.gguf_error}`;
                ggufErrorEl.style.display = 'block';
            } else {
                ggufErrorEl.style.display = 'none';
            }
        }
    }

    /**
     * Render a live GGUF export progress pill on the active job panel.
     * Driven by gguf_progress WebSocket events.
     */
    handleGgufProgress(data) {
        const pill = document.getElementById('gguf-progress-pill');
        if (!pill) return;

        const { stage, quant_type, current, total, message, error } = data;
        pill.style.display = 'inline-flex';

        const label = document.createElement('span');
        const detail = document.createElement('span');
        detail.style.opacity = '0.8';
        detail.style.marginLeft = '6px';
        detail.style.fontSize = '0.85em';

        if (stage === 'merging') {
            pill.className = 'status-badge status-training';
            label.textContent = '🔀 merging for GGUF';
        } else if (stage === 'converting') {
            pill.className = 'status-badge status-training';
            label.textContent = '🔮 converting → fp16 GGUF';
        } else if (stage === 'quantizing') {
            pill.className = 'status-badge status-training';
            const progress = (current && total) ? ` (${current}/${total})` : '';
            label.textContent = `⚗️ quantizing ${quant_type || ''}${progress}`.trim();
        } else if (stage === 'complete') {
            pill.className = 'status-badge status-completed';
            label.textContent = '✨ GGUF export complete';
            // Fade out after a few seconds
            setTimeout(() => { pill.style.display = 'none'; }, 6000);
        } else if (stage === 'error') {
            pill.className = 'status-badge status-failed';
            label.textContent = `⚠️ GGUF export failed`;
            detail.textContent = error || message || '';
        } else {
            pill.className = 'status-badge status-training';
            label.textContent = `GGUF: ${stage}`;
        }

        pill.innerHTML = '';
        pill.appendChild(label);
        if (detail.textContent) pill.appendChild(detail);
    }

    /**
     * Update metrics display
     */
    updateMetrics(data) {
        MetricsDisplay.update(data.metrics || data);
    }

    /**
     * Handle job completed event
     */
    handleJobCompleted(data) {
        if (data.upload_error) {
            this.toast.warning(`Training completed, but upload failed: ${data.upload_error}`);
        } else {
            this.toast.success(`${this._kind(this.currentJobId)} completed successfully!`);
        }
        this.stopMonitoring();
        // Refresh job list once on completion to get final state
        this.loadJobs();
    }

    /**
     * Stop monitoring current job
     */
    stopMonitoring() {
        // Stop WebSocket
        if (this.wsManager.isConnected()) {
            this.wsManager.disconnect();
        }

        // Stop polling
        if (this.pollInterval) {
            clearInterval(this.pollInterval);
            this.pollInterval = null;
        }
    }

    /**
     * Close job modal
     */
    closeJobModal() {
        this.stopMonitoring();
        this.modal.hide();
        this.currentJobId = null;
        this.lossChart.reset();

        // Reset stop button
        const stopButton = document.getElementById('stop-button');
        if (stopButton) {
            stopButton.disabled = false;
            stopButton.textContent = '🛑 Stop Training';
        }

        // Hide retry button
        const retryButton = document.getElementById('retry-button');
        if (retryButton) {
            retryButton.style.display = 'none';
        }

        // Hide upload error
        const uploadErrorEl = document.getElementById('upload-error-message');
        if (uploadErrorEl) uploadErrorEl.style.display = 'none';

        // Hide upload button
        const uploadHubButton = document.getElementById('upload-hub-button');
        if (uploadHubButton) {
            uploadHubButton.style.display = 'none';
        }
    }

    /**
     * Stop current job
     */
    async stopCurrentJob() {
        if (!this.currentJobId) return;

        const confirmed = window.confirm(
            '⚠️ Stop training gracefully?\n\n' +
            'The training will:\n' +
            '• Complete the current step\n' +
            '• Save a checkpoint\n' +
            '• Exit cleanly\n\n' +
            'This cannot be undone.'
        );

        if (!confirmed) return;

        try {
            const result = await MerlinaAPI.stopJob(this.currentJobId);

            if (result.status === 'success') {
                this.toast.success('Stop request sent. Training will stop after current step.');

                // Disable stop button
                const stopBtn = document.getElementById('stop-button');
                if (stopBtn) {
                    stopBtn.disabled = true;
                    stopBtn.textContent = '⏸️ Stopping...';
                }
            } else {
                this.toast.warning(result.message);
            }
        } catch (error) {
            console.error('Failed to stop job:', error);
            this.toast.error(`Failed to stop training: ${error.message}`);
        }
    }

    /**
     * Retry a failed or stopped job with the same config
     */
    async retryCurrentJob() {
        if (!this.currentJobId) return;

        try {
            const result = await MerlinaAPI.retryJob(this.currentJobId);

            this.toast.success(`Retrying! New job: ${result.job_id}`);

            // Track the new job
            this.activeJobs[result.job_id] = {
                name: result.job_id,
                status: 'queued'
            };

            // Close current modal and reload jobs
            this.closeJobModal();
            await this.loadJobs();

            // Open the new job's monitoring modal
            this.showJobDetails(result.job_id);
        } catch (error) {
            console.error('Failed to retry job:', error);
            this.toast.error(`Failed to retry: ${error.message}`);
        }
    }

    /**
     * Show upload modal with pre-filled values from job config
     */
    showUploadModal() {
        if (!this.currentJobId) return;

        // Pre-fill HF token from the original job config if available
        const jobConfig = this.activeJobs[this.currentJobId]?.config;
        const tokenInput = document.getElementById('upload-hf-token');
        const repoInput = document.getElementById('upload-repo-name');
        const mergeCheckbox = document.getElementById('upload-merge-lora');
        const privateCheckbox = document.getElementById('upload-private');

        if (tokenInput) {
            // Try to get token from original config or from the main form
            const mainToken = document.getElementById('hf-token')?.value || '';
            tokenInput.value = jobConfig?.hf_token || mainToken;
        }
        if (repoInput) repoInput.value = '';
        if (repoInput) repoInput.placeholder = jobConfig?.output_name || 'Leave empty to use original output name';
        if (mergeCheckbox) mergeCheckbox.checked = jobConfig?.merge_lora_before_upload ?? true;
        if (privateCheckbox) privateCheckbox.checked = jobConfig?.hf_hub_private ?? true;

        // Namespace picker: default to whatever the job was configured with,
        // and let the user re-check which orgs the token can publish to.
        import('./hf_namespaces.js').then(({ setupNamespacePicker, setNamespaceValue, resetNamespaceHint }) => {
            resetNamespaceHint('upload-hf-namespace-hint');
            setNamespaceValue('upload-hf-namespace', jobConfig?.hf_namespace || '');
            setupNamespacePicker({
                buttonId: 'upload-refresh-namespaces',
                selectId: 'upload-hf-namespace',
                tokenId: 'upload-hf-token',
                hintId: 'upload-hf-namespace-hint'
            });
        }).catch(err => console.warn('Namespace picker unavailable:', err));

        document.getElementById('upload-hub-modal').style.display = 'flex';
    }

    /**
     * Upload current job's model to HuggingFace Hub
     */
    async uploadCurrentJob() {
        if (!this.currentJobId) return;

        const hfToken = document.getElementById('upload-hf-token')?.value?.trim() || null;
        // Token may be blank if HF_TOKEN is configured in the server's .env —
        // the backend resolves it and returns 400 if neither source has one.

        const outputName = document.getElementById('upload-repo-name')?.value?.trim() || null;
        const namespace = document.getElementById('upload-hf-namespace')?.value?.trim() || null;
        const mergeLora = document.getElementById('upload-merge-lora')?.checked ?? true;
        const isPrivate = document.getElementById('upload-private')?.checked ?? true;

        // Close upload modal
        document.getElementById('upload-hub-modal').style.display = 'none';

        try {
            const result = await MerlinaAPI.uploadJob(this.currentJobId, {
                hf_token: hfToken,
                output_name: outputName,
                hf_namespace: namespace,
                merge_lora_before_upload: mergeLora,
                hf_hub_private: isPrivate
            });

            this.toast.success(result.message || 'Upload started!');

            // Hide upload button, show uploading state
            const uploadBtn = document.getElementById('upload-hub-button');
            if (uploadBtn) uploadBtn.style.display = 'none';

            // Start monitoring for upload progress
            if (this.useWebSocket) {
                this.startWebSocketMonitoring(this.currentJobId);
            } else {
                this.startPollingMonitoring(this.currentJobId);
            }
        } catch (error) {
            console.error('Failed to upload job:', error);
            this.toast.error(`Upload failed: ${error.message}`);
        }
    }

    /**
     * Delete a job
     */
    async deleteJob(jobId) {
        const confirmed = window.confirm(`Are you sure you want to delete job ${jobId}?`);
        if (!confirmed) return;

        try {
            await MerlinaAPI.deleteJob(jobId);
            this.toast.success('Job deleted successfully');

            // Remove from active jobs
            delete this.activeJobs[jobId];

            // Close modal if this job was open
            if (this.currentJobId === jobId) {
                this.closeJobModal();
            }

            // Reload jobs
            await this.loadJobs();
        } catch (error) {
            console.error('Failed to delete job:', error);
            this.toast.error(`Failed to delete job: ${error.message}`);
        }
    }

    /**
     * Clear all jobs
     */
    async clearAllJobs() {
        const confirmed = window.confirm(
            '⚠️ Are you sure you want to delete ALL jobs?\n\n' +
            'This action cannot be undone!'
        );

        if (!confirmed) return;

        try {
            await MerlinaAPI.clearAllJobs();
            this.toast.success('All jobs cleared successfully');

            // Clear local state
            this.activeJobs = {};
            this.closeJobModal();

            // Reload jobs (will hide section)
            await this.loadJobs();
        } catch (error) {
            console.error('Failed to clear jobs:', error);
            this.toast.error(`Failed to clear jobs: ${error.message}`);
        }
    }
}

export { JobManager };
