// Job indicator - the running-count chip and unseen-failure mark on the Jobs nav item

const SEEN_KEY = 'merlina_seen_failures';

// Everything else counts as running. Deny-listing means new pipeline stages
// (caching_embeddings, provisioning, ...) show up without a change here.
const NOT_RUNNING = new Set(['queued', 'completed', 'failed', 'stopped', 'cancelled']);

const isRunning = status => !NOT_RUNNING.has(status);

/**
 * An upload error isn't a status: a run that trained fine but never reached
 * the Hub is `completed`, and a remote run retrying its push is `uploading`.
 * The server clears the error when a retry starts or succeeds.
 */
const uploadFailed = job => Boolean(job.upload_error);

// Separate keys, so seeing "upload failing" doesn't hide a later "failed".
const failureKey = (id, job) => {
    if (job.status === 'failed') return id;
    return uploadFailed(job) ? `${id}:upload` : null;
};

/**
 * Tracks job statuses and mirrors them into the sidebar.
 *
 * A failure stays unseen until `isViewing(jobId)` says the user has it on
 * screen. Seen ids live in localStorage, so a reload doesn't bring them back.
 */
class JobIndicator {
    constructor(isViewing) {
        this.isViewing = isViewing;
        this.jobs = new Map();
        this.seen = [];
    }

    /** Replace every known status with a /jobs response. */
    setJobs(jobs) {
        this.jobs = new Map(Object.entries(jobs));
        this.render();
    }

    /** Update one job from a status message, which may lack `upload_error`. */
    updateJob(jobId, { status, upload_error }) {
        if (!jobId || !status) return;
        const known = this.jobs.get(jobId);
        this.jobs.set(jobId, {
            status,
            upload_error: upload_error === undefined ? known?.upload_error : upload_error,
        });
        this.render();
    }

    summarize() {
        const jobs = [...this.jobs.values()];
        const failed = [...this.jobs]
            .map(([id, job]) => ({ id, key: failureKey(id, job) }))
            .filter(({ key }) => key !== null);
        const previouslySeen = this._loadSeen();
        // Keeping only jobs that are still failed bounds the list, and lets a
        // job that recovers and then fails again raise the mark again.
        const seen = failed
            .filter(({ id, key }) => previouslySeen.includes(key) || this.isViewing(id))
            .map(({ key }) => key);
        this._saveSeen(seen, previouslySeen);
        return {
            running: jobs.filter(job => isRunning(job.status)).length,
            queued: jobs.filter(job => job.status === 'queued').length,
            unseenFailures: failed.length - seen.length,
        };
    }

    render() {
        const { running, queued, unseenFailures } = this.summarize();
        const chip = document.getElementById('jobs-running-chip');
        const alert = document.getElementById('jobs-failed-badge');
        if (!chip || !alert) return;

        chip.hidden = running === 0;
        document.getElementById('jobs-running-count').textContent = running;
        alert.hidden = unseenFailures === 0;

        const parts = [];
        if (running) parts.push(`${running} running`);
        if (queued) parts.push(`${queued} queued`);
        if (unseenFailures) parts.push(`${unseenFailures} new ${unseenFailures === 1 ? 'failure' : 'failures'}`);
        const summary = parts.join(', ');
        document.getElementById('jobs-nav-summary').textContent = summary;
        chip.parentElement.title = summary;
    }

    // Read storage every time so a failure seen in one tab clears in the others.
    _loadSeen() {
        try {
            const stored = JSON.parse(localStorage.getItem(SEEN_KEY));
            if (Array.isArray(stored)) return stored;
        } catch {
            // Storage unavailable or corrupt: fall back to this page's memory.
        }
        return this.seen;
    }

    _saveSeen(seen, previous) {
        this.seen = seen;
        if (seen.length === previous.length && seen.every(id => previous.includes(id))) return;
        try {
            localStorage.setItem(SEEN_KEY, JSON.stringify(seen));
        } catch {
            // Seen state then only lasts until reload.
        }
    }
}

export { JobIndicator, uploadFailed };
