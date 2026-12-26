// Job indicator - the running-count chip and unseen-failure mark on the Jobs nav item

const SEEN_KEY = 'merlina_seen_failures';

// Everything else counts as running. Deny-listing means new pipeline stages
// (caching_embeddings, provisioning, ...) show up without a change here.
const NOT_RUNNING = new Set(['queued', 'completed', 'failed', 'stopped', 'cancelled']);

/**
 * Tracks job statuses and mirrors them into the sidebar.
 *
 * A failure stays unseen until `isViewing(jobId)` says the user has it on
 * screen. Seen ids live in localStorage, so a reload doesn't bring them back.
 */
class JobIndicator {
    constructor(isViewing) {
        this.isViewing = isViewing;
        this.statuses = new Map();
        this.seen = [];
    }

    /** Replace every known status with a /jobs response. */
    setJobs(jobs) {
        this.statuses = new Map(Object.entries(jobs).map(([id, job]) => [id, job.status]));
        this.render();
    }

    /** Update one job, e.g. from a WebSocket message. */
    setStatus(jobId, status) {
        if (!jobId || !status) return;
        this.statuses.set(jobId, status);
        this.render();
    }

    summarize() {
        const entries = [...this.statuses];
        const failed = entries.filter(([, status]) => status === 'failed').map(([id]) => id);
        const previouslySeen = this._loadSeen();
        // Keeping only jobs that are still failed bounds the list, and lets a
        // job that recovers and then fails again raise the mark again.
        const seen = failed.filter(id => previouslySeen.includes(id) || this.isViewing(id));
        this._saveSeen(seen, previouslySeen);
        return {
            running: entries.filter(([, status]) => !NOT_RUNNING.has(status)).length,
            queued: entries.filter(([, status]) => status === 'queued').length,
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

export { JobIndicator };
