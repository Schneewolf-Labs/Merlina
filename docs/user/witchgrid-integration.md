# Witchgrid Cluster Integration

Merlina integrates with [Witchgrid](https://github.com/Schneewolf-Labs/Witchgrid) in two complementary ways — both running natively on your own lab hardware without Docker:

1. **Local Training Leases (Phase 1)** — when Merlina trains locally on a node managed by Witchgrid (for example a DGX Spark or workstation GPU), it acquires a leased reservation from the Witchgrid control plane so Witchgrid won't place new inference services on that node or GPU while training is active.
2. **Automatic Cluster Training (Phase 2)** — set `remote.provider = "witchgrid"` on any training job and Merlina will discover free GPUs across your Witchgrid cluster, pick the best-fit node at `$0.00/hr`, reserve it, launch `merlina-worker` via Witchgrid's native `local_services`, monitor progress, and release the reservation when done.

---

## Phase 1: Local Training Leases ("Don't Touch This Node")

On unified-memory systems like **NVIDIA DGX Spark (GB10)**, launching an inference server while training is running can exhaust unified memory and freeze the host. With a Witchgrid lease configured, Merlina automatically tells Witchgrid to keep inference off the node for the duration of every local run.

### Configuration (`.env`)

```bash
# Witchgrid control-plane base URL (required to enable leases)
WITCHGRID_URL=http://witchgrid-cp.local:8765

# Bearer token if your Witchgrid control plane has auth enabled
WITCHGRID_TOKEN=

# Witchgrid node ID that corresponds to this machine (defaults to socket hostname)
WITCHGRID_NODE_ID=spark

# Stop running inference services on the reserved node/GPU before training starts
WITCHGRID_EVICT_ON_TRAIN=true

# Reserve the entire node (recommended for unified-memory hosts like DGX Spark).
# Set to false on multi-GPU workstations to reserve only the selected GPU indices.
WITCHGRID_LEASE_WHOLE_NODE=true

# false (default): log a warning and continue if Witchgrid is unreachable or returns 409.
# true: fail the training job immediately if a reservation cannot be acquired.
WITCHGRID_REQUIRE_LEASE=false

# Lease TTL in seconds (renewed automatically every min(TTL/3, 60s); auto-expires if Merlina crashes)
WITCHGRID_LEASE_TTL_SECONDS=300
```

### How It Works

- Before training begins (distributed worker subprocesses, single-GPU LLM runs, VLM/Artemis, and diffusion runs), Merlina calls `POST /api/nodes/{node_id}/reservations` on Witchgrid with `owner="merlina"`, `job_id`, and `ttl_s`.
- A daemon heartbeat thread renews the lease every `min(ttl_s / 3, 60s)`. If the Merlina process dies hard, Witchgrid automatically expires the reservation once the TTL elapses.
- For detached worker subprocesses, Merlina persists the reservation ID in `data/runs/<job_id>/witchgrid_lease.json`. If the Merlina API server restarts mid-run, the worker monitor re-adopts the lease and releases it cleanly when the worker exits (and the orphan reattacher releases it if the worker died while Merlina was down).
- Inside remote Witchgrid workers (`MERLINA_REMOTE_WORKER=1`), local lease acquisition is automatically skipped because the Merlina control plane already holds the reservation.

---

## Phase 2: Automatic Cluster Training (`provider="witchgrid"`)

Instead of renting cloud GPUs on RunPod, you can dispatch remote training jobs onto your own Witchgrid cluster using Witchgrid's native `local_services` mechanism (no Docker required).

### 1. Declare `merlina-worker` on Each Training Node

On every Witchgrid worker node that should accept Merlina training jobs:

1. Ensure Merlina is checked out with its `.venv` installed.
2. Copy [`scripts/witchgrid-merlina-worker.json.example`](../../scripts/witchgrid-merlina-worker.json.example) to `~/.witchgrid/local-services/merlina-worker.json` (must be a regular file, not a symlink).
3. Update `argv[0]` and `cwd` to point to that node's Merlina checkout and `.venv/bin/python`.
4. Keep `vram_mb` non-zero (for example `1024`) — `witchgrid-agent` hides GPUs (`CUDA_VISIBLE_DEVICES=""`) for declarations with `vram_mb: 0` when no explicit GPU indices are passed.
5. Lock down permissions (required by `witchgrid-agent`):

```bash
chmod 755 ~/.witchgrid/local-services
chmod 644 ~/.witchgrid/local-services/merlina-worker.json
```

6. Verify the agent sees the declaration:

```bash
curl -s http://<node-agent>:8766/local-services | jq
```

You should see `"merlina-worker"` in `services` with an empty `errors` array.

### 2. Configure Merlina Control Plane (`.env`)

```bash
WITCHGRID_URL=http://witchgrid-cp.local:8765
WITCHGRID_TOKEN=

# Optional: Witchgrid profile name (default: merlina-worker; auto-created if missing)
WITCHGRID_WORKER_PROFILE=merlina-worker

# Optional: shared secret required on POST /start to claim a standby worker
# (must also be exported in the witchgrid-agent environment on worker nodes)
WITCHGRID_WORKER_BOOTSTRAP_TOKEN=

# Reuse your existing Merlina object storage tier — local/LAN MinIO/S3 works!
# Unlike RunPod, provider="witchgrid" allows ARTIFACT_STORE=internal.
ARTIFACT_STORE=internal
```

### 3. Submit a Cluster Training Job

Set `remote.enabled = true` and `remote.provider = "witchgrid"` in your training config (or preview placement first with `POST /remote/plan`):

```json
{
  "remote": {
    "enabled": true,
    "provider": "witchgrid",
    "max_runtime_hours": 12
  }
}
```

You can also inspect currently available cluster GPUs with:

```bash
curl -s "http://localhost:8000/remote/offers?provider=witchgrid" | jq
```

### How Placement & Lifecycle Work

1. **Offer discovery:** Merlina queries `GET /nodes` on Witchgrid, filters to nodes that are `up`, not draining, not whole-node reserved, and advertise the `merlina-worker` local service. Free GPUs are reported at `$0.00/hr` (with `ram_total_mb` fallback for unified-memory nodes like DGX Spark).
2. **Best-fit sizing:** Because all lab GPUs cost `$0.00/hr`, Merlina's sizer breaks ties by picking the tightest-fit total VRAM that satisfies the job (e.g., placing a 20 GB job on a 32 GB workstation GPU instead of occupying a 128 GB DGX Spark).
3. **Reserve & spawn:** Merlina ensures the `merlina-worker` profile exists in Witchgrid, creates a reservation (`POST /api/nodes/{node_id}/reservations`), and spawns the worker with `POST /services` passing `reservation_id` so only this spawn can land on the reserved hardware.
4. **Standby bootstrap:** The worker boots in `--standby` mode exposing unauthenticated `GET /health` and single-use `POST /start`. Once healthy, Merlina posts the encoded job payload, per-job worker bearer token, and safe environment variables (artifact store credentials, `HF_TOKEN`, `WANDB_API_KEY`).
5. **Monitor & teardown:** Merlina polls `/status` via `HttpWorkerClient` just like RunPod. On completion, stop, failure, or reconciler cleanup after a crash, Merlina stops the Witchgrid service and releases the reservation.

---

## Troubleshooting

- **`No live, unreserved Witchgrid GPUs ...`:** Check `GET /remote/offers?provider=witchgrid`. Make sure the target node is `up`, not draining, not already reserved, and lists `merlina-worker` under `local_services` in `GET /nodes`.
- **`merlina-worker` missing from `local_services`:** Inspect `GET /local-services` on the node's `witchgrid-agent`. Common causes are group/world-writable permissions (`chmod go-w`), symlinked declaration files, or a non-executable `argv[0]`.
- **Reservation conflict (`409`):** Another training job or operator reservation currently holds that node/GPU. Check active leases in the Witchgrid dashboard or `GET /api/reservations`.
- **Worker starts but cannot see GPUs:** Verify `"vram_mb"` in `~/.witchgrid/local-services/merlina-worker.json` is greater than `0`.
