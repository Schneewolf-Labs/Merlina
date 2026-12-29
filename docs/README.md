# Merlina Documentation

Welcome to the Merlina documentation! Choose your path:

## ✨ Merlina 3 — Wishcraft

- **[Development Plan](dev/merlina-3.md)** - Product direction, current capabilities,
  implementation milestones, and pilot launch gates for the planned SWL.ai service
- **[Hosted Pilot Runbook](operations/hosted-pilot.md)** - Startup, launch gates, recovery and advisor setup
- **[Artifact Storage](dev/artifact-storage.md)** - S3-compatible handoffs and checkpoints
- **[Remote Inputs](dev/remote-inputs.md)** - Portable datasets and evaluation staging
- **[Remote Lifecycle](dev/remote-lifecycle.md)** - Durable ownership and independent cleanup
- **[Hosted Identity](dev/hosted-identity.md)** - Accounts and resource isolation
- **[Hosted Billing](dev/hosted-billing.md)** - Quotes, reservations and settlement

## 📖 For Users

Start here if you want to use Merlina to train or serve models:

- **[Dataset Guide](user/dataset-guide.md)** - Configure datasets (HuggingFace, local files, uploads)
- **[Tokenizer Format Guide](user/tokenizer-format.md)** - Use automatic chat formatting (recommended!)
- **[Configuration Management](user/CONFIG_MANAGEMENT.md)** - Save, share, and reuse training configurations
- **[MCP Server Guide](user/mcp.md)** - Drive Merlina from an LLM agent via Model Context Protocol
- **[Running on RunPod](user/runpod.md)** - Deploy Merlina directly on a RunPod GPU pod
- **[Remote Training](user/remote-training.md)** - Rent GPUs with dry-run plans and spend caps
- **[Remote Inference](user/remote-inference.md)** - Serve trained models on rented GPUs (vLLM, OpenAI-compatible) for evals
- **[Models in Object Storage](user/store-models.md)** - `store:` models, Hub mirroring, and publishing to object storage
- **[Internal Dataset Store](internal-dataset-store.md)** - Existing S3/MinIO/R2 dataset support
- **[Storage Tiers](storage-tiers.md)** - Browse, sync and prune your S3/MinIO/R2 buckets

## 🔧 For Developers

- **[Contributor & Architecture Guide](../CLAUDE.md)** - Codebase layout, training architecture, and conventions
- **[API Reference](../API.md)** - REST & WebSocket API documentation
- **[Test Suite](../tests/README.md)** - Running Python and frontend tests
- **[CI/CD Workflows](../.github/workflows/README.md)** - GitHub Actions pipelines

## 💡 Quick Links

- **Main README**: [../README.md](../README.md)
- **Changelog**: [../CHANGELOG.md](../CHANGELOG.md)
- **Examples**: [../examples/](../examples/)
- **Tests**: [../tests/](../tests/)

## 📚 Documentation Structure

```
docs/
├── README.md                     # This index
├── internal-dataset-store.md     # S3/MinIO/R2 dataset store guide
├── storage-tiers.md              # Multi-tier object storage guide
├── user/                         # User-facing guides
│   ├── CONFIG_MANAGEMENT.md
│   ├── dataset-guide.md
│   ├── mcp.md
│   ├── remote-inference.md
│   ├── remote-training.md
│   ├── runpod.md
│   ├── store-models.md
│   └── tokenizer-format.md
├── dev/                          # Architecture & Wishcraft design docs
│   ├── artifact-storage.md
│   ├── hosted-billing.md
│   ├── hosted-identity.md
│   ├── merlina-3.md
│   ├── remote-inputs.md
│   └── remote-lifecycle.md
└── operations/                   # Operational runbooks
    └── hosted-pilot.md
```
