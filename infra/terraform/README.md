# EvoGraph AWS Infrastructure (`infra/terraform/`)

Scaffold for **Phase 7** Terraform Infrastructure as Code:
- **Always-on CPU tier:** AWS ECS/EC2, ECR, S3 (artifacts/checkpoints), VPC/networking, Neo4j/Redis/PostgreSQL/FastAPI/Next.js/Observability.
- **Elastic / Spot GPU tier:** On-demand or spot AWS `g5`/`g6` (or Modal) instances for vLLM serving and Ray distributed training jobs.
