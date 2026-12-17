# PROJECT_STATE

## Objective
Reproduce the "Cost and Latency-Aware Intelligent LLM Router" project on AWS Academy Sandbox (us-east-1). Latency is a computational cost proxy, not monetary cost.

## Status
- Current phase: Phase 2 - AWS infrastructure
- Last successful step: Step 6 - checkpoint system created
- Next required step: Step 7 - Python environment and dependency check (Docker, python:3.12-slim)
- Latest checkpoint: CP10 (2026-12-17T21:11Z)

## Completed
- Phase 0: project inspected (103 files)
- Step 1: lab environment checked (us-east-1 only, EC2 up to t3.medium, EBS up to 35 GB gp2, S3 and CloudShell available)
- Step 2: EC2 launched
- Step 3: SSH, scp and S3 transfers tested
- Step 4: project extracted to ~/llm-router (103 files)
- Step 5: Docker, Compose, 4 GiB swap installed

## Pending
- Python/Docker environment for experiments
- Dataset preparation, baseline and proposed experiments (AWS output dirs)
- Qwen GGUF download, llama.cpp containers
- Routers, website, AWS-specific deployment files
- Final screenshots, cost check, resources stopped

## Infrastructure (no secrets)
- Region: us-east-1
- Instance: t3.medium (2 vCPU, 4 GiB), Amazon Linux 2023, 30 GiB gp2, name llm-router-aws
- Security group: llm-router-sg (SSH 22 from my IP only)
- IAM instance profile: LabInstanceProfile
- S3 bucket (private, session-scoped): llm-router-aws-14
- Swap: 4 GiB /swapfile
- Deviation from Azure: 2 vCPU / 4 GiB (+ swap) instead of 4.25 vCPU / 8.5 GiB; Lab restricts EC2 to t3.medium max

## Versions
- Docker 25.0.14, Docker Compose v5.8.1, system Python 3.9.25 (experiments run in python:3.12-slim)

## Workspace
~/llm-router (project root), ~/checkpoints (checkpoint zips), ~/zip_original (original zip)

## Service status
No application services running yet.

## Experimental results generated
None yet (reference Azure results are in results/*/azure and reports/*/azure and must stay unchanged).

## Known errors and solutions
- Running the EC2 unzip step before uploading the zip from the local machine gives "No such file": upload with scp first.

## Resume instructions
1. Start the Lab, check the session timer.
2. Check which EC2/S3 resources still exist (the Sandbox deletes everything when the timer reaches 0:00).
3. If missing: launch a new t3.medium (same settings), install Docker + swap, scp the latest checkpoint zip, unzip into ~/llm-router.
4. Read this file and continue from "Next required step".

## Limitations
- Historical correctness/latency replay; Azure results are references only.
- Environment is ephemeral; local backups in C:\LLM_Router_AWS\checkpoints are the durable copy.

## Screenshot checklist
- [x] 01_AWS_Academy_Environment  - [ ] 02_AWS_Budget_Initial (no budget shown in this Lab)
- [x] 03_S3_Bucket  - [x] 04_EC2_Configuration  - [x] 05_EC2_Running
- [x] 06_SSH_Connected  - [x] 07_Transfer_Test  - [x] 08_Project_Files_Uploaded  - [x] 09_Docker_Installed
