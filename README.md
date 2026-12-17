# Cost-Aware LLM Query Routing (CS489 Phase 2)

Routes each question to Qwen2.5 0.5B or 3B. Baseline: TF-IDF + logistic regression. Proposed: expected utility U = G - 0.14 * L.

## Setup on AWS (us-east-1)
1. EC2: Amazon Linux 2023, t3.medium, 30 GiB, instance profile `LabInstanceProfile`, SSH (22) from your IP only.
2. S3: private bucket (Block Public Access on). Upload the raw data:
       aws s3 cp dataset/router_dataset.csv s3://$BUCKET/raw/
       aws s3 cp dataset/final_test_predictions.csv s3://$BUCKET/raw/
3. Copy this repository to `~/llm-router` on the instance.
4. `WEBSITE_PASSWORD='...' bash deployment/aws/scripts/setup.sh`, then log out and in.
5. From your PC: `ssh -i KEY.pem -L 8001:localhost:8001 ec2-user@PUBLIC_IP`, open http://localhost:8001 (user `admin`).

## Rerun the results
    BUCKET=my-bucket bash deployment/aws/scripts/rerun.sh

Accuracy and inference latency are a replay of recorded per-question outcomes. Router overhead is timed on the instance, so it varies slightly.

`results/*/azure` and the other Azure files are kept as earlier-phase references.
